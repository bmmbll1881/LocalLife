"""Weighted dual-lane QLoRA SFT trainer for Qwen3.5-2B on RTX 3060 (6 GB).

Uses a minimal native PyTorch loop with:
  - Masked lm_head computed ONLY on supervised assistant positions (label != -100),
    avoiding >4 GB logits allocation for Qwen3.5's 248k vocabulary.
  - Skipping prepare_model_for_kbit_training (keeps embed_tokens/lm_head in bf16, saving ~1 GB).
  - Explicit gradient_checkpointing + model.train() (peak ~3.95 GB at L=4096).
  - Standard torch.optim.AdamW on only the ~10.9M LoRA params (~87 MB optimizer state).
  - Per-sample weight support (compressed samples with sample_weight=0.5 are downweighted).
  - Dual-lane mixing (intent_extract + single_agent_loop) with case-grouped eval split.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model


LORA_PRESETS: dict[str, list[str]] = {
    "standard7": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "all12": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
    ],
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def render_and_mask(
    tokenizer,
    sample: dict[str, Any],
    max_seq_len: int,
) -> dict[str, Any] | None:
    """Render chat with Qwen3.5 template and mask all non-assistant tokens with -100."""
    messages = sample["messages"]
    tools = sample.get("tools") or None
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
    if tools:
        kwargs["tools"] = tools
    full_text = tokenizer.apply_chat_template(messages, **kwargs)
    enc = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_seq_len)
    input_ids = enc["input_ids"]
    if len(input_ids) < 2:
        return None

    labels = [-100] * len(input_ids)
    marker_start = "<|im_start|>assistant\n"
    marker_end = "<|im_end|>"
    spans: list[tuple[int, int]] = []
    pos = 0
    while True:
        idx = full_text.find(marker_start, pos)
        if idx == -1:
            break
        content_start = idx + len(marker_start)
        end_idx = full_text.find(marker_end, content_start)
        if end_idx == -1:
            spans.append((content_start, len(full_text)))
            break
        spans.append((content_start, end_idx + len(marker_end)))
        pos = end_idx + len(marker_end)

    if spans:
        try:
            enc_off = tokenizer(
                full_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_seq_len,
                return_offsets_mapping=True,
            )
            for tok_idx, (t_start, t_end) in enumerate(enc_off["offset_mapping"]):
                if t_start == t_end:
                    continue
                for s_start, s_end in spans:
                    if t_end > s_start and t_start < s_end:
                        labels[tok_idx] = input_ids[tok_idx]
                        break
        except Exception:
            labels = list(input_ids)
    else:
        labels = list(input_ids)

    supervised = sum(1 for x in labels if x != -100)
    if supervised == 0:
        return None

    return {
        "input_ids": input_ids,
        "labels": labels,
        "sample_weight": float(sample.get("sample_weight", 1.0)),
        "lane": str(sample.get("lane") or "unknown"),
    }


def mix_dual_lane(
    intent_rows: list[dict[str, Any]],
    agent_rows: list[dict[str, Any]],
    *,
    intent_ratio: float,
    seed: int,
) -> list[dict[str, Any]]:
    if not intent_rows or intent_ratio <= 0:
        return list(agent_rows)
    if not agent_rows or intent_ratio >= 1:
        return list(intent_rows)
    rng = random.Random(seed)
    target_intent = max(1, round(len(agent_rows) * intent_ratio / (1.0 - intent_ratio)))
    if target_intent <= len(intent_rows):
        selected_intent = rng.sample(intent_rows, target_intent)
    else:
        full_reps, rem = divmod(target_intent, len(intent_rows))
        selected_intent = intent_rows * full_reps + rng.sample(intent_rows, rem)
    combined = list(agent_rows) + selected_intent
    rng.shuffle(combined)
    return combined


def split_by_case(
    rows: list[dict[str, Any]],
    *,
    eval_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if eval_ratio <= 0 or len(rows) < 10:
        return list(rows), []
    case_ids = sorted({str(r.get("case_id") or "") for r in rows})
    rng = random.Random(seed)
    rng.shuffle(case_ids)
    n_eval = max(1, round(len(case_ids) * eval_ratio))
    eval_cases = set(case_ids[:n_eval])
    train = [r for r in rows if str(r.get("case_id") or "") not in eval_cases]
    eval_ = [r for r in rows if str(r.get("case_id") or "") in eval_cases]
    return train, eval_


def forward_masked_loss(backbone, item: dict[str, Any], device: torch.device) -> torch.Tensor:
    ids = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
    mask = torch.ones_like(ids)
    labels = torch.tensor([item["labels"]], dtype=torch.long, device=device)
    shift_labels = labels[0, 1:]
    active = shift_labels != -100
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = backbone.model(input_ids=ids, attention_mask=mask)
        h = out.last_hidden_state[0, :-1, :][active]
        logits = backbone.lm_head(h).float()
        loss = F.cross_entropy(logits, shift_labels[active], reduction="mean")
    return loss


def eval_lane(backbone, items: list[dict[str, Any]], device: torch.device) -> float | None:
    if not items:
        return None
    backbone.eval()
    losses = []
    with torch.no_grad():
        for item in items:
            loss = forward_masked_loss(backbone, item, device)
            losses.append(float(loss.detach().cpu().item()))
    return round(sum(losses) / len(losses), 6)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return max_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--intent-file", type=Path, required=True)
    parser.add_argument("--agent-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--intent-ratio", type=float, default=0.10)
    parser.add_argument("--eval-ratio", type=float, default=0.10)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-preset", choices=sorted(LORA_PRESETS.keys()), default="standard7")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--warmup-steps", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")

    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    intent_raw = [r for r in load_jsonl(args.intent_file) if not r.get("eval_only") and r.get("training_eligible", True)]
    agent_raw = [r for r in load_jsonl(args.agent_file) if not r.get("eval_only") and r.get("training_eligible", True)]

    intent_tr, intent_ev = split_by_case(intent_raw, eval_ratio=args.eval_ratio, seed=args.seed)
    agent_tr, agent_ev = split_by_case(agent_raw, eval_ratio=args.eval_ratio, seed=args.seed)
    mixed_tr = mix_dual_lane(intent_tr, agent_tr, intent_ratio=args.intent_ratio, seed=args.seed)

    train_items = [x for r in mixed_tr if (x := render_and_mask(tokenizer, r, args.max_seq_len)) is not None]
    intent_ev_items = [x for r in intent_ev if (x := render_and_mask(tokenizer, r, args.max_seq_len)) is not None]
    agent_ev_items = [x for r in agent_ev if (x := render_and_mask(tokenizer, r, args.max_seq_len)) is not None]

    print(
        f"Encoded samples: train={len(train_items)} "
        f"(intent={sum(1 for x in train_items if x['lane']=='intent_extract')}, "
        f"agent={sum(1 for x in train_items if x['lane']=='single_agent_loop')}) | "
        f"eval_intent={len(intent_ev_items)} | eval_agent={len(agent_ev_items)}",
        flush=True,
    )
    if not train_items:
        raise RuntimeError("No valid training samples after rendering and masking.")

    if args.no_4bit:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=False,
        )
    else:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=bnb_cfg,
            dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=False,
        )
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    target_modules = LORA_PRESETS[args.lora_preset]
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.train()
    print(f"LoRA preset: {args.lora_preset} ({len(target_modules)} projections: {target_modules})", flush=True)
    model.print_trainable_parameters()
    backbone = model.base_model.model

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    steps_per_epoch = math.ceil(len(train_items) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    global_step = 0
    history: list[dict[str, Any]] = []
    rng = random.Random(args.seed)

    # Baseline eval loss before training
    base_intent = eval_lane(backbone, intent_ev_items, device)
    base_agent = eval_lane(backbone, agent_ev_items, device)
    print(f"Pre-train eval: intent_loss={base_intent} agent_loss={base_agent}", flush=True)
    model.train()

    for epoch in range(1, args.epochs + 1):
        order = list(train_items)
        rng.shuffle(order)
        for chunk_start in range(0, len(order), args.grad_accum):
            t0 = time.monotonic()
            chunk = order[chunk_start : chunk_start + args.grad_accum]
            optimizer.zero_grad(set_to_none=True)
            total_w = sum(x["sample_weight"] for x in chunk) or 1.0
            step_loss_val = 0.0
            for item in chunk:
                if len(item["input_ids"]) > 3400 and torch.cuda.memory_reserved() > 3.2 * 1024**3:
                    torch.cuda.empty_cache()
                w = item["sample_weight"] / total_w
                loss = forward_masked_loss(backbone, item, device)
                step_loss_val += float(loss.detach().cpu().item()) * w
                (loss * w).backward()
                del loss
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            lr_now = cosine_lr(global_step, total_steps, args.warmup_steps, args.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            optimizer.step()
            global_step += 1
            if torch.cuda.memory_reserved() > 4.2 * 1024**3:
                torch.cuda.empty_cache()
            dt = time.monotonic() - t0
            peak_mb = torch.cuda.max_memory_allocated() / 1048576
            res_mb = torch.cuda.memory_reserved() / 1048576
            rec = {
                "epoch": epoch,
                "step": global_step,
                "total_steps": total_steps,
                "loss": round(step_loss_val, 4),
                "lr": round(lr_now, 7),
                "dt_sec": round(dt, 2),
                "peak_mb": round(peak_mb, 1),
                "res_mb": round(res_mb, 1),
            }
            history.append(rec)
            print(
                f"[ep {epoch}/{args.epochs} step {global_step}/{total_steps}] "
                f"loss={rec['loss']:.4f} lr={rec['lr']:.2e} dt={rec['dt_sec']:.1f}s "
                f"peak={rec['peak_mb']:.0f}MB res={rec['res_mb']:.0f}MB",
                flush=True,
            )

    post_intent = eval_lane(backbone, intent_ev_items, device)
    post_agent = eval_lane(backbone, agent_ev_items, device)

    out_dir = args.output_dir.resolve()
    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    elapsed = round(time.monotonic() - started, 2)
    peak_mem_mb = round(torch.cuda.max_memory_allocated() / 1048576, 1)
    metrics = {
        "model": args.model,
        "intent_ratio": args.intent_ratio,
        "use_4bit": not args.no_4bit,
        "max_seq_len": args.max_seq_len,
        "epochs": args.epochs,
        "lr": args.lr,
        "grad_accum": args.grad_accum,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_preset": args.lora_preset,
        "target_modules": target_modules,
        "train_samples": len(train_items),
        "train_intent_samples": sum(1 for x in train_items if x["lane"] == "intent_extract"),
        "train_agent_samples": sum(1 for x in train_items if x["lane"] == "single_agent_loop"),
        "eval_intent_samples": len(intent_ev_items),
        "eval_agent_samples": len(agent_ev_items),
        "pre_eval": {"intent_loss": base_intent, "agent_loss": base_agent},
        "post_eval": {"intent_loss": post_intent, "agent_loss": post_agent},
        "final_train_loss": history[-1]["loss"] if history else None,
        "elapsed_sec": elapsed,
        "peak_vram_mb": peak_mem_mb,
        "adapter_dir": str(adapter_dir),
        "history": history,
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
