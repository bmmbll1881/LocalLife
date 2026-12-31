"""Clean exported trajectories and build dual-lane SFT datasets for Qwen3.5-2B.

Lanes:
  1. intent_extract: single-step JSON extraction calls from capture.intent_model_calls.
  2. single_agent_loop: whole-turn packed multi-step tool-calling conversations from
     the final agent_model_call in each clean turn.

Rules (aligned with PLAN.md):
  - Only clean turns (passed, zero rejects, verify_failed=0, voucher_snapshot_missing=0,
    training_eligible != false) enter SFT.
  - tool_call.function.arguments is normalized to a dict (required by Qwen3.5 chat template).
  - If token_len > max_tokens, older tool observation messages are replaced with a compact
    structured placeholder while keeping system/user, recent observation(s), and ALL
    assistant tool_calls/content untouched. Compressed samples replace the originals with
    compressed=True and sample_weight=compressed_weight (default 0.5).
  - Samples still exceeding max_tokens after compression are marked eval_only=True and
    excluded from training.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Callable


COMPRESSED_PLACEHOLDER_VERSION = 1


def _parse_args_dict(raw_args: Any) -> dict[str, Any]:
    """Ensure tool_call arguments is always a dict for Qwen3.5 chat template."""
    if isinstance(raw_args, dict):
        return copy.deepcopy(raw_args)
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def normalize_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Convert captured message format to Qwen3.5 / OpenAI chat-template format."""
    role = str(msg.get("role") or "")
    out: dict[str, Any] = {"role": role, "content": msg.get("content") if msg.get("content") is not None else ""}
    if role == "tool":
        if msg.get("tool_call_id") is not None:
            out["tool_call_id"] = msg["tool_call_id"]
        if msg.get("name") is not None:
            out["name"] = msg["name"]
    elif role == "assistant":
        raw_calls = msg.get("tool_calls") or []
        if raw_calls:
            norm_calls: list[dict[str, Any]] = []
            for idx, call in enumerate(raw_calls):
                if not isinstance(call, dict):
                    continue
                if "function" in call and isinstance(call["function"], dict):
                    fn = call["function"]
                    name = str(fn.get("name") or "")
                    args = _parse_args_dict(fn.get("arguments"))
                else:
                    name = str(call.get("name") or "")
                    args = _parse_args_dict(call.get("args"))
                call_id = call.get("id") or f"call_{idx}"
                norm_calls.append({
                    "id": str(call_id),
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                })
            if norm_calls:
                out["tool_calls"] = norm_calls
    return out


def normalize_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """Convert captured tool schema to OpenAI function-tool format."""
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        return copy.deepcopy(tool)
    return {
        "type": "function",
        "function": {
            "name": str(tool.get("name") or ""),
            "description": str(tool.get("description") or ""),
            "parameters": copy.deepcopy(tool.get("parameters") or {"type": "object", "properties": {}}),
        },
    }


def is_turn_training_eligible(record: dict[str, Any]) -> bool:
    if record.get("training_eligible") is False:
        return False
    if not record.get("case_passed", False):
        return False
    if record.get("http_status") != 200:
        return False
    decision = record.get("decision") or {}
    if decision.get("status") not in ("completed", "needs_input"):
        return False
    failures = record.get("trace_failures") or {}
    if failures.get("rejects_by_code"):
        return False
    if failures.get("verify_failed") or failures.get("voucher_snapshot_missing"):
        return False
    if failures.get("other_error_codes"):
        return False
    return True


def _sample_hash(lane: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
    payload = {"lane": lane, "messages": messages, "tools": tools or []}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _compress_tool_content(content: Any, tool_name: str | None = None) -> str:
    """Replace an older tool observation with a compact structured placeholder."""
    placeholder: dict[str, Any] = {
        "compressed": True,
        "v": COMPRESSED_PLACEHOLDER_VERSION,
        "note": "older_tool_observation_omitted",
    }
    if tool_name:
        placeholder["tool"] = tool_name
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                if "error" in parsed:
                    placeholder["error"] = parsed.get("error")
                elif "shops" in parsed and isinstance(parsed["shops"], list):
                    placeholder["shop_count"] = len(parsed["shops"])
                elif "items" in parsed and isinstance(parsed["items"], list):
                    placeholder["item_count"] = len(parsed["items"])
        except (json.JSONDecodeError, TypeError):
            pass
    return json.dumps(placeholder, ensure_ascii=False)


def compress_old_observations(
    messages: list[dict[str, Any]],
    *,
    keep_recent_tools: int = 2,
) -> tuple[list[dict[str, Any]], int]:
    """Compress older tool observation messages while leaving system/user/assistant intact."""
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    if len(tool_indices) <= keep_recent_tools:
        return copy.deepcopy(messages), 0
    cutoff = len(tool_indices) - keep_recent_tools
    to_compress = set(tool_indices[:cutoff])
    out: list[dict[str, Any]] = []
    compressed_count = 0
    for i, m in enumerate(messages):
        copied = copy.deepcopy(m)
        if i in to_compress:
            new_content = _compress_tool_content(copied.get("content"), copied.get("name"))
            if len(new_content) < len(str(copied.get("content") or "")):
                copied["content"] = new_content
                compressed_count += 1
        out.append(copied)
    return out, compressed_count


def _build_intent_samples(record: dict[str, Any]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    calls = ((record.get("capture") or {}).get("intent_model_calls")) or []
    for call in calls:
        if call.get("status") not in (None, "completed"):
            continue
        raw_msgs = call.get("messages") or []
        resp = call.get("response") or {}
        resp_content = resp.get("content")
        if not raw_msgs or not isinstance(resp_content, str) or not resp_content.strip():
            continue
        # Ensure assistant response is valid JSON
        try:
            json.loads(resp_content)
        except json.JSONDecodeError:
            continue
        messages = [normalize_message(m) for m in raw_msgs]
        messages.append(normalize_message({"role": "assistant", "content": resp_content}))
        samples.append({
            "lane": "intent_extract",
            "case_id": record.get("case_id"),
            "bucket": record.get("bucket"),
            "trace_id": record.get("trace_id"),
            "turn_index": record.get("turn_index"),
            "attempt": record.get("attempt"),
            "tools": None,
            "messages": messages,
            "sample_weight": 1.0,
            "compressed": False,
            "eval_only": False,
            "training_eligible": True,
        })
    return samples


def _build_agent_loop_sample(record: dict[str, Any]) -> dict[str, Any] | None:
    calls = ((record.get("capture") or {}).get("agent_model_calls")) or []
    completed = [c for c in calls if c.get("status") in (None, "completed")]
    if not completed:
        return None
    # Whole-turn packing: take the final model call, which carries the complete message history
    last = completed[-1]
    raw_msgs = last.get("messages") or []
    resp = last.get("response") or {}
    if not raw_msgs or not isinstance(resp, dict):
        return None
    tools = [normalize_tool(t) for t in (last.get("tools") or [])]
    messages = [normalize_message(m) for m in raw_msgs]
    messages.append(normalize_message(resp))
    return {
        "lane": "single_agent_loop",
        "case_id": record.get("case_id"),
        "bucket": record.get("bucket"),
        "trace_id": record.get("trace_id"),
        "turn_index": record.get("turn_index"),
        "attempt": record.get("attempt"),
        "tools": tools,
        "messages": messages,
        "sample_weight": 1.0,
        "compressed": False,
        "eval_only": False,
        "training_eligible": True,
    }


def make_hf_token_counter(tokenizer_path: str) -> Callable[[dict[str, Any]], int]:
    """Build a token length counter using Qwen3.5 chat template."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=False)

    def _count(sample: dict[str, Any]) -> int:
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
        if sample.get("tools"):
            kwargs["tools"] = sample["tools"]
        text = tokenizer.apply_chat_template(sample["messages"], **kwargs)
        ids = tokenizer.encode(text, add_special_tokens=False)
        return len(ids)

    return _count


def process_trajectories(
    records: list[dict[str, Any]],
    *,
    max_tokens: int = 4096,
    compressed_weight: float = 0.5,
    token_counter: Callable[[dict[str, Any]], int] | None = None,
    keep_recent_tools: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Filter, pack, deduplicate, and length-cap dual-lane SFT samples.

    Returns:
      (intent_train, agent_train, eval_only, summary)
    """
    seen: set[str] = set()
    intent_train: list[dict[str, Any]] = []
    agent_train: list[dict[str, Any]] = []
    eval_only: list[dict[str, Any]] = []

    skipped_ineligible = 0
    deduped = 0
    compressed_count = 0
    eval_only_too_long = 0
    token_lens: dict[str, list[int]] = {"intent_extract": [], "single_agent_loop": []}
    buckets: dict[str, Counter[str]] = {"intent_extract": Counter(), "single_agent_loop": Counter()}

    def _finalize(sample: dict[str, Any]) -> None:
        nonlocal deduped, compressed_count, eval_only_too_long
        lane = sample["lane"]
        h = _sample_hash(lane, sample["messages"], sample.get("tools"))
        if h in seen:
            deduped += 1
            return
        seen.add(h)

        if token_counter is not None:
            tlen = token_counter(sample)
            sample["token_len"] = tlen
            if tlen > max_tokens and lane == "single_agent_loop":
                # Try compressing progressively: keep 2 recent, then 1, then 0
                best_msgs = None
                best_len = tlen
                for keep in range(keep_recent_tools, -1, -1):
                    cand_msgs, n_comp = compress_old_observations(sample["messages"], keep_recent_tools=keep)
                    if n_comp == 0:
                        continue
                    cand_sample = dict(sample, messages=cand_msgs)
                    cand_len = token_counter(cand_sample)
                    if cand_len < best_len:
                        best_msgs = cand_msgs
                        best_len = cand_len
                    if cand_len <= max_tokens:
                        break
                if best_msgs is not None:
                    # Original discarded; only compressed version retained with lower weight
                    sample["messages"] = best_msgs
                    sample["token_len"] = best_len
                    sample["compressed"] = True
                    sample["sample_weight"] = compressed_weight
                    compressed_count += 1
                    tlen = best_len
            if tlen > max_tokens:
                sample["eval_only"] = True
                sample["training_eligible"] = False
                eval_only_too_long += 1
                eval_only.append(sample)
                return
            token_lens[lane].append(tlen)

        buckets[lane][str(sample.get("bucket") or "uncategorized")] += 1
        if lane == "intent_extract":
            intent_train.append(sample)
        else:
            agent_train.append(sample)

    for rec in records:
        if not is_turn_training_eligible(rec):
            skipped_ineligible += 1
            continue
        for sample in _build_intent_samples(rec):
            _finalize(sample)
        agent_sample = _build_agent_loop_sample(rec)
        if agent_sample is not None:
            _finalize(agent_sample)

    def _stats(vals: list[int]) -> dict[str, int] | None:
        if not vals:
            return None
        s = sorted(vals)
        return {
            "count": len(s),
            "min": s[0],
            "p50": s[len(s) // 2],
            "p95": s[min(len(s) - 1, int(len(s) * 0.95))],
            "max": s[-1],
            "avg": round(sum(s) / len(s)),
        }

    summary = {
        "input_records": len(records),
        "skipped_ineligible": skipped_ineligible,
        "deduped": deduped,
        "compressed": compressed_count,
        "eval_only_too_long": eval_only_too_long,
        "max_tokens": max_tokens,
        "compressed_weight": compressed_weight,
        "lanes": {
            "intent_extract": {
                "train_count": len(intent_train),
                "tokens": _stats(token_lens["intent_extract"]),
                "buckets": dict(buckets["intent_extract"]),
            },
            "single_agent_loop": {
                "train_count": len(agent_train),
                "compressed_count": sum(1 for s in agent_train if s.get("compressed")),
                "tokens": _stats(token_lens["single_agent_loop"]),
                "buckets": dict(buckets["single_agent_loop"]),
            },
        },
        "eval_only_count": len(eval_only),
    }
    return intent_train, agent_train, eval_only, summary


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Path to sft-clean.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write dual-lane SFT files")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--compressed-weight", type=float, default=0.5)
    parser.add_argument("--tokenizer", type=str, default=None, help="HF model/tokenizer path (enables exact token stats & compression)")
    args = parser.parse_args()

    records = load_jsonl(args.input)
    counter = make_hf_token_counter(args.tokenizer) if args.tokenizer else None
    intent_train, agent_train, eval_only, summary = process_trajectories(
        records,
        max_tokens=args.max_tokens,
        compressed_weight=args.compressed_weight,
        token_counter=counter,
    )
    out_dir = args.output_dir.resolve()
    write_jsonl(out_dir / "intent_train.jsonl", intent_train)
    write_jsonl(out_dir / "agent_train.jsonl", agent_train)
    write_jsonl(out_dir / "eval_only.jsonl", eval_only)
    with (out_dir / "sft_summary.json").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
