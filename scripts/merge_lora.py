"""Merge a trained LoRA adapter into the base Qwen3.5-2B model for vLLM serving."""

from __future__ import annotations

import argparse
from pathlib import Path

from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model on CPU in bf16: {args.base_model}", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=False,
    )
    print(f"Loading adapter: {args.adapter_dir}", flush=True)
    model = PeftModel.from_pretrained(base, str(args.adapter_dir))
    print("Merging and unloading...", flush=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.adapter_dir), trust_remote_code=False)
    tokenizer.save_pretrained(str(out_dir))
    # Preserve base Qwen3_5Config (Qwen3_5ForConditionalGeneration) so vLLM loads
    # text-only merged weights with --language-model-only without config type errors.
    try:
        from huggingface_hub import hf_hub_download
        import shutil
        base_cfg = hf_hub_download(args.base_model, "config.json", local_files_only=True)
        shutil.copy2(base_cfg, out_dir / "config.json")
        print(f"Restored base config.json from: {base_cfg}", flush=True)
    except Exception as exc:
        print(f"Warning: could not restore base config.json: {exc}", flush=True)
    print(f"Merged model saved to: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
