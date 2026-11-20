#!/usr/bin/env python3
"""Run HF causal LM (+ optional LoRA adapter) → queries/generations/{method}/.

Prefer ALAN sbatch:

  ./submit_infer_hf.sh qwen2_5_coder_7b
  METHOD=finetuned_lora_rag ./submit_infer_hf.sh   # all 5 adapters + RAG

Direct (GPU node):

  python scripts/infer_hf.py \\
    --base Qwen/Qwen2.5-Coder-7B-Instruct \\
    --adapter checkpoints/lora/qwen2_5-coder_7b \\
    --model-name qwen2.5-coder:7b-lora \\
    --method finetuned_lora --split dev --resume --load-in-4bit
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import generation_json_path, generation_jsonl_path, load_settings
from src.data import load_split
from src.infer import (
    Prediction,
    SYSTEM_PROMPT,
    append_prediction,
    done_indices,
    extract_query,
    finalize_generations,
)
from src.methods import FT_METHODS, build_prompt_for_example


def _build_chat_prompt(tokenizer, user_text: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            pass
    return f"{SYSTEM_PROMPT}\n\n{user_text}\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, help="HF base model id or local path")
    p.add_argument("--adapter", type=Path, default=None, help="LoRA adapter dir (optional)")
    p.add_argument("--model-name", required=True, help="Label in generations JSON")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument(
        "--method",
        default="finetuned_lora",
        choices=list(FT_METHODS),
        help="finetuned_lora (zero-shot prompt) or finetuned_lora_rag (sBERT ICL)",
    )
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--load-in-4bit", action="store_true", help="bitsandbytes 4-bit load")
    args = p.parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise SystemExit(
            "Missing FT deps. Install with:\n  pip install -r requirements-ft.txt\n"
            f"({exc})"
        ) from exc

    cfg = load_settings()
    examples = load_split(Path(cfg["dataset_path"]), args.split)
    jsonl = generation_jsonl_path(cfg, args.model_name, args.split, method=args.method)
    json_out = generation_json_path(cfg, args.model_name, args.split, method=args.method)
    jsonl.parent.mkdir(parents=True, exist_ok=True)

    done: set[int] = set()
    if args.resume:
        done |= done_indices(jsonl)
        done |= done_indices(json_out)
        print(f"Resume: {len(done)} already done", flush=True)

    todo = [ex for ex in examples if ex.index not in done]
    if not todo:
        print("Nothing to do.")
        finalize_generations(jsonl, json_out, expected_count=len(examples), split=args.split)
        return

    if args.method == "finetuned_lora_rag":
        print("Preloading sBERT for finetuned_lora_rag…", flush=True)
        from src.methods import DEFAULT_SBERT_MODEL, method_cfg, _sbert_model, _train_nl_embeddings

        mc = method_cfg(cfg, "rag_few_shot")
        sbert = str(mc.get("sbert_model") or DEFAULT_SBERT_MODEL)
        _sbert_model(sbert)
        _train_nl_embeddings(str(cfg["dataset_path"]), sbert)
        print("sBERT ready", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Do not pass quantization_config=None — that overwrites AWQ/GPTQ config in
    # transformers and crashes with: 'NoneType' has no attribute 'to_dict'.
    load_kwargs: dict = {
        "trust_remote_code": True,
        "device_map": "auto" if torch.cuda.is_available() else None,
    }
    if args.load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16
            if torch.cuda.is_available()
            else torch.float32,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    elif torch.cuda.is_available():
        # dtype only for non-bnb loads; AWQ keeps its own quant from the checkpoint
        load_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(args.base, **load_kwargs)
    if args.adapter is not None:
        from peft import PeftModel

        if not args.adapter.is_dir():
            raise SystemExit(f"Missing adapter: {args.adapter}")
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()

    for i, ex in enumerate(todo, start=1):
        user_text = build_prompt_for_example(
            ex, cfg, method=args.method, model=args.model_name
        )
        prompt = _build_chat_prompt(tokenizer, user_text)
        t0 = time.perf_counter()
        inputs = tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_ids = out[0][inputs["input_ids"].shape[-1] :]
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        elapsed = time.perf_counter() - t0
        pred = Prediction(
            index=ex.index,
            nl=ex.nl,
            gold_query=ex.gold_query,
            bbox=ex.bbox,
            raw_output=raw,
            pred_query=extract_query(raw) or raw,
            model=args.model_name,
            inference_seconds=round(elapsed, 4),
            gpu="cuda" if torch.cuda.is_available() else "cpu",
        )
        append_prediction(jsonl, pred)
        print(f"{i}/{len(todo)} idx={ex.index} {elapsed:.1f}s", flush=True)

    final = finalize_generations(
        jsonl, json_out, expected_count=len(examples), split=args.split
    )
    print(f"Saved: {final}")


if __name__ == "__main__":
    main()
