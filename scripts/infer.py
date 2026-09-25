#!/usr/bin/env python3
"""Run Ollama inference → queries/generations/{method}/{model}_{split}.json"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import env_config, generation_json_path, generation_jsonl_path, load_settings
from src.data import load_split
from src.infer import (
    Ollama,
    Prediction,
    append_prediction,
    detect_inference_gpu,
    done_indices,
    finalize_generations,
    predict,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate OverpassQL queries with Ollama")
    p.add_argument("--env", default="local", choices=["local", "alan"])
    p.add_argument("--host", default=None, help="Override Ollama base URL")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--model", default=None, help="Ollama model (default from settings.yaml)")
    p.add_argument("--method", default="zero_shot", help="Prompt/method folder name")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--resume", action="store_true", help="Skip indices already in the jsonl")
    p.add_argument("--gpu", default=None, help="GPU label stamped on rows (default: auto-detect)")
    args = p.parse_args()

    cfg = load_settings()
    host = (args.host or env_config(cfg, args.env)["ollama_host"]).rstrip("/")
    ollama = Ollama.from_cfg(host, cfg)
    if not ollama.up():
        sys.exit("Ollama is not running.")

    model = args.model or cfg["default_model"]
    examples = load_split(cfg["dataset_path"], args.split)
    if args.limit:
        examples = examples[: args.limit]

    jsonl = generation_jsonl_path(cfg, model, args.split, method=args.method)
    json_out = generation_json_path(cfg, model, args.split, method=args.method)

    # Prefer resuming from jsonl; also skip if final JSON already complete
    done: set[int] = set()
    if args.resume:
        done |= done_indices(jsonl)
        if json_out.exists():
            done |= done_indices(json_out)

    gpu = args.gpu or detect_inference_gpu(model)

    n_fail = 0
    for ex in tqdm(examples, desc=f"infer {model}"):
        if ex.index in done:
            continue
        try:
            append_prediction(jsonl, predict(ex, model, ollama, cfg, gpu=gpu, method=args.method))
        except requests.exceptions.ConnectionError as exc:
            print(
                f"FATAL: Ollama connection lost at example {ex.index}: {exc}\n"
                f"Progress saved. Re-run with --resume.",
                file=sys.stderr,
            )
            raise SystemExit(2) from exc
        except Exception as exc:
            n_fail += 1
            print(f"WARN: example {ex.index}: {type(exc).__name__}: {exc}", file=sys.stderr)
            append_prediction(
                jsonl,
                Prediction(
                    index=ex.index,
                    nl=ex.nl,
                    gold_query=ex.gold_query,
                    bbox=ex.bbox,
                    raw_output=f"<<INFER_ERROR: {type(exc).__name__}: {exc}>>",
                    pred_query="",
                    model=model,
                    inference_seconds=None,
                    gpu=gpu,
                ),
            )

    expected = len(examples)
    final = finalize_generations(jsonl, json_out, expected_count=expected, split=args.split)
    if n_fail:
        print(f"Completed with {n_fail} failed example(s).", file=sys.stderr)
    if final == json_out:
        print(f"Saved: {json_out}")
    else:
        print(f"Partial: {jsonl} ({len(done_indices(jsonl))}/{expected}). Use --resume.")


if __name__ == "__main__":
    main()
