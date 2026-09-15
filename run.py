#!/usr/bin/env python3
"""OverpassNL benchmark CLI."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import env_config, load_settings
from src.data import load_split
from src.evaluate import mean_scores, save_summary, score_prediction
from src.infer import (
    Ollama,
    Prediction,
    append_prediction,
    done_indices,
    load_predictions,
    output_path,
    predict,
)
from src.overpass import OverpassServices


def _ollama_host(args: argparse.Namespace, cfg: dict) -> str:
    if getattr(args, "host", None):
        return args.host.rstrip("/")
    return env_config(cfg, args.env)["ollama_host"]


def cmd_demo(args: argparse.Namespace) -> None:
    cfg = load_settings()
    host = _ollama_host(args, cfg)
    ollama = Ollama.from_cfg(host, cfg)
    if not ollama.up():
        sys.exit("Ollama is not running. Start it and pull a model first.")

    examples = load_split(cfg["dataset_path"], args.split)
    ex = examples[args.index]
    services = OverpassServices(cfg)
    pred = predict(ex, args.model, ollama, cfg)
    scores = score_prediction(pred, services, run_execution=True)

    print(f"\nNL: {pred.nl}")
    print(f"\nRaw model output:\n{pred.raw_output or '(empty)'}")
    print(f"\nGenerated (parsed):\n{pred.pred_query or '(empty)'}")
    print(f"\nGold:\n{pred.gold_query}")
    if pred.inference_seconds is not None:
        print(f"\nInference time: {pred.inference_seconds:.2f}s")
    print("\nScores:", {k: round(v, 3) if isinstance(v, float) else v for k, v in scores.to_dict().items()})

    ex_result = services.execute_pair(pred.gold_query, pred.pred_query, pred.bbox)
    print(f"\nExecution: gold={ex_result['ref_num']} pred={ex_result['out_num']}")
    if ex_result.get("out_error"):
        print(f"Model query prep error: {ex_result['out_error']}")
    if isinstance(ex_result.get("out_results"), str):
        print(f"Model execution status: {ex_result['out_results']}")
    services.save_caches()


def cmd_infer(args: argparse.Namespace) -> None:
    cfg = load_settings()
    host = _ollama_host(args, cfg)
    ollama = Ollama.from_cfg(host, cfg)
    if not ollama.up():
        sys.exit("Ollama is not running.")

    model = args.model or cfg["default_model"]
    examples = load_split(cfg["dataset_path"], args.split)
    if args.limit:
        examples = examples[: args.limit]

    path = output_path(cfg, model, args.split)
    done = done_indices(path) if args.resume else set()

    n_fail = 0
    n_done = len(done)
    t_job = time.perf_counter()
    for ex in tqdm(examples, desc=f"infer {model}"):
        if ex.index in done:
            continue
        t0 = time.perf_counter()
        try:
            pred = predict(ex, model, ollama, cfg)
            append_prediction(path, pred)
            n_done += 1
            print(
                f"ok idx={ex.index} {pred.inference_seconds:.2f}s "
                f"({n_done}/{len(examples)} done)",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 — keep job alive on single-example Ollama faults
            n_fail += 1
            n_done += 1
            elapsed = time.perf_counter() - t0
            print(
                f"WARN: example {ex.index} failed after {elapsed:.1f}s "
                f"({type(exc).__name__}: {exc})",
                flush=True,
            )
            try:
                ollama.unload(model)
            except Exception:
                pass
            append_prediction(
                path,
                Prediction(
                    index=ex.index,
                    nl=ex.nl,
                    gold_query=ex.gold_query,
                    bbox=ex.bbox,
                    raw_output=f"<<INFER_ERROR: {type(exc).__name__}: {exc}>>",
                    pred_query="",
                    model=model,
                    inference_seconds=None,
                ),
            )

    print(f"Job wall time: {time.perf_counter() - t_job:.1f}s")
    if n_fail:
        print(f"Completed with {n_fail} failed example(s) (empty pred_query).")
    print(f"Saved: {path}")


def cmd_eval(args: argparse.Namespace) -> None:
    cfg = load_settings()
    model = args.model or cfg["default_model"]
    path = output_path(cfg, model, args.split)
    if not path.exists():
        sys.exit(f"File not found: {path}")

    preds = load_predictions(path)
    if args.limit:
        preds = preds[: args.limit]

    services = OverpassServices(cfg)
    rows, scores_list = [], []

    for pred in tqdm(preds, desc="eval"):
        s = score_prediction(pred, services, run_execution=not args.no_execution)
        scores_list.append(s)
        row = {"index": pred.index, "nl": pred.nl, "pred_query": pred.pred_query, **s.to_dict()}
        if pred.inference_seconds is not None:
            row["inference_seconds"] = pred.inference_seconds
        rows.append(row)

    times = [p.inference_seconds for p in preds if p.inference_seconds is not None]
    summary = mean_scores(scores_list, inference_seconds=times)
    out = save_summary(cfg, model, args.split, summary, rows)

    print("\nSummary:")
    for k, v in summary.items():
        mark = " <<" if k == "OQS" else ""
        if k in ("mean_inference_seconds", "total_inference_seconds"):
            print(f"  {k}: {v:.2f}s")
        elif k == "#Errors":
            print(f"  {k}: {int(v)}")
        else:
            print(f"  {k}: {v:.1f}{mark}")
    if not times:
        print("  (no inference_seconds in jsonl — re-run infer to record timings)")
    print(f"\nSaved: {out}")
    services.save_caches()


def main() -> None:
    p = argparse.ArgumentParser(description="OverpassNL benchmark")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="Run and score one dataset example")
    d.add_argument("--env", default="local", choices=["local", "alan"])
    d.add_argument("--host", default=None, help="Override Ollama base URL (e.g. http://127.0.0.1:11435)")
    d.add_argument("--split", default="dev", choices=["dev", "test"])
    d.add_argument("--model", default="llama3.2:3b")
    d.add_argument("--index", type=int, default=0, help="Example index in the split")
    d.set_defaults(func=cmd_demo)

    i = sub.add_parser("infer", help="Generate queries for a split, save jsonl")
    i.add_argument("--env", default="local", choices=["local", "alan"])
    i.add_argument("--host", default=None, help="Override Ollama base URL (e.g. http://127.0.0.1:11435)")
    i.add_argument("--split", default="dev", choices=["dev", "test"])
    i.add_argument("--model", default=None, help="Ollama model (default from settings.yaml)")
    i.add_argument("--limit", type=int, default=None, help="Max number of examples")
    i.add_argument("--resume", action="store_true", help="Skip indices already in the jsonl")
    i.set_defaults(func=cmd_infer)

    e = sub.add_parser("eval", help="Score a saved inference jsonl")
    e.add_argument("--split", default="dev", choices=["dev", "test"])
    e.add_argument("--model", default="llama3.2:3b")
    e.add_argument("--limit", type=int, default=None, help="Score only the first N predictions")
    e.add_argument("--no-execution", action="store_true", help="Skip EX/EXSOFT (Tier-A metrics only)")
    e.set_defaults(func=cmd_eval)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
