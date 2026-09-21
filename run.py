#!/usr/bin/env python3
"""OverpassNL benchmark CLI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import env_config, load_settings
from src.data import load_split
from src.evaluate import (
    load_summary_payload,
    mean_scores,
    merge_execution_scores,
    save_summary,
    score_execution_only,
    score_prediction,
    summary_path,
)
from src.infer import (
    Ollama,
    Prediction,
    append_prediction,
    backfill_gpu_in_jsonl,
    detect_inference_gpu,
    done_indices,
    load_predictions,
    majority_gpu,
    output_path,
    predict,
    resolve_think_flag,
    think_condition,
)
from src.overpass import OverpassServices


def _ollama_host(args: argparse.Namespace, cfg: dict) -> str:
    if getattr(args, "host", None):
        return args.host.rstrip("/")
    return env_config(cfg, args.env)["ollama_host"]


def _think_from_args(args: argparse.Namespace, cfg: dict) -> bool:
    if getattr(args, "think", None) is not None:
        return bool(args.think)
    if getattr(args, "no_think", False):
        return False
    return resolve_think_flag(None, cfg)


def cmd_demo(args: argparse.Namespace) -> None:
    cfg = load_settings()
    think = _think_from_args(args, cfg)
    host = _ollama_host(args, cfg)
    ollama = Ollama.from_cfg(host, cfg)
    if not ollama.up():
        sys.exit("Ollama is not running. Start it and pull a model first.")

    examples = load_split(cfg["dataset_path"], args.split)
    ex = examples[args.index]
    services = OverpassServices(cfg)
    pred = predict(ex, args.model, ollama, cfg, think=think)
    scores = score_prediction(pred, services, run_execution=True)

    print(f"\nNL: {pred.nl}")
    print(f"\nthink={pred.think} think_api={pred.think_api!r} had_thinking={pred.had_thinking}")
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
    think = _think_from_args(args, cfg)
    host = _ollama_host(args, cfg)
    ollama = Ollama.from_cfg(host, cfg)
    if not ollama.up():
        sys.exit("Ollama is not running.")

    model = args.model or cfg["default_model"]
    examples = load_split(cfg["dataset_path"], args.split)
    if args.limit:
        examples = examples[: args.limit]

    path = output_path(cfg, model, args.split, think=think)
    done = done_indices(path) if args.resume else set()
    gpu = detect_inference_gpu(model)
    print(f"Condition: {think_condition(think)} (think={think}) -> {path}", flush=True)
    print(f"Inference GPU: {gpu}", flush=True)

    n_fail = 0
    for ex in tqdm(examples, desc=f"infer {model} [{think_condition(think)}]"):
        if ex.index in done:
            continue
        try:
            append_prediction(path, predict(ex, model, ollama, cfg, think=think, gpu=gpu))
        except requests.exceptions.ConnectionError as exc:
            # Ollama likely died (Slurm time limit / crash). Stop — do not fill
            # the rest of the jsonl with empty error rows that block --resume.
            print(
                f"FATAL: Ollama connection lost at example {ex.index}: {exc}\n"
                f"Progress saved up to previous examples. Re-submit with --resume.",
                flush=True,
            )
            raise SystemExit(2) from exc
        except Exception as exc:  # keep job alive on one bad example
            n_fail += 1
            print(f"WARN: example {ex.index}: {type(exc).__name__}: {exc}", flush=True)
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
                    think=think,
                    think_api=None,
                    had_thinking=False,
                    gpu=gpu,
                ),
            )

    if n_fail:
        print(f"Completed with {n_fail} failed example(s).")
    print(f"Saved: {path}")


def cmd_eval(args: argparse.Namespace) -> None:
    if getattr(args, "backend", None):
        import os

        os.environ["OVERPASS_BACKEND"] = args.backend
    if args.no_execution and getattr(args, "execution_only", False):
        sys.exit("Use either --no-execution or --execution-only, not both.")

    cfg = load_settings()
    think = _think_from_args(args, cfg)
    model = args.model or cfg["default_model"]
    path = output_path(cfg, model, args.split, think=think)
    if not path.exists():
        sys.exit(f"File not found: {path}")

    preds = load_predictions(path)
    if args.limit:
        preds = preds[: args.limit]

    print(
        f"Overpass backend={cfg['overpass'].get('backend')} "
        f"url={cfg['overpass'].get('interpreter_url')}",
        flush=True,
    )
    if getattr(args, "execution_only", False):
        print("Mode: execution-only (EX/EXSOFT); Tier-A metrics preserved from prior summary if present")

    services = OverpassServices(cfg)

    if getattr(args, "execution_only", False):
        exec_by_index: dict[int, dict] = {}
        for pred in tqdm(preds, desc=f"EX [{think_condition(think)}]"):
            exec_by_index[pred.index] = score_execution_only(pred, services)
        existing = load_summary_payload(summary_path(cfg, model, args.split, think))
        summary, rows = merge_execution_scores(
            preds,
            exec_by_index,
            existing,
            overpass_backend=cfg["overpass"].get("backend"),
        )
        gpu = majority_gpu(preds) or (summary.get("gpu") if summary else None)
        if gpu:
            summary["gpu"] = gpu
        times = [p.inference_seconds for p in preds if p.inference_seconds is not None]
    else:
        rows, scores_list = [], []
        for pred in tqdm(preds, desc=f"eval [{think_condition(think)}]"):
            s = score_prediction(pred, services, run_execution=not args.no_execution)
            scores_list.append(s)
            row = {
                "index": pred.index,
                "nl": pred.nl,
                "pred_query": pred.pred_query,
                "think": pred.think,
                "think_api": pred.think_api,
                "had_thinking": pred.had_thinking,
                "gpu": pred.gpu,
                **s.to_dict(),
            }
            if pred.inference_seconds is not None:
                row["inference_seconds"] = pred.inference_seconds
            rows.append(row)

        times = [p.inference_seconds for p in preds if p.inference_seconds is not None]
        summary = mean_scores(scores_list, inference_seconds=times)
        n_had = sum(1 for p in preds if p.had_thinking)
        summary["had_thinking_frac"] = float(n_had) / max(len(preds), 1)
        summary["overpass_backend"] = cfg["overpass"].get("backend")
        gpu = majority_gpu(preds)
        if gpu:
            summary["gpu"] = gpu

    out = save_summary(cfg, model, args.split, summary, rows, think=think)

    print(f"\nCondition: {think_condition(think)}")
    print("\nSummary:")
    for k, v in summary.items():
        mark = " <<" if k == "OQS" else ""
        if k in ("mean_inference_seconds", "total_inference_seconds"):
            print(f"  {k}: {v:.2f}s")
        elif k == "had_thinking_frac":
            print(f"  {k}: {v:.3f}")
        elif k == "#Errors":
            print(f"  {k}: {int(v)}")
        elif k in ("overpass_backend", "gpu"):
            print(f"  {k}: {v}")
        else:
            print(f"  {k}: {v:.1f}{mark}")
    if not times:
        print("  (no inference_seconds in jsonl — re-run infer to record timings)")
    print(f"\nSaved: {out}")
    services.save_caches()


def cmd_backfill_gpu(args: argparse.Namespace) -> None:
    """Stamp gpu=tesla|2080ti on existing jsonl/summary files (submit.sh size rules)."""
    cfg = load_settings()
    raw = cfg["results_path"] / "raw"
    files = sorted(raw.glob("*.jsonl"))
    if args.model:
        from src.config import safe_model_name

        stem = safe_model_name(args.model)
        files = [p for p in files if p.name.startswith(stem + "_")]
    files = [p for p in files if ".bak" not in p.name]
    if not files:
        print("No jsonl files found.")
        return
    for path in files:
        n, gpu = backfill_gpu_in_jsonl(path, gpu=args.gpu, force=args.force)
        print(f"{path.name}: gpu={gpu} updated_rows~={n}")
    print("Done.")


def cmd_check_cache(args: argparse.Namespace) -> None:
    """Verify Overpass result pickle; optionally quarantine if corrupt."""
    from src.overpass import check_overpass_cache

    cfg = load_settings()
    status = check_overpass_cache(cfg["cache_path"], repair=args.repair)
    size_mb = (status.get("size_bytes") or 0) / (1024 * 1024)
    if status.get("error") == "missing":
        print(f"OK: no cache yet ({status['path']})")
        raise SystemExit(0)
    if status.get("ok"):
        print(
            f"OK: overpass cache intact — {status['entries']} entries, "
            f"{size_mb:.1f} MB — {status['path']}"
        )
        raise SystemExit(0)
    print(f"CORRUPT: {status.get('error')} — {status['path']} ({size_mb:.1f} MB)")
    if status.get("repaired"):
        print(f"Repaired: quarantined -> {status.get('quarantine')}; next eval starts cold.")
        raise SystemExit(0)
    print("Re-run with: python run.py check-cache --repair")
    raise SystemExit(1)


def cmd_viz(args: argparse.Namespace) -> None:
    if getattr(args, "backend", None):
        import os

        os.environ["OVERPASS_BACKEND"] = args.backend
    from viz.server import run_viz_server

    run_viz_server(host=args.host, port=args.port, open_browser=not args.no_browser)


def _add_think_flags(parser: argparse.ArgumentParser) -> None:
    g = parser.add_mutually_exclusive_group()
    g.add_argument(
        "--think",
        dest="think",
        action="store_true",
        default=None,
        help="Enable thinking (writes *_think.jsonl)",
    )
    g.add_argument(
        "--no-think",
        dest="no_think",
        action="store_true",
        help="Disable thinking (default filenames: *_dev.jsonl)",
    )


def main() -> None:
    p = argparse.ArgumentParser(description="OverpassNL benchmark")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="Run and score one dataset example")
    d.add_argument("--env", default="local", choices=["local", "alan"])
    d.add_argument("--host", default=None, help="Override Ollama base URL (e.g. http://127.0.0.1:11435)")
    d.add_argument("--split", default="dev", choices=["dev", "test"])
    d.add_argument("--model", default="llama3.2:3b")
    d.add_argument("--index", type=int, default=0, help="Example index in the split")
    _add_think_flags(d)
    d.set_defaults(func=cmd_demo)

    i = sub.add_parser("infer", help="Generate queries for a split, save jsonl")
    i.add_argument("--env", default="local", choices=["local", "alan"])
    i.add_argument("--host", default=None, help="Override Ollama base URL (e.g. http://127.0.0.1:11435)")
    i.add_argument("--split", default="dev", choices=["dev", "test"])
    i.add_argument("--model", default=None, help="Ollama model (default from settings.yaml)")
    i.add_argument("--limit", type=int, default=None, help="Max number of examples")
    i.add_argument("--resume", action="store_true", help="Skip indices already in the jsonl")
    _add_think_flags(i)
    i.set_defaults(func=cmd_infer)

    e = sub.add_parser("eval", help="Score a saved inference jsonl")
    e.add_argument("--split", default="dev", choices=["dev", "test"])
    e.add_argument("--model", default="llama3.2:3b")
    e.add_argument("--limit", type=int, default=None, help="Score only the first N predictions")
    e.add_argument("--no-execution", action="store_true", help="Skip EX/EXSOFT (Tier-A metrics only)")
    e.add_argument(
        "--execution-only",
        action="store_true",
        help="Only compute EX/EXSOFT; keep EM/chrF/KVS/TreeS/OQS from existing summary if present",
    )
    e.add_argument(
        "--backend",
        default=None,
        choices=["public", "paper", "planet"],
        help="Overpass backend (default: settings.yaml / OVERPASS_BACKEND)",
    )
    _add_think_flags(e)
    e.set_defaults(func=cmd_eval)

    b = sub.add_parser(
        "backfill-gpu",
        help="Add gpu=tesla|2080ti to existing results/raw jsonl + summaries",
    )
    b.add_argument("--model", default=None, help="Only this model (optional)")
    b.add_argument("--gpu", default=None, help="Force label (tesla|2080ti); default: from model size")
    b.add_argument("--force", action="store_true", help="Overwrite existing gpu fields")
    b.set_defaults(func=cmd_backfill_gpu)

    c = sub.add_parser(
        "check-cache",
        help="Verify Overpass EX cache pickle (detect corruption before/between evals)",
    )
    c.add_argument(
        "--repair",
        action="store_true",
        help="Quarantine corrupt pickle so the next eval starts with an empty cache",
    )
    c.set_defaults(func=cmd_check_cache)

    v = sub.add_parser("viz", help="MapLibre viewer: gold vs pred on OpenFreeMap")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8765)
    v.add_argument("--no-browser", action="store_true")
    v.add_argument(
        "--backend",
        default=None,
        choices=["public", "paper", "planet"],
        help="Overpass backend for geometry (default: settings.yaml)",
    )
    v.set_defaults(func=cmd_viz)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
