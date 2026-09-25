#!/usr/bin/env python3
"""Compute OQS scores (chrF, KVS, TreeS, OQS, EM) → results/{source}/{method}/"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (
    formalized_dir,
    formalized_json_path,
    generation_json_path,
    generations_dir,
    load_settings,
    summary_json_path,
)
from src.evaluate import (
    Scores,
    build_summary_payload,
    mean_scores,
    save_summary,
    score_prediction,
)
from src.infer import load_predictions, majority_gpu
from src.overpass import OverpassServices


def _inputs(cfg: dict, args: argparse.Namespace) -> list[Path]:
    if args.input:
        return [Path(args.input)]
    if args.source == "formalized":
        base = formalized_dir(cfg, args.method)
        if args.model:
            return [formalized_json_path(cfg, args.model, args.split, method=args.method)]
    else:
        base = generations_dir(cfg, args.method)
        if args.model:
            return [generation_json_path(cfg, args.model, args.split, method=args.method)]
    return sorted(
        p
        for p in base.glob(f"*_{args.split}.json")
        if p.is_file() and "not_pursued" not in p.parts
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Score OQS metrics (chrF, KVS, TreeS, OQS, EM)")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--model", default=None)
    p.add_argument("--method", default="zero_shot")
    p.add_argument(
        "--source",
        default="generations",
        choices=["generations", "formalized"],
        help="Which query folder to score",
    )
    p.add_argument("--input", default=None)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    cfg = load_settings()
    files = _inputs(cfg, args)
    if not files:
        sys.exit(f"No {args.source} files for method={args.method} split={args.split}")

    services = OverpassServices(cfg)

    for src in files:
        if not src.exists():
            print(f"SKIP missing: {src}")
            continue
        preds = load_predictions(src)
        if args.limit is not None:
            preds = preds[: args.limit]
        if not preds:
            print(f"SKIP empty: {src}")
            continue

        model = preds[0].model
        rows: list[dict] = []
        scores_list: list[Scores] = []

        for pred in tqdm(preds, desc=f"oqs [{model}]"):
            s = score_prediction(pred, services, run_execution=False)
            scores_list.append(s)
            row = {
                "index": pred.index,
                "nl": pred.nl,
                "gold_query": pred.gold_query,
                "raw_output": pred.raw_output,
                "pred_query": pred.pred_query,
                "bbox": pred.bbox,
                "inference_seconds": pred.inference_seconds,
                **s.to_dict(include_execution=False),
            }
            rows.append(row)

        times = [p.inference_seconds for p in preds if p.inference_seconds is not None]
        score_means = mean_scores(scores_list, include_execution=False)
        errors = int(sum(1 for r in scores_list if r.error))
        payload = build_summary_payload(
            model=model,
            split=args.split,
            gpu=majority_gpu(preds),
            mean_inference_seconds=float(np.mean(times)) if times else None,
            errors=errors,
            scores=score_means,
            rows=rows,
        )
        out = summary_json_path(
            cfg, model, args.split, source=args.source, method=args.method
        )
        save_summary(out, payload)
        print(f"Saved: {out}")

    services.save_caches()


if __name__ == "__main__":
    main()
