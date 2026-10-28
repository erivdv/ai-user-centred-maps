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
    load_summary_payload,
    mean_scores,
    merge_oqs_into_existing,
    save_summary,
    score_query_pair,
)
from src.infer import load_predictions, majority_gpu
from src.overpass import OverpassXMLConverter


def _inputs(cfg: dict, args: argparse.Namespace, split: str) -> list[Path]:
    if args.source == "formalized":
        base = formalized_dir(cfg, args.method)
        if args.model:
            return [formalized_json_path(cfg, args.model, split, method=args.method)]
    else:
        base = generations_dir(cfg, args.method)
        if args.model:
            return [generation_json_path(cfg, args.model, split, method=args.method)]
    return sorted(
        p
        for p in base.glob(f"*_{split}.json")
        if p.is_file() and "not_pursued" not in p.parts
    )


def _oqs_complete(path: Path, n_preds: int) -> bool:
    """True if summary exists with OQS mean and one row per prediction."""
    if not path.is_file() or n_preds <= 0:
        return False
    try:
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    scores = data.get("scores") or {}
    rows = data.get("rows") or []
    return scores.get("OQS") is not None and len(rows) >= n_preds


def main() -> None:
    p = argparse.ArgumentParser(description="Score OQS metrics (chrF, KVS, TreeS, OQS, EM)")
    p.add_argument("--model", default=None)
    p.add_argument("--method", default="zero_shot")
    p.add_argument("--split", default=None, choices=["dev", "test"], help="Default: settings default_split")
    p.add_argument(
        "--source",
        default="generations",
        choices=["generations", "formalized"],
        help="Which query folder to score",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip models that already have a complete OQS summary",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Score only the first N predictions (smoke test)",
    )
    p.add_argument(
        "--cache-only",
        action="store_true",
        help=(
            "Never call the convert HTTP API; use cache/xml_converter_cache.json only. "
            "Cache misses → KVS/TreeS error for that row (chrF/EM still computed)."
        ),
    )
    args = p.parse_args()

    cfg = load_settings()
    split = args.split or str(cfg.get("default_split", "dev"))
    files = _inputs(cfg, args, split)
    if not files:
        sys.exit(f"No {args.source} files for method={args.method} split={split}")

    # OQS = chrF + EM (strings) + KVS/TreeS (QL→XML). No interpreter / Nominatim.
    convert_url = cfg["overpass"]["convert_url"]
    cache_only = bool(args.cache_only)
    print(f"OQS convert: {'CACHE ONLY (no network)' if cache_only else convert_url}")
    converter = OverpassXMLConverter(
        convert_url, Path(cfg["cache_path"]), cache_only=cache_only
    )
    print(f"Convert cache entries: {len(converter.cache)}")
    if cache_only and not converter.cache:
        print(
            "WARN: empty xml_converter_cache.json — KVS/TreeS will fail every row. "
            "Copy cache/xml_converter_cache.json from Cyto first.",
            file=sys.stderr,
        )

    for src in files:
        if not src.exists():
            print(f"SKIP missing: {src}")
            continue
        preds = load_predictions(src)
        if not preds:
            print(f"SKIP empty: {src}")
            continue

        model = preds[0].model
        out = summary_json_path(
            cfg, model, split, source=args.source, method=args.method
        )
        if args.skip_existing and args.limit is None and _oqs_complete(out, len(preds)):
            print(f"SKIP existing OQS ({len(preds)}): {model} -> {out}")
            continue

        rows: list[dict] = []
        scores_list: list[Scores] = []
        work = preds if args.limit is None else preds[: max(0, args.limit)]

        for pred in tqdm(work, desc=f"oqs [{model}]"):
            s = score_query_pair(pred.pred_query, pred.gold_query, converter)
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

        if args.limit is not None:
            print(
                f"SMOKE: scored {len(work)}/{len(preds)} for {model} "
                f"(not saving full summary)"
            )
            continue

        times = [p.inference_seconds for p in preds if p.inference_seconds is not None]
        score_means = mean_scores(scores_list, include_execution=False)
        errors = int(sum(1 for r in scores_list if r.error))
        existing = load_summary_payload(out)
        payload = merge_oqs_into_existing(
            model=model,
            split=split,
            gpu=majority_gpu(preds),
            mean_inference_seconds=float(np.mean(times)) if times else None,
            errors=errors,
            oqs_rows=rows,
            oqs_means=score_means,
            existing=existing,
        )
        save_summary(out, payload)
        print(f"Saved: {out}")

    converter.save_cache()


if __name__ == "__main__":
    main()
