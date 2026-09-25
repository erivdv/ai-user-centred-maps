#!/usr/bin/env python3
"""Formalize generation preds → queries/formalized/{method}/"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (
    formalized_json_path,
    generation_json_path,
    generations_dir,
    load_settings,
    safe_model_name,
)
from src.data import load_split
from src.formalize import formalize_query
from src.infer import load_predictions, prediction_to_generation


def _resolve_inputs(cfg: dict, args: argparse.Namespace) -> list[Path]:
    gen_dir = generations_dir(cfg, args.method)
    if args.input:
        return [Path(args.input)]
    if args.model:
        p = generation_json_path(cfg, args.model, args.split, method=args.method)
        return [p]
    return sorted(
        p
        for p in gen_dir.glob(f"*_{args.split}.json")
        if p.is_file() and "not_pursued" not in p.parts
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Formalize predicted OverpassQL queries")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--model", default=None)
    p.add_argument("--method", default="zero_shot")
    p.add_argument("--input", default=None, help="Path to a generations JSON/JSONL file")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Hardcode [timeout:N] (default: settings formalize.timeout_seconds)",
    )
    args = p.parse_args()

    cfg = load_settings()
    timeout = int(
        args.timeout
        if args.timeout is not None
        else cfg.get("formalize", {}).get("timeout_seconds", 25)
    )
    examples = {ex.index: ex for ex in load_split(cfg["dataset_path"], args.split)}
    files = _resolve_inputs(cfg, args)
    if not files:
        sys.exit(f"No generation files found for method={args.method} split={args.split}")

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
        n_changed = 0
        out_rows: list[dict] = []

        for pred in tqdm(preds, desc=f"formalize [{safe_model_name(model)}]"):
            ex = examples.get(pred.index)
            fr = formalize_query(
                pred.pred_query,
                timeout=timeout,
                nominatim_heuristics=True,
                bbox=(ex.bbox if ex else pred.bbox),
                nl=(ex.nl if ex else pred.nl),
            )
            if fr.changed:
                n_changed += 1

            row = prediction_to_generation(pred)
            row["pred_query_raw"] = pred.pred_query
            row["pred_query"] = fr.query
            row["formalize_ops"] = fr.ops
            row["formalize_changed"] = fr.changed
            out_rows.append(row)

        dest = formalized_json_path(cfg, model, args.split, method=args.method)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(out_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved: {dest} (changed={n_changed}/{len(out_rows)})")


if __name__ == "__main__":
    main()
