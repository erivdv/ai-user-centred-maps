#!/usr/bin/env python3
"""Build OverpassNL SFT JSONL for LLaMA-Factory QLoRA.

Writes:
  data/sft/llm_train.jsonl               — instruction chat rows
  data/sft/llm_train_sharegpt.jsonl      — ShareGPT conversations (LLaMA-Factory)
  data/sft/dataset_info.json             — copied from ft/llama_factory/

Usage:
  python scripts/build_overpass_sft_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_settings

ZERO_SHOT_PREFIX = (
    "The OverpassQL language allows one to formulate questions to the OpenStreetMap database.\n\n"
    "Input: {nl}\n"
    "Overpass Query:\n"
)


def _read_pairs(dataset_dir: Path, split: str = "train") -> list[tuple[str, str]]:
    nls = (dataset_dir / f"dataset.{split}.nl").read_text(encoding="utf-8").splitlines()
    qs = (dataset_dir / f"dataset.{split}.query").read_text(encoding="utf-8").splitlines()
    if len(nls) != len(qs):
        raise ValueError(f"Mismatched {split} nl/query lengths: {len(nls)} vs {len(qs)}")
    return list(zip(nls, qs))


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default="train", choices=["train", "dev", "test"])
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: <repo>/data/sft",
    )
    args = p.parse_args()

    cfg = load_settings()
    dataset_dir = Path(cfg["dataset_path"])
    out_dir = args.out_dir or (ROOT / "data" / "sft")
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = _read_pairs(dataset_dir, args.split)

    llm_rows = []
    sharegpt_rows = []
    for nl, q in pairs:
        prompt = ZERO_SHOT_PREFIX.format(nl=nl)
        llm_rows.append(
            {
                "instruction": prompt.rstrip("\n"),
                "input": "",
                "output": q,
            }
        )
        sharegpt_rows.append(
            {
                "conversations": [
                    {"from": "human", "value": prompt.rstrip("\n")},
                    {"from": "gpt", "value": q},
                ]
            }
        )

    if args.split == "train":
        paths = {
            "llm_train.jsonl": llm_rows,
            "llm_train_sharegpt.jsonl": sharegpt_rows,
        }
    else:
        stem = args.split
        paths = {
            f"llm_{stem}.jsonl": llm_rows,
            f"llm_{stem}_sharegpt.jsonl": sharegpt_rows,
        }

    for name, rows in paths.items():
        path = out_dir / name
        _write_jsonl(path, rows)
        print(f"Wrote {len(rows):5d} -> {path.relative_to(ROOT)}")

    info_src = ROOT / "ft" / "llama_factory" / "dataset_info.json"
    if info_src.is_file():
        info_dst = out_dir / "dataset_info.json"
        info_dst.write_text(info_src.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"Copied dataset_info.json -> {info_dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
