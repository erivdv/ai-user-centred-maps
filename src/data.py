from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Example:
    index: int
    nl: str
    gold_query: str
    bbox: str


def load_split(dataset_dir: Path, split: str) -> list[Example]:
    def lines(name: str) -> list[str]:
        with (dataset_dir / name).open(encoding="utf-8") as f:
            return [line.rstrip("\n") for line in f]

    nls = lines(f"dataset.{split}.nl")
    queries = lines(f"dataset.{split}.query")
    bboxes = lines(f"dataset.{split}.bbox")

    if len({len(nls), len(queries), len(bboxes)}) != 1:
        raise ValueError(f"Split '{split}' has mismatched file lengths")

    return [Example(i, nl, q, b) for i, (nl, q, b) in enumerate(zip(nls, queries, bboxes))]
