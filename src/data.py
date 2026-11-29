from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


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


def _flatten_line(text: str) -> str:
    """Collapse newlines/whitespace to a single dataset line."""
    return re.sub(r"\s+", " ", (text or "").strip())


def load_extra_split(dataset_dir: Path, name: str) -> list[Example]:
    """Load ``dataset.{name}.{nl,query,bbox}``; empty list if files are missing."""
    dataset_dir = Path(dataset_dir)
    nl_path = dataset_dir / f"dataset.{name}.nl"
    q_path = dataset_dir / f"dataset.{name}.query"
    b_path = dataset_dir / f"dataset.{name}.bbox"
    if not nl_path.is_file() and not q_path.is_file() and not b_path.is_file():
        return []
    if not (nl_path.is_file() and q_path.is_file() and b_path.is_file()):
        raise ValueError(
            f"Incomplete extra split '{name}': need all of "
            f"dataset.{name}.nl / .query / .bbox"
        )

    def lines(path: Path) -> list[str]:
        return [line.rstrip("\n") for line in path.read_text(encoding="utf-8").splitlines()]

    nls = lines(nl_path)
    queries = lines(q_path)
    bboxes = lines(b_path)
    if len({len(nls), len(queries), len(bboxes)}) != 1:
        raise ValueError(f"Extra split '{name}' has mismatched file lengths")
    return [Example(i, nl, q, b) for i, (nl, q, b) in enumerate(zip(nls, queries, bboxes))]


def append_pair(
    dataset_dir: Path,
    name: str,
    nl: str,
    query: str,
    bbox: str | None = None,
    *,
    dedupe: bool = True,
) -> dict[str, Any]:
    """Append one NL/query/bbox triple to ``dataset.{name}.*``.

    Returns ``{ok, index, skipped?, reason?}``.
    """
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    nl_line = _flatten_line(nl)
    q_line = _flatten_line(query)
    b_line = _flatten_line(bbox) if bbox and str(bbox).strip() else "none"

    if not nl_line or not q_line:
        return {"ok": False, "reason": "nl and query are required"}

    existing = load_extra_split(dataset_dir, name)
    if dedupe and name == "confirmed":
        for ex in existing:
            if ex.nl == nl_line and ex.gold_query == q_line:
                return {
                    "ok": True,
                    "skipped": True,
                    "index": ex.index,
                    "reason": "duplicate",
                }

    index = len(existing)
    nl_path = dataset_dir / f"dataset.{name}.nl"
    q_path = dataset_dir / f"dataset.{name}.query"
    b_path = dataset_dir / f"dataset.{name}.bbox"

    with nl_path.open("a", encoding="utf-8") as f:
        f.write(nl_line + "\n")
    with q_path.open("a", encoding="utf-8") as f:
        f.write(q_line + "\n")
    with b_path.open("a", encoding="utf-8") as f:
        f.write(b_line + "\n")

    return {
        "ok": True,
        "skipped": False,
        "index": index,
        "name": name,
    }
