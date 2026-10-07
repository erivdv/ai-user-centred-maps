#!/usr/bin/env python3
"""Print number of generation rows in a JSON/JSONL file (stdout)."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def count(path: Path) -> int:
    if not path.exists():
        return 0
    if path.suffix == ".jsonl":
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return 0
    data = json.loads(text)
    if isinstance(data, list):
        return len(data)
    if isinstance(data, dict):
        rows = data.get("rows")
        if isinstance(rows, list):
            return len(rows)
        if data.get("n") is not None:
            return int(data["n"])
    return 0


if __name__ == "__main__":
    print(count(Path(sys.argv[1])) if len(sys.argv) > 1 else 0)
