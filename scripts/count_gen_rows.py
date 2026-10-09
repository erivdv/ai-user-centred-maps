#!/usr/bin/env python3
"""Print number of generation rows in a JSON/JSONL file (stdout).

For JSON wrappers, counts unique ``index`` values when present (avoids
duplicate rows looking like a complete run).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def count(path: Path) -> int:
    if not path.exists():
        return 0
    if path.suffix == ".jsonl":
        idxs: set[int] = set()
        n = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            n += 1
            try:
                idxs.add(int(json.loads(line)["index"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                pass
        return len(idxs) if idxs else n
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return 0
    data = json.loads(text)
    if isinstance(data, list):
        idxs = {int(r["index"]) for r in data if isinstance(r, dict) and "index" in r}
        return len(idxs) if idxs else len(data)
    if isinstance(data, dict):
        rows = data.get("rows")
        if isinstance(rows, list):
            idxs = {int(r["index"]) for r in rows if isinstance(r, dict) and "index" in r}
            return len(idxs) if idxs else len(rows)
        if data.get("n") is not None:
            return int(data["n"])
    return 0


if __name__ == "__main__":
    print(count(Path(sys.argv[1])) if len(sys.argv) > 1 else 0)
