#!/usr/bin/env python3
"""Launch MapLibre UI for a custom OverpassQL query (no AI)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from viz.server import run_viz_server


def main() -> None:
    run_viz_server(host="127.0.0.1", port=8765, open_browser=True)


if __name__ == "__main__":
    main()
