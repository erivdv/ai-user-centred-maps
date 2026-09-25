#!/usr/bin/env python3
"""Launch MapLibre UI for a custom OverpassQL query (no AI)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from viz.server import run_viz_server


def main() -> None:
    p = argparse.ArgumentParser(description="MapLibre viewer for a custom OverpassQL query")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument(
        "--query",
        default=None,
        help="Optional OverpassQL to pre-fill in the UI",
    )
    args = p.parse_args()
    run_viz_server(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        initial_query=args.query,
    )


if __name__ == "__main__":
    main()
