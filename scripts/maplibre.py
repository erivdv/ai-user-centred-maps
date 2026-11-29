#!/usr/bin/env python3
"""Launch MapLibre UI: NL → OverpassQL (Ollama / HF+LoRA) → map."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from viz.server import run_viz_server


def main() -> None:
    p = argparse.ArgumentParser(description="Launch MapLibre UI for OverpassQL")
    p.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 for LAN)")
    p.add_argument("--port", type=int, default=4110)
    p.add_argument(
        "--open-browser",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Open the UI in a browser (default: yes; use --no-open-browser to skip)",
    )
    args = p.parse_args()
    run_viz_server(host=args.host, port=args.port, open_browser=args.open_browser)


if __name__ == "__main__":
    main()
