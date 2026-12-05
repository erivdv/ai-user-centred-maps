#!/usr/bin/env python3
"""Find missing OQS / EX scores and fill them.

Scans queries/{source}/{method}/*_{split}.json and results/{source}/{method}/.
Runs score_oqs.py and/or score_ex.py only where metrics are lacking.

Usage:
  python scripts/eval/fill_missing_scores.py --dry-run
  python scripts/eval/fill_missing_scores.py --source formalized --method zero_shot
  python scripts/eval/fill_missing_scores.py --source formalized --method all --ex-only
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import load_settings, results_dir  # noqa: E402
from src.infer import load_predictions  # noqa: E402
from src.methods import ALAN_METHODS, FT_METHODS  # noqa: E402
from src.overpass import ping_overpass  # noqa: E402

OQS_KEYS = ("chrF", "KVS", "TreeS", "OQS", "EM")


def _is_num(x: object) -> bool:
    return isinstance(x, (int, float)) and x == x  # not NaN


def _query_files(cfg: dict, source: str, method: str, split: str) -> list[Path]:
    base = cfg["queries_path"] / source / method
    if not base.is_dir():
        return []
    return sorted(
        p
        for p in base.glob(f"*_{split}.json")
        if p.is_file() and "not_pursued" not in p.parts
    )


def _result_path(cfg: dict, source: str, method: str, query_path: Path) -> Path:
    # same stem as query file: {safe_model}_{split}.json
    return results_dir(cfg, source, method) / query_path.name


def _ex_status(payload: dict | None, n_preds: int) -> str:
    """Return 'ok' | 'missing' | 'partial'."""
    if not payload:
        return "missing"
    scores = payload.get("scores") or {}
    rows = payload.get("rows") or []
    if _is_num(scores.get("EX")) and _is_num(scores.get("EXSOFT")):
        if rows:
            null_ex = sum(1 for r in rows if r.get("EX") is None)
            if null_ex == 0:
                return "ok"
            if null_ex < len(rows):
                return "partial"
            return "missing"
        return "ok"
    if rows and any(r.get("EX") is not None for r in rows):
        return "partial"
    if n_preds > 0 and not rows:
        return "missing"
    return "missing"


def _oqs_status(payload: dict | None) -> str:
    if not payload:
        return "missing"
    scores = payload.get("scores") or {}
    if all(_is_num(scores.get(k)) for k in OQS_KEYS):
        return "ok"
    rows = payload.get("rows") or []
    if rows and _is_num(rows[0].get("OQS")) and _is_num(rows[0].get("chrF")):
        return "ok"
    return "missing"


def _model_from_query(qpath: Path) -> str | None:
    preds = load_predictions(qpath)
    if preds:
        return preds[0].model
    # fallback: read wrapper
    try:
        data = json.loads(qpath.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("model"):
            return str(data["model"])
    except (OSError, json.JSONDecodeError):
        pass
    return None


def _load_result(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _run(cmd: list[str], dry_run: bool) -> int:
    print("$ " + " ".join(cmd), flush=True)
    if dry_run:
        return 0
    return subprocess.call(cmd, cwd=str(ROOT))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="formalized", choices=["formalized", "generations"])
    p.add_argument(
        "--method",
        default="zero_shot",
        help="one method name, 'all' (ICL+FT), or 'ft' (finetuned_lora*)",
    )
    p.add_argument("--split", default=None, choices=["dev", "test"])
    p.add_argument("--dry-run", action="store_true", help="only list what would run")
    p.add_argument("--ex-only", action="store_true", help="skip OQS; only fill EX/EXSOFT")
    p.add_argument("--oqs-only", action="store_true", help="skip EX; only fill OQS metrics")
    p.add_argument(
        "--refill-partial",
        action="store_true",
        help="also re-run EX when some rows have EX and some are null",
    )
    args = p.parse_args()

    cfg = load_settings()
    split = args.split or str(cfg.get("default_split", "dev"))
    if args.method == "all":
        methods = list(ALAN_METHODS) + list(FT_METHODS)
    elif args.method == "ft":
        methods = list(FT_METHODS)
    else:
        methods = [args.method]

    jobs: list[tuple[str, str, str, Path]] = []  # (kind, method, model, qpath)

    for method in methods:
        for qpath in _query_files(cfg, args.source, method, split):
            preds = load_predictions(qpath)
            if not preds:
                print(f"SKIP empty query file: {qpath}", flush=True)
                continue
            model = preds[0].model
            rpath = _result_path(cfg, args.source, method, qpath)
            payload = _load_result(rpath)
            oqs = _oqs_status(payload)
            ex = _ex_status(payload, len(preds))

            need_oqs = (not args.ex_only) and oqs != "ok"
            need_ex = (not args.oqs_only) and (
                ex == "missing" or (ex == "partial" and args.refill_partial)
            )

            status = f"oqs={oqs} ex={ex}"
            if not need_oqs and not need_ex:
                note = ""
                if ex == "partial" and not args.refill_partial:
                    note = "  (EX partial; pass --refill-partial to resume)"
                print(f"OK  [{method}] {model}  ({status}){note}", flush=True)
                continue
            print(f"NEED [{method}] {model}  ({status})  <- {qpath.name}", flush=True)
            if need_oqs:
                jobs.append(("oqs", method, model, qpath))
            if need_ex:
                jobs.append(("ex", method, model, qpath))

    if not jobs:
        print("Nothing to do.", flush=True)
        return

    print(f"\n{len(jobs)} job(s) queued" + (" [dry-run]" if args.dry_run else ""), flush=True)

    need_overpass = any(k == "ex" for k, *_ in jobs)
    if need_overpass and not args.dry_run:
        url = (cfg.get("overpass") or {}).get("interpreter_url") or ""
        ok, detail = ping_overpass(url, timeout=15.0)
        if not ok:
            print(
                f"ERROR: Overpass not healthy at {url} ({detail}). "
                "Start docker compose, then re-run.",
                file=sys.stderr,
            )
            raise SystemExit(2)

    py = sys.executable
    failed = 0
    for kind, method, model, qpath in jobs:
        if kind == "oqs":
            rc = _run(
                [
                    py,
                    str(ROOT / "scripts" / "score_oqs.py"),
                    "--model",
                    model,
                    "--method",
                    method,
                    "--source",
                    args.source,
                    "--split",
                    split,
                ],
                args.dry_run,
            )
        else:
            rc = _run(
                [
                    py,
                    str(ROOT / "scripts" / "score_ex.py"),
                    "--model",
                    model,
                    "--method",
                    method,
                    "--source",
                    args.source,
                    "--split",
                    split,
                ],
                args.dry_run,
            )
        if rc != 0:
            failed += 1
            print(f"FAILED rc={rc}: {kind} {method} {model}", file=sys.stderr, flush=True)

    if failed:
        raise SystemExit(1)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
