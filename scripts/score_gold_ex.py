#!/usr/bin/env python3
"""Run each gold query against itself and report EX / EXSOFT.

A finished gold query that returns the same element set on both sides scores
EX = 1 and EXSOFT = 1. Use this once to see whether the local Overpass setup
can reach 100% before scoring model predictions.

The prediction side is the gold query, so each distinct query is executed once
and the second lookup is the cache. Rows already stored in the output file are
skipped, so repeating the command continues an interrupted run.

Usage:
  python scripts/score_gold_ex.py
  python scripts/score_gold_ex.py --split dev
  python scripts/score_gold_ex.py --split all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_settings  # noqa: E402
from src.data import load_split  # noqa: E402
from src.evaluate import dumps_summary  # noqa: E402
from src.overpass import OverpassServices, ping_overpass  # noqa: E402


def _out_path(cfg: dict, split: str) -> Path:
    return cfg["results_path"] / "gold_ex" / f"{split}.json"


def _miss_path(cfg: dict, split: str) -> Path:
    return cfg["results_path"] / "gold_ex" / f"{split}_not_ex.json"


def _load_rows(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    rows = payload.get("rows") or []
    return {int(r["index"]): r for r in rows if isinstance(r, dict) and "index" in r}


def _detail(value: object) -> str:
    if isinstance(value, dict):
        return ",".join(f"{k}={v}" for k, v in value.items())
    return str(value)


def _reason(ex: dict) -> str | None:
    """Why this gold-vs-gold pair did not score EX = 1. None when it did."""
    if int(ex.get("EX") or 0) == 1:
        return None
    if ex.get("ref_error"):
        return f"prepare_gold:{_detail(ex['ref_error'])}"
    if ex.get("out_error"):
        return f"prepare_pred:{_detail(ex['out_error'])}"
    if ex.get("transport_error"):
        parts = []
        if isinstance(ex.get("ref_results"), str):
            parts.append(f"gold={ex['ref_results']}")
        if isinstance(ex.get("out_results"), str):
            parts.append(f"pred={ex['out_results']}")
        return "transport:" + ",".join(parts) if parts else "transport"
    if isinstance(ex.get("ref_results"), str):
        return f"gold:{ex['ref_results']}"
    if isinstance(ex.get("out_results"), str):
        return f"pred:{ex['out_results']}"
    if ex.get("ref_partial") or ex.get("out_partial"):
        sides = []
        if ex.get("ref_partial"):
            sides.append("gold")
        if ex.get("out_partial"):
            sides.append("pred")
        return "partial_timeout:" + "+".join(sides)
    if ex.get("ref_num") == 0 or ex.get("out_num") == 0:
        return "empty_result"
    return "mismatch"


def _reason_counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        reason = row.get("reason")
        if not reason:
            continue
        counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _time_section(rows: list[dict], ov: dict) -> dict:
    vals = [float(r["seconds"]) for r in rows if isinstance(r.get("seconds"), (int, float))]
    if vals:
        stats: dict = {
            "n": len(vals),
            "min": round(min(vals), 3),
            "mean": round(sum(vals) / len(vals), 3),
            "max": round(max(vals), 3),
        }
    else:
        stats = {"n": 0, "min": None, "mean": None, "max": None}
    stats["timeout_seconds"] = int(ov.get("timeout_seconds", 180))
    stats["http_timeout_seconds"] = int(ov.get("http_timeout_seconds", 210))
    return stats


def _summarize(split: str, rows: list[dict], ov: dict) -> dict:
    n = len(rows)
    ex_mean = 100.0 * sum(int(r["EX"]) for r in rows) / n if n else None
    soft_mean = 100.0 * sum(float(r["EXSOFT"]) for r in rows) / n if n else None
    misses = [r for r in rows if int(r["EX"]) != 1]
    return {
        "split": split,
        "n": n,
        "scores": {"EX": ex_mean, "EXSOFT": soft_mean},
        "time": _time_section(rows, ov),
        "n_perfect": n - len(misses),
        "n_ex_not_1": len(misses),
        "reasons": _reason_counts(rows),
        "rows": rows,
    }


def _miss_payload(split: str, rows: list[dict]) -> dict:
    misses = [r for r in rows if int(r["EX"]) != 1]
    return {
        "split": split,
        "n": len(rows),
        "n_ex_not_1": len(misses),
        "reasons": _reason_counts(rows),
        "rows": misses,
    }


def _save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_summary(payload), encoding="utf-8")


def _checkpoint(cfg: dict, split: str, rows: list[dict]) -> None:
    ov = cfg.get("overpass") or {}
    _save(_out_path(cfg, split), _summarize(split, rows, ov))
    _save(_miss_path(cfg, split), _miss_payload(split, rows))


def _score_split(cfg: dict, split: str, services: OverpassServices, url: str) -> dict:
    ov = cfg.get("overpass") or {}
    abort_after = int(ov.get("transport_fail_abort_after", 3))
    health_every = int(ov.get("health_check_every", 25))
    examples = load_split(cfg["dataset_path"], split)
    path = _out_path(cfg, split)
    rows_by_index = _load_rows(path)
    done = {i for i, row in rows_by_index.items() if row.get("EX") == 1}
    consecutive_transport = 0

    pending = [ex for ex in examples if ex.index not in done]
    print(f"{split}: {len(done)} already EX=1, {len(pending)} to run", flush=True)

    bar = tqdm(pending, desc=f"gold EX [{split}]", unit="q", dynamic_ncols=True)
    for n_done, ex in enumerate(bar, start=1):
        if health_every > 0 and n_done > 1 and (n_done - 1) % health_every == 0:
            ok, detail = ping_overpass(url, timeout=10.0)
            if not ok:
                _checkpoint(cfg, split, [rows_by_index[i] for i in sorted(rows_by_index)])
                services.save_caches()
                raise SystemExit(f"ERROR: Overpass died at {split} index {ex.index} ({detail}). Partial summary saved.")

        t0 = time.perf_counter()
        scored = services.execute_pair(
            ex.gold_query, ex.gold_query, ex.bbox, skip_unbounded=False
        )
        seconds = round(time.perf_counter() - t0, 3)
        reason = _reason(scored)
        if scored.get("transport_error"):
            consecutive_transport += 1
        else:
            consecutive_transport = 0

        rows_by_index[ex.index] = {
            "index": ex.index,
            "nl": ex.nl,
            "gold_query": ex.gold_query,
            "EX": int(scored["EX"]),
            "EXSOFT": float(scored["EXSOFT"]),
            "error": bool(scored["error"]),
            "reason": reason,
            "seconds": seconds,
            "ref_num": scored.get("ref_num"),
            "out_num": scored.get("out_num"),
        }
        finished = [rows_by_index[i] for i in sorted(rows_by_index)]
        ex_mean = 100.0 * sum(r["EX"] for r in finished) / len(finished)
        soft_mean = 100.0 * sum(r["EXSOFT"] for r in finished) / len(finished)
        bar.set_postfix(
            last=f"{int(scored['EX'])}/{float(scored['EXSOFT']):.2f}",
            sec=f"{seconds:.1f}",
            mean=f"{ex_mean:.1f}/{soft_mean:.1f}",
            why=reason or "ok",
            refresh=False,
        )

        if n_done % 25 == 0:
            _checkpoint(cfg, split, finished)

        if abort_after > 0 and consecutive_transport >= abort_after:
            _checkpoint(cfg, split, finished)
            services.save_caches()
            raise SystemExit(
                f"ERROR: {consecutive_transport} consecutive Overpass transport failures "
                f"at {split} index {ex.index}. Partial summary saved."
            )

    finished = [rows_by_index[i] for i in sorted(rows_by_index)]
    payload = _summarize(split, finished, ov)
    _checkpoint(cfg, split, finished)
    services.save_caches()
    return payload


def _print_payload(payload: dict) -> None:
    scores = payload["scores"]
    n = payload["n"]
    perfect = payload["n_perfect"]
    print(
        f"{payload['split']}: n={n}  EX={scores['EX']:.2f}  EXSOFT={scores['EXSOFT']:.2f}  "
        f"perfect={perfect}/{n}  EX!=1={payload['n_ex_not_1']}"
    )
    timing = payload.get("time") or {}
    if timing.get("n"):
        print(
            f"  time seconds  min={timing['min']}  mean={timing['mean']}  max={timing['max']}  "
            f"(query timeout {timing['timeout_seconds']}s, HTTP {timing['http_timeout_seconds']}s)"
        )
    for reason, count in (payload.get("reasons") or {}).items():
        print(f"  {count:4d}  {reason}")
    if n and perfect == n:
        print(f"{payload['split']}: gold reaches 100% EX")
    else:
        print(f"{payload['split']}: gold does not reach 100% EX")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--split",
        default=None,
        choices=["dev", "test", "train", "all"],
        help="Dataset split (default: settings default_split). 'all' runs train, dev, and test.",
    )
    args = p.parse_args()

    cfg = load_settings()
    ov = cfg.get("overpass") or {}
    url = ov.get("interpreter_url") or ""
    ok, detail = ping_overpass(url, timeout=15.0)
    if not ok:
        print(f"ERROR: Overpass not healthy at {url} ({detail})", file=sys.stderr)
        print("Start with: docker compose up -d", file=sys.stderr)
        raise SystemExit(2)

    chosen = args.split or str(cfg.get("default_split", "dev"))
    splits = ["train", "dev", "test"] if chosen == "all" else [chosen]
    services = OverpassServices(cfg)
    try:
        for split in splits:
            payload = _score_split(cfg, split, services, url)
            _print_payload(payload)
            print(f"Saved: {_out_path(cfg, split)}")
            print(f"Misses: {_miss_path(cfg, split)}")
    finally:
        services.save_caches()


if __name__ == "__main__":
    main()
