#!/usr/bin/env python3
"""Compute EX/EXSOFT via paper Overpass and merge into an existing results summary."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (
    formalized_dir,
    formalized_json_path,
    generation_json_path,
    generations_dir,
    load_settings,
    summary_json_path,
)
from src.evaluate import load_summary_payload, merge_execution_scores, save_summary, score_execution_only
from src.infer import load_predictions
from src.overpass import OverpassServices, ping_overpass


def _inputs(cfg: dict, args: argparse.Namespace) -> list[Path]:
    if args.source == "formalized":
        base = formalized_dir(cfg, args.method)
        if args.model:
            return [formalized_json_path(cfg, args.model, args.split, method=args.method)]
    else:
        base = generations_dir(cfg, args.method)
        if args.model:
            return [generation_json_path(cfg, args.model, args.split, method=args.method)]
    return sorted(
        p
        for p in base.glob(f"*_{args.split}.json")
        if p.is_file() and "not_pursued" not in p.parts
    )


def _score_one(
    *,
    cfg: dict,
    qpath: Path,
    results_path: Path,
    split: str,
    model_hint: str | None,
    limit: int | None,
    services,
    url: str,
    abort_after: int,
    health_every: int,
) -> None:
    if not qpath.exists():
        alt = qpath.with_suffix(".jsonl")
        if alt.exists():
            qpath = alt
        else:
            print(f"SKIP missing: {qpath}", file=sys.stderr)
            return

    preds = load_predictions(qpath)
    if limit is not None:
        preds = preds[:limit]
    if not preds:
        print(f"SKIP empty: {qpath}", file=sys.stderr)
        return

    model = model_hint or preds[0].model
    existing = load_summary_payload(results_path)

    exec_by_index: dict[int, dict] = {}
    bar = tqdm(preds, desc=f"EX [{model}]", unit="q", dynamic_ncols=True, file=sys.stderr)
    n_ex = 0
    sum_exsoft = 0.0
    consecutive_transport = 0

    for i, pred in enumerate(bar, start=1):
        if health_every > 0 and i > 1 and (i - 1) % health_every == 0:
            ok, detail = ping_overpass(url, timeout=10.0)
            if not ok:
                print(
                    f"\nERROR: Overpass died mid-eval at {i - 1}/{len(preds)} ({detail}). "
                    "Summary NOT saved.",
                    file=sys.stderr,
                )
                services.save_caches()
                raise SystemExit(2)

        ex = score_execution_only(pred, services)
        exec_by_index[pred.index] = ex
        if ex.get("transport_error"):
            consecutive_transport += 1
        else:
            consecutive_transport = 0

        n_ex += int(ex["EX"])
        sum_exsoft += float(ex["EXSOFT"])
        bar.set_postfix(
            EX=f"{100.0 * n_ex / i:.1f}%",
            EXSOFT=f"{100.0 * sum_exsoft / i:.1f}%",
            refresh=False,
        )

        if abort_after > 0 and consecutive_transport >= abort_after:
            print(
                f"\nERROR: {consecutive_transport} consecutive Overpass transport failures "
                f"at {i}/{len(preds)}. Summary NOT saved.",
                file=sys.stderr,
            )
            services.save_caches()
            raise SystemExit(2)

    payload = merge_execution_scores(preds, exec_by_index, existing)
    if not payload.get("model"):
        payload["model"] = model
    if not payload.get("split"):
        payload["split"] = split

    save_summary(results_path, payload)
    print(f"Saved: {results_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Score EX/EXSOFT (paper Overpass) and merge into summary")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--model", default=None, help="One model only (default: all for --source/--method)")
    p.add_argument("--method", default="zero_shot")
    p.add_argument(
        "--source",
        default="generations",
        choices=["generations", "formalized"],
    )
    p.add_argument(
        "--results",
        default=None,
        help="Path to existing OQS summary JSON (only with --model)",
    )
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    if args.results and not args.model:
        sys.exit("--results requires --model")

    cfg = load_settings()
    ov = cfg.get("overpass") or {}
    url = ov.get("interpreter_url") or ""
    ok, detail = ping_overpass(url, timeout=15.0)
    if not ok:
        print(f"ERROR: Overpass not healthy at {url} ({detail})", file=sys.stderr)
        print("Start with: docker compose up -d", file=sys.stderr)
        raise SystemExit(2)

    files = _inputs(cfg, args)
    if not files:
        sys.exit(f"No {args.source} files for method={args.method} split={args.split}")

    abort_after = int(ov.get("transport_fail_abort_after", 3))
    health_every = int(ov.get("health_check_every", 25))
    services = OverpassServices(cfg)

    for qpath in files:
        preds_probe = load_predictions(qpath) if qpath.exists() else []
        model = args.model or (preds_probe[0].model if preds_probe else None)
        if not model:
            print(f"SKIP cannot resolve model: {qpath}", file=sys.stderr)
            continue
        results_path = Path(args.results) if args.results else summary_json_path(
            cfg, model, args.split, source=args.source, method=args.method
        )
        _score_one(
            cfg=cfg,
            qpath=qpath,
            results_path=results_path,
            split=args.split,
            model_hint=model,
            limit=args.limit,
            services=services,
            url=url,
            abort_after=abort_after,
            health_every=health_every,
        )

    services.save_caches()


if __name__ == "__main__":
    main()
