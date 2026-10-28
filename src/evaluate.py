from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sacrebleu import CHRF as ChrFMetric

from .config import OQS_KEYS, SCORE_KEYS
from .infer import Prediction
from .overpass import OverpassServices

_chrf_scorer = ChrFMetric(
    ChrFMetric.CHAR_ORDER,
    ChrFMetric.WORD_ORDER,
    ChrFMetric.BETA,
    lowercase=False,
    whitespace=False,
    eps_smoothing=False,
)


def _nan() -> float:
    return float("nan")


@dataclass
class Scores:
    chrF: float
    KVS: float
    TreeS: float
    OQS: float
    EM: float
    error: bool
    EX: float | None = None
    EXSOFT: float | None = None

    def to_dict(self, *, include_execution: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "chrF": self.chrF,
            "KVS": self.KVS,
            "TreeS": self.TreeS,
            "OQS": self.OQS,
            "EM": self.EM,
            "error": self.error,
        }
        if include_execution:
            out["EX"] = self.EX if self.EX is not None else None
            out["EXSOFT"] = self.EXSOFT if self.EXSOFT is not None else None
        else:
            out["EX"] = None
            out["EXSOFT"] = None
        return out


def _normalize(query: str) -> str:
    query = re.sub(r"out:[a-z]+", "out:json", query)
    query = re.sub(r"timeout:\d+", "timeout:300", query)
    return re.sub(r"\s+", "", query)


def _exact_match(pred: str, gold: str) -> float:
    return float(_normalize(pred) == _normalize(gold))


def _chrf(pred: str, gold: str) -> float:
    if not pred and not gold:
        return 1.0
    return _chrf_scorer.corpus_score([pred], [[gold]]).score / 100.0


def score_query_pair(pred: str, gold: str, converter: Any) -> Scores:
    """OQS metrics only — needs XML converter (not interpreter / Nominatim)."""
    em = _exact_match(pred, gold)
    chrf = _chrf(pred, gold)
    try:
        from .overpass import get_key_value_overlap_score, get_overpass_xml, get_xml_overlap_score

        ref_xml = get_overpass_xml(gold, converter)
        out_xml = get_overpass_xml(pred, converter)
        kvs = get_key_value_overlap_score(ref_xml, out_xml)
        trees = get_xml_overlap_score(ref_xml, out_xml)
        err = False
    except Exception:
        kvs, trees, err = 0.0, 0.0, True

    oqs = float(np.mean([chrf, kvs, trees]))
    return Scores(chrF=chrf, KVS=kvs, TreeS=trees, OQS=oqs, EM=em, error=err)


def score_prediction(
    pred: Prediction, services: OverpassServices, run_execution: bool = False
) -> Scores:
    s = score_query_pair(pred.pred_query, pred.gold_query, services.converter)
    if not run_execution or not pred.gold_query:
        return s

    ex = services.execute_pair(pred.gold_query, pred.pred_query, pred.bbox)
    s.error = s.error or ex["error"]
    s.EX = int(ex["EX"])
    s.EXSOFT = float(ex["EXSOFT"])
    return s


def score_execution_only(pred: Prediction, services: OverpassServices) -> dict[str, Any]:
    if not pred.gold_query:
        return {"EX": 0, "EXSOFT": 0.0, "error": False, "transport_error": False}
    ex = services.execute_pair(pred.gold_query, pred.pred_query, pred.bbox)
    return {
        "EX": int(ex["EX"]),
        "EXSOFT": float(ex["EXSOFT"]),
        "error": bool(ex["error"]),
        "transport_error": bool(ex.get("transport_error")),
    }


def _mean_or_none(values: list[float | None], scale: float = 100.0) -> float | None:
    valid = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not valid:
        return None
    return float(np.mean(valid)) * scale


def mean_scores(
    rows: list[Scores],
    *,
    include_execution: bool = False,
) -> dict[str, Any]:
    if not rows:
        return {k: None for k in SCORE_KEYS}

    scores: dict[str, Any] = {
        "chrF": float(np.mean([r.chrF for r in rows]) * 100),
        "KVS": float(np.mean([r.KVS for r in rows]) * 100),
        "TreeS": float(np.mean([r.TreeS for r in rows]) * 100),
        "OQS": float(np.mean([r.OQS for r in rows]) * 100),
        "EM": float(np.mean([r.EM for r in rows]) * 100),
        "EX": _mean_or_none([r.EX for r in rows]) if include_execution else None,
        "EXSOFT": _mean_or_none([r.EXSOFT for r in rows]) if include_execution else None,
    }
    return scores


def ordered_score_dict(raw: dict[str, Any] | None = None) -> dict[str, Any]:
    raw = raw or {}
    out: dict[str, Any] = {}
    for k in SCORE_KEYS:
        v = raw.get(k, None)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            out[k] = None
        else:
            out[k] = v
    return out


def build_summary_payload(
    *,
    model: str,
    split: str,
    gpu: str | None,
    mean_inference_seconds: float | None,
    errors: int,
    scores: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "model": model,
        "split": split,
        "gpu": gpu,
        "mean_inference_seconds": (
            round(float(mean_inference_seconds), 2) if mean_inference_seconds is not None else None
        ),
        "errors": int(errors),
        "scores": ordered_score_dict(scores),
        "rows": [normalize_row(r) for r in rows],
    }


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    scores = {k: row.get(k) for k in SCORE_KEYS}
    for k in SCORE_KEYS:
        v = scores[k]
        if v is None or (isinstance(v, float) and math.isnan(v)):
            scores[k] = None
        elif k == "EX" and v is not None:
            scores[k] = int(v) if not isinstance(v, float) or v == int(v) else v
    return {
        "index": int(row["index"]),
        "nl": row.get("nl"),
        "gold_query": row.get("gold_query"),
        "raw_output": row.get("raw_output"),
        "pred_query": row.get("pred_query"),
        "bbox": row.get("bbox"),
        "inference_seconds": row.get("inference_seconds"),
        "error": bool(row.get("error", False)),
        **scores,
    }


class _NanToNullEncoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:
        if isinstance(o, float) and math.isnan(o):
            return None
        return super().default(o)

    def encode(self, o: Any) -> str:
        return super().encode(self._scrub(o))

    def _scrub(self, o: Any) -> Any:
        if isinstance(o, float) and math.isnan(o):
            return None
        if isinstance(o, dict):
            return {k: self._scrub(v) for k, v in o.items()}
        if isinstance(o, list):
            return [self._scrub(v) for v in o]
        return o


def dumps_summary(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, cls=_NanToNullEncoder) + "\n"


def save_summary(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_summary(payload), encoding="utf-8")
    return path


def load_summary_payload(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def merge_oqs_into_existing(
    *,
    model: str,
    split: str,
    gpu: str | None,
    mean_inference_seconds: float | None,
    errors: int,
    oqs_rows: list[dict[str, Any]],
    oqs_means: dict[str, Any],
    existing: dict[str, Any] | None,
) -> dict[str, Any]:
    """Write new OQS metrics while keeping any existing EX/EXSOFT (per-row + means)."""
    old_rows = {int(r["index"]): r for r in (existing or {}).get("rows") or [] if "index" in r}
    old_scores = dict((existing or {}).get("scores") or {})

    rows: list[dict] = []
    for row in oqs_rows:
        idx = int(row["index"])
        prev = old_rows.get(idx) or {}
        merged = dict(row)
        if prev.get("EX") is not None:
            merged["EX"] = prev["EX"]
        if prev.get("EXSOFT") is not None:
            merged["EXSOFT"] = prev["EXSOFT"]
        rows.append(merged)

    scores = ordered_score_dict(
        {
            **{k: oqs_means.get(k) for k in OQS_KEYS},
            "EX": old_scores.get("EX"),
            "EXSOFT": old_scores.get("EXSOFT"),
        }
    )
    # If every row still has EX, recompute means (handles partial old summaries)
    ex_vals = [r["EX"] for r in rows if r.get("EX") is not None]
    exsoft_vals = [r["EXSOFT"] for r in rows if r.get("EXSOFT") is not None]
    if len(ex_vals) == len(rows) and rows:
        scores["EX"] = float(np.mean(ex_vals) * 100)
    if len(exsoft_vals) == len(rows) and rows:
        scores["EXSOFT"] = float(np.mean([float(v) for v in exsoft_vals]) * 100)

    return build_summary_payload(
        model=model or (existing or {}).get("model") or "",
        split=split or (existing or {}).get("split") or "dev",
        gpu=gpu if gpu is not None else (existing or {}).get("gpu"),
        mean_inference_seconds=mean_inference_seconds
        if mean_inference_seconds is not None
        else (existing or {}).get("mean_inference_seconds"),
        errors=errors,
        scores=scores,
        rows=rows,
    )


def merge_execution_scores(
    preds: list[Prediction],
    exec_by_index: dict[int, dict[str, Any]],
    existing: dict[str, Any] | None,
) -> dict[str, Any]:
    old_rows = {int(r["index"]): r for r in (existing or {}).get("rows") or [] if "index" in r}
    old_scores = dict((existing or {}).get("scores") or {})

    rows: list[dict] = []
    for pred in preds:
        ex = exec_by_index[pred.index]
        base = dict(old_rows.get(pred.index) or {})
        base.update(
            {
                "index": pred.index,
                "nl": pred.nl,
                "gold_query": pred.gold_query,
                "raw_output": pred.raw_output,
                "pred_query": pred.pred_query,
                "bbox": pred.bbox,
                "EX": ex["EX"],
                "EXSOFT": ex["EXSOFT"],
                "error": bool(base.get("error", False)) or bool(ex["error"]),
            }
        )
        if pred.inference_seconds is not None:
            base["inference_seconds"] = pred.inference_seconds
        for k in OQS_KEYS:
            base.setdefault(k, old_rows.get(pred.index, {}).get(k))
        rows.append(base)

    scores = ordered_score_dict(
        {
            **{k: old_scores.get(k) for k in OQS_KEYS},
            "EX": float(np.mean([r["EX"] for r in rows]) * 100),
            "EXSOFT": float(np.mean([r["EXSOFT"] for r in rows]) * 100),
        }
    )
    errors = int(sum(1 for r in rows if r.get("error")))
    times = [p.inference_seconds for p in preds if p.inference_seconds is not None]
    mean_t = float(np.mean(times)) if times else (existing or {}).get("mean_inference_seconds")

    return build_summary_payload(
        model=(existing or {}).get("model") or (preds[0].model if preds else ""),
        split=(existing or {}).get("split") or "dev",
        gpu=(existing or {}).get("gpu"),
        mean_inference_seconds=mean_t,
        errors=errors,
        scores=scores,
        rows=rows,
    )
