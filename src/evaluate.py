from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sacrebleu import CHRF as ChrFMetric

from .config import safe_model_name
from .infer import Prediction
from .overpass import OverpassServices

_chrf_scorer = ChrFMetric(ChrFMetric.CHAR_ORDER, ChrFMetric.WORD_ORDER, ChrFMetric.BETA, lowercase=False, whitespace=False, eps_smoothing=False)


@dataclass
class Scores:
    EM: float
    chrF: float
    KVS: float
    TreeS: float
    OQS: float
    error: bool
    EX: int = 0
    EXSOFT: float = 0.0

    def to_dict(self) -> dict[str, float | int | bool]:
        return {
            "EM": self.EM,
            "chrF": self.chrF,
            "KVS": self.KVS,
            "TreeS": self.TreeS,
            "OQS": self.OQS,
            "error": self.error,
            "EX": self.EX,
            "EXSOFT": self.EXSOFT,
        }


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


def score_query_pair(pred: str, gold: str, services: OverpassServices) -> Scores:
    em = _exact_match(pred, gold)
    chrf = _chrf(pred, gold)
    try:
        from .overpass import get_key_value_overlap_score, get_overpass_xml, get_xml_overlap_score

        ref_xml = get_overpass_xml(gold, services.converter)
        out_xml = get_overpass_xml(pred, services.converter)
        kvs = get_key_value_overlap_score(ref_xml, out_xml)
        trees = get_xml_overlap_score(ref_xml, out_xml)
        err = False
    except Exception:
        kvs, trees, err = 0.0, 0.0, True

    oqs = float(np.mean([chrf, kvs, trees]))
    return Scores(em, chrf, kvs, trees, oqs, err)


def score_prediction(pred: Prediction, services: OverpassServices, run_execution: bool = True) -> Scores:
    s = score_query_pair(pred.pred_query, pred.gold_query, services)
    if not run_execution or not pred.gold_query:
        return s

    ex = services.execute_pair(pred.gold_query, pred.pred_query, pred.bbox)
    s.error = s.error or ex["error"]
    s.EX = int(ex["EX"])
    s.EXSOFT = float(ex["EXSOFT"])
    return s


def score_execution_only(pred: Prediction, services: OverpassServices) -> dict[str, Any]:
    """Run Overpass EX/EXSOFT only (no EM/chrF/KVS/TreeS/OQS)."""
    if not pred.gold_query:
        return {"EX": 0, "EXSOFT": 0.0, "error": False}
    ex = services.execute_pair(pred.gold_query, pred.pred_query, pred.bbox)
    return {
        "EX": int(ex["EX"]),
        "EXSOFT": float(ex["EXSOFT"]),
        "error": bool(ex["error"]),
    }


def mean_scores(rows: list[Scores], inference_seconds: list[float] | None = None) -> dict[str, float]:
    if not rows:
        return {}
    out: dict[str, float] = {
        "EM": np.mean([r.EM for r in rows]) * 100,
        "chrF": np.mean([r.chrF for r in rows]) * 100,
        "KVS": np.mean([r.KVS for r in rows]) * 100,
        "TreeS": np.mean([r.TreeS for r in rows]) * 100,
        "OQS": np.mean([r.OQS for r in rows]) * 100,
        "EX": np.mean([r.EX for r in rows]) * 100,
        "EXSOFT": np.mean([r.EXSOFT for r in rows]) * 100,
        "#Errors": float(sum(1 for r in rows if r.error)),
    }
    if inference_seconds:
        out["mean_inference_seconds"] = float(np.mean(inference_seconds))
        out["total_inference_seconds"] = float(np.sum(inference_seconds))
    return out


def summary_path(cfg: dict[str, Any], model: str, split: str, think: bool) -> Path:
    from .infer import result_suffix

    suffix = result_suffix(think)
    return cfg["results_path"] / "raw" / f"{safe_model_name(model)}_{split}{suffix}_summary.json"


def load_summary_payload(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def merge_execution_scores(
    preds: list[Prediction],
    exec_by_index: dict[int, dict[str, Any]],
    existing: dict[str, Any] | None,
    overpass_backend: str | None,
) -> tuple[dict[str, Any], list[dict]]:
    """
    Patch EX/EXSOFT into an existing Tier-A summary when present.
    Preserves EM/chrF/KVS/TreeS/OQS and inference timing fields.
    """
    old_rows = {int(r["index"]): r for r in (existing or {}).get("rows") or [] if "index" in r}
    old_summary = dict((existing or {}).get("summary") or {})

    rows: list[dict] = []
    for pred in preds:
        ex = exec_by_index[pred.index]
        base = dict(old_rows.get(pred.index) or {})
        base.update(
            {
                "index": pred.index,
                "nl": pred.nl,
                "pred_query": pred.pred_query,
                "think": pred.think,
                "think_api": pred.think_api,
                "had_thinking": pred.had_thinking,
                "gpu": pred.gpu if pred.gpu is not None else base.get("gpu"),
                "EX": ex["EX"],
                "EXSOFT": ex["EXSOFT"],
                "error": bool(base.get("error", False)) or bool(ex["error"]),
            }
        )
        if pred.inference_seconds is not None:
            base["inference_seconds"] = pred.inference_seconds
        # Keep prior Tier-A fields if missing (first EX-only run without prior summary → 0)
        for k, default in (("EM", 0.0), ("chrF", 0.0), ("KVS", 0.0), ("TreeS", 0.0), ("OQS", 0.0)):
            base.setdefault(k, default)
        rows.append(base)

    summary: dict[str, Any] = {
        "EM": float(old_summary.get("EM", np.mean([r["EM"] for r in rows]) * 100)),
        "chrF": float(old_summary.get("chrF", np.mean([r["chrF"] for r in rows]) * 100)),
        "KVS": float(old_summary.get("KVS", np.mean([r["KVS"] for r in rows]) * 100)),
        "TreeS": float(old_summary.get("TreeS", np.mean([r["TreeS"] for r in rows]) * 100)),
        "OQS": float(old_summary.get("OQS", np.mean([r["OQS"] for r in rows]) * 100)),
        "EX": float(np.mean([r["EX"] for r in rows]) * 100),
        "EXSOFT": float(np.mean([r["EXSOFT"] for r in rows]) * 100),
        "#Errors": float(sum(1 for r in rows if r.get("error"))),
    }
    for k in ("mean_inference_seconds", "total_inference_seconds", "had_thinking_frac", "gpu"):
        if k in old_summary:
            summary[k] = old_summary[k]
    if "had_thinking_frac" not in summary:
        n_had = sum(1 for p in preds if p.had_thinking)
        summary["had_thinking_frac"] = float(n_had) / max(len(preds), 1)
    if overpass_backend:
        summary["overpass_backend"] = overpass_backend
    return summary, rows


def save_summary(
    cfg: dict[str, Any],
    model: str,
    split: str,
    summary: dict,
    rows: list[dict],
    think: bool,
) -> Path:
    from .infer import think_condition

    path = summary_path(cfg, model, split, think)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "split": split,
        "think": think,
        "condition": think_condition(think),
        "gpu": summary.get("gpu"),
        "summary": summary,
        "rows": rows,
        "reference_baselines": cfg.get("reference_baselines", {}),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
