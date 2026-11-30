from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]

SCORE_KEYS = ("chrF", "KVS", "TreeS", "OQS", "EM", "EX", "EXSOFT")
OQS_KEYS = ("chrF", "KVS", "TreeS", "OQS", "EM")


def load_settings() -> dict[str, Any]:
    with (ROOT / "settings.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dataset_dir = cfg.get("dataset_dir", "./dataset")
    pair_feedback_dir = cfg.get("pair_feedback_dir", "./pair_feedback")
    cfg["root"] = ROOT
    cfg["dataset_path"] = (ROOT / dataset_dir).resolve()
    cfg["pair_feedback_path"] = (ROOT / pair_feedback_dir).resolve()
    cfg["cache_path"] = ROOT / "cache"
    cfg["results_path"] = ROOT / "results"
    cfg["queries_path"] = ROOT / "queries"
    cfg["prompt_path"] = ROOT / "prompts" / "zero_shot.txt"

    overpass = dict(cfg.get("overpass") or {})
    backends = overpass.pop("backends", None) or {}
    backend_name = os.environ.get("OVERPASS_BACKEND") or overpass.pop("backend", None) or "paper"
    if backends:
        if backend_name not in backends:
            backend_name = "paper" if "paper" in backends else next(iter(backends))
        merged = {**overpass, **(backends.get(backend_name) or {})}
        merged["backend"] = backend_name
        cfg["overpass"] = merged
    else:
        overpass["backend"] = backend_name
        cfg["overpass"] = overpass

    interp = os.environ.get("OVERPASS_INTERPRETER_URL")
    if interp:
        cfg["overpass"]["interpreter_url"] = interp.rstrip("/")

    nominatim = os.environ.get("OVERPASS_NOMINATIM_URL")
    if nominatim:
        cfg["overpass"]["nominatim_url"] = nominatim.rstrip("/")

    convert = os.environ.get("OVERPASS_CONVERT_URL")
    if convert:
        cfg["overpass"]["convert_url"] = convert.rstrip("/")

    # Prefer settings overpass.cache_max_mb unless the env already sets a limit
    cache_mb = (cfg.get("overpass") or {}).get("cache_max_mb")
    if cache_mb is not None and not (
        os.environ.get("OVERPASS_CACHE_MAX_MB") or os.environ.get("OVERPASS_CACHE_MAX_BYTES")
    ):
        os.environ["OVERPASS_CACHE_MAX_MB"] = str(int(cache_mb))

    return cfg


def safe_model_name(model: str) -> str:
    return model.replace(":", "_").replace("/", "_").replace(".", "_")


def env_config(cfg: dict[str, Any], env: str) -> dict[str, Any]:
    environments = cfg["environments"]
    if env not in environments:
        raise ValueError(f"Unknown env '{env}'. Options: {list(environments)}")
    return environments[env]


def generations_dir(cfg: dict[str, Any], method: str = "zero_shot") -> Path:
    return cfg["queries_path"] / "generations" / method


def formalized_dir(cfg: dict[str, Any], method: str = "zero_shot") -> Path:
    return cfg["queries_path"] / "formalized" / method


def results_dir(cfg: dict[str, Any], source: str, method: str = "zero_shot") -> Path:
    return cfg["results_path"] / source / method


def generation_json_path(
    cfg: dict[str, Any], model: str, split: str, method: str = "zero_shot"
) -> Path:
    return generations_dir(cfg, method) / f"{safe_model_name(model)}_{split}.json"


def generation_jsonl_path(
    cfg: dict[str, Any], model: str, split: str, method: str = "zero_shot"
) -> Path:
    return generations_dir(cfg, method) / f"{safe_model_name(model)}_{split}.jsonl"


def formalized_json_path(
    cfg: dict[str, Any], model: str, split: str, method: str = "zero_shot"
) -> Path:
    return formalized_dir(cfg, method) / f"{safe_model_name(model)}_{split}.json"


def summary_json_path(
    cfg: dict[str, Any],
    model: str,
    split: str,
    *,
    source: str = "generations",
    method: str = "zero_shot",
) -> Path:
    return results_dir(cfg, source, method) / f"{safe_model_name(model)}_{split}.json"
