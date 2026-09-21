from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_settings() -> dict[str, Any]:
    with (ROOT / "settings.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dataset_dir = cfg.get("dataset_dir", "./dataset")
    cfg["root"] = ROOT
    cfg["dataset_path"] = (ROOT / dataset_dir).resolve()
    cfg["cache_path"] = ROOT / "cache"
    cfg["results_path"] = ROOT / "results"
    cfg["prompt_path"] = ROOT / "prompt.txt"

    # Optional named Overpass backends (public | paper). Env OVERPASS_BACKEND wins.
    overpass = dict(cfg.get("overpass") or {})
    backends = overpass.pop("backends", None) or {}
    backend_name = (
        os.environ.get("OVERPASS_BACKEND")
        or overpass.pop("backend", None)
        or "public"
    )
    if backends:
        if backend_name not in backends:
            raise ValueError(
                f"Unknown overpass.backend '{backend_name}'. Options: {list(backends)}"
            )
        merged = {**overpass, **(backends.get(backend_name) or {})}
        merged["backend"] = backend_name
        cfg["overpass"] = merged
    else:
        overpass["backend"] = backend_name
        cfg["overpass"] = overpass

    # Optional absolute interpreter URL (ALAN shared paper Overpass host)
    interp = os.environ.get("OVERPASS_INTERPRETER_URL")
    if interp:
        cfg["overpass"]["interpreter_url"] = interp.rstrip("/")

    return cfg


def safe_model_name(model: str) -> str:
    return model.replace(":", "_").replace("/", "_").replace(".", "_")


def env_config(cfg: dict[str, Any], env: str) -> dict[str, Any]:
    environments = cfg["environments"]
    if env not in environments:
        raise ValueError(f"Unknown env '{env}'. Options: {list(environments)}")
    return environments[env]
