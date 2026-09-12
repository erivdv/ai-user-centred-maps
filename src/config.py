from __future__ import annotations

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
    return cfg


def safe_model_name(model: str) -> str:
    return model.replace(":", "_").replace("/", "_").replace(".", "_")


def env_config(cfg: dict[str, Any], env: str) -> dict[str, Any]:
    environments = cfg["environments"]
    if env not in environments:
        raise ValueError(f"Unknown env '{env}'. Options: {list(environments)}")
    return environments[env]
