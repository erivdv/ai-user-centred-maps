from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .config import safe_model_name
from .data import Example


@dataclass
class Prediction:
    index: int
    nl: str
    gold_query: str
    bbox: str
    raw_output: str
    pred_query: str
    model: str


class Ollama:
    def __init__(self, host: str, timeout: int = 300):
        self.host = host.rstrip("/")
        self.timeout = timeout

    def up(self) -> bool:
        try:
            return requests.get(f"{self.host}/api/tags", timeout=5).ok
        except requests.RequestException:
            return False

    def list_models(self) -> list[str]:
        r = requests.get(f"{self.host}/api/tags", timeout=10)
        r.raise_for_status()
        return [m.get("name", "") for m in r.json().get("models", [])]

    def generate(self, model: str, prompt: str, cfg: dict[str, Any]) -> str:
        available = self.list_models()
        # Exact or tag prefix match (ollama list may show llama3.2:3b or llama3.2:3b-...)
        if not any(name == model or name.startswith(model + "-") or name.startswith(model + ":") for name in available):
            if model not in available:
                raise RuntimeError(
                    f"Model '{model}' not found in Ollama. Available: {available or '(none)'}. "
                    f"Run: ollama pull {model}"
                )

        gen = cfg["generation"]
        r = requests.post(
            f"{self.host}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": gen["temperature"],
                    "top_p": gen["top_p"],
                    "num_predict": gen["max_tokens"],
                },
            },
            timeout=self.timeout,
        )
        r.raise_for_status()
        payload = r.json()
        if payload.get("error"):
            raise RuntimeError(f"Ollama error: {payload['error']}")
        text = (payload.get("response") or "").strip()
        if not text:
            raise RuntimeError(
                f"Ollama returned an empty response for '{model}'. "
                f"Try: ollama run {model} \"Say hello\"  |  payload keys={list(payload.keys())}"
            )
        return text


def extract_query(text: str) -> str:
    text = text.strip()
    if not text:
        return ""

    m = re.search(r"```(?:overpass(?:ql)?|sql)?\s*([\s\S]*?)```", text, re.I)
    if m:
        text = m.group(1).strip()

    if "OverpassQL:" in text:
        text = text.split("OverpassQL:", 1)[1].strip()

    m = re.search(r"(\[out:[^\]]+\][\s\S]*)", text)
    if m:
        return m.group(1).strip()

    if text.startswith(("(", "node", "way", "relation", "area")):
        return text

    return text.splitlines()[0].strip()


def build_prompt(nl: str, cfg: dict[str, Any]) -> str:
    template = cfg["prompt_path"].read_text(encoding="utf-8")
    return template.format(nl_input=nl)


def predict(example: Example, model: str, ollama: Ollama, cfg: dict[str, Any]) -> Prediction:
    raw = ollama.generate(model, build_prompt(example.nl, cfg), cfg)
    return Prediction(
        index=example.index,
        nl=example.nl,
        gold_query=example.gold_query,
        bbox=example.bbox,
        raw_output=raw,
        pred_query=extract_query(raw),
        model=model,
    )


def output_path(cfg: dict[str, Any], model: str, split: str) -> Path:
    return cfg["results_path"] / "raw" / f"{safe_model_name(model)}_{split}.jsonl"


def done_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    return {json.loads(line)["index"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def append_prediction(path: Path, pred: Prediction) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "index": pred.index,
        "nl": pred.nl,
        "gold_query": pred.gold_query,
        "bbox": pred.bbox,
        "raw_output": pred.raw_output,
        "pred_query": pred.pred_query,
        "model": pred.model,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_predictions(path: Path) -> list[Prediction]:
    preds = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            preds.append(Prediction(**row))
    return preds
