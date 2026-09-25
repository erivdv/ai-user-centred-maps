from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .config import (
    generation_json_path,
    generation_jsonl_path,
    safe_model_name,
)
from .data import Example

SYSTEM_PROMPT = (
    "You are an expert in OpenStreetMap and OverpassQL. "
    "Given a natural language request, output ONLY a valid OverpassQL query. "
    "Do not include explanations or markdown."
)

GENERATION_KEYS = (
    "index",
    "nl",
    "gold_query",
    "raw_output",
    "pred_query",
    "bbox",
    "model",
    "gpu",
    "inference_seconds",
)


@dataclass
class Prediction:
    index: int
    nl: str
    gold_query: str
    bbox: str
    raw_output: str
    pred_query: str
    model: str
    inference_seconds: float | None = None
    gpu: str | None = None


@dataclass
class GenResult:
    content: str


def gpu_for_model(model: str) -> str:
    """Same size→partition rules as submit.sh."""
    m = model.lower()
    if any(tag in m for tag in ("70b", "120b", "480b")):
        return "multi-gpu"
    if any(tag in m for tag in ("32b", "30b", "20b", "16b", "15b", "14b")):
        return "tesla"
    return "2080ti"


def normalize_gpu_label(raw: str) -> str:
    p = raw.strip().lower()
    if "tesla" in p:
        return "tesla"
    if "2080" in p:
        return "2080ti"
    return p


def detect_inference_gpu(model: str | None = None) -> str:
    """Prefer live Slurm partition; else model-size heuristic."""
    explicit = os.environ.get("INFERENCE_GPU") or os.environ.get("SLURM_JOB_PARTITION")
    if explicit:
        return normalize_gpu_label(explicit)
    if model:
        return gpu_for_model(model)
    return "unknown"


class Ollama:
    def __init__(self, host: str, timeout: int = 300):
        self.host = host.rstrip("/")
        self.timeout = timeout
        self._models_checked: set[str] = set()

    @classmethod
    def from_cfg(cls, host: str, cfg: dict[str, Any]) -> "Ollama":
        timeout = int(cfg.get("generation", {}).get("ollama_timeout_seconds", 300))
        return cls(host, timeout=timeout)

    def up(self) -> bool:
        try:
            return requests.get(f"{self.host}/api/tags", timeout=5).ok
        except requests.RequestException:
            return False

    def list_models(self) -> list[str]:
        r = requests.get(f"{self.host}/api/tags", timeout=10)
        r.raise_for_status()
        return [m.get("name", "") for m in r.json().get("models", [])]

    def _ensure_model(self, model: str) -> None:
        if model in self._models_checked:
            return
        available = self.list_models()
        ok = any(name == model or name.startswith(model + ":") for name in available)
        if not ok:
            raise RuntimeError(
                f"Model '{model}' not found in Ollama. Available: {available or '(none)'}. "
                f"Run: ollama pull {model}"
            )
        self._models_checked.add(model)

    def generate(self, model: str, prompt: str, cfg: dict[str, Any]) -> GenResult:
        self._ensure_model(model)

        gen = cfg["generation"]
        temperature = gen.get("temperature", 0)
        if temperature == 0:
            temperature = 0.01

        options = {
            "temperature": temperature,
            "top_p": gen.get("top_p", 1.0),
            "num_predict": gen.get("max_tokens", 2048),
        }

        user_content = prompt.strip()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        r = requests.post(
            f"{self.host}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "options": options,
            },
            timeout=self.timeout,
        )
        if r.status_code == 404:
            text = self._generate_completion(
                model, f"{SYSTEM_PROMPT}\n\n{user_content}", options
            )
            return GenResult(content=text)

        r.raise_for_status()
        payload = r.json()
        if payload.get("error"):
            raise RuntimeError(f"Ollama error: {payload['error']}")

        msg = payload.get("message") or {}
        text = (msg.get("content") or "").strip()
        if text:
            return GenResult(content=text)

        text = self._generate_completion(
            model, f"{SYSTEM_PROMPT}\n\n{user_content}\n", options
        )
        return GenResult(content=text)

    def _generate_completion(self, model: str, prompt: str, options: dict[str, Any]) -> str:
        r = requests.post(
            f"{self.host}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False, "options": options},
            timeout=self.timeout,
        )
        r.raise_for_status()
        payload = r.json()
        if payload.get("error"):
            raise RuntimeError(f"Ollama error: {payload['error']}")
        return (payload.get("response") or "").strip()


def extract_query(text: str) -> str:
    import re

    text = (text or "").strip()
    if not text:
        return ""

    m = re.search(r"```(?:overpass(?:ql)?|sql)?\s*([\s\S]*?)```", text, re.I)
    if m:
        text = m.group(1).strip()
        if not text:
            return ""

    if "OverpassQL:" in text:
        text = text.split("OverpassQL:", 1)[1].strip()
        if not text:
            return ""

    m = re.search(r"(\[out:[^\]]+\][\s\S]*)", text)
    if m:
        return m.group(1).strip()

    if text.startswith(("(", "node", "way", "relation", "area", "[")):
        return text

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[0] if lines else ""


def build_prompt(nl: str, cfg: dict[str, Any], method: str = "zero_shot") -> str:
    prompt_file = cfg["root"] / "prompts" / f"{method}.txt"
    if not prompt_file.exists():
        prompt_file = cfg["prompt_path"]
    template = prompt_file.read_text(encoding="utf-8")
    return template.format(nl_input=nl)


def predict(
    example: Example,
    model: str,
    ollama: Ollama,
    cfg: dict[str, Any],
    gpu: str | None = None,
    method: str = "zero_shot",
) -> Prediction:
    t0 = time.perf_counter()
    gen = ollama.generate(model, build_prompt(example.nl, cfg, method=method), cfg)
    elapsed = time.perf_counter() - t0
    return Prediction(
        index=example.index,
        nl=example.nl,
        gold_query=example.gold_query,
        bbox=example.bbox,
        raw_output=gen.content,
        pred_query=extract_query(gen.content),
        model=model,
        inference_seconds=round(elapsed, 4),
        gpu=gpu if gpu is not None else detect_inference_gpu(model),
    )


def prediction_to_generation(pred: Prediction) -> dict[str, Any]:
    return {
        "index": pred.index,
        "nl": pred.nl,
        "gold_query": pred.gold_query,
        "raw_output": pred.raw_output,
        "pred_query": pred.pred_query,
        "bbox": pred.bbox,
        "model": pred.model,
        "gpu": pred.gpu,
        "inference_seconds": pred.inference_seconds,
    }


def generation_to_prediction(row: dict[str, Any]) -> Prediction:
    return Prediction(
        index=int(row["index"]),
        nl=row.get("nl") or "",
        gold_query=row.get("gold_query") or "",
        bbox=row.get("bbox") or "",
        raw_output=row.get("raw_output") or "",
        pred_query=row.get("pred_query") or "",
        model=row.get("model") or "",
        inference_seconds=row.get("inference_seconds"),
        gpu=row.get("gpu"),
    )


def append_prediction(path: Path, pred: Prediction) -> None:
    """Append one generation row to the incremental jsonl."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(prediction_to_generation(pred), ensure_ascii=False) + "\n")


def _generation_rows(payload: Any) -> list[dict[str, Any]]:
    """Accept a bare array or a wrapped {rows: [...], mean_inference_seconds: ...} file."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        rows = payload.get("rows")
        if isinstance(rows, list):
            return rows
    raise ValueError("generation file must be a JSON array or an object with a 'rows' array")


def done_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return set()
    if path.suffix == ".json" or text.startswith("[") or text.startswith("{"):
        try:
            rows = _generation_rows(json.loads(text))
            return {int(r["index"]) for r in rows if "index" in r}
        except (json.JSONDecodeError, ValueError, TypeError, KeyError):
            return set()
    return {
        json.loads(line)["index"]
        for line in text.splitlines()
        if line.strip()
    }


def load_predictions(path: Path) -> list[Prediction]:
    """Load from jsonl, JSON array, or wrapped generation object with rows."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix == ".json" or text.startswith("[") or text.startswith("{"):
        rows = _generation_rows(json.loads(text))
        return [generation_to_prediction(r) for r in rows]
    preds = []
    for line in text.splitlines():
        if not line.strip():
            continue
        preds.append(generation_to_prediction(json.loads(line)))
    return preds


def build_generation_payload(preds: list[Prediction]) -> dict[str, Any]:
    """Wrapped generation file with mean_inference_seconds at the top level."""
    rows = [prediction_to_generation(p) for p in sorted(preds, key=lambda p: p.index)]
    times = [p.inference_seconds for p in preds if p.inference_seconds is not None]
    mean = round(float(sum(times) / len(times)), 2) if times else None
    model = preds[0].model if preds else None
    return {
        "model": model,
        "split": None,  # filled by caller when known
        "gpu": majority_gpu(preds),
        "n": len(rows),
        "mean_inference_seconds": mean,
        "rows": rows,
    }


def finalize_generations(
    jsonl_path: Path,
    json_path: Path,
    *,
    expected_count: int | None = None,
    split: str | None = None,
) -> Path:
    """
    Convert incremental jsonl → final wrapped JSON and delete the jsonl
    when the run is complete.
    """
    preds = load_predictions(jsonl_path)
    if not preds and json_path.exists():
        return json_path
    if expected_count is not None and len(preds) < expected_count:
        return jsonl_path

    payload = build_generation_payload(preds)
    if split:
        payload["split"] = split
    elif json_path.stem.endswith("_dev"):
        payload["split"] = "dev"
    elif json_path.stem.endswith("_test"):
        payload["split"] = "test"

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if jsonl_path.exists() and jsonl_path.resolve() != json_path.resolve():
        jsonl_path.unlink()
    return json_path


def majority_gpu(preds: list[Prediction]) -> str | None:
    counts: dict[str, int] = {}
    for p in preds:
        if not p.gpu:
            continue
        counts[p.gpu] = counts.get(p.gpu, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]
