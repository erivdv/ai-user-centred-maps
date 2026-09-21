from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .config import safe_model_name
from .data import Example

SYSTEM_PROMPT = (
    "You are an expert in OpenStreetMap and OverpassQL. "
    "Given a natural language request, output ONLY a valid OverpassQL query. "
    "Do not include explanations or markdown."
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
    think: bool = False
    think_api: bool | str | None = None
    had_thinking: bool = False
    gpu: str | None = None


@dataclass
class GenResult:
    content: str
    think_api: bool | str
    had_thinking: bool


def gpu_for_model(model: str) -> str:
    """Same size→partition rules as submit.sh (for backfill / local fallback)."""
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


def think_condition(think: bool) -> str:
    """Label for logs/summaries: 'think' or 'baseline' (no-think, default filenames)."""
    return "think" if think else "baseline"


def result_suffix(think: bool) -> str:
    """Filename suffix: '' for no-think, '_think' when thinking is on."""
    return "_think" if think else ""


def resolve_think_flag(think: bool | None, cfg: dict[str, Any]) -> bool:
    if think is None:
        return bool(cfg.get("generation", {}).get("think", False))
    return bool(think)


def think_api_value(model: str, think: bool, cfg: dict[str, Any]) -> bool | str:
    """Value passed to Ollama's top-level think field."""
    if not think:
        return False
    if "gpt-oss" in model.lower():
        return cfg.get("generation", {}).get("think_level", "medium")
    return True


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

    def generate(self, model: str, prompt: str, cfg: dict[str, Any], think: bool) -> GenResult:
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
        api_think = think_api_value(model, think, cfg)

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
                "think": api_think,
                "options": options,
            },
            timeout=self.timeout,
        )
        if r.status_code == 404:
            text = self._generate_completion(
                model, f"{SYSTEM_PROMPT}\n\n{user_content}", options
            )
            return GenResult(content=text, think_api=api_think, had_thinking=False)

        r.raise_for_status()
        payload = r.json()
        if payload.get("error"):
            raise RuntimeError(f"Ollama error: {payload['error']}")

        msg = payload.get("message") or {}
        thinking = (msg.get("thinking") or "").strip()
        text = (msg.get("content") or "").strip()
        if text:
            return GenResult(content=text, think_api=api_think, had_thinking=bool(thinking))

        # Empty final answer — do not score thinking as OverpassQL.
        text = self._generate_completion(
            model, f"{SYSTEM_PROMPT}\n\n{user_content}\n", options
        )
        return GenResult(content=text, think_api=api_think, had_thinking=bool(thinking))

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


def build_prompt(nl: str, cfg: dict[str, Any]) -> str:
    template = cfg["prompt_path"].read_text(encoding="utf-8")
    return template.format(nl_input=nl)


def predict(
    example: Example,
    model: str,
    ollama: Ollama,
    cfg: dict[str, Any],
    think: bool,
    gpu: str | None = None,
) -> Prediction:
    t0 = time.perf_counter()
    gen = ollama.generate(model, build_prompt(example.nl, cfg), cfg, think=think)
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
        think=think,
        think_api=gen.think_api,
        had_thinking=gen.had_thinking,
        gpu=gpu if gpu is not None else detect_inference_gpu(model),
    )


def output_path(cfg: dict[str, Any], model: str, split: str, think: bool) -> Path:
    # Default (no think): model_dev.jsonl
    # Think:              model_dev_think.jsonl
    suffix = result_suffix(think)
    return cfg["results_path"] / "raw" / f"{safe_model_name(model)}_{split}{suffix}.jsonl"


def done_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    return {
        json.loads(line)["index"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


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
        "inference_seconds": pred.inference_seconds,
        "think": pred.think,
        "think_api": pred.think_api,
        "had_thinking": pred.had_thinking,
        "gpu": pred.gpu,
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
            preds.append(
                Prediction(
                    index=row["index"],
                    nl=row["nl"],
                    gold_query=row["gold_query"],
                    bbox=row["bbox"],
                    raw_output=row["raw_output"],
                    pred_query=row["pred_query"],
                    model=row["model"],
                    inference_seconds=row.get("inference_seconds"),
                    think=bool(row.get("think", False)),
                    think_api=row.get("think_api"),
                    had_thinking=bool(row.get("had_thinking", False)),
                    gpu=row.get("gpu"),
                )
            )
    return preds


def majority_gpu(preds: list[Prediction]) -> str | None:
    counts: dict[str, int] = {}
    for p in preds:
        if not p.gpu:
            continue
        counts[p.gpu] = counts.get(p.gpu, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


def backfill_gpu_in_jsonl(path: Path, gpu: str | None = None, force: bool = False) -> tuple[int, str]:
    """Rewrite jsonl so every row has gpu. Returns (n_updated, gpu_used)."""
    if not path.exists():
        return 0, ""
    lines = path.read_text(encoding="utf-8").splitlines()
    rows: list[dict[str, Any]] = []
    model = None
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        model = model or row.get("model")
        rows.append(row)
    if not rows:
        return 0, ""
    label = gpu or (rows[0].get("gpu") if not force else None) or gpu_for_model(str(model or ""))
    label = normalize_gpu_label(str(label))
    n = 0
    for row in rows:
        if force or not row.get("gpu"):
            if row.get("gpu") != label:
                n += 1
            row["gpu"] = label
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    summary = path.with_name(path.stem + "_summary.json")
    if summary.exists():
        payload = json.loads(summary.read_text(encoding="utf-8"))
        payload["gpu"] = label
        payload.setdefault("summary", {})["gpu"] = label
        for row in payload.get("rows") or []:
            if force or not row.get("gpu"):
                row["gpu"] = label
        summary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return n, label
