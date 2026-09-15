from __future__ import annotations

import json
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


class Ollama:
    """Ollama client with streaming + hard deadlines.

    Non-streaming requests are dangerous on ALAN: if the client times out, the
    server often keeps generating and blocks the next example for another full
    timeout → multi-hour jobs on tiny models. Streaming lets us close the
    connection and abort generation.
    """

    def __init__(
        self,
        host: str,
        timeout: int = 90,
        first_token_timeout: int = 30,
    ):
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.first_token_timeout = first_token_timeout
        self._available_cache: list[str] | None = None

    @classmethod
    def from_cfg(cls, host: str, cfg: dict[str, Any]) -> "Ollama":
        gen = cfg.get("generation", {})
        return cls(
            host,
            timeout=int(gen.get("ollama_timeout_seconds", 90)),
            first_token_timeout=int(gen.get("ollama_first_token_seconds", 30)),
        )

    def up(self) -> bool:
        try:
            return requests.get(f"{self.host}/api/tags", timeout=5).ok
        except requests.RequestException:
            return False

    def list_models(self, refresh: bool = False) -> list[str]:
        if self._available_cache is not None and not refresh:
            return self._available_cache
        r = requests.get(f"{self.host}/api/tags", timeout=10)
        r.raise_for_status()
        self._available_cache = [m.get("name", "") for m in r.json().get("models", [])]
        return self._available_cache

    def _model_available(self, model: str) -> bool:
        available = self.list_models()
        return any(name == model or name.startswith(model + ":") or name.startswith(model + "-") for name in available)

    def unload(self, model: str) -> None:
        """Best-effort unload so a hung runner does not block the next example."""
        try:
            requests.post(
                f"{self.host}/api/generate",
                json={"model": model, "keep_alive": 0},
                timeout=10,
            )
        except requests.RequestException:
            pass

    def generate(self, model: str, prompt: str, cfg: dict[str, Any]) -> str:
        if not self._model_available(model):
            available = self.list_models(refresh=True)
            raise RuntimeError(
                f"Model '{model}' not found in Ollama. Available: {available or '(none)'}. "
                f"Run: ollama pull {model}"
            )

        gen = cfg["generation"]
        temperature = gen.get("temperature", 0)
        if temperature == 0:
            temperature = 0.01

        options = {
            "temperature": temperature,
            "top_p": gen.get("top_p", 1.0),
            "num_predict": gen.get("max_tokens", 512),
        }

        user_content = prompt.strip()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        last_err: Exception | None = None
        for attempt in range(2):
            try:
                text = self._stream_chat(model, messages, options)
                if text:
                    return text
                # Empty chat content: one short non-stream fallback (not another long hang).
                text = self._generate_completion(
                    model, f"{SYSTEM_PROMPT}\n\n{user_content}\n", options, timeout=min(45, self.timeout)
                )
                if text:
                    return text
                raise RuntimeError(f"Ollama returned an empty response for '{model}'.")
            except (
                requests.exceptions.ReadTimeout,
                requests.exceptions.ConnectTimeout,
                requests.exceptions.ConnectionError,
                TimeoutError,
            ) as exc:
                last_err = exc
                self.unload(model)
                time.sleep(1)
                if attempt == 0:
                    continue
                raise RuntimeError(
                    f"Ollama timed out after {self.timeout}s for '{model}' "
                    f"(host={self.host}). Generation aborted; example should be skipped."
                ) from exc
        raise RuntimeError(str(last_err))

    def _stream_chat(self, model: str, messages: list[dict[str, str]], options: dict[str, Any]) -> str:
        """Stream tokens; abort by closing the connection if deadlines are exceeded."""
        t0 = time.perf_counter()
        last_token_at: float | None = None
        parts: list[str] = []
        # Between tokens: if quiet this long, abort (stuck sampler).
        idle_limit = max(15, min(60, self.first_token_timeout))

        with requests.post(
            f"{self.host}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": True,
                "keep_alive": "10m",
                "options": options,
            },
            stream=True,
            # (connect timeout, read timeout between chunks)
            timeout=(10, self.first_token_timeout),
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                now = time.perf_counter()
                if now - t0 > self.timeout:
                    r.close()
                    raise TimeoutError(f"total generation exceeded {self.timeout}s")
                if last_token_at is not None and now - last_token_at > idle_limit:
                    r.close()
                    raise TimeoutError(f"no new tokens for {idle_limit}s")

                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if payload.get("error"):
                    raise RuntimeError(f"Ollama error: {payload['error']}")

                delta = ((payload.get("message") or {}).get("content") or "")
                if delta:
                    parts.append(delta)
                    last_token_at = now

                if payload.get("done"):
                    break

        return "".join(parts).strip()

    def _generate_completion(
        self, model: str, prompt: str, options: dict[str, Any], timeout: int | None = None
    ) -> str:
        r = requests.post(
            f"{self.host}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False, "options": options},
            timeout=timeout or self.timeout,
        )
        r.raise_for_status()
        payload = r.json()
        if payload.get("error"):
            raise RuntimeError(f"Ollama error: {payload['error']}")
        return (payload.get("response") or "").strip()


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

    if text.startswith(("(", "node", "way", "relation", "area", "[")):
        return text

    return text.splitlines()[0].strip()


def build_prompt(nl: str, cfg: dict[str, Any]) -> str:
    template = cfg["prompt_path"].read_text(encoding="utf-8")
    return template.format(nl_input=nl)


def predict(example: Example, model: str, ollama: Ollama, cfg: dict[str, Any]) -> Prediction:
    t0 = time.perf_counter()
    raw = ollama.generate(model, build_prompt(example.nl, cfg), cfg)
    elapsed = time.perf_counter() - t0
    return Prediction(
        index=example.index,
        nl=example.nl,
        gold_query=example.gold_query,
        bbox=example.bbox,
        raw_output=raw,
        pred_query=extract_query(raw),
        model=model,
        inference_seconds=round(elapsed, 4),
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
        "inference_seconds": pred.inference_seconds,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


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
                )
            )
    return preds
