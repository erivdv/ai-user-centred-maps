from __future__ import annotations

import sys
from pathlib import Path

# Graceful entry: ``python -m src.infer`` (preferred) or ``python src/infer.py``
if __name__ == "__main__" and __package__ is None:
    _root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_root))
    raise SystemExit(__import__("runpy").run_module("src.infer", run_name="__main__"))

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .data import Example

SYSTEM_PROMPT = (
    "You complete Overpass Query answers for OpenStreetMap. "
    "After the final 'Overpass Query:' line, output only valid OverpassQL. "
    "No explanations or markdown."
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
    """Size→partition heuristic (aligned with submit.sh)."""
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
        env_host = os.environ.get("OLLAMA_HOST") or os.environ.get("OVERPASS_OLLAMA_HOST")
        if env_host:
            if not env_host.startswith("http"):
                env_host = "http://" + env_host
            host = env_host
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
            "stop": [
                "\nInput:",
                "\nNatural Language Input:",
                "\n\nInput:",
            ],
            "repeat_penalty": float(gen.get("repeat_penalty", 1.1)),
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


def _cut_prompt_echo(text: str) -> str:
    for pat in (
        r"\n\s*Input\s*:",
        r"\n\s*Overpass Query\s*:",
        r"\n\s*Natural Language Input\s*:",
    ):
        m = re.search(pat, text, re.I)
        if m and m.start() > 0:
            # Only cut if we already have an Overpass skeleton before the echo
            head = text[: m.start()].strip()
            if re.search(r"\[out:|^\(|^node|^way|^relation|^area", head, re.I | re.M):
                return head
    return text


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

    if re.match(r"(?i)overpass query\s*:", text):
        text = re.split(r"(?i)overpass query\s*:", text, maxsplit=1)[1].strip()

    text = _cut_prompt_echo(text)

    text = re.sub(
        r"(?:^|\n)\s*(?:Note:|Explanation:|This query|Hope this).*$",
        "",
        text,
        flags=re.I | re.S,
    ).strip()
    if not text:
        return ""

    for m in re.finditer(r"(\[out:[^\]]+\][\s\S]*)", text, re.I):
        if re.search(r"https?://\S*$", text[: m.start()], re.I):
            continue
        chunk = _cut_prompt_echo(m.group(1).strip())
        # Prefer the first complete-looking query (stop at echo if any slipped through)
        return chunk

    if text.startswith(("(", "node", "way", "relation", "area", "[")):
        return _cut_prompt_echo(text)

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[0] if lines else ""


def build_prompt(nl: str, cfg: dict[str, Any], method: str = "zero_shot") -> str:
    from .methods import build_prompt_for_example

    return build_prompt_for_example(
        Example(index=-1, nl=nl, gold_query="", bbox=""),
        cfg,
        method,
        model=None,
    )


def predict(
    example: Example,
    model: str,
    ollama: Ollama,
    cfg: dict[str, Any],
    gpu: str | None = None,
    method: str = "zero_shot",
) -> Prediction:
    from .methods import MCP_METHODS, build_prompt_for_example

    if method in MCP_METHODS:
        from .mcp_agent import predict_with_mcp

        return predict_with_mcp(
            example, model, ollama, cfg, method=method, gpu=gpu
        )

    t0 = time.perf_counter()
    gen = ollama.generate(
        model,
        build_prompt_for_example(example, cfg, method=method, model=model),
        cfg,
    )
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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(prediction_to_generation(pred), ensure_ascii=False) + "\n")


def _generation_rows(payload: Any) -> list[dict[str, Any]]:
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
    # .jsonl is NDJSON (each line starts with '{') — never json.loads the whole file.
    if path.suffix == ".jsonl":
        out: set[int] = set()
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                out.add(int(json.loads(line)["index"]))
            except (json.JSONDecodeError, TypeError, KeyError, ValueError):
                continue
        return out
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
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    # .jsonl is NDJSON (each line starts with '{') — never json.loads the whole file.
    if path.suffix == ".jsonl":
        preds = []
        for line in text.splitlines():
            if not line.strip():
                continue
            preds.append(generation_to_prediction(json.loads(line)))
        return preds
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
    # Keep last Prediction per index (resume / double-write can duplicate rows).
    by_index: dict[int, Prediction] = {}
    for p in preds:
        by_index[int(p.index)] = p
    ordered = [by_index[i] for i in sorted(by_index)]
    rows = [prediction_to_generation(p) for p in ordered]
    times = [p.inference_seconds for p in ordered if p.inference_seconds is not None]
    mean = round(float(sum(times) / len(times)), 2) if times else None
    model = ordered[0].model if ordered else None
    return {
        "model": model,
        "split": None,
        "gpu": majority_gpu(ordered),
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
    """Convert incremental jsonl → wrapped JSON; delete jsonl when complete."""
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


def main(argv: list[str] | None = None) -> None:
    """CLI: Ollama inference → queries/generations/{method}/{model}_{split}.json"""
    import argparse
    import sys

    from tqdm import tqdm

    from .config import env_config, generation_json_path, generation_jsonl_path, load_settings
    from .data import load_split
    from .methods import ALAN_METHODS, MCP_METHODS, RAG_METHODS

    p = argparse.ArgumentParser(description="Generate OverpassQL queries with Ollama")
    p.add_argument("--env", default="local", choices=["local", "alan"])
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--model", default=None, help="Ollama model (default from settings.yaml)")
    p.add_argument(
        "--method",
        default="zero_shot",
        choices=list(ALAN_METHODS),
        help="Prompt method -> queries/generations/{method}/ (shared prompt templates; k from settings)",
    )
    p.add_argument("--resume", action="store_true", help="Skip indices already in the jsonl")
    p.add_argument(
        "--host",
        default=None,
        help="Override Ollama base URL (else OLLAMA_HOST env or settings environments.*)",
    )
    args = p.parse_args(argv)

    cfg = load_settings()
    host = (args.host or env_config(cfg, args.env)["ollama_host"]).rstrip("/")
    ollama = Ollama.from_cfg(host, cfg)
    if not ollama.up():
        sys.exit(f"Ollama is not running at {ollama.host}.")

    model = args.model or cfg["default_model"]
    examples = load_split(cfg["dataset_path"], args.split)

    if args.method in RAG_METHODS:
        try:
            import sentence_transformers  # noqa: F401
        except ImportError as exc:
            sys.exit(
                f"{args.method} needs sentence-transformers in this venv.\n"
                "  pip install 'sentence-transformers>=2.2.0'\n"
                f"({exc})"
            )
    if args.method in MCP_METHODS:
        from .mcp_bridge import mcp_status

        st = mcp_status(cfg)
        if not (st["tagging_schema_ok"] or st["osm_mcp_ok"]):
            print(
                "WARN: MCP servers offline — falling back to draft only "
                f"(no refine). status={st}",
                flush=True,
            )

    jsonl = generation_jsonl_path(cfg, model, args.split, method=args.method)
    json_out = generation_json_path(cfg, model, args.split, method=args.method)

    done: set[int] = set()
    if args.resume:
        done |= done_indices(jsonl)
        if json_out.exists():
            done |= done_indices(json_out)

    gpu = detect_inference_gpu(model)

    n_fail = 0
    for ex in tqdm(examples, desc=f"infer {model} [{args.method}]"):
        if ex.index in done:
            continue
        try:
            append_prediction(jsonl, predict(ex, model, ollama, cfg, gpu=gpu, method=args.method))
        except requests.exceptions.ConnectionError as exc:
            print(
                f"FATAL: Ollama connection lost at example {ex.index}: {exc}\n"
                f"Progress saved. Re-run with --resume.",
                file=sys.stderr,
            )
            raise SystemExit(2) from exc
        except Exception as exc:
            n_fail += 1
            print(f"WARN: example {ex.index}: {type(exc).__name__}: {exc}", file=sys.stderr)
            append_prediction(
                jsonl,
                Prediction(
                    index=ex.index,
                    nl=ex.nl,
                    gold_query=ex.gold_query,
                    bbox=ex.bbox,
                    raw_output=f"<<INFER_ERROR: {type(exc).__name__}: {exc}>>",
                    pred_query="",
                    model=model,
                    inference_seconds=None,
                    gpu=gpu,
                ),
            )

    expected = len(examples)
    final = finalize_generations(jsonl, json_out, expected_count=expected, split=args.split)
    if n_fail:
        print(f"Completed with {n_fail} failed example(s).", file=sys.stderr)
    if final == json_out:
        print(f"Saved: {json_out}")
    else:
        print(f"Partial: {jsonl} ({len(done_indices(jsonl))}/{expected}). Use --resume.")


if __name__ == "__main__":
    main()

