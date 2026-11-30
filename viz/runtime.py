"""MapLibre AI runtime: Ollama (ICL) + HF+LoRA worker (FT), with GPU free on None."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import summary_json_path  # noqa: E402
from src.infer import Ollama  # noqa: E402
from src.methods import FT_METHODS, MCP_METHODS  # noqa: E402


def viz_section(cfg: dict) -> dict:
    return dict(cfg.get("viz") or {})


def model_entries(cfg: dict) -> list[dict]:
    return list(viz_section(cfg).get("models") or [])


def method_entries(cfg: dict) -> list[dict]:
    raw = viz_section(cfg).get("methods")
    if raw:
        return list(raw)
    return [
        {"id": "zero_shot", "label": "Zero shot"},
        {"id": "few_shot", "label": "Few shot"},
        {"id": "rag_few_shot", "label": "RAG few shot (k = 5)"},
        {"id": "rag_few_shot_k10", "label": "RAG few shot (k = 10)"},
        {"id": "mcp", "label": "MCP (no RAG)"},
        {"id": "rag_mcp_k40", "label": "RAG + MCP (k = 40)"},
        {"id": "rag_mcp_k50", "label": "RAG + MCP (k = 50)"},
        {"id": "finetuned_lora", "label": "Fine-tuning"},
        {"id": "finetuned_lora_rag", "label": "Fine-tuning + RAG"},
    ]


def find_model(cfg: dict, model_id: str | None) -> dict | None:
    if not model_id:
        return None
    for m in model_entries(cfg):
        if m.get("id") == model_id:
            return m
    return None


def adapter_path(cfg: dict, entry: dict) -> Path | None:
    raw = entry.get("ft_adapter")
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    return path


def ft_available(cfg: dict, entry: dict) -> bool:
    path = adapter_path(cfg, entry)
    if path is None:
        return False
    return (path / "adapter_config.json").is_file() or any(path.glob("adapter_model.*"))


def score_model_name(model_id: str, method: str) -> str:
    if method in FT_METHODS:
        if model_id.endswith("-lora"):
            return model_id
        return f"{model_id}-lora"
    return model_id


def _scores_from_path(path: Path) -> dict[str, float | None] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    scores = data.get("scores") or {}
    out: dict[str, float | None] = {
        "OQS": None,
        "EX": None,
        "EXSOFT": None,
        "mean_inference_seconds": None,
    }
    for k in ("OQS", "EX", "EXSOFT"):
        v = scores.get(k)
        if isinstance(v, (int, float)):
            out[k] = float(v)
    lat = data.get("mean_inference_seconds")
    if isinstance(lat, (int, float)):
        out["mean_inference_seconds"] = float(lat)
    return out


def _score_name_candidates(
    cfg: dict,
    model_id: str,
    method: str,
    *,
    aliases: list[str] | None = None,
) -> list[str]:
    """Resolve short UI ids (e.g. apertus:8b) to result-file model names."""
    raws: list[str] = [model_id]
    entry = find_model(cfg, model_id)
    if entry:
        for key in ("score_id", "ollama_tag"):
            val = entry.get(key)
            if val:
                raws.append(str(val))
    for a in aliases or []:
        if a:
            raws.append(str(a))
    names: list[str] = []
    for raw in raws:
        name = score_model_name(raw, method)
        if name not in names:
            names.append(name)
    return names


def load_scores(
    cfg: dict,
    model_id: str | None,
    method: str,
    *,
    aliases: list[str] | None = None,
) -> dict[str, float | None]:
    empty = {
        "OQS": None,
        "EX": None,
        "EXSOFT": None,
        "mean_inference_seconds": None,
    }
    if not model_id or not method:
        return empty
    viz = viz_section(cfg)
    split = str(viz.get("score_split") or "dev")
    source = str(viz.get("score_source") or "formalized")
    best: dict[str, float | None] | None = None
    for name in _score_name_candidates(cfg, model_id, method, aliases=aliases):
        path = summary_json_path(cfg, name, split, source=source, method=method)
        parsed = _scores_from_path(path)
        if parsed is None:
            continue
        if parsed.get("EXSOFT") is not None or parsed.get("mean_inference_seconds") is not None:
            return parsed
        best = parsed
    return best if best is not None else empty


def scores_tested(scores: dict | None) -> bool:
    """True when formalized eval scores exist for this model/method."""
    if not scores:
        return False
    return scores.get("EXSOFT") is not None


def rag_mcp_method_for_model(cfg: dict, model_id: str | None) -> str | None:
    """Configured RAG+MCP method id for a top-5 model, else None."""
    if not model_id:
        return None
    mapping = (cfg.get("mcp") or {}).get("rag_mcp_by_model") or {}
    raw = mapping.get(model_id)
    if not raw:
        return None
    mid = str(raw).strip()
    return mid or None


def summarize_model_scores(scores_by_method: dict[str, dict]) -> dict[str, float | None]:
    """Best EXSOFT and inference-time range across methods with available scores."""
    best_exsoft: float | None = None
    times: list[float] = []
    for scores in (scores_by_method or {}).values():
        if not isinstance(scores, dict):
            continue
        exs = scores.get("EXSOFT")
        if isinstance(exs, (int, float)):
            best_exsoft = float(exs) if best_exsoft is None else max(best_exsoft, float(exs))
        lat = scores.get("mean_inference_seconds")
        if isinstance(lat, (int, float)):
            times.append(float(lat))
    return {
        "best_EXSOFT": best_exsoft,
        "time_min": min(times) if times else None,
        "time_max": max(times) if times else None,
    }


def ollama_host_from_cfg(cfg: dict) -> str:
    viz = viz_section(cfg)
    host = (
        os.environ.get("OLLAMA_HOST")
        or os.environ.get("OVERPASS_OLLAMA_HOST")
        or viz.get("ollama_host")
        or "http://127.0.0.1:4114"
    )
    if not str(host).startswith("http"):
        host = "http://" + str(host)
    return str(host).rstrip("/")


class RuntimeManager:
    """Process-wide singleton controlling Ollama / HF worker for the viz UI."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self._lock = threading.RLock()
        self.model: str | None = None
        self.method: str | None = None
        self.backend: str | None = None  # "ollama" | "hf" | None
        self.status: str = "idle"  # idle | loading | ready | error
        self.error: str | None = None
        self._ollama_proc: subprocess.Popen | None = None
        self._hf_proc: subprocess.Popen | None = None
        self._hf_key: tuple[str, str, bool] | None = None
        self._warm_ollama: str | None = None
        self._cancel = threading.Event()

    def request_cancel(self) -> None:
        self._cancel.set()

    def clear_cancel(self) -> None:
        self._cancel.clear()

    def is_cancelled(self) -> bool:
        return self._cancel.is_set()

    def state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "model": self.model,
                "method": self.method,
                "backend": self.backend,
                "status": self.status,
                "error": self.error,
                "ready": self.status == "ready" and self.model is not None,
            }

    def catalog(self) -> dict[str, Any]:
        methods = method_entries(self.cfg)
        models_out = []
        for entry in model_entries(self.cfg):
            mid = entry["id"]
            tag = str(entry.get("ollama_tag") or mid)
            aliases = [tag] if tag != mid else []
            ft_ok = ft_available(self.cfg, entry)
            scores_by_method = {
                m["id"]: load_scores(self.cfg, mid, m["id"], aliases=aliases)
                for m in methods
            }
            tested_any = any(scores_tested(s) for s in scores_by_method.values()) or ft_ok
            rag_mcp_method = rag_mcp_method_for_model(self.cfg, mid)
            models_out.append(
                {
                    "id": mid,
                    "label": str(entry.get("label") or mid),
                    "ollama_tag": tag,
                    "ft_available": ft_ok,
                    "available": tested_any,
                    "rag_mcp_method": rag_mcp_method,
                    "scores": scores_by_method,
                    "summary": summarize_model_scores(scores_by_method),
                }
            )
        st = self.state()
        cur_entry = find_model(self.cfg, st["model"])
        cur_aliases = []
        if cur_entry:
            tag = str(cur_entry.get("ollama_tag") or "")
            if tag and tag != st["model"]:
                cur_aliases = [tag]
        cur_scores = load_scores(
            self.cfg, st["model"], st["method"] or "", aliases=cur_aliases
        )
        return {
            "methods": methods,
            "models": models_out,
            "runtime": st,
            "scores": cur_scores,
            "ollama_host": ollama_host_from_cfg(self.cfg),
        }

    def set_runtime(self, model: str | None, method: str | None) -> dict[str, Any]:
        with self._lock:
            if model is None or model == "" or model.lower() == "none":
                self._free_gpu_locked()
                self.model = None
                self.method = None
                self.backend = None
                self.status = "idle"
                self.error = None
                return self.catalog()

            entry = find_model(self.cfg, model)
            if entry is None:
                self.status = "error"
                self.error = f"Unknown model: {model}"
                raise ValueError(self.error)

            method = method or str(viz_section(self.cfg).get("ai_method") or "rag_few_shot")
            method_ids = {m["id"] for m in method_entries(self.cfg)}
            if method not in method_ids:
                raise ValueError(f"Unknown method: {method}")

            if method in FT_METHODS and not ft_available(self.cfg, entry):
                raise ValueError(
                    f"Fine-tuning not available for {model} "
                    "(no adapter under checkpoints/lora/)"
                )

            self.status = "loading"
            self.error = None
            self.model = model
            self.method = method
            try:
                if method in FT_METHODS:
                    self._ensure_hf_locked(entry)
                    self.backend = "hf"
                else:
                    self._stop_hf_locked()
                    tag = str(entry.get("ollama_tag") or model)
                    self._ensure_ollama_locked(tag)
                    self.backend = "ollama"
                self.status = "ready"
            except Exception as exc:
                self.status = "error"
                self.error = str(exc)
                self.backend = None
                raise
            return self.catalog()

    def generate(self, prompt: str) -> str:
        """Low-level generate from a fully built user prompt (ICL / FT)."""
        with self._lock:
            if self.status != "ready" or not self.model or not self.method:
                raise RuntimeError("No model selected (choose a model, or wait until ready)")
            if self.backend == "ollama":
                entry = find_model(self.cfg, self.model)
                tag = str((entry or {}).get("ollama_tag") or self.model)
                ollama = Ollama.from_cfg(ollama_host_from_cfg(self.cfg), self.cfg)
                return (ollama.generate(tag, prompt, self.cfg).content or "").strip()
            if self.backend == "hf":
                return self._hf_generate_locked(prompt)
            raise RuntimeError("Runtime backend not ready")

    def generate_example(self, example, method: str | None = None):
        """Full predict path (RAG + optional MCP refine). Returns Prediction."""
        from src.data import Example
        from src.infer import Prediction, predict
        from src.mcp_agent import predict_with_mcp

        with self._lock:
            if self.status != "ready" or not self.model:
                raise RuntimeError("No model selected")
            method = method or self.method or "rag_few_shot"
            if not isinstance(example, Example):
                raise TypeError("example must be src.data.Example")
            if self.backend == "hf":
                from src.methods import build_prompt_for_example

                prompt = build_prompt_for_example(
                    example, self.cfg, method=method, model=self.model
                )
                text = self._hf_generate_locked(prompt)
                from src.infer import extract_query

                return Prediction(
                    index=example.index,
                    nl=example.nl,
                    gold_query=example.gold_query,
                    bbox=example.bbox,
                    raw_output=text,
                    pred_query=extract_query(text) or text,
                    model=self.model or "",
                    inference_seconds=None,
                    gpu="cuda",
                )
            entry = find_model(self.cfg, self.model)
            tag = str((entry or {}).get("ollama_tag") or self.model)
            ollama = Ollama.from_cfg(ollama_host_from_cfg(self.cfg), self.cfg)
            if method in MCP_METHODS:
                return predict_with_mcp(
                    example,
                    tag,
                    ollama,
                    self.cfg,
                    method=method,
                    gpu="cuda",
                    cancel_check=self.is_cancelled,
                )
            if self.is_cancelled():
                from src.mcp_agent import InferenceCancelled

                raise InferenceCancelled("cancelled before generate")
            return predict(example, tag, ollama, self.cfg, gpu="cuda", method=method)

    def free_gpu(self) -> None:
        with self._lock:
            self._free_gpu_locked()
            self.model = None
            self.method = None
            self.backend = None
            self.status = "idle"
            self.error = None

    # ── GPU free ───────────────────────────────────────────────────────────

    def _free_gpu_locked(self) -> None:
        self._stop_hf_locked()
        self._stop_all_ollama_models_locked()
        self._warm_ollama = None

    def _stop_hf_locked(self) -> None:
        proc = self._hf_proc
        self._hf_proc = None
        self._hf_key = None
        if proc is None:
            return
        try:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        except Exception:
            pass
        # Give CUDA a moment to release
        time.sleep(1.0)

    def _stop_all_ollama_models_locked(self) -> None:
        host = ollama_host_from_cfg(self.cfg)
        ollama = Ollama.from_cfg(host, self.cfg)
        if not ollama.up():
            return
        tags = []
        for entry in model_entries(self.cfg):
            tags.append(str(entry.get("ollama_tag") or entry["id"]))
        if self._warm_ollama:
            tags.append(self._warm_ollama)
        for tag in dict.fromkeys(tags):
            self._ollama_stop(tag)
        # Also unload anything currently listed as running
        try:
            r = requests.get(f"{host}/api/ps", timeout=5)
            if r.ok:
                for m in r.json().get("models") or []:
                    name = m.get("name") or m.get("model")
                    if name:
                        self._ollama_stop(name)
        except requests.RequestException:
            pass

    def _ollama_stop(self, tag: str) -> None:
        host = ollama_host_from_cfg(self.cfg)
        # Prefer CLI when available (immediate unload)
        exe = shutil.which("ollama")
        if exe:
            try:
                subprocess.run(
                    [exe, "stop", tag],
                    check=False,
                    capture_output=True,
                    timeout=60,
                )
            except Exception:
                pass
        try:
            requests.post(
                f"{host}/api/generate",
                json={"model": tag, "keep_alive": 0, "prompt": ""},
                timeout=30,
            )
        except requests.RequestException:
            pass

    # ── Ollama ─────────────────────────────────────────────────────────────

    def _ensure_ollama_serve_locked(self) -> Ollama:
        host = ollama_host_from_cfg(self.cfg)
        ollama = Ollama.from_cfg(host, self.cfg)
        if ollama.up():
            return ollama
        listen = host.replace("https://", "").replace("http://", "").rstrip("/")
        # Do not auto-spawn: a failed background serve just confuses the UI.
        # Start Ollama once on Cyto, then load models from MapLibre.
        raise RuntimeError(
            f"Ollama is not reachable at {host}. Start it first:\n"
            f"  mkdir -p ~/ai-user-centred-maps/logs\n"
            f"  export OLLAMA_HOST={listen}\n"
            f"  nohup ollama serve >~/ai-user-centred-maps/logs/ollama.out 2>&1 &\n"
            f"  curl -sf http://{listen}/api/tags | head"
        )

    def _ensure_ollama_locked(self, tag: str) -> None:
        ollama = self._ensure_ollama_serve_locked()
        # Unload previous warm model if different
        if self._warm_ollama and self._warm_ollama != tag:
            self._ollama_stop(self._warm_ollama)
        # Pull if missing
        try:
            available = ollama.list_models()
        except Exception:
            available = []
        ok = any(name == tag or name.startswith(tag + ":") for name in available)
        if not ok:
            exe = shutil.which("ollama")
            if not exe:
                raise RuntimeError(f"Model '{tag}' not found and ollama CLI missing")
            pull = subprocess.run(
                [exe, "pull", tag],
                check=False,
                capture_output=True,
                text=True,
                timeout=3600,
            )
            if pull.returncode != 0:
                raise RuntimeError(
                    f"ollama pull {tag} failed: {(pull.stderr or pull.stdout or '')[:500]}"
                )
            ollama._models_checked.discard(tag)  # type: ignore[attr-defined]
        # Warm load with keep_alive
        host = ollama_host_from_cfg(self.cfg)
        r = requests.post(
            f"{host}/api/chat",
            json={
                "model": tag,
                "messages": [{"role": "user", "content": "ping"}],
                "stream": False,
                "keep_alive": "24h",
                "options": {"num_predict": 1},
            },
            timeout=int(self.cfg.get("generation", {}).get("ollama_timeout_seconds", 600)),
        )
        if not r.ok:
            raise RuntimeError(f"Failed to load Ollama model {tag}: {r.text[:300]}")
        self._warm_ollama = tag

    # ── HF worker ──────────────────────────────────────────────────────────

    def _hf_port(self) -> int:
        return int(viz_section(self.cfg).get("hf_worker_port") or 4115)

    def _hf_url(self) -> str:
        return f"http://127.0.0.1:{self._hf_port()}"

    def _ensure_hf_locked(self, entry: dict) -> None:
        # Free Ollama VRAM first
        self._stop_all_ollama_models_locked()
        self._warm_ollama = None

        base = entry.get("hf_base")
        adapter = adapter_path(self.cfg, entry)
        if not base or adapter is None:
            raise RuntimeError(f"No HF base/adapter configured for {entry.get('id')}")
        load4 = bool(entry.get("ft_load_in_4bit"))
        key = (str(base), str(adapter), load4)
        if (
            self._hf_proc is not None
            and self._hf_proc.poll() is None
            and self._hf_key == key
            and self._hf_healthy()
        ):
            return

        self._stop_hf_locked()
        cmd = [
            sys.executable,
            str(ROOT / "viz" / "hf_worker.py"),
            "--base",
            str(base),
            "--adapter",
            str(adapter),
            "--port",
            str(self._hf_port()),
            "--host",
            "127.0.0.1",
        ]
        if load4:
            cmd.append("--load-in-4bit")
        self._hf_proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        self._hf_key = key
        deadline = time.time() + 900
        while time.time() < deadline:
            if self._hf_proc.poll() is not None:
                out = ""
                try:
                    out = self._hf_proc.stdout.read() if self._hf_proc.stdout else ""
                except Exception:
                    pass
                raise RuntimeError(
                    f"HF worker exited early (code {self._hf_proc.returncode}): {out[-800:]}"
                )
            if self._hf_healthy():
                return
            time.sleep(1.0)
        raise RuntimeError("Timed out waiting for HF+LoRA worker to become ready")

    def _hf_healthy(self) -> bool:
        try:
            r = requests.get(f"{self._hf_url()}/health", timeout=3)
            return r.ok and bool(r.json().get("ok"))
        except requests.RequestException:
            return False

    def _hf_generate_locked(self, prompt: str) -> str:
        if not self._hf_healthy():
            raise RuntimeError("HF worker is not ready")
        r = requests.post(
            f"{self._hf_url()}/generate",
            json={
                "prompt": prompt,
                "max_new_tokens": int(
                    self.cfg.get("generation", {}).get("max_tokens") or 1024
                ),
            },
            timeout=int(self.cfg.get("generation", {}).get("ollama_timeout_seconds", 600)),
        )
        payload = r.json() if r.content else {}
        if not r.ok:
            raise RuntimeError(payload.get("error") or f"HF generate failed ({r.status_code})")
        return (payload.get("text") or "").strip()


# Module-level singleton set by the server
MANAGER: RuntimeManager | None = None


def get_manager() -> RuntimeManager:
    if MANAGER is None:
        raise RuntimeError("RuntimeManager not initialized")
    return MANAGER
