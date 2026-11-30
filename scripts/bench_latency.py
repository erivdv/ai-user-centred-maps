#!/usr/bin/env python3
"""Comparable latency bench on one Cyto GPU (subsample of DEV)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_settings  # noqa: E402
from src.data import Example, load_split  # noqa: E402
from src.infer import Ollama, Prediction, detect_inference_gpu, extract_query  # noqa: E402
from src.methods import (  # noqa: E402
    FT_METHODS,
    MCP_METHODS,
    RAG_METHODS,
    build_prompt_for_example,
)

SKIP_METHOD_DIRS = set(MCP_METHODS) | {"mean_inference_summary"}
SKIP_FILENAMES = {"mean_inference_summary.json"}


@dataclass
class Job:
    method: str
    model: str
    source_path: Path
    backend: str  # "ollama" | "hf_lora" | "not_pursued"


@dataclass
class CellResult:
    method: str
    model: str
    backend: str
    source_path: str
    n: int
    warmup: int
    seed: int
    gpu: str | None
    ollama_context_length: int | None
    mean_s: float | None
    median_s: float | None
    p90_s: float | None
    min_s: float | None
    max_s: float | None
    n_ok: int
    n_fail: int
    times_s: list[float]
    status: str
    note: str = ""


def _context_length_for_method(method: str) -> int:
    """Match submit.sh defaults so latency reflects generation settings."""
    if method in ("rag_few_shot_k200", "rag_few_shot_k150"):
        return 65536
    if method == "rag_few_shot_k100":
        return 32768
    if method in (
        "rag_few_shot_k50",
        "rag_few_shot_k40",
        "rag_mcp_k50",
        "rag_mcp_k40",
        "rag_mcp_k30",
    ):
        return 16384
    return 8192


def _is_mcp_method(method: str) -> bool:
    return method == "mcp" or method.startswith("rag_mcp")


def _read_model(path: Path) -> str | None:
    try:
        if path.suffix == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                m = row.get("model")
                return str(m) if m else None
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("model"):
            return str(data["model"])
        rows = data if isinstance(data, list) else data.get("rows") or []
        if rows and rows[0].get("model"):
            return str(rows[0]["model"])
    except (OSError, json.JSONDecodeError, TypeError, KeyError, IndexError):
        return None
    return None


def _discover_jobs(
    cfg: dict[str, Any], split: str, *, include_mcp: bool = False
) -> list[Job]:
    queries = Path(cfg["queries_path"])
    jobs: list[Job] = []
    seen: set[tuple[str, str]] = set()

    gen_root = queries / "generations"
    if gen_root.is_dir():
        for method_dir in sorted(gen_root.iterdir()):
            if not method_dir.is_dir():
                continue
            method = method_dir.name
            if method == "mean_inference_summary":
                continue
            if _is_mcp_method(method) and not include_mcp:
                continue
            if method in SKIP_METHOD_DIRS and not (
                include_mcp and _is_mcp_method(method)
            ):
                continue
            for path in sorted(method_dir.glob(f"*_{split}.json")):
                if path.name in SKIP_FILENAMES:
                    continue
                model = _read_model(path)
                if not model:
                    print(f"SKIP (no model field): {path}", flush=True)
                    continue
                key = (method, model)
                if key in seen:
                    continue
                seen.add(key)
                backend = "hf_lora" if method in FT_METHODS else "ollama"
                jobs.append(Job(method=method, model=model, source_path=path, backend=backend))

    # Abandoned / not-pursued models: time as zero_shot (latency of the model itself)
    np_dir = queries / "not_pursued"
    if np_dir.is_dir():
        for path in sorted(np_dir.glob(f"*_{split}.json")):
            if path.name in SKIP_FILENAMES:
                continue
            model = _read_model(path)
            if not model:
                print(f"SKIP (no model field): {path}", flush=True)
                continue
            key = ("not_pursued", model)
            if key in seen:
                continue
            seen.add(key)
            jobs.append(
                Job(
                    method="zero_shot",
                    model=model,
                    source_path=path,
                    backend="not_pursued",
                )
            )

    return jobs


def _pick_indices(examples: list[Example], n: int, seed: int) -> list[int]:
    idxs = [ex.index for ex in examples]
    rng = random.Random(seed)
    if n >= len(idxs):
        return sorted(idxs)
    return sorted(rng.sample(idxs, n))


def _summarize_times(times: list[float]) -> dict[str, float | None]:
    if not times:
        return {"mean_s": None, "median_s": None, "p90_s": None, "min_s": None, "max_s": None}
    s = sorted(times)
    p90_i = min(len(s) - 1, max(0, int(round(0.9 * (len(s) - 1)))))
    return {
        "mean_s": round(float(statistics.fmean(times)), 3),
        "median_s": round(float(statistics.median(times)), 3),
        "p90_s": round(float(s[p90_i]), 3),
        "min_s": round(float(min(times)), 3),
        "max_s": round(float(max(times)), 3),
    }


def _viz_models(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return list(cfg.get("viz", {}).get("models") or [])


def _resolve_ft(cfg: dict[str, Any], model_label: str) -> tuple[str, Path] | None:
    """Map qwen2.5-coder:7b-lora → (hf_base, adapter_dir)."""
    base_id = re.sub(r"-lora$", "", model_label)
    safe = base_id.replace(":", "_").replace("/", "_").replace(".", "_")
    for m in _viz_models(cfg):
        mid = str(m.get("id") or "")
        adapter = m.get("ft_adapter")
        hf_base = m.get("hf_base")
        if not adapter or not hf_base:
            continue
        if mid == base_id or mid.replace(":", "_").replace(".", "_") == safe:
            return str(hf_base), ROOT / str(adapter)
        if Path(str(adapter)).name == safe or safe in Path(str(adapter)).name:
            return str(hf_base), ROOT / str(adapter)
    return None


def _run_ollama_cell(
    job: Job,
    examples_by_idx: dict[int, Example],
    indices: list[int],
    warmup: int,
    cfg: dict[str, Any],
    ollama: Ollama,
) -> CellResult:
    ctx = _context_length_for_method(job.method)
    os.environ["OLLAMA_CONTEXT_LENGTH"] = str(ctx)
    gpu = detect_inference_gpu(job.model)
    method = job.method
    timed_idx = indices[warmup:] if warmup else indices
    label_method = method if job.backend != "not_pursued" else "not_pursued/zero_shot"

    # Fail fast: do not burn n×50 attempts when the tag is not pulled
    try:
        available = set(ollama.list_models())
    except Exception as exc:
        available = set()
        print(f"  WARN could not list Ollama models: {exc}", flush=True)
    if available and job.model not in available:
        note = f"model not in Ollama; run: ollama pull {job.model}"
        print(f"  SKIP {note}", flush=True)
        return CellResult(
            method=label_method,
            model=job.model,
            backend=job.backend,
            source_path=str(job.source_path),
            n=len(timed_idx),
            warmup=warmup,
            seed=-1,
            gpu=gpu,
            ollama_context_length=ctx,
            mean_s=None,
            median_s=None,
            p90_s=None,
            min_s=None,
            max_s=None,
            n_ok=0,
            n_fail=len(timed_idx),
            times_s=[],
            status="failed",
            note=note,
        )

    from src.infer import predict as infer_predict

    use_full_predict = _is_mcp_method(method)

    def _one(ex: Example) -> None:
        if use_full_predict:
            infer_predict(ex, job.model, ollama, cfg, gpu=gpu, method=method)
        else:
            gen = ollama.generate(
                job.model,
                build_prompt_for_example(ex, cfg, method=method, model=job.model),
                cfg,
            )
            _ = extract_query(gen.content)

    # Warmup (discarded)
    for i, idx in enumerate(indices[:warmup]):
        ex = examples_by_idx[idx]
        try:
            _one(ex)
            print(f"  warmup {i+1}/{warmup} idx={idx} ok", flush=True)
        except Exception as exc:
            print(f"  warmup {i+1}/{warmup} idx={idx} FAIL {exc}", flush=True)

    times: list[float] = []
    n_fail = 0
    last_err = ""
    for j, idx in enumerate(timed_idx, start=1):
        ex = examples_by_idx[idx]
        try:
            t0 = time.perf_counter()
            _one(ex)
            elapsed = time.perf_counter() - t0
            times.append(round(elapsed, 4))
            print(f"  {j}/{len(timed_idx)} idx={idx} {elapsed:.2f}s", flush=True)
        except Exception as exc:
            n_fail += 1
            last_err = f"{type(exc).__name__}: {exc}"
            print(f"  {j}/{len(timed_idx)} idx={idx} FAIL {last_err}", flush=True)
            # Same missing-model error on every call — abort the cell
            if "not found in Ollama" in str(exc):
                print("  aborting cell (model missing)", flush=True)
                break

    stats = _summarize_times(times)
    return CellResult(
        method=label_method,
        model=job.model,
        backend=job.backend,
        source_path=str(job.source_path),
        n=len(timed_idx),
        warmup=warmup,
        seed=-1,
        gpu=gpu,
        ollama_context_length=ctx,
        mean_s=stats["mean_s"],  # type: ignore[arg-type]
        median_s=stats["median_s"],  # type: ignore[arg-type]
        p90_s=stats["p90_s"],  # type: ignore[arg-type]
        min_s=stats["min_s"],  # type: ignore[arg-type]
        max_s=stats["max_s"],  # type: ignore[arg-type]
        n_ok=len(times),
        n_fail=n_fail if times else len(timed_idx),
        times_s=times,
        status="ok" if times and n_fail == 0 else ("partial" if times else "failed"),
        note=last_err if (not times and last_err) else "",
    )


def _run_hf_lora_cell(
    job: Job,
    examples_by_idx: dict[int, Example],
    indices: list[int],
    warmup: int,
    cfg: dict[str, Any],
) -> CellResult:
    resolved = _resolve_ft(cfg, job.model)
    if not resolved:
        return CellResult(
            method=job.method,
            model=job.model,
            backend=job.backend,
            source_path=str(job.source_path),
            n=0,
            warmup=warmup,
            seed=-1,
            gpu=None,
            ollama_context_length=None,
            mean_s=None,
            median_s=None,
            p90_s=None,
            min_s=None,
            max_s=None,
            n_ok=0,
            n_fail=0,
            times_s=[],
            status="skipped",
            note="no hf_base/ft_adapter mapping in settings.yaml",
        )
    hf_base, adapter = resolved
    if not adapter.is_dir():
        return CellResult(
            method=job.method,
            model=job.model,
            backend=job.backend,
            source_path=str(job.source_path),
            n=0,
            warmup=warmup,
            seed=-1,
            gpu=None,
            ollama_context_length=None,
            mean_s=None,
            median_s=None,
            p90_s=None,
            min_s=None,
            max_s=None,
            n_ok=0,
            n_fail=0,
            times_s=[],
            status="skipped",
            note=f"missing adapter dir: {adapter}",
        )

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        return CellResult(
            method=job.method,
            model=job.model,
            backend=job.backend,
            source_path=str(job.source_path),
            n=0,
            warmup=warmup,
            seed=-1,
            gpu=None,
            ollama_context_length=None,
            mean_s=None,
            median_s=None,
            p90_s=None,
            min_s=None,
            max_s=None,
            n_ok=0,
            n_fail=0,
            times_s=[],
            status="skipped",
            note=f"FT deps missing ({exc}); pip install -r requirements-ft.txt",
        )

    load_in_4bit = True
    base_id = re.sub(r"-lora$", "", job.model)
    for m in _viz_models(cfg):
        if str(m.get("id") or "") == base_id:
            load_in_4bit = bool(m.get("ft_load_in_4bit", True))
            break

    print(f"  loading HF base={hf_base} adapter={adapter} 4bit={load_in_4bit}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(hf_base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": "auto" if torch.cuda.is_available() else None,
    }
    if load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    elif torch.cuda.is_available():
        load_kwargs["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(hf_base, **load_kwargs)
    model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()

    from src.infer import SYSTEM_PROMPT

    def _chat(user_text: str) -> str:
        if getattr(tokenizer, "chat_template", None):
            try:
                return tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_text},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        return f"{SYSTEM_PROMPT}\n\n{user_text}\n"

    def _one(ex: Example) -> float:
        user_text = build_prompt_for_example(ex, cfg, method=job.method, model=job.model)
        prompt = _chat(user_text)
        t0 = time.perf_counter()
        inputs = tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=int(cfg.get("generation", {}).get("max_tokens", 1024)),
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        _ = out
        return time.perf_counter() - t0

    for i, idx in enumerate(indices[:warmup]):
        try:
            elapsed = _one(examples_by_idx[idx])
            print(f"  warmup {i+1}/{warmup} idx={idx} {elapsed:.2f}s", flush=True)
        except Exception as exc:
            print(f"  warmup FAIL {exc}", flush=True)

    timed_idx = indices[warmup:] if warmup else indices
    times: list[float] = []
    n_fail = 0
    for j, idx in enumerate(timed_idx, start=1):
        try:
            elapsed = _one(examples_by_idx[idx])
            times.append(round(elapsed, 4))
            print(f"  {j}/{len(timed_idx)} idx={idx} {elapsed:.2f}s", flush=True)
        except Exception as exc:
            n_fail += 1
            print(f"  {j}/{len(timed_idx)} idx={idx} FAIL {exc}", flush=True)

    # Free VRAM before next FT / Ollama model
    try:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    stats = _summarize_times(times)
    return CellResult(
        method=job.method,
        model=job.model,
        backend=job.backend,
        source_path=str(job.source_path),
        n=len(timed_idx),
        warmup=warmup,
        seed=-1,
        gpu="cuda" if __import__("torch").cuda.is_available() else "cpu",
        ollama_context_length=None,
        mean_s=stats["mean_s"],  # type: ignore[arg-type]
        median_s=stats["median_s"],  # type: ignore[arg-type]
        p90_s=stats["p90_s"],  # type: ignore[arg-type]
        min_s=stats["min_s"],  # type: ignore[arg-type]
        max_s=stats["max_s"],  # type: ignore[arg-type]
        n_ok=len(times),
        n_fail=n_fail,
        times_s=times,
        status="ok" if times and n_fail == 0 else ("partial" if times else "failed"),
    )


def _load_done(out_json: Path) -> set[tuple[str, str]]:
    if not out_json.exists():
        return set()
    try:
        data = json.loads(out_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    done: set[tuple[str, str]] = set()
    for cell in data.get("cells") or []:
        if cell.get("status") in ("ok", "partial", "skipped"):
            done.add((str(cell.get("method")), str(cell.get("model"))))
    return done


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=50, help="Timed examples after warmup (default 50)")
    p.add_argument("--warmup", type=int, default=2, help="Discarded warmup examples (default 2)")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for DEV index subsample")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--host", default=None, help="Ollama host (else OLLAMA_HOST / settings)")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "latency" / "cyto_bench.json",
        help="Output JSON path (CSV written alongside)",
    )
    p.add_argument("--dry-run", action="store_true", help="List jobs only")
    p.add_argument(
        "--print-pull",
        action="store_true",
        help="Print unique ollama pull commands for discovered models, then exit",
    )
    p.add_argument("--resume", action="store_true", help="Skip method/model already in --out")
    p.add_argument(
        "--methods",
        default=None,
        help="Comma filter on method folder names (e.g. zero_shot,rag_few_shot_k25)",
    )
    p.add_argument("--skip-ft", action="store_true", help="Skip finetuned_lora* cells")
    p.add_argument("--skip-not-pursued", action="store_true", help="Skip queries/not_pursued")
    p.add_argument(
        "--include-jsonl",
        action="store_true",
        help="Also discover incomplete *_dev.jsonl generation files",
    )
    p.add_argument(
        "--include-mcp",
        action="store_true",
        help="Include mcp / rag_mcp* cells; times full predict() (draft+tools+refine)",
    )
    args = p.parse_args()

    cfg = load_settings()
    examples = load_split(Path(cfg["dataset_path"]), args.split)
    examples_by_idx = {ex.index: ex for ex in examples}
    pick_n = args.n + max(0, args.warmup)
    indices = _pick_indices(examples, pick_n, args.seed)
    print(
        f"Bench: n_timed={args.n} warmup={args.warmup} seed={args.seed} "
        f"indices[:5]={indices[:5]}… total_picked={len(indices)}",
        flush=True,
    )

    jobs = _discover_jobs(cfg, args.split, include_mcp=args.include_mcp)
    if args.include_jsonl:
        gen_root = Path(cfg["queries_path"]) / "generations"
        for method_dir in sorted(gen_root.iterdir()) if gen_root.is_dir() else []:
            method = method_dir.name
            if method == "mean_inference_summary":
                continue
            if _is_mcp_method(method) and not args.include_mcp:
                continue
            if method in SKIP_METHOD_DIRS and not (
                args.include_mcp and _is_mcp_method(method)
            ):
                continue
            for path in sorted(method_dir.glob(f"*_{args.split}.jsonl")):
                model = _read_model(path)
                if not model:
                    continue
                if any(j.method == method and j.model == model for j in jobs):
                    continue
                backend = "hf_lora" if method in FT_METHODS else "ollama"
                jobs.append(Job(method=method, model=model, source_path=path, backend=backend))

    if args.methods:
        allow = {m.strip() for m in args.methods.split(",") if m.strip()}
        jobs = [
            j
            for j in jobs
            if j.method in allow
            or (j.backend == "not_pursued" and "not_pursued" in allow)
        ]
    if args.skip_ft:
        jobs = [j for j in jobs if j.backend != "hf_lora"]
    if args.skip_not_pursued:
        jobs = [j for j in jobs if j.backend != "not_pursued"]

    mcp_note = "MCP included (full predict)" if args.include_mcp else "MCP excluded"
    print(f"Discovered {len(jobs)} cells ({mcp_note})", flush=True)
    for j in jobs:
        print(f"  [{j.backend}] {j.method} | {j.model} <- {j.source_path.name}", flush=True)

    if args.dry_run or args.print_pull:
        models = sorted(
            {
                j.model
                for j in jobs
                if j.backend in ("ollama", "not_pursued") and not str(j.model).endswith("-lora")
            }
        )
        if args.print_pull:
            print("\n# Pull missing models (unique Ollama tags):", flush=True)
            for m in models:
                print(f"ollama pull {m}", flush=True)
            print(
                "\n# Or one loop:\n"
                + "for m in "
                + " ".join(f"'{m}'" for m in models)
                + "; do ollama pull \"$m\"; done",
                flush=True,
            )
        return

    done = _load_done(args.out) if args.resume else set()
    cells: list[dict[str, Any]] = []
    if args.resume and args.out.exists():
        try:
            prev = json.loads(args.out.read_text(encoding="utf-8"))
            cells = list(prev.get("cells") or [])
        except (OSError, json.JSONDecodeError):
            cells = []

    ollama = None
    need_ollama = any(j.backend in ("ollama", "not_pursued") for j in jobs)
    if need_ollama:
        from src.config import env_config

        host = (args.host or os.environ.get("OLLAMA_HOST") or env_config(cfg, "local")["ollama_host"]).rstrip("/")
        if not host.startswith("http"):
            host = "http://" + host
        ollama = Ollama.from_cfg(host, cfg)
        if not ollama.up():
            raise SystemExit(f"Ollama is not running at {ollama.host}")

    # Preload sBERT once if any RAG job
    if any(j.method in RAG_METHODS for j in jobs):
        print("Preloading sBERT / train embeddings…", flush=True)
        from src.methods import DEFAULT_SBERT_MODEL, method_cfg, _sbert_model, _train_nl_embeddings

        mc = method_cfg(cfg, "rag_few_shot")
        sbert = str(mc.get("sbert_model") or DEFAULT_SBERT_MODEL)
        _sbert_model(sbert)
        _train_nl_embeddings(str(cfg["dataset_path"]), sbert)
        print("sBERT ready", flush=True)

    for job in jobs:
        label_method = "not_pursued/zero_shot" if job.backend == "not_pursued" else job.method
        key = (label_method, job.model)
        alt_key = (job.method, job.model)
        if args.resume and (key in done or alt_key in done):
            print(f"RESUME skip {label_method} | {job.model}", flush=True)
            continue

        print(f"\n=== {label_method} | {job.model} ({job.backend}) ===", flush=True)
        if job.backend in ("ollama", "not_pursued"):
            assert ollama is not None
            # not_pursued timed with zero_shot prompts
            run_job = job
            if job.backend == "not_pursued":
                run_job = Job(
                    method="zero_shot",
                    model=job.model,
                    source_path=job.source_path,
                    backend="not_pursued",
                )
            cell = _run_ollama_cell(
                run_job, examples_by_idx, indices, args.warmup, cfg, ollama
            )
            if job.backend == "not_pursued":
                cell.method = "not_pursued/zero_shot"
                cell.note = "timed with zero_shot prompt; source under queries/not_pursued"
        else:
            cell = _run_hf_lora_cell(job, examples_by_idx, indices, args.warmup, cfg)

        cell.seed = args.seed
        cells = [c for c in cells if not (c.get("method") == cell.method and c.get("model") == cell.model)]
        cells.append(asdict(cell))

        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hardware_note": (
                "Single-host Cyto latency subsample; not full DEV EX. "
                "Compare rankings on this file only — do not mix with ALAN gen times."
            ),
            "n_timed": args.n,
            "warmup": args.warmup,
            "seed": args.seed,
            "split": args.split,
            "indices": indices,
            "inference_gpu_env": os.environ.get("INFERENCE_GPU") or os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cells": cells,
        }
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        csv_path = args.out.with_suffix(".csv")
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "method",
                    "model",
                    "backend",
                    "status",
                    "n_ok",
                    "n_fail",
                    "mean_s",
                    "median_s",
                    "p90_s",
                    "min_s",
                    "max_s",
                    "ollama_context_length",
                    "gpu",
                    "note",
                ],
            )
            w.writeheader()
            for c in cells:
                w.writerow({k: c.get(k) for k in w.fieldnames})
        print(f"Saved {args.out} and {csv_path}", flush=True)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
