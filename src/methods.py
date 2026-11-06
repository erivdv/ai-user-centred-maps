"""Prompt methods for Text-to-OverpassQL (ALAN / Ollama).

Methods map to ``prompts/{method}.txt`` and ``queries/generations/{method}/``.

Citations (see docs/CITATIONS.md):
  - zero_shot / few_shot: Staniek et al., Text-to-OverpassQL (TACL 2024)
  - rag_few_shot: Staniek et al. sBERT retrieval (Reimers & Gurevych 2019)
  - formalize: this repo (execution-oriented repair; OverpassNL EX/EXSOFT metrics)
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .data import Example, load_split

# Runnable on ALAN via:  METHOD=<name> ./submit.sh
#                        python -m src.infer --method <name> ...
ALAN_METHODS = (
    "zero_shot",
    "few_shot",
    "rag_few_shot",
    "rag_few_shot_k10",
    "rag_mcp",
    "rag_mcp_k10",
)

# Post-ALAN / needs paper Overpass (cyto) — documented, not default submit
CYTO_METHODS = ("feedback",)

# QLoRA fine-tunes — see FINETUNE.md
FT_METHODS = ("finetuned_lora", "finetuned_lora_rag")

# RAG methods that retrieve train NL exemplars (k from settings.methods.<name>.k)
RAG_METHODS = ("rag_few_shot", "rag_few_shot_k10", "rag_mcp", "rag_mcp_k10", "finetuned_lora_rag")

# MCP refine after RAG draft (needs scripts/start_mcp_servers.sh)
MCP_METHODS = ("rag_mcp", "rag_mcp_k10")

ALL_METHODS = ALAN_METHODS + CYTO_METHODS + FT_METHODS

# Default matches common Sentence-BERT setups (Staniek: sBERT + cosine on NL)
DEFAULT_SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def method_cfg(cfg: dict[str, Any], method: str) -> dict[str, Any]:
    block = (cfg.get("methods") or {}).get(method) or {}
    return dict(block)


def _safe_fill(template: str, **fields: str) -> str:
    """Replace {name} placeholders without str.format (OverpassQL uses {{…}})."""
    out = template
    for key, value in fields.items():
        out = out.replace("{" + key + "}", value)
    return out


@lru_cache(maxsize=4)
def _train_examples(dataset_dir: str) -> tuple[Example, ...]:
    return tuple(load_split(Path(dataset_dir), "train"))


@lru_cache(maxsize=2)
def _sbert_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "rag_few_shot needs sentence-transformers. Install with:\n"
            "  pip install 'sentence-transformers>=2.2.0'"
        ) from exc
    return SentenceTransformer(model_name)


@lru_cache(maxsize=4)
def _train_nl_embeddings(dataset_dir: str, model_name: str) -> np.ndarray:
    """Embed train *NL* only (never gold OverpassQL). Shape (n_train, dim), L2-normalized."""
    train = _train_examples(dataset_dir)
    texts = [ex.nl for ex in train]
    model = _sbert_model(model_name)
    emb = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(emb, dtype=np.float32)


def fixed_exemplars(cfg: dict[str, Any], method: str) -> list[Example]:
    """Pick the first k train rows for the whole run (few_shot).

    Selection ignores gold_query: take train[0:k] in dataset order.
    The same k examples are reused for every eval NL.
    """
    mc = method_cfg(cfg, method)
    k = int(mc.get("k", 5))
    train = list(_train_examples(str(cfg["dataset_path"])))
    if k <= 0:
        return []
    return train[:k]


def retrieve_exemplars(cfg: dict[str, Any], query_nl: str, method: str) -> list[Example]:
    """Pick k train rows per eval NL (rag_few_shot).

    Staniek et al. (TACL 2024): retrieve by sentence-BERT similarity on natural language
    inputs (Reimers & Gurevych 2019), not BLEU/Jaccard and never on gold OverpassQL.

    Cosine similarity via L2-normalized embeddings; top-k (tie-break: lower train index).
    """
    mc = method_cfg(cfg, method)
    k = int(mc.get("k", 5))
    if k <= 0 or not (query_nl or "").strip():
        return []

    dataset_dir = str(cfg["dataset_path"])
    model_name = str(mc.get("sbert_model") or DEFAULT_SBERT_MODEL)
    train = _train_examples(dataset_dir)
    if not train:
        return []

    train_emb = _train_nl_embeddings(dataset_dir, model_name)
    model = _sbert_model(model_name)
    q = model.encode(
        [query_nl],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    q = np.asarray(q, dtype=np.float32).reshape(-1)
    # cosine = dot product when both sides are L2-normalized
    scores = train_emb @ q
    k = min(k, len(train))
    # argpartition then sort the shortlist
    if k < len(scores):
        cand = np.argpartition(-scores, k)[:k]
    else:
        cand = np.arange(len(scores))
    # sort by (-score, index) for stable ties
    cand = sorted(cand.tolist(), key=lambda i: (-float(scores[i]), i))
    return [train[i] for i in cand[:k]]


def format_exemplars(exemplars: list[Example]) -> str:
    """After selection: show Input + Overpass Query (Staniek Appendix D).

    Gold is used here only as the *answer* in the prompt, not to choose which rows.
    """
    blocks: list[str] = []
    for ex in exemplars:
        blocks.append(
            f"Input: {ex.nl}\n"
            f"Overpass Query:\n{ex.gold_query.strip()}\n"
        )
    return "\n".join(blocks).rstrip()


def build_prompt_for_example(
    example: Example,
    cfg: dict[str, Any],
    method: str = "zero_shot",
) -> str:
    if method not in ALAN_METHODS and method not in CYTO_METHODS:
        # Allow custom prompt files still
        pass

    prompt_file = cfg["root"] / "prompts" / f"{method}.txt"
    if not prompt_file.is_file():
        prompt_file = cfg["prompt_path"]
    template = prompt_file.read_text(encoding="utf-8")

    if method == "few_shot":
        exemplars = fixed_exemplars(cfg, method)
        return _safe_fill(
            template,
            examples=format_exemplars(exemplars),
            nl_input=example.nl,
        )

    if method in RAG_METHODS:
        # Each RAG* method has its own k in settings; FT+RAG reuses rag_few_shot k unless set
        retrieve_as = method
        if method == "finetuned_lora_rag" and not method_cfg(cfg, method).get("k"):
            retrieve_as = "rag_few_shot"
        exemplars = retrieve_exemplars(cfg, example.nl, retrieve_as)
        return _safe_fill(
            template,
            examples=format_exemplars(exemplars),
            nl_input=example.nl,
        )

    # zero_shot and any single-placeholder prompts
    return _safe_fill(template, nl_input=example.nl)


def prompt_fingerprint(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
