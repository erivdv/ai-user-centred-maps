"""Prompt methods for Text-to-OverpassQL (ALAN / Ollama).

Outputs go to ``queries/generations/{method}/``. Prompt text is shared
(see ``resolve_prompt_path``): k / MCP only change retrieval, not the template file.

Citations (see docs/CITATIONS.md):
  - zero_shot / few_shot: Staniek et al., Text-to-OverpassQL (TACL 2024)
  - rag_few_shot: Staniek et al. sBERT retrieval (Reimers & Gurevych 2019)
  - formalize: this repo (execution-oriented repair; OverpassNL EX/EXSOFT metrics)
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .data import Example, load_extra_split, load_split

# Runnable on ALAN via:  METHOD=<name> ./submit.sh
#                        python -m src.infer --method <name> ...
ALAN_METHODS = (
    "zero_shot",
    "few_shot",
    "rag_few_shot",
    "rag_few_shot_k10",
    "rag_few_shot_k15",
    "rag_few_shot_k20",
    "rag_few_shot_k25",
    "rag_few_shot_k30",
    "rag_few_shot_k40",
    "rag_few_shot_k50",
    "rag_few_shot_k100",
    "rag_few_shot_k150",
    "rag_few_shot_k200",
    "mcp",
    "rag_mcp",
    "rag_mcp_k10",
    "rag_mcp_k20",
    "rag_mcp_k30",
    "rag_mcp_k40",
    "rag_mcp_k50",
)

# Post-ALAN / needs paper Overpass (cyto) — documented, not default submit
CYTO_METHODS = ("feedback",)

# QLoRA fine-tunes — see FINETUNE.md
FT_METHODS = ("finetuned_lora", "finetuned_lora_rag")

# RAG methods that retrieve train NL exemplars (k from settings.methods.<name>.k)
RAG_METHODS = (
    "rag_few_shot",
    "rag_few_shot_k10",
    "rag_few_shot_k15",
    "rag_few_shot_k20",
    "rag_few_shot_k25",
    "rag_few_shot_k30",
    "rag_few_shot_k40",
    "rag_few_shot_k50",
    "rag_few_shot_k100",
    "rag_few_shot_k150",
    "rag_few_shot_k200",
    "rag_mcp",
    "rag_mcp_k10",
    "rag_mcp_k20",
    "rag_mcp_k30",
    "rag_mcp_k40",
    "rag_mcp_k50",
    "finetuned_lora_rag",
)

# MCP refine after draft (needs scripts/start_mcp_servers.sh)
# mcp = zero-shot draft; rag_mcp* = RAG draft with k from settings
MCP_METHODS = (
    "mcp",
    "rag_mcp",
    "rag_mcp_k10",
    "rag_mcp_k20",
    "rag_mcp_k30",
    "rag_mcp_k40",
    "rag_mcp_k50",
)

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


def _feedback_dir(dataset_dir: str, pair_feedback_dir: str = "") -> Path:
    """Directory for MapLibre confirmed/rejected pairs (not OverpassNL train)."""
    if pair_feedback_dir:
        return Path(pair_feedback_dir)
    return Path(dataset_dir).parent / "pair_feedback"


def pair_feedback_dir_from_cfg(cfg: dict[str, Any]) -> str:
    return str(cfg.get("pair_feedback_path") or (Path(cfg["root"]) / "pair_feedback"))


def _confirmed_fingerprint(pair_feedback_dir: str) -> str:
    """mtime/size (or missing) for confirmed files — detects rm/edit without restart."""
    d = Path(pair_feedback_dir) if pair_feedback_dir else None
    if not d:
        return ""
    parts: list[str] = []
    for suf in ("nl", "query", "bbox"):
        p = d / f"dataset.confirmed.{suf}"
        if p.is_file():
            st = p.stat()
            parts.append(f"{suf}:{st.st_mtime_ns}:{st.st_size}")
        else:
            parts.append(f"{suf}:missing")
    return "|".join(parts)


_feedback_cache_fp: str | None = None


def ensure_feedback_caches_fresh(cfg: dict[str, Any] | None = None) -> None:
    """Clear RAG caches when pair_feedback/dataset.confirmed.* changes or is deleted."""
    global _feedback_cache_fp
    if cfg is None:
        return
    if not include_confirmed_from_cfg(cfg):
        return
    fp = _confirmed_fingerprint(pair_feedback_dir_from_cfg(cfg))
    if _feedback_cache_fp != fp:
        clear_retrieval_caches()
        _feedback_cache_fp = fp


@lru_cache(maxsize=8)
def _train_examples(
    dataset_dir: str,
    include_confirmed: bool = False,
    pair_feedback_dir: str = "",
) -> tuple[Example, ...]:
    base = tuple(load_split(Path(dataset_dir), "train"))
    if not include_confirmed:
        return base
    extra = load_extra_split(_feedback_dir(dataset_dir, pair_feedback_dir), "confirmed")
    if not extra:
        return base
    offset = len(base)
    merged = list(base)
    for i, ex in enumerate(extra):
        merged.append(
            Example(
                index=offset + i,
                nl=ex.nl,
                gold_query=ex.gold_query,
                bbox=ex.bbox,
            )
        )
    return tuple(merged)


def include_confirmed_from_cfg(cfg: dict[str, Any]) -> bool:
    return bool(retrieval_cfg(cfg).get("include_confirmed"))


def clear_retrieval_caches() -> None:
    """Drop in-process train / embedding / BM25 caches after confirmed pairs change."""
    global _feedback_cache_fp
    _train_examples.cache_clear()
    _train_nl_embeddings.cache_clear()
    _bm25_index.cache_clear()
    _feedback_cache_fp = None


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


@lru_cache(maxsize=8)
def _train_nl_embeddings(
    dataset_dir: str,
    model_name: str,
    include_confirmed: bool = False,
    pair_feedback_dir: str = "",
) -> np.ndarray:
    """Embed train *NL* only (never gold OverpassQL). Shape (n_train, dim), L2-normalized."""
    train = _train_examples(dataset_dir, include_confirmed, pair_feedback_dir)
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


def retrieval_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("retrieval") or {})


def resolve_retrieval_k(
    cfg: dict[str, Any], method: str, model: str | None = None
) -> int:
    """Resolve k from method block, optionally overridden by ``retrieval.k_by_model``."""
    mc = method_cfg(cfg, method)
    k = int(mc.get("k", 5))
    overrides = retrieval_cfg(cfg).get("k_by_model") or {}
    if model and isinstance(overrides, dict) and model in overrides:
        k = int(overrides[model])
    return max(0, k)


def fixed_exemplars(cfg: dict[str, Any], method: str) -> list[Example]:
    """Pick the first k train rows for the whole run (few_shot).

    Selection ignores gold_query: take train[0:k] in dataset order.
    The same k examples are reused for every eval NL.
    """
    ensure_feedback_caches_fresh(cfg)
    k = resolve_retrieval_k(cfg, method)
    train = list(
        _train_examples(
            str(cfg["dataset_path"]),
            include_confirmed_from_cfg(cfg),
            pair_feedback_dir_from_cfg(cfg),
        )
    )
    if k <= 0:
        return []
    return train[:k]


_TOKEN_RE = re.compile(r"[a-z0-9_]+", re.I)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


@lru_cache(maxsize=8)
def _bm25_index(
    dataset_dir: str,
    include_confirmed: bool = False,
    pair_feedback_dir: str = "",
) -> tuple[list[dict[str, int]], list[int], dict[str, int], float]:
    """Return (tf_list, doc_len, df, avgdl) for train NL texts."""
    train = _train_examples(dataset_dir, include_confirmed, pair_feedback_dir)
    tfs: list[dict[str, int]] = []
    lengths: list[int] = []
    df: dict[str, int] = {}
    for ex in train:
        toks = _tokenize(ex.nl)
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        tfs.append(tf)
        lengths.append(len(toks))
        for t in tf:
            df[t] = df.get(t, 0) + 1
    avgdl = (sum(lengths) / len(lengths)) if lengths else 0.0
    return tfs, lengths, df, float(avgdl)


def _bm25_scores(
    query_nl: str,
    dataset_dir: str,
    *,
    k1: float,
    b: float,
    include_confirmed: bool = False,
    pair_feedback_dir: str = "",
) -> np.ndarray:
    tfs, lengths, df, avgdl = _bm25_index(
        dataset_dir, include_confirmed, pair_feedback_dir
    )
    n = len(tfs)
    q_terms = _tokenize(query_nl)
    scores = np.zeros(n, dtype=np.float32)
    if not q_terms or n == 0 or avgdl <= 0:
        return scores
    import math

    for i, tf in enumerate(tfs):
        dl = lengths[i] or 1
        s = 0.0
        for term in q_terms:
            f = tf.get(term, 0)
            if not f:
                continue
            n_t = df.get(term, 0)
            idf = math.log(1.0 + (n - n_t + 0.5) / (n_t + 0.5))
            denom = f + k1 * (1.0 - b + b * dl / avgdl)
            s += idf * (f * (k1 + 1.0)) / denom
        scores[i] = s
    return scores


def _mmr_select(
    cand: list[int],
    *,
    relevance: np.ndarray,
    emb: np.ndarray,
    k: int,
    lam: float,
) -> list[int]:
    """Maximal Marginal Relevance over candidate indices."""
    if k <= 0 or not cand:
        return []
    selected: list[int] = []
    remaining = list(cand)
    while remaining and len(selected) < k:
        best_i = remaining[0]
        best_score = -1e18
        for i in remaining:
            rel = float(relevance[i])
            if not selected:
                div = 0.0
            else:
                sims = [float(emb[i] @ emb[j]) for j in selected]
                div = max(sims) if sims else 0.0
            score = lam * rel - (1.0 - lam) * div
            if score > best_score or (score == best_score and i < best_i):
                best_score = score
                best_i = i
        selected.append(best_i)
        remaining.remove(best_i)
    return selected


def retrieve_exemplar_records(
    cfg: dict[str, Any],
    query_nl: str,
    method: str,
    *,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Pick k train rows with similarity scores (for prompts + viz inspector)."""
    ensure_feedback_caches_fresh(cfg)
    k = resolve_retrieval_k(cfg, method, model=model)
    if k <= 0 or not (query_nl or "").strip():
        return []

    dataset_dir = str(cfg["dataset_path"])
    fb_dir = pair_feedback_dir_from_cfg(cfg)
    mc = method_cfg(cfg, method)
    model_name = str(mc.get("sbert_model") or DEFAULT_SBERT_MODEL)
    include_confirmed = include_confirmed_from_cfg(cfg)
    train = _train_examples(dataset_dir, include_confirmed, fb_dir)
    if not train:
        return []

    train_emb = _train_nl_embeddings(
        dataset_dir, model_name, include_confirmed, fb_dir
    )
    sbert = _sbert_model(model_name)
    q = sbert.encode(
        [query_nl],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    q = np.asarray(q, dtype=np.float32).reshape(-1)
    dense = train_emb @ q

    rcfg = retrieval_cfg(cfg)
    hybrid = dict(rcfg.get("hybrid") or {})
    if hybrid.get("enabled"):
        bm25 = _bm25_scores(
            query_nl,
            dataset_dir,
            k1=float(hybrid.get("bm25_k1", 1.5)),
            b=float(hybrid.get("bm25_b", 0.75)),
            include_confirmed=include_confirmed,
            pair_feedback_dir=fb_dir,
        )
        max_b = float(bm25.max()) if len(bm25) else 0.0
        bm25_n = (bm25 / max_b) if max_b > 0 else bm25
        dw = float(hybrid.get("dense_weight", 0.7))
        bw = float(hybrid.get("bm25_weight", 0.3))
        scores = dw * dense + bw * bm25_n
    else:
        scores = dense

    n = len(train)
    k = min(k, n)
    mmr = dict(rcfg.get("mmr") or {})
    if mmr.get("enabled"):
        mult = max(1, int(mmr.get("candidate_multiplier", 3)))
        pool = min(n, max(k, k * mult))
    else:
        pool = k

    if pool < n:
        cand = np.argpartition(-scores, pool)[:pool]
    else:
        cand = np.arange(n)
    cand_list = sorted(cand.tolist(), key=lambda i: (-float(scores[i]), i))

    if mmr.get("enabled"):
        lam = float(mmr.get("lambda", 0.7))
        chosen = _mmr_select(
            cand_list, relevance=scores, emb=train_emb, k=k, lam=lam
        )
    else:
        chosen = cand_list[:k]

    out: list[dict[str, Any]] = []
    for rank, i in enumerate(chosen):
        ex = train[i]
        out.append(
            {
                "rank": rank,
                "index": int(ex.index),
                "nl": ex.nl,
                "gold_query": ex.gold_query,
                "bbox": ex.bbox,
                "score": round(float(scores[i]), 4),
            }
        )
    return out


def retrieve_exemplars(
    cfg: dict[str, Any],
    query_nl: str,
    method: str,
    *,
    model: str | None = None,
) -> list[Example]:
    """Pick k train rows per eval NL (rag_few_shot).

    Staniek et al. (TACL 2024): retrieve by sentence-BERT similarity on natural language
    inputs (Reimers & Gurevych 2019), not BLEU/Jaccard and never on gold OverpassQL.

    Optional hybrid BM25 + MMR diversity from ``settings.yaml`` → ``retrieval``.
    """
    records = retrieve_exemplar_records(cfg, query_nl, method, model=model)
    return [
        Example(
            index=int(r["index"]),
            nl=str(r["nl"]),
            gold_query=str(r["gold_query"]),
            bbox=str(r.get("bbox") or ""),
        )
        for r in records
    ]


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


def resolve_prompt_path(cfg: dict[str, Any], method: str) -> Path:
    """Map methods to shared prompt files (k / MCP only change retrieval, not the template).

    Canonical templates under ``prompts/``:
      - ``rag_few_shot.txt`` — ICL/RAG with ``{examples}`` (few_shot, all rag_*, FT+RAG, MCP drafts)
      - ``zero_shot.txt`` — no exemplars (zero_shot, finetuned_lora)
      - ``mcp_refine.txt`` — MCP rewrite only (used by mcp_agent, not here)
    """
    root = Path(cfg["root"]) / "prompts"
    if method in (
        "few_shot",
        "rag_few_shot",
        "rag_few_shot_k10",
        "rag_few_shot_k15",
        "rag_few_shot_k20",
        "rag_few_shot_k25",
        "rag_few_shot_k30",
        "rag_few_shot_k40",
        "rag_few_shot_k50",
        "rag_few_shot_k100",
        "rag_few_shot_k150",
        "rag_few_shot_k200",
        "rag_mcp",
        "rag_mcp_k10",
        "rag_mcp_k20",
        "rag_mcp_k30",
        "rag_mcp_k40",
        "rag_mcp_k50",
        "finetuned_lora_rag",
    ):
        shared = root / "rag_few_shot.txt"
        if shared.is_file():
            return shared
    if method in ("zero_shot", "finetuned_lora", "mcp"):
        shared = root / "zero_shot.txt"
        if shared.is_file():
            return shared

    # Legacy / custom: prompts/<method>.txt, else settings default prompt_path
    specific = root / f"{method}.txt"
    if specific.is_file():
        return specific
    return Path(cfg["prompt_path"])


def build_prompt_for_example(
    example: Example,
    cfg: dict[str, Any],
    method: str = "zero_shot",
    *,
    model: str | None = None,
) -> str:
    template = resolve_prompt_path(cfg, method).read_text(encoding="utf-8")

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
        exemplars = retrieve_exemplars(
            cfg, example.nl, retrieve_as, model=model
        )
        return _safe_fill(
            template,
            examples=format_exemplars(exemplars),
            nl_input=example.nl,
        )

    # zero_shot / finetuned_lora and any single-placeholder prompts
    return _safe_fill(template, nl_input=example.nl)


def prompt_fingerprint(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
