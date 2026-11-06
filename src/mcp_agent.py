"""RAG + MCP refine: draft OverpassQL, consult both MCP servers, optional rewrite."""

from __future__ import annotations

import time
from typing import Any

from .data import Example
from .infer import Ollama, Prediction, detect_inference_gpu, extract_query
from .mcp_bridge import collect_mcp_feedback, mcp_status
from .methods import build_prompt_for_example, method_cfg


def _refine_prompt(cfg: dict[str, Any], nl: str, prev_query: str, feedback: str) -> str:
    path = cfg["root"] / "prompts" / "mcp_refine.txt"
    template = path.read_text(encoding="utf-8")
    return (
        template.replace("{nl_input}", nl)
        .replace("{prev_query}", prev_query)
        .replace("{mcp_feedback}", feedback)
    )


def predict_with_mcp(
    example: Example,
    model: str,
    ollama: Ollama,
    cfg: dict[str, Any],
    *,
    method: str,
    gpu: str | None = None,
) -> Prediction:
    """Generate with RAG (k from method cfg), then MCP feedback + optional rewrite."""
    mc = method_cfg(cfg, method)
    max_rounds = int(mc.get("max_rounds", 1))  # 1 = one refine after draft
    status = mcp_status(cfg)
    mcp_ok = bool(status["tagging_schema_ok"] or status["osm_mcp_ok"])

    t0 = time.perf_counter()
    draft_prompt = build_prompt_for_example(example, cfg, method=method)
    draft = ollama.generate(model, draft_prompt, cfg)
    raw_parts = [draft.content or ""]
    query = extract_query(draft.content) or (draft.content or "").strip()

    # If MCP is off: keep RAG draft only (same quality as rag_few_shot / k10).
    if not mcp_ok:
        raw_parts.append(
            "---MCP_SKIP---\n"
            f"MCP offline; used RAG draft only. status={status}"
        )
    else:
        for _ in range(max(0, max_rounds)):
            feedback = collect_mcp_feedback(query, cfg)
            refine = ollama.generate(
                model,
                _refine_prompt(cfg, example.nl, query, feedback),
                cfg,
            )
            raw_parts.append("---MCP_REFINE---\n" + (refine.content or ""))
            raw_parts.append("---MCP_FEEDBACK---\n" + feedback)
            new_q = extract_query(refine.content) or (refine.content or "").strip()
            if new_q:
                query = new_q

    elapsed = time.perf_counter() - t0
    return Prediction(
        index=example.index,
        nl=example.nl,
        gold_query=example.gold_query,
        bbox=example.bbox,
        raw_output="\n".join(raw_parts),
        pred_query=query,
        model=model,
        inference_seconds=round(elapsed, 4),
        gpu=gpu if gpu is not None else detect_inference_gpu(model),
    )
