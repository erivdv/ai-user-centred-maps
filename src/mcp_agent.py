"""MCP refine: draft OverpassQL (zero-shot or RAG), consult MCP servers, optional rewrite."""

from __future__ import annotations

import time
from typing import Any

from .data import Example
from .infer import Ollama, Prediction, detect_inference_gpu, extract_query
from .mcp_bridge import (
    accept_mcp_refined,
    collect_mcp_feedback,
    mcp_status,
    should_skip_mcp_refine,
)
from .methods import build_prompt_for_example, method_cfg


def _refine_prompt(cfg: dict[str, Any], nl: str, prev_query: str, feedback: str) -> str:
    path = cfg["root"] / "prompts" / "mcp_refine.txt"
    template = path.read_text(encoding="utf-8")
    return (
        template.replace("{nl_input}", nl)
        .replace("{prev_query}", prev_query)
        .replace("{mcp_feedback}", feedback)
    )


class InferenceCancelled(Exception):
    """Raised when the viz runtime cancel flag is set mid-MCP refine."""


def predict_with_mcp(
    example: Example,
    model: str,
    ollama: Ollama,
    cfg: dict[str, Any],
    *,
    method: str,
    gpu: str | None = None,
    cancel_check=None,
) -> Prediction:
    mc = method_cfg(cfg, method)
    max_rounds = int(mc.get("max_rounds", 1))  # 1 = one refine after draft
    status = mcp_status(cfg)
    mcp_ok = bool(status["tagging_schema_ok"] or status["osm_mcp_ok"])

    def _cancelled() -> bool:
        try:
            return bool(cancel_check and cancel_check())
        except Exception:
            return False

    t0 = time.perf_counter()
    if _cancelled():
        raise InferenceCancelled("cancelled before draft")
    draft_prompt = build_prompt_for_example(
        example, cfg, method=method, model=model
    )
    draft = ollama.generate(model, draft_prompt, cfg)
    raw_parts = [draft.content or ""]
    draft_query = extract_query(draft.content) or (draft.content or "").strip()
    query = draft_query

    # If MCP is off: keep the draft only (zero-shot or RAG depending on method).
    if not mcp_ok:
        raw_parts.append(
            "---MCP_SKIP---\n"
            f"MCP offline; used draft only. status={status}"
        )
    else:
        for _ in range(max(0, max_rounds)):
            if _cancelled():
                raise InferenceCancelled("cancelled during MCP refine")
            feedback = collect_mcp_feedback(query, cfg)
            skip_reason = should_skip_mcp_refine(query, feedback, cfg)
            if skip_reason:
                raw_parts.append(
                    "---MCP_SKIP_REFINE---\n"
                    f"reason={skip_reason}\n"
                    f"---MCP_FEEDBACK---\n{feedback}"
                )
                break

            if _cancelled():
                raise InferenceCancelled("cancelled before MCP rewrite")
            refine = ollama.generate(
                model,
                _refine_prompt(cfg, example.nl, query, feedback),
                cfg,
            )
            raw_parts.append("---MCP_REFINE---\n" + (refine.content or ""))
            raw_parts.append("---MCP_FEEDBACK---\n" + feedback)
            new_q = extract_query(refine.content) or (refine.content or "").strip()
            if not new_q:
                raw_parts.append("---MCP_REJECT---\nreason=empty_refined")
                break

            ok, reason = accept_mcp_refined(draft_query, new_q, feedback, cfg)
            raw_parts.append(f"---MCP_ACCEPT---\naccepted={ok} reason={reason}")
            if ok:
                query = new_q
            else:
                query = draft_query
                break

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
