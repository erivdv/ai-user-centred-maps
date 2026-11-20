"""HTTP clients for OSM MCP servers used by rag_mcp* methods.

1) gander osm-tagging-schema-mcp (HTTP MCP / health) — tag validate & suggest
2) GRABOSM/osm-mcp HTTP REST — Taginfo validate/stats + Overpass execute
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

import requests

TAG_RE = re.compile(r"""["']([a-z0-9_:\-]+)["']\s*=\s*["']([^"']*)["']""", re.I)


@dataclass
class McpConfig:
    tagging_url: str = "http://127.0.0.1:3000"
    osm_url: str = "http://127.0.0.1:8888"
    timeout: float = 30.0

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> "McpConfig":
        block = dict(cfg.get("mcp") or {})
        return cls(
            tagging_url=str(
                os.environ.get("MCP_TAGGING_URL")
                or block.get("tagging_schema_url")
                or "http://127.0.0.1:3000"
            ).rstrip("/"),
            osm_url=str(
                os.environ.get("MCP_OSM_URL")
                or block.get("osm_mcp_url")
                or "http://127.0.0.1:8888"
            ).rstrip("/"),
            timeout=float(block.get("timeout_seconds") or 30),
        )


def extract_tag_pairs(query: str) -> list[tuple[str, str]]:
    pairs = TAG_RE.findall(query or "")
    # de-dupe preserving order
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for k, v in pairs:
        key = (k, v)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out[:24]


class TaggingSchemaMcp:
    """Client for @gander-tools/osm-tagging-schema-mcp HTTP transport."""

    def __init__(self, base: str, timeout: float = 30.0):
        self.base = base.rstrip("/")
        self.timeout = timeout
        self._rpc_id = 0

    def up(self) -> bool:
        for path in ("/ready", "/health", "/"):
            try:
                r = requests.get(f"{self.base}{path}", timeout=min(5.0, self.timeout))
                if r.ok:
                    return True
            except requests.RequestException:
                continue
        return False

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self._rpc_id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": self._rpc_id,
            "method": method,
            "params": params or {},
        }
        # Streamable HTTP MCP commonly accepts POST on /mcp or /
        last_err: Exception | None = None
        for path in ("/mcp", "/", "/message"):
            try:
                r = requests.post(
                    f"{self.base}{path}",
                    json=payload,
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                    },
                    timeout=self.timeout,
                )
                if r.status_code == 404:
                    continue
                if not r.ok:
                    last_err = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                    continue
                data = r.json()
                if isinstance(data, dict) and data.get("error"):
                    raise RuntimeError(str(data["error"]))
                return data.get("result", data) if isinstance(data, dict) else data
            except (requests.RequestException, json.JSONDecodeError) as exc:
                last_err = exc
                continue
        raise RuntimeError(f"tagging-schema MCP RPC failed: {last_err}")

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        return self._rpc("tools/call", {"name": name, "arguments": arguments})

    def validate_tag(self, key: str, value: str) -> Any:
        try:
            return self.call_tool("validate_tag", {"key": key, "value": value})
        except Exception as exc:
            return {"error": str(exc)}

    def suggest_improvements(self, tags: dict[str, str]) -> Any:
        try:
            return self.call_tool("suggest_improvements", {"tags": tags})
        except Exception as exc:
            return {"error": str(exc)}


class GrabOsmMcp:
    """Client for GRABOSM/osm-mcp HTTP REST API."""

    def __init__(self, base: str, timeout: float = 30.0):
        self.base = base.rstrip("/")
        self.timeout = timeout

    def up(self) -> bool:
        for path in ("/health", "/api/info"):
            try:
                r = requests.get(f"{self.base}{path}", timeout=min(5.0, self.timeout))
                if r.ok:
                    return True
            except requests.RequestException:
                continue
        return False

    def _post(self, path: str, body: dict[str, Any]) -> Any:
        r = requests.post(
            f"{self.base}{path}",
            json=body,
            timeout=self.timeout,
        )
        if not r.ok:
            raise RuntimeError(f"osm-mcp {path}: HTTP {r.status_code} {r.text[:200]}")
        try:
            return r.json()
        except json.JSONDecodeError:
            return {"raw": r.text}

    def validate_tag(self, key: str, value: str) -> Any:
        try:
            return self._post("/api/taginfo/validate-tag", {"key": key, "value": value})
        except Exception as exc:
            return {"error": str(exc)}

    def tag_suggestions(self, query: str) -> Any:
        try:
            return self._post("/api/taginfo/tag-suggestions", {"query": query})
        except Exception as exc:
            return {"error": str(exc)}

    def tag_stats(self, key: str, value: str | None = None) -> Any:
        body: dict[str, Any] = {"key": key}
        if value is not None:
            body["value"] = value
        try:
            return self._post("/api/taginfo/tag-stats", body)
        except Exception as exc:
            return {"error": str(exc)}

    def overpass_query(self, query: str) -> Any:
        try:
            return self._post("/api/overpass/query", {"query": query})
        except Exception as exc:
            return {"error": str(exc)}


def refine_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """``settings.yaml`` → ``mcp.refine`` (empty dict if absent)."""
    return dict((cfg.get("mcp") or {}).get("refine") or {})


def feedback_has_error_markers(feedback: str, cfg: dict[str, Any]) -> bool:
    block = refine_cfg(cfg)
    markers = list(block.get("feedback_error_markers") or [])
    text = feedback or ""
    return any(str(m) and str(m) in text for m in markers)


def should_skip_mcp_refine(query: str, feedback: str, cfg: dict[str, Any]) -> str | None:
    """Return a skip reason, or None if refine may proceed.

    Policy comes entirely from ``mcp.refine`` in settings (no hardcoded places/models).
    """
    block = refine_cfg(cfg)
    if block.get("enabled") is False:
        return "mcp.refine.enabled=false"
    if block.get("require_extractable_tags", True) and not extract_tag_pairs(query):
        return "no_extractable_tags"
    if block.get("skip_on_feedback_errors", True) and feedback_has_error_markers(feedback, cfg):
        return "feedback_error_markers"
    return None


def convert_query_ok(query: str, cfg: dict[str, Any], *, timeout: float) -> bool:
    """True if Overpass convert returns usable XML for ``query``."""
    q = (query or "").strip()
    if not q:
        return False
    url = str((cfg.get("overpass") or {}).get("convert_url") or "").rstrip("/")
    if not url:
        return False
    try:
        r = requests.get(
            url,
            params={"data": q, "target": "xml"},
            timeout=timeout,
        )
        if not r.ok:
            return False
        text = (r.text or "").strip()
        return bool(text) and ("<" in text)
    except requests.RequestException:
        return False


def paper_dry_run_nonempty(query: str, cfg: dict[str, Any], *, timeout: float) -> bool | None:
    """Execute on paper interpreter; True/False nonempty, None if cannot run."""
    q = (query or "").strip()
    url = str((cfg.get("overpass") or {}).get("interpreter_url") or "").rstrip("/")
    if not q or not url:
        return None
    try:
        r = requests.post(url, data={"data": q}, timeout=timeout)
        if not r.ok:
            return False
        payload = r.json()
        n = _count_elements(payload if isinstance(payload, dict) else {})
        return isinstance(n, int) and n > 0
    except (requests.RequestException, json.JSONDecodeError, ValueError, TypeError):
        return False


def accept_mcp_refined(
    draft: str,
    refined: str,
    feedback: str,
    cfg: dict[str, Any],
) -> tuple[bool, str]:
    """Decide whether to keep ``refined`` over ``draft``. Returns (accept, reason)."""
    block = refine_cfg(cfg)
    accept = dict(block.get("accept") or {})
    d = (draft or "").strip()
    r = (refined or "").strip()

    if accept.get("require_nonempty_refined", True) and not r:
        return False, "empty_refined"
    if r == d:
        return True, "unchanged"
    if block.get("skip_on_feedback_errors", True) and feedback_has_error_markers(feedback, cfg):
        return False, "feedback_error_markers"

    min_chrf = accept.get("min_chrf_vs_draft")
    if min_chrf is not None and d and r:
        try:
            from .evaluate import _chrf

            sim = float(_chrf(r, d))
            if sim < float(min_chrf):
                return False, f"chrf_vs_draft={sim:.3f}<{float(min_chrf)}"
        except Exception as exc:
            return False, f"chrf_unavailable:{type(exc).__name__}"

    timeout = float(accept.get("convert_timeout_seconds") or block.get("timeout_seconds") or 45)
    if accept.get("require_convert_ok", True):
        refined_ok = convert_query_ok(r, cfg, timeout=timeout)
        if not refined_ok:
            draft_ok = convert_query_ok(d, cfg, timeout=timeout) if d else False
            if draft_ok or not d:
                return False, "convert_failed_refined"
            # both fail — still prefer draft to avoid compounding rewrite damage
            return False, "convert_failed_both"

    if accept.get("paper_dry_run"):
        t_ex = float(accept.get("paper_dry_run_timeout_seconds") or timeout)
        ref_nonempty = paper_dry_run_nonempty(r, cfg, timeout=t_ex)
        draft_nonempty = paper_dry_run_nonempty(d, cfg, timeout=t_ex) if d else None
        if ref_nonempty is False and draft_nonempty is True:
            return False, "paper_dry_run_refined_empty"

    return True, "accepted"


def collect_mcp_feedback(query: str, cfg: dict[str, Any]) -> str:
    """Run both MCP stacks on tags found in ``query``; return text for refine prompt."""
    mcp = McpConfig.from_cfg(cfg)
    tagging = TaggingSchemaMcp(mcp.tagging_url, mcp.timeout)
    grab = GrabOsmMcp(mcp.osm_url, mcp.timeout)
    pairs = extract_tag_pairs(query)
    lines: list[str] = []

    tag_up = tagging.up()
    grab_up = grab.up()
    lines.append(
        f"MCP status: tagging-schema={'up' if tag_up else 'DOWN'} @ {mcp.tagging_url}; "
        f"grab-osm={'up' if grab_up else 'DOWN'} @ {mcp.osm_url}"
    )
    if not pairs:
        lines.append("No key=value tags extracted from the draft query.")
        return "\n".join(lines)

    tag_dict = {k: v for k, v in pairs}
    if tag_up:
        sug = tagging.suggest_improvements(tag_dict)
        lines.append(f"tagging-schema suggest_improvements: {_short(sug)}")
        for k, v in pairs[:8]:
            lines.append(f"tagging-schema validate_tag {k}={v}: {_short(tagging.validate_tag(k, v))}")

    if grab_up:
        for k, v in pairs[:8]:
            lines.append(f"grab validate-tag {k}={v}: {_short(grab.validate_tag(k, v))}")
        # one stats probe on first tag
        k0, v0 = pairs[0]
        lines.append(f"grab tag-stats {k0}={v0}: {_short(grab.tag_stats(k0, v0))}")
        # cheap Overpass sanity via Grab (or skip if query huge)
        if len(query) < 4000:
            ov = grab.overpass_query(query)
            n = _count_elements(ov)
            lines.append(f"grab overpass/query element_count≈{n}: {_short(ov, 240)}")

    return "\n".join(lines)


def _short(obj: Any, limit: int = 320) -> str:
    try:
        s = json.dumps(obj, ensure_ascii=False, default=str)
    except TypeError:
        s = str(obj)
    s = re.sub(r"\s+", " ", s)
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _count_elements(payload: Any) -> int | str:
    if not isinstance(payload, dict):
        return "?"
    if "error" in payload:
        return f"error:{payload['error']}"
    for key in ("elements", "data", "result"):
        val = payload.get(key)
        if isinstance(val, list):
            return len(val)
        if isinstance(val, dict) and isinstance(val.get("elements"), list):
            return len(val["elements"])
    return "?"


def mcp_status(cfg: dict[str, Any]) -> dict[str, Any]:
    mcp = McpConfig.from_cfg(cfg)
    tagging = TaggingSchemaMcp(mcp.tagging_url, mcp.timeout)
    grab = GrabOsmMcp(mcp.osm_url, mcp.timeout)
    return {
        "tagging_schema_url": mcp.tagging_url,
        "tagging_schema_ok": tagging.up(),
        "osm_mcp_url": mcp.osm_url,
        "osm_mcp_ok": grab.up(),
    }
