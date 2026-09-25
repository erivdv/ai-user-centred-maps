"""Deterministic OverpassQL formalization (pattern matching, no LLM)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class FormalizeResult:
    query: str
    ops: list[str] = field(default_factory=list)
    changed: bool = False


_OUT_HDR = re.compile(r"\[out:[^\]]*\]", re.I)
_TIMEOUT_INSIDE = re.compile(r"timeout:\d+", re.I)
_HAS_OUT_STMT = re.compile(r"\bout\b", re.I)
_MARKDOWN_FENCE = re.compile(r"```(?:overpass(?:ql)?|sql)?\s*([\s\S]*?)```", re.I)
_TRAILING_JUNK = re.compile(r"(?:^|\n)\s*(?:Note:|Explanation:|This query|Hope this).*$", re.I | re.S)

# node["tag"="v"](Germany)  or  way[a][b](Berlin)
_BARE_PLACE_AFTER_SEL = re.compile(
    r"((?:node|way|relation|nwr|nw|nr|wr)(?:\s*\[[^\]]*\])+)\s*\(\s*([^)]+?)\s*\)",
    re.I,
)
# (area["name"="X"])
_AREA_NAME_AS_FILTER = re.compile(
    r"\(\s*area\s*\[\s*[\"']name[\"']\s*=\s*[\"']([^\"']+)[\"']\s*\]\s*\)",
    re.I,
)
_HAS_RECURSE = re.compile(r">\s*;", re.I)
_HAS_WAY_REL = re.compile(r"\b(?:way|relation|nwr|nw|wr)\b", re.I)
_SPECIAL_OUT = re.compile(r"\bout\s+(?:count|center|bb|geom|csv)\b", re.I)
_TRAILING_OUT = re.compile(
    r"(?:\nout\b[^\n;]*;?\s*|\bout(?:\s+(?:body|meta|skel|qt|ids|tags|n|ways|rels))+?\s*;?\s*|\bout\s*;\s*)$",
    re.I,
)



def _balance_pairs(text: str, open_ch: str, close_ch: str) -> tuple[str, int, int]:
    depth = 0
    added = 0
    removed = 0
    out: list[str] = []
    for ch in text:
        if ch == open_ch:
            depth += 1
            out.append(ch)
        elif ch == close_ch:
            if depth == 0:
                removed += 1
                continue
            depth -= 1
            out.append(ch)
        else:
            out.append(ch)
    if depth > 0:
        out.append(close_ch * depth)
        added = depth
    return "".join(out), added, removed


def _strip_markdown_and_preamble(query: str, ops: list[str]) -> str:
    """Strip fences / labels / trailing prose. Does not pull [out:] out of URLs yet."""
    q = (query or "").strip()
    if not q:
        return ""
    m = _MARKDOWN_FENCE.search(q)
    if m:
        q = m.group(1).strip()
        ops.append("strip_markdown")
    if "OverpassQL:" in q:
        q = q.split("OverpassQL:", 1)[1].strip()
        ops.append("strip_overpassql_label")
    q2 = _TRAILING_JUNK.sub("", q).strip()
    if q2 != q:
        ops.append("strip_trailing_prose")
        q = q2
    return q


def _extract_out_body(query: str, ops: list[str]) -> str:
    """If a real [out:…] setting exists outside a URL, keep from there."""
    # Ignore [out:] that sits inside an http(s) URL
    for m in re.finditer(r"\[out:[^\]]*\][\s\S]*", query, re.I):
        start = m.start()
        prefix = query[:start]
        if re.search(r"https?://\S*$", prefix, re.I):
            continue
        if m.group(0) != query:
            ops.append("extract_out_body")
        return m.group(0).strip()
    return query


def _strip_json_escapes(query: str, ops: list[str]) -> str:
    """Turn over-escaped JSON-ish queries (\\\"tag\\\") into normal Overpass quotes.

    Does not percent-decode (%22 / %7B); those blobs are rejected upstream.
    """
    if '\\"' not in query and "\\'" not in query:
        return query
    if query.count('\\"') >= 1 or query.count("\\'") >= 1:
        q2 = query.replace('\\"', '"').replace("\\'", "'")
        if q2 != query:
            ops.append("strip_json_escapes")
            return q2
    return query


def _ensure_out_json(query: str, ops: list[str]) -> str:
    if _OUT_HDR.search(query):
        q2 = _OUT_HDR.sub("[out:json]", query, count=1)
        q2 = re.sub(r"(\[out:json\])(?:\s*\[out:[^\]]*\])+", r"\1", q2, flags=re.I)
        if q2 != query:
            ops.append("normalize_out_json")
        return q2
    ops.append("add_out_json")
    return "[out:json]" + query


def _ensure_timeout(query: str, timeout: int, ops: list[str]) -> str:
    """Ensure a timeout setting exists; never shrink an existing larger timeout."""
    if timeout <= 0:
        return query
    m = _TIMEOUT_INSIDE.search(query)
    if m:
        existing = int(re.search(r"\d+", m.group(0)).group())
        new_t = max(existing, timeout)
        if new_t == existing:
            return query
        q2 = _TIMEOUT_INSIDE.sub(f"timeout:{new_t}", query, count=1)
        q2 = re.sub(rf"(\[timeout:{new_t}\])(?:\s*\[timeout:\d+\])+", rf"\1", q2, flags=re.I)
        if q2 != query:
            ops.append(f"set_timeout:{new_t}")
        return q2
    if query.lower().startswith("[out:json]"):
        ops.append(f"add_timeout:{timeout}")
        return re.sub(r"^\[out:json\]", f"[out:json][timeout:{timeout}]", query, count=1, flags=re.I)
    ops.append(f"add_timeout:{timeout}")
    return f"[timeout:{timeout}]" + query


def _ensure_terminators(query: str, ops: list[str]) -> str:
    q = query.rstrip()
    if not q:
        return q
    if not _HAS_OUT_STMT.search(q):
        if not q.endswith(";"):
            q += ";"
            ops.append("add_semicolon")
        q += "\nout;"
        ops.append("add_out_statement")
        return q
    if not q.endswith(";"):
        q += ";"
        ops.append("add_trailing_semicolon")
    return q


def _normalize_geocode_shortcuts(query: str, ops: list[str]) -> str:
    q = query
    repls = [
        ("{{GeocodeArea:", "{{geocodeArea:"),
        ("{{NominatimArea:", "{{nominatimArea:"),
        ("{{ geocodeArea:", "{{geocodeArea:"),
        ("{{GeocodeArea :", "{{geocodeArea:"),
    ]
    for a, b in repls:
        if a in q:
            q = q.replace(a, b)
            ops.append("normalize_geocode_case")

    def _close_mustache(m: re.Match[str]) -> str:
        inner = m.group(0)
        if inner.endswith("}}"):
            return inner
        ops.append("close_geocode_mustache")
        return inner.rstrip("}") + "}}"

    return re.sub(r"\{\{\s*geocodeArea:[^}]+\}?}", _close_mustache, q, flags=re.I)


def _is_bare_place_token(token: str) -> bool:
    s = token.strip()
    if not s or len(s) > 80:
        return False
    low = s.lower()
    if low.startswith(("area.", "area[", "uid", "user", "around", "poly", "id:", "bbox", "if:", "newer:")):
        return False
    if "," in s:  # bbox
        return False
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        return False
    if not re.match(r"^[A-Za-zÀ-ÿ]", s):
        return False
    # reject if looks like an expression with operators
    if any(ch in s for ch in "=<>{}[]"):
        return False
    return True


def _settings_prefix(query: str) -> tuple[str, str]:
    """Split leading [out:...][timeout:...] headers from the body."""
    i = 0
    while True:
        m = re.match(r"\s*\[[^\]]+\]", query[i:])
        if not m:
            break
        i += m.end()
    return query[:i], query[i:]


def _area_set_name(idx: int) -> str:
    """Paper-style set name: .searchArea, then .searchArea1, .searchArea2, …"""
    return "searchArea" if idx == 0 else f"searchArea{idx}"


def _fix_area_name_filters(query: str, ops: list[str]) -> str:
    """(area[\"name\"=\"X\"]) -> area[\"name\"=\"X\"]->.searchArea; ...(area.searchArea)."""
    places: list[str] = []

    def repl(m: re.Match[str]) -> str:
        name = m.group(1).strip()
        if name not in places:
            places.append(name)
        idx = places.index(name)
        return f"(area.{_area_set_name(idx)})"

    q2, n = _AREA_NAME_AS_FILTER.subn(repl, query)
    if n == 0:
        return query
    ops.append(f"area_name_pivot:{n}")
    prefix, body = _settings_prefix(q2)
    pivots = "".join(
        f'area["name"="{p}"]->.{_area_set_name(i)};\n' for i, p in enumerate(places)
    )
    body = body.lstrip(";\n\r\t ")
    sep = "" if prefix.endswith("\n") or not prefix else "\n"
    return prefix + sep + pivots + body


def _fix_bare_places(query: str, ops: list[str]) -> str:
    """node[...](Germany) -> geocodeArea pivot + (area.searchArea)."""
    places: list[str] = []

    def repl(m: re.Match[str]) -> str:
        sel, token = m.group(1), m.group(2)
        if not _is_bare_place_token(token):
            return m.group(0)
        name = token.strip()
        if name not in places:
            places.append(name)
        idx = places.index(name)
        return f"{sel}(area.{_area_set_name(idx)})"

    q2, n = _BARE_PLACE_AFTER_SEL.subn(repl, query)
    if n == 0 or not places:
        return query
    ops.append(f"bare_place_geocode:{n}")
    prefix, body = _settings_prefix(q2)
    pivots = "".join(
        f"{{{{geocodeArea:{p}}}}}->.{_area_set_name(i)};\n" for i, p in enumerate(places)
    )
    body = body.lstrip(";\n\r\t ")
    sep = "" if prefix.endswith("\n") or not prefix else "\n"
    return prefix + sep + pivots + body


def _normalize_out_variants(query: str, ops: list[str]) -> str:
    """Preserve recurse outs; ensure way/relation queries include `>;` for EX.

    Collapsing `out body; >; out skel qt;` → `out;` was the main formalized EX
    regression (child nodes disappear from the result set).
    """
    q = query
    # Collapse only duplicate trailing plain out;
    q3 = re.sub(r"(?:out\s*;\s*){2,}$", "out;", q, flags=re.I)
    if q3 != q:
        ops.append("dedupe_out_stmt")
        q = q3

    if _HAS_RECURSE.search(q) or _SPECIAL_OUT.search(q):
        return q
    if not _HAS_WAY_REL.search(q):
        return q
    if not _HAS_OUT_STMT.search(q):
        return q

    # Replace trailing out… with paper-style recurse (matches ~43% of gold)
    q2, n = _TRAILING_OUT.subn("\nout; >;\nout skel qt;", q, count=1)
    if n:
        ops.append("ensure_recurse_out")
        return q2.rstrip() + ("" if q2.rstrip().endswith(";") else ";")
    # Fallback: append recurse after last out;
    q2, n = re.subn(
        r"(out\s*;)\s*$",
        r"\1 >;\nout skel qt;",
        q,
        count=1,
        flags=re.I,
    )
    if n:
        ops.append("ensure_recurse_out")
        return q2
    return q


def _dedupe_union_arms(query: str, ops: list[str]) -> str:
    """Remove exact duplicate statements inside top-level (...); unions."""

    def dedupe_block(m: re.Match[str]) -> str:
        inner = m.group(1)
        # Skip filters like (area.a0) / (48.1,…) — only real statement unions
        if ";" not in inner:
            return m.group(0)
        parts: list[str] = []
        buf: list[str] = []
        depth = 0
        for ch in inner:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            if ch == ";" and depth == 0:
                stmt = "".join(buf).strip()
                if stmt:
                    parts.append(stmt)
                buf = []
            else:
                buf.append(ch)
        tail = "".join(buf).strip()
        if tail:
            parts.append(tail)
        if len(parts) <= 1:
            return m.group(0)
        seen: set[str] = set()
        uniq: list[str] = []
        for p in parts:
            key = re.sub(r"\s+", "", p)
            if key in seen:
                continue
            seen.add(key)
            uniq.append(p)
        if len(uniq) == len(parts):
            return m.group(0)
        ops.append(f"dedupe_union:{len(parts) - len(uniq)}")
        body = ";\n  ".join(uniq)
        if body and not body.endswith(";"):
            body += ";"
        return "(" + body + ")"

    # Only top-level unions after settings — apply to each "(...)" that contains ";"
    return re.sub(r"\(([^()]*(?:\([^()]*\)[^()]*)*)\)", dedupe_block, query)


def _inject_bbox(
    query: str,
    ops: list[str],
    *,
    nl: str | None = None,
) -> str:
    """Attach ({{bbox}}) to unbounded nwr selectors (default spatial prior).

    Prevents planet-wide scans. Eval substitutes the example dataset bbox via
    replace_bbox. Skips when the pred is already geographically grounded
    (numeric bbox, area.*, geocodeArea, around, …). ``nl`` unused (API compat).
    """
    from .overpass import is_geographically_bounded

    del nl  # gating is geographic, not NL/gold
    if is_geographically_bounded(query):
        return query
    if re.search(r"\{\{\s*bbox\s*\}\}", query, re.I):
        return query

    pattern = re.compile(
        r"\b((?:node|way|relation|nwr|nw|nr|wr)(?:\s*\[[^\]]*\])+)(?!\s*\()",
        re.I,
    )
    q2, n = pattern.subn(r"\1({{bbox}})", query)
    if n:
        ops.append(f"inject_bbox:{n}")
        return q2
    return query


_MD_LINK = re.compile(r"\[[^\]]*\]\(\s*https?://[^)]*\)", re.I)
_SELECTOR = re.compile(r"\b(?:node|way|relation|nwr|nw|nr|wr)\b", re.I)
# Statement `out`, not the `[out:json]` setting header
_OUT_STMT = re.compile(r"(?<!\[)\bout\b", re.I)
_AREA_OR_GEOCODE = re.compile(r"\{\{\s*geocodeArea:|\barea\s*\[", re.I)
_TURBO_OR_API = re.compile(
    r"https?://(?:overpass-turbo\.eu|overpass-api\.(?:de|eu)(?:/api/interpreter)?)\b",
    re.I,
)
_REPEAT_SPAN = re.compile(r"(.{8,80}?)\1{3,}", re.S)
_REPEAT_MARKERS = (
    "wpdb_id_version",
    ">profile=",
    "Outlines](https://",
    "Waypoint query](https://",
    "overpass-turbo.eu/#",
    "overpass-turbo.eu/?",
)


def _strip_markdown_links(query: str, ops: list[str]) -> str:
    """Strip [Label](url) entirely — never keep the URL as the query."""
    q = query
    total = 0
    for _ in range(32):
        q2, n = _MD_LINK.subn("", q)
        if n == 0:
            break
        total += n
        q = q2
    if total:
        ops.append(f"strip_md_link:{total}")
        return re.sub(r"\n{2,}", "\n", q).strip()
    return query


def _url_encoded_spam(q: str) -> bool:
    """Reject percent-encoded JSON blobs instead of unescaping them."""
    n22 = len(re.findall(r"%22", q, flags=re.I))
    n7b = len(re.findall(r"%7B", q, flags=re.I))
    n7d = len(re.findall(r"%7D", q, flags=re.I))
    if n22 >= 6 or n7b >= 2 or n7d >= 2:
        return True
    # Mostly encoded: high ratio of %XX escapes
    pct = len(re.findall(r"%[0-9A-Fa-f]{2}", q))
    if pct >= 20 and pct * 3 >= len(q):
        return True
    return False


def _has_repetition(q: str) -> bool:
    if _REPEAT_SPAN.search(q):
        return True
    low = q.lower()
    for tok in _REPEAT_MARKERS:
        if low.count(tok.lower()) >= 3:
            return True
    # Degenerate key spam (wpdb_*, osm:*, nested profile lines)
    for m in re.finditer(r"\b(?:wpdb_[a-z0-9_]+|osm:[a-z0-9_]+)\b", q, re.I):
        tok = m.group(0)
        if q.count(tok) >= 5:
            return True
    return False


def _has_overpass_skeleton(q: str) -> bool:
    """True if the text looks like salvageable OverpassQL.

    Selector without ``out`` is allowed — ``_ensure_terminators`` adds ``out;``.
    Requiring out here was wiping truncated preds and zeroing OQS while tags
    still overlapped gold.
    """
    if _AREA_OR_GEOCODE.search(q):
        return True
    if _SELECTOR.search(q):
        return True
    return False


def _body_without_urls(q: str) -> str:
    return _TURBO_OR_API.sub(" ", re.sub(r"https?://\S+", " ", q, flags=re.I))


def _reject_reason(query: str) -> str | None:
    """Return a short reason if the string is not salvageable OverpassQL."""
    q = (query or "").strip()
    if not q:
        return "empty"
    if len(q) > 4000:
        return "too_long"
    if _has_repetition(q):
        return "repetition"
    if _url_encoded_spam(q):
        return "url_encoded_spam"
    if re.search(r"\]\(\s*https?://", q):
        return "md_link"
    body = _body_without_urls(q).strip()
    if _TURBO_OR_API.search(q) and not _has_overpass_skeleton(body):
        return "turbo_url"
    if not _has_overpass_skeleton(q):
        return "no_ql_skeleton"
    return None


def formalize_query(
    query: str,
    *,
    timeout: int = 25,
    nominatim_heuristics: bool = False,
    bbox: str | None = None,
    nl: str | None = None,
) -> FormalizeResult:
    """
    Pattern-based OverpassQL cleanup for model predictions (no LLM).

    Always on: early garbage reject, strip md links, JSON escapes, area-name /
    bare-place pivots, ensure recurse out for way/relation preds (never strip
    existing `>;`), union-arm dedupe, inject ({{bbox}}) on unbounded preds
    (no gold; eval fills example bbox). Timeouts are added or raised, never shrunk.

    ``bbox`` is kept for API compat; injection uses the ``{{bbox}}`` shortcut
    (eval substitutes the example bbox).
    """
    ops: list[str] = []
    original = query or ""
    q = _strip_markdown_and_preamble(original, ops)
    if not q:
        return FormalizeResult(query="", ops=ops or ["empty"], changed=bool(original))

    # Medium: strip [Label](url) before any decorate / [out:] extraction
    q = _strip_markdown_links(q, ops)

    # High-value: reject early — never add [out:json]/timeout]/balance to junk
    reason = _reject_reason(q)
    if reason:
        ops.append(f"reject_garbage:{reason}")
        return FormalizeResult(query="", ops=ops, changed=True)

    q = _extract_out_body(q, ops)
    reason = _reject_reason(q)
    if reason:
        ops.append(f"reject_garbage:{reason}")
        return FormalizeResult(query="", ops=ops, changed=True)

    q = _strip_json_escapes(q, ops)
    q = _ensure_out_json(q, ops)
    q = _ensure_timeout(q, timeout, ops)

    q = _fix_area_name_filters(q, ops)
    q = _fix_bare_places(q, ops)
    q = _normalize_geocode_shortcuts(q, ops)
    if nominatim_heuristics:
        pass

    q = _normalize_out_variants(q, ops)
    q = _dedupe_union_arms(q, ops)
    q = _inject_bbox(q, ops, nl=nl)

    q2, add_b, rem_b = _balance_pairs(q, "[", "]")
    if add_b or rem_b:
        ops.append(f"balance_brackets:+{add_b}/-{rem_b}")
        q = q2
    q2, add_p, rem_p = _balance_pairs(q, "(", ")")
    if add_p or rem_p:
        ops.append(f"balance_parens:+{add_p}/-{rem_p}")
        q = q2

    q = _ensure_terminators(q, ops)

    q3 = re.sub(r"\n{3,}", "\n\n", q).strip()
    if q3 != q:
        ops.append("normalize_whitespace")
        q = q3

    reason2 = _reject_reason(q)
    if reason2 and reason2 != "empty":
        ops.append(f"reject_garbage:{reason2}")
        return FormalizeResult(query="", ops=ops, changed=True)

    changed = q != original.strip()
    if not ops and changed:
        ops.append("other")
    if not changed and not ops:
        ops.append("noop")
    return FormalizeResult(query=q, ops=ops, changed=changed)


def formalize_record(
    row: dict[str, Any],
    *,
    timeout: int = 25,
    nominatim_heuristics: bool = False,
    bbox: str | None = None,
    nl: str | None = None,
) -> dict[str, Any]:
    """Return a shallow copy with formalized pred_query (+ metadata)."""
    out = dict(row)
    raw_pred = row.get("pred_query") or ""
    if not str(raw_pred).strip() and row.get("raw_output"):
        from .infer import extract_query

        raw_pred = extract_query(str(row["raw_output"]))
        out["pred_query_extracted"] = raw_pred

    result = formalize_query(
        str(raw_pred),
        timeout=timeout,
        nominatim_heuristics=nominatim_heuristics,
        bbox=bbox if bbox is not None else row.get("bbox"),
        nl=nl if nl is not None else row.get("nl"),
    )
    out["pred_query_raw"] = raw_pred
    out["pred_query"] = result.query
    out["formalize_ops"] = result.ops
    out["formalize_changed"] = result.changed
    return out
