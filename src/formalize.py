"""Deterministic OverpassQL formalization (no LLM). Extraction/timeout/[out:] live elsewhere."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .infer import extract_query
from .overpass import _MAX_AROUND_METERS, is_geographically_bounded

_NWR = r"(?:node|way|relation|nwr|nw|nr|wr)"
_PLACE_RESERVED = frozenset(
    "area around bbox poly pivot user uid newer changed if".split()
)


@dataclass
class FormalizeResult:
    query: str
    ops: list[str] = field(default_factory=list)
    changed: bool = False


_HAS_OUT_STMT = re.compile(r"\bout\b", re.I)
_BARE_PLACE_AFTER_SEL = re.compile(
    rf"(({_NWR})(?:\s*\[[^\]]*\])+)\s*\(\s*([^)]+?)\s*\)", re.I
)
_AREA_NAME_AS_FILTER = re.compile(
    r"\(\s*area\s*\[\s*[\"']name[\"']\s*=\s*[\"']([^\"']+)[\"']\s*\]\s*\)", re.I
)
_HAS_RECURSE = re.compile(r">\s*;", re.I)
_HAS_WAY_REL = re.compile(r"\b(?:way|relation|nwr|nw|wr)\b", re.I)
_SPECIAL_OUT = re.compile(r"\bout\s+(?:count|center|bb|geom|csv)\b", re.I)
_TRAILING_OUT = re.compile(
    r"(?:\nout\b[^\n;]*;?\s*|\bout(?:\s+(?:body|meta|skel|qt|ids|tags|n|ways|rels))+?\s*;?\s*|\bout\s*;\s*)$",
    re.I,
)
_AROUND_FILTER_RE = re.compile(
    # Closed (around:R...) or truncated mid-stream (around:R without ')', common in model output
    r"\(\s*around\s*:\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*(?:,[^)]*)?(?:\)|(?=[;\n]|$))",
    re.I,
)
_AREA_STMT_RE = re.compile(
    r"\barea\s*((?:\[[^\]]+\])+)\s*(?:->\s*\.(\w+)\s*)?;?", re.I
)
_AREA_NAME_TAG_RE = re.compile(
    r'\[\s*["\']name["\']\s*=\s*["\']([^"\']+)["\']\s*\]', re.I
)
_BARE_AREA_FILTER_RE = re.compile(r"\(\s*area\s*\)", re.I)
# (?!\s*[\[(]) - do not inject mid tag-chain or before an existing filter (avoids
# backtracking that inserted ({{bbox}}) between tags when (around:...) followed)
_NWR_UNTETHERED_RE = re.compile(rf"\b(({_NWR})(?:\s*\[[^\]]*\])+)(?!\s*[\[(])", re.I)
_GEOCODE_PIVOT_RE = re.compile(
    r"\{\{\s*geocodeArea\s*:[^}]+\}\}\s*->\s*\.(\w+)\s*;?", re.I
)
_AREA_USE_RE = re.compile(r"\(\s*area\s*\.(\w+)\s*\)", re.I)
_MD_LINK = re.compile(r"\[[^\]]*\]\(\s*https?://[^)]*\)", re.I)
_SELECTOR = re.compile(rf"\b{_NWR}\b", re.I)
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


def _op(ops: list[str], name: str, q: str, q2: str) -> str:
    if q2 != q:
        ops.append(name)
    return q2


def _collapse_ws(q: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]{2,}", " ", q))


def _area_set_name(idx: int) -> str:
    return "searchArea" if idx == 0 else f"searchArea{idx}"


def _settings_prefix(query: str) -> tuple[str, str]:
    i = 0
    while True:
        m = re.match(r"\s*\[[^\]]+\]", query[i:])
        if not m:
            break
        i += m.end()
    return query[:i], query[i:]


def _prepend_pivots(query: str, pivots: str) -> str:
    prefix, body = _settings_prefix(query)
    sep = "" if prefix.endswith("\n") or not prefix else "\n"
    return prefix + sep + pivots + body.lstrip(";\n\r\t ")


def _used_area_sets(q: str) -> set[str]:
    return {m.lower() for m in _AREA_USE_RE.findall(q)}


def _balance_pairs(text: str, open_ch: str, close_ch: str) -> tuple[str, int, int]:
    depth = added = removed = 0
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


def _strip_json_escapes(query: str, ops: list[str]) -> str:
    if '\\"' not in query and "\\'" not in query:
        return query
    return _op(ops, "strip_json_escapes", query, query.replace('\\"', '"').replace("\\'", "'"))


def _close_geocode_mustache(query: str, ops: list[str]) -> str:
    def _close(m: re.Match[str]) -> str:
        s = m.group(0)
        if s.endswith("}}"):
            return s
        ops.append("close_geocode_mustache")
        return s.rstrip("}") + "}}"

    return re.sub(r"\{\{\s*geocodeArea:[^}]+\}?}", _close, query, flags=re.I)


def _ensure_terminators(query: str, ops: list[str]) -> str:
    q = query.rstrip()
    if not q:
        return q
    if not _HAS_OUT_STMT.search(q):
        if not q.endswith(";"):
            q += ";"
            ops.append("add_semicolon")
        ops.append("add_out_statement")
        return q + "\nout;"
    if not q.endswith(";"):
        ops.append("add_trailing_semicolon")
        return q + ";"
    return q


def _is_bare_place_token(token: str) -> bool:
    s = token.strip()
    if not s or len(s) > 80:
        return False
    low = s.lower()
    if low in _PLACE_RESERVED:
        return False
    if low.startswith(("area.", "area[", "uid", "user", "around", "poly", "id:", "bbox", "if:", "newer:")):
        return False
    if "," in s or re.fullmatch(r"-?\d+(\.\d+)?", s):
        return False
    if not re.match(r"^[A-Za-zÀ-ÿ]", s) or any(ch in s for ch in "=<>{}[]"):
        return False
    return True


def _pivot_places(
    query: str,
    ops: list[str],
    *,
    op_name: str,
    pattern: re.Pattern[str],
    pivot_fmt: str,
    repl_fn,
) -> str:
    places: list[str] = []

    def repl(m: re.Match[str]) -> str:
        out = repl_fn(m, places)
        return out if out is not None else m.group(0)

    q2, n = pattern.subn(repl, query)
    if n == 0 or not places:
        return query
    ops.append(f"{op_name}:{n}")
    pivots = "".join(pivot_fmt.format(p=p, s=_area_set_name(i)) for i, p in enumerate(places))
    return _prepend_pivots(q2, pivots)


def _fix_area_name_filters(query: str, ops: list[str]) -> str:
    def repl_fn(m: re.Match[str], places: list[str]) -> str:
        name = m.group(1).strip()
        if name not in places:
            places.append(name)
        return f"(area.{_area_set_name(places.index(name))})"

    return _pivot_places(
        query,
        ops,
        op_name="area_name_pivot",
        pattern=_AREA_NAME_AS_FILTER,
        pivot_fmt='area["name"="{p}"]->.{s};\n',
        repl_fn=repl_fn,
    )


def _fix_bare_places(query: str, ops: list[str]) -> str:
    def repl_fn(m: re.Match[str], places: list[str]) -> str | None:
        sel, token = m.group(1), m.group(3)
        if not _is_bare_place_token(token):
            return None
        name = token.strip()
        if name not in places:
            places.append(name)
        return f"{sel}(area.{_area_set_name(places.index(name))})"

    return _pivot_places(
        query,
        ops,
        op_name="bare_place_geocode",
        pattern=_BARE_PLACE_AFTER_SEL,
        pivot_fmt="{{{{geocodeArea:{p}}}}}->.{s};\n",
        repl_fn=repl_fn,
    )


def _normalize_out_variants(query: str, ops: list[str]) -> str:
    # Do not collapse existing `>;` / special outs - that drops child nodes and breaks EX
    q = _op(ops, "dedupe_out_stmt", query, re.sub(r"(?:out\s*;\s*){2,}$", "out;", query, flags=re.I))
    if _HAS_RECURSE.search(q) or _SPECIAL_OUT.search(q):
        return q
    if not (_HAS_WAY_REL.search(q) and _HAS_OUT_STMT.search(q)):
        return q
    q2, n = _TRAILING_OUT.subn("\nout; >;\nout skel qt;", q, count=1)
    if n:
        ops.append("ensure_recurse_out")
        q2 = q2.rstrip()
        return q2 if q2.endswith(";") else q2 + ";"
    q2, n = re.subn(r"(out\s*;)\s*$", r"\1 >;\nout skel qt;", q, count=1, flags=re.I)
    if n:
        ops.append("ensure_recurse_out")
        return q2
    return q


def _dedupe_union_arms(query: str, ops: list[str]) -> str:
    def dedupe_block(m: re.Match[str]) -> str:
        inner = m.group(1)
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

    return re.sub(r"\(([^()]*(?:\([^()]*\)[^()]*)*)\)", dedupe_block, query)


def _soften_bare_area(query: str, ops: list[str]) -> str:
    q = query
    q2, n = _BARE_AREA_FILTER_RE.subn("({{bbox}})", q)
    if n:
        ops.append(f"bare_area_filter_to_bbox:{n}")
        q = q2

    used = _used_area_sets(q)
    if re.search(r"\barea\s*\[", q, re.I) and not used:
        names: list[str] = []

        def _drop(m: re.Match[str]) -> str:
            for nm in _AREA_NAME_TAG_RE.finditer(m.group(1)):
                n = nm.group(1).strip()
                if n and n not in names:
                    names.append(n)
            return ""

        q2, n_drop = _AREA_STMT_RE.subn(_drop, q)
        if n_drop:
            ops.append(f"strip_bare_area_stmt:{n_drop}")
            q = _collapse_ws(q2)
        if names:
            pivots = "".join(
                f"{{{{geocodeArea:{p}}}}}->.{_area_set_name(i)};\n" for i, p in enumerate(names)
            )
            prefix, body = _settings_prefix(q)
            body2, n_att = _NWR_UNTETHERED_RE.subn(rf"\1(area.{_area_set_name(0)})", body)
            sep = "" if prefix.endswith("\n") or not prefix else "\n"
            q = prefix + sep + pivots + body2.lstrip(";\n\r\t ")
            ops.append(f"bare_area_to_geocode:{len(names)}")
            if n_att:
                ops.append(f"attach_area_filter:{n_att}")
            return q

    used = _used_area_sets(q)
    orphans = [
        name
        for name, _ in sorted(
            [(m.group(2), m.start()) for m in _AREA_STMT_RE.finditer(q) if m.group(2)]
            + [(m.group(1), m.start()) for m in _GEOCODE_PIVOT_RE.finditer(q)],
            key=lambda t: t[1],
        )
        if name.lower() not in used
    ]
    if orphans and _NWR_UNTETHERED_RE.search(q):
        q2, n_att = _NWR_UNTETHERED_RE.subn(rf"\1(area.{orphans[0]})", q)
        if n_att:
            ops.append(f"wire_orphan_area:{n_att}")
            return q2

    def _keep_used_area(m: re.Match[str]) -> str:
        s = (m.group(2) or "").lower()
        return m.group(0) if s and s in used else ""

    # Only log strip_unused_* when a pivot is actually removed - do not attribute
    # whitespace collapse (_collapse_ws) to this op (was a widespread false positive).
    q_sub, n_area = _AREA_STMT_RE.subn(_keep_used_area, q)
    if n_area and q_sub != q:
        # Count how many area pivots were dropped (subn counts all replacements;
        # empty replacements are the removals).
        n_drop = sum(
            1
            for m in _AREA_STMT_RE.finditer(q)
            if not ((m.group(2) or "").lower() and (m.group(2) or "").lower() in used)
        )
        if n_drop:
            ops.append(f"strip_unused_area_pivot:{n_drop}")
            q = _collapse_ws(q_sub)
    used = _used_area_sets(q)

    def _keep_used_geo(m: re.Match[str]) -> str:
        return m.group(0) if m.group(1).lower() in used else ""

    q_sub, n_geo = _GEOCODE_PIVOT_RE.subn(_keep_used_geo, q)
    if n_geo and q_sub != q:
        n_drop = sum(1 for m in _GEOCODE_PIVOT_RE.finditer(q) if m.group(1).lower() not in used)
        if n_drop:
            ops.append(f"strip_unused_geocode_pivot:{n_drop}")
            q = _collapse_ws(q_sub)
    return q


def _strip_absurd_around(query: str, ops: list[str]) -> str:
    n_drop = 0

    def _absurd(radius_s: str) -> bool:
        if re.fullmatch(r"[0-9]+", radius_s) and len(radius_s) > 6:
            return True  # > 999999 m without needing float
        try:
            radius = float(radius_s)
        except ValueError:
            return True
        return radius <= 0 or radius > _MAX_AROUND_METERS or radius == float("inf")

    def _repl(m: re.Match[str]) -> str:
        nonlocal n_drop
        if _absurd(m.group(1)):
            n_drop += 1
            return ""
        # Truncated match without ')': still drop if we only matched via EOL lookahead
        if not m.group(0).rstrip().endswith(")"):
            n_drop += 1
            return ""
        return m.group(0)

    q2 = _AROUND_FILTER_RE.sub(_repl, query)
    if n_drop:
        ops.append(f"strip_absurd_around:{n_drop}")
        return _collapse_ws(q2)
    return q2


def _inject_bbox(query: str, ops: list[str]) -> str:
    if is_geographically_bounded(query) or re.search(r"\{\{\s*bbox\s*\}\}", query, re.I):
        return query
    q2, n = _NWR_UNTETHERED_RE.subn(r"\1({{bbox}})", query)
    if n:
        ops.append(f"inject_bbox:{n}")
        return q2
    return query


def _strip_markdown_links(query: str, ops: list[str]) -> str:
    q, total = query, 0
    for _ in range(32):
        q2, n = _MD_LINK.subn("", q)
        if not n:
            break
        total += n
        q = q2
    if total:
        ops.append(f"strip_md_link:{total}")
        return re.sub(r"\n{2,}", "\n", q).strip()
    return query


def _url_encoded_spam(q: str) -> bool:
    if len(re.findall(r"%22", q, flags=re.I)) >= 6:
        return True
    if len(re.findall(r"%7B", q, flags=re.I)) >= 2 or len(re.findall(r"%7D", q, flags=re.I)) >= 2:
        return True
    pct = len(re.findall(r"%[0-9A-Fa-f]{2}", q))
    return pct >= 20 and pct * 3 >= len(q)


def _has_repetition(q: str) -> bool:
    if _REPEAT_SPAN.search(q):
        return True
    low = q.lower()
    if any(low.count(tok.lower()) >= 3 for tok in _REPEAT_MARKERS):
        return True
    for m in re.finditer(r"\b(?:wpdb_[a-z0-9_]+|osm:[a-z0-9_]+)\b", q, re.I):
        if q.count(m.group(0)) >= 5:
            return True
    return False


def _has_overpass_skeleton(q: str) -> bool:
    return bool(_AREA_OR_GEOCODE.search(q) or _SELECTOR.search(q))


def _reject_reason(query: str) -> str | None:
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
    body = _TURBO_OR_API.sub(" ", re.sub(r"https?://\S+", " ", q, flags=re.I)).strip()
    if _TURBO_OR_API.search(q) and not _has_overpass_skeleton(body):
        return "turbo_url"
    if not _has_overpass_skeleton(q):
        return "no_ql_skeleton"
    return None


_DUAL_LOCATION_RE = re.compile(
    r"(\(\s*(?:around|area|bbox)\b[^)]*\))\s*(\(\s*(?:around|area|bbox)\b[^)]*\))",
    re.I,
)


def _location_kind(filter_text: str) -> str:
    t = (filter_text or "").lstrip("( \t").lower()
    if t.startswith("around"):
        return "around"
    if t.startswith("area"):
        return "area"
    if t.startswith("bbox"):
        return "bbox"
    return "other"


def _strip_dual_location_filters(
    query: str, ops: list[str], *, prefer: str
) -> str:
    """Remove illegal back-to-back location filters; keep one per ``prefer`` policy."""
    prefer = (prefer or "around").strip().lower()

    def _choose(a: str, b: str) -> str:
        if prefer == "first":
            return a
        ka, kb = _location_kind(a), _location_kind(b)
        if prefer in (ka, kb):
            return a if ka == prefer else b
        return a

    q = query
    n = 0
    while True:
        m = _DUAL_LOCATION_RE.search(q)
        if not m:
            break
        keep = _choose(m.group(1), m.group(2))
        q = q[: m.start()] + keep + q[m.end() :]
        n += 1
        if n > 64:
            break
    if n:
        ops.append(f"strip_dual_location:{n}:{prefer}")
    return q


def formalize_query(query: str, cfg: dict[str, Any] | None = None) -> FormalizeResult:
    ops: list[str] = []
    original = query or ""
    q = extract_query(original)
    if q != original.strip():
        ops.append("extract_query")
    if not q:
        return FormalizeResult(query="", ops=ops or ["empty"], changed=bool(original.strip()))

    q = _strip_markdown_links(q, ops)
    reason = _reject_reason(q)
    if reason:
        ops.append(f"reject_garbage:{reason}")
        return FormalizeResult(query="", ops=ops, changed=True)

    q = _strip_json_escapes(q, ops)
    q = _fix_area_name_filters(q, ops)
    q = _fix_bare_places(q, ops)
    q = _close_geocode_mustache(q, ops)
    q = _soften_bare_area(q, ops)
    q = _normalize_out_variants(q, ops)
    q = _dedupe_union_arms(q, ops)
    q = _strip_absurd_around(q, ops)

    formalize_block = dict((cfg or {}).get("formalize") or {})
    dual = dict(formalize_block.get("dual_location_filters") or {})
    if dual.get("enabled", True):
        q = _strip_dual_location_filters(
            q, ops, prefer=str(dual.get("prefer") or "around")
        )

    q = _inject_bbox(q, ops)

    for open_ch, close_ch, label in (("[", "]", "brackets"), ("(", ")", "parens")):
        q2, add, rem = _balance_pairs(q, open_ch, close_ch)
        if add or rem:
            ops.append(f"balance_{label}:+{add}/-{rem}")
            q = q2

    q = _ensure_terminators(q, ops)
    # Spacing cleanup (incl. multi-space indent) under its own op name
    q = _op(ops, "normalize_whitespace", q, _collapse_ws(q).strip())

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
    row: dict[str, Any], cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    out = dict(row)
    raw_pred = row.get("pred_query") or ""
    if not str(raw_pred).strip() and row.get("raw_output"):
        raw_pred = extract_query(str(row["raw_output"]))
        out["pred_query_extracted"] = raw_pred

    result = formalize_query(str(raw_pred), cfg=cfg)
    out["pred_query_raw"] = raw_pred
    out["pred_query"] = result.query
    out["formalize_ops"] = result.ops
    out["formalize_changed"] = result.changed
    return out
