"""Local MapLibre viewer for custom OverpassQL queries.

MapLibre JS/CSS and optional pmtiles.js are vendored. Query geometry uses
local Overpass/Nominatim. Basemap uses local planet.pmtiles when present.
AI: Ollama for ICL methods; HF+LoRA worker for Fine-tuning (+ RAG).
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse, unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_settings
from src.data import Example, append_pair
from src.formalize import formalize_query
from src.geojson_overpass import query_to_geojson
from src.infer import Ollama, extract_query
from src.mcp_agent import InferenceCancelled
from src.mcp_bridge import mcp_status
from src.methods import RAG_METHODS, clear_retrieval_caches, retrieve_exemplar_records
from src.overpass import Nominatim
from viz.runtime import (
    RuntimeManager,
    find_model,
    get_manager,
    load_scores,
    ollama_host_from_cfg,
    viz_section,
)


def cfg_for_viz(cfg: dict) -> dict:
    """Enable confirmed exemplars for MapLibre RAG when viz flag is set."""
    viz = viz_section(cfg)
    if not viz.get("include_confirmed_exemplars", True):
        return cfg
    out = dict(cfg)
    retrieval = dict(out.get("retrieval") or {})
    retrieval["include_confirmed"] = True
    out["retrieval"] = retrieval
    return out


def _parse_mcp_trace(raw: str | None, status: dict | None = None) -> dict:
    """Parse MCP marker sections and tool lines from prediction raw_output."""
    text = raw or ""
    steps: list[dict] = []
    calls: list[dict] = []
    marker_re = re.compile(r"^---(MCP_[A-Z_]+)---\s*$", re.M)
    parts = marker_re.split(text)
    # parts: [preamble, MARKER, body, MARKER, body, ...]
    if len(parts) == 1:
        if "MCP" in text.upper():
            steps.append({"kind": "raw", "summary": text[:400]})
    else:
        for i in range(1, len(parts), 2):
            kind = parts[i]
            body = (parts[i + 1] if i + 1 < len(parts) else "").strip()
            steps.append(
                {
                    "kind": kind,
                    "summary": body[:600] if body else "",
                }
            )
            if kind in {"MCP_FEEDBACK", "MCP_SKIP_REFINE"} and body:
                for line in body.splitlines():
                    line = line.strip()
                    if not line or line.startswith("reason=") or line.startswith("MCP status:"):
                        continue
                    server = None
                    tool = None
                    if line.startswith("tagging-schema "):
                        server = "tagging-schema"
                        rest = line[len("tagging-schema ") :]
                        tool = rest.split(":", 1)[0].strip()
                    elif line.startswith("grab "):
                        server = "grab-osm"
                        rest = line[len("grab ") :]
                        tool = rest.split(":", 1)[0].strip()
                    if server and tool:
                        calls.append(
                            {
                                "server": server,
                                "tool": tool,
                                "summary": line[:320],
                            }
                        )
    return {
        "status": status or {},
        "steps": steps,
        "calls": calls,
    }


def _first_inference_text(raw: str | None, extracted: str) -> str:
    """Model output before MCP markers / post-handling (formalize is separate)."""
    text = (raw or "").strip()
    if text:
        m = re.search(r"^---MCP_", text, re.M)
        if m:
            text = text[: m.start()].strip()
        if text:
            return text
    return (extracted or "").strip()


def _build_generate_trace(
    *,
    cfg: dict,
    nl: str,
    model: str | None,
    method: str,
    pred,
    extracted: str,
    formalized,
) -> dict:
    exemplars: list[dict] = []
    if method in RAG_METHODS:
        try:
            exemplars = retrieve_exemplar_records(cfg, nl, method, model=model)
        except Exception as exc:
            exemplars = [{"error": str(exc)}]

    status = None
    try:
        status = mcp_status(cfg)
    except Exception:
        status = {}

    raw = getattr(pred, "raw_output", None)
    mcp = _parse_mcp_trace(raw, status)
    first_inference = _first_inference_text(raw, extracted)
    formalize = {
        "before": extracted or "",
        "after": (formalized.query if formalized else "") or "",
        "ops": list(getattr(formalized, "ops", None) or []),
        "changed": bool(getattr(formalized, "changed", False)),
    }

    sequence: list[dict] = [{"step": "prompt_build", "detail": f"method={method}"}]
    if exemplars and not (len(exemplars) == 1 and exemplars[0].get("error")):
        sequence.append(
            {
                "step": "retrieve",
                "detail": f"{len(exemplars)} exemplars",
            }
        )
    sequence.append({"step": "draft_generate", "detail": model or ""})
    for st in mcp.get("steps") or []:
        sequence.append(
            {
                "step": str(st.get("kind") or "mcp").lower(),
                "detail": (st.get("summary") or "")[:160],
            }
        )
    sequence.append(
        {
            "step": "formalize",
            "detail": (
                "changed: " + ", ".join(formalize["ops"])
                if formalize["changed"]
                else "unchanged"
            ),
        }
    )

    return {
        "exemplars": exemplars,
        "first_inference": first_inference,
        "mcp": mcp,
        "formalize": formalize,
        "sequence": sequence,
        "inference_seconds": getattr(pred, "inference_seconds", None),
    }


def viz_ai_config(cfg: dict) -> dict[str, str]:
    viz = viz_section(cfg)
    host = ollama_host_from_cfg(cfg)
    return {
        "ai_model": str(viz.get("ai_model") or "") or "",
        "ai_method": str(viz.get("ai_method") or "rag_few_shot"),
        "ollama_host": host,
    }


VIZ_DIR = Path(__file__).resolve().parent
VENDOR_DIR = VIZ_DIR / "vendor"
STYLES_DIR = VIZ_DIR / "styles"

_DEFAULT_PMTILES = Path(
    os.environ.get("DATA_ROOT", str(Path.home() / "osm-stack"))
) / "tiles" / "planet.pmtiles"


def _is_loopback_url(url: str | None) -> bool:
    u = (url or "").lower()
    return any(
        h in u
        for h in (
            "://127.0.0.1",
            "://localhost",
            "://[::1]",
            "://0.0.0.0",
        )
    )


def overpass_display_label(cfg: dict) -> str:
    """UI label: paper | updated | public (from OVERPASS_BACKEND / OVERPASS_PAPER_DB)."""
    overpass = cfg.get("overpass") or {}
    url = str(overpass.get("interpreter_url") or "")
    if url and not _is_loopback_url(url):
        return "public"
    backend = (
        os.environ.get("OVERPASS_BACKEND")
        or str(overpass.get("backend") or "")
    ).strip().lower()
    if backend == "updated":
        return "updated"
    if backend == "public":
        return "public"
    db = (
        os.environ.get("OVERPASS_PAPER_DB")
        or str((cfg.get("osm_disk") or {}).get("paper_db") or "")
    ).lower().replace("\\", "/")
    if "overpass-updated" in db or db.rstrip("/").endswith("/updated"):
        return "updated"
    return "paper"


def nominatim_display_label(cfg: dict) -> str:
    """Short label for UI: local | public."""
    url = str((cfg.get("overpass") or {}).get("nominatim_url") or "")
    if url and not _is_loopback_url(url):
        return "public"
    return "local"


def resolve_pmtiles_path() -> Path | None:
    raw = (os.environ.get("MAP_PMTILES") or "").strip()
    if raw:
        path = Path(raw).expanduser()
        return path if path.is_file() else None
    if _DEFAULT_PMTILES.is_file():
        return _DEFAULT_PMTILES
    local = VIZ_DIR / "tiles" / "planet.pmtiles"
    return local if local.is_file() else None


class VizHandler(BaseHTTPRequestHandler):
    cfg: dict
    nominatim: Nominatim
    initial_query: str = ""
    pmtiles_path: Path | None = None

    def log_message(self, fmt: str, *args) -> None:
        return

    def _json(self, code: int, payload: dict | list) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _file(self, path: Path, content_type: str | None = None) -> None:
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if path.suffix in {".html", ".json", ".js", ".css"}:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _send_pmtiles(self) -> None:
        path = self.pmtiles_path
        if path is None or not path.is_file():
            self.send_error(404, "planet.pmtiles not found")
            return
        size = path.stat().st_size
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            spec = range_header[len("bytes=") :].strip()
            if "," in spec:
                self.send_error(416)
                return
            start_s, _, end_s = spec.partition("-")
            try:
                if start_s == "":
                    length = int(end_s)
                    start = max(0, size - length)
                    end = size - 1
                else:
                    start = int(start_s)
                    end = int(end_s) if end_s else size - 1
            except ValueError:
                self.send_error(416)
                return
            if start < 0 or end < start or start >= size:
                self.send_error(416)
                return
            end = min(end, size - 1)
            length = end - start + 1
            with path.open("rb") as handle:
                handle.seek(start)
                data = handle.read(length)
            self.send_response(206)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        if self.command == "HEAD":
            return
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                self.wfile.write(chunk)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS, HEAD")
        self.send_header("Access-Control-Allow-Headers", "Range, Content-Type")
        self.send_header("Access-Control-Expose-Headers", "Content-Range, Accept-Ranges, Content-Length")
        self.end_headers()

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        path = unquote(u.path)

        if path in ("/", "/index.html"):
            return self._file(VIZ_DIR / "index.html", "text/html; charset=utf-8")

        if path == "/tiles/planet.pmtiles":
            return self._send_pmtiles()

        if path.startswith("/vendor/"):
            rel = path[len("/vendor/") :]
            if ".." in rel or rel.startswith(("/", "\\")):
                self.send_error(400)
                return
            return self._file(VENDOR_DIR / rel)

        if path.startswith("/styles/"):
            rel = path[len("/styles/") :]
            if ".." in rel or rel.startswith(("/", "\\")):
                self.send_error(400)
                return
            return self._file(STYLES_DIR / rel, "application/json; charset=utf-8")

        if path.startswith("/fonts/"):
            rel = path[len("/fonts/") :]
            if ".." in rel or rel.startswith(("/", "\\")):
                self.send_error(400)
                return
            return self._file(VIZ_DIR / "fonts" / rel, "application/x-protobuf")

        if path.startswith("/sprites/"):
            rel = path[len("/sprites/") :]
            if ".." in rel or rel.startswith(("/", "\\")):
                self.send_error(400)
                return
            sprite_path = VIZ_DIR / "sprites" / rel
            ctype = None
            if sprite_path.suffix == ".json":
                ctype = "application/json; charset=utf-8"
            elif sprite_path.suffix == ".png":
                ctype = "image/png"
            return self._file(sprite_path, ctype)

        if path == "/api/catalog":
            return self._json(200, get_manager().catalog())

        if path == "/api/health":
            ai = viz_ai_config(self.cfg)
            ollama = Ollama.from_cfg(ai["ollama_host"], self.cfg)
            ollama_ok = ollama.up()
            rt = get_manager().state()
            return self._json(
                200,
                {
                    "ok": True,
                    "interpreter_url": self.cfg["overpass"].get("interpreter_url"),
                    "nominatim_url": self.cfg["overpass"].get("nominatim_url"),
                    "convert_url": self.cfg["overpass"].get("convert_url"),
                    "overpass": overpass_display_label(self.cfg),
                    "nominatim": nominatim_display_label(self.cfg),
                    "initial_query": self.initial_query or "",
                    "vendor_ok": (VENDOR_DIR / "maplibre-gl.js").is_file(),
                    "pmtiles_ok": bool(self.pmtiles_path and self.pmtiles_path.is_file()),
                    "pmtiles_path": str(self.pmtiles_path) if self.pmtiles_path else None,
                    "pmtiles_js_ok": (VENDOR_DIR / "pmtiles.js").is_file(),
                    "fonts_ok": (VIZ_DIR / "fonts").is_dir()
                    and any((VIZ_DIR / "fonts").iterdir()),
                    "sprites_ok": (VIZ_DIR / "sprites" / "v4" / "light.json").is_file(),
                    "basemap": "local-pmtiles"
                    if (
                        self.pmtiles_path
                        and (VENDOR_DIR / "pmtiles.js").is_file()
                        and (VIZ_DIR / "sprites" / "v4" / "light.json").is_file()
                    )
                    else "incomplete-local",
                    "ollama_ok": ollama_ok,
                    "ollama_host": ai["ollama_host"],
                    "ai_model": rt.get("model"),
                    "ai_method": rt.get("method") or ai["ai_method"],
                    "runtime": rt,
                },
            )

        if path == "/api/geojson":
            try:
                mgr = get_manager()
                mgr.clear_cancel()
                query = qs.get("query", [""])[0]
                bbox = qs.get("bbox", [""])[0] or None
                if not query.strip():
                    return self._json(
                        200,
                        {"type": "FeatureCollection", "features": [], "error": "empty query"},
                    )
                fc = query_to_geojson(
                    query,
                    interpreter_url=self.cfg["overpass"]["interpreter_url"],
                    nominatim=self.nominatim,
                    bbox=bbox,
                    timeout=int(self.cfg["overpass"].get("timeout_seconds", 120)),
                )
                if mgr.is_cancelled():
                    return self._json(499, {"error": "cancelled", "cancelled": True})
                return self._json(200, fc)
            except Exception as exc:
                return self._json(400, {"error": str(exc)})

        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return self._json(400, {"error": "invalid JSON"})

        if u.path == "/api/runtime":
            return self._handle_runtime(body)

        if u.path == "/api/generate":
            return self._handle_generate(body)

        if u.path == "/api/cancel":
            mgr = get_manager()
            mgr.request_cancel()
            return self._json(200, {"ok": True, "cancelled": True})

        if u.path == "/api/pair_feedback":
            return self._handle_pair_feedback(body)

        if u.path != "/api/geojson":
            self.send_error(404)
            return

        query = (body.get("query") or "").strip()
        bbox = body.get("bbox") or None
        if not query:
            return self._json(
                200,
                {"type": "FeatureCollection", "features": [], "error": "empty query"},
            )
        try:
            mgr = get_manager()
            mgr.clear_cancel()
            fc = query_to_geojson(
                query,
                interpreter_url=self.cfg["overpass"]["interpreter_url"],
                nominatim=self.nominatim,
                bbox=bbox,
                timeout=int(self.cfg["overpass"].get("timeout_seconds", 120)),
            )
            if mgr.is_cancelled():
                return self._json(499, {"error": "cancelled", "cancelled": True})
            return self._json(200, fc)
        except Exception as exc:
            return self._json(400, {"error": str(exc)})

    def _handle_runtime(self, body: dict) -> None:
        model = body.get("model", None)
        if model is not None and str(model).strip().lower() in {"", "none", "null"}:
            model = None
        method = body.get("method")
        try:
            catalog = get_manager().set_runtime(model, method)
            return self._json(200, catalog)
        except Exception as exc:
            return self._json(400, {"error": str(exc), "catalog": get_manager().catalog()})

    def _handle_pair_feedback(self, body: dict) -> None:
        action = str(body.get("action") or "").strip().lower()
        if action in {"confirm", "v", "yes", "accept"}:
            name = "confirmed"
            action = "confirm"
        elif action in {"reject", "x", "no", "deny"}:
            name = "rejected"
            action = "reject"
        else:
            return self._json(400, {"error": "action must be confirm or reject"})

        nl = body.get("nl") or ""
        query = body.get("query") or ""
        bbox = body.get("bbox")
        if isinstance(bbox, str):
            bbox = bbox.strip() or None
        else:
            bbox = None

        try:
            result = append_pair(
                Path(self.cfg["pair_feedback_path"]),
                name,
                nl,
                query,
                bbox,
                dedupe=(name == "confirmed"),
            )
        except Exception as exc:
            return self._json(500, {"error": str(exc), "action": action})

        if not result.get("ok"):
            return self._json(400, {"error": result.get("reason") or "append failed", "action": action})

        if action == "confirm" and not result.get("skipped"):
            clear_retrieval_caches()

        return self._json(
            200,
            {
                "ok": True,
                "action": action,
                "name": name,
                "index": result.get("index"),
                "skipped": bool(result.get("skipped")),
                "reason": result.get("reason"),
                "path_prefix": f"pair_feedback/dataset.{name}",
            },
        )

    def _handle_generate(self, body: dict) -> None:
        nl = (body.get("nl") or "").strip()
        if not nl:
            return self._json(400, {"error": "nl is required"})

        bbox = body.get("bbox")
        if isinstance(bbox, str):
            bbox = bbox.strip() or None
        else:
            bbox = None

        mgr = get_manager()
        mgr.clear_cancel()
        # Optional client override - switch runtime if needed
        req_model = body.get("model", mgr.model)
        req_method = body.get("method", mgr.method)
        if req_model is not None and str(req_model).strip().lower() in {"", "none", "null"}:
            req_model = None

        if req_model is None:
            return self._json(
                400,
                {"error": "Select a model first (None keeps the GPU free)."},
            )

        try:
            if req_model != mgr.model or req_method != mgr.method or mgr.status != "ready":
                mgr.set_runtime(req_model, req_method)
        except Exception as exc:
            return self._json(503, {"error": str(exc), "model": req_model, "method": req_method})

        model = mgr.model
        method = mgr.method or "rag_few_shot"
        example = Example(index=-1, nl=nl, gold_query="", bbox=bbox or "")
        try:
            if mgr.is_cancelled():
                return self._json(499, {"error": "cancelled", "cancelled": True})
            # Uses RAG (+ MCP refine when method is rag_mcp*) via RuntimeManager
            pred = mgr.generate_example(example, method=method)
            if mgr.is_cancelled():
                return self._json(499, {"error": "cancelled", "cancelled": True})
            extracted = pred.pred_query or extract_query(pred.raw_output) or ""
            formalized = formalize_query(extracted, cfg=self.cfg)
            query = (formalized.query or extracted or "").strip()
            trace = _build_generate_trace(
                cfg=self.cfg,
                nl=nl,
                model=model,
                method=method,
                pred=pred,
                extracted=extracted,
                formalized=formalized,
            )
            score_aliases = None
            ment = find_model(self.cfg, model)
            if ment and ment.get("ollama_tag") and ment.get("ollama_tag") != model:
                score_aliases = [str(ment["ollama_tag"])]
            return self._json(
                200,
                {
                    "query": query,
                    "model": model,
                    "method": method,
                    "raw": pred.raw_output,
                    "scores": load_scores(
                        self.cfg, model, method, aliases=score_aliases
                    ),
                    "trace": trace,
                },
            )
        except InferenceCancelled:
            return self._json(499, {"error": "cancelled", "cancelled": True})
        except ImportError as exc:
            return self._json(500, {"error": str(exc), "model": model, "method": method})
        except Exception as exc:
            return self._json(
                500,
                {"error": str(exc), "model": model, "method": method},
            )


def run_viz_server(
    host: str = "127.0.0.1",
    port: int = 4110,
    open_browser: bool = True,
    initial_query: str | None = None,
) -> None:
    import viz.runtime as runtime_mod

    cfg = cfg_for_viz(load_settings())
    if not (VENDOR_DIR / "maplibre-gl.js").is_file():
        print(
            "ERROR: missing viz/vendor/maplibre-gl.js - run:\n"
            "  bash scripts/app/fetch_maplibre.sh",
            file=sys.stderr,
        )
        sys.exit(1)

    pmtiles_path = resolve_pmtiles_path()
    pmtiles_js = VENDOR_DIR / "pmtiles.js"
    if pmtiles_path and not pmtiles_js.is_file():
        print(
            "WARN: planet.pmtiles found but viz/vendor/pmtiles.js is missing.\n"
            "  bash scripts/app/fetch_maplibre.sh\n"
            "Falling back until pmtiles.js is vendored.",
            file=sys.stderr,
        )

    nominatim = Nominatim(
        cfg["overpass"]["nominatim_url"],
        Path(cfg["cache_path"]),
        place_resolution=dict(cfg.get("place_resolution") or {}),
    )
    runtime_mod.MANAGER = RuntimeManager(cfg)

    VizHandler.cfg = cfg
    VizHandler.nominatim = nominatim
    VizHandler.initial_query = initial_query or ""
    VizHandler.pmtiles_path = pmtiles_path

    httpd = ThreadingHTTPServer((host, port), VizHandler)
    url = f"http://{host}:{port}/"
    if initial_query:
        url += "?prefill=1"
    ai = viz_ai_config(cfg)
    print(f"MapLibre: {url}")
    print(f"Overpass:  {cfg['overpass'].get('interpreter_url')}")
    print(f"Nominatim: {cfg['overpass'].get('nominatim_url')}")
    print(f"Convert:   {cfg['overpass'].get('convert_url')}")
    print(f"AI:        select in UI (Ollama @ {ai['ollama_host']}; FT via HF worker)")
    try:
        mcp = mcp_status(cfg)
        tag_s = "ready" if mcp.get("tagging_schema_ok") else "DOWN"
        grab_s = "ready" if mcp.get("osm_mcp_ok") else "DOWN"
        print(f"MCP tag:   {mcp.get('tagging_schema_url')} ({tag_s})")
        print(f"MCP grab:  {mcp.get('osm_mcp_url')} ({grab_s})")
        if not (mcp.get("tagging_schema_ok") or mcp.get("osm_mcp_ok")):
            print("MCP:       none up - rag_mcp* will draft-only; run bash scripts/app/start_mcp_servers.sh")
    except Exception as exc:
        print(f"MCP:       status check failed ({exc})")
    if pmtiles_path and pmtiles_js.is_file():
        print(f"Basemap:   local PMTiles -> {pmtiles_path}")
    elif pmtiles_path:
        print(f"Basemap:   incomplete (PMTiles present, need pmtiles.js): {pmtiles_path}")
    else:
        print("Basemap:   incomplete (no local planet.pmtiles)")
    print("Waiting for requests (Ctrl+C to stop)...")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            get_manager().free_gpu()
        except Exception:
            pass
        nominatim.save_cache()
