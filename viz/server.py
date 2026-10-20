"""Local MapLibre viewer for custom OverpassQL queries.

MapLibre JS/CSS and optional pmtiles.js are vendored. Query geometry uses
local Overpass/Nominatim. Basemap uses local planet.pmtiles when present.
"""

from __future__ import annotations

import json
import mimetypes
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse, unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_settings
from src.data import Example
from src.formalize import formalize_query
from src.geojson_overpass import query_to_geojson
from src.infer import Ollama, extract_query
from src.methods import build_prompt_for_example
from src.overpass import Nominatim

VIZ_DIR = Path(__file__).resolve().parent
VENDOR_DIR = VIZ_DIR / "vendor"
STYLES_DIR = VIZ_DIR / "styles"

_DEFAULT_PMTILES = Path("/data/evandevyver/tiles/planet.pmtiles")


def viz_ai_config(cfg: dict) -> dict[str, str]:
    """Resolve MapLibre AI defaults from settings + OLLAMA_HOST."""
    viz = dict(cfg.get("viz") or {})
    host = (
        os.environ.get("OLLAMA_HOST")
        or os.environ.get("OVERPASS_OLLAMA_HOST")
        or viz.get("ollama_host")
        or "http://127.0.0.1:11434"
    )
    if not str(host).startswith("http"):
        host = "http://" + str(host)
    return {
        "ai_model": str(viz.get("ai_model") or "qwen2.5-coder:14b"),
        "ai_method": str(viz.get("ai_method") or "rag_few_shot"),
        "ollama_host": str(host).rstrip("/"),
    }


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
        # Styles/HTML change often during thesis work — avoid sticky browser cache.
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
                    # suffix: bytes=-N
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
        # Same routes as GET; _file / _json / _send_pmtiles skip bodies when command is HEAD.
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
            # MapLibre requests /sprites/.../ofm.json and ofm.png (and @2x)
            ctype = None
            if sprite_path.suffix == ".json":
                ctype = "application/json; charset=utf-8"
            elif sprite_path.suffix == ".png":
                ctype = "image/png"
            return self._file(sprite_path, ctype)

        if path == "/api/health":
            ai = viz_ai_config(self.cfg)
            ollama = Ollama.from_cfg(ai["ollama_host"], self.cfg)
            ollama_ok = ollama.up()
            return self._json(
                200,
                {
                    "ok": True,
                    "interpreter_url": self.cfg["overpass"].get("interpreter_url"),
                    "nominatim_url": self.cfg["overpass"].get("nominatim_url"),
                    "convert_url": self.cfg["overpass"].get("convert_url"),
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
                    "ai_model": ai["ai_model"],
                    "ai_method": ai["ai_method"],
                },
            )

        if path == "/api/geojson":
            try:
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

        if u.path == "/api/generate":
            return self._handle_generate(body)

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
            fc = query_to_geojson(
                query,
                interpreter_url=self.cfg["overpass"]["interpreter_url"],
                nominatim=self.nominatim,
                bbox=bbox,
                timeout=int(self.cfg["overpass"].get("timeout_seconds", 120)),
            )
            return self._json(200, fc)
        except Exception as exc:
            return self._json(400, {"error": str(exc)})

    def _handle_generate(self, body: dict) -> None:
        nl = (body.get("nl") or "").strip()
        if not nl:
            return self._json(400, {"error": "nl is required"})

        bbox = body.get("bbox")
        if isinstance(bbox, str):
            bbox = bbox.strip() or None
        else:
            bbox = None

        ai = viz_ai_config(self.cfg)
        model = ai["ai_model"]
        method = ai["ai_method"]
        ollama = Ollama.from_cfg(ai["ollama_host"], self.cfg)

        if not ollama.up():
            return self._json(
                503,
                {
                    "error": (
                        f"Ollama is not reachable at {ai['ollama_host']}. "
                        "Start it with: ollama serve"
                    ),
                    "ollama_ok": False,
                    "ollama_host": ai["ollama_host"],
                    "model": model,
                    "method": method,
                },
            )

        example = Example(index=-1, nl=nl, gold_query="", bbox=bbox or "")
        try:
            prompt = build_prompt_for_example(example, self.cfg, method=method)
            gen = ollama.generate(model, prompt, self.cfg)
            raw_out = gen.content or ""
            extracted = extract_query(raw_out)
            formalized = formalize_query(extracted)
            query = (formalized.query or extracted or "").strip()
            return self._json(
                200,
                {
                    "query": query,
                    "model": model,
                    "method": method,
                    "raw": raw_out,
                },
            )
        except ImportError as exc:
            return self._json(500, {"error": str(exc), "model": model, "method": method})
        except Exception as exc:
            return self._json(
                500,
                {"error": str(exc), "model": model, "method": method},
            )


def run_viz_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    initial_query: str | None = None,
) -> None:
    cfg = load_settings()
    if not (VENDOR_DIR / "maplibre-gl.js").is_file():
        print(
            "ERROR: missing viz/vendor/maplibre-gl.js — run:\n"
            "  bash scripts/fetch_maplibre.sh",
            file=sys.stderr,
        )
        sys.exit(1)

    pmtiles_path = resolve_pmtiles_path()
    pmtiles_js = VENDOR_DIR / "pmtiles.js"
    if pmtiles_path and not pmtiles_js.is_file():
        print(
            "WARN: planet.pmtiles found but viz/vendor/pmtiles.js is missing.\n"
            "  bash scripts/fetch_maplibre.sh\n"
            "Falling back to OpenFreeMap until pmtiles.js is vendored.",
            file=sys.stderr,
        )

    nominatim = Nominatim(cfg["overpass"]["nominatim_url"], Path(cfg["cache_path"]))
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
    print(f"AI:        {ai['ai_model']} · {ai['ai_method']} @ {ai['ollama_host']}")
    if pmtiles_path and pmtiles_js.is_file():
        print(f"Basemap:   local PMTiles -> {pmtiles_path}")
    elif pmtiles_path:
        print(f"Basemap:   OpenFreeMap (PMTiles present, need pmtiles.js): {pmtiles_path}")
    else:
        print("Basemap:   OpenFreeMap liberty (no local planet.pmtiles)")
    print("Waiting for requests (Ctrl+C to stop)…")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        nominatim.save_cache()
