"""Local MapLibre viewer for custom OverpassQL queries."""

from __future__ import annotations

import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_settings
from src.geojson_overpass import query_to_geojson
from src.overpass import Nominatim

VIZ_DIR = Path(__file__).resolve().parent


class VizHandler(BaseHTTPRequestHandler):
    cfg: dict
    nominatim: Nominatim
    initial_query: str = ""

    def log_message(self, fmt: str, *args) -> None:
        return

    def _json(self, code: int, payload: dict | list) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, content_type: str) -> None:
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        qs = parse_qs(u.query)

        if u.path in ("/", "/index.html"):
            return self._file(VIZ_DIR / "index.html", "text/html; charset=utf-8")

        if u.path == "/api/health":
            return self._json(
                200,
                {
                    "ok": True,
                    "interpreter_url": self.cfg["overpass"].get("interpreter_url"),
                    "initial_query": self.initial_query or "",
                },
            )

        if u.path == "/api/geojson":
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
        if u.path != "/api/geojson":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return self._json(400, {"error": "invalid JSON"})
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


def run_viz_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    initial_query: str | None = None,
) -> None:
    cfg = load_settings()
    # Do NOT load OverpassServices / overpass_cache.pickle (~GB) — viz hits the
    # interpreter directly and only needs Nominatim for {{geocodeArea:…}}.
    nominatim = Nominatim(cfg["overpass"]["nominatim_url"], Path(cfg["cache_path"]))
    VizHandler.cfg = cfg
    VizHandler.nominatim = nominatim
    VizHandler.initial_query = initial_query or ""

    httpd = ThreadingHTTPServer((host, port), VizHandler)
    url = f"http://{host}:{port}/"
    if initial_query:
        url += "?prefill=1"
    print(f"MapLibre: {url}")
    print(f"Overpass: {cfg['overpass'].get('interpreter_url')}")
    print("Waiting for requests (Ctrl+C to stop)…")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        nominatim.save_cache()
