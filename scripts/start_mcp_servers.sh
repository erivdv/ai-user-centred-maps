#!/bin/bash
# Start both OSM MCP servers for rag_mcp / rag_mcp_k10 (Cyto or ALAN login/compute).
#
#   bash scripts/start_mcp_servers.sh
#   bash scripts/start_mcp_servers.sh --status
#   bash scripts/start_mcp_servers.sh --stop
#
# Ports (override with env):
#   MCP_TAGGING_PORT=3000  → gander osm-tagging-schema-mcp (HTTP)
#   MCP_OSM_PORT=8888      → GRABOSM/osm-mcp (HTTP REST)

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs third_party

TAGGING_PORT="${MCP_TAGGING_PORT:-3000}"
OSM_PORT="${MCP_OSM_PORT:-8888}"
TAGGING_PID_FILE="$ROOT/logs/mcp-tagging.pid"
OSM_PID_FILE="$ROOT/logs/mcp-osm.pid"
OSM_DIR="$ROOT/third_party/osm-mcp"

status() {
  echo "tagging-schema: http://127.0.0.1:${TAGGING_PORT}"
  if curl -sf -m 3 "http://127.0.0.1:${TAGGING_PORT}/ready" >/dev/null 2>&1 \
    || curl -sf -m 3 "http://127.0.0.1:${TAGGING_PORT}/health" >/dev/null 2>&1; then
    echo "  ready"
  else
    echo "  DOWN"
  fi
  echo "grab osm-mcp:    http://127.0.0.1:${OSM_PORT}"
  if curl -sf -m 3 "http://127.0.0.1:${OSM_PORT}/health" >/dev/null 2>&1 \
    || curl -sf -m 3 "http://127.0.0.1:${OSM_PORT}/api/info" >/dev/null 2>&1; then
    echo "  ready"
  else
    echo "  DOWN"
  fi
}

stop_one() {
  local pid_file=$1
  if [[ -f "$pid_file" ]]; then
    local pid
    pid=$(cat "$pid_file" || true)
    if [[ -n "${pid:-}" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      sleep 1
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$pid_file"
  fi
}

if [[ "${1:-}" == "--status" ]]; then
  status
  exit 0
fi

if [[ "${1:-}" == "--stop" ]]; then
  stop_one "$TAGGING_PID_FILE"
  stop_one "$OSM_PID_FILE"
  # also free ports if orphaned
  for port in "$TAGGING_PORT" "$OSM_PORT"; do
    if command -v fuser >/dev/null 2>&1; then
      fuser -k "${port}/tcp" 2>/dev/null || true
    fi
  done
  echo "Stopped MCP servers."
  exit 0
fi

if ! command -v node >/dev/null 2>&1; then
  echo "ERROR: node/npm required for MCP servers" >&2
  exit 1
fi
if ! command -v npx >/dev/null 2>&1; then
  echo "ERROR: npx required" >&2
  exit 1
fi

# ── 1) Tagging schema MCP (HTTP) ───────────────────────────────────────────
if curl -sf -m 2 "http://127.0.0.1:${TAGGING_PORT}/ready" >/dev/null 2>&1; then
  echo "tagging-schema already up on :${TAGGING_PORT}"
else
  echo "Starting osm-tagging-schema-mcp on :${TAGGING_PORT}…"
  (
    export TRANSPORT=http
    export PORT="$TAGGING_PORT"
    export HOST=127.0.0.1
    export LOG_LEVEL="${LOG_LEVEL:-WARN}"
    nohup npx -y @gander-tools/osm-tagging-schema-mcp \
      >"$ROOT/logs/mcp-tagging.out" 2>&1 &
    echo $! >"$TAGGING_PID_FILE"
  )
fi

# ── 2) Grab osm-mcp (HTTP REST) ────────────────────────────────────────────
if curl -sf -m 2 "http://127.0.0.1:${OSM_PORT}/api/info" >/dev/null 2>&1 \
  || curl -sf -m 2 "http://127.0.0.1:${OSM_PORT}/health" >/dev/null 2>&1; then
  echo "grab osm-mcp already up on :${OSM_PORT}"
else
  if [[ ! -d "$OSM_DIR/.git" ]]; then
    echo "Cloning GRABOSM/osm-mcp → third_party/osm-mcp…"
    git clone --depth 1 https://github.com/GRABOSM/osm-mcp.git "$OSM_DIR"
  fi
  if [[ ! -d "$OSM_DIR/node_modules" ]]; then
    echo "npm install osm-mcp…"
    (cd "$OSM_DIR" && npm install)
  fi
  if [[ ! -f "$OSM_DIR/dist/http-server-start.js" ]]; then
    echo "Building osm-mcp…"
    (cd "$OSM_DIR" && npm run build)
  fi
  echo "Starting grab osm-mcp HTTP on :${OSM_PORT}…"
  (
    cd "$OSM_DIR"
    export PORT="$OSM_PORT"
    # http-server-start typically respects PORT
    nohup npm run start:http >"$ROOT/logs/mcp-osm.out" 2>&1 &
    echo $! >"$OSM_PID_FILE"
  )
fi

echo "Waiting for readiness…"
for i in $(seq 1 60); do
  tag_ok=0
  osm_ok=0
  curl -sf -m 2 "http://127.0.0.1:${TAGGING_PORT}/ready" >/dev/null 2>&1 && tag_ok=1 || \
    curl -sf -m 2 "http://127.0.0.1:${TAGGING_PORT}/health" >/dev/null 2>&1 && tag_ok=1 || true
  curl -sf -m 2 "http://127.0.0.1:${OSM_PORT}/api/info" >/dev/null 2>&1 && osm_ok=1 || \
    curl -sf -m 2 "http://127.0.0.1:${OSM_PORT}/health" >/dev/null 2>&1 && osm_ok=1 || true
  if [[ "$tag_ok" == 1 && "$osm_ok" == 1 ]]; then
    echo "Both MCP servers ready."
    status
    exit 0
  fi
  sleep 1
done

echo "WARN: timed out waiting; current status:" >&2
status
echo "Check logs/mcp-tagging.out and logs/mcp-osm.out" >&2
exit 1
