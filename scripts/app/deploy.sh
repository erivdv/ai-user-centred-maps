#!/usr/bin/env bash
# Start local Overpass + Nominatim and vendor MapLibre.
# Env: DATA_ROOT, OVERPASS_PAPER_DB, NOMINATIM_DATA, NOMINATIM_PASSWORD, NOMINATIM_SHM
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
DATA_ROOT="${DATA_ROOT:-$HOME/osm-stack}"

export OVERPASS_PAPER_DB="${OVERPASS_PAPER_DB:-$DATA_ROOT/overpass-paper}"
export NOMINATIM_DATA="${NOMINATIM_DATA:-$DATA_ROOT/nominatim}"
export NOMINATIM_PASSWORD="${NOMINATIM_PASSWORD:-changeme_nominatim}"
export NOMINATIM_SHM="${NOMINATIM_SHM:-16g}"

cd "$REPO_DIR"

PAPER_DB="$OVERPASS_PAPER_DB"
if [[ ! -f "$PAPER_DB/db/nodes.bin" && -f "$PAPER_DB/overpass_clone_db/db/nodes.bin" ]]; then
  PAPER_DB="$PAPER_DB/overpass_clone_db"
  export OVERPASS_PAPER_DB="$PAPER_DB"
  echo "NOTE: using nested Overpass DB at $PAPER_DB"
fi

if [[ ! -f "$PAPER_DB/db/nodes.bin" ]]; then
  echo "ERROR: Overpass DB missing: $PAPER_DB/db/nodes.bin" >&2
  echo "  Set OVERPASS_PAPER_DB to a folder that contains db/nodes.bin" >&2
  echo "  Paper dump:  https://www.cl.uni-heidelberg.de/~rschuman/files/overpassnl/db_dump/" >&2
  exit 1
fi

mkdir -p "$NOMINATIM_DATA/postgres" "$NOMINATIM_DATA/flatnode" "$NOMINATIM_DATA/planet"
PBF="$NOMINATIM_DATA/planet/planet-latest.osm.pbf"
if [[ ! -f "$PBF" && ! -L "$PBF" ]]; then
  echo "WARN: no Nominatim PBF at $PBF" >&2
  echo "  Hard-link a Geofabrik extract (not symlink; Docker mount), e.g.:" >&2
  echo "    ln -f \"\$DATA_ROOT/pbf/belgium-latest.osm.pbf\" \"$PBF\"" >&2
  echo "  Nominatim will fail to import until that file exists." >&2
fi

if ! docker ps >/dev/null 2>&1; then
  echo "ERROR: cannot run docker (need docker group + re-login)" >&2
  exit 1
fi

echo "==> Vendor MapLibre (offline viz; one-time network)"
bash scripts/app/fetch_maplibre.sh

echo "==> docker compose up (Overpass + Nominatim; ports on 127.0.0.1 only)"
echo "    OVERPASS_PAPER_DB=$OVERPASS_PAPER_DB"
echo "    NOMINATIM_DATA=$NOMINATIM_DATA"
docker compose up -d --build

echo "==> Overpass interpreter"
curl -sS "http://127.0.0.1:4111/api/interpreter" \
  --data-urlencode 'data=[out:json];node(1);out;' | head -c 400 || true
echo
echo "==> Overpass convert (OQS) - may return HTML or XML"
curl -sS "http://127.0.0.1:4113/api/convert?data=%5Bout%3Ajson%5D%3Bnode%281%29%3Bout%3B&target=xml" \
  | head -c 300 || true
echo

echo "Nominatim import (first boot) may take hours todays: docker logs -f nominatim-world"
echo
echo "Fully local MapLibre:"
echo "  export OVERPASS_INTERPRETER_URL=http://127.0.0.1:4111/api/interpreter"
echo "  export OVERPASS_NOMINATIM_URL=http://127.0.0.1:4112/search"
echo "  export OVERPASS_CONVERT_URL=http://127.0.0.1:4113/api/convert"
echo "  export OVERPASS_CACHE_MAX_MB=8192"
echo "  python scripts/app/maplibre.py --host 127.0.0.1 --port 4110 --no-open-browser"
