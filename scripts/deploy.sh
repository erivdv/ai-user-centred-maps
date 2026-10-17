#!/usr/bin/env bash
# Cyto: start paper Overpass + Nominatim (no .env file).
# Also vendors MapLibre for fully offline viz.
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data/evandevyver}"
REPO_DIR="${REPO_DIR:-$DATA_ROOT/src/ai-user-centred-maps}"
export OVERPASS_PAPER_DB="${OVERPASS_PAPER_DB:-$DATA_ROOT/overpass-paper}"
export NOMINATIM_DATA="${NOMINATIM_DATA:-$DATA_ROOT/nominatim}"
export NOMINATIM_PASSWORD="${NOMINATIM_PASSWORD:-changeme_nominatim}"
export NOMINATIM_SHM="${NOMINATIM_SHM:-64g}"

cd "$REPO_DIR"

PAPER_DB="$OVERPASS_PAPER_DB"
NOM_DATA="$NOMINATIM_DATA"

if [[ ! -f "$PAPER_DB/db/nodes.bin" && -f "$PAPER_DB/overpass_clone_db/db/nodes.bin" ]]; then
  PAPER_DB="$PAPER_DB/overpass_clone_db"
  export OVERPASS_PAPER_DB="$PAPER_DB"
  echo "NOTE: using nested paper DB at $PAPER_DB"
fi

if [[ ! -f "$PAPER_DB/db/nodes.bin" ]]; then
  echo "ERROR: paper DB missing: $PAPER_DB/db/nodes.bin" >&2
  exit 1
fi

mkdir -p "$NOM_DATA/postgres" "$NOM_DATA/flatnode" "$NOM_DATA/planet"
PBF="$NOM_DATA/planet/planet-latest.osm.pbf"
if [[ ! -f "$PBF" ]]; then
  echo "==> Downloading planet PBF -> $PBF"
  wget -c -O "$PBF" "https://planet.openstreetmap.org/pbf/planet-latest.osm.pbf"
fi
ls -lh "$PBF"

if ! docker ps >/dev/null 2>&1; then
  echo "ERROR: cannot run docker (need docker group + re-login)" >&2
  exit 1
fi

echo "==> Vendor MapLibre (offline viz; one-time network)"
bash scripts/fetch_maplibre.sh

echo "==> docker compose up (Overpass + Nominatim; ports on 127.0.0.1 only)"
docker compose -f docker-compose.local-eval.yml up -d --build

echo "==> Overpass interpreter"
curl -sS "http://127.0.0.1:18081/api/interpreter" \
  --data-urlencode 'data=[out:json];node(1);out;' | head -c 400 || true
echo
echo "==> Overpass convert (OQS) — may return HTML or XML"
curl -sS "http://127.0.0.1:18081/api/convert?data=%5Bout%3Ajson%5D%3Bnode%281%29%3Bout%3B&target=xml" \
  | head -c 300 || true
echo

echo "Nominatim import may take days: docker logs -f nominatim-world"
echo
echo "Fully local scoring / viz (no public APIs):"
echo "  export OVERPASS_INTERPRETER_URL=http://127.0.0.1:18081/api/interpreter"
echo "  export OVERPASS_NOMINATIM_URL=http://127.0.0.1:18080/search"
echo "  export OVERPASS_CONVERT_URL=http://127.0.0.1:18081/api/convert"
echo "  python scripts/score_oqs.py --source formalized"
echo "  python scripts/score_ex.py --source formalized"
echo "  python scripts/maplibre.py --host 127.0.0.1 --no-open-browser"
