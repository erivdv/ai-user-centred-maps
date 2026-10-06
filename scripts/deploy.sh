#!/usr/bin/env bash
# Optional helper: start paper Overpass + Nominatim AFTER data + .env exist.
# Also vendors MapLibre for fully offline viz.
# Does NOT create or commit any .env file.
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data/evandevyver}"
REPO_DIR="${REPO_DIR:-$DATA_ROOT/src/ai-user-centred-maps}"

cd "$REPO_DIR"

if [[ ! -f .env.local-eval ]]; then
  echo "ERROR: missing .env.local-eval (create it on the server only; do not git commit it)." >&2
  exit 1
fi

set -a
# shellcheck disable=SC1091
source .env.local-eval
set +a

PAPER_DB="${OVERPASS_PAPER_DB:?OVERPASS_PAPER_DB not set in .env.local-eval}"
NOM_DATA="${NOMINATIM_DATA:?NOMINATIM_DATA not set in .env.local-eval}"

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
docker compose -f docker-compose.local-eval.yml --env-file .env.local-eval up -d --build

echo "==> Overpass interpreter"
curl -sS "http://127.0.0.1:12345/api/interpreter" \
  --data-urlencode 'data=[out:json];node(1);out;' | head -c 400 || true
echo
echo "==> Overpass convert (OQS) — may return HTML or XML"
curl -sS "http://127.0.0.1:12345/api/convert?data=%5Bout%3Ajson%5D%3Bnode%281%29%3Bout%3B&target=xml" \
  | head -c 300 || true
echo

echo "Nominatim import may take days: docker logs -f nominatim-world"
echo
echo "Fully local scoring / viz (no public APIs):"
echo "  export OVERPASS_INTERPRETER_URL=http://127.0.0.1:12345/api/interpreter"
echo "  export OVERPASS_NOMINATIM_URL=http://127.0.0.1:8080/search"
echo "  export OVERPASS_CONVERT_URL=http://127.0.0.1:12345/api/convert"
echo "  python scripts/score_oqs.py --source formalized"
echo "  python scripts/score_ex.py --source formalized"
echo "  python scripts/maplibre.py --host 127.0.0.1 --no-open-browser"
