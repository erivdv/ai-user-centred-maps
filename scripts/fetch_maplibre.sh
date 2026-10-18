#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR="$ROOT/viz/vendor"
VER="${MAPLIBRE_VERSION:-4.7.1}"
PMTILES_VER="${PMTILES_VERSION:-3.2.1}"
mkdir -p "$VENDOR"
base="https://unpkg.com/maplibre-gl@${VER}/dist"
for f in maplibre-gl.js maplibre-gl.js.map maplibre-gl.css; do
  if [[ -f "$VENDOR/$f" ]]; then
    echo "OK $f"
    continue
  fi
  echo "Fetching $f"
  wget -q -O "$VENDOR/$f" "$base/$f" || curl -fsSL -o "$VENDOR/$f" "$base/$f"
done
if [[ -f "$VENDOR/pmtiles.js" ]]; then
  echo "OK pmtiles.js"
else
  echo "Fetching pmtiles.js"
  wget -q -O "$VENDOR/pmtiles.js" "https://unpkg.com/pmtiles@${PMTILES_VER}/dist/pmtiles.js" \
    || curl -fsSL -o "$VENDOR/pmtiles.js" "https://unpkg.com/pmtiles@${PMTILES_VER}/dist/pmtiles.js"
fi
ls -lh "$VENDOR"
echo "Done. Viz will load /vendor/* locally (no CDN at runtime)."
