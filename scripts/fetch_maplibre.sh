#!/usr/bin/env bash
# Download MapLibre GL assets into viz/vendor/ (one-time; then viz is offline).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR="$ROOT/viz/vendor"
VER="${MAPLIBRE_VERSION:-4.7.1}"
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
ls -lh "$VENDOR"
echo "Done. Viz will load /vendor/* locally (no CDN at runtime)."
