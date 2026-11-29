#!/usr/bin/env bash
# One-time download of Protomaps fonts + sprites for fully local MapLibre.
# planet.pmtiles is Protomaps schema (roads/places/…) — style JSON lives in
# viz/styles/offline.json (committed; no npm required on Cyto).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VIZ="$ROOT/viz"
TMP="${TMPDIR:-/tmp}/pm-assets-$$"
mkdir -p "$VIZ/fonts" "$VIZ/sprites/v4" "$VIZ/styles" "$TMP"
cd "$TMP"

if [[ ! -f "$VIZ/styles/offline.json" ]]; then
  echo "ERROR: missing $VIZ/styles/offline.json — git pull the repo (Protomaps light style)." >&2
  exit 1
fi

python3 - <<PY
import json, sys
from pathlib import Path
s = json.loads(Path(r"$VIZ/styles/offline.json").read_text())
src = list(s.get("sources") or {})
if "protomaps" not in src:
    print("ERROR: offline.json is not a Protomaps style (sources=%s). git pull." % src, file=sys.stderr)
    sys.exit(1)
print("OK style: sources=%s layers=%d" % (src, len(s.get("layers") or [])))
PY

echo "Cloning protomaps/basemaps-assets (fonts + sprites)…"
git clone --depth 1 https://github.com/protomaps/basemaps-assets.git
rm -rf "$VIZ/fonts"
mkdir -p "$VIZ/fonts"
cp -a basemaps-assets/fonts/. "$VIZ/fonts/"
mkdir -p "$VIZ/sprites/v4"
cp -f basemaps-assets/sprites/v4/light.json \
      basemaps-assets/sprites/v4/light.png \
      basemaps-assets/sprites/v4/light@2x.json \
      basemaps-assets/sprites/v4/light@2x.png \
      "$VIZ/sprites/v4/"

rm -rf "$TMP"
echo
echo "Fonts (sample):"; ls "$VIZ/fonts" | head
echo "Sprites:"; ls -la "$VIZ/sprites/v4"
echo "Done. Restart: python scripts/maplibre.py --host 127.0.0.1 --port 2600 --no-open-browser"
