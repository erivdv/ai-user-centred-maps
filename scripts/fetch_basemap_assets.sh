#!/usr/bin/env bash
# One-time download of OpenFreeMap Liberty fonts + sprites for fully local MapLibre.
# Runtime serves them from viz/fonts and viz/sprites (no remote CDN).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VIZ="$ROOT/viz"
TMP="${TMPDIR:-/tmp}/ofm-assets-$$"
mkdir -p "$VIZ/fonts" "$VIZ/sprites" "$TMP"
cd "$TMP"

echo "Downloading OpenFreeMap fonts (ofm.tar.gz)…"
curl -fL --retry 3 -o ofm-fonts.tar.gz https://assets.openfreemap.com/fonts/ofm.tar.gz
echo "Downloading OpenFreeMap sprites (ofm_f384.tar.gz)…"
curl -fL --retry 3 -o ofm-sprites.tar.gz https://assets.openfreemap.com/sprites/ofm_f384.tar.gz

echo "Extracting fonts → viz/fonts/"
tar -xzf ofm-fonts.tar.gz -C "$VIZ/fonts"
# tarball may contain a top-level folder; flatten if needed
if [[ ! -d "$VIZ/fonts/Noto Sans Regular" ]] && [[ -d "$VIZ/fonts/ofm" ]]; then
  shopt -s dotglob nullglob
  mv "$VIZ/fonts/ofm"/* "$VIZ/fonts/" 2>/dev/null || true
  rmdir "$VIZ/fonts/ofm" 2>/dev/null || true
fi

echo "Extracting sprites → viz/sprites/ofm_f384/"
mkdir -p "$VIZ/sprites/ofm_f384"
tar -xzf ofm-sprites.tar.gz -C "$VIZ/sprites/ofm_f384"
if [[ ! -f "$VIZ/sprites/ofm_f384/ofm.json" ]]; then
  # nested ofm_f384/ inside archive
  if [[ -f "$VIZ/sprites/ofm_f384/ofm_f384/ofm.json" ]]; then
    mv "$VIZ/sprites/ofm_f384/ofm_f384"/* "$VIZ/sprites/ofm_f384/"
    rmdir "$VIZ/sprites/ofm_f384/ofm_f384"
  elif [[ -f "$VIZ/sprites/ofm_f384/ofm/ofm.json" ]]; then
    mv "$VIZ/sprites/ofm_f384/ofm"/* "$VIZ/sprites/ofm_f384/"
    rmdir "$VIZ/sprites/ofm_f384/ofm"
  fi
fi

# Liberty style (glyphs/sprite rewritten to this origin at runtime in index.html)
echo "Fetching Liberty style → viz/styles/offline.json"
curl -fsSL https://tiles.openfreemap.org/styles/liberty -o "$VIZ/styles/offline.json"
python3 - <<PY
import json
from pathlib import Path
p = Path(r"$VIZ/styles/offline.json")
s = json.loads(p.read_text())
s["sources"]["openmaptiles"] = {
    "type": "vector",
    "url": "pmtiles:///tiles/planet.pmtiles",
}
s["sources"].pop("ne2_shaded", None)
s["layers"] = [L for L in s["layers"] if L.get("source") != "ne2_shaded"]
s["glyphs"] = "/fonts/{fontstack}/{range}.pbf"
s["sprite"] = "/sprites/ofm_f384/ofm"
p.write_text(json.dumps(s, indent=2) + "\n")
print("style layers:", len(s["layers"]))
PY

rm -rf "$TMP"
echo
echo "Fonts dirs (sample):"
ls "$VIZ/fonts" | head
echo "Sprites:"
ls -la "$VIZ/sprites/ofm_f384"
echo "Done. Restart: python scripts/maplibre.py --host 127.0.0.1 --port 8765 --no-open-browser"
