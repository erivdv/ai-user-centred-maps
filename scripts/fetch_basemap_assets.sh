#!/usr/bin/env bash
# One-time download of Protomaps style + fonts + sprites for fully local MapLibre.
# Your planet.pmtiles is Protomaps schema (roads/places/…), NOT OpenMapTiles.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VIZ="$ROOT/viz"
TMP="${TMPDIR:-/tmp}/pm-assets-$$"
mkdir -p "$VIZ/fonts" "$VIZ/sprites/v4" "$VIZ/styles" "$TMP"
cd "$TMP"

echo "Cloning protomaps/basemaps-assets (fonts + sprites)…"
if [[ ! -d basemaps-assets/.git ]]; then
  git clone --depth 1 https://github.com/protomaps/basemaps-assets.git
fi
rm -rf "$VIZ/fonts"
mkdir -p "$VIZ/fonts"
cp -a basemaps-assets/fonts/. "$VIZ/fonts/"
# light flavor sprites → viz/sprites/v4/light.{json,png,@2x…}
mkdir -p "$VIZ/sprites/v4"
cp -f basemaps-assets/sprites/v4/light.json \
      basemaps-assets/sprites/v4/light.png \
      basemaps-assets/sprites/v4/light@2x.json \
      basemaps-assets/sprites/v4/light@2x.png \
      "$VIZ/sprites/v4/"

echo "Generating Protomaps light style JSON via @protomaps/basemaps…"
mkdir -p gen && cd gen
if [[ ! -d node_modules/@protomaps/basemaps ]]; then
  npm init -y >/dev/null
  npm install --silent @protomaps/basemaps@5
fi
node <<'NODE'
const fs = require("fs");
const { layers, namedFlavor } = require("@protomaps/basemaps");
const style = {
  version: 8,
  name: "protomaps-light-local",
  glyphs: "/fonts/{fontstack}/{range}.pbf",
  sprite: "/sprites/v4/light",
  sources: {
    protomaps: {
      type: "vector",
      url: "pmtiles:///tiles/planet.pmtiles",
      attribution:
        '<a href="https://protomaps.com">Protomaps</a> © <a href="https://openstreetmap.org">OpenStreetMap</a>',
    },
  },
  layers: layers("protomaps", namedFlavor("light"), { lang: "en" }),
};
fs.writeFileSync("offline.json", JSON.stringify(style, null, 2) + "\n");
console.log("layers", style.layers.length);
NODE
cp -f offline.json "$VIZ/styles/offline.json"

rm -rf "$TMP"
echo
echo "Fonts (sample):"; ls "$VIZ/fonts" | head
echo "Sprites:"; ls -la "$VIZ/sprites/v4"
echo "Style layers:"; python3 -c "import json;print(len(json.load(open('$VIZ/styles/offline.json'))['layers']))"
echo "Done. Restart: python scripts/maplibre.py --host 127.0.0.1 --port 8765 --no-open-browser"
