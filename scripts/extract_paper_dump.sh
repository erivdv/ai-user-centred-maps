#!/bin/bash
# Extract the multi-volume OverpassNL paper dump.
# Produces: $EXTRACT_DIR/overpass-paper/db/...  (~381 GB)
#
# Needs 7z (p7zip) or unzip may NOT work for .z01 multi-volume — use 7z.
#
# Usage:
#   ./scripts/extract_paper_dump.sh
#   ARCHIVE_DIR=... EXTRACT_DIR=... ./scripts/extract_paper_dump.sh

set -euo pipefail

ARCHIVE_DIR="${ARCHIVE_DIR:-/scratch/users/$USER/overpass/paper/downloads}"
EXTRACT_DIR="${EXTRACT_DIR:-/scratch/users/$USER/overpass/paper}"
ZIP="$ARCHIVE_DIR/overpass_clone_db.zip"

if [[ ! -f "$ZIP" ]]; then
  echo "ERROR: missing $ZIP — run ./scripts/download_paper_dump.sh first"
  exit 1
fi

for i in 01 02 03 04 05 06 07 08 09; do
  part="$ARCHIVE_DIR/overpass_clone_db.z$i"
  if [[ ! -f "$part" ]]; then
    echo "ERROR: missing split part: $part"
    exit 1
  fi
done

if command -v 7z >/dev/null 2>&1; then
  SEVEN=7z
elif command -v 7za >/dev/null 2>&1; then
  SEVEN=7za
else
  echo "ERROR: 7z not found. On ALAN try: module load ... or install p7zip."
  echo "  Example: conda install -c conda-forge p7zip"
  exit 1
fi

mkdir -p "$EXTRACT_DIR"
TMP_EXTRACT="$EXTRACT_DIR/_extract_tmp"
mkdir -p "$TMP_EXTRACT"

echo "Extracting with $SEVEN"
echo "From: $ZIP"
echo "To:   $TMP_EXTRACT"
echo "Needs ~381 GB free; can take hours..."

# Extract into temp, then normalize to overpass-paper/db
"$SEVEN" x "$ZIP" "-o$TMP_EXTRACT" -y

DB=""
for cand in \
  "$TMP_EXTRACT/overpass_clone_db/db" \
  "$TMP_EXTRACT/db" \
  "$TMP_EXTRACT/evaluation/overpass_clone_db/db"
do
  if [[ -d "$cand" ]]; then
    DB="$cand"
    break
  fi
done

if [[ -z "$DB" ]]; then
  echo "ERROR: db/ not found after extract. Top of $TMP_EXTRACT:"
  ls -la "$TMP_EXTRACT" | head
  exit 1
fi

TARGET_ROOT="$EXTRACT_DIR/overpass-paper"
TARGET_DB="$TARGET_ROOT/db"
mkdir -p "$TARGET_ROOT"
if [[ -e "$TARGET_DB" ]]; then
  echo "WARN: $TARGET_DB already exists — leaving it. Remove it first to replace."
else
  mv "$DB" "$TARGET_DB"
fi

# Cleanup extract leftovers if empty-ish
rm -rf "$TMP_EXTRACT" 2>/dev/null || true

chmod +x "$TARGET_DB"/osm3s_v0.7.57_areas "$TARGET_DB"/osm3s_v0.7.57_osm_base 2>/dev/null || true

echo "DB ready at: $TARGET_DB"
ls "$TARGET_DB" | head
echo
echo "export OVERPASS_PAPER_DB=$TARGET_ROOT"
echo "Optional: rm -rf $ARCHIVE_DIR  # frees ~306 GB"
echo "Next: cd overpass/paper && docker compose up -d --build"
