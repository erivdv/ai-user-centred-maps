#!/bin/bash
# Download / resume the OverpassNL paper OSM dump (multi-volume zip).
# Parts: overpass_clone_db.zip + .z01 .. .z09  (~306 GB total)
#
# Safe to re-run; curl -C - resumes partial files.
#
# Usage:
#   ./scripts/download_paper_dump.sh
#   OUT_DIR=/scratch/users/$USER/overpass/paper/downloads ./scripts/download_paper_dump.sh

set -euo pipefail

OUT_DIR="${OUT_DIR:-/scratch/users/$USER/overpass/paper/downloads}"
BASE_URL="${BASE_URL:-https://www.cl.uni-heidelberg.de/~rschuman/files/overpassnl/db_dump}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-40}"

# name expected_bytes
PARTS=(
  "overpass_clone_db.zip:610566511"
  "overpass_clone_db.z01:33285996544"
  "overpass_clone_db.z02:33285996544"
  "overpass_clone_db.z03:33285996544"
  "overpass_clone_db.z04:33285996544"
  "overpass_clone_db.z05:33285996544"
  "overpass_clone_db.z06:33285996544"
  "overpass_clone_db.z07:33285996544"
  "overpass_clone_db.z08:33285996544"
  "overpass_clone_db.z09:33285996544"
)

mkdir -p "$OUT_DIR"
echo "Download dir: $OUT_DIR"
echo "Need ~306 GB free on that filesystem."
echo "Source: $BASE_URL"
echo

have_bytes() {
  local f="$1"
  if [[ -f "$f" ]]; then
    # portable size
    stat -c%s "$f" 2>/dev/null || stat -f%z "$f"
  else
    echo 0
  fi
}

for spec in "${PARTS[@]}"; do
  name="${spec%%:*}"
  expected="${spec##*:}"
  dest="$OUT_DIR/$name"
  url="$BASE_URL/$name"
  attempt=0

  while true; do
    have=$(have_bytes "$dest")
    if [[ "$have" -eq "$expected" ]]; then
      echo "[OK] $name ($(awk -v b="$have" 'BEGIN{printf "%.2f", b/1024/1024/1024}') GB)"
      break
    fi
    if [[ "$have" -gt "$expected" ]]; then
      echo "[WARN] $name larger than expected; deleting"
      rm -f "$dest"
      have=0
    fi

    attempt=$((attempt + 1))
    if [[ "$attempt" -gt "$MAX_ATTEMPTS" ]]; then
      echo "ERROR: gave up on $name after $MAX_ATTEMPTS attempts"
      exit 1
    fi

    echo "[GET] $name attempt $attempt/$MAX_ATTEMPTS  have=$(awk -v b="$have" 'BEGIN{printf "%.2f", b/1024/1024/1024}') GB"

    set +e
    curl -L --retry 25 --retry-delay 10 --retry-all-errors \
      -C - -o "$dest" "$url"
    code=$?
    set -e

    have=$(have_bytes "$dest")
    if [[ "$have" -eq "$expected" ]]; then
      echo "[OK] $name complete"
      break
    fi

    # Transient: 56 recv reset, 18 partial, 28 timeout, 35 SSL, 52 empty, 7 failed connect
    wait=$((30 + 15 * attempt))
    if [[ "$wait" -gt 180 ]]; then wait=180; fi
    echo "[WARN] curl exit $code size=$have/$expected — wait ${wait}s then resume"
    sleep "$wait"
  done
done

echo
echo "All parts downloaded."
echo "Next: ./scripts/extract_paper_dump.sh"
