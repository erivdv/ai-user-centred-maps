#!/bin/bash
# Submit an ALAN job with partition/memory matched to the model size.
#
# Usage:
#   ./submit.sh llama3.2:3b
#   ./submit.sh qwen2.5-coder:14b test

set -euo pipefail

MODEL=${1:?Usage: ./submit.sh <model> [split]}
SPLIT=${2:-dev}

mkdir -p logs

M=$(echo "$MODEL" | tr '[:upper:]' '[:lower:]')
case "$M" in
  *70b*|*120b*|*480b*)
    echo "ERROR: model '$MODEL' is too large for a single ALAN GPU job in this script."
    echo "Use a multi-GPU setup or skip it."
    exit 1
    ;;
  *32b*|*30b*|*20b*|*16b*|*15b*|*14b*)
    PARTITION=tesla
    MEM=32G
    TIME=14:00:00
    ;;
  *9b*)
    PARTITION=2080ti
    MEM=24G
    TIME=12:00:00
    ;;
  *7b*|*8b*)
    PARTITION=2080ti
    MEM=24G
    TIME=12:00:00
    ;;
  *3.8b*|*3b*|*1.7b*|*1.5b*|*1b*)
    PARTITION=2080ti
    MEM=16G
    TIME=06:00:00
    ;;
  *)
    PARTITION=2080ti
    MEM=24G
    TIME=12:00:00
    ;;
esac

JOB_NAME="overpass-${MODEL//[:\/]/-}"
JOB_NAME="${JOB_NAME:0:64}"

echo "Submitting: model=$MODEL split=$SPLIT partition=$PARTITION mem=$MEM time=$TIME"

sbatch \
  --partition="$PARTITION" \
  --gres=gpu:1 \
  --mem="$MEM" \
  --time="$TIME" \
  --job-name="$JOB_NAME" \
  --output="logs/%x_%j.out" \
  infer.sh "$MODEL" "$SPLIT"
