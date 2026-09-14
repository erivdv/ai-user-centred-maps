#!/bin/bash
# Submit an ALAN job with partition/memory matched to the model size.
#
# Usage:
#   ./submit.sh llama3.2:3b
#   ./submit.sh qwen2.5-coder:14b test
#   ./submit.sh llama3.1:8b dev

set -euo pipefail

MODEL=${1:?Usage: ./submit.sh <model> [split]}
SPLIT=${2:-dev}

# Slurm opens the log file at submit time â€” create the folder first
mkdir -p logs

case "$MODEL" in
  *14b*|*32b*)
    PARTITION=tesla
    MEM=32G
    TIME=08:00:00
    ;;
  *7b*|*8b*)
    PARTITION=1080ti
    MEM=24G
    TIME=06:00:00
    ;;
  *)
    # 3B and other small models
    PARTITION=1080ti
    MEM=16G
    TIME=06:00:00
    ;;
esac

echo "Submitting: model=$MODEL split=$SPLIT partition=$PARTITION mem=$MEM time=$TIME"

sbatch \
  --partition="$PARTITION" \
  --gres=gpu:1 \
  --mem="$MEM" \
  --time="$TIME" \
  --job-name="overpass-${MODEL//[:\/]/-}" \
  --output="logs/%x_%j.out" \
  infer.sh "$MODEL" "$SPLIT"
