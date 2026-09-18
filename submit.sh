#!/bin/bash
# Submit an ALAN job with partition/memory matched to the model size.
#
# Usage:
#   ./submit.sh <model> [split] [think|nothink]
#   ./submit.sh llama3.2:3b
#   ./submit.sh qwen3.5:9b dev think
#   ./submit.sh qwen3.5:9b dev nothink

set -euo pipefail

MODEL=${1:?Usage: ./submit.sh <model> [split] [think|nothink]}
SPLIT=${2:-dev}
THINK_MODE=${3:-nothink}

case "$SPLIT" in
  think|nothink)
    echo "ERROR: second arg is the dataset split (dev|test), not think mode."
    echo "Usage: ./submit.sh <model> [dev|test] [think|nothink]"
    echo "Example: ./submit.sh $MODEL dev nothink"
    exit 1
    ;;
  dev|test) ;;
  *)
    echo "ERROR: split must be 'dev' or 'test' (got: $SPLIT)"
    exit 1
    ;;
esac

case "$THINK_MODE" in
  think|nothink) ;;
  *)
    echo "ERROR: think mode must be 'think' or 'nothink' (got: $THINK_MODE)"
    exit 1
    ;;
esac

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
    TIME=24:00:00
    ;;
  *9b*)
    PARTITION=2080ti
    MEM=24G
    if [[ "$THINK_MODE" == "think" ]]; then
      TIME=24:00:00
    else
      TIME=16:00:00
    fi
    ;;
  *7b*|*8b*)
    PARTITION=2080ti
    MEM=24G
    if [[ "$THINK_MODE" == "think" ]]; then
      TIME=24:00:00
    else
      TIME=20:00:00
    fi
    ;;
  *3.8b*|*3b*|*1.7b*|*1.5b*|*1b*)
    PARTITION=2080ti
    MEM=16G
    if [[ "$THINK_MODE" == "think" ]]; then
      TIME=24:00:00
    else
      TIME=12:00:00
    fi
    ;;
  *)
    PARTITION=2080ti
    MEM=24G
    TIME=20:00:00
    ;;
esac

JOB_NAME="overpass-${MODEL//[:\/]/-}-${THINK_MODE}"
JOB_NAME="${JOB_NAME:0:64}"

echo "Submitting: model=$MODEL split=$SPLIT think=$THINK_MODE partition=$PARTITION mem=$MEM time=$TIME"

sbatch \
  --partition="$PARTITION" \
  --gres=gpu:1 \
  --mem="$MEM" \
  --time="$TIME" \
  --job-name="$JOB_NAME" \
  --output="logs/%x_%j.out" \
  infer.sh "$MODEL" "$SPLIT" "$THINK_MODE"
