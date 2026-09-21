#!/bin/bash
# Submit ONE ALAN CPU job: EX/EXSOFT for a single model (paper Overpass).
#
# Usage:
#   export OVERPASS_INTERPRETER_URL=http://<host>:12345/api/interpreter
#   ./submit_eval_ex.sh llama3.2:3b
#   ./submit_eval_ex.sh qwen2.5-coder:14b dev nothink
#   ./submit_eval_ex.sh qwen3:1.7b dev think
#
# Optional env:
#   EVAL_PARTITION   default: batch
#   EVAL_MEM         default: 8G
#   EVAL_TIME        default: 12:00:00
#   EVAL_CPUS        default: 2

set -euo pipefail

MODEL=${1:?Usage: ./submit_eval_ex.sh <model> [split] [think|nothink]}
SPLIT=${2:-dev}
THINK_MODE=${3:-nothink}

case "$SPLIT" in
  think|nothink)
    echo "ERROR: second arg is the dataset split (dev|test), not think mode."
    echo "Usage: ./submit_eval_ex.sh <model> [dev|test] [think|nothink]"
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

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
mkdir -p logs
chmod +x eval_ex.sh 2>/dev/null || true

SAFE=$(echo "$MODEL" | sed 's/[:\/.]/_/g')
OUT="results/raw/${SAFE}_${SPLIT}.jsonl"
if [[ "$THINK_MODE" == "think" ]]; then
  OUT="results/raw/${SAFE}_${SPLIT}_think.jsonl"
fi
if [[ ! -f "$OUT" ]]; then
  echo "ERROR: missing inference file: $OUT"
  exit 1
fi
N=$(wc -l < "$OUT" | tr -d ' ')
if [[ "$N" -lt 1000 ]]; then
  echo "WARN: $OUT has only $N lines (expected 1000). Submitting anyway."
fi

PARTITION="${EVAL_PARTITION:-batch}"
MEM="${EVAL_MEM:-8G}"
TIME="${EVAL_TIME:-12:00:00}"
CPUS="${EVAL_CPUS:-2}"

JOB_NAME="overpass-ex-${MODEL//[:\/]/-}-${THINK_MODE}"
JOB_NAME="${JOB_NAME:0:64}"

EXPORT_LIST="ALL"
if [[ -n "${OVERPASS_INTERPRETER_URL:-}" ]]; then
  echo "Using OVERPASS_INTERPRETER_URL=$OVERPASS_INTERPRETER_URL"
fi

echo "Submitting EX: model=$MODEL split=$SPLIT think=$THINK_MODE partition=$PARTITION mem=$MEM time=$TIME"

sbatch \
  --partition="$PARTITION" \
  --cpus-per-task="$CPUS" \
  --mem="$MEM" \
  --time="$TIME" \
  --job-name="$JOB_NAME" \
  --output="logs/%x_%j.out" \
  --export="$EXPORT_LIST" \
  eval_ex.sh "$MODEL" "$SPLIT" "$THINK_MODE"
