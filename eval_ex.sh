#!/bin/bash
# ALAN job: EX/EXSOFT eval for ONE model against frozen paper Overpass.
# Prefer: ./submit_eval_ex.sh <model> [split] [think|nothink]
#
# Requires paper Overpass reachable via OVERPASS_INTERPRETER_URL (or localhost:12345).

#SBATCH --job-name=overpass-ex
#SBATCH --partition=batch
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

MODEL=${1:?Usage: sbatch eval_ex.sh <model> [split] [think|nothink]}
SPLIT=${2:-dev}
THINK_MODE=${3:-nothink}

case "$THINK_MODE" in
  think) THINK_FLAG=--think ;;
  nothink) THINK_FLAG=--no-think ;;
  *)
    echo "ERROR: think mode must be 'think' or 'nothink' (got: $THINK_MODE)"
    exit 1
    ;;
esac

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  ROOT="$SLURM_SUBMIT_DIR"
else
  ROOT="$(cd "$(dirname "$0")" && pwd)"
fi
cd "$ROOT"

if [[ ! -f "$ROOT/.venv/bin/activate" ]]; then
  echo "ERROR: missing venv at $ROOT/.venv"
  exit 1
fi
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"

mkdir -p logs cache

export OVERPASS_BACKEND="${OVERPASS_BACKEND:-paper}"
# Default: paper dump on same machine. Override when Overpass runs elsewhere.
export OVERPASS_INTERPRETER_URL="${OVERPASS_INTERPRETER_URL:-http://127.0.0.1:12345/api/interpreter}"

echo "EX eval model=$MODEL split=$SPLIT think=$THINK_MODE"
echo "Overpass: backend=$OVERPASS_BACKEND url=$OVERPASS_INTERPRETER_URL"
echo "Host=$(hostname) job=${SLURM_JOB_ID:-local}"

# Fail fast if API is down
curl -sf --max-time 30 \
  "${OVERPASS_INTERPRETER_URL}?data=[out:json];node(1);out;" \
  >/dev/null || {
  echo "ERROR: paper Overpass not reachable at $OVERPASS_INTERPRETER_URL"
  echo "Start it first (see docs/ALAN_EX_EVAL.md), then resubmit."
  exit 1
}

python run.py check-cache --repair

python run.py eval \
  --split "$SPLIT" \
  --model "$MODEL" \
  --backend paper \
  --execution-only \
  $THINK_FLAG

python run.py check-cache --repair

echo "Done EX: model=$MODEL split=$SPLIT think=$THINK_MODE"
