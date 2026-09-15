#!/bin/bash
# Job script: run one model inference + Tier-A eval on ALAN.
# Prefer: ./submit.sh <model> [split]

#SBATCH --job-name=overpass-infer
#SBATCH --partition=1080ti
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

MODEL=${1:?Usage: sbatch infer.sh <model> [split]}
SPLIT=${2:-dev}

# Slurm copies this script to a spool path; use submit directory.
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  ROOT="$SLURM_SUBMIT_DIR"
else
  ROOT="$(cd "$(dirname "$0")" && pwd)"
fi
cd "$ROOT"

export OLLAMA_MODELS=/scratch/users/$USER/ollama_models
export PATH=$HOME/ollama/bin:$HOME/apps/ollama/bin:$PATH
export OLLAMA_LOAD_TIMEOUT=30m

# Unique port per job so two jobs on one node do not clash.
PORT=$((11434 + ${SLURM_JOB_ID:-$$} % 2000))
export OLLAMA_HOST="127.0.0.1:${PORT}"
# run.py reads settings.yaml; override via env for this process tree
export OVERPASS_OLLAMA_HOST="http://127.0.0.1:${PORT}"

mkdir -p "$OLLAMA_MODELS"
mkdir -p logs

if [[ ! -f "$ROOT/.venv/bin/activate" ]]; then
  echo "ERROR: missing venv at $ROOT/.venv (cwd=$(pwd))"
  exit 1
fi
source "$ROOT/.venv/bin/activate"

# Do NOT pkill all ollama — that kills other jobs' pulls/servers on this node.
cleanup() {
  if [[ -n "${OLLAMA_PID:-}" ]]; then
    kill "$OLLAMA_PID" 2>/dev/null || true
    wait "$OLLAMA_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "Starting ollama on $OLLAMA_HOST (job=${SLURM_JOB_ID:-local} model=$MODEL)"
ollama serve &
OLLAMA_PID=$!

for i in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:${PORT}/api/tags" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
if ! curl -sf "http://127.0.0.1:${PORT}/api/tags" >/dev/null 2>&1; then
  echo "Ollama did not become ready in time on port $PORT"
  exit 1
fi

ollama pull "$MODEL"

# Warm up: load model into VRAM before the timed infer loop (avoids first-call timeout).
echo "Warming up $MODEL ..."
curl -sf "http://127.0.0.1:${PORT}/api/chat" \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false,\"options\":{\"num_predict\":8}}" \
  -o /tmp/ollama-warmup-${SLURM_JOB_ID:-local}.json \
  --max-time 1800 \
  || echo "WARN: warmup failed (continuing)"

python run.py infer --env alan --split "$SPLIT" --model "$MODEL" --resume --host "http://127.0.0.1:${PORT}"
python run.py eval --split "$SPLIT" --model "$MODEL" --no-execution

echo "Done: model=$MODEL split=$SPLIT"
