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

# Slurm copies this script to a spool path, so $0 is NOT the repo.
# SLURM_SUBMIT_DIR is the directory where ./submit.sh was run.
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  ROOT="$SLURM_SUBMIT_DIR"
else
  ROOT="$(cd "$(dirname "$0")" && pwd)"
fi
cd "$ROOT"

export OLLAMA_MODELS=/scratch/users/$USER/ollama_models
export PATH=$HOME/ollama/bin:$HOME/apps/ollama/bin:$PATH
export OLLAMA_LOAD_TIMEOUT=30m

mkdir -p "$OLLAMA_MODELS"
mkdir -p logs

if [[ ! -f "$ROOT/.venv/bin/activate" ]]; then
  echo "ERROR: missing venv at $ROOT/.venv (cwd=$(pwd))"
  exit 1
fi
source "$ROOT/.venv/bin/activate"

pkill ollama 2>/dev/null || true
sleep 2

ollama serve &
trap 'pkill ollama 2>/dev/null || true' EXIT

for i in $(seq 1 60); do
  if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "Ollama did not become ready in time"
  exit 1
fi

ollama pull "$MODEL"

python run.py infer --env alan --split "$SPLIT" --model "$MODEL" --resume
python run.py eval --split "$SPLIT" --model "$MODEL" --no-execution

echo "Done: model=$MODEL split=$SPLIT"
