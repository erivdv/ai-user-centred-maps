#!/bin/bash
# Job script: run one model inference + Tier-A eval on ALAN.
# Prefer: ./submit.sh <model> [split]
# Or override resources: sbatch --partition=tesla --mem=32G infer.sh qwen2.5-coder:14b

#SBATCH --job-name=overpass-infer
#SBATCH --partition=1080ti
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

MODEL=${1:?Usage: sbatch infer.sh <model> [split]}
SPLIT=${2:-dev}

export OLLAMA_MODELS=/scratch/users/$USER/ollama_models
export PATH=$HOME/apps/ollama/bin:$PATH
export OLLAMA_LOAD_TIMEOUT=30m

mkdir -p "$OLLAMA_MODELS"
mkdir -p logs

cd /scratch/users/$USER/ai-user-centred-maps
source .venv/bin/activate

# Stop any leftover server from a previous failed job on this node
pkill ollama 2>/dev/null || true
sleep 2

ollama serve &
OLLAMA_PID=$!
trap 'pkill ollama 2>/dev/null || true' EXIT

# Wait until the API is up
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

# Ensure the model is available (no-op if already downloaded)
ollama pull "$MODEL"

python run.py infer --env alan --split "$SPLIT" --model "$MODEL" --resume
python run.py eval --split "$SPLIT" --model "$MODEL" --no-execution

echo "Done: model=$MODEL split=$SPLIT"
