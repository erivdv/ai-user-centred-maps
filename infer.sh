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
export OLLAMA_KEEP_ALIVE=30m
export OLLAMA_MAX_LOADED_MODELS=1
# Verbose runner logs → detect CPU fallback ("offloaded 0/N layers")
export OLLAMA_DEBUG=1
# Gemma3 SWA + flash-attn path is pathological on some builds; safer default.
export OLLAMA_FLASH_ATTENTION=0

# Unique port per job so two jobs on one node do not clash.
PORT=$((11434 + ${SLURM_JOB_ID:-$$} % 2000))
export OLLAMA_HOST="127.0.0.1:${PORT}"
export OVERPASS_OLLAMA_HOST="http://127.0.0.1:${PORT}"

mkdir -p "$OLLAMA_MODELS"
mkdir -p logs

if [[ ! -f "$ROOT/.venv/bin/activate" ]]; then
  echo "ERROR: missing venv at $ROOT/.venv (cwd=$(pwd))"
  exit 1
fi
source "$ROOT/.venv/bin/activate"

OLLAMA_LOG="logs/ollama_${SLURM_JOB_ID:-local}_${MODEL//[:\/]/_}.log"

cleanup() {
  if [[ -n "${OLLAMA_PID:-}" ]]; then
    kill "$OLLAMA_PID" 2>/dev/null || true
    wait "$OLLAMA_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "=== GPU / Ollama preflight ==="
echo "date=$(date -Is) host=$(hostname) job=${SLURM_JOB_ID:-local}"
echo "ollama=$(command -v ollama) version=$(ollama --version 2>/dev/null || echo '?')"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi || { echo "ERROR: nvidia-smi failed — no GPU visible to this job"; exit 1; }

MEM_BEFORE=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')
echo "GPU memory used before ollama: ${MEM_BEFORE} MiB"

echo "Starting ollama on $OLLAMA_HOST (model=$MODEL) log=$OLLAMA_LOG"
ollama serve >"$OLLAMA_LOG" 2>&1 &
OLLAMA_PID=$!

for i in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:${PORT}/api/tags" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
if ! curl -sf "http://127.0.0.1:${PORT}/api/tags" >/dev/null 2>&1; then
  echo "ERROR: Ollama did not become ready on port $PORT"
  tail -n 80 "$OLLAMA_LOG" || true
  exit 1
fi

# Confirm Ollama saw a CUDA device (not only CPU).
if grep -qiE 'inference compute|CUDA|nvidia' "$OLLAMA_LOG"; then
  echo "Ollama device discovery (from log):"
  grep -iE 'inference compute|library=CUDA|name=CUDA|cpu' "$OLLAMA_LOG" | head -n 20 || true
else
  echo "WARN: no CUDA discovery lines yet in $OLLAMA_LOG (will re-check after load)"
fi

ollama pull "$MODEL"

echo "Warming up $MODEL (timed) ..."
WARM_START=$(date +%s)
set +e
curl -sf "http://127.0.0.1:${PORT}/api/chat" \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi in 3 words\"}],\"stream\":false,\"options\":{\"num_predict\":16}}" \
  -o "/tmp/ollama-warmup-${SLURM_JOB_ID:-local}.json" \
  --max-time 180
WARM_RC=$?
set -e
WARM_END=$(date +%s)
WARM_SECS=$((WARM_END - WARM_START))
echo "Warmup exit=$WARM_RC wall=${WARM_SECS}s"
if [[ "$WARM_RC" -ne 0 ]]; then
  echo "ERROR: warmup failed — see $OLLAMA_LOG"
  tail -n 100 "$OLLAMA_LOG" || true
  exit 1
fi

MEM_AFTER=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')
MEM_DELTA=$((MEM_AFTER - MEM_BEFORE))
echo "GPU memory used after warmup: ${MEM_AFTER} MiB (delta=${MEM_DELTA} MiB)"
nvidia-smi

# Layers offloaded: must not be 0/N
if grep -E 'offloaded 0/[1-9][0-9]* layers' "$OLLAMA_LOG" >/dev/null 2>&1; then
  echo "ERROR: Ollama offloaded 0 layers to GPU (CPU fallback)."
  echo "Prompt speed will be ~1 tok/s and the job will take many hours."
  echo "Fix: use an Ollama build with CUDA 12 libs for Pascal (1080ti), or run on tesla/V100."
  grep -E 'offloaded|device=CPU|library=CUDA|ggml_cuda' "$OLLAMA_LOG" | tail -n 40 || true
  exit 1
fi

if [[ "$MEM_DELTA" -lt 50 ]]; then
  echo "ERROR: GPU memory barely increased after load (delta=${MEM_DELTA} MiB)."
  echo "Model is almost certainly on CPU. Aborting."
  grep -E 'offloaded|device=CPU|device=CUDA|library=CUDA' "$OLLAMA_LOG" | tail -n 40 || true
  exit 1
fi

# Even on GPU, >120s warmup for a short reply means something is wrong.
if [[ "$WARM_SECS" -gt 120 ]]; then
  echo "ERROR: warmup took ${WARM_SECS}s (>120s). Refusing to burn the allocation."
  grep -E 'tokens per second|offloaded|prompt processing' "$OLLAMA_LOG" | tail -n 40 || true
  exit 1
fi

echo "GPU preflight OK (warmup ${WARM_SECS}s, VRAM +${MEM_DELTA} MiB). Starting infer."

python run.py infer --env alan --split "$SPLIT" --model "$MODEL" --resume --host "http://127.0.0.1:${PORT}"
python run.py eval --split "$SPLIT" --model "$MODEL" --no-execution

echo "Done: model=$MODEL split=$SPLIT"
