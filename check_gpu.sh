#!/bin/bash
# Interactive GPU/Ollama sanity check on an ALAN allocate (run inside srun/sbatch).
# Usage:
#   srun --partition=1080ti --gres=gpu:1 --mem=16G --time=00:20:00 --pty bash
#   ./check_gpu.sh qwen2.5-coder:1.5b

set -euo pipefail
MODEL=${1:-qwen2.5-coder:1.5b}

export OLLAMA_MODELS=/scratch/users/$USER/ollama_models
export PATH=$HOME/ollama/bin:$HOME/apps/ollama/bin:$PATH
export OLLAMA_DEBUG=1
export OLLAMA_FLASH_ATTENTION=0
PORT=$((19000 + RANDOM % 1000))
export OLLAMA_HOST="127.0.0.1:${PORT}"
LOG=/tmp/ollama-check-$$.log

cleanup() { kill "$PID" 2>/dev/null || true; }
trap cleanup EXIT

echo "=== nvidia-smi ==="
nvidia-smi
echo "ollama: $(command -v ollama) $(ollama --version)"

ollama serve >"$LOG" 2>&1 &
PID=$!
for i in $(seq 1 60); do
  curl -sf "http://127.0.0.1:${PORT}/api/tags" >/dev/null 2>&1 && break
  sleep 1
done

echo "=== device discovery ==="
grep -iE 'inference compute|library=CUDA|cpu|CUDA' "$LOG" | head -n 30 || true

ollama pull "$MODEL"
BEFORE=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')
START=$(date +%s)
curl -sf "http://127.0.0.1:${PORT}/api/chat" \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false,\"options\":{\"num_predict\":8}}" \
  --max-time 120 | head -c 400
echo
END=$(date +%s)
AFTER=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')

echo "warmup_seconds=$((END-START)) vram_before=${BEFORE}MiB vram_after=${AFTER}MiB delta=$((AFTER-BEFORE))MiB"
echo "=== offload lines ==="
grep -E 'offloaded|device=CPU|device=CUDA|tokens per second|prompt processing' "$LOG" | tail -n 30 || true
nvidia-smi
