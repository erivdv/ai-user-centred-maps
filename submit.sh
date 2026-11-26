#!/bin/bash
# Submit ALAN inference jobs for models missing a complete generations file.
#
# Usage:
#   ./submit.sh                         # METHOD=zero_shot (default), split=dev
#   METHOD=few_shot ./submit.sh         # Staniek-style fixed ICL
#   METHOD=rag_few_shot ./submit.sh     # retrieve train exemplars (k=5)
#   METHOD=rag_few_shot_k10 ./submit.sh # RAG k=10
#   METHOD=rag_few_shot_k15 ./submit.sh # RAG k=15
#   METHOD=rag_few_shot_k20 ./submit.sh # RAG k=20
#   METHOD=rag_few_shot_k25 ./submit.sh # RAG k=25 (thesis buffer)
#   METHOD=rag_few_shot_k30 ./submit.sh # RAG k=30
#   METHOD=rag_few_shot_k40 ./submit.sh # RAG k=40 …
#   METHOD=rag_few_shot_k200 ./submit.sh
#   OLLAMA_CONTEXT_LENGTH=16384 METHOD=rag_few_shot_k40 ./submit.sh
#   METHOD=mcp ./submit.sh              # zero-shot draft + MCP (no RAG)
#   METHOD=rag_mcp ./submit.sh          # RAG k=5 + MCP (needs MCP on node)
#   METHOD=rag_mcp_k10 ./submit.sh      # RAG k=10 + MCP
#   METHOD=rag_mcp_k20 ./submit.sh      # RAG k=20 + MCP
#   ./submit.sh test
#   ./submit.sh --run MODEL SPLIT       # job body (sbatch)
#
# Optional:
#   DRY_RUN=1 ./submit.sh
#   EXPECTED=1000 METHOD=few_shot ./submit.sh
#   TOP5=1 METHOD=rag_mcp ./submit.sh   # only settings.mcp.models (top EX)
#   MODELS='qwen3.8:27b,qwen2.5-coder:14b' METHOD=rag_few_shot_k10 ./submit.sh

set -euo pipefail

EXPECTED="${EXPECTED:-1000}"
METHOD="${METHOD:-zero_shot}"

case "$METHOD" in
  zero_shot|few_shot|rag_few_shot|rag_few_shot_k10|rag_few_shot_k15|rag_few_shot_k20|rag_few_shot_k25|rag_few_shot_k30|rag_few_shot_k40|rag_few_shot_k50|rag_few_shot_k100|rag_few_shot_k150|rag_few_shot_k200|mcp|rag_mcp|rag_mcp_k10|rag_mcp_k20|rag_mcp_k30|rag_mcp_k40|rag_mcp_k50) ;;
  *)
    echo "ERROR: METHOD must be zero_shot|few_shot|rag_few_shot|rag_few_shot_k{10,15,20,25,30,40,50,100,150,200}|mcp|rag_mcp|rag_mcp_k{10,20,30,40,50} (got: $METHOD)" >&2
    exit 1
    ;;
esac

# ── Job body (invoked via sbatch) — must run BEFORE any mkdir on $0's dir ──
# Slurm copies this script to a spool path; dirname "$0" is not writable there.
if [[ "${1:-}" == "--run" ]]; then
  MODEL=${2:?Usage: ./submit.sh --run <model> <split>}
  SPLIT=${3:-dev}

  if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    ROOT="$SLURM_SUBMIT_DIR"
  else
    ROOT="$(cd "$(dirname "$0")" && pwd)"
  fi
  cd "$ROOT"

  export OLLAMA_MODELS=/scratch/users/$USER/ollama_models
  export PATH=$HOME/ollama/bin:$HOME/apps/ollama/bin:$HOME/.local/bin:$PATH
  # Newer Ollama packages ship shared libs next to the binary
  for _ollama_lib in \
      "$HOME/apps/ollama/lib/ollama" \
      "$HOME/ollama/lib/ollama" \
      "$HOME/.local/lib/ollama"; do
    if [[ -d "$_ollama_lib" ]]; then
      export LD_LIBRARY_PATH="${_ollama_lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      break
    fi
  done
  unset _ollama_lib
  export OLLAMA_LOAD_TIMEOUT=30m
  export INFERENCE_GPU="${SLURM_JOB_PARTITION:-unknown}"
  if [[ -z "${OLLAMA_CONTEXT_LENGTH:-}" ]]; then
    case "$METHOD" in
      rag_few_shot_k200|rag_few_shot_k150) OLLAMA_CONTEXT_LENGTH=65536 ;;
      rag_few_shot_k100) OLLAMA_CONTEXT_LENGTH=32768 ;;
      rag_few_shot_k50|rag_few_shot_k40|rag_mcp_k50|rag_mcp_k40|rag_mcp_k30) OLLAMA_CONTEXT_LENGTH=16384 ;;
      *) OLLAMA_CONTEXT_LENGTH=8192 ;;
    esac
  fi
  export OLLAMA_CONTEXT_LENGTH
  echo "OLLAMA_CONTEXT_LENGTH=$OLLAMA_CONTEXT_LENGTH (method=$METHOD model=$MODEL)"

  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
  export NO_PROXY="127.0.0.1,localhost,::1"
  export no_proxy="$NO_PROXY"

  export HF_HOME=/scratch/users/$USER/hf
  export TRANSFORMERS_CACHE="$HF_HOME/transformers"
  export SENTENCE_TRANSFORMERS_HOME=/scratch/users/$USER/sentence-transformers
  export HF_HUB_DISABLE_TELEMETRY=1
  mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$SENTENCE_TRANSFORMERS_HOME"

  PORT=$((11434 + ${SLURM_JOB_ID:-$$} % 2000))
  export OLLAMA_HOST="127.0.0.1:${PORT}"

  if [[ ! -f "$ROOT/.venv/bin/activate" ]]; then
    echo "ERROR: missing venv at $ROOT/.venv"
    exit 1
  fi
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"

  mkdir -p "$OLLAMA_MODELS" logs

  cleanup() {
    if [[ -n "${OLLAMA_PID:-}" ]]; then
      kill "$OLLAMA_PID" 2>/dev/null || true
      wait "$OLLAMA_PID" 2>/dev/null || true
    fi
    case "$METHOD" in
      mcp|rag_mcp|rag_mcp_k10|rag_mcp_k20|rag_mcp_k30|rag_mcp_k40|rag_mcp_k50)
        bash "$ROOT/scripts/start_mcp_servers.sh" --stop >/dev/null 2>&1 || true
        ;;
    esac
  }
  trap cleanup EXIT

  echo "Starting ollama on $OLLAMA_HOST (job=${SLURM_JOB_ID:-local} model=$MODEL method=$METHOD)"
  command -v nvidia-smi >/dev/null && nvidia-smi -L || echo "WARN: nvidia-smi missing"
  ollama serve &
  OLLAMA_PID=$!

  for i in $(seq 1 90); do
    if curl -sf --noproxy '*' "http://127.0.0.1:${PORT}/api/tags" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  if ! curl -sf --noproxy '*' "http://127.0.0.1:${PORT}/api/tags" >/dev/null 2>&1; then
    echo "Ollama did not become ready on port $PORT"
    exit 1
  fi

  ollama pull "$MODEL"
  curl -sf --noproxy '*' "http://127.0.0.1:${PORT}/api/chat" \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false,\"options\":{\"num_predict\":8}}" \
    -o /tmp/ollama-warmup-${SLURM_JOB_ID:-local}.json \
    --max-time 300 \
    || echo "WARN: warmup failed (continuing)"

  # Preload MiniLM once so RAG* methods do not hit the Hub per item
  case "$METHOD" in
    rag_few_shot|rag_few_shot_k10|rag_few_shot_k15|rag_few_shot_k20|rag_few_shot_k25|rag_few_shot_k30|rag_few_shot_k40|rag_few_shot_k50|rag_few_shot_k100|rag_few_shot_k150|rag_few_shot_k200|rag_mcp|rag_mcp_k10|rag_mcp_k20|rag_mcp_k30|rag_mcp_k40|rag_mcp_k50)
      echo "Preloading sentence-transformers for $METHOD…"
      python - <<'PY' || { echo "ERROR: sBERT preload failed"; exit 1; }
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
m.encode(["warmup"], convert_to_numpy=True)
print("sBERT ready", flush=True)
PY
      export HF_HUB_OFFLINE=1
      export TRANSFORMERS_OFFLINE=1
      ;;
  esac

  # MCP sidecars (optional — if start fails, infer still runs as draft-only)
  case "$METHOD" in
    mcp|rag_mcp|rag_mcp_k10|rag_mcp_k20|rag_mcp_k30|rag_mcp_k40|rag_mcp_k50)
      echo "Starting MCP servers for $METHOD (optional)…"
      if bash "$ROOT/scripts/start_mcp_servers.sh"; then
        export MCP_TAGGING_URL="http://127.0.0.1:${MCP_TAGGING_PORT:-3000}"
        export MCP_OSM_URL="http://127.0.0.1:${MCP_OSM_PORT:-8888}"
      else
        echo "WARN: MCP start failed — continuing with draft only (no refine)." >&2
      fi
      ;;
  esac

  python -m src.infer --env alan --split "$SPLIT" --model "$MODEL" --method "$METHOD" --resume \
    --host "http://127.0.0.1:${PORT}"

  # Do NOT run score_oqs here: it is CPU-only and kept GPUs idle for hours after
  # generations were already complete (alan idle-GPU mail). Score later on Cyto/CPU:
  #   python scripts/score_oqs.py --source generations --method … --model …

  echo "Done: model=$MODEL split=$SPLIT method=$METHOD"
  exit 0
fi

# ── Submitter (login node only) ────────────────────────────────────────────
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
mkdir -p logs
chmod +x submit.sh 2>/dev/null || true

SPLIT=${1:-dev}
case "$SPLIT" in
  dev|test) ;;
  *)
    echo "Usage: METHOD=… ./submit.sh [dev|test]"
    exit 1
    ;;
esac

if [[ -n "${MODELS:-}" ]]; then
  # comma-separated override (optional spaces)
  mapfile -t MODELS < <(echo "$MODELS" | tr ',' '\n' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' | grep -v '^$')
elif [[ "${TOP5:-0}" == "1" ]]; then
  mapfile -t MODELS < <(python3 - <<'PY'
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path("settings.yaml").read_text(encoding="utf-8"))
for m in (cfg.get("mcp") or {}).get("models") or []:
    print(m)
PY
  )
else
  mapfile -t MODELS < <(python3 - <<'PY'
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path("settings.yaml").read_text(encoding="utf-8"))
for m in cfg["environments"]["alan"]["models"]:
    print(m)
PY
  )
fi

if [[ ${#MODELS[@]} -eq 0 ]]; then
  echo "No models in settings.yaml environments.alan.models"
  exit 1
fi

echo "Checking ${#MODELS[@]} models for missing $METHOD generations (split=$SPLIT, expected>=$EXPECTED)"
echo "----------------------------------------------"

for MODEL in "${MODELS[@]}"; do
  SAFE=$(echo "$MODEL" | sed 's/[:\/.]/_/g')
  OUT="queries/generations/${METHOD}/${SAFE}_${SPLIT}.json"
  JSONL="queries/generations/${METHOD}/${SAFE}_${SPLIT}.jsonl"

  N=0
  if [[ -f "$OUT" ]]; then
    N=$(python3 scripts/count_gen_rows.py "$OUT")
  elif [[ -f "$JSONL" ]]; then
    N=$(python3 scripts/count_gen_rows.py "$JSONL")
  fi

  if [[ "$N" -ge "$EXPECTED" ]]; then
    echo "SKIP (complete $N): $MODEL"
    continue
  fi

  M=$(echo "$MODEL" | tr '[:upper:]' '[:lower:]')
  # FORCE_CONSTRAINT=a5000 overrides the default feature list for this submit.
  case "$M" in
    *70b*|*120b*|*480b*)
      echo "SKIP (too large): $MODEL"
      continue
      ;;
    *32b*|*30b*|*27b*|*25b*|*24b*|*20b*|*16b*|*15b*|*14b*)
      CONSTRAINT="v100|quadrortx6000|a5000"; MEM=32G; TIME=48:00:00
      ;;
    *9b*)
      CONSTRAINT="rtx2080ti|quadrortx6000|a5000"; MEM=24G; TIME=24:00:00
      ;;
    *7b*|*8b*)
      CONSTRAINT="rtx2080ti|quadrortx6000|a5000"; MEM=24G; TIME=24:00:00
      ;;
    *3.8b*|*3b*|*1.7b*|*1.5b*|*1b*)
      CONSTRAINT="rtx2080ti|a5000"; MEM=16G; TIME=16:00:00
      ;;
    *)
      CONSTRAINT="rtx2080ti|a5000"; MEM=24G; TIME=24:00:00
      ;;
  esac
  if [[ -n "${FORCE_CONSTRAINT:-}" ]]; then
    CONSTRAINT="$FORCE_CONSTRAINT"
  fi

  # RAG / MCP: sBERT + longer prompts (+ MCP refine ≈ 2× LLM calls).
  case "$METHOD" in
    rag_few_shot|rag_few_shot_k10|rag_few_shot_k15|rag_few_shot_k20|rag_few_shot_k25|rag_few_shot_k30|rag_few_shot_k40|rag_few_shot_k50|rag_few_shot_k100|rag_few_shot_k150|rag_few_shot_k200|rag_mcp|rag_mcp_k10|rag_mcp_k20|rag_mcp_k30|rag_mcp_k40|rag_mcp_k50)
      case "$TIME" in
        16:00:00) TIME=48:00:00; MEM=24G ;;
        24:00:00) TIME=48:00:00 ;;
      esac
      ;;
  esac
  case "$METHOD" in
    mcp|rag_mcp|rag_mcp_k10|rag_mcp_k20|rag_mcp_k30|rag_mcp_k40|rag_mcp_k50|rag_few_shot_k100|rag_few_shot_k150|rag_few_shot_k200)
      TIME=72:00:00
      ;;
    esac
  case "$METHOD" in
    rag_few_shot_k40|rag_few_shot_k50)
      TIME=72:00:00
      ;;
  esac

  JOB_NAME="overpass-${METHOD}-${MODEL//[:\/]/-}"
  JOB_NAME="${JOB_NAME:0:64}"

  if squeue -u "$USER" -n "$JOB_NAME" -h -t PENDING,RUNNING,SUSPENDED,CONFIGURING 2>/dev/null | grep -q .; then
    echo "SKIP (already in queue): $MODEL (have $N/$EXPECTED)"
    continue
  fi

  echo "SUBMIT: method=$METHOD model=$MODEL constraint=$CONSTRAINT mem=$MEM time=$TIME (have $N/$EXPECTED)"
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    continue
  fi

  sbatch \
    --gres=gpu:1 \
    --constraint="$CONSTRAINT" \
    --cpus-per-task=4 \
    --mem="$MEM" \
    --time="$TIME" \
    --job-name="$JOB_NAME" \
    --export=ALL,METHOD="$METHOD" \
    --output="logs/%x_%j.out" \
    "$ROOT/submit.sh" --run "$MODEL" "$SPLIT"
  sleep 1
done

echo "----------------------------------------------"
echo "Done. Check queue: squeue -u \$USER"
echo "Outputs: queries/generations/${METHOD}/"
