#!/bin/bash
# Submit ALAN QLoRA fine-tunes (priority: 7B first).
#
# Usage:
#   ./submit_ft.sh qwen2_5_coder_7b
#   DRY_RUN=1 ./submit_ft.sh
#   ./submit_ft.sh --run CONFIG   # sbatch job body

set -euo pipefail

# ── Job body (invoked via sbatch) ──────────────────────────────────────────
if [[ "${1:-}" == "--run" ]]; then
  CONFIG=${2:?Usage: ./submit_ft.sh --run <config_stem>}

  if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    ROOT="$SLURM_SUBMIT_DIR"
  else
    ROOT="$(cd "$(dirname "$0")" && pwd)"
  fi
  cd "$ROOT"

  YAML="$ROOT/ft/llama_factory/${CONFIG}_qlora.yaml"
  if [[ ! -f "$YAML" ]]; then
    echo "ERROR: missing $YAML" >&2
    exit 1
  fi

  export HF_HOME="${HF_HOME:-/scratch/users/$USER/hf}"
  export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
  export HF_HUB_DISABLE_TELEMETRY=1
  mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" logs checkpoints/lora

  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
  export NO_PROXY="127.0.0.1,localhost,::1"
  export no_proxy="$NO_PROXY"

  if [[ -f "$ROOT/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$ROOT/.venv/bin/activate"
  fi

  cp -f "$ROOT/ft/llama_factory/dataset_info.json" "$ROOT/data/sft/dataset_info.json"

  if ! command -v llamafactory-cli >/dev/null 2>&1; then
    echo "ERROR: llamafactory-cli not found. pip install llamafactory" >&2
    exit 1
  fi

  echo "Starting QLoRA: config=$CONFIG yaml=$YAML root=$ROOT job=${SLURM_JOB_ID:-local}"
  command -v nvidia-smi >/dev/null && nvidia-smi -L || true
  # Train from repo root so relative dataset_dir / output_dir in YAML resolve
  llamafactory-cli train "$YAML"
  echo "Done: $CONFIG"
  exit 0
fi

# ── Submitter (login node) ─────────────────────────────────────────────────
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
mkdir -p logs checkpoints/lora

# Top RAG models + 7B. Prefer smaller/GPTQ first so something finishes on ALAN VRAM.
declare -a ORDER=(
  qwen2_5_coder_14b
  qwen2_5_coder_32b
  qwen3_8_27b
  qwen3_coder_30b
  qwen2_5_coder_7b
)

cp -f "$ROOT/ft/llama_factory/dataset_info.json" "$ROOT/data/sft/dataset_info.json" 2>/dev/null || true
if [[ ! -f "$ROOT/data/sft/llm_train_sharegpt.jsonl" ]]; then
  echo "Building SFT data…"
  python3 scripts/build_overpass_sft_data.py
fi

STEMS=("$@")
if [[ ${#STEMS[@]} -eq 0 ]]; then
  STEMS=("${ORDER[@]}")
fi

for CONFIG in "${STEMS[@]}"; do
  YAML="$ROOT/ft/llama_factory/${CONFIG}_qlora.yaml"
  if [[ ! -f "$YAML" ]]; then
    echo "SKIP unknown config: $CONFIG (expected $YAML)"
    continue
  fi

  case "$CONFIG" in
    *7b*)
      CONSTRAINT="rtx2080ti|quadrortx6000|a5000|v100"; MEM=24G; TIME=24:00:00
      ;;
    *14b*)
      # QLoRA 14B needs headroom; avoid smallest cards when possible
      CONSTRAINT="v100|quadrortx6000|a5000"; MEM=48G; TIME=36:00:00
      ;;
    *32b*|*30b*|*27b*)
      # 32B OOM'd on ~32GB during load — prefer largest V100/A5000 class; still may need ≥40GB
      CONSTRAINT="v100|a5000"; MEM=64G; TIME=48:00:00
      ;;
    *)
      CONSTRAINT="v100|quadrortx6000|a5000"; MEM=32G; TIME=36:00:00
      ;;
  esac

  JOB_NAME="overpass-ft-${CONFIG}"
  JOB_NAME="${JOB_NAME:0:64}"

  ADAPTER=$(python3 - <<PY
import yaml
from pathlib import Path
cfg = yaml.safe_load(Path("$YAML").read_text(encoding="utf-8"))
print(cfg["output_dir"])
PY
  )
  if [[ "${FORCE:-0}" != "1" ]] && [[ -f "$ADAPTER/adapter_config.json" || -f "$ADAPTER/adapter_model.safetensors" ]]; then
    echo "SKIP (adapter exists): $CONFIG → $ADAPTER  (FORCE=1 to retrain)"
    continue
  fi

  if squeue -u "$USER" -n "$JOB_NAME" -h -t PENDING,RUNNING,SUSPENDED,CONFIGURING 2>/dev/null | grep -q .; then
    echo "SKIP (already in queue): $CONFIG"
    continue
  fi

  echo "SUBMIT FT: $CONFIG constraint=$CONSTRAINT mem=$MEM time=$TIME"
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    continue
  fi

  sbatch \
    --gres=gpu:1 \
    --constraint="$CONSTRAINT" \
    --cpus-per-task=8 \
    --mem="$MEM" \
    --time="$TIME" \
    --job-name="$JOB_NAME" \
    --chdir="$ROOT" \
    --output="$ROOT/logs/%x_%j.out" \
    "$ROOT/submit_ft.sh" --run "$CONFIG"
  sleep 1
done

echo "Done. squeue -u \$USER"
echo "Adapters → checkpoints/lora/"
