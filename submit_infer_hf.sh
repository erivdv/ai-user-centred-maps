#!/bin/bash
# Submit ALAN HF + LoRA inference (scripts/infer_hf.py) via sbatch.
# Mirrors submit.sh (GPU job) but does not start Ollama.
#
# Usage:
#   ./submit_infer_hf.sh qwen2_5_coder_7b       # split=dev
#   ./submit_infer_hf.sh qwen2_5_coder_7b test
#   DRY_RUN=1 ./submit_infer_hf.sh qwen2_5_coder_7b
#   ./submit_infer_hf.sh --run CONFIG SPLIT     # sbatch job body

set -euo pipefail

EXPECTED="${EXPECTED:-1000}"
METHOD="finetuned_lora"

# generation label stored in JSON (matches informal Ollama-style names)
label_for_stem() {
  case "$1" in
    qwen2_5_coder_7b)  echo "qwen2.5-coder:7b-lora" ;;
    qwen2_5_coder_14b) echo "qwen2.5-coder:14b-lora" ;;
    qwen2_5_coder_32b) echo "qwen2.5-coder:32b-lora" ;;
    qwen3_8_27b)       echo "qwen3.8:27b-lora" ;;
    qwen3_coder_30b)   echo "qwen3-coder:30b-lora" ;;
    *)                 echo "${1//_/:}-lora" ;;
  esac
}

# ── Job body (invoked via sbatch) ──────────────────────────────────────────
if [[ "${1:-}" == "--run" ]]; then
  CONFIG=${2:?Usage: ./submit_infer_hf.sh --run <config_stem> [split]}
  SPLIT=${3:-dev}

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
  mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" logs

  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
  export NO_PROXY="127.0.0.1,localhost,::1"
  export no_proxy="$NO_PROXY"

  if [[ -f "$ROOT/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$ROOT/.venv/bin/activate"
  fi

  read -r BASE ADAPTER < <(python3 - <<PY
import yaml
from pathlib import Path
cfg = yaml.safe_load(Path("$YAML").read_text(encoding="utf-8"))
print(cfg["model_name_or_path"], cfg["output_dir"])
PY
  )
  LABEL=$(label_for_stem "$CONFIG")

  if [[ ! -d "$ADAPTER" ]]; then
    echo "ERROR: missing adapter dir: $ADAPTER (train first with ./submit_ft.sh $CONFIG)" >&2
    exit 1
  fi

  echo "Starting HF infer: config=$CONFIG base=$BASE adapter=$ADAPTER label=$LABEL split=$SPLIT job=${SLURM_JOB_ID:-local}"
  command -v nvidia-smi >/dev/null && nvidia-smi -L || echo "WARN: nvidia-smi missing"

  python scripts/infer_hf.py \
    --base "$BASE" \
    --adapter "$ADAPTER" \
    --model-name "$LABEL" \
    --method "$METHOD" \
    --split "$SPLIT" \
    --resume \
    --load-in-4bit

  echo "Done: config=$CONFIG split=$SPLIT method=$METHOD label=$LABEL"
  exit 0
fi

# ── Submitter (login node) ─────────────────────────────────────────────────
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
mkdir -p logs
chmod +x submit_infer_hf.sh 2>/dev/null || true

SPLIT=dev
STEMS=()
for arg in "$@"; do
  case "$arg" in
    dev|test) SPLIT="$arg" ;;
    *) STEMS+=("$arg") ;;
  esac
done

if [[ ${#STEMS[@]} -eq 0 ]]; then
  STEMS=(qwen2_5_coder_7b)
fi

for CONFIG in "${STEMS[@]}"; do
  YAML="$ROOT/ft/llama_factory/${CONFIG}_qlora.yaml"
  if [[ ! -f "$YAML" ]]; then
    echo "SKIP unknown config: $CONFIG (expected $YAML)"
    continue
  fi

  ADAPTER=$(python3 - <<PY
import yaml
from pathlib import Path
cfg = yaml.safe_load(Path("$YAML").read_text(encoding="utf-8"))
print(cfg["output_dir"])
PY
  )
  if [[ ! -d "$ADAPTER" ]]; then
    echo "SKIP (no adapter yet): $CONFIG → $ADAPTER  (./submit_ft.sh $CONFIG first)"
    continue
  fi

  LABEL=$(label_for_stem "$CONFIG")
  SAFE=$(echo "$LABEL" | sed 's/[:\/.]/_/g')
  OUT="queries/generations/${METHOD}/${SAFE}_${SPLIT}.json"
  JSONL="queries/generations/${METHOD}/${SAFE}_${SPLIT}.jsonl"

  N=0
  if [[ -f "$OUT" ]]; then
    N=$(python3 scripts/count_gen_rows.py "$OUT")
  elif [[ -f "$JSONL" ]]; then
    N=$(python3 scripts/count_gen_rows.py "$JSONL")
  fi

  if [[ "$N" -ge "$EXPECTED" ]]; then
    echo "SKIP (complete $N): $LABEL"
    continue
  fi

  case "$CONFIG" in
    *7b*)
      CONSTRAINT="rtx2080ti|quadrortx6000|a5000|v100"; MEM=24G; TIME=24:00:00
      ;;
    *14b*)
      CONSTRAINT="v100|quadrortx6000|a5000"; MEM=32G; TIME=36:00:00
      ;;
    *32b*|*30b*|*27b*)
      CONSTRAINT="v100|quadrortx6000|a5000"; MEM=48G; TIME=48:00:00
      ;;
    *)
      CONSTRAINT="v100|quadrortx6000|a5000"; MEM=32G; TIME=36:00:00
      ;;
  esac

  JOB_NAME="overpass-hf-${CONFIG}-${SPLIT}"
  JOB_NAME="${JOB_NAME:0:64}"

  if squeue -u "$USER" -n "$JOB_NAME" -h -t PENDING,RUNNING,SUSPENDED,CONFIGURING 2>/dev/null | grep -q .; then
    echo "SKIP (already in queue): $CONFIG (have $N/$EXPECTED)"
    continue
  fi

  echo "SUBMIT HF infer: $CONFIG label=$LABEL split=$SPLIT constraint=$CONSTRAINT mem=$MEM time=$TIME (have $N/$EXPECTED)"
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
    --chdir="$ROOT" \
    --output="$ROOT/logs/%x_%j.out" \
    "$ROOT/submit_infer_hf.sh" --run "$CONFIG" "$SPLIT"
  sleep 1
done

echo "Done. squeue -u \$USER"
echo "Outputs: queries/generations/${METHOD}/"
