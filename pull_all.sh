#!/bin/bash
# Pull every model listed under environments.alan.models in settings.yaml.
# Run on ALAN (login or GPU node). Pulls are sequential to avoid scratch races.
#
# Usage:
#   ./pull_all.sh
#   ./pull_all.sh --no-serve    # do not start ollama serve (already running)
#   ./pull_all.sh --stop        # stop ollama serve when finished

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

START_SERVE=1
STOP_SERVE=0
for arg in "$@"; do
  case "$arg" in
    --no-serve) START_SERVE=0 ;;
    --stop) STOP_SERVE=1 ;;
    -h|--help)
      echo "Usage: ./pull_all.sh [--no-serve] [--stop]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg"
      exit 1
      ;;
  esac
done

export OLLAMA_MODELS="${OLLAMA_MODELS:-/scratch/users/$USER/ollama_models}"
export PATH="$HOME/ollama/bin:$HOME/apps/ollama/bin:$PATH"
mkdir -p "$OLLAMA_MODELS"

mapfile -t MODELS < <(python3 - <<'PY'
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path("settings.yaml").read_text(encoding="utf-8"))
for m in cfg["environments"]["alan"]["models"]:
    print(m)
PY
)

if [[ ${#MODELS[@]} -eq 0 ]]; then
  echo "No models found in settings.yaml environments.alan.models"
  exit 1
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo "ERROR: ollama not found on PATH=$PATH"
  exit 1
fi

STARTED_HERE=0
if [[ "$START_SERVE" -eq 1 ]]; then
  if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    echo "Starting ollama serve (OLLAMA_MODELS=$OLLAMA_MODELS) ..."
    ollama serve >/tmp/ollama-pull-all-$$.log 2>&1 &
    STARTED_HERE=1
    for i in $(seq 1 60); do
      if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        break
      fi
      sleep 2
    done
    if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
      echo "ERROR: Ollama did not become ready. See /tmp/ollama-pull-all-$$.log"
      exit 1
    fi
  else
    echo "Ollama already running on :11434"
  fi
fi

echo "Pulling ${#MODELS[@]} models into $OLLAMA_MODELS"
echo "----------------------------------------------"

FAILED=0
for MODEL in "${MODELS[@]}"; do
  echo ""
  echo "[pull] $MODEL"
  if ollama pull "$MODEL"; then
    echo "[ok]   $MODEL"
  else
    echo "[FAIL] $MODEL"
    FAILED=$((FAILED + 1))
  fi
done

echo "----------------------------------------------"
echo "Finished. Failures: $FAILED / ${#MODELS[@]}"
echo "Store size:"
du -sh "$OLLAMA_MODELS" || true
echo ""
ollama list || true

if [[ "$STOP_SERVE" -eq 1 ]]; then
  echo "Stopping ollama serve (--stop) ..."
  pkill -u "$USER" -f 'ollama serve' 2>/dev/null || true
elif [[ "$STARTED_HERE" -eq 1 ]]; then
  echo "Stopping ollama serve started by this script ..."
  pkill -u "$USER" -f 'ollama serve' 2>/dev/null || true
fi

exit "$FAILED"
