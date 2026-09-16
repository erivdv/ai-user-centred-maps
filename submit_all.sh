#!/bin/bash
# Submit every model listed under environments.alan.models (nothink by default).
#
# Usage:
#   ./submit_all.sh              # full dev set, nothink
#   ./submit_all.sh dev
#   ./submit_all.sh test think   # rare: force think for all (usually wrong)
#   SKIP_DONE=1 ./submit_all.sh

set -euo pipefail

SPLIT=${1:-dev}
THINK_MODE=${2:-nothink}
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if [[ ! -x ./submit.sh ]]; then
  chmod +x submit.sh infer.sh submit_all.sh pull_all.sh 2>/dev/null || true
fi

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

echo "Submitting ${#MODELS[@]} models on split=$SPLIT think=$THINK_MODE"
echo "----------------------------------------------"

for MODEL in "${MODELS[@]}"; do
  SAFE=$(echo "$MODEL" | sed 's/[:\/.]/_/g')
  OUT="results/raw/${SAFE}_${SPLIT}.jsonl"
  if [[ "$THINK_MODE" == "think" ]]; then
    OUT="results/raw/${SAFE}_${SPLIT}_think.jsonl"
  fi
  if [[ "${SKIP_DONE:-0}" == "1" && -f "$OUT" ]]; then
    N=$(wc -l < "$OUT" | tr -d ' ')
    if [[ "$N" -ge 1000 ]]; then
      echo "SKIP (already $N lines): $MODEL [$THINK_MODE]"
      continue
    fi
  fi
  ./submit.sh "$MODEL" "$SPLIT" "$THINK_MODE"
  sleep 1
done

echo "----------------------------------------------"
echo "Done submitting. Check queue with: squeue -u \$USER"
echo "Thinking ablation: ./submit_think_ablation.sh $SPLIT"
echo "Skip finished next time: SKIP_DONE=1 ./submit_all.sh $SPLIT"
