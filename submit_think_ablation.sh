#!/bin/bash
# Submit think + nothink jobs for every model in settings.yaml thinking_models.
#
# Usage:
#   ./submit_think_ablation.sh           # both conditions, split=dev
#   ./submit_think_ablation.sh dev
#   THINK_ONLY=1 ./submit_think_ablation.sh    # only --think
#   NOTHINK_ONLY=1 ./submit_think_ablation.sh  # only --no-think

set -euo pipefail

SPLIT=${1:-dev}
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

chmod +x submit.sh infer.sh 2>/dev/null || true
sed -i 's/\r$//' submit.sh infer.sh submit_think_ablation.sh 2>/dev/null || true

mapfile -t MODELS < <(python3 - <<'PY'
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path("settings.yaml").read_text(encoding="utf-8"))
for m in cfg.get("thinking_models") or []:
    print(m)
PY
)

if [[ ${#MODELS[@]} -eq 0 ]]; then
  echo "No thinking_models in settings.yaml"
  exit 1
fi

DO_THINK=1
DO_NOTHINK=1
if [[ "${THINK_ONLY:-0}" == "1" ]]; then DO_NOTHINK=0; fi
if [[ "${NOTHINK_ONLY:-0}" == "1" ]]; then DO_THINK=0; fi

echo "Think ablation on split=$SPLIT (${#MODELS[@]} models)"
echo "----------------------------------------------"

for MODEL in "${MODELS[@]}"; do
  if [[ "$DO_NOTHINK" == "1" ]]; then
    ./submit.sh "$MODEL" "$SPLIT" nothink
    sleep 1
  fi
  if [[ "$DO_THINK" == "1" ]]; then
    ./submit.sh "$MODEL" "$SPLIT" think
    sleep 1
  fi
done

echo "----------------------------------------------"
echo "Queue: squeue -u \$USER"
