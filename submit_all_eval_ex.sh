#!/bin/bash
# Submit one EX eval job per finished inference jsonl (paper Overpass).
#
# Usage:
#   export OVERPASS_INTERPRETER_URL=http://<host>:12345/api/interpreter
#   ./submit_all_eval_ex.sh              # all *_dev.jsonl with >=1000 lines
#   ./submit_all_eval_ex.sh dev
#   ./submit_all_eval_ex.sh dev think    # *_dev_think.jsonl
#   SKIP_DONE=1 ./submit_all_eval_ex.sh  # skip if summary already has overpass_backend=paper
#   MIN_LINES=1000 ./submit_all_eval_ex.sh

set -euo pipefail

SPLIT=${1:-dev}
THINK_MODE=${2:-nothink}
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

chmod +x submit_eval_ex.sh eval_ex.sh 2>/dev/null || true

if [[ -z "${OVERPASS_INTERPRETER_URL:-}" ]]; then
  echo "WARN: OVERPASS_INTERPRETER_URL unset — jobs will use http://127.0.0.1:12345/api/interpreter"
  echo "      Set it to the host where paper Overpass is running if jobs land on other nodes."
fi

MIN_LINES="${MIN_LINES:-1000}"
SUFFIX="_${SPLIT}.jsonl"
if [[ "$THINK_MODE" == "think" ]]; then
  SUFFIX="_${SPLIT}_think.jsonl"
fi

shopt -s nullglob
FILES=(results/raw/*"${SUFFIX}")
if [[ ${#FILES[@]} -eq 0 ]]; then
  echo "No files matching results/raw/*${SUFFIX}"
  exit 0
fi

echo "Submitting EX jobs for split=$SPLIT think=$THINK_MODE (min_lines=$MIN_LINES)"
echo "----------------------------------------------"

for OUT in "${FILES[@]}"; do
  base=$(basename "$OUT")
  case "$base" in
    *.bak*|*.corrupt*) continue ;;
  esac
  N=$(wc -l < "$OUT" | tr -d ' ')
  if [[ "$N" -lt "$MIN_LINES" ]]; then
    echo "SKIP ($N < $MIN_LINES): $base"
    continue
  fi

  MODEL=$(python3 -c "import json,sys; print(json.loads(open(sys.argv[1],encoding='utf-8').readline())['model'])" "$OUT")

  SUM="${OUT%.jsonl}_summary.json"
  if [[ "${SKIP_DONE:-0}" == "1" && -f "$SUM" ]]; then
    if python3 -c "
import json,sys
s=json.load(open(sys.argv[1],encoding='utf-8'))
sm=s.get('summary') or {}
# real EX run stamps overpass_backend=paper
sys.exit(0 if sm.get('overpass_backend')=='paper' and 'EX' in sm else 1)
" "$SUM" 2>/dev/null; then
      echo "SKIP (summary already paper EX): $MODEL"
      continue
    fi
  fi

  ./submit_eval_ex.sh "$MODEL" "$SPLIT" "$THINK_MODE"
  sleep 1
done

echo "----------------------------------------------"
echo "Done. squeue -u \$USER"
