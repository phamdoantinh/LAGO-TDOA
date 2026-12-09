#!/usr/bin/env bash
# Everything, start to finish: prepare the data once, train + evaluate every variant, draw the plots, compare.
#
#   ./run_all.sh <dataset root>                    full run (3 variants x 5 folds x 350 epochs)
#   ./run_all.sh <dataset root> --smoke            pipeline check only (2 folds x 2 epochs, separate *_smoke folders)
#   ./run_all.sh <dataset root> --epochs 60        shorter run (use --tag so it does not mix with a full run)
#   VARIANTS="lago sia" ./run_all.sh <root>          only some variants
#   FORCE_PREPARE=1 ./run_all.sh <root>            rebuild cache/ even if it exists
#
# Finished folds are skipped on a re-run, so an interrupted run resumes where it stopped.
# Results: runs*/results.json, runs*/REPORT.md, runs*/plots/*.png, runs*/history_*.csv, compare/
set -euo pipefail
cd "$(dirname "$0")"

RAW="${1:?usage: ./run_all.sh <dataset root> [--smoke] [--epochs N] [--tag T] [--folds 0,1]}"
shift
EXTRA=("$@")
VARIANTS="${VARIANTS:-lago sia sia_cnnae}"
PY="${PYTHON:-python3}"
mkdir -p logs

# the compare step has to look at the same folder suffix as the runs
TAG=""
SMOKE=0
for ((i = 0; i < ${#EXTRA[@]}; i++)); do
  [[ "${EXTRA[$i]}" == "--tag" ]] && TAG="${EXTRA[$((i + 1))]:-}"
  [[ "${EXTRA[$i]}" == "--smoke" ]] && SMOKE=1
done
if [[ -z "$TAG" && $SMOKE -eq 1 ]]; then TAG="smoke"; fi

if [[ ! -f cache/meta.json || "${FORCE_PREPARE:-0}" == "1" ]]; then
  echo "=== prepare ==="
  "$PY" lago.py prepare --raw "$RAW" 2>&1 | tee -a logs/prepare.log
else
  echo "=== prepare: cache/ exists, skipped (FORCE_PREPARE=1 to rebuild) ==="
fi

for v in $VARIANTS; do
  echo "=== run $v ==="
  "$PY" lago.py run --variant "$v" "${EXTRA[@]+"${EXTRA[@]}"}" 2>&1 | tee -a "logs/$v.log"
  # run already draws the plots; draw again so a partial or older run also gets them
  PLOT_TAG=()
  [[ -n "$TAG" ]] && PLOT_TAG=(--tag "$TAG")
  "$PY" lago.py plot --variant "$v" "${PLOT_TAG[@]+"${PLOT_TAG[@]}"}" > /dev/null || true
done

echo "=== compare ==="
CMP_TAG=()
[[ -n "$TAG" ]] && CMP_TAG=(--tag "$TAG")
"$PY" lago.py compare "${CMP_TAG[@]+"${CMP_TAG[@]}"}"
echo "done. plots: runs*/plots/   comparison: compare${TAG:+_$TAG}/"
