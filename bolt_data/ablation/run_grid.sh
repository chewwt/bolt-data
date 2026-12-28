#!/usr/bin/env bash
# MLP depth x width sweep: each task's cells (models.GRID_CONFIGS) x 5 seeds, at
# the task's selected training recipe (models.SELECTED_MLP).
# Safe to re-run after an interruption: fits whose predictions are already saved
# under preds/ are skipped.
#
#   bash bolt_data/ablation/run_grid.sh                    # all three tasks
#   TASKS=hpo_qwen4b bash bolt_data/ablation/run_grid.sh
#   SEEDS=1,2 bash bolt_data/ablation/run_grid.sh --steps 500   # extra args go to run_ablation
set -euo pipefail
cd "$(dirname "$0")/../.."

PY=${PYTHON:-python}
OUT=${OUT:-bolt_data/ablation/results/grid}
SEEDS=${SEEDS:-1,2,3,4,5}
TASKS=${TASKS:-hpo_qwen4b,hpo_qwen8b,dm_qwen4b}

for task in ${TASKS//,/ }; do
  CONFIGS=$($PY -c "from bolt_data.ablation.models import GRID_CONFIGS as C; print(','.join(C['$task']))")
  $PY -m bolt_data.ablation.run_ablation --tasks "$task" --configs "$CONFIGS" \
      --seeds "$SEEDS" --results_dir "$OUT/$task" "$@"
  $PY -m bolt_data.ablation.summarize_grid --task "$task" --results_dir "$OUT/$task"
done
