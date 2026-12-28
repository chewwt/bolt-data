#!/usr/bin/env bash
# Model-family comparison: ridge / kernel ridge / GP / trees / parametric laws on
# each task. The selected MLP is not refit: summarize_families reads its row from
# the architecture grid (results/grid/<task>/metrics.csv).
# Safe to re-run after an interruption: fits whose predictions are already saved
# under preds/ are skipped.
#
#   bash bolt_data/ablation/run_families.sh                  # GPs on cuda
#   GP_DEVICE=cpu bash bolt_data/ablation/run_families.sh
#   TASKS=hpo_qwen4b bash bolt_data/ablation/run_families.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

PY=${PYTHON:-python}
OUT=${OUT:-bolt_data/ablation/results/families}
SEEDS=${SEEDS:-1,2,3,4,5}
TASKS=${TASKS:-hpo_qwen4b,hpo_qwen8b,dm_qwen4b}
GP_DEVICE=${GP_DEVICE:-cuda}

# Ridge / kernel ridge / GP / parametric laws are deterministic given the data:
# fit once. Only the tree models need seeds.
DET=$($PY -c "from bolt_data.ablation.models import DETERMINISTIC_CONFIGS as C; print(','.join(C))")
STO=$($PY -c "from bolt_data.ablation.models import STOCHASTIC_CONFIGS as C; print(','.join(C))")

$PY -m bolt_data.ablation.run_ablation --tasks "$TASKS" --configs "$DET" --seeds 1 \
    --gp_device "$GP_DEVICE" --results_dir "$OUT" "$@"
$PY -m bolt_data.ablation.run_ablation --tasks "$TASKS" --configs "$STO" --seeds "$SEEDS" \
    --results_dir "$OUT" "$@"

$PY -m bolt_data.ablation.summarize_families --results_dir "$OUT" --tasks "$TASKS"
