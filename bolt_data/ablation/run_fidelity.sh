#!/usr/bin/env bash
# Fidelity-input ablation (HPO), FeatureNet_L3_H1024 x 5 seeds per setup:
#   (1) no fidelity input: per size, full-token-budget rows only, token column
#       dropped, at that size's selected recipe
#   (2) token input, per size: the selected cell of the architecture grid --
#       not refit here, so run run_grid.sh first
#   (3) token + model-size inputs: one emulator on both sizes, at the 8B recipe
# Safe to re-run after an interruption: fits whose predictions are already saved
# under preds/ are skipped.
#
#   bash bolt_data/ablation/run_fidelity.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

PY=${PYTHON:-python}
OUT=${OUT:-bolt_data/ablation/results/fidelity}
SEEDS=${SEEDS:-1,2,3,4,5}
CONFIG=FeatureNet_L3_H1024

$PY -m bolt_data.ablation.run_ablation --tasks hpo_qwen4b,hpo_qwen8b --configs $CONFIG \
    --seeds "$SEEDS" --full_tokens_only --results_dir "$OUT/no_fidelity" "$@"
$PY -m bolt_data.ablation.run_ablation --tasks hpo_shared --configs $CONFIG \
    --seeds "$SEEDS" --results_dir "$OUT/shared" "$@"

$PY -m bolt_data.ablation.summarize_fidelity --results_dir "$OUT" --seeds "$SEEDS"
