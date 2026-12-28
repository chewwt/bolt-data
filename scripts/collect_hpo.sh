#!/bin/bash
# Data collection for the HPO task: presets over the three processes in
# bolt_data/hyperparam_opt. Each stage does one pass and exits.
#
#   bash scripts/collect_hpo.sh <propose|train|eval> <preset> [extra args...]
#
# Extra args are passed through to the underlying module and override the preset.

cd "$(dirname "$0")/.." || exit 1

usage() {
    echo "usage: $(basename "$0") <propose|train|eval> <preset> [extra args...]" >&2
    echo "presets: qwen4b qwen8b                              (all stages)" >&2
    echo "         qwen4b_val qwen4b_val2 qwen8b_val qwen8b_val2  (train, eval)" >&2
    exit 1
}

stage=$1
preset=$2
[ $# -ge 2 ] || usage
shift 2

out=bolt_data/hyperparam_opt

case "$preset" in
    qwen4b)      model=Qwen/Qwen3-4B-Base; proj=bolt_hpo_qwen4b;      save=$out/out_qwen4b ;;
    qwen4b_val)  model=;                   proj=bolt_hpo_val_qwen4b;  save=$out/out_val_lhc_qwen4b ;;
    qwen4b_val2) model=;                   proj=bolt_hpo_val2_qwen4b; save=$out/out_val2_lhc_qwen4b ;;
    qwen8b)      model=Qwen/Qwen3-8B-Base; proj=bolt_hpo_qwen8b;      save=$out/out_qwen8b ;;
    qwen8b_val)  model=;                   proj=bolt_hpo_val_qwen8b;  save=$out/out_val_lhc_qwen8b ;;
    qwen8b_val2) model=;                   proj=bolt_hpo_val2_qwen8b; save=$out/out_val2_lhc_qwen8b ;;
    *)           usage ;;
esac

case "$stage" in
    propose)
        # The val sets are built by generate_val_set, not proposed.
        [ -n "$model" ] || usage
        python -m bolt_data.hyperparam_opt.function_learner \
            "$model" \
            --save_path "$save" \
            --wandb_train_proj "$proj" \
            --wandb_eval_proj "${proj}_eval" \
            --final_answer_only \
            --n_query 5 \
            --dont_loop \
            --dont_wait \
            "$@"
        ;;
    train)
        # Needs exactly 2 visible GPUs, e.g. CUDA_VISIBLE_DEVICES=0,1.
        python -m bolt_data.hyperparam_opt.training_runner \
            --wandb_proj "$proj" \
            --save_path "$save" \
            --require_n_devices 2 \
            --dont_loop \
            "$@"
        ;;
    eval)
        python -m bolt_data.hyperparam_opt.eval_vllm \
            --wandb_train_proj "$proj" \
            --wandb_eval_proj "${proj}_eval" \
            --dont_loop \
            "$@"
        ;;
    *)
        usage
        ;;
esac
