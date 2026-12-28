#!/bin/bash
# Data collection for the Prompt Optimization task: presets over the two processes
# in bolt_data/prompt_opt (there is no training stage). Each stage does one pass
# and exits. Build the prompt corpus first -- see bolt_data/prompt_opt/README.md.
#
#   bash scripts/collect_po.sh <propose|eval> [extra args...]
#
# Extra args are passed through to the underlying module and override the preset.

cd "$(dirname "$0")/.." || exit 1

usage() {
    echo "usage: $(basename "$0") <propose|eval> [extra args...]" >&2
    exit 1
}

stage=$1
[ $# -ge 1 ] || usage
shift

save=bolt_data/prompt_opt/out_qwen14b_0shot

case "$stage" in
    propose)
        # Queues every corpus prompt not yet scored.
        python -m bolt_data.prompt_opt.function_learner \
            --save_path "$save" \
            --eval_all \
            "$@"
        ;;
    eval)
        python -m bolt_data.prompt_opt.eval_vllm \
            --save_path "$save" \
            --model Qwen/Qwen3-14B \
            --num_fewshot 0 \
            --batch_size 8 \
            --dont_loop \
            "$@"
        ;;
    *)
        usage
        ;;
esac
