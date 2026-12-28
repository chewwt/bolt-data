# Custom lm-eval tasks

Task configs that are not part of upstream [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
but are required to reproduce this benchmark's numbers. Each subdirectory is a
self-contained task: a YAML config plus any `!function` helpers it references.

| Task | Used by |
|---|---|
| `hendrycks_math500_5` | HPO — the objective the released emulators were fit on |

---

## `hendrycks_math500_5`

MATH-500 scored on a **bare final answer** rather than a `\boxed{}` expression.

The HPO task fine-tunes with `--final_answer_only`, so the model is trained to emit just
the answer. Upstream's `hendrycks_math*` tasks parse a `\boxed{}` span and score 0 when
there isn't one, which would give near-zero accuracy for every trial. This task scores the
answer directly.

| | |
|---|---|
| Dataset | `HuggingFaceH4/MATH-500`, `test` split |
| Prompt | `Solve the problem.\n\nOutput ONLY the final answer.\n\nProblem:\n{{problem}}\n\nFinal answer:\n` |
| Generation | greedy (`do_sample: false`, `temperature: 0`), `max_new_tokens: 512`, stops at `Problem:` or a blank line |
| Metric | `exact_match` |
| Few-shot | 0 (the `_5` in the name is not a shot count) |

**`--num_fewshot` above 0 leaks the test set.** MATH-500 ships only a `test` split, so
lm-eval would draw the few-shot examples from the 500 test problems themselves. The
emulators were all fit at `--num_fewshot 0`. If you need few-shot, add a `fewshot_split`
pointing at held-out data first.

Scoring (`utils.py`) strips a `$…$` or `$$…$$` wrapper and any `\boxed{}` the model added,
then compares against the dataset's `answer` column using upstream's answer normalization.

### Installing

`bolt_data/hyperparam_opt/eval_vllm.py` expects the task inside your lm-eval install, so
copy it there:

```bash
TASKS_DIR=$(python -c "import os, lm_eval; print(os.path.join(os.path.dirname(lm_eval.__file__), 'tasks'))")
cp -r lm_eval_tasks/hendrycks_math500_5 "$TASKS_DIR/"

# confirm it is visible
lm-eval ls tasks | grep hendrycks_math500_5
```

To try the task from the command line without installing it, pass `--include_path`:

```bash
lm-eval run --include_path /path/to/bolt-data/lm_eval_tasks/hendrycks_math500_5 \
    --model hf --model_args pretrained=Qwen/Qwen3-4B-Base,dtype=bfloat16 \
    --tasks hendrycks_math500_5 --num_fewshot 0 --batch_size 32
```

`eval_vllm.py` scores every checkpoint with this task through `lm_eval.simple_evaluate` and
logs `exact_match` to WandB as `eval/math500/accuracy/mean`, the value the emulator is
trained on.
