# Hyperparameter Optimization

Fine-tune Qwen3 Base on OpenMathInstruct-2 (up to 0.1 epoch of the `train_1M` split; each run may early-stop in 0.1M–9M tokens) with LoRA,
searching over training hyperparameters. Train and eval use answer-only targets, not CoT. Evaluation is
MATH-500.

Three processes run concurrently and coordinate through a comms JSON file and WandB:

```
function_learner (BO loop) --(comms json)--> training_runner --(wandb)--> eval_vllm --(wandb)--> results
```

`training_runner` logs each run to the WandB train project, and `eval_vllm` writes the
scores to the eval project. Every later step reads from there.

`function_learner` and `training_runner` share `comms/` (local or NFS); `eval_vllm` can run
elsewhere, and multiple workers can run in parallel.

**Before running any of this**, install the `hendrycks_math500_5` lm-eval task from
[`lm_eval_tasks/`](../../lm_eval_tasks/). `eval_vllm.py` scores every trial with it, and it
is not part of upstream lm-eval.

## Search space files

| File | Read by | `lora_layers` encoding |
|---|---|---|
| `params.yaml` | every script in this repo | `choice` over `all`, `last_1` … `last_25` |
| `params_for_hf.yaml` | nothing here — uploaded to the Hub via `push_to_hf_hub --params_path` | `integers`, 1–30 |

Both describe the same search space, so keep them in sync. `params_for_hf.yaml` states
`lora_layers` as the integer the emulator takes as input (`last_N` → `N`, `all` → 30), which
users of the published emulator need.

---

## Collecting data

Run the three in separate panes, concurrently.

```bash
# 1. propose the next batch of hyperparameter configs (5 per step)
python -m bolt_data.hyperparam_opt.function_learner \
    Qwen/Qwen3-4B-Base \
    --final_answer_only \
    --func_method random \
    --save_path bolt_data/hyperparam_opt/out_qwen4b \
    --wandb_train_proj bolt_hpo_qwen4b \
    --wandb_eval_proj bolt_hpo_qwen4b_eval
    # --wandb_val_eval_proj bolt_hpo_val2_qwen4b_eval   # optional, a second val set

# 2. LoRA fine-tune them, one run per config (exactly 2 GPUs)
CUDA_VISIBLE_DEVICES=0,1 python -m bolt_data.hyperparam_opt.training_runner \
    --wandb_proj bolt_hpo_qwen4b \
    --save_path bolt_data/hyperparam_opt/out_qwen4b

# 3. score every saved checkpoint on MATH-500 (can run on another machine)
python -m bolt_data.hyperparam_opt.eval_vllm \
    --wandb_train_proj bolt_hpo_qwen4b \
    --wandb_eval_proj bolt_hpo_qwen4b_eval
```

Step 3 scores every checkpoint a run saved, not just the final one. That gives the
training-token fidelity axis the multi-fidelity problems use.

**Run step 2 on exactly 2 GPUs.** The batch-size hyperparameter is per device, so the
effective batch size scales with the number of GPUs. The released data was collected on 2,
and any other count would measure a different objective. Pass `--require_n_devices 2` to
make `training_runner` exit if it sees a different number of GPUs.

**`--wandb_val_eval_proj` is optional.** If set, point it at a second held-out set (val2,
see [Building the held-out val sets](#building-the-held-out-val-sets)), not the val set
used for the val-error numbers. The surrogate-based methods (`neural`, `max`)
early-stop their surrogate on it, so the project must already hold scores.
`--func_method random` ignores it.

**`--func_method` chooses how the next configs are picked.** Most of the corpus was
collected with `random`, the default, and the rest with `neural` and `max`:

| `--func_method` | Picks configs by | Purpose |
|---|---|---|
| `random` (default) | random sampling | broad coverage of the search space |
| `neural` | maximizing the MLP surrogate's uncertainty (a gradient-norm proxy) | high-variation regions, where the surrogate is least confident |
| `max` | maximizing the MLP surrogate's predicted score | high-performing configs |

The adaptive methods (`neural`, `max`) fit a surrogate on the scores collected so
far, so they wait for evals each round. `random` does not. `neural` can propose nothing at
all if its distance filters reject every candidate (raise `--pen_close_thres` if that
happens).

`--max_obs` stops collection once that many runs exist (default: 8000).

### Bash wrapper

`scripts/collect_hpo.sh` wraps the three processes above, so a run is named by a stage and
a preset rather than by repeated flags:

```bash
bash scripts/collect_hpo.sh propose qwen4b                          # function_learner
CUDA_VISIBLE_DEVICES=0,1 bash scripts/collect_hpo.sh train qwen4b   # training_runner
bash scripts/collect_hpo.sh eval qwen4b                             # eval_vllm
```

| Preset | Stages | Points at |
|---|---|---|
| `qwen4b`, `qwen8b` | `propose`, `train`, `eval` | the main corpus |
| `qwen4b_val`, `qwen8b_val` | `train`, `eval` | the val-error set reported below |
| `qwen4b_val2`, `qwen8b_val2` | `train`, `eval` | the set the adaptive methods early-stop their surrogate on |

Each call does one pass and exits. Arguments after the preset are passed to the underlying
module and override the preset's flags, which are listed in the script.

### Building the held-out val sets

The `_val` / `_val2` presets only train and evaluate the held-out sets. Create each set
first with `generate_val_set.py`, which writes a Latin-hypercube sample of the search space
to a `save_path`. Use a different `--seed` per set so they stay disjoint:

```bash
# val-error set (feeds the table below)
python -m bolt_data.hyperparam_opt.generate_val_set \
    Qwen/Qwen3-4B-Base \
    --save_path bolt_data/hyperparam_opt/out_val_lhc_qwen4b \
    --seed 1

# val2 set (the adaptive methods' early-stopping set -- must be a different seed)
python -m bolt_data.hyperparam_opt.generate_val_set \
    Qwen/Qwen3-4B-Base \
    --save_path bolt_data/hyperparam_opt/out_val2_lhc_qwen4b \
    --seed 2
```

Then train and score each set with `bash scripts/collect_hpo.sh train qwen4b_val` and
`bash scripts/collect_hpo.sh eval qwen4b_val` (likewise `qwen4b_val2`). The presets expect
the `--save_path`s above. Pass `--n_val_runs` to change the run count (default 15;
intermediate checkpoints are evaluated too).

### Downloading scores to CSV

```bash
python -m bolt_data.hyperparam_opt.pull_final_data \
    --wandb_eval_proj bolt_hpo_qwen4b_eval \
    --output_csv bolt_data/hyperparam_opt/results/qwen4b_eval_data.csv
```

---

## Fitting and publishing the emulator

The released emulators are trained **without early stopping** (`scripts/run_hpo_eval.py`).
The val project is used only to measure val error, not to select a checkpoint.

The two released emulators use the same architecture (`FeatureNet_L3_H1024`: 3 hidden
blocks of width 1024) but different fitting recipes, each selected separately:

| Emulator | Architecture | Steps | LR schedule |
|---|---|---|---|
| Qwen3-4B-Base | `FeatureNet_L3_H1024` | 4000 | cosine |
| Qwen3-8B-Base | `FeatureNet_L3_H1024` | 20000 | constant |

The scripts below read your own WandB projects. To refit from the published parquets, use
[`bolt_data/ablation`](../ablation/README.md).

```bash
# fit with the recipe above: k-fold CV, final model, val error, dense grid
python scripts/run_hpo_eval.py qwen4b     # or qwen8b

# push to your own Hub repo (bolt pins the --tag via hf_revision)
model=bolt_data/hyperparam_opt/out_qwen4b/hpo_nn_model_FeatureNet_L3_H1024_run<N>
python -m bolt_data.common.push_to_hf_hub \
    $model.pt \
    <hf-user>/hpo_qwen4b_emulator \
    --csv_path ${model}_standardize.csv \
    --params_path bolt_data/hyperparam_opt/params_for_hf.yaml \
    --tag vX.Y.Z
```

The fit names the checkpoint `…_run<N>.pt`, where `<N>` is the WandB run count, so check
`out_qwen4b/` for the filename. Add `--dry_run` to `push_to_hf_hub` to print what would be
uploaded and exit.

### Optimal value used by `bolt`

The `_optimal_value` / `_optimizers` constants of the HPO problems in `bolt` are derived
from the published emulator by `find_optimal` in
[`bolt-experiments`](https://github.com/chewwt/bolt-experiments), which searches each
problem as `bolt` defines it (`hpo`, `hpo_fd_step`, `hpo_fd_model`, `hpo_fd_2d`):

```bash
python -m bolt_exp.analysis.find_optimal --problem hpo
python -m bolt_exp.analysis.find_optimal --problem hpo_fd_step --free_fidelity
```

`hpo_fd_step` and `hpo_fd_2d` take `--free_fidelity`: their constants are the maximum
over the training-token fidelity, not the value at the top fidelity.

---

## Publishing the training data

Save each split from WandB to a parquet, then push both to a HF dataset repo:

```bash
# train split <- the main eval project
python -m bolt_data.hyperparam_opt.save_data_parquet \
    --save_path bolt_data/hyperparam_opt/out_qwen4b \
    --wandb_eval_proj bolt_hpo_qwen4b_eval

# test split <- the val project (val, not val2; val2 is the early-stopping set)
python -m bolt_data.hyperparam_opt.save_data_parquet \
    --save_path bolt_data/hyperparam_opt/out_val_lhc_qwen4b \
    --wandb_eval_proj bolt_hpo_val_qwen4b_eval

# push both splits
python -m bolt_data.common.push_data_parquet \
    bolt_data/hyperparam_opt/out_qwen4b/data.parquet \
    <hf-user>/hpo_qwen4b_data \
    --test_parquet_path bolt_data/hyperparam_opt/out_val_lhc_qwen4b/data.parquet \
    --tag vX.Y.Z
```

The splits are uploaded as `train.parquet` and `test.parquet`. Add `--dry_run` to print
what would be uploaded and exit. Before pushing, check that the train parquet gives
the `y_mean` / `y_std` in the emulator's `_standardize.csv`. If it doesn't, the data
and the model are out of sync.

---

## Released emulators

| Emulator | Architecture / recipe | Runs | Observations | Test R² | Train R² | Test RMSE | Train RMSE | K-fold | Test Spearman | Train Spearman | Frac. err > 0.05 | 99th pct. error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `chewwt/hpo_qwen4b_emulator` (Qwen3-4B-Base) | `L3_H1024`, 4000 steps, cosine | 1290 | 7970 | 0.838 | 0.872 | 0.0234 | 0.0198 | 0.864 ± 0.018 | 0.912 | 0.929 | 0.0269 (22/819) | 0.129 |
| `chewwt/hpo_qwen8b_emulator` (Qwen3-8B-Base) | `L3_H1024`, 20000 steps, constant | 491 | 8513 | 0.926 | 0.946 | 0.0198 | 0.0186 | 0.935 ± 0.008 | 0.940 | 0.972 | 0.0178 (14/785) | 0.0569 |

The architecture was chosen with the depth × width sweep in
[`bolt_data/ablation`](../ablation/README.md). Train columns are in-sample, for reference
only.
