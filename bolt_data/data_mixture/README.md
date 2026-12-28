# Data Mixture Optimization

Fine-tune Qwen3 Base on a mixture of Tulu-3 SFT instruction-following, math, and code data,
searching over the mixing proportions across two token-range buckets (curriculum).
Evaluation is IFEval, MATH-500 (minerva), and MBPP+.

Three processes run concurrently and coordinate through a comms JSON file and WandB:

```
function_learner (BO loop) --(comms json)--> training_runner --(wandb)--> eval_vllm --(wandb)--> results
```

`training_runner` logs each run to the WandB train project, and `eval_vllm` writes the
scores to the eval project. Every later step reads from there.

---

## How the objective is defined

Each point in the search space is one real fine-tuning run plus its evaluation. This is the
expensive function the emulator approximates.

**Data.** Three Tulu-3 SFT persona splits: `allenai/tulu-3-sft-personas-instruction-following`,
`-math`, and `-code`. `MixedDataset` rounds the requested proportions to whole sample counts
that sum exactly to the total.

**Two-stage curriculum.** A trial trains in two stages against a budget of non-padding
tokens:

| Stage | Token budget | Mixture |
|---|---|---|
| 1 | to 5M tokens | `if_prop1`, `math_prop1`, `code_prop1` |
| 2 | resumes from the stage-1 checkpoint, to 10M total | `if_prop2`, `math_prop2`, `code_prop2` |

**Fixed settings.** Only the mixture is searched. The token budgets above and the training
hyperparameters are the same for every trial: LoRA `r=8`, `alpha=8`, `dropout=0.05`,
`lora_layers=all`, `target_modules=q_proj,v_proj`, `learning_rate=1e-4`,
`per_device_train_batch_size=16`.

**Run trials on exactly 2 GPUs.** The batch size is set per device, so the effective batch
size scales with the number of GPUs. The released data was collected on 2, and any other
count would measure a different objective. Pass `--require_n_devices 2` to make
`training_runner` exit if it sees a different number of GPUs.

**Evaluation.** `eval_vllm` evaluates the final checkpoint only (`--final_model_only`) via
lm_eval with `apply_chat_template`, giving the three objectives:

| Task | Settings | Metric |
|---|---|---|
| `minerva_math500` | `num_fewshot=4` | `math_verify` |
| `mbpp_plus_instruct` | `confirm_run_unsafe_code` | `pass_at_1` |
| `ifeval` | — | `inst_level_strict_acc` |

> **Warning:** `eval_vllm.py` enables HuggingFace code evaluation (`HF_ALLOW_CODE_EVAL=1` and
> `confirm_run_unsafe_code=True`) to execute model-generated code for MBPP (`mbpp_plus_instruct`).
> Run it in an isolated or sandboxed environment.

---

## Collecting data

Run the three in separate panes, concurrently.

```bash
# 1. propose the next batch of mixtures (10 per step)
python -m bolt_data.data_mixture.function_learner \
    Qwen/Qwen3-4B-Base \
    --n_query 10 \
    --func_method random \
    --save_path bolt_data/data_mixture/out_qwen4b \
    --wandb_train_proj bolt_dm_qwen4b \
    --wandb_eval_proj bolt_dm_qwen4b_eval
    # --wandb_val_eval_proj bolt_dm_val2_qwen4b_eval   # optional, a second val set

# 2. fine-tune them, one two-stage run per mixture (exactly 2 GPUs)
CUDA_VISIBLE_DEVICES=0,1 python -m bolt_data.data_mixture.training_runner \
    --wandb_proj bolt_dm_qwen4b \
    --save_path bolt_data/data_mixture/out_qwen4b

# 3. score each final checkpoint on the three tasks (can run on another machine)
python -m bolt_data.data_mixture.eval_vllm \
    --wandb_train_proj bolt_dm_qwen4b \
    --wandb_eval_proj bolt_dm_qwen4b_eval \
    --final_model_only
```

**`--wandb_val_eval_proj` is optional.** If set, point it at a second held-out set (val2,
see [Building the held-out val sets](#building-the-held-out-val-sets)), not the val set
used for the val-error numbers. The surrogate-based methods (`neural`, `max`) early-stop
their surrogate on it, so the project must already hold scores. `random` and
`random_sobol` ignore it.

**`--func_method` chooses how the next mixtures are picked.** Most of the corpus was
collected with `random`, the default, and the rest with `neural` and `max`:

| `--func_method` | Picks mixtures by | Purpose |
|---|---|---|
| `random` (default) | random sampling | broad coverage of the search space |
| `random_sobol` | a scrambled Sobol sequence on the product of simplices | space-filling variant of `random` that needs no rejection or constraint filter |
| `neural` | maximizing the MLP surrogate's uncertainty (a gradient-norm proxy) | high-variation regions, where the surrogate is least confident |
| `max` | maximizing the MLP surrogate's predicted score | high-performing mixtures |

The adaptive methods (`neural`, `max`) fit a surrogate on the scores collected so far, so
they wait for evals each round. `random` and `random_sobol` do not read the eval project at
all. `neural` can propose nothing at all if its distance filters reject every candidate
(raise `--pen_close_thres` if that happens).

`--max_obs` stops collection once that many runs exist (default: 5000).

### Bash wrapper

`scripts/collect_dm.sh` wraps the three processes above, so a run is named by a stage and a
preset rather than by repeated flags:

```bash
bash scripts/collect_dm.sh propose qwen4b                          # function_learner
CUDA_VISIBLE_DEVICES=0,1 bash scripts/collect_dm.sh train qwen4b   # training_runner
bash scripts/collect_dm.sh eval qwen4b                             # eval_vllm
```

| Preset | Stages | Points at |
|---|---|---|
| `qwen4b` | `propose`, `train`, `eval` | the main corpus |
| `qwen4b_val` | `train`, `eval` | the val-error set reported below |
| `qwen4b_val2` | `train`, `eval` | the set the adaptive methods early-stop their surrogate on |

Each call does one pass and exits. Arguments after the preset are passed to the underlying
module and override the preset's flags, which are listed in the script.

### Building the held-out val sets

The `_val` / `_val2` presets only train and evaluate the held-out sets. Create each set
first with `generate_val_set.py`, which writes a Sobol sample of the mixture simplex to a
`save_path`. Use a different `--seed` per set so they stay disjoint:

```bash
# val-error set (feeds the table below)
python -m bolt_data.data_mixture.generate_val_set \
    Qwen/Qwen3-4B-Base \
    --save_path bolt_data/data_mixture/out_val_sobol_qwen4b \
    --seed 1

# val2 set (the adaptive methods' early-stopping set -- must be a different seed)
python -m bolt_data.data_mixture.generate_val_set \
    Qwen/Qwen3-4B-Base \
    --save_path bolt_data/data_mixture/out_val2_sobol_qwen4b \
    --seed 2
```

Then train and score each set with `bash scripts/collect_dm.sh train qwen4b_val` and
`bash scripts/collect_dm.sh eval qwen4b_val` (likewise `qwen4b_val2`). The presets expect
the `--save_path`s above. Pass `--n_val_runs` to change the run count (default 16, power
of 2 for Sobol).

---

## Fitting and publishing the emulator

The final model is trained **without early stopping** (`scripts/run_dm_eval.py`). The val
project is used only to measure val error, not to select a checkpoint.

The released emulator is `FeatureNet_L3_H512` (3 hidden blocks of width 512), trained for
50000 steps at learning rate 3e-4 with a cosine schedule.

The scripts below read your own WandB projects. To refit from the published parquets, use
[`bolt_data/ablation`](../ablation/README.md).

```bash
# fit with the recipe above: k-fold CV, final model, val error, dense grid
python scripts/run_dm_eval.py qwen4b

# push to your own Hub repo (bolt pins the --tag via hf_revision)
model=bolt_data/data_mixture/out_qwen4b/dm_nn_model_FeatureNet_L3_H512_run<N>
python -m bolt_data.common.push_to_hf_hub \
    $model.pt \
    <hf-user>/dm_qwen4b_emulator \
    --csv_path ${model}_standardize.csv \
    --tag vX.Y.Z
```

The fit names the checkpoint `…_run<N>.pt`, where `<N>` is the observation count, so check
`out_qwen4b/` for the filename. Add `--dry_run` to `push_to_hf_hub` to print what would be
uploaded and exit.

The noise model is pushed with a different script. See
[the noise model](#heteroscedastic-noise-model).

### Optimal value used by `bolt`

The `_optimal_value` / `_optimizers` constants of the single-objective problems in `bolt`
(`DMCurriculum`, `DMCurriculumHet`) are derived from the published emulator by
`find_optimal` in [`bolt-experiments`](https://github.com/chewwt/bolt-experiments), which
searches each problem as `bolt` defines it (`dm_curriculum`,
`dm_curriculum_heteroscedastic`):

```bash
python -m bolt_exp.analysis.find_optimal --problem dm_curriculum
```

### Multi-objective reference point

The `_ref_point` and `_max_hv` constants of `DMCurriculumMO` in `bolt` come from
`calc_hv_ref`. It takes the emulator's dense grid predictions and sets the reference point
below each objective's minimum by 10% of that objective's range. The released values are
`[0.38854, 0.32387, 0.74238]` for `(if, math, code)`, with max hypervolume 0.0026072.

```bash
python -m bolt_data.data_mixture.calc_hv_ref --model_name FeatureNet_L3_H512_run<N>
```

It needs the dense grid that `scripts/run_dm_eval.py` writes, so fit the emulator first. It
also writes the Pareto front to `pareto_front.csv`.

---

## Publishing the training data

Save each split from WandB to a parquet, then push both to a HF dataset repo:

```bash
# train split <- the main eval project
python -m bolt_data.data_mixture.save_data_parquet \
    --save_path bolt_data/data_mixture/out_qwen4b \
    --wandb_eval_proj bolt_dm_qwen4b_eval

# test split <- the val project
python -m bolt_data.data_mixture.save_data_parquet \
    --save_path bolt_data/data_mixture/out_val_sobol_qwen4b \
    --wandb_eval_proj bolt_dm_val_qwen4b_eval

# push both splits
python -m bolt_data.common.push_data_parquet \
    bolt_data/data_mixture/out_qwen4b/data.parquet \
    <hf-user>/dm_qwen4b_data \
    --test_parquet_path bolt_data/data_mixture/out_val_sobol_qwen4b/data.parquet \
    --tag vX.Y.Z
```

The splits are uploaded as `train.parquet` and `test.parquet`. Add `--dry_run` to print
what would be uploaded and exit. Before pushing, check that the train parquet gives
the per-objective `y_mean` / `y_std` in the emulator's `_standardize.csv`. If it doesn't, the data
and the model are out of sync.

---

## Released emulator

| Emulator | Architecture / recipe | Observations | Objective | Test R² | Train R² | Test RMSE | Train RMSE | Test Spearman | Train Spearman |
|---|---|---|---|---|---|---|---|---|---|
| `chewwt/dm_qwen4b_emulator` (Qwen3-4B-Base) | `FeatureNet_L3_H512`, lr 3e-4, 50000 steps, cosine | 5931 | IFEval | 0.643 | 0.713 | 0.0139 | 0.0129 | 0.762 | 0.776 |
| | | | MATH-500 | 0.664 | 0.642 | 0.0319 | 0.0317 | 0.835 | 0.819 |
| | | | MBPP+ | 0.638 | 0.670 | 0.0096 | 0.0091 | 0.761 | 0.793 |

The architecture was chosen with the depth × width sweep in
[`bolt_data/ablation`](../ablation/README.md). The test set is the held-out Sobol val
project (n=788). Train columns are in-sample, for reference only.

---

## Heteroscedastic noise model

Released as `chewwt/dm_qwen4b_noise_emulator`. It predicts the standard deviation of the
MATH-500 score from the six mixture proportions, using Laplacian kernel ridge regression. It
is fit on repeated real evaluations: about 100 configs with 5 seeds each, in the WandB
project `bolt_dm_qwen4b_samples_eval`.

```bash
# 1. choose configs to repeat and queue them in out_qwen4b_samples/comms/,
#    then run the training and eval processes until all samples finish
python -m bolt_data.data_mixture.setup_samples

# 2. pull the samples and summarize the per-config std (writes to results/)
python -m bolt_data.data_mixture.fit_noise_std
python -m bolt_data.data_mixture.plot_noise_hist

# 3. compare ridge, kernel ridge and GP models by 10-fold CV (writes to results/),
#    then fit the released model (writes to out_qwen4b_samples/)
python -m bolt_data.data_mixture.fit_noise_model_sweep
python -m bolt_data.data_mixture.fit_noise_model

# 4. push to your own Hub repo
python -m bolt_data.data_mixture.push_noise_model \
    bolt_data/data_mixture/out_qwen4b_samples/noise_model.safetensors \
    <hf-user>/dm_qwen4b_noise_emulator \
    --tag vX.Y.Z
```
