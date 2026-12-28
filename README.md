# Bolt Data

Generates the training data and surrogate models behind our [paper](https://arxiv.org/abs/2605.17000) (ICLR 2027) and [`bolt`](https://github.com/chewwt/bolt), a benchmark suite for Bayesian optimization of expensive LLM tasks.

Related repos:

- [`bolt`](https://github.com/chewwt/bolt) — the benchmark suite (surrogate-backed problems)
- [`bolt-experiments`](https://github.com/chewwt/bolt-experiments) — experiment runners, results, and plotting scripts reproducing the paper

How each task's data is produced:

- **HPO and Data Mixture**: a data-collection loop proposes configs, runs the real LLM fine-tuning and evaluation for each, and records the score. Most configs are drawn at random, with max-score and max-uncertainty strategies also available.
- **Prompt Optimization**: every prompt in a pre-generated corpus is scored.
- **PCO**: external parallelism sweeps are packaged into tabular datasets.

The resulting emulators and datasets are published to the HuggingFace Hub ([`Glow-AI/bolt`](https://huggingface.co/collections/Glow-AI/bolt)), and `bolt` derives several optimization problems from each.

---

## Tasks

### Hyperparameter Optimization (HPO)
Fine-tunes Qwen3-4B / Qwen3-8B on math data with LoRA, searching over training hyperparameters. Every saved checkpoint is scored on MATH-500 (`hendrycks_math500_5`).

**Search space** (`bolt_data/hyperparam_opt/params.yaml`): `learning_rate`, `per_device_train_batch_size`, `lora_r`, `lora_alpha`, `lora_dropout`, `lora_layers`, `lora_target_modules`.

**`bolt` problems:** `HPO`, `HPOMultiFidelityToken`, `HPOMultiFidelityModel`, `HPOMultiFidelity2D`.

→ [`bolt_data/hyperparam_opt/README.md`](bolt_data/hyperparam_opt/README.md)

### Data Mixture Optimization
Searches over the mixing ratios of instruction-following, math and code data across two token-range buckets, scored on IFEval, MATH-500 (`minerva_math500`) and MBPP+.

**Search space** (`bolt_data/data_mixture/params.yaml`): `if_prop1`, `math_prop1`, `code_prop1` and `if_prop2`, `math_prop2`, `code_prop2` — one triple per token-range bucket (0–5M and 5M–10M tokens, curriculum).

**`bolt` problems:** `DMCurriculum`, `DMCurriculumMO`, `DMCurriculumHet`.

→ [`bolt_data/data_mixture/README.md`](bolt_data/data_mixture/README.md)

### Prompt Optimization
Scores a pre-generated corpus of prompts, each a point in sentence-embedding space. The objective is `minerva_math500` accuracy on Qwen3-14B.

**`bolt` problems:** `PO128`, `PO256`, `PO512`, `PO768`, one per embedding dimension.

→ [`bolt_data/prompt_opt/README.md`](bolt_data/prompt_opt/README.md)

### Parallelism Configuration Optimization (PCO)
Chooses how to parallelize LLM pre-training across a fixed GPU cluster, maximizing throughput subject to fitting in GPU memory. Nothing is generated or evaluated here: sweeps from an external cluster arrive as CSVs and are validated and exported as tabular datasets. Infeasible configurations run out of memory and give no throughput, which makes feasibility a black-box constraint.

**Search space** (`bolt_data/parallel_config/data/*.csv`): 8 parameters — `log2_dp_size`, `log2_tp_size`, `log2_pp_size`, `log2_cp_size` (replaced by `log2_grad_accum_steps` in `pco16`), `log2_sp_size`, `log2_dp_bucket_size_mb`, `zero_stage`, `log2_num_model_chunks`.

**`bolt` problems:** `PCO16`, `PCO32`, `PCO64`, one per cluster size.

→ [`bolt_data/parallel_config/README.md`](bolt_data/parallel_config/README.md)

---

## Layout

```
bolt_data/
  common/          shared trainer, sampling, WandB helpers, HF Hub push scripts
  dataset/         dataset construction, mixing, preprocessing, prompts
  optimize/        optimizer hierarchy (neural surrogate, random, max-pred)
  hyperparam_opt/  HPO task
  data_mixture/    data mixture task
  prompt_opt/      discrete prompt search task
  parallel_config/ parallelism configuration task (tabular, from external sweeps)
  ablation/        emulator architecture, model-family, and fidelity-input ablations
scripts/           per-task data-collection wrappers (collect_*.sh) and emulator fit/eval pipelines (run_*_eval.py)
lm_eval_tasks/     custom lm-eval task configs (not in upstream lm-eval)
```

All modules run as Python packages from the repo root, e.g.:

```bash
python -m bolt_data.hyperparam_opt.function_learner --help
```

---

## Dependencies

Requires Python 3.11–3.13. A **CUDA GPU** with the CUDA toolkit (`nvcc`) is required for data collection, fine-tuning, and evaluation. For CPU-only tasks (`parallel_config`, and `ablation` with `GP_DEVICE=cpu`), install `pip install torch pandas scikit-learn gpytorch botorch pyyaml pyarrow`.

Install torch and the build tools first, then the rest with build isolation off:

```bash
pip install torch==2.9.1 psutil ninja wheel packaging
pip install -r requirements.txt --no-build-isolation
```

`flash-attn` has no prebuilt wheel for torch 2.9, so it compiles against the torch already
installed, which must be the version `vllm==0.14.1` requires (2.9.1). The build takes about
20 minutes with 16 jobs. A plain `pip install -r requirements.txt` on a clean environment
fails with `ModuleNotFoundError: No module named 'torch'`.

### WandB

HPO and Data Mixture coordinate their three processes through WandB (Prompt Optimization
and PCO do not use it), so before running them:

```bash
wandb login
export WANDB_ENTITY=your-entity   # or set `entity` in ~/.config/wandb/settings
```

Project names are passed as bare strings (`--wandb_train_proj bolt_hpo_qwen4b`), resolved
against your default entity, and created on first write.

HPO evaluation also needs the custom lm-eval task in [`lm_eval_tasks/`](lm_eval_tasks/)
installed. See that directory's README.

### Hugging Face access

The datasets (`nvidia/OpenMathInstruct-2`, the three `allenai/tulu-3-sft-personas-*` splits,
`HuggingFaceH4/MATH-500`) and the Qwen3 base models are ungated. `google/embeddinggemma-300m`,
used by prompt optimization's `embed_prompts.py`, is gated: request access on its model page
and run `huggingface-cli login`.

---

## Shared Architecture

- **Surrogate**: `NeuralOptimizer`, an MLP (LayerNorm, ReLU, optional dropout 0.3) with smoothed one-hot encoding for categoricals. `FeatureNet_L{n}_H{d}` sets depth and width, and bare `FeatureNet` is 2 × 256.
- **Trainer**: `LoraTrainer`, a HuggingFace Trainer with PEFT LoRA, Flash Attention 2, bfloat16 and Liger kernel fusion.
- **Key deps**: `botorch==0.16.1`, `vllm==0.14.1`, `lm_eval==0.4.10`, `wandb==0.23.0`.
