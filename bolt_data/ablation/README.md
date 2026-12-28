# Emulator ablations

Three ablations of the `bolt` emulators, each scored on the task's held-out set:

| ablation | run | table | per-seed numbers |
|---|---|---|---|
| MLP depth × width sweep | `run_grid.sh` | `summarize_grid.py` | `results/grid/<task>/metrics.csv` |
| Emulator model families | `run_families.sh` | `summarize_families.py` | `results/families/metrics.csv` |
| Fidelity inputs (HPO) | `run_fidelity.sh` | `summarize_fidelity.py` | `results/fidelity/metrics.csv` |

Tasks: `hpo_qwen4b` (7,970 train / 819 held-out points), `hpo_qwen8b` (8,513 / 785), `dm_qwen4b` (5,931 / 788).

Metrics:

- **R²** and Spearman **ρ** over the held-out set
- **ρ25**: Spearman over the top quartile of the true objective
- **ρmt** (HPO only): Spearman over the held-out points within 95% of the full 9.1M-token budget

For DMO each metric is the unweighted mean over the three objectives (IFEval, MATH-500, MBPP+).

## Setup

The ablations read local `data.parquet` snapshots, which are not part of this repository. Download them from the HuggingFace dataset repos (`train.parquet` → `out_*/data.parquet`, `test.parquet` → `out_val_*/data.parquet`), or export them from WandB with each task's `save_data_parquet.py`:

| task | HF dataset | train / held-out parquet |
|---|---|---|
| `hpo_qwen4b` | `chewwt/hpo_qwen4b_data` | `bolt_data/hyperparam_opt/out_qwen4b/data.parquet`, `bolt_data/hyperparam_opt/out_val_lhc_qwen4b/data.parquet` |
| `hpo_qwen8b` | `chewwt/hpo_qwen8b_data` | `bolt_data/hyperparam_opt/out_qwen8b/data.parquet`, `bolt_data/hyperparam_opt/out_val_lhc_qwen8b/data.parquet` |
| `dm_qwen4b` | `chewwt/dm_qwen4b_data` | `bolt_data/data_mixture/out_qwen4b/data.parquet`, `bolt_data/data_mixture/out_val_sobol_qwen4b/data.parquet` |

`python -m bolt_data.ablation.data` checks that all three load and prints the number of rows and input columns in each split. Run everything from the repo root.

The run scripts save per-point predictions to `<results dir>/preds/` (git-ignored) and print their table. Re-running skips fits whose predictions are already saved. Each `summarize_*.py` recomputes `metrics.csv` from `preds/`. Without `preds/` it prints the table from the committed `metrics.csv`, so the tables below can be reprinted without the data:

```bash
python -m bolt_data.ablation.summarize_grid --task hpo_qwen4b
python -m bolt_data.ablation.summarize_families
python -m bolt_data.ablation.summarize_fidelity
```

## MLP depth × width sweep

```bash
bash bolt_data/ablation/run_grid.sh                    # all three tasks
TASKS=hpo_qwen4b bash bolt_data/ablation/run_grid.sh
```

Depth 2–5 × width 256 / 512 / 1024 (12 cells for HPO, and 11 for DMO, which stops at 5 × 512), five seeds each, all trained with the task's recipe:

| task | selected MLP | steps | learning rate | schedule |
|---|---|---|---|---|
| `hpo_qwen4b` | 3 × 1024 | 4,000 | 1e-4 | cosine |
| `hpo_qwen8b` | 3 × 1024 | 20,000 | 1e-4 | constant |
| `dm_qwen4b` | 3 × 512 | 50,000 | 3e-4 | cosine |

Mean ± sd over 5 seeds. The selected cell is in bold.

**HPO, Qwen3-4B**

| Depth | Width | R² | ρ | ρ25 | ρmt |
|---|---|---|---|---|---|
| 2 | 256 | 0.785 ± 0.021 | 0.898 ± 0.009 | 0.538 ± 0.035 | 0.934 ± 0.016 |
| 2 | 512 | 0.803 ± 0.012 | 0.904 ± 0.002 | 0.634 ± 0.016 | 0.933 ± 0.016 |
| 2 | 1024 | 0.802 ± 0.009 | 0.908 ± 0.004 | 0.660 ± 0.006 | 0.938 ± 0.012 |
| 3 | 256 | 0.812 ± 0.015 | 0.902 ± 0.004 | 0.555 ± 0.008 | 0.926 ± 0.027 |
| 3 | 512 | 0.821 ± 0.016 | 0.905 ± 0.003 | 0.618 ± 0.017 | 0.928 ± 0.007 |
| **3** | **1024** | **0.835 ± 0.007** | **0.908 ± 0.004** | **0.634 ± 0.006** | **0.940 ± 0.009** |
| 4 | 256 | 0.814 ± 0.011 | 0.904 ± 0.007 | 0.544 ± 0.043 | 0.928 ± 0.035 |
| 4 | 512 | 0.820 ± 0.011 | 0.906 ± 0.006 | 0.611 ± 0.028 | 0.936 ± 0.009 |
| 4 | 1024 | 0.841 ± 0.008 | 0.908 ± 0.004 | 0.631 ± 0.011 | 0.935 ± 0.005 |
| 5 | 256 | 0.799 ± 0.009 | 0.899 ± 0.012 | 0.533 ± 0.032 | 0.932 ± 0.031 |
| 5 | 512 | 0.817 ± 0.010 | 0.907 ± 0.003 | 0.593 ± 0.034 | 0.939 ± 0.007 |
| 5 | 1024 | 0.836 ± 0.005 | 0.909 ± 0.002 | 0.604 ± 0.026 | 0.935 ± 0.004 |

**HPO, Qwen3-8B**

| Depth | Width | R² | ρ | ρ25 | ρmt |
|---|---|---|---|---|---|
| 2 | 256 | 0.914 ± 0.015 | 0.933 ± 0.006 | 0.772 ± 0.024 | 0.881 ± 0.018 |
| 2 | 512 | 0.916 ± 0.012 | 0.941 ± 0.007 | 0.810 ± 0.024 | 0.885 ± 0.005 |
| 2 | 1024 | 0.912 ± 0.014 | 0.944 ± 0.003 | 0.808 ± 0.012 | 0.887 ± 0.004 |
| 3 | 256 | 0.911 ± 0.024 | 0.934 ± 0.009 | 0.762 ± 0.037 | 0.873 ± 0.018 |
| 3 | 512 | 0.920 ± 0.010 | 0.940 ± 0.007 | 0.781 ± 0.014 | 0.881 ± 0.009 |
| **3** | **1024** | **0.927 ± 0.006** | **0.946 ± 0.005** | **0.804 ± 0.030** | **0.893 ± 0.009** |
| 4 | 256 | 0.911 ± 0.017 | 0.937 ± 0.008 | 0.732 ± 0.044 | 0.883 ± 0.029 |
| 4 | 512 | 0.920 ± 0.012 | 0.939 ± 0.007 | 0.774 ± 0.038 | 0.893 ± 0.013 |
| 4 | 1024 | 0.926 ± 0.007 | 0.942 ± 0.007 | 0.789 ± 0.016 | 0.884 ± 0.008 |
| 5 | 256 | 0.905 ± 0.005 | 0.935 ± 0.007 | 0.709 ± 0.048 | 0.876 ± 0.011 |
| 5 | 512 | 0.920 ± 0.010 | 0.938 ± 0.007 | 0.777 ± 0.033 | 0.876 ± 0.010 |
| 5 | 1024 | 0.924 ± 0.009 | 0.941 ± 0.008 | 0.767 ± 0.031 | 0.888 ± 0.008 |

**DMO, Qwen3-4B**

| Depth | Width | R² | ρ | ρ25 |
|---|---|---|---|---|
| 2 | 256 | 0.644 ± 0.001 | 0.785 ± 0.001 | 0.446 ± 0.002 |
| 2 | 512 | 0.646 ± 0.001 | 0.786 ± 0.000 | 0.447 ± 0.003 |
| 2 | 1024 | 0.646 ± 0.000 | 0.786 ± 0.000 | 0.446 ± 0.001 |
| 3 | 256 | 0.645 ± 0.001 | 0.784 ± 0.001 | 0.446 ± 0.003 |
| **3** | **512** | **0.647 ± 0.001** | **0.786 ± 0.000** | **0.448 ± 0.003** |
| 3 | 1024 | 0.647 ± 0.001 | 0.785 ± 0.000 | 0.444 ± 0.001 |
| 4 | 256 | 0.642 ± 0.001 | 0.782 ± 0.001 | 0.441 ± 0.003 |
| 4 | 512 | 0.647 ± 0.001 | 0.785 ± 0.000 | 0.445 ± 0.000 |
| 4 | 1024 | 0.647 ± 0.001 | 0.785 ± 0.000 | 0.444 ± 0.003 |
| 5 | 256 | 0.639 ± 0.000 | 0.781 ± 0.001 | 0.439 ± 0.002 |
| 5 | 512 | 0.645 ± 0.000 | 0.784 ± 0.000 | 0.442 ± 0.004 |

## Emulator model families

```bash
bash bolt_data/ablation/run_families.sh                # GPs on cuda
GP_DEVICE=cpu bash bolt_data/ablation/run_families.sh
```

Every model is fit on the same training split and features (one-hot categoricals, inputs in [0, 1]) as the MLP. The MLP row is the selected cell of the sweep above, read from `results/grid/`, not refit.

| config | model |
|---|---|
| `Ridge-Linear`, `Ridge-Quadratic` | ridge, alpha = 1, on degree-1 / degree-2 polynomial features |
| `KRR-RBF`, `KRR-Laplacian` | kernel ridge, alpha ∈ {0.001, 0.01, 0.1, 1} × gamma ∈ {0.1, 0.5, 1, 2, 5, 10, 20}, picked by 5-fold CV R² on the training split |
| `GP-RBF`, `GP-Matern52` | exact BoTorch `SingleTaskGP` with ARD, default priors, fit on all training points (`bolt_data/common/botorch_gp.py`) |
| `RandomForest`, `HistGradientBoosting` | scikit-learn: 500 trees with min leaf 2, and 500 boosting iterations |
| `ScalingLaw-Linear`, `ScalingLaw-Quadratic` (HPO) | `acc(x, D) = a(φ(x)) − A(φ(x)) · D^(−α(φ(x)))`, `D` = training tokens in millions. `a`, `log A`, `log α` are linear in `φ(x)`, with `α` a shared constant in the quadratic version |
| `MixingLaw-Linear`, `MixingLaw-Quadratic` (DMO) | `acc(x) = c + k · exp(t · φ(x))` per objective |

`φ(x)` is the input encoding (linear) or its degree-2 polynomial features (quadratic). Ridge, kernel ridge, GPs and the laws are deterministic given the data and are fit once. The tree models and the MLP report mean ± sd over 5 seeds.

| Model | R² | ρ | ρ25 | ρmt |
|---|---|---|---|---|
| *HPO, Qwen3-4B* | | | | |
| MLP (selected, 3×1024) | 0.835 ± 0.007 | 0.908 ± 0.004 | 0.634 ± 0.006 | 0.940 ± 0.009 |
| Ridge (linear) | 0.319 | 0.766 | 0.463 | 0.791 |
| Ridge (quadratic) | 0.714 | 0.847 | 0.392 | 0.874 |
| Kernel ridge (RBF) | 0.517 | 0.913 | 0.573 | 0.899 |
| Kernel ridge (Laplacian) | 0.684 | 0.909 | 0.713 | 0.836 |
| GP (RBF, ARD) | 0.791 | 0.884 | 0.594 | 0.808 |
| GP (Matérn-5/2, ARD) | 0.807 | 0.895 | 0.622 | 0.806 |
| Random forest | 0.591 ± 0.007 | 0.900 ± 0.002 | 0.622 ± 0.010 | 0.807 ± 0.018 |
| Gradient boosting | 0.559 ± 0.000 | 0.901 ± 0.000 | 0.635 ± 0.000 | 0.854 ± 0.000 |
| Scaling law (linear φ) | 0.801 | 0.909 | 0.592 | 0.932 |
| Scaling law (quadratic φ) | 0.754 | 0.869 | 0.644 | 0.844 |
| *HPO, Qwen3-8B* | | | | |
| MLP (selected, 3×1024) | 0.927 ± 0.006 | 0.946 ± 0.005 | 0.804 ± 0.030 | 0.893 ± 0.009 |
| Ridge (linear) | 0.518 | 0.797 | 0.668 | 0.809 |
| Ridge (quadratic) | 0.769 | 0.900 | 0.627 | 0.890 |
| Kernel ridge (RBF) | 0.796 | 0.941 | 0.716 | 0.927 |
| Kernel ridge (Laplacian) | 0.904 | 0.936 | 0.817 | 0.913 |
| GP (RBF, ARD) | 0.933 | 0.947 | 0.804 | 0.924 |
| GP (Matérn-5/2, ARD) | 0.940 | 0.958 | 0.830 | 0.958 |
| Random forest | 0.834 ± 0.005 | 0.913 ± 0.005 | 0.726 ± 0.007 | 0.928 ± 0.001 |
| Gradient boosting | 0.868 ± 0.000 | 0.943 ± 0.000 | 0.727 ± 0.000 | 0.952 ± 0.000 |
| Scaling law (linear φ) | 0.821 | 0.912 | 0.762 | 0.911 |
| Scaling law (quadratic φ) | 0.828 | 0.931 | 0.712 | 0.949 |
| *DMO, Qwen3-4B* | | | | |
| MLP (selected, 3×512) | 0.647 ± 0.001 | 0.786 ± 0.000 | 0.448 ± 0.003 | -- |
| Ridge (linear) | 0.417 | 0.671 | 0.215 | -- |
| Ridge (quadratic) | 0.538 | 0.728 | 0.265 | -- |
| Kernel ridge (RBF) | 0.637 | 0.780 | 0.423 | -- |
| Kernel ridge (Laplacian) | 0.635 | 0.779 | 0.413 | -- |
| GP (RBF, ARD) | 0.639 | 0.781 | 0.428 | -- |
| GP (Matérn-5/2, ARD) | 0.639 | 0.782 | 0.429 | -- |
| Random forest | 0.628 ± 0.000 | 0.770 ± 0.000 | 0.398 ± 0.001 | -- |
| Gradient boosting | 0.586 ± 0.000 | 0.744 ± 0.000 | 0.359 ± 0.000 | -- |
| Mixing law (linear φ) | 0.461 | 0.667 | 0.198 | -- |
| Mixing law (quadratic φ) | 0.570 | 0.732 | 0.288 | -- |

### Exporting a model family as an emulator

`export_emulator.py` fits one of the configs above and writes it in the directory layout `bolt` loads emulators from, so that `bolt-experiments` can run BO methods against it:

```bash
python -m bolt_data.ablation.export_emulator --task hpo_qwen8b --config GP-Matern52 \
    --out staged/hpo_qwen8b_gp_matern52 --gp_device cuda
```

## Fidelity inputs (HPO)

```bash
bash bolt_data/ablation/run_fidelity.sh
```

Three ways to train the HPO emulator, all with the 3 × 1024 MLP:

1. **No fidelity input**: one emulator per model size, trained on full-token-budget rows only with the token input dropped, at that size's recipe.
2. **Token input, per size (ours)**: one emulator per model size, trained on every checkpoint with the training-token count as an input. This is the selected cell of the sweep above, read from `results/grid/<task>/preds/`, not refit (run `run_grid.sh` for `hpo_qwen4b` and `hpo_qwen8b` first).
3. **Token + model-size inputs, shared**: one emulator trained on the checkpoints of both model sizes with an extra model-size input, at the 8B recipe, scored on each size separately.

*All checkpoints* covers every held-out point. *Final checkpoint* covers the last checkpoint of each of the 15 held-out runs per model size that reach the full token budget. An emulator without a token input can only be scored at the full budget. Mean over 5 seeds.

| Task | Training setup | R² ↑ (all) | ρ ↑ (all) | ρ25 ↑ (all) | R² ↑ (final) | ρ ↑ (final) | RMSE ↓ (final) |
|---|---|---:|---:|---:|---:|---:|---:|
| HPO-4B | (1) No fidelity input | -- | -- | -- | 0.589 | 0.876 | 0.0435 |
| HPO-4B | (2) Token input: per size (ours) | 0.835 | 0.908 | 0.634 | 0.687 | 0.947 | 0.0379 |
| HPO-4B | (3) Token + model-size: shared | 0.812 | 0.914 | 0.694 | 0.574 | 0.896 | 0.0443 |
| HPO-8B | (1) No fidelity input | -- | -- | -- | 0.780 | 0.822 | 0.0340 |
| HPO-8B | (2) Token input: per size (ours) | 0.927 | 0.946 | 0.804 | 0.891 | 0.910 | 0.0239 |
| HPO-8B | (3) Token + model-size: shared | 0.933 | 0.947 | 0.801 | 0.925 | 0.919 | 0.0198 |
