#!/usr/bin/env python3
"""
Fit the released heteroscedastic noise model for the data-mixture task.

Pulls the multi-seed eval runs from bolt_dm_qwen4b_samples_eval (about 100
configs x 5 seeds), computes the per-config std of each objective across seeds,
and fits kernel ridge regression from the six mixture proportions to std_math.
The hyperparameters are fixed in BEST_KERNEL_RIDGE_PARAMS, chosen with
fit_noise_model_sweep.py.

Outputs (all in --out_dir):
  wandb_samples_eval.csv    one row per WandB run
  noise_targets.csv         one row per config, with std targets, plus the
                            whole-set pooled / mean / median of each metric's
                            per-config std (constant down the file)
  noise_model.safetensors   the fitted model as a KernelRegressionModel
  noise_model_config.json   kernel, gamma, n_train, n_features
  noise_scatter.png, pred_vs_actual.png   diagnostic plots

Usage (from repo root):
  python -m bolt_data.data_mixture.fit_noise_model
  python -m bolt_data.data_mixture.fit_noise_model --force_csv
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
import torch

from ..common.wandb_utils import get_runs
from ..common.botorch_gp import BotorchGPWrapper as _BotorchGPWrapper

WANDB_PROJ = "bolt_dm_qwen4b_samples_eval"
OUT_DIR = "bolt_data/data_mixture/out_qwen4b_samples"

PROP_KEYS = [
    "if_prop1",
    "math_prop1",
    "code_prop1",
    "if_prop2",
    "math_prop2",
    "code_prop2",
]
METRIC_KEYS = {
    "ifeval": "eval/ifeval/accuracy/mean",
    "math": "eval/minerva_math500/accuracy/mean",
    "code": "eval/mbpp_plus_instruct/accuracy/mean",
}
STDERR_KEYS = {
#     "ifeval_stderr": "eval/ifeval/accuracy/stderr",
    "math_stderr": "eval/minerva_math500/accuracy/stderr",
    "code_stderr": "eval/mbpp_plus_instruct/accuracy/stderr",
}

# run name format: run_{config_idx}_sample{seed}
_RUN_RE = re.compile(r"^run_(\d+)_sample(\d+)$")

NOISE_FEATURES = ["if_prop1", "math_prop1", "math_prop2"]

# Best kernel-ridge hyperparameters, selected via fit_noise_model_sweep.py's
# repeated pooled 10-fold CV over the props6 grid (results/noise_model_cv_summary.csv):
# laplacian kernel, alpha=1.0, gamma=0.5 -- CV R^2=0.298, the best non-overfit
# kernel-ridge config (train R^2=0.611, a sane train/CV gap vs. e.g. a0.1_g0.5's
# train R^2=0.927 for barely more CV R^2).
BEST_KERNEL_RIDGE_PARAMS = {"kernel": "laplacian", "alpha": 1.0, "gamma": 0.5}


# ---------------------------------------------------------------------------
# Step 1: WandB → CSV
# ---------------------------------------------------------------------------

def fetch_wandb_to_csv(wandb_proj: str, csv_path: Path) -> pd.DataFrame:
    print(f"Fetching runs from {wandb_proj} ...")
    runs = get_runs(wandb_proj)

    rows = []
    n_skip = 0
    for run in runs:
        m = _RUN_RE.match(run.name)
        if m is None:
            n_skip += 1
            continue

        config_idx = int(m.group(1))
        seed = int(m.group(2))

        # require all prop keys in config
        if not all(k in run.config for k in PROP_KEYS):
            n_skip += 1
            continue

        # require all primary eval metrics in summary
        if not all(run.summary.get(v) is not None for v in METRIC_KEYS.values()):
            n_skip += 1
            continue

        row = {
            "run_name": run.name,
            "config_idx": config_idx,
            "seed": seed,
        }
        for k in PROP_KEYS:
            row[k] = float(run.config[k])
        for alias, key in METRIC_KEYS.items():
            row[alias] = float(run.summary[key])
        for alias, key in STDERR_KEYS.items():
            val = run.summary.get(key)
            row[alias] = float(val) if val is not None else float("nan")
        row["avg"] = sum(row[m] for m in METRIC_KEYS) / len(METRIC_KEYS)

        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values(["config_idx", "seed"]).reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(df)} rows → {csv_path}  (skipped {n_skip})")
    return df


# ---------------------------------------------------------------------------
# Step 2: per-config noise targets
# ---------------------------------------------------------------------------

def compute_noise_targets(df: pd.DataFrame, targets_path: Path) -> pd.DataFrame:
    metrics = list(METRIC_KEYS.keys())

    def agg(g):
        row = {}
        for k in PROP_KEYS:
            row[k] = g[k].iloc[0]   # same for all seeds in group
        row["n_seeds"] = len(g)
        for m in metrics:
            row[f"mean_{m}"] = g[m].mean()
            row[f"std_{m}"] = g[m].std(ddof=1)
        row["mean_avg"] = g["avg"].mean()
        row["std_avg"] = g["avg"].std(ddof=1)
        return pd.Series(row)

    noise_df = (
        df.groupby("config_idx")
        .apply(agg)
        .reset_index()
    )
    # drop configs with fewer than 2 seeds (std undefined)
    before = len(noise_df)
    noise_df = noise_df[noise_df["n_seeds"] >= 2].reset_index(drop=True)
    if len(noise_df) < before:
        print(f"  Dropped {before - len(noise_df)} configs with < 2 seeds")

    # Whole-set summaries of each metric's per-config std, carried as constant
    # columns so the table stands alone. pooled_std is the RMS of the per-config
    # stds (dof-weighted), so the few unstable configs dominate it; mean/median
    # say what a typical config looks like, and the gap is the heteroscedasticity
    # this script then models.
    for m in metrics + ["avg"]:
        col = noise_df[f"std_{m}"].dropna()
        n = noise_df["n_seeds"] - 1
        noise_df[f"pooled_std_{m}"] = float(
            np.sqrt((n * noise_df[f"std_{m}"] ** 2).sum() / n.sum())
        )
        noise_df[f"mean_std_{m}"] = float(col.mean())
        noise_df[f"median_std_{m}"] = float(col.median())

    noise_df.to_csv(targets_path, index=False)
    print(f"Saved {len(noise_df)} noise targets → {targets_path}")
    for m in metrics + ["avg"]:
        print(
            f"  {m:>7}: pooled_std {noise_df[f'pooled_std_{m}'].iloc[0]:.4f}  "
            f"mean_std {noise_df[f'mean_std_{m}'].iloc[0]:.4f}  "
            f"median_std {noise_df[f'median_std_{m}'].iloc[0]:.4f}"
        )
    return noise_df


# ---------------------------------------------------------------------------
# Step 3: fit linear noise model for math
# ---------------------------------------------------------------------------

def fit_noise_model(noise_df: pd.DataFrame) -> None:
    X = noise_df[PROP_KEYS].values.astype(float)
    y = noise_df["std_math"].values.astype(float)

    # Fixed hyperparameters (see BEST_KERNEL_RIDGE_PARAMS docstring above) --
    # chosen via the repeated pooled-CV sweep in fit_noise_model_sweep.py rather
    # than a GridSearchCV re-run here, since a single 5-fold split is noisier
    # than that repeated protocol (see results/noise_model_cv_summary.csv).
    model = KernelRidge(**BEST_KERNEL_RIDGE_PARAMS)
    model.fit(X, y)
    sigma_pred = model.predict(X)

    print(f"\n=== Kernel ridge regression noise model (features: {PROP_KEYS}) ===")
    print(f"  Params      : {BEST_KERNEL_RIDGE_PARAMS}")

    # --- stats ---
    print("\n--- Empirical std_math stats ---")
    print(f"  mean={y.mean():.4f}  std={y.std():.4f}  min={y.min():.4f}  max={y.max():.4f}")
    print(f"  median={np.median(y):.4f}  p25={np.percentile(y,25):.4f}  p75={np.percentile(y,75):.4f}")

    ss_res = np.sum((y - sigma_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    train_r2 = 1 - ss_res / ss_tot
    rmse = np.sqrt(ss_res / len(y))
    pearson = float(np.corrcoef(sigma_pred, y)[0, 1])
    spearman, _ = spearmanr(sigma_pred, y)
    print(f"\n--- In-sample fit (train) ---")
    print(f"  R²={train_r2:.4f}  RMSE={rmse:.4f}  Pearson={pearson:.4f}  Spearman={spearman:.4f}")

    # --- examples ---
    print("\n--- Example predictions (10 random configs) ---")
    rng = np.random.default_rng(0)
    sample_idx = rng.choice(len(noise_df), size=min(10, len(noise_df)), replace=False)
    header = "  config  " + "  ".join(f"{f:>12}" for f in PROP_KEYS) + f"  {'σ_pred':>8}  {'std_actual':>10}  {'error':>8}"
    print(header)
    for i in sample_idx:
        row = noise_df.iloc[i]
        feat_vals = [row[f] for f in PROP_KEYS]
        s = float(sigma_pred[i])
        actual = float(y[i])
        cfg = int(row["config_idx"])
        vals_str = "  ".join(f"{v:>12.4f}" for v in feat_vals)
        print(f"  {cfg:>6}  {vals_str}  {s:>8.4f}  {actual:>10.4f}  {s-actual:>+8.4f}")

    return model


# _BotorchGPWrapper lives in common/botorch_gp.py.
def fit_gp_noise_model(
    noise_df: pd.DataFrame,
    kernel_kind: str = "rbf",
    features: list[str] = NOISE_FEATURES,
    log_target: bool = False,
    use_known_noise: bool = False,
) -> "_BotorchGPWrapper":
    """botorch SingleTaskGP baseline for std_math, for comparison against kernel ridge.

    kernel_kind: "rbf" (botorch's SingleTaskGP default), "matern1.5", or "matern2.5",
        optionally suffixed with "-iso" (isotropic, non-ARD). No custom priors
        are set -- gpytorch/botorch defaults throughout.
    features: which columns of noise_df to use as GP inputs (e.g. NOISE_FEATURES
        or the full PROP_KEYS).
    log_target: fit log(std_math) instead of std_math (right-skewed target).
    use_known_noise: pass the analytic sampling variance of the std_math
        estimator (std_math^2 / (2*(n_seeds-1))) as train_Yvar instead of
        letting the GP learn a homoscedastic noise level.
    """
    X = noise_df[features].values.astype(float)
    y = noise_df["std_math"].values.astype(float)
    n_seeds = noise_df["n_seeds"].values.astype(float)
    y_var_all = y ** 2 / (2 * (n_seeds - 1)) if use_known_noise else None
    bounds = torch.tensor(
        [X.min(axis=0), X.max(axis=0)], dtype=torch.float64
    )

    def _make(bounds_):
        return _BotorchGPWrapper(bounds_, kernel_kind, log_target=log_target)

    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    fold_r2 = []
    for train_idx, test_idx in cv.split(X):
        yv = y_var_all[train_idx] if y_var_all is not None else None
        gp = _make(bounds).fit(X[train_idx], y[train_idx], y_var=yv)
        y_pred = gp.predict(X[test_idx])
        y_true = y[test_idx]
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - y_true.mean()) ** 2)
        fold_r2.append(1 - ss_res / ss_tot)
    cv_r2 = float(np.mean(fold_r2))

    gp = _make(bounds).fit(X, y, y_var=y_var_all)
    sigma_pred = gp.predict(X)

    tag = f"{kernel_kind}" + ("+log" if log_target else "") + ("+knownvar" if use_known_noise else "")
    print(f"\n=== GP regression noise model [botorch SingleTaskGP, {tag}] (features: {features}) ===")
    print(f"  Kernel               : {gp.model.covar_module}")
    if not use_known_noise:
        print(f"  Learned noise        : {gp.model.likelihood.noise.item():.4e}")
    print(f"  CV R²                : {cv_r2:.4f}")

    ss_res = np.sum((y - sigma_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    train_r2 = 1 - ss_res / ss_tot
    rmse = np.sqrt(ss_res / len(y))
    pearson = float(np.corrcoef(sigma_pred, y)[0, 1])
    spearman, _ = spearmanr(sigma_pred, y)
    print(f"\n--- In-sample fit (train) ---")
    print(f"  R²={train_r2:.4f}  RMSE={rmse:.4f}  Pearson={pearson:.4f}  Spearman={spearman:.4f}")

    return gp


# ---------------------------------------------------------------------------
# Step 4: single scatter plot — if1 vs math1, color=std_math, size=math2
# ---------------------------------------------------------------------------

def plot_noise_scatter(noise_df: pd.DataFrame, out_dir: Path, model=None) -> None:
    df = noise_df.copy()

    # scale math_prop2 to a visible marker-size range
    s_min, s_max = 20, 300
    m2 = df["math_prop2"].values
    sizes = s_min + (s_max - s_min) * (m2 - m2.min()) / (m2.max() - m2.min() + 1e-9)

    actual = df["std_math"].values
    has_pred = model is not None
    if has_pred:
        predicted = model.predict(df[PROP_KEYS].values.astype(float))

    vmin = actual.min()
    vmax = actual.max()
    if has_pred:
        vmin = min(vmin, predicted.min())
        vmax = max(vmax, predicted.max())
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    ncols = 2 if has_pred else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 6), squeeze=False)

    def _scatter_panel(ax, colors, title):
        sc = ax.scatter(
            df["if_prop1"], df["math_prop1"],
            c=colors, cmap="viridis", norm=norm,
            s=sizes, alpha=0.75, linewidths=0,
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("std_math", fontsize=10)
        for m2_val in [0.0, 0.25, 0.50, 0.75, 1.0]:
            s = s_min + (s_max - s_min) * (m2_val - m2.min()) / (m2.max() - m2.min() + 1e-9)
            ax.scatter([], [], s=s, c="gray", alpha=0.7, label=f"{m2_val:.2f}")
        ax.legend(title="math_prop2", fontsize=8, title_fontsize=8,
                  loc="upper right", framealpha=0.7)
        ax.set_xlabel("if_prop1", fontsize=11)
        ax.set_ylabel("math_prop1", fontsize=11)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(title, fontsize=11)

    _scatter_panel(axes[0, 0], actual, "actual std_math: if_prop1 × math_prop1  (size = math_prop2)")
    if has_pred:
        _scatter_panel(axes[0, 1], predicted, "predicted std_math: if_prop1 × math_prop1  (size = math_prop2)")

    plt.tight_layout()
    out_path = out_dir / "noise_scatter.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved scatter plot → {out_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step 5: predicted vs actual std_math scatter
# ---------------------------------------------------------------------------

def plot_pred_vs_actual(
    noise_df: pd.DataFrame,
    model,
    out_dir: Path,
    model_label: str = "Kernel ridge",
    filename: str = "pred_vs_actual.png",
    features: list[str] = PROP_KEYS,
) -> None:
    X = noise_df[features].values.astype(float)
    y = noise_df["std_math"].values.astype(float)
    y_pred = model.predict(X)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y, y_pred, s=40, alpha=0.75, linewidths=0, color="steelblue")

    lo, hi = min(y.min(), y_pred.min()), max(y.max(), y_pred.max())
    pad = (hi - lo) * 0.05
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1, label="y = x")

    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("actual std_math", fontsize=11)
    ax.set_ylabel("predicted std_math", fontsize=11)
    ax.set_title(f"{model_label}: predicted vs actual std_math", fontsize=11)
    ax.legend(fontsize=9)
    ax.set_aspect("equal")

    plt.tight_layout()
    out_path = out_dir / filename
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved pred vs actual plot → {out_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--wandb_proj",
        default=WANDB_PROJ,
        help="WandB project to pull eval runs from",
    )
    parser.add_argument(
        "--out_dir",
        default=OUT_DIR,
        help="Directory to write CSVs and model files",
    )
    parser.add_argument(
        "--force_csv",
        action="store_true",
        help="Re-download from WandB even if wandb_samples_eval.csv already exists",
    )
    parser.add_argument(
        "--compare_gp",
        action="store_true",
        help="Also fit a GP regression baseline and print/plot it alongside kernel ridge",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "wandb_samples_eval.csv"
    targets_path = out_dir / "noise_targets.csv"

    # Step 1: WandB → CSV
    if csv_path.exists() and not args.force_csv:
        print(f"CSV already exists, loading: {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        df = fetch_wandb_to_csv(args.wandb_proj, csv_path)

    print(f"Loaded {len(df)} runs, {df['config_idx'].nunique()} unique configs")

    # Step 2: noise targets
    noise_df = compute_noise_targets(df, targets_path)

    # Step 3: fit kernel ridge noise model for math
    model = fit_noise_model(noise_df)

    # Step 4: save + verify torch model
    from .noise_model_torch import KernelRegressionModel
    from ..common.model_config import config_path_for
    import json
    import torch
    torch_model = KernelRegressionModel.from_sklearn(model)
    st_path = out_dir / "noise_model.safetensors"
    torch_model.save_safetensors(str(st_path))
    print(f"Saved safetensors → {st_path}")

    cfg_path = config_path_for(st_path)
    cfg_path.write_text(json.dumps(torch_model.config_dict(), indent=2) + "\n")
    print(f"Saved config → {cfg_path}")

    torch_model_loaded = KernelRegressionModel.load_safetensors(str(st_path))
    X = torch.tensor(noise_df[PROP_KEYS].values, dtype=torch.float64)
    sklearn_pred = model.predict(noise_df[PROP_KEYS].values.astype(float))
    torch_pred = torch_model_loaded(X).numpy()
    max_err = float(np.abs(sklearn_pred - torch_pred).max())
    print(f"Max abs error sklearn vs loaded torch model: {max_err:.2e}")
    assert max_err < 1e-10, f"Mismatch too large: {max_err}"
    print("Verification passed.")

    # Step 5: scatter plot
    plot_noise_scatter(noise_df, out_dir, model=model)

    # Step 6: predicted vs actual std_math
    plot_pred_vs_actual(noise_df, model, out_dir)

    # Optional: GP comparison baselines
    if args.compare_gp:
        for feat_name, feats in (("3dim", NOISE_FEATURES), ("6dim", PROP_KEYS)):
            for kind in ("rbf-iso", "matern2.5-iso"):
                for log_target, use_known_noise in (
                    (False, False), (True, False), (False, True), (True, True),
                ):
                    gp_model = fit_gp_noise_model(
                        noise_df, kernel_kind=kind, features=feats,
                        log_target=log_target, use_known_noise=use_known_noise,
                    )
                    tag = kind + ("+log" if log_target else "") + ("+knownvar" if use_known_noise else "")
                    plot_pred_vs_actual(
                        noise_df, gp_model, out_dir,
                        model_label=f"GP [botorch, {tag}, {feat_name}]",
                        filename=f"pred_vs_actual_gp_{tag}_{feat_name}.png",
                        features=feats,
                    )


if __name__ == "__main__":
    main()
