#!/usr/bin/env python3
"""
Reconstructed noise-model sweep for the data-mixture qwen4b samples experiment.

Recreates `results/noise_model_cv_summary.csv`: a broad comparison of
heteroscedastic noise models for std_math (plus a smaller ridge-degree
sweep for ifeval/math/code), fit on the per-config within-seed std from
`results/qwen4b_noise_samples.csv`.

Two parts:
  1. Ridge degree sweep (entropy / linear / quadratic features), all 3
     metrics, CV R^2 only (mirrors the original fit_noise_model.py degree
     sweep, commit 2c77c75).
  2. Kernel-ridge (rbf / laplacian / polynomial) x alpha x gamma grid, and
     GP (Matern2.5 / RBF, ARD vs iso, botorch default priors) sweep, math only, with both
     CV R^2 and in-sample train R^2. Features: 3dim (NOISE_FEATURES) or
     6dim (all PROP_KEYS).

CV protocol: repeated pooled R^2 (see pooled_r2()/N_SEEDS below) -- for each
of N_SEEDS random 5-fold partitions, out-of-fold predictions across all
points are pooled and R^2 is computed once against the global mean, then
cv_mean_r2/cv_std_r2 report the mean/std of that pooled R^2 across
partitions. This avoids two sources of noise in a naive single-split,
per-fold-averaged R^2: (a) each fold's R^2 using its own small local mean as
baseline, and (b) being stuck with whichever one random partition the seed
happened to draw.

Output:
  results/noise_model_cv_summary.csv  (back up the existing file first --
                                        this script overwrites it)
  results/noise_model_ablation.tex    (fixed-method ablation table: CV/train
                                        R^2 and Spearman rho for Ridge Linear/
                                        Quadratic, Kernel ridge Laplacian/RBF/
                                        Quadratic, GP Matern-5/2/RBF, each at
                                        its best hyperparameters from the
                                        sweep above)

Usage (from repo root):
  python -m bolt_data.data_mixture.fit_noise_model_sweep
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import KFold, cross_val_predict
import torch

from .fit_noise_model import _BotorchGPWrapper

warnings.filterwarnings("ignore")

RESULTS_DIR = Path("bolt_data/data_mixture/results")
SAMPLES_CSV = RESULTS_DIR / "qwen4b_noise_samples.csv"
OUT_CSV = RESULTS_DIR / "noise_model_cv_summary.csv"

PROP_KEYS = ["if_prop1", "math_prop1", "code_prop1", "if_prop2", "math_prop2", "code_prop2"]
NOISE_FEATURES = ["if_prop1", "math_prop1", "math_prop2"]  # 3dim
METRICS = ["ifeval", "math", "code"]
EPS = 1e-4
N_FOLDS = 10  # 90/10 splits
N_SEEDS = 8  # repeated CV: average the pooled R^2 over this many random N_FOLDS-way splits


def pooled_r2(y: np.ndarray, pred: np.ndarray) -> float:
    """R^2 against the global mean, computed once over all (pooled) out-of-fold
    predictions -- more stable than averaging separate per-fold R^2 values,
    each of which uses that fold's own small local mean as its baseline.
    """
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def load_config_stats() -> pd.DataFrame:
    df = pd.read_csv(SAMPLES_CSV)
    g = df.groupby("config_idx")
    st = g[PROP_KEYS].first().copy()
    for m in METRICS:
        st[f"std_{m}"] = g[m].std(ddof=1)
    st["n_seeds"] = g.size()
    st = st[st["n_seeds"] >= 2].reset_index()
    print(f"Loaded {len(df)} rows -> {len(st)} configs with >=2 seeds")
    return st


def entropy_features(X: np.ndarray) -> np.ndarray:
    def safe_entropy(p):
        q = np.clip(p, 1e-9, 1.0)
        return -(q * np.log(q)).sum(axis=1, keepdims=True)

    h1 = safe_entropy(X[:, :3])
    h2 = safe_entropy(X[:, 3:])
    return np.concatenate([h1, h2], axis=1)


def make_ridge_pipeline(degree: int, alpha: float = 1.0) -> Pipeline:
    if degree == 0:
        return Pipeline([("ridge", Ridge(alpha=alpha))])
    return Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=True)),
        ("ridge", Ridge(alpha=alpha)),
    ])


def cv_r2_ridge(X: np.ndarray, y: np.ndarray, degree: int, alpha: float) -> tuple[float, float, float]:
    """Repeated CV: for each of N_SEEDS random 5-fold partitions, pool the
    out-of-fold predictions across all points and compute one R^2 against the
    global mean (see pooled_r2). cv_mean_r2/cv_std_r2 are then the mean/std of
    that pooled R^2 across partitions -- i.e. "how much does the estimate move
    depending on which random split you draw," not fold-to-fold noise within
    a single split.
    """
    scores = []
    for seed in range(N_SEEDS):
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        pred = cross_val_predict(make_ridge_pipeline(degree, alpha), X, y, cv=kf)
        scores.append(pooled_r2(y, pred))

    pipe_full = make_ridge_pipeline(degree, alpha)
    pipe_full.fit(X, y)
    train_r2 = pooled_r2(y, pipe_full.predict(X))
    return float(np.mean(scores)), float(np.std(scores)), float(train_r2)


def ridge_degree_sweep(st: pd.DataFrame) -> list[dict]:
    """Part 1: entropy / linear / quadratic ridge, all 3 metrics, CV R^2 only."""
    X_raw = st[PROP_KEYS].values.astype(float)
    X_entropy = entropy_features(X_raw)
    degrees = {"ridge_entropy": 0, "ridge_linear": 1, "ridge_quadratic": 2}

    rows = []
    print("\n=== Part 1: ridge degree sweep (log-std target) ===")
    for name, degree in degrees.items():
        for metric in METRICS:
            y_std = st[f"std_{metric}"].values.astype(float)
            y = np.log(np.maximum(y_std, EPS))
            X = X_entropy if degree == 0 else X_raw
            mean_r2, std_r2, train_r2 = cv_r2_ridge(X, y, degree, alpha=1.0)
            print(f"  {name:16s} {metric:8s} cv_r2={mean_r2:+.3f} +- {std_r2:.3f}  train_r2={train_r2:.3f}")
            rows.append({
                "degree": name, "metric": metric,
                "cv_mean_r2": mean_r2, "cv_std_r2": std_r2, "train_r2": train_r2,
            })
    return rows


def cv_and_train_r2(model_factory, X: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Same pooled/repeated-CV protocol as cv_r2_ridge (see its docstring)."""
    scores = []
    for seed in range(N_SEEDS):
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        pred = cross_val_predict(model_factory(), X, y, cv=kf)
        scores.append(pooled_r2(y, pred))

    m_full = model_factory()
    m_full.fit(X, y)
    train_r2 = pooled_r2(y, m_full.predict(X))
    return float(np.mean(scores)), float(np.std(scores)), float(train_r2)


def kernel_ridge_sweep(st: pd.DataFrame) -> list[dict]:
    """Part 2a: kernel-ridge grid for std_math, 3dim + 6dim features."""
    y = st["std_math"].values.astype(float)
    X3 = st[NOISE_FEATURES].values.astype(float)
    X6 = st[PROP_KEYS].values.astype(float)

    rows = []
    print("\n=== Part 2a: kernel-ridge grid (std_math, raw target) ===")
    for kernel in ["rbf", "laplacian"]:
        for alpha in [0.001, 0.01, 0.1, 1.0]:
            for gamma in [0.1, 0.5, 1.0, 2.0, 5.0]:
                for dim_name, X in [("_6dim", X6)]:
                    name = f"kernel_ridge_{kernel}_a{alpha}_g{gamma}{dim_name}"
                    factory = lambda k=kernel, a=alpha, g=gamma: KernelRidge(kernel=k, alpha=a, gamma=g)
                    mean_r2, std_r2, train_r2 = cv_and_train_r2(factory, X, y)
                    rows.append({
                        "degree": name, "metric": "math",
                        "cv_mean_r2": mean_r2, "cv_std_r2": std_r2, "train_r2": train_r2,
                    })

    for alpha in [0.001, 0.01, 0.1, 1.0]:
        for gamma in [0.5, 1.0]:
            for degree in [2, 3]:
                for dim_name, X in [("_6dim", X6)]:
                    name = f"kernel_ridge_polynomial_a{alpha}_g{gamma}_d{degree}{dim_name}"
                    factory = lambda a=alpha, g=gamma, d=degree: KernelRidge(
                        kernel="polynomial", alpha=a, gamma=g, degree=d
                    )
                    mean_r2, std_r2, train_r2 = cv_and_train_r2(factory, X, y)
                    rows.append({
                        "degree": name, "metric": "math",
                        "cv_mean_r2": mean_r2, "cv_std_r2": std_r2, "train_r2": train_r2,
                    })

    print(f"  {len(rows)} kernel-ridge configs swept")
    top = sorted(rows, key=lambda r: r["cv_mean_r2"], reverse=True)[:5]
    for r in top:
        print(f"    {r['degree']:45s} cv_r2={r['cv_mean_r2']:+.3f} train_r2={r['train_r2']:.3f}")
    return rows


def botorch_gp_cv_and_train_r2(X: np.ndarray, y: np.ndarray, kernel_kind: str) -> tuple[float, float, float]:
    """Same pooled/repeated-CV protocol as cv_and_train_r2, but using botorch's
    SingleTaskGP (via _BotorchGPWrapper from fit_noise_model.py) instead of
    sklearn's GaussianProcessRegressor -- ARD Matern-5/2 by default, kernel
    hyperparameters fit by maximizing the exact marginal log-likelihood
    (fit_gpytorch_mll, L-BFGS under the hood) rather than sklearn's GP fitting
    path. kernel_kind grammar: "<rbf|matern1.5|matern2.5>[-iso]". No custom
    priors are set -- gpytorch/botorch defaults throughout.
    """
    bounds = torch.tensor([X.min(axis=0), X.max(axis=0)], dtype=torch.float64)

    def factory():
        return _BotorchGPWrapper(bounds, kernel_kind, log_target=False)

    scores = []
    for seed in range(N_SEEDS):
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        pred = np.empty_like(y)
        for tr, te in kf.split(X):
            gp = factory().fit(X[tr], y[tr])
            pred[te] = gp.predict(X[te])
        scores.append(pooled_r2(y, pred))

    gp_full = factory().fit(X, y)
    train_r2 = pooled_r2(y, gp_full.predict(X))
    return float(np.mean(scores)), float(np.std(scores)), float(train_r2)


def gp_sweep(st: pd.DataFrame) -> list[dict]:
    """Part 2b: botorch SingleTaskGP grid for std_math, 6dim features, ARD
    (per-feature lengthscale) vs isotropic (single shared lengthscale).
    gpytorch/botorch default priors throughout -- no custom priors set.
    """
    y = st["std_math"].values.astype(float)
    X6 = st[PROP_KEYS].values.astype(float)

    rows = []
    print("\n=== Part 2b: GP grid (botorch SingleTaskGP, std_math, raw target) ===")
    for kernel_name in ["matern2.5", "rbf"]:
        for iso in [False, True]:
            suffix = "_iso" if iso else ""
            name = f"gp_{kernel_name}{suffix}_6dim"
            kernel_kind = f"{kernel_name}-iso" if iso else kernel_name
            mean_r2, std_r2, train_r2 = botorch_gp_cv_and_train_r2(X6, y, kernel_kind)
            print(f"  {name:28s} cv_r2={mean_r2:+.3f} +- {std_r2:.3f}  train_r2={train_r2:.3f}")
            rows.append({
                "degree": name, "metric": "math",
                "cv_mean_r2": mean_r2, "cv_std_r2": std_r2, "train_r2": train_r2,
            })
    return rows


ABLATION_TEX = RESULTS_DIR / "noise_model_ablation.tex"


def sklearn_model_stats(model_fn, X, y_fit, y_eval, inv=lambda z: z) -> tuple[float, float, float, float]:
    """Repeated pooled CV R^2 + Spearman, plus train R^2 + Spearman on a full-data
    refit -- same protocol as cv_r2_ridge/cv_and_train_r2, but also reporting rho.
    """
    scores, sps = [], []
    for seed in range(N_SEEDS):
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        pred = inv(cross_val_predict(model_fn(), X, y_fit, cv=kf))
        scores.append(pooled_r2(y_eval, pred))
        sps.append(spearmanr(pred, y_eval).statistic)
    m = model_fn()
    m.fit(X, y_fit)
    train_pred = inv(m.predict(X))
    train_r2 = pooled_r2(y_eval, train_pred)
    train_sp = spearmanr(train_pred, y_eval).statistic
    return float(np.mean(scores)), float(np.mean(sps)), float(train_r2), float(train_sp)


def botorch_model_stats(kernel_kind: str, X: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Same protocol as botorch_gp_cv_and_train_r2, but also reporting Spearman."""
    bounds = torch.tensor([X.min(axis=0), X.max(axis=0)], dtype=torch.float64)

    def factory():
        return _BotorchGPWrapper(bounds, kernel_kind, log_target=False)

    scores, sps = [], []
    for seed in range(N_SEEDS):
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        pred = np.empty_like(y)
        for tr, te in kf.split(X):
            gp = factory().fit(X[tr], y[tr])
            pred[te] = gp.predict(X[te])
        scores.append(pooled_r2(y, pred))
        sps.append(spearmanr(pred, y).statistic)
    gp_full = factory().fit(X, y)
    train_pred = gp_full.predict(X)
    train_r2 = pooled_r2(y, train_pred)
    train_sp = spearmanr(train_pred, y).statistic
    return float(np.mean(scores)), float(np.mean(sps)), float(train_r2), float(train_sp)


_KRR_PARAM_RE = re.compile(r"a([\d.]+)_g([\d.]+)")


def best_krr_params(kernel_ridge_rows: list[dict], kernel: str, degree: int | None = None) -> dict:
    """Pick the (alpha, gamma[, degree]) with the highest cv_mean_r2 among
    kernel_ridge_sweep's rows for one kernel (and, for polynomial, one fixed
    degree so e.g. "Kernel ridge (Quadratic)" stays degree=2).
    """
    prefix = f"kernel_ridge_{kernel}_"
    candidates = [
        r for r in kernel_ridge_rows
        if r["degree"].startswith(prefix)
        and (degree is None or f"_d{degree}_" in r["degree"])
    ]
    best = max(candidates, key=lambda r: r["cv_mean_r2"])
    m = _KRR_PARAM_RE.search(best["degree"])
    params = {"kernel": kernel, "alpha": float(m.group(1)), "gamma": float(m.group(2))}
    if degree is not None:
        params["degree"] = degree
    return params


def best_gp_kernel_kind(gp_rows: list[dict], kernel_name: str) -> str:
    """Pick ARD vs isotropic (whichever has higher cv_mean_r2) for one GP kernel."""
    ard = next(r for r in gp_rows if r["degree"] == f"gp_{kernel_name}_6dim")
    iso = next(r for r in gp_rows if r["degree"] == f"gp_{kernel_name}_iso_6dim")
    return f"{kernel_name}-iso" if iso["cv_mean_r2"] >= ard["cv_mean_r2"] else kernel_name


def build_ablation_table(st: pd.DataFrame, kernel_ridge_rows: list[dict], gp_rows: list[dict]) -> None:
    """Recreate results/noise_model_ablation.tex: CV/train R^2 and Spearman rho
    for a fixed set of methods, each at its best hyperparameters (by cv_mean_r2
    in the grids already swept above).
    """
    X = st[PROP_KEYS].values.astype(float)
    y_raw = st["std_math"].values.astype(float)
    y_log = np.log(np.maximum(y_raw, EPS))

    lap_p = best_krr_params(kernel_ridge_rows, "laplacian")
    rbf_p = best_krr_params(kernel_ridge_rows, "rbf")
    poly2_p = best_krr_params(kernel_ridge_rows, "polynomial", degree=2)
    matern_kind = best_gp_kernel_kind(gp_rows, "matern2.5")
    rbf_gp_kind = best_gp_kernel_kind(gp_rows, "rbf")

    rows = []
    print("\n=== Building ablation table (CV/train R^2 + Spearman rho) ===")

    ridge_lin = lambda: Pipeline([("poly", PolynomialFeatures(degree=1, include_bias=True)), ("ridge", Ridge(alpha=1.0))])
    rows.append(("Ridge (Linear)", *sklearn_model_stats(ridge_lin, X, y_log, y_log)))

    ridge_quad = lambda: Pipeline([("poly", PolynomialFeatures(degree=2, include_bias=True)), ("ridge", Ridge(alpha=1.0))])
    rows.append(("Ridge (Quadratic)", *sklearn_model_stats(ridge_quad, X, y_log, y_log)))

    krr_lap = lambda: KernelRidge(**lap_p)
    rows.append(("Kernel ridge (Laplacian)", *sklearn_model_stats(krr_lap, X, y_raw, y_raw)))

    krr_rbf = lambda: KernelRidge(**rbf_p)
    rows.append(("Kernel ridge (RBF)", *sklearn_model_stats(krr_rbf, X, y_raw, y_raw)))

    krr_poly2 = lambda: KernelRidge(**poly2_p)
    rows.append(("Kernel ridge (Quadratic)", *sklearn_model_stats(krr_poly2, X, y_raw, y_raw)))

    rows.append(("GP (Mat\\'ern-5/2)", *botorch_model_stats(matern_kind, X, y_raw)))
    rows.append(("GP (RBF)", *botorch_model_stats(rbf_gp_kind, X, y_raw)))

    for name, cv_r2, cv_sp, tr_r2, tr_sp in rows:
        print(f"  {name:26s} cv_r2={cv_r2:+.3f} cv_rho={cv_sp:+.3f} train_r2={tr_r2:+.3f} train_rho={tr_sp:+.3f}")

    best_cv_r2 = max(r[1] for r in rows)
    best_cv_sp = max(r[2] for r in rows)

    def fmt(name, v, is_best):
        s = f"{v:.3f}"
        return f"\\textbf{{{s}}}" if is_best else s

    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(r"Method & CV $R^2$ & CV $\rho$ & Train $R^2$ & Train $\rho$ \\")
    lines.append(r"\midrule")
    for name, cv_r2, cv_sp, tr_r2, tr_sp in rows:
        lines.append(
            f"{name:26s} & {fmt(name, cv_r2, cv_r2 == best_cv_r2)} & "
            f"{fmt(name, cv_sp, cv_sp == best_cv_sp)} & {tr_r2:.3f} & {tr_sp:.3f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(
        r"\caption{Noise model ablation for \texttt{std\_math} on the 6 mixture-proportion "
        r"features (100 configs, 5 seeds each). CV columns report the mean of a pooled "
        r"$R^2$/Spearman $\rho$ over 8 repeated random 10-fold (90/10) splits, computed "
        r"once against the global mean/full-ranking over all pooled out-of-fold "
        r"predictions per split, then averaged across splits. Train columns are fit on "
        r"all 100 configs. Best CV $R^2$ and CV $\rho$ are bolded.}"
    )
    lines.append(r"\label{tab:noise-model-ablation}")
    lines.append(r"\end{table}")
    lines.append("")
    lines.append("% Hyperparameters (selected by CV $R^2$ over the sweep above / noise_model_cv_summary.csv):")
    lines.append(r"%   Ridge (Linear/Quadratic): alpha=1.0, degree=1/2 polynomial features")
    lines.append(f"%   Kernel ridge (Laplacian): alpha={lap_p['alpha']}, gamma={lap_p['gamma']}")
    lines.append(f"%   Kernel ridge (RBF):       alpha={rbf_p['alpha']}, gamma={rbf_p['gamma']}")
    lines.append(
        f"%   Kernel ridge (Quadratic): alpha={poly2_p['alpha']}, gamma={poly2_p['gamma']}, "
        f"degree={poly2_p['degree']} (polynomial kernel)"
    )
    lines.append(
        f"%   GP (Matern-5/2 / RBF):    kernel_kind={matern_kind!r} / {rbf_gp_kind!r} "
        "(-iso = isotropic length scale, else ARD), botorch/gpytorch default priors, "
        "via _BotorchGPWrapper (fit_noise_model.py)"
    )

    ABLATION_TEX.write_text("\n".join(lines) + "\n")
    print(f"\nSaved ablation table -> {ABLATION_TEX}")


def main():
    if OUT_CSV.exists():
        bak = OUT_CSV.with_name(OUT_CSV.stem + "_bak.csv")
        if not bak.exists():
            bak.write_bytes(OUT_CSV.read_bytes())
            print(f"Backed up existing summary -> {bak}")

    st = load_config_stats()

    ridge_rows = ridge_degree_sweep(st)
    kernel_ridge_rows = kernel_ridge_sweep(st)
    gp_rows = gp_sweep(st)
    rows = ridge_rows + kernel_ridge_rows + gp_rows

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {len(summary)} rows -> {OUT_CSV}")

    best_math = summary[summary["metric"] == "math"].sort_values("cv_mean_r2", ascending=False).head(10)
    print("\n=== Top 10 math models by CV R^2 ===")
    with pd.option_context("display.width", 140):
        print(best_math.to_string(index=False))

    build_ablation_table(st, kernel_ridge_rows, gp_rows)


if __name__ == "__main__":
    main()
