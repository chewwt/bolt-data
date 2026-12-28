"""Emulator models compared in the ablations.

* **MLP** (``FeatureNet_L{depth}_H{width}``): ``GRID_CONFIGS`` is each task's depth x
  width sweep; ``SELECTED_MLP`` is the cell and training recipe each emulator
  uses.
* **Model families** (``FAMILY_CONFIGS``): ridge (linear / quadratic features),
  kernel ridge (RBF / Laplacian), exact GPs via botorch (RBF / Matern-5/2, ARD),
  random forest, gradient boosting, and a parametric law per task family (a
  Chinchilla-style scaling law in training tokens for HPO, the data mixing law
  of Ye et al. for DM).

Every model sees the MLP's featurization (one-hot categoricals, inputs in
[0, 1]) and is fit on the training split only, with y standardized on train
statistics.
"""

import time

import numpy as np
import torch

from ..optimize.neural import (
    get_device,
    one_hot_encode_cats,
    remove_dropout,
    standardize_y,
    train_model,
    unstandardize_y,
)

# Depth x width sweep of the MLP emulator, per task: depth 2-5 x width
# 256 / 512 / 1024. The DMO sweep stops at 5 x 512.
_GRID = [f"FeatureNet_L{d}_H{w}" for d in (2, 3, 4, 5) for w in (256, 512, 1024)]
GRID_CONFIGS = {
    "hpo_qwen4b": _GRID,
    "hpo_qwen8b": _GRID,
    "dm_qwen4b": [c for c in _GRID if c != "FeatureNet_L5_H1024"],
}

FAMILY_CONFIGS = [
    "Ridge-Linear",  # alpha=1.0, degree-1 features
    "Ridge-Quadratic",  # alpha=1.0, degree-2 polynomial features
    "KRR-RBF",  # alpha x gamma grid, CV R2 on the training split
    "KRR-Laplacian",
    "GP-RBF",  # botorch SingleTaskGP, ARD, full n
    "GP-Matern52",
    "RandomForest",
    "HistGradientBoosting",
    # Task-specific parametric laws: see applies_to().
    "ScalingLaw-Linear",
    "ScalingLaw-Quadratic",
    "MixingLaw-Linear",
    "MixingLaw-Quadratic",
]

# --- scaling-law-form baselines ---------------------------------------------
# HPO: Chinchilla's data term, acc(x, D) = E(x) - A(x) * D^(-alpha(x)), with
# the three coefficients made functions of the hyperparameter configuration x
# (the one-hot features, token column removed) and D the training tokens in
# millions. A(x) = exp(b(x)) and alpha(x) = exp(l(x)) keep both positive so
# every configuration's curve rises and saturates. ``deg_ab`` is the polynomial
# degree of E(x) and b(x); ``deg_alpha`` that of l(x) (0 = one shared alpha).
# Deterministic: fixed restarts, analytic Jacobian, scipy least squares.
SCALING_LAW_CONFIGS = {
    "ScalingLaw-Linear": dict(deg_ab=1, deg_alpha=1),  # 33 params on HPO
    "ScalingLaw-Quadratic": dict(deg_ab=2, deg_alpha=0),  # 133 params on HPO
}
# DM: the data mixing law of Ye et al. (ICLR 2025, arXiv 2403.16952),
# y(r) = c + k * exp(t . r), one (c, k, t) per objective, with the mixture
# proportions r either as published (linear exponent) or with their degree-2
# features in the exponent. k is left free in sign because the targets are
# accuracies, not losses.
MIXING_LAW_CONFIGS = {
    "MixingLaw-Linear": dict(degree=1),  # 8 params per objective on DM
    "MixingLaw-Quadratic": dict(degree=2),  # 29 params per objective on DM
}
# The HPO token out_param (hyperparam_opt/params.yaml, ``num_input_tokens_seen``)
# is linearly scaled from this range onto [0, 1] and is the LAST encoded column.
HPO_TOKEN_RANGE = (1e5, 9.1e6)
LAW_RESTARTS = 3  # fixed-seed restarts; the best training loss wins


def applies_to(config, task_kind):
    """Whether ``config`` can be fit on a task of ``task_kind`` ('hpo' | 'dm')."""
    if config in SCALING_LAW_CONFIGS:
        return task_kind == "hpo"
    if config in MIXING_LAW_CONFIGS:
        return task_kind == "dm"
    return True

# The MLP cell and training recipe of each emulator, and the architecture-grid
# results dir that holds its held-out predictions and per-seed metrics.
SELECTED_MLP = {
    "hpo_qwen4b": dict(config="FeatureNet_L3_H1024", lr=1e-4, steps=4000, lr_schedule="cosine",
                       results_dir="bolt_data/ablation/results/grid/hpo_qwen4b"),
    "hpo_qwen8b": dict(config="FeatureNet_L3_H1024", lr=1e-4, steps=20000, lr_schedule="constant",
                       results_dir="bolt_data/ablation/results/grid/hpo_qwen8b"),
    "dm_qwen4b": dict(config="FeatureNet_L3_H512", lr=3e-4, steps=50000, lr_schedule="cosine",
                      results_dir="bolt_data/ablation/results/grid/dm_qwen4b"),
}
# The shared 4B + 8B HPO emulator of the fidelity ablation (data.POOLED_TASK)
# uses the 8B emulator's cell and recipe.
SELECTED_MLP["hpo_shared"] = {k: v for k, v in SELECTED_MLP["hpo_qwen8b"].items() if k != "results_dir"}

BOTORCH_GP_CONFIGS = {"GP-RBF": "rbf", "GP-Matern52": "matern2.5"}
SKLEARN_CONFIGS = ["Ridge-Linear", "Ridge-Quadratic", "KRR-RBF", "KRR-Laplacian",
                   "RandomForest", "HistGradientBoosting"]

RIDGE_ALPHA = 1.0
KRR_GRID = {"alpha": [0.001, 0.01, 0.1, 1.0], "gamma": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]}
KRR_CV_FOLDS = 5  # inner CV on the training split; the held-out set is never seen
KRR_N_JOBS = 16  # grid-search workers

# Deterministic given the data (ridge, the KRR grid with fixed inner folds, botorch
# from fixed default hyperparameters, least-squares laws with fixed restarts): fit
# once. Only the tree models depend on the seed.
STOCHASTIC_CONFIGS = ["RandomForest", "HistGradientBoosting"]
DETERMINISTIC_CONFIGS = [c for c in FAMILY_CONFIGS if c not in STOCHASTIC_CONFIGS]

# Configs whose sklearn estimator handles a 2-D y natively (DM has 3 outputs).
# Everything else is wrapped in MultiOutputRegressor.
_NATIVE_MULTIOUTPUT = ("Ridge-", "KRR-")


class FitResult:
    def __init__(self, preds, n_params, fit_seconds, n_train_used, notes=""):
        self.preds = preds  # (n_val, n_output) in original y units
        self.n_params = n_params
        self.fit_seconds = fit_seconds
        self.n_train_used = n_train_used
        self.notes = notes
        # For export_emulator.py: the fitted object (sklearn estimator, list of
        # BotorchGPWrapper, or list of parametric-law parameter dicts; None for
        # the MLP) and the train-split standardization its predictions are in.
        self.model = None
        self.y_mean = None
        self.y_std = None


def _featurize(X, cat_indices, cat_nums):
    """One-hot the categorical dims, the same way FeatureNet does."""
    t = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    return one_hot_encode_cats(t, cat_indices, cat_nums).numpy()


def fit_mlp(
    config,
    X_train,
    y_train,
    X_val,
    cat_indices,
    cat_nums,
    steps,
    batch_size=16,
    lr_schedule=None,
    lr=1e-4,
):
    x = torch.tensor(np.asarray(X_train), dtype=torch.float32)
    y = torch.tensor(np.asarray(y_train), dtype=torch.float32)

    t0 = time.time()
    model = train_model(
        x,
        y,
        cat_indices=cat_indices,
        cat_nums=cat_nums,
        steps=steps,
        model_name=config,
        n_output=y.shape[1],
        add_dropout=True,
        es_patience=100,
        es_min_delta=0.0003,
        batch_size=batch_size,
        lr_schedule=None if lr_schedule == "constant" else lr_schedule,
        lr=lr,
    )
    fit_seconds = time.time() - t0

    model = remove_dropout(model)
    model.eval()

    dev = get_device()  # where train_model put the model
    y_mean, y_std = y.mean(dim=0), y.std(dim=0)
    with torch.no_grad():
        X_val_t = torch.tensor(np.asarray(X_val), dtype=torch.float32).to(dev)
        preds = model(X_val_t).detach().cpu()

    # train_model standardizes y internally using train statistics
    preds = unstandardize_y(preds, y_mean, y_std).numpy()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return FitResult(preds, n_params, fit_seconds, len(X_train))


def _make_sklearn_estimator(config, seed):
    from sklearn.ensemble import (
        HistGradientBoostingRegressor,
        RandomForestRegressor,
    )
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, KFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures

    if config == "Ridge-Linear":
        return Ridge(alpha=RIDGE_ALPHA)
    if config == "Ridge-Quadratic":
        return Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=True)),
            ("ridge", Ridge(alpha=RIDGE_ALPHA)),
        ])
    if config.startswith("KRR-"):
        kernel = {"KRR-RBF": "rbf", "KRR-Laplacian": "laplacian"}[config]
        # Inner CV folds are fixed (random_state=0), independent of ``seed``.
        return GridSearchCV(
            KernelRidge(kernel=kernel),
            KRR_GRID,
            scoring="r2",
            cv=KFold(n_splits=KRR_CV_FOLDS, shuffle=True, random_state=0),
            n_jobs=KRR_N_JOBS,
            refit=True,
        )

    if config == "RandomForest":
        return RandomForestRegressor(
            n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=seed
        )
    if config == "HistGradientBoosting":
        return HistGradientBoostingRegressor(max_iter=500, random_state=seed)

    raise ValueError(f"Unknown sklearn config {config}")


def fit_sklearn(
    config,
    X_train,
    y_train,
    X_val,
    cat_indices,
    cat_nums,
    seed,
):
    from sklearn.multioutput import MultiOutputRegressor

    F_train = _featurize(X_train, cat_indices, cat_nums)
    F_val = _featurize(X_val, cat_indices, cat_nums)

    y = torch.tensor(np.asarray(y_train), dtype=torch.float64)
    y_mean, y_std = y.mean(dim=0), y.std(dim=0)
    y_scaled = standardize_y(y, y_mean, y_std).numpy()

    notes = ""
    est = _make_sklearn_estimator(config, seed)
    if y_scaled.shape[1] > 1 and not config.startswith(_NATIVE_MULTIOUTPUT):
        # Ridge / KernelRidge handle multi-output natively; the tree models need
        # one estimator per target
        est = MultiOutputRegressor(est)

    t0 = time.time()
    target = y_scaled if y_scaled.shape[1] > 1 else y_scaled.ravel()
    est.fit(F_train, target)
    fit_seconds = time.time() - t0

    if hasattr(est, "best_params_"):
        bp = " ".join(f"{k}={v}" for k, v in sorted(est.best_params_.items()))
        notes = f"{bp} cv_r2={est.best_score_:.3f} (inner {KRR_CV_FOLDS}-fold on train)"

    preds = np.asarray(est.predict(F_val)).reshape(len(F_val), -1)
    preds = unstandardize_y(
        torch.tensor(preds, dtype=torch.float64), y_mean, y_std
    ).numpy()

    result = FitResult(preds, _sklearn_n_params(est), fit_seconds, len(F_train), notes)
    result.model, result.y_mean, result.y_std = est, y_mean.numpy(), y_std.numpy()
    return result


def _sklearn_n_params(est):
    """Rough parameter count, for context only."""
    inner = getattr(est, "estimators_", [est])
    total = 0
    for e in inner:
        e = getattr(e, "best_estimator_", e)  # GridSearchCV
        if hasattr(e, "steps"):  # Pipeline -> final step
            e = e.steps[-1][1]
        if hasattr(e, "dual_coef_"):  # KernelRidge: one dual weight per train point
            total += int(np.asarray(e.dual_coef_).size)
        elif hasattr(e, "coef_"):  # Ridge
            total += int(np.asarray(e.coef_).size) + int(np.asarray(e.intercept_).size)
        elif hasattr(e, "estimators_"):  # forest (when wrapped in MultiOutputRegressor)
            total += sum(t.tree_.node_count for t in e.estimators_)
        elif hasattr(e, "tree_"):  # a single tree of an unwrapped forest
            total += int(e.tree_.node_count)
        elif hasattr(e, "n_iter_"):  # HistGradientBoosting: trees grown
            total += int(e.n_iter_)
        else:
            total += -1
    return total if total >= 0 else None


def fit_botorch_gp(
    config,
    X_train,
    y_train,
    X_val,
    cat_indices,
    cat_nums,
    seed,
    max_n=0,
    device="cpu",
):
    """Exact GP via botorch SingleTaskGP (shared wrapper in common/botorch_gp.py).

    Full n by default — n=8513 is a 580 MB float64 kernel matrix. ``device``
    is where the GP is fit: a GPU takes well under a minute per fit, a busy
    CPU many minutes. ``max_n > 0`` subsamples the training set. One independent GP per output
    (DM has 3), each with botorch/gpytorch default priors, fit by exact marginal
    likelihood. Inputs are already the one-hot features in [0, 1]; the wrapper's
    Normalize is given those bounds (widened if the data exceeds them).
    """
    from ..common.botorch_gp import BotorchGPWrapper

    kernel_kind = BOTORCH_GP_CONFIGS[config]
    F_train = _featurize(X_train, cat_indices, cat_nums).astype(np.float64)
    F_val = _featurize(X_val, cat_indices, cat_nums).astype(np.float64)

    y = torch.tensor(np.asarray(y_train), dtype=torch.float64)
    y_mean, y_std = y.mean(dim=0), y.std(dim=0)
    y_scaled = standardize_y(y, y_mean, y_std).numpy()

    notes = ""
    if max_n and len(F_train) > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(F_train), max_n, replace=False)
        F_train, y_scaled = F_train[idx], y_scaled[idx]
        notes = f"GP subsampled to {max_n} of {len(X_train)} train points; "

    lo = np.minimum(F_train.min(axis=0), 0.0)
    hi = np.maximum(F_train.max(axis=0), 1.0)
    bounds = torch.tensor(np.stack([lo, hi]), dtype=torch.float64)

    torch.manual_seed(seed)
    np.random.seed(seed)

    t0 = time.time()
    gps = []
    for j in range(y_scaled.shape[1]):
        gps.append(BotorchGPWrapper(bounds, kernel_kind, device=device).fit(F_train, y_scaled[:, j]))
    fit_seconds = time.time() - t0

    preds = np.stack([g.predict(F_val) for g in gps], axis=1)
    preds = unstandardize_y(torch.tensor(preds, dtype=torch.float64), y_mean, y_std).numpy()

    notes += "; ".join(
        (f"out{j}: " if len(gps) > 1 else "") + g.hyperparam_summary() for j, g in enumerate(gps)
    )
    result = FitResult(preds, sum(g.n_hyperparams() for g in gps), fit_seconds, len(F_train), notes)
    result.model, result.y_mean, result.y_std = gps, y_mean.numpy(), y_std.numpy()
    return result


def _poly(F, degree):
    """Degree-``degree`` polynomial features with an intercept column."""
    from sklearn.preprocessing import PolynomialFeatures

    return PolynomialFeatures(degree=degree, include_bias=True).fit_transform(F)


def _least_squares_restarts(resid, jac, th0, perturb, restarts=LAW_RESTARTS, max_nfev=2000):
    """scipy TRF least squares from ``th0`` and ``restarts - 1`` jittered copies.

    Fixed seeds, so the fit is a deterministic function of the data. Returns
    the solution with the lowest training cost.
    """
    from scipy.optimize import least_squares

    best = None
    for r in range(restarts):
        th = th0 if r == 0 else th0 + perturb(np.random.default_rng(r))
        res = least_squares(resid, th, jac=jac, method="trf", max_nfev=max_nfev)
        if best is None or res.cost < best.cost:
            best = res
    return best


def _fit_scaling_law(F_train, D_train, y, deg_ab, deg_alpha):
    """acc = Phi_ab a - exp(Phi_ab b) * D^(-exp(Phi_al l)); returns (predict, n_params, notes)."""
    Phi = _poly(F_train, deg_ab)
    Phi_al = _poly(F_train, deg_alpha) if deg_alpha > 0 else np.ones((len(F_train), 1))
    k, ka = Phi.shape[1], Phi_al.shape[1]
    logD = np.log(D_train)

    def parts(th, Phi, Phi_al, D):
        a, b, l = th[:k], th[k:2 * k], th[2 * k:]
        alpha = np.exp(Phi_al @ l)
        g = np.exp(Phi @ b) * D ** (-alpha)
        return Phi @ a - g, g, alpha

    def resid(th):
        return parts(th, Phi, Phi_al, D_train)[0] - y

    def jac(th):
        _, g, alpha = parts(th, Phi, Phi_al, D_train)
        return np.hstack([Phi, -g[:, None] * Phi, (g * alpha * logD)[:, None] * Phi_al])

    th0 = np.zeros(2 * k + ka)
    th0[0] = y.max()  # plateau starts at the best observed accuracy
    th0[k] = np.log(max(y.max() - y.min(), 1e-3))  # offset ~ observed range at D=1M
    th0[2 * k] = np.log(0.5)  # alpha = 0.5
    best = _least_squares_restarts(resid, jac, th0, lambda rng: 0.05 * rng.standard_normal(th0.size))
    th = best.x

    def predict(F, D):
        return parts(th, _poly(F, deg_ab), _poly(F, deg_alpha) if deg_alpha > 0 else np.ones((len(F), 1)), D)[0]

    _, _, alpha_tr = parts(th, Phi, Phi_al, D_train)
    notes = (f"least squares, {LAW_RESTARTS} restarts; deg(E,A)={deg_ab} deg(alpha)={deg_alpha}; "
             f"alpha on train: median {np.median(alpha_tr):.3f} [{alpha_tr.min():.3f}, {alpha_tr.max():.3f}]; "
             f"converged={best.success}")
    # everything needed to re-evaluate the law elsewhere (export_emulator.py):
    # theta is [a (k), b (k), l (ka)] over PolynomialFeatures(deg, include_bias=True)
    params = dict(kind="scaling_law", theta=th, deg_ab=deg_ab, deg_alpha=deg_alpha,
                  n_features=F_train.shape[1])
    return predict, th.size, notes, params


def _fit_mixing_law(F_train, y, degree):
    """y = c + k exp(Phi t); Phi = degree-``degree`` features of r, no intercept (absorbed by k)."""
    from sklearn.preprocessing import PolynomialFeatures

    pf = PolynomialFeatures(degree=degree, include_bias=False).fit(F_train)
    Phi = pf.transform(F_train)

    def pred(th, Phi):
        return th[0] + th[1] * np.exp(Phi @ th[2:])

    def resid(th):
        return pred(th, Phi) - y

    def jac(th):
        e = np.exp(Phi @ th[2:])
        return np.hstack([np.ones((len(e), 1)), e[:, None], (th[1] * e)[:, None] * Phi])

    best = None
    # k's sign is free (accuracy, not loss): try both signs from each restart seed
    for sign in (-1.0, 1.0):
        th0 = np.r_[y.mean(), sign * 0.1, np.zeros(Phi.shape[1])]
        res = _least_squares_restarts(
            resid, jac, th0, lambda rng: np.r_[0.0, 0.0, 0.1 * rng.standard_normal(Phi.shape[1])]
        )
        if best is None or res.cost < best.cost:
            best = res
    th = best.x
    notes = (f"least squares, {2 * LAW_RESTARTS} restarts; deg(exponent)={degree}; "
             f"c={th[0]:.3f} k={th[1]:.3f} |t|max={np.abs(th[2:]).max():.2f}; converged={best.success}")
    # theta is [c, k, t...] over PolynomialFeatures(degree, include_bias=False)
    params = dict(kind="mixing_law", theta=th, degree=degree, n_features=F_train.shape[1])
    return (lambda F: pred(th, pf.transform(F))), th.size, notes, params


def fit_parametric_law(
    config,
    X_train,
    y_train,
    X_val,
    cat_indices,
    cat_nums,
    seed,
):
    """Scaling-law-form baselines: SCALING_LAW_CONFIGS (HPO) / MIXING_LAW_CONFIGS (DM).

    Fit on raw y (accuracy units -- the law is stated in them), one fit per
    output. Deterministic given the data (fixed restart seeds), so ``seed`` is
    unused; the runner fits these once like ridge / KRR / GP.
    """
    y_train = np.asarray(y_train, dtype=np.float64)
    y_val_shape = (len(X_val), y_train.shape[1])
    t0 = time.time()
    preds = np.empty(y_val_shape)
    n_params, notes, params = 0, [], []

    if config in SCALING_LAW_CONFIGS:
        # token axis = last encoded column (HPO out_param); x = everything else
        F_train = _featurize(np.asarray(X_train)[:, :-1], cat_indices, cat_nums).astype(np.float64)
        F_val = _featurize(np.asarray(X_val)[:, :-1], cat_indices, cat_nums).astype(np.float64)
        lo, hi = HPO_TOKEN_RANGE
        D_train = (lo + np.asarray(X_train)[:, -1] * (hi - lo)) / 1e6
        D_val = (lo + np.asarray(X_val)[:, -1] * (hi - lo)) / 1e6
        for j in range(y_train.shape[1]):
            predict, n, note, p = _fit_scaling_law(F_train, D_train, y_train[:, j], **SCALING_LAW_CONFIGS[config])
            preds[:, j] = predict(F_val, D_val)
            n_params += n
            notes.append(note)
            params.append(p)
    elif config in MIXING_LAW_CONFIGS:
        F_train = _featurize(X_train, cat_indices, cat_nums).astype(np.float64)
        F_val = _featurize(X_val, cat_indices, cat_nums).astype(np.float64)
        for j in range(y_train.shape[1]):
            predict, n, note, p = _fit_mixing_law(F_train, y_train[:, j], **MIXING_LAW_CONFIGS[config])
            preds[:, j] = predict(F_val)
            n_params += n
            notes.append(note)
            params.append(p)
    else:
        raise ValueError(f"{config!r} is not a parametric-law config")

    multi = y_train.shape[1] > 1
    result = FitResult(
        preds, n_params, time.time() - t0, len(X_train),
        "; ".join((f"out{j}: " if multi else "") + n for j, n in enumerate(notes)),
    )
    # laws are fit on raw y, so their "standardization" is the identity
    result.model = params
    result.y_mean = np.zeros(y_train.shape[1])
    result.y_std = np.ones(y_train.shape[1])
    return result


def fit_config(
    config,
    X_train,
    y_train,
    X_val,
    cat_indices,
    cat_nums,
    seed,
    steps=None,
    batch_size=16,
    lr_schedule=None,
    lr=1e-4,
    botorch_gp_max_n=0,
    gp_device="cpu",
):
    """Fit one config on (X_train, y_train) and predict X_val.

    ``steps``, ``lr`` and ``lr_schedule`` ("constant" | "cosine") are the MLP
    training recipe; the other models ignore them. ``botorch_gp_max_n``
    (0 = full n) caps the botorch GPs; ``gp_device`` is where they are fit.
    """
    if config.startswith("FeatureNet"):
        torch.manual_seed(seed)
        np.random.seed(seed)
        return fit_mlp(
            config, X_train, y_train, X_val, cat_indices, cat_nums,
            steps=steps, batch_size=batch_size, lr_schedule=lr_schedule, lr=lr,
        )

    if config in BOTORCH_GP_CONFIGS:
        return fit_botorch_gp(
            config, X_train, y_train, X_val, cat_indices, cat_nums,
            seed=seed, max_n=botorch_gp_max_n, device=gp_device,
        )

    if config in SCALING_LAW_CONFIGS or config in MIXING_LAW_CONFIGS:
        return fit_parametric_law(config, X_train, y_train, X_val, cat_indices, cat_nums, seed=seed)

    if config in SKLEARN_CONFIGS:
        return fit_sklearn(config, X_train, y_train, X_val, cat_indices, cat_nums, seed=seed)

    raise ValueError(f"Unknown config {config!r}; known: FeatureNet_L<depth>_H<width>, {FAMILY_CONFIGS}")
