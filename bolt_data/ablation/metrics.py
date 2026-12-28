"""Held-out metrics shared by the ablation summarizers.

Everything is computed from the per-point predictions ``run_ablation.py`` saves
(``<results_dir>/preds/<task>__<config>__seed<seed>.csv``):

* ``r2``     R2 over the held-out set
* ``rho``    Spearman over the held-out set
* ``rho25``  Spearman over the top quartile of the true objective
* ``rho_mt`` Spearman over the held-out points at the full token budget (HPO only)
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import TASKS, full_token_mask

TOP_Q = 0.75  # rho25 is scored on points at or above this quantile of the true objective
METRICS = ["r2", "rho", "rho25", "rho_mt"]


def r2(t, p):
    return float(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum())


def rho(t, p):
    return float(spearmanr(t, p).statistic)


def rmse(t, p):
    return float(np.sqrt(np.mean((t - p) ** 2)))


def maxtok_mask(task_key, n_rows):
    """Held-out points at the full token budget, or None for a task with no token axis.

    Positional: ``run_ablation.py`` writes preds in val-parquet row order.
    """
    task = TASKS[task_key]
    if task.kind != "hpo":
        return None
    df = pd.read_parquet(task.val_parquet)
    if len(df) != n_rows:
        raise SystemExit(
            f"{task.val_parquet} has {len(df)} rows but the preds have {n_rows}; "
            f"re-run the sweep against this snapshot."
        )
    return full_token_mask(df)


def score(t, p, mt=None):
    """The four table metrics for one output; ``mt`` is the full-token-budget mask."""
    top = t >= np.quantile(t, TOP_Q)
    out = dict(r2=r2(t, p), rho=rho(t, p), rho25=rho(t[top], p[top]))
    if mt is not None:
        out["rho_mt"] = rho(t[mt], p[mt])
    return out


def load_preds(results_dir, task_key, config, seed):
    f = Path(results_dir) / "preds" / f"{task_key}__{config}__seed{seed}.csv"
    if not f.exists():
        raise SystemExit(f"Missing {f}; run the sweep first (see bolt_data/ablation/README.md).")
    return pd.read_csv(f)


def score_preds(results_dir):
    """One row per (task, config, seed, output) for every preds file in ``results_dir``."""
    rows, masks = [], {}
    for f in sorted((Path(results_dir) / "preds").glob("*__*__seed*.csv")):
        task_key, config, seed = f.stem.split("__")
        if task_key not in TASKS:
            continue
        seed = int(re.fullmatch(r"seed(\d+)", seed).group(1))
        df = pd.read_csv(f)
        if task_key not in masks:
            masks[task_key] = maxtok_mask(task_key, len(df))
        for n in TASKS[task_key].y_names:
            t, p = df[f"gt_{n}"].to_numpy(), df[f"pred_{n}"].to_numpy()
            rows.append(dict(task=task_key, config=config, seed=seed, output=n,
                             **score(t, p, masks[task_key])))
    d = pd.DataFrame(rows).reindex(columns=["task", "config", "seed", "output"] + METRICS)
    return d.sort_values(["task", "config", "seed"], kind="stable")


def collect(results_dir, task_keys):
    """Per-seed metrics of a results dir, for ``task_keys``.

    Recomputed from ``preds/`` and saved to ``<results_dir>/metrics.csv`` when
    ``preds/`` exists; otherwise the saved ``metrics.csv`` is read as is.
    """
    results_dir = Path(results_dir)
    csv = results_dir / "metrics.csv"
    if (results_dir / "preds").is_dir():
        score_preds(results_dir).to_csv(csv, index=False)
    if not csv.exists():
        raise SystemExit(f"Neither {results_dir / 'preds'} nor {csv} exists; run the sweep first.")
    d = pd.read_csv(csv)
    return d[d.task.isin(task_keys)]


def seed_stats(d):
    """config -> metric -> (mean, sd) over seeds, after averaging over a task's outputs."""
    per_seed = d.groupby(["config", "seed"])[METRICS].mean()
    g = per_seed.groupby("config")
    return g.mean(), g.std()


def cell(mean, sd, nd=3):
    """``mean ± sd``; mean only for a single-seed (deterministic) row; ``--`` if undefined."""
    if pd.isna(mean):
        return "--"
    return f"{mean:.{nd}f}" if pd.isna(sd) else f"{mean:.{nd}f} ± {sd:.{nd}f}"
