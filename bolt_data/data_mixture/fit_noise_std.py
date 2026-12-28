#!/usr/bin/env python3
"""
Compute the data-mixture observation-noise std from the multi-seed sample runs.

The sample experiment retrains M configs with N seeds each (see
`setup_samples.py`); every run is one observation of the same objective, so the
noise std is the pooled within-config std:

    sigma = sqrt( sum_c (n_c - 1) * s_c^2 / sum_c (n_c - 1) )

Unlike HPO there is no fidelity axis -- one run is one observation -- so the
groups are just configs. Reported for each eval metric (ifeval / math / code)
and for their mean `avg`, overall and per config.

Outputs (in --out_dir, default bolt_data/data_mixture/results):
  {tag}_noise_samples.csv  — one row per run
  {tag}_noise_std.csv      — pooled_std plus the mean/median of the per-config
                             stds, per metric: overall, per config, and
                             over the top-25%% of configs (scope top25_by_{metric},
                             the 12 configs with the highest mean of that metric)

Usage (from repo root):
  python -m bolt_data.data_mixture.fit_noise_std
  python -m bolt_data.data_mixture.fit_noise_std --force_csv
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..common.wandb_utils import get_runs

WANDB_PROJ = "bolt_dm_qwen4b_samples_eval"
TAG = "qwen4b"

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
    "math": "eval/minerva_math500/accuracy/stderr",
    "code": "eval/mbpp_plus_instruct/accuracy/stderr",
}
METRICS = list(METRIC_KEYS) + ["avg"]

TOP_FRAC = 0.25

# run name format: run_{config_idx}_sample{seed}
_RUN_RE = re.compile(r"^run_(\d+)_sample(\d+)$")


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
        if not all(k in run.config for k in PROP_KEYS):
            n_skip += 1
            continue
        if not all(run.summary.get(v) is not None for v in METRIC_KEYS.values()):
            n_skip += 1
            continue

        row = {
            "run_name": run.name,
            "config_idx": int(m.group(1)),
            "seed": int(m.group(2)),
        }
        for k in PROP_KEYS:
            row[k] = float(run.config[k])
        for alias, key in METRIC_KEYS.items():
            row[alias] = float(run.summary[key])
        for alias, key in STDERR_KEYS.items():
            v = run.summary.get(key)
            row[f"{alias}_stderr"] = float(v) if v is not None else float("nan")
        row["avg"] = sum(row[m_] for m_ in METRIC_KEYS) / len(METRIC_KEYS)
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["config_idx", "seed"], keep="last")
    df = df.sort_values(["config_idx", "seed"]).reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(df)} rows → {csv_path}  (skipped {n_skip})")
    return df


def config_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cfg, g in df.groupby("config_idx"):
        row = {"config_idx": cfg, "n_seeds": len(g)}
        for m in METRICS:
            row[f"mean_{m}"] = float(g[m].mean())
            row[f"std_{m}"] = float(g[m].std(ddof=1)) if len(g) > 1 else np.nan
        for alias in STDERR_KEYS:
            row[f"mean_{alias}_stderr"] = float(g[f"{alias}_stderr"].mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("config_idx").reset_index(drop=True)


def pooled_std(stats: pd.DataFrame, metric: str) -> tuple[float, int, int]:
    """Pooled within-config std for one metric, its dof, and n contributing configs."""
    g = stats[(stats["n_seeds"] >= 2) & stats[f"std_{metric}"].notna()]
    if len(g) == 0:
        return float("nan"), 0, 0
    dof = (g["n_seeds"] - 1).sum()
    ss = ((g["n_seeds"] - 1) * g[f"std_{metric}"] ** 2).sum()
    return float(np.sqrt(ss / dof)), int(dof), len(g)


def scope_rows(stats: pd.DataFrame, scope: str) -> list[dict]:
    """One row per metric summarising the noise over the given set of configs."""
    rows = []
    for m in METRICS:
        sigma, dof, n_cfg = pooled_std(stats, m)
        rows.append(
            {
                "scope": scope,
                "metric": m,
                "pooled_std": sigma,
                # pooled_std is the RMS of the per-config stds; mean/median say
                # what a typical config looks like
                "mean_std": float(stats[f"std_{m}"].mean()),
                "median_std": float(stats[f"std_{m}"].median()),
                "dof": dof,
                "n_configs": n_cfg,
                "n_obs": int(stats["n_seeds"].sum()),
                "mean": float(stats[f"mean_{m}"].mean()),
            }
        )
    return rows


def top_configs(stats: pd.DataFrame, metric: str, frac: float = TOP_FRAC) -> pd.DataFrame:
    """The configs in the top `frac` of the landscape as ranked by `metric`."""
    k = int(round(frac * len(stats)))
    return stats.nlargest(k, f"mean_{metric}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wandb_proj", default=WANDB_PROJ)
    ap.add_argument("--out_dir", default="bolt_data/data_mixture/results")
    ap.add_argument(
        "--force_csv",
        action="store_true",
        help="Re-download from WandB even if the samples CSV already exists",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples_csv = out_dir / f"{TAG}_noise_samples.csv"
    if samples_csv.exists() and not args.force_csv:
        df = pd.read_csv(samples_csv)
        print(f"Loaded {len(df)} rows ← {samples_csv}")
    else:
        df = fetch_wandb_to_csv(args.wandb_proj, samples_csv)

    stats = config_stats(df)

    rows = scope_rows(stats, "overall")
    # the top slice of the landscape is what BO actually has to rank, so report
    # its noise separately -- ranked by each metric in turn, and by their mean
    for rank_metric in METRICS:
        rows += scope_rows(
            top_configs(stats, rank_metric), f"top25_by_{rank_metric}"
        )
    for _, r in stats.iterrows():
        for m in METRICS:
            rows.append(
                {
                    "scope": f"config_{int(r['config_idx'])}",
                    "metric": m,
                    "pooled_std": r[f"std_{m}"],
                    "mean_std": r[f"std_{m}"],
                    "median_std": r[f"std_{m}"],
                    "dof": int(r["n_seeds"] - 1),
                    "n_configs": 1,
                    "n_obs": int(r["n_seeds"]),
                    "mean": r[f"mean_{m}"],
                }
            )

    summary = pd.DataFrame(rows)
    std_csv = out_dir / f"{TAG}_noise_std.csv"
    summary.to_csv(std_csv, index=False)

    print(f"\n=== Pooled within-config noise std ({args.wandb_proj}) ===")
    with pd.option_context("display.width", 120, "display.float_format", "{:.4f}".format):
        print(summary[summary["scope"] == "overall"].to_string(index=False))
        print(f"\n--- top {int(TOP_FRAC * 100)}% of configs ---")
        print(
            summary[summary["scope"].str.startswith("top25_")].to_string(index=False)
        )
        print("\n--- per-config pooled std ---")
        print(
            summary[summary["scope"] != "overall"]
            .pivot(index="scope", columns="metric", values="pooled_std")
            .to_string()
        )
    print(f"\nSaved → {std_csv}")


if __name__ == "__main__":
    main()
