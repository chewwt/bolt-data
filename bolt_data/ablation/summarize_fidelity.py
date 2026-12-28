"""Fidelity-input ablation table (HPO).

Three ways to train the HPO emulator, scored per model size on its own held-out set:

  no_fidelity  (1) no fidelity input: one emulator per size, trained on
                   full-token-budget rows only, token column dropped
  token        (2) token input: one emulator per size, trained on every
                   checkpoint -- the selected cell of the architecture grid
  shared       (3) token + model-size inputs: one emulator for both sizes

*All checkpoints*: R2, rho and rho25 over every held-out point. *Final
checkpoint*: R2, rho and RMSE over the last checkpoint of each held-out run
that reaches the full token budget. (1) has no token input, so it is scored at
the full budget only. Mean over seeds.

    python -m bolt_data.ablation.summarize_fidelity

Reads ``<results_dir>/metrics.csv``, recomputing it first if the predictions
from ``run_fidelity.sh`` (and ``run_grid.sh``, for (2)) are there.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import POOLED_COMPONENTS, POOLED_TASK, TASKS, TOKEN_COL, full_token_mask
from .metrics import load_preds, r2, rho, rmse, score
from .models import SELECTED_MLP

RESULTS_DIR = "bolt_data/ablation/results/fidelity"

TASK_LABELS = {"hpo_qwen4b": "HPO-4B", "hpo_qwen8b": "HPO-8B"}
SETUP_LABELS = {
    "no_fidelity": "(1) No fidelity input",
    "token": "(2) Token input: per size (ours)",
    "shared": "(3) Token + model-size: shared",
}
# (column, header, decimals)
COLUMNS = [
    ("r2", "R² ↑ (all)", 3),
    ("rho", "ρ ↑ (all)", 3),
    ("rho25", "ρ25 ↑ (all)", 3),
    ("final_r2", "R² ↑ (final)", 3),
    ("final_rho", "ρ ↑ (final)", 3),
    ("final_rmse", "RMSE ↓ (final)", 4),
]


def final_checkpoint_mask(val_df):
    """The last checkpoint of each held-out run that reaches the full token budget."""
    full = val_df[full_token_mask(val_df)]
    last = np.zeros(len(val_df), dtype=bool)
    last[full.groupby("run_name")[TOKEN_COL].idxmax().to_numpy()] = True
    return last


def collect(results_dir, seeds):
    """One row per (task, setup, seed), from the saved held-out predictions."""
    results_dir = Path(results_dir)
    rows, offset = [], 0
    for task_key in POOLED_COMPONENTS:
        task, sel = TASKS[task_key], SELECTED_MLP[task_key]
        name = task.y_names[0]
        val_df = pd.read_parquet(task.val_parquet).reset_index(drop=True)
        final = final_checkpoint_mask(val_df)
        # the shared emulator's preds stack the held-out sets in POOLED_COMPONENTS order
        block = slice(offset, offset + len(val_df))
        offset += len(val_df)
        sources = {
            "no_fidelity": (results_dir / "no_fidelity", task_key, sel["config"], slice(None)),
            "token": (sel["results_dir"], task_key, sel["config"], slice(None)),
            "shared": (results_dir / "shared", POOLED_TASK, SELECTED_MLP[POOLED_TASK]["config"], block),
        }
        for setup, (d, key, config, block_rows) in sources.items():
            for seed in seeds:
                df = load_preds(d, key, config, seed)
                t = df[f"gt_{name}"].to_numpy()[block_rows]
                p = df[f"pred_{name}"].to_numpy()[block_rows]
                if len(t) != len(val_df) or not np.allclose(t, val_df[task.y_cols[0]].to_numpy()):
                    raise SystemExit(f"{d}: preds for {task_key} are not row-aligned with {task.val_parquet}")
                row = dict(task=task_key, setup=setup, seed=seed)
                if setup != "no_fidelity":
                    row.update(score(t, p))
                row.update(final_r2=r2(t[final], p[final]), final_rho=rho(t[final], p[final]),
                           final_rmse=rmse(t[final], p[final]))
                rows.append(row)
    return pd.DataFrame(rows).reindex(columns=["task", "setup", "seed"] + [c for c, _, _ in COLUMNS])


def fidelity_table(d):
    mean = d.groupby(["task", "setup"])[[c for c, _, _ in COLUMNS]].mean()
    lines = ["| Task | Training setup | " + " | ".join(h for _, h, _ in COLUMNS) + " |",
             "|---|---|" + "---:|" * len(COLUMNS)]
    for task_key in POOLED_COMPONENTS:
        for setup, label in SETUP_LABELS.items():
            cells = [("--" if pd.isna(v) else f"{v:.{nd}f}")
                     for v, nd in ((mean.loc[(task_key, setup), c], nd) for c, _, nd in COLUMNS)]
            lines.append(f"| {TASK_LABELS[task_key]} | {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default=RESULTS_DIR)
    p.add_argument("--seeds", default="1,2,3,4,5", help="comma-separated")
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    csv = results_dir / "metrics.csv"
    if (results_dir / "shared" / "preds").is_dir():
        collect(results_dir, [int(s) for s in args.seeds.split(",")]).to_csv(csv, index=False)
    if not csv.exists():
        raise SystemExit(f"Neither {results_dir / 'shared' / 'preds'} nor {csv} exists; run run_fidelity.sh first.")
    d = pd.read_csv(csv)
    print(f"Mean over {d.seed.nunique()} seeds\n")
    print(fidelity_table(d))


if __name__ == "__main__":
    main()
