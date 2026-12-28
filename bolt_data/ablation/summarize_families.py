"""Emulator model-family comparison table.

One panel per task: the selected MLP (read from its architecture-grid results,
not refit) against ridge, kernel ridge, GPs, tree ensembles and the parametric
scaling / mixing laws, on the same held-out set. Seed-dependent models report
mean ± sd over seeds; the deterministic ones are fit once.

    python -m bolt_data.ablation.summarize_families

Reads ``<results_dir>/metrics.csv``, recomputing it first if ``preds/`` from
``run_families.sh`` is there.
"""

import argparse

from .data import TASKS
from .metrics import METRICS, cell, collect, seed_stats
from .models import FAMILY_CONFIGS, SELECTED_MLP, applies_to
from .summarize_grid import HEADERS, depth_width

RESULTS_DIR = "bolt_data/ablation/results/families"

TASK_LABELS = {"hpo_qwen4b": "HPO, Qwen3-4B", "hpo_qwen8b": "HPO, Qwen3-8B", "dm_qwen4b": "DMO, Qwen3-4B"}
MODEL_LABELS = {
    "Ridge-Linear": "Ridge (linear)",
    "Ridge-Quadratic": "Ridge (quadratic)",
    "KRR-RBF": "Kernel ridge (RBF)",
    "KRR-Laplacian": "Kernel ridge (Laplacian)",
    "GP-RBF": "GP (RBF, ARD)",
    "GP-Matern52": "GP (Matérn-5/2, ARD)",
    "RandomForest": "Random forest",
    "HistGradientBoosting": "Gradient boosting",
    "ScalingLaw-Linear": "Scaling law (linear φ)",
    "ScalingLaw-Quadratic": "Scaling law (quadratic φ)",
    "MixingLaw-Linear": "Mixing law (linear φ)",
    "MixingLaw-Quadratic": "Mixing law (quadratic φ)",
}


def family_table(families, tasks):
    lines = ["| Model | " + " | ".join(HEADERS[m] for m in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for task_key in tasks:
        sel = SELECTED_MLP[task_key]
        mlp = collect(sel["results_dir"], [task_key])
        mlp = mlp[mlp.config == sel["config"]]
        if mlp.empty:
            raise SystemExit(f"{sel['config']} is not in {sel['results_dir']}; run run_grid.sh first.")
        depth, width = depth_width(sel["config"])
        panel = [(f"MLP (selected, {depth}×{width})", mlp)]
        fam = families[families.task == task_key]
        for config in FAMILY_CONFIGS:
            if applies_to(config, TASKS[task_key].kind) and (fam.config == config).any():
                panel.append((MODEL_LABELS[config], fam[fam.config == config]))

        lines.append(f"| *{TASK_LABELS[task_key]}* |" + " |" * len(METRICS))
        for label, d in panel:
            mean, sd = seed_stats(d)
            lines.append(f"| {label} | " + " | ".join(cell(mean[m].iloc[0], sd[m].iloc[0]) for m in METRICS) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default=RESULTS_DIR)
    p.add_argument("--tasks", default=",".join(TASKS), help="comma-separated")
    args = p.parse_args()

    tasks = args.tasks.split(",")
    print(family_table(collect(args.results_dir, tasks), tasks))


if __name__ == "__main__":
    main()
