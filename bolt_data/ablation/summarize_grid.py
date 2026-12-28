"""MLP depth x width sweep table (one task per call).

Mean ± sd over seeds of R2, Spearman rho, rho25 (top quartile of the true
objective) and, for HPO, rho_mt (full token budget), on the held-out set. For
DMO each metric is the unweighted mean over the three objectives. The selected
cell (``models.SELECTED_MLP``) is in bold.

    python -m bolt_data.ablation.summarize_grid --task hpo_qwen4b

Reads ``<results_dir>/metrics.csv``, recomputing it first if ``preds/`` from
``run_grid.sh`` is there.
"""

import argparse
import re

from .data import TASKS
from .metrics import METRICS, cell, collect, seed_stats
from .models import SELECTED_MLP

HEADERS = {"r2": "R²", "rho": "ρ", "rho25": "ρ25", "rho_mt": "ρmt"}


def depth_width(config):
    m = re.fullmatch(r"FeatureNet_L(\d+)_H(\d+)", config)
    return int(m.group(1)), int(m.group(2))


def grid_table(d, task_key):
    mean, sd = seed_stats(d)
    metrics = [m for m in METRICS if mean[m].notna().any()]
    lines = ["| Depth | Width | " + " | ".join(HEADERS[m] for m in metrics) + " |",
             "|---|---|" + "---|" * len(metrics)]
    for config in sorted(mean.index, key=depth_width):
        depth, width = depth_width(config)
        row = [str(depth), str(width)] + [cell(mean.loc[config, m], sd.loc[config, m]) for m in metrics]
        if config == SELECTED_MLP[task_key]["config"]:
            row = [f"**{c}**" for c in row]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--results_dir", default=None,
                   help="default: the task's grid dir, bolt_data/ablation/results/grid/<task>")
    args = p.parse_args()

    results_dir = args.results_dir or SELECTED_MLP[args.task]["results_dir"]
    d = collect(results_dir, [args.task])
    d = d[d.config.str.startswith("FeatureNet")]
    print(f"{args.task}: {d.seed.nunique()} seeds per cell\n")
    print(grid_table(d, args.task))


if __name__ == "__main__":
    main()
