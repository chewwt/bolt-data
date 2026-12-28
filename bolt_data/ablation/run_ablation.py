"""Fit emulator models and save their held-out predictions.

Fits every (task, config, seed) on the task's training split, predicts the
held-out split, and writes under ``--results_dir``:

    preds/<task>__<config>__seed<seed>.csv   gt_<output>, pred_<output> per held-out point
    fits.csv                                 one row per fit: sizes, time, recipe, notes

Resumable: a fit whose preds file already exists is skipped. MLPs are trained
with the task's selected recipe (``models.SELECTED_MLP``) unless ``--steps`` /
``--lr`` / ``--lr_schedule`` say otherwise.

Usage (from the repo root):

    python -m bolt_data.ablation.run_ablation --tasks hpo_qwen4b \\
        --configs FeatureNet_L3_H1024,Ridge-Linear --seeds 1 \\
        --results_dir bolt_data/ablation/results/scratch

The three ablations are run by ``run_grid.sh``, ``run_families.sh`` and
``run_fidelity.sh``.
"""

import argparse
from pathlib import Path
import time

import pandas as pd
from rich.console import Console

from ..optimize.neural import get_device
from .data import POOLED_TASK, TASKS, load_task
from .models import FAMILY_CONFIGS, SELECTED_MLP, applies_to, fit_config

console = Console()


def recipe_for(task_key, args):
    """(steps, lr, lr_schedule) for MLP fits on this task."""
    sel = SELECTED_MLP[task_key]
    return (
        args.steps or sel["steps"],
        args.lr or sel["lr"],
        args.lr_schedule or sel["lr_schedule"],
    )


def run_fit(data, config, seed, args, preds_file):
    """Fit one (config, seed), save its held-out preds, return its fits.csv row."""
    is_mlp = config.startswith("FeatureNet")
    steps, lr, lr_schedule = recipe_for(data.task.key, args)
    result = fit_config(
        config,
        data.X_train,
        data.y_train,
        data.X_val,
        data.cat_indices,
        data.cat_nums,
        seed=seed,
        steps=steps,
        batch_size=args.batch_size,
        lr_schedule=lr_schedule,
        lr=lr,
        botorch_gp_max_n=args.botorch_gp_max_n,
        gp_device=args.gp_device,
    )

    preds_file.parent.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame()
    for i, name in enumerate(data.task.y_names):
        pred_df[f"gt_{name}"] = data.y_val[:, i]
        pred_df[f"pred_{name}"] = result.preds[:, i]
    pred_df.to_csv(preds_file, index=False)

    return dict(
        task=data.task.key,
        config=config,
        seed=seed,
        n_train=result.n_train_used,
        n_val=len(data.y_val),
        n_params=result.n_params,
        fit_seconds=round(result.fit_seconds, 2),
        steps=steps if is_mlp else None,
        lr=lr if is_mlp else None,
        lr_schedule=lr_schedule if is_mlp else None,
        full_tokens_only=args.full_tokens_only,
        notes=result.notes,
    )


def main():
    args = parse_args()
    import torch

    torch.set_num_threads(args.torch_threads)

    results_dir = Path(args.results_dir)
    fits_csv = results_dir / "fits.csv"
    tasks = args.tasks.split(",")
    configs = args.configs.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]

    console.print(
        f"[bold]Ablation[/] tasks={tasks} configs={configs} seeds={seeds} "
        f"mlp_device={get_device()} gp_device={args.gp_device}"
    )

    t_start = time.time()
    for task_key in tasks:
        data = load_task(
            task_key,
            strict_rows=not args.allow_row_drift,
            full_tokens_only=args.full_tokens_only,
        )
        console.print(
            f"\n[bold cyan]{task_key}[/] train {data.X_train.shape} val {data.X_val.shape} "
            f"outputs={data.task.y_names}"
        )
        if any(c.startswith("FeatureNet") for c in configs):
            steps, lr, lr_schedule = recipe_for(task_key, args)
            console.print(f"  MLP recipe: {steps} steps, lr {lr}, {lr_schedule} schedule")

        for config in configs:
            if not applies_to(config, data.task.kind):
                console.print(f"  {config:<22} [dim]n/a for {data.task.kind} tasks (skipped)[/]")
                continue
            for seed in seeds:
                preds_file = results_dir / "preds" / f"{task_key}__{config}__seed{seed}.csv"
                if preds_file.exists():
                    console.print(f"  {config:<22} seed={seed} [dim]skipped (done)[/]")
                    continue
                console.print(f"  {config:<22} seed={seed} ...")
                row = run_fit(data, config, seed, args, preds_file)
                pd.DataFrame([row]).to_csv(
                    fits_csv, mode="a", header=not fits_csv.exists(), index=False
                )

    console.print(f"\n[bold green]Done[/] in {(time.time() - t_start) / 60:.1f} min -> {results_dir}")


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--tasks", required=True,
                   help=f"comma-separated, from {list(TASKS)}, or {POOLED_TASK} "
                        f"(one emulator on both HPO model sizes)")
    p.add_argument("--configs", required=True,
                   help=f"comma-separated: FeatureNet_L<depth>_H<width> and/or {FAMILY_CONFIGS}")
    p.add_argument("--seeds", default="1,2,3,4,5", help="comma-separated random seeds")
    p.add_argument("--results_dir", required=True)
    p.add_argument("--steps", default=None, type=int,
                   help="MLP training steps (default: the task's selected recipe)")
    p.add_argument("--lr", default=None, type=float,
                   help="MLP AdamW learning rate (default: the task's selected recipe)")
    p.add_argument("--lr_schedule", default=None, choices=["constant", "cosine"],
                   help="MLP learning-rate schedule (default: the task's selected recipe)")
    p.add_argument("--batch_size", default=16, type=int)
    p.add_argument("--gp_device", default="cpu",
                   help="device the botorch GPs are fit on, e.g. cuda (default cpu)")
    p.add_argument("--botorch_gp_max_n", default=0, type=int,
                   help="subsample the GP training set to this many points; 0 = full n (default)")
    p.add_argument("--torch_threads", default=32, type=int, help="torch intra-op CPU threads")
    p.add_argument("--full_tokens_only", action="store_true",
                   help="HPO only, the 'no fidelity input' setup: train on full-token-budget "
                        "rows only and drop the token column from the inputs")
    p.add_argument("--allow_row_drift", action="store_true",
                   help="proceed even if parquet row counts differ from data.TASKS")
    return p.parse_args()


if __name__ == "__main__":
    main()
