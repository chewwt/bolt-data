#!/usr/bin/env python3
"""
Streamlined HPO post-optimization evaluation.

Runs four steps and appends a results row to results_summary.csv:
  1. k_fold_val         -- k-fold cross-validation R2 and Spearman
  2. train_final_model  -- trains and saves the surrogate
  3. view_val_err       -- val set errors (and optionally train set for train R2)
  4. save_dense_preds   -- dense grid search for best predicted point

Usage (from repo root):
  python scripts/run_hpo_eval.py qwen4b
  python scripts/run_hpo_eval.py qwen8b
  python scripts/run_hpo_eval.py qwen8b --model_name FeatureNet --final_model_steps 5000
  python scripts/run_hpo_eval.py custom \
      --save_path bolt_data/hyperparam_opt/out_custom \
      --wandb_eval_proj my_proj_eval \
      --wandb_val_eval_proj my_proj_val_eval \
      --wandb_train_eval_proj my_proj_train_eval
"""

import argparse
import csv
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Preset configs matching the existing wandb/save_path conventions
# ---------------------------------------------------------------------------
PRESETS = {
    "qwen8b": dict(
        save_path="bolt_data/hyperparam_opt/out_qwen8b",
        wandb_eval_proj="bolt_hpo_qwen8b_eval",
        wandb_val_eval_proj="bolt_hpo_val_qwen8b_eval",
        wandb_train_eval_proj="bolt_hpo_qwen8b_eval",
        emulator="Qwen/Qwen3-8B-Base",
        final_model_steps=20000,
        lr_schedule="constant",
    ),
    "qwen4b": dict(
        save_path="bolt_data/hyperparam_opt/out_qwen4b",
        wandb_eval_proj="bolt_hpo_qwen4b_eval",
        wandb_val_eval_proj="bolt_hpo_val_qwen4b_eval",
        wandb_train_eval_proj="bolt_hpo_qwen4b_eval",
        emulator="Qwen/Qwen3-4B-Base",
        final_model_steps=4000,
        lr_schedule="cosine",
    ),
}

SUMMARY_CSV = "results_summary.csv"
SUMMARY_COLS = [
    "timestamp",
    "emulator",
    "model_name",
    "runs",
    "observations",
    "final_model_steps",
    "kfold_r2",
    "kfold_spearman",
    "val_r2",
    "val_spearman",
    "val_rmse",
    "train_r2",
    "train_spearman",
    "train_rmse",
    "pct_err_gt_005",
    "n_err_gt_005",
    "n_val_obs",
    "err_99pct",
    "dense_pred_std",
    "dense_pred_score",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def run_step(label, cmd):
    print(f"\n{'='*64}")
    print(f"Step: {label}")
    print(f"  {' '.join(cmd)}")
    print("=" * 64)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env
    )
    output_lines = []
    for line in process.stdout:
        print(line, end="", flush=True)
        output_lines.append(line)
    process.wait()
    if process.returncode != 0:
        print(f"ERROR: step '{label}' exited with code {process.returncode}", file=sys.stderr)
        sys.exit(1)
    # The steps print through rich, which emits SGR colour codes even when its
    # output is a pipe. Left in, they sit between a label and its number and
    # every parser below silently misses, writing a summary row of Nones.
    return _ANSI_RE.sub("", "".join(output_lines))


def parse_kfold_r2(output):
    """
    k_fold_val prints: CV R² = 0.815 ± 0.023
    Returns "mean ± std" string or None.
    """
    m = re.search(r'CV R.*?=\s*([-\d.]+)\s*[±+/-]+\s*([-\d.]+)', output)
    if m:
        return f"{m.group(1)} ± {m.group(2)}"
    return None


def parse_kfold_spearman(output):
    """
    k_fold_val prints: CV Spearman = 0.900 ± 0.015
    Returns "mean ± std" string or None.
    """
    m = re.search(r'CV Spearman\s*=\s*([-\d.]+)\s*[±+/-]+\s*([-\d.]+)', output)
    if m:
        return f"{m.group(1)} ± {m.group(2)}"
    return None


def parse_runs_and_obs(output):
    """train_final_model prints 'n_runs: N, n_obs: M'."""
    m = re.search(r'n_runs:\s*(\d+),\s*n_obs:\s*(\d+)', output)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


def parse_r2(output):
    m = re.search(r'r2 scores\s+([-\d.]+)', output)
    return float(m.group(1)) if m else None


def parse_spearman(output):
    m = re.search(r'spearman rho:\s*([-\d.]+)', output)
    return float(m.group(1)) if m else None


def parse_rmse(output):
    """view_val_err prints: rmse: 0.012345"""
    m = re.search(r'^rmse:\s*([-\d.eE]+)', output, flags=re.M)
    return float(m.group(1)) if m else None


def parse_high_resi(output):
    m = re.search(
        r'percentage of points with resi > 0\.05:\s+([\d.]+)\s+\((\d+)/(\d+)\)',
        output,
    )
    if m:
        return float(m.group(1)), int(m.group(2)), int(m.group(3))
    return None, None, None


def parse_99pct(output):
    m = re.search(r'resi at 99 percentile\s+([\d.]+)', output)
    return float(m.group(1)) if m else None


def parse_best_point(output):
    """save_dense_preds last print: array best_params preds[max_i] predicted_score"""
    # Find the last line that ends with two floats separated by space
    for line in reversed(output.strip().splitlines()):
        # Match two floats at the end of the line (possibly after dict/array)
        m = re.search(r'([-\d.]+)\s+([-\d.]+)\s*$', line)
        if m:
            return float(m.group(1)), float(m.group(2))
    return None, None


def append_summary(save_path, row):
    p = Path(save_path)
    name = p.name.removeprefix("out_") if p.name.startswith("out_") else p.name
    results_dir = p.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{name}_{SUMMARY_CSV}"
    write_header = not csv_path.exists()
    # Rows are appended under a fixed header, so a SUMMARY_COLS change would
    # misalign an older file. Migrate it first: rewrite with the current header
    # and blanks in the columns the old rows predate.
    if not write_header:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            old_rows = list(reader)
            old_cols = reader.fieldnames
        if old_cols != SUMMARY_COLS:
            dropped = [c for c in old_cols if c not in SUMMARY_COLS
                       and any(r.get(c) for r in old_rows)]
            if dropped:
                raise ValueError(
                    f"{csv_path} holds data in columns absent from SUMMARY_COLS: "
                    f"{dropped}. Refusing to drop them."
                )
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=SUMMARY_COLS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(old_rows)
            print(f"Migrated {csv_path.name} to the current header "
                  f"({len(old_rows)} existing rows, "
                  f"+{len(set(SUMMARY_COLS) - set(old_cols))} columns)")
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"\nResults appended to {csv_path}")


def print_summary_table(row):
    print("\n" + "=" * 64)
    print("Results Summary")
    print("=" * 64)
    print(f"  Emulator:                    {row['emulator']}")
    print(f"  Model name:                  {row['model_name']}")
    print(f"  Runs:                        {row['runs']}")
    print(f"  Observations:                {row['observations']}")
    print(f"  K-fold R2:                   {row['kfold_r2']}")
    print(f"  K-fold Spearman:             {row['kfold_spearman']}")
    print(f"  Val R2:                      {row['val_r2']}")
    print(f"  Val Spearman:                {row['val_spearman']}")
    print(f"  Val RMSE:                    {row['val_rmse']}")
    print(f"  Train R2:                    {row['train_r2']}")
    print(f"  Train Spearman:              {row['train_spearman']}")
    print(f"  Train RMSE:                  {row['train_rmse']}")
    print(f"  Proportion error > 0.05:     {row['pct_err_gt_005']} ({row['n_err_gt_005']}/{row['n_val_obs']})")
    print(f"  Error at 99th percentile:    {row['err_99pct']}")
    print(f"  Dense grid best (std/score): {row['dense_pred_std']}, {row['dense_pred_score']}")
    print("=" * 64)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "preset",
        choices=list(PRESETS.keys()) + ["custom"],
        help="Model preset or 'custom' to specify all paths manually",
    )
    parser.add_argument("--save_path", default=None)
    parser.add_argument("--wandb_eval_proj", default=None, help="Train eval wandb project")
    parser.add_argument("--wandb_val_eval_proj", default=None, help="Val eval wandb project (for val R2 / step 3a)")
    parser.add_argument("--wandb_train_eval_proj", default=None, help="Train eval wandb project for train R2 (step 3b)")
    parser.add_argument("--emulator", default=None, help="Emulator label for summary (e.g. Qwen/Qwen3-4B-Base)")
    parser.add_argument(
        "--model_name",
        default="FeatureNet_L3_H1024",
        help="Model architecture (default: FeatureNet_L3_H1024, the released v0.2.0 architecture; "
             "pass FeatureNet for the historical 2x256 model)",
    )
    parser.add_argument(
        "--final_model_steps",
        default=None,
        type=int,
        help="Training steps for k-fold CV and final model (default: preset v0.2.0 recipe — "
             "4000 for qwen4b, 20000 for qwen8b, 4000 otherwise)",
    )
    parser.add_argument(
        "--lr_schedule",
        default=None,
        choices=["constant", "cosine"],
        help="LR schedule for the MLP fit (default: preset v0.2.0 recipe — cosine for qwen4b, "
             "constant for qwen8b, cosine otherwise). Must match the schedule the architecture/recipe was selected at.",
    )
    parser.add_argument("--n_splits", default=10, type=int, help="K-fold splits")
    parser.add_argument("--seed", default=0, type=int, help="Random seed")
    parser.add_argument(
        "--force_cache",
        action="store_true",
        help="Use WandB data cache if it exists without checking whether it is up-to-date",
    )
    parser.add_argument(
        "--batch_size",
        default=16,
        type=int,
        help="Batch size for train_model (passed to k-fold CV step)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.preset != "custom":
        cfg = PRESETS[args.preset].copy()
    else:
        cfg = {}

    # Command-line args override preset values
    save_path = args.save_path or cfg.get("save_path")
    wandb_eval_proj = args.wandb_eval_proj or cfg.get("wandb_eval_proj")
    wandb_val_eval_proj = args.wandb_val_eval_proj or cfg.get("wandb_val_eval_proj")
    wandb_train_eval_proj = args.wandb_train_eval_proj or cfg.get("wandb_train_eval_proj")
    emulator = args.emulator or cfg.get("emulator", args.preset)
    final_model_steps = (
        args.final_model_steps
        if args.final_model_steps is not None
        else cfg.get("final_model_steps", 4000)
    )
    lr_schedule = (
        args.lr_schedule
        if args.lr_schedule is not None
        else cfg.get("lr_schedule", "cosine")
    )

    if not save_path or not wandb_eval_proj:
        print("ERROR: save_path and wandb_eval_proj are required for 'custom' preset.", file=sys.stderr)
        sys.exit(1)

    # ------------------------------------------------------------------
    # Build shared flags (used by all steps)
    # ------------------------------------------------------------------
    model_flag = ["--model_name", args.model_name] if args.model_name else []

    force_cache_flag = ["--force_cache"] if args.force_cache else []

    # Sub-commands accept only --lr_schedule cosine; omitting the flag selects
    # train_model's constant-LR default.
    sched_flag = ["--lr_schedule", lr_schedule] if lr_schedule == "cosine" else []

    # ------------------------------------------------------------------
    # Step 1: K-fold cross-validation
    # ------------------------------------------------------------------
    cmd_kf = [
        sys.executable, "-m", "bolt_data.hyperparam_opt.k_fold_val",
        "--save_path", save_path,
        "--wandb_eval_proj", wandb_eval_proj,
        "--final_model_steps", str(final_model_steps),
        "--n_splits", str(args.n_splits),
        "--seed", str(args.seed),
        "--cache_path", save_path,
        "--batch_size", str(args.batch_size),
        *force_cache_flag,
        *sched_flag,
        *model_flag,
    ]
    out_kf = run_step("1. K-fold cross-validation", cmd_kf)
    kfold_r2 = parse_kfold_r2(out_kf)
    kfold_spearman = parse_kfold_spearman(out_kf)

    # ------------------------------------------------------------------
    # Step 2: Train final model (always save under base model_name first)
    # ------------------------------------------------------------------
    cmd1 = [
        sys.executable, "-m", "bolt_data.hyperparam_opt.train_final_model",
        "--save_path", save_path,
        "--wandb_eval_proj", wandb_eval_proj,
        "--final_model_steps", str(final_model_steps),
        "--seed", str(args.seed),
        "--cache_path", save_path,
        *force_cache_flag,
        *sched_flag,
        *model_flag,
    ]

    # no early stopping
    # if wandb_val_eval_proj:
    #     cmd1 += ["--wandb_val_eval_proj", wandb_val_eval_proj]

    out1 = run_step("2. Train final model", cmd1)
    n_runs, observations = parse_runs_and_obs(out1)

    # Rename saved files to {arch}_run{N} so a later run cannot overwrite this
    # checkpoint. Any FeatureNet* architecture qualifies, not just the plain
    # 2x256 one — matching run_dm_eval.py, which names e.g.
    # FeatureNet_L3_H512_run5931. args.model_name is the architecture; the
    # renamed label is the checkpoint. Note the HPO count is runs, where DM's
    # is observations.
    if n_runs is not None and args.model_name.startswith("FeatureNet"):
        model_name = f"{args.model_name}_run{n_runs}"
        src_base = Path(save_path)
        for suffix in [".pt", "_config.json", "_standardize.csv"]:
            src = src_base / f"hpo_nn_model_{args.model_name}{suffix}"
            dst = src_base / f"hpo_nn_model_{model_name}{suffix}"
            if src.exists():
                src.rename(dst)
                print(f"Renamed {src.name} -> {dst.name}")
        
        # Also rename kfold scores CSV
        arch_tag = "" if args.model_name == "FeatureNet" else f"_{args.model_name}"
        kfold_src = src_base / f"hpo_kfold_{args.n_splits}_scores.csv"
        kfold_dst = src_base / (
            f"hpo_kfold_{args.n_splits}"
            f"_scores{arch_tag}_run{n_runs}.csv"
        )
        if kfold_src.exists():
            kfold_src.rename(kfold_dst)
            print(f"Renamed {kfold_src.name} -> {kfold_dst.name}")
    else:
        model_name = args.model_name

    model_flag = ["--model_name", model_name] if model_name else []

    # ------------------------------------------------------------------
    # Step 3a: Val set errors  (use val_eval_proj if available, else eval_proj)
    # ------------------------------------------------------------------
    val_err_proj = wandb_val_eval_proj or wandb_eval_proj

    cmd2 = [
        sys.executable, "-m", "bolt_data.hyperparam_opt.view_val_err",
        "--save_path", save_path,
        "--wandb_eval_proj", val_err_proj,
        "--cache_path", save_path,
        *force_cache_flag,
        *model_flag,
    ]
    out2 = run_step("3a. Val set errors", cmd2)

    val_r2 = parse_r2(out2)
    val_spearman = parse_spearman(out2)
    val_rmse = parse_rmse(out2)
    pct_err, n_err, n_val_obs = parse_high_resi(out2)
    err_99 = parse_99pct(out2)

    # ------------------------------------------------------------------
    # Step 3b: Train set R2 (optional)
    # ------------------------------------------------------------------
    train_r2 = None
    train_spearman = None
    train_rmse = None
    if wandb_train_eval_proj and wandb_train_eval_proj != val_err_proj:
        cmd2b = [
            sys.executable, "-m", "bolt_data.hyperparam_opt.view_val_err",
            "--save_path", save_path,
            "--split", "train",
            "--wandb_eval_proj", wandb_train_eval_proj,
            "--cache_path", save_path,
            *force_cache_flag,
            *model_flag,
        ]
        out2b = run_step("3b. Train set R2", cmd2b)
        train_r2 = parse_r2(out2b)
        train_spearman = parse_spearman(out2b)
        train_rmse = parse_rmse(out2b)

    # ------------------------------------------------------------------
    # Step 4: Dense predictions — best point
    # ------------------------------------------------------------------
    cmd3 = [
        sys.executable, "-m", "bolt_data.hyperparam_opt.save_dense_preds",
        "--save_path", save_path,
        *model_flag,
    ]
    out3 = run_step("4. Dense predictions", cmd3)

    dense_std, dense_score = parse_best_point(out3)

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "emulator": emulator,
        "model_name": model_name,
        "runs": n_runs,
        "observations": observations,
        "final_model_steps": final_model_steps,
        "kfold_r2": kfold_r2,
        "kfold_spearman": kfold_spearman,
        "val_r2": val_r2,
        "val_spearman": val_spearman,
        "val_rmse": val_rmse,
        "train_r2": train_r2,
        "train_spearman": train_spearman,
        "train_rmse": train_rmse,
        "pct_err_gt_005": pct_err,
        "n_err_gt_005": n_err,
        "n_val_obs": n_val_obs,
        "err_99pct": err_99,
        "dense_pred_std": dense_std,
        "dense_pred_score": dense_score,
    }

    print_summary_table(row)
    append_summary(save_path, row)


if __name__ == "__main__":
    main()
