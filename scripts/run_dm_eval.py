#!/usr/bin/env python3
"""
Streamlined Data Mixture post-optimization evaluation.

Runs four steps and appends a results row to results_summary.csv:
  1. k_fold_val        -- k-fold cross-validation R2 (3 outputs: IfEval, Math, Code)
  2. train_final_model -- trains and saves the surrogate
  3. view_val_err      -- val R2 and train R2 (3 outputs each)
  4. save_dense_preds  -- saves dense grid predictions CSV and prints best params

Saved files (model .pt, _standardize.csv, kfold scores CSV) are renamed to
{model_name}_run{N} after training to prevent overwriting on subsequent runs.

Usage (from repo root):
  python scripts/run_dm_eval.py qwen4b
  python scripts/run_dm_eval.py qwen4b --model_name FeatureNet --lr 1e-4 --lr_schedule constant --final_model_steps 1000
  python scripts/run_dm_eval.py custom \
      --save_path bolt_data/data_mixture/out_custom \
      --wandb_eval_proj my_proj_eval \
      --wandb_val_eval_proj my_proj_val_eval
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
# Preset configs
# ---------------------------------------------------------------------------
PRESETS = {
    "qwen4b": dict(
        save_path="bolt_data/data_mixture/out_qwen4b",
        wandb_eval_proj="bolt_dm_qwen4b_eval",
        wandb_val_eval_proj="bolt_dm_val_qwen4b_eval",
        emulator="Qwen/Qwen3-4B-Base",
    ),
}

SUMMARY_CSV = "results_summary.csv"
SUMMARY_COLS = [
    "timestamp",
    "emulator",
    "model_name",
    "observations",
    "final_model_steps",
    "lr",
    "lr_schedule",
    "kfold_r2_ifeval",
    "kfold_r2_math",
    "kfold_r2_code",
    "val_r2_ifeval",
    "val_r2_math",
    "val_r2_code",
    "val_rmse_ifeval",
    "val_rmse_math",
    "val_rmse_code",
    "val_spearman_ifeval",
    "val_spearman_math",
    "val_spearman_code",
    "val_spearman_sum",
    "val_spearman_top25_ifeval",
    "val_spearman_top25_math",
    "val_spearman_top25_code",
    "val_spearman_top25_sum",
    "train_r2_ifeval",
    "train_r2_math",
    "train_r2_code",
    "train_rmse_ifeval",
    "train_rmse_math",
    "train_rmse_code",
    "train_spearman_ifeval",
    "train_spearman_math",
    "train_spearman_code",
    "train_spearman_sum",
    "train_spearman_top25_ifeval",
    "train_spearman_top25_math",
    "train_spearman_top25_code",
    "train_spearman_top25_sum",
    "best_chebyshev_score",
    "best_cheby_ifeval",
    "best_cheby_math",
    "best_cheby_code",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(text):
    return ANSI_RE.sub("", text)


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
    # Steps print through rich, which emits ANSI colour whenever it decides the
    # environment supports it. That is invisible in a terminal but silently breaks
    # every regex below, so strip it before parsing rather than trusting the env.
    return strip_ansi("".join(output_lines))


def parse_obs(output):
    """train_final_model prints the count of xs (possibly 'N' or 'N M')."""
    for line in output.splitlines():
        line = line.strip()
        m = re.fullmatch(r'(\d+)(?:\s+\d+)?', line)
        if m:
            return int(m.group(1))
    return None


def parse_kfold_r2(output):
    """
    k_fold_val prints:
      0 CV R² = 0.591 ± 0.071
      1 CV R² = 0.358 ± 0.047
      2 CV R² = 0.491 ± 0.077
    Returns list of "mean ± std" strings for outputs 0, 1, 2.
    """
    results = {}
    for line in output.splitlines():
        m = re.search(r'(\d+)\s+CV R.*?=\s*([-\d.]+)\s*[±+/-]+\s*([-\d.]+)', line)
        if m:
            idx = int(m.group(1))
            results[idx] = f"{m.group(2)} ± {m.group(3)}"
    return [results.get(i) for i in range(3)]


def parse_chebyshev_best(output):
    """
    Parses the 'Best for Chebyshev:' block from save_dense_preds output.
    Returns (chebyshev_score, if_score, math_score, code_score) or Nones.
    """
    cheby_score = None
    scores = {}
    in_block = False
    for line in output.splitlines():
        if "Best for Chebyshev:" in line:
            in_block = True
            continue
        if in_block:
            m = re.search(r'^\s+score:\s*([-\d.]+)', line)
            if m:
                cheby_score = float(m.group(1))
            for key in ("if", "math", "code"):
                m = re.search(rf'^\s+{key}:\s*([-\d.]+)\s+\(baseline', line)
                if m:
                    scores[key] = float(m.group(1))
            # stop at the next "Best for" block
            if re.match(r'\s*Best for ', line) and "Chebyshev" not in line and in_block and cheby_score is not None:
                break
    return cheby_score, scores.get("if"), scores.get("math"), scores.get("code")


def parse_r2_scores(output):
    """
    view_val_err prints: r2 scores [v0 v1 v2]
    Returns list of 3 floats (or Nones).
    """
    m = re.search(r'r2 scores\s+\[([^\]]+)\]', output)
    if m:
        vals = m.group(1).split()
        try:
            return [float(v) for v in vals]
        except ValueError:
            pass
    return [None, None, None]


def parse_rmse_scores(output):
    """
    view_val_err prints: rmse scores [v0 v1 v2]
    Returns list of 3 floats (or Nones).
    """
    m = re.search(r'rmse scores\s+\[([^\]]+)\]', output)
    if m:
        try:
            return [float(v) for v in m.group(1).split()]
        except ValueError:
            pass
    return [None, None, None]


def parse_spearman(output):
    """
    view_val_err prints, globally and restricted to the top quartile of true y:
      spearman rho output 0: 0.1234
      spearman rho top25 output 0: 0.1234 (n=41)
      ...
      spearman rho (sum): 0.1234
      spearman rho top25 (sum): 0.1234 (n=40)
    Returns (global, top25), each a list [rho_0, rho_1, rho_2, rho_sum].
    """
    per_output = {"": {}, "top25 ": {}}
    rho_sum = {"": None, "top25 ": None}
    for line in output.splitlines():
        m = re.search(r'spearman rho (top25 )?output (\d+):\s*([-\d.]+)', line)
        if m:
            per_output[m.group(1) or ""][int(m.group(2))] = float(m.group(3))
        m = re.search(r'spearman rho (top25 )?\(sum\):\s*([-\d.]+)', line)
        if m:
            rho_sum[m.group(1) or ""] = float(m.group(2))
    return [
        [per_output[k].get(0), per_output[k].get(1), per_output[k].get(2), rho_sum[k]]
        for k in ("", "top25 ")
    ]


def append_summary(save_path, row, name: str = None):
    p = Path(save_path)

    if name is None:
        name = p.name.removeprefix("out_") if p.name.startswith("out_") else p.name
    
    results_dir = p.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{name}_{SUMMARY_CSV}"
    write_header = not csv_path.exists()

    # Rows are appended under a fixed header, so a SUMMARY_COLS change would silently
    # misalign an older file. Migrate it first: rewrite with the current header and
    # blanks in the columns the old rows predate.
    if not write_header:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            old_rows = list(reader)
            old_cols = reader.fieldnames
        if old_cols != SUMMARY_COLS:
            dropped = [c for c in old_cols if c not in SUMMARY_COLS
                       and any(r.get(c) for r in old_rows)]
            if dropped:
                print(f"ERROR: {csv_path.name} holds data in columns absent from "
                      f"SUMMARY_COLS: {dropped}. Refusing to drop them.", file=sys.stderr)
                sys.exit(1)
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=SUMMARY_COLS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(old_rows)
            print(f"Migrated {csv_path.name} to the current header "
                  f"({len(old_rows)} existing rows, +{len(set(SUMMARY_COLS) - set(old_cols))} columns)")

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
    print(f"  Emulator:              {row['emulator']}")
    print(f"  Model name:            {row['model_name']}")
    print(f"  Observations:          {row['observations']}")
    print(f"  K-fold R2 (IfEval):    {row['kfold_r2_ifeval']}")
    print(f"  K-fold R2 (Math):      {row['kfold_r2_math']}")
    print(f"  K-fold R2 (Code):      {row['kfold_r2_code']}")
    print(f"  Val R2   (IfEval):     {row['val_r2_ifeval']}")
    print(f"  Val R2   (Math):       {row['val_r2_math']}")
    print(f"  Val R2   (Code):       {row['val_r2_code']}")
    print(f"  Val RMSE (IF/Math/Code): {row['val_rmse_ifeval']} / {row['val_rmse_math']} / {row['val_rmse_code']}")
    print(f"  Train RMSE (IF/Math/Code): {row['train_rmse_ifeval']} / {row['train_rmse_math']} / {row['train_rmse_code']}")
    print(f"  Val Spearman (IfEval): {row['val_spearman_ifeval']}")
    print(f"  Val Spearman (Math):   {row['val_spearman_math']}")
    print(f"  Val Spearman (Code):   {row['val_spearman_code']}")
    print(f"  Val Spearman (sum):    {row['val_spearman_sum']}")
    print(f"  Val Spearman top25 (IfEval): {row['val_spearman_top25_ifeval']}")
    print(f"  Val Spearman top25 (Math):   {row['val_spearman_top25_math']}")
    print(f"  Val Spearman top25 (Code):   {row['val_spearman_top25_code']}")
    print(f"  Val Spearman top25 (sum):    {row['val_spearman_top25_sum']}")
    print(f"  Train R2 (IfEval):     {row['train_r2_ifeval']}")
    print(f"  Train R2 (Math):       {row['train_r2_math']}")
    print(f"  Train R2 (Code):       {row['train_r2_code']}")
    print(f"  Train Spearman (IF):   {row['train_spearman_ifeval']}")
    print(f"  Train Spearman (Math): {row['train_spearman_math']}")
    print(f"  Train Spearman (Code): {row['train_spearman_code']}")
    print(f"  Train Spearman (sum):  {row['train_spearman_sum']}")
    print(f"  Train Spearman top25 (IF):   {row['train_spearman_top25_ifeval']}")
    print(f"  Train Spearman top25 (Math): {row['train_spearman_top25_math']}")
    print(f"  Train Spearman top25 (Code): {row['train_spearman_top25_code']}")
    print(f"  Train Spearman top25 (sum):  {row['train_spearman_top25_sum']}")
    print(f"  Best Chebyshev score:  {row['best_chebyshev_score']}")
    print(f"  Best Cheby (IfEval):   {row['best_cheby_ifeval']}")
    print(f"  Best Cheby (Math):     {row['best_cheby_math']}")
    print(f"  Best Cheby (Code):     {row['best_cheby_code']}")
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
    parser.add_argument("--wandb_eval_proj", default=None, help="Train data wandb project")
    parser.add_argument("--wandb_val_eval_proj", default=None, help="Val data wandb project")
    parser.add_argument("--emulator", default=None, help="Emulator label for summary")
    parser.add_argument(
        "--model_name",
        default="FeatureNet_L3_H512",
        help="Model architecture (default: FeatureNet_L3_H512, the released v0.2.0 DM recipe; "
             "pass FeatureNet for the historical 2x256 model)",
    )
    parser.add_argument(
        "--final_model_steps",
        default=50000,
        type=int,
        help="Training steps for k-fold CV and final model (default: 50000, the released v0.2.0 DM recipe)",
    )
    parser.add_argument(
        "--lr",
        default=3e-4,
        type=float,
        help="AdamW learning rate (default: 3e-4, the released v0.2.0 DM recipe)",
    )
    parser.add_argument(
        "--lr_schedule",
        default="cosine",
        choices=["constant", "cosine"],
        help="LR schedule for k-fold CV and final model (default: cosine, the released v0.2.0 DM recipe)",
    )
    parser.add_argument("--n_splits", default=10, type=int, help="K-fold splits")
    parser.add_argument("--n_per_dim", default=51, type=int, help="Grid resolution for save_dense_preds")
    parser.add_argument("--seed", default=0, type=int, help="Random seed")
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Skip kfold, training and dense preds. "
             "Use --model_name to specify an existing model. "
             "Runs only val/train Spearman evaluation and saves to CSV.",
    )
    parser.add_argument(
        "--train_eval_only",
        action="store_true",
        help="Train the final model and run val/train R2 + Spearman, but skip kfold "
             "and dense preds. Those columns stay blank in the CSV row.",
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

    save_path = args.save_path or cfg.get("save_path")
    wandb_eval_proj = args.wandb_eval_proj or cfg.get("wandb_eval_proj")
    wandb_val_eval_proj = args.wandb_val_eval_proj or cfg.get("wandb_val_eval_proj")
    emulator = args.emulator or cfg.get("emulator", args.preset)

    if not save_path or not wandb_eval_proj:
        print("ERROR: save_path and wandb_eval_proj are required for 'custom' preset.", file=sys.stderr)
        sys.exit(1)

    if args.eval_only:
        model_name = args.model_name
    else:
        model_name = args.model_name  # may be renamed after training below

    model_flag = ["--model_name", model_name]

    kfold_r2 = [None, None, None]
    observations = None
    cheby_score = cheby_if = cheby_math = cheby_code = None

    if not args.eval_only:
        # ------------------------------------------------------------------
        # Step 1: K-fold cross-validation (use base model_name)
        # ------------------------------------------------------------------
        if not args.train_eval_only:
            cmd1 = [
                sys.executable, "-m", "bolt_data.data_mixture.k_fold_val",
                "--save_path", save_path,
                "--wandb_eval_proj", wandb_eval_proj,
                "--final_model_steps", str(args.final_model_steps),
                "--n_splits", str(args.n_splits),
                "--seed", str(args.seed),
                "--lr", str(args.lr),
                *model_flag,
            ]
            if args.lr_schedule == "cosine":
                cmd1 += ["--lr_schedule", args.lr_schedule]
            out1 = run_step("1. K-fold cross-validation", cmd1)
            kfold_r2 = parse_kfold_r2(out1)

        # ------------------------------------------------------------------
        # Step 2: Train final model (use base model_name)
        # ------------------------------------------------------------------
        cmd2 = [
            sys.executable, "-m", "bolt_data.data_mixture.train_final_model",
            "--save_path", save_path,
            "--wandb_eval_proj", wandb_eval_proj,
            "--final_model_steps", str(args.final_model_steps),
            "--seed", str(args.seed),
            "--lr", str(args.lr),
            *model_flag,
        ]
        if args.lr_schedule == "cosine":
            cmd2 += ["--lr_schedule", args.lr_schedule]

        # no early stopping
        # if wandb_val_eval_proj:
        #     cmd2 += ["--wandb_val_eval_proj", wandb_val_eval_proj]

        out2 = run_step("2. Train final model", cmd2)
        observations = parse_obs(out2)

        # Rename saved files to FeatureNet_obs{N} to avoid overwriting on next run
        src_base = Path(save_path)
        if observations is not None and args.model_name.startswith("FeatureNet"):
            # args.model_name is the architecture (FeatureNet, FeatureNet_L3_H512, ...);
            # the saved files get the run count appended so a later run cannot clobber them
            model_name = f"{args.model_name}_run{observations}"
            for suffix in [".pt", "_config.json", "_standardize.csv"]:
                src = src_base / f"dm_nn_model_{args.model_name}{suffix}"
                dst = src_base / f"dm_nn_model_{model_name}{suffix}"
                if src.exists():
                    src.rename(dst)
                    print(f"Renamed {src.name} -> {dst.name}")
            # Also rename kfold scores CSV
            kfold_src = src_base / f"dm_kfold_{args.n_splits}_scores.csv"
            kfold_dst = src_base / f"dm_kfold_{args.n_splits}_scores_run{observations}.csv"
            if kfold_src.exists():
                kfold_src.rename(kfold_dst)
                print(f"Renamed {kfold_src.name} -> {kfold_dst.name}")
        else:
            model_name = args.model_name

        model_flag = ["--model_name", model_name]

    # ------------------------------------------------------------------
    # Step 3a: Val R2
    # ------------------------------------------------------------------
    val_r2 = [None, None, None]
    val_rmse = [None, None, None]
    val_spearman = [None, None, None, None]
    val_spearman_top25 = [None, None, None, None]
    if wandb_val_eval_proj:
        cmd3a = [
            sys.executable, "-m", "bolt_data.data_mixture.view_val_err",
            "--save_path", save_path,
            "--wandb_eval_proj", wandb_val_eval_proj,
            *model_flag,
        ]
        out3a = run_step("3a. Val R2", cmd3a)
        val_r2 = parse_r2_scores(out3a)
        val_rmse = parse_rmse_scores(out3a)
        val_spearman, val_spearman_top25 = parse_spearman(out3a)

    # ------------------------------------------------------------------
    # Step 3b: Train R2
    # ------------------------------------------------------------------
    cmd3b = [
        sys.executable, "-m", "bolt_data.data_mixture.view_val_err",
        "--save_path", save_path,
        "--wandb_eval_proj", wandb_eval_proj,
        "--split", "train",
        *model_flag,
    ]
    out3b = run_step("3b. Train R2", cmd3b)
    train_r2 = parse_r2_scores(out3b)
    train_rmse = parse_rmse_scores(out3b)
    train_spearman, train_spearman_top25 = parse_spearman(out3b)

    if not args.eval_only and not args.train_eval_only:
        # ------------------------------------------------------------------
        # Step 4: Save dense predictions
        # ------------------------------------------------------------------
        cmd4 = [
            sys.executable, "-m", "bolt_data.data_mixture.save_dense_preds",
            "--save_path", save_path,
            "--n_per_dim", str(args.n_per_dim),
            *model_flag,
        ]
        out4 = run_step("4. Save dense predictions", cmd4)
        cheby_score, cheby_if, cheby_math, cheby_code = parse_chebyshev_best(out4)

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "emulator": emulator,
        "model_name": model_name,
        "observations": observations,
        "final_model_steps": args.final_model_steps,
        "lr": args.lr,
        "lr_schedule": args.lr_schedule or "constant",
        "kfold_r2_ifeval": kfold_r2[0],
        "kfold_r2_math": kfold_r2[1],
        "kfold_r2_code": kfold_r2[2],
        "val_r2_ifeval": val_r2[0],
        "val_r2_math": val_r2[1],
        "val_r2_code": val_r2[2],
        "val_rmse_ifeval": val_rmse[0],
        "val_rmse_math": val_rmse[1],
        "val_rmse_code": val_rmse[2],
        "val_spearman_ifeval": val_spearman[0],
        "val_spearman_math": val_spearman[1],
        "val_spearman_code": val_spearman[2],
        "val_spearman_sum": val_spearman[3],
        "val_spearman_top25_ifeval": val_spearman_top25[0],
        "val_spearman_top25_math": val_spearman_top25[1],
        "val_spearman_top25_code": val_spearman_top25[2],
        "val_spearman_top25_sum": val_spearman_top25[3],
        "train_r2_ifeval": train_r2[0],
        "train_r2_math": train_r2[1],
        "train_r2_code": train_r2[2],
        "train_rmse_ifeval": train_rmse[0],
        "train_rmse_math": train_rmse[1],
        "train_rmse_code": train_rmse[2],
        "train_spearman_ifeval": train_spearman[0],
        "train_spearman_math": train_spearman[1],
        "train_spearman_code": train_spearman[2],
        "train_spearman_sum": train_spearman[3],
        "train_spearman_top25_ifeval": train_spearman_top25[0],
        "train_spearman_top25_math": train_spearman_top25[1],
        "train_spearman_top25_code": train_spearman_top25[2],
        "train_spearman_top25_sum": train_spearman_top25[3],
        "best_chebyshev_score": cheby_score,
        "best_cheby_ifeval": cheby_if,
        "best_cheby_math": cheby_math,
        "best_cheby_code": cheby_code,
    }

    print_summary_table(row)
    append_summary(save_path, row, name=args.preset if args.preset != "custom" else None)


if __name__ == "__main__":
    main()
