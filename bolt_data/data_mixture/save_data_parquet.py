"""Pull data mixture data from WandB and save as a parquet file.

Each row is one training run (one mixture evaluation).
Columns are the 6 mixture proportions and the 3 eval scores.

Usage:
    python -m bolt_data.data_mixture.save_data_parquet \
        --save_path bolt_data/data_mixture/out_qwen4b \
        --wandb_eval_proj bolt_dm_qwen4b_eval
"""

import argparse
from pathlib import Path
import pandas as pd
import wandb


def pull_data(wandb_eval_proj: str) -> pd.DataFrame:
    # The samples projects put the sample identity in the WandB run name
    # (run_{config_idx}_sample{seed}); cfg["run_name"] does not carry it for the
    # sample0 stubs, which keep the source config's name.
    use_wandb_run_name = "samples" in wandb_eval_proj

    api = wandb.Api(timeout=600)

    eval_runs = list(api.runs(path=wandb_eval_proj))

    rows = []
    for run in eval_runs:
        cfg = run.config

        # skip placeholder / temp runs
        if cfg.get("run_name", run.name).startswith("__"):
            continue

        summary = run.summary

        try:
            res_if = float(summary["eval/ifeval/accuracy/mean"])
            res_math = float(summary["eval/minerva_math500/accuracy/mean"])
            res_code = float(summary["eval/mbpp_plus_instruct/accuracy/mean"])
        except (KeyError, TypeError):
            continue

        row = {
            "run_name": cfg.get("run_name", run.name),
            # mixture proportions — token bucket 1 (0–5M tokens)
            "if_prop1": cfg.get("if_prop1"),
            "math_prop1": cfg.get("math_prop1"),
            "code_prop1": cfg.get("code_prop1"),
            # mixture proportions — token bucket 2 (5–10M tokens)
            "if_prop2": cfg.get("if_prop2"),
            "math_prop2": cfg.get("math_prop2"),
            "code_prop2": cfg.get("code_prop2"),
            # eval scores
            "eval/ifeval/accuracy/mean": res_if,
            "eval/minerva_math500/accuracy/mean": res_math,
            "eval/mbpp_plus_instruct/accuracy/mean": res_code,
        }
        if use_wandb_run_name:
            row["run_name"] = run.name

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Save data mixture WandB data as a parquet file."
    )
    parser.add_argument(
        "--save_path",
        required=True,
        type=str,
        help="Directory to save data.parquet",
    )
    parser.add_argument(
        "--wandb_eval_proj",
        required=True,
        type=str,
        help="WandB eval project name (source of mixture params and eval scores)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite data.parquet if it already exists",
    )
    args = parser.parse_args()

    out_path = Path(args.save_path) / "data.parquet"
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"{out_path} already exists. Use --overwrite to overwrite.")

    df = pull_data(args.wandb_eval_proj)
    df = df.replace("NaN", float("nan"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(df.dtypes.to_string())


if __name__ == "__main__":
    main()
