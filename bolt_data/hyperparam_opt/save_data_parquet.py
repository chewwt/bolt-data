"""Pull HPO data from WandB and save as a parquet file.

Each row is one checkpoint evaluation of one training run.
Columns are human-readable hyperparams, checkpoint stats, and eval scores.

Usage:
    python -m bolt_data.hyperparam_opt.save_data_parquet \
        --save_path bolt_data/hyperparam_opt/out_qwen4b \
        --wandb_eval_proj bolt_hpo_qwen4b_eval
"""

import argparse
from pathlib import Path
import pandas as pd
import wandb


def pull_data(wandb_eval_proj: str) -> pd.DataFrame:
    # When pulling from a *samples* WandB project, use the WandB run name directly
    # rather than cfg["run_name"].
    use_wandb_run_name = "samples" in wandb_eval_proj

    api = wandb.Api(timeout=600)

    eval_runs = list(api.runs(path=wandb_eval_proj))

    rows = []
    for run in eval_runs:
        cfg = run.config

        # skip placeholder / temp runs
        if cfg.get("run_name", run.name).startswith("__"):
            continue

        run_name = run.name if use_wandb_run_name else cfg.get("run_name", run.name)

        base_config = {
            "run_name": run_name,
            "base_model": cfg.get("base_model") or cfg.get("_name_or_path"),
            # LoRA / training hyperparams
            "learning_rate": cfg.get("learning_rate"),
            "per_device_train_batch_size": cfg.get("per_device_train_batch_size"),
            "gradient_accumulation_steps": 1,
            "n_devices": 2,
            "lora_r": cfg.get("lora_r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "lora_dropout": cfg.get("lora_dropout"),
            "lora_layers": cfg.get("lora_layers"),
            "lora_target_modules": cfg.get("lora_target_modules"),
        }

        history = run.history()
        if history.empty:
            continue

        eval_col = "eval/math500/accuracy/mean"
        if eval_col not in history.columns:
            continue

        history = history.dropna(subset=[eval_col])

        for _, row in history.iterrows():
            entry = base_config.copy()
            entry["train/global_step"] = row.get("train/global_step")
            entry["train/epoch"] = row.get("train/epoch")
            entry["train/num_input_tokens_seen"] = row.get("train/num_input_tokens_seen")
            entry["train/loss"] = row.get("train/loss")
            entry["train/total_flos"] = row.get("train/total_flos")
            entry["eval/math500/accuracy/mean"] = row.get("eval/math500/accuracy/mean")
            entry["eval/math500/accuracy/std"] = row.get("eval/math500/accuracy/std")
            rows.append(entry)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Save HPO WandB data as a parquet file."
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
        help="WandB eval project name (source of hyperparams and eval scores)",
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
