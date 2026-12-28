"""Pull evaluation results from a WandB eval project into a CSV.

Each row corresponds to one checkpoint evaluation of one config.

Usage:
    python -m bolt_data.hyperparam_opt.pull_final_data \
        --wandb_eval_proj bolt_hpo_qwen4b_eval \
        --output_csv bolt_data/hyperparam_opt/results/qwen4b_eval_data.csv
"""

import argparse
from pathlib import Path
import pandas as pd
import wandb


def pull_data(wandb_eval_proj: str) -> pd.DataFrame:
    api = wandb.Api(timeout=600)
    runs = api.runs(path=wandb_eval_proj)

    rows = []
    for run in runs:
        config = run.config

        # Config params
        base_config = {
            "run_name": run.name,
            "base_model": config.get("base_model") or config.get("_name_or_path"),
            "learning_rate": config.get("learning_rate"),
            "per_device_train_batch_size": config.get("per_device_train_batch_size"),
            "gradient_accumulation_steps": config.get("gradient_accumulation_steps"),
            "n_device": 2,
            "lora_r": config.get("lora_r"),
            "lora_alpha": config.get("lora_alpha"),
            "lora_dropout": config.get("lora_dropout"),
            "lora_layers": config.get("lora_layers"),
            "lora_target_modules": config.get("lora_target_modules"),
        }

        history = run.history()
        if history.empty:
            continue

        eval_col = "eval/math500/accuracy/mean"
        if eval_col not in history.columns:
            continue

        # Drop rows without eval scores
        history = history.dropna(subset=[eval_col])

        for _, row in history.iterrows():
            entry = base_config.copy()
            entry["train/global_step"] = row.get("train/global_step")
            entry["train/epoch"] = row.get("train/epoch")
            entry["train/loss"] = row.get("train/loss")
            entry["train/num_input_tokens_seen"] = row.get("train/num_input_tokens_seen")
            entry["eval/math500/accuracy/mean"] = row.get("eval/math500/accuracy/mean")
            entry["eval/math500/accuracy/std"] = row.get("eval/math500/accuracy/std")
            rows.append(entry)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wandb_eval_proj", required=True, type=str)
    parser.add_argument("--output_csv", required=True, type=str)
    args = parser.parse_args()

    df = pull_data(args.wandb_eval_proj)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print(f"Saved {len(df)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
