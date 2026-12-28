# separate script for distributed training
from accelerate import Accelerator
import argparse
import json
import logging
import numpy as np
from pathlib import Path
from rich.logging import RichHandler
import torch
from transformers import HfArgumentParser, TrainingArguments

from ..common.trainer import LoraArguments
from ..common.utils import is_main_process
from .train_w_hp import train


# WANDB_PROJ = "bolt_hpo4_cot"  # Need to tally with trainer and evaluator,


def train_w_params_dict(run_config_path, wandb_proj, accelerator=None, rng=None, log_wandb=True):
    logging.basicConfig(
        level="INFO" if is_main_process() else "ERROR",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )
        
    with run_config_path.open("r") as f:
        run_config_dict = json.load(f)

    params_dict = dict(run_config_dict["params"])

    final_answer_only = run_config_dict.get("final_answer_only", False)
    print("final_answer_only", final_answer_only)

    # remove custom params for early stopping
    early_stop_params = {}
    if "max_tokens" in params_dict:
        early_stop_params["max_tokens"] = params_dict.pop("max_tokens")

    # parse
    parser = HfArgumentParser((TrainingArguments, LoraArguments))
    train_args, lora_args = parser.parse_dict(params_dict)
    train_args.bf16 = True
    # train_args.gradient_checkpointing = True
    train_args.ddp_find_unused_parameters = False
    train_args.save_only_model = True
    # train_args.report_to = ["wandb"]  # set in train function when log_wandb is True

    logging.info(f"Start training", extra={"markup": True})
    logging.info(params_dict)

    train(
        train_args,
        lora_args,
        log_wandb=log_wandb,
        wandb_proj=wandb_proj,
        wandb_log_model="checkpoint",
        model_name=run_config_dict["model_name"],
        accelerator=accelerator,
        early_stop_params=early_stop_params,
        rng=rng,
        final_answer_only=final_answer_only,
    )

    logging.info(f"Training done", extra={"markup": True})


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--run_config_path", type=str, required=True, help="Path to params json")
    parser.add_argument("--wandb_proj", default="temp", type=str, help="WANDB project to save to")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Train fully offline: no wandb run, no artifact upload")

    return parser.parse_args()


if __name__ == "__main__":
    accelerator = Accelerator()

    # # Disable wandb everywhere except rank 0
    # if not accelerator.is_main_process:
    #     os.environ["WANDB_DISABLED"] = "true"
        
    args = parse_args()

    # Seed defaults to 0 (reproducing standard data-collection runs), and can
    # be overridden via config["seed"] for repeated multi-seed runs so each
    # repeat gets a different LoRA init, dropout mask, and data order
    # (params["seed"] handles the HF sampler).
    with open(args.run_config_path) as f:
        _cfg = json.load(f)
    seed = _cfg.get("seed", 0)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    train_w_params_dict(
        Path(args.run_config_path),
        args.wandb_proj,
        accelerator=accelerator,
        rng=rng,
        log_wandb=not args.no_wandb,
    )
