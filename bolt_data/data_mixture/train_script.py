# separate script for distributed training
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from accelerate import Accelerator
import argparse
import json
import logging
import numpy as np
from pathlib import Path
from rich.logging import RichHandler
import time
import torch
from transformers import HfArgumentParser, TrainingArguments
import wandb

from ..dataset.collator import DataCollatorWithLabels
from ..dataset.mixed_datasets import MixedDataset
from ..common.utils import is_main_process
from ..common.trainer import LoraArguments, LoraTrainer


def train_w_params_dict(run_config_path, wandb_proj, accelerator=None, rng=None, no_wandb=False):
    logging.basicConfig(
        level="INFO" if is_main_process() else "ERROR",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )
        
    with run_config_path.open("r") as f:
        run_config_dict = json.load(f)
    
    # training params
    params_dict = run_config_dict["params"]

    # parse
    parser = HfArgumentParser((TrainingArguments, LoraArguments))
    train_args, lora_args = parser.parse_dict(params_dict)
    train_args.bf16 = True
    # train_args.gradient_checkpointing = True
    train_args.ddp_find_unused_parameters = False
    # train_args.save_only_model = True
    train_args.save_only_model = False
    # train_args.report_to = ["wandb"]  # set in train function when log_wandb is True
    # train_args.save_total_limit = 1

    # data params for 1st data mixture
    data_params_all = run_config_dict["mixture_params"]
    data_params1 = {
        "if_prop": data_params_all["if_prop1"],
        "math_prop": data_params_all["math_prop1"],
        "code_prop": data_params_all["code_prop1"],
    }
    data_params2 = {
        "if_prop": data_params_all["if_prop2"],
        "math_prop": data_params_all["math_prop2"],
        "code_prop": data_params_all["code_prop2"],
    }

    # Cap on tokenized sample length, threaded into MixedDataset. Absent from
    # the emulator-collection jobs, so they keep the unbounded lengths their data
    # was gathered under -- the chat-template branch of `preprocess` ignores its
    # own `max_len`, so tulu3 math samples reach 43k tokens. At batch 16 the
    # logits alone (seq x 151936 vocab, fp32 for the loss) then exceed an H200.
    max_seq_len = run_config_dict.get("max_seq_len")

    if max_seq_len is not None:
        logging.warning(
            f"[bold yellow]Truncating samples at {max_seq_len} tokens[/] -- runs "
            f"trained with and without this cap are NOT the same objective.",
            extra={"markup": True},
        )
        data_params1["truncate_len"] = max_seq_len
        data_params2["truncate_len"] = max_seq_len

    # The 5e6 / 1e7 two-stage schedule is part of this objective's definition,
    # not something a caller picks. `token_schedule` overrides it for a
    # SMOKE TEST only -- shrinking it exercises the same code path (including
    # last_checkpoint + the stage-2 resume) in minutes instead of ~30. A run
    # trained under an override is NOT comparable with the real experiment,
    # which is why it is absent from every normal job and loud when present.
    stage1_tokens, stage2_tokens = run_config_dict.get("token_schedule", [5e6, 1e7])

    if "token_schedule" in run_config_dict:
        logging.warning(
            f"[bold red]token_schedule override[/]: {stage1_tokens:g} then "
            f"{stage2_tokens:g} tokens, NOT the 5e6/1e7 this objective is "
            f"defined at. Smoke-test runs only -- do not compare these scores.",
            extra={"markup": True},
        )

    # ------ train to stage 1 ------------------------------
    # early stop params
    early_stop_params = {
        "max_tokens": stage1_tokens,  # 1st early stopping, 5M by default
        "save_opt": True  # save opt at the end to continue training
    }


    logging.info(
        f"Start training to [yellow bold]{stage1_tokens:g}[/]", extra={"markup": True}
    )
    logging.info(params_dict)
    logging.info(f"First data mixture {data_params1}")

    train(
        train_args,
        lora_args,
        log_wandb=not no_wandb,
        wandb_proj=wandb_proj,
        wandb_log_model="checkpoint",
        model_name=run_config_dict["model_name"],
        accelerator=accelerator,
        early_stop_params=early_stop_params,
        data_params=data_params1,  # for MixedDataset
        args_to_log=data_params_all,  # to log in wandb config, TODO put in another dict to org better
        rng=rng,
        # offline, nothing else writes the checkpoint stage 2 resumes from
        save_last_checkpoint=no_wandb,
    )

    logging.info(
        f"Training done with first data mixture at {stage1_tokens:g} tokens",
        extra={"markup": True}
    )

    # ------ train to stage 2 ------------------------------

    # save_only_model is flipped back to True by save_last_checkpoint() at the
    # end of stage 1, and the weights-only save at the end of stage 2 removes
    # stage 1's optimizer.pt / scheduler.pt / rng_state* from last_checkpoint/
    # so they are not uploaded with the final model artifact.

    # early stop params
    early_stop_params = {
        "max_tokens": stage2_tokens,  # 2nd early stopping, 10M by default
        "save_opt": False
    }

    logging.info(
        f"Continue training to [yellow bold]{stage2_tokens:g}[/]", extra={"markup": True}
    )
    logging.info(params_dict)
    logging.info(f"Second data mixture {data_params2}")

    if not no_wandb and accelerator.is_main_process:
        # sleep for artifact to save finish
        time.sleep(10)

        if wandb.run is None:
            api = wandb.Api(timeout=600)
            artifact = api.artifact(f"{wandb_proj}/model-{params_dict['run_name']}:latest", type="model")
        else:
            artifact = wandb.run.use_artifact(f"model-{params_dict['run_name']}:latest", type="model")
        artifact.aliases.append("data_mixture_1")
        artifact.save()
        print(artifact.aliases, artifact.qualified_name)

    accelerator.wait_for_everyone()

    # checkpoint_dir = artifact.download(root=f"{train_args.output_dir}/last_checkpoint")
    checkpoint_dir = f"{train_args.output_dir}/last_checkpoint"
    print(f"Loading checkpoint from: {checkpoint_dir}")

    train(
        train_args,
        lora_args,
        log_wandb=not no_wandb,
        wandb_proj=wandb_proj,
        wandb_log_model="checkpoint",
        model_name=run_config_dict["model_name"],
        accelerator=accelerator,
        early_stop_params=early_stop_params,
        data_params=data_params2,  # for MixedDataset
        args_to_log=data_params_all,  # to log in wandb config
        checkpoint_dir=checkpoint_dir,
        rng=rng,
    )

    logging.info(
        f"Training done with second data mixture at {stage2_tokens:g} tokens",
        extra={"markup": True}
    )


def train(
    train_args: TrainingArguments,
    lora_args: LoraArguments,
    log_wandb: bool = True,
    wandb_proj: str = "temp2",
    wandb_log_model: str = "checkpoint",
    model_name="Qwen/Qwen3-4B-Base",
    accelerator=None,
    early_stop_params: dict = dict(),
    data_params: dict = dict(),  # need to set data mixture
    args_to_log: dict= dict(),   # to log in wandb config
    checkpoint_dir: str = None,  # to resume from checkpoint
    rng=None,
    save_last_checkpoint: bool = False,  # write last_checkpoint/ when wandb is off
):
    # log to wandb
    if log_wandb:
        os.environ["WANDB_PROJECT"] = wandb_proj
        os.environ["WANDB_LOG_MODEL"] = wandb_log_model
        # os.environ["WANDB_LOG_MODEL"] = "false"  # custom save artifact instead. "checkpoint" not working
        train_args.report_to = ["wandb"]
    else:
        # HfArgumentParser leaves report_to at its default, which resolves to
        # every installed integration -- ["wandb"] here. Two consequences if it
        # is left alone on an offline run: HF initialises wandb anyway, and
        # LoraTrainer.train takes its `"wandb" in report_to` branch, so
        # SaveLastCheckpointCallback is never registered and nothing writes
        # last_checkpoint/. Stage 2 then has nothing to resume from and the run
        # dies -- which is what "offline" has to mean, explicitly.
        os.environ["WANDB_MODE"] = "disabled"
        train_args.report_to = []

    # set num input tokens here cos hf parser only accepts bool
    train_args.include_num_input_tokens_seen = "non_padding"

    # init trainer
    trainer = LoraTrainer(model_name, train_args, lora_args)

    # make data modules
    data_modules = make_data_modules(trainer.tokenizer, data_params, rng=rng)

    # call trainer
    trainer.train(
        **data_modules,
        accelerator=accelerator,
        early_stop_params=early_stop_params,
        args_to_log=args_to_log,
        checkpoint_dir=checkpoint_dir,
        save_last_checkpoint=save_last_checkpoint,
    )


def make_data_modules(tokenizer, dataset_args, rng=None):
    # Train on data mixture
    train_dataset = MixedDataset(tokenizer, **dataset_args, rng=rng)

    collator = DataCollatorWithLabels(tokenizer)

    return dict(train_dataset=train_dataset, data_collator=collator)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--run_config_path", type=str, required=True, help="Path to params json")
    parser.add_argument("--wandb_proj", default="temp", type=str, help="WANDB project to save to")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Train fully offline: no wandb run, no artifact upload; "
                             "last_checkpoint is written locally instead")

    return parser.parse_args()


if __name__ == "__main__":
    accelerator = Accelerator()

    args = parse_args()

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
        no_wandb=args.no_wandb,
    )
