import os
from transformers import HfArgumentParser, TrainingArguments

from ..dataset.collator import DataCollatorWithLabels
from ..common.trainer import LoraArguments, LoraTrainer
from ..dataset.math_datasets import OpenMathInstruct2Dataset


def main():
    # parse args
    parser = HfArgumentParser((TrainingArguments, LoraArguments))
    train_args, lora_args = parser.parse_args_into_dataclasses()

    train(train_args, lora_args)


def train(
    train_args: TrainingArguments,
    lora_args: LoraArguments,
    log_wandb: bool = True,
    wandb_proj: str = "temp2",
    wandb_log_model: str = "checkpoint",
    model_name="Qwen/Qwen3-4B-Base",
    accelerator=None,
    early_stop_params: dict = dict(),
    rng=None,
    final_answer_only: bool = False,
):
    # log to wandb
    if log_wandb:
        os.environ["WANDB_PROJECT"] = wandb_proj
        os.environ["WANDB_LOG_MODEL"] = wandb_log_model
        # os.environ["WANDB_LOG_MODEL"] = "false"  # custom save artifact instead. "checkpoint" not working
        train_args.report_to = ["wandb"]
    else:
        # Fully offline: no project, no artifact upload, and no
        # CustomWandbCallback (skipped in LoraTrainer.train when report_to has no
        # "wandb"). lora_weights_only/ and trainer_state.json are still written.
        os.environ["WANDB_MODE"] = "disabled"
        # Must be [], not ["none"]: TrainingArguments.__post_init__ maps the
        # string "none" to [], but we assign after construction so no
        # normalization runs and HF would reject "none" as an integration name.
        train_args.report_to = []

    # set num input tokens here cos hf parser only accepts bool
    train_args.include_num_input_tokens_seen = "non_padding"

    # init trainer
    trainer = LoraTrainer(model_name, train_args, lora_args)

    # make data modules
    data_modules = make_data_modules(trainer.tokenizer, rng=rng, final_answer_only=final_answer_only)

    # call trainer
    trainer.train(**data_modules, accelerator=accelerator, early_stop_params=early_stop_params)


    # print(results["results"]["hendrycks_math500_cot5"])


def make_data_modules(tokenizer, rng=None, final_answer_only: bool = False):
    train_dataset = OpenMathInstruct2Dataset(tokenizer, rng=rng, final_answer_only=final_answer_only)

    collator = DataCollatorWithLabels(tokenizer)

    return dict(train_dataset=train_dataset, data_collator=collator)


if __name__ == "__main__":
    main()
