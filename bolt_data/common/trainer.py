from dataclasses import dataclass, field
import copy
from liger_kernel.transformers import AutoLigerKernelForCausalLM
import logging
import numbers
import numpy as np
import os
from pathlib import Path
from peft import LoraConfig, get_peft_model, PeftModel
import random
import shutil
from transformers import (
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    is_torch_xla_available,
    is_torch_npu_available,
    is_torch_hpu_available,
    is_torch_mlu_available,
    is_torch_musa_available,
    
)
from transformers.integrations import WandbCallback
from transformers.integrations.integration_utils import save_model_architecture_to_file
from transformers.training_args import ParallelMode
import torch
import warnings

logger = logging.getLogger(__name__)


@dataclass
class LoraArguments:
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    lora_layers: str = field(
        default="all",
        metadata={
            "help": "Comma-separated numbers that represent layers to apply LoRA to"
        },
    )
    lora_target_modules: str = field(
        default="all-linear",
        metadata={"help": "Comma-separated modules to apply LoRA to"},
    )


class LoraTrainer:

    def __init__(
        self,
        model_name,
        train_args: TrainingArguments,
        lora_args: LoraArguments,
    ):
        self.model_name = model_name
        self.train_args = train_args
        self.lora_args = lora_args

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoLigerKernelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        )

        # lora
        if lora_args.lora_layers != "all":
            # extract modules manually if not apply to all lora layers
            lora_target_modules = self.get_lora_target_modules(
                model,
                lora_args.lora_target_modules,
                lora_args.lora_layers,
            )
        elif lora_args.lora_target_modules != "all-linear":
            lora_target_modules = lora_args.lora_target_modules.split(",")
        else:
            lora_target_modules = lora_args.lora_target_modules

        lora_config = LoraConfig(
            r=lora_args.lora_r,
            lora_alpha=lora_args.lora_alpha,
            target_modules=lora_target_modules,
            lora_dropout=lora_args.lora_dropout,
            bias=lora_args.lora_bias,
            task_type="CAUSAL_LM",
        )

        self.model = get_peft_model(model, lora_config)
        self.model.config.use_cache = False
        self.model.gradient_checkpointing_enable()
        self.model.enable_input_require_grads()

        self.trained = False

        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

    def get_lora_target_modules(self, model, module_names, layers_name):
        # NOTE only for llama
        n_llm_layers = len(model.model.layers)

        # assumer layers_name in last_i format
        layers = np.arange(-int(layers_name.split("_")[1]), 0)
        layers = (n_llm_layers + layers) % n_llm_layers
        layers = list(layers)

        lora_target_modules = []

        if module_names == "all-linear":
            module_names = (
                "q_proj,v_proj,k_proj,o_proj,gate_proj,up_proj,down_proj"
            )

        module_names = module_names.split(",")

        for mod_name in module_names:
            if mod_name in ["q_proj", "v_proj", "k_proj", "o_proj"]:
                lora_target_modules += [
                    f"model.layers.{i}.self_attn.{mod_name}" for i in layers
                ]
            elif mod_name in ["gate_proj", "up_proj", "down_proj"]:
                lora_target_modules += [
                    f"model.layers.{i}.mlp.{mod_name}" for i in layers
                ]
            else:
                raise ValueError(f"lora_target_modules {mod_name} not valid.")

        return lora_target_modules

    def train(
        self,
        train_dataset,
        eval_dataset=None,
        data_collator=None,
        accelerator=None,
        early_stop_params: dict = dict(),
        args_to_log: dict = dict(),
        checkpoint_dir: str = None,
        save_last_checkpoint: bool = False,
    ):
        # TODO fix > 1 batch size. see collator
        #callbacks=[CustomWandbCallback(self.lora_args, args_to_log)]
        callbacks = []

        if len(early_stop_params) > 0:
            callbacks.append(EarlyStoppingTokensCallback(**early_stop_params))

        if "wandb" in (self.train_args.report_to or []):
            callbacks.append(CustomWandbCallback(self.lora_args, args_to_log))
        elif save_last_checkpoint:
            # CustomWandbCallback is what normally writes last_checkpoint/. Opt
            # in to it here when a later training stage must resume from it and
            # wandb is off -- otherwise there would be nothing to resume from.
            callbacks.append(SaveLastCheckpointCallback())

        trainer = Trainer(
            model=self.model,
            tokenizer=self.tokenizer,
            args=self.train_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            callbacks=callbacks,
        )

        trainer.remove_callback(WandbCallback)

        trainer.train(
            resume_from_checkpoint=checkpoint_dir,
        )
        trainer.save_state()

        # peft model, so saving lora weights only

        self.model.save_pretrained(f"{self.train_args.output_dir}/lora_weights_only/")

        self.trained = True

    def load(self, weights):
        self.model = PeftModel.from_pretrained(self.model.model, weights)
        self.trained = True


class CustomWandbCallback(WandbCallback):
    def __init__(self, lora_args, more_args: dict = dict()):
        super().__init__()
        self.lora_args = lora_args
        self.more_args = more_args

    def setup(self, args, state, model, **kwargs):
        super().setup(args, state, model, **kwargs)

        if state.is_world_process_zero:
            # save additional configs
            self._wandb.config.update(
                {
                    "peft_config_additional": {
                        "lora_layers": self.lora_args.lora_layers,
                        "lora_target_modules": self.lora_args.lora_target_modules,
                    }
                },
                allow_val_change=True,
            )
            self._wandb.config.update(self.more_args,allow_val_change=True)

    def on_log(self, args, state, control, model=None, logs=None, **kwargs):
        super().on_log(args, state, control, model=model, logs=logs, **kwargs)

        if state.is_world_process_zero:
            if hasattr(state, "total_flos"):  # total operations
                extra_logs = {"train/total_flos": state.total_flos}

                self._wandb.log(
                    {**extra_logs, "train/global_step": state.global_step}
                )

    # TEMP
    def on_step_begin(self, args, state, control, **kwargs):
         if "inputs" in kwargs:
             seq_len = kwargs["inputs"]["input_ids"].shape[1]
             if seq_len > 2048:
                 print(f"Step {state.global_step}: seq_len={seq_len} — OVER LIMIT")

    def on_step_end(self, args: TrainingArguments, state, control, **kwargs):
        # save rng state at every step if needed
        if self._log_model.is_enabled and self._initialized and not args.save_only_model:   
            self._save_rng_state(args, args.output_dir)

    def on_train_end(self, args: TrainingArguments, state, control, model=None, processing_class=None, **kwargs):
        # edit to save optimizers/schedulers etc if save_only_model is False

        # from wandbcallback
        if self._wandb is None:
            return
        if self._log_model.is_enabled and self._initialized and state.is_world_process_zero:
            # [CUSTOM] save to non-temp folder
            output_dir = save_last_checkpoint(
                args, state, control, model, processing_class, self.save_state, **kwargs
            )
            metadata = (
                {
                    k: v
                    for k, v in dict(self._wandb.summary).items()
                    if isinstance(v, numbers.Number) and not k.startswith("_")
                }
                if not args.load_best_model_at_end
                else {
                    f"eval/{args.metric_for_best_model}": state.best_metric,
                    "train/total_floss": state.total_flos,
                    "model/num_parameters": self._wandb.config.get("model/num_parameters"),
                }
            )
            metadata["final_model"] = True
            logger.info("Logging model artifacts. ...")
            model_name = (
                f"model-{self._wandb.run.id}"
                if (args.run_name is None or args.run_name == args.output_dir)
                else f"model-{self._wandb.run.name}"
            )
            artifact = self._wandb.Artifact(name=model_name, type="model", metadata=metadata)
            for f in Path(output_dir).glob("*"):
                if f.is_file():
                    with artifact.new_file(f.name, mode="wb") as fa:
                        fa.write(f.read_bytes())
            self._wandb.run.log_artifact(
                artifact, 
                aliases=[
                    "final_model",
                    f"epoch_{round(state.epoch, 2)}",
                    f"checkpoint_global_step_{state.global_step}"
                ]
            )

    def _save_rng_state(self, args, output_dir):
        save_rng_state(args, output_dir)

    def save_state(self, state, path):
        """
        (from transformers trainer_pt_utils.py)
        Saves the Trainer state, since Trainer.save_model saves only the tokenizer with the model.

        Under distributed environment this is done only for a process with rank 0.
        """
        if not state.is_world_process_zero:
            return

        state.save_to_json(path)


def save_rng_state(args: TrainingArguments, output_dir):
    """Write this process's RNG state into `output_dir`.

    Extracted from `CustomWandbCallback._save_rng_state` (which used no `self`)
    so the offline path saves byte-identically. Every rank writes its own file;
    `save_last_checkpoint` then copies them all into `last_checkpoint/`, which
    is what lets a resumed stage 2 restore the RNG instead of reseeding.
    """

    # from transformer trainer
    # Save RNG state in non-distributed training
    rng_states = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        if args.parallel_mode == ParallelMode.DISTRIBUTED:
            # In non distributed, we save the global CUDA RNG state (will take care of DataParallel)
            rng_states["cuda"] = torch.cuda.random.get_rng_state_all()
        else:
            rng_states["cuda"] = torch.cuda.random.get_rng_state()

    if is_torch_xla_available():
        import torch_xla.core.xla_model as xm
        rng_states["xla"] = xm.get_rng_state()

    if is_torch_npu_available():
        if args.parallel_mode == ParallelMode.DISTRIBUTED:
            rng_states["npu"] = torch.npu.random.get_rng_state_all()
        else:
            rng_states["npu"] = torch.npu.random.get_rng_state()

    if is_torch_hpu_available():
        if args.parallel_mode == ParallelMode.DISTRIBUTED:
            rng_states["hpu"] = torch.hpu.random.get_rng_state_all()
        else:
            rng_states["hpu"] = torch.hpu.random.get_rng_state()

    if is_torch_mlu_available():
        if args.parallel_mode == ParallelMode.DISTRIBUTED:
            rng_states["mlu"] = torch.mlu.random.get_rng_state_all()
        else:
            rng_states["mlu"] = torch.mlu.random.get_rng_state()

    if is_torch_musa_available():
        if args.parallel_mode == ParallelMode.DISTRIBUTED:
            rng_states["musa"] = torch.musa.get_rng_state_all()
        else:
            rng_states["musa"] = torch.musa.get_rng_state()

    # A process can arrive here before the process 0 has a chance to save the model, in which case output_dir may
    # not yet exist.
    os.makedirs(output_dir, exist_ok=True)

    if args.world_size <= 1:
        torch.save(rng_states, os.path.join(output_dir, "rng_state.pth"))
    else:
        torch.save(rng_states, os.path.join(output_dir, f"rng_state_{args.process_index}.pth"))


# Written only so a later training stage can resume; never needed by eval.
RESUME_ONLY_FILES = ("optimizer.pt", "scheduler.pt", "rng_state*")


def save_last_checkpoint(
    args: TrainingArguments, state, control, model, processing_class, save_state_fn, **kwargs
):
    """Write `{output_dir}/last_checkpoint`, the dir a later stage resumes from.

    Extracted from `CustomWandbCallback.on_train_end` so the offline path writes
    a byte-identical checkpoint. Both callers must produce the same thing: the
    data_mixture objective is a two-stage train where stage 2 resumes from this
    directory, so a difference here is a difference in the function being
    optimized.

    Returns the checkpoint dir.
    """

    args_for_fake = copy.deepcopy(args)
    args_for_fake.deepspeed = None
    args_for_fake.deepspeed_plugin = None
    fake_trainer = Trainer(
        args=args_for_fake, model=model, processing_class=processing_class, eval_dataset=["fake"]
    )

    output_dir = f"{args.output_dir}/last_checkpoint"
    fake_trainer.save_model(output_dir)

    # add the model architecture to a separate text file
    save_model_architecture_to_file(model, output_dir)

    # [CUSTOM] save optimizers etc
    if not args.save_only_model:
        # save state
        save_state_fn(state, os.path.join(output_dir, "trainer_state.json"))

        # save optimizer and scheduler
        torch.save(kwargs['optimizer'].state_dict(), os.path.join(output_dir, "optimizer.pt"))
        with warnings.catch_warnings(record=True) as caught_warnings:
            torch.save(kwargs["lr_scheduler"].state_dict(), os.path.join(output_dir, "scheduler.pt"))

        # Save RNG state
        # TODO how to save rng states for other gpus?
        for p in Path(args.output_dir).glob("rng_state*"):
            shutil.copy2(p, output_dir)

        # reset to save_only_model True
        if control.should_training_stop:
            args.save_only_model = True
    else:
        # Weights-only save. A previous stage (data_mixture stage 1) wrote
        # resume state into this same directory; `save_model` above does not
        # clear it, and `on_train_end` uploads every file here, so stale
        # optimizer.pt etc. would end up in the final model artifact.
        for name in RESUME_ONLY_FILES:
            for p in Path(output_dir).glob(name):
                p.unlink()

    return output_dir


class SaveLastCheckpointCallback(TrainerCallback):
    """`last_checkpoint` for runs with WandB switched off.

    Without WandB, `CustomWandbCallback` is never registered, so nothing writes
    `{output_dir}/last_checkpoint` and a second training stage has nothing to
    resume from. Offline runs (`--no_wandb`) register this instead; it performs
    exactly the same save, minus the artifact upload.
    """

    @staticmethod
    def save_state(state, path):
        if not state.is_world_process_zero:
            return

        state.save_to_json(path)

    def on_step_end(self, args: TrainingArguments, state, control, **kwargs):
        # Mirrors CustomWandbCallback.on_step_end. Every rank writes its own
        # rng_state file into output_dir; on_train_end's save_last_checkpoint
        # copies them into last_checkpoint/, so a resumed stage 2 restores the
        # RNG instead of reseeding -- as it did on the WandB-era runs the
        # emulator was fit on. No world-zero guard: rank N's state is rank N's
        # to save.
        if not args.save_only_model:
            save_rng_state(args, args.output_dir)

    def on_train_end(self, args: TrainingArguments, state, control, model=None,
                     processing_class=None, **kwargs):
        if not state.is_world_process_zero:
            return

        output_dir = save_last_checkpoint(
            args, state, control, model, processing_class, self.save_state, **kwargs
        )
        logger.info(f"Saved last checkpoint to {output_dir}")


class EarlyStoppingTokensCallback(TrainerCallback):
    def __init__(
        self, max_tokens: int = None, save_opt: bool = False, *args, **kwargs
    ):
        self.max_tokens = max_tokens
        self.save_opt = save_opt

    def on_step_end(self, args, state, control, **kwargs):
        if self.max_tokens is not None and state.num_input_tokens_seen >= self.max_tokens:
            control.should_training_stop = True
            print(f"Early stopping. Max tokens {self.max_tokens} reached")

            if self.save_opt:
                args.save_only_model = False


        return control
            
