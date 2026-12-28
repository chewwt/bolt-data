# use vllm to eval faster
import argparse
import hashlib
import json
import numpy as np
import lm_eval
from lm_eval.models.huggingface import HFLM
import logging
import requests
from rich.logging import RichHandler
import pandas as pd
from peft import PeftModel
import tempfile
from time import sleep
import torch
from transformers import AutoModelForCausalLM
import wandb

from ..common.wandb_tags import WANDB_EVAL_STATUS

# to loop and check for checkpoints to eval, and free gpus


# read from config file
SAVE_PATH = "bolt_data/hyperparam_opt/out"
WANDB_TRAIN_PROJ = "bolt_hpo"
WANDB_EVAL_PROJ = "bolt_hpo_eval"


def main(args):
    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )

    while True:
        try:
            eval_runs(args.wandb_train_proj, args.wandb_eval_proj)
        except (KeyError, wandb.errors.CommError, requests.exceptions.HTTPError) as e:
            pass

        if args.dont_loop:
            break
    
        sleep(10)


def eval_runs(train_proj, eval_proj):

    # # get all runs from eval project first
    # eval_run_names = get_all_runs(eval_proj)

    api = wandb.Api(timeout=600)
    runs = api.runs(
        path=train_proj,
        filters={"tags": {"$nin": [WANDB_EVAL_STATUS.eval_done.name]}}
    )

    # eval runs this pass has created: {training run name -> eval run id}
    claimed_eval_runs = {}

    # to transfer only key data from train project to eval project
    summary_keys_to_extract = [
        # "total_flos",
        "train/total_flos",
        "train/epoch",
        "train/global_step",
        "train/loss",
        "train/num_input_tokens_seen",
    ]

    for run in runs:

        # get relevant config
        try:
            config_dict = get_config(run)
        except KeyError as e:
            logging.warning(f"Cannot get config: {e}. Skipping {run.name}")
            continue

        # check or add tag
        if "ignore" in run.tags:
            # ignore if tagged ignore (manually)
            continue
        elif WANDB_EVAL_STATUS.eval_done.name not in run.tags and WANDB_EVAL_STATUS.eval_in_progress.name not in run.tags:
            # add in progress tag
            run.tags.append(WANDB_EVAL_STATUS.eval_in_progress.name)
            run.update()
        elif WANDB_EVAL_STATUS.eval_done.name in run.tags:
            # skip run if done
            continue

        # get run history
        run_hist = run.history()

        print(run.name, run_hist)

        # if empty (means crashed from the start)
        if len(run_hist) == 0 and run.state == "failed":
            # TODO refactor
            run.tags.remove(WANDB_EVAL_STATUS.eval_in_progress.name)
            run.tags.append(WANDB_EVAL_STATUS.eval_done.name)
            run.update()
            continue
        elif len(run_hist) == 0 and run.state == "running":
            # wait for run to start saving artifacts
            continue
        
        run_hist = (
            run_hist.drop(columns=["_step", "_timestamp", "_runtime"])
            .groupby("train/global_step", as_index=False)
            .last()
        )  # merge some rows
        print(run.name, run_hist)

        final_model_in_arti = False
        any_arti_in_prog = False

        for arti in run.logged_artifacts():
            # get fresh artifact from wandb
            arti = api.artifact(arti.qualified_name)

            # eval run name
            eval_run_name = run.name
            
            # assume less than 100 artifacts for each run? if not need to account for paginator
            if arti.type != "model" or "base_model" in arti.aliases:
                continue

            # check if in progress or done
            if WANDB_EVAL_STATUS.eval_in_progress.name in arti.tags:
                any_arti_in_prog = True
                continue
            elif WANDB_EVAL_STATUS.eval_done.name in arti.tags:
                continue
            
            # print(arti.aliases)
            if "final_model" in arti.aliases:
                # print("final model")
                final_model_in_arti = True

            # get global step count from alias
            step = get_global_step(arti.aliases, run)

            # checked before the history lookup: an aliasless artifact gives
            # step=None, which the lookup cannot compare against
            if step is None:
                logging.warning(
                    f"Cannot infer global step for artifact {arti.name}. Skipping."
                )
                continue

            try:
                epoch = get_epoch(run_hist, step)
            except IndexError:
                # checkpoint saved but history not logged that far yet -- retry
                # on a later pass. Steps between logged rows are interpolated,
                # not skipped (see get_hist_at_step).
                continue

            # check that proj has been made if there are artis in progress
            if any_arti_in_prog:
                try:
                    eval_runs_matching = api.runs(
                        f"{eval_proj}",
                        filters={"display_name": eval_run_name}
                    )
                    n_matching = len(eval_runs_matching)
                except ValueError:
                    n_matching = 0

                # skip run if first step is in progress to prevent duplicate eval runs
                if n_matching == 0:
                    break

            # set eval tag
            print(arti.qualified_name, arti.tags)
            try:
                arti.tags.append(WANDB_EVAL_STATUS.eval_in_progress.name)
                arti.save()
            except (wandb.errors.CommError, requests.exceptions.HTTPError) as e:
                print(e)
                logging.info(f"Skip {arti.name}")
                continue

            # check if eval artifact for this artifact exists
            eval_bef, eval_run_id = check_eval_before(eval_proj, eval_run_name, step)

            if eval_bef:
                if final_model_in_arti:
                    print("set eval done")
                    if WANDB_EVAL_STATUS.eval_in_progress.name in run.tags:
                        run.tags.remove(WANDB_EVAL_STATUS.eval_in_progress.name)
                    if WANDB_EVAL_STATUS.eval_done.name not in run.tags:
                        run.tags.append(WANDB_EVAL_STATUS.eval_done.name)
                    run.update()
                continue

            if eval_run_id is None:
                # created earlier in this same pass — the API listing can lag behind
                eval_run_id = claimed_eval_runs.get(eval_run_name)

            if eval_run_id is None:
                # No eval run exists for this name yet. Two workers can reach this
                # point simultaneously: the artifact tag set above is a plain
                # read-modify-write with no compare-and-set, so it cannot serialise
                # them, and both would then init with id=None and create their own
                # run. Derive the id from the name so both target the *same* run and
                # let the server reject the loser.
                eval_run_id = deterministic_eval_run_id(eval_proj, eval_run_name)
                eval_resume_mode = "never"
            else:
                # legacy run (random id) or one we just made — attach to it
                eval_resume_mode = "allow"


            # run eval
            logging.info(
                f"[bold]Evaluating [black on blue]{eval_run_name}[/black on blue] with [black on blue]{arti.name}[/]",
                extra={"markup": True}
            )

            # temp
            print(arti.metadata)

            # get relevant summary
            try:
                summary_dict = get_hist_at_step(
                    run_hist, step, summary_keys_to_extract
                )
            except (KeyError, IndexError):
                # TODO refactor
                # TODO check why not use this by default then no need run history
                # read from artifact metadata
                arti_meta_map = {
                    "train/loss": "train_loss"
                }  # summary key -> art key

                summary_dict = {}
                for k in summary_keys_to_extract:
                    if k in arti_meta_map.keys():
                        summary_dict[k] = float(arti.metadata[arti_meta_map[k]])
                    else:
                        summary_dict[k] = float(arti.metadata[k])

            print(summary_dict)


            # download artifact (peft weights)
            arti_dir = arti.download()

            lm_obj = HFLM(
                pretrained=run.config["_name_or_path"],
                peft=arti_dir,
                batch_size=32,
                dtype="bfloat16",
            )

            task = "hendrycks_math500_5"

            results = lm_eval.simple_evaluate(
                model=lm_obj,
                tasks=[task],
                num_fewshot=0,
                log_samples=True,
                # base models only: hendrycks_math500_5 is a raw-completion task
                apply_chat_template=False,
            )

            math_res = results["results"][task]

            logging.info(math_res)

            # TODO prolly unnec cos in summary_keys_to_extract already
            summary_dict["train/global_step"] = step
            summary_dict["train/epoch"] = epoch

            summary_dict["eval/math500/accuracy/mean"] = math_res["exact_match,none"]
            summary_dict["eval/math500/accuracy/std"] = math_res["exact_match_stderr,none"]

            # save same run evals on same eval run and artifact path for deduplication
            eval_run = None
            for attempt in range(MAX_DELETED_ID_RETRIES):
                if attempt:
                    # Previous id was burned by a deleted run; derive the next one.
                    eval_run_id = deterministic_eval_run_id(
                        eval_proj, eval_run_name, attempt
                    )
                try:
                    eval_run = wandb.init(
                        project=eval_proj,
                        name=eval_run_name,
                        id=eval_run_id,
                        config=config_dict,
                        settings=wandb.Settings(_disable_stats=True),
                        resume=eval_resume_mode,
                    )
                    break
                except wandb.errors.Error as e:
                    # A deleted id can never be reused, so this is not contention
                    # and waiting will not help — move to the next derived id.
                    # Only meaningful when we minted the id ourselves; an id read
                    # from the run listing has no derived successor.
                    if eval_resume_mode == "never" and is_deleted_run_id_error(e):
                        logging.info(
                            f"Eval run id {eval_run_id} for {eval_run_name} belongs "
                            f"to a deleted run; trying the next derived id."
                        )
                        continue
                    # With resume="never" the server rejects an init whose id already
                    # exists — i.e. another worker claimed this eval a moment ago, so
                    # leave it to them. The rejection is raised by wandb-core and is not
                    # a stable exception type across versions, hence the broad catch;
                    # any other init failure is retried on the next pass anyway.
                    logging.info(
                        f"Could not claim eval run {eval_run_name} (id {eval_run_id}): "
                        f"{e}. Skipping — another worker likely owns it."
                    )
                    break

            if eval_run is None:
                logging.warning(
                    f"Gave up claiming an eval run for {eval_run_name}."
                )
                continue

            claimed_eval_runs[eval_run_name] = eval_run.id

            with eval_run:
                eval_run.log(summary_dict)

                # save samples
                with tempfile.NamedTemporaryFile(mode='w', delete=True, suffix='.json') as temp_file:
                    json.dump(results, temp_file, indent=2, default=handle_non_serializable, ensure_ascii=False)
                    temp_file.flush() # Ensure data is written

                    artifact = wandb.Artifact(
                        name=f"eval-math500-{eval_run_name}", type="result"
                    )
                    artifact.add_file(
                        local_path=temp_file.name, name="eval-math500.json"
                    )

                    eval_run.log_artifact(artifact, aliases=[f"global_step_{step}", f"epoch_{epoch}"])

            # set arti tag
            try:
                arti.tags.remove(WANDB_EVAL_STATUS.eval_in_progress.name)
                arti.tags.append(WANDB_EVAL_STATUS.eval_done.name)
                arti.save()
            except (wandb.errors.CommError, requests.exceptions.HTTPError) as e:
                print(e)
                logging.info(f"Skip {arti.name} after saving artifacts")

            # set done tag if processed until final model
            if final_model_in_arti:
                print("set eval done")
                if WANDB_EVAL_STATUS.eval_in_progress.name in run.tags:
                    run.tags.remove(WANDB_EVAL_STATUS.eval_in_progress.name)
                if WANDB_EVAL_STATUS.eval_done.name not in run.tags:
                    run.tags.append(WANDB_EVAL_STATUS.eval_done.name)
                run.update()

            del lm_obj


def get_global_step(alias_list: list, run):
    """Get global step from an artifact aliases

    Args:
        alias_list (list): list of aliases of an artifact
        run

    Returns:
        step (int): global step or None if cannot infer step
    """
    step = None

    for a in alias_list:
        if a.startswith("checkpoint_global_step"):
            step = int(a.split("_")[-1])
            break
        elif a == "final_model":
            step = run.summary["train/global_step"]
            break

    return step


def get_hist_at_step(
    history: pd.DataFrame, step: int, keys: list
) -> dict:
    """Values of `keys` at `step`, interpolating between history rows if needed.

    A checkpoint step need not appear in the history: the trainer logs every
    `logging_steps` but saves every `save_steps`, so any save_steps that is not
    a multiple of logging_steps puts checkpoints between logged rows (e.g.
    save_steps=650 with logging_steps=100 -> steps 650 and 1950 are never
    logged). Those rows are recoverable by interpolation because everything we
    carry over is smooth in the step count -- tokens seen and flos are close to
    linear, epoch exactly so.

    Only interpolates *within* the logged range. A step past the last logged one
    means the history has not caught up with the checkpoint yet (training still
    running), which is a wait-and-retry, not something to extrapolate, so it
    raises IndexError like the old exact-match lookup did.
    """
    exact = history[history["train/global_step"] == step]
    if len(exact) > 0:
        return {k: float(exact.iloc[0][k]) for k in keys}

    steps = history["train/global_step"].to_numpy(dtype=float)

    if len(steps) == 0 or step > steps.max() or step < steps.min():
        raise IndexError(
            f"step {step} outside logged history range; nothing to interpolate"
        )

    return {
        k: float(np.interp(step, steps, history[k].to_numpy(dtype=float)))
        for k in keys
    }


def get_epoch(history: pd.DataFrame, step: int) -> float:
    """Get epoch from run history

    Args:
        step (dict): step according to artifact
        run

    Returns:
        epoch (float): epoch
    """

    return get_hist_at_step(history, step, ["train/epoch"])["train/epoch"]


def deterministic_eval_run_id(
    eval_proj: str, eval_run_name: str, attempt: int = 0
) -> str:
    """Stable eval run id derived from the project and training run name.

    Two workers that decide to evaluate the same training run at the same instant
    compute the same id, so `resume="never"` lets the server arbitrate: the first
    init wins and the second is rejected, instead of both minting their own run.

    `attempt` exists because wandb permanently burns the id of a deleted run: a
    re-init with that id fails with 410 "was previously created and deleted".
    Once an eval run is deleted (e.g. to force a re-eval after a bad result) its
    training run would otherwise be unevaluatable forever. Bumping `attempt`
    derives the next id in a fixed sequence, so workers that independently walk
    past the same burned ids still converge on the same live one. attempt=0 keeps
    the original digest, so ids already in use are unchanged.
    """
    salt = f"{eval_proj}/{eval_run_name}"
    if attempt:
        salt = f"{salt}#{attempt}"
    digest = hashlib.sha1(salt.encode()).hexdigest()
    return digest[:16]


# How many burned (deleted) ids to walk past before giving up on a training run.
MAX_DELETED_ID_RETRIES = 10


def is_deleted_run_id_error(err: Exception) -> bool:
    """True if wandb rejected an init because the id belongs to a deleted run.

    The server returns 410 with "was previously created and deleted; try a new
    run id". wandb-core does not give this a stable exception type, so match on
    the message.
    """
    return "previously created and deleted" in str(err)


def check_eval_before(eval_proj: str, eval_run_name: str, step: int):
    # check for artifact evaluated at {step} and return with eval run id

    api = wandb.Api(timeout=600)
    try:
        runs = list(api.runs(path=eval_proj))
    except ValueError:
        # eval project does not exist yet (first-ever evaluation)
        return False, None

    eval_bef = False
    run_id = None

    for run in runs:
        if run.name != eval_run_name:
            continue

        run_id = run.id

        for arti in run.logged_artifacts():
            if f"global_step_{step}" in arti.aliases:
                eval_bef = True
    
    return eval_bef, run_id


def get_config(run):

    # lr and bs
    config_dict = {
        "run_name": run.name,
        "base_model": run.config["_name_or_path"],
        "learning_rate": run.config["learning_rate"],
        "per_device_train_batch_size": run.config[
            "per_device_train_batch_size"
        ],
        "bf16": True,  # eval and train is bf16
        "do_sample": False,  # in lm-eval yaml
    }

    # lora
    lora_key_map = {
        "r": "lora_r",
        "lora_alpha": "lora_alpha",
        "lora_dropout": "lora_dropout",
    }
    for k, v in lora_key_map.items():
        config_dict[v] = run.config["peft_config"]["default"][k]

    lora_add_key_map = {
        "lora_layers": "lora_layers",
        "lora_target_modules": "lora_target_modules",
    }
    for k, v in lora_add_key_map.items():
        config_dict[v] = run.config["peft_config_additional"][k]

    return config_dict


def handle_non_serializable(o):
    # from lm-eval
    if isinstance(o, (np.int64, np.int32)):
        return int(o)
    elif isinstance(o, set):
        return list(o)
    else:
        return str(o)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--wandb_train_proj", default=WANDB_TRAIN_PROJ, type=str, help="Wandb train project name"
    )
    parser.add_argument(
        "--wandb_eval_proj", default=WANDB_EVAL_PROJ, type=str, help="Wandb eval project name"
    )
    parser.add_argument("--dont_loop", action="store_true", help="Flag to not loop trainer")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
