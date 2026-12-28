# use vllm to eval faster
import argparse
import copy
import hashlib
import json
import numpy as np
import lm_eval
from lm_eval.models.huggingface import HFLM
import logging
import os
import requests
from rich.logging import RichHandler
import pandas as pd
from peft import PeftModel
import tempfile
from time import sleep
import torch
from transformers import AutoModelForCausalLM
import wandb

from ..common.lm_eval_metrics import resolve_metric_key, stderr_key
from ..common.wandb_tags import WANDB_EVAL_STATUS

# to loop and check for checkpoints to eval, and free gpus


# read from config file
SAVE_PATH = "bolt_data/data_mixture/out_qwen4b"

WANDB_TRAIN_PROJ = "bolt_dm_qwen4b"
WANDB_EVAL_PROJ = "bolt_dm_qwen4b_eval"


# for humaneval
os.environ["HF_ALLOW_CODE_EVAL"] = "1"

def main(args):
    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )

    while True:
        try:
            eval_runs(
                args.wandb_train_proj,
                args.wandb_eval_proj,
                [
                    ["minerva_math500", {"num_fewshot": 4}, "math_verify,none"],
                    ["mbpp_plus_instruct", {"confirm_run_unsafe_code": True}, "pass_at_1,none"],
                    ["ifeval", {}, "inst_level_strict_acc,none"]
                ],
                apply_chat_template=True,
                final_model_only=args.final_model_only,
            )
        except (wandb.errors.CommError, requests.exceptions.HTTPError) as e:
            pass

        if args.dont_loop:
            break
    
        sleep(10)


def eval_runs(
    train_proj,
    eval_proj,
    tasks: list,
    apply_chat_template: bool = False,
    final_model_only: bool = False,
    eval_in_progress_tag: str = WANDB_EVAL_STATUS.eval_in_progress.name,
    eval_done_tag: str = WANDB_EVAL_STATUS.eval_done.name,
):

    make_wandb_proj(eval_proj, exist_ok=True)

    api = wandb.Api(timeout=600)
    runs = api.runs(
        path=train_proj,
        filters={"tags": {"$nin": [eval_done_tag]}}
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
        elif eval_done_tag not in run.tags and eval_in_progress_tag not in run.tags:
            # add in progress tag
            run.tags.append(eval_in_progress_tag)
            run.update()
        elif eval_done_tag in run.tags:
            # skip run if done
            continue

        # get run history
        run_hist = run.history()

        print(run.name, run_hist)

        # if empty (means crashed from the start)
        if len(run_hist) == 0 and run.state == "failed":
            # TODO refactor
            run.tags.remove(eval_in_progress_tag)
            run.tags.append(eval_done_tag)
            run.update()
            print("training run failed")
            continue
        elif len(run_hist) == 0 and run.state == "running":
            # wait for run to start saving artifacts
            print("training in progress")
            continue
       
        try:
            run_hist = (
                run_hist.drop(columns=["_step", "_timestamp", "_runtime"])
                .groupby("train/global_step", as_index=False)
                .last()
            )  # merge some rows
        except KeyError as e:
            print(f"Skipping {run.name}. {e}")
            continue

        print(run.name, run_hist)

        final_model_in_arti = False
        any_arti_in_prog = False

        if final_model_only:
            try:
                arti = api.artifact(f"{train_proj}/model-{run.name}:final_model")
                
                if "data_mixture_1" in arti.aliases:
                    # skip if training not done
                    continue

                artis = [arti]
            except wandb.errors.CommError as e:
                print(e)
                continue
        else:
            artis = run.logged_artifacts()
        
        for arti in artis:
            if not final_model_only:
                # get fresh artifact from wandb
                arti = api.artifact(arti.qualified_name)

            # eval run name
            eval_run_name = run.name
            
            # assume less than 100 artifacts for each run? if not need to account for paginator
            if arti.type != "model" or "base_model" in arti.aliases:
                continue

            # check if in progress or done
            if eval_in_progress_tag in arti.tags:
                any_arti_in_prog = True
                continue
            elif eval_done_tag in arti.tags:
                continue
            
            # print(arti.aliases)
            if "final_model" in arti.aliases:
                # print("final model")
                final_model_in_arti = True

            # get global step count from alias
            step = get_global_step(arti.aliases, run)
            if step is None:
                logging.warning(
                    f"Cannot infer global step for artifact {arti.name}. Skipping."
                )
                continue

            try:
                epoch = get_epoch(run_hist, step)
            except IndexError:
                # history not updated yet
                continue

            # check that proj has been made if there are artis in progress
            if any_arti_in_prog:
                runs = api.runs(
                    f"{eval_proj}",
                    filters={"display_name": eval_run_name}
                )

                # skip run if first step is in progress to prevent duplicate eval runs
                if len(runs) == 0:
                    break

            # set eval tag
            print(arti.qualified_name, arti.tags)
            try:
                arti.tags.append(eval_in_progress_tag)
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
                    if eval_in_progress_tag in run.tags:
                        run.tags.remove(eval_in_progress_tag)
                    if eval_done_tag not in run.tags:
                        run.tags.append(eval_done_tag)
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
                series = run_hist[run_hist["train/global_step"] == step].iloc[0]
                summary_dict = {
                    k: float(series[k]) for k in summary_keys_to_extract
                }
            except KeyError:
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

            is_instruct_model = (
                ("instruct" in run.config["_name_or_path"].lower()) or
                apply_chat_template
            )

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

                standard_args = {"num_fewshot": 0}

                for task, task_args, metric_name in tasks:

                    task_eval_args = copy.deepcopy(standard_args)
                    task_eval_args.update(task_args)

                    results = lm_eval.simple_evaluate(
                        model=lm_obj,
                        tasks=[task],
                        log_samples=True,
                        apply_chat_template=True if is_instruct_model else False,
                        system_instruction="You are a helpful assistant." if is_instruct_model else None,
                        **task_eval_args,
                    )

                    # update summary dict
                    if "predict_only" not in task_eval_args or not task_eval_args["predict_only"]:
                        res = results["results"][task]
                        logging.info(task, res)

                        try:
                            metric_key = resolve_metric_key(res, metric_name)
                            summary_dict[f"eval/{task}/accuracy/mean"] = res[metric_key]
                            summary_dict[f"eval/{task}/accuracy/stderr"] = res[
                                stderr_key(metric_key)
                            ]
                        except KeyError as e:
                            print(res)
                            raise(e)
                    else:
                        # save a jsonl file of samples
                        samples = results["samples"][task]

                        with tempfile.NamedTemporaryFile(mode='w', delete=True, suffix='.jsonl') as tf:
                            for samp in samples: 
                                tf.write(json.dumps(samp, ensure_ascii=False) + "\n")

                            # override metric_name to set postproc function, postproc function to take in samples output jsonl
                            postproc_func = metric_name
                            res = postproc_func(tf.name)

                        logging.info(task, res)
                        summary_dict.update(res)

                    # save samples for each run
                    with tempfile.NamedTemporaryFile(mode='w', delete=True, suffix='.json') as temp_file:
                        json.dump(results, temp_file, indent=2, default=handle_non_serializable, ensure_ascii=False)
                        temp_file.flush() # Ensure data is written

                        artifact = wandb.Artifact(
                            name=f"eval-{task}-{eval_run_name}", type="result"
                        )
                        artifact.add_file(
                            local_path=temp_file.name, name=f"eval-{task}.json"
                        )

                        eval_run.log_artifact(artifact, aliases=[f"global_step_{step}", f"epoch_{epoch}"])

                # TODO prolly unnec cos in summary_keys_to_extract already
                summary_dict["train/global_step"] = step
                summary_dict["train/epoch"] = epoch

                eval_run.log(summary_dict)

                if final_model_only:
                    # manually set summary cos wandb has problems when it is only 1 step
                    eval_run.summary.update(summary_dict) 

            # set arti tag
            try:
                arti.tags.remove(eval_in_progress_tag)
                arti.tags.append(eval_done_tag)
                arti.save()
            except (wandb.errors.CommError, requests.exceptions.HTTPError) as e:
                print(e)
                logging.info(f"Skip {arti.name} after saving artifacts")

            # set done tag if processed until final model
            if final_model_in_arti:
                print("set eval done")
                if eval_in_progress_tag in run.tags:
                    run.tags.remove(eval_in_progress_tag)
                if eval_done_tag not in run.tags:
                    run.tags.append(eval_done_tag)
                run.update()

            del lm_obj


def make_wandb_proj(proj_name, exist_ok=True):
    api = wandb.Api(timeout=600)

    proj = api.project(proj_name)

    try:
        proj.id

        if exist_ok:
            return
        else:
            raise ValueError(f"Project {proj_name} exists")
    except TypeError:
        # TypeError if proj dont exist
        pass

    print(f"Making project {proj_name}")

    run_name = "__temp__"
    with wandb.init(
        project=proj_name,
        job_type="temp",
        name=run_name,
        notes="Auto-created project",
    ) as run:
        run_path = run.path

    run = api.run(run_path)

    run.delete(delete_artifacts=True)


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


def get_epoch(history: pd.DataFrame, step: int) -> float:
    """Get epoch from run history

    Args:
        step (dict): step according to artifact
        run 

    Returns:
        epoch (float): epoch
    """
    
    data = history[history["train/global_step"] == step].iloc[0]
    epoch = data["train/epoch"]

    return epoch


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
    
    # Filter runs to only find the specific run by name
    runs = api.runs(path=eval_proj, filters={"display_name": eval_run_name})

    eval_bef = False
    run_id = None

    for run in runs:

        run_id = run.id

        for arti in run.logged_artifacts():
            if f"global_step_{step}" in arti.aliases:
                eval_bef = True
                break  # Exit early if found
        
        break # Exit early if run is found
    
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

    # props
    keys = ["if_prop1", "math_prop1", "code_prop1", "if_prop2", "math_prop2", "code_prop2"]

    for k in keys:
        config_dict[k] = run.config[k]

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
    parser.add_argument("--final_model_only", action="store_true", help="Whether to eval on final model only")
    parser.add_argument("--dont_loop", action="store_true", help="Flag to not loop trainer")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
