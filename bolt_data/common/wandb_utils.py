
from rich.console import Console
from time import sleep
import wandb

from .wandb_tags import WANDB_EVAL_STATUS


def wait_for_runs(wandb_train_proj, dont_wait: bool = False):
    # check all runs have eval done tags

    console = Console()

    all_done = False

    while not all_done:
        runs = get_runs(wandb_train_proj)
        n_done = 0

        for run in runs:
            if WANDB_EVAL_STATUS.eval_done.name in run.tags:
                n_done += 1
            elif run.state == "failed" or run.state == "crashed":
                n_done += 1

            console.print(
                f"[bold green]Runs done evaluating:[/] {n_done}/{len(runs)}",
                end="\r",
            )

        if n_done == len(runs):
            all_done = True
        elif dont_wait:
            break
        else:
            # sleep for 2 mins
            sleep(120)

    console.print(f"[bold green]Runs done evaluating:[/] {n_done}/{len(runs)}")
    return all_done, runs


def get_max_num_runs(runs, comms_path=None):

    max_val = 1

    for run in runs:
        run_idx = int(run.name.split("_")[-1])
        if run_idx > max_val:
            max_val = run_idx

    if comms_path is not None:
        for comms_file in comms_path.iterdir():
            try:
                run_idx = int(comms_file.stem.split("_")[-1])
                if run_idx > max_val:
                    max_val = run_idx
            except (ValueError, IndexError):
                pass

    return max_val


def get_runs(proj):
    api = wandb.Api(timeout=600)
    runs = api.runs(path=proj)

    return runs
