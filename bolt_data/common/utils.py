import json
import logging
from pathlib import Path
import pandas as pd
import torch.nn as nn
import torch


# comms for function learner and training runner

def comm_train_param(run_config_dict: dict, comms_path: Path, verbose: bool = True):
    """Communicate params to start training

    Args:
        params_dict (dict): Default parameter config
        comms_path (Path): Path to folder to save params json
    """
    run_name = run_config_dict["params"]["run_name"]

    logging.info(
        f"To start [black on cyan]{run_name}[/black on cyan]",
        extra={"markup": True},
    )

    if verbose:
        logging.info(f"Params: {run_config_dict}")

    # trainer will delete when done
    with (comms_path / f"{run_name}.json").open("w") as f:
        json.dump(run_config_dict, f)


# for params processing


def linear_scale(val, lin_min, lin_max):
    lin_min = float(lin_min)
    lin_max = float(lin_max)
    return val * (lin_max - lin_min) + lin_min


def linear_unscale(val, lin_min, lin_max):
    lin_min = float(lin_min)
    lin_max = float(lin_max)
    return (val - lin_min) / float(lin_max - lin_min)


# for distributed training

def is_main_process():
    # Accelerate
    try:
        from accelerate import Accelerator
        return Accelerator().is_main_process
    except Exception:
        pass

    # torch.distributed (torchrun fallback)
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
    except Exception:
        pass

    # No distributed setup
    return True


# saving model

def save_model_and_stats(
    model: nn.Module,
    y_mean,
    y_std,
    save_path: str,
    file_name: str = "hpo_nn_model"
):

    model.cpu()
    torch.save(model.state_dict(), f"{save_path}/{file_name}.pt")
    y_mean_list = (
        y_mean.detach().cpu().reshape(-1).tolist()
        if isinstance(y_mean, torch.Tensor)
        else (list(y_mean) if isinstance(y_mean, (list, tuple)) else [y_mean])
    )
    y_std_list = (
        y_std.detach().cpu().reshape(-1).tolist()
        if isinstance(y_std, torch.Tensor)
        else (list(y_std) if isinstance(y_std, (list, tuple)) else [y_std])
    )
    df = pd.DataFrame(
        {
            "y_mean": y_mean_list,
            "y_std": y_std_list,
        }
    )
    df.to_csv(f"{save_path}/{file_name}_standardize.csv", index=False)
