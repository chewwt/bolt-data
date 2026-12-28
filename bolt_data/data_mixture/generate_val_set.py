# generate for validation set for uncertainty calibration

import argparse
import logging
import numpy as np
from rich.logging import RichHandler
from pathlib import Path
import torch
import yaml

from ..common.utils import comm_train_param
from .function_learner import (
    get_default_run_config_dict,
    process_x_into_param_dict,
    sample_mixture
)


SAVE_PATH = "bolt_data/data_mixture/out_val_sobol_qwen4b"

def main(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )

    logging.info("Randomly selecting points for validation set")

    # comms dir
    comms_path = Path(args.save_path) / "comms"
    comms_path.mkdir(exist_ok=True, parents=True)

    # get params config
    with open("bolt_data/data_mixture/params.yaml", mode="r") as f:
        params_config = yaml.safe_load(f)

    n_val_runs = args.n_val_runs  # must be 2**m
    logging.info(f"Selecting {n_val_runs} runs")

    # preselect points from simplex
    rand_xs = sample_mixture(
        params_config, n_val_runs, rng=rng
    )

    for i in range(n_val_runs):
        run_config_dict = get_default_run_config_dict(
            args.model_name,
            args.save_path,
            i + 1,
        )

        # update with random params
        x_params = process_x_into_param_dict(rand_xs[i, :], params_config)
        run_config_dict["mixture_params"] = x_params

        # communicate to trainer
        comm_train_param(run_config_dict, comms_path)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("model_name", type=str, help="Model name (from hf)")
    parser.add_argument(
        "--save_path", default=SAVE_PATH, type=str, help="Path to save to"
    )

    parser.add_argument(
        "--seed", default=1, type=int, help="Random seed"
    )
    parser.add_argument(
        "--n_val_runs",
        default=16,
        type=int,
        help="Number of validation runs to sample (power of 2 for Sobol)",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
