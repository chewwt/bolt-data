# generate for validation set for uncertainty calibration

import argparse
import logging
import numpy as np
from rich.logging import RichHandler
from pathlib import Path
from scipy.stats import qmc
import torch
import yaml

from ..common.utils import linear_scale
from .function_learner import (
    get_default_run_config_dict,
    comm_train_param,
    process_params_from_random_x
)


SAVE_PATH = "bolt_data/hyperparam_opt/out_val_lhc"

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
    with open("bolt_data/hyperparam_opt/params.yaml", mode="r") as f:
        params_config = yaml.safe_load(f)

    n_val_runs = args.n_val_runs
    logging.info(f"Selecting {n_val_runs} runs")

    # for early stop selection
    tok_params = params_config["out_params"][0]

    # preselect points using latin hypercube
    sampler = qmc.LatinHypercube(d=len(params_config["params"]), rng=rng)
    rand_xs = sampler.random(n=n_val_runs)

    for i in range(n_val_runs):
        # train_args, lora_args = get_random_args(rng, i + 1, SAVE_PATH)
        run_config_dict = get_default_run_config_dict(
            args.model_name,
            args.save_path,
            i + 1,
            {"final_answer_only": args.final_answer_only},
        )
        # params_dict.update(get_random_params_dict(rng))

        # # update with random params
        x_params = process_params_from_random_x(rand_xs[i, :], params_config)

        # train to the end
        # include random no. of tokens
        rand_i = rng.random()
        tok_stop = int(
            linear_scale(rand_i, tok_params["op"]["min"], tok_params["op"]["max"])
        )
        x_params["max_tokens"] = tok_stop

        # communicate to trainer
        run_config_dict["params"].update(x_params)
        comm_train_param(run_config_dict, comms_path)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("model_name", type=str, help="Model name (from hf)")
    parser.add_argument(
        "--final_answer_only",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Whether to train with direct answer",
    )
    parser.add_argument(
        "--save_path", default=SAVE_PATH, type=str, help="Path to save to"
    )

    parser.add_argument(
        "--seed", default=1, type=int, help="Random seed"
    )
    parser.add_argument(
        "--n_val_runs", default=15, type=int, help="Number of validation runs to sample"
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
