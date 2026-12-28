import argparse
import logging
import numpy as np
from rich.logging import RichHandler
from pathlib import Path
import torch
from time import sleep
from tqdm import tqdm
import yaml

from ..common.utils import (
    comm_train_param,
    linear_unscale,
    save_model_and_stats,
)
from ..common.wandb_utils import wait_for_runs, get_max_num_runs, get_runs
from ..common.sampling import sobol_product_simplex
from ..optimize.max_pred import MaxOptimizer
from ..optimize.neural import NeuralOptimizer
from ..optimize.random import RandomOptimizer



# learn function landscape

# TODO read from config file
SAVE_PATH = "bolt_data/data_mixture/out_qwen4b"

 # Need to tally with trainer and evaluator,
WANDB_TRAIN_PROJ = "bolt_dm_qwen4b"
WANDB_EVAL_PROJ = "bolt_dm_qwen4b_eval" 

WANDB_VAL_EVAL_PROJ = "" 

MAX_OBS = 5000  # default for --max_obs



def main(args):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )

    logging.info(
        "Starting Function Learner. Make sure to run [black on yellow]training_runner.py[/black on yellow] and [black on yellow]eval_vllm.py[/black on yellow] as well",
        extra={"markup": True},
    )

    # keep track of rng and obs state
    logs_path = Path(args.save_path) / "logs"
    logs_path.mkdir(exist_ok=True, parents=True)

    # comms dir
    comms_path = Path(args.save_path) / "comms"
    comms_path.mkdir(exist_ok=True, parents=True)

    # get params config
    with open("bolt_data/data_mixture/params.yaml", mode="r") as f:
        params_config = yaml.safe_load(f)

    is_obs_free = args.func_method in ("random", "random_sobol")

    # check if initialized/ran halfway
    init_proj = args.wandb_train_proj if is_obs_free else args.wandb_eval_proj
    try:
        runs = get_runs(init_proj)
        n_obs = len(runs)
    except (ValueError, IndexError):
        # project dont exist
        n_obs = 0

    # guard against re-queuing initial configs on restart before evals land
    pending_comms = len(list(comms_path.glob("*.json")))
    if is_obs_free:
        n_obs = max(n_obs, pending_comms)
    elif n_obs == 0:
        if pending_comms > 0:
            n_obs = 1  # placeholder ( > 0)
        else:
            try:
                if len(get_runs(args.wandb_train_proj)) > 0:
                    n_obs = 1  # placeholder ( > 0)
            except (ValueError, IndexError):
                pass

    # get initial observations if not init yet
    if n_obs == 0:
        n_init_obs = args.n_init_obs
        logging.info(f"Initializing {n_init_obs} observations")

        # preselect points from simplexs
        rand_xs = sample_mixture(params_config, n_init_obs, rng=rng)

        for i in range(n_init_obs):
            run_config_dict = get_default_run_config_dict(
                args.model_name,
                args.save_path,
                i + 1,
            )

            # # update with random params
            x_params = process_x_into_param_dict(rand_xs[i, :], params_config)
            run_config_dict["mixture_params"] = x_params

            comm_train_param(run_config_dict, comms_path)

        # save rng
        np.save(str(logs_path / "rng.npy"), rng)

        rng_state = torch.get_rng_state()
        torch.save(rng_state, str(logs_path / "torch_rng_state.pt"))

    else:
        # load rng state to continue
        if (logs_path / "rng.npy").exists():
            rng = np.load(str(logs_path / "rng.npy"), allow_pickle=True).item()

        if (logs_path / "torch_rng_state.pt").exists():
            torch.set_rng_state(
                torch.load(str(logs_path / "torch_rng_state.pt"))
            )

    # for model at the end
    xs = None
    ys = None

    # TODO make bo loop
    while n_obs < args.max_obs:

        # sleep until training is done
        logging.info(f"Waiting for training")
        break_early = False

        while any(comms_path.iterdir()):
            if args.dont_wait:
                break_early = True
                break

            sleep(120)

        if break_early and args.cont_wo_train:
            logging.info(
                "Not all training done, but continue to select next runs"
            )
        elif break_early:
            logging.info("Not waiting for training, stopping function learner")
            break

        # sleep until evaluation is done
        # observation-free strategies: candidates don't depend on any y, so
        # there is no need to wait for evals
        if is_obs_free:
            logging.info("Random strategy: not waiting for evaluation")
            try:
                train_runs = list(get_runs(args.wandb_train_proj))
            except ValueError:
                train_runs = []
            evals_done = True
        else:
            logging.info(f"Waiting for evaluation")
            evals_done, train_runs = wait_for_runs(
                args.wandb_train_proj, dont_wait=args.dont_wait
            )

        if not evals_done and args.cont_wo_evals:
            logging.info(
                "Not all evaluations in, but continue to select next runs"
            )
        elif not evals_done and args.dont_wait:
            logging.info(
                "Not waiting for evaluation, stopping function learner"
            )
            break

        # get x and y from wandb evaluation results (ready for model training)
        if is_obs_free:
            # RandomOptimizer never reads ys and only uses x's width, so skip
            # reading every run's config/summary out of the eval project
            xs, ys, bounds = get_dummy_xs_ys(params_config, n_output=3)
        else:
            xs, ys, bounds = get_xs_ys_from_proj(
                params_config, args.wandb_eval_proj
            )

        n_obs = len(train_runs) if is_obs_free else len(xs)

        # after adding failed runs params
        if n_obs >= args.max_obs:
            logging.info(f"Max observations ({n_obs} >= {args.max_obs}) reached.")
            break

        logging.info(f"{n_obs} observations")

        # num runs (model training)
        max_num_run = get_max_num_runs(train_runs, comms_path=comms_path)

        # get function optimizer
        optim = get_optim(
            params_config,
            xs,
            ys,
            bounds,
            name=args.func_method,
            n_output=3,
            rng=rng,
            max_num_restarts=args.max_num_restarts,
            max_opt_steps=args.max_opt_steps,
        )
        optim.pen_close_thres = args.pen_close_thres

        # constraint to simplex
        optim.add_constraint(
            lambda x: ((x[0, :3].sum() - 1).abs() + (x[0, 3:].sum() - 1).abs()),
            constraint_thres=0.05,
        )

        # get val set and val indices
        if not is_obs_free and args.wandb_val_eval_proj != "":
            # get val data
            val_xs, val_ys, _ = get_xs_ys_from_proj(
                params_config, args.wandb_val_eval_proj
            )

            # add to optim
            optim.add_val_data(val_xs, val_ys)

        # get next param query
        next_xs, next_vals, model = optim.get_next_query(
            return_model=True, n_query=args.n_query
        )
        print(f"next x stds: {next_vals}")

        for i, next_x in enumerate(next_xs):
            if next_x is None:
                continue

            # normalize next_x
            sum1 = torch.sum(next_x[:3])
            sum2 = torch.sum(next_x[3:])
            print(sum1, sum2)
            next_x[:3] /= sum1
            next_x[3:] /= sum2

            print("normalized", next_x)

            next_x = next_x.tolist()

            # exclude out params when decoding
            next_params = process_x_into_param_dict(next_x, params_config)

            # make params dict for next run
            run_config_dict = get_default_run_config_dict(
                args.model_name,
                args.save_path,
                max_num_run + 1 + i,
            )

            print(next_params)
            run_config_dict["mixture_params"] = next_params

            # communicate training params
            comm_train_param(run_config_dict, comms_path)

        # save
        if not is_obs_free:
            save_model_and_stats(
                model,
                optim.y.mean(dim=0),
                optim.y.std(dim=0),
                args.save_path,
                file_name="dm_nn_model",
            )
        del optim, model

        # save rng
        np.save(str(logs_path / "rng.npy"), rng)

        rng_state = torch.get_rng_state()
        torch.save(rng_state, str(logs_path / "torch_rng_state.pt"))

        if args.dont_loop:
            break

    if n_obs >= args.max_obs and not is_obs_free:
        logging.info(f"Max observations ({n_obs} >= {args.max_obs})")
        logging.info("Training final model")

        # train and save final model
        if xs is None or ys is None:
            # get x and y from wandb evaluation results (ready for model training)
            xs, ys, bounds = get_xs_ys_from_proj(
                params_config, args.wandb_eval_proj
            )

        # get function optimizer
        optim = get_optim(
            params_config,
            xs,
            ys,
            bounds,
            name=args.func_method,
            n_output=3,
            rng=rng,
        )

        # get val set and val indices
        if args.wandb_val_eval_proj != "":
            # get val data
            val_xs, val_ys, _ = get_xs_ys_from_proj(
                params_config, args.wandb_val_eval_proj
            )

            # add to optim
            optim.add_val_data(val_xs, val_ys)

        model = optim.train_model(
            steps=1000, val_x=optim.val_x, val_y=optim.val_y
        )

        # save
        save_model_and_stats(
            model,
            optim.y.mean(dim=0),
            optim.y.std(dim=0),
            args.save_path,
            file_name="dm_nn_model",
        )


# sampling


def get_simplex_blocks(params_config: dict) -> list:
    """Number of mixture components per training stage.

    Params are grouped by the trailing character of their name, so
    (if_prop1, math_prop1, code_prop1) is one simplex and (if_prop2, ...)
    is another.
    """
    steps = np.unique([p["name"][-1] for p in params_config["params"]])

    return [
        int(np.sum([(p["name"][-1] == i) for p in params_config["params"]]))
        for i in steps
    ]


def sample_mixture(
    params_config: dict, n: int, rng: np.random.Generator = None
):
    """Product of 2 simplex"""
    # sample jointly over Delta^(n-1) x Delta^(n-1) using 2(n-1) Sobol dims
    return sobol_product_simplex(
        get_simplex_blocks(params_config), n, rng=rng
    )


# training and lora params


def process_x_into_param_dict(rand_x: np.ndarray, params_config: dict):
    params = {
        p["name"]: float(rand_x[i])
        for i, p in enumerate(params_config["params"])
    }

    return params


def encode_params(all_params_dict: dict, params_config: dict):
    # find correct params and convert to x following params_config (include input and output params)
    # params to x
    x = []
    names = []
    bounds = []

    # training params
    for p_dict in params_config["params"]:
        p = all_params_dict[p_dict["name"]]
        names.append(p_dict["name"])
        xi = p
        bound = [0.0, 1.0]

        # unapply operations
        if "op" in p_dict:
            op_name = p_dict["op"]["op_name"]
            bound = [0.0, 1.0]

            if op_name == "linear":
                # linear unscaling
                xi = linear_unscale(p, p_dict["op"]["min"], p_dict["op"]["max"])

            elif op_name == "power_of_two":
                # 2**x
                xi = int(np.log2(p))
            else:
                raise ValueError(f"Unknown decoding operation {op_name}")

        elif p_dict["type"] == "choice":
            # get selected option
            xi = p_dict["options"].index(p)
            bound = [0, len(p_dict["options"]) - 1]

        # map integers to float
        if p_dict["type"] == "integers":
            xi = linear_unscale(xi, p_dict["min"], p_dict["max"])

        x.append(xi)
        bounds.append(bound)

    return x, names, bounds


def get_default_run_config_dict(
    model_name, save_path, run_idx, config_additional_params: dict = dict()
) -> dict:
    run_name = f"run_{run_idx}"

    conf = {
        "model_name": model_name,
        "params": {
            "output_dir": f"{save_path}/{run_name}",
            "num_train_epochs": 5,  # Will early stop based on number of tokens instead
            "save_strategy": "no",
            "logging_steps": 100,
            "include_num_input_tokens_seen": "non_padding",  # use as budget
            "run_name": run_name,
            "learning_rate": 1e-4,
            "per_device_train_batch_size": 16,
            "lora_r": 8,
            "lora_alpha": 8,
            "lora_dropout": 0.05,
            "lora_layers": "all",
            "lora_target_modules": "q_proj,v_proj",
        },
    }

    conf.update(config_additional_params)

    return conf


# optim


def get_optim(
    params_config: dict,
    xs: list,
    ys: list,
    bounds: list,
    name: str = "neural",
    n_output: int = 1,
    rng: np.random.Generator = None,
    max_num_restarts: int = 300,
    max_opt_steps: int = 500,
):

    if name == "neural":
        optim = NeuralOptimizer(
            xs, ys, bounds, n_output=n_output  # to eval on 3 datasets
        )
    elif name == "random":
        optim = RandomOptimizer(
            xs, ys, bounds, n_output=n_output  # to eval on 3 datasets
        )
    elif name == "random_sobol":
        optim = RandomOptimizer(
            xs,
            ys,
            bounds,
            n_output=n_output,  # to eval on 3 datasets
            sampler="random_sobol",
            simplex_blocks=get_simplex_blocks(params_config),
            rng=rng,
        )
    elif name == "max":
        optim = MaxOptimizer(
            xs,
            ys,
            bounds,
            n_output=n_output,  # to eval on 3 datasets
            num_restarts=max_num_restarts,
            opt_steps=max_opt_steps,
        )
    else:
        raise ValueError(f"Optimizer {name} not implemented for data mixture")

    return optim


# process params


def get_dummy_xs_ys(
    params_config: dict, n_output: int = 1
) -> tuple[list, list, list]:
    """Stand-in for get_xs_ys_from_proj for observation-free strategies.

    RandomOptimizer draws candidates from the bounds and filters them by the
    constraint (both fixed), and trains for 0 steps, so the only thing it takes
    from the observations is the width of x. encode_params reads the bounds off
    params_config, so a placeholder params dict is enough to get them.
    """
    placeholder_params = {}

    for p_dict in params_config["params"]:
        if p_dict["type"] == "choice":
            p = p_dict["options"][0]
        elif p_dict.get("op", {}).get("op_name") == "linear":
            p = p_dict["op"]["min"]
        elif p_dict.get("op", {}).get("op_name") == "power_of_two":
            p = 1
        else:
            p = p_dict.get("min", 0.0)

        placeholder_params[p_dict["name"]] = p

    _, _, bounds = encode_params(placeholder_params, params_config)

    # 2 rows so y std is finite, values are never read
    xs = [[0.0] * len(bounds), [1.0] * len(bounds)]
    ys = [[0.0] * n_output, [1.0] * n_output]

    return xs, ys, bounds


def get_xs_ys_from_proj(
    params_config: dict, wandb_eval_proj: str
) -> tuple[list, list, list]:
    # num observations (model evals)
    runs = get_runs(wandb_eval_proj)

    # TODO refactor forming of xs, ys points

    xs = []
    ys = []
    bounds = [
        [0, len(p["options"]) - 1]
        if "op" not in p and p["type"] == "choice"
        else [0.0, 1.0]
        for p in params_config["params"]
    ]

    # get data from wandb
    for run in tqdm(runs):
        # get params dict from run config
        param_keys = [p["name"] for p in params_config["params"]]

        # config saved by trainer
        params_dict = {p: run.config[p] for p in param_keys}

        # encode params as variables for surrogate model
        params, param_names, param_bounds = encode_params(
            params_dict, params_config
        )

        row = run.summary

        try:
            res_if = float(row["eval/ifeval/accuracy/mean"])
            res_math = float(row["eval/minerva_math500/accuracy/mean"])
            res_code = float(row["eval/mbpp_plus_instruct/accuracy/mean"])

            res = [res_if, res_math, res_code]

        except KeyError:
            print(row)
            continue

        xs.append(params)
        ys.append(res)
        bounds = param_bounds

    return xs, ys, bounds


# parse args


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("model_name", type=str, help="Model name (from hf)")
    parser.add_argument(
        "--save_path",
        default=SAVE_PATH,
        type=str,
        help="path to save to, to communicate with training_runner",
    )

    parser.add_argument(
        "--max_obs",
        default=MAX_OBS,
        type=int,
        help=(
            "Stop collecting once the eval project holds this many observations "
            "(under 'random'/'random_sobol', caps training runs in --wandb_train_proj and skips final surrogate training)"
        ),
    )
    parser.add_argument(
        "--func_method",
        default="random",
        choices=["neural", "random", "random_sobol", "max"],
        type=str,
        help="Method used to select points to query",
    )
    parser.add_argument(
        "--wandb_train_proj",
        default=WANDB_TRAIN_PROJ,
        type=str,
        help="Wandb train project name",
    )
    parser.add_argument(
        "--wandb_eval_proj",
        default=WANDB_EVAL_PROJ,
        type=str,
        help="Wandb eval project name",
    )
    parser.add_argument(
        "--wandb_val_eval_proj",
        default=WANDB_VAL_EVAL_PROJ,
        type=str,
        help="Wandb eval project name for val data",
    )

    parser.add_argument(
        "--n_init_obs",
        default=16,
        type=int,
        help="Number of initial observations",
    )
    parser.add_argument(
        "--n_query",
        default=5,
        type=int,
        help="Number of queries per step",
    )

    # --func_method max only
    parser.add_argument(
        "--max_num_restarts",
        default=300,
        type=int,
        help="LHS restarts for the max acquisition",
    )
    parser.add_argument(
        "--max_opt_steps",
        default=500,
        type=int,
        help="Gradient steps per restart for the max acquisition",
    )
    parser.add_argument(
        "--pen_close_thres",
        default=0.15,
        type=float,
        help="Closeness-penalty threshold for accepting a candidate",
    )

    parser.add_argument(
        "--dont_loop", action="store_true", help="Flag to not loop trainer"
    )
    parser.add_argument(
        "--dont_wait",
        action="store_true",
        help="Flag to not wait for training or evaluations",
    )
    parser.add_argument(
        "--cont_wo_evals",
        action="store_true",
        help="Flag to continue even if not all evaluations are done",
    )
    parser.add_argument(
        "--cont_wo_train",
        action="store_true",
        help="Flag to continue even if not all training are done",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
