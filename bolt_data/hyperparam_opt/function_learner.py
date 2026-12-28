import argparse
import json
import itertools
import pickle
import logging
import numpy as np
from rich.logging import RichHandler
from pathlib import Path
from scipy.stats import qmc
import torch
from time import sleep
import yaml

from ..common.utils import (
    comm_train_param,
    linear_scale,
    linear_unscale,
    save_model_and_stats,
)
from ..common.wandb_utils import wait_for_runs, get_max_num_runs, get_runs
from ..optimize.max_pred import MaxOptimizer
from ..optimize.neural import NeuralOptimizer
from ..optimize.random import RandomOptimizer


# learn function landscape

# TODO read from config file
SAVE_PATH = "bolt_data/hyperparam_opt/out"

# Need to tally with trainer and evaluator,
WANDB_TRAIN_PROJ = "bolt_hpo"
WANDB_EVAL_PROJ = "bolt_hpo_eval"

WANDB_VAL_EVAL_PROJ = "" 

MAX_OBS = 8000  # default for --max_obs

# default fixed training token budget (fidelity 1.0), see params.yaml out_params
FULL_BUDGET_TOKENS = 9086444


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
    with open("bolt_data/hyperparam_opt/params.yaml", mode="r") as f:
        params_config = yaml.safe_load(f)

    is_obs_free = args.func_method == "random"

    # check if initialized/ran halfway
    init_proj = args.wandb_train_proj if is_obs_free else args.wandb_eval_proj
    try:
        runs = get_runs(init_proj)
        if is_obs_free:
            n_obs = len(runs)
        else:
            # n_obs = sum([len(run.logged_artifacts()) for run in runs])
            runs[0]
            n_obs = 1  # placeholder ( > 0)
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

        # preselect points using latin hypercube
        sampler = qmc.LatinHypercube(d=len(params_config["params"]), rng=rng)
        rand_xs = sampler.random(n=n_init_obs)

        for i in range(n_init_obs):
            run_config_dict = get_default_run_config_dict(
                args.model_name,
                args.save_path,
                i + 1,
                {"final_answer_only": args.final_answer_only},
            )

            # # update with random params
            x_params = process_params_from_random_x(rand_xs[i, :], params_config)

            # train to a fixed token budget (early stopping)
            if args.max_tokens:
                x_params["max_tokens"] = FULL_BUDGET_TOKENS

            run_config_dict["params"].update(x_params)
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
            torch.set_rng_state(torch.load(str(logs_path / "torch_rng_state.pt")))

    num_out_param = len(params_config["out_params"])

    # for model at the end
    xs = None
    ys = None

    while True:

        # sleep until training is done
        logging.info(f"Waiting for training")
        break_early = False

        while any(comms_path.iterdir()):
            if args.dont_wait:
                break_early = True
                break
            sleep(20)

        if break_early and args.cont_wo_train:
            logging.info("Not all training done, but continue to select next runs")
        elif break_early:
            logging.info("Not waiting for training, stopping function learner")
            break

        # sleep until evaluation is done
        # Check wandb for evaluation metrics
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
            logging.info("Not all evaluations in, but continue to select next runs")
        elif not evals_done and args.dont_wait:
            logging.info("Not waiting for evaluation, stopping function learner")
            break

        # get x and y from wandb evaluation results (ready for model training)
        if is_obs_free:
            # RandomOptimizer never reads ys and only uses x's width, bounds,
            # and categorical specs, so skip querying the eval project
            xs, ys, bounds, fixed_features = get_dummy_xs_ys(params_config)
        else:
            xs, ys, bounds, fixed_features = get_xs_ys_from_proj(
                params_config,
                args.wandb_eval_proj,
                # lambda run: (int(run.name.split("_")[-1]) <= 25)
            )

        n_obs = len(train_runs) if is_obs_free else len(xs)

        # after adding failed runs params
        if n_obs >= args.max_obs:
            logging.info(f"Max observations ({n_obs} >= {args.max_obs}) reached.")
            break

        logging.info(f"{n_obs} observations")

        # num runs (model training) — also account for queued comms not yet picked up
        max_num_run = get_max_num_runs(train_runs, comms_path=comms_path)

        # get function optimizer
        optim = get_optim(
            params_config,
            xs,
            ys,
            bounds,
            fixed_features,
            name=args.func_method,
            max_num_restarts=args.max_num_restarts,
            max_opt_steps=args.max_opt_steps,
        )
        optim.pen_close_thres = args.pen_close_thres

        # get val set and val indices
        if not is_obs_free and args.wandb_val_eval_proj != "":
            # get val data
            val_xs, val_ys, _, _ = get_xs_ys_from_proj(
                params_config, args.wandb_val_eval_proj
            )

            print("val add", len(val_xs))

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

            next_x = next_x.tolist()

            # exclude out params when decoding
            next_params = decode_params(next_x[:-num_out_param], params_config)

            # use output param (num_input_tokens_seen) for early stopping
            if args.max_tokens:
                # fixed token budget, don't use the queried out param
                max_tokens = FULL_BUDGET_TOKENS
            else:
                tok_op = params_config["out_params"][0]["op"]
                max_tokens = int(
                    linear_scale(next_x[-num_out_param], tok_op["min"], tok_op["max"])
                )
            next_params["max_tokens"] = max_tokens

            # make params dict for next run
            run_config_dict = get_default_run_config_dict(
                args.model_name,
                args.save_path,
                max_num_run + 1 + i,
                {"final_answer_only": args.final_answer_only},
            )

            print(next_x, next_params)

            # communicate training params
            run_config_dict["params"].update(next_params)
            comm_train_param(run_config_dict, comms_path)

        # save
        if not is_obs_free:
            save_model_and_stats(
                model,
                optim.y.flatten().mean().item(),
                optim.y.flatten().std().item(),
                args.save_path,
                file_name="hpo_nn_model",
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
            xs, ys, bounds, fixed_features = get_xs_ys_from_proj(
                params_config, args.wandb_eval_proj
            )

        # get function optimizer
        optim = get_optim(
            params_config,
            xs,
            ys,
            bounds,
            fixed_features,
            name=args.func_method,
            max_num_restarts=args.max_num_restarts,
            max_opt_steps=args.max_opt_steps,
        )
        optim.pen_close_thres = args.pen_close_thres

        # get val set and val indices
        if args.wandb_val_eval_proj != "":
            # get val data
            val_xs, val_ys, _, _ = get_xs_ys_from_proj(
                params_config, args.wandb_val_eval_proj
            )

            print("val add", len(val_xs))

            # add to optim
            optim.add_val_data(val_xs, val_ys)

        model = optim.train_model(
            steps=args.final_model_steps, val_x=optim.val_x, val_y=optim.val_y
        )

        # save
        save_model_and_stats(
            model,
            optim.y.flatten().mean().item(),
            optim.y.flatten().std().item(),
            args.save_path,
        )


# training and lora params


def get_random_params(rng, params_config: dict) -> list:
    xs = get_random_x(rng, params_config)
    params = decode_params(xs, params_config)
    return params


def get_random_x(rng, params_config: dict) -> list:
    # x for bo/function learning params
    xs = []
    # names = []

    for p_dict in params_config["params"]:
        # # param name
        # names.append(p_dict["name"])

        # randomly generate param (encoded)
        if p_dict["type"] == "float" or p_dict["type"] == "integers":
            xs.append(rng.random())
        elif p_dict["name"] == "lora_layers":
            # special for lora_layers, sampled from U(0, 1) instead of choice. Will decode into choice in decode_params
            xs.append(rng.random())
        elif p_dict["type"] == "choice":
            # integer to be mapped back to options when decoding x
            xs.append(rng.integers(0, len(p_dict["options"])))
        else:
            raise ValueError(f"Unknown random distribution type {p_dict['type']}")

    return xs


def process_params_from_random_x(rand_x: np.ndarray, params_config: dict):
    # generate rand_x ~ (0, 1)^D beforehand, then process into params

    # replace choice with integer
    for i, p_dict in enumerate(params_config["params"]):
        if p_dict["type"] == "choice" and p_dict["name"] != "lora_layers":
            rand_x[i] = int(
                np.round(linear_scale(rand_x[i], 0, len(p_dict["options"]) - 1))
            )

    # decode params
    params = decode_params(rand_x, params_config)
    return params


def decode_params(x: list, params_config: dict) -> list:
    # decode x (for function learning) into real params (for finetuning)
    params = {}

    for xi, p_dict in zip(x, params_config["params"]):
        if p_dict["type"] == "integers":
            xi = int(round(linear_scale(xi, p_dict["min"], p_dict["max"])))

        elif p_dict["type"] == "choice":
            if p_dict["name"] == "lora_layers":
                # special case for lora layers
                # map to integers
                xi = decode_params_to_lora_layers_i(xi, p_dict["options"])

            # get selected option
            dec_x = p_dict["options"][int(xi)]

        if "op" in p_dict and p_dict["name"] != "lora_layers":
            op_name = p_dict["op"]["op_name"]
            if op_name == "linear":
                # linear scaling
                dec_x = linear_scale(xi, p_dict["op"]["min"], p_dict["op"]["max"])
            elif op_name == "power_of_two":
                # 2**x
                dec_x = 2**xi
            else:
                raise ValueError(f"Unknown decoding operation {op_name}")

        # put in params dict
        params[p_dict["name"]] = dec_x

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

        # TODO set bounds outside instead?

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

        elif p_dict["name"] == "lora_layers":
            # special case for lora layers
            # map to integers
            xi = lora_layers_to_enc_params(xi, p_dict["options"])

        elif p_dict["type"] == "choice":
            # get selected option
            xi = p_dict["options"].index(p)
            bound = [0, len(p_dict["options"]) - 1]

        # map integers to float
        if p_dict["type"] == "integers":
            xi = linear_unscale(xi, p_dict["min"], p_dict["max"])

        x.append(xi)
        bounds.append(bound)

    # output to be used as params surrogate model
    for p_dict in params_config["out_params"]:
        p = all_params_dict[p_dict["name"]]
        names.append(p_dict["name"])
        xi = p

        # apply operations on outputs
        if "op" in p_dict:
            op_name = p_dict["op"]["op_name"]
            if op_name == "log":
                xi = float(np.log(p))

                # linear unscale
                # TODO refactor, don't hardcode (read from params.yaml)
                xi = linear_unscale(xi, np.log(1e5), np.log(1e7))
            elif op_name == "linear":
                xi = linear_unscale(xi, p_dict["op"]["min"], p_dict["op"]["max"])
        else:
            xi = float(linear_unscale(xi, 1e5, 1e7))
        bound = [0.0, 1.0]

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
            "num_train_epochs": 0.1,  # 1 epoch has 1M samples
            "save_steps": 200,
            "logging_steps": 100,
            "include_num_input_tokens_seen": "non_padding",  # use as budget
            "run_name": run_name,
        },
    }

    conf.update(config_additional_params)

    return conf


def get_config_from_train_run(t_run, params_config) -> dict:

    param_keys = [p["name"] for p in params_config["params"]]
    all_params_dict = {}

    base_keys = ["learning_rate", "per_device_train_batch_size"]

    for k in base_keys:
        if k in param_keys:
            all_params_dict[k] = t_run.config[k]

    # lora
    lora_key_map = {
        "r": "lora_r",
        "lora_alpha": "lora_alpha",
        "lora_dropout": "lora_dropout",
    }
    for k, v in lora_key_map.items():
        if v in param_keys:
            all_params_dict[v] = t_run.config["peft_config"]["default"][k]

    lora_add_key_map = {
        "lora_layers": "lora_layers",
        "lora_target_modules": "lora_target_modules",
    }
    for k, v in lora_add_key_map.items():
        if v in param_keys:
            all_params_dict[v] = t_run.config["peft_config_additional"][k]

    return all_params_dict


# for gp


def get_fixed_features(params_config: dict, param_names: list):
    # {param_i: [valid values]}. param_i is wrt param_names list

    # gather all options
    fixed_param_idxs = []
    options = []

    for i, n in enumerate(param_names):

        for p_dict in params_config["params"]:
            if p_dict["name"] != n:
                continue

            if p_dict["type"] == "choice" and p_dict["name"] != "lora_layers":
                options.append([int(i) for i in np.arange(len(p_dict["options"]))])
                fixed_param_idxs.append(i)
                break

    fixed_features_list = [
        dict(zip(fixed_param_idxs, values)) for values in itertools.product(*options)
    ]

    return fixed_features_list


def lora_layers_to_int_list(options):
    options_int = []
    all_i = -1

    for i, c in enumerate(options):
        if c == "all":
            # fill in dummy i for "all" later
            all_i = i
            options_int.append(0)
        else:
            options_int.append(int(c.split("_")[-1]))

    # fill in int for max layer
    max_option = int(np.max(options_int))
    max_layer = max_option + 5

    options_int[all_i] = max_layer

    return options_int


def lora_layers_to_enc_params(p, options):
    # p is the option str selected
    # return p \in (0, 1)

    max_option = int(np.max([int(c.split("_")[-1]) for c in options if c != "all"]))

    # set max_layer (all) to be max + 5 as proxy
    max_layer = max_option + 5

    if p == "all":
        # set layer to be max + 5 as proxy
        p = max_layer
    else:
        p = int(p.split("_")[-1])

    # scale it
    return linear_unscale(p, 1, max_layer)


def decode_params_to_lora_layers_i(xi, options):
    # xi \in (0, 1)
    # return lora_layers param string corresponding to xi

    options_int = lora_layers_to_int_list(options)
    max_layer = int(np.max(options_int))

    raw_sel = linear_scale(xi, 1, max_layer)

    diffs = np.array(options_int) - raw_sel
    sel_i = np.argmin(np.abs(diffs))

    return sel_i


# optim


def get_optim(
    params_config: dict,
    xs: list,
    ys: list,
    bounds: list,
    fixed_features: list[dict],
    name: str = "neural",
    max_num_restarts: int = 300,
    max_opt_steps: int = 500,
):
    # for integer features
    int_indices = []
    int_feats = []
    for i, p in enumerate(params_config["params"]):
        if p["type"] == "integers":
            int_indices.append(i)
            int_feats.append(np.arange(p["min"], p["max"] + 1).tolist())
        elif p["name"] == "lora_layers":
            int_indices.append(i)
            int_feats.append(lora_layers_to_int_list(p["options"]))

    if name == "neural":

        optim = NeuralOptimizer(
            xs,
            ys,
            bounds,
            cat_indices=[k for k in fixed_features[0].keys()],
            cat_nums=[
                len(params_config["params"][k]["options"])
                for k in fixed_features[0].keys()
            ],
            int_indices=int_indices,
            int_feats=int_feats,
        )
    elif name == "random":
        optim = RandomOptimizer(
            xs,
            ys,
            bounds,
            cat_indices=[k for k in fixed_features[0].keys()],
            cat_nums=[
                len(params_config["params"][k]["options"])
                for k in fixed_features[0].keys()
            ],
            int_indices=int_indices,
            int_feats=int_feats,
        )
    elif name == "max":
        optim = MaxOptimizer(
            xs,
            ys,
            bounds,
            cat_indices=[k for k in fixed_features[0].keys()],
            cat_nums=[
                len(params_config["params"][k]["options"])
                for k in fixed_features[0].keys()
            ],
            int_indices=int_indices,
            int_feats=int_feats,
            num_restarts=max_num_restarts,
            opt_steps=max_opt_steps,
        )
    else:
        raise ValueError(f"Unknown optimizer {name}")

    return optim


# process params


def _default_bounds_and_fixed_features(
    params_config: dict,
) -> tuple[list, list[dict]]:
    param_names = [p["name"] for p in params_config["params"]] + [
        p["name"] for p in params_config["out_params"]
    ]
    bounds = [
        [0, len(p["options"]) - 1]
        if "op" not in p and p["type"] == "choice" and p["name"] != "lora_layers"
        else [0.0, 1.0]
        for p in params_config["params"]
    ] + [[0.0, 1.0] for _ in params_config["out_params"]]
    fixed_features = get_fixed_features(params_config, param_names)
    return bounds, fixed_features


def get_dummy_xs_ys(
    params_config: dict,
) -> tuple[list, list, list, list[dict]]:
    """Stand-in for get_xs_ys_from_proj for observation-free strategies.

    RandomOptimizer draws candidates from the bounds and trains for 0 steps,
    so it only needs the input width, bounds, and categorical feature specs.
    """
    bounds, fixed_features = _default_bounds_and_fixed_features(params_config)

    # 2 rows so y std is finite, values are never read
    xs = [[0.0] * len(bounds), [1.0] * len(bounds)]
    ys = [0.0, 1.0]

    return xs, ys, bounds, fixed_features


def _runs_cache_key(runs) -> dict:
    """Cheap cache key: {run_id: state} — no history() calls needed.
    Sufficient for finished runs (state is stable). In-progress runs
    invalidate the cache when they finish or fail."""
    return {run.id: run.state for run in runs}


def get_xs_ys_from_proj(
    params_config: dict,
    wandb_eval_proj: str,
    wandb_train_proj: str = None,
    filter_func: callable = None,
    cache_path: str = None,
    force_cache: bool = False,
) -> tuple[list, list, list, list[dict]]:

    # --- cache check (skipped when filter_func is provided, as it can't be hashed) ---
    if cache_path is not None and filter_func is None:
        proj_key = wandb_eval_proj.replace("/", "_")

        if wandb_train_proj is not None:
            proj_key += "__" + wandb_train_proj.replace("/", "_")

        cache_file = Path(cache_path) / f"xs_ys_from_proj__{proj_key}.pkl"
        meta_file = Path(cache_path) / f"xs_ys_from_proj__{proj_key}_meta.json"

        if force_cache and cache_file.exists():
            logging.info(f"Loading xs/ys from cache: {cache_file}")
            with open(cache_file, "rb") as f:
                xs, ys, bounds, fixed_features = pickle.load(f)
            return xs, ys, bounds, fixed_features

    # num observations (model evals)
    try:
        runs = list(get_runs(wandb_eval_proj))
    except ValueError:
        runs = []
    # pre-fetch train_runs here to avoid a second get_runs call below
    if wandb_train_proj is not None:
        try:
            train_runs = list(get_runs(wandb_train_proj))
        except ValueError:
            train_runs = []
    else:
        train_runs = None

    if cache_path is not None and filter_func is None:
        current_meta = _runs_cache_key(runs)

        if train_runs is not None:
            current_meta.update(
                {"_train_" + k: v for k, v in _runs_cache_key(train_runs).items()}
            )

        if cache_file.exists() and meta_file.exists():
            with open(meta_file) as f:
                cached_meta = json.load(f)

            if cached_meta == current_meta:
                logging.info(f"Loading xs/ys from cache: {cache_file}")

                with open(cache_file, "rb") as f:
                    xs, ys, bounds, fixed_features = pickle.load(f)
                return xs, ys, bounds, fixed_features

    # --- compute xs, ys ---

    # TODO refactor forming of xs, ys points

    xs = []
    ys = []
    bounds, fixed_features = _default_bounds_and_fixed_features(params_config)

    # get data from wandb
    for run in runs:
        if filter_func is not None and not filter_func(run):
            continue

        # get params dict from run config
        param_keys = [p["name"] for p in params_config["params"]]
        # print(run.config.keys())
        # print(param_keys)
        all_params_dict = {p: run.config[p] for p in param_keys}

        run_hist = run.history()
        # print(run_hist)

        for _, row in run_hist.iterrows():
            row_param_dict = all_params_dict.copy()

            # output params
            out_keys = [p["name"] for p in params_config["out_params"]]
            row_param_dict.update({p: row[f"train/{p}"] for p in out_keys})

            # encode params as variables for surrogate model
            params, param_names, param_bounds = encode_params(
                row_param_dict, params_config
            )
            # print(params)

            res = float(row["eval/math500/accuracy/mean"])

            xs.append(params)
            ys.append(res)
            bounds = param_bounds
            fixed_features = get_fixed_features(params_config, param_names)

            # print(fixed_features)
            # print(row_param_dict, row, param_names, param_bounds, params, res)
            # return

    # print(xs)

    if wandb_train_proj is None:
        result = (xs, ys, bounds, fixed_features)

        if cache_path is not None and filter_func is None:
            Path(cache_path).mkdir(parents=True, exist_ok=True)

            with open(cache_file, "wb") as f:
                pickle.dump(result, f)

            with open(meta_file, "w") as f:
                json.dump(current_meta, f)

        return result

    # handle failed training runs
    for t_run in train_runs:
        # print(t_run.name, t_run.state)
        if t_run.state != "failed":
            continue

        # TEMP skip cos removed from params
        if t_run.config["per_device_train_batch_size"] == 32:
            continue

        print(t_run.name, t_run.state)

        t_run_hist = t_run.history()
        # print('failed')

        # sample for failure points
        if len(t_run_hist) == 0:
            # TODO dont hardcode (from encode params)
            min_token = 1e5 + 1
        else:
            min_token = t_run_hist[f"train/num_input_tokens_seen"].max()

        max_token = 1e7 - 1

        # sample 5
        tok_samples = np.linspace(min_token, max_token, 5)
        # print(tok_samples)

        # get params dict from run config
        all_params_dict = get_config_from_train_run(t_run, params_config)

        for s in tok_samples:
            row_param_dict = all_params_dict.copy()
            row_param_dict.update({"num_input_tokens_seen": int(s)})

            # encode params as variables for surrogate model
            params, param_names, param_bounds = encode_params(
                row_param_dict, params_config
            )

            print(row_param_dict, params)

            # n_obs += 1

            xs.append(params)
            ys.append(-0.05)  # mll will inf if y is exactly 0
            bounds = param_bounds
            fixed_features = get_fixed_features(params_config, param_names)

    result = (xs, ys, bounds, fixed_features)
    if cache_path is not None and filter_func is None:
        Path(cache_path).mkdir(parents=True, exist_ok=True)

        with open(cache_file, "wb") as f:
            pickle.dump(result, f)

        with open(meta_file, "w") as f:
            json.dump(current_meta, f)

    return result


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
            "(under 'random', caps training runs in --wandb_train_proj and skips final surrogate training)"
        ),
    )
    parser.add_argument(
        "--func_method",
        default="random",
        choices=["neural", "random", "max"],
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
        "--final_answer_only",
        action="store_true",
        help="Whether to train with direct answer",
    )
    parser.add_argument(
        "--n_init_obs",
        default=5,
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
        default=0.04,
        type=float,
        help="Closeness-penalty threshold for accepting a candidate",
    )

    parser.add_argument(
        "--max_tokens",
        action="store_true",
        help=(
            "Train every run to the full fixed token budget "
            f"({FULL_BUDGET_TOKENS} tokens, fidelity 1.0) via early stopping. "
            "By default the token budget is searched, i.e. taken from the "
            "queried num_input_tokens_seen out param"
        ),
    )

    parser.add_argument(
        "--final_model_steps",
        default=1000,
        type=int,
        help="Number of steps to train final model",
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
