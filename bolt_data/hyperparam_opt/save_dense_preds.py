import argparse
import numpy as np
import logging
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from rich.logging import RichHandler
import pandas as pd
from pathlib import Path
import yaml

from ..common.utils import linear_scale, linear_unscale
from .function_learner import decode_params
from ..common.model_config import resolve_arch
from ..optimize.neural import NeuralOptimizer, FeatureNet, get_device, unstandardize_y


SAVE_PATH = "bolt_data/hyperparam_opt/out_qwen4b"


# Define a custom dataset
class EvalDataset(Dataset):
    def __init__(self, pts):
        self.pts = pts
    
    def __len__(self):
        return len(self.pts)
    
    def __getitem__(self, idx):
        return self.pts[idx]
    

def main(args):
    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )

    # get params config
    with open("bolt_data/hyperparam_opt/params.yaml", mode="r") as f:
        params_config = yaml.safe_load(f)


    # load model instead of training
    model_path = Path(args.save_path) / f"hpo_nn_model{f'_{args.model_name}' if args.model_name != '' else ''}.pt"
    logging.info(f"model path: {model_path}")

    # y mean and std
    df = pd.read_csv(Path(args.save_path) / f"hpo_nn_model{f'_{args.model_name}' if args.model_name != '' else ''}_standardize.csv")
    y_mean = df.iloc[0]["y_mean"]
    y_std = df.iloc[0]["y_std"]

    if model_path.exists():
        logging.info(f"Loading FeatureNet model")

        # get val predictions
        cat_indices = []
        cat_nums = []

        for i, p in enumerate(params_config["params"]):
            if p["type"] == "choice" and p["name"] != "lora_layers":
                cat_indices.append(i)
                cat_nums.append(len(p["options"]))
        
        # Depth and width come from the checkpoint itself — the config.json
        # written at training time, or the weights for anything saved before
        # that existed — so the filename never has to encode the architecture.
        state_dict = torch.load(model_path)
        n_layers, hidden_dim = resolve_arch(model_path, state_dict)

        try:
            model = FeatureNet(
                len(params_config["params"]) + len(params_config["out_params"]),
                cat_indices=cat_indices,
                cat_nums=cat_nums,
                n_layers=n_layers,
                hidden_dim=hidden_dim,
            )

            model.load_state_dict(state_dict)
        except RuntimeError as e:
            print(e)
            print("loading mlp with dropout")
            model = FeatureNet(
                len(params_config["params"]) + len(params_config["out_params"]),
                cat_indices=cat_indices,
                cat_nums=cat_nums,
                n_layers=n_layers,
                hidden_dim=hidden_dim,
                add_dropout=True
            )
            model.load_state_dict(state_dict)

        model = model.to(get_device())

        # dummy optim
        # (only need to set bounds for save_model_mean_std)
        bounds = get_param_bounds(params_config)
        optim = NeuralOptimizer(
            [[0] * len(bounds)],
            [0],
            bounds,
            cat_indices=cat_indices,
            cat_nums=cat_nums
        )
    else: 
        raise FileNotFoundError(f"{model_path} not found")

    model.eval()


    # get eval grid points
    eval_grid_points = get_grid_points(params_config, max_n_per_dim=31)

    # eval
    preds = []

    device = next(model.parameters()).device
    print(device)

    # Instantiate the Dataset
    eval_dataset = EvalDataset(eval_grid_points)

    # Create the DataLoader
    batch_size = 32 
    eval_dataloader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for batch in tqdm(eval_dataloader):
            
            batch = batch.float()

            batch = batch.to(device)
            pred = model(batch)

            preds += pred.detach().squeeze().cpu().tolist()
            
    # save all points
    pts_df = pd.DataFrame(eval_grid_points, columns=[f'x{i}' for i in range(eval_grid_points.shape[1])])
    pts_df["predicted"] = np.array(preds)
    pts_df["predicted_score"] = unstandardize_y(pts_df["predicted"].to_numpy(), y_mean, y_std)
    pts_df.to_csv(f"{args.save_path}/grid_points_dense_pred_only{f'_{args.model_name}' if args.model_name != '' else ''}.csv", index=False)


    max_i = np.argmax(preds)

    best_params = decode_params(eval_grid_points[max_i, :-1], params_config)
    max_tokens = int(linear_scale(eval_grid_points[max_i, -1], 1e5, 9.1e6))
    best_params["max_tokens"] = max_tokens

    print(eval_grid_points[max_i, :], best_params, preds[max_i], pts_df["predicted_score"][max_i].item())
    

def get_grid_points(params_config, max_n_per_dim: int = 11):
    # x grid points (in gp domain space)

    pts_per_dim = []

    for p_dict in params_config["params"]:
        if p_dict["type"] == "float":
            xs = np.linspace(0.0, 1.0, max_n_per_dim)
        elif p_dict["type"] == "integers":
            int_min = p_dict["min"]
            int_max = p_dict["max"]

            if (int_max - int_min + 1) < max_n_per_dim:
                xs = np.arange(int_min, int_max + 1)
            else:
                # subselect points
                xs = np.linspace(int_min, int_max, max_n_per_dim, dtype=int)

            xs = linear_unscale(xs, int_min, int_max)
        elif p_dict["type"] == "choice":
            options = p_dict["options"]
            if p_dict["name"] == "lora_layers":
                # special for lora_layers
                xs = lora_layers_options_to_xs(options)
            else:
                # discrete option index
                xs = np.arange(0, len(options))
        else:
            raise ValueError(
                f"Unknown param dict type {p_dict['type']} for {p_dict['name']}"
            )

        pts_per_dim.append(xs)

    # output in params surrogate model
    for p_dict in params_config["out_params"]:
        if p_dict["type"] == "float":
            xs = np.linspace(0.0, 1.0, max_n_per_dim)
        else:
            raise ValueError(
                f"Unknown output param dict type {p_dict['type']} for {p_dict['name']}"
            )

        pts_per_dim.append(xs)

    # meshgrid to make N-d grid
    grids = np.meshgrid(*pts_per_dim, indexing="ij")

    grid_points = np.vstack([grid.ravel() for grid in grids]).T

    return grid_points


def lora_layers_options_to_xs(options):
    options_int = []
    all_i = -1

    for i, c in enumerate(options):
        if c == "all":
            # fill in dummy i for "all" later
            all_i = i
            options_int.append(0)
        else:
            options_int.append(int(c.split("_")[-1]))

    max_option = int(np.max(options_int))
    max_layer = max_option + 5

    options_int[all_i] = max_layer
    options_int = np.array(options_int)

    xs = linear_unscale(options_int, np.min(options_int), max_layer)
    return xs


def get_param_bounds(params_config: dict):

    bounds = []

    for p_dict in params_config["params"]:
        bound = [0.0, 1.0]

        if p_dict["type"] == "choice" and p_dict["name"] != "lora_layers":
            bound = [0, len(p_dict["options"]) - 1]
        
        bounds.append(bound)

    for p_dict in params_config["out_params"]:
        bound = [0.0, 1.0]
        bounds.append(bound)

    return bounds


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--save_path",
        default=SAVE_PATH,
        type=str,
        help="path to save to",
    )

    parser.add_argument(
        "--model_name",
        default="",
        type=str,
        help="model name",
    )


    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
