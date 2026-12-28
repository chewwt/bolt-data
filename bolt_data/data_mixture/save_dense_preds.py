"""
Run with:                         
python -m bolt_data.data_mixture.save_dense_preds \
    --save_path bolt_data/data_mixture/out_qwen4b \
    --n_per_dim 51   
"""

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

from ..common.model_config import config_from_state_dict, load_model_config
from ..optimize.neural import FeatureNet, unstandardize_y
from .function_learner import process_x_into_param_dict


SAVE_PATH = "bolt_data/data_mixture/out_qwen4b"


class EvalDataset(Dataset):
    def __init__(self, pts):
        self.pts = pts

    def __len__(self):
        return len(self.pts)

    def __getitem__(self, idx):
        return self.pts[idx]


def resolve_arch(model_path, state_dict):
    """(n_layers, hidden_dim) for a checkpoint.

    The config.json written at training time is authoritative; for checkpoints
    saved before it existed the shape is read back off the weights themselves, so
    neither a flag nor the filename is ever needed.
    """
    cfg = load_model_config(model_path) or config_from_state_dict(state_dict)
    return cfg["n_layers"], cfg["hidden_dim"]


def main(args):
    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )

    with open("bolt_data/data_mixture/params.yaml", mode="r") as f:
        params_config = yaml.safe_load(f)

    model_suffix = f"_{args.model_name}" if args.model_name != "" else ""
    model_path = Path(args.save_path) / f"dm_nn_model{model_suffix}.pt"
    stats_path = (
        Path(args.save_path) / f"dm_nn_model{model_suffix}_standardize.csv"
    )
    logging.info(f"model path: {model_path}")

    df = pd.read_csv(stats_path)
    y_mean = df["y_mean"].to_numpy()  # (3,)
    y_std = df["y_std"].to_numpy()    # (3,)

    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found")

    logging.info("Loading FeatureNet model")
    n_params = len(params_config["params"])

    state_dict = torch.load(model_path)
    n_layers, hidden_dim = resolve_arch(model_path, state_dict)

    try:
        model = FeatureNet(
            n_params, n_output=3, hidden_dim=hidden_dim, n_layers=n_layers
        )
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        print(e)
        print("loading with dropout")
        model = FeatureNet(
            n_params,
            n_output=3,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            add_dropout=True,
        )
        model.load_state_dict(state_dict)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    eval_grid_points = get_simplex_grid_points(args.n_per_dim)
    logging.info(f"Evaluating {len(eval_grid_points)} grid points")

    eval_dataloader = DataLoader(
        EvalDataset(eval_grid_points), batch_size=256, shuffle=False
    )

    preds = []
    with torch.no_grad():
        for batch in tqdm(eval_dataloader):
            batch = batch.float().to(device)
            pred = model(batch)  # (batch, 3)
            preds.append(pred.detach().cpu())

    preds = torch.cat(preds, dim=0).numpy()  # (N, 3)

    # save all points with raw predictions and unstandardized scores
    param_names = [p["name"] for p in params_config["params"]]
    pts_df = pd.DataFrame(eval_grid_points.numpy(), columns=param_names)

    output_keys = ["if", "math", "code"]
    for i, key in enumerate(output_keys):
        pts_df[f"predicted_{key}"] = preds[:, i]
        pts_df[f"score_{key}"] = unstandardize_y(preds[:, i], y_mean[i], y_std[i])

    pts_df["predicted_mean"] = preds.mean(axis=1)
    # unstandardize each metric then average
    unstd_preds = np.stack(
        [unstandardize_y(preds[:, i], y_mean[i], y_std[i]) for i in range(3)], axis=1
    )
    pts_df["score_mean"] = unstd_preds.mean(axis=1)

    baselines = np.array([0.5120, 0.492, 0.8042])
    improvements = unstd_preds - baselines  # (N, 3)
    pts_df["improvement_mean"] = improvements.mean(axis=1)

    score_stds = unstd_preds.std(axis=0)  # (3,) std of each metric over grid
    normalized_improvements = improvements / score_stds  # (N, 3)
    pts_df["improvement_varnorm_mean"] = normalized_improvements.mean(axis=1)

    # Chebyshev scalarization: penalize the worst normalized improvement
    # Higher is better; balances across objectives
    pts_df["chebyshev_score"] = normalized_improvements.min(axis=1)

    out_csv = f"{args.save_path}/grid_points_dense_pred_only{model_suffix}.csv"
    pts_df.to_csv(out_csv, index=False)
    logging.info(f"Saved predictions to {out_csv}")
    logging.info(f"Per-metric score stds over grid: if={score_stds[0]:.4f}, math={score_stds[1]:.4f}, code={score_stds[2]:.4f}")

    # report best params per output and aggregate
    output_labels = ["IFEval", "Math500", "MBPP+", "Mean Improvement", "Mean Improvement (var-norm)", "Chebyshev"]
    pred_cols = [f"predicted_{k}" for k in output_keys] + ["improvement_mean", "improvement_varnorm_mean", "chebyshev_score"]
    score_cols = [f"score_{k}" for k in output_keys] + ["improvement_mean", "improvement_varnorm_mean", "chebyshev_score"]
    score_keys = [f"score_{k}" for k in output_keys]

    for label, pred_col, score_col in zip(output_labels, pred_cols, score_cols):
        max_i = pts_df[pred_col].argmax()
        best_x = eval_grid_points[max_i].numpy()
        best_score = pts_df[score_col][max_i]
        print(f"\nBest for {label}:")
        print(f"  score: {best_score:.4f}")
        if label in ("Mean Improvement", "Mean Improvement (var-norm)", "Chebyshev"):
            for key, sc, baseline in zip(output_keys, score_keys, baselines):
                print(f"    {key}: {pts_df[sc][max_i]:.4f} (baseline {baseline:.4f}, improvement {pts_df[sc][max_i] - baseline:+.4f})")
            best_params = process_x_into_param_dict(best_x, params_config)
            print("  best point:")
            for name, val in best_params.items():
                print(f"    {name}: {val:.4f}")


def get_simplex_grid_points(n_per_dim: int = 20):
    """Sample a triangular grid over product of two 3-simplices.

    For each 3-simplex (x1+x2+x3=1, xi>=0), enumerates all integer
    points (a,b,c) with a+b+c=n_per_dim, giving C(n_per_dim+2,2) points.
    Returns the Cartesian product of both simplices.
    """
    simplex_pts = []
    for a in range(n_per_dim + 1):
        for b in range(n_per_dim + 1 - a):
            c = n_per_dim - a - b
            simplex_pts.append([a / n_per_dim, b / n_per_dim, c / n_per_dim])
    simplex_pts = np.array(simplex_pts, dtype=np.float32)  # (M, 3)

    # Cartesian product of two simplices
    M = len(simplex_pts)
    idx1, idx2 = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
    pts = np.concatenate(
        [simplex_pts[idx1.ravel()], simplex_pts[idx2.ravel()]], axis=1
    )
    return torch.tensor(pts)  # (M^2, 6)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--save_path", default=SAVE_PATH, type=str, help="path to save to"
    )
    parser.add_argument(
        "--model_name", default="", type=str, help="model name suffix"
    )
    parser.add_argument(
        "--n_per_dim",
        default=51,
        type=int,
        help="grid resolution per simplex dimension; C(n+2,2)^2 total points",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
