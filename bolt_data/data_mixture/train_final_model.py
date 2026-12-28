import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
import torch
import yaml

from ..common.model_config import save_model_config
from ..optimize.neural import (
    train_model, remove_dropout
)
from .function_learner import get_xs_ys_from_proj


SAVE_PATH = "bolt_data/data_mixture/out_qwen4b"
WANDB_EVAL_PROJ = "bolt_dm_qwen4b_eval" 
WANDB_VAL_EVAL_PROJ = None

def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # get params config
    with open("bolt_data/data_mixture/params.yaml", mode="r") as f:
        params_config = yaml.safe_load(f)

    # get observations
    xs, ys, bounds = get_xs_ys_from_proj(params_config, args.wandb_eval_proj)
    
    if args.wandb_val_eval_proj is not None:
        val_xs, val_ys, _ = get_xs_ys_from_proj(params_config, args.wandb_val_eval_proj)

        # view pca of xs and val_xs
        save_pca(xs, val_xs, args.save_path)
        print(len(xs), len(val_xs))
    
    else:
        print(len(xs))

    # train model without optim
    x = torch.Tensor(xs)
    y = torch.Tensor(ys)

    if args.wandb_val_eval_proj is not None:
        val_x = torch.Tensor(val_xs)
        val_y = torch.Tensor(val_ys)
    else:
        val_x = None
        val_y = None

    # scale/standardize y
    y_mean = y.mean(dim=0)
    y_std = y.std(dim=0)

    model = train_model(
        x,
        y,
        val_x=val_x,
        val_y=val_y,
        steps=args.final_model_steps,
        model_name=args.model_name,
        n_output=3,
        add_dropout=True,
        es_patience=100,
        es_min_delta=0.0003,
        lr=args.lr,
        lr_schedule=args.lr_schedule,
    )

    # remove dropout
    model = remove_dropout(model)

    # save_model_and_stats
    model.cpu()

    Path(args.save_path).mkdir(parents=True, exist_ok=True)
    model_path = f"{args.save_path}/dm_nn_model_{args.model_name}.pt"
    torch.save(model.state_dict(), model_path)
    print("Saved to", model_path)

    # config.json so the checkpoint states its own architecture rather than relying
    # on the filename; same schema push_to_hf_hub.py publishes as config.json.
    cfg_path = save_model_config(model_path, model.state_dict())
    print("Saved config to", cfg_path)

    print(y_mean.detach().cpu().tolist())
    df = pd.DataFrame(
        {
            "y_mean": y_mean.detach().cpu().tolist(),
            "y_std": y_std.detach().cpu().tolist(),
        }
    )
    print(df)
    df.to_csv(f"{args.save_path}/dm_nn_model_{args.model_name}_standardize.csv", index=False)


def save_pca(xs, val_xs, save_path):
    pca = PCA(n_components=2)

    all_xs = pca.fit_transform(np.vstack((np.array(xs), np.array(val_xs))))

    df = pd.DataFrame({"x0": all_xs[:, 0], "x1": all_xs[:, 1], "label": ["train"] * len(xs) + ["val"] * len(val_xs)})

    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x='x0', y='x1', hue='label')

    plt.title("PCA of Training and Validation Data")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    # Save the plot
    plt.savefig(f"{save_path}/pca_2d_plot.png")

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--save_path",
        default=SAVE_PATH,
        type=str,
        help="path to save to, to communicate with training_runner",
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
        "--final_model_steps",
        default=1000,
        type=int,
        help="Number of steps to train final model",
    )

    parser.add_argument(
        "--model_name",
        default="FeatureNet",
        type=str,
        help="model to use",
    )

    parser.add_argument(
        "--lr",
        default=1e-4,
        type=float,
        help="AdamW learning rate (default 1e-4, the recipe every shipped emulator used)",
    )

    parser.add_argument(
        "--lr_schedule",
        default=None,
        choices=[None, "cosine"],
        help="LR schedule (default: constant)",
    )

    parser.add_argument("--seed", default=0, type=int, help="Random seed")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)

