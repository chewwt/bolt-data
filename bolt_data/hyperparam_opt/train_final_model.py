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
    train_model,
    remove_dropout,
)
from .function_learner import (
    get_xs_ys_from_proj,
    get_runs,
)


SAVE_PATH = "bolt_data/hyperparam_opt/out"
WANDB_EVAL_PROJ = "bolt_hpo_eval"
WANDB_VAL_EVAL_PROJ = None


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # get params config
    with open("bolt_data/hyperparam_opt/params.yaml", mode="r") as f:
        params_config = yaml.safe_load(f)

    # get observations
    xs, ys, bounds, fixed_features = get_xs_ys_from_proj(
        params_config,
        args.wandb_eval_proj,
        cache_path=args.cache_path,
        force_cache=args.force_cache,
    )
    n_runs = len(list(get_runs(args.wandb_eval_proj)))

    if args.wandb_val_eval_proj is not None:
        val_xs, val_ys, _, _ = get_xs_ys_from_proj(
            params_config,
            args.wandb_val_eval_proj,
            cache_path=args.cache_path,
            force_cache=args.force_cache,
        )

        # view pca of xs and val_xs
        save_pca(xs, val_xs, args.save_path)
        print(f"n_runs: {n_runs}, n_obs: {len(xs)}, n_val_obs: {len(val_xs)}")
    else:
        print(f"n_runs: {n_runs}, n_obs: {len(xs)}")

    # train model without optim
    x = torch.Tensor(xs)
    y = torch.Tensor(ys)[:, None]

    if args.wandb_val_eval_proj is not None:
        val_x = torch.Tensor(val_xs)
        val_y = torch.Tensor(val_ys)[:, None]
    else:
        val_x = None
        val_y = None

    # scale/standardize y
    y_mean = y.flatten().mean()
    y_std = y.flatten().std()

    # print("bef", self.y, self.y.flatten().mean(), self.y.flatten().std())
    # print("aft", y_scaled, y_scaled.flatten().mean(), y_scaled.flatten().std())

    # print(self.x.shape, self.x.shape[-1])
    model = train_model(
        x,
        y,
        cat_indices=[k for k in fixed_features[0].keys()],
        cat_nums=[
            len(params_config["params"][k]["options"]) for k in fixed_features[0].keys()
        ],
        val_x=val_x,
        val_y=val_y,
        steps=args.final_model_steps,
        model_name=args.model_name,
        add_dropout=True,
        lr_schedule=args.lr_schedule,
    )

    # remove dropout
    model = remove_dropout(model)

    # save_model_and_stats
    model.cpu()

    Path(args.save_path).mkdir(parents=True, exist_ok=True)
    model_path = f"{args.save_path}/hpo_nn_model_{args.model_name}.pt"
    torch.save(model.state_dict(), model_path)
    print("saved to", model_path)

    # config.json so the checkpoint states its own architecture rather than relying
    # on the filename; same schema push_to_hf_hub.py publishes as config.json.
    cfg_path = save_model_config(model_path, model.state_dict())
    print("saved config to", cfg_path)

    df = pd.DataFrame(
        {
            "y_mean": [y_mean.detach().cpu().item()],
            "y_std": [y_std.detach().cpu().item()],
        }
    )
    df.to_csv(
        f"{args.save_path}/hpo_nn_model_{args.model_name}_standardize.csv",
        index=False,
    )


def save_pca(xs, val_xs, save_path):
    pca = PCA(n_components=2)

    all_xs = pca.fit_transform(np.vstack((np.array(xs), np.array(val_xs))))

    df = pd.DataFrame(
        {
            "x0": all_xs[:, 0],
            "x1": all_xs[:, 1],
            "label": ["train"] * len(xs) + ["val"] * len(val_xs),
        }
    )

    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x="x0", y="x1", hue="label")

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
        "--lr_schedule",
        default=None,
        choices=[None, "cosine"],
        help="LR schedule for the MLP fit (default: constant, the production recipe)",
    )

    parser.add_argument("--seed", default=0, type=int, help="Random seed")
    parser.add_argument(
        "--cache_path",
        default=None,
        type=str,
        help="Directory for WandB data cache (defaults to no caching)",
    )
    parser.add_argument(
        "--force_cache",
        action="store_true",
        help="Use cache if it exists without checking whether it is up-to-date",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
