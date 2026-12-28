import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from rich import print
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
import torch
import yaml

from .function_learner import get_xs_ys_from_proj
from ..optimize.neural import unstandardize_y, train_model, remove_dropout


SAVE_PATH = "bolt_data/hyperparam_opt/out"
WANDB_EVAL_PROJ = "bolt_hpo_eval"


def main(args):
    """
    Run k-fold CV with a torch MLP.
    Save fold scores.
    Returns (mean_r2, std_r2).
    """
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    with open("bolt_data/hyperparam_opt/params.yaml", mode="r") as f:
        params_config = yaml.safe_load(f)

    cat_indices = []
    cat_nums = []
    for i, p in enumerate(params_config["params"]):
        if p["type"] == "choice" and p["name"] != "lora_layers":
            cat_indices.append(i)
            cat_nums.append(len(p["options"]))

    xs, ys, bounds, fixed_features = get_xs_ys_from_proj(
        params_config,
        args.wandb_eval_proj,
        cache_path=args.cache_path,
        force_cache=args.force_cache,
    )

    X = torch.Tensor(xs)
    y = torch.Tensor(ys).reshape(-1, 1)

    print(f"Loaded {len(xs)} observations, {X.shape[1]} features — running {args.n_splits}-fold CV")

    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=0)
    fold_scores = []
    fold_spearmans = []
    n_trains = []
    n_vals = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(xs)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        print(f"[bold]Fold {fold+1}/{args.n_splits}[/]  n_train={len(train_idx)}  n_val={len(val_idx)}  training for {args.final_model_steps} steps ...")

        model, score, spearman = train_eval_one_fold(
            X_train,
            y_train,
            X_val,
            y_val,
            cat_indices=cat_indices,
            cat_nums=cat_nums,
            final_model_steps=args.final_model_steps,
            model_name=args.model_name,
            batch_size=args.batch_size,
            lr_schedule=args.lr_schedule,
        )

        n_trains.append(len(X_train))
        n_vals.append(len(X_val))
        fold_scores.append(score)
        fold_spearmans.append(spearman)

        print(f"Fold {fold+1}/{args.n_splits}  R²={score:.3f}  Spearman={spearman:.3f}")

    mean_r2 = np.mean(fold_scores)
    std_r2 = np.std(fold_scores)
    mean_spearman = np.mean(fold_spearmans)
    std_spearman = np.std(fold_spearmans)
    print(f"CV R² = {mean_r2:.3f} ± {std_r2:.3f}")
    print(f"CV Spearman = {mean_spearman:.3f} ± {std_spearman:.3f}")

    df = pd.DataFrame(
        {
            "fold": np.arange(1, args.n_splits + 1),
            "n_train": n_trains,
            "n_val": n_vals,
            "r2_score": fold_scores,
            "spearman": fold_spearmans,
        }
    )
    Path(args.save_path).mkdir(parents=True, exist_ok=True)
    df.to_csv(
        f"{args.save_path}/hpo_kfold_{args.n_splits}_scores.csv",
        index=False,
    )

    return mean_r2, std_r2


def train_eval_one_fold(
    X_train,
    y_train,
    X_val,
    y_val,
    cat_indices: list = list(),
    cat_nums: list = list(),
    final_model_steps: int = 1000,
    model_name: str = "FeatureNet",
    batch_size: int = 16,
    lr_schedule: str = None,
):
    model = train_model(
        X_train,
        y_train,
        cat_indices=cat_indices,
        cat_nums=cat_nums,
        steps=final_model_steps,
        model_name=model_name,
        n_output=1,
        add_dropout=True,
        es_patience=100,
        es_min_delta=0.0003,
        batch_size=batch_size,
        lr_schedule=lr_schedule,
    )

    model = remove_dropout(model)
    model.eval()

    with torch.no_grad():
        X_val_t = torch.tensor(X_val, dtype=torch.float32)

        if torch.cuda.is_available():
            X_val_t = X_val_t.to("cuda")
        else:
            X_val_t = X_val_t.to("mps")

        preds = model.mlp(model.proc_X_to_feat_X(X_val_t)).detach().cpu()

    y_mean = y_train.mean(dim=0)
    y_std = y_train.std(dim=0)
    preds_unst = unstandardize_y(preds, y_mean, y_std).flatten()

    y_val_np = y_val.flatten().numpy()
    preds_np = preds_unst.numpy()
    r2 = r2_score(y_val_np, preds_np)
    spearman = spearmanr(y_val_np, preds_np).statistic

    return model, r2, spearman


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--save_path",
        default=SAVE_PATH,
        type=str,
        help="path to save fold scores csv",
    )
    parser.add_argument(
        "--wandb_eval_proj",
        default=WANDB_EVAL_PROJ,
        type=str,
        help="WandB eval project name",
    )
    parser.add_argument(
        "--final_model_steps",
        default=1000,
        type=int,
        help="Number of steps to train each fold model",
    )
    parser.add_argument(
        "--model_name",
        default="FeatureNet",
        type=str,
        help="Model architecture to use",
    )
    parser.add_argument(
        "--n_splits",
        type=int,
        default=10,
        help="Number of CV folds",
    )

    parser.add_argument("--batch_size", default=16, type=int, help="Batch size for train_model")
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
