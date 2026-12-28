import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from rich import print
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
import torch
import yaml

from .function_learner import get_xs_ys_from_proj
from ..optimize.neural import unstandardize_y, train_model, remove_dropout


SAVE_PATH = "bolt_data/data_mixture/out_qwen4b"
WANDB_EVAL_PROJ = "bolt_dm_qwen4b_eval" 


def main(args):
    """
    Run k-fold CV with a torch MLP.
    Save fold scores and the final model refitted on all data.
    """
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # get params config
    with open("bolt_data/data_mixture/params.yaml", mode="r") as f:
        params_config = yaml.safe_load(f)

    # get observations
    xs, ys, bounds = get_xs_ys_from_proj(params_config, args.wandb_eval_proj)
    X = torch.Tensor(xs)
    y = torch.Tensor(ys)

    print(f"Loaded {len(xs)} observations, {X.shape[1]} features — running {args.n_splits}-fold CV")

    # train and eval on each fold
    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=0)
    fold_scores = {i: [] for i in range(y.shape[-1])}
    n_trains = []
    n_vals = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(xs)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        print(f"[bold]Fold {fold+1}/{args.n_splits}[/]  n_train={len(train_idx)}  n_val={len(val_idx)}  training for {args.final_model_steps} steps ...")

        model, scores = train_eval_one_fold(
            X_train,
            y_train,
            X_val,
            y_val,
            final_model_steps=args.final_model_steps,
            # --model_name was previously accepted but never forwarded, so every
            # fold trained the default 2x256 regardless of what was asked for.
            model_name=args.model_name,
            lr=args.lr,
            lr_schedule=args.lr_schedule,
        )

        n_trains.append(len(X_train))
        n_vals.append(len(X_val))

        for i, score in enumerate(scores):
            fold_scores[i].append(score)

        print(f"Fold {fold+1}/{args.n_splits}  R²={' '.join(f'{score:.3f}' for score in scores)}")


    for i, scores in fold_scores.items():
        print(f"{i} CV R² = {np.mean(scores):.3f} ± {np.std(scores):.3f}")
    
    data_dict = {
        "fold": np.arange(1, args.n_splits+1), 
        "n_train": n_trains,
        "n_val": n_vals,
    }
    data_dict.update({f"r2_score_{i}": fold_scores[i] for i in fold_scores.keys()})
    df = pd.DataFrame(data_dict)
    Path(args.save_path).mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{args.save_path}/dm_kfold_{args.n_splits}_scores.csv", index=False)


def train_eval_one_fold(
    X_train,
    y_train,
    X_val,
    y_val,
    final_model_steps: int = 1000,
    model_name: str = "FeatureNet",
    lr: float = 1e-4,
    lr_schedule: str = None,
):
    # train
    model = train_model(
        X_train,
        y_train,
        steps=final_model_steps,
        model_name=model_name,
        n_output=3,
        add_dropout=True,
        es_patience=100,
        es_min_delta=0.0003,
        lr=lr,
        lr_schedule=lr_schedule,
    )

    model = remove_dropout(model)
    model.eval()

    # eval
    with torch.no_grad():
        X_val_t = torch.tensor(X_val, dtype=torch.float32)

        if torch.cuda.is_available():
            X_val_t = X_val_t.to("cuda")
        else:
            X_val_t = X_val_t.to("mps")

        preds = model.mlp(X_val_t).detach().cpu()

    y_mean = y_train.mean(dim=0)
    y_std = y_train.std(dim=0)
    preds_unst = unstandardize_y(preds, y_mean, y_std)

    r2s = r2_score(y_val, preds_unst, multioutput="raw_values")

    return model, r2s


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

    parser.add_argument(
        "--n_splits",
        type=int,
        default=10,
        help="Number of splits for cross validation"
    )

    parser.add_argument("--seed", default=0, type=int, help="Random seed")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
