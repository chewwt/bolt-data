import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich import print
from scipy.stats import percentileofscore, spearmanr
from sklearn.metrics import r2_score
import seaborn as sns
from tqdm import tqdm
import torch
import yaml

from ..common.model_config import resolve_arch
from ..optimize.neural import (
    FeatureNet,
    FeatureNetWEmbeds,
    unstandardize_y,
)
from .function_learner import get_xs_ys_from_proj
from ..common.spearman_ci import spearman_ci


SAVE_PATH = "bolt_data/hyperparam_opt/out"
WANDB_EVAL_PROJ = "bolt_hpo_val2_eval"
# WANDB_TRAIN_PROJ = "bolt_hpo_val2"


def split_tag(split):
    """Filename tag for a split. Empty for "val" so the historical names are unchanged."""
    return "" if split == "val" else f"_{split}"


def main(args):

    # get params config
    with open("bolt_data/hyperparam_opt/params.yaml", mode="r") as f:
        params_config = yaml.safe_load(f)

    # get val observations
    xs, ys, bounds, fixed_features = get_xs_ys_from_proj(
        params_config,
        args.wandb_eval_proj,
        cache_path=args.cache_path,
        force_cache=args.force_cache,
    )

    # get val predictions
    cat_indices = []
    cat_nums = []

    for i, p in enumerate(params_config["params"]):
        if p["type"] == "choice" and p["name"] != "lora_layers":
            cat_indices.append(i)
            cat_nums.append(len(p["options"]))

    model_cls = (
        FeatureNetWEmbeds if args.model_name == "FeatureNetWEmbeds" else FeatureNet
    )

    model_stem = f"hpo_nn_model_{args.model_name}".rstrip("_")
    model_path = f"{args.save_path}/{model_stem}.pt"

    # Depth and width come from the checkpoint itself — the config.json written
    # at training time, or the weights for anything saved before that existed —
    # so the filename never has to encode the architecture.
    state_dict = torch.load(model_path)
    n_layers, hidden_dim = resolve_arch(model_path, state_dict)

    # load model
    try:
        model = model_cls(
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
        model = model_cls(
            len(params_config["params"]) + len(params_config["out_params"]),
            cat_indices=cat_indices,
            cat_nums=cat_nums,
            n_layers=n_layers,
            hidden_dim=hidden_dim,
            add_dropout=True,
        )
        model.load_state_dict(state_dict)

    # # temp
    # model.to("mps")
    model.to("cuda")

    model.eval()

    preds, sigma_pred = predict(model, torch.Tensor(xs))

    # y mean and std
    df = pd.read_csv(f"{args.save_path}/{model_stem}_standardize.csv")
    y_mean = df.iloc[0]["y_mean"]
    y_std = df.iloc[0]["y_std"]

    # scale
    print(preds.max(), y_mean, y_std)
    preds = unstandardize_y(preds, y_mean, y_std)
    print(preds.max())

    # get val errors
    resi = np.abs(np.array(ys) - preds)

    # compute the scaling factor (alpha)
    # called sigma scaling? TODO check
    ratios = resi / sigma_pred  # Residual-to-uncertainty ratio
    alpha = np.sqrt(np.mean(ratios**2))  # Calibration factor

    # Recalibrate uncertainty
    sigma_calib = alpha * sigma_pred

    # Get r2 scores
    r2_scores = r2_score(np.array(ys), preds)
    print(f"r2 scores {r2_scores}")

    rmse = np.sqrt(np.mean((np.array(ys) - preds) ** 2))
    print(f"rmse: {rmse:.6f}")

    # Get spearman correlation
    sp, _ = spearmanr(np.array(ys), preds)
    print(f"spearman rho: {sp:.4f}")
    _ci = spearman_ci(np.array(ys), preds, method="fisher")
    print(f"spearman rho 95% CI: [{_ci['ci_low']:.4f}, {_ci['ci_high']:.4f}] (n={_ci['n']})")

    df = pd.DataFrame(
        np.array(xs), columns=[f"x{i}" for i in range(np.array(xs).shape[-1])]
    )

    df["sigma_predicted"] = sigma_pred
    df["sigma_calibrated"] = sigma_calib
    df["residual"] = resi
    df["predicted"] = preds
    df["gt"] = ys

    sorted_df = df.sort_values(by="residual", ascending=False)
    sorted_df.to_csv(
        f"{args.save_path}/{args.split}_set_residuals_{args.model_name}".rstrip("_")
        + ".csv",
        index=False,
    )

    print(sorted_df)
    print(
        f"max resi {np.max(resi)} at\n{xs[np.argmax(resi)]}\n{df.iloc[np.argmax(resi)]}\npred: {preds[np.argmax(resi)]}\ngt: {ys[np.argmax(resi)]}"
    )
    print(
        f"max unc {np.max(sigma_pred)} at\n{xs[np.argmax(sigma_pred)]}\n{df.iloc[np.argmax(sigma_pred)]}\npred: {preds[np.argmax(sigma_pred)]}\ngt: {ys[np.argmax(sigma_pred)]}"
    )

    print("resi at 99 percentile", np.percentile(resi, 99))
    print("resi at 98 percentile", np.percentile(resi, 98))
    print("resi at 97 percentile", np.percentile(resi, 97))
    print("percentile of error 0.05", percentileofscore(resi, 0.05) / 100)

    n_high_resi = np.sum(resi > 0.05)
    print(
        f"percentage of points with resi > 0.05: {n_high_resi/len(resi)} ({n_high_resi}/{len(resi)})"
    )

    # plot binned sigmas
    n_bins = 20

    df["bin"] = pd.qcut(df["sigma_predicted"], q=n_bins, duplicates="drop")

    calib = (
        df.groupby("bin")
        .agg(
            mean_uncertainty=("sigma_predicted", "mean"),
            mean_calibrated_uncertainty=("sigma_calibrated", "mean"),
            mean_residual=("residual", "mean"),
            count=("residual", "size"),
        )
        .reset_index()
    )

    plt.figure(figsize=(6, 6))

    sns.lineplot(
        data=calib,
        x="mean_uncertainty",
        y="mean_residual",
        label="Predicted Uncertainty",
        color="blue",
        marker="o",
    )

    # Ideal line (perfect calibration)
    max_val = max(calib["mean_uncertainty"].max(), calib["mean_residual"].max())


    plt.plot([0, max_val], [0, max_val], linestyle="--", color="gray")

    plt.xlabel("Uncertainty")
    plt.ylabel("Absolute Residual")
    plt.title("Uncertainty Calibration Curve")
    plt.grid(True)

    plt.savefig(
        f"{args.save_path}/calibration_curve_256_2layer_nob32_{args.model_name}".rstrip(
            "_"
        )
        + split_tag(args.split)
        + ".png",
        dpi=300,
        bbox_inches="tight",
    )  # Save as PNG, adjust dpi and bbox

    # Calculate ±1.96 for calibrated uncertainty to represent 95% confidence intervals
    calib["lower_bound"] = (
        calib["mean_calibrated_uncertainty"]
        - 1.96 * calib["mean_calibrated_uncertainty"]
    )
    calib["upper_bound"] = (
        calib["mean_calibrated_uncertainty"]
        + 1.96 * calib["mean_calibrated_uncertainty"]
    )

    print(calib)

    # Plotting: Predicted vs Uncertainty
    plt.figure(figsize=(12, 8))

    # Plot mean residuals with uncertainty bounds
    sns.lineplot(
        calib, x="mean_calibrated_uncertainty", y="mean_residual", color="blue"
    )
    plt.fill_between(
        calib["mean_calibrated_uncertainty"],
        calib["lower_bound"],
        calib["upper_bound"],
        color="red",
        alpha=0.2,
        label="95% Confidence Interval (±1.96)",
    )

    # Adding labels and title
    plt.xlabel("Calibrated Uncertainty")
    plt.ylabel("Residuals")
    plt.title("Residuals with 95% Confidence Interval (±1.96)")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        f"{args.save_path}/calibration_curve_calib_256_2layer_nob32_{args.model_name}".rstrip(
            "_"
        )
        + split_tag(args.split)
        + ".png",
        dpi=300,
        bbox_inches="tight",
    )

    # #####
    # # Plot 1: Predicted Uncertainty vs Residuals
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=df,
        x="sigma_predicted",
        y="residual",
        alpha=0.7,
        label="Predicted Uncertainty vs Residuals",
        ax=ax,
    )


    ax.set_xlabel("Predicted Uncertainty (sigma_predicted)")
    ax.set_ylabel("Residuals (|y_true - y_pred|)")
    ax.set_title("Predicted Uncertainty vs Residuals")
    plt.legend()
    plt.grid(True)


    plt.savefig(
        f"{args.save_path}/calibration_curve_scatter_256_2layer_nob32_{args.model_name}".rstrip(
            "_"
        )
        + split_tag(args.split)
        + ".png",
        dpi=300,
        bbox_inches="tight",
    )

    # plt.show()


def predict(model, X):
    means = []
    stds = []

    bs = 1
    for b in tqdm(range((X.shape[0] // bs) + 1)):
        X_pts = X[b * bs : min((b + 1) * bs, X.shape[0]), :]

        if len(X_pts) == 0:
            break

        if torch.cuda.is_available():
            X_pts = X_pts.to("cuda")
        else:
            X_pts = X_pts.to("mps")

        m, s = model.get_pred_and_uncertainty(X_pts)

        means.append(m.cpu().numpy())
        stds.append(s.cpu().numpy())

    mean = np.vstack(means).flatten()
    std = np.vstack(stds).flatten()

    return mean, std


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--save_path",
        default=SAVE_PATH,
        type=str,
        help="folder to save plots and csv to",
    )

    parser.add_argument(
        "--wandb_eval_proj",
        default=WANDB_EVAL_PROJ,
        type=str,
        help="Wandb eval project name",
    )

    parser.add_argument(
        "--split",
        default="val",
        type=str,
        help="name of the split being scored; used in output filenames so a second "
        "invocation (e.g. on train) cannot overwrite the first one's residuals",
    )
    parser.add_argument(
        "--model_name",
        default="",
        type=str,
        help="model name",
    )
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
