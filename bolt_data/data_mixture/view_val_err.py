import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich import print
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from tqdm import tqdm
import torch
import yaml

from ..common.model_config import config_from_state_dict, load_model_config
from ..optimize.neural import (
    FeatureNet, unstandardize_y
)
from .function_learner import encode_params, get_xs_ys_from_proj
from ..common.spearman_ci import spearman_ci


SAVE_PATH = "bolt_data/data_mixture/out_qwen4b"
WANDB_EVAL_PROJ = "bolt_dm_val_qwen4b_eval"

# Objective columns of a data.parquet snapshot, in model output order.
Y_COLS = [
    "eval/ifeval/accuracy/mean",
    "eval/minerva_math500/accuracy/mean",
    "eval/mbpp_plus_instruct/accuracy/mean",
]

# Slice = top 25% of the TRUE y values, the region a benchmark's usefulness lives in.
# The mask is per-output, so each objective slices a different subset, and ranks
# are recomputed within the slice.
TOP_Q = 0.75


def resolve_arch(model_path, state_dict):
    """(n_layers, hidden_dim) for a checkpoint.

    The config.json written at training time is authoritative; for checkpoints
    saved before it existed the shape is read back off the weights themselves, so
    neither a flag nor the filename is ever needed.
    """
    cfg = load_model_config(model_path) or config_from_state_dict(state_dict)
    return cfg["n_layers"], cfg["hidden_dim"]


def get_xs_ys_from_parquet(params_config, parquet_path):
    """(xs, ys) from a data.parquet snapshot (save_data_parquet.py), encoded the
    same way get_xs_ys_from_proj encodes the WandB runs — offline, and fixed to
    the rows the snapshot holds."""
    df = pd.read_parquet(parquet_path)
    param_keys = [p["name"] for p in params_config["params"]]

    xs, ys = [], []
    for _, row in df.iterrows():
        params, _, _ = encode_params({k: row[k] for k in param_keys}, params_config)
        xs.append(params)
        ys.append([float(row[c]) for c in Y_COLS])
    return xs, ys


def split_tag(split):
    """Filename tag for a split. Empty for "val" so the historical names — the ones
    already on disk and referenced elsewhere — are unchanged."""
    return "" if split == "val" else f"_{split}"


def main(args):

    # get params config
    with open("bolt_data/data_mixture/params.yaml", mode="r") as f:
        params_config = yaml.safe_load(f)

    # get val observations
    if args.data_parquet:
        xs, ys = get_xs_ys_from_parquet(params_config, args.data_parquet)
        print(f"Loaded {len(xs)} observations from {args.data_parquet}")
    else:
        xs, ys, bounds = get_xs_ys_from_proj(
            params_config, args.wandb_eval_proj
        )

    # get val predictions
    model_path = f"{args.model_path}/dm_nn_model{f'_{args.model_name}' if args.model_name != '' else ''}.pt"
    state_dict = torch.load(model_path)
    n_layers, hidden_dim = resolve_arch(model_path, state_dict)
    model = FeatureNet(
        len(params_config["params"]),
        n_output=3,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
    )
    model.load_state_dict(state_dict)
    print(f"Load model from {model_path}")

    model.to("cuda")

    model.eval()

    preds, sigma_pred = predict(model, torch.Tensor(xs))

    # y mean and std
    df = pd.read_csv(f"{args.model_path}/dm_nn_model{f'_{args.model_name}' if args.model_name != '' else ''}_standardize.csv")
    y_mean = df["y_mean"].to_numpy()
    y_std = df["y_std"].to_numpy()

    # scale
    preds = unstandardize_y(preds, y_mean[None, :], y_std[None, :])

    # get val errors
    resi = np.abs(np.array(ys) - preds)
    print(resi.shape)

    # compute the scaling factor (alpha)
    ratios = resi / sigma_pred  # Residual-to-uncertainty ratio
    alpha = np.sqrt(np.mean(ratios**2))  # Calibration factor

    # Recalibrate uncertainty
    sigma_calib = alpha * sigma_pred

    # Get r2 scores
    r2_scores = r2_score(np.array(ys), preds, multioutput="raw_values")
    print(f"r2 scores {r2_scores}")

    # Per-output RMSE, in the objective's own units
    rmse_scores = np.sqrt(np.mean((np.array(ys) - preds) ** 2, axis=0))
    print("rmse scores [" + " ".join(f"{v:.6f}" for v in rmse_scores) + "]")

    # Get spearman correlations
    ys_arr = np.array(ys)
    for i in range(preds.shape[1]):
        sp, _ = spearmanr(ys_arr[:, i], preds[:, i])
        print(f"spearman rho output {i}: {sp:.4f}")
        _ci = spearman_ci(ys_arr[:, i], preds[:, i], method="fisher")
        print(f"spearman rho output {i} 95% CI: [{_ci['ci_low']:.4f}, {_ci['ci_high']:.4f}] (n={_ci['n']})")
        print_top_q_spearman(ys_arr[:, i], preds[:, i], f"output {i}")
    sp_sum, _ = spearmanr(ys_arr.sum(axis=1), preds.sum(axis=1))
    print(f"spearman rho (sum): {sp_sum:.4f}")
    _ci_sum = spearman_ci(ys_arr.sum(axis=1), preds.sum(axis=1), method="fisher")
    print(f"spearman rho (sum) 95% CI: [{_ci_sum['ci_low']:.4f}, {_ci_sum['ci_high']:.4f}] (n={_ci_sum['n']})")
    print_top_q_spearman(ys_arr.sum(axis=1), preds.sum(axis=1), "(sum)")

    # cos 3 outputs
    resi_sum = resi.sum(axis=1)
    resi_max = resi.max(axis=1)
    sigma_pred_sum = sigma_pred.sum(axis=1)
    sigma_calib_sum = sigma_calib.sum(axis=1)

    df = pd.DataFrame(np.array(xs), columns=[f"x{i}" for i in range(np.array(xs).shape[-1])])

    df["sigma_predicted"] =  sigma_pred_sum
    df["sigma_calibrated"] = sigma_calib_sum
    df["residual"] = resi_sum
    df["residual_max"] = resi_max

    for  i in range(resi.shape[1]):
        df[f"sigma_predicted_{i}"] = sigma_pred[:, i]
        df[f"sigma_calibrated_{i}"] = sigma_calib[:, i]
        df[f"residual_{i}"] = resi[:, i]
        df[f"predicted_{i}"] = preds[:, i]
        df[f"gt_{i}"] = np.array(ys)[:, i]

    sorted_df = df.sort_values(by='residual', ascending=False)
    sorted_df.to_csv(f"{args.save_path}/{args.split}_set_residuals{f'_{args.model_name}' if args.model_name != '' else ''}.csv",  index=False)

    print(sorted_df)
    print(f"max resi {np.max(resi_sum)} at\n{xs[np.argmax(resi_sum)]}\n{df.iloc[np.argmax(resi_sum)]}\npred: {preds[np.argmax(resi_sum)]}\ngt: {ys[np.argmax(resi_sum)]}")
    print(f"max unc {np.max(sigma_pred_sum)} at\n{xs[np.argmax(sigma_pred_sum)]}\n{df.iloc[np.argmax(sigma_pred_sum)]}\npred: {preds[np.argmax(sigma_pred_sum)]}\ngt: {ys[np.argmax(sigma_pred_sum)]}")

    print("resi_sum at 99 percentile", np.percentile(resi_sum, 99))
    print("resi_sum at 98 percentile", np.percentile(resi_sum, 98))
    print("resi_sum at 97 percentile", np.percentile(resi_sum, 97))

    n_high_resi = np.sum(resi_sum > 0.05)
    print(f"percentage of points with resi_sum > 0.05: {n_high_resi/len(resi_sum)} ({n_high_resi}/{len(resi_sum)})")

    # resi max
    print("resi_max at 99 percentile", np.percentile(resi_max, 99))
    print("resi_max at 98 percentile", np.percentile(resi_max, 98))
    print("resi_max at 97 percentile", np.percentile(resi_max, 97))

    n_high_resi = np.sum(resi_max > 0.05)
    print(f"percentage of points with resi_max > 0.05: {n_high_resi/len(resi_max)} ({n_high_resi}/{len(resi_max)})")


    # resi 1 (if)
    print("resi 1 (if) at 99 percentile", np.percentile(resi[:, 0], 99))
    print("resi 1 (if) at 98 percentile", np.percentile(resi[:, 0], 98))
    print("resi 1 (if) at 97 percentile", np.percentile(resi[:, 0], 97))

    n_high_resi = np.sum(resi[:, 0] > 0.05)
    print(f"percentage of points with resi 1 (if) > 0.05: {n_high_resi/len(resi[:, 0])} ({n_high_resi}/{len(resi[:, 0])})")

    # resi 2 (math)
    print("resi 2 (math) at 99 percentile", np.percentile(resi[:, 1], 99))
    print("resi 2 (math) at 98 percentile", np.percentile(resi[:, 1], 98))
    print("resi 2 (math) at 97 percentile", np.percentile(resi[:, 1], 97))

    n_high_resi = np.sum(resi[:, 1] > 0.05)
    print(f"percentage of points with resi 2 (math) > 0.05: {n_high_resi/len(resi[:, 1])} ({n_high_resi}/{len(resi[:, 1])})")

    # resi 3 (code)
    print("resi 3 (code) at 99 percentile", np.percentile(resi[:, 2], 99))
    print("resi 3 (code) at 98 percentile", np.percentile(resi[:, 2], 98))
    print("resi 3 (code) at 97 percentile", np.percentile(resi[:, 2], 97))

    n_high_resi = np.sum(resi[:, 2] > 0.05)
    print(f"percentage of points with resi 3 (code) > 0.05: {n_high_resi/len(resi[:, 2])} ({n_high_resi}/{len(resi[:, 2])})")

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
        f"{args.save_path}/calibration_curve_256_2layer_nob32{f'_{args.model_name}' if args.model_name != '' else ''}{split_tag(args.split)}.png",
        dpi=300,
        bbox_inches="tight",
    )  # Save as PNG, adjust dpi and bbox

    # Calculate ±1.96 for calibrated uncertainty to represent 95% confidence intervals
    calib["lower_bound"] = calib["mean_calibrated_uncertainty"] - 1.96 * calib["mean_calibrated_uncertainty"]
    calib["upper_bound"] = calib["mean_calibrated_uncertainty"] + 1.96 * calib["mean_calibrated_uncertainty"]

    print(calib)
    
    # Plotting: Predicted vs Uncertainty
    plt.figure(figsize=(12, 8))

    # Plot mean residuals with uncertainty bounds
    sns.lineplot(calib, x="mean_calibrated_uncertainty", y="mean_residual", color="blue")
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
        f"{args.save_path}/calibration_curve_calib_256_2layer_nob32{f'_{args.model_name}' if args.model_name != '' else ''}{split_tag(args.split)}.png",
        dpi=300,
        bbox_inches="tight",
    )  

    # #####
    plot_uncertainty_vs_residuals(df, "residual", args.model_name, args.save_path, split=args.split)
    plot_uncertainty_vs_residuals(df, "residual_0", args.model_name, args.save_path, postfix="_resi_0_if", split=args.split)
    plot_uncertainty_vs_residuals(df, "residual_1", args.model_name, args.save_path, postfix="_resi_1_math", split=args.split)
    plot_uncertainty_vs_residuals(df, "residual_2", args.model_name, args.save_path, postfix="_resi_2_code", split=args.split)


def plot_uncertainty_vs_residuals(df, residual_name, model_name, save_path, postfix: str = "", split: str = "val"):
    # # Plot 1: Predicted Uncertainty vs Residuals
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=df,
        x="sigma_predicted",
        y=residual_name,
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
        f"{save_path}/calibration_curve_scatter_256_2layer_nob32{f'_{model_name}' if model_name != '' else ''}{postfix}{split_tag(split)}.png",
        dpi=300,
        bbox_inches="tight",
    )  

    # plt.show()


def print_top_q_spearman(y_true, y_pred, label):
    """Spearman restricted to the top quartile of the TRUE objective.

    Range restriction attenuates rho, so this is only comparable down a column
    (across models on the same val set), never against the global rho.
    """
    mask = y_true >= np.quantile(y_true, TOP_Q)
    sp, _ = spearmanr(y_true[mask], y_pred[mask])
    print(f"spearman rho top25 {label}: {sp:.4f} (n={int(mask.sum())})")
    ci = spearman_ci(y_true[mask], y_pred[mask], method="fisher")
    print(f"spearman rho top25 {label} 95% CI: [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}] (n={ci['n']})")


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

    mean = np.vstack(means)
    std = np.vstack(stds)

    return mean, std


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
        "--data_parquet",
        default=None,
        type=str,
        help="score this data.parquet snapshot instead of pulling --wandb_eval_proj "
        "from WandB (offline, and pinned to the snapshot's rows)",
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
        "--model_path",
        default="",
        type=str,
        help="model path",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.model_path == "":
        args.model_path = args.save_path

    main(args)
