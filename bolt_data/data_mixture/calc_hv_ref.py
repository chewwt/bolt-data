"""Compute the hypervolume reference point for the multi-objective data mixture problem.

Takes the dense grid predictions from the released emulator, sets the reference point one
SLACK-fraction below the per-objective minimum, and reports the resulting max hypervolume
and Pareto front.

The output is the source of `_ref_point` in `bolt`'s `DMCurriculumMO` problem, for
objectives `(if, math, code)`.

The dense grid CSV this reads is written by `save_dense_preds`, which runs as step 4
of `scripts/run_dm_eval.py` -- so fit the emulator first, then run this.

Results accumulate: each run upserts its model's rows into the shared
pareto_front.csv and its row in hv_ref_summary.csv, so fronts from several
emulators sit side by side under a `model` column.

Run from repo root:
    python -m bolt_data.data_mixture.calc_hv_ref --model_name FeatureNet_L3_H512_run5931
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated

SAVE_PATH = "bolt_data/data_mixture/out_qwen4b"
GRID_PREFIX = "grid_points_dense_pred_only"
SLACK = 0.1


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--save_path", default=SAVE_PATH, type=str,
        help="dir holding the dense grid predictions (also where the output csvs are written)",
    )
    parser.add_argument(
        "--model_name", default="FeatureNet_L3_H512_run5931", type=str,
        help="model name suffix used by save_dense_preds, e.g. FeatureNet_L3_H512_run5931. "
             "Also the label under the `model` column of the output csvs",
    )
    parser.add_argument(
        "--csv_path", default=None, type=str,
        help="explicit path to grid_points_dense_pred_only*.csv (overrides --save_path/--model_name "
             "for locating the grid; the label is then inferred from the filename)",
    )
    parser.add_argument(
        "--slack", default=SLACK, type=float,
        help="fraction of each objective's range to drop below its minimum",
    )
    parser.add_argument(
        "--out", default=None, type=str,
        help="where to write the Pareto front csv (default: <grid dir>/pareto_front.csv)",
    )
    parser.add_argument(
        "--summary", default=None, type=str,
        help="where to write the hv summary csv (default: <grid dir>/hv_ref_summary.csv)",
    )
    return parser.parse_args()


def infer_model_name(csv_path):
    stem = Path(csv_path).stem
    return stem[len(GRID_PREFIX):].lstrip("_") if stem.startswith(GRID_PREFIX) else stem


def upsert(path, rows, model_name):
    """Replace this model's rows in `path`, keeping every other model's."""
    if Path(path).exists():
        prev = pd.read_csv(path)
        if "model" in prev.columns:
            prev = prev[prev["model"] != model_name]
            rows = pd.concat([prev, rows], ignore_index=True)
        else:
            print(f"  {path} has no `model` column; overwriting it")
    rows.to_csv(path, index=False)


def main(args):
    if args.csv_path is not None:
        csv_path = Path(args.csv_path)
        model_name = infer_model_name(csv_path)
    else:
        suffix = f"_{args.model_name}" if args.model_name != "" else ""
        csv_path = Path(args.save_path) / f"{GRID_PREFIX}{suffix}.csv"
        model_name = args.model_name

    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Dense grid predictions are written by "
            f"`python -m bolt_data.data_mixture.save_dense_preds --save_path {args.save_path} "
            f"--model_name {args.model_name}` (step 4 of scripts/run_dm_eval.py)."
        )

    out_dir = csv_path.parent
    df = pd.read_csv(csv_path)
    Y = torch.tensor(df[["score_if", "score_math", "score_code"]].values)

    mins = Y.min(dim=0).values
    maxs = Y.max(dim=0).values
    ref_point = (mins - args.slack * (maxs - mins)).tolist()

    pareto_mask = is_non_dominated(Y)
    hv = Hypervolume(torch.tensor(ref_point))
    max_hv = hv.compute(Y[pareto_mask])

    print("model:", model_name)
    print("ref_point:", ref_point)
    print("max_hv:", max_hv)
    print(f"Pareto front size: {pareto_mask.sum().item()} / {len(Y)}")

    pareto_df = df[pareto_mask.numpy()].reset_index(drop=True)
    pareto_df.insert(0, "model", model_name)
    out_path = args.out or str(out_dir / "pareto_front.csv")
    upsert(out_path, pareto_df, model_name)
    print(f"Saved Pareto front to {out_path}")

    summary_row = pd.DataFrame(
        [
            {
                "model": model_name,
                "grid_csv": str(csv_path),
                "slack": args.slack,
                "ref_if": ref_point[0],
                "ref_math": ref_point[1],
                "ref_code": ref_point[2],
                "max_hv": max_hv,
                "pareto_size": int(pareto_mask.sum().item()),
                "n_grid": len(Y),
            }
        ]
    )
    summary_path = args.summary or str(out_dir / "hv_ref_summary.csv")
    upsert(summary_path, summary_row, model_name)
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main(parse_args())
