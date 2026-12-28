"""Offline task loading for the emulator ablations.

Reads the local ``data.parquet`` snapshots (see the README for where to get
them) and encodes them the way ``function_learner.get_xs_ys_from_proj`` does.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..data_mixture.function_learner import encode_params as dm_encode_params
from ..hyperparam_opt.function_learner import encode_params as hpo_encode_params

# "Full token budget" = 9.1M tokens, the top of the HPO token range in
# params.yaml (emulator fidelity 1.0). Rows within MAXTOK_FRAC of it count as
# full-budget rows, on both the training and the held-out split.
FULL_BUDGET_TOKENS = 9.1e6
MAXTOK_FRAC = 0.95
TOKEN_COL = "train/num_input_tokens_seen"
# The token out_param is the LAST encoded column (encode_params appends
# out_params after params); ``full_tokens_only`` drops it by position.
TOKEN_PARAM = "num_input_tokens_seen"


def full_token_mask(df: pd.DataFrame, frac: float = MAXTOK_FRAC) -> np.ndarray:
    """Boolean mask of parquet rows at (near) the full training-token budget."""
    return df[TOKEN_COL].to_numpy() >= frac * FULL_BUDGET_TOKENS


@dataclass
class Task:
    key: str
    kind: str  # "hpo" | "dm"
    params_yaml: str
    train_parquet: str
    val_parquet: str
    y_cols: list  # parquet column(s) holding the objective
    y_names: list  # short label per output
    expected_train_rows: int
    expected_val_rows: int


TASKS = {
    "hpo_qwen4b": Task(
        key="hpo_qwen4b",
        kind="hpo",
        params_yaml="bolt_data/hyperparam_opt/params.yaml",
        train_parquet="bolt_data/hyperparam_opt/out_qwen4b/data.parquet",
        val_parquet="bolt_data/hyperparam_opt/out_val_lhc_qwen4b/data.parquet",
        y_cols=["eval/math500/accuracy/mean"],
        y_names=["math500"],
        expected_train_rows=7970,
        expected_val_rows=819,
    ),
    "hpo_qwen8b": Task(
        key="hpo_qwen8b",
        kind="hpo",
        params_yaml="bolt_data/hyperparam_opt/params.yaml",
        train_parquet="bolt_data/hyperparam_opt/out_qwen8b/data.parquet",
        val_parquet="bolt_data/hyperparam_opt/out_val_lhc_qwen8b/data.parquet",
        y_cols=["eval/math500/accuracy/mean"],
        y_names=["math500"],
        expected_train_rows=8513,
        expected_val_rows=785,
    ),
    "dm_qwen4b": Task(
        key="dm_qwen4b",
        kind="dm",
        params_yaml="bolt_data/data_mixture/params.yaml",
        train_parquet="bolt_data/data_mixture/out_qwen4b/data.parquet",
        val_parquet="bolt_data/data_mixture/out_val_sobol_qwen4b/data.parquet",
        y_cols=[
            "eval/ifeval/accuracy/mean",
            "eval/minerva_math500/accuracy/mean",
            "eval/mbpp_plus_instruct/accuracy/mean",
        ],
        y_names=["ifeval", "math", "code"],
        expected_train_rows=5931,
        expected_val_rows=788,
    ),
}


# Shared HPO emulator: one model fit on the pooled training rows of both model
# sizes, with a model-size indicator as an extra input. Not in TASKS, so it is
# reachable only by naming it in ``--tasks``. Rows are concatenated in
# ``POOLED_COMPONENTS`` order on both splits, so the pooled preds for component
# k are that component's val parquet rows, in order, offset by the earlier
# components' row counts.
POOLED_TASK = "hpo_shared"
POOLED_COMPONENTS = ("hpo_qwen4b", "hpo_qwen8b")
MODEL_SIZE_VALUE = {"hpo_qwen4b": 0.0, "hpo_qwen8b": 1.0}


@dataclass
class TaskData:
    task: Task
    X_train: np.ndarray
    y_train: np.ndarray  # (n, n_output)
    X_val: np.ndarray
    y_val: np.ndarray
    cat_indices: list = field(default_factory=list)
    cat_nums: list = field(default_factory=list)


def _load_params_config(task: Task):
    with open(task.params_yaml, mode="r") as f:
        return yaml.safe_load(f)


def _cat_spec(task: Task, params_config: dict):
    """Categorical dims, matching how k_fold_val.py builds them.

    lora_layers is deliberately excluded: it is a "choice" in params.yaml but
    is encoded ordinally by encode_params, so the surrogate treats it as
    continuous.
    """
    if task.kind != "hpo":
        return [], []

    cat_indices, cat_nums = [], []
    for i, p in enumerate(params_config["params"]):
        if p["type"] == "choice" and p["name"] != "lora_layers":
            cat_indices.append(i)
            cat_nums.append(len(p["options"]))
    return cat_indices, cat_nums


def _encode_frame(task: Task, params_config: dict, df: pd.DataFrame):
    """Encode a parquet frame into (xs, ys), mirroring get_xs_ys_from_proj."""
    param_keys = [p["name"] for p in params_config["params"]]
    out_keys = [p["name"] for p in params_config.get("out_params", [])]

    encode = hpo_encode_params if task.kind == "hpo" else dm_encode_params

    xs, ys = [], []
    for _, row in df.iterrows():
        row_param_dict = {k: row[k] for k in param_keys}
        # out_params live under a train/ prefix in the parquet, as they do in
        # the wandb run history
        row_param_dict.update({k: row[f"train/{k}"] for k in out_keys})

        params, _, _ = encode(row_param_dict, params_config)
        xs.append(params)
        ys.append([float(row[c]) for c in task.y_cols])

    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def load_task(task_key: str, strict_rows: bool = True, full_tokens_only: bool = False) -> TaskData:
    """Load train/val arrays for one task from local parquet.

    ``full_tokens_only`` (HPO only) is the "no fidelity input" arm of the
    fidelity ablation: the training set is restricted to full-budget rows
    (``full_token_mask``) and the token column is dropped from the inputs on
    both splits. The val set keeps every row, so saved preds stay row-aligned
    with the val parquet.
    """
    if task_key == POOLED_TASK:
        if full_tokens_only:
            raise ValueError(f"{task_key}: full_tokens_only is not defined for the pooled task")
        return load_pooled_hpo(strict_rows=strict_rows)

    task = TASKS[task_key]
    params_config = _load_params_config(task)

    for split_name, parquet_path in [("train", task.train_parquet), ("val", task.val_parquet)]:
        if not Path(parquet_path).exists():
            raise FileNotFoundError(
                f"{task_key} {split_name} parquet not found at {parquet_path}. "
                f"See bolt_data/ablation/README.md for where to get it."
            )
    train_df = pd.read_parquet(task.train_parquet)
    val_df = pd.read_parquet(task.val_parquet)

    if strict_rows:
        for name, df, expected in [
            ("train", train_df, task.expected_train_rows),
            ("val", val_df, task.expected_val_rows),
        ]:
            if len(df) != expected:
                raise ValueError(
                    f"{task_key} {name} parquet has {len(df)} rows, expected {expected}. "
                    f"Update TASKS.expected_*_rows, or pass --allow_row_drift."
                )

    if full_tokens_only:
        if task.kind != "hpo":
            raise ValueError(f"{task_key}: full_tokens_only applies to HPO tasks only (no token axis)")
        out_names = [p["name"] for p in params_config.get("out_params", [])]
        if out_names != [TOKEN_PARAM]:
            raise ValueError(
                f"{task_key}: expected the single out_param {TOKEN_PARAM!r} as the last "
                f"encoded column, found {out_names}; refusing to drop a column by position."
            )
        train_df = train_df[full_token_mask(train_df)].reset_index(drop=True)
        if train_df.empty:
            raise ValueError(f"{task_key}: no training rows at the full token budget")

    X_train, y_train = _encode_frame(task, params_config, train_df)
    X_val, y_val = _encode_frame(task, params_config, val_df)
    cat_indices, cat_nums = _cat_spec(task, params_config)

    if full_tokens_only:
        # token column is last; the categorical indices (all within params) are unaffected
        assert max(cat_indices, default=-1) < X_train.shape[1] - 1
        X_train, X_val = X_train[:, :-1], X_val[:, :-1]

    return TaskData(
        task=task,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        cat_indices=cat_indices,
        cat_nums=cat_nums,
    )


def load_pooled_hpo(strict_rows: bool = True) -> TaskData:
    """Pool the HPO tasks of both model sizes into one train/val set.

    Each component is loaded through ``load_task`` and the blocks are stacked in
    ``POOLED_COMPONENTS`` order. A constant column per component
    (``MODEL_SIZE_VALUE``: 0 = 4B, 1 = 8B) is inserted just before the token
    column, so the token column stays last.
    """
    comps = [load_task(k, strict_rows=strict_rows) for k in POOLED_COMPONENTS]
    first = comps[0]
    for c in comps[1:]:
        same = (c.task.params_yaml == first.task.params_yaml and c.task.y_cols == first.task.y_cols
                and c.cat_indices == first.cat_indices and c.cat_nums == first.cat_nums
                and c.X_train.shape[1] == first.X_train.shape[1])
        if not same:
            raise ValueError(f"{c.task.key} and {first.task.key} are not encoded alike")

    def stack(attr):
        blocks = []
        for c in comps:
            X = getattr(c, attr)
            pos = X.shape[1] - 1  # before the token column
            assert max(c.cat_indices, default=-1) < pos
            blocks.append(np.insert(X, pos, MODEL_SIZE_VALUE[c.task.key], axis=1))
        return np.vstack(blocks)

    task = Task(
        key=POOLED_TASK,
        kind="hpo",
        params_yaml=first.task.params_yaml,
        train_parquet=None,
        val_parquet=None,
        y_cols=first.task.y_cols,
        y_names=first.task.y_names,
        expected_train_rows=sum(len(c.X_train) for c in comps),
        expected_val_rows=sum(len(c.X_val) for c in comps),
    )
    return TaskData(
        task=task,
        X_train=stack("X_train"),
        y_train=np.vstack([c.y_train for c in comps]),
        X_val=stack("X_val"),
        y_val=np.vstack([c.y_val for c in comps]),
        cat_indices=first.cat_indices,
        cat_nums=first.cat_nums,
    )


if __name__ == "__main__":
    for key in TASKS:
        d = load_task(key)
        print(
            f"{key:<12} train {d.X_train.shape} y {d.y_train.shape}  "
            f"val {d.X_val.shape} y {d.y_val.shape}  "
            f"cat_indices={d.cat_indices} cat_nums={d.cat_nums}"
        )
