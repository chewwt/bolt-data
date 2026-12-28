"""Fit one model-family config and stage it as an emulator.

For the emulator-family transfer experiment: does swapping the emulator's
model class change which BO method wins? ``bolt`` loads an MLP from a hub-layout
directory (``model.safetensors`` + ``config.json`` + ``model_standardize.csv``),
so this writes the same layout with the model file swapped for the family's own
serialization and a ``kind`` field in ``config.json``, which
``bolt-experiments`` (``bolt_exp.local_emulator`` +
``bolt_exp.emulator_functions``) reads to build the matching ``Function``.

Staged layout::

    <out>/config.json            kind, input_dim, output_dim, model_file, encoding details
    <out>/model_standardize.csv  y_mean,y_std per output (the model predicts standardized y)
    <out>/model.pkl | gp.pt | law.pkl   the fitted model
    <out>/VERSION                label recorded in the run's results json
    <out>/provenance.json        held-out metrics of this exact fit, git sha, timings

The fit is ``models.fit_config`` on the task's training split, i.e. the same
fit as the model's row in the family comparison table.

Usage (from the repo root)::

    python -m bolt_data.ablation.export_emulator --task hpo_qwen8b --config GP-Matern52 \
        --out staged/hpo_qwen8b_gp_matern52 --gp_device cuda
    python -m bolt_data.ablation.export_emulator --task dm_qwen4b --config MixingLaw-Linear \
        --out staged/dm_qwen4b_mixing_law
"""

import argparse
import json
import pickle
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import TASKS, load_task
from .models import (
    BOTORCH_GP_CONFIGS,
    HPO_TOKEN_RANGE,
    MIXING_LAW_CONFIGS,
    SCALING_LAW_CONFIGS,
    _featurize,
    applies_to,
    fit_config,
)
from .metrics import maxtok_mask, score

ONEHOT_EPS = 1e-2  # one_hot_encode_cats default, used by _featurize


def _git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _onehot_blocks(cat_indices, cat_nums):
    """Where each categorical's one-hot block sits in the *featurized* vector."""
    blocks, offset = [], 0
    for ci, cn in zip(cat_indices, cat_nums):
        start = ci + offset
        blocks.append({"start": int(start), "num": int(cn), "eps": ONEHOT_EPS})
        offset += cn - 1
    return blocks


def _kind(config):
    if config in BOTORCH_GP_CONFIGS:
        return "botorch_gp"
    if config in SCALING_LAW_CONFIGS:
        return "scaling_law"
    if config in MIXING_LAW_CONFIGS:
        return "mixing_law"
    if config.startswith("FeatureNet"):
        raise SystemExit("MLP emulators are saved by scripts/run_{hpo,dm}_eval.py, not exported here")
    return "sklearn"


def heldout_metrics(task_key, names, y_val, preds):
    """The family-table metrics of this fit: per output, plus the mean over outputs."""
    mt = maxtok_mask(task_key, len(y_val))
    per_output = {n: score(y_val[:, j], preds[:, j], mt) for j, n in enumerate(names)}
    out = {f"{k}_{n}": v for n, m in per_output.items() for k, v in m.items()}
    for k in next(iter(per_output.values())):
        out[f"{k}_mean"] = float(np.mean([m[k] for m in per_output.values()]))
    return out


def export(task_key, config, out, gp_device="cpu", version=None, force=False):
    if not applies_to(config, TASKS[task_key].kind):
        raise SystemExit(f"{config} does not apply to {task_key} ({TASKS[task_key].kind})")
    out = Path(out).expanduser()
    if out.exists() and any(out.iterdir()) and not force:
        raise SystemExit(f"{out} exists and is not empty; pass --force to overwrite")
    out.mkdir(parents=True, exist_ok=True)

    d = load_task(task_key)
    kind = _kind(config)
    t0 = time.time()
    res = fit_config(
        config, d.X_train, d.y_train, d.X_val, d.cat_indices, d.cat_nums,
        seed=1, gp_device=gp_device,
    )
    metrics = heldout_metrics(task_key, d.task.y_names, d.y_val, res.preds)

    input_dim = _featurize(d.X_val[:1], d.cat_indices, d.cat_nums).shape[1]
    cfg = {
        # the four keys bolt's problem classes read; hidden_dim / n_layers are
        # meaningless for a non-MLP and only there so the lookups do not KeyError
        "input_dim": int(input_dim),
        "hidden_dim": 0,
        "output_dim": int(d.y_train.shape[1]),
        "n_layers": 0,
        # what bolt-experiments (bolt_exp.emulator_functions) needs
        "kind": kind,
        "ablation_config": config,
        "task": task_key,
        "onehot_blocks": _onehot_blocks(d.cat_indices, d.cat_nums),
        "outputs": list(d.task.y_names),
    }

    if kind == "sklearn":
        cfg["model_file"] = "model.pkl"
        with open(out / cfg["model_file"], "wb") as f:
            pickle.dump(res.model, f)
    elif kind == "botorch_gp":
        cfg["model_file"] = "gp.pt"
        cfg["kernel_kind"] = BOTORCH_GP_CONFIGS[config]
        payload = []
        for g in res.model:
            m = g.model
            payload.append({
                "state_dict": {k: v.detach().cpu() for k, v in m.state_dict().items()},
                "train_X": m.train_inputs[0].detach().cpu().double(),
                "train_Y": m.train_targets.detach().cpu().double().unsqueeze(-1),
                "bounds": g.bounds.detach().cpu().double(),
                "kernel_kind": g.kernel_kind,
            })
        torch.save({"outputs": payload}, out / cfg["model_file"])
    elif kind in ("scaling_law", "mixing_law"):
        cfg["model_file"] = "law.pkl"
        if kind == "scaling_law":
            # token = last featurized column, linearly scaled over this range
            cfg["token_col"] = int(input_dim - 1)
            cfg["token_range"] = list(HPO_TOKEN_RANGE)
        with open(out / cfg["model_file"], "wb") as f:
            pickle.dump(res.model, f)

    pd.DataFrame({"y_mean": np.asarray(res.y_mean).ravel(),
                  "y_std": np.asarray(res.y_std).ravel()}).to_csv(out / "model_standardize.csv", index=False)
    with open(out / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    sha = _git_sha()
    (out / "VERSION").write_text((version or f"family-ablation/{task_key}/{config}@{sha}") + "\n")
    with open(out / "provenance.json", "w") as f:
        json.dump({
            "task": task_key, "config": config, "kind": kind,
            "n_train": int(res.n_train_used), "n_val": int(len(d.y_val)),
            "fit_seconds": round(res.fit_seconds, 1), "wall_seconds": round(time.time() - t0, 1),
            "n_params": res.n_params, "notes": res.notes,
            "heldout": {k: round(v, 4) for k, v in metrics.items()},
            "git_sha": sha, "exported": datetime.now().isoformat(timespec="seconds"),
            "gp_device": gp_device if kind == "botorch_gp" else None,
        }, f, indent=2)
    print(f"staged {task_key} / {config} ({kind}) -> {out}")
    print("  held-out:", " ".join(f"{k}={v:.3f}" for k, v in metrics.items() if k.endswith("_mean")))
    return out, metrics


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--config", required=True, help="an ablation family config, e.g. GP-Matern52")
    p.add_argument("--out", required=True, help="staged directory to write (hub layout)")
    p.add_argument("--gp_device", default="cpu", help="where botorch GPs are fit, e.g. cuda")
    p.add_argument("--version", default=None, help="VERSION label; default family-ablation/<task>/<config>@<sha>")
    p.add_argument("--force", action="store_true", help="overwrite a non-empty --out")
    args = p.parse_args()
    export(args.task, args.config, args.out, args.gp_device, args.version, args.force)


if __name__ == "__main__":
    main()
