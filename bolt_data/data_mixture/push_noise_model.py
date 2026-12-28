"""
Push noise_model.safetensors (KernelRegressionModel) to HuggingFace Hub.

Usage (from repo root):
  python -m bolt_data.data_mixture.push_noise_model \\
      bolt_data/data_mixture/out_qwen4b_samples/noise_model.safetensors \\
      username/noise-model-dm-qwen4b
"""

import argparse
import json
import tempfile
from pathlib import Path

from huggingface_hub import HfApi
from safetensors import safe_open
from rich import print

from ..common.hf_collection import ensure_in_collection


# Feature names by input dim, so the README/example match whichever feature
# set the model was actually trained on (3dim NOISE_FEATURES vs 6dim PROP_KEYS
# from fit_noise_model.py).
FEATURE_NAMES_BY_DIM = {
    3: ["if_prop1", "math_prop1", "math_prop2"],
    6: ["if_prop1", "math_prop1", "code_prop1", "if_prop2", "math_prop2", "code_prop2"],
}


def make_readme(repo_id: str, n_train: int, n_features: int, gamma: float) -> str:
    feature_names = FEATURE_NAMES_BY_DIM.get(
        n_features, [f"feature_{i}" for i in range(n_features)]
    )
    features_str = "[" + ", ".join(feature_names) + "]"
    example_x = ", ".join("0.1" for _ in range(n_features))
    return f"""---
tags:
  - pytorch
  - safetensors
license: mit
---

# {repo_id.split("/")[-1]}

Laplacian kernel regression noise model for `std_math` prediction in data mixture optimization.

Predicts per-configuration std_math (across seeds) given data mixture proportions,
used as a heteroscedastic noise model in Bayesian optimization.

## Architecture

- Kernel: Laplacian  `K(x, x') = exp(-γ · ||x - x'||₁)`, γ = {gamma}
- Support points: {n_train} training configs
- Input features ({n_features}): `{features_str}`  (values in [0, 1])
- Output: predicted std_math (scalar)

## Usage

```python
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


class KernelRegressionModel(torch.nn.Module):
    def __init__(self, dual_coef, X_fit, gamma=0.1):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("dual_coef", dual_coef)
        self.register_buffer("X_fit", X_fit)

    def forward(self, x):
        dist = torch.cdist(x, self.X_fit, p=1)
        K = torch.exp(-self.gamma * dist)
        return K @ self.dual_coef


path = hf_hub_download("{repo_id}", "noise_model.safetensors")
tensors = load_file(path)
model = KernelRegressionModel(tensors["dual_coef"], tensors["X_fit"], gamma={gamma})
model.eval()

# x: (batch, {n_features}) float64 tensor, features in [0, 1]
x = torch.tensor([[{example_x}]], dtype=torch.float64)
with torch.no_grad():
    sigma = model(x)   # predicted std_math
```
"""


def main(args):
    st_path = Path(args.model_path)
    if not st_path.exists():
        raise FileNotFoundError(f"Model file not found: {st_path}")

    print(f"Loading: {st_path}")
    with safe_open(str(st_path), framework="pt") as f:
        keys = list(f.keys())
        X_fit = f.get_tensor("X_fit")
        dual_coef = f.get_tensor("dual_coef")
        # gamma is not a tensor; KernelRegressionModel.save_safetensors round-trips
        # it through the metadata. Models saved before that was written carry no
        # metadata block, and were all fit at gamma=0.1.
        gamma = float((f.metadata() or {}).get("gamma", 0.1))

    n_train, n_features = X_fit.shape
    print(f"  Support points: {n_train}, features: {n_features}, gamma: {gamma}, dual coef shape: {dual_coef.shape}")

    from ..common.model_config import config_path_for, load_model_config

    cfg_path = config_path_for(st_path)
    saved_config = load_model_config(st_path)
    if saved_config is not None:
        # gamma is only cross-checked when the config.json records it; configs
        # written before it did are still usable.
        expected = {"n_train": n_train, "n_features": n_features}
        if "gamma" in saved_config:
            expected["gamma"] = gamma
        mismatched = {
            k: (v, saved_config[k])
            for k, v in expected.items()
            if saved_config.get(k) != v
        }
        if mismatched:
            raise ValueError(
                f"{cfg_path} disagrees with the tensors in {st_path.name}: "
                + ", ".join(f"{k}: tensors say {t}, config says {c}" for k, (t, c) in mismatched.items())
            )
        config = {**saved_config, "tensors": keys}
        print(f"  Using config from {cfg_path} (agrees with the tensors)")
    else:
        config = {
            "n_train": n_train,
            "n_features": n_features,
            "kernel": "laplacian",
            "gamma": gamma,
            "tensors": keys,
        }

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        config_path = tmp / "config.json"
        with config_path.open("w") as f:
            json.dump(config, f, indent=2)

        readme_path = tmp / "README.md"
        with readme_path.open("w") as f:
            f.write(make_readme(args.hf_repo, n_train, n_features, gamma))

        # Collected so --dry_run reports exactly the set a real push uploads.
        uploads = [
            (st_path, "noise_model.safetensors"),
            (config_path, "config.json"),
            (readme_path, "README.md"),
        ]

        if args.dry_run:
            print("\nDRY RUN: Nothing will be uploaded.")
            print(f"DRY RUN: Repo: {args.hf_repo} ({'private' if args.private else 'public'})")
            print(f"DRY RUN: Would upload {len(uploads)} file(s):")
            for local, path_in_repo in uploads:
                print(f"    {path_in_repo:<24} <- {local} ({Path(local).stat().st_size} bytes)")
            if args.tag:
                print(f"DRY RUN: Would tag: {args.tag} ({args.tag_message or 'no message'})")
            if args.hf_collection:
                print(f"DRY RUN: Would add to collection: {args.hf_collection}")
            return

        api = HfApi()
        # Creating needs a token with "Create repositories"; re-pushing an
        # existing repo only needs write. Skip the create so a write-only token
        # can still publish updates.
        if api.repo_exists(args.hf_repo):
            print(f"Repo exists: {args.hf_repo}")
        else:
            api.create_repo(args.hf_repo, exist_ok=True, private=args.private)
            print(f"Created repo: {args.hf_repo}")

        for local, path_in_repo in uploads:
            api.upload_file(
                path_or_fileobj=local,
                path_in_repo=path_in_repo,
                repo_id=args.hf_repo,
            )

    if args.tag:
        api.create_tag(args.hf_repo, tag=args.tag, tag_message=args.tag_message)
        print(f"Tagged {args.tag}")

    print(f"\nDone! Model uploaded to: https://huggingface.co/{args.hf_repo}")

    if args.hf_collection:
        ensure_in_collection(
            api, args.hf_collection, args.hf_repo, "model"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "model_path",
        type=str,
        help="Path to noise_model.safetensors",
    )
    parser.add_argument(
        "hf_repo",
        type=str,
        help="HuggingFace repo, e.g. username/noise-model-dm-qwen4b",
    )
    parser.add_argument(
        "--hf_collection",
        default=None,
        help="Collection slug to add model to",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Whether to make HF repo private",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print what would be uploaded and where, then exit without "
        "creating the repo, uploading, or tagging",
    )
    parser.add_argument(
        "--tag",
        default=None,
        type=str,
        help="Version tag to create on the pushed commit, e.g. v0.2.0. "
        "bolt pins these via hf_revision; an untagged push is unpinnable",
    )
    parser.add_argument(
        "--tag_message",
        default=None,
        type=str,
        help="Annotation for --tag",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
