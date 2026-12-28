"""
Converts to .pt to safetensors and push to hub
"""

import argparse
import torch
import json
from safetensors.torch import save_file
from huggingface_hub import HfApi

from .model_config import config_from_state_dict, load_model_config
from .hf_collection import ensure_in_collection
import tempfile
from pathlib import Path
from rich import print



def main(args):

    # 1. load pt file
    print(f"Loading: {args.model_path}")

    state_dict = torch.load(args.model_path, map_location="cpu")

    # Prefer the configs written at training time so what was validated locally is
    # what gets published; fall back to inferring from the tensors for checkpoints
    # saved before the config existed.
    config = load_model_config(args.model_path)
    if config is None:
        config = config_from_state_dict(state_dict)
        print("No config.json; inferred architecture from the weights")
    else:
        inferred = config_from_state_dict(state_dict)
        if inferred != config:
            raise ValueError(
                f"Config {config} disagrees with the weights {inferred}. "
                f"Refusing to publish a config that does not describe the model."
            )

    print(f"Config: {config}")
 
    # 2. Save as safetensors + README, then upload
    with tempfile.TemporaryDirectory() as tmp:
        safetensors_path = Path(tmp) / "model.safetensors"
        config_path = Path(tmp) / "config.json"
        readme_path = Path(tmp) / "README.md"
 
        save_file(state_dict, str(safetensors_path))
        print(f"Converted to safetensors.")


        with config_path.open("w") as f:
            json.dump(config, f, indent=2)
 
        with readme_path.open("w") as f:
            f.write(make_readme(args.hf_repo, config))

        # 3. Collect what goes up, so --dry_run can report exactly the set of
        # files a real push would upload.
        uploads = [
            (safetensors_path, "model.safetensors"),
            (config_path, "config.json"),
            (readme_path, "README.md"),
        ]

        for path_arg, suffix, path_in_repo in (
            (args.csv_path, ".csv", "model_standardize.csv"),
            (args.params_path, ".yaml", "params.yaml"),
        ):
            if path_arg is None:
                continue
            path = Path(path_arg)
            if path.suffix != suffix:
                print(f"Skip {path} as it is not a {suffix} file")
            elif not path.exists():
                print(f"Skip {path} as it does not exist")
            else:
                uploads.append((path, path_in_repo))

        if args.dry_run:
            print(f"\nDRY RUN: Nothing will be uploaded.")
            print(f"DRY RUN: Repo: {args.hf_repo} ({'private' if args.private else 'public'})")
            print(f"DRY RUN: Would upload {len(uploads)} file(s):")
            for local, path_in_repo in uploads:
                print(f"    {path_in_repo:<24} <- {local} ({Path(local).stat().st_size} bytes)")
            if args.tag:
                print(f"DRY RUN: Would tag: {args.tag} ({args.tag_message or 'no message'})")
            if args.hf_collection:
                print(f"DRY RUN: Would add to collection: {args.hf_collection}")
            return

        # 4. Push to hub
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

    # 5. Add to collection if specified
    if args.hf_collection:
        ensure_in_collection(
            api, args.hf_collection, args.hf_repo, "model"
        )


def make_readme(repo_id, config):
    n_layers = config["n_layers"]
    # The usage snippet must match the checkpoint it documents, so build the hidden
    # stack from n_layers rather than hardcoding the 2-layer shape.
    hidden_block = "\n".join(
        [
            "            nn.Linear(%s, hidden_dim),\n"
            "            nn.LayerNorm(hidden_dim),\n"
            "            nn.ReLU()," % ("input_dim" if i == 0 else "hidden_dim")
            for i in range(n_layers)
        ]
    )
    return f"""---
tags:
  - pytorch
  - safetensors
license: mit
---
 
# {repo_id.split("/")[-1]}
 
MLP with {n_layers} hidden Linear->LayerNorm->ReLU block(s) and a linear output head.
 
## Config
- `input_dim`: {config["input_dim"]}
- `hidden_dim`: {config["hidden_dim"]}
- `output_dim`: {config["output_dim"]}
- `n_layers`: {n_layers}
 
## Usage
 
```python
import torch
import torch.nn as nn
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
 
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.mlp = nn.Sequential(
{hidden_block}
            nn.Linear(hidden_dim, output_dim),
        )
    def forward(self, x):
        return self.mlp(x)
 
path = hf_hub_download("{repo_id}", "model.safetensors")
model = MLP(input_dim={config["input_dim"]}, hidden_dim={config["hidden_dim"]}, output_dim={config["output_dim"]})
model.load_state_dict(load_file(path))
model.eval()
 
with torch.no_grad():
    out = model(torch.randn(1, {config["input_dim"]}))
```
"""


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "model_path",
        type=str,
        help="path to model to push",
    )

    parser.add_argument(
        "hf_repo",
        default=None,
        type=str,
        help="HuggingFace repo, e.g. username/model-name",
    )
    parser.add_argument(
        "--hf_collection", default=None, help="Collection slug to add model to"
    )

    parser.add_argument(
        "--csv_path",
        default=None,
        type=str,
        help="Path to standardize csv file, to save in hf_hub. Dont save if not given",
    )

    parser.add_argument(
        "--params_path",
        default=None,
        type=str,
        help="Path to params file, to save in hf_hub. Dont save if not given",
    )

    parser.add_argument(
        "--private",
        action="store_true",
        help="Whether to make HF repo private"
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
