"""Push tabular training data to a HuggingFace dataset repo.

The TRAIN parquet is the positional argument; the TEST parquet is
--test_parquet_path. With both, they upload as `train.parquet` and `test.parquet`.
With only the positional, a single file uploads under its own name (or
--path_in_repo), which lands *next to* an existing split rather than replacing it.

A README.md sitting beside the parquet uploads with it as the dataset card,
unless --no_readme.

The two splits come from different WandB projects, each pulled by the task's own
save_data_parquet.py -- see the hyperparam_opt / data_mixture READMEs.

Usage:
    python -m bolt_data.common.push_data_parquet \
        bolt_data/hyperparam_opt/out_qwen4b/data.parquet \
        chewwt/hpo_qwen4b_data \
        --test_parquet_path bolt_data/hyperparam_opt/out_val_lhc_qwen4b/data.parquet \
        --tag v0.2.0 --tag_message "v0.2.0" \
        [--hf_collection Glow-AI/bolt] \
        [--path_in_repo data.parquet] [--private] [--dry_run]
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi
from rich import print

from .hf_collection import ensure_in_collection


def main(args):
    parquet_path = Path(args.parquet_path)

    if not parquet_path.exists():
        raise FileNotFoundError(f"{parquet_path} does not exist.")
    if parquet_path.suffix != ".parquet":
        raise ValueError(f"{parquet_path} is not a .parquet file.")

    test_parquet_path = Path(args.test_parquet_path) if args.test_parquet_path else None
    if test_parquet_path is not None:
        if not test_parquet_path.exists():
            raise FileNotFoundError(f"{test_parquet_path} does not exist.")
        if test_parquet_path.suffix != ".parquet":
            raise ValueError(f"{test_parquet_path} is not a .parquet file.")
        uploads = [(parquet_path, "train.parquet"), (test_parquet_path, "test.parquet")]
    else:
        uploads = [(parquet_path, args.path_in_repo or parquet_path.name)]

    # A README.md beside the parquet is that dataset's card, generated from this
    # exact file. Push it with the data by default: uploading one without the
    # other publishes a card whose row counts no longer match the parquet.
    readme_path = parquet_path.parent / "README.md"
    if readme_path.exists() and not args.no_readme:
        uploads.append((readme_path, "README.md"))

    if args.dry_run:
        print("\nDRY RUN: Nothing will be uploaded.")
        print(f"DRY RUN: Dataset repo: {args.hf_repo} ({'private' if args.private else 'public'})")
        print(f"DRY RUN: Would upload {len(uploads)} file(s):")
        for local, path_in_repo in uploads:
            print(f"    {path_in_repo:<24} <- {local} ({local.stat().st_size} bytes)")
        if args.tag:
            print(f"DRY RUN: Would tag: {args.tag} ({args.tag_message or 'no message'})")
        if args.hf_collection:
            print(f"DRY RUN: Would add to collection: {args.hf_collection}")
        return

    api = HfApi()
    # Creating needs a token with "Create repositories"; re-pushing an existing
    # repo only needs write. Skip the create so a write-only token can still
    # publish updates.
    if api.repo_exists(args.hf_repo, repo_type="dataset"):
        print(f"Repo exists: {args.hf_repo}")
    else:
        api.create_repo(args.hf_repo, repo_type="dataset", exist_ok=True, private=args.private)
        print(f"Created repo: {args.hf_repo}")

    for local, path_in_repo in uploads:
        print(f"Uploading {local} \u2192 {args.hf_repo}/{path_in_repo}")
        api.upload_file(
            path_or_fileobj=local,
            path_in_repo=path_in_repo,
            repo_id=args.hf_repo,
            repo_type="dataset",
        )

    if args.tag:
        api.create_tag(
            args.hf_repo,
            tag=args.tag,
            tag_message=args.tag_message,
            repo_type="dataset",
        )
        print(f"Tagged {args.tag}")

    print(f"\nDone! Dataset uploaded to: https://huggingface.co/datasets/{args.hf_repo}")

    if args.hf_collection:
        ensure_in_collection(
            api, args.hf_collection, args.hf_repo, "dataset"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Push tabular training data to a HuggingFace dataset repo. "
        "The positional path is the TRAIN split; --test_parquet_path is the TEST split."
    )

    parser.add_argument(
        "parquet_path",
        type=str,
        help="Path to the .parquet file to upload.",
    )
    parser.add_argument(
        "hf_repo",
        type=str,
        help="HuggingFace dataset repo, e.g. username/dataset-name",
    )
    parser.add_argument(
        "--hf_collection",
        default=None,
        help="Collection slug to add the dataset to.",
    )
    parser.add_argument(
        "--test_parquet_path",
        default=None,
        type=str,
        help="Path to test split .parquet file. If provided, uploads both as train.parquet and test.parquet.",
    )
    parser.add_argument(
        "--path_in_repo",
        default=None,
        help="Filename in the repo (default: same as local filename).",
    )
    parser.add_argument(
        "--no_readme",
        action="store_true",
        help="Do not upload a README.md found beside the parquet (default: upload it "
        "as the dataset card).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Make the HF repo private.",
    )
    parser.add_argument(
        "--tag",
        default=None,
        type=str,
        help="Version tag to create on the pushed commit, e.g. v0.1.0. "
        "bolt pins these via hf_revision; an untagged push is unpinnable",
    )
    parser.add_argument(
        "--tag_message",
        default=None,
        type=str,
        help="Annotation for --tag",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print what would be uploaded and where, then exit without "
        "creating the repo, uploading, or tagging",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
