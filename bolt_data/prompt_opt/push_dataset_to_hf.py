"""
Joins prompts_deduped.jsonl + embeddings.npy + results.jsonl into a single parquet file
and uploads it as a HuggingFace dataset.

Usage:
    python -m bolt_data.prompt_opt.push_dataset_to_hf \
        --corpus_dir bolt_data/prompt_opt/data \
        --results_path bolt_data/prompt_opt/out_qwen14b_0shot/results.jsonl \
        --hf_repo USERNAME/DATASET_REPO
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi
from rich import print

from ..common.hf_collection import ensure_in_collection


def main(args):
    corpus_dir = Path(args.corpus_dir)
    results_path = Path(args.results_path)
    save_dir = results_path.parent

    print(f"Loading corpus from {corpus_dir}")
    prompts = []
    with open(corpus_dir / "prompts_deduped.jsonl") as f:
        for line in f:
            r = json.loads(line)
            prompts.append({"id": r["id"], "text": r["text"], "axis": r["axis"]})
    prompts_df = pd.DataFrame(prompts)

    embeddings = np.load(corpus_dir / "embeddings.npy")  # (N, 768), indexed by id

    print(f"Loading results from {results_path}")
    results = []
    with open(results_path) as f:
        for line in f:
            r = json.loads(line)
            results.append({"id": r["prompt_idx"], "score": r["score"], "run_name": r["run_name"]})
    results_df = pd.DataFrame(results)

    df = prompts_df.merge(results_df, on="id", how="inner")
    df["embedding"] = df["id"].map(lambda i: embeddings[i].tolist())
    df = df[["id", "text", "score", "embedding"]]

    parquet_path = save_dir / "prompts_results.parquet"
    df.to_parquet(parquet_path, index=False)
    print(f"Saved {len(df)} rows to {parquet_path}")

    if args.dry_run:
        print(f"DRY RUN: Would upload {parquet_path} -> {args.hf_repo} (data/prompts_results.parquet)")
        if args.tag:
            print(f"DRY RUN: Would tag {args.tag!r}")
        if args.hf_collection:
            print(f"DRY RUN: Would add to collection {args.hf_collection}")
        return

    api = HfApi()
    if not api.repo_exists(args.hf_repo, repo_type="dataset"):
        api.create_repo(args.hf_repo, repo_type="dataset", exist_ok=True, private=args.private)
    api.upload_file(
        path_or_fileobj=parquet_path,
        path_in_repo="data/prompts_results.parquet",
        repo_id=args.hf_repo,
        repo_type="dataset",
    )
    if args.tag:
        api.create_tag(args.hf_repo, tag=args.tag, tag_message=args.tag_message, repo_type="dataset")
        print(f"Created tag: {args.tag}")
    print(f"\nDone! Dataset uploaded to: https://huggingface.co/datasets/{args.hf_repo}")
    if args.hf_collection:
        ensure_in_collection(api, args.hf_collection, args.hf_repo, "dataset")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus_dir", type=str, required=True, help="Directory with prompts_deduped.jsonl and embeddings.npy")
    parser.add_argument("--results_path", type=str, required=True, help="Path to results.jsonl")
    parser.add_argument("--hf_repo", type=str, required=True, help="HuggingFace dataset repo, e.g. username/dataset-name")
    parser.add_argument("--private", action="store_true", help="Make HF repo private")
    parser.add_argument("--hf_collection", type=str, default=None, help="Collection slug to add dataset to")
    parser.add_argument("--tag", type=str, default=None, help="Git tag to create on the Hub repo after upload (e.g. v0.1.0)")
    parser.add_argument("--tag_message", type=str, default=None, help="Optional annotation message for --tag")
    parser.add_argument("--dry_run", action="store_true", help="Build parquet locally without uploading")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
