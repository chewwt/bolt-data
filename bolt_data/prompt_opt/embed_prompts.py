"""Embed the prompt corpus and build a cKDTree for fast nearest-neighbour lookup.

Loads prompts_raw.jsonl, encodes with a sentence-transformers model,
performs near-dedup (cosine similarity >= threshold → drop), then saves:
  - prompts_deduped.jsonl   (id, raw_id, text, axis)
  - embeddings.npy          (N, embed_dim) float32, unit-normalised
  - prompt_ids.json         list of int ids in corpus order
  - kdtree_{bo_dim}.pkl     cKDTree built on first bo_dim dims

Run from repo root:
    python -m bolt_data.prompt_opt.embed_prompts \\
        --in_path  bolt_data/prompt_opt/data/prompts_raw.jsonl \\
        --out_dir  bolt_data/prompt_opt/data \\
        --model    google/embeddinggemma-300m \\
        --bo_dim   128 \\
        --bypass_dedup_axis curated

To append new prompts to an existing corpus without changing existing prompt IDs
(safe to run while evaluations are in progress):
    python -m bolt_data.prompt_opt.embed_prompts \\
        --in_path  bolt_data/prompt_opt/data/prompts_raw.jsonl \\
        --out_dir  bolt_data/prompt_opt/data \\
        --model    google/embeddinggemma-300m \\
        --bo_dim   128 --append

To append curated prompts (axis="curated") without cosine dedup:
    python -m bolt_data.prompt_opt.add_curated_prompts  # adds to prompts_raw.jsonl
    python -m bolt_data.prompt_opt.embed_prompts \\
        --in_path  bolt_data/prompt_opt/data/prompts_raw.jsonl \\
        --out_dir  bolt_data/prompt_opt/data \\
        --model    google/embeddinggemma-300m \\
        --bo_dim   128 --append --bypass_dedup_axis curated
"""

import argparse
import json
import logging
import pickle
from pathlib import Path
from sentence_transformers import SentenceTransformer
import numpy as np
from rich.logging import RichHandler
from scipy.spatial import cKDTree


def load_prompts(path: Path) -> list[dict]:
    prompts = []
    with path.open() as f:
        for line in f:
            if line.strip():
                prompts.append(json.loads(line))
    return prompts


def encode_prompts(
    texts: list[str],
    model_name: str,
    batch_size: int = 256,
) -> np.ndarray:
    logging.info(f"Loading sentence-transformers model: {model_name}")
    model = SentenceTransformer(model_name)

    logging.info(f"Encoding {len(texts)} prompts (batch_size={batch_size})...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return embeddings.astype(np.float32)  # (N, embed_dim)


def near_dedup(
    prompts: list[dict],
    embeddings: np.ndarray,
    threshold: float = 0.95,
    seed_embeddings: np.ndarray | None = None,
    bypass_axes: set[str] | None = None,
) -> tuple[list[dict], np.ndarray]:
    """Greedy near-deduplication using cosine similarity.

    Since embeddings are unit-normalised, cosine_sim(a, b) = dot(a, b).
    Iterates through prompts; skips any prompt whose max cosine similarity
    to the already-accepted set is >= threshold.

    Args:
        prompts: List of prompt dicts corresponding to `embeddings`.
        embeddings: Unit-normalised embeddings for `prompts`.
        threshold: Drop a candidate if its cosine sim to any accepted embedding
            (including seed_embeddings) is >= this value.
        seed_embeddings: Optional existing embeddings to check against but
            never drop. New prompts are checked against these seeds first;
            seeds themselves are never candidates for removal.
        bypass_axes: Set of axis values whose prompts skip cosine dedup entirely
            and are always accepted (e.g. {"curated"}). Their embeddings are
            still added to the accepted set so subsequent prompts are checked
            against them.

    Returns (accepted_prompts, accepted_embeddings) for the new prompts only.
    """
    logging.info(f"Near-dedup: threshold={threshold}, starting with {len(prompts)} new prompts...")
    if bypass_axes:
        logging.info(f"  Bypassing cosine dedup for axes: {bypass_axes}")

    # Accepted embeddings from seed (old corpus) — never modified.
    accepted_embs: list[np.ndarray] = []
    if seed_embeddings is not None and len(seed_embeddings) > 0:
        accepted_embs = list(seed_embeddings)
        logging.info(f"  Seeded with {len(seed_embeddings)} existing embeddings.")

    new_accepted_embs: list[np.ndarray] = []
    new_accepted_idx: list[int] = []
    n_bypassed = 0

    for i, emb in enumerate(embeddings):
        # Prompts in bypass_axes skip cosine similarity check — always accepted.
        if bypass_axes and prompts[i].get("axis") in bypass_axes:
            new_accepted_embs.append(emb)
            accepted_embs.append(emb)
            new_accepted_idx.append(i)
            n_bypassed += 1
            continue

        if not accepted_embs:
            new_accepted_embs.append(emb)
            accepted_embs.append(emb)
            new_accepted_idx.append(i)
            continue

        # cosine sim = dot product (embeddings are unit-normalised)
        acc_matrix = np.stack(accepted_embs)  # (M, D)
        sims = acc_matrix @ emb              # (M,)
        if sims.max() < threshold:
            new_accepted_embs.append(emb)
            accepted_embs.append(emb)
            new_accepted_idx.append(i)

    accepted_prompts = [dict(prompts[orig_idx]) for orig_idx in new_accepted_idx]
    accepted_embeddings = (
        np.stack(new_accepted_embs).astype(np.float32)
        if new_accepted_embs
        else np.empty((0, embeddings.shape[1]), dtype=np.float32)
    )
    logging.info(
        f"Near-dedup done: {len(accepted_prompts)}/{len(prompts)} new prompts retained"
        + (f" ({n_bypassed} bypassed cosine check)" if n_bypassed else "")
    )
    return accepted_prompts, accepted_embeddings


def main(args):
    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )

    in_path = Path(args.in_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts_path = out_dir / "prompts_deduped.jsonl"
    emb_path = out_dir / "embeddings.npy"

    # -----------------------------------------------------------------------
    # Append mode: load existing corpus, identify new raw prompts, embed only
    # those, near-dedup new ones against old+new, then append.
    # Existing prompt IDs / embedding row indices are never changed.
    # -----------------------------------------------------------------------
    if args.append and prompts_path.exists() and emb_path.exists():
        existing_prompts = load_prompts(prompts_path)
        existing_embeddings = np.load(str(emb_path))
        existing_raw_ids: set[int] = {
            p["raw_id"] for p in existing_prompts if "raw_id" in p
        }
        existing_texts: set[str] = {p["text"] for p in existing_prompts}
        next_id = max((p["id"] for p in existing_prompts), default=-1) + 1
        logging.info(
            f"Append mode: {len(existing_prompts)} existing prompts loaded, "
            f"embeddings shape {existing_embeddings.shape}, next_id={next_id}"
        )

        all_raw = load_prompts(in_path)
        seen_texts: set[str] = set(existing_texts)
        new_raw = []
        for p in all_raw:
            if p["id"] in existing_raw_ids or p["text"] in seen_texts:
                continue
            seen_texts.add(p["text"])
            new_raw.append(p)
        logging.info(f"New raw prompts to embed: {len(new_raw)}")

        if not new_raw:
            logging.info("No new prompts to add. Exiting.")
            return

        new_texts = [p["text"] for p in new_raw]
        new_embeddings = encode_prompts(new_texts, args.model, batch_size=args.batch_size)

        assert new_embeddings.shape[1] >= args.bo_dim, (
            f"embed_dim {new_embeddings.shape[1]} < bo_dim {args.bo_dim}"
        )

        # Near-dedup: check new prompts against old embeddings + each other.
        # Only new prompts can be dropped.
        bypass_axes = set(args.bypass_dedup_axis) if args.bypass_dedup_axis else None
        new_accepted, new_accepted_embs = near_dedup(
            new_raw, new_embeddings,
            threshold=args.threshold,
            seed_embeddings=existing_embeddings,
            bypass_axes=bypass_axes,
        )

        # Assign IDs continuing from existing max, preserving original raw_id.
        for p in new_accepted:
            if "raw_id" not in p and "id" in p:
                p["raw_id"] = p["id"]
            p["id"] = next_id
            next_id += 1

        # Append to existing files.
        combined_prompts = existing_prompts + new_accepted
        combined_embeddings = np.concatenate(
            [existing_embeddings, new_accepted_embs], axis=0
        ).astype(np.float32)

        logging.info(
            f"Appending {len(new_accepted)} new prompts "
            f"(dropped {len(new_raw) - len(new_accepted)} near-duplicates). "
            f"Total corpus: {len(combined_prompts)} prompts."
        )

    # -----------------------------------------------------------------------
    # Fresh mode: embed everything, near-dedup from scratch, assign ids 0..N.
    # -----------------------------------------------------------------------
    else:
        if args.append:
            logging.info(
                "Append mode requested but existing files not found — running fresh."
            )
        prompts_raw = load_prompts(in_path)
        logging.info(f"Loaded {len(prompts_raw)} prompts from {in_path}")

        texts = [p["text"] for p in prompts_raw]
        embeddings = encode_prompts(texts, args.model, batch_size=args.batch_size)

        logging.info(f"Embeddings shape: {embeddings.shape}")
        assert embeddings.shape[1] >= args.bo_dim, (
            f"embed_dim {embeddings.shape[1]} < bo_dim {args.bo_dim}"
        )

        bypass_axes = set(args.bypass_dedup_axis) if args.bypass_dedup_axis else None
        accepted, accepted_embs = near_dedup(
            prompts_raw, embeddings, threshold=args.threshold, bypass_axes=bypass_axes
        )

        # Assign sequential ids from 0, preserving original raw_id for --append dedup.
        for i, p in enumerate(accepted):
            if "raw_id" not in p and "id" in p:
                p["raw_id"] = p["id"]
            p["id"] = i

        combined_prompts = accepted
        combined_embeddings = accepted_embs

    # -----------------------------------------------------------------------
    # Write outputs (same for both modes).
    # -----------------------------------------------------------------------
    with prompts_path.open("w") as f:
        for p in combined_prompts:
            f.write(json.dumps(p) + "\n")
    logging.info(f"Saved {len(combined_prompts)} prompts to {prompts_path}")

    np.save(str(emb_path), combined_embeddings)
    logging.info(f"Saved embeddings {combined_embeddings.shape} to {emb_path}")

    ids_path = out_dir / "prompt_ids.json"
    with ids_path.open("w") as f:
        json.dump([p["id"] for p in combined_prompts], f)
    logging.info(f"Saved prompt ids to {ids_path}")

    # Rebuild cKDTree from full (old + new) embedding array.
    emb_bo = combined_embeddings[:, : args.bo_dim]
    tree = cKDTree(emb_bo)
    tree_path = out_dir / f"kdtree_{args.bo_dim}.pkl"
    with tree_path.open("wb") as f:
        pickle.dump(tree, f)
    logging.info(f"Saved cKDTree (bo_dim={args.bo_dim}) to {tree_path}")

    norms = np.linalg.norm(combined_embeddings, axis=1)
    logging.info(
        f"Embedding norms: min={norms.min():.4f}  max={norms.max():.4f}  mean={norms.mean():.4f}"
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--in_path",
        default="bolt_data/prompt_opt/data/prompts_raw.jsonl",
        type=str,
    )
    parser.add_argument(
        "--out_dir",
        default="bolt_data/prompt_opt/data",
        type=str,
    )
    parser.add_argument(
        "--model",
        default="google/embeddinggemma-300m",
        type=str,
        help="sentence-transformers model name.",
    )
    parser.add_argument("--bo_dim", default=128, type=int)
    parser.add_argument("--batch_size", default=256, type=int)
    parser.add_argument(
        "--threshold",
        default=0.95,
        type=float,
        help="Cosine similarity threshold for near-dedup (>=threshold → drop)",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help=(
            "If set, load existing prompts_deduped.jsonl and embeddings.npy, "
            "embed only new prompts from --in_path (those not already in the deduped set), "
            "near-dedup new prompts against the existing corpus (only new ones can be dropped), "
            "and append results. Existing prompt IDs and embedding row indices are preserved. "
            "The cKDTree is rebuilt from the combined corpus."
        ),
    )
    parser.add_argument(
        "--bypass_dedup_axis",
        nargs="+",
        default=None,
        metavar="AXIS",
        help=(
            "Axis value(s) whose prompts skip cosine dedup entirely and are always "
            "accepted into the corpus. Use 'curated' to bypass dedup for prompts "
            "added by add_curated_prompts.py. Exact-text duplicates are still skipped "
            "upstream (they never reach embed_prompts.py as new prompts). "
            "Example: --bypass_dedup_axis curated"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
