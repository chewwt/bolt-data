"""Bayesian Optimisation loop for prompt_opt.

Searches a continuous hypercube derived from corpus sentence embeddings.
Each BO proposal is mapped to the nearest unvisited corpus prompt via cKDTree
nearest-neighbour lookup.  The retrieved prompt is written to comms/ for
eval_vllm.py to evaluate on minerva_math500.

Run from repo root alongside eval_vllm.py:
    python -m bolt_data.prompt_opt.function_learner \\
        --save_path bolt_data/prompt_opt/out_qwen14b \\
        --func_method neural \\
        --n_init_obs 20 \\
        --max_obs 300
"""

import argparse
import json
import logging
import pickle
from pathlib import Path
from time import sleep

import numpy as np
from rich.logging import RichHandler
from scipy.stats import qmc

from ..common.utils import comm_train_param, save_model_and_stats
from ..optimize.max_pred import MaxOptimizer
from ..optimize.neural import NeuralOptimizer
from ..optimize.random import RandomOptimizer


SAVE_PATH = "bolt_data/prompt_opt/out_qwen14b"
EMBEDDINGS_PATH = "bolt_data/prompt_opt/data/embeddings.npy"
PROMPTS_PATH = "bolt_data/prompt_opt/data/prompts_deduped.jsonl"
KDTREE_PATH = "bolt_data/prompt_opt/data/kdtree_128.pkl"


def main(args):
    torch_seed = 0
    try:
        import torch
        torch.manual_seed(torch_seed)
    except ImportError:
        pass

    rng = np.random.default_rng(0)

    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )

    logging.info(
        "Starting prompt_opt Function Learner. "
        "Make sure to run [black on yellow]eval_vllm.py[/black on yellow] as well",
        extra={"markup": True},
    )

    logs_path = Path(args.save_path) / "logs"
    logs_path.mkdir(exist_ok=True, parents=True)

    comms_path = Path(args.save_path) / "comms"
    comms_path.mkdir(exist_ok=True, parents=True)

    results_path = Path(args.save_path) / "results.jsonl"

    # ------------------------------------------------------------------
    # Load corpus
    # ------------------------------------------------------------------
    logging.info(f"Loading embeddings from {args.embeddings_path}...")
    embeddings_full = np.load(args.embeddings_path)  # (N, embed_dim) float32
    corpus_emb_bo = embeddings_full[:, : args.bo_dim].astype(np.float32)  # (N, bo_dim)

    tree = None
    if not args.eval_all:
        logging.info(f"Loading cKDTree from {args.kdtree_path}...")
        with open(args.kdtree_path, "rb") as f:
            tree = pickle.load(f)

    logging.info(f"Loading prompts from {args.prompts_path}...")
    prompts = _load_prompts(args.prompts_path)
    n_corpus = len(prompts)
    logging.info(
        f"Corpus: {n_corpus} prompts, embeddings shape {corpus_emb_bo.shape}"
    )

    # per-dimension bounds: min/max of corpus embeddings (tight to data)
    bounds_lo = corpus_emb_bo.min(axis=0)  # (bo_dim,)
    bounds_hi = corpus_emb_bo.max(axis=0)  # (bo_dim,)
    bounds = list(zip(bounds_lo.tolist(), bounds_hi.tolist()))  # [(lo, hi), ...]

    # ------------------------------------------------------------------
    # Eval-all mode: write every corpus prompt to comms/ and exit.
    # No BO, no resume logic — just enumerate the full corpus.
    # ------------------------------------------------------------------
    if args.eval_all:
        already_evaluated = _get_evaluated_idxs(results_path)
        in_comms = _get_pending_idxs(comms_path)
        skip = already_evaluated | in_comms
        n_written = 0
        for prompt_idx in range(n_corpus):
            if prompt_idx in skip:
                continue
            _write_config(
                comms_path,
                run_idx=prompt_idx + 1,
                save_path=args.save_path,
                prompt_idx=prompt_idx,
                prompts=prompts,
                corpus_emb_bo=corpus_emb_bo,
            )
            n_written += 1
        logging.info(
            f"--eval_all: wrote {n_written} configs to comms/ "
            f"(skipped {len(already_evaluated)} evaluated, {len(in_comms)} pending in comms/)"
        )
        return

    # ------------------------------------------------------------------
    # Determine how many results already exist (for resume support)
    # ------------------------------------------------------------------
    n_obs = _count_results(results_path)
    evaluated_idxs = _get_evaluated_idxs(results_path)

    if n_obs == 0:
        # Cold start: LHC sample in the corpus hypercube
        n_init = args.n_init_obs
        logging.info(f"Cold start: LHC sampling {n_init} initial points")

        sampler = qmc.LatinHypercube(d=args.bo_dim, seed=rng.integers(2**31))
        unit_samples = sampler.random(n=n_init)  # (n_init, bo_dim) in [0, 1]
        xs_init = qmc.scale(unit_samples, bounds_lo, bounds_hi)  # (n_init, bo_dim)

        for i in range(n_init):
            prompt_idx = _get_nearest_unevaluated(
                xs_init[i], tree, evaluated_idxs, n_corpus
            )
            evaluated_idxs.add(prompt_idx)
            _write_config(
                comms_path,
                run_idx=i + 1,
                save_path=args.save_path,
                prompt_idx=prompt_idx,
                prompts=prompts,
                corpus_emb_bo=corpus_emb_bo,
            )

        np.save(str(logs_path / "rng.npy"), rng)

    else:
        logging.info(f"Resuming: {n_obs} observations found in results.jsonl")
        rng = np.load(str(logs_path / "rng.npy"), allow_pickle=True).item()

    # ------------------------------------------------------------------
    # Main BO loop
    # ------------------------------------------------------------------
    while n_obs < args.max_obs:
        logging.info("Waiting for evaluations to complete...")

        # Block until eval_vllm has consumed all pending configs
        while any(comms_path.glob("*.json")):
            if args.dont_wait:
                break
            sleep(60)

        if args.dont_wait and any(comms_path.glob("*.json")):
            if not args.cont_wo_evals:
                logging.info("comms/ not empty and --dont_wait set; stopping")
                break
            logging.info("comms/ not empty, but --cont_wo_evals set; continuing")

        # Reload results
        xs, ys = _get_xs_ys_from_file(results_path)
        evaluated_idxs = _get_evaluated_idxs(results_path)
        n_obs = len(xs)
        logging.info(f"{n_obs} observations loaded")

        if n_obs >= args.max_obs:
            logging.info(f"Max observations ({n_obs} >= {args.max_obs}) reached")
            break

        max_run_idx = _get_max_run_idx(results_path)

        model = None
        if len(xs) < 2:
            logging.info("Fewer than 2 observations; sampling randomly")
            next_xs = _random_sample(args.n_query, bounds_lo, bounds_hi, rng)
        else:
            optim = _get_optim(xs, ys, bounds, args.func_method)
            next_xs_tensor, next_vals, model = optim.get_next_query(
                return_model=True, n_query=args.n_query
            )
            logging.info(f"next x stds: {next_vals}")
            next_xs = [
                x.detach().cpu().numpy() if hasattr(x, "detach") else np.array(x)
                for x in next_xs_tensor
                if x is not None
            ]

        for i, x_proposal in enumerate(next_xs):
            prompt_idx = _get_nearest_unevaluated(
                x_proposal, tree, evaluated_idxs, n_corpus
            )
            evaluated_idxs.add(prompt_idx)
            _write_config(
                comms_path,
                run_idx=max_run_idx + 1 + i,
                save_path=args.save_path,
                prompt_idx=prompt_idx,
                prompts=prompts,
                corpus_emb_bo=corpus_emb_bo,
            )

        if model is not None:
            save_model_and_stats(
                model,
                optim.y.flatten().mean().item(),
                optim.y.flatten().std().item(),
                args.save_path,
                file_name="po2_nn_model",
            )
            del optim, model

        np.save(str(logs_path / "rng.npy"), rng)

        if args.dont_loop:
            break

    # ------------------------------------------------------------------
    # Final model
    # ------------------------------------------------------------------
    if n_obs >= args.max_obs:
        logging.info("Training final model on all data...")
        xs, ys = _get_xs_ys_from_file(results_path)
        if len(xs) >= 2:
            optim = _get_optim(xs, ys, bounds, args.func_method)
            model = optim.train_model(steps=1000)
            save_model_and_stats(
                model,
                optim.y.flatten().mean().item(),
                optim.y.flatten().std().item(),
                args.save_path,
                file_name="po2_nn_model",
            )


# ---------------------------------------------------------------------------
# Corpus helpers
# ---------------------------------------------------------------------------


def _load_prompts(path: str) -> list[dict]:
    prompts = []
    with open(path) as f:
        for line in f:
            if line.strip():
                prompts.append(json.loads(line))
    return prompts


def _get_nearest_unevaluated(
    x_query: np.ndarray,
    tree,
    evaluated_idxs: set,
    n_corpus: int,
    k_init: int = 20,
) -> int:
    """Return the nearest corpus index not already in evaluated_idxs.

    Starts with k_init neighbours; if all are evaluated expands to the full
    corpus (sorted by distance) to guarantee a fresh candidate.
    """
    k = min(k_init, n_corpus)
    _, idxs = tree.query(x_query, k=k)
    idxs = np.atleast_1d(idxs)
    for idx in idxs:
        if int(idx) not in evaluated_idxs:
            return int(idx)

    # Fallback: query all corpus points
    _, idxs_all = tree.query(x_query, k=n_corpus)
    for idx in np.atleast_1d(idxs_all):
        if int(idx) not in evaluated_idxs:
            return int(idx)

    # Should never happen unless corpus is exhausted
    raise RuntimeError("All corpus prompts have been evaluated; corpus is exhausted.")


def _write_config(
    comms_path: Path,
    run_idx: int,
    save_path: str,
    prompt_idx: int,
    prompts: list[dict],
    corpus_emb_bo: np.ndarray,
):
    """Build and write a comms/ JSON config for eval_vllm.py."""
    run_name = f"run_{run_idx}"
    instruction = prompts[prompt_idx]["text"]
    x = corpus_emb_bo[prompt_idx].tolist()  # actual embedding of the selected prompt

    config = {
        "params": {
            "run_name": run_name,
            "output_dir": f"{save_path}/{run_name}",
        },
        "instruction": instruction,
        "x": x,
        "prompt_idx": prompt_idx,
    }
    comm_train_param(config, comms_path, verbose=False)


# ---------------------------------------------------------------------------
# Results file helpers
# ---------------------------------------------------------------------------


def _count_results(results_path: Path) -> int:
    if not results_path.exists():
        return 0
    with results_path.open() as f:
        return sum(1 for line in f if line.strip())


def _get_evaluated_idxs(results_path: Path) -> set:
    """Return the set of prompt_idx values already in results.jsonl."""
    idxs: set[int] = set()
    if not results_path.exists():
        return idxs
    with results_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if "prompt_idx" in record:
                idxs.add(int(record["prompt_idx"]))
    return idxs


def _get_pending_idxs(comms_path: Path) -> set:
    """Return the set of prompt_idx values in configs currently in comms/.

    These prompts are awaiting evaluation and should not be re-submitted.
    Ignores lock files (.lock) and any malformed JSONs.
    """
    idxs: set[int] = set()
    for config_file in comms_path.glob("*.json"):
        try:
            with config_file.open() as f:
                config = json.load(f)
            if "prompt_idx" in config:
                idxs.add(int(config["prompt_idx"]))
        except Exception:
            pass
    return idxs


def _get_max_run_idx(results_path: Path) -> int:
    max_idx = 0
    if not results_path.exists():
        return max_idx
    with results_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            try:
                idx = int(record["run_name"].split("_")[-1])
                if idx > max_idx:
                    max_idx = idx
            except (KeyError, ValueError):
                pass
    return max_idx


def _get_xs_ys_from_file(results_path: Path) -> tuple[list, list]:
    """Read evaluated corpus embeddings and scores from results.jsonl.

    Returns:
        xs: list of list[float], each is the bo_dim-length embedding vector
        ys: list of float, math500 scores
    """
    xs, ys = [], []
    if not results_path.exists():
        return xs, ys
    with results_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            xs.append(record["x"])
            ys.append(float(record["score"]))
    return xs, ys


# ---------------------------------------------------------------------------
# Optimiser
# ---------------------------------------------------------------------------


def _get_optim(xs, ys, bounds, name: str):
    if name == "neural":
        return NeuralOptimizer(xs, ys, bounds)
    elif name == "random":
        return RandomOptimizer(xs, ys, bounds)
    elif name == "max":
        return MaxOptimizer(xs, ys, bounds)
    else:
        raise ValueError(f"Unknown func_method {name!r}")


def _random_sample(
    n: int, bounds_lo: np.ndarray, bounds_hi: np.ndarray, rng: np.random.Generator
) -> list[np.ndarray]:
    samples = rng.uniform(size=(n, len(bounds_lo)))
    scaled = bounds_lo + samples * (bounds_hi - bounds_lo)
    return [scaled[i] for i in range(n)]


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_path", default=SAVE_PATH, type=str)
    parser.add_argument(
        "--embeddings_path", default=EMBEDDINGS_PATH, type=str,
        help="Path to embeddings.npy (N, embed_dim)",
    )
    parser.add_argument(
        "--prompts_path", default=PROMPTS_PATH, type=str,
        help="Path to prompts_deduped.jsonl",
    )
    parser.add_argument(
        "--kdtree_path", default=KDTREE_PATH, type=str,
        help="Path to kdtree_{bo_dim}.pkl",
    )
    parser.add_argument(
        "--bo_dim", default=128, type=int,
        help="Number of embedding dimensions used for BO (first bo_dim dims)",
    )
    parser.add_argument(
        "--func_method", default="random", choices=["neural", "random", "max"],
        help="Surrogate method",
    )
    parser.add_argument(
        "--n_init_obs", default=20, type=int,
        help="Number of LHC initial observations (cold start only)",
    )
    parser.add_argument(
        "--n_query", default=5, type=int,
        help="Number of BO proposals per step",
    )
    parser.add_argument(
        "--max_obs", default=300, type=int,
        help="Stop after this many total observations",
    )
    parser.add_argument(
        "--dont_loop", action="store_true",
        help="Stop after one BO step (useful for testing)",
    )
    parser.add_argument(
        "--dont_wait", action="store_true",
        help="Don't block waiting for comms/ to empty",
    )
    parser.add_argument(
        "--cont_wo_evals", action="store_true",
        help="Continue even if comms/ is not empty (requires --dont_wait)",
    )
    parser.add_argument(
        "--eval_all", action="store_true",
        help="Write every corpus prompt to comms/ (skipping already-evaluated ones) and exit. No BO.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
