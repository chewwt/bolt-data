"""
One-shot script to set up the noise-model sampling experiment.

Actions:
  1. Subselect 50 configs from bolt_dm_qwen4b_eval using stratified sampling.
  2. For each config (index i):
       a. Create a stub training run in bolt_dm_qwen4b_samples named run_{i}_sample0
          with eval_done tag (so eval_vllm.py skips it).
       b. Create a stub eval run in bolt_dm_qwen4b_samples_eval named run_{i}_sample0
          with the original eval metrics in its summary.
  3. Write 4 comms JSONs per config (sample1–4) into out_qwen4b_samples/comms/
     with seed=j so train_script.py uses a different seed per sample.

Run once before starting training_runner and eval_vllm daemons.

Pass --extend N to add N more configs via farthest-point sampling, excluding
configs already present in noise_targets.csv. Indices start after the existing
ones so run names don't collide. Four extend flags cover different strata:
--extend_best N takes the literal top-N configs by score, no diversity
constraint (guarantees the single best config gets included); --extend_top N
draws via farthest-point *within* the top fraction by score (stratum A,
default top 15% -- see --top_quantile), so it's diverse but stays in the good
region; --extend_random N draws uniformly (stratum B); and --extend N is
farthest-point coverage over the whole prop space (stratum C). They combine in
one call and are applied in that order (best, top, random, coverage), each
excluding what the earlier ones took. Prefer --extend_random when the
question is what fraction of the mixture space behaves some way: farthest-point
over-weights the corners of the simplex, so it cannot support that claim.

By default eval runs for listing/selection are fetched live from WandB
(WANDB_EVAL_PROJ_SRC), which is slow when the project has thousands of runs.
Pass --eval_parquet PATH to select from a local parquet snapshot instead (e.g.
one written by `save_data_parquet`) -- selection is then near-instant, but the
snapshot is static and will miss runs added since it was dumped. Whatever the
source, once configs are picked and --dry_run is not set, each selected config
is re-resolved against WandB by run name before writing stubs, since the
parquet snapshot only carries props and the 3 score metrics, not the full
train/eval summary the sample0 stub needs.
"""

import argparse
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import cdist
from rich.logging import RichHandler
import wandb

from .function_learner import get_default_run_config_dict


WANDB_TRAIN_PROJ_SRC = "bolt_dm_qwen4b"
WANDB_EVAL_PROJ_SRC = "bolt_dm_qwen4b_eval"
WANDB_TRAIN_PROJ_DST = "bolt_dm_qwen4b_samples"
WANDB_EVAL_PROJ_DST = "bolt_dm_qwen4b_samples_eval"

SAVE_PATH = "bolt_data/data_mixture/out_qwen4b_samples"
MODEL_NAME = "Qwen/Qwen3-4B-Base"

PROP_KEYS = [
    "if_prop1",
    "math_prop1",
    "code_prop1",
    "if_prop2",
    "math_prop2",
    "code_prop2",
]

N_BOUNDARY = 15  # stratum A: any prop < 0.05
N_INTERIOR = 15  # stratum B: all props in [0.10, 0.45]
N_COVERAGE = 20  # stratum C: farthest-point from remainder
N_SAMPLES = 4  # new seeds per config (sample1..4)

# Composite score used by --extend_top, ranking candidates by mean improvement
# over baseline across the three eval metrics.
BASELINES = np.array([0.5120, 0.492, 0.8042])  # if, math, code
SCORE_METRIC_KEYS = [
    "eval/ifeval/accuracy/mean",
    "eval/minerva_math500/accuracy/mean",
    "eval/mbpp_plus_instruct/accuracy/mean",
]

EVAL_SUMMARY_KEYS = [
    "eval/ifeval/accuracy/mean",
    "eval/minerva_math500/accuracy/mean",
    "eval/mbpp_plus_instruct/accuracy/mean",
    "eval/ifeval/accuracy/stderr",
    "eval/minerva_math500/accuracy/stderr",
    "eval/mbpp_plus_instruct/accuracy/stderr",
    "train/global_step",
    "train/epoch",
    "train/loss",
    "train/num_input_tokens_seen",
    "train/total_flos",
]


PROP_MATCH_ATOL = 1e-6


def get_props(run) -> np.ndarray:
    return np.array([run.config[k] for k in PROP_KEYS], dtype=float)


def get_score(run) -> float:
    return float(sum(run.summary[k] for k in SCORE_METRIC_KEYS) / len(SCORE_METRIC_KEYS)
                 - BASELINES.mean())


class ParquetRun:
    """Stand-in for a wandb Run, carrying only what selection needs.

    Built from a parquet snapshot row: props (config) and the 3 score metrics
    (summary). Missing the rest of a real run's summary (train/* keys, stderr,
    etc.), so it is only used for selection -- see `resolve_eval_run` for
    turning a selected ParquetRun back into a real wandb Run before writing
    sample0 stubs.
    """

    def __init__(self, name: str, config: dict, summary: dict):
        self.name = name
        self.config = config
        self.summary = summary


def load_eval_runs_from_parquet(path: str) -> list:
    df = pd.read_parquet(path)
    return [
        ParquetRun(
            row["run_name"],
            {k: float(row[k]) for k in PROP_KEYS},
            {k: float(row[k]) for k in SCORE_METRIC_KEYS},
        )
        for _, row in df.iterrows()
    ]


def resolve_eval_run(api: wandb.Api, name: str):
    """Fetch the real wandb eval run by display name (for the finalize step)."""
    runs = api.runs(path=WANDB_EVAL_PROJ_SRC, filters={"display_name": name})
    run = next(iter(runs), None)
    if run is None:
        raise RuntimeError(
            f"Could not resolve eval run '{name}' in {WANDB_EVAL_PROJ_SRC} "
            f"for stub creation (parquet snapshot may be stale)"
        )
    return run


def load_existing_props(save_path: str) -> np.ndarray:
    """Return (m, 6) array of prop vectors already in noise_targets.csv."""
    csv = Path(save_path) / "noise_targets.csv"
    df = pd.read_csv(csv)
    return df[PROP_KEYS].values.astype(float)


def top_score_indices(eval_runs: list, quantile: float = 0.85) -> tuple[list, float]:
    """Indices of the top-`(1 - quantile)`-by-score runs, and the threshold.

    The region BO converges to, so its noise is what actually decides mixture
    ranking. Unlike HPO there is no fidelity axis here -- every DM run trains
    to the same budget, so scores are directly comparable. `quantile=0.85`
    (default) keeps the top 15%; `quantile=0.75` would be the top quartile.
    """
    scores = np.array([get_score(r) for r in eval_runs], dtype=float)
    thres = np.quantile(scores, quantile)
    return [i for i, s in enumerate(scores) if s >= thres], float(thres)


def unselected_indices(
    eval_runs: list, runs_arr: np.ndarray, existing_props: np.ndarray
) -> list:
    """Indices of eval_runs whose prop vector is not already in existing_props."""

    def is_already_selected(props: np.ndarray) -> bool:
        return bool(
            np.any(np.all(np.abs(existing_props - props) <= PROP_MATCH_ATOL, axis=1))
        )

    out = [i for i in range(len(eval_runs)) if not is_already_selected(runs_arr[i])]
    logging.info(
        f"{len(eval_runs) - len(out)} runs excluded (already selected), "
        f"{len(out)} candidates remaining"
    )
    return out


def extend_random(
    eval_runs: list, existing_props: np.ndarray, n: int, rng: np.random.Generator
) -> list:
    """Return n runs drawn uniformly at random from eval_runs, no repeats.

    The stratum B counterpart of `extend_selection`. The candidate pool was
    itself generated by the BO run, so a uniform draw from it reproduces the
    search distribution -- which is what makes a statement like "x% of the
    mixture space is unstable" estimable at all. Farthest-point cannot support
    that claim: it deliberately over-weights the corners of the simplex, which
    are atypical.
    """
    runs_arr = np.array([get_props(r) for r in eval_runs])
    candidate_indices = unselected_indices(eval_runs, runs_arr, existing_props)

    if len(candidate_indices) < n:
        logging.warning(
            f"Only {len(candidate_indices)} candidates left, {n} requested "
            f"-- selecting all of them."
        )

    chosen = rng.choice(
        candidate_indices, size=min(n, len(candidate_indices)), replace=False
    ).tolist()

    logging.info(f"Selected {len(chosen)} new configs at random")
    return [eval_runs[i] for i in chosen]


def extend_best(eval_runs: list, existing_props: np.ndarray, n: int) -> list:
    """Return the n highest-score runs from eval_runs, no repeats, no diversity.

    Unlike extend_selection(restrict_to_top=True), this does not spread picks
    out via farthest-point -- it just takes the literal top n by score, so the
    single best config (and its near-neighbors, if n > 1) is guaranteed to be
    included rather than possibly passed over for a more distant runner-up.
    """
    runs_arr = np.array([get_props(r) for r in eval_runs])
    candidate_indices = unselected_indices(eval_runs, runs_arr, existing_props)

    if len(candidate_indices) < n:
        logging.warning(
            f"Only {len(candidate_indices)} candidates left, {n} requested "
            f"-- selecting all of them."
        )

    scores = {i: get_score(eval_runs[i]) for i in candidate_indices}
    chosen = sorted(candidate_indices, key=lambda i: scores[i], reverse=True)[:n]

    logging.info(
        f"Selected {len(chosen)} best-scoring configs "
        f"(scores {[round(scores[i], 4) for i in chosen]})"
    )
    return [eval_runs[i] for i in chosen]


def extend_selection(
    eval_runs: list,
    existing_props: np.ndarray,
    n: int,
    restrict_to_top: bool = False,
    top_quantile: float = 0.85,
) -> list:
    """Return n runs from eval_runs maximally far from existing_props, no repeats.

    With restrict_to_top, the candidate pool is cut to the top `1 - top_quantile`
    by score first (default: top 15%), so the spread happens *inside* the
    region BO searches. Plain farthest-point over the whole simplex maximises
    min-distance in a normalized box, which pulls toward its corners -- and the
    corners are mostly poor mixtures, so an unrestricted extend adds almost
    nothing near the optimum.
    """
    runs_arr = np.array([get_props(r) for r in eval_runs])
    candidate_indices = unselected_indices(eval_runs, runs_arr, existing_props)

    if restrict_to_top:
        top_idx, thres = top_score_indices(eval_runs, top_quantile)
        top_set = set(top_idx)
        candidate_indices = [i for i in candidate_indices if i in top_set]
        logging.info(
            f"Restricted to top {(1 - top_quantile) * 100:.0f}% "
            f"(score >= {thres:.4f}): {len(candidate_indices)} candidates remaining"
        )
        if len(candidate_indices) < n:
            logging.warning(
                f"Only {len(candidate_indices)} top-{(1 - top_quantile) * 100:.0f}% "
                f"candidates left, {n} requested -- selecting all of them."
            )

    # Use existing prop vectors as the seed set for farthest-point
    # Build a combined pts array: [existing_props | runs_arr] with seed indices = range(len(existing_props))
    combined = np.vstack([existing_props, runs_arr])
    seed_indices = list(range(len(existing_props)))
    # Shift candidate indices to account for the prepended existing_props rows
    shifted_candidates = [i + len(existing_props) for i in candidate_indices]

    chosen_shifted = _farthest_point(combined, seed_indices, shifted_candidates, n)
    # Map back to eval_runs indices
    chosen = [i - len(existing_props) for i in chosen_shifted]

    logging.info(f"Selected {len(chosen)} new configs via farthest-point")
    return [eval_runs[i] for i in chosen]


def subselect(eval_runs: list, rng: np.random.Generator) -> list:
    """Return ordered list of 50 runs using stratified + farthest-point sampling."""
    runs_arr = np.array([get_props(r) for r in eval_runs])

    selected_indices = []

    # Stratum A: any prop < 0.05
    boundary_idx = [
        i for i, r in enumerate(eval_runs) if any(runs_arr[i] < 0.05)
    ]
    chosen_a = rng.choice(
        boundary_idx, size=min(N_BOUNDARY, len(boundary_idx)), replace=False
    ).tolist()

    selected_indices.extend(chosen_a)
    logging.info(f"Stratum A (boundary): {len(chosen_a)} runs")

    # Stratum B: all props in [0.10, 0.45]
    used = set(selected_indices)
    interior_idx = [
        i
        for i, _ in enumerate(eval_runs)
        if i not in used
        and np.all(runs_arr[i] >= 0.10)
        and np.all(runs_arr[i] <= 0.45)
    ]
    chosen_b = rng.choice(
        interior_idx, size=min(N_INTERIOR, len(interior_idx)), replace=False
    ).tolist()

    selected_indices.extend(chosen_b)
    logging.info(f"Stratum B (interior): {len(chosen_b)} runs")

    # Stratum C: farthest-point from remaining pool
    used = set(selected_indices)
    remaining_idx = [i for i in range(len(eval_runs)) if i not in used]
    chosen_c = _farthest_point(
        runs_arr, selected_indices, remaining_idx, N_COVERAGE
    )

    selected_indices.extend(chosen_c)
    logging.info(f"Stratum C (coverage): {len(chosen_c)} runs")

    assert len(selected_indices) == len(
        set(selected_indices)
    ), "Duplicate indices in selection"

    logging.info(f"Total selected: {len(selected_indices)}")

    return [eval_runs[i] for i in selected_indices]


def _farthest_point(
    pts: np.ndarray, seed_indices: list, candidate_indices: list, n: int
) -> list:
    """Greedily select n points from candidate_indices maximising min-distance to seed_indices."""
    selected = list(seed_indices)
    candidates = list(candidate_indices)
    chosen = []

    for _ in range(n):

        if not candidates:
            break

        seed_pts = pts[selected]
        cand_pts = pts[candidates]

        dists = cdist(cand_pts, seed_pts).min(
            axis=1
        )  # min dist to selected set
        best_pos = int(np.argmax(dists))
        best_idx = candidates[best_pos]

        chosen.append(best_idx)
        selected.append(best_idx)
        candidates.pop(best_pos)

    return chosen


def copy_sample0(i: int, eval_run, train_api: wandb.Api):
    """Create sample0 stubs in both destination WandB projects."""
    orig_name = eval_run.name  # run name in source (e.g. "run_42")
    logging.info(f"Copying sample0 for config {i} (original: {orig_name})")

    # Fetch original training run for its config and summary
    src_train_runs = train_api.runs(
        path=WANDB_TRAIN_PROJ_SRC, filters={"display_name": orig_name}
    )
    src_train_run = next(iter(src_train_runs), None)

    if src_train_run is None:
        logging.warning(
            f"No training run found for {orig_name}, skipping sample0 training stub"
        )
        src_train_config = {}
        src_train_summary = {}
    else:
        src_train_config = dict(src_train_run.config)
        src_train_summary = dict(src_train_run.summary)

    new_run_name = f"run_{i}_sample0"

    # --- Training stub ---
    stub_config = {
        **src_train_config,
        "original_run_name": orig_name,
        "sample_idx": 0,
    }

    with wandb.init(
        project=WANDB_TRAIN_PROJ_DST,
        name=new_run_name,
        config=stub_config,
        tags=["eval_done"],
        settings=wandb.Settings(_disable_stats=True),
    ) as run:
        clean_summary = {
            k: v
            for k, v in src_train_summary.items()
            if not k.startswith("_") and isinstance(v, (int, float, str, bool))
        }
        run.summary.update(clean_summary)

    # --- Eval stub ---
    src_eval_summary = {
        k: eval_run.summary[k]
        for k in EVAL_SUMMARY_KEYS
        if k in eval_run.summary
    }
    eval_config = dict(eval_run.config)

    with wandb.init(
        project=WANDB_EVAL_PROJ_DST,
        name=new_run_name,
        config=eval_config,
        settings=wandb.Settings(_disable_stats=True),
    ) as eval_run_new:
        eval_run_new.log(src_eval_summary)
        eval_run_new.summary.update(src_eval_summary)


def write_comms_json(i: int, eval_run, comms_path: Path):
    """Write 4 comms JSONs (sample1..4) for config i."""
    props = {k: eval_run.config[k] for k in PROP_KEYS}

    for j in range(1, N_SAMPLES + 1):
        run_name = (
            f"{i}_sample{j}"  # get_default_run_config_dict prepends "run_"
        )
        cfg = get_default_run_config_dict(
            MODEL_NAME,
            SAVE_PATH,
            run_name,
            config_additional_params={
                "seed": j,
                "mixture_params": props,
            },
        )

        out = comms_path / f"run_{run_name}.json"
        with out.open("w") as f:
            json.dump(cfg, f, indent=2)


def main(args):
    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )

    rng = np.random.default_rng(args.seed)
    api = wandb.Api(timeout=600)

    # --- Fetch eval runs ---
    if args.eval_parquet:
        logging.info(f"Loading eval runs from parquet: {args.eval_parquet}")
        eval_runs = load_eval_runs_from_parquet(args.eval_parquet)
        logging.info(f"Loaded {len(eval_runs)} eval runs")
    else:
        logging.info(f"Fetching runs from {WANDB_EVAL_PROJ_SRC}")
        eval_runs = list(api.runs(path=WANDB_EVAL_PROJ_SRC))
        logging.info(f"Found {len(eval_runs)} eval runs")

    # Filter to runs that have all required metric keys
    eval_runs = [
        r
        for r in eval_runs
        if all(k in r.config for k in PROP_KEYS)
        and all(k in r.summary for k in SCORE_METRIC_KEYS)
    ]
    logging.info(
        f"{len(eval_runs)} runs pass filter (have all props + eval metrics)"
    )

    if args.extend or args.extend_top or args.extend_random or args.extend_best:
        existing_props = load_existing_props(SAVE_PATH)
        n_existing = len(existing_props)
        logging.info(f"Extending: {n_existing} existing configs in noise_targets.csv")

        # Strata order: best, then top, then random, then coverage -- each
        # excluding what the earlier ones took, so asking for several in one
        # call does not put them on top of each other, and coverage spreads
        # away from everything already chosen.
        selected = []
        seen_props = existing_props

        def take(chosen: list):
            nonlocal seen_props
            selected.extend(chosen)
            seen_props = np.vstack([seen_props, [get_props(r) for r in chosen]])

        if args.extend_best:
            take(extend_best(eval_runs, seen_props, args.extend_best))

        if args.extend_top:
            take(
                extend_selection(
                    eval_runs,
                    seen_props,
                    args.extend_top,
                    restrict_to_top=True,
                    top_quantile=args.top_quantile,
                )
            )

        if args.extend_random:
            take(extend_random(eval_runs, seen_props, args.extend_random, rng))

        if args.extend:
            take(extend_selection(eval_runs, seen_props, args.extend))

        start_idx = n_existing
    else:
        # --- Subselect 50 ---
        selected = subselect(eval_runs, rng)
        start_idx = 0

    logging.info(f"Selected {len(selected)} configs")

    # --- Print selected run names ---
    for i, r in enumerate(selected):
        props = get_props(r)
        logging.info(
            f"  [{start_idx + i:2d}] {r.name}  props={np.round(props, 3).tolist()}"
        )

    if args.dry_run:
        logging.info(
            "Dry run — stopping before WandB writes and comms JSON creation."
        )
        return

    if args.eval_parquet:
        logging.info(
            f"Resolving {len(selected)} selected configs against WandB "
            f"({WANDB_EVAL_PROJ_SRC}) for full run data..."
        )
        selected = [resolve_eval_run(api, r.name) for r in selected]

    # --- Set up comms dir ---
    comms_path = Path(SAVE_PATH) / "comms"
    comms_path.mkdir(parents=True, exist_ok=True)

    # --- Process each config ---
    for i, eval_run in enumerate(selected):
        copy_sample0(start_idx + i, eval_run, api)
        write_comms_json(start_idx + i, eval_run, comms_path)
        logging.info(f"Done config {start_idx + i}/{start_idx + len(selected) - 1}")

    logging.info(
        f"Written {N_SAMPLES * len(selected)} comms JSONs to {comms_path} "
        f"(indices {start_idx}–{start_idx + len(selected) - 1})"
    )
    logging.info("Next steps:")
    logging.info(
        f"  python -m bolt_data.data_mixture.training_runner --save_path {SAVE_PATH} --wandb_proj {WANDB_TRAIN_PROJ_DST}"
    )
    logging.info(
        f"  python -m bolt_data.data_mixture.eval_vllm --wandb_train_proj {WANDB_TRAIN_PROJ_DST} --wandb_eval_proj {WANDB_EVAL_PROJ_DST} --final_model_only"
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed", type=int, default=42, help="RNG seed for config subselection"
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print selected configs without writing anything",
    )
    parser.add_argument(
        "--eval_parquet",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path to a local parquet snapshot of the eval project (columns: "
            "run_name, prop keys, score metric keys) to select from instead of "
            "the live WandB API -- much faster for a large project, but a "
            "static snapshot that misses runs added since it was dumped. "
            "Selected configs are still resolved against WandB by run name "
            "before writing stubs, unless --dry_run."
        ),
    )
    parser.add_argument(
        "--extend_best",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Add the literal top N configs by score, no diversity constraint "
            "(unlike --extend_top, which spreads picks via farthest-point "
            "within the top fraction). Guarantees the single best config is "
            "included. Excludes those already in noise_targets.csv. Combines "
            "with the other extend flags; selected first."
        ),
    )
    parser.add_argument(
        "--extend",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Add N more configs via farthest-point sampling, excluding those "
            "already in noise_targets.csv. Indices start after existing ones."
        ),
    )
    parser.add_argument(
        "--extend_random",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Add N more configs drawn uniformly at random (the stratum B "
            "counterpart), excluding those already in noise_targets.csv. Uses "
            "--seed. Unlike the other two this is unbiased w.r.t. the search "
            "distribution, so it is the one that supports 'x%% of the mixture "
            "space behaves this way' claims. Combines with the other extend flags."
        ),
    )
    parser.add_argument(
        "--extend_top",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Add N more configs by farthest-point sampling *within the top "
            "fraction by score* (mean improvement over baseline across the "
            "three eval metrics; fraction set by --top_quantile), excluding "
            "those already in noise_targets.csv. Combine with --extend / "
            "--extend_random to add several kinds in one run; these are "
            "selected first."
        ),
    )
    parser.add_argument(
        "--top_quantile",
        type=float,
        default=0.85,
        metavar="Q",
        help=(
            "Score quantile threshold for --extend_top's candidate pool. "
            "0.85 (default) = top 15%%, 0.75 = top quartile, 0.9 = top 10%%."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
