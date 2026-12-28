"""Convert raw parallelism-sweep CSVs into the PCO tabular benchmark.

One instance per CSV (each file fixes the model shape and cluster size), written
to `out/pco<num_gpus>/` as `data.parquet` plus a `README.md`
dataset card -- the same layout the HF dataset repo has, so the directory can be
loaded locally with `load_dataset` before publishing and then uploaded unchanged.

Usage:
    python -m bolt_data.parallel_config.prep_data            # every CSV under parallel_config/data
    python -m bolt_data.parallel_config.prep_data bolt_data/parallel_config/data/data_40depth-32gpus.csv
    python -m bolt_data.parallel_config.prep_data --out_root /tmp/out

Then, once the staged directory looks right, publish it (card included):
    python -m bolt_data.common.push_data_parquet \
        bolt_data/parallel_config/out/pco32/data.parquet \
        Glow-AI/pco32_tabular_data --tag v0.1.0 --dry_run

The parquet is the CSV unchanged: same columns, same values, same row order.
Encoding lives in `bolt` -- the `log2_*` columns are already the search
dimensions, `zero_stage` stays raw (0/2/3) and is mapped to an ordinal there, and
feasibility is read off `throughput_mean` being finite. This script only checks
that the sweep is well formed before writing it out.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


_PKG_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_DIR = _PKG_DIR / "data"
DEFAULT_OUT_ROOT = _PKG_DIR / "out"

# Search dimensions as the CSV names them, in bolt's parameter order.
INPUT_COLS = [
    "log2_dp_size",
    "log2_tp_size",
    "log2_pp_size",
    "log2_cp_size",
    "log2_sp_size",
    "log2_dp_bucket_size_mb",
    "zero_stage",
    "log2_num_model_chunks",
]
OPTIONAL_INPUT_COLS = ["log2_grad_accum_steps"]
ZERO_STAGE_LEVELS = [0, 2, 3]

OUTPUT_COLS = [
    "ran_successfully",
    "throughput_mean",
    "throughput_std",
    "peak_mem_normalised",
    "overall_time",
    "all_time_steps",
    "peak_mem",
    "peak_mem_per_gpu",
]

LICENSE = "mit"


def check_invariants(df: pd.DataFrame, n_gpus: int, n_layers: int) -> list[str]:
    """Return a list of violated structural rules (empty when the sweep is clean)."""
    dp, tp, pp, cp, sp = (
        np.rint(2.0 ** df[f"log2_{k}_size"]).astype("int64") for k in ("dp", "tp", "pp", "cp", "sp")
    )
    chunks = np.rint(2.0 ** df.log2_num_model_chunks).astype("int64")
    checks = {
        "dp*tp*pp*cp == num_gpus": dp * tp * pp * cp == n_gpus,
        "sp divides tp": tp % sp == 0,
        "num_model_chunks > 1 implies pp > 1": (chunks == 1) | (pp > 1),
        "num_layers divisible by pp*num_model_chunks": n_layers % (pp * chunks) == 0,
    }
    return [name for name, ok in checks.items() if not ok.all()]


def process(csv_path: Path, out_root: Path) -> Path:
    df = pd.read_csv(csv_path)
    name = csv_path.name

    # Grad accumulation is swept in some instances and fixed in others; it is a
    # search dimension exactly where it varies.
    input_cols = INPUT_COLS + [c for c in OPTIONAL_INPUT_COLS if df[c].nunique() > 1]
    context_cols = [c for c in df.columns if c not in input_cols + OUTPUT_COLS]
    varying = [c for c in context_cols if df[c].nunique() != 1]
    if varying:
        raise ValueError(f"{name}: expected {varying} constant; they are not search dimensions")
    const = {c: int(df[c].iloc[0]) for c in context_cols}
    n_gpus = 2 ** const["log2_num_gpus"]
    n_hosts = 2 ** const["log2_num_hosts"]

    violations = check_invariants(df, n_gpus, const["num_layers"])
    if violations:
        raise ValueError(f"{name}: structural rules violated: {violations}")
    if df.duplicated(subset=input_cols).any():
        raise ValueError(f"{name}: duplicate configurations in the sweep")
    unknown = set(df.zero_stage.unique()) - set(ZERO_STAGE_LEVELS)
    if unknown:
        raise ValueError(f"{name}: unexpected zero_stage levels {sorted(unknown)}")

    # bolt derives feasibility from these, so they must agree with the label.
    feasible = df.ran_successfully.astype(bool)
    if not (np.isfinite(df.throughput_mean) == feasible).all():
        raise ValueError(f"{name}: finite throughput_mean does not match ran_successfully")
    if not (np.isfinite(df.peak_mem) == feasible).all():
        raise ValueError(f"{name}: finite peak_mem does not match ran_successfully")

    ok = df[feasible]
    best = ok.loc[ok.throughput_mean.idxmax()]
    meta = {
        "name": f"pco{n_gpus}",
        "source_csv": name,
        "num_gpus": n_gpus,
        "num_hosts": n_hosts,
        "context": const,
        "n_rows": len(df),
        "n_feasible": int(feasible.sum()),
        "optimal_value": float(best.throughput_mean),
        "optimizer": {c: int(best[c]) for c in input_cols},
        "optimizer_peak_mem": float(best.peak_mem),
        "bounds": {c: (int(df[c].min()), int(df[c].max())) for c in input_cols},
        "max_feasible_peak_mem": float(ok.peak_mem.max()),
    }

    out_dir = out_root / meta["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "data.parquet"
    df.to_parquet(parquet_path, index=False)
    (out_dir / "README.md").write_text(render_card(meta))

    print(f"{name}: {len(df)} rows ({meta['n_feasible']} feasible)")
    print(f"  best throughput {meta['optimal_value']:.5f} at {meta['optimizer']}")
    print(f"  wrote {parquet_path} and README.md")
    print(class_attributes(meta))
    return parquet_path


def render_card(meta: dict) -> str:
    """Dataset card: the instance constants and column semantics, for humans."""
    ctx = "\n".join(f"| `{k}` | {v} |" for k, v in meta["context"].items())
    opt = ", ".join(f"`{k}`={v}" for k, v in meta["optimizer"].items())
    size_cat = "n<1K" if meta["n_rows"] < 1_000 else "1K<n<10K"
    return f"""---
license: {LICENSE}
pretty_name: BoLT Parallelism Configuration ({meta["num_gpus"]} GPUs)
task_categories:
- other
tags:
- bayesian-optimization
- benchmark
- parallelism-configuration
- tabular
size_categories:
- {size_cat}
---

# {meta["name"]}

Throughput of distributed LLM training as a function of the parallelism
configuration, on {meta["num_gpus"]} GPUs across {meta["num_hosts"]} hosts.
Tabular benchmark for the `bolt` problem `{meta["name"]}`: the {meta["n_rows"]}
rows are the full candidate set.

- **Objective** `throughput_mean`, to maximize. `NaN` where the run OOMed, since
  no throughput is observed at all -- a black-box constraint, not a bad value.
- **Constraint** `ran_successfully`. {meta["n_feasible"]} of {meta["n_rows"]}
  configurations run; the rest exhaust GPU memory. Feasibility is only learnable
  by attempting the run, so it cannot be decoupled from the objective.
- **Auxiliary** `peak_mem` (GB, `inf` when infeasible), `peak_mem_normalised`
  (the run's own feasibility margin, `< 0` iff feasible, a fixed pad value when
  infeasible) and `overall_time` (wall clock in seconds, `NaN` when infeasible).

`peak_mem` does **not** define the constraint: feasible runs here reach
{meta["max_feasible_peak_mem"]:.1f} GB, so no memory threshold separates the
classes. `peak_mem_normalised` does, by construction.

## Instance context

Constant for every row; these describe the instance, not the search space.

| field | value |
|---|---|
{ctx}

## Columns

The table is the raw sweep export, unchanged. Every knob halves or doubles, so
the sizes arrive as `log2_*` and their levels are evenly spaced. `zero_stage` is
the raw stage (0/2/3); `bolt` searches it as an ordinal 0/1/2.

| column | role | meaning |
|---|---|---|
| `log2_dp_size` | input | log2 of data-parallel size |
| `log2_tp_size` | input | log2 of tensor-parallel size |
| `log2_pp_size` | input | log2 of pipeline-parallel size |
| `log2_cp_size` | input | log2 of context-parallel size |
| `log2_sp_size` | input | log2 of sequence-parallel size |
| `log2_dp_bucket_size_mb` | input | log2 of DDP gradient bucket size in MB |
| `zero_stage` | input | ZeRO stage, one of {ZERO_STAGE_LEVELS} |
| `log2_num_model_chunks` | input | log2 of number of model chunks |
| `log2_grad_accum_steps` | {"input" if "log2_grad_accum_steps" in meta["optimizer"] else "context"} | log2 of gradient accumulation steps |
| `ran_successfully` | output | ground-truth constraint label |
| `throughput_mean` | output | objective, `NaN` when infeasible |
| `throughput_std` | output | spread over the timed steps, `NaN` when infeasible |
| `peak_mem_normalised` | output | feasibility margin, `< 0` iff feasible |
| `overall_time` | output | wall clock in seconds, `NaN` when infeasible |
| `all_time_steps` | output | per-step times, as a string list |
| `peak_mem` | output | peak GPU memory in GB, `inf` when infeasible |
| `peak_mem_per_gpu` | output | per-GPU peak memory, as a string list |

## Best observed

`throughput_mean` = {meta["optimal_value"]:.5f} at {opt}
(peak memory {meta["optimizer_peak_mem"]:.1f} GB).

## Provenance

`{meta["source_csv"]}`, converted to parquet unchanged.
"""


def class_attributes(meta: dict) -> str:
    """Paste-ready block for the bolt problem class, in bolt's encoded space.

    Mirrors the attributes of `bolt.problems.parallelism_config.PCO*`. A knob the
    sweep holds constant is not a search dimension there (`pco16` fixes
    `log2_cp_size`), so it is left out of `input_cols`, `_bounds` and `_optimizers`.
    """
    to_ord = {v: i for i, v in enumerate(ZERO_STAGE_LEVELS)}
    enc = lambda c, v: to_ord[v] if c == "zero_stage" else v  # noqa: E731
    label = lambda c: "zero_stage (ordinal)" if c == "zero_stage" else c  # noqa: E731
    search_cols = [c for c, (lo, hi) in meta["bounds"].items() if lo != hi]
    bounds = "\n".join(
        "        ({}, {}),  # {}".format(*(enc(c, v) for v in meta["bounds"][c]), label(c)) for c in search_cols
    )
    optimizer = ", ".join(str(enc(c, meta["optimizer"][c])) for c in search_cols)
    # bolt's base class already declares INPUT_COLS; only an instance that departs from it overrides.
    input_cols = ""
    if search_cols != INPUT_COLS:
        cols = "\n".join(f'        "{c}",' for c in search_cols)
        input_cols = f"    input_cols = [\n{cols}\n    ]\n"
    return f'''
  --- paste into the problem class ---
    num_gpus = {meta["num_gpus"]}
    num_hosts = {meta["num_hosts"]}
    batch_size = {meta["context"]["batch_size"]}
{input_cols}    _bounds = [
{bounds}
    ]
    # Best feasible row in the table.
    _optimal_value = {meta["optimal_value"]!r}
    _optimizers = [({optimizer})]
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", nargs="*", type=Path, help="raw sweep CSVs (default: parallel_config/data/*.csv)")
    p.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT, help="directory to write instance folders into")
    args = p.parse_args()

    csvs = args.csv or sorted(DEFAULT_CSV_DIR.glob("*.csv"))
    if not csvs:
        p.error(f"no CSVs found in {DEFAULT_CSV_DIR}")
    for csv_path in csvs:
        process(csv_path, args.out_root)


if __name__ == "__main__":
    main()
