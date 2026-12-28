# Parallelism Configuration Optimization (PCO)

Chooses how to parallelize LLM pre-training across a fixed GPU cluster: maximize training
throughput without running out of GPU memory. Nothing is generated or evaluated in this
repo. The sweeps come as pre-encoded CSVs from multi-node GPU cluster runs, and
`prep_data.py` validates them and exports each one unchanged to Parquet, with a dataset
card.

---

## Instances

One CSV per instance ships in `data/`. Each fixes the model shape and cluster size.

| Instance | Source CSV | Model | Cluster | Rows | Feasible | Best throughput |
|---|---|---|---|---|---|---|
| `pco16` | `data_32depth-16gpus.csv` | 32 layers, 32 heads, hidden 4096, FFN 11008 | 16 GPUs / 2 hosts | 919 | 632 | 0.14894 |
| `pco32` | `data_40depth-32gpus.csv` | 40 layers, 40 heads, hidden 5120, FFN 17408 | 32 GPUs / 8 hosts | 379 | 339 | 0.46958 |
| `pco64` | `data_64depth-64gpus.csv` | 64 layers, 64 heads, hidden 5120, FFN 25600 | 64 GPUs / 16 hosts | 780 | 560 | 0.27068 |

All three sweeps use batch size 512. `pco32` and `pco64` run at sequence length 8192 with
50 timed steps per run. `pco16` is a separate sweep at sequence length 2048 with 30 timed
steps per run.

## Search space

All instances share eight search dimensions (`INPUT_COLS` in `prep_data.py`):

`log2_dp_size`, `log2_tp_size`, `log2_pp_size`, `log2_cp_size`, `log2_sp_size`,
`log2_dp_bucket_size_mb`, `zero_stage`, `log2_num_model_chunks`

`pco16` also varies `log2_grad_accum_steps` and holds `log2_cp_size` at 0. Its CSV and
Parquet keep both columns (9 `input_cols`), and `bolt.PCO16` drops the constant
`log2_cp_size`, so all three problems have an 8-dim search space. In `pco32` and `pco64`,
`log2_grad_accum_steps` is constant at 0 and is not a search dimension.

The space is **not a box**. Every row satisfies four structural invariants:

```
dp * tp * pp * cp == num_gpus     (exact equality)
sp divides tp                     (tp % sp == 0)
num_model_chunks > 1  =>  pp > 1
num_layers % (pp * num_model_chunks) == 0
```

Because of the equality constraint, the valid configurations are a small fraction of the
bounding box. The problem is therefore posed as selection from a candidate set, the table
rows, not as search over a box.

## Objective, constraint, and columns

Every CSV carries the full 25-column schema (context constants, inputs and outputs):

- `throughput_mean`: the objective, maximized. `NaN` where the run ran out of memory.
- `ran_successfully`: the ground-truth boolean constraint label.
- `peak_mem`: auxiliary peak GPU memory in GB (`inf` where the run ran out of memory).
- `peak_mem_normalised`: auxiliary feasibility margin (`< 0` iff feasible, padded to `0.2`
  when infeasible).
- `overall_time`, `throughput_std`, `all_time_steps`, `peak_mem_per_gpu`: auxiliary
  wall-clock timing, per-step times, and per-GPU memory.

Feasibility is a *black-box constraint*: it is only known after a run, and an infeasible
configuration produces no throughput at all, so the objective is unobserved, not bad. The
dataset stores that gap as `NaN` and leaves any imputation to the optimizer.

`peak_mem` does **not** define the constraint. Feasible runs reach 70.6 GB (`pco16`),
88.5 GB (`pco32`) and 79.3 GB (`pco64`), so no fixed memory threshold separates feasible
from infeasible runs.

## What `prep_data.py` does

`prep_data.py` validates each CSV (the invariants above, no duplicate configurations, and
outputs consistent with `ran_successfully`), then writes it unchanged to
`out/pco<num_gpus>/data.parquet` with a dataset card. It also prints the class attributes
that `bolt`'s `PCO*` classes use (`_bounds`, `_optimal_value`, `_optimizers`).

`zero_stage` keeps its raw values (`0`, `2`, `3`) in the data. `bolt` maps them to an
ordinal and derives feasibility from finite `throughput_mean`.

## Known sweep properties

`zero_stage` 2 and 3 are sampled much more sparsely than `zero_stage=0` (`pco16`:
615 / 151 / 153 rows, `pco32`: 235 / 72 / 72, `pco64`: 636 / 72 / 72 for stages
`0` / `2` / `3`). Treat `zero_stage` effects estimated from this data as confounded with
which configurations it was evaluated on.

`throughput_std` is the spread across the timed steps of a single run, not across
independent repeats, so it understates run-to-run variation. No configuration was run
twice.

---

## Pipeline

```bash
# 1. validate and export all three instances to out/pco{16,32,64}/
python -m bolt_data.parallel_config.prep_data

# 2. optional: run BO on the staged data before publishing, from `bolt-experiments`
#    (the key is the repo id that bolt's PCO32 loads)
export BOLT_LOCAL_EMULATORS="Glow-AI/pco32_tabular_data=<path>/out/pco32"
python -m bolt_exp.local_emulator -m bolt_exp.runners.test_w_botorch_pco --problem pco32

# 3. publish to your own Hub repo (the card uploads with the parquet)
python -m bolt_data.common.push_data_parquet \
    bolt_data/parallel_config/out/pco32/data.parquet \
    <hf-user>/pco32_tabular_data \
    --tag vX.Y.Z
```

Add `--dry_run` to the last command to print what would be uploaded and exit. `out/` is
generated and not tracked.
