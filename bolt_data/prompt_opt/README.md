# Prompt Optimization

Scores a pre-generated corpus of natural-language instructions, each treated as a point in
sentence-embedding space. The objective is `minerva_math500` accuracy on Qwen3-14B in
non-thinking mode.

---

## Pipeline

1. **Generate the corpus** (`generate_prompts.py`): an LLM writes instruction candidates across thematic axes, filtered by word count and exact-deduplicated → `prompts_raw.jsonl`
2. **Add curated prompts** (`add_curated_prompts.py`): appends prompts from the literature (Zero-Shot CoT, APE, OPRO, …) → `prompts_raw.jsonl`
3. **Embed** (`embed_prompts.py`): encodes all prompts, drops near-duplicates (cosine ≥ 0.95) and builds a cKDTree → `prompts_deduped.jsonl`, `embeddings.npy`, `kdtree_128.pkl`
4. **Score every prompt** (`function_learner.py --eval_all` and `eval_vllm.py`) → `results.jsonl`
5. **Publish** (`push_dataset_to_hf.py`): joins prompts, embeddings and scores into one parquet and uploads it

Embeddings have dimension 768 (`google/embeddinggemma-300m`); `bolt` slices the first 128 / 256 / 512 / 768 dims for `PO128` / `PO256` / `PO512` / `PO768`.

---

## Building the corpus

```bash
# 1. generate the raw corpus
python -m bolt_data.prompt_opt.generate_prompts \
    --model Qwen/Qwen3-14B \
    --n_per_axis 1000 \
    --out_path bolt_data/prompt_opt/data/prompts_raw.jsonl

# 2. add curated prompts from the literature
python -m bolt_data.prompt_opt.add_curated_prompts \
    --out_path bolt_data/prompt_opt/data/prompts_raw.jsonl

# 3. embed, drop near-duplicates, and build the cKDTree
python -m bolt_data.prompt_opt.embed_prompts \
    --in_path  bolt_data/prompt_opt/data/prompts_raw.jsonl \
    --out_dir  bolt_data/prompt_opt/data \
    --model    google/embeddinggemma-300m \
    --bo_dim   128 \
    --threshold 0.95 \
    --bypass_dedup_axis curated
```

- **Axes:** `reasoning_style`, `verbosity`, `persona`, `format`, `subject_specific`,
  `general_heuristics`, `anti_pattern`, and five CoT axes: `cot_trigger`, `cot_structure`,
  `cot_verification`, `cot_decomposition`, `cot_metacognitive`.
- **Curated prompts** are only exact-deduplicated. `--bypass_dedup_axis curated` keeps them
  out of the near-duplicate filter.
- **`google/embeddinggemma-300m` is gated.** Request access on its model page and run
  `huggingface-cli login` first.
- **Adding prompts later:** pass `--append` to `generate_prompts` (with `--axes` to limit
  the axes) and to `embed_prompts`. Existing IDs are not renumbered.

Step 3 writes to `data/`:

| File | Description |
|------|-------------|
| `prompts_deduped.jsonl` | `{id, raw_id, text, axis}` per prompt |
| `embeddings.npy` | `(N, 768)` float32, unit-normalized |
| `prompt_ids.json` | ordered list of integer ids |
| `kdtree_128.pkl` | cKDTree on the first 128 embedding dims |

---

## Scoring the corpus

Two processes communicate through `comms/`. `function_learner.py` writes one JSON config
per prompt. `eval_vllm.py` scores each one, appends to `results.jsonl` and deletes the
config.

```bash
# queue every prompt not yet scored (safe to re-run)
python -m bolt_data.prompt_opt.function_learner \
    --save_path bolt_data/prompt_opt/out_qwen14b_0shot \
    --eval_all

# load Qwen3-14B once and score queued prompts as they appear
python -m bolt_data.prompt_opt.eval_vllm \
    --save_path   bolt_data/prompt_opt/out_qwen14b_0shot \
    --model       Qwen/Qwen3-14B \
    --num_fewshot 0 \
    --batch_size  8
```

`eval_vllm` runs lm_eval `minerva_math500` with the instruction as the system prompt
(`max_gen_toks=1024`) and saves the full lm_eval JSON per run to `eval_results/`.

`bash scripts/collect_po.sh propose` and `bash scripts/collect_po.sh eval` wrap the two
commands with these settings. The `eval` stage does one pass over `comms/` and exits.

---

## Publishing the dataset

```bash
python -m bolt_data.prompt_opt.push_dataset_to_hf \
    --corpus_dir   bolt_data/prompt_opt/data \
    --results_path bolt_data/prompt_opt/out_qwen14b_0shot/results.jsonl \
    --hf_repo      <hf-user>/po_qwen14b_tabular_data \
    --tag          vX.Y.Z
```

The parquet has columns `id`, `text`, `score` and `embedding`. `bolt` pins the `--tag` via
`hf_revision`. The published dataset is
[`chewwt/po_qwen14b_tabular_data`](https://huggingface.co/datasets/chewwt/po_qwen14b_tabular_data).
