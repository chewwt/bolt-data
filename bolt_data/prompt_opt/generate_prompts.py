"""Generate a diverse corpus of instructions for math-solving evaluation.

Uses Qwen3-14B + vLLM to generate ~5k candidate instructions across axes.
Applies word-count filtering and exact (SHA-256) dedup.
Saves the raw (pre-near-dedup) corpus to data/prompts_raw.jsonl.
Near-dedup is done in embed_prompts.py after encoding.

Run from repo root:
    python -m bolt_data.prompt_opt.generate_prompts \\
        --model Qwen/Qwen3-14B \\
        --n_per_axis 1000 \\
        --out_path bolt_data/prompt_opt/data/prompts_raw.jsonl

To add only CoT-focused axes and append to an existing corpus (preserving all
existing prompt IDs so in-flight evaluations are not affected):
    python -m bolt_data.prompt_opt.generate_prompts \\
        --axes cot_trigger,cot_structure,cot_verification,cot_decomposition,cot_metacognitive \\
        --n_per_axis 800 \\
        --out_path bolt_data/prompt_opt/data/prompts_raw.jsonl \\
        --append
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path

from rich.logging import RichHandler


# ---------------------------------------------------------------------------
# Meta-prompt templates — one per axis.
# Each template asks Qwen3-14B to produce N diverse one-to-four-sentence
# instructions that could be prepended to a math problem to guide solving.
# The model outputs one instruction per line, no numbering.
# ---------------------------------------------------------------------------

META_PROMPT_TEMPLATES = {
    "reasoning_style": (
        "Generate {n} diverse and distinct short instructions (1–4 sentences each) "
        "that tell a math solver to use a specific *reasoning style*. "
        "Examples of styles: step-by-step breakdown, chain-of-thought, working backwards, "
        "proof by contradiction, elimination of wrong choices, estimation first, "
        "drawing a diagram, considering special cases, or any other distinct approach. "
        "Each instruction should be phrased as a direct directive to the solver. "
        "Output one instruction per line with no numbering or extra formatting."
    ),
    "verbosity": (
        "Generate {n} diverse and distinct short instructions (1–4 sentences each) "
        "that tell a math solver to operate at a specific *level of detail or verbosity*. "
        "Examples: give only the final numerical answer, briefly sketch the key steps, "
        "show every algebraic manipulation, explain each line as if teaching a beginner, "
        "include intermediate checks, or any other distinct verbosity level. "
        "Each instruction should be phrased as a direct directive to the solver. "
        "Output one instruction per line with no numbering or extra formatting."
    ),
    "persona": (
        "Generate {n} diverse and distinct short instructions (1–4 sentences each) "
        "that adopt a specific *voice or role* for solving math problems. "
        "Examples: address the reader as a student being guided, write as a peer collaborator, "
        "explain as a strict grader, narrate as if thinking aloud, "
        "use the tone of a competition preparation coach, or any other distinct voice. "
        "Each instruction should be phrased as a direct directive or framing for the solver. "
        "Output one instruction per line with no numbering or extra formatting."
    ),
    "format": (
        "Generate {n} diverse and distinct short instructions (1–4 sentences each) "
        "that specify a *notation or output format* for math solutions. "
        "Examples: write all equations in LaTeX, box the final answer, "
        "use numbered lines for each step, present results as a table when possible, "
        "state assumptions explicitly before solving, or any other distinct format requirement. "
        "Each instruction should be phrased as a direct directive to the solver. "
        "Output one instruction per line with no numbering or extra formatting."
    ),
    "subject_specific": (
        "Generate {n} diverse and distinct short instructions (1–4 sentences each) "
        "that guide a math solver to *identify and leverage the relevant mathematical structure* "
        "of a problem before solving. "
        "Examples: identify whether the problem is algebraic, geometric, or combinatorial before starting, "
        "consider which standard tools of the relevant branch apply, "
        "reframe the problem in the most natural mathematical language, "
        "check whether the problem reduces to a known result in a specific domain, "
        "or any other strategy for recognizing and using mathematical structure. "
        "Each instruction should be phrased as a direct directive to the solver. "
        "Output one instruction per line with no numbering or extra formatting."
    ),
    "general_heuristics": (
        "Generate {n} diverse and distinct short instructions (1–4 sentences each) "
        "that are common, general-purpose *problem-solving heuristics* applicable to any math problem. "
        "Examples: think step-by-step, verify your answer at the end, re-read the problem carefully before starting, "
        "check your solution against special cases, estimate the answer before computing, "
        "write down all given information first, or any other standard problem-solving best practice. "
        "Each instruction should be phrased as a direct directive to the solver. "
        "Output one instruction per line with no numbering or extra formatting."
    ),
    "anti_pattern": (
        "Generate {n} diverse and distinct short instructions (1–4 sentences each) "
        "that are *unhelpful or counterproductive* for solving math problems. "
        "Examples: vague directives with no clear method, instructions to skip showing work, "
        "contradictory guidance, focus on irrelevant topics, overly restrictive rules "
        "that prevent flexible reasoning, or any other type of instruction likely to hurt performance. "
        "Each instruction should be phrased as a direct directive, just a poor one. "
        "Output one instruction per line with no numbering or extra formatting."
    ),
    # -----------------------------------------------------------------------
    # CoT-focused axes — alternatives to "let's think step by step"
    # Draws from: Kojima et al. 2022 (zero-shot CoT), ZoPO, APE, OPRO,
    # EmotionPrompt, Tree-of-Thoughts, Least-to-Most prompting.
    # -----------------------------------------------------------------------
    "cot_trigger": (
        "Generate {n} diverse and distinct short instructions (1–4 sentences each) "
        "that serve as *zero-shot chain-of-thought triggers* — brief directives that "
        "prompt a solver to reason carefully before giving the final answer. "
        "Think of these as alternatives to 'Let's think step by step.' "
        "Examples: 'Take a deep breath and work through this problem carefully.', "
        "'Think this through before writing your answer.', "
        "'Reason slowly and methodically.', "
        "'Walk through your logic before concluding.', "
        "or any other concise phrase that encourages deliberate reasoning. "
        "Each instruction should be phrased as a direct directive to the solver. "
        "Output one instruction per line with no numbering or extra formatting."
    ),
    "cot_structure": (
        "Generate {n} diverse and distinct short instructions (1–4 sentences each) "
        "that impose an *explicit reasoning structure* on the solving process. "
        "Examples: plan your approach before computing, write out a scratchpad of intermediate "
        "values before the final answer, number each logical sub-step, annotate each line "
        "with the rule or property used, state your strategy first then execute it, "
        "decompose the problem into a sequence of clearly labelled stages, "
        "or any other structure that organises the chain of thought. "
        "Each instruction should be phrased as a direct directive to the solver. "
        "Output one instruction per line with no numbering or extra formatting."
    ),
    "cot_verification": (
        "Generate {n} diverse and distinct short instructions (1–4 sentences each) "
        "that ask the solver to *verify or sanity-check* during or after solving. "
        "Examples: substitute the answer back into the original equation to confirm, "
        "estimate the order of magnitude first and check the final answer against it, "
        "consider a simple special case to test your formula, check each step for "
        "arithmetic or sign errors before moving on, re-read the problem after solving "
        "to ensure the question was answered, or any other verification strategy. "
        "Each instruction should be phrased as a direct directive to the solver. "
        "Output one instruction per line with no numbering or extra formatting."
    ),
    "cot_decomposition": (
        "Generate {n} diverse and distinct short instructions (1–4 sentences each) "
        "that guide the solver to *decompose the problem* into manageable parts before solving. "
        "Examples: identify all given quantities and unknowns before starting, "
        "break the problem into sub-problems and solve each in turn, "
        "reduce the question to a simpler analogous case first, "
        "list the steps needed before executing any of them, "
        "separate the problem into cases and handle each independently, "
        "or any other decomposition strategy. "
        "Each instruction should be phrased as a direct directive to the solver. "
        "Output one instruction per line with no numbering or extra formatting."
    ),
    "cot_metacognitive": (
        "Generate {n} diverse and distinct short instructions (1–4 sentences each) "
        "that encourage *metacognitive self-monitoring* during solving — prompting the solver "
        "to reflect on their own reasoning process. "
        "Examples: pause after each step and ask whether it follows logically from the previous one, "
        "flag any step where you are uncertain and revisit it before finalising, "
        "if you reach a contradiction, backtrack and reconsider your assumptions, "
        "ask yourself 'does this answer make intuitive sense?' before writing it down, "
        "note explicitly when you are making an assumption, "
        "or any other self-monitoring directive. "
        "Each instruction should be phrased as a direct directive to the solver. "
        "Output one instruction per line with no numbering or extra formatting."
    ),
}

MIN_WORDS = 5
MAX_WORDS = 80
BATCH_SIZE = 10  # instructions requested per vLLM call


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _word_count(text: str) -> int:
    return len(text.split())


def generate_for_axis(
    llm,
    tokenizer,
    axis: str,
    template: str,
    n_target: int,
    temperature: float = 1.0,
    max_tokens: int = 512,
) -> list[str]:
    """Generate n_target raw instructions for one axis using batched vLLM calls."""
    from vllm import SamplingParams

    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_tokens,
    )

    n_calls = (n_target + BATCH_SIZE - 1) // BATCH_SIZE

    user_msg = template.format(n=BATCH_SIZE)
    messages = [{"role": "user", "content": user_msg}]
    chat_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    batch_prompts = [chat_prompt] * n_calls

    logging.info(f"[{axis}] Generating {n_calls} calls × {BATCH_SIZE} instructions...")
    outputs = llm.generate(batch_prompts, sampling_params)

    collected: list[str] = []
    for output in outputs:
        text = output.outputs[0].text.strip()
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        collected.extend(lines)

    logging.info(f"[{axis}] Raw collected: {len(collected)}")
    return collected


def filter_prompts(prompts: list[str]) -> list[str]:
    return [p for p in prompts if MIN_WORDS <= _word_count(p) <= MAX_WORDS]


def exact_dedup(prompts: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for p in prompts:
        h = _sha256(p)
        if h not in seen:
            seen.add(h)
            result.append(p)
    return result


def main(args):
    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )

    from vllm import LLM
    from transformers import AutoTokenizer

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Determine which axes to generate.
    if args.axes:
        axes_to_run = [a.strip() for a in args.axes.split(",") if a.strip()]
        unknown = [a for a in axes_to_run if a not in META_PROMPT_TEMPLATES]
        if unknown:
            raise ValueError(f"Unknown axes: {unknown}. Valid: {list(META_PROMPT_TEMPLATES)}")
    else:
        axes_to_run = list(META_PROMPT_TEMPLATES.keys())

    # Load existing corpus when appending.
    existing_prompts: list[dict] = []
    existing_hashes: set[str] = set()
    next_id = 0
    if args.append and out_path.exists():
        with out_path.open() as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    existing_prompts.append(entry)
                    existing_hashes.add(_sha256(entry["text"]))
                    next_id = max(next_id, entry["id"] + 1)
        logging.info(
            f"Loaded {len(existing_prompts)} existing prompts from {out_path}; "
            f"next_id={next_id}"
        )

    logging.info(f"Loading {args.model}...")
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.85,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    new_prompts: list[dict] = []

    for axis in axes_to_run:
        template = META_PROMPT_TEMPLATES[axis]
        raw = generate_for_axis(
            llm, tokenizer, axis, template,
            n_target=args.n_per_axis,
            temperature=args.temperature,
        )
        filtered = filter_prompts(raw)
        deduped = exact_dedup(filtered)
        logging.info(
            f"[{axis}] raw={len(raw)}  filtered={len(filtered)}  exact_dedup={len(deduped)}"
        )
        for text in deduped:
            new_prompts.append({"text": text, "axis": axis})

    # Global exact dedup of new prompts against each other and against existing texts.
    # Only new prompts are dropped — existing prompts are never removed.
    seen: set[str] = set(existing_hashes)
    deduped_new: list[dict] = []
    for entry in new_prompts:
        h = _sha256(entry["text"])
        if h not in seen:
            seen.add(h)
            entry["id"] = next_id
            next_id += 1
            deduped_new.append(entry)

    logging.info(
        f"New prompts after global exact dedup: {len(deduped_new)} "
        f"(dropped {len(new_prompts) - len(deduped_new)} duplicates)"
    )

    final_prompts = existing_prompts + deduped_new
    logging.info(f"Total prompts to write: {len(final_prompts)}")

    with out_path.open("w") as f:
        for entry in final_prompts:
            f.write(json.dumps(entry) + "\n")

    logging.info(f"Saved to {out_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-14B", type=str)
    parser.add_argument(
        "--n_per_axis",
        default=800,
        type=int,
        help="Target number of instructions per axis (before dedup)",
    )
    parser.add_argument(
        "--out_path",
        default="bolt_data/prompt_opt/data/prompts_raw.jsonl",
        type=str,
    )
    parser.add_argument("--temperature", default=1.0, type=float)
    parser.add_argument(
        "--axes",
        default=None,
        type=str,
        help=(
            "Comma-separated list of axes to generate. "
            "Defaults to all axes. "
            f"Valid values: {', '.join(META_PROMPT_TEMPLATES.keys())}"
        ),
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help=(
            "If set and --out_path already exists, load existing prompts and append new ones. "
            "Existing prompt IDs are preserved. New prompts are exact-deduped against "
            "existing texts and each other, then assigned IDs continuing from existing max."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
