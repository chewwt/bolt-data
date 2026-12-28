"""Append well-known curated prompts to prompts_raw.jsonl.

Only exact-text duplicates are skipped; no semantic/cosine filtering.
Prompts are tagged with axis="curated" so that embed_prompts.py can
bypass cosine dedup for them when called with --bypass_dedup_axis curated.

Run from repo root:
    python -m bolt_data.prompt_opt.add_curated_prompts \\
        --out_path bolt_data/prompt_opt/data/prompts_raw.jsonl

Sources: Kojima et al. 2022 (Zero-Shot CoT), Zhou et al. 2023 (APE),
Yang et al. 2023 (OPRO), Li et al. 2023 (EmotionPrompt), Fernando et al.
2023 (PromptBreeder), and other prompt-optimisation literature.
"""

import argparse
import json
import logging
from pathlib import Path

from rich.logging import RichHandler

# ---------------------------------------------------------------------------
# Curated prompts from the prompt-optimisation literature.
# Each entry: (text, source)
# ---------------------------------------------------------------------------

CURATED_PROMPTS: list[tuple[str, str]] = [
    # ---- Zero-Shot CoT (Kojima et al., 2022) --------------------------------
    ("Let's think step by step.", "Kojima et al. 2022"),

    # ---- APE — best prompt found (Zhou et al., 2023) -----------------------
    ("Let's work this out in a step by step way to be sure we have the right answer.", "APE Zhou et al. 2023"),

    # ---- OPRO (Yang et al., 2023) — top prompts from their appendix --------
    ("Take a deep breath and work through this problem step-by-step.", "OPRO Yang et al. 2023"),
    ("Break this down.", "OPRO Yang et al. 2023"),
    ("A little bit of arithmetic and a logical approach will help us quickly arrive at the solution to this problem.", "OPRO Yang et al. 2023"),
    ("Let’s combine our numerical command and clear thinking to quickly and accurately decipher the answer.", "OPRO Yang et al. 2023"),
    ("Let’s work through this problem step-by-step:", "OPRO Yang et al. 2023"),

    # ---- PromptBreeder (Fernando et al., 2023) — evolved prompts -----------
    ("SOLUTION:", "PromptBreeder Fernando et al. 2023"),

    # ---- ZOPO (Hu et al., 2024) -------------------
    ("Let’s find the solution by using the given information.", "ZOPO Hu et al. 2024"),
    
    # ---- INSTINCT (Lin et al. 2024) -------------------
    ("Let’s think about it.", "INSTINCT Lin et al. 2024"),

    # ---- InstructZero (Chen at al. 2023) -------------------
    ("Let’s use the instruction to solve the problem.", "InstructZero Chen at al. 2023"),

    # ---- Plan-and-Solve (Wang et al., 2023) --------------------------------
    ("Let's first understand the problem, extract relevant variables and their corresponding numerals, and make a complete plan. Then, let's carry out the plan, calculate intermediate variables (pay attention to correct numerical calculation and commonsense), solve the problem step by step, and show the answer.",
     "Plan-and-Solve+ Wang et al. 2023"),

]


def load_existing(path: Path) -> tuple[set[str], int]:
    """Return (existing_texts, next_id) from prompts_raw.jsonl."""
    texts: set[str] = set()
    next_id = 0
    if not path.exists():
        return texts, next_id
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                texts.add(obj["text"])
                next_id = max(next_id, obj["id"] + 1)
    return texts, next_id


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing_texts, next_id = load_existing(out_path)
    logging.info(
        f"Loaded {len(existing_texts)} existing texts from {out_path}; next_id={next_id}"
    )

    new_prompts = []
    skipped = 0
    for text, source in CURATED_PROMPTS:
        if text in existing_texts:
            logging.info(f"  [SKIP exact match] {text[:60]!r}")
            skipped += 1
        else:
            new_prompts.append({"text": text, "axis": "curated", "source": source, "id": next_id})
            existing_texts.add(text)
            next_id += 1

    if not new_prompts:
        logging.info("No new curated prompts to add (all were exact duplicates).")
        return

    with out_path.open("a") as f:
        for p in new_prompts:
            f.write(json.dumps(p) + "\n")

    logging.info(
        f"Appended {len(new_prompts)} curated prompts to {out_path} "
        f"(skipped {skipped} exact duplicates)."
    )
    logging.info(
        "Next step: run embed_prompts.py with --append --bypass_dedup_axis curated"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out_path",
        default="bolt_data/prompt_opt/data/prompts_raw.jsonl",
        help="Path to prompts_raw.jsonl (will be appended to).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
