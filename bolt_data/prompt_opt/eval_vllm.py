"""Eval runner for prompt_opt.

Polls comms/ for configs written by function_learner.py, runs minerva_math500
(non-thinking mode) for each instruction, and appends results to
results.jsonl.

Mirrors the structure of data_mixture/eval_vllm.py but coordinates via the
comms/ file-based handshake rather than WandB (no training artifacts).

Run from repo root alongside function_learner.py:
    python -m bolt_data.prompt_opt.eval_vllm \\
        --save_path bolt_data/prompt_opt/out_qwen14b_0shot \\
        --model     Qwen/Qwen3-14B \\
        --num_fewshot 0   # zero-shot, as in the released dataset (default is 4)
"""

import argparse
import json
import logging
import numpy as np
import os
from pathlib import Path
from time import sleep

import lm_eval
from lm_eval.models.huggingface import HFLM
from rich.logging import RichHandler


SAVE_PATH = "bolt_data/prompt_opt/out_qwen14b"

MATH500_TASK = "minerva_math500"
MATH500_METRIC = "math_verify,none"
MATH500_NUM_FEWSHOT_DEFAULT = 4
NO_THINK_SUFFIX = " /no_think"  # Qwen3 non-thinking directive


def main(args):
    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler()],
    )

    comms_path = Path(args.save_path) / "comms"
    comms_path.mkdir(parents=True, exist_ok=True)

    results_path = Path(args.save_path) / "results.jsonl"

    logging.info(f"Loading model {args.model}...")
    lm_obj = HFLM(
        pretrained=args.model,
        dtype="bfloat16",
        batch_size=args.batch_size,
    )
    logging.info("Model loaded. Polling comms/...")

    while True:
        eval_pending(comms_path, lm_obj, results_path, num_fewshot=args.num_fewshot)

        if args.dont_loop:
            break

        sleep(10)


def eval_pending(comms_path: Path, lm_obj: HFLM, results_path: Path, num_fewshot: int = MATH500_NUM_FEWSHOT_DEFAULT):
    """Process all pending configs in comms/ (one pass)."""
    pending = _collect_pending(comms_path)

    if not pending:
        return

    logging.info(f"Collected {len(pending)} pending config(s)")

    for config_path, config_dict in pending:
        lock_path = config_path.parent / f"{config_path.stem}.lock"

        # Skip if config file no longer exists (e.g. claimed by another process)
        if not config_path.exists():
            continue

        # Atomically claim this config with an exclusive lock file
        try:
            with open(lock_path, "x"):
                pass
        except FileExistsError:
            continue

        try:
            run_name = config_dict["params"]["run_name"]
            instruction = config_dict["instruction"]
            x = config_dict["x"]  # embedding vector (bo_dim,) stored as list
            prompt_idx = config_dict["prompt_idx"]

            logging.info(
                f"[{run_name}] Evaluating prompt_idx={prompt_idx}  "
                f"instruction={instruction!r}"
            )

            eval_results, score = _eval_math500(instruction, lm_obj, num_fewshot=num_fewshot)

            with results_path.open("a") as f:
                f.write(
                    json.dumps({
                        "run_name": run_name,
                        "prompt_idx": prompt_idx,
                        "instruction": instruction,
                        "x": x,
                        "score": score,
                    }) + "\n"
                )

            # Save full lm_eval results JSON
            eval_results_dir = results_path.parent / "eval_results"
            eval_results_dir.mkdir(exist_ok=True)
            result_file = eval_results_dir / f"{run_name}_prompt{prompt_idx}.json"
            with result_file.open("w") as f:
                json.dump(eval_results, f, indent=2, default=_handle_non_serializable)

            logging.info(f"[{run_name}] score={score:.4f}  → results.jsonl")

            # only unlink config if eval successfully
            config_path.unlink(missing_ok=True)

        except Exception as e:
            logging.warning(f"Error processing {config_path.name}: {e}")

        finally:
            lock_path.unlink(missing_ok=True)


def _eval_math500(instruction: str, lm_obj: HFLM, num_fewshot: int = MATH500_NUM_FEWSHOT_DEFAULT) -> tuple[dict, float]:
    """Run minerva_math500 with the instruction as the system prompt."""
    results = lm_eval.simple_evaluate(
        model=lm_obj,
        tasks=[MATH500_TASK],
        num_fewshot=num_fewshot,
        apply_chat_template=True,
        system_instruction=f"{instruction}{NO_THINK_SUFFIX}",
        log_samples=True,
        gen_kwargs={"max_gen_toks": 1024, "until": []}
    )
    score = float(results["results"][MATH500_TASK][MATH500_METRIC])
    return results, score


def _collect_pending(comms_path: Path) -> list[tuple[Path, dict]]:
    """Load all pending JSON configs from comms/ in one scan (no locking)."""
    pending = []

    for p in os.scandir(str(comms_path)):
        config_path = Path(p)

        if config_path.suffix != ".json":
            continue

        lock_path = config_path.parent / f"{config_path.stem}.lock"
        if lock_path.exists():
            continue

        try:
            with config_path.open() as f:
                config_dict = json.load(f)
            pending.append((config_path, config_dict))
        except Exception as e:
            logging.warning(f"Could not load {config_path}: {e}. Skipping.")

    return pending


def _handle_non_serializable(o):
    if isinstance(o, (np.int64, np.int32)):
        return int(o)
    elif isinstance(o, set):
        return list(o)
    else:
        return str(o)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_path", default=SAVE_PATH, type=str)
    parser.add_argument("--model", default="Qwen/Qwen3-14B", type=str)
    parser.add_argument("--batch_size", default=8, type=int)
    parser.add_argument("--dont_loop", action="store_true")
    parser.add_argument("--num_fewshot", default=MATH500_NUM_FEWSHOT_DEFAULT, type=int,
                        help="Number of few-shot examples (default: 4; use 0 for zero-shot)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
