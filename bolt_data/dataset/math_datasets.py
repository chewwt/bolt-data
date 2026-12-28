from datasets import load_dataset
from torch.utils.data import Dataset

from .preprocess import preprocess
from .prompts import get_math_prompts


class OpenMathInstruct2Dataset(Dataset):

    def __init__(
        self,
        tokenizer,
        split: str = "train_1M",
        rng=None,
        final_answer_only=False,
    ):
        self.tokenizer = tokenizer
        self.ds = load_dataset("nvidia/OpenMathInstruct-2", split=split)
        self.rng = rng
        self.final_answer_only = final_answer_only

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        sample = self.ds[idx]
        # soln = f"$\\boxed{{{sample['expected_answer']}}}$" if self.final_answer_only else sample["generated_solution"]
        soln = (
            sample["expected_answer"]
            if self.final_answer_only
            else sample["generated_solution"]
        )

        if self.tokenizer.chat_template is None:

            prompt = get_math_prompts(
                sample["problem"],
                rng=self.rng,
                prompt_sol_header=True,
                final_answer_only=self.final_answer_only,
            )
        else:
            prompt = get_math_prompts(
                sample["problem"],
                rng=self.rng,
                final_answer_only=self.final_answer_only,
            )

        tokenized = preprocess(
            prompt,
            soln,
            self.tokenizer,
            system_message="You are a helpful math assistant.",
            gen_prefix="Final answer:\n",
            force_no_chat_template=(
                "Qwen3" in self.tokenizer.name_or_path and "Base" in self.tokenizer.name_or_path
            ),
        )

        return tokenized  # dict of input_ids, attention_mask, labels


# MATH 500 answer is /boxed{...}
