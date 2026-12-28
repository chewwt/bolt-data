import torch
from transformers.data.data_collator import pad_without_fast_tokenizer_warning
from typing import Any


class DataCollatorWithLabels:

    def __init__(
        self,
        tokenizer,
        padding: str = True,
        max_length: int = None,
        ignore_idx: int = -100,
        return_tensors: str = "pt",
    ):
        self.tokenizer = tokenizer
        self.padding = padding
        self.max_length = max_length
        self.ignore_idx = ignore_idx
        self.return_tensors = return_tensors

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        # remove labels first
        labels = []
        if len(features) > 0 and "labels" in features[0].keys():
            for f in features:
                labels.append(f["labels"])
                del f["labels"]

        batch = pad_without_fast_tokenizer_warning(
            self.tokenizer,
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=None,
            return_tensors=self.return_tensors,
        )

        if "input_ids" in batch and len(batch["input_ids"]) > 0 and len(labels) > 0:
            max_len = len(batch["input_ids"][0])
            for i in range(len(labels)):
                labels[i] = labels[i] + ([self.ignore_idx] * (max_len - len(labels[i])))

            batch["labels"] = labels


        if self.return_tensors == "pt" and "labels" in batch:
            batch["labels"] = torch.tensor(
                batch["labels"], dtype=batch["input_ids"].dtype
            )

        return batch
