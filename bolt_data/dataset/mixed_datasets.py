from datasets import load_dataset
import numpy as np
from torch.utils.data import Dataset

from .preprocess import preprocess


class MixedDataset(Dataset):
    """Data mixture dataset with information following, math, and code data
    """

    def __init__(
        self,
        tokenizer,
        if_prop: float,
        math_prop: float,
        code_prop: float,
        rng=None,
        total_samples=1e4,  # 10k samples
        verbose=True,
        truncate_len=None,
    ):
        # ensure sum to 1
        total_prop = if_prop + math_prop + code_prop
        if not abs(total_prop - 1.0) < 1e-5:
            raise ValueError(
                f"Proportions must sum to 1.0, got {total_prop:.5f}. "
                f"Normalize your proportions before passing them in."
            )
        
        if rng is None:
            rng = np.random.default_rng()

        self.rng = rng
        self.tokenizer = tokenizer
        self.verbose = verbose
        # None = the historical behaviour: nothing bounds sample length, because
        # the chat-template path silently ignores `preprocess`'s `max_len`. Set
        # via the run config's `max_seq_len` (see data_mixture/train_script.py).
        self.truncate_len = truncate_len

        self.proportions = {
            "tulu3_sft_if": if_prop,
            "tulu3_sft_math": math_prop,
            "tulu3_sft_code": code_prop
        }

        self.total_samples = int(total_samples)
        
        self.train_ds_counts = self.compute_dataset_counts(
            self.proportions, self.total_samples, rng
        )

        self.train_dss = self.assemble_dataset(self.train_ds_counts, rng)
        self.train_ds_cumsum = np.cumsum(list(self.train_ds_counts.values()))
        # note must use python > 3.7 cos assuming order is preserved

    def compute_dataset_counts(self, proportions: dict, total_samples: int, rng):
        # Allocate samples using the largest-remainder method to ensure the total
        # always equals `total_samples` exactly.
        floor_counts = {}
        remainders = {}

        for k, v in proportions.items():
            raw_count = total_samples * v
            floor_counts[k] = int(raw_count)
            remainders[k] = raw_count - floor_counts[k]

        # Distribute remaining samples by largest remainder
        shortfall = total_samples - sum(floor_counts.values())
        top_keys = sorted(remainders, key=lambda k: remainders[k], reverse=True)
        for k in top_keys[:shortfall]:
            floor_counts[k] += 1

        sample_counts = floor_counts

        if self.verbose:
            print(f"Sampling plan (total={total_samples}):")
            for ds_name, count in sample_counts.items():
                pct = 100 * count / total_samples
                print(f"  {ds_name:20s}: {count:6d} samples ({pct:.1f}%)")

        return sample_counts

    def assemble_dataset(self, ds_counts: dict, rng):
        # Spawn independent child rngs for each dataset
        child_rngs = rng.spawn(len(ds_counts))

        train_dss = []

        for i, (ds_name, n) in enumerate(ds_counts.items()):
            ds_rng = child_rngs[i]
            
            # load data
            train_ds = load_data(ds_name, hold_out=500)
            
            # check if valid, don't oversample
            if n > len(train_ds):
                raise ValueError(
                    f"Dataset '{ds_name}' requires {n} samples but only "
                    f"{len(train_ds)} are available. Reduce total_samples or "
                    f"adjust proportions."
                )

            indices = ds_rng.choice(len(train_ds), size=n, replace=False)
            train_dss.append(train_ds.select(indices))

        return train_dss
    
    def __len__(self):
        return sum(self.train_ds_counts.values())
    
    def __getitem__(self, idx):
        if idx < self.train_ds_cumsum[0]:
            ds_i = 0
            i = idx
        else:
            ds_i = np.where(idx >= np.array(self.train_ds_cumsum))[0].max().item() + 1
            i = idx - (self.train_ds_cumsum[ds_i - 1])

        try: 
            ds = self.train_dss[ds_i]

            sample = ds[i]
        except Exception as e:
            print(idx, list(self.train_ds_counts.keys())[ds_i], ds_i, i)
            raise e
 
        # tulu3 datasets are in message format already
        # split to feed into our own preprocess function
        prompt = sample["messages"][0]["content"]
        soln = sample["messages"][1]["content"]

        # tokenize
        tokenized = preprocess(
            prompt,
            soln,
            self.tokenizer,
            system_message="You are a helpful assistant.",
            # gen_prefix="Final answer:\n",
            truncate_len=self.truncate_len,
        )

        return tokenized 


def load_data(data_ds_name: str, data_cache_dir: str = None, hold_out: int = 0):
    # Load the dataset
    if data_ds_name == "tulu3_sft_if":
        ds = load_dataset(
            "allenai/tulu-3-sft-personas-instruction-following",
            cache_dir=data_cache_dir
        )
        train_ds = ds["train"]
    elif data_ds_name == "tulu3_sft_math":
        ds = load_dataset(
            "allenai/tulu-3-sft-personas-math", cache_dir=data_cache_dir
        )
        train_ds = ds["train"]
    elif data_ds_name == "tulu3_sft_code":
        ds = load_dataset(
            "allenai/tulu-3-sft-personas-code", cache_dir=data_cache_dir
        )
        train_ds = ds["train"]

    if hold_out > 0:
        # don't sample from last hold_out samples
        train_ds = train_ds.select(range(0, len(train_ds) - hold_out))

    return train_ds

