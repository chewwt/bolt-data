import matplotlib.pyplot as plt
import numpy as np
import re
from rich.console import Console
from scipy.stats import qmc
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from .opt import Optimizer


# device


def get_device():
    """Best available torch device: cuda, else mps, else cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_num_workers(n: int = 4):
    """DataLoader workers. macOS spawns processes, which is pure overhead for
    the small in-memory tensors used here (and occasionally hangs)."""
    return 0 if sys.platform == "darwin" else n


# feature net


def build_mlp_layers(
    input_dim: int,
    hidden_dim: int,
    n_output: int,
    n_layers: int = 2,
    add_dropout: bool = False,
    dropout_p: float = 0.3,
):
    """Build the surrogate MLP layer list.

    n_layers is the number of hidden Linear->LayerNorm->ReLU blocks. With
    n_layers=2 this reproduces the original hardcoded architecture exactly,
    including the positions dropout used to be inserted at (3 and 7).
    """
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")

    layers = []
    in_dim = input_dim
    for _ in range(n_layers):
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.ReLU())
        if add_dropout:
            layers.append(nn.Dropout(dropout_p))
        in_dim = hidden_dim

    layers.append(nn.Linear(hidden_dim, n_output))

    return layers


def one_hot_encode_cats(
    X: torch.Tensor,
    cat_indices: list,
    cat_nums: list,
    eps: float = 1e-2,
):
    """Replace categorical columns of X with (smoothed) one-hot blocks.

    eps keeps the encoding strictly positive so gradients can flow through it
    during acquisition optimization. cat_indices must be sorted ascending.
    """
    split_X = []
    start_i = 0
    for cat_i, cat_num in zip(cat_indices, cat_nums):

        if start_i != cat_i:
            # append non-cat Xs
            split_X.append(X[:, start_i:cat_i])

        # process cat Xs using one-hot (assume small no. of categories)
        one_hot = F.one_hot(X[:, cat_i].long(), num_classes=cat_num).float()
        one_hot = one_hot * (1 - eps) + eps / cat_num  # eps instead of 0 for grad
        split_X.append(one_hot)

        start_i = cat_i + 1

    # append last of non-cat Xs
    if start_i < X.shape[-1]:
        split_X.append(X[:, start_i:])

    return torch.cat(split_X, dim=1)


class FeatureNetWEmbeds(nn.Module):
    # to predict reward (eval score)
    # NOTE only can used with random optimizer cos dont need to invert feat_x back to x
    def __init__(
        self,
        dims,
        cat_indices: list = list(),
        cat_nums: list = list(),
        hidden_dim: int = 256,
        n_output: int = 1,
        add_dropout: bool = False,
        dropout_p: float = 0.3,
        n_layers: int = 2,
    ):
        super().__init__()

        # sort
        sort_inds = np.argsort(cat_indices)
        cat_indices = list(np.array(cat_indices)[sort_inds])
        cat_nums = list(np.array(cat_nums)[sort_inds])

        self.cat_indices = cat_indices
        self.cat_nums = cat_nums

        self.n_output = n_output
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim

        self.cat_embs = []
        self.total_n_cat = int(np.sum(cat_nums))

        for cat_n in cat_nums:
            # self.n_cat = n_cat
            # self.cat_embed =
            cat_embs = nn.Embedding(cat_n, cat_n)  # N categories → N-dim embedding
            self.cat_embs.append(cat_embs)
            # self.total_n_cat += cat_n
        self.cat_embs = nn.ModuleList(self.cat_embs)

        self.input_dim = dims - len(cat_indices) + self.total_n_cat

        self.mlp = nn.Sequential(
            *build_mlp_layers(
                self.input_dim,
                hidden_dim,
                n_output,
                n_layers=n_layers,
                add_dropout=add_dropout,
                dropout_p=dropout_p,
            )
        )

        self.total_param = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, X):
        # assemble input
        feat_X = self.proc_X_to_feat_X(X).to(X.device)

        return self.mlp(feat_X)

    def proc_X_to_feat_X(self, X: torch.Tensor, eps=1e-2):
        """Replace categorical columns with their learned embeddings.

        Args:
            X (torch.Tensor): (N, D) input tensor
            eps (float, optional): unused; kept for interface compatibility with FeatureNet. Defaults to 1e-2.

        Returns:
            torch.Tensor: (N, input_dim) embedded feature tensor
        """
        # assemble input into mlp

        # split the tensors
        split_X = []
        start_i = 0
        for i, (cat_i, cat_num) in enumerate(zip(self.cat_indices, self.cat_nums)):

            if start_i != cat_i:
                # append non-cat Xs
                split_X.append(X[:, start_i:cat_i])


            self.cat_embs[i].to(X.device)
            embed = self.cat_embs[i](X[:, cat_i].int())
            split_X.append(embed)

            start_i = cat_i + 1

        # append last of non-cat Xs
        if start_i < X.shape[-1]:
            split_X.append(X[:, start_i:])

        # input X
        feat_X = torch.cat(split_X, dim=1)

        return feat_X

    def proc_feat_X_to_X(self, feat_X: torch.Tensor):
        raise NotImplementedError()

    def get_pred_and_uncertainty(self, x):
        # X: (1, D) shape
        # by right should be 1 x at a time
        # x.requires_grad_(True)

        opt = torch.optim.AdamW(self.parameters(), lr=1e-3)

        # get gradient for uncertainty proxy
        opt.zero_grad()

        feat_x = self.proc_X_to_feat_X(x).to(x.device)
        # feat_x.requires_grad_(True)

        out = self.mlp(feat_x)
        # pred = out.mean()

        out.mean().backward()

        grad = torch.cat([p.grad.flatten() for p in self.parameters()])

        # uncertainty
        val = torch.sqrt(
            torch.sum(grad * grad / self.total_param)
        )  # negative for maximization

        return out.detach(), torch.tile(val, out.shape)


class FeatureNet(nn.Module):
    # to predict reward (eval score)
    def __init__(
        self,
        dims,
        cat_indices: list = list(),
        cat_nums: list = list(),
        hidden_dim: int = 256,
        n_output: int = 1,
        add_dropout: bool = False,
        dropout_p: float = 0.3,
        n_layers: int = 2,
    ):
        super().__init__()

        # sort
        sort_inds = np.argsort(cat_indices)
        cat_indices = list(np.array(cat_indices)[sort_inds])
        cat_nums = list(np.array(cat_nums)[sort_inds])

        self.cat_indices = cat_indices
        self.cat_nums = cat_nums

        self.n_output = n_output
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self.total_n_cat = int(np.sum(cat_nums))
        self.input_dim = dims - len(cat_indices) + self.total_n_cat

        self.mlp = nn.Sequential(
            *build_mlp_layers(
                self.input_dim,
                hidden_dim,
                n_output,
                n_layers=n_layers,
                add_dropout=add_dropout,
                dropout_p=dropout_p,
            )
        )

        self.total_param = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, X):
        # assemble input
        feat_X = self.proc_X_to_feat_X(X).to(X.device)

        return self.mlp(feat_X)

    def proc_X_to_feat_X(self, X: torch.Tensor, eps=1e-2):
        """Expand categorical columns into smoothed one-hot vectors.

        Args:
            X (torch.Tensor): (N, D) input tensor
            eps (float, optional): label smoothing applied to one-hot encodings. Defaults to 1e-2.

        Returns:
            torch.Tensor: (N, input_dim) feature tensor with one-hot encoded categoricals
        """
        # assemble input into mlp
        return one_hot_encode_cats(X, self.cat_indices, self.cat_nums, eps=eps)

    def proc_feat_X_to_X(self, feat_X: torch.Tensor):
        """Convert one-hot feature representation back to integer category indices.

        Args:
            feat_X (torch.Tensor): (N, D + onehot) tensor containing one-hot representation
                of categorical params

        Returns:
            torch.Tensor: (N, D) tensor with argmax category indices
        """

        split_X = []
        start_i = 0
        offset = 0

        for cat_i, cat_num in zip(self.cat_indices, self.cat_nums):

            if start_i + offset != cat_i + offset:
                # append non-cat Xs
                split_X.append(feat_X[:, (start_i + offset) : (cat_i + offset)])

            # recover category index from one hot encoding
            split_X.append(
                feat_X[:, (cat_i + offset) : (cat_i + offset + cat_num)].argmax(dim=-1)[
                    None, ...
                ]
            )

            start_i = cat_i
            offset += cat_num

        # append last of non-cat Xs
        if start_i + offset < feat_X.shape[-1]:
            split_X.append(feat_X[:, start_i + offset :])

        # back to original X
        X = torch.cat(split_X, dim=1)

        # print("pp", X.shape, [a.shape for a in split_X], start_i + offset, feat_X.shape)

        return X

    def get_pred_and_uncertainty(self, x):
        # X: (1, D) shape
        # by right should be 1 x at a time
        # x.requires_grad_(True)

        opt = torch.optim.AdamW(self.parameters(), lr=1e-3)

        # get gradient for uncertainty proxy
        opt.zero_grad()

        feat_x = self.proc_X_to_feat_X(x).to(x.device)
        # feat_x.requires_grad_(True)

        out = self.mlp(feat_x)
        # pred = out.mean()

        out.mean().backward()

        grad = torch.cat([p.grad.flatten() for p in self.parameters()])

        # uncertainty
        val = torch.sqrt(
            torch.sum(grad * grad / self.total_param)
        )  # negative for maximization

        return out.detach(), torch.tile(val, out.shape)


class NeuralOptimizer(Optimizer):

    def __init__(
        self,
        init_x,
        init_y,
        bounds,
        cat_indices: list = list(),
        cat_nums: list = list(),
        int_indices: list = list(),
        int_feats: list = list(),
        n_output: int = 1,
        verbose: bool = True,
    ):
        """Initialize a neural-surrogate optimizer using FeatureNet.

        Args:
            init_x (array-like): (N, D) initial input configurations
            init_y (array-like): (N,) or (N, M) initial objective values
            cat_indices (list, optional): List of categorical index wrt to x dims
            cat_nums (list, optional): List of corresponding number of categories
            int_indices: indices of dimensions that are integers
            int_feats: list of list, which represents corresponding valid
                integers for each feature
            n_output: number of objective outputs
            verbose: whether to log training and acquisition traces

        """
        super().__init__(init_x, init_y, bounds, verbose=verbose)

        # NOTE init_x should be normalized to (0, 1) if not categorical

        # self.feat_net = FeatureNet()
        self.cat_indices = cat_indices
        self.cat_nums = cat_nums

        self.int_indices = int_indices
        self.int_feats = int_feats

        self.n_output = n_output

        self.val_x = None
        self.val_y = None

        self.constraint_func = None
        self.constraint_thres = 0.0

        self.pen_close_thres = 0.03

        # print("VDDV", int_indices, int_bounds)

    def add_val_data(self, val_x: list, val_y: list):
        self.val_x = torch.Tensor(val_x)
        self.val_y = torch.Tensor(val_y)

        if len(self.val_y.shape) == 1:
            self.val_y = self.val_y[:, None]

    def add_constraint(self, constraint_func: callable, constraint_thres: float = 0.0):
        self.constraint_func = constraint_func
        self.constraint_thres = constraint_thres

    def _get_next_query(self, return_model: bool = False, n_query: int = 1):

        # train feature net each time cos not expensive
        model = self.train_model(steps=1000, val_x=self.val_x, val_y=self.val_y)

        # max uncertain
        cand, val = optimize_feat_net_uncertainty(
            model,
            self.bounds,
            int_indices=self.int_indices,
            int_feats=self.int_feats,
            num_restarts=300,
            steps=500,
            n_query=n_query,
            min_diff_btw_query=0.3,
            prev_xs=self.x,
            pen_close_thres=self.pen_close_thres,
            constraint_func=self.constraint_func,
            constraint_thres=self.constraint_thres,
            verbose=self.verbose,
            # TODO add rng?
        )

        if return_model:
            return cand, val, model
        else:
            return cand, val

    def train_model(
        self,
        steps: int = 50,
        val_x: torch.Tensor = None,
        val_y: torch.Tensor = None,
    ):
        model = train_model(
            self.x,
            self.y,
            cat_indices=self.cat_indices,
            cat_nums=self.cat_nums,
            n_output=self.n_output,
            val_x=val_x,
            val_y=val_y,
            steps=steps,
            model_name="FeatureNet",
            add_dropout=True,
        )

        return model


MODEL_CLASSES = {
    "FeatureNet": FeatureNet,
    "FeatureNetWEmbeds": FeatureNetWEmbeds,
}

# e.g. FeatureNet_L3_H512 -> 3 hidden blocks of width 512
_ARCH_SUFFIX_RE = re.compile(r"^(?P<base>.+?)_L(?P<n_layers>\d+)_H(?P<hidden_dim>\d+)$")


def parse_model_name(model_name: str, hidden_dim: int = 256):
    """Resolve a model_name into (class, n_layers, hidden_dim).

    Plain names ("FeatureNet") keep the historical 2x256 architecture. An
    optional _L{n}_H{d} suffix overrides depth and width, which lets callers
    select an architecture through the existing --model_name flag and keeps
    each variant's checkpoint filename distinct.
    """
    n_layers = 2

    m = _ARCH_SUFFIX_RE.match(model_name)
    if m:
        model_name = m.group("base")
        n_layers = int(m.group("n_layers"))
        hidden_dim = int(m.group("hidden_dim"))

    if model_name not in MODEL_CLASSES:
        raise ValueError(
            f"Unknown model {model_name}. "
            f"Expected one of {sorted(MODEL_CLASSES)}, optionally with an "
            f"_L<n_layers>_H<hidden_dim> suffix."
        )

    return MODEL_CLASSES[model_name], n_layers, hidden_dim


# Saved checkpoints are labelled with the observation count appended to the
# architecture, e.g. FeatureNet_L3_H512_run5931.
_RUN_SUFFIX_RE = re.compile(r"_run\d+$")


def parse_model_label(label: str, hidden_dim: int = 256):
    """parse_model_name, tolerant of the _run{N} suffix the eval scripts append.

    Callers often have only the file label (which names a checkpoint) rather than
    the architecture (which names a shape). Stripping the run suffix lets either
    one resolve to the same (class, n_layers, hidden_dim).
    """
    return parse_model_name(_RUN_SUFFIX_RE.sub("", label), hidden_dim=hidden_dim)


# Dataset
class MyDataset(Dataset):
    def __init__(self, Xs, ys):
        self.Xs = torch.Tensor(Xs)
        self.ys = torch.Tensor(ys)

    def __len__(self):
        return len(self.Xs)

    def __getitem__(self, idx):
        return self.Xs[idx, :], self.ys[idx]


def train_model(
    x: torch.Tensor,
    y: torch.Tensor,
    cat_indices: list = list(),
    cat_nums: list = list(),
    hidden_dim: int = 256,
    n_output: int = 1,
    val_x: torch.Tensor = None,
    val_y: torch.Tensor = None,
    steps: int = 1000,
    model_name: str = "FeatureNet",
    add_dropout: bool = False,
    dropout_p: float = 0.3,
    es_patience: int = 100,
    es_min_delta: float = 0.002,
    batch_size: int = 16,
    verbose: bool = False,
    lr_schedule: str = None,
    lr: float = 1e-4,
):
    console = Console()

    # scale/standardize y
    y_mean = y.mean(dim=0)
    y_std = y.std(dim=0)
    y_scaled = standardize_y(y, y_mean, y_std)

    # print("bef", self.y, self.y.flatten().mean(), self.y.flatten().std())
    # print("aft", y_scaled, y_scaled.flatten().mean(), y_scaled.flatten().std())
    if verbose:
        print("y mean and std", y_mean, y_std)

    # print(self.x.shape, self.x.shape[-1])
    model_cls, n_layers, hidden_dim = parse_model_name(model_name, hidden_dim)

    model = model_cls(
        x.shape[-1],
        cat_indices=cat_indices,
        cat_nums=cat_nums,
        hidden_dim=hidden_dim,
        n_output=n_output,
        add_dropout=add_dropout,
        dropout_p=dropout_p,
        n_layers=n_layers,
    )
    model.train()

    dev = get_device()

    model = model.to(dev)

    criterion = nn.MSELoss()  # Mean Squared Error loss for regression
    # 1e-4 is the production recipe: every shipped emulator was fit with it, so the
    # default keeps that behaviour byte for byte; other rates are opt-in.
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    # Constant LR is the production recipe; every shipped emulator was fit with it,
    # so the scheduler is opt-in and the default keeps that behaviour byte for byte.
    # "cosine" decays to ~0 over the full step budget, which lets the fit settle
    # below the SGD-noise floor a constant LR plateaus at.
    scheduler = None
    if lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    elif lr_schedule is not None:
        raise ValueError(f"unknown lr_schedule {lr_schedule!r} (expected None or 'cosine')")

    # train dataset
    dataset = MyDataset(x, y_scaled)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=get_num_workers()
    )

    best_model = None

    # prep val dataset
    if val_x is not None and val_y is not None:
        val_y_scaled = standardize_y(val_y, y_mean, y_std)
        # print("bef", val_y, val_y.flatten().mean(), val_y.flatten().std())
        # print("aft", val_y_scaled, val_y_scaled.flatten().mean(), val_y_scaled.flatten().std())

        val_dataset = MyDataset(val_x, val_y_scaled)
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=get_num_workers(),
        )

        # For early stopping
        patience = (
            es_patience  # No. of epochs with no improvement after which training stops
        )
        min_delta = es_min_delta  # min change to be considered as an improvement
        best_val_loss = np.inf  # init to inf
        steps_without_improvement = 0

        # to store best model (in memory)
        best_step = None
        best_model = None

    # train N steps
    step_i = 0
    for i in range(round(steps / len(dataloader))):
        model.train()
        running_loss = 0.0

        for batch_idx, (data, target) in enumerate(dataloader):

            if step_i > steps:
                break

            data = data.to(dev)
            target = target.to(dev)

            out = model(data)
            loss = criterion(out, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            loss = loss.detach().cpu().item()
            running_loss += loss

            if verbose:
                console.print(
                    f"[bold green]Epoch {i + 1} Batch {batch_idx}[/] Loss: {loss:.5f}",
                    end="\r",
                )

            step_i += 1

        # val loss
        if val_x is not None and val_y is not None:
            model.eval()
            running_val_loss = 0.0

            with torch.no_grad():
                for batch_idx, (data, target) in enumerate(val_dataloader):
                    data = data.to(dev)
                    target = target.to(dev)

                    out = model(data)
                    loss = criterion(out, target)

                    loss = loss.detach().cpu().item()
                    running_val_loss += loss

                    if verbose:
                        console.print(
                            f"[bold green]Epoch {i + 1} Batch {batch_idx}[/] Val Loss: {loss:.5f}",
                            end="\r",
                        )

            val_loss = running_val_loss / len(val_dataloader)

            console.print(
                f"[bold green]Epoch {i + 1}[/] Loss: {running_loss / len(dataloader):.5f} Val Loss: {val_loss:.5f}         ",
            )

            # TODO save best model too
            # early stopping check
            if val_loss < best_val_loss - min_delta:
                # track val loss best
                best_val_loss = val_loss
                steps_without_improvement = 0  # reset the counter

                best_step = i + 1
                best_model = {k: v.cpu() for k, v in model.state_dict().items()}
            else:
                # if no improvement, increment the counter
                steps_without_improvement += 1

            # If the counter exceeds patience, stop training
            if steps_without_improvement >= patience:
                console.print(f"[bold yellow]Early stopping at step {i + 1}[/]")
                break

        else:
            console.print(
                f"[bold green]Epoch {i + 1}[/] Loss: {running_loss / len(dataloader):.5f}          ",
            )

        if step_i > steps:
            console.print(f"Step {steps} reached.")
            break

    # load back best model
    if best_model is not None:
        console.print(f"[bold yellow]Loading back best model from step {best_step}[/]")
        model.load_state_dict({k: v.to(dev) for k, v in best_model.items()})

    return model


def optimize_feat_net_uncertainty(
    model: FeatureNet,
    bounds: list,
    int_indices: list = list(),
    int_feats: list = list(),
    num_restarts: int = 5,
    steps: int = 50,
    n_query: int = 1,
    min_diff_btw_query: float = 0.0,
    prev_xs: torch.Tensor = None,
    pen_close_thres: float = 0.03,
    constraint_func: callable = None,
    constraint_thres: float = 0.0,
    rng=None,
    verbose: bool = True,
):
    """Select candidate query points by maximizing gradient-norm uncertainty via multi-start SGD.

    Args:
        model (FeatureNet): trained neural surrogate model
        bounds (list): (D, 2) lower and upper bounds
        int_indices: indices of dimensions that are integers
        int_feats: list of list, which represents corresponding valid integers
        num_restarts (int, optional): number of random SGD restarts. Defaults to 5.
        steps (int, optional): number of SGD steps per restart. Defaults to 50.
        n_query (int, optional): number of candidate points to select. Defaults to 1.
        min_diff_btw_query (float, optional): Minimum euclidean distance
            between selected points. Defaults to 0.
        prev_xs (torch.Tensor): If provided, calculates a penalty for being
            too close to previously selected xs. Defaults to None
        constraint_func: optional callable returning constraint violation
        constraint_thres: constraint_func output must be <= constraint_thres
        rng: optional NumPy random generator for restart initialization
        verbose: print per-step acquisition traces. One line per restart per
            step, so num_restarts * steps lines -- off for quiet callers.
    """

    console = Console()

    if n_query > num_restarts:
        raise ValueError(
            f"num_restarts ({num_restarts}) must be more than n_query ({n_query})"
        )

    model.eval()

    if prev_xs is not None:
        prev_feat_xs = model.proc_X_to_feat_X(prev_xs)

    # best_x = None
    # best_val = -1e10
    best_x = [None] * n_query
    best_feat_x = [None] * n_query
    best_val = np.array([-1e10] * n_query)

    # preselect points using latin hypercube to evenly space points
    sampler = qmc.LatinHypercube(d=bounds.shape[0], rng=rng)
    rand_xs = sampler.random(n=num_restarts)

    # TODO random or select top 20 uncertain grid eval points? Might be slow tho.
    # Takes 30 min to eval all points on grid

    for r in range(num_restarts):
        # x = torch.rand(1, bounds.shape[0])
        x = torch.Tensor(rand_xs[r])[None, ...]
        x = bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * x

        # round categorical
        for i, cat_num in zip(model.cat_indices, model.cat_nums):
            x[0, i] = torch.round(x[0, i]).item()

        feat_x = model.proc_X_to_feat_X(x)

        feat_x = feat_x.to(next(model.parameters()).device)

        feat_x.requires_grad_(True)

        # to calculate gradient
        uncertainty_opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

        opt = torch.optim.AdamW([feat_x], lr=5e-4)

        # to track if current points has been selected before
        new_i = None

        # constant to multiply penalty by
        pen_constant = 10

        for s in range(steps):

            # get gradient for uncertainty proxy
            # cannot use model.get_uncertainty cos need gradients to flow
            uncertainty_opt.zero_grad()
            opt.zero_grad()

            # calculate grad first
            out = model.mlp(feat_x).mean()
            out.backward()

            grad = torch.cat([p.grad.flatten() for p in model.parameters()])
            grad.requires_grad_(True)

            # use grad for uncertainty
            uncer = torch.sqrt(torch.sum(grad * grad / model.total_param))

            # penalty for deviating from integer and categorical params
            if len(int_indices) > 0 or len(model.cat_indices) > 0:
                penalties = cal_discrete_penalties(
                    feat_x,
                    int_indices,
                    int_feats,
                    model.cat_indices,
                    model.cat_nums,
                    eps=0.05,
                    cat_margin=0.5,
                )

                pen = pen_constant * torch.stack(penalties).mean(dim=0)
            else:
                penalties = None
                pen = 0.0

            # penalty for being too close to previously selected points
            if prev_xs is not None:
                pen_close = 0.02 / (
                    torch.linalg.norm(
                        feat_x[:, :-1] - prev_feat_xs[:, :-1].to(feat_x.device), dim=1
                    ).min()
                    + 1e-6
                )
                pen += pen_close
            else:
                pen_close = None  # for printing

            # contraint
            if constraint_func is not None:
                pen_con = constraint_func(feat_x)
            else:
                pen_con = 0

            # loss value
            val = -uncer + pen + pen_con  # negative uncertainty for maximization

            val.backward()
            opt.step()

            # project back to clamp
            with torch.no_grad():
                # TODO don't hardcode
                feat_x.clamp_(
                    # bounds[0, :].to(feat_x.device),
                    # bounds[1, :].to(feat_x.device),
                    0,
                    1,
                )

            u_detach = uncer.detach().cpu().item()

            if verbose:
                if penalties is None:
                    console.print(
                        f"[bold green]Sample {r} Step {s + 1}[/] Uncertainty: {u_detach:.5f} feat_x: {torch_tensor_to_print_str(feat_x)} pen: {pen_close:.5f} con: {pen_con:.5f}         ",
                        end="\r",
                    )
                else:
                    console.print(
                        f"[bold green]Sample {r} Step {s + 1}[/] Uncertainty: {u_detach:.5f} feat_x: {torch_tensor_to_print_str(feat_x)} pen: {pen.detach().cpu().item():.5f} {torch_tensor_to_print_str(torch.stack(penalties))} {pen_close:.5f} con: {pen_con:.5f}        ",
                        end="\r",
                    )

            # keep feat_x with highest uncertainty
            # TODO keep only if the integer params are within some bounds?
            feat_x_detach = feat_x.detach().clone()
            if is_valid_best_x(
                model,
                u_detach,
                feat_x_detach,
                best_val,
                best_feat_x,
                int_indices=int_indices,
                int_feats=int_feats,
                eps=0.05,
                pen_close=pen_close,
                pen_close_thres=pen_close_thres,
                pen_con=pen_con,
                pen_con_thresh=constraint_thres,
            ):
                if new_i is None:
                    # not selected yet, select if distance from other selected
                    # points is large enough
                    if is_diff_from_other(
                        feat_x_detach,
                        best_feat_x,
                        min_diff_btw_query=min_diff_btw_query,
                    ):
                        new_i = np.argmax(u_detach - best_val)
                    else:
                        continue
                elif best_val[new_i] > u_detach:
                    # previous step of the same sample was better
                    continue

                best_val[new_i] = u_detach
                best_feat_x[new_i] = feat_x_detach
                best_x[new_i] = model.proc_feat_X_to_X(best_feat_x[new_i])

                if verbose:
                    console.print(f"\n[bold blue]Highest uncertainty so far[/]", end="\n")
            # else:
            #     console.print("\r")

        # get final value (TODO refactor)
        uncertainty_opt.zero_grad()
        out = model.mlp(feat_x).mean()
        out.backward()
        grad = torch.cat([p.grad.flatten() for p in model.parameters()])

        # uncertainty
        uncer = torch.sqrt(torch.sum(grad * grad / model.total_param))

        # penalty
        if len(int_indices) > 0 or len(model.cat_indices) > 0:
            penalties = cal_discrete_penalties(
                feat_x,
                int_indices,
                int_feats,
                model.cat_indices,
                model.cat_nums,
                eps=0.05,
                cat_margin=0.5,
            )

            pen = pen_constant * torch.stack(penalties).mean(dim=0)
        else:
            penalties = None
            pen = 0.0

        # penalty for being too close to previously selected points
        if prev_xs is not None:
            pen_close = 0.02 / (
                torch.linalg.norm(
                    feat_x[:, :-1] - prev_feat_xs[:, :-1].to(feat_x.device), dim=1
                ).min()
                + 1e-6
            )
            pen += pen_close
        else:
            pen_close = None  # for printing

        # contraint
        if constraint_func is not None:
            pen_con = constraint_func(feat_x)
        else:
            pen_con = 0

        # loss value
        val = -uncer + pen + pen_con

        u_detach = uncer.detach().cpu().item()

        if verbose:
            if penalties is None:
                console.print(
                    f"[bold green]Sample {r} Step {s + 1}[/] Uncertainty: {u_detach:.5f} feat_x: {torch_tensor_to_print_str(feat_x)} pen: {pen_close:.5f}  con: {pen_con:.5f}        ",
                    end="\n",
                )
            else:
                console.print(
                    f"[bold green]Sample {r} Step {s + 1}[/] Uncertainty: {u_detach:.5f} feat_x: {torch_tensor_to_print_str(feat_x)} pen: {pen.detach().cpu().item():.5f} {torch_tensor_to_print_str(torch.stack(penalties))} {pen_close:.5f}  con: {pen_con:.5f}",
                    end="\n",
                )

        # keep feat_x with highest uncertainty
        feat_x_detach = feat_x.detach().clone()
        if is_valid_best_x(
            model,
            u_detach,
            feat_x_detach,
            best_val,
            best_feat_x,
            int_indices=int_indices,
            int_feats=int_feats,
            eps=0.05,
            pen_close=pen_close,
            pen_close_thres=pen_close_thres,
            pen_con=pen_con,
            pen_con_thresh=constraint_thres,
        ):
            # TODO reselect new_i each time by check euclid dist to other selected points?

            # if u_detach > best_val:
            if new_i is None:
                # not selected yet, select if distance from other selected
                # points is large enough
                if is_diff_from_other(
                    feat_x_detach,
                    best_feat_x,
                    min_diff_btw_query=min_diff_btw_query,
                ):
                    new_i = np.argmax(u_detach - best_val)
                else:
                    continue
            elif best_val[new_i] > u_detach:
                # previous step of the same sample was better
                continue

            best_val[new_i] = u_detach
            best_feat_x[new_i] = feat_x_detach
            best_x[new_i] = model.proc_feat_X_to_X(best_feat_x[new_i])

            if verbose:
                console.print(f"[bold blue]Highest uncertainty so far[/]", end="\n")

    filter_best_x = []
    filter_best_val = []
    for best_xi, best_vali in zip(best_x, best_val):
        if best_xi is None:
            continue

        console.print(
            f"[yellow]Selected[/] {torch_tensor_to_print_str(best_xi)} with uncertainty {best_vali:.5f}"
        )

        filter_best_x.append(best_xi)
        filter_best_val.append(float(best_vali))

    if len(filter_best_x) == 0:
        # Every restart was rejected -- almost always the closeness penalty
        # (pen_close > pen_close_thres) firing on a densely sampled space, or
        # min_diff_btw_query being too large for the space's scale. Callers
        # write no configs when this happens, so say so loudly rather than
        # letting the pipeline go quiet with no explanation.
        console.print(
            f"[bold red]No candidates selected[/] out of {num_restarts} restarts: "
            f"every point was filtered out by pen_close_thres={pen_close_thres} / "
            f"min_diff_btw_query={min_diff_btw_query}. Nothing will be queued. "
            f"Raise pen_close_thres or lower min_diff_btw_query if this repeats."
        )
        selected = torch.Tensor([])
    else:
        selected = torch.vstack(filter_best_x)
    return selected, filter_best_val


def remove_dropout(model: FeatureNet):
    """Remove dropout layers before saving"""
    model.eval()

    layers_wo_dropout = [
        layer for layer in model.mlp if not isinstance(layer, nn.Dropout)
    ]

    model.mlp = nn.Sequential(*layers_wo_dropout)

    return model


# checks


def is_valid_best_x(
    model: FeatureNet,
    curr_val: float,
    curr_feat_x: torch.Tensor,
    best_val: list,
    best_feat_xs: list[torch.Tensor],
    int_indices: list = list(),
    int_feats: list = list(),
    eps: float = 0.05,
    cat_margin: float = 0.5,
    pen_close: float = None,
    pen_close_thres: float = 0.03,
    pen_con: float = None,
    pen_con_thresh: float = 0.0,
):
    """

    curr_feat_x: (1, D)

    best_feat_xs: list of N tensors, may have None if not selected yet

    int_feats (D, ) list of list of valid integers
    """

    # account for integer indices and categorical indices.
    # only replace best if within +- eps of an integer var (after normalization)
    # one hot categorical representations must be >0.5 the next highest one

    # fast return if value is worse
    if np.all(curr_val <= np.array(best_val)):
        return False

    # check if violates constraint threshold
    if pen_con is not None and pen_con > pen_con_thresh:
        return False

    # check if violates close-ness penalty threshold
    if pen_close is not None and pen_close > pen_close_thres:
        return False

    # no need integer check if no integer indices
    if len(int_indices) == 0 and len(model.cat_indices) == 0:
        return True

    # check categorical one hots
    offset = 0

    for cat_i, cat_n in zip(model.cat_indices, model.cat_nums):
        one_hot = curr_feat_x[0, cat_i + offset : cat_i + offset + cat_n]

        top2 = torch.topk(one_hot, 2).values  # largest two values
        max_val = top2[0]
        second_max = top2[1]
        # print("FSF", one_hot, max_val, second_max)

        # want a 0.5 margin
        if (max_val - second_max) < cat_margin:
            return False

        offset += cat_n

    # check integers
    # invalid if value is too far from normalized integers
    curr_x = model.proc_feat_X_to_X(curr_feat_x)

    for int_i, int_feat in zip(int_indices, int_feats):

        # normalize
        int_feats_i = torch.Tensor(int_feat)
        valids = (int_feats_i - int_feats_i.min()) / (
            int_feats_i.max() - int_feats_i.min()
        )

        diff = (valids - curr_x[0, int_i].detach().cpu()).abs()

        # too far from all valid values
        if (diff > eps).all():
            return False

    return True


def is_diff_from_other(
    curr_feat_x: torch.Tensor,
    best_feat_xs: list[torch.Tensor],
    min_diff_btw_query: float = 0.0,
    ignore_i: int = None,
):
    """Check if distance from other selected points is large enough. For more
    diverse selection

    Args:
        curr_feat_x (torch.Tensor): candidate point in feature space to test against selected points
        best_feat_xs (list[torch.Tensor]): list of N tensors, may have None if
            not selected yet
        min_diff_btw_query (float, optional): Minimum euclidean distance
            between selected points. Defaults to 0.
        ignore_i (int, optional): index in best_feat_xs to ignore if
            applicable. Use when doing SGD on the same sample. Default to None.
    """

    # fast return if no min distance
    if min_diff_btw_query == 0.0:
        return True

    # check distance to selected points
    for i, x in enumerate(best_feat_xs):
        if x is None or (ignore_i is not None and ignore_i == i):
            continue

        dist = torch.linalg.norm(x - curr_feat_x)

        if dist < min_diff_btw_query:
            return False

    return True


def cal_discrete_penalties(
    feat_x: torch.Tensor,
    int_indices,
    int_feats,
    cat_indices,
    cat_nums,
    eps: float = 0.05,
    cat_margin: float = 0.5,
):
    """Calculate penalty for straying from "safe" (integer & categorical
    indices) regions


    """

    # no loss if no integer or categorical features
    if len(int_indices) == 0 and len(cat_indices) == 0:
        return 0.0

    penalties = []

    # check categorical one hots
    offset = 0
    inds = np.argsort(cat_indices)
    cat_indices_sort = np.array(cat_indices)[inds]
    cat_nums_sort = np.array(cat_nums)[inds]

    for cat_i, cat_n in zip(cat_indices_sort, cat_nums_sort):
        one_hot = feat_x[0, cat_i + offset : cat_i + offset + cat_n]

        top2 = torch.topk(one_hot, 2).values  # largest two values
        max_val = top2[0]
        second_max = top2[1]

        # loss penalty from having too small margins in cat params
        # small penalty if within but close to margin
        penalties.append(
            torch.clamp_min(
                (cat_margin + 0.8 * cat_margin) - (max_val - second_max),
                min=0.0,
            )
            ** 2
        )

        offset += cat_n

    # check integer features
    inds = np.argsort(int_indices)
    int_indices_sort = np.array(int_indices)[inds]
    int_feats_sort = [int_feats[i] for i in inds]

    for int_i, int_feat in zip(int_indices_sort, int_feats_sort):
        offset = 0

        # check for offset
        for cat_i, cat_n in zip(cat_indices_sort, cat_nums_sort):
            if cat_i < int_i:
                # TODO not checked cos all int params before cat params now
                offset += cat_n - 1
            else:
                # cos is sorted
                break

        # calculate difference from a valid integer feature
        valids = torch.Tensor(
            (int_feat - np.min(int_feat)) / (np.max(int_feat) - np.min(int_feat))
        ).to(feat_x.device)

        diff = (valids - feat_x[0, int_i + offset]).abs().min()

        # penalize if far from valid integer features
        # small penalty if diff within  but close to eps
        penalties.append(torch.clamp_min(diff - (eps - 0.8 * eps), min=0.0) ** 2)

    return penalties


# x/y processing


def standardize_y(y: torch.Tensor, y_mean: float, y_std: float):
    return (y - y_mean) / y_std


def unstandardize_y(y: torch.Tensor, y_mean: float, y_std: float):
    return (y * y_std) + y_mean


# TODO refactor?
# put somewhere better
def torch_tensor_to_print_str(tensor: torch.Tensor):
    # reshape(-1), not squeeze(): a single-element tensor squeezes to 0-d, which cannot be iterated
    return f"[{', '.join(f'{x:.3f}' for x in tensor.detach().cpu().reshape(-1))}]"
