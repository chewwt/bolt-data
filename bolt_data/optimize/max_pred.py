
import numpy as np
from rich.console import Console
from scipy.stats import qmc
import torch

from .neural import (
    NeuralOptimizer,
    FeatureNet,
    cal_discrete_penalties,
    is_valid_best_x,
    is_diff_from_other,
    torch_tensor_to_print_str,
)


class MaxOptimizer(NeuralOptimizer):
    """
    Use FeatureNet to model, select next point by maximizing the predicted score.
    Diversity penalties reduce duplicated selections.
    """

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
        num_restarts: int = 300,
        opt_steps: int = 500,
        train_steps: int = 1000,
    ):
        super().__init__(
            init_x,
            init_y,
            bounds,
            cat_indices=cat_indices,
            cat_nums=cat_nums,
            int_indices=int_indices,
            int_feats=int_feats,
            n_output=n_output,
            verbose=verbose,
        )

        # acquisition budget: LHS restarts and gradient steps per restart
        self.num_restarts = num_restarts
        self.opt_steps = opt_steps
        # surrogate training steps before each ask
        self.train_steps = train_steps

    def _get_next_query(self, return_model: bool = False, n_query: int = 1):

        model = self.train_model(
            steps=self.train_steps, val_x=self.val_x, val_y=self.val_y
        )

        cand, val = optimize_feat_net_max(
            model,
            self.bounds,
            int_indices=self.int_indices,
            int_feats=self.int_feats,
            num_restarts=self.num_restarts,
            steps=self.opt_steps,
            n_query=n_query,
            min_diff_btw_query=0.3,
            prev_xs=self.x,
            pen_close_thres=self.pen_close_thres,
            constraint_func=self.constraint_func,
            constraint_thres=self.constraint_thres,
        )

        if return_model:
            return cand, val, model
        else:
            return cand, val


def optimize_feat_net_max(
    model: FeatureNet,
    bounds: torch.Tensor,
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
):
    """Select points that maximize the surrogate model's predicted score.

    Args:
        model: Trained FeatureNet surrogate model.
        bounds: (D, 2) tensor of parameter bounds.
        int_indices: Indices of integer-valued dimensions.
        int_feats: Valid integer values per dimension.
        num_restarts: Number of random restarts for optimization.
        steps: Gradient steps per restart.
        n_query: Number of points to select.
        min_diff_btw_query: Minimum Euclidean distance between selected points.
        prev_xs: Previously observed points; used for diversity penalty.
        pen_close_thres: Threshold for the closeness penalty filter.
        constraint_func: Optional constraint function.
        constraint_thres: Constraint violation threshold.
        rng: Optional numpy RNG for reproducibility.
    """

    console = Console()

    if n_query > num_restarts:
        raise ValueError(
            f"num_restarts ({num_restarts}) must be more than n_query ({n_query})"
        )

    model.eval()

    if prev_xs is not None:
        prev_feat_xs = model.proc_X_to_feat_X(prev_xs)

    best_x = [None] * n_query
    best_feat_x = [None] * n_query
    best_val = np.array([-1e10] * n_query)

    sampler = qmc.LatinHypercube(d=bounds.shape[0], rng=rng)
    rand_xs = sampler.random(n=num_restarts)

    pen_constant = 10

    for r in range(num_restarts):
        x = torch.Tensor(rand_xs[r])[None, ...]
        x = bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * x

        for i, cat_num in zip(model.cat_indices, model.cat_nums):
            x[0, i] = torch.round(x[0, i]).item()

        feat_x = model.proc_X_to_feat_X(x)

        if torch.cuda.is_available():
            feat_x = feat_x.to("cuda")

        feat_x.requires_grad_(True)

        opt = torch.optim.AdamW([feat_x], lr=5e-4)

        new_i = None

        for s in range(steps):
            opt.zero_grad()

            pred = model.mlp(feat_x).mean()

            # discrete penalties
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

            # diversity penalty: discourage proximity to previously observed xs
            if prev_xs is not None:
                pen_close = 0.02 / (
                    torch.linalg.norm(
                        feat_x[:, :-1] - prev_feat_xs[:, :-1].to(feat_x.device),
                        dim=1,
                    ).min()
                    + 1e-6
                )
                pen = pen + pen_close
            else:
                pen_close = None

            if constraint_func is not None:
                pen_con = constraint_func(feat_x)
            else:
                pen_con = 0

            # maximise predicted score
            val = -pred + pen + pen_con

            val.backward()
            opt.step()

            with torch.no_grad():
                feat_x.clamp_(0, 1)

            pred_detach = pred.detach().cpu().item()

            if penalties is None:
                console.print(
                    f"[bold green]Sample {r} Step {s + 1}[/] Pred: {pred_detach:.5f} feat_x: {torch_tensor_to_print_str(feat_x)} pen_close: {pen_close:.5f} con: {pen_con:.5f}         ",
                    end="\r",
                )
            else:
                console.print(
                    f"[bold green]Sample {r} Step {s + 1}[/] Pred: {pred_detach:.5f} feat_x: {torch_tensor_to_print_str(feat_x)} pen: {pen.detach().cpu().item():.5f} {torch_tensor_to_print_str(torch.stack(penalties))} {pen_close:.5f} con: {pen_con:.5f}        ",
                    end="\r",
                )

            feat_x_detach = feat_x.detach().clone()
            if is_valid_best_x(
                model,
                pred_detach,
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
                    if is_diff_from_other(
                        feat_x_detach,
                        best_feat_x,
                        min_diff_btw_query=min_diff_btw_query,
                    ):
                        new_i = np.argmax(pred_detach - best_val)
                    else:
                        continue
                elif best_val[new_i] > pred_detach:
                    continue

                best_val[new_i] = pred_detach
                best_feat_x[new_i] = feat_x_detach
                best_x[new_i] = model.proc_feat_X_to_X(best_feat_x[new_i])

                console.print(
                    f"\n[bold blue]Highest predicted score so far[/]", end="\n"
                )

        # final evaluation after SGD
        opt.zero_grad()
        pred = model.mlp(feat_x).mean()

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

        if prev_xs is not None:
            pen_close = 0.02 / (
                torch.linalg.norm(
                    feat_x[:, :-1] - prev_feat_xs[:, :-1].to(feat_x.device),
                    dim=1,
                ).min()
                + 1e-6
            )
            pen = pen + pen_close
        else:
            pen_close = None

        if constraint_func is not None:
            pen_con = constraint_func(feat_x)
        else:
            pen_con = 0

        pred_detach = pred.detach().cpu().item()

        if penalties is None:
            console.print(
                f"[bold green]Sample {r} Step final[/] Pred: {pred_detach:.5f} feat_x: {torch_tensor_to_print_str(feat_x)} pen_close: {pen_close:.5f} con: {pen_con:.5f}        ",
                end="\n",
            )
        else:
            console.print(
                f"[bold green]Sample {r} Step final[/] Pred: {pred_detach:.5f} feat_x: {torch_tensor_to_print_str(feat_x)} pen: {pen.detach().cpu().item():.5f} {torch_tensor_to_print_str(torch.stack(penalties))} {pen_close:.5f} con: {pen_con:.5f}",
                end="\n",
            )

        feat_x_detach = feat_x.detach().clone()
        if is_valid_best_x(
            model,
            pred_detach,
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
                if is_diff_from_other(
                    feat_x_detach,
                    best_feat_x,
                    min_diff_btw_query=min_diff_btw_query,
                ):
                    new_i = np.argmax(pred_detach - best_val)
                else:
                    continue
            elif best_val[new_i] > pred_detach:
                continue

            best_val[new_i] = pred_detach
            best_feat_x[new_i] = feat_x_detach
            best_x[new_i] = model.proc_feat_X_to_X(best_feat_x[new_i])

            console.print(f"[bold blue]Highest predicted score so far[/]", end="\n")

    filter_best_x = []
    filter_best_val = []
    for best_xi, best_vali in zip(best_x, best_val):
        if best_xi is None:
            continue

        console.print(
            f"[yellow]Selected[/] {torch_tensor_to_print_str(best_xi)} with pred score {best_vali:.5f}"
        )

        filter_best_x.append(best_xi)
        filter_best_val.append(float(best_vali))

    if len(filter_best_x) == 0:
        selected = torch.Tensor([])
    else:
        selected = torch.vstack(filter_best_x)

    return selected, filter_best_val
