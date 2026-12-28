
import numpy as np
import torch

from ..common.sampling import sobol_product_simplex
from .neural import NeuralOptimizer



class RandomOptimizer(NeuralOptimizer):
    """
    Use FeatureNet to model, randomly get next point to query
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
        sampler: str = "uniform",
        simplex_blocks: list = None,
        rng: np.random.Generator = None,
    ):
        """Initialize a random candidate sampler over the search space.

        Args:
            init_x (array-like): (N, D) initial input configurations
            init_y (array-like): (N,) or (N, M) initial objective values
            cat_indices (list, optional): List of categorical index wrt to x dims
            cat_nums (list, optional): List of corresponding number of categories
            int_indices: indices of dimensions that are integers
            int_feats: list of list, which represents corresponding valid
                integers for each feature
            n_output: number of objective outputs
            verbose: whether to log sampling details
            sampler: "uniform" draws i.i.d. candidates from the bounds and
                filters them by the constraint. "random_sobol" draws
                space-filling candidates directly on a product of simplices,
                which needs no rejection and lands exactly on the constraint.
            simplex_blocks: components per simplex, e.g. [3, 3]. Required by,
                and only used by, the "random_sobol" sampler.
            rng: RNG for the Sobol sequence, only used by "random_sobol".

        """

        if sampler not in ("uniform", "random_sobol"):
            raise ValueError(f"Unknown sampler {sampler}")

        if sampler == "random_sobol":
            if simplex_blocks is None:
                raise ValueError("random_sobol sampler needs simplex_blocks")

            if sum(simplex_blocks) != len(bounds):
                raise ValueError(
                    f"simplex_blocks {simplex_blocks} sum to "
                    f"{sum(simplex_blocks)}, expected {len(bounds)} dims"
                )

        self.sampler = sampler
        self.simplex_blocks = simplex_blocks
        self.rng = rng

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

    
    def _get_next_query(self, return_model: bool = False, n_query: int = 1):

        # candidates are drawn at random and filtered by the constraint, which
        # only needs proc_X_to_feat_X (a fixed one-hot encode), so skip fitting
        model = self.train_model(steps=0, val_x=self.val_x, val_y=self.val_y)

        if self.sampler == "random_sobol":
            # already on the simplex, so no rejection and no constraint filter
            cands = torch.tensor(
                sobol_product_simplex(self.simplex_blocks, n_query, rng=self.rng),
                dtype=self.x.dtype,
            )

            if return_model:
                return cands, None, model
            else:
                return cands, None

        # max uncertain
        # random select extra and filter
        cands = []

        while len(cands) < n_query:
            xs = torch.rand((n_query - len(cands), self.x.shape[1]))
            xs = self.bounds[:, 0] + (self.bounds[:, 1] - self.bounds[:, 0]) * xs

            # round categorical
            for i in model.cat_indices:
                xs[:, i] = torch.round(xs[:, i])
                
            if self.constraint_func is not None:
                feat_xs = model.proc_X_to_feat_X(xs)
                to_accept = [self.constraint_func(feat_x[None, :]) < self.constraint_thres for feat_x in feat_xs]
                cands += xs[to_accept, :]
            else:
                cands += xs
        
        cands = torch.vstack(cands)

        if return_model:
            return cands, None, model
        else:
            return cands, None
