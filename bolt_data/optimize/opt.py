import torch


class Optimizer:

    def __init__(
        self, init_x: list, init_y: list, bounds: list, verbose: bool = True, *args, **kwargs
    ):
        """Initialize optimizer state with initial observations and bounds.

        Args:
            init_x (list): (N, D) initial input configurations
            init_y (list): (N,) or (N, M) initial objective values
            bounds (list): (D, 2) array of lower and upper bounds
        """
        self.x = torch.Tensor(init_x)
        self.y = torch.Tensor(init_y)
                              
        if len(self.y.shape) == 1:
            self.y = self.y[:, None]

        self.dims = self.x.shape[1]

        self.bounds = torch.Tensor(bounds)

        self.verbose = verbose

    def get_next_query(
        self,
        new_x=None,
        new_y=None,
        return_model: bool = False,
        n_query: int = 1,
    ):
        """Optionally append new observations and propose the next query point(s).

        Args:
            new_x (array-like, optional): new input point(s) to append. Defaults to None.
            new_y (array-like, optional): corresponding objective value(s) to append. Defaults to None.
            return_model (bool, optional): whether to return the fitted surrogate model. Defaults to False.
            n_query (int, optional): number of candidate points to propose. Defaults to 1.

        Returns:
            cand: next point, or list of points if return_model is True
            val: value of next point, or list of values corresponding to list
                of points
            model: if return_model is True
        """
        if new_x is not None and new_y is not None:
            self.x = torch.vstack((self.x, torch.Tensor(new_x)))
            self.y = torch.vstack((self.y, torch.Tensor(new_y)[:, None]))

        return self._get_next_query(return_model=return_model, n_query=n_query)

    def _get_next_query(self, return_model: bool = False, n_query: int = 1):
        """Subclasses implement surrogate fitting and candidate selection.

        Args:
            return_model (bool, optional): whether to return the fitted surrogate model. Defaults to False.
            n_query (int, optional): number of candidate points to propose. Defaults to 1.

        Returns:
            cand: next point, or list of points if return_model is True
            val: value of next point, or list of values corresponding to list
                of points
            model: if return_model is True
        """
        raise NotImplementedError()
