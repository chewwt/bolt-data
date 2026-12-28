"""sklearn-style wrapper around botorch's ``SingleTaskGP``.

Shared by the data-mixture noise-model scripts (``data_mixture/fit_noise_model.py``)
and the emulator model-family ablation (``ablation/models.py``) so both report GPs
fit consistently: gpytorch/botorch default priors and constraints,
hyperparameters by exact marginal likelihood, inputs normalized to the given
bounds, outcome standardized internally. Noise is a learned homoscedastic
likelihood variance (or a fixed per-point ``train_Yvar`` if one is given), not
an explicit WhiteKernel.

``kernel_kind`` grammar: ``"<rbf|matern1.5|matern2.5>[-iso]"`` — ``-iso`` means a
single isotropic length scale; otherwise ARD (one length scale per input dim).
"""

import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood


class BotorchGPWrapper:
    def __init__(
        self,
        bounds: torch.Tensor,
        kernel_kind: str = "rbf",
        log_target: bool = False,
        device: str | torch.device = "cpu",
    ):
        """``device``: where the GP lives and is fit ("cpu", "cuda", "cuda:1").
        An exact GP on ~8k points is a few hundred Cholesky factorizations of an
        8k x 8k matrix; on a GPU that is well under a minute, on a busy CPU it
        is many minutes. Predictions always come back as numpy on the host."""
        self.bounds = bounds
        self.kernel_kind = kernel_kind
        self.log_target = log_target
        self.device = torch.device(device)
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray, y_var: np.ndarray | None = None) -> "BotorchGPWrapper":
        """y_var: known per-point observation-noise variance (e.g. sampling
        variance of a std-dev estimate), in the *raw* y scale. If given, it is
        passed as train_Yvar (converted to log scale via the delta method when
        log_target=True) instead of letting the GP learn a homoscedastic noise.
        """
        y_fit = np.log(y) if self.log_target else y
        dev = self.device
        train_x = torch.tensor(np.asarray(X), dtype=torch.float64, device=dev)
        train_y = torch.tensor(np.asarray(y_fit), dtype=torch.float64, device=dev).unsqueeze(-1)
        d = train_x.shape[-1]

        train_yvar = None
        if y_var is not None:
            yvar_fit = y_var / (y ** 2) if self.log_target else y_var  # delta method for log
            train_yvar = torch.tensor(yvar_fit, dtype=torch.float64, device=dev).unsqueeze(-1)

        parts = self.kernel_kind.split("-")
        base, mods = parts[0], set(parts[1:])
        ard_num_dims = None if "iso" in mods else d

        if base == "rbf":
            base_kernel = RBFKernel(ard_num_dims=ard_num_dims)
        elif base in ("matern1.5", "matern2.5"):
            nu = 1.5 if base == "matern1.5" else 2.5
            base_kernel = MaternKernel(nu=nu, ard_num_dims=ard_num_dims)
        else:
            raise ValueError(f"Unknown GP kernel kind: {self.kernel_kind}")
        covar_module = ScaleKernel(base_kernel)

        # with known train_Yvar, omit `likelihood` -- SingleTaskGP then uses a
        # FixedNoiseGaussianLikelihood instead of learning a homoscedastic noise
        likelihood = None if train_yvar is not None else GaussianLikelihood()

        self.model = SingleTaskGP(
            train_x,
            train_y,
            train_Yvar=train_yvar,
            covar_module=covar_module,
            likelihood=likelihood,
            input_transform=Normalize(d=d, bounds=self.bounds.to(dev)),
            outcome_transform=Standardize(m=1),
        ).to(dev)
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(mll)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        test_x = torch.tensor(np.asarray(X), dtype=torch.float64, device=self.device)
        self.model.eval()
        with torch.no_grad():
            posterior = self.model.posterior(test_x)
            pred = posterior.mean.squeeze(-1).cpu().numpy()
        return np.exp(pred) if self.log_target else pred

    # -- introspection -------------------------------------------------------

    def n_hyperparams(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def hyperparam_summary(self, digits: int = 3) -> str:
        """Fitted kernel hyperparameters in normalized-input / standardized-output
        units (the space the GP actually works in)."""
        k = self.model.covar_module
        ls = k.base_kernel.lengthscale.detach().cpu().numpy().ravel()
        out = float(k.outputscale.detach().cpu())
        parts = [
            f"lengthscale={np.array2string(ls, precision=digits, separator=',', max_line_width=10**6)}",
            f"outputscale={out:.{digits}g}",
        ]
        noise = getattr(self.model.likelihood, "noise", None)
        if noise is not None and noise.numel() == 1:
            parts.append(f"noise={float(noise.detach().cpu()):.{digits}g}")
        return " ".join(parts)


# Backwards-compatible name used by data_mixture/fit_noise_model*.py.
_BotorchGPWrapper = BotorchGPWrapper
