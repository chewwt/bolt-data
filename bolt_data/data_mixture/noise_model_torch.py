"""
Nonparametric Laplacian kernel regression model for std_math noise prediction.

Architecture: Laplacian kernel features (against training points) → linear combination.
Nonparametric: one dual coefficient per training point. Features are assumed to
already be in [0, 1] so no input scaling is applied.

Usage:
    from bolt_data.data_mixture.noise_model_torch import KernelRegressionModel
    model = KernelRegressionModel.load_safetensors("path/to/noise_model.safetensors")
    sigma = model(x)   # x: (..., n_features) float tensor in [0, 1]
"""

import torch
import torch.nn as nn
from safetensors.torch import save_file, load_file


class KernelRegressionModel(nn.Module):
    """Nonparametric Laplacian kernel regression: K_laplacian(x, X_train) @ dual_coef.

    Buffers (saved with state_dict, moved with .to(device)):
        dual_coef  (n_train,)    — linear weights in kernel space
        X_fit      (n_train, d)  — training support points
    """

    def __init__(
        self,
        dual_coef: torch.Tensor,  # (n_train,)
        X_fit: torch.Tensor,  # (n_train, n_features)
        gamma: float = 0.1,
    ):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("dual_coef", dual_coef)
        self.register_buffer("X_fit", X_fit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (..., n_features) feature tensor in [0, 1]
        Returns:
            (...,) predicted std_math
        """
        dist = torch.cdist(x, self.X_fit, p=1)  # (..., n_train)
        K = torch.exp(-self.gamma * dist)
        return K @ self.dual_coef

    def save_safetensors(self, path: str) -> None:
        # gamma stored in metadata since safetensors only holds tensors
        save_file(
            {
                "dual_coef": self.dual_coef.contiguous(),
                "X_fit": self.X_fit.contiguous(),
            },
            path,
            metadata={"gamma": str(self.gamma)},
        )

    @classmethod
    def load_safetensors(cls, path: str) -> "KernelRegressionModel":
        from safetensors import safe_open

        tensors = load_file(path)
        # safetensors preserves tensor metadata but not arbitrary Python objects,
        # so gamma is round-tripped through the metadata string
        with safe_open(path, framework="pt") as f:
            gamma = float(f.metadata()["gamma"])
        return cls(
            dual_coef=tensors["dual_coef"],
            X_fit=tensors["X_fit"],
            gamma=gamma,
        )

    def config_dict(self) -> dict:
        """{kernel, gamma, n_train, n_features} -- written as this model's config.json."""
        return {
            "kernel": "laplacian",
            "gamma": self.gamma,
            "n_train": int(self.X_fit.shape[0]),
            "n_features": int(self.X_fit.shape[1]),
        }

    @classmethod
    def from_sklearn(cls, model) -> "KernelRegressionModel":
        """Build from a fitted sklearn KernelRidge(kernel='laplacian')."""
        params = model.get_params()
        assert (
            params["kernel"] == "laplacian"
        ), f"expected laplacian kernel, got {params['kernel']}"
        return cls(
            dual_coef=torch.tensor(model.dual_coef_, dtype=torch.float64),
            X_fit=torch.tensor(model.X_fit_, dtype=torch.float64),
            gamma=float(params["gamma"]),
        )
