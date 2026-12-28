from scipy.stats import qmc
import numpy as np


def sobol_simplex(
    dim: int, n_samples: int, rng: np.random.Generator = None
) -> np.ndarray:
    """
    Generate space-filling samples on the standard simplex using a Sobol sequence.

    Maps a Sobol sequence in [0,1]^(dim-1) to the simplex via the
    ordered-uniform (stick-breaking) transform, which preserves the
    space-filling property better than naive normalization.

    Args:
        dim: Number of mixture components (dimensionality of simplex).
        n_samples: Number of samples. Sobol works best when n_samples is a
            power of 2 (e.g. 8, 16, 32). Non-powers of 2 are allowed but reduce
            the low-discrepancy guarantee.
        rng: RNG for the Sobol sequence.

    Returns:
        Array of shape (n_samples, dim) where each row sums to 1.0
        and all values are in [0, 1].

    Example:
        >>> samples = sobol_simplex(dim=3, n_samples=16, rng=np.random.default_rng(0))
        >>> samples.shape
        (16, 3)
        >>> np.allclose(samples.sum(axis=1), 1.0)
        True
    """
    # Sobol operates in (dim - 1) dimensions
    # We need d-1 uniform draws to parameterize a d-simplex
    sampler = qmc.Sobol(d=dim - 1, scramble=True, rng=rng)

    u = sampler.random(n_samples)  # shape: (n_samples, dim - 1)

    # transform to simplex
    samples = stick_breaking(u)

    return samples


def sobol_product_simplex(
    block_dims: list, n_samples: int, rng: np.random.Generator = None
) -> np.ndarray:
    """
    Generate space-filling samples on a product of simplices.

    Draws one joint Sobol sequence in sum(d - 1) dimensions and maps each
    contiguous slice onto its own simplex, so the blocks are jointly
    space-filling rather than independently space-filling.

    Args:
        block_dims: Number of mixture components in each simplex, e.g.
            [3, 3] for Delta^2 x Delta^2.
        n_samples: Number of samples. Sobol works best when n_samples is a
            power of 2 (e.g. 8, 16, 32). Non-powers of 2 are allowed but reduce
            the low-discrepancy guarantee.
        rng: RNG for the Sobol sequence.

    Returns:
        Array of shape (n_samples, sum(block_dims)) where each block of each
        row sums to 1.0 and all values are in [0, 1].

    Example:
        >>> samples = sobol_product_simplex([3, 3], 16, rng=np.random.default_rng(0))
        >>> samples.shape
        (16, 6)
        >>> np.allclose(samples[:, :3].sum(axis=1), 1.0)
        True
    """
    n_sobol_dims = sum(d - 1 for d in block_dims)
    sampler = qmc.Sobol(d=n_sobol_dims, scramble=True, rng=rng)

    u = sampler.random(n_samples)  # shape: (n_samples, n_sobol_dims)

    # split and apply per-simplex
    samples = []
    start_n = 0

    for d in block_dims:
        samples.append(stick_breaking(u[:, start_n : start_n + d - 1]))
        start_n += d - 1

    return np.concatenate(samples, axis=1)


def stick_breaking(u: np.ndarray) -> np.ndarray:
    """Map uniform draws to simplex via ordered-uniform transform

    
    """
    # Sort each row, then take differences with 0 prepended and 1 appended.
    # This is the inverse CDF method for the uniform order statistics,
    # and gives a uniform distribution over the simplex.
    u_sorted = np.sort(u, axis=1)  # shape: (n_samples, dim - 1)

    n_samples = len(u)

    # Prepend 0 and append 1 to each row, then take consecutive differences
    zeros = np.zeros((n_samples, 1))
    ones = np.ones((n_samples, 1))
    u_padded = np.concatenate([zeros, u_sorted, ones], axis=1)  # (n_samples, dim + 1 - 1)
    samples = np.diff(u_padded, axis=1)  # (n_samples, dim)

    return samples
