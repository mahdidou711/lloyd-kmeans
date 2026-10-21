"""Generation of independent Gaussian groups with diagonal covariance."""

import numpy as np


def generate_gaussian_clouds(centers, n_samples, std=1.0, *, rng=None, shuffle=True):
    """Return the observations X (N, d) and their generating labels y (N,).

    Parameters
    ----------
    centers : array-like of shape (K, d)
        Finite real means of the K groups, with K >= 1 and d >= 1.
    n_samples : int or array-like of shape (K,)
        Strictly positive size of each group; an integer is repeated K times.
        N is the sum of the sizes. Booleans are rejected.
    std : float or array-like of shape (K,) or (K, d), optional
        Finite non-negative standard deviation: common, per group, or per
        coordinate of each group. A vector (K,) always designates groups, even
        if K == d. Coordinates are independent: covariance diag(std[k]**2).
        Zero is accepted as a degenerate case (constant coordinate).
    rng : None, non-negative int or numpy.random.Generator, optional
        None creates a local non-deterministic generator; an integer creates a
        reproducible local generator; a Generator is used as given and its
        state advances. No call modifies the global np.random state.
        To reproduce the draws, keep the parameters, the call order and the
        NumPy environment (a seed alone does not guarantee identical results
        across versions).
    shuffle : bool, optional
        Jointly shuffle X and y after drawing (default: True). Otherwise the
        rows are grouped in the order of the centers.

    Returns
    -------
    X : ndarray float64, shape (N, d)
        For each group k, X | y=k follows N(centers[k], diag(std[k]**2)).
    y : ndarray int64, shape (N,)
        Index of the generating group, between 0 and K-1. This is not an
        assignment computed by K-means, even if the clouds overlap.

    Raises
    ------
    ValueError
        Incorrect shape, type or value of a parameter, or non-finite draws due
        to float64 overflow. Inputs are never modified.

    Notes
    -----
    Time and memory O(N*d + K*d). Very large values can lose their dispersion
    through rounding; allocations are limited by the available memory.
    Correlated covariances are not supported.
    """
    centers = np.asarray(centers)
    if centers.ndim != 2 or centers.size == 0 or centers.dtype.kind not in "iuf":
        raise ValueError("centers must be a non-empty real 2D matrix.")
    centers = np.asarray(centers, dtype=np.float64)
    if not np.isfinite(centers).all():
        raise ValueError("centers must contain only finite values.")
    k, dimension = centers.shape

    # Keep the types of mixed lists: [True, 2] must not become [1, 2].
    counts = np.asarray(n_samples, dtype=object)
    if counts.shape not in ((), (k,)) or any(
        not isinstance(count, (int, np.integer)) or isinstance(count, (bool, np.bool_))
        for count in counts.flat
    ):
        raise ValueError("n_samples must be an integer or a vector of K integers.")
    if np.any(counts <= 0):
        raise ValueError("n_samples must be strictly positive for every group.")
    counts = np.broadcast_to(counts, (k,))
    total = sum(int(count) for count in counts)
    if total > np.iinfo(np.intp).max // dimension:
        raise ValueError("The number of coordinates exceeds the indexing capacity.")

    scales = np.asarray(std)
    if scales.dtype.kind not in "iuf" or scales.shape not in ((), (k,), (k, dimension)):
        raise ValueError("std must be a real number, a vector (K,) or a matrix (K, d).")
    scales = np.asarray(scales, dtype=np.float64)
    if not np.isfinite(scales).all() or np.any(scales < 0):
        raise ValueError("std must contain finite non-negative values.")
    if scales.shape == (k,):
        scales = scales[:, None]
    scales = np.broadcast_to(scales, centers.shape)

    if not isinstance(shuffle, (bool, np.bool_)):
        raise ValueError("shuffle must be a boolean.")
    if not isinstance(rng, np.random.Generator):
        if rng is not None and (
            not isinstance(rng, (int, np.integer))
            or isinstance(rng, (bool, np.bool_))
            or rng < 0
        ):
            raise ValueError("rng must be None, a non-negative integer or a Generator.")
        rng = np.random.default_rng(rng)

    X = np.empty((total, dimension), dtype=np.float64)
    y = np.empty(total, dtype=np.int64)
    start = 0
    for label, count in enumerate(counts):
        stop = start + int(count)
        with np.errstate(over="ignore", invalid="ignore"):
            X[start:stop] = rng.normal(centers[label], scales[label], (int(count), dimension))
        y[start:stop] = label
        start = stop
    if not np.isfinite(X).all():
        raise ValueError("The draws exceed the finite float64 range.")
    if shuffle:
        order = rng.permutation(total)
        X, y = X[order], y[order]
    return X, y
