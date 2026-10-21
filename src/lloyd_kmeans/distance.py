"""Euclidean distances between observations and prototypes, in any dimension."""

import numpy as np


def euclidean_distances(X, P):
    """Return D[i, k] = ||X[i] - P[k]||_2, of shape (N, K).

    X and P are non-empty real matrices of shapes (N, d) and (K, d). Nested
    lists are accepted. Computation and output use float64; integers are
    converted before any subtraction.

    Raises
    ------
    ValueError
        If the inputs are not real numeric matrices, are empty, contain
        non-finite values, or have different numbers of coordinates.

    Notes
    -----
    Looping over the prototypes avoids an (N, K, d) intermediate array. The
    operations over the N observations and d coordinates are vectorized: cost
    O(N*K*d), memory O(N*K + N*d + K*d), converted inputs included.
    As with any float64 computation, large integers lose precision and a
    distance beyond the representable range can overflow.
    """
    matrices = []
    for name, values in (("X", X), ("P", P)):
        matrix = np.asarray(values)
        if matrix.ndim != 2 or matrix.size == 0:
            raise ValueError(f"{name} must be a non-empty 2D matrix.")
        if matrix.dtype.kind not in "biuf":
            raise ValueError(f"{name} must contain real numbers.")
        matrix = np.asarray(matrix, dtype=np.float64)
        if not np.isfinite(matrix).all():
            raise ValueError(f"{name} must contain only finite values.")
        matrices.append(matrix)

    X, P = matrices
    if X.shape[1] != P.shape[1]:
        raise ValueError("X and P must have the same number of coordinates.")

    distances = np.empty((X.shape[0], P.shape[0]), dtype=np.float64)
    for k, prototype in enumerate(P):
        # hypot reduces the coordinates: sqrt(sum(diff**2)) without forming
        # squares that could overflow or round to zero.
        distances[:, k] = np.hypot.reduce(X - prototype, axis=1)
    return distances
