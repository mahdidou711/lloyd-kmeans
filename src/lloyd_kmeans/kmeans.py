"""Lloyd K-means in any dimension, without any clustering library."""

from dataclasses import dataclass
from math import fsum

import numpy as np

from lloyd_kmeans.distance import euclidean_distances


@dataclass
class KMeansResult:
    """Partition and diagnostics returned by :func:`kmeans`.

    centers : ndarray float64 (K, d)
        Final prototypes, in the order of the initialization.
    labels : ndarray int64 (N,)
        Unique assignment, between 0 and K-1, to the nearest final prototype.
        When the distances computed by euclidean_distances tie, the smallest
        index wins. Two distances equal in exact arithmetic can differ by one
        ULP, because np.hypot.reduce depends on the order of the coordinates.
    clusters : tuple of K ndarrays float64 (n_k, d)
        Observations of each group, in the order of X; empty groups are allowed.
        Equivalent to tuple(X[labels == k] for k in range(K)).
    inertia : float
        Non-normalized sum of SQUARED distances to the assigned prototypes.
    inertia_history : ndarray float64 (n_iter + 1,)
        Initial inertia, then after each recentering and reassignment.
    n_iter : int
        Number of recenterings performed (at least one).
    converged : bool
        True if the chosen criterion is satisfied, even at max_iter. The
        center_shift criterion does not guarantee stationary labels.
    labels_stable : bool
        Exact stability of the labels at the last recentering/reassignment.
        If True, the non-empty centers are the means of the returned groups.
        Otherwise the labels still belong to the nearest centers, but these are
        not necessarily the means of the new groups.
    stop_reason : str
        "center_shift" or "labels" if the chosen criterion is satisfied;
        otherwise "max_iter". Stable labels may precede the shift threshold.
    center_shift_history : ndarray float64 (n_iter,) or None
        Maximum displacements actually measured, in center_shift mode only.
        None in labels mode: no fictitious displacement is recorded.

    The arrays are copies independent of the inputs. For the boolean membership
    structure: Index = result.labels[:, None] == np.arange(K).
    """

    centers: np.ndarray
    labels: np.ndarray
    clusters: tuple[np.ndarray, ...]
    inertia: float
    inertia_history: np.ndarray
    n_iter: int
    converged: bool
    labels_stable: bool = False
    stop_reason: str = "max_iter"
    center_shift_history: np.ndarray | None = None


def _real_matrix(values, name):
    matrix = np.asarray(values)
    if matrix.ndim != 2 or matrix.size == 0 or matrix.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a non-empty real 2D matrix.")
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite float64 values.")
    return matrix


def _assign(X, centers):
    # euclidean_distances computes robust distances without an (N, K, d) intermediate.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        distances = euclidean_distances(X, centers)
    if not np.isfinite(distances).all():
        raise ValueError("The distances exceed the finite float64 range.")
    labels = np.argmin(distances, axis=1).astype(np.int64, copy=False)
    nearest = distances[np.arange(len(X)), labels]
    # Taking the norm before squaring avoids losing every small square separately.
    with np.errstate(over="ignore", under="ignore"):
        residual_norm = np.hypot.reduce(nearest)
        inertia = float(residual_norm * residual_norm)
    if not np.isfinite(inertia) or (residual_norm > 0 and inertia == 0):
        raise ValueError("The inertia is not representable in float64; rescale X.")
    return labels, inertia


def kmeans(X, K, *, init=None, rng=None, max_iter=300,
           stop_criterion="labels", tol=0.0):
    """Partition X (N, d) into K groups with Lloyd's algorithm.

    Parameters
    ----------
    X : real array-like of shape (N, d), N >= 1, d >= 1
        Finite observations, converted to float64. Inputs are never modified and
        no standardization is applied implicitly.
    K : integer, 1 <= K <= N
        Number of prototypes requested, not necessarily of occupied groups.
        Booleans are rejected, as for max_iter and the seeds.
    init : None or real array-like of shape (K, d), optional
        None chooses K distinct indices of X, uniformly without replacement.
        Identical rows of X can therefore give equal prototypes. A matrix fixes
        the prototypes (not necessarily taken from X) and allows comparisons
        with identical initialization.
    rng : None, non-negative integer or numpy.random.Generator, optional
        Uses a local generator and leaves the global state unchanged.
        A provided Generator advances only when init is None. A seed alone
        reproduces results only with fixed data and environment.
    max_iter : strictly positive integer, optional
        Maximum number of recenterings, whichever criterion is chosen.
    stop_criterion : {"labels", "center_shift"}, optional
        "labels" (default) stops when the labels are unchanged after reassignment.
        "center_shift" requires max_k ||Pm[k] - Pc[k]||_2 <= tol.
    tol : finite non-negative real, optional
        Absolute threshold in the units of X, used only in center_shift mode.
        Zero (default) requires prototypes unchanged in float64. Booleans are
        rejected. The threshold is validated even in labels mode, where it has
        no effect.

    Returns
    -------
    KMeansResult
        Clusters, prototypes, labels and diagnostics (see the class above).

    Notes
    -----
    Pc denotes the current prototypes and Pm the means of the current clusters.
    Each step computes the distances, assigns by argmin, then recomputes the
    means. An empty class keeps Pc[k]: for a fixed partition the criterion does
    not depend on its prototype. K non-empty classes are not forced.

    The default criterion requires exact label stability, a Lloyd fixed point
    in machine arithmetic. In center_shift mode every center moves by at most
    tol. The maximum Euclidean displacement is computed with hypot without
    squaring intermediate values. The algorithm always reassigns points to the
    returned centers, so labels, clusters and inertia match those centers.
    It performs no extra recentering. A small
    displacement does not prove that the labels are stationary. No global
    optimality, nor strict local optimality in the presence of ties or empty
    classes, is guaranteed. A single initialization is run.

    In exact arithmetic, assignment and recentering cannot increase the
    inertia. In float64, rounding differences are possible. Coordinate sums use
    fsum (compensated summation). If a sum overflows, the mean is computed
    after translating by an observation of the group. Large values can lose their
    dispersion at input conversion, and very small coordinates their relative
    precision. A non-finite distance, or an inertia that overflows or rounds to
    zero while residuals are non-zero, raises ValueError; rescale the data.

    Cost O(T*N*K*d), memory O(N*K + N*d + K*d + T) for T recenterings. The
    cluster copies are created only on return. No (N, K) boolean matrix is kept
    and there is no history of the prototype positions.

    Raises
    ------
    ValueError
        Incorrect parameter or computation not representable under the numerical
        contract above. Allocations depend on the available memory.
    """
    X = _real_matrix(X, "X")
    if (
        not isinstance(K, (int, np.integer))
        or isinstance(K, (bool, np.bool_))
        or not 1 <= K <= len(X)
    ):
        raise ValueError("K must be an integer between 1 and N.")
    if (
        not isinstance(max_iter, (int, np.integer))
        or isinstance(max_iter, (bool, np.bool_))
        or max_iter < 1
    ):
        raise ValueError("max_iter must be a strictly positive integer.")
    if not isinstance(stop_criterion, str) or stop_criterion not in ("labels", "center_shift"):
        raise ValueError('stop_criterion must be "labels" or "center_shift".')
    if (
        not isinstance(tol, (int, float, np.integer, np.floating))
        or isinstance(tol, (bool, np.bool_))
    ):
        raise ValueError("tol must be a finite non-negative real, booleans excluded.")
    try:
        tol = float(tol)
    except (OverflowError, ValueError) as exc:
        raise ValueError("tol must be representable in float64.") from exc
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be a finite non-negative real.")
    K, max_iter = int(K), int(max_iter)
    if not isinstance(rng, np.random.Generator):
        if rng is not None and (
            not isinstance(rng, (int, np.integer))
            or isinstance(rng, (bool, np.bool_))
            or rng < 0
        ):
            raise ValueError("rng must be None, a non-negative integer or a Generator.")
        rng = np.random.default_rng(rng)
    if init is None:
        Pc = X[rng.choice(len(X), size=K, replace=False)].copy()
    else:
        Pc = _real_matrix(init, "init").copy()
        if Pc.shape != (K, X.shape[1]):
            raise ValueError("init must have shape (K, d).")

    labels, inertia = _assign(X, Pc)
    history = [inertia]
    shifts = [] if stop_criterion == "center_shift" else None
    for n_iter in range(1, max_iter + 1):
        Pm = Pc.copy()
        for k in range(K):
            group = X[labels == k]
            if len(group):
                for coordinate in range(X.shape[1]):
                    column = group[:, coordinate]
                    try:
                        Pm[k, coordinate] = fsum(column) / len(group)
                    except OverflowError:
                        # The finite inertia of the previous assignment bounds the
                        # within-group deviations; a large origin can still make
                        # the sum of the raw coordinates overflow.
                        origin = column[0]
                        Pm[k, coordinate] = origin + fsum(column - origin) / len(group)
        new_labels, inertia = _assign(X, Pm)
        history.append(inertia)
        labels_stable = np.array_equal(labels, new_labels)
        if shifts is not None:
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                shift = float(np.max(np.hypot.reduce(Pm - Pc, axis=1)))
            if not np.isfinite(shift):
                raise ValueError("The center displacement exceeds float64.")
            shifts.append(shift)
            converged = shift <= tol
        else:
            converged = labels_stable
        Pc, labels = Pm, new_labels
        if converged:
            break

    return KMeansResult(
        centers=Pc,
        labels=labels,
        clusters=tuple(X[labels == k] for k in range(K)),
        inertia=inertia,
        inertia_history=np.asarray(history, dtype=np.float64),
        n_iter=n_iter,
        converged=converged,
        labels_stable=labels_stable,
        stop_reason=stop_criterion if converged else "max_iter",
        center_shift_history=None if shifts is None else np.asarray(shifts, dtype=np.float64),
    )
