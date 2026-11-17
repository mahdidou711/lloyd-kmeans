# Algorithm contract

```python
kmeans(X, K, *, init=None, rng=None, max_iter=300,
       stop_criterion="center_shift", tol=0.0)
```

Uses finite float64 matrices. Initialization selects K distinct observations
without replacement unless explicit centers are supplied. Assignments minimize
Euclidean distance, with the lowest index winning computed ties. Non-empty
clusters are recentered to their means; empty ones keep their previous center.
Each iteration reassigns points after recentering. The returned inertia is the
sum of squared distances to the returned prototypes.

## Stopping criteria

The default `center_shift` criterion compares the largest Euclidean center
displacement between two recenterings to `tol`, an absolute threshold in input
units: the algorithm stops when `max_k ||Pm[k] - Pc[k]||_2 <= tol`, where `Pc`
are the current prototypes and `Pm` the means of the current clusters. With the
default `tol=0.0` the prototypes must be unchanged in float64. The maximum of
the norms is computed with `hypot`, without an intermediate square.

The alternative `labels` criterion stops as soon as the assignments are
unchanged after reassignment. On the same start, `center_shift` with `tol=0.0`
ends with the same labels and prototypes and needs at most one more
recentering, the one that observes a zero displacement.

Inspect `converged`, `labels_stable` and `stop_reason`; a satisfied shift
threshold does not imply stationary labels. At the iteration limit labels still
describe nearest returned centers, but centers may not be means of those final
groups. `inertia_history` includes the initial inertia. `center_shift_history`
exists only for the `center_shift` criterion.

## Limits

This is a local optimizer: initialization matters, K is supplied by the user,
features are not standardized and no global optimum is promised. Assignment
storage scales as O(NK); large images can be costly. Extreme float64 values can
lose precision or raise a validation error on overflow. There is no streaming,
GPU execution, missing-value imputation or automatic choice of K.

## Plotting

`plot_clusters(clusters, centers, ax=None, ...)` draws the clusters of a
two-dimensional partition and its prototypes on a Matplotlib axis and returns
the axis. It writes no file; legend, title and saving are left to the caller.
Matplotlib is imported lazily and is not a runtime dependency of the library.

## RGB helpers

RGB helpers accept non-empty uint8 H×W×3 images and use all pixels in C order,
without spatial coordinates, perceptual distance or gamma correction. Centers
are rounded with NumPy's nearest-even rule before reconstruction. Rounding may
merge colors; the image contains at most K colors. RGB inertia uses floating
centers, not the rounded reconstruction.
