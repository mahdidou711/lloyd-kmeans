# lloyd-kmeans

Lloyd's K-means in NumPy for finite real vectors, with reproducible Gaussian sample
generation, RGB color quantization and a plotting helper. The runtime depends only on
NumPy; SciPy and scikit-learn serve as independent oracles in the tests, and Matplotlib
and scikit-image are used for the figures.

![Two overlapping Gaussian groups and their K-means partition](assets/two_clusters.png)

## Features

- Euclidean distances in any dimension, with float64 numerical validation.
- Explicit initial centers or reproducible random initialization.
- Two stopping criteria: maximum center displacement (default) or label stability.
- Final labels, centers, clusters, inertia, inertia history and convergence diagnostics.
- Gaussian point clouds with a seed and diagonal covariance.
- uint8 RGB image quantization.
- `plot_clusters`: draws the clusters and prototypes of a 2D partition on a Matplotlib axis.

## Installation

With Python 3.12, install the package from a local checkout to run the usage example.
NumPy is the sole runtime dependency.

```sh
python -m pip install .
```

To run the tests or regenerate the figures, install the pinned development dependencies.

```sh
python -m pip install -r requirements.txt
```

## Usage

```python
from lloyd_kmeans.generation import generate_gaussian_clouds
from lloyd_kmeans.kmeans import kmeans

X, source_labels = generate_gaussian_clouds([[-3, 0], [3, 0]], 100, std=0.4, rng=2026)
result = kmeans(X, 2, rng=0)
print(result.inertia, result.n_iter, result.stop_reason)
```

`source_labels` identify the generating groups; `result.labels` identify the estimated
clusters, and cluster numbers carry no meaning of their own. `KMeansResult` also exposes
`centers`, `clusters`, `inertia_history`, `converged`, `labels_stable` and
`center_shift_history`. The RGB helpers `image_to_pixels`, `reconstruct_image` and
`segment_image` live in `lloyd_kmeans.image`; `plot_clusters` lives in
`lloyd_kmeans.visualization`.

The default criterion stops when `max_k ||Pm[k] - Pc[k]||_2 <= tol`, where `Pc` are the
current prototypes and `Pm` the means of the current clusters. With `tol=0.0` the prototypes
must be unchanged in float64. `stop_criterion="labels"` stops as soon as the labels are
unchanged. See the [algorithm contract](docs/algorithm.md).

## Commands

| Command | Effect |
|---|---|
| `make test` | run the unit tests |
| `make figures` | regenerate `results/` (full outputs) and the PNG files of `assets/` |
| `make all` | `test`, then `figures` |
| `make clean` | remove generated outputs and caches |

The interpreter can be chosen with `make PYTHON=.venv/bin/python test`. The showcase figures
are generated from fixed seeds by `scripts/make_figures.py`, using Gaussian clouds produced by
the library and the `coffee` photograph shipped with scikit-image. The classroom
six-group CSV and segmentation image are excluded from this repository.

## Results

The figures and metrics below come from a host run of `make figures`. The metrics are stored in
`results/summary.json`. The default experiment seed is 2026.

**Two overlapping groups.** 400 points in two Gaussian groups with centers `(-1.5, 0)` and
`(1.5, 0)` and unit variance. K-means with K = 2 converges in 5 recenterings to an inertia of
788.61. After matching the labels, 383 of 400 points (95.75 %) fall in their generating group;
the 17 disagreements lie where the groups overlap.

**Six groups and sensitivity to initialization.** 660 points in six Gaussian groups. All 30
random starts converge in 5 to 26 recenterings and reach 9 distinct partitions. The partition
with the lowest observed inertia (469.30) appears in 22 runs. Seed 22 gives the highest
inertia (1028.87).

![Six clusters before and after K-means](assets/six_clusters.png)
![Inertia over 30 starts and the worst partition](assets/initialization_sensitivity.png)
![Inertia history for several starts](assets/convergence.png)

**Choice of K.** The lowest inertia observed over 30 starts drops from 900.9 at K = 5 to
469.3 at K = 6 and 437.2 at K = 7. The global minimum inertia is non-increasing in K, so
minimizing inertia alone cannot identify a useful K.

![Inertia against K and partitions for K = 4 and K = 8](assets/choice_of_k.png)

**Color quantization.** A 200 x 300 photograph (60 000 pixels) reduced to K = 2, 4 and 8
colors has an RMSE per channel of 39.1, 19.7 and 13.3 (0 to 255 scale), measured on the
reconstructed uint8 image.

![Original image and K = 2, 4, 8 quantizations](assets/image_segmentation.png)

**Overlap and dispersion.** Two groups of 200 points at distance `d` with standard deviation
`sigma`: the agreement with the generating groups is 100 % at `d = 6`, `sigma = 1`, 95.75 % at
`d = 3`, 79.25 % at `d = 1.5`, and 95.25 % when the two groups have different dispersions
(`sigma = 0.5` and `2`, `d = 6`).

![Agreement with the generating groups for several overlaps](assets/gaussian_overlap.png)

## Limits

Lloyd's algorithm is a local optimizer sensitive to initialization. K is chosen by the user and
features are not standardized automatically. Assignment storage scales as O(NK). Extreme
float64 inputs can lose precision or raise a validation error. A random seed alone does not
guarantee identical results across dependency versions. RGB quantization uses the Euclidean
color distance, without spatial information, perceptual correction or gamma correction, and
rounding can merge output colors. The experiments use one data set per scenario: they
illustrate the behavior of the implementation and are not statistical evidence of performance.

## License

MIT, see [LICENSE](LICENSE). Third-party credits are listed in [NOTICE](NOTICE).
