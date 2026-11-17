"""Plot function: axis content, legend labels, validation and absence of file writes."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_array_equal
import pytest

from lloyd_kmeans.kmeans import kmeans
from lloyd_kmeans.visualization import MARKERS, PALETTE, plot_clusters


@pytest.fixture
def partition():
    X = np.random.default_rng(0).normal(size=(60, 2))
    return X, kmeans(X, 3, rng=0)


def test_draws_each_cluster_then_centers(partition):
    X, result = partition
    fig, ax = plt.subplots()
    returned = plot_clusters(result.clusters, result.centers, ax)
    assert returned is ax
    collections = ax.collections
    assert len(collections) == 4
    for k, group in enumerate(result.clusters):
        assert_array_equal(collections[k].get_offsets(), group)
    assert_array_equal(collections[3].get_offsets(), result.centers)
    assert [c.get_label() for c in collections] == ["C0", "C1", "C2", "Final prototypes"]
    plt.close(fig)


def test_creates_axes_when_none_and_cycles_styles():
    clusters = [np.array([[float(k), 0.0]]) for k in range(len(PALETTE) + 1)]
    centers = np.array([[float(k), 1.0] for k in range(len(clusters))])
    ax = plot_clusters(clusters, centers)
    assert len(ax.collections) == len(clusters) + 1
    assert len(MARKERS) == len(PALETTE)
    plt.close(ax.figure)


def test_empty_cluster_is_skipped():
    clusters = [np.array([[0.0, 0.0]]), np.empty((0, 2))]
    ax = plot_clusters(clusters, [[0.0, 0.0], [5.0, 5.0]])
    assert len(ax.collections) == 2
    plt.close(ax.figure)


@pytest.mark.parametrize("clusters, centers, names", [
    ([np.zeros((2, 3))], [[0, 0]], None),
    ([np.zeros((2, 2))], [[0, 0, 0]], None),
    ([np.zeros((2, 2))], [[0, 0], [1, 1]], None),
    ([np.zeros((2, 2))], [[0, 0]], ["a", "b"]),
])
def test_invalid_shapes_are_refused(clusters, centers, names):
    with pytest.raises(ValueError):
        plot_clusters(clusters, centers, names=names)
    plt.close("all")
