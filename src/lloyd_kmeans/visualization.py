"""Plotting of a two-dimensional K-means partition."""

import numpy as np

PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#000000")
MARKERS = ("o", "^", "s", "D", "v", "P")


def plot_clusters(clusters, centers, ax=None, *, names=None, colors=PALETTE,
                  markers=MARKERS, point_size=13, alpha=0.7,
                  center_label="Final prototypes"):
    """Draw the clusters {Xk} and the prototypes of a 2D K-means on an axis.

    Parameters
    ----------
    clusters : sequence of K real matrices (n_k, 2)
        Observations of each cluster, for example ``KMeansResult.clusters``.
        An empty cluster is accepted and is not drawn.
    centers : array-like of shape (K, 2)
        Prototypes, one per cluster, drawn as black crosses with a white outline.
    ax : matplotlib.axes.Axes, optional
        Target axis. A new axis is created if None.
    names : sequence of K strings, optional
        Legend labels; "C0", "C1", ... by default.
    colors, markers : sequences, optional
        Color and marker of cluster k, cycled if K exceeds their length.
    point_size, alpha : float, optional
        Size and opacity of the observations.
    center_label : str, optional
        Legend label of the prototypes.

    Returns
    -------
    matplotlib.axes.Axes
        The axis used. No file is written; legend, title, axis labels and saving
        are left to the caller.

    Raises
    ------
    ValueError
        If the data are not two-dimensional or if the number of clusters,
        centers or labels is inconsistent.
    """
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 2:
        raise ValueError("centers must have shape (K, 2).")
    K = len(centers)
    if len(clusters) != K:
        raise ValueError("clusters and centers must contain the same number of groups.")
    if names is None:
        names = [f"C{k}" for k in range(K)]
    if len(names) != K:
        raise ValueError("names must contain K labels.")
    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()
    for k, group in enumerate(clusters):
        group = np.asarray(group, dtype=float)
        if group.size == 0:
            continue
        if group.ndim != 2 or group.shape[1] != 2:
            raise ValueError("Each cluster must have shape (n_k, 2).")
        ax.scatter(group[:, 0], group[:, 1], s=point_size, alpha=alpha,
                   color=colors[k % len(colors)], marker=markers[k % len(markers)],
                   linewidths=0, label=names[k])
    ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=105, c="black",
               edgecolors="white", linewidths=0.8, label=center_label, zorder=4)
    return ax
