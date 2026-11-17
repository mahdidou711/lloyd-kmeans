"""Generate the showcase figures and a JSON summary from synthetic data.

Usage (from the repository root, with ``src`` on the Python path):

    python scripts/make_figures.py --results results --assets assets

Everything is regenerated from fixed seeds: Gaussian clouds produced by
``generate_gaussian_clouds`` and a sample photograph shipped with scikit-image.
Full outputs (PNG, PDF and ``summary.json``) go to ``--results``; the seven PNG
showcase figures are also copied to ``--assets``.
"""

import argparse
import itertools
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from skimage import data

from lloyd_kmeans.generation import generate_gaussian_clouds
from lloyd_kmeans.image import image_to_pixels, segment_image
from lloyd_kmeans.kmeans import kmeans
from lloyd_kmeans.visualization import MARKERS, PALETTE, plot_clusters

SEEDS = (2026, *range(29))
STYLE = {"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8,
         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
FIGURES = ("two_clusters", "six_clusters", "initialization_sensitivity", "convergence",
           "choice_of_k", "image_segmentation", "gaussian_overlap")


def best_agreement(y, labels, K):
    """Best match between generating groups and clusters over all permutations."""
    table = np.zeros((K, K), dtype=np.int64)
    np.add.at(table, (y, labels), 1)
    best = max(itertools.permutations(range(K)),
               key=lambda p: sum(table[g, p[g]] for g in range(K)))
    cluster_to_group = np.empty(K, dtype=np.int64)
    cluster_to_group[list(best)] = np.arange(K)
    aligned = cluster_to_group[labels]
    return cluster_to_group, aligned, float(np.mean(aligned == y))


def multistart(X, K, seeds=SEEDS):
    """Run kmeans from several seeds; return all results."""
    return [kmeans(X, K, rng=seed) for seed in seeds]


def partition_key(labels):
    """Exact signature of a partition, independent of the cluster numbering."""
    mapping = {}
    return tuple(mapping.setdefault(int(label), len(mapping)) for label in labels)


def finish(fig, name, results, saved):
    folder = results / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{extension}", dpi=200)
    plt.close(fig)
    saved.append(folder / f"{name}.png")


def two_clusters(results, saved, summary):
    centers = np.array([[-1.5, 0.0], [1.5, 0.0]])
    X, y = generate_gaussian_clouds(centers, 200, std=1.0, rng=2026)
    result = kmeans(X, 2, rng=2026)
    cluster_to_group, aligned, accuracy = best_agreement(y, result.labels, 2)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), sharex=True, sharey=True,
                             layout="constrained")
    plot_clusters([X[y == k] for k in range(2)], centers, axes[0],
                  names=[f"Group {k} (n = 200)" for k in range(2)],
                  center_label="True means")
    # Same colors as the generating groups: each cluster takes the color of its matched group.
    clusters = [X[aligned == k] for k in range(2)]
    protos = np.empty_like(result.centers)
    protos[cluster_to_group] = result.centers
    plot_clusters(clusters, protos, axes[1],
                  names=[f"Cluster {k} (n = {len(clusters[k])})" for k in range(2)])
    wrong = X[aligned != y]
    axes[1].scatter(*wrong.T, s=40, facecolors="none", edgecolors="black", linewidths=0.7,
                    label=f"Disagreements ({len(wrong)})", zorder=3)
    axes[0].set_title("A. Generating groups")
    axes[1].set_title("B. K-means partition (K = 2)")
    for ax in axes:
        ax.set(xlabel="$x_1$", ylabel="$x_2$")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    finish(fig, "two_clusters", results, saved)
    summary["two_clusters"] = {
        "n": len(X), "iterations": result.n_iter, "inertia": result.inertia,
        "agreement": accuracy, "disagreements": int(len(wrong)),
    }


SIX_CENTERS = np.array([[0.0, 0.0], [3.2, 0.4], [6.4, 0.0], [0.2, 3.2], [3.0, 3.8], [6.3, 3.3]])


def six_data():
    return generate_gaussian_clouds(SIX_CENTERS, 110, std=0.6, rng=2026)


def six_clusters(results, saved, summary):
    X, _ = six_data()
    runs = multistart(X, 6)
    inertias = np.array([r.inertia for r in runs])
    best, worst = int(inertias.argmin()), int(inertias.argmax())
    keys = [partition_key(r.labels) for r in runs]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.9), sharex=True, sharey=True,
                             layout="constrained")
    axes[0].scatter(*X.T, s=13, alpha=0.68, color="#64748b", linewidths=0)
    axes[0].set_title("Before: unlabeled observations")
    plot_clusters(runs[best].clusters, runs[best].centers, axes[1],
                  names=[f"C{k}: {len(c)} points" for k, c in enumerate(runs[best].clusters)])
    axes[1].set_title(f"After: six clusters (best of {len(runs)} starts)")
    for ax in axes:
        ax.set(xlabel="$x_1$", ylabel="$x_2$")
        ax.set_aspect("equal", adjustable="box")
    handles, names = axes[1].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=4, frameon=False)
    finish(fig, "six_clusters", results, saved)

    # Initialization sensitivity: inertia of every start, and the worst partition.
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.9), layout="constrained",
                             gridspec_kw={"width_ratios": [1.1, 1]})
    order = np.argsort(inertias)
    colors = [PALETTE[2] if i == best else PALETTE[1] if i == worst else PALETTE[0]
              for i in order]
    axes[0].bar(range(len(runs)), inertias[order], color=colors)
    axes[0].set(xlabel="Start (sorted by inertia)", ylabel="Final inertia $J$",
                title=f"Inertia over {len(runs)} random starts")
    axes[0].legend(handles=[
        Patch(color=PALETTE[2], label=f"Best: J = {inertias[best]:.1f}"),
        Patch(color=PALETTE[0], label="Other starts"),
        Patch(color=PALETTE[1], label=f"Worst: J = {inertias[worst]:.1f}")],
        loc="upper left", frameon=False)
    plot_clusters(runs[worst].clusters, runs[worst].centers, axes[1],
                  names=[f"C{k}" for k in range(6)])
    axes[1].set_title(f"Worst start (seed {SEEDS[worst]})")
    axes[1].set(xlabel="$x_1$", ylabel="$x_2$")
    axes[1].set_aspect("equal", adjustable="box")
    finish(fig, "initialization_sensitivity", results, saved)

    # Convergence of the inertia for a few starts.
    fig, ax = plt.subplots(figsize=(6.2, 3.6), layout="constrained")
    for run_index, marker in zip((best, worst, 1, 2, 3), ("o", "s", "^", "D", "v")):
        history = runs[run_index].inertia_history
        ax.plot(range(len(history)), history, marker=marker, markersize=3.5, linewidth=1,
                color=PALETTE[[best, worst, 1, 2, 3].index(run_index) % len(PALETTE)],
                label=f"seed {SEEDS[run_index]} ({runs[run_index].n_iter} recenterings)")
    ax.set(xlabel="Recenterings (0: initialization)", ylabel="Inertia $J$", yscale="log",
           title="Inertia is non-increasing; the final value depends on the start")
    ax.legend(frameon=False)
    finish(fig, "convergence", results, saved)
    summary["six_clusters"] = {
        "n": len(X), "starts": len(runs), "all_converged": all(r.converged for r in runs),
        "iterations_min": min(r.n_iter for r in runs),
        "iterations_max": max(r.n_iter for r in runs),
        "best_seed": SEEDS[best], "best_inertia": float(inertias[best]),
        "worst_seed": SEEDS[worst], "worst_inertia": float(inertias[worst]),
        "distinct_partitions": len(set(keys)),
        "starts_with_best_partition": sum(k == keys[best] for k in keys),
    }


def choice_of_k(results, saved, summary):
    X, _ = six_data()
    ks = list(range(2, 11))
    best = {}
    for K in ks:
        runs = multistart(X, K)
        best[K] = min(runs, key=lambda r: r.inertia)
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.4), layout="constrained")
    axes[0].plot(ks, [best[K].inertia for K in ks], marker="o", color=PALETTE[0])
    axes[0].set(xlabel="Number of clusters $K$", ylabel="Lowest inertia $J$ over 30 starts",
                title="Inertia against K", yscale="log")
    for ax, K in zip(axes[1:], (4, 8)):
        plot_clusters(best[K].clusters, best[K].centers, ax,
                      names=[f"C{k}" for k in range(K)])
        ax.set_title(f"K = {K}: J = {best[K].inertia:.1f}")
        ax.set(xlabel="$x_1$", ylabel="$x_2$")
        ax.set_aspect("equal", adjustable="box")
    finish(fig, "choice_of_k", results, saved)
    summary["choice_of_k"] = {str(K): float(best[K].inertia) for K in ks}


def image_segmentation(results, saved, summary):
    image = np.ascontiguousarray(data.coffee()[::2, ::2])
    X = image_to_pixels(image)
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.35), layout="constrained")
    axes[0].imshow(image)
    axes[0].set_title("Original")
    summary["image_segmentation"] = {"pixels": len(X)}
    for ax, K in zip(axes[1:], (2, 4, 8)):
        segmented, result = segment_image(image, K, rng=2026)
        rmse = float(np.sqrt(np.mean((X - segmented.reshape(-1, 3).astype(float)) ** 2)))
        ax.imshow(segmented)
        ax.set_title(f"K = {K}: RMSE {rmse:.1f}")
        summary["image_segmentation"][str(K)] = {
            "rmse": rmse, "iterations": result.n_iter,
            "colors": int(len(np.unique(segmented.reshape(-1, 3), axis=0))),
        }
    for ax in axes:
        ax.axis("off")
    finish(fig, "image_segmentation", results, saved)


OVERLAP_SCENARIOS = (
    (6.0, (1.0, 1.0)), (3.0, (1.0, 1.0)), (1.5, (1.0, 1.0)),
    (6.0, (0.5, 0.5)), (6.0, (2.0, 2.0)), (6.0, (0.5, 2.0)),
)


def gaussian_overlap(results, saved, summary):
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.0), sharex=True, sharey=True,
                             layout="constrained")
    summary["gaussian_overlap"] = []
    for ax, (distance, std) in zip(axes.flat, OVERLAP_SCENARIOS):
        means = np.array([[-distance / 2, 0.0], [distance / 2, 0.0]])
        X, y = generate_gaussian_clouds(means, 200, std=std, rng=2026)
        result = min((kmeans(X, 2, rng=seed) for seed in SEEDS[:5]), key=lambda r: r.inertia)
        _, aligned, accuracy = best_agreement(y, result.labels, 2)
        for k in range(2):
            ax.scatter(*X[aligned == k].T, s=8, alpha=0.6, color=PALETTE[k],
                       marker=MARKERS[k], linewidths=0)
        wrong = X[aligned != y]
        ax.scatter(*wrong.T, s=26, facecolors="none", edgecolors="black", linewidths=0.6)
        ax.scatter(*result.centers.T, marker="X", s=60, c="black", edgecolors="white",
                   linewidths=0.6, zorder=4)
        ax.scatter(*means.T, marker="+", s=70, c="#CC00AA", linewidths=1.4, zorder=5)
        sigma = f"σ = {std[0]:g}" if std[0] == std[1] else f"σ₀ = {std[0]:g}, σ₁ = {std[1]:g}"
        ax.set_title(f"d = {distance:g}, {sigma}\nagreement = {100 * accuracy:.2f} %")
        summary["gaussian_overlap"].append(
            {"distance": distance, "std": list(std), "agreement": accuracy,
             "inertia": result.inertia})
    for ax in axes[1]:
        ax.set_xlabel("$x_1$")
    for ax in axes[:, 0]:
        ax.set_ylabel("$x_2$")
    finish(fig, "gaussian_overlap", results, saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    args = parser.parse_args()
    saved, summary = [], {}
    with plt.rc_context(STYLE):
        two_clusters(args.results, saved, summary)
        six_clusters(args.results, saved, summary)
        choice_of_k(args.results, saved, summary)
        image_segmentation(args.results, saved, summary)
        gaussian_overlap(args.results, saved, summary)
    assert sorted(path.stem for path in saved) == sorted(FIGURES)
    (args.results / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.assets.mkdir(parents=True, exist_ok=True)
    for path in saved:
        shutil.copy(path, args.assets / path.name)
    print(f"{len(saved)} figures written to {args.assets} and {args.results / 'figures'}")


if __name__ == "__main__":
    main()
