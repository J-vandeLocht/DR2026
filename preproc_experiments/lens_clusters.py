"""Cluster the lens (fundus) annotations on (radius_x, radius_y).

Motivation: the lens-swap augmentation (lens_swap.swap_lens) warps one frame's
lens onto another frame; that only looks realistic when both lenses have a
similar size, so frames are grouped into k size clusters and swaps happen
within a cluster.
"""

import numpy as np


def kmeans_2d(points, k, seed=0, iters=100):
    """Small deterministic k-means on 2D points (numpy only, fixed seed).

    Returns (labels, centers). Initial centres are the k points farthest apart
    (k-means++-like seeding with a fixed RNG) so the result is reproducible.
    """
    rng = np.random.RandomState(seed)
    n = len(points)
    k = min(k, n)  # never more clusters than points
    first = rng.randint(n)
    centers = [points[first]]
    for _ in range(1, k):
        d = np.min(((points[:, None, :] - np.array(centers)[None, :, :]) ** 2).sum(-1), axis=1)
        total = d.sum()
        if total <= 0:  # all remaining points identical to a center
            centers.append(points[rng.randint(n)])
        else:
            centers.append(points[rng.choice(n, p=d / total)])
    centers = np.array(centers)
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        dist = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        new_labels = dist.argmin(axis=1)
        if (new_labels == labels).all():
            break
        labels = new_labels
        for c in range(k):
            if (labels == c).any():
                centers[c] = points[labels == c].mean(axis=0)
    return labels, centers


def cluster_annotations(df, k, seed=0):
    """Cluster rows of the annotation CSV on (radius_x, radius_y).

    Adds columns: cluster, r_mean. Returns (df, centers) with centers sorted
    by mean radius so cluster 0 is the smallest lens."""
    pts = df[["radius_x", "radius_y"]].to_numpy(dtype=float)
    k = min(k, len(df))  # never more clusters than points
    labels, centers = kmeans_2d(pts, k, seed=seed)
    order = np.argsort(centers.mean(axis=1))
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    df = df.copy()
    df["cluster"] = remap[labels]
    df["r_mean"] = pts.mean(axis=1)
    centers = centers[order]
    return df, centers
