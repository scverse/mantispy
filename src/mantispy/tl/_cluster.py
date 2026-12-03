from __future__ import annotations

import numbers
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd
from anndata import AnnData

from mantispy._core._reduce import representation
from mantispy._core.logging import get_logger
from mantispy._core.mutation import inplace_or_copy

METHODS = ("hierarchical", "leiden")
#: The graphs of a ``neighbors_key`` record :func:`cluster` can partition with ``method="leiden"``.
GRAPHS = ("connectivities", "diffusion")

_DOMINANT_SHARE = 0.8


def _warn_if_degenerate(labels: np.ndarray) -> None:
    """Warn when one cluster holds more than 80% of the rows."""
    counts = pd.Series(labels).value_counts()
    n_obs = int(counts.sum())
    if n_obs == 0:
        return
    share = counts.iloc[0] / n_obs
    if share > _DOMINANT_SHARE:
        get_logger().warning(
            "cluster: one cluster holds %.0f%% of rows, so the clustering may be degenerate",
            100 * share,
            deep="try a different method or resolution",
        )


def _auto_cut(linkage_matrix: np.ndarray, distances: np.ndarray, max_clusters: int) -> tuple[np.ndarray, float, float]:
    """The fcluster labels whose silhouette is best over the candidate cluster counts.

    Returns the winning labels, the height the tree is cut at for that count, and the silhouette that won.
    A single observation, or distances with no spread, has no cut to make.
    """
    from scipy.cluster.hierarchy import fcluster
    from scipy.spatial.distance import squareform
    from sklearn.metrics import silhouette_score

    square = squareform(distances)
    heights = linkage_matrix[:, 2]
    n_obs = square.shape[0]
    best_labels, best_k, best_score = np.ones(n_obs, dtype=np.int64), 1, float("nan")
    for k in range(2, max_clusters + 1):
        labels = fcluster(linkage_matrix, k, criterion="maxclust")
        # A cut can return fewer groups than asked for when merges tie; score only the counts it actually made.
        n_labels = len(set(labels))
        if n_labels < 2:
            continue
        score = float(silhouette_score(square, labels, metric="precomputed"))
        if np.isnan(best_score) or score > best_score:
            best_labels, best_k, best_score = labels, n_labels, score

    # The height that separates best_k clusters sits between the last merge kept and the first merge cut.
    cut = float("nan")
    if best_k >= 2:
        below, above = n_obs - best_k - 1, n_obs - best_k
        cut = float((heights[below] + heights[above]) / 2)
    return best_labels, cut, best_score


def _stability_cut(
    linkage_matrix: np.ndarray,
    max_clusters: int,
    window: tuple[float, float] | None = None,
) -> tuple[np.ndarray, float, float]:
    """The cut height whose cluster membership is most stable across nearby heights.

    Each height scores as the fraction of observations that sit in a cluster whose exact membership also occurs at the neighboring grid heights, in [0, 1], smoothed with a short moving average.
    Returns the labels at the winning height, that height, and its stability score.
    A tree with no height spread, or a grid with no scored cut, falls back to a single cluster with nan cut and score.

    Without a ``window`` the scored cuts are bounded to 2 to ``max_clusters`` clusters, so the all-in-one-cluster coarse top and the near-all-singletons bottom cannot win; this mirrors the bounded correlation window Rohban 2017 swept.

    ``window`` is an optional ``(low, high)`` height band the sweep is clipped to; ``None`` sweeps the full height range.
    A window that does not overlap the tree's height range raises a ValueError.
    With a window the height band bounds the sweep at both ends and the ``max_clusters`` ceiling is dropped; only the 2-or-more-clusters floor is kept, so a windowed cut may return more than ``max_clusters`` clusters.
    The window alone excludes the near-all-singletons bottom, so its low edge must sit above the near-singleton region or a near-singleton cut can be selected.
    """
    from scipy.cluster.hierarchy import fcluster

    n_steps, ma_frac = 200, 0.05
    n_obs = int(linkage_matrix.shape[0]) + 1
    heights = linkage_matrix[:, 2]
    lo, hi = float(heights.min()), float(heights.max())
    if window is not None:
        w_lo, w_hi = max(lo, float(window[0])), min(hi, float(window[1]))
        if not w_hi > w_lo:
            raise ValueError(f"stability_window {window} does not overlap the tree height range [{lo:.3g}, {hi:.3g}]")
        lo, hi = w_lo, w_hi
    if not hi > lo:
        return np.ones(n_obs, dtype=np.int64), float("nan"), float("nan")
    grid = np.linspace(lo, hi, n_steps)
    parts = [fcluster(linkage_matrix, h, criterion="distance") for h in grid]
    sets = [{frozenset(np.flatnonzero(p == c).tolist()) for c in np.unique(p)} for p in parts]
    upper = n_obs if window is not None else max_clusters
    raw = np.zeros(n_steps)
    for i in range(1, n_steps - 1):
        cur = sets[i]
        if not (2 <= len(cur) <= upper):
            continue
        agree = sum(len(c) for c in cur if c in sets[i - 1]) + sum(len(c) for c in cur if c in sets[i + 1])
        raw[i] = agree / 2 / n_obs
    w = max(1, int(n_steps * ma_frac)) | 1
    # clip keeps the smoothed score in [0, 1] against convolution rounding.
    smooth = np.clip(np.convolve(raw, np.ones(w) / w, mode="same"), 0.0, 1.0)
    if not smooth.any():
        return np.ones(n_obs, dtype=np.int64), float("nan"), float("nan")
    best = int(np.argmax(smooth[1:-1])) + 1
    return parts[best], float(grid[best]), float(smooth[best])


def _leiden_on_diffusion(
    adata: AnnData, operator: Any, resolution: float, seed: int, key_added: str, neighbors_key: str
) -> None:
    """Partition the symmetrised diffusion operator, self-loops kept, as ``leidenalg`` does Brieflow's.

    The graph holds each pair once and each self-loop once, the graph :meth:`igraph.Graph.Weighted_Adjacency` builds
    from the symmetric matrix; scanpy's builder would add every pair in both directions.
    """
    try:
        import igraph
        import leidenalg
    except ImportError as error:
        raise ImportError("graph='diffusion' needs the leidenalg and igraph packages: pip install leidenalg") from error
    import scipy.sparse as sp

    matrix = sp.csr_matrix(operator).astype(np.float64)
    upper = sp.triu((matrix + matrix.T) / 2.0).tocoo()
    keep = upper.data != 0
    rows, cols, weights = upper.row[keep], upper.col[keep], upper.data[keep]
    order = np.lexsort((cols, rows))
    network = igraph.Graph(n=adata.n_obs, edges=np.column_stack([rows[order], cols[order]]).tolist(), directed=False)
    network.es["weight"] = weights[order].tolist()
    partition = leidenalg.find_partition(
        network,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=resolution,
        n_iterations=-1,
        seed=int(seed),
    )
    labels = np.asarray(partition.membership)
    adata.obs[key_added] = pd.Categorical(labels.astype(str), categories=[str(c) for c in range(labels.max() + 1)])
    adata.uns[key_added] = {
        "params": {
            "resolution": resolution,
            "n_iterations": -1,
            "random_state": int(seed),
            "neighbors_key": neighbors_key,
            "graph": "diffusion",
        },
        "modularity": float(partition.modularity),
    }


@inplace_or_copy(expects="aggregate")
def cluster(
    adata: AnnData,
    use_rep: str | None = "X_pca",
    method: str = "hierarchical",
    linkage: str = "average",
    metric: str = "correlation",
    distance_cut: float | None = None,
    n_clusters: int | None = None,
    criterion: Literal["silhouette", "stability"] = "silhouette",
    resolution: float = 1.0,
    key_added: str = "cluster",
    copy: bool = False,
    *,
    stability_window: tuple[float, float] | None = None,
    neighbors_key: str | None = None,
    graph: Literal["connectivities", "diffusion"] = "connectivities",
    seed: int = 0,
) -> AnnData | None:
    """Cluster the profiles and store the labels, with the linkage tree for a dendrogram.

    Args:
        adata: Profiles to cluster, normally one consensus profile per perturbation from :func:`~mantispy.tl.consensus`.
        use_rep: Cluster ``obsm[use_rep]`` (an embedding such as :func:`~scanpy.pp.pca` writes) instead of ``X``, or ``None`` for ``X``.
        method: ``"hierarchical"`` (the default) builds a linkage tree with scipy; ``"leiden"`` delegates to :func:`scanpy.tl.leiden` on the neighbors graph, or to ``leidenalg`` with ``graph="diffusion"``, and stores no tree.
        linkage: The scipy linkage method for ``method="hierarchical"``, for example ``"average"``, ``"complete"`` or ``"ward"``.
        metric: The scipy pairwise distance for ``method="hierarchical"``.
            ``"correlation"`` is ``1 - Pearson`` between profiles.
        distance_cut: Cut the tree at this height.
            Mutually exclusive with ``n_clusters``; ``method="hierarchical"`` only.
        n_clusters: Cut the tree into this many clusters.
            Mutually exclusive with ``distance_cut``; ``method="hierarchical"`` only.
        criterion: Which score picks the automatic cut for ``method="hierarchical"``: ``"silhouette"`` (the default) keeps the cut with the best silhouette, ``"stability"`` keeps the cut whose cluster membership is most stable across nearby heights.
            Ignored when ``distance_cut`` or ``n_clusters`` is given, or when ``method != "hierarchical"``.
        resolution: The Leiden resolution for ``method="leiden"``, passed to :func:`scanpy.tl.leiden`, or to ``leidenalg`` with ``graph="diffusion"``; higher values give more clusters.
        key_added: ``obs`` column the labels are written to.
        copy: Return a modified copy instead of mutating in place.
        stability_window: Optional ``(low, high)`` height band the ``criterion="stability"`` sweep is restricted to, in the same height units as ``distance_cut`` (for ``metric="correlation"``, height is ``1 - correlation``, so the correlation window 0.4 to 0.7 is ``(0.3, 0.6)``).
            ``None`` (the default) sweeps the full height range.
            Whenever provided it is validated for shape; it is only applied to the ``criterion="stability"`` automatic cut.
        neighbors_key: For ``method="leiden"``, cluster on the graph a previous call stored under this ``uns`` key,
            such as the affinity :func:`~mantispy.tl.phate` writes under its ``key_added``, instead of building a
            kNN graph with :func:`scanpy.pp.neighbors`; ``use_rep`` is then unused.
            ``None`` (the default) builds the kNN graph.
        graph: Which graph of the ``neighbors_key`` record to cluster on.
            ``"connectivities"`` (the default) is the symmetric graph without self-loops that every such record
            holds, clustered by :func:`scanpy.tl.leiden`.
            ``"diffusion"`` is the diffusion operator :func:`~mantispy.tl.phate` writes with ``store_diffusion=True``,
            symmetrised as ``(P + P.T) / 2`` with its self-loops kept, and partitioned by ``leidenalg`` under the
            modularity with ``resolution`` (``RBConfigurationVertexPartition``), iterated until it no longer improves:
            the graph and partition of Brieflow's PHATE clustering, which needs the ``leidenalg`` package.
            The two graphs weigh the same neighbours differently, so one resolution can give a different number of
            clusters on each; on this one the clusters are numbered from the largest.
            The labels equal Brieflow's for the same graph, resolution and seed only under the same ``leidenalg``
            version: 0.11 and 0.12 partition the same graph with the same seed differently.
            Brieflow's ``phate.PHATE`` also reduces an input of more than 100 columns to 100 by a randomised PCA
            before it builds the graph, a step :func:`~mantispy.tl.phate` does not take, so on a wider input the graphs
            differ; the labels were checked equal on inputs of at most 100 columns and fewer rows than ``n_landmark``.
        seed: Seed for ``method="leiden"``, an integer in ``[0, 2**31)``: for the neighbour search and Leiden, or
            ``leidenalg`` on ``graph="diffusion"``.
            The bound is below :func:`~mantispy.tl.phate`'s ``2**32`` because ``leidenalg`` before 0.12 takes only a
            signed 32-bit seed.
            ``0``, the default, is scanpy's own.
            ``method="hierarchical"`` has no randomness.

    Returns:
        ``None``, or the modified copy.
        Writes categorical cluster labels to ``obs[key_added]``.
        For ``method="hierarchical"`` it also writes the linkage matrix to ``uns["mantispy"][key_added + "_linkage"]`` and, to ``uns["mantispy"][key_added]``, a summary with ``n_clusters``, ``distance_cut``, ``metric``, ``linkage``, ``silhouette``, ``stability`` and the ``labels`` the tree's leaves carry, in the object's row order, so :func:`~mantispy.pl.dendrogram` can label them.
        ``silhouette`` is set only when the automatic ``criterion="silhouette"`` cut ran.
        ``stability`` is set when the ``criterion="stability"`` auto-cut selects an in-range cut, and stays ``nan`` on the degenerate fallback (a flat tree or no in-range cut).
        The score that did not run stays ``nan``.

    Raises:
        KeyError: ``uns[neighbors_key]`` does not name a graph in ``obsp``, or not the one ``graph`` asks for.
        ImportError: ``graph="diffusion"`` without the ``leidenalg`` package.
        ValueError: ``method`` is not one of ``METHODS``, ``graph`` is not one of ``GRAPHS`` or is ``"diffusion"`` without a ``neighbors_key``, ``seed`` is not a whole number in ``[0, 2**31)``, ``neighbors_key`` is given without ``method="leiden"`` or equals ``key_added``, both ``distance_cut`` and ``n_clusters`` are given, ``criterion`` is not ``"silhouette"`` or ``"stability"``, ``stability_window`` is not a length-2 ``(low, high)`` pair of numbers with ``low < high`` or does not overlap the tree's height range, or the object has fewer than two rows to cluster.

    Notes:
        With neither ``distance_cut`` nor ``n_clusters`` the granularity is chosen automatically.
        With ``criterion="silhouette"`` the tree is cut into 2 to ``min(n_obs - 1, 25)`` clusters and the cut with the best silhouette is kept.
        With ``criterion="stability"`` a grid of cut heights is swept and the height whose cluster membership recurs most at neighboring heights is kept, the way Rohban 2017 cut their dendrogram.
        Pass ``stability_window`` to restrict that sweep to a height band, so the wide plateau of a few huge clusters near the top of the tree cannot trivially win and collapse the cut; it only affects ``criterion="stability"``.
        Within a window the criterion favors the finest perfectly-stable cut, since the exact-membership stability saturates to 1.0 across a stable plateau.
        With a window the sweep is bounded at both ends by the window rather than by the ``min(n_obs - 1, 25)`` cluster ceiling, so a windowed stability cut may return more than 25 clusters; only the two-or-more-clusters floor is kept, so set the window low edge above the near-singleton region of the tree or a near-singleton cut can be selected.
        Rank clusters by the biology they recover rather than trusting the count, since neither score sees biology.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if distance_cut is not None and n_clusters is not None:
        raise ValueError("pass at most one of distance_cut and n_clusters, not both")
    if criterion not in ("silhouette", "stability"):
        raise ValueError(f"criterion must be 'silhouette' or 'stability', got {criterion!r}")
    if stability_window is not None:
        if not (
            isinstance(stability_window, tuple)
            and len(stability_window) == 2
            and all(isinstance(v, numbers.Real) for v in stability_window)
        ):
            raise ValueError(f"stability_window must be a (low, high) pair of numbers, got {stability_window!r}")
        if not stability_window[0] < stability_window[1]:
            raise ValueError(f"stability_window must have low < high, got {stability_window!r}")
    if neighbors_key is not None and method != "leiden":
        raise ValueError(f"neighbors_key is a graph for method='leiden', got method={method!r}")
    if graph not in GRAPHS:
        raise ValueError(f"graph must be one of {GRAPHS}, got {graph!r}")
    if graph != "connectivities" and neighbors_key is None:
        raise ValueError(f"graph={graph!r} is read from a neighbors_key record; pass neighbors_key, such as 'phate'")
    if not (isinstance(seed, numbers.Integral) and not isinstance(seed, bool) and 0 <= seed < 2**31):
        raise ValueError(f"seed must be a whole number in [0, 2**31), got {seed!r}")
    if adata.n_obs < 2:
        raise ValueError(f"clustering needs at least two rows, got {adata.n_obs}")

    if method == "leiden":
        import scanpy as sc

        if neighbors_key is not None:
            if key_added == neighbors_key:
                raise ValueError(f"key_added={key_added!r} would overwrite the graph record it clusters on")
            entry = adata.uns.get(neighbors_key)
            obsp_key = entry.get(f"{graph}_key") if isinstance(entry, Mapping) else None
            if obsp_key is None or obsp_key not in adata.obsp:
                hint = (
                    "run mt.tl.phate with store_diffusion=True"
                    if graph == "diffusion"
                    else "run mt.tl.phate or sc.pp.neighbors with that key"
                )
                raise KeyError(f"uns has no graph {neighbors_key!r} with its {graph}; {hint}")
            if graph == "diffusion":
                _leiden_on_diffusion(adata, adata.obsp[obsp_key], resolution, seed, key_added, neighbors_key)
                _warn_if_degenerate(adata.obs[key_added].to_numpy())
                return None
            graph_args = {"use": f"obsp.{obsp_key}"}
        elif use_rep is not None and use_rep not in adata.obsm:
            raise KeyError(f"obsm has no representation {use_rep!r}; run sc.pp.pca first, or pass use_rep=None")
        else:
            # scanpy would read None as X_pca, or compute it, on more than 50 features.
            sc.pp.neighbors(adata, use_rep="X" if use_rep is None else use_rep, random_state=seed)
            graph_args = {}
        sc.tl.leiden(
            adata,
            resolution=resolution,
            key_added=key_added,
            flavor="igraph",
            n_iterations=2,
            directed=False,
            random_state=seed,
            **graph_args,
        )
        _warn_if_degenerate(adata.obs[key_added].to_numpy())
        return None

    from scipy.cluster.hierarchy import fcluster
    from scipy.cluster.hierarchy import linkage as scipy_linkage
    from scipy.spatial.distance import pdist

    values = representation(adata, use_rep)
    distances = pdist(values, metric=metric)  # type: ignore[call-overload]
    if not np.all(np.isfinite(distances)):
        raise ValueError(
            f"the {metric!r} distance is not finite for every pair (a constant or degenerate profile); "
            "drop such profiles, or choose another metric."
        )
    linkage_matrix = scipy_linkage(distances, method=linkage)  # type: ignore[arg-type]

    silhouette = float("nan")
    stability = float("nan")
    max_clusters = min(adata.n_obs - 1, 25)
    if n_clusters is not None:
        labels = fcluster(linkage_matrix, n_clusters, criterion="maxclust")
        cut = float("nan")
    elif distance_cut is not None:
        labels = fcluster(linkage_matrix, distance_cut, criterion="distance")
        cut = float(distance_cut)
    elif criterion == "silhouette":
        labels, cut, silhouette = _auto_cut(linkage_matrix, distances, max_clusters)
    else:
        labels, cut, stability = _stability_cut(linkage_matrix, max_clusters, window=stability_window)
    chosen = int(len(set(labels)))

    adata.obs[key_added] = pd.Categorical([str(label) for label in labels])
    store = adata.uns.setdefault("mantispy", {})
    store[f"{key_added}_linkage"] = np.asarray(linkage_matrix, dtype=float)
    store[key_added] = {
        "n_clusters": chosen,
        "distance_cut": cut,
        "metric": metric,
        "linkage": linkage,
        "silhouette": silhouette,
        "stability": stability,
        "labels": [str(name) for name in adata.obs_names],
    }
    _warn_if_degenerate(labels)
    return None
