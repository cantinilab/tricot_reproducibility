"""Reference transport costs used by TRICOT."""

from __future__ import annotations

import math
import warnings

import numpy as np
import ot
import scipy.sparse as sps
import scipy.sparse.linalg as spla
import torch
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors


EPS = 1e-30


def euclidean_cost(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distances between the two snapshots."""
    return torch.cdist(torch.Tensor(x0), torch.Tensor(x1)) ** 2


def _self_tuning_weights(ids: np.ndarray, distances: np.ndarray):
    """Locally scaled Gaussian weights from Zelnik-Manor and Perona (2004)."""
    n_points, n_neighbors = ids.shape
    sigma = distances[:, -1]
    sigma_i = np.repeat(sigma, n_neighbors)
    sigma_j = sigma[ids.ravel()]
    weights = np.exp(-(distances.ravel() ** 2) / (sigma_i * sigma_j + EPS))
    rows = np.repeat(np.arange(n_points), n_neighbors).astype(np.int32)
    cols = ids.ravel().astype(np.int32)
    return rows, cols, weights.astype(np.float64)


def _build_graph(X: np.ndarray, k: int) -> sps.csr_matrix:
    """Build the symmetric, self-tuning kNN affinity graph."""
    neighbors = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(X)
    distances, ids = neighbors.kneighbors(X)

    # The data have no duplicated observations, so the first entry is self.
    rows, cols, weights = _self_tuning_weights(ids[:, 1:], distances[:, 1:])
    graph = sps.csr_matrix((weights, (rows, cols)), shape=(len(X), len(X)))
    return graph.maximum(graph.T)


def _connected_knn_graph(X: np.ndarray) -> tuple[sps.csr_matrix, int]:
    """Increase k until the graph is connected, or warn at the cap."""
    k = 1
    k_max = max(100, int(math.log2(len(X))) * 20)
    while True:
        graph = _build_graph(X, k)
        n_components = connected_components(
            graph, directed=False, return_labels=False
        )
        if n_components == 1:
            print(f"[geodesic] kNN graph connected at k={k}")
            return graph, k
        if k >= k_max:
            warnings.warn(
                f"kNN graph still has {n_components} components at k_max={k_max}; "
                "geodesic costs may be unreliable.",
                RuntimeWarning,
            )
            return graph, k
        k += 1


def _heat_kernel_eigendecomposition(laplacian: sps.csr_matrix) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute the low-frequency Laplacian modes."""
    if 128 >= min(laplacian.shape) - 1:
        eigenvalues, eigenvectors = np.linalg.eigh(laplacian.toarray())
    else:
        eigenvalues, eigenvectors = spla.eigsh(
            laplacian, k=129, which="SM"
        )
        order = np.argsort(eigenvalues)
        eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]

    eigenvalues = eigenvalues.astype(np.float64)
    eigenvectors = eigenvectors.astype(np.float64)
    tau = 1.0 / eigenvalues[1]
    return eigenvectors, eigenvalues, float(tau)


def geodesic_cost(
    x0: torch.Tensor,
    x1: torch.Tensor,
    remove_stationary_mode: bool = True,
) -> torch.Tensor:
    """Heat-kernel geodesic cost.

    ``remove_stationary_mode=False`` reproduces the
    ``geodesic_full`` control.
    """
    X = np.vstack(
        [
            x0.detach().cpu().numpy().astype(np.float64),
            x1.detach().cpu().numpy().astype(np.float64),
        ]
    )
    n_source = len(x0)
    graph, k = _connected_knn_graph(X)

    degree = np.asarray(graph.sum(axis=1)).ravel()
    inv_sqrt_degree = sps.diags(1.0 / np.sqrt(np.clip(degree, EPS, None)))
    laplacian = (
        sps.eye(len(X), dtype=np.float64)
        - inv_sqrt_degree @ graph @ inv_sqrt_degree
    )

    eigenvectors, eigenvalues, tau = _heat_kernel_eigendecomposition(laplacian)
    if remove_stationary_mode:
        eigenvectors, eigenvalues = eigenvectors[:, 1:], eigenvalues[1:]

    coefficients = np.exp(-tau * eigenvalues)
    retained = 10
    while coefficients[retained - 1] > 1e-3 and retained < 128:
        retained += 1

    coefficients = coefficients[:retained]
    eigenvectors = eigenvectors[:, :retained]
    print(
        f"[geodesic] k={k}, tau={tau:.3f}, "
        f"eigenvectors={retained}, last_coefficient={coefficients[-1]:.3g}"
    )

    source_modes = eigenvectors[:n_source]
    target_modes = eigenvectors[n_source:]
    heat_kernel = (source_modes * coefficients) @ target_modes.T
    heat_kernel = np.maximum(heat_kernel, EPS)
    cost = -4.0 * tau * np.log(heat_kernel)

    if np.isfinite(cost).mean() < 0.99:
        warnings.warn(
            "Some geodesic costs are NaN or infinite; check the kNN graph.",
            RuntimeWarning,
        )
    return torch.as_tensor(cost, dtype=torch.float32)


def get_sinkhorn_plan(cost: torch.Tensor, epsilon: float) -> np.ndarray:
    """Balanced Sinkhorn plan with uniform source and target marginals."""
    cost = cost.detach().cpu().numpy()
    n_source, n_target = cost.shape
    return ot.sinkhorn(
        np.ones(n_source) / n_source,
        np.ones(n_target) / n_target,
        cost,
        epsilon,
    )
