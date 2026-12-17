"""Shared execution logic for the separate GENIE3 and GRNBoost2 models."""

from __future__ import annotations

import numpy as np


def _edge_table_to_matrix(network, genes: list[str]) -> np.ndarray:
    index = {gene: position for position, gene in enumerate(genes)}
    matrix = np.zeros((len(genes), len(genes)), dtype=float)
    for regulator, target, importance in network[
        ["TF", "target", "importance"]
    ].itertuples(index=False, name=None):
        if regulator in index and target in index:
            matrix[index[regulator], index[target]] = importance
    return matrix


def run_arboreto(dataset, algorithm, temporal: bool, seed=None):
    """Run one Arboreto algorithm globally or on consecutive time windows."""
    adata = dataset.get_adata()
    genes = adata.var.index.astype(str).tolist()

    def infer(block):
        edges = algorithm(
            expression_data=block.to_df(),
            verbose=True,
            tf_names="all",
            seed=seed,
        )
        return _edge_table_to_matrix(edges, genes)

    if not temporal:
        return infer(adata)

    time_points = adata.obs["time"].unique()
    value_type = type(time_points[0])
    ordered = list(map(value_type, sorted(map(float, time_points))))
    print("Sorted time points:", ordered)
    return [
        infer(adata[adata.obs["time"].isin([source, target])])
        for source, target in zip(ordered[:-1], ordered[1:])
    ]
