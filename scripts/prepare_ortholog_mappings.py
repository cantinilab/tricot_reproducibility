#!/usr/bin/env python3
"""Regenerate the human-to-mouse gene maps used by validation notebooks.

Each human bulk-DE gene is assigned to one ortholog present in the relevant
mouse dataset. When several mouse orthologs are present, the most detected one
is retained. The resulting maps replace the canonical files under
``experimental_validation/inputs``.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from gprofiler import GProfiler


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "experimental_validation" / "inputs"


def gene_key(value):
    return str(value).strip().upper()


def gprofiler_key(value):
    return re.sub(r"\.\d+$", "", gene_key(value))


def mouse_gene_stats(adata):
    matrix = adata.layers["counts"] if "counts" in adata.layers else adata.X
    matrix = sp.csr_matrix(matrix)
    return (
        pd.DataFrame({
            "mouse_gene": pd.Index(adata.var_names).map(gene_key),
            "detected_cells": np.asarray((matrix > 0).sum(axis=0)).ravel(),
            "total_counts": np.asarray(matrix.sum(axis=0)).ravel(),
        })
        .sort_values(["detected_cells", "total_counts", "mouse_gene"], ascending=[False, False, True])
        .drop_duplicates("mouse_gene")
        .set_index("mouse_gene")
    )


def map_genes(human_genes, mouse_stats):
    queries = sorted({gene_key(gene) for gene in human_genes})
    orthologs = GProfiler(return_dataframe=True).orth(
        organism="hsapiens", target="mmusculus",
        query=sorted({gprofiler_key(gene) for gene in queries}),
    )
    orthologs = orthologs.rename(columns={"incoming": "human_gene", "name": "mouse_gene"})
    orthologs["human_gene"] = orthologs["human_gene"].map(gprofiler_key)
    orthologs["mouse_gene"] = orthologs["mouse_gene"].map(gene_key)
    candidates = orthologs.groupby("human_gene")["mouse_gene"].apply(list).to_dict()
    mouse_genes = set(mouse_stats.index)

    rows = []
    for human_gene in queries:
        possible = list(dict.fromkeys(candidates.get(gprofiler_key(human_gene), [])))
        present = [gene for gene in possible if gene in mouse_genes]
        chosen = None
        if len(possible) == 1:
            chosen = present[0] if present else None
        elif len(possible) > 1 and len(present) == 1:
            chosen = present[0]
        elif len(present) > 1:
            chosen = mouse_stats.loc[present].sort_values(
                ["detected_cells", "total_counts", "mouse_gene"],
                ascending=[False, False, True],
            ).index[0]
        elif human_gene in mouse_genes:
            chosen = human_gene
        if chosen is not None:
            rows.append((human_gene, chosen))
    return pd.DataFrame(rows, columns=["human_gene", "mouse_gene"])


def prepare_cad_mapping():
    cad = sc.read_h5ad(ROOT / "data/cad/ready/cad_testcase.h5ad")
    cad_stats = mouse_gene_stats(cad)
    cad_human_genes = pd.concat([
        pd.read_csv(INPUT_DIR / "trps1_bulk_de.csv", usecols=["gene"]),
        pd.read_csv(INPUT_DIR / "tsc22d1_bulk_de.csv", usecols=["gene"]),
    ]).gene
    map_genes(cad_human_genes, cad_stats).to_csv(INPUT_DIR / "cad_human_mouse_orthologs.csv.gz", index=False)


def prepare_zeb2_mapping():
    zeb2 = sc.read_h5ad(ROOT / "data/cad/processed/zeb2.h5ad")
    samples = ["zeb2_tdt1", "zeb2_tdt2", "zeb2_tdt3", "wt_tdt1", "wt_tdt2", "wt_tdt3"]
    fmc_states = ["FMC-1", "FMC-2"]
    mask = (
        zeb2.obs["Sample"].astype(str).isin(samples)
        & zeb2.obs["predicted.celltype"].astype(str).isin(fmc_states)
    )
    zeb2_stats = mouse_gene_stats(zeb2[mask].copy())
    zeb2_human_genes = pd.read_csv(INPUT_DIR / "zeb2_bulk_de.csv", usecols=["gene"]).gene
    map_genes(zeb2_human_genes, zeb2_stats).to_csv(INPUT_DIR / "zeb2_human_mouse_orthologs.csv.gz", index=False)


def main():
    prepare_cad_mapping()
    prepare_zeb2_mapping()


if __name__ == "__main__":
    main()
