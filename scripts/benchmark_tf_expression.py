"""Summarize log-normalized expression of perturbed TFs, weighting time points equally."""

from pathlib import Path

import anndata as ad
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def summarize(dataset):
    adata = ad.read_h5ad(ROOT / "data" / dataset / "ready" / f"{dataset}_benchmark.h5ad")
    perturbed = adata.varp["interactions"].getnnz(axis=1) > 0
    expression = adata[:, perturbed].to_df().astype(float)
    by_time = expression.groupby(adata.obs["time"]).mean()
    return pd.DataFrame({
        "mean_log_expression": by_time.mean(),
        "temporal_sd": by_time.std(ddof=0),
    }).sort_index()


if __name__ == "__main__":
    tables = {"B-cell": summarize("bcell"), "Atherosclerosis": summarize("cad")}
    pd.concat(tables, names=["dataset", "TF"]).to_csv(ROOT / "benchmark_results/perturbed_tf_expression.csv", float_format="%.6f")
