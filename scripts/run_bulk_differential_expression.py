#!/usr/bin/env python3
"""Regenerate the three bulk knockdown DE tables used for validation.

The paper notebooks read the frozen tables under
``experimental_validation/inputs``. Regeneration is written separately so that a
new PyDESeq2 build cannot silently replace those paper inputs.
"""

from pathlib import Path

import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "experimental_validation" / "regenerated_bulk_de"
EXPERIMENTS = [
    (
        "TRPS1",
        ROOT / "data/cad/validation/trps1_featurecounts.txt",
        "trps1_bulk_de.csv",
    ),
    (
        "TSC22D1",
        ROOT / "data/cad/validation/tsc22d1_featurecounts.txt",
        "tsc22d1_bulk_de.csv",
    ),
    (
        "ZEB2",
        ROOT / "data/cad/validation/zeb2_featurecounts.txt",
        "zeb2_bulk_de.csv",
    ),
]


def run_experiment(tf, counts_path, output_name):
    raw = pd.read_csv(counts_path, sep="\t", comment="#")
    sample_columns = list(raw.columns[6:])

    counts = raw[["Geneid", *sample_columns]]
    if counts["Geneid"].duplicated().any():
        counts = counts.groupby("Geneid", as_index=False).sum(numeric_only=True)
    counts = counts.set_index("Geneid").T
    counts = counts.loc[:, counts.sum(axis=0).ge(10)]
    counts.index.name = "sample"

    # The frozen featureCounts files contain three controls followed by three KDs.
    metadata = pd.DataFrame(
        {"condition": ["Control"] * 3 + ["KD"] * 3},
        index=counts.index,
    )
    dds = DeseqDataSet(
        counts=counts,
        metadata=metadata,
        design="~condition",
        refit_cooks=True,
        quiet=False,
    )
    dds.deseq2()
    stats = DeseqStats(dds, contrast=["condition", "KD", "Control"], quiet=False)
    stats.summary()
    stats.lfc_shrink(coeff="condition[T.KD]")

    result = stats.results_df.reset_index()
    result = result.rename(columns={result.columns[0]: "gene"})
    result = result[[
        "gene", "baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj",
    ]]
    output = OUTPUT_DIR / output_name
    result.to_csv(output, index=False)

    significant = result["padj"].lt(0.05)
    return {
        "TF": tf,
        "samples": len(counts),
        "genes_after_count_filter": len(result),
        "genes_with_padj": int(result["padj"].notna().sum()),
        "DEGs_FDR_0.05": int(significant.sum()),
        "up_after_KD": int((significant & result["log2FoldChange"].gt(0)).sum()),
        "down_after_KD": int((significant & result["log2FoldChange"].lt(0)).sum()),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = [run_experiment(*experiment) for experiment in EXPERIMENTS]
    pd.DataFrame(summary).to_csv(OUTPUT_DIR / "bulk_de_summary.csv", index=False)


if __name__ == "__main__":
    main()
