"""Shared computations for the bulk perturbation validation notebooks."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


MATRIX_FILES = (
    "inferred_interaction_matrix_full_0_to_3.npy",
    "inferred_interaction_matrix_full_3_to_5.npy",
    "inferred_interaction_matrix_full_5_to_7.npy",
    "inferred_interaction_matrix_full_7_to_9.npy",
    "inferred_interaction_matrix_full_9_to_12.npy",
    "inferred_interaction_matrix_full_12_to_16.npy",
)


def gene_key(values):
    return values.astype(str).str.replace(r"\.\d+$", "", regex=True).str.strip().str.upper()


def top_edge_threshold(matrix, fraction=0.01):
    values = np.abs(np.asarray(matrix)).ravel()
    n_keep = max(1, int(fraction * values.size))
    return float(np.partition(values, values.size - n_keep)[values.size - n_keep])


def load_global_network(matrix_dir):
    """Sum the six temporal networks and return its top-1% threshold."""
    matrix_dir = Path(matrix_dir)
    global_matrix = np.zeros_like(np.load(matrix_dir / MATRIX_FILES[0], mmap_mode="r"))
    for filename in MATRIX_FILES:
        global_matrix += np.load(matrix_dir / filename, mmap_mode="r")
    return global_matrix, top_edge_threshold(global_matrix)


def mapped_bulk_table(bulk, mapping, model_genes):
    bulk = bulk.copy()
    bulk["human_gene"] = gene_key(bulk["gene"])
    mapped = bulk.merge(mapping, on="human_gene", how="inner")
    mapped = mapped.loc[~mapped["mouse_gene"].duplicated(keep=False)].copy()

    model_lookup = pd.Series(model_genes, index=gene_key(pd.Series(model_genes)))
    mapped["gene"] = mapped["mouse_gene"].map(model_lookup)
    mapped = mapped[mapped["gene"].notna()].copy()
    mapped["oriented_log2FC"] = -mapped["log2FoldChange"]
    mapped["testable"] = mapped["padj"].notna() & mapped["oriented_log2FC"].notna()
    mapped["significant"] = mapped["testable"] & mapped["padj"].lt(0.05)
    mapped["experimental_sign"] = np.sign(mapped["oriented_log2FC"]).astype(int)
    return mapped


def prepare_validation(tf, bulk, mapping, model_genes, global_matrix, threshold):
    mapped = mapped_bulk_table(bulk, mapping, model_genes)
    table = pd.DataFrame({"gene": model_genes}).merge(
        mapped[["gene", "log2FoldChange", "stat", "testable", "significant", "experimental_sign"]],
        on="gene",
        how="left",
    )
    table["testable"] = table["testable"].eq(True)
    table["significant"] = table["significant"].eq(True)
    table["experimental_sign"] = table["experimental_sign"].fillna(0).astype(int)

    tf_index = model_genes.str.upper().get_loc(tf.upper())
    table["score"] = np.asarray(global_matrix[tf_index]).ravel()
    table["predicted"] = (table["score"].abs() >= threshold) & table["score"].ne(0)

    return {
        "bulk": bulk,
        "all_genes": table,
        "testable_genes": table[table["testable"]].copy().reset_index(drop=True),
    }


def overlap_statistics(result):
    table = result["testable_genes"]
    predicted = table["predicted"]
    responsive = table["significant"]
    contingency = np.array([
        [int((predicted & responsive).sum()), int((predicted & ~responsive).sum())],
        [int((~predicted & responsive).sum()), int((~predicted & ~responsive).sum())],
    ])
    odds_ratio, p_value = fisher_exact(contingency, alternative="greater")
    overlap = int((predicted & responsive).sum())
    expected = predicted.sum() * responsive.sum() / len(table)
    return {
        "universe": len(table),
        "predictions": int(predicted.sum()),
        "DEGs": int(responsive.sum()),
        "overlap": overlap,
        "expected": expected,
        "fold_enrichment": overlap / expected,
        "odds_ratio": odds_ratio,
        "p_value": p_value,
        "contingency": contingency,
    }


def sign_statistics(result):
    table = result["testable_genes"]
    recovered = table[table["predicted"] & table["significant"]]
    predicted_sign = np.sign(recovered["score"]).astype(int)
    experimental_sign = recovered["experimental_sign"].astype(int)
    contingency = pd.crosstab(predicted_sign, experimental_sign).reindex(
        index=[1, -1], columns=[1, -1], fill_value=0
    )
    same = int(contingency.loc[1, 1] + contingency.loc[-1, -1])
    total = int(contingency.to_numpy().sum())
    expected = float(
        (contingency.sum(axis=1).to_numpy() * contingency.sum(axis=0).to_numpy()).sum()
        / total
    )
    odds_ratio, p_value = fisher_exact(contingency.to_numpy(), alternative="greater")
    return {
        "recovered": total,
        "same_sign": same,
        "observed_fraction": same / total,
        "expected_same_sign": expected,
        "expected_fraction": expected / total,
        "odds_ratio": odds_ratio,
        "p_value": p_value,
        "contingency": contingency,
    }


def recovery_curves(result):
    table = result["testable_genes"]
    predictions = table[table["predicted"]].sort_values(
        "score", key=lambda values: values.abs(), ascending=False
    )
    bulk_degs = table[table["significant"]].sort_values(
        "stat", key=lambda values: values.abs(), ascending=False
    )
    model_to_human = pd.DataFrame({
        "rank": np.arange(1, len(predictions) + 1),
        "observed": predictions["significant"].cumsum(),
        "expected": np.arange(1, len(predictions) + 1) * table["significant"].mean(),
    })
    human_to_model = pd.DataFrame({
        "rank": np.arange(1, len(bulk_degs) + 1),
        "observed": bulk_degs["predicted"].cumsum(),
        "expected": np.arange(1, len(bulk_degs) + 1) * table["predicted"].mean(),
    })
    return model_to_human, human_to_model


def retention_summary(result):
    bulk = result["bulk"]
    all_genes = result["all_genes"]
    common = result["testable_genes"]
    return {
        "mouse_model_genes": len(all_genes),
        "human_bulk_genes": bulk["gene"].nunique(),
        "common_testable_genes": len(common),
        "mouse_top1_targets": int(all_genes["predicted"].sum()),
        "mouse_top1_targets_common": int(common["predicted"].sum()),
        "human_DEGs": int(bulk["padj"].lt(0.05).sum()),
        "human_DEGs_common": int(common["significant"].sum()),
    }


def target_validation_table(result):
    """Return the two evidence sources and their underlying numerical values."""
    table = result["testable_genes"].sort_values("gene")
    return pd.DataFrame({
        "target_gene": table["gene"],
        "KD_log2FC": table["log2FoldChange"],
        "experimental_evidence": np.select(
            [table["significant"] & table["experimental_sign"].gt(0),
             table["significant"] & table["experimental_sign"].lt(0)],
            ["Activation", "Repression"],
            default="None",
        ),
        "TRICOT_global_score": table["score"],
        "TRICOT_prediction": np.select(
            [table["predicted"] & table["score"].gt(0),
             table["predicted"] & table["score"].lt(0)],
            ["Activation", "Repression"],
            default="None",
        ),
    }).reset_index(drop=True)
