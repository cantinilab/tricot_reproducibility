from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark.naming import normalize_transition_label
from src.benchmark.types import PredictionBundle
from src.utils.plots import plot_signed_matrix


def save_full_matrices(bundle: PredictionBundle, output_dir: Path) -> None:
    """Persist the inferred matrices as `.npy` artifacts for later evaluation or notebook use.

    Temporal bundles are saved one file per transition, while static bundles save a single matrix.
    """
    if bundle.is_temporal:
        labels = bundle.transition_labels
        for tp, mat in enumerate(bundle.matrices):
            np.save(
                output_dir / f"inferred_interaction_matrix_full_{normalize_transition_label(labels[tp])}.npy",
                mat,
            )
    else:
        np.save(output_dir / "inferred_interaction_matrix_full.npy", bundle.matrices[0])


def save_boolode_matrix_images_zip(bundle: PredictionBundle, output_dir: Path) -> None:
    """Render quick signed-matrix PNGs for BoolODE-style inspection and zip them as one artifact.

    This is only a visualization convenience and is not used by the core metric computations.
    """
    image_dir = output_dir / "boolode_matrix_images"
    image_dir.mkdir(exist_ok=True)

    labels = bundle.transition_labels
    for tp, matrix in enumerate(bundle.matrices):
        label = labels[tp]
        plot_signed_matrix(
            matrix,
            f"{bundle.dataset_name} transition {label}",
            image_dir / f"transition_{normalize_transition_label(label)}.png",
        )

    plot_signed_matrix(bundle.global_matrix, f"{bundle.dataset_name} global", image_dir / "global.png")

    zip_path = output_dir / "boolode_matrix_images.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for png_path in sorted(image_dir.glob("*.png")):
            zf.write(png_path, arcname=png_path.name)

    for png_path in image_dir.glob("*.png"):
        png_path.unlink()
    image_dir.rmdir()


def interaction_matrix_to_ranked_list(
    inferred_matrix: np.ndarray,
    row_names: list[str],
    col_names: list[str],
    tf_set: set[str] | None = None,
) -> pd.DataFrame:
    """Convert one matrix into a ranked edge list ordered by absolute interaction strength.

    This feeds the CSV artifacts used for downstream inspection in notebooks or validation scripts.
    """
    rows, cols = np.nonzero(inferred_matrix)
    if len(rows) == 0:
        return pd.DataFrame(columns=["gene1", "gene2", "strength", "sign"])

    values = inferred_matrix[rows, cols]
    strengths = np.abs(values).astype(np.float32, copy=False)
    signs = np.sign(values).astype(np.int8, copy=False)
    order = np.argsort(-strengths)
    rows, cols, strengths, signs = (arr[order] for arr in (rows, cols, strengths, signs))
    rank_indices = np.arange(len(rows), dtype=np.int32)

    df = pd.DataFrame(
        {
            "gene1": np.asarray(row_names, dtype=object)[rows],
            "gene2": np.asarray(col_names, dtype=object)[cols],
            "strength": strengths,
            "sign": signs,
            "rank": rank_indices,
        }
    )
    df["gene1"] = df["gene1"].astype(str)
    df["gene2"] = df["gene2"].astype(str)

    if tf_set is not None:
        df["gene1_is_TF"] = df["gene1"].str.upper().isin(tf_set)
        df["gene2_is_TF"] = df["gene2"].str.upper().isin(tf_set)

    return df


def node_outdegree_ranked_list(
    inferred_matrix: np.ndarray,
    row_names: list[str],
    tf_set: set[str] | None = None,
) -> pd.DataFrame:
    """Summarize each regulator row by total absolute outgoing strength and rank the rows.

    This creates the node-level companion CSV for quick hub/regulator inspection.
    """
    scores = np.abs(inferred_matrix).sum(axis=1)
    order = np.argsort(-scores)
    ranks = np.arange(len(scores), dtype=np.int32)
    df = pd.DataFrame(
        {
            "gene": np.asarray(row_names, dtype=object)[order],
            "degree_strength": scores[order],
            "rank": ranks,
        }
    )
    df["gene"] = df["gene"].astype(str)

    if tf_set is not None:
        df["is_TF"] = df["gene"].str.upper().isin(tf_set)

    return df


def save_rankings(bundle: PredictionBundle, prefix: str, output_dir: Path, save_csv: bool, tf_set: set[str] | None) -> None:
    """Write the ranked interaction and node-strength CSV artifacts for one prediction bundle.

    These files are the human-readable exports paired with the raw `.npy` matrices.
    """
    if not save_csv:
        return

    total_ranked = interaction_matrix_to_ranked_list(
        bundle.global_matrix,
        row_names=bundle.row_names,
        col_names=bundle.col_names,
        tf_set=tf_set,
    )
    total_ranked.to_csv(output_dir / f"{prefix}_total_ranked_interactions.csv", index=False)

    total_nodes = node_outdegree_ranked_list(
        bundle.global_matrix,
        row_names=bundle.row_names,
        tf_set=tf_set,
    )
    total_nodes.to_csv(output_dir / f"{prefix}_node_ranking_strength.csv", index=False)

    if not bundle.is_temporal:
        return

    labels = bundle.transition_labels
    for tp, matrix in enumerate(bundle.matrices):
        ranked_df = interaction_matrix_to_ranked_list(
            matrix,
            row_names=bundle.row_names,
            col_names=bundle.col_names,
            tf_set=tf_set,
        )
        node_df = node_outdegree_ranked_list(
            matrix,
            row_names=bundle.row_names,
            tf_set=tf_set,
        )
        ranked_df.to_csv(output_dir / f"{prefix}_ranked_interactions_{labels[tp]}.csv", index=False)
        node_df.to_csv(output_dir / f"{prefix}_node_ranking_strength_{labels[tp]}.csv", index=False)


def save_runtime_summary(output_dir: Path, runtime: dict) -> None:
    """Store the observed training/inference wall time for one run."""
    runtime_dir = output_dir / "runtime"
    runtime_dir.mkdir(exist_ok=True)
    with open(runtime_dir / "runtime.json", "w") as fh:
        json.dump(runtime, fh, indent=2, sort_keys=True)
