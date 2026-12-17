"""Tables used directly by the B-cell and atherosclerosis figures."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.paper_results import TOP_FRACTIONS


def top_fraction_table(
    metrics: pd.DataFrame,
    contributions: pd.DataFrame,
    sign: str,
) -> pd.DataFrame:
    
    """Mean and SD of recall/precision for every transition and top fraction."""
    data = metrics[
        metrics["level"].eq("full")
        & metrics["gt"].eq("union")
        & metrics["sign"].eq(sign)
    ].copy()

    dynamic = data.groupby("method")["tp"].transform("nunique").gt(2)
    data = data[dynamic | data["tp"].eq("total")]
    rows = []

    for recall, precision, fraction in TOP_FRACTIONS:
        for quantity, column in (("recall", recall), ("precision", precision)):
            summary = (
                data.groupby(["method", "transition"])[column]
                .agg(["mean", "std", "count"])
                .reset_index()
            )
            summary["fraction"] = fraction
            summary["quantity"] = quantity
            rows.append(summary)

    table = pd.concat(rows, ignore_index=True)
    n_candidates = contributions.loc[ contributions["sign"].eq(sign), "n_candidates"].iloc[0]
    table["k"] = np.maximum(1, np.ceil(table["fraction"] * n_candidates)).astype(int)
    table["transition"] = table["transition"].replace("TOTAL", "GLOBAL")
    return table


def topk_tf_table(contributions: pd.DataFrame, sign: str) -> pd.DataFrame:
    """TF contributions to top-fraction recall, matching the stacked bars."""
    data = contributions[contributions["sign"].eq(sign)].copy()
    rows = []
    for recall, _, fraction in TOP_FRACTIONS:
        column = f"{recall}_tp"
        data["contribution"] = data[column] / data["P_total"]
        summary = (
            data.groupby(["method", "tf"])
            .agg(
                contribution_mean=("contribution", "mean"),
                contribution_std=("contribution", "std"),
                true_positives_mean=(column, "mean"),
                true_positives_std=(column, "std"),
                count=(column, "count"),
            )
            .reset_index()
        )
        summary["fraction"] = fraction
        n_candidates = int(round(data["n_candidates"].median()))
        summary["n_candidates"] = n_candidates
        summary["k"] = max(1, int(np.ceil(fraction * n_candidates)))
        rows.append(summary)
    return pd.concat(rows, ignore_index=True)


def tf_ground_truth_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Per-TF counts for the union and the evaluated temporal ground truths."""
    data = metrics[
        metrics["sign"].eq("all")
        & metrics["level"].eq("per_tf")
        & metrics["P"].notna()
    ][["tf", "gt", "P"]].drop_duplicates()

    data["ground_truth"] = np.select(
        [
            data["gt"].eq("union"),
            data["gt"].str.startswith("early_only"),
            data["gt"].str.startswith("late_only"),
        ],
        ["interactions", "early_only", "late_only"],
        default="",
    )

    table = data.pivot(index="tf", columns="ground_truth", values="P")[[ "interactions", "early_only", "late_only"]].astype(int)
    table.insert(2, "common", table["interactions"] - table["early_only"] - table["late_only"])
    table.loc["TOTAL"] = table.sum()
    table.index.name = "TF"
    table.columns.name = None
    return table.reset_index()


def per_tf_ap_table(metrics: pd.DataFrame, sign: str) -> pd.DataFrame:
    """Per-TF average precision and matched random baseline at the global network."""
    data = metrics[
        metrics["level"].eq("per_tf")
        & metrics["gt"].eq("union")
        & metrics["sign"].eq(sign)
        & metrics["tp"].eq("total")
    ]
    return (
        data.groupby(["method", "tf"])
        .agg(
            mean=("auprc", "mean"),
            std=("auprc", "std"),
            count=("auprc", "count"),
            random_auprc=("random_auprc", "mean"),
        )
        .reset_index()
    )


def temporal_table(metrics: pd.DataFrame, level: str, metric: str) -> pd.DataFrame:
    """Early/late temporal means, SDs, and random baselines."""
    data = metrics[
        metrics["level"].eq(level)
        & metrics["gt"].str.startswith(("early_only", "late_only"))
        & metrics["sign"].eq("all")
        & metrics["tp"].ne("total")
    ]
    groups = ["method", "gt", "tp", "transition"]
    if level == "per_tf":
        groups.append("tf")
    return (
        data.groupby(groups, dropna=False)
        .agg(
            mean=(metric, "mean"),
            std=(metric, "std"),
            count=(metric, "count"),
            random_auprc=("random_auprc", "mean"),
        )
        .reset_index()
    )


def weighted_density_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean weighted density by method and transition."""
    data = metrics[
        metrics["level"].eq("full")
        & metrics["gt"].eq("union")
        & metrics["sign"].eq("all")
    ].copy()
    dynamic = data.groupby("method")["tp"].transform("nunique").gt(2)
    data = data[dynamic | data["tp"].eq("total")]
    data["transition"] = data["transition"].replace("TOTAL", "Global")
    return (
        data.groupby(["method", "transition"])["weighted_density"]
        .mean()
        .unstack("transition")
        .sort_values("Global", ascending=False)
    )

