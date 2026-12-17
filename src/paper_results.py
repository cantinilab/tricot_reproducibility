"""Shared definitions for the paper result tables."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.benchmark.naming import display_transition_label


TOP_FRACTIONS = (
    ("frac_true_in_top_0p01pct", "precision_in_top_0p01pct", 0.0001),
    ("frac_true_in_top_0p1pct", "precision_in_top_0p1pct", 0.001),
    ("frac_true_in_top_0p5pct", "precision_in_top_0p5pct", 0.005),
    ("frac_true_in_top_1pct", "precision_in_top_1pct", 0.01),
    ("frac_true_in_top_2p5pct", "precision_in_top_2p5pct", 0.025),
    ("frac_true_in_top_5pct", "precision_in_top_5pct", 0.05),
)

METHODS = (
    "iOTModel",
    "Genie3Temporal",
    "OTgrn",
    "CoExpressionModelTemporal_spearman",
    "CoExpressionModelTemporal_pearson",
    "GRNBoost2Temporal",
    "OTVeloModel_Corr",
    "OTVeloModel_Granger",
    "HarissaModel",
    "HarissaRawModel",
    "Genie3",
    "CoExpressionModel_spearman",
    "CoExpressionModel_pearson",
    "GRNBoost2",
)

TEMPORAL_METHODS = (
    "iOTModel",
    "Genie3Temporal",
    "OTgrn",
    "CoExpressionModelTemporal_spearman",
    "CoExpressionModelTemporal_pearson",
    "GRNBoost2Temporal",
    "OTVeloModel_Corr",
    "OTVeloModel_Granger",
)

BOOL_ODE_METHODS = tuple(method for method in METHODS if method != "HarissaRawModel")

BOOL_ODE_SIGNED_METHODS = (
    "iOTModel",
    "CoExpressionModelTemporal_spearman",
    "CoExpressionModelTemporal_pearson",
    "OTVeloModel_Corr",
    "OTVeloModel_Granger",
    "HarissaModel",
    "CoExpressionModel_spearman",
    "CoExpressionModel_pearson",
)

SIGNED_METHODS = (
    "iOTModel",
    "CoExpressionModelTemporal_spearman",
    "CoExpressionModelTemporal_pearson",
    "OTVeloModel_Corr",
    "OTVeloModel_Granger",
    "HarissaModel",
    "HarissaRawModel",
    "CoExpressionModel_spearman",
    "CoExpressionModel_pearson",
)

METHOD_LABELS = {
    "CoExpressionModel_pearson": "CoExpression (pearson)",
    "CoExpressionModel_spearman": "CoExpression (spearman)",
    "CoExpressionModelTemporal_pearson": "Temporal CoExpression (pearson)",
    "CoExpressionModelTemporal_spearman": "Temporal CoExpression (spearman)",
    "GRNBoost2": "GRNBoost2",
    "GRNBoost2Temporal": "Temporal GRNBoost2",
    "Genie3": "Genie3",
    "Genie3Temporal": "Temporal Genie3",
    "HarissaModel": "Harissa (log1p)",
    "HarissaRawModel": "Harissa (raw)",
    "iOTModel": "TRICOT",
    "OTVeloModel_Corr": "OTVelo_Correlation",
    "OTVeloModel_Granger": "OTVelo_Granger",
    "OTgrn": "DoubleOT",
}

METHOD_COLORS = {
    "HarissaModel": "#e377c2",
    "HarissaRawModel": "#da33a8",
    "CoExpressionModelTemporal_pearson": "#2ca02c",
    "CoExpressionModelTemporal_spearman": "#114511",
    "CoExpressionModel_pearson": "#95b48e",
    "CoExpressionModel_spearman": "#566851",
    "GRNBoost2Temporal": "#9467bd",
    "GRNBoost2": "#c5b0d5",
    "Genie3Temporal": "#8c564b",
    "Genie3": "#c49c94",
    "OTVeloModel_Granger": "#17becf",
    "OTVeloModel_Corr": "#9edae5",
    "iOTModel": "#d62728",
    "OTgrn": "#ffbb78",
}

REAL_METRICS = (
    "auprc_ratio_AP",
    "random_auprc",
    "random_precision_top_fraction",
    "weighted_density",
    *(recall for recall, _, _ in TOP_FRACTIONS),
    *(precision for _, precision, _ in TOP_FRACTIONS),
)

BOOL_ODE_KEY = re.compile(
    r"^GeneGene\|(?P<subset>all|pos|neg)_(?P<block>tp(?P<tp>\d+)|total)/"
    r"(?P<metric>auprc_ratio_AP|random_auprc)$"
)


def config_value(config: dict, key: str, default=None):
    """Read the flattened keys used by the benchmark Hydra/W&B configuration."""
    if key in config:
        return config[key]
    value = config
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def method_name(config: dict, fallback: str | None = None) -> str:
    """Method identifiers used by the notebooks."""
    method = config_value(config, "model.name", fallback)
    method_type = config_value(config, "model.params.method_type")
    correlation = config_value(config, "model.params.method")
    if method_type:
        method = f"{method}_{method_type}"
    if correlation:
        method = f"{method}_{correlation}"
    return method


def _number(value):
    return float(value) if isinstance(value, (int, float, np.number)) else np.nan


def _transition_label(dataset: str, tp, labels: dict) -> str:
    if tp == "total":
        return "TOTAL"
    if dataset == "CADstanford" or dataset.startswith("BCellDonor"):
        return display_transition_label(dataset, int(tp))
    if tp in labels:
        return labels[tp]
    return labels.get(str(tp), f"tp{tp}")


def flatten_real_result(run, result: dict) -> pd.DataFrame:
    """Flatten one temporal-evaluation pickle without its wide support columns."""
    config = dict(run.config)
    dataset = result.get("dataset", config_value(config, "dataset"))
    method = method_name(config, getattr(run, "name", run.id))
    seed = config_value(config, "experiment_seed")
    labels = result.get("tp_labels", {})
    support = result.get("support", {})
    rows = []

    for sign, sign_block in result.get("metrics", {}).items():
        for level, level_block in sign_block.items():
            if level == "per_tf":
                blocks = (
                    (tf, gt, tp, metrics)
                    for tf, tf_block in level_block.items()
                    for gt, gt_block in tf_block.items()
                    for tp, metrics in gt_block.items()
                )
            else:
                blocks = (
                    (None, gt, tp, metrics)
                    for gt, gt_block in level_block.items()
                    for tp, metrics in gt_block.items()
                )

            for tf, gt, tp, metrics in blocks:
                tp = "total" if tp == "total" else int(tp)
                row = {
                    "run_id": run.id,
                    "run_name": getattr(run, "name", run.id),
                    "dataset": dataset,
                    "method": method,
                    "experiment_seed": seed,
                    "sign": sign,
                    "level": level,
                    "tf": tf,
                    "gt": gt,
                    "tp": tp,
                    "transition": _transition_label(dataset, tp, labels),
                }
                row.update({name: _number(metrics.get(name)) for name in REAL_METRICS})
                row["auprc"] = row["auprc_ratio_AP"] * row["random_auprc"]
                if tf is not None:
                    # Original pickles store counts separately, fresh runs inline.
                    row["P"] = support.get(sign, {}).get(gt, {}).get(tf, {}).get("P", metrics.get("P"))
                rank = metrics.get("rank_breakdown", {})
                row["n_candidates"] = _number(rank.get("n_candidates"))
                rows.append(row)

    return pd.DataFrame(rows)


def select_real_rows(frame: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Keep exactly the B-cell/atherosclerosis rows used by the paper notebooks."""
    suffix = "_all" if dataset == "BCellDonor1" else ""
    temporal_gts = {f"early_only{suffix}", f"late_only{suffix}"}
    union_full = (
        frame["gt"].eq("union")
        & frame["level"].eq("full")
        & frame["sign"].isin(["all", "signed"])
    )
    union_per_tf = (
        frame["gt"].eq("union")
        & frame["level"].eq("per_tf")
        & frame["sign"].isin(["all", "pos", "neg"])
        & frame["tp"].eq("total")
    )
    temporal = (
        frame["gt"].isin(temporal_gts)
        & frame["level"].isin(["subnetwork", "per_tf"])
        & frame["sign"].eq("all")
        & frame["tp"].ne("total")
    )
    return frame[union_full | union_per_tf | temporal].reset_index(drop=True)


def rank_breakdown_rows(run, result: dict) -> pd.DataFrame:
    """Extract the signed and unsigned top-K TF contributions used in the supplement."""
    config = dict(run.config)
    method = method_name(config, getattr(run, "name", run.id))
    rows = []
    for sign in ("all", "signed"):
        breakdown = (
            result.get("metrics", {})
            .get(sign, {})
            .get("full", {})
            .get("union", {})
            .get("total", {})
            .get("rank_breakdown", {})
        )
        for tf, values in breakdown.get("by_tf", {}).items():
            row = {
                "run_id": run.id,
                "dataset": result.get("dataset"),
                "method": method,
                "experiment_seed": config_value(config, "experiment_seed"),
                "sign": sign,
                "tf": tf,
                "P_total": _number(breakdown.get("P_total")),
                "n_candidates": _number(breakdown.get("n_candidates")),
            }
            row.update({key: _number(value) for key, value in values.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def flatten_boolode_run(run) -> pd.DataFrame:
    """Extract only the BoolODE summary values used by the selected notebooks."""
    config = dict(run.config)
    method = method_name(config, getattr(run, "name", run.id))
    rows = []
    for key, value in dict(run.summary).items():
        match = BOOL_ODE_KEY.match(key)
        if not match or not isinstance(value, (int, float, np.number)):
            continue
        rows.append(
            {
                "run_id": run.id,
                "run_name": getattr(run, "name", run.id),
                "dataset": config_value(config, "dataset"),
                "seed": config_value(config, "seed"),
                "experiment_seed": config_value(config, "experiment_seed"),
                "method": method,
                "Nt": config_value(config, "Nt"),
                "Nc": config_value(config, "Nc"),
                "dropout": config_value(config, "dropout"),
                "subset": match.group("subset"),
                "summary_type": "total" if match.group("block") == "total" else "tp",
                "tp": float(match.group("tp")) if match.group("tp") else np.nan,
                "metric": match.group("metric"),
                "value": float(value),
            }
        )
    return pd.DataFrame(rows)


def complete_sweep_runs(manifest: pd.DataFrame, sweep_key: str) -> pd.DataFrame:
    """Complete-sweep filtering."""
    work = manifest.copy()
    work["_unit"] = list(
        zip(work["dataset"], work["seed"], work["experiment_seed"])
    )
    coverage = (
        work.groupby(["method", sweep_key], dropna=False)["_unit"]
        .nunique()
        .rename("n")
        .reset_index()
    )
    coverage["expected"] = coverage.groupby(sweep_key, dropna=False)["n"].transform("max")
    keep = coverage[coverage["n"].eq(coverage["expected"])][["method", sweep_key]]
    return work.merge(keep, on=["method", sweep_key], how="inner").drop(columns="_unit")

