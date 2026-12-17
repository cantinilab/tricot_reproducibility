"""BoolODE aggregations and plots used by the paper notebooks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.paper_results import METHOD_COLORS, METHOD_LABELS

DATASETS = ("mCAD", "VSC", "HSC", "GSD")

def _label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def metric_by_seed(
    data: pd.DataFrame,
    metric: str,
    summary_type: str = "tp",
    subset: str = "all",
) -> pd.DataFrame:
    """Average experiment seeds while preserving the BoolODE dataset seed."""

    selected = data[data["summary_type"].eq(summary_type) & data["subset"].eq(subset)]
    ids = ["run_id", "dataset", "seed", "method"]

    if summary_type == "tp":
        ids.append("tp")

    if metric == "ap":
        selected = (
            selected[selected["metric"].isin(["auprc_ratio_AP", "random_auprc"])]
            .pivot_table(index=ids, columns="metric", values="value", aggfunc="first")
            .reset_index()
        )
        selected["value"] = selected["auprc_ratio_AP"] * selected["random_auprc"]
    else:
        selected = selected[selected["metric"].eq(metric)][ids + ["value"]]
    groups = ["dataset", "method", "seed"]

    if summary_type == "tp":
        groups.append("tp")
    return selected.groupby(groups, as_index=False)["value"].mean()


def network_recovery_table(
    data: pd.DataFrame,
    methods,
    dataset: str | None = None,
    subset: str = "all",
) -> pd.DataFrame:
    """Mean-over-time, best-matrix, and global summaries used in the paper bars."""
    metric = "ap" if dataset else "auprc_ratio_AP"
    timepoints = metric_by_seed(data, metric, subset=subset)
    total = metric_by_seed(data, metric, "total", subset=subset)
    timepoints = timepoints[timepoints["method"].isin(methods)]
    total = total[total["method"].isin(methods)]

    if dataset:
        timepoints = timepoints[timepoints["dataset"].eq(dataset)]
        total = total[total["dataset"].eq(dataset)]

    mean_time = (
        timepoints.groupby(["dataset", "method", "seed"], as_index=False)["value"]
        .mean()
        .assign(summary="Mean over inferred matrices")
    )

    best_tp = (
        timepoints.groupby(["dataset", "method", "tp"], as_index=False)["value"]
        .mean()
        .sort_values("tp")
        .loc[lambda frame: frame.groupby(["dataset", "method"])["value"].idxmax(), ["dataset", "method", "tp"]]
    )

    best = timepoints.merge(best_tp, on=["dataset", "method", "tp"]).assign(
        summary="Best inferred matrix"
    )

    scores = pd.concat(
        [mean_time, best, total.assign(summary="Global network")], ignore_index=True
    )

    macro_seed = scores.groupby(["summary", "method", "seed"], as_index=False)["value"].mean()

    return (
        macro_seed.groupby(["summary", "method"])["value"]
        .agg(mean="mean", std="std", count="count")
        .reset_index()
    )


def plot_boolode_timepoints(data: pd.DataFrame, temporal_methods) -> tuple[plt.Figure, pd.DataFrame]:
    """Plot average precision over inferred matrices for every dataset and method."""

    timepoints = metric_by_seed(data, "ap")
    total = metric_by_seed(data, "ap", "total")

    random_ap = (
        data[data["subset"].eq("all") & data["metric"].eq("random_auprc")]
        .groupby("dataset")["value"]
        .mean()
    )

    fig, axes = plt.subplots(len(temporal_methods), 4, figsize=(14, 2 * len(temporal_methods)), sharex=True, sharey=True)
    plotted = []

    for row, method in enumerate(temporal_methods):
        for column, dataset in enumerate(DATASETS):

            ax = axes[row, column]
            values = timepoints[timepoints["method"].eq(method) & timepoints["dataset"].eq(dataset)]
            summary = values.groupby("tp")["value"].agg(["mean", "std"]).reset_index()
            ax.errorbar(
                summary["tp"], summary["mean"], yerr=summary["std"], marker="o", capsize=2,
                color=METHOD_COLORS.get(method),
            )

            plotted.append(values.merge(summary, on="tp").assign(series="transition"))
            peak = summary.loc[summary["mean"].idxmax()]
            ax.scatter(
                peak["tp"], peak["mean"], marker="*", s=240, color="white",
                edgecolor=METHOD_COLORS.get(method), linewidth=2, zorder=6,
            )

            global_rows = total[total["method"].eq(method) & total["dataset"].eq(dataset)]
            global_values = global_rows["value"]
            plotted.append(global_rows.assign(
                series="global network", mean=global_values.mean(), std=global_values.std()
            ))

            ax.axhline(global_values.mean(), linestyle="--", linewidth=1.6, color=METHOD_COLORS.get(method))
            ax.axhspan(
                global_values.mean() - global_values.std(),
                global_values.mean() + global_values.std(),
                color=METHOD_COLORS.get(method), alpha=0.08,
            )

            ax.axhline(random_ap[dataset], color="0.5", linestyle=":")
            ax.set_ylim(0, 1)
            ax.grid(axis="y", alpha=0.2)

            if row == 0:
                ax.set_title(dataset)
            if column == 0:
                ax.set_ylabel(_label(method))

            ticks = sorted(timepoints["tp"].unique())
            ax.set_xticks(ticks, [f"{int(tp) + 1}-{int(tp) + 2}" for tp in ticks])
            ax.set_xlabel("inferred matrices")

    fig.legend(
        [
            Line2D([], [], color="0.5", linestyle=":"),
            Line2D([], [], color="0.25", linestyle="--", marker="D", markersize=4),
            Line2D([], [], color="0.5", marker="*", markersize=9, linestyle="None"),
        ],
        ["random", "global network", "best inferred matrix"],
        loc="upper center", ncol=3,
    )

    fig.supylabel("average precision")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    plotted.append(random_ap.reset_index().assign(method="random", series="random"))
    return fig, pd.concat(plotted, ignore_index=True)


def plot_network_recovery(
    data: pd.DataFrame,
    methods,
    dataset: str | None = None,
    subset: str = "all",
) -> tuple[plt.Figure, pd.DataFrame]:
    """Plot the three network-recovery summaries used in the main and supplement."""

    table = network_recovery_table(data, methods, dataset=dataset, subset=subset)
    order = table.groupby("method")["mean"].mean().sort_values().index.tolist()
    baseline = 1.0

    if dataset:
        baseline = data[
            data["dataset"].eq(dataset)
            & data["subset"].eq(subset)
            & data["metric"].eq("random_auprc")
        ]["value"].mean()
    summaries = (
        ("Mean over inferred matrices", "Mean over inferred matrices"),
        ("Best inferred matrix", "Best inferred matrix (star)"),
        ("Global network", "Global network"),
    )

    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharex=True, sharey=True)

    for ax, (key, title) in zip(axes, summaries):
        panel = table[table["summary"].eq(key)].set_index("method").reindex(order)
        ax.barh(
            range(len(order)), panel["mean"], xerr=panel["std"], height=0.62,
            color=[METHOD_COLORS.get(method, "0.6") for method in order], alpha=0.65,
            capsize=3, error_kw={"ecolor": "black", "lw": 1.2},
        )
        ax.axvline(baseline, color="0.5", linestyle=":")
        ax.set_title(title)
        ax.set_xlabel("AUPRC (AP)" if dataset else "AUPRC / random AP")
        ax.grid(axis="x", alpha=0.2)

    upper = max((table["mean"] + table["std"].fillna(0)).max(), baseline)
    axes[0].set_xlim(0, upper * 1.08)
    axes[0].set_yticks(range(len(order)), [_label(method) for method in order])

    fig.legend(
        [
            axes[0].errorbar([np.nan], [np.nan], xerr=[1], fmt="none", ecolor="black", capsize=3),
            Line2D([0], [0], color="0.5", linestyle=":"),
        ],
        ["mean ± SD", "random"], loc="lower center", ncol=2,
    )

    fig.suptitle(f"BoolODE network recovery - {dataset or 'All datasets'} ({subset})", y=0.98)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    return fig, table


def sweep_table(data: pd.DataFrame, sweep_key: str) -> pd.DataFrame:
    """Calculate the three AP-ratio summaries plotted for each BoolODE sweep."""
    data = data[data["subset"].eq("all") & data["metric"].eq("auprc_ratio_AP")].copy()
    groups = ["dataset", "seed", "method", sweep_key, "summary_type", "tp"]
    collapsed = data.groupby(groups, dropna=False)["value"].mean().reset_index()
    tp = collapsed[collapsed["summary_type"].eq("tp")]
    total = collapsed[collapsed["summary_type"].eq("total")]

    seed_mean = (
        tp.groupby(["dataset", "seed", "method", sweep_key])["value"]
        .mean()
        .reset_index(name="mean_over_tp")
    )

    dataset_mean = (
        seed_mean.groupby(["dataset", "method", sweep_key])["mean_over_tp"]
        .mean()
        .reset_index()
    )

    total_mean = (
        total.groupby(["dataset", "method", sweep_key])["value"]
        .mean()
        .reset_index(name="total_mean")
    )

    tp_seed_mean = (
        tp.groupby(["dataset", "method", sweep_key, "tp"])["value"]
        .mean()
        .reset_index()
        .sort_values("tp")
    )

    best = tp_seed_mean.loc[
        tp_seed_mean.groupby(["dataset", "method", sweep_key])["value"].idxmax(),
        ["dataset", "method", sweep_key, "value"],
    ].rename(columns={"value": "best_inferred_matrix"})

    dataset_level = dataset_mean.merge(total_mean, how="outer").merge(best, how="outer")
    
    return (
        dataset_level.groupby(["method", sweep_key])
        .agg(
            mean_over_tp=("mean_over_tp", "mean"),
            best_inferred_matrix=("best_inferred_matrix", "mean"),
            total_mean=("total_mean", "mean"),
        )
        .reset_index()
    )


def plot_boolode_sweep(
    table: pd.DataFrame,
    sweep_key: str,
    mode: str,
    methods,
    title: str,
    show_legend: bool = True,
) -> plt.Figure:
    """Plot one of the three network summaries against a BoolODE sweep variable."""

    data = table[table["method"].isin(methods)]
    fig, ax = plt.subplots(figsize=(4, 4))
    
    for method in sorted(data["method"].unique()):
        group = data[data["method"].eq(method)].sort_values(sweep_key)
        ax.plot(
            group[sweep_key], group[mode], marker="o",
            label=_label(method), color=METHOD_COLORS.get(method),
        )

    ax.set_xlabel(sweep_key)
    ax.set_ylabel("AUPRC / random")
    ax.set_title(title)
    ax.grid(linestyle="--", alpha=0.4)
    if show_legend:
        ax.legend(title="method", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig

