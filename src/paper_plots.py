"""Direct plotting functions for the benchmark figures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

from src.paper_results import METHOD_COLORS, METHOD_LABELS, TOP_FRACTIONS
from src.paper_tables import per_tf_ap_table, temporal_table, topk_tf_table


def _label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def _color(method: str) -> str | None:
    return METHOD_COLORS.get(method)


def _global_union(metrics: pd.DataFrame, sign: str, methods) -> pd.DataFrame:
    data = metrics[
        metrics["level"].eq("full")
        & metrics["gt"].eq("union")
        & metrics["sign"].eq(sign)
        & metrics["tp"].eq("total")
    ]
    return data[data["method"].isin(methods)] if methods is not None else data


def plot_top_fraction_recall(
    metrics: pd.DataFrame,
    sign: str,
    methods=None,
    figsize=(7, 5),
    show_legend=True,
):
    """Plot mean ± SD top-fraction recall across benchmark seeds."""
    data = _global_union(metrics, sign, methods)
    x = np.array([fraction * 100 for _, _, fraction in TOP_FRACTIONS])
    fig, ax = plt.subplots(figsize=figsize)

    for method, group in data.groupby("method"):
        columns = [recall for recall, _, _ in TOP_FRACTIONS]
        ax.errorbar(
            x,
            group[columns].mean().to_numpy(),
            yerr=group[columns].std().to_numpy(),
            marker="o",
            markersize=6,
            capsize=3,
            linewidth=3,
            color=_color(method),
            label=_label(method),
        )

    baseline = x / 100 / (2 if sign == "signed" else 1)
    ax.plot(x, baseline, "--", linewidth=4, color="black", alpha=0.8, label="random")
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{value:g}" for value in x])
    ax.set_xlabel("Top fraction (%) of predicted edges")
    ax.set_ylabel("Fraction of true edges recovered (Recall)")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f" if ax.get_ylim()[1] < 0.01 else "%.2f"))
    ax.grid(axis="both", which="major", linestyle="--", alpha=0.3)

    if show_legend:
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.16, top=0.95)
    return fig


def plot_top_fraction_precision(
    metrics: pd.DataFrame,
    sign: str,
    methods=None,
    figsize=(7, 5),
    show_legend=True,
):
    """Plot mean ± SD precision among the top-ranked predicted edges."""

    data = _global_union(metrics, sign, methods)
    x = np.array([fraction * 100 for _, _, fraction in TOP_FRACTIONS])
    fig, ax = plt.subplots(figsize=figsize)

    for method, group in data.groupby("method"):
        columns = [precision for _, precision, _ in TOP_FRACTIONS]
        ax.errorbar(
            x,
            group[columns].mean().to_numpy(),
            yerr=group[columns].std().to_numpy(),
            marker="o",
            markersize=6,
            capsize=3,
            linewidth=3,
            color=_color(method),
            label=_label(method),
        )

    ax.axhline(
        data["random_precision_top_fraction"].mean(),
        linestyle="--",
        linewidth=4,
        color="black",
        alpha=0.8,
        label="random",
    )

    ax.set_xscale("log")
    ax.set_xticks(x, [f"{value:g}" for value in x])
    ax.set_xlabel("Top fraction (%) of predicted edges")
    ax.set_ylabel("Fraction of correct predictions (Precision)")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f" if ax.get_ylim()[1] < 0.01 else "%.2f"))
    ax.grid(axis="both", which="major", linestyle="--", alpha=0.3)
    if show_legend:
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.16, top=0.95)
    return fig


def plot_topk_tf_contributions(contributions: pd.DataFrame, sign: str):
    """Plot the TF composition of recall at each evaluated top fraction."""

    table = topk_tf_table(contributions, sign)
    first_fraction = TOP_FRACTIONS[0][2]
    first = table[table["fraction"].eq(first_fraction)]
    method_order = (
        first.groupby("method")["contribution_mean"]
        .sum()
        .sort_values(ascending=False, kind="stable")
        .index
    )

    tf_order = sorted(table["tf"].unique())
    fig, axes = plt.subplots(1, len(TOP_FRACTIONS), figsize=(14, 5), sharey=True)
    for ax, (_, _, fraction) in zip(axes, TOP_FRACTIONS):
        panel = (
            table[table["fraction"].eq(fraction)]
            .pivot(index="method", columns="tf", values="contribution_mean")
            .reindex(index=method_order, columns=tf_order)
            .fillna(0)
        )
        panel.plot.bar(stacked=True, ax=ax, legend=False, width=0.8)
        ax.axhline(
            fraction / (2 if sign == "signed" else 1),
            color="black",
            linestyle=":",
            linewidth=2.5,
        )
        k = int(table.loc[table["fraction"].eq(fraction), "k"].iloc[0])
        ax.set_title(f"top {100 * fraction:g}% | K={k:,}")
        ax.set_xlabel("")
        ax.set_xticklabels(
            [_label(method) for method in method_order],
            rotation=90,
            ha="right",
            va="center",
            rotation_mode="anchor",
        )
        ax.tick_params(axis="x", pad=6)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    axes[0].set_ylabel("Fraction of true edges recovered")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="black", linestyle=":", linewidth=2.5))
    labels.append("random")
    axes[-1].legend(handles, labels, bbox_to_anchor=(1.02, 1), loc="upper left", title="TF")
    fig.tight_layout()
    return fig


def plot_per_tf_average_precision(
    metrics: pd.DataFrame,
    sign: str,
    methods=None,
    figsize=None,
    show_legend=True,
):
    """Plot per-TF average precision with matched random baselines."""

    table = per_tf_ap_table(metrics, sign)
    if methods is not None:
        table = table[table["method"].isin(methods)]

    method_order = table.groupby("method")["mean"].mean().sort_values(ascending=False).index
    baselines = table.groupby("tf")["random_auprc"].mean()
    tf_order = baselines.sort_values().index
    y = {tf: index for index, tf in enumerate(tf_order)}
    slot = 0.72 / len(method_order)
    offsets = (np.arange(len(method_order)) - (len(method_order) - 1) / 2) * slot
    fig, ax = plt.subplots(figsize=figsize or (7, max(3, 0.62 * len(tf_order) + 1.2)))

    for offset, method in zip(offsets, method_order):
        group = table[table["method"].eq(method)]
        ax.barh(
            group["tf"].map(y).to_numpy() + offset,
            group["mean"],
            xerr=group["std"].fillna(0),
            height=min(0.32, 0.84 * slot),
            color=_color(method),
            error_kw={"ecolor": "black", "elinewidth": 0.8, "capsize": 2},
            label=_label(method),
            zorder=2,
        )

    positions = np.arange(len(tf_order))
    ax.vlines(
        [baselines.loc[tf] for tf in tf_order],
        positions - 0.42,
        positions + 0.42,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="Random baseline",
        zorder=3,
    )

    ax.set_yticks(positions, tf_order)
    ax.set_ylim(len(tf_order) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("AUPRC")
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_axisbelow(True)
    if show_legend:
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    return fig


def plot_early_late_average_precision(
    metrics: pd.DataFrame,
    methods,
    figsize_per_panel=(2.75, 2.75),
):
    """Plot raw early/late AP over inferred matrices, matching the manuscript figure."""

    table = temporal_table(metrics, "subnetwork", "auprc")
    table = table[table["method"].isin(methods)]
    families = (("early_only", "Early", "#6e92ff"), ("late_only", "Late", "#fe9267"))

    fig, axes = plt.subplots(
        2,
        len(methods),
        figsize=(figsize_per_panel[0] * len(methods), figsize_per_panel[1] * 2),
        sharex="col",
        sharey="row",
        squeeze=False,
    )

    for row, (family, label, color) in enumerate(families):
        row_data = table[table["gt"].str.startswith(family)]
        transition_labels = (
            row_data.sort_values("tp").drop_duplicates("tp").set_index("tp")["transition"]
            .str.replace(r"[DW](?=\d)", "", regex=True).str.replace("-", "→", regex=False)
        )
        lower = row_data["mean"] - row_data["std"].fillna(0)
        upper = row_data["mean"] + row_data["std"].fillna(0)
        low = min(lower.min(), row_data["random_auprc"].min())
        high = max(upper.max(), row_data["random_auprc"].max())
        pad = max(0.08 * (high - low), 0.01 * high)

        for column, method in enumerate(methods):
            ax = axes[row, column]
            data = row_data[row_data["method"].eq(method)].sort_values("tp")
            static = data["tp"].nunique() == 1
            if static and len(data):
                transitions = sorted(row_data["tp"].unique())
                data = pd.concat([data] * len(transitions), ignore_index=True)
                data["tp"] = transitions

            ax.errorbar(
                data["tp"],
                data["mean"],
                yerr=data["std"].fillna(0),
                marker="o",
                capsize=3,
                linewidth=2.5,
                markersize=5,
                linestyle="--" if static else "-",
                color=color,
            )

            ax.plot(data["tp"], data["random_auprc"], "--", color="black", linewidth=1.5)
            ax.set_ylim(max(0, low - pad), high + pad)
            ax.grid(axis="y", linestyle="--", alpha=0.25)
            if row == 0:
                ax.set_title(_label(method), fontweight="bold")
            else:
                transitions = sorted(row_data["tp"].unique())
                ax.set_xticks(
                    transitions,
                    [transition_labels.loc[tp] for tp in transitions],
                    rotation=45,
                    ha="right",
                )
            if column == 0:
                ax.set_ylabel(f"{label}\nAUPRC")

    fig.legend(
        [Line2D([0], [0], color="black", marker="o", linewidth=2.5), Line2D([0], [0], color="black", linestyle="--")],
        ["AUPRC", "Random AUPRC"],
        loc="upper center",
        ncol=2,
        frameon=False,
    )
    fig.subplots_adjust(hspace=0.08, wspace=0.12, left=0.09, right=0.99, bottom=0.18, top=0.86)
    return fig


def plot_early_late_ap_ratio(metrics: pd.DataFrame, methods, level: str):
    """Plot early/late AP ratio for subnetworks or individual TFs."""

    table = temporal_table(metrics, level, "auprc_ratio_AP")
    table = table[table["method"].isin(methods)]
    tfs = sorted(table["tf"].dropna().unique()) if level == "per_tf" else [None]
    fig, axes = plt.subplots(len(tfs), len(methods), figsize=(3 * len(methods), 4 * len(tfs)), sharey="row", squeeze=False)
    colors = {"early_only": "#6e92ff", "late_only": "#fe9267"}
    labels = {"early_only": "GT early", "late_only": "GT late"}
    all_tps = sorted(table["tp"].unique())

    for row, tf in enumerate(tfs):
        for column, method in enumerate(methods):
            ax = axes[row, column]
            data = table[table["method"].eq(method)]
            if tf is not None:
                data = data[data["tf"].eq(tf)]
            
            for family in ("early_only", "late_only"):
                group = data[data["gt"].str.startswith(family)].sort_values("tp")
                static = group["tp"].nunique() == 1
                if static and len(group):
                    group = pd.concat([group] * len(all_tps), ignore_index=True)
                    group["tp"] = all_tps
                ax.errorbar(
                    group["tp"], group["mean"], yerr=group["std"].fillna(0),
                    marker="o", capsize=3, linewidth=4, markersize=6,
                    linestyle="--" if static else "-", color=colors[family], label=labels[family],
                )

            ax.axhline(1, color="black", linestyle="--", linewidth=2.5, label="random")
            if row == 0:
                ax.set_title(_label(method), fontweight="bold")
            ax.set_xticks(all_tps)
            transition_labels = (
                table.sort_values("tp").drop_duplicates("tp").set_index("tp")["transition"]
                .str.replace(r"[DW](?=\d)", "", regex=True).str.replace("-", "→", regex=False)
            )
            ax.set_xticklabels([transition_labels.loc[tp] for tp in all_tps], rotation=45, ha="right")
            ax.grid(axis="y", linestyle="--", alpha=0.3)

        axes[row, 0].set_ylabel("AUPRC ratio (AP)" if tf is None else f"{tf}\nAUPRC ratio (AP)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.16, top=0.95)
    return fig

