"""Small shared helpers for the B-cell and atherosclerosis test-case notebooks."""

import itertools
import re
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import scanpy as sc
from adjustText import adjust_text
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory
from scipy import sparse
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist


def _save_figure(fig, output_path: Path, normalize_svg_fonts: bool = False) -> None:
    fig.savefig(output_path, bbox_inches="tight")
    if normalize_svg_fonts:
        svg = output_path.read_text(encoding="utf-8")
        svg = re.sub(
            r"font: 700 ([\d.]+)px ([^;]+)",
            r"font-family: \2; font-size: \1px; font-weight: 700",
            svg,
        )
        svg = re.sub(
            r"font: italic ([\d.]+)px ([^;]+)",
            r"font-family: \2; font-size: \1px; font-style: italic",
            svg,
        )
        svg = re.sub(
            r"font: ([\d.]+)px ([^;]+)",
            r"font-family: \2; font-size: \1px",
            svg,
        )
        output_path.write_text(svg, encoding="utf-8")
    plt.show()


def _transition_parts(label: str) -> tuple[int, int]:
    start, end = re.search(r"(\d+)_to_(\d+)", label).groups()
    return int(start), int(end)


def transition_label(label: str, prefix: str) -> str:
    start, end = _transition_parts(label)
    return f"{prefix}{start}→{prefix}{end}"


def gene_label(gene: str, labels: dict[str, str] | None) -> str:
    return labels.get(str(gene).upper(), str(gene)) if labels else str(gene)


try:
    findfont("Inter", fallback_to_default=False)
except ValueError:
    warnings.warn("Inter is unavailable; using Matplotlib's default font.", stacklevel=2)
    _FONT_PROPERTIES = FontProperties()
else:
    plt.rcParams["font.family"] = "Inter"
    _FONT_PROPERTIES = FontProperties(family="Inter")


def _label_size(label: str, font_size: float, padding: float = 0.25) -> tuple[float, float]:
    width = TextPath((0, 0), str(label), size=font_size, prop=_FONT_PROPERTIES).get_extents().width
    return width + 2 * padding * font_size + 2, 1.15 * font_size + 2 * padding * font_size + 2


def _ordered_transitions(frame: pd.DataFrame) -> list[str]:
    return (
        frame[["time_label", "time_start"]]
        .drop_duplicates()
        .sort_values("time_start")["time_label"]
        .tolist()
    )


def load_testcase_results(data_dir: Path) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Load the stored matrices and their compact ranked edge lists."""
    matrices = {}
    for path in sorted(
        data_dir.glob("inferred_interaction_matrix_full_*_to_*.npy"),
        key=lambda p: _transition_parts(p.stem),
    ):
        label = "_to_".join(map(str, _transition_parts(path.stem)))
        matrices[label] = np.load(path)

    edge_parts = []
    for path in sorted(data_dir.glob("ranked_interactions_*_to_*.csv.gz"), key=lambda p: _transition_parts(p.stem)):
        start, end = _transition_parts(path.stem)
        label = f"{start}_to_{end}"
        part = pd.read_csv(path)
        part["gene1"] = part["gene1"].astype(str).str.strip().str.upper()
        part["gene2"] = part["gene2"].astype(str).str.strip().str.upper()
        part["time_label"] = label
        part["time_start"] = start
        part["time_end"] = end
        edge_parts.append(part)

    return matrices, pd.concat(edge_parts, ignore_index=True)


# Regulatory phases

def summarize_regulatory_activity(edges: pd.DataFrame) -> pd.DataFrame:
    """Count activating and repressing outgoing links for every gene and transition."""
    counts = (
        edges.assign(
            activated=(edges["sign"] > 0).astype(int),
            repressed=(edges["sign"] < 0).astype(int),
        )
        .groupby(["gene1", "time_label", "time_start", "time_end"], as_index=False)
        .agg(
            activated=("activated", "sum"),
            repressed=("repressed", "sum"),
            is_tf=("gene1_is_TF", "max"),
        )
        .rename(columns={"gene1": "gene"})
    )
    counts["total"] = counts["activated"] + counts["repressed"]

    gene_meta = counts.groupby("gene", as_index=False).agg(is_tf=("is_tf", "max"))
    time_meta = (
        counts[["time_label", "time_start", "time_end"]]
        .drop_duplicates()
        .sort_values(["time_start", "time_end"])
    )
    counts = gene_meta.merge(time_meta, how="cross").merge(
        counts,
        on=["gene", "is_tf", "time_label", "time_start", "time_end"],
        how="left",
    )
    for column in ["activated", "repressed", "total"]:
        counts[column] = counts[column].fillna(0).astype(int)

    # Both datasets use maximum scaling in the final analysis.
    scale = counts.groupby("gene")["total"].transform("max").clip(lower=1)
    counts["activated_scaled"] = counts["activated"] / scale
    counts["repressed_scaled"] = counts["repressed"] / scale
    counts["total_scaled"] = counts["total"] / scale
    counts["balance"] = np.divide(
        counts["activated"] - counts["repressed"],
        counts["total"],
        out=np.zeros(len(counts), dtype=float),
        where=counts["total"].to_numpy() > 0,
    )
    return counts.sort_values(["gene", "time_start"]).reset_index(drop=True)


def cluster_tf_activity(
    activity: pd.DataFrame,
    n_clusters: int,
    min_max_targets: int,
) -> tuple[np.ndarray, pd.DataFrame, list[str], dict[int, str]]:
    """Cluster TF activity and order clusters and TFs by their temporal peaks."""
    keep = (
        activity.groupby(["gene", "is_tf"], as_index=False)["total"]
        .max()
        .query("is_tf and total >= @min_max_targets")["gene"]
    )
    selected = activity[activity["gene"].isin(keep)]
    time_order = _ordered_transitions(selected)
    activated = selected.pivot(index="gene", columns="time_label", values="activated_scaled").reindex(columns=time_order)
    repressed = selected.pivot(index="gene", columns="time_label", values="repressed_scaled").reindex(columns=time_order)
    features = pd.concat(
        [activated.add_prefix("activated_"), repressed.add_prefix("repressed_")],
        axis=1,
    )
    features = features.loc[features.std(axis=1) > 1e-12]

    linkage_matrix = linkage(
        pdist(features.to_numpy(), metric="correlation"),
        method="average",
    )
    clusters = pd.DataFrame(
        {
            "gene": features.index,
            "cluster": fcluster(linkage_matrix, n_clusters, criterion="maxclust"),
        }
    )
    joined = activity.merge(clusters, on="gene")
    cluster_time = (
        joined
        .groupby(["cluster", "time_label", "time_start"], as_index=False)
        .agg(mean_scaled_outdegree=("total_scaled", "mean"))
    )
    time_order = _ordered_transitions(cluster_time)
    table = cluster_time.pivot(
        index="cluster", columns="time_label", values="mean_scaled_outdegree"
    ).reindex(columns=time_order)
    values = table.to_numpy()
    peak = values.argmax(axis=1)
    center = (values @ np.arange(values.shape[1])) / values.sum(axis=1)
    cluster_order = (
        table.assign(_peak=peak, _center=center)
        .sort_values(["_peak", "_center"])
        .index.tolist()
    )
    cluster_peaks = dict(zip(table.index, table.columns[peak]))
    rows = joined[joined["time_label"].eq(joined["cluster"].map(cluster_peaks))].copy()
    rows["cluster"] = pd.Categorical(rows["cluster"], cluster_order, ordered=True)
    ordered_genes = rows.sort_values(
        ["cluster", "total", "gene"], ascending=[True, False, True]
    )["gene"].tolist()
    return linkage_matrix, clusters, ordered_genes, cluster_peaks


def plot_activity_dendrogram(
    linkage_matrix: np.ndarray,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.5))
    dendrogram(linkage_matrix, no_labels=True, color_threshold=None, ax=ax)
    ax.set(xlabel="Transcription factors", ylabel="Correlation distance")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save_figure(fig, output_path)


def _cluster_ranges(ordered_genes: list[str], cluster_map: pd.Series) -> dict[int, tuple[int, int]]:
    ranges = {}
    for cluster in pd.unique(cluster_map.reindex(ordered_genes)):
        positions = np.flatnonzero(cluster_map.reindex(ordered_genes).to_numpy() == cluster)
        ranges[int(cluster)] = (int(positions.min()), int(positions.max()))
    return ranges


def plot_regulatory_heatmap(
    activity: pd.DataFrame,
    ordered_genes: list[str],
    clusters: pd.DataFrame,
    phase_labels: dict[int, str],
    representative_genes: dict[int, list[str]],
    time_prefix: str,
    output_path: Path,
    gene_labels: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Plot the final row-normalized activity heatmap and signed-balance strip."""
    time_order = _ordered_transitions(activity)
    totals = activity.pivot(index="gene", columns="time_label", values="total").reindex(
        index=ordered_genes, columns=time_order
    )
    balances = activity.pivot(index="gene", columns="time_label", values="balance").reindex(
        index=ordered_genes, columns=time_order
    )
    normalized = totals.div(totals.max(axis=1).replace(0, 1), axis=0)
    mean_balance = (balances * totals).sum(axis=1) / totals.sum(axis=1).replace(0, 1)

    fig = plt.figure(figsize=(7, 7))
    colorbar_ax = fig.add_axes([0.01, 0.28, 0.02, 0.38])
    strip_ax = fig.add_axes([0.065, 0.10, 0.018, 0.84])
    ax = fig.add_axes([0.095, 0.10, 0.56, 0.84])
    ax.spines["top"].set_visible(True)
    strip_ax.spines["right"].set_visible(True)
    strip_ax.spines["top"].set_visible(True)
    strip_ax.imshow(mean_balance.to_numpy()[:, None], aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    image = ax.imshow(normalized, aspect="auto", cmap="YlOrRd", interpolation="bilinear", vmin=0, vmax=1)

    ax.set_xticks(
        range(len(time_order)),
        [transition_label(x, time_prefix) for x in time_order],
        fontsize=8 if time_prefix == "W" else 9,
    )
    ax.set_yticks([])
    strip_ax.set(xticks=[], yticks=[], xlabel="sign\n+ / −")
    strip_ax.xaxis.label.set_fontsize(8)
    cluster_map = clusters.set_index("gene")["cluster"]
    ranges = _cluster_ranges(ordered_genes, cluster_map)
    for start, _ in list(ranges.values())[1:]:
        ax.axhline(start - 0.5, color="black", linewidth=2.5)
        strip_ax.axhline(start - 0.5, color="black", linewidth=2.5)

    for cluster, (start, end) in ranges.items():
        selected = [gene for gene in representative_genes.get(cluster, []) if gene in ordered_genes]
        if not selected:
            continue
        transform = blended_transform_factory(ax.transAxes, ax.transData)
        top, bottom = start - 0.4, end - 0.6
        middle = (top + bottom) / 2
        ax.plot([1.02, 1.02], [top, bottom], transform=transform, color="0.25", linewidth=1.2, clip_on=False)
        ax.plot([1.005, 1.02], [top, top], transform=transform, color="0.25", linewidth=1.2, clip_on=False)
        ax.plot([1.005, 1.02], [bottom, bottom], transform=transform, color="0.25", linewidth=1.2, clip_on=False)
        ax.text(
            1.055,
            middle,
            "\n".join(gene_label(gene, gene_labels) for gene in selected),
            transform=transform,
            ha="left",
            va="center",
            fontsize=10,
            linespacing=1.5,
            clip_on=False,
        )
        ax.text(
            1.30,
            middle,
            phase_labels.get(cluster, ""),
            transform=transform,
            ha="left",
            va="center",
            fontsize=12,
            fontstyle="italic",
            clip_on=False,
        )

    colorbar = fig.colorbar(image, cax=colorbar_ax)
    colorbar_ax.yaxis.set_ticks_position("left")
    colorbar_ax.yaxis.set_label_position("left")
    colorbar.set_label("Row-normalized outgoing connections")
    _save_figure(fig, output_path)

    values = pd.DataFrame(index=totals.index)
    for label in time_order:
        display = transition_label(label, time_prefix)
        values[f"{display} total"] = totals[label]
        values[f"{display} normalized"] = normalized[label]
    values["signed balance"] = mean_balance
    values.index = [gene_label(gene, gene_labels) for gene in values.index]
    return values


def mean_expression_table(adata, time_col: str) -> pd.DataFrame:
    times = pd.to_numeric(adata.obs[time_col]).to_numpy()
    rows = []
    for time in np.sort(np.unique(times)):
        idx = np.flatnonzero(times == time)
        values = adata.X[idx]
        mean = np.asarray(values.mean(axis=0)).ravel() if sparse.issparse(values) else np.asarray(values).mean(axis=0)
        rows.append(pd.DataFrame({"gene": adata.var_names.astype(str).str.upper(), "time": time, "expression": mean}))
    return pd.concat(rows, ignore_index=True)


def plot_expression_heatmap(
    expression: pd.DataFrame,
    ordered_genes: list[str],
    clusters: pd.DataFrame,
    time_prefix: str,
    output_path: Path,
    gene_labels: dict[str, str] | None = None,
) -> pd.DataFrame:
    times = sorted(expression["time"].unique())
    matrix = expression.pivot(index="gene", columns="time", values="expression").reindex(
        index=ordered_genes, columns=times
    )
    normalized = matrix.div(matrix.max(axis=1).replace(0, 1), axis=0).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 7))
    image = ax.imshow(normalized, aspect="auto", cmap="YlOrRd", interpolation="bilinear", vmin=0, vmax=1)
    ax.set_xticks(range(len(times)), [f"{time_prefix}{int(t)}" for t in times])
    ax.set_yticks([])
    ranges = _cluster_ranges(ordered_genes, clusters.set_index("gene")["cluster"])
    for start, _ in list(ranges.values())[1:]:
        ax.axhline(start - 0.5, color="black", linewidth=2.5)
    ax.spines[["top", "right"]].set_visible(True)
    fig.colorbar(image, ax=ax, label="Row-normalized expression", fraction=0.04, pad=0.03)
    fig.tight_layout()
    _save_figure(fig, output_path)

    values = pd.DataFrame(index=matrix.index)
    for time in times:
        label = f"{time_prefix}{int(time)}"
        values[f"{label} normalized"] = normalized[time]
    values.index = [gene_label(gene, gene_labels) for gene in values.index]
    return values


def regulatory_cluster_table(
    activity: pd.DataFrame,
    ordered_genes: list[str],
    clusters: pd.DataFrame,
    cluster_peaks: dict[int, str],
    phase_labels: dict[int, str],
    representative_genes: dict[int, list[str]],
    time_prefix: str,
    gene_labels: dict[str, str] | None = None,
) -> pd.DataFrame:
    cluster_map = clusters.set_index("gene")["cluster"]
    representatives = {
        gene for genes in representative_genes.values() for gene in genes
    }
    table = pd.DataFrame({"TF": ordered_genes})
    table["Cluster"] = table["TF"].map(cluster_map).astype(int)
    table["Phase"] = table["Cluster"].map(phase_labels)
    table["Representative"] = table["TF"].isin(representatives)
    table["Peak transition"] = table["Cluster"].map(cluster_peaks).map(
        lambda x: transition_label(x, time_prefix)
    )

    for label in _ordered_transitions(activity):
        display = transition_label(label, time_prefix)
        indexed = activity[activity["time_label"] == label].set_index("gene")
        table[f"{display} activated"] = table["TF"].map(indexed["activated"]).fillna(0).astype(int)
        table[f"{display} repressed"] = table["TF"].map(indexed["repressed"]).fillna(0).astype(int)
    table["TF"] = table["TF"].map(lambda gene: gene_label(gene, gene_labels))
    return table


# Temporal subnetworks and TF cooperation

def plot_temporal_subnetwork(
    edges: pd.DataFrame,
    regulators: list[str],
    targets: list[str],
    transitions: list[str],
    gene_colors: dict[str, str],
    max_edges_per_regulator: int,
    layout: str,
    time_prefix: str,
    output_path: Path,
    figsize_per_panel: tuple[float, float],
    ncols: int,
    axis_margin: float,
    node_size: int,
    gene_labels: dict[str, str] | None = None,
) -> pd.DataFrame:
    regulators = [gene.upper() for gene in regulators]
    targets = [gene.upper() for gene in targets]
    genes = regulators + [gene for gene in targets if gene not in regulators]
    selected = edges[
        edges["time_label"].isin(transitions)
        & edges["gene1"].isin(regulators)
        & edges["gene2"].isin(genes)
        & (edges["gene1"] != edges["gene2"])
    ].copy()
    selected = (
        selected.sort_values(
            ["time_start", "gene1", "strength", "rank"],
            ascending=[True, True, False, True],
        )
        .groupby(["time_label", "gene1"], sort=False)
        .head(max_edges_per_regulator)
    )

    aggregate = selected.groupby(["gene1", "gene2"], as_index=False)["strength"].sum()
    graph = nx.DiGraph()
    graph.add_nodes_from(genes)
    graph.add_weighted_edges_from(aggregate[["gene1", "gene2", "strength"]].itertuples(index=False, name=None))
    if layout == "spring":
        positions = nx.spring_layout(graph.to_undirected(), seed=7, weight="weight")
    elif layout == "circular":
        positions = nx.circular_layout(graph)
    else:
        raise ValueError("layout must be 'spring' or 'circular'")

    label_font_size = 13
    display_labels = {gene: gene_label(gene, gene_labels) for gene in genes}
    longest_label = max(
        _label_size(label, label_font_size, padding=0.35)[0]
        for label in display_labels.values()
    )
    node_size = max(node_size, longest_label**2)

    nrows = int(np.ceil(len(transitions) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows),
        squeeze=False,
    )
    maximum = max(float(selected["strength"].max()), 1e-12)
    for ax, label in zip(axes.flat, transitions):
        panel = selected[selected["time_label"] == label]
        panel_graph = nx.DiGraph()
        panel_graph.add_nodes_from(genes)
        for row in panel.itertuples():
            panel_graph.add_edge(row.gene1, row.gene2, sign=row.sign, strength=row.strength)
        nx.draw_networkx_nodes(
            panel_graph,
            positions,
            node_color=[gene_colors.get(gene, "white") for gene in genes],
            edgecolors="0.35",
            linewidths=0.8,
            node_size=node_size,
            alpha=0.5,
            ax=ax,
        )
        nx.draw_networkx_labels(
            panel_graph,
            positions,
            labels=display_labels,
            font_size=label_font_size,
            ax=ax,
        )
        for sign, color, arrowsize in [(1, "#d62728", 16), (-1, "#1f77b4", 18)]:
            signed = [(u, v, data) for u, v, data in panel_graph.edges(data=True) if np.sign(data["sign"]) == sign]
            if signed:
                nx.draw_networkx_edges(
                    panel_graph,
                    positions,
                    edgelist=[(u, v) for u, v, _ in signed],
                    width=[0.8 + 3.7 * data["strength"] / maximum for _, _, data in signed],
                    edge_color=color,
                    arrows=True,
                    arrowsize=arrowsize,
                    arrowstyle="-|>",
                    connectionstyle="arc3,rad=0.08",
                    node_size=node_size,
                    alpha=0.85,
                    ax=ax,
                )
        ax.set_title(transition_label(label, time_prefix))
        ax.margins(axis_margin)
        ax.set_axis_off()
    for ax in axes.flat[len(transitions):]:
        ax.set_axis_off()
    fig.legend(
        handles=[
            Line2D([0], [0], color="#d62728", linewidth=2.5, label="activation"),
            Line2D([0], [0], color="#1f77b4", linewidth=2.5, label="repression"),
        ],
        loc="upper right",
        frameon=False,
    )
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.16, top=0.95)
    _save_figure(fig, output_path, normalize_svg_fonts=True)
    output = selected.sort_values(["time_start", "gene1", "rank"]).reset_index(drop=True)
    for column in ["gene1", "gene2"]:
        output[column] = output[column].map(lambda gene: gene_label(gene, gene_labels))
    return output


def top_tf_cooperation(
    edges: pd.DataFrame,
    top_n: int = 400,
    max_edges_per_tf: int = 10_000,
) -> pd.DataFrame:
    """Rank TF pairs by their maximum number of shared unsigned targets."""
    rows = []
    for label, transition_edges in edges.groupby("time_label", sort=False):
        transition_edges = transition_edges[transition_edges["gene1_is_TF"]].copy()
        transition_edges = (
            transition_edges.sort_values(["gene1", "strength"], ascending=[True, False])
            .groupby("gene1", sort=False)
            .head(max_edges_per_tf)
            .drop_duplicates(["gene1", "gene2", "sign"])
        )
        targets = transition_edges.groupby("gene1")["gene2"].apply(set)
        targets = targets[targets.map(len) >= 10]
        inverted = defaultdict(list)
        for tf, genes in targets.items():
            for gene in genes:
                inverted[gene].append(tf)
        shared = defaultdict(int)
        for tfs in inverted.values():
            for pair in itertools.combinations(sorted(tfs), 2):
                shared[pair] += 1
        rows.extend(
            {"time_label": label, "tf1": pair[0], "tf2": pair[1], "shared_unsigned": value}
            for pair, value in shared.items()
        )
    pair_time = pd.DataFrame(rows)
    return (
        pair_time.groupby(["tf1", "tf2"], as_index=False)["shared_unsigned"]
        .max()
        .nlargest(top_n, "shared_unsigned")
        .reset_index(drop=True)
    )


# Fate-preference analysis

def _mean_vector(adata) -> np.ndarray:
    values = adata.X
    if hasattr(values, "todense"):
        values = values.todense()
    return np.asarray(values.mean(axis=0)).ravel()


def load_tf_names(path: Path) -> set[str]:
    if path.suffix == ".txt":
        return {line.strip().upper() for line in path.read_text().splitlines() if line.strip()}
    return set(pd.read_csv(path, sep="\t")["Symbol"].astype(str).str.upper())


def _preferred_fate(values, fate1: str, fate2: str):
    return np.select([values < 0, values > 0], [fate1, fate2], default="tie")


def fate_preference_analysis(
    adata,
    interaction_matrix: np.ndarray,
    tf_names: set[str],
    time_col: str,
    state_col: str,
    source_time: int,
    source_states: list[str],
    fate1_time: int,
    fate1_states: list[str],
    fate2_time: int,
    fate2_states: list[str],
    fate1_label: str,
    fate2_label: str,
) -> dict:
    source = adata[(adata.obs[time_col] == source_time) & adata.obs[state_col].isin(source_states)]
    fate1 = adata[(adata.obs[time_col] == fate1_time) & adata.obs[state_col].isin(fate1_states)]
    fate2 = adata[(adata.obs[time_col] == fate2_time) & adata.obs[state_col].isin(fate2_states)]
    source_expression = _mean_vector(source)
    target_difference = _mean_vector(fate2) - _mean_vector(fate1)
    regulatory_shift = interaction_matrix @ target_difference
    fate_effect = source_expression * regulatory_shift
    genes = np.asarray(adata.var_names.astype(str))

    report = pd.DataFrame(
        {
            "gene": genes,
            "source_expression": source_expression,
            "regulatory_shift": regulatory_shift,
            "fate_preference_effect": fate_effect,
            "is_TF": pd.Index(genes).str.upper().isin(tf_names),
        }
    )
    report["regulatory_shift_preferred_fate"] = _preferred_fate(
        report["regulatory_shift"], fate1_label, fate2_label
    )
    report["fate_preference_preferred_fate"] = _preferred_fate(
        report["fate_preference_effect"], fate1_label, fate2_label
    )
    return {
        "report": report,
        "matrix": interaction_matrix,
        "target_difference": target_difference,
        "fate1": fate1,
        "fate2": fate2,
        "fate1_label": fate1_label,
        "fate2_label": fate2_label,
    }


def plot_top_tf_scores(
    result: dict,
    score: str,
    fate_colors: dict[str, str],
    output_path: Path,
    n_per_fate: int = 8,
    max_xticks=None,
    figsize=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    report = result["report"].query("is_TF").copy()
    report["absolute_rank"] = report[score].abs().rank(ascending=False, method="min").astype(int)
    preferred_column = (
        "regulatory_shift_preferred_fate"
        if score == "regulatory_shift"
        else "fate_preference_preferred_fate"
    )
    report["preferred_fate"] = report[preferred_column]
    ranking = report[["gene", score, "absolute_rank", "preferred_fate"]].sort_values("absolute_rank")
    plotted = pd.concat(
        [
            report[report[score] < 0].nsmallest(n_per_fate, score),
            report[report[score] > 0].nlargest(n_per_fate, score),
        ]
    ).sort_values(score)
    colors = np.where(
        plotted[score] < 0,
        fate_colors[result["fate1_label"]],
        fate_colors[result["fate2_label"]],
    )
    fig, ax = plt.subplots(figsize=(5, 6) if figsize is None else figsize)
    ax.barh(plotted["gene"], plotted[score], color=colors, alpha=0.75)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Regulatory shift" if score == "regulatory_shift" else "Fate preference score")
    ax.text(0, 1.01, f"← {result['fate1_label']}", transform=ax.transAxes, ha="left")
    ax.text(1, 1.01, f"{result['fate2_label']} →", transform=ax.transAxes, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
    if max_xticks is not None:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=max_xticks))
    fig.tight_layout()
    _save_figure(fig, output_path)
    shown = plotted[ranking.columns].copy()
    shown.insert(0, "display_order", range(1, len(shown) + 1))
    return ranking, shown


def differential_expression_comparison(
    result: dict,
) -> pd.DataFrame:
    combined = sc.concat(
        [result["fate1"], result["fate2"]],
        label="comparison_fate",
        keys=[result["fate1_label"], result["fate2_label"]],
    )
    sc.tl.rank_genes_groups(
        combined,
        groupby="comparison_fate",
        groups=[result["fate2_label"]],
        reference=result["fate1_label"],
        method="wilcoxon",
        rankby_abs=False,
        use_raw=False,
    )
    de = sc.get.rank_genes_groups_df(combined, group=result["fate2_label"]).rename(
        columns={
            "names": "gene",
            "logfoldchanges": "de_logfoldchange",
            "pvals_adj": "de_adjusted_pvalue",
        }
    )
    de["de_preferred_fate"] = _preferred_fate(
        de["de_logfoldchange"], result["fate1_label"], result["fate2_label"]
    )
    report = result["report"].query("is_TF").copy()
    report["regulatory_shift_absolute_rank"] = report["regulatory_shift"].abs().rank(ascending=False, method="min").astype(int)
    report["fate_preference_effect_absolute_rank"] = report["fate_preference_effect"].abs().rank(ascending=False, method="min").astype(int)
    comparison = report.merge(de, on="gene", how="left")
    comparison["de_absolute_rank"] = comparison["de_logfoldchange"].abs().rank(ascending=False, method="min").astype("Int64")
    comparison["preferred_fate"] = comparison["regulatory_shift_preferred_fate"]
    comparison["direction_agreement"] = comparison["preferred_fate"] == comparison["de_preferred_fate"]
    columns = [
        "gene",
        "regulatory_shift_absolute_rank",
        "fate_preference_effect_absolute_rank",
        "preferred_fate",
        "de_absolute_rank",
        "de_logfoldchange",
        "de_adjusted_pvalue",
        "de_preferred_fate",
        "direction_agreement",
    ]
    return comparison[columns].sort_values("fate_preference_effect_absolute_rank")


def _fate_edges(result: dict, tf_name: str, top_n: int) -> pd.DataFrame:
    report = result["report"]
    source = np.flatnonzero(report["gene"].str.upper() == tf_name.upper()).item()
    weights = result["matrix"][source]
    effects = report.iloc[source]["source_expression"] * weights * result["target_difference"]
    order = np.argsort(-np.abs(effects))[:top_n]
    return pd.DataFrame(
        {
            "target_gene": report.iloc[order]["gene"].to_numpy(),
            "interaction_type": np.where(weights[order] > 0, "activation", "repression"),
            "edge_fate_preference_effect": effects[order],
            "preferred_fate": np.where(
                effects[order] < 0, result["fate1_label"], result["fate2_label"]
            ),
        }
    )


def _pack_rectangle_labels(items: list[tuple[str, float]]) -> tuple[list[tuple], float, float]:
    padding, horizontal_gap, vertical_gap = 10, 24, 10
    sizes = [_label_size(label, font_size,padding=0.12) for label, font_size in items]
    columns = min(3, max(1, round(np.sqrt(1.5 * len(items)))))
    rows = [list(zip(items[index:index + columns], sizes[index:index + columns]))
            for index in range(0, len(items), columns)]
    row_widths = [sum(size[0] for _, size in row) + horizontal_gap * (len(row) - 1) for row in rows]
    row_heights = [max(size[1] for _, size in row) for row in rows]
    width = max(row_widths) + 2 * padding
    height = sum(row_heights) + vertical_gap * (len(rows) - 1) + 2 * padding

    labels = []
    y = height / 2 - padding
    for row, row_width, row_height in zip(rows, row_widths, row_heights):
        y -= row_height / 2
        x = -row_width / 2
        for (label, font_size), (label_width, _) in row:
            x += label_width / 2
            labels.append((label, font_size, x, y, label_width, row_height))
            x += label_width / 2 + horizontal_gap
        y -= row_height / 2 + vertical_gap
    return labels, width / 2, height / 2


def plot_fate_subnetwork(
    result: dict,
    tf_name: str,
    fate_colors: dict[str, str],
    output_path: Path,
    top_n: int = 15,
    figsize: tuple[float, float] = (10, 6),
) -> pd.DataFrame:
    target_font_size, hub_font_size, fate_font_size = 20, 20, 24
    edges = _fate_edges(result, tf_name, top_n)
    groups = {}
    for fate, side in [(result["fate1_label"], -1), (result["fate2_label"], 1)]:
        for kind, vertical in [("activation", 1), ("repression", -1)]:
            frame = edges.query("preferred_fate == @fate and interaction_type == @kind").copy()
            if frame.empty:
                continue
            frame["font_size"] = target_font_size
            frame = frame.reset_index(drop=True)
            items = list(frame[["target_gene", "font_size"]].itertuples(index=False, name=None))
            labels, radius_x, radius_y = _pack_rectangle_labels(items)
            groups[(side, vertical)] = {
                "frame": frame,
                "labels": labels,
                "rx": radius_x,
                "ry": radius_y,
                "fate": fate,
            }

    hub_width, hub_height = _label_size(tf_name, hub_font_size, padding=0.4)
    hub_half_width = hub_width / 2
    for side in (-1, 1):
        side_groups = [key for key in groups if key[0] == side]
        for key in side_groups:
            group = groups[key]
            group["cx"] = side * (hub_half_width + 45 + group["rx"])
            group["cy"] = 0 if len(side_groups) == 1 else key[1] * (group["ry"] + 13)

    x_values = [group["cx"] + sign * group["rx"] for group in groups.values() for sign in (-1, 1)]
    y_values = [group["cy"] + sign * group["ry"] for group in groups.values() for sign in (-1, 1)]
    x_limits = (min(x_values + [-hub_half_width]) - 12, max(x_values + [hub_half_width]) + 12)
    y_limits = (min(y_values + [-20]) - 26, max(y_values + [20]) + 12)
    fig, ax = plt.subplots(figsize=figsize)
    ax.set(xlim=x_limits, ylim=y_limits)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch(
        (-hub_half_width, -hub_height / 2), hub_width, hub_height,
        boxstyle="round,pad=0,rounding_size=4",
        facecolor="white", edgecolor="black", linewidth=1.5, zorder=3,
    ))
    ax.annotate(
        tf_name, (0, 0), xytext=(0, -1.5), textcoords="offset points",
        ha="center", va="center", fontsize=hub_font_size, fontweight="bold", zorder=4,
    )

    for (side, vertical), group in groups.items():
        color = fate_colors[group["fate"]]
        width, height = 2 * group["rx"], 2 * group["ry"]
        ax.add_patch(FancyBboxPatch(
            (group["cx"] - group["rx"], group["cy"] - group["ry"]),
            width,
            height,
            boxstyle=f"round,pad=0,rounding_size={min(0.6 * min(width, height), height / 2)}",
            facecolor=color,
            edgecolor=color,
            linewidth=1.2,
            alpha=0.4,
        ))
        for label, font_size, x, y, label_width, label_height in group["labels"]:
            center_x, center_y = group["cx"] + x, group["cy"] + y
            ax.add_patch(FancyBboxPatch(
                (center_x - label_width / 2, center_y - label_height / 2),
                label_width, label_height,
                boxstyle="round,pad=0,rounding_size=4",
                facecolor="white", edgecolor=color, linewidth=0.6, zorder=3,
            ))
            ax.annotate(
                label, (center_x, center_y), xytext=(0, -1.5), textcoords="offset points",
                ha="center", va="center", fontsize=font_size, zorder=4,
            )
        ax.annotate(
            "",
            xy=(group["cx"] - side * group["rx"], group["cy"]),
            xytext=(0, 0),
            zorder=2,
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#d62728" if vertical == 1 else "#1f77b4",
                "linewidth": 3,
                "mutation_scale": 15,
                "shrinkA": 2,
                "shrinkB": 2,
                "connectionstyle": f"arc3,rad={-vertical * side * 0.16 if group['cy'] else 0}",
            },
        )

    ax.text(0, 0, f"◄ {result['fate1_label']}", transform=ax.transAxes, ha="left", va="bottom", fontsize=fate_font_size, fontstyle="italic", color="0.4")
    ax.text(1, 0, f"{result['fate2_label']} ►", transform=ax.transAxes, ha="right", va="bottom", fontsize=fate_font_size, fontstyle="italic", color="0.4")
    _save_figure(fig, output_path, normalize_svg_fonts=True)
    return edges


# supplementary comparisons

def plot_max_reach_vs_expression(
    activity: pd.DataFrame,
    expression: pd.DataFrame,
    output_path: Path,
    top_n_labels: int = 15,
    gene_labels: dict[str, str] | None = None,
    figsize=None
) -> pd.DataFrame:
    
    metrics = activity.groupby(["gene", "is_tf"], as_index=False).agg(
        maximum_targets=("total", "max"),
        active_transitions=("total", lambda x: int((x > 0).sum())),
    )

    mean_expression = expression.groupby("gene", as_index=False).agg(mean_expression=("expression", "mean"))
    table = metrics.query("is_tf and active_transitions >= 3 and maximum_targets >= 20").merge(mean_expression, on="gene")
    table = table[table["mean_expression"] > 0].copy()
    table["targets_per_expression_score"] = table["maximum_targets"] / table["mean_expression"]
    table["rank"] = table["targets_per_expression_score"].rank(
        ascending=False, method="min"
    ).astype(int)

    top = table.nlargest(top_n_labels, "targets_per_expression_score")
    highlighted = table.index.isin(top.index)
    fig, ax = plt.subplots(figsize=(4, 3) if figsize is None else figsize)
    ax.scatter(table.loc[~highlighted, "mean_expression"], table.loc[~highlighted, "maximum_targets"], s=32, color="#6E8CA0", alpha=0.55)
    ax.scatter(table.loc[highlighted, "mean_expression"], table.loc[highlighted, "maximum_targets"], s=55, color="#D1495B", edgecolor="white", linewidth=0.6)
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Mean expression over time",
        ylabel="Maximum number of predicted targets across transitions",
        title="Maximum regulatory reach relative to mean expression",
    )

    ax.margins(x=0.12, y=0.12)
    x_limits, y_limits = ax.get_xlim(), ax.get_ylim()
    texts = [ax.text(row.mean_expression, row.maximum_targets, gene_label(row.gene, gene_labels), fontsize=9) for row in top.itertuples()]
    adjust_text(
        texts,
        x=top["mean_expression"].to_numpy(),
        y=top["maximum_targets"].to_numpy(),
        ax=ax,
        expand=(1.15, 1.25),
        force_text=(0.2, 0.3),
        force_static=(0.15, 0.25),
        ensure_inside_axes=True,
        expand_axes=False,
        arrowprops={"arrowstyle": "-", "color": "0.6", "linewidth": 0.5},
    )
    ax.set_xlim(x_limits)
    ax.set_ylim(y_limits)
    fig.tight_layout()
    _save_figure(fig, output_path)
    table = table.sort_values("rank")
    table["gene"] = table["gene"].map(lambda gene: gene_label(gene, gene_labels))
    return table.drop(columns="is_tf")


def plot_expression_change_vs_outdegree(
    activity: pd.DataFrame,
    expression: pd.DataFrame,
    start: int,
    end: int,
    time_prefix: str,
    output_path: Path,
    top_n_labels: int = 12,
    gene_labels: dict[str, str] | None = None,
    figsize=(6,6),
) -> pd.DataFrame:
    
    start_expression = expression.query("time == @start")[["gene", "expression"]].rename(columns={"expression": "start_expression"})
    end_expression = expression.query("time == @end")[["gene", "expression"]].rename(columns={"expression": "end_expression"})
    table = start_expression.merge(end_expression, on="gene")
    table["expression_log2fc"] = np.log2(table["end_expression"] + 1e-6) - np.log2(table["start_expression"] + 1e-6)
    outgoing = activity.query("time_start == @start and time_end == @end and is_tf")[["gene", "total"]]
    table = table.merge(outgoing, on="gene").rename(columns={"total": "outdegree"})
    top = table.nlargest(top_n_labels, "outdegree")
    highlighted = table.index.isin(top.index)
    fig, ax = plt.subplots(figsize=figsize)

    ax.scatter(table.loc[~highlighted, "expression_log2fc"], table.loc[~highlighted, "outdegree"], s=32, color="#6E8CA0", alpha=0.55, edgecolors="none", zorder=1)
    ax.scatter(table.loc[highlighted, "expression_log2fc"], table.loc[highlighted, "outdegree"], s=60, color="#E05568", alpha=0.95, edgecolor="white", linewidth=0.6, zorder=3)
    ax.axvline(0, color="0.2", linewidth=1)
    ax.set(xlabel=f"Differential expression logFC between {time_prefix}{start}–{time_prefix}{end}", ylabel="Number of targets", xlim=(-1, 1))
    x_limits, y_limits = ax.get_xlim(), ax.get_ylim()
    texts = [ax.text(row.expression_log2fc, row.outdegree, gene_label(row.gene, gene_labels), zorder=4) for row in top.itertuples()]
    
    adjust_text(
        texts,
        x=top["expression_log2fc"].to_numpy(),
        y=top["outdegree"].to_numpy(),
        ax=ax,
        # expand=(1.2, 1.3),
        force_text=(0.2, 0.3),
        force_static=(0.2, 0.3),
        ensure_inside_axes=True,
        expand_axes=False,
        arrowprops={"arrowstyle": "-", "color": "0.55", "linewidth": 0.6, "shrinkA": 4, "shrinkB": 3},
    )

    ax.set_xlim(x_limits)
    ax.set_ylim(y_limits)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    _save_figure(fig, output_path, normalize_svg_fonts=True)
    table["gene"] = table["gene"].map(lambda gene: gene_label(gene, gene_labels))
    return table


# trajectories

def sample_transport_trajectories(
    adata,
    matrices: dict[str, np.ndarray],
    time_col: str,
    state_col: str,
    start_states: list[str],
    seed: int = 0,
) -> pd.DataFrame:
    import ot

    values = adata.X
    values = np.asarray(values.todense() if sparse.issparse(values) else values, dtype=float)
    times = sorted(pd.to_numeric(adata.obs[time_col]).unique())
    time_indices = {time: np.flatnonzero(pd.to_numeric(adata.obs[time_col]).to_numpy() == time) for time in times}
    kernels = []
    ordered_indices = [time_indices[times[0]]]

    for label, matrix in matrices.items():
        start, end = _transition_parts(label)
        source_index, target_index = time_indices[start], time_indices[end]
        cost = -(values[source_index] @ matrix @ values[target_index].T)
        source_mass = np.ones(len(source_index)) / len(source_index)
        target_mass = np.ones(len(target_index)) / len(target_index)
        plan = ot.emd(source_mass, target_mass, cost, numItermax=1_000_000)
        kernels.append(plan / plan.sum(axis=1, keepdims=True))
        ordered_indices.append(target_index)

    start = np.flatnonzero(
        adata.obs.iloc[ordered_indices[0]][state_col].astype(str).isin(start_states).to_numpy()
    )
    paths = np.empty((len(start), len(kernels) + 1), dtype=int)
    paths[:, 0] = start
    rng = np.random.default_rng(seed)
    for time_index, kernel in enumerate(kernels):
        for path_id, position in enumerate(paths[:, time_index]):
            paths[path_id, time_index + 1] = rng.choice(kernel.shape[1], p=kernel[position])

    rows = [
        {
            "path_id": path_id,
            "time_index": time_index,
            "time": times[time_index],
            "state": str(adata.obs.iloc[ordered_indices[time_index][position]][state_col]),
        }
        for path_id, path in enumerate(paths)
        for time_index, position in enumerate(path)
    ]
    return pd.DataFrame(rows)


def trajectory_flows(
    paths: pd.DataFrame,
    state_order: list[str],
    state_remap: dict[str, str] | None,
    minimum_flow: int,
) -> pd.DataFrame:
    data = paths.sort_values(["path_id", "time_index"]).copy()
    if state_remap:
        data["state"] = data["state"].replace(state_remap, regex=True)
    data["next_state"] = data.groupby("path_id")["state"].shift(-1)
    data["next_time_index"] = data.groupby("path_id")["time_index"].shift(-1)
    data["next_time"] = data.groupby("path_id")["time"].shift(-1)
    flows = (
        data[data["state"].isin(state_order) & data["next_state"].isin(state_order)]
        .groupby(["time_index", "time", "state", "next_time_index", "next_time", "next_state"])
        .size()
        .reset_index(name="value")
    )
    return flows[flows["value"] >= minimum_flow].reset_index(drop=True)


def plot_sankey(
    flows: pd.DataFrame,
    state_order: list[str],
    state_colors: dict[str, str],
    time_prefix: str,
    output_path: Path,
    height: int,
    width: int = None,
) -> None:
    """Draw the compact paper Sankey with Plotly"""
    import plotly.graph_objects as go

    sources = list(zip(flows["time_index"].astype(int), flows["state"]))
    targets = list(zip(flows["next_time_index"].astype(int), flows["next_state"]))
    nodes = sorted(set(sources + targets), key=lambda node: (node[0], state_order.index(node[1])))
    node_id = {node: index for index, node in enumerate(nodes)}

    def rgba(color: str) -> str:
        color = color.lstrip("#")
        red, green, blue = (int(color[index:index + 2], 16) for index in (0, 2, 4))
        return f"rgba({red},{green},{blue},0.28)"

    figure = go.Figure(go.Sankey(
        orientation="h",
        arrangement="snap",
        node={
            "label": [state for _, state in nodes],
            "color": [state_colors[state] for _, state in nodes],
            "pad": 14,
            "thickness": 14,
            "line": {"color": "white", "width": 1},
        },
        link={
            "source": [node_id[node] for node in sources],
            "target": [node_id[node] for node in targets],
            "value": flows["value"],
            "color": [rgba(state_colors[state]) for _, state in sources],
        },
    ))
    time_values = pd.concat([
        flows[["time_index", "time"]].rename(columns={"time_index": "index"}),
        flows[["next_time_index", "next_time"]].rename(columns={"next_time_index": "index", "next_time": "time"}),
    ]).drop_duplicates().sort_values("index")
    for index, time in enumerate(time_values["time"]):
        figure.add_annotation(
            x=index / max(len(time_values) - 1, 1), y=-0.08,
            xref="paper", yref="paper", text=f"{time_prefix}{int(time)}", showarrow=False,
        )
    figure.update_layout(width=650 if width is None else width, height=height, font_size=15, margin={"l": 10, "r": 10, "t": 10, "b": 20})
    figure.write_image(output_path, format="svg")
    figure.show()
