"""Metric definitions used by benchmark evaluation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


TOPK_SPECS = (
    (1e-4, "frac_true_in_top_0p01pct"),
    (1e-3, "frac_true_in_top_0p1pct"),
    (5e-3, "frac_true_in_top_0p5pct"),
    (1e-2, "frac_true_in_top_1pct"),
    (2.5e-2, "frac_true_in_top_2p5pct"),
    (5e-2, "frac_true_in_top_5pct"),
)


def precision_metric_name(recall_name: str) -> str:
    return recall_name.replace("frac_true_in_top_", "precision_in_top_")


def _validate(predicted: np.ndarray, ground_truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    predicted = np.asarray(predicted)
    ground_truth = np.asarray(ground_truth)
    if predicted.shape != ground_truth.shape:
        raise ValueError(f"shape mismatch: pred {predicted.shape} vs gt {ground_truth.shape}")
    if not np.all(np.isin(np.unique(ground_truth), [-1, 0, 1])):
        raise ValueError("ground_truth must be encoded in {-1, 0, +1}")
    return predicted, ground_truth


def _binary_task(predicted: np.ndarray, ground_truth: np.ndarray, sign):
    if sign is None:
        return np.abs(ground_truth).ravel(), np.abs(predicted).ravel()
    if sign == +1:
        return (ground_truth == +1).ravel().astype(int), predicted.ravel()
    if sign == -1:
        return (ground_truth == -1).ravel().astype(int), -predicted.ravel()
    raise ValueError("sign must be None, +1, or -1")


def weighted_density(predicted: np.ndarray, ignore_diagonal: bool = False) -> float:
    """Mean absolute edge weight after normalization by the largest weight."""
    mask = np.ones_like(predicted, dtype=bool)
    if ignore_diagonal:
        np.fill_diagonal(mask, False)
    values = np.abs(predicted[mask]).ravel()
    return float(np.mean(values / (np.max(values) + 1e-10)))


def average_precision_metrics(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
    sign=None,
    ignore_diagonal: bool = False,
) -> dict:
    """Return the AP ratio and its random baseline for one signed edge task."""
    predicted, ground_truth = _validate(predicted, ground_truth)
    if ignore_diagonal:
        predicted = predicted.copy()
        ground_truth = ground_truth.copy()
        np.fill_diagonal(predicted, 0)
        np.fill_diagonal(ground_truth, 0)

    target, scores = _binary_task(predicted, ground_truth, sign)
    baseline = float(target.mean())
    if target.min() == target.max():
        ratio = np.nan
    else:
        ratio = float(average_precision_score(target, scores) / baseline) if baseline > 0 else 0.0
    return {"random_auprc": baseline, "auprc_ratio_AP": ratio}


def _average_ranks_desc(scores: np.ndarray) -> np.ndarray:
    """Descending, one-based average ranks with exact score ties."""
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    n = len(scores)
    if n == 0:
        return np.empty(0, dtype=float)
    same = (sorted_scores[1:] == sorted_scores[:-1]) | (
        np.isnan(sorted_scores[1:]) & np.isnan(sorted_scores[:-1])
    )
    breaks = np.flatnonzero(~same) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, n]
    ranks_sorted = np.repeat((starts + 1 + ends) / 2.0, ends - starts)
    ranks = np.empty_like(ranks_sorted)
    ranks[order] = ranks_sorted
    return ranks


def _empty_top_fraction_metrics() -> dict:
    out = {"random_precision_top_fraction": np.nan}
    for _, recall_name in TOPK_SPECS:
        out[recall_name] = np.nan
        out[precision_metric_name(recall_name)] = np.nan
    return out


def _unsigned_top_fraction_metrics(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
    row_names: list[str] | None,
) -> tuple[dict, dict | None]:
    target = np.abs(ground_truth).astype(bool)
    target_flat = target.ravel()
    n_candidates = target_flat.size
    p_total = int(target_flat.sum())
    metrics = _empty_top_fraction_metrics()
    if n_candidates == 0 or p_total == 0:
        return metrics, None

    ranks = _average_ranks_desc(np.abs(predicted).ravel())
    positive_ranks = ranks[target_flat]
    support = int(np.count_nonzero(predicted))
    metrics["random_precision_top_fraction"] = float(p_total / n_candidates)

    cutoffs = []
    for fraction, recall_name in TOPK_SPECS:
        k = max(1, int(np.ceil(fraction * n_candidates)))
        cutoffs.append((k, recall_name))
        if k > support:
            continue
        true_positives = int(np.sum(positive_ranks <= k))
        metrics[recall_name] = float(true_positives / p_total)
        metrics[precision_metric_name(recall_name)] = float(true_positives / k)

    if row_names is None:
        return metrics, None

    ranks_2d = ranks.reshape(target.shape)
    by_tf = {}
    for row, name in enumerate(row_names):
        row_target = target[row]
        p_row = int(row_target.sum())
        if p_row == 0:
            continue
        row_ranks = ranks_2d[row, row_target]
        values = {"P": p_row}
        for k, recall_name in cutoffs:
            precision_name = precision_metric_name(recall_name)
            if k > support:
                values.update({recall_name: np.nan, precision_name: np.nan, f"{recall_name}_tp": np.nan})
                continue
            true_positives = int(np.sum(row_ranks <= k))
            values.update(
                {
                    recall_name: float(true_positives / p_row),
                    precision_name: float(true_positives / k),
                    f"{recall_name}_tp": true_positives,
                }
            )
        by_tf[str(name)] = values

    breakdown = {
        "P_total": p_total,
        "n_candidates": n_candidates,
        "random_precision_top_fraction": metrics["random_precision_top_fraction"],
        "by_tf": by_tf,
    }
    return metrics, breakdown


def _signed_top_fraction_metrics(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
    row_names: list[str] | None,
) -> tuple[dict, dict | None]:
    
    pred_flat = predicted.ravel()
    gt_flat = ground_truth.ravel()
    n_rows, n_cols = predicted.shape
    n_candidates = gt_flat.size
    p_total = int(np.count_nonzero(gt_flat))
    metrics = _empty_top_fraction_metrics()

    if n_candidates == 0 or p_total == 0:
        return metrics, None

    order = np.argsort(-np.abs(pred_flat), kind="stable")
    signed_hits = (gt_flat != 0) & (np.sign(pred_flat) == gt_flat)
    support = int(np.count_nonzero(predicted))
    metrics["random_precision_top_fraction"] = float(p_total / n_candidates / 2.0)

    cutoffs = []
    for fraction, recall_name in TOPK_SPECS:
        k = max(1, int(np.ceil(fraction * n_candidates)))
        cutoffs.append((k, recall_name))
        if k > support:
            continue
        true_positives = int(np.count_nonzero(signed_hits[order[:k]]))
        metrics[recall_name] = float(true_positives / p_total)
        metrics[precision_metric_name(recall_name)] = float(true_positives / k)

    if row_names is None:
        return metrics, None

    hit_matrix = signed_hits.reshape(n_rows, n_cols)
    gt_exists = ground_truth != 0
    ordered_rows = order // n_cols
    ordered_cols = order % n_cols
    by_tf = {}

    for row, name in enumerate(row_names):
        p_row = int(np.count_nonzero(gt_exists[row]))
        if p_row == 0:
            continue
        values = {"P": p_row}
        for k, recall_name in cutoffs:
            precision_name = precision_metric_name(recall_name)
            if k > support:
                values.update({recall_name: np.nan, precision_name: np.nan, f"{recall_name}_tp": np.nan})
                continue
            mask = ordered_rows[:k] == row
            true_positives = int(np.count_nonzero(hit_matrix[row, ordered_cols[:k][mask]]))
            values.update(
                {
                    recall_name: float(true_positives / p_row),
                    precision_name: float(true_positives / k),
                    f"{recall_name}_tp": true_positives,
                }
            )
        by_tf[str(name)] = values

    breakdown = {
        "P_total": p_total,
        "n_candidates": n_candidates,
        "random_precision_top_fraction": metrics["random_precision_top_fraction"],
        "by_tf": by_tf,
    }
    return metrics, breakdown


def full_network_metrics(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
    signed: bool,
    breakdown_row_names: list[str] | None = None,
) -> dict:
    """Metrics used for the real-data union network at each transition."""
    predicted, ground_truth = _validate(predicted, ground_truth)
    if signed:
        rank_metrics, breakdown = _signed_top_fraction_metrics(predicted, ground_truth, breakdown_row_names)
        out = rank_metrics
    else:
        rank_metrics, breakdown = _unsigned_top_fraction_metrics(predicted, ground_truth, breakdown_row_names)
        out = {
            **average_precision_metrics(predicted, ground_truth),
            "weighted_density": weighted_density(predicted),
            **rank_metrics,
        }
    if breakdown_row_names is not None:
        out["rank_breakdown"] = breakdown
    return out
