"""Temporal evaluation for the B-cell and atherosclerosis benchmarks.

The returned dictionary keeps the paths used by ``temporal_eval/results.pkl`` files, but 
only stores values read by the paper exporter.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import wandb

from src.benchmark.naming import display_transition_label
from src.benchmark.types import PredictionBundle
from src.utils.metrics import average_precision_metrics, full_network_metrics


GROUND_TRUTHS = {
    "BCellDonor1": {
        "union": "interactions",
        "early": "interactions_D4_all",
        "late": "interactions_D6_all",
        "early_label": "early_only_all",
        "late_label": "late_only_all",
    },
    "CADstanford": {
        "union": "interactions",
        "early": "interactions_early",
        "late": "interactions_late",
        "early_label": "early_only",
        "late_label": "late_only",
    },
}


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def _ground_truths(dataset_name: str, dataset) -> tuple[dict, str, str]:
    config = GROUND_TRUTHS[dataset_name]
    adata = dataset.get_adata()
    matrices = {
        name: _dense(adata.varp[key])
        for name, key in (("union", config["union"]), ("early", config["early"]), ("late", config["late"]))
    }

    early_present = matrices["early"] != 0
    late_present = matrices["late"] != 0
    early_only = np.zeros_like(matrices["early"])
    late_only = np.zeros_like(matrices["late"])
    early_only[early_present & ~late_present] = matrices["early"][early_present & ~late_present]
    late_only[late_present & ~early_present] = matrices["late"][late_present & ~early_present]

    early_label = config["early_label"]
    late_label = config["late_label"]
    return {"union": matrices["union"], early_label: early_only, late_label: late_only}, early_label, late_label


def _timepoints(bundle: PredictionBundle) -> tuple[dict, dict]:
    predictions = {tp: matrix for tp, matrix in enumerate(bundle.matrices)}
    predictions["total"] = bundle.global_matrix
    labels = {
        tp: display_transition_label(bundle.dataset_name, tp)
        for tp in range(len(bundle.matrices))
    }
    labels["total"] = "TOTAL"
    return predictions, labels


def _per_tf_metrics(prediction, truth, sign=None):
    """Keep the exact positive count used by the reference-count table."""
    metrics = average_precision_metrics(prediction, truth, sign=sign)
    metrics["P"] = int(np.count_nonzero(truth if sign is None else truth == sign))
    return metrics


def evaluate_temporal(
    dataset_name: str,
    dataset,
    bundle: PredictionBundle,
    run_dir: str,
    run_index: int = -1,
) -> dict:
    """Evaluate exactly the B-cell/atherosclerosis quantities used by the paper."""
    ground_truths, early_label, late_label = _ground_truths(dataset_name, dataset)
    predictions, tp_labels = _timepoints(bundle)

    expected_shape = ground_truths["union"].shape
    if any(matrix.shape != expected_shape for matrix in predictions.values()):
        shapes = sorted({matrix.shape for matrix in predictions.values()})
        raise ValueError(f"prediction shapes {shapes} do not match ground truth {expected_shape}")

    tf_mask = np.zeros(expected_shape[0], dtype=bool)
    for ground_truth in ground_truths.values():
        tf_mask |= np.any(ground_truth != 0, axis=1)
    tf_indices = np.flatnonzero(tf_mask).tolist()
    tf_names = [bundle.row_names[index] for index in tf_indices]
    temporal_tps = list(range(len(bundle.matrices)))

    metrics = {
        "all": {
            "full": {"union": {}},
            "subnetwork": {early_label: {}, late_label: {}},
            "per_tf": {
                tf: {"union": {}, early_label: {}, late_label: {}}
                for tf in tf_names
            },
        },
        "signed": {"full": {"union": {}}},
        "pos": {"per_tf": {tf: {"union": {}} for tf in tf_names}},
        "neg": {"per_tf": {tf: {"union": {}} for tf in tf_names}},
    }

    for tp, prediction in predictions.items():
        row_names = bundle.row_names if tp == "total" else None
        metrics["all"]["full"]["union"][tp] = full_network_metrics(
            prediction,
            ground_truths["union"],
            signed=False,
            breakdown_row_names=row_names,
        )
        metrics["signed"]["full"]["union"][tp] = full_network_metrics(
            prediction,
            ground_truths["union"],
            signed=True,
            breakdown_row_names=row_names,
        )

    total = predictions["total"]
    for row, tf in zip(tf_indices, tf_names):
        pred_row = total[row : row + 1, :]
        gt_row = ground_truths["union"][row : row + 1, :]
        for sign, tag in ((None, "all"), (+1, "pos"), (-1, "neg")):
            metrics[tag]["per_tf"][tf]["union"]["total"] = _per_tf_metrics(pred_row, gt_row, sign=sign)

    for label in (early_label, late_label):
        ground_truth = ground_truths[label]
        for tp in temporal_tps:
            prediction = predictions[tp]
            metrics["all"]["subnetwork"][label][tp] = average_precision_metrics(prediction[tf_indices, :], ground_truth[tf_indices, :])
            for row, tf in zip(tf_indices, tf_names):
                metrics["all"]["per_tf"][tf][label][tp] = _per_tf_metrics(prediction[row : row + 1, :], ground_truth[row : row + 1, :])

    return {
        "hydra_index": run_index,
        "dataset": dataset_name,
        "run_dir": run_dir,
        "tp_indices": temporal_tps + ["total"],
        "tp_labels": tp_labels,
        "gt_labels": ["union", early_label, late_label],
        "tf_names_with_gt": tf_names,
        "metrics": metrics,
    }


def save_temporal_result(result: dict, run_dir: str) -> str:
    """Save and register the current run's pickle artifact."""
    path = Path(run_dir) / "temporal_eval" / "results.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
    if wandb.run is not None:
        wandb.save(str(path), base_path=run_dir)
    return str(path)
