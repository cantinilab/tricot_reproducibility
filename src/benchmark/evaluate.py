"""Direct benchmark evaluation and W&B saving."""

from __future__ import annotations

from pathlib import Path

import wandb

from src.benchmark.temporal_eval import GROUND_TRUTHS, evaluate_temporal, save_temporal_result
from src.utils.metrics import average_precision_metrics


def evaluate_boolode(dataset, bundle) -> None:
    """Log the BoolODE AP values read by the paper exporter in one W&B call."""
    ground_truth = dataset.get_interaction_matrix()
    ignore_diagonal = bool(getattr(dataset, "FLAG_IGNORE_DIAGONAL_FOR_EVAL", False))
    predictions = (
        {tp: matrix for tp, matrix in enumerate(bundle.matrices)}
        if bundle.is_temporal
        else {}
    )
    predictions["total"] = bundle.global_matrix

    values = {}
    for sign, subset in ((None, "all"), (+1, "pos"), (-1, "neg")):
        for tp, prediction in predictions.items():
            block = "total" if tp == "total" else f"tp{tp}"
            result = average_precision_metrics(
                prediction,
                ground_truth,
                sign=sign,
                ignore_diagonal=ignore_diagonal,
            )
            for metric, value in result.items():
                values[f"GeneGene|{subset}_{block}/{metric}"] = value
    wandb.log(values)


def evaluate_benchmark(
    dataset_name: str,
    dataset,
    bundle,
    run_dir: str,
) -> None:
    """Evaluate one inferred network and save only the selected paper results."""
    if dataset_name not in GROUND_TRUTHS:
        evaluate_boolode(dataset, bundle)
        return

    try:
        run_index = int(Path(run_dir).name)
    except ValueError:
        run_index = -1
    result = evaluate_temporal(
        dataset_name,
        dataset,
        bundle,
        run_dir=run_dir,
        run_index=run_index,
    )
    path = save_temporal_result(result, run_dir)
    print(f"Saved temporal evaluation: {path}")
