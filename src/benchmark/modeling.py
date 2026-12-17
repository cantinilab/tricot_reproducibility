from __future__ import annotations

import numpy as np

from src.benchmark.naming import infer_consecutive_transition_labels
from src.benchmark.types import PredictionBundle
from src.models.CoExpressionModel import CoExpressionModel
from src.models.GRNBoost2 import GRNBoost2
from src.models.Genie3 import Genie3
from src.models.HarissaModel import HarissaModel
from src.models.HarissaRawModel import HarissaRawModel
from src.models.OTVeloMethod import OTVeloModel
from src.models.OTgrn import OTgrn
from src.models.iotModel import iOTModel


MODEL_CLASSES = {
    "CoExpressionModel": CoExpressionModel,
    "CoExpressionModelTemporal": CoExpressionModel,
    "OTVeloModel": OTVeloModel,
    "GRNBoost2": GRNBoost2,
    "GRNBoost2Temporal": GRNBoost2,
    "HarissaModel": HarissaModel,
    "HarissaRawModel": HarissaRawModel,
    "iOTModel": iOTModel,
    "OTgrn": OTgrn,
    "Genie3": Genie3,
    "Genie3Temporal": Genie3,
}


def instantiate_model(model_name: str, dataset, model_params: dict, experiment_seed: int | None = None):
    """Instantiate one benchmark model.

    This is the single factory used by the runner before training/inference starts.
    """
    if model_name not in MODEL_CLASSES:
        raise ValueError(f"Unsupported model: {model_name}")

    model_params = dict(model_params)
    temporal_mode = model_name in {"Genie3Temporal", "GRNBoost2Temporal", "CoExpressionModelTemporal"}

    if model_name in {"Genie3", "Genie3Temporal", "GRNBoost2", "GRNBoost2Temporal"}:
        model_params.setdefault("seed", experiment_seed)

    model_class = MODEL_CLASSES[model_name]
    return model_class(dataset, temporal_mode=temporal_mode, **model_params)


def build_prediction_bundle(model, dataset_name: str, model_name: str) -> PredictionBundle:
    """Normalize a trained model output into the shared PredictionBundle format.

    The bundle is what downstream artifact saving and evaluation code consume uniformly.
    """
    matrices = model.inferred_interaction_matrices if isinstance(model.inferred_interaction_matrices, list) else [model.inferred_interaction_matrices]
    matrices = [np.asarray(m) for m in matrices]
    genes = model.dataset.get_adata().var.index.astype(str).tolist()
    labels = getattr(model, "transition_groups_labels", None)
    if labels is None:
        labels = infer_consecutive_transition_labels(model.dataset, len(matrices))
    return PredictionBundle(
        dataset_name=dataset_name,
        model_name=model_name,
        matrices=matrices,
        row_names=genes,
        col_names=genes,
        transition_labels=labels,
    )
