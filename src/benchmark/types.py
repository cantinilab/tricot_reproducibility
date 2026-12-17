from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PredictionBundle:
    dataset_name: str
    model_name: str
    matrices: list[np.ndarray]
    row_names: list[str]
    col_names: list[str]
    transition_labels: list[str] | None = None

    def __post_init__(self):
        if self.transition_labels is None:
            self.transition_labels = [f"tp{i}" for i in range(len(self.matrices))]

    @property
    def is_temporal(self) -> bool:
        return len(self.matrices) > 1

    @property
    def global_matrix(self) -> np.ndarray:
        if self.is_temporal:
            return np.sum(self.matrices, axis=0)
        return self.matrices[0]
