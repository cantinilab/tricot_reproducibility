from abc import ABC, abstractmethod

import numpy as np

from src.datasets.TemporalDataset import TemporalDataset


class AbstractModel(ABC):
    """Base interface shared by all benchmark methods."""

    def __init__(self, dataset: TemporalDataset, temporal_mode=False):
        self.dataset = dataset
        self.inferred_interaction_matrices = None
        self.temporal_mode = temporal_mode

    @abstractmethod
    def train(self):
        pass

    @abstractmethod
    def infer_interaction_matrix(self) -> np.ndarray:
        pass
