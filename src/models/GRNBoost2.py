from arboreto.algo import grnboost2

from src.datasets.TemporalDataset import TemporalDataset
from src.models.AbstractModel import AbstractModel
from src.models.arboreto_utils import run_arboreto


class GRNBoost2(AbstractModel):
    """GRNBoost2 run globally or independently on consecutive time windows."""

    def __init__(self, dataset: TemporalDataset, temporal_mode=False, seed=None):
        super().__init__(dataset, temporal_mode=temporal_mode)
        self.seed = seed

    def train(self):
        self.inferred_interaction_matrices = run_arboreto(
            self.dataset,
            grnboost2,
            temporal=self.temporal_mode,
            seed=self.seed,
        )

    def infer_interaction_matrix(self):
        return self.inferred_interaction_matrices
