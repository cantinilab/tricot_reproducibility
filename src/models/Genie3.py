from arboreto.algo import genie3

from src.datasets.TemporalDataset import TemporalDataset
from src.models.AbstractModel import AbstractModel
from src.models.arboreto_utils import run_arboreto


class Genie3(AbstractModel):
    """GENIE3 run globally or independently on consecutive time windows."""

    def __init__(self, dataset: TemporalDataset, temporal_mode=False, seed=None):
        super().__init__(dataset, temporal_mode=temporal_mode)
        self.seed = seed

    def train(self):
        self.inferred_interaction_matrices = run_arboreto(
            self.dataset,
            genie3,
            temporal=self.temporal_mode,
            seed=self.seed,
        )

    def infer_interaction_matrix(self):
        return self.inferred_interaction_matrices
