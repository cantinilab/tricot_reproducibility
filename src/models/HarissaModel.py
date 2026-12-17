import numpy as np

from .AbstractModel import AbstractModel
from src.datasets.TemporalDataset import TemporalDataset

from harissa import NetworkModel


class HarissaModel(AbstractModel):
    """A model that infers gene regulatory networks using the Harissa algorithm."""
    
    def __init__(self, dataset: TemporalDataset, temporal_mode=False):
        """
        Initialize a Harissa model.
        
        :param dataset: An instance of TemporalDataset.
        """
        super().__init__(dataset, temporal_mode=temporal_mode)
        self.model = NetworkModel()

    def _get_expression_data(self):
        return self.dataset.get_adata().X

    def train(self):
        # format data to be a np two dimensional array of counts where each row represents a cell and each column a gene, except for
        # the first column which contains experimental time opints
        data = self._get_expression_data()
        data = np.concatenate((self.dataset.get_adata().obs["time"].to_numpy().reshape(-1,1),data),axis=1)
        self.model.fit(data)
        # remove first row and column that corresponds to a stimulus
        self.inferred_interaction_matrices = self.model.inter[1:,1:]
    
    def infer_interaction_matrix(self):
        return self.inferred_interaction_matrices
