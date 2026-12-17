import numpy as np
import pandas as pd
from scipy.stats import rankdata  

from .AbstractModel import AbstractModel
from src.datasets.TemporalDataset import TemporalDataset

class CoExpressionModel(AbstractModel):
    """ A model that infers interaction matrices based on co-expression patterns. """

    def __init__(self, dataset: TemporalDataset, temporal_mode=False, method="spearman"):
        """
        Initialize a CoExpressionModel.
        
        :param dataset: An instance of TemporalDataset.
        """
        super().__init__(dataset, temporal_mode)
        self.method = method

    def train(self):
        """Since this is a co-expression model, no actual training occurs."""
        print("Training completed (Co-expression model does not actually train).")

    @staticmethod
    def _pearson_corr(df: pd.DataFrame) -> np.ndarray:
        """Fast Pearson using NumPy on the raw values."""
        c = np.corrcoef(df.to_numpy(float, copy=False), rowvar=False)
        # Replace NaNs caused by zero-variance columns (and any inf just in case)
        
        c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(c, 1.0)
        return c

    @staticmethod
    def _spearman_corr(df: pd.DataFrame) -> np.ndarray:
        """
        Spearman = Pearson on rank-transformed data.
        """
        arr   = df.to_numpy(float, copy=False)
        ranks = rankdata(arr, axis=0)                    # C/parallel
        c= np.corrcoef(ranks, rowvar=False)
        c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(c, 1.0)
        return c
    


    def infer_interaction_matrix(self):
        """
        Returns
        -------
        np.ndarray
            (n_cols x n_cols) correlation matrix if `temporal_mode == False`.
        list[np.ndarray]
            One matrix per pair of consecutive time points if `temporal_mode`.
        """
        adata = self.dataset.get_adata()

        if   self.method == "pearson":
            corr_fn = self._pearson_corr
        elif self.method == "spearman":
            corr_fn = self._spearman_corr
        else:
            raise ValueError(f"Unsupported correlation method: {self.method}")

        if not self.temporal_mode:
            corr = corr_fn(adata.to_df())
            self.inferred_interaction_matrices = corr
            return corr

        tpoints  = adata.obs["time"].unique() # all temporal model were broken for real data (bcell) because of time ordering
        type_tpoints = type(tpoints[0])
        labels_sorted = list(map(type_tpoints,sorted(list(map(float, tpoints)))))
        print("Sorted time points:", labels_sorted)
        matrices = []

        for t0, t1 in zip(labels_sorted[:-1], labels_sorted[1:]):
            block = adata[adata.obs["time"].isin([t0, t1])]
            matrices.append(corr_fn(block.to_df()))

        self.inferred_interaction_matrices = matrices
        return matrices


