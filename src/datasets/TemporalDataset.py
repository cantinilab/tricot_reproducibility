from abc import ABC, abstractmethod

from anndata import AnnData
import numpy as np


class TemporalDataset(ABC):
    """Expression snapshots and, when available, a reference network."""

    def __init__(self, base_dir: str | None = None):
        self.base_dir = base_dir
        self.adata = None
        self.TF_set = None
        self.is_testcase = False

    @abstractmethod
    def get_adata(self) -> AnnData:
        pass

    def get_interaction_matrix(self) -> np.ndarray:
        if self.is_testcase:
            raise ValueError("This testcase dataset has no benchmark interaction matrix.")
        return self.adata.varp["interactions"].toarray()
