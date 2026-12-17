from pathlib import Path

import pandas as pd
import scanpy as sc

from .TemporalDataset import TemporalDataset


class CADstanford(TemporalDataset):
    """Atherosclerosis benchmark or testcase dataset."""

    DATA_FILENAME = "cad_benchmark.h5ad"
    IS_TESTCASE = False

    def __init__(self, base_dir="data"):
        super().__init__(base_dir)
        root = Path(base_dir)
        self.is_testcase = self.IS_TESTCASE
        self.data_path = root / "cad" / "ready" / self.DATA_FILENAME
        tf_path = root / "tf_references" / "Mus_musculus_TF"
        self.TF_set = set(pd.read_csv(tf_path, sep="\t")["Symbol"].str.upper())

        print(f"Loading atherosclerosis dataset from {self.data_path}")
        self.adata = sc.read_h5ad(self.data_path)
        if hasattr(self.adata.X, "toarray"):
            self.adata.X = self.adata.X.toarray()

    def get_adata(self):
        return self.adata


class CADstanfordTestcase(CADstanford):
    DATA_FILENAME = "cad_testcase.h5ad"
    IS_TESTCASE = True
