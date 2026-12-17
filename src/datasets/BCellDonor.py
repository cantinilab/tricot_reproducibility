from pathlib import Path

import scanpy as sc

from .TemporalDataset import TemporalDataset


class BCellDonor(TemporalDataset):
    """B-cell donor 1 benchmark or testcase dataset."""

    DATA_FILENAME = None
    IS_TESTCASE = None

    def __init__(self, base_dir="data"):
        super().__init__(base_dir)
        root = Path(base_dir)
        self.is_testcase = self.IS_TESTCASE
        self.data_path = root / "bcell" / "ready" / self.DATA_FILENAME
        tf_path = root / "tf_references" / "human_TF_names_v_1.01.txt"
        self.TF_set = {
            line.strip().upper()
            for line in tf_path.read_text().splitlines()
            if line.strip()
        }

        print(f"Loading B-cell dataset from {self.data_path}")
        self.adata = sc.read_h5ad(self.data_path)
        if hasattr(self.adata.X, "toarray"):
            self.adata.X = self.adata.X.toarray()

    def get_adata(self):
        return self.adata


class BCellDonor1(BCellDonor):
    DATA_FILENAME = "bcell_benchmark.h5ad"
    IS_TESTCASE = False


class BCellDonor1Testcase(BCellDonor):
    DATA_FILENAME = "bcell_testcase.h5ad"
    IS_TESTCASE = True
