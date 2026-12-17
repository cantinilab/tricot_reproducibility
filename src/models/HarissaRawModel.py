from scipy.sparse import issparse

from .HarissaModel import HarissaModel


class HarissaRawModel(HarissaModel):
    """Harissa fitted to the raw counts stored in the counts layer."""

    def _get_expression_data(self):
        adata = self.dataset.get_adata()
        if "counts" not in adata.layers:
            raise ValueError("HarissaRawModel requires adata.layers['counts'].")
        counts = adata.layers["counts"]
        return counts.toarray() if issparse(counts) else counts
