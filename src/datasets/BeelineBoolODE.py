import pandas as pd
import numpy as np
from anndata import AnnData
import os

from .TemporalDataset import TemporalDataset

class BeelineBoolODE(TemporalDataset):
    def __init__(self, base_dir, model, seed, dropout=0, Nt=None,Nc=None):
        """
        Initialize the BeelineBoolODE class with the given model, seed, and dropout level.
        The ground truth network is composed of signed interactions (+1 for activation, -1 for inhibition).
        
        :param base_dir: Base directory where the data is stored.
        :param example: Model name (e.g., 'GSD', 'HSC', 'mCAD', 'VSC').
        :param seed: The simulation seed (e.g., 1-10).
        :param dropout: BoolODE dropout setting (0, 50, 70, 90).
        :param Nt: Number of time points; defaults to 10 and can be overridden by a sweep.
        :param Nc: Number of cells
        """
        super().__init__(base_dir)
        assert model in ["GSD", "HSC", "mCAD", "VSC", "GSD50K", "HSC50K", "mCAD50K", "VSC50K"], "Invalid model name."
        self.model = model
        assert 1 <= seed <= 10, "Seed must be between 1 and 10."
        self.seed = seed
        assert dropout in [0, 50, 70, 90], "Invalid dropout level."
        self.dropout = dropout
        self.Nt = 10 if Nt is None else Nt
        self.Nc = Nc  
        
        self.adata = self._load_data()
        self.ref_network = self._load_ref_network()

        self.FLAG_IGNORE_DIAGONAL_FOR_EVAL = True  # Ignore self-loops in evaluation
    
    def _get_file_paths(self):
        """Construct file paths based on the model, seed, and dropout."""
        if self.model in ["GSD50K", "HSC50K", "mCAD50K", "VSC50K"]:
            subdir = f"{self.model}-50000-{self.seed}"
        else:
            subdir = f"{self.model}-2000-{self.seed}"
            
        if self.dropout:
            subdir += f"-{self.dropout}"
        
        expression_file = os.path.join(self.base_dir, "Curated",self.model, subdir, "ExpressionData.csv")
        time_file = os.path.join(self.base_dir,"Curated", self.model, subdir, "PseudoTime.csv")
        ref_network_file = os.path.join(self.base_dir,"Curated", self.model, subdir, "refNetwork.csv")
        
        return expression_file, time_file, ref_network_file
    

    # IMPORTANT INFO ABOUT THE BEELINE FORMAT
    # the cells are named as E832_27, E635_195, etc. and the pseudotime file has a structure like this
    #   Unnamed: 0  PseudoTime1  PseudoTime2
    # 0   E801_438          NaN      0.54762
    # 1     E1_769          NaN      0.96241
    # 2  E1795_733      0.91729          NaN
    # Each cell has one non-missing value across the PseudoTime columns. We use
    # that value to order cells and assign equal-frequency time bins.
    def _load_data(self):
        """Load expression data and pseudo-time, construct AnnData."""
        expression_file, time_file, _ = self._get_file_paths()
        
        # Load expression data
        data = pd.read_csv(expression_file)
        gene_names = list(data.iloc[:, 0])
        counts_full = np.array(data.iloc[:, 1:], dtype=float)
        
        # Load pseudo-time data
        t_full = pd.read_csv(time_file)
        n_cells = counts_full.shape[1]
        # uniformly sample Nc cells BEFORE time binning / assignation
        Nc = self.Nc
        if Nc is not None:
            if not 0 < Nc <= n_cells:
                raise ValueError(f"Nc={Nc} is larger than the total number of cells {n_cells} or non-positive.")
            sampled_idx = np.random.choice(n_cells, size=Nc, replace=False)
            sampled_idx = np.sort(sampled_idx)  # keep them ordered

            counts = counts_full[:, sampled_idx]
            t = t_full.iloc[sampled_idx].reset_index(drop=True)
        else:
            # use all cells
            counts = counts_full
            t = t_full.copy()

        pseudotime = t.iloc[:, 1:].min(axis=1, skipna=True).to_numpy(float)
        
        # Quantize pseudo-time into Nt bins
        bin_labels, bin_edges = pd.qcut(pseudotime, q=self.Nt, labels=False, retbins=True, duplicates='drop')

        # Store quantized time bins correctly
        time_bins = bin_edges[:-1]  # Left edges of bins
        assigned_times = time_bins[bin_labels]  # Assign each cell to the left edge of its bin
        
        # Ensure correct ordering of data
        sorted_indices = np.argsort(pseudotime)  # Sort by pseudo-time
        counts_sorted = counts[:, sorted_indices]
        assigned_times_sorted = assigned_times[sorted_indices]
        n_final_cells = counts_sorted.shape[1]

        #check  number of cells is greater than number of timepoints
        if n_final_cells < self.Nt:
            raise ValueError(f"Number of cells after sampling ({n_final_cells}) is less than the number of time points ({self.Nt}). Please increase Nc or decrease Nt.")
        
        # Create AnnData object
        obs = pd.DataFrame(
            {'time': assigned_times_sorted},
            index=[f'cell_{i}' for i in range(n_final_cells)],
        )
            
        adata = AnnData(X=counts_sorted.T, obs=obs, var=pd.DataFrame(index=gene_names))
        return adata
    
    def _load_ref_network(self):
        """Load reference network from the corresponding file and construct truth matrix."""
        _, _, ref_network_file = self._get_file_paths()
        
        return self._construct_truth_matrix(pd.read_csv(ref_network_file))
        
    def _construct_truth_matrix(self, truth_tab):
        """Construct ground truth adjacency matrix from reference network."""
        genes = list(self.adata.var.index)
        gene_index = {gene: index for index, gene in enumerate(genes)}
        truth = np.zeros((len(genes), len(genes)))

        edges = truth_tab.drop_duplicates(["Gene1", "Gene2"], keep="first")
        # The 50K files list Gene2 first. Gene1 is always the regulator.
        for regulator, target, sign in edges[["Gene1", "Gene2", "Type"]].itertuples(
            index=False, name=None
        ):
            if regulator not in gene_index or target not in gene_index:
                continue
            source = gene_index[regulator]
            destination = gene_index[target]
            if source != destination:
                truth[source, destination] = 1 if sign == "+" else -1
        return truth
    
    def get_adata(self):
        """Return the AnnData object."""
        return self.adata
    
    def get_interaction_matrix(self):
        """Return the ground truth interaction matrix."""
        return self.ref_network
