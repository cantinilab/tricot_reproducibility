import numpy as np

from .AbstractModel import AbstractModel
from src.datasets.TemporalDataset import TemporalDataset

from .OTVelo.utils_Velo import solve_prior, solve_velocities, OT_lagged_correlation


class OTVeloModel(AbstractModel):
    """
    OTVelo method from
    Optimal transport reveals dynamic gene regulatory networks via gene velocity estimation
    Wenjun Zhao, Erica Larschan, Björn Sandstede, Ritambhara Singh
    bioRxiv 2024.09.12.612590; doi: https://doi.org/10.1101/2024.09.12.612590 
    """
    def __init__(
        self,
        dataset: TemporalDataset,
        method_type="Granger",
        eps_sample=1e-2,
        alpha=0.5,
        temporal_mode=False,
    ):
        """
        Initialize an OTVeloModel.
        
        :param dataset: An instance of TemporalDataset.
        :param method_type: Method to use for the OTVelo model. Takes values ["Corr","Granger"]
        :param eps_sample: Epsilon for regularization in entropic fused gromov wasserstein
        :param alpha: Alpha is tradeoff for entropic fused gromov wasserstein
        """
        super().__init__(dataset, temporal_mode=temporal_mode)

        self.method_type = method_type
        self.eps_sample = eps_sample
        self.alpha = alpha

    def train(self):
        """
        Train the model on the dataset.
        """

        adata = self.dataset.get_adata()

        counts = adata.X.T
        labels = adata.obs["time"].to_numpy().reshape(1,-1)
        Nt = len(np.unique(labels))

        time_pts = np.unique(adata.obs['time'].unique()) # already sorting well 
        print("Time points:", time_pts)
        dt = time_pts[1:] - time_pts[0:-1]

        counts_all = [counts[:, np.where(adata.obs['time'] == tp)[0]] for tp in time_pts]

        nb_cells_cumulative = np.cumsum([counts.shape[1] for counts in counts_all])
        nb_cells_cumulative = np.insert(nb_cells_cumulative, 0, 0)

        Ts_prior,_ = solve_prior(counts,counts, Nt, labels, eps_samp=self.eps_sample, alpha=self.alpha)

        # normalize (not needed a priori but keep same code as OTVelo)
        Ts_prior = [ts / ts.sum() for ts in Ts_prior]
        
        _, velocities_all_signed = solve_velocities(
            counts_all, Ts_prior, dt=dt, order=1
        )

        velocities_signed = np.zeros(counts.shape)
        
        for i in range(Nt):
            start_idx = nb_cells_cumulative[i]
            end_idx = nb_cells_cumulative[i+1]
            velocities_signed[:,start_idx:end_idx] = velocities_all_signed[i]
                    
        if self.method_type == "Granger":
            _, Tv_slices = OT_lagged_correlation(
                velocities_all_signed,
                velocities_signed,
                Ts_prior,
                stimulation=False,
                elastic_Net=True,
                tune=False,
                l1_opt=0.5,
                signed=True,
                return_slice=True,
            )
        elif self.method_type == "Corr":
            _, Tv_slices = OT_lagged_correlation(
                velocities_all_signed,
                velocities_signed,
                Ts_prior,
                return_slice=True,
            )
        else:
            raise ValueError("Invalid method for OTVelo model")
       
        self.inferred_interaction_matrices = Tv_slices
        return Tv_slices

    
    def infer_interaction_matrix(self):
        """
        Infer the interaction matrix/matrices from the dataset.
        """
        if self.inferred_interaction_matrices is None:
            raise ValueError("Model not trained yet.")
        return self.inferred_interaction_matrices
