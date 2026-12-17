"""Benchmark wrapper for the paper's TRICOT configuration."""

from __future__ import annotations

import numpy as np

from src.datasets.TemporalDataset import TemporalDataset
from src.models.AbstractModel import AbstractModel
from src.models.iot.training import TRICOTTrainer


class iOTModel(AbstractModel):
    def __init__(
        self,
        dataset: TemporalDataset,
        temporal_mode: bool = True,
        obs_key: str = "time",
        epsilon0: float = 12,
        epsilon1: float = 12,
        epsilon1_auto: bool = True,
        sinkhorn_iters: int = 1,
        train_iters: int = 10_000,
        lr: float = 1e-4,
        gamma: float = 0.5,
        alpha: float = 0.0,
        zero_init: bool = False,
        reference_plan_type: str = "geodesic",
        log_every: int = 100,
        wandb_log: bool = True,
        device: str = "cpu",
    ) -> None:
        super().__init__(dataset, temporal_mode)

        if obs_key not in dataset.adata.obs:
            raise KeyError(f"{obs_key!r} is missing from dataset.adata.obs")
        labels = sorted(np.unique(dataset.adata.obs[obs_key]))
        if len(labels) < 2:
            raise ValueError("At least two time points are required.")
        self.transition_groups = list(zip(labels[:-1], labels[1:]))
        self.transition_groups_labels = [f"{source}_to_{target}" for source, target in self.transition_groups]
        self.ignore_diagonal = bool(getattr(dataset, "FLAG_IGNORE_DIAGONAL_FOR_EVAL", False))

        self.method = TRICOTTrainer(
            ad=dataset.adata,
            obs_key=obs_key,
            transition_groups=self.transition_groups,
            wandb_log=wandb_log,
            epsilon0=epsilon0,
            epsilon1=epsilon1,
            epsilon1_auto=epsilon1_auto,
            sinkhorn_iters=sinkhorn_iters,
            train_iters=train_iters,
            lr=lr,
            gamma=gamma,
            alpha=alpha,
            zero_init=zero_init,
            reference_plan_type=reference_plan_type,
            log_every=log_every,
            device=device,
            ignore_diagonal=self.ignore_diagonal,
        )

    def train(self) -> None:
        self.method.fit()
        self.inferred_interaction_matrices = self.method.inferred_interaction_matrices

    def infer_interaction_matrix(self):
        return self.method.get_interaction_matrices()
