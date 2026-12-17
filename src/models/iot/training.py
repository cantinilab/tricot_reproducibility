"""TRICOT training loop."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import wandb
from anndata import AnnData
from scipy.sparse import issparse

from src.models.iot.reference_transport import (
    euclidean_cost,
    geodesic_cost,
    get_sinkhorn_plan,
)
from src.utils.metrics import weighted_density


@dataclass
class TransitionBatch:
    X0: torch.Tensor
    X1: torch.Tensor
    P_ref: torch.Tensor
    eps1: float
    log_u: torch.Tensor
    log_v: torch.Tensor


class TRICOTTrainer:
    """Learn one independent interaction matrix per consecutive transition."""

    REFERENCE_COSTS = {"euclidean", "geodesic", "geodesic_full", "diffuse"}

    def __init__(
        self,
        ad: AnnData,
        obs_key: str,
        transition_groups: list[tuple],
        wandb_log: bool = True,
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
        device: str = "cpu",
        ignore_diagonal: bool = False,
    ) -> None:
        self.ad = ad
        self.obs_key = obs_key
        self.transition_groups = transition_groups
        self.device = torch.device(device)
        self.epsilon0 = float(epsilon0)
        self.epsilon1 = float(epsilon1)
        self.epsilon1_auto = bool(epsilon1_auto)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.train_iters = int(train_iters)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.reference_plan_type = reference_plan_type.lower()
        self.log_every = int(log_every)
        self.ignore_diagonal = bool(ignore_diagonal)

        if self.reference_plan_type not in self.REFERENCE_COSTS:
            raise ValueError(
                f"Unknown reference cost {reference_plan_type!r}; "
                f"choose from {sorted(self.REFERENCE_COSTS)}"
            )

        self.interaction_matrices = torch.nn.ParameterList(
            [
                torch.nn.Parameter(
                    torch.zeros(ad.shape[1], ad.shape[1], device=self.device)
                    if zero_init
                    else 0.1 * torch.randn(
                        ad.shape[1], ad.shape[1], device=self.device
                    )
                )
                for _ in self.transition_groups
            ]
        )
        self.batches = self._build_batches()
        self.optimizer = torch.optim.Adam(self.interaction_matrices.parameters(), lr=lr)
        self.inferred_interaction_matrices: list[np.ndarray] = []
        self.wandb = wandb if wandb_log else None

    def _expression_matrix(self) -> np.ndarray:
        X = self.ad.X
        if issparse(X):
            X = X.toarray()
        return np.asarray(X, dtype=np.float32)

    def _build_batches(self) -> list[TransitionBatch]:
        X = self._expression_matrix()
        batches = []
        for source_label, target_label in self.transition_groups:
            source_mask = self.ad.obs[self.obs_key].eq(source_label).to_numpy()
            target_mask = self.ad.obs[self.obs_key].eq(target_label).to_numpy()
            X0 = torch.tensor(X[source_mask], dtype=torch.float32, device="cpu")
            X1 = torch.tensor(X[target_mask], dtype=torch.float32, device="cpu")
            if len(X0) == 0 or len(X1) == 0:
                raise ValueError(
                    f"No cells found for transition {source_label} -> {target_label}"
                )

            reference_plan = self._compute_reference_plan(X0, X1)
            # automatic epsilon1 uses the configured epsilon0, not its median-scaled reference-plan value.
            eps1 = self.epsilon0 if self.epsilon1_auto else self.epsilon1
            batches.append(
                TransitionBatch(
                    X0=X0.to(self.device),
                    X1=X1.to(self.device),
                    P_ref=reference_plan.to(self.device),
                    eps1=eps1,
                    log_u=torch.ones(len(X0), device=self.device),
                    log_v=torch.ones(len(X1), device=self.device),
                )
            )
        return batches

    def _compute_reference_plan(
        self, X0: torch.Tensor, X1: torch.Tensor
    ) -> torch.Tensor:
        if self.reference_plan_type == "diffuse":
            return torch.full((len(X0), len(X1)),1.0 / (len(X0) * len(X1)),dtype=torch.float32,
            )
        if self.reference_plan_type == "euclidean":
            cost = euclidean_cost(X0, X1)
        else:
            cost = geodesic_cost(X0,X1,remove_stationary_mode=self.reference_plan_type == "geodesic")

        # Median scaling
        epsilon = self.epsilon0 * float(cost.median())
        plan = get_sinkhorn_plan(cost, epsilon)
        return torch.tensor(plan, dtype=torch.float32)

    def fit(self) -> "TRICOTTrainer":
        for epoch in range(1, self.train_iters + 1):
            stats = self._train_epoch()
            if epoch % self.log_every == 0 or epoch in (1, self.train_iters):
                for pair_idx, pair_stats in enumerate(stats):
                    diagnostics = (
                        self._training_diagnostics(
                            self.interaction_matrices[pair_idx], self.batches[pair_idx]
                        )
                        if self.wandb is not None else {}
                    )
                    self._log_scalars(pair_stats, pair_idx, epoch, diagnostics)

        self.inferred_interaction_matrices = [
            matrix.detach().cpu().numpy() for matrix in self.interaction_matrices
        ]
        return self

    def _train_epoch(self) -> list[dict[str, float]]:
        self.optimizer.zero_grad()
        total_loss = torch.tensor(0.0, device=self.device)
        stats = []
        for batch, matrix in zip(self.batches, self.interaction_matrices):
            loss, pair_stats = self._step_pair(batch, matrix)
            total_loss = total_loss + loss
            stats.append(pair_stats)
        total_loss.backward()
        self.optimizer.step()
        return stats

    @staticmethod
    def _cost(matrix, x0, x1):
        return -(x0 @ matrix @ x1.T)

    def _regularization(self, matrix):
        l1 = torch.norm(matrix, p=1)
        l2 = matrix.norm() ** 2
        return self.gamma * (self.alpha * l1 + (1.0 - self.alpha) * l2)

    def _step_pair(self, batch: TransitionBatch, matrix):
        cost = self._cost(matrix, batch.X0, batch.X1)
        with torch.no_grad():
            f, g, batch.log_u, batch.log_v = self._sinkhorn_update(cost, batch.log_u, batch.log_v, batch.eps1)
        return self._loss(cost, batch.P_ref, f, g, batch.eps1, matrix)

    def _sinkhorn_update(
        self,
        cost: torch.Tensor,
        log_u: torch.Tensor,
        log_v: torch.Tensor,
        epsilon: float,
    ):
        log_n = math.log(cost.shape[0])
        log_m = math.log(cost.shape[1])
        for _ in range(self.sinkhorn_iters):
            log_u = -torch.logsumexp(-cost / epsilon + log_v[None, :], dim=1) - log_n
            log_v = -torch.logsumexp(-cost / epsilon + log_u[:, None], dim=0) - log_m
        return epsilon * log_u, epsilon * log_v, log_u, log_v

    def _loss(
        self,
        cost: torch.Tensor,
        reference_plan: torch.Tensor,
        f: torch.Tensor,
        g: torch.Tensor,
        epsilon: float,
        matrix,
    ):
        guessed_plan = torch.exp((f[:, None] + g[None, :] - cost) / epsilon)
        data_loss = (reference_plan * cost).sum() + epsilon * guessed_plan.sum()
        regularization_loss = self._regularization(matrix)
        total = data_loss + regularization_loss
        return total, {
            "loss": total.item(),
            "loss_data": data_loss.item(),
            "loss_reg": regularization_loss.item(),
        }

    def _training_diagnostics(self, matrix, batch: TransitionBatch):
        cost = self._cost(matrix, batch.X0, batch.X1)
        with torch.no_grad():
            guessed_plan = torch.exp(-cost / batch.eps1 + batch.log_u[:, None] + batch.log_v[None, :])

        source = torch.full((len(batch.X0),), 1.0 / len(batch.X0), device=batch.X0.device)
        target = torch.full((len(batch.X1),), 1.0 / len(batch.X1), device=batch.X1.device)

        x0_centered = batch.X0 - batch.X0.mean(0, keepdims=True)
        x1_centered = batch.X1 - batch.X1.mean(0, keepdims=True)
        covariance_reference = x0_centered.T @ batch.P_ref @ x1_centered
        covariance_guess = x0_centered.T @ guessed_plan @ x1_centered
        reference_flat = covariance_reference.flatten()
        guess_flat = covariance_guess.flatten()
        covariance_cosine = (
            reference_flat / (torch.linalg.norm(reference_flat) + 1e-10)
        ) @ (guess_flat / (torch.linalg.norm(guess_flat) + 1e-10))

        return {
            # Adam leaves the pre-update gradient from backward() in .grad.
            "grad_norm_A": matrix.grad.norm().item(),
            "l1_plan": float(torch.norm(batch.P_ref - guessed_plan, p=1).item()),
            "dist_marginal_a": float(
                torch.norm(guessed_plan.sum(dim=1) - source, p=1).item()
            ),
            "dist_marginal_b": float(
                torch.norm(guessed_plan.sum(dim=0) - target, p=1).item()
            ),
            "cossim_cov": float(covariance_cosine),
            "weighted_density": weighted_density(
                matrix.detach().cpu().numpy(),
                ignore_diagonal=self.ignore_diagonal,
            ),
        }

    def _log_scalars(
        self,
        stats: dict[str, float],
        pair_idx: int,
        epoch: int,
        diagnostics: dict[str, float],
    ) -> None:
        print(
            f"[pair {pair_idx} | epoch {epoch:5d}/{self.train_iters}] "
            f"total={stats['loss']:.4f} iot={stats['loss_data']:.4f} "
            f"reg={stats['loss_reg']:.4f}"
        )
        if self.wandb is None:
            return
        names = {
            "loss": "totalLoss",
            "loss_data": "iOTLoss",
            "loss_reg": "regLoss",
        }
        payload = {f"t{pair_idx}/{name}": stats[key] for key, name in names.items()}
        payload.update({f"t{pair_idx}/{key}": value for key, value in diagnostics.items()})
        self.wandb.log(payload, step=epoch)

    def get_interaction_matrices(self) -> list[np.ndarray]:
        if not self.inferred_interaction_matrices:
            raise RuntimeError("Call fit() before requesting interaction matrices.")
        return self.inferred_interaction_matrices
