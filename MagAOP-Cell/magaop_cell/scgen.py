"""Full-Covariance & Bimodal Single-Cell Distribution Generator (MagAOP-Cell SCGen).

Extends diagonal heteroscedastic dispersion (Theorem 4) to SPD multi-gene covariance recovery
and asymmetric bimodal subpopulation sampling, with Energy Distance and multi-scale RBF MMD^2.
"""
from __future__ import annotations

import numpy as np
import torch


def project_spd(C: np.ndarray, min_eig: float = 1e-4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project a symmetric matrix onto the SPD cone via eigendecomposition."""
    evals, evecs = np.linalg.eigh(0.5 * (C + C.T))
    evals_c = np.maximum(evals, min_eig)
    return evecs @ (evals_c[:, None] * evecs.T), evals_c, evecs


def sample_fullcov_bimodal_cells(
    mean: np.ndarray,
    ctrl_cov: np.ndarray,
    delta_cov: np.ndarray,
    bimodality_score: float = 0.0,
    skew_pc1: float = 0.0,
    n_cells: int = 96,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample virtual single cells directly in the SPD eigenbasis (exact, zero Cholesky)."""
    rng = np.random.default_rng(0) if rng is None else rng
    C_spd, evals, evecs = project_spd(ctrl_cov + delta_cov, min_eig=1e-4)
    Z = rng.normal(size=(n_cells, len(mean)))

    bc_excess = float(np.clip(bimodality_score - 0.35, 0.0, 0.30))
    if bc_excess > 0.02:
        pi = float(np.clip(0.5 - 0.15 * np.tanh(float(np.clip(skew_pc1, -1.5, 1.5))), 0.25, 0.75))
        sep = min(0.75 * np.sqrt(bc_excess / 0.25), 0.65)
        v1 = evecs[:, -1] * np.sqrt(float(evals[-1]))
        comp = rng.random(n_cells) < pi
        shifts = np.where(comp[:, None], np.sqrt((1.0 - pi) / pi), -np.sqrt(pi / (1.0 - pi))) * (sep * v1)
        Z[:, -1] *= np.sqrt(max(1.0 - sep ** 2, 0.35))
    else:
        shifts = 0.0

    cells = mean[None, :] + shifts + (Z * np.sqrt(evals)) @ evecs.T
    return cells.astype(np.float32), C_spd.astype(np.float32)


def energy_distance_and_mmd(
    X_real: np.ndarray,
    X_gen: np.ndarray,
    device: torch.device | str = "cpu",
) -> tuple[float, float]:
    """Compute exact single-cell Energy Distance and 3-scale RBF MMD^2."""
    dev = torch.device(device)
    Xr = torch.tensor(X_real, dtype=torch.float32, device=dev)
    Xg = torch.tensor(X_gen, dtype=torch.float32, device=dev)
    d_rg, d_rr, d_gg = torch.cdist(Xr, Xg), torch.cdist(Xr, Xr), torch.cdist(Xg, Xg)
    nr, ng = len(Xr), len(Xg)
    edist = 2.0 * d_rg.mean() - d_rr.sum() / max(nr * (nr - 1), 1) - d_gg.sum() / max(ng * (ng - 1), 1)

    sq_rg, sq_rr, sq_gg = d_rg ** 2, d_rr ** 2, d_gg ** 2
    med_sq = float(sq_rr.median().item()) + 1e-4
    mmd2 = sum(
        float(
            (
                (torch.exp(-g * sq_rr).sum() - nr) / max(nr * (nr - 1), 1)
                + (torch.exp(-g * sq_gg).sum() - ng) / max(ng * (ng - 1), 1)
                - 2.0 * torch.exp(-g * sq_rg).mean()
            ).clamp(min=0.0).item()
        )
        for g in (1.0 / (2.0 * med_sq * mult) for mult in (0.5, 1.0, 2.0))
    ) / 3.0
    return float(max(edist.item(), 0.0)), float(mmd2)
