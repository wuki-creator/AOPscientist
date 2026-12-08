"""Full-Covariance & Bimodal Subpopulation Single-Cell Distribution Generator (MagAOP-Cell v2.5-SCGen).

Extends diagonal heteroscedastic dispersion (Theorem 4) to full symmetric positive-definite (SPD)
multi-gene covariance recovery and 2-component asymmetric bimodal subpopulation generation, with
exact Energy Distance (Peidli et al. Nature Methods 2024) and multi-scale RBF MMD^2 evaluation.
"""
from __future__ import annotations

import numpy as np
import torch


def project_spd(C: np.ndarray, min_eig: float = 1e-4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project a symmetric matrix onto the SPD cone via eigendecomposition."""
    C_sym = 0.5 * (C + C.T)
    evals, evecs = np.linalg.eigh(C_sym)
    evals_c = np.maximum(evals, min_eig)
    C_spd = evecs @ (evals_c[:, None] * evecs.T)
    return C_spd, evals_c, evecs


def sample_fullcov_bimodal_cells(
    mean: np.ndarray,
    ctrl_cov: np.ndarray,
    delta_cov: np.ndarray,
    bimodality_score: float = 0.0,
    skew_pc1: float = 0.0,
    n_cells: int = 96,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate virtual single cells matching predicted mean, full SPD covariance, and bimodal split.

    Parameters
    ----------
    mean : (D,) predicted perturbation mean shift in single-cell state space.
    ctrl_cov : (D, D) unperturbed control baseline covariance.
    delta_cov : (D, D) predicted symmetric covariance shift.
    bimodality_score : scalar excess Sarle bimodality coefficient (>0 triggers 2-mode split).
    skew_pc1 : predicted skewness along leading covariance eigenvector.
    n_cells : number of virtual single cells to sample.

    Returns
    -------
    cells : (n_cells, D) generated virtual single cells.
    C_spd : (D, D) SPD-projected predicted covariance matrix.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    D = len(mean)
    C_spd, evals, evecs = project_spd(ctrl_cov + delta_cov, min_eig=1e-4)
    L_full = np.linalg.cholesky(C_spd + 1e-5 * np.eye(D))
    Z_std = rng.normal(size=(n_cells, D))

    bc_excess = float(np.clip(bimodality_score - 0.35, 0.0, 0.30))
    if bc_excess > 0.02:
        pi = float(np.clip(0.5 - 0.15 * np.tanh(float(np.clip(skew_pc1, -1.5, 1.5))), 0.25, 0.75))
        v1 = evecs[:, -1] * np.sqrt(max(float(evals[-1]), 1e-4))
        sep = min(0.75 * np.sqrt(bc_excess / 0.25), 0.65)
        shift_a = np.sqrt((1.0 - pi) / pi) * sep * v1
        shift_b = -np.sqrt(pi / (1.0 - pi)) * sep * v1
        comp = rng.random(n_cells) < pi
        shrink = np.sqrt(max(1.0 - sep ** 2, 0.35))
        noise = Z_std @ L_full.T
        proj = (noise @ evecs[:, -1:]) * evecs[:, -1:].T
        noise_adj = (noise - proj) + shrink * proj
        shifts = np.where(comp[:, None], shift_a[None, :], shift_b[None, :])
        cells = mean[None, :] + shifts + noise_adj
    else:
        cells = mean[None, :] + Z_std @ L_full.T
    return cells.astype(np.float32), C_spd.astype(np.float32)


def energy_distance_and_mmd(
    X_real: np.ndarray,
    X_gen: np.ndarray,
    device: torch.device | str = "cpu",
) -> tuple[float, float]:
    """Compute exact single-cell Energy Distance and multi-scale RBF MMD^2."""
    dev = torch.device(device)
    Xr = torch.tensor(X_real, dtype=torch.float32, device=dev)
    Xg = torch.tensor(X_gen, dtype=torch.float32, device=dev)
    d_rg = torch.cdist(Xr, Xg, p=2.0)
    d_rr = torch.cdist(Xr, Xr, p=2.0)
    d_gg = torch.cdist(Xg, Xg, p=2.0)
    nr, ng = len(Xr), len(Xg)
    edist = (
        2.0 * d_rg.mean()
        - d_rr.sum() / max(nr * (nr - 1), 1)
        - d_gg.sum() / max(ng * (ng - 1), 1)
    )

    sq_rg, sq_rr, sq_gg = d_rg ** 2, d_rr ** 2, d_gg ** 2
    med_sq = float(sq_rr.median().item()) + 1e-4
    mmd2 = 0.0
    for mult in (0.5, 1.0, 2.0):
        g = 1.0 / (2.0 * med_sq * mult)
        k_rg = torch.exp(-g * sq_rg).mean()
        k_rr = (torch.exp(-g * sq_rr).sum() - nr) / max(nr * (nr - 1), 1)
        k_gg = (torch.exp(-g * sq_gg).sum() - ng) / max(ng * (ng - 1), 1)
        mmd2 += float((k_rr + k_gg - 2.0 * k_rg).clamp(min=0.0).item()) / 3.0
    return float(max(edist.item(), 0.0)), float(mmd2)
