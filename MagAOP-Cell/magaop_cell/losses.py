"""Cis-masked full-response dPCC, Charbonnier-L1, and bounded pairwise L1-PDS losses."""
from __future__ import annotations

import torch


def _valid_cis(cis_idx: torch.Tensor | None, G: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return (row_indices, gene_indices) for in-bounds cis targets, or (None, None)."""
    if cis_idx is None:
        return None, None
    has = (cis_idx >= 0) & (cis_idx < G)
    if not has.any():
        return None, None
    return torch.nonzero(has, as_tuple=True)[0], cis_idx[has]


def exact_cis_full_dpcc_mae_loss(
    y_pred_full: torch.Tensor,
    y_true_full: torch.Tensor,
    cis_idx: torch.Tensor | None = None,
    cos_w: float = 0.90,
    l1_w: float = 0.35,
    unshifted_w: float = 0.015,
) -> torch.Tensor:
    """Cis-masked full-response loss aligned 1-to-1 with per_target_metrics (dPCC, MAE, MSE)."""
    B, G = y_true_full.shape
    valid = torch.ones((B, G), device=y_true_full.device, dtype=y_true_full.dtype)
    rows, cols = _valid_cis(cis_idx, G)
    if rows is not None:
        valid[rows, cols] = 0.0
    n_v = valid.sum(dim=1, keepdim=True).clamp(min=1.0)

    diff = (y_pred_full - y_true_full) * valid
    mse = (diff * diff).sum(dim=1) / n_v.squeeze(1)
    mae = (torch.sqrt(diff * diff + 1e-6) * valid).sum(dim=1) / n_v.squeeze(1)

    a = (y_pred_full - (y_pred_full * valid).sum(dim=1, keepdim=True) / n_v) * valid
    b = (y_true_full - (y_true_full * valid).sum(dim=1, keepdim=True) / n_v) * valid
    pcc = (a * b).sum(dim=1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-8)
    var_y = (b * b).sum(dim=1).detach() / n_v.squeeze(1) + 1e-4
    return (mse + l1_w * mae + cos_w * (1.0 - pcc) * var_y + unshifted_w * (1.0 - pcc)).mean()


def exact_cis_pairwise_l1_pds_loss(
    y_pred_full: torch.Tensor,
    y_true_full: torch.Tensor,
    cis_idx: torch.Tensor | None = None,
    temp: float = 0.008,
    margin: float = 0.0005,
) -> torch.Tensor:
    """Bounded differentiable pairwise cis-masked L1-PDS surrogate in [0, 1]."""
    B, G = y_true_full.shape
    if B < 2:
        return y_pred_full.sum() * 0.0
    D = torch.cdist(y_pred_full, y_true_full, p=1.0)
    denom = torch.full((B, 1), float(G), device=D.device, dtype=D.dtype)
    rows, cols = _valid_cis(cis_idx, G)
    if rows is not None:
        D = D.clone()
        D[rows] = (D[rows] - (y_pred_full[rows, cols].unsqueeze(1) - y_true_full[:, cols].T).abs()).clamp(min=0.0)
        denom[rows] = max(G - 1.0, 1.0)
    D = D / denom

    prob_err = torch.sigmoid((D.diagonal().unsqueeze(1) - D + margin) / temp)
    prob_err = prob_err.masked_fill(torch.eye(B, device=D.device, dtype=torch.bool), 0.0)
    return prob_err.sum() / (B * (B - 1))
