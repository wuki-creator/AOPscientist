"""Certified Recursive Self-Improvement (Meta-RSI + Connected Co-RSI v2 + Theorem 3 Outer Gate)."""
from __future__ import annotations

from itertools import product
import math
import numpy as np
from scipy.stats import t as t_dist
import torch

from .aop_ising import build_aop_ising_v2_field, expand_aop_ke_subspace
from .losses import exact_cis_full_dpcc_mae_loss, exact_cis_pairwise_l1_pds_loss
from .metrics import compute_pds, per_target_metrics
from .model import adaptive_spectral_bands, make_psd_kernels, spectral_rkhs_exact_loo


def certify_outer_gate(
    inc_scores: np.ndarray,
    cand_scores: np.ndarray,
    alpha: float = 0.05,
    k_tests: int = 1,
) -> dict[str, float | bool]:
    """Theorem 3 Outer Certification Gate (one-sided Student-t LCB > 0, FWER <= alpha)."""
    deltas = np.asarray(cand_scores, dtype=np.float64) - np.asarray(inc_scores, dtype=np.float64)
    n, alpha_eff = len(deltas), alpha / max(k_tests, 1)
    if n < 2:
        return dict(promoted=False, n=n, mean_delta=0.0, se=0.0, lcb=0.0, alpha_eff=alpha_eff)
    mean_d = float(deltas.mean())
    se_d = float(deltas.std(ddof=1)) / math.sqrt(n)
    lcb = mean_d if se_d <= 1e-12 else mean_d - float(t_dist.ppf(1.0 - alpha_eff, df=n - 1)) * se_d
    return dict(promoted=bool(lcb > 0.0), n=n, mean_delta=mean_d, se=se_d, lcb=lcb, alpha_eff=alpha_eff)


def fit_meta_rsi_smooth(
    head_preds_in: np.ndarray,
    dec_in: np.ndarray,
    y_in: np.ndarray,
    cis_in: np.ndarray | None = None,
    pds_weight: float = 0.15,
    steps: int = 120,
    lr: float = 0.05,
) -> tuple[np.ndarray, float]:
    """Smooth differentiable Meta-RSI simplex calibration on Inner panel I."""
    K = head_preds_in.shape[0]
    P_t = torch.tensor(head_preds_in, dtype=torch.float32)
    D_t = torch.tensor(dec_in, dtype=torch.float32)
    y_t = torch.tensor(y_in, dtype=torch.float32)
    cis_t = None if cis_in is None else torch.tensor(cis_in, dtype=torch.long)

    g_logits = torch.zeros(K, requires_grad=True)
    d_raw = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.Adam([g_logits, d_raw], lr=lr)

    for _ in range(steps):
        g, d_s = torch.softmax(g_logits, dim=0), 0.35 * torch.sigmoid(d_raw)
        pred = torch.einsum("k,kng->ng", g, P_t) + d_s * D_t
        loss = exact_cis_full_dpcc_mae_loss(pred, y_t, cis_t, cos_w=1.0, l1_w=0.40, unshifted_w=0.02)
        if pds_weight > 0.0:
            loss = loss + pds_weight * exact_cis_pairwise_l1_pds_loss(pred, y_t, cis_t, temp=0.008)
        loss = loss + 0.004 * ((g - 1.0 / K) ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        return torch.softmax(g_logits, dim=0).cpu().numpy().astype(np.float64), float((0.35 * torch.sigmoid(d_raw)).item())


def run_certified_connected_co_rsi(
    base_pred: np.ndarray,
    base_loo: np.ndarray,
    coreg_list: list[np.ndarray],
    M_aop: np.ndarray,
    U_Y: np.ndarray,
    y_all: np.ndarray,
    cis_all: np.ndarray | None,
    tr: np.ndarray,
    inner: np.ndarray,
    outer: np.ndarray,
    aux_high_pds_pred: np.ndarray | None = None,
    n_new_ke: int = 12,
    protect_pds: bool = False,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, dict]:
    """Certified Connected-KE Exact-LOO Co-RSI v2 + Empirical-Bayes Shrinkage + Theorem 3 Gate."""
    mu_y = y_all[tr].mean(axis=0)
    res_loo = (y_all[tr] - base_loo).astype(np.float64)

    # 1-2. Expand AOP KE subspace from exact-LOO residuals (Theorem 6b) & fit residual RKHS
    M_exp = expand_aop_ke_subspace(M_aop, res_loo, n_new=n_new_ke)
    h_aop_exp, J_exp = build_aop_ising_v2_field(
        np.concatenate([c @ M_exp for c in coreg_list], axis=1), y_all[tr], tr, M_exp, ridge_cal=14.0
    )
    Ka, Kt = make_psd_kernels(h_aop_exp, tr)["rbf25"]
    za_aop, _, _, _, _ = spectral_rkhs_exact_loo(
        Ka, Kt, res_loo @ U_Y, device=device, bands=adaptive_spectral_bands(y_all.shape[1])
    )
    r_aop_all = za_aop @ U_Y.T

    # 3. Empirical-Bayes per-gene shrinkage strictly on tr LOO
    dl, dt = base_loo - mu_y[None, :], y_all[tr] - mu_y[None, :]
    den_g = np.sum(dl * dl, axis=0)
    prior_s = float(np.median(den_g)) * 0.8 + 1e-4
    a_eb = np.clip((np.sum(dl * dt, axis=0) + prior_s) / (den_g + prior_s), 0.78, 1.28)
    eb_pred = mu_y[None, :] + (base_pred - mu_y[None, :]) * a_eb[None, :]

    def _score(pred: np.ndarray, idx: np.ndarray):
        cis_s = None if cis_all is None else cis_all[idx]
        m = per_target_metrics(pred[idx], y_all[idx], cis_s)
        pds = compute_pds(pred[idx], y_all[idx], cis_s) if protect_pds else np.zeros(len(idx))
        return m, pds, m[:, 0] + (0.20 * pds if protect_pds else 0.0)

    # 4. Inner Panel I candidate selection
    inc_m, inc_pds_v, inc_s = _score(base_pred, inner)
    inc_mae, inc_pds = float(inc_m[:, 1].mean()), float(inc_pds_v.mean())
    best_sc, best_cand, best_cfg = float(inc_s.mean()), base_pred, dict(eb=0.0, w_aop=0.0, w_aux=0.0)

    aux_grid = (
        (0.0, 0.08, 0.16) if (aux_high_pds_pred is not None and protect_pds)
        else ((0.0, 0.05) if aux_high_pds_pred is not None else (0.0,))
    )
    for eb_m, w_aop, w_aux in product((0.0, 0.5, 1.0), (0.0, 0.25, 0.50, 0.80, 1.0), aux_grid):
        if eb_m == w_aop == w_aux == 0.0:
            continue
        cand = (1.0 - eb_m) * base_pred + eb_m * eb_pred + w_aop * r_aop_all
        if aux_high_pds_pred is not None and w_aux > 0.0:
            cand = (1.0 - w_aux) * cand + w_aux * aux_high_pds_pred
        m_in, pds_in, sc_v = _score(cand, inner)
        if m_in[:, 1].mean() <= inc_mae * (1.005 if protect_pds else 1.002):
            if (not protect_pds or pds_in.mean() >= inc_pds - 0.002) and sc_v.mean() > best_sc:
                best_sc, best_cand, best_cfg = float(sc_v.mean()), cand, dict(eb=eb_m, w_aop=w_aop, w_aux=w_aux)

    # 5. Outer Panel O Theorem 3 Certification Gate (K=1, FWER <= 0.05)
    has_change = any(v > 0.0 for v in best_cfg.values())
    gate = certify_outer_gate(_score(base_pred, outer)[2], _score(best_cand, outer)[2], alpha=0.05, k_tests=1) if has_change else dict(promoted=False, mean_delta=0.0, lcb=0.0)
    promoted = bool(has_change and gate["promoted"])
    return (best_cand if promoted else base_pred), dict(
        promoted=promoted,
        outer_delta=round(float(gate["mean_delta"]), 6),
        outer_lcb=round(float(gate["lcb"]), 6),
        cfg=best_cfg,
        n_ke_expanded=int(M_exp.shape[1]),
        j_exp_nnz_frac=round(float(np.mean(np.abs(J_exp) > 1e-4)), 4),
    )
