"""Device-agnostic training and end-to-end MagAOP-Cell fitting utilities."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

from .aop_ising import build_aop_ising_v2_field, rms_standardize
from .losses import exact_cis_full_dpcc_mae_loss, exact_cis_pairwise_l1_pds_loss
from .model import MagAOPCell, adaptive_spectral_bands, fit_spectral_rkhs_bank
from .rsi import run_certified_connected_co_rsi


@dataclass(frozen=True)
class GeometricParetoDial:
    """Zero-knob 3-landmark Bures-Wasserstein / Voronoi spectral dial (tau in [0, 1]).

    tau=0.0: Bayes MMSE | tau=0.5: Bures-Wasserstein variance-matching | tau=1.0: L1-Voronoi de-shrinkage.
    """

    mu_y: np.ndarray
    U_Y: np.ndarray
    Z_all: np.ndarray
    R2_j: np.ndarray
    R2_tot: float
    c_tilde: np.ndarray

    @classmethod
    def from_loo(
        cls,
        mu_y: np.ndarray,
        U_Y: np.ndarray,
        Z_all: np.ndarray,
        Z_loo: np.ndarray,
        Z_tr: np.ndarray,
        gpv_all: np.ndarray,
        tr: np.ndarray,
    ) -> GeometricParetoDial:
        ss_tot = np.sum(Z_tr ** 2, axis=0) + 1e-12
        R2_j = np.clip(1.0 - np.sum((Z_tr - Z_loo) ** 2, axis=0) / ss_tot, 0.0, 0.999)
        R2_tot = float(np.sum(ss_tot * R2_j) / np.sum(ss_tot))
        c_p = np.clip(1.0 - gpv_all, 0.0, 1.0)
        return cls(mu_y=mu_y, U_Y=U_Y, Z_all=Z_all, R2_j=R2_j, R2_tot=R2_tot, c_tilde=c_p / (np.mean(c_p[tr]) + 1e-8))

    def __call__(self, tau: float) -> np.ndarray:
        t = float(np.clip(tau, 0.0, 1.0))
        gain = np.ones_like(self.Z_all, dtype=np.float64)
        active = self.R2_j > 1e-6
        if t > 0.0 and np.any(active):
            r = self.R2_j[active]
            w = r / (r + max(self.R2_tot, 1e-6))
            gain[:, active] = np.exp(np.clip(-t * np.outer(self.c_tilde, w * np.log(r)), 0.0, 3.0))
        return self.mu_y[None, :] + (self.Z_all * gain) @ self.U_Y.T


@dataclass(frozen=True)
class ParetoSlider:
    """Pickleable continuous inference slider tau in [0, 1] (zero retraining to sweep)."""

    mu_y: np.ndarray
    delta_prec: np.ndarray
    delta_neu: np.ndarray
    conf: np.ndarray

    def __call__(self, tau: float) -> np.ndarray:
        t = float(np.clip(tau, 0.0, 1.0))
        beta = 0.45 * (t ** 1.35)
        alpha = 1.0 + 0.65 * t * (0.25 + 0.75 * self.conf)
        return self.mu_y[None, :] + alpha[:, None] * ((1.0 - beta) * self.delta_prec + beta * self.delta_neu)


def train_5fold_neural_magaop(
    fields_np: dict[str, np.ndarray],
    y_all: np.ndarray,
    y_lv_all: np.ndarray | None,
    cis_all: np.ndarray | None,
    tr: np.ndarray,
    backbone: str = "vae",
    seed: int = 0,
    epochs: int = 90,
    pds_weight: float = 0.04,
    n_folds: int = 5,
    device: torch.device | str = "cpu",
) -> dict:
    """5-fold stratified cross-fitting of MagAOPCell inside `tr` (strictly zero-memorization OOF)."""
    dev = torch.device(device)
    N_all, G = y_all.shape
    N_tr = len(tr)
    n_folds = max(2, min(n_folds, N_tr // 2))

    x_all_t = {k: torch.tensor(rms_standardize(arr, tr), dtype=torch.float32, device=dev) for k, arr in fields_np.items()}
    field_dims = {k: int(arr.shape[1]) for k, arr in fields_np.items()}

    norms = np.linalg.norm(y_all[tr] - y_all[tr].mean(axis=0), axis=1)
    fold_ids = np.empty(N_tr, dtype=int)
    fold_ids[np.argsort(norms)] = np.arange(N_tr) % n_folds

    oof_pred = np.zeros((N_tr, G), dtype=np.float64)
    all_pred_sum = np.zeros((N_all, G), dtype=np.float64)
    all_lv_sum = np.zeros((N_all, G), dtype=np.float64)
    n_params = 0

    for f in range(n_folds):
        torch.manual_seed(seed * 31 + f * 7 + 11)
        val_local, fit_local = np.flatnonzero(fold_ids == f), np.flatnonzero(fold_ids != f)
        fit_idx, val_idx = tr[fit_local], tr[val_local]

        mu_f = y_all[fit_idx].mean(axis=0).astype(np.float32)
        Yc_fit = torch.tensor((y_all[fit_idx] - mu_f).astype(np.float32), device=dev)
        ty_fit = torch.tensor(y_all[fit_idx].astype(np.float32), device=dev)
        tcis_fit = None if cis_all is None else torch.tensor(cis_all[fit_idx], dtype=torch.long, device=dev)
        tmu_f = torch.tensor(mu_f, device=dev)
        ty_lv_fit = None if y_lv_all is None else torch.tensor(y_lv_all[fit_idx].astype(np.float32), device=dev)

        x_fit = {k: v[fit_idx] for k, v in x_all_t.items()}
        x_val = {k: v[val_idx] for k, v in x_all_t.items()}

        model = MagAOPCell(G, field_dims, backbone=backbone, latent_dim=24, dipole_dim=48, dropout=0.38).to(dev)
        n_params = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        for _ in range(epochs):
            model.train()
            xq_in = {k: v + 0.02 * torch.randn_like(v) for k, v in x_fit.items()}
            y_d, P_d, lv_d, _ = model(xq_in, x_fit, Yc_fit, mask_self=True)
            y_full = tmu_f + y_d
            loss_h = sum(
                exact_cis_full_dpcc_mae_loss(tmu_f + P_d[k], ty_fit, tcis_fit, cos_w=0.90, l1_w=0.30, unshifted_w=0.015)
                for k in range(model.K)
            ) / float(model.K)
            loss = loss_h + exact_cis_full_dpcc_mae_loss(y_full, ty_fit, tcis_fit, cos_w=0.95, l1_w=0.35, unshifted_w=0.018)
            if pds_weight > 0.0:
                loss = loss + pds_weight * exact_cis_pairwise_l1_pds_loss(y_full, ty_fit, tcis_fit, temp=0.008)
            if ty_lv_fit is not None:
                loss = loss + 0.35 * F.smooth_l1_loss(lv_d, ty_lv_fit)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            oof_pred[val_local] = (tmu_f + model(x_val, x_fit, Yc_fit, mask_self=False)[0]).cpu().numpy()
            ya, _, lva, _ = model(x_all_t, x_fit, Yc_fit, mask_self=False)
            all_pred_sum += (tmu_f + ya).cpu().numpy()
            all_lv_sum += lva.cpu().numpy()

    return dict(
        pred_all=all_pred_sum / float(n_folds),
        pred_oof=oof_pred,
        lv_all=all_lv_sum / float(n_folds),
        n_params=n_params,
    )


def fit_curie_weiss_gate(
    Z_loo_list: list[np.ndarray],
    Z_all_list: list[np.ndarray],
    gpv_loo_list: list[np.ndarray],
    gpv_all_list: list[np.ndarray],
    field_names: list[str],
    U_Y: np.ndarray,
    mu_y: np.ndarray,
    y_tr: np.ndarray,
    cis_tr: np.ndarray | None,
    pds_w: float = 0.0,
    max_gain: float = 0.0,
    steps: int = 200,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Train Target- & Spectral-Band-Adaptive Curie-Weiss Susceptibility Gate on genuine LOO/OOF."""
    dev = torch.device(device)
    bands = adaptive_spectral_bands(y_tr.shape[1])
    G_loo = -np.log(np.stack(gpv_loo_list, axis=1) + 0.05)
    G_all = -np.log(np.stack(gpv_all_list, axis=1) + 0.05)
    gm, gs = G_loo.mean(axis=0, keepdims=True), G_loo.std(axis=0, keepdims=True) + 1e-5

    G_loo_n = torch.tensor((G_loo - gm) / gs, dtype=torch.float32, device=dev)
    G_all_n = torch.tensor((G_all - gm) / gs, dtype=torch.float32, device=dev)
    Z_l_t = torch.tensor(np.stack(Z_loo_list, axis=1), dtype=torch.float32, device=dev)
    Z_a_t = torch.tensor(np.stack(Z_all_list, axis=1), dtype=torch.float32, device=dev)
    U_t = torch.tensor(U_Y, dtype=torch.float32, device=dev)
    mu_t = torch.tensor(mu_y, dtype=torch.float32, device=dev)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=dev)
    cis_t = None if cis_tr is None else torch.tensor(cis_tr, dtype=torch.long, device=dev)

    K_f, S_b = len(field_names), len(bands)
    gb = torch.zeros((K_f, S_b), device=dev, requires_grad=True)
    gp = torch.full((K_f,), 0.25, device=dev, requires_grad=True)
    cp = torch.tensor([-0.2, 1.0, 0.35], device=dev, requires_grad=True)
    cg = torch.tensor(0.20 if max_gain > 0 else 0.0, device=dev, requires_grad=True)
    opt = torch.optim.Adam([gb, gp, cp, cg], lr=0.035)

    def _forward(Gn: torch.Tensor, Zt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gam = F.softmax(gb.unsqueeze(0) + (Gn * gp.unsqueeze(0)).unsqueeze(-1), dim=1)
        z_m = torch.cat(
            [torch.einsum("bk,bkg->bg", gam[:, :, s], Zt[:, :, b0:b1]) for s, (b0, b1) in enumerate(bands)], dim=-1
        )
        d_m = z_m @ U_t.T
        if max_gain > 0:
            r_b = (gam.mean(-1) * Gn).sum(-1)
            al = 0.88 + (0.12 + max_gain * torch.sigmoid(cg)) * torch.sigmoid(
                cp[0] + cp[1] * r_b + cp[2] * torch.log1p(d_m.detach().norm(dim=-1))
            )
            d_m = al.unsqueeze(1) * d_m
        return mu_t + d_m, gam

    for _ in range(steps):
        yp, _ = _forward(G_loo_n, Z_l_t)
        loss = exact_cis_full_dpcc_mae_loss(yp, y_tr_t, cis_t, cos_w=1.0, l1_w=0.30, unshifted_w=0.022)
        if pds_w > 0:
            loss = loss + pds_w * exact_cis_pairwise_l1_pds_loss(yp, y_tr_t, cis_t, temp=0.008)
        loss = loss + 2e-3 * ((gb ** 2).mean() + (gp ** 2).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        yp_loo, _ = _forward(G_loo_n, Z_l_t)
        yp_all, gam = _forward(G_all_n, Z_a_t)
        return (
            yp_all.cpu().numpy().astype(np.float64),
            yp_loo.cpu().numpy().astype(np.float64),
            {k: round(float(v), 4) for k, v in zip(field_names, gam.mean(dim=(0, 2)).cpu().numpy())},
        )


def fit_magaop_v2(
    rkhs_specs: list[tuple[str, np.ndarray, np.ndarray | None]],
    neural_fields: dict[str, np.ndarray],
    coreg_list: list[np.ndarray],
    M_aop: np.ndarray,
    mie_ctrl: np.ndarray,
    y_all: np.ndarray,
    y_lv_all: np.ndarray | None,
    cis_all: np.ndarray | None,
    tr: np.ndarray,
    inner: np.ndarray,
    outer: np.ndarray,
    backbone: str = "vae",
    seed: int = 0,
    neural_epochs: int = 90,
    device: torch.device | str = "cpu",
) -> dict:
    """End-to-end MagAOP-Cell v2.5 pipeline: AOP-Ising + Spectral RKHS + Neural Dipole + Co-RSI + Slider."""
    mu_y = y_all[tr].mean(axis=0)
    Yc_tr = (y_all[tr] - mu_y).astype(np.float64)
    _, _, Vt = np.linalg.svd(Yc_tr, full_matrices=True)
    U_Y, Z_tr = Vt.T, Yc_tr @ Vt.T

    h_aop, _ = build_aop_ising_v2_field(mie_ctrl, y_all[tr], tr, M_aop, ridge_cal=14.0)
    Z_all_l, Z_loo_l, gpv_all_l, gpv_loo_l, fnames = fit_spectral_rkhs_bank(
        list(rkhs_specs) + [("aop_ising", h_aop, None)], Z_tr, tr, device=device
    )

    nf = {**neural_fields, "aop": h_aop}
    neu_mmse = train_5fold_neural_magaop(
        nf, y_all, y_lv_all, cis_all, tr, backbone=backbone, seed=seed * 131 + 19,
        epochs=neural_epochs, pds_weight=0.04, device=device,
    )
    neu_pds = train_5fold_neural_magaop(
        nf, y_all, None, cis_all, tr, backbone=backbone, seed=seed * 131 + 73,
        epochs=neural_epochs, pds_weight=0.18, device=device,
    )

    gpv_ma, gpv_ml = np.mean(gpv_all_l, axis=0), np.mean(gpv_loo_l, axis=0)
    Z_all_ext = Z_all_l + [(neu_mmse["pred_all"] - mu_y) @ U_Y, (neu_pds["pred_all"] - mu_y) @ U_Y]
    Z_loo_ext = Z_loo_l + [(neu_mmse["pred_oof"] - mu_y) @ U_Y, (neu_pds["pred_oof"] - mu_y) @ U_Y]
    fnames_ext = fnames + ["neural_magaop", "neural_pds"]
    cis_tr = None if cis_all is None else cis_all[tr]

    pred_prec, loo_prec, gam_prec = fit_curie_weiss_gate(
        Z_loo_ext, Z_all_ext, gpv_loo_l + [gpv_ml, gpv_ml], gpv_all_l + [gpv_ma, gpv_ma],
        fnames_ext, U_Y, mu_y, y_all[tr], cis_tr, pds_w=0.0, max_gain=0.0, device=device,
    )
    pred_par, loo_par, gam_par = fit_curie_weiss_gate(
        Z_loo_ext, Z_all_ext, gpv_loo_l + [gpv_ml, gpv_ml], gpv_all_l + [gpv_ma, gpv_ma],
        fnames_ext, U_Y, mu_y, y_all[tr], cis_tr, pds_w=0.030, max_gain=0.45, device=device,
    )

    prec_corsi, info_prec = run_certified_connected_co_rsi(
        pred_prec, loo_prec, coreg_list, M_aop, U_Y, y_all, cis_all, tr, inner, outer,
        aux_high_pds_pred=neu_pds["pred_all"], protect_pds=False, device=device,
    )
    par_corsi, info_par = run_certified_connected_co_rsi(
        pred_par, loo_par, coreg_list, M_aop, U_Y, y_all, cis_all, tr, inner, outer,
        aux_high_pds_pred=neu_pds["pred_all"], protect_pds=True, device=device,
    )

    r_cert = 1.0 - gpv_ma
    z_cert = (r_cert - r_cert[tr].mean()) / (r_cert[tr].std() + 1e-5)
    conf = 1.0 / (1.0 + np.exp(np.clip(-1.15 * z_cert, -40.0, 40.0)))
    slider = ParetoSlider(mu_y=mu_y, delta_prec=pred_prec - mu_y[None, :], delta_neu=neu_pds["pred_all"] - mu_y[None, :], conf=conf)

    return dict(
        neural_e2e=neu_mmse["pred_all"],
        neural_high_pds=neu_pds["pred_all"],
        precision_e2e=pred_prec,
        precision_corsi=prec_corsi,
        pareto_e2e=pred_par,
        pareto_corsi=par_corsi,
        predict_at_tau=slider,
        lv_all=neu_mmse["lv_all"],
        gamma_precision=gam_prec,
        gamma_pareto=gam_par,
        corsi_precision=info_prec,
        corsi_pareto=info_par,
        n_params_neural=neu_mmse["n_params"],
    )
