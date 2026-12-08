"""Core MagAOP-Cell architectures: Unified Backbone-Agnostic Model & Spectral Multi-Kernel RKHS."""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import nnls
import torch
from torch import nn
import torch.nn.functional as F


def _mlp(in_d: int, hid_d: int, out_d: int, dropout: float = 0.0, zero_init: bool = False) -> nn.Sequential:
    """Compact Linear -> LayerNorm -> SiLU -> [Dropout] -> Linear block."""
    layers: list[nn.Module] = [nn.Linear(in_d, hid_d), nn.LayerNorm(hid_d), nn.SiLU()]
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))
    head = nn.Linear(hid_d, out_d)
    if zero_init:
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


def adaptive_spectral_bands(n_genes: int) -> tuple[tuple[int, int], ...]:
    """Scale the 5-band spectral partition cleanly for any gene panel size G."""
    if n_genes >= 512:
        return ((0, 8), (8, 24), (24, 64), (64, 160), (160, n_genes))
    cuts = sorted(
        {0, n_genes, *(max(1, min(n_genes, int(round(n_genes * f)))) for f in (0.04, 0.12, 0.28, 0.55))}
    )
    return tuple((cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i])


class ExactGivensLarmor(nn.Module):
    """Exact 2D Givens-plane skew-symmetric Larmor rotation (Theorem 9c): ||R(theta)m||_2 == ||m||_2."""

    def __init__(self, dim: int):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"ExactGivensLarmor requires even dimension, got {dim}")
        self.theta = nn.Parameter(torch.zeros(dim // 2))

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(self.theta), torch.sin(self.theta)
        m0, m1 = m[..., 0::2], m[..., 1::2]
        return torch.stack((c * m0 - s * m1, s * m0 + c * m1), dim=-1).flatten(-2)


class DipoleFieldHead(nn.Module):
    """Signed magnetic-dipole attention head with damped asymmetric repulsion (Theorem 9a)."""

    def __init__(self, in_dim: int, hidden: int = 96, dipole_dim: int = 48, dropout: float = 0.35):
        super().__init__()
        self.enc = _mlp(in_dim, hidden, dipole_dim, dropout=dropout)
        self.log_tau = nn.Parameter(torch.tensor(math.log(10.0)))
        self.log_beta = nn.Parameter(torch.tensor(math.log(2.0)))
        self.anti_scale = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        y_k: torch.Tensor,
        mask_self: bool = False,
        return_keys: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        mq = F.normalize(self.enc(x_q), p=2, dim=-1)
        mk = F.normalize(self.enc(x_k), p=2, dim=-1)
        sim = (mq @ mk.T).clamp(-1.0, 1.0)
        tau = self.log_tau.exp().clamp(2.0, 40.0)
        beta = self.log_beta.exp().clamp(0.3, 8.0)
        anti = self.anti_scale.clamp(0.0, 0.8)

        logits = tau * torch.where(sim >= 0, sim, anti * sim.abs())
        if mask_self:
            logits = logits.masked_fill(torch.eye(len(x_q), device=x_q.device, dtype=torch.bool), -1e9)
        pol = torch.where(sim >= 0, torch.tanh(beta * sim), anti * torch.tanh(beta * sim))
        w = F.softmax(logits, dim=-1) * pol
        w = w / (w.abs().sum(dim=-1, keepdim=True) + 1e-6)
        pred = w @ y_k
        return (pred, mq, mk) if return_keys else (pred, mq)


class MagAOPCell(nn.Module):
    """Unified backbone-agnostic MagAOP-Cell supporting 'vae', 'gnn', 'transformer', and 'flow_ode'."""

    SUPPORTED_BACKBONES = ("vae", "gnn", "transformer", "flow_ode")

    def __init__(
        self,
        n_genes: int,
        field_dims: dict[str, int],
        backbone: str = "vae",
        latent_dim: int = 24,
        dipole_dim: int = 48,
        dropout: float = 0.35,
    ):
        super().__init__()
        if backbone not in self.SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose from {self.SUPPORTED_BACKBONES}")
        self.n_genes = int(n_genes)
        self.backbone_type = backbone
        self.field_names = tuple(field_dims.keys())
        self.K = len(self.field_names)
        self.dipole_dim = dipole_dim

        self.heads = nn.ModuleDict(
            {k: DipoleFieldHead(d, hidden=96, dipole_dim=dipole_dim, dropout=dropout) for k, d in field_dims.items()}
        )
        self.gamma_logits = nn.Parameter(torch.zeros(self.K))
        self.larmor = ExactGivensLarmor(dipole_dim)

        if backbone == "vae":
            self.zeeman_prior = _mlp(dipole_dim, 64, latent_dim)
            self.res_dec = _mlp(latent_dim + dipole_dim, 128, self.n_genes, dropout=dropout, zero_init=True)
        elif backbone == "gnn":
            self.gnn_l1 = nn.Linear(dipole_dim, 64)
            self.gnn_l2 = nn.Linear(64, self.n_genes)
            nn.init.zeros_(self.gnn_l2.weight)
            nn.init.zeros_(self.gnn_l2.bias)
        elif backbone == "transformer":
            enc_layer = nn.TransformerEncoderLayer(
                d_model=dipole_dim, nhead=4, dim_feedforward=128, dropout=dropout, batch_first=True
            )
            self.tf_enc = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.tf_head = nn.Linear(dipole_dim, self.n_genes)
            nn.init.zeros_(self.tf_head.weight)
            nn.init.zeros_(self.tf_head.bias)
        else:  # flow_ode
            self.vel_net = _mlp(self.n_genes + dipole_dim + 1, 128, self.n_genes, dropout=dropout, zero_init=True)

        self.dec_scale = nn.Parameter(torch.tensor(0.25))
        self.disp_head = _mlp(dipole_dim, 96, self.n_genes, dropout=0.30, zero_init=True)

    def _inductive_gnn_residual(self, m_q: torch.Tensor, m_k: torch.Tensor, mask_self: bool) -> torch.Tensor:
        """Strictly inductive 2-layer graph aggregation from training keys `m_k` only."""
        sim = (m_q @ m_k.T).clamp(-1.0, 1.0)
        if mask_self:
            sim = sim.masked_fill(torch.eye(len(m_q), device=m_q.device, dtype=torch.bool), -1e9)
        k_nn = min(15, max(1, m_k.shape[0] - int(mask_self)))
        top_v, top_i = torch.topk(sim, k=k_nn, dim=-1)
        agg = torch.einsum("bk,bkd->bd", F.softmax(6.0 * top_v, dim=-1), F.silu(self.gnn_l1(m_k))[top_i])
        return self.gnn_l2(agg + F.silu(self.gnn_l1(m_q)))

    def _flow_ode_integrate(self, y_init: torch.Tensor, m_rot: torch.Tensor, steps: int = 4) -> torch.Tensor:
        """Forward Euler integration of learned conditional flow velocity from t=0 to t=1."""
        x, dt = y_init, 1.0 / steps
        for i in range(steps):
            t_cur = torch.full((x.shape[0], 1), i * dt, device=x.device, dtype=x.dtype)
            x = x + dt * self.vel_net(torch.cat([x, m_rot, t_cur], dim=-1))
        return x - y_init

    def forward(
        self,
        x_q_dict: dict[str, torch.Tensor],
        x_k_dict: dict[str, torch.Tensor],
        Yc_k: torch.Tensor,
        mask_self: bool = False,
        detach_heads: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (delta_pred, head_preds [K,B,G], logvar_shift [B,G], gamma [K])."""
        need_keys = self.backbone_type == "gnn"
        outs = [
            self.heads[k](x_q_dict[k], x_k_dict[k], Yc_k, mask_self=mask_self, return_keys=need_keys)
            for k in self.field_names
        ]
        P_stack = torch.stack([o[0] for o in outs], dim=0)
        M_q_stack = torch.stack([o[1] for o in outs], dim=0)
        gamma = F.softmax(self.gamma_logits, dim=0)

        P_in = P_stack.detach() if detach_heads else P_stack
        M_in = M_q_stack.detach() if detach_heads else M_q_stack
        y_mag = torch.einsum("k,kbg->bg", gamma, P_in)
        m_rot = self.larmor(F.normalize(torch.einsum("k,kbd->bd", gamma, M_in), p=2, dim=-1))

        if self.backbone_type == "vae":
            y_res = self.res_dec(torch.cat([self.zeeman_prior(m_rot), m_rot], dim=-1))
        elif self.backbone_type == "gnn":
            M_k = torch.stack([o[2] for o in outs], dim=0)
            M_k_in = M_k.detach() if detach_heads else M_k
            m_k_rot = self.larmor(F.normalize(torch.einsum("k,kbd->bd", gamma, M_k_in), p=2, dim=-1))
            y_res = self._inductive_gnn_residual(m_rot, m_k_rot, mask_self=mask_self)
        elif self.backbone_type == "transformer":
            h_tf = self.tf_enc(M_in.permute(1, 0, 2)).mean(dim=1)
            y_res = self.tf_head(self.larmor(F.normalize(h_tf, p=2, dim=-1)))
        else:
            y_res = self._flow_ode_integrate(y_mag.detach(), m_rot, steps=4)

        return y_mag + self.dec_scale.clamp(-0.6, 0.8) * y_res, P_stack, self.disp_head(m_rot).clamp(-2.0, 2.0), gamma


def make_psd_kernels(
    X: np.ndarray,
    tr: np.ndarray,
    K_prior: np.ndarray | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build strictly PSD multi-scale variance-preserving kernels (Schur + Bochner theorems)."""
    Xc = X - X[tr].mean(axis=0, keepdims=True)
    Xn = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
    C = (Xn @ Xn[tr].T).astype(np.float64)
    one_m_c = np.maximum(1.0 - C, 0.0)
    raw = {
        "poly3": ((1.0 + C) * 0.5) ** 3,
        "scube": 0.35 * C + 0.65 * (C ** 3),
        "rbf25": np.exp(-2.5 * one_m_c),
        "rbf50": np.exp(-5.0 * one_m_c),
    }
    if K_prior is not None:
        Ka = K_prior[:, tr].astype(np.float64)
        raw["prior_mix"] = 0.4 * Ka + 0.6 * np.exp(-3.0 * np.maximum(1.0 - Ka, 0.0))
    return {name: (K, K[tr]) for name, K in raw.items()}


def spectral_rkhs_exact_loo(
    K_all_tr: np.ndarray,
    K_tr_tr: np.ndarray,
    Z_tr: np.ndarray,
    device: torch.device | str = "cpu",
    bands: tuple[tuple[int, int], ...] | None = None,
    lam_grid: tuple[float, ...] = (0.04, 0.08, 0.16, 0.32, 0.65, 1.3, 2.6, 5.2, 10.5, 21.0, 42.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Zero-overfit Exact-LOO Spectral RKHS with exact zero-shift GP epistemic variance."""
    dev = torch.device(device)
    bands = adaptive_spectral_bands(Z_tr.shape[1]) if bands is None else bands

    Kt = torch.tensor(0.5 * (K_tr_tr + K_tr_tr.T), dtype=torch.float32, device=dev)
    Ka = torch.tensor(K_all_tr, dtype=torch.float32, device=dev)
    Zt = torch.tensor(Z_tr, dtype=torch.float32, device=dev)
    lams = torch.tensor(lam_grid, dtype=torch.float32, device=dev)

    evals, Q = torch.linalg.eigh(Kt)
    evals = evals.clamp(min=0.0)
    inv_d_all = 1.0 / (evals[:, None] + lams[None, :])  # (N_tr, L)
    di_all = ((Q * Q) @ inv_d_all).clamp(min=1e-8)      # (N_tr, L)

    Z_pred_all = torch.zeros((Ka.shape[0], Zt.shape[1]), dtype=torch.float32, device=dev)
    Z_pred_loo = torch.zeros_like(Zt)
    gp_var_loo = np.ones(len(K_tr_tr), dtype=np.float32)
    gp_var_all = np.ones(len(K_all_tr), dtype=np.float32)
    best_lams: list[float] = []
    ref_band = min(1, len(bands) - 1)

    for s, (b0, b1) in enumerate(bands):
        Zb = Zt[:, b0:b1]
        QtZ = Q.T @ Zb
        best_i, best_mse, best_A, best_loo = 0, float("inf"), None, Zb
        for li in range(len(lam_grid)):
            A = Q @ (inv_d_all[:, li : li + 1] * QtZ)
            loo = Zb - A / di_all[:, li : li + 1]
            mse = float(((loo - Zb) ** 2).mean().item())
            if mse < best_mse:
                best_mse, best_i, best_A, best_loo = mse, li, A, loo
        best_lam = float(lam_grid[best_i])
        best_lams.append(best_lam)
        Z_pred_all[:, b0:b1] = Ka @ best_A
        Z_pred_loo[:, b0:b1] = best_loo
        if s == ref_band:
            gp_var_loo = (1.0 / di_all[:, best_i] - best_lam).clamp(0.0, 1.0).cpu().numpy()
            KaQ = Ka @ Q
            gp_var_all = (1.0 - (KaQ * KaQ * inv_d_all[:, best_i][None, :]).sum(dim=1)).clamp(0.0, 1.0).cpu().numpy()

    return Z_pred_all.cpu().numpy(), Z_pred_loo.cpu().numpy(), gp_var_all, gp_var_loo, best_lams


def fit_spectral_rkhs_bank(
    field_specs: list[tuple[str, np.ndarray, np.ndarray | None]],
    Z_tr: np.ndarray,
    tr: np.ndarray,
    device: torch.device | str = "cpu",
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[str]]:
    """Compute exact-LOO Spectral Multi-Kernel RKHS for every biological field."""
    bands = adaptive_spectral_bands(Z_tr.shape[1])
    Z_all_l, Z_loo_l, gpv_all_l, gpv_loo_l, names = [], [], [], [], []
    for fname, X, Kp in field_specs:
        runs = [spectral_rkhs_exact_loo(Ka, Kt, Z_tr, device=device, bands=bands) for Ka, Kt in make_psd_kernels(X, tr, Kp).values()]
        sub_all = np.stack([r[0] for r in runs], axis=0)
        sub_loo = np.stack([r[1] for r in runs], axis=0)
        Z_f_all, Z_f_loo = np.zeros_like(sub_all[0]), np.zeros_like(sub_loo[0])
        for b0, b1 in bands:
            L_b = sub_loo[:, :, b0:b1].reshape(len(runs), -1).T
            w_b, _ = nnls(L_b, Z_tr[:, b0:b1].ravel())
            if w_b.sum() > 1e-8:
                Z_f_all[:, b0:b1] = np.einsum("m,mng->ng", w_b, sub_all[:, :, b0:b1])
                Z_f_loo[:, b0:b1] = np.einsum("m,mng->ng", w_b, sub_loo[:, :, b0:b1])
        Z_all_l.append(Z_f_all)
        Z_loo_l.append(Z_f_loo)
        gpv_all_l.append(np.mean([r[2] for r in runs], axis=0))
        gpv_loo_l.append(np.mean([r[3] for r in runs], axis=0))
        names.append(fname)
    return Z_all_l, Z_loo_l, gpv_all_l, gpv_loo_l, names
