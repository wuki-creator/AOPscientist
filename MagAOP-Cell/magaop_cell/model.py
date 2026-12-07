"""Core MagAOP-Cell architectures: v1 Unified Backbone-Agnostic Model & v2 Spectral-RKHS + Neural Dipole."""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import nnls
import torch
from torch import nn
import torch.nn.functional as F

SPECTRAL_BANDS = ((0, 8), (8, 24), (24, 64), (64, 160), (160, 512))


def adaptive_spectral_bands(n_genes: int) -> tuple[tuple[int, int], ...]:
    """Scale the 5-band spectral partition cleanly for any gene panel size G."""
    if n_genes >= 512:
        return ((0, 8), (8, 24), (24, 64), (64, 160), (160, n_genes))
    cuts = sorted(
        set(
            [0]
            + [max(1, min(n_genes, int(round(n_genes * f)))) for f in (0.04, 0.12, 0.28, 0.55)]
            + [n_genes]
        )
    )
    return tuple((cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i])


class ExactGivensLarmor(nn.Module):
    """Exact 2D Givens-plane skew-symmetric Larmor rotation (Theorem 9c).

    Strictly orthogonal: ||R(theta) m||_2 == ||m||_2 to floating-point precision,
    eliminating first-order Euler radial norm inflation.
    """

    def __init__(self, dim: int):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"ExactGivensLarmor requires even dimension, got {dim}")
        self.theta = nn.Parameter(torch.zeros(dim // 2))

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        c = torch.cos(self.theta).unsqueeze(0)
        s = torch.sin(self.theta).unsqueeze(0)
        out = torch.empty_like(m)
        out[:, 0::2] = c * m[:, 0::2] - s * m[:, 1::2]
        out[:, 1::2] = s * m[:, 0::2] + c * m[:, 1::2]
        return out


class DipoleFieldHead(nn.Module):
    """Signed magnetic-dipole attention head with damped asymmetric repulsion (Theorem 9a)."""

    def __init__(self, in_dim: int, hidden: int = 96, dipole_dim: int = 48, dropout: float = 0.35):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dipole_dim),
        )
        self.log_tau = nn.Parameter(torch.tensor(math.log(10.0)))
        self.log_beta = nn.Parameter(torch.tensor(math.log(2.0)))
        self.anti_scale = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        y_k: torch.Tensor,
        mask_self: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mq = F.normalize(self.enc(x_q), p=2, dim=-1)
        mk = F.normalize(self.enc(x_k), p=2, dim=-1)
        sim = (mq @ mk.T).clamp(-1.0, 1.0)
        tau = self.log_tau.exp().clamp(2.0, 40.0)
        beta = self.log_beta.exp().clamp(0.3, 8.0)
        anti = self.anti_scale.clamp(0.0, 0.8)

        logits = tau * torch.where(sim >= 0, sim, anti * sim.abs())
        if mask_self:
            logits = logits.masked_fill(
                torch.eye(len(x_q), device=x_q.device, dtype=torch.bool), -1e9
            )
        attn = F.softmax(logits, dim=-1)
        pol = torch.where(sim >= 0, torch.tanh(beta * sim), anti * torch.tanh(beta * sim))
        w = attn * pol
        w = w / (w.abs().sum(dim=-1, keepdim=True) + 1e-6)
        return w @ y_k, mq


class MagAOPCell(nn.Module):
    """Unified backbone-agnostic MagAOP-Cell virtual cell supporting four drop-in backbones:
    'vae' (Zeeman-Larmor PerturbVAE), 'gnn' (Inductive Graph Message Passing),
    'transformer' (Tokenized Field Self-Attention), and 'flow_ode' (Conditional Flow Matching ODE).
    """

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
            {
                k: DipoleFieldHead(d, hidden=96, dipole_dim=dipole_dim, dropout=dropout)
                for k, d in field_dims.items()
            }
        )
        self.gamma_logits = nn.Parameter(torch.zeros(self.K))
        self.larmor = ExactGivensLarmor(dipole_dim)

        # Backbone-specific residual generator
        if backbone == "vae":
            self.zeeman_prior = nn.Sequential(
                nn.Linear(dipole_dim, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, latent_dim)
            )
            self.res_dec = nn.Sequential(
                nn.Linear(latent_dim + dipole_dim, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(128, self.n_genes),
            )
            nn.init.zeros_(self.res_dec[-1].weight)
            nn.init.zeros_(self.res_dec[-1].bias)
        elif backbone == "gnn":
            # Inductive cosine-kNN message passing built strictly over training keys x_k!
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
        elif backbone == "flow_ode":
            # True Conditional Flow Matching velocity field v_theta(x_t, t, m_rot) -> dx/dt
            self.vel_net = nn.Sequential(
                nn.Linear(self.n_genes + dipole_dim + 1, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(128, self.n_genes),
            )
            nn.init.zeros_(self.vel_net[-1].weight)
            nn.init.zeros_(self.vel_net[-1].bias)

        self.dec_scale = nn.Parameter(torch.tensor(0.25))

        # Prior-supervised heteroscedastic single-cell dispersion head (Theorem 4)
        self.disp_head = nn.Sequential(
            nn.Linear(dipole_dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(96, self.n_genes),
        )
        nn.init.zeros_(self.disp_head[-1].weight)
        nn.init.zeros_(self.disp_head[-1].bias)

    def _inductive_gnn_residual(self, m_q: torch.Tensor, m_k: torch.Tensor, mask_self: bool) -> torch.Tensor:
        """Strictly inductive 2-layer graph aggregation from training keys `m_k` only."""
        sim = (m_q @ m_k.T).clamp(-1.0, 1.0)
        if mask_self:
            sim = sim.masked_fill(torch.eye(len(m_q), device=m_q.device, dtype=torch.bool), -1e9)
        k_nn = min(15, m_k.shape[0])
        top_v, top_i = torch.topk(sim, k=k_nn, dim=-1)
        w = F.softmax(6.0 * top_v, dim=-1)  # (B, k_nn)
        nbr_h = F.silu(self.gnn_l1(m_k))[top_i]  # (B, k_nn, 64)
        agg = torch.einsum("bk,bkd->bd", w, nbr_h) + F.silu(self.gnn_l1(m_q))
        return self.gnn_l2(agg)

    def _flow_ode_integrate(self, y_init: torch.Tensor, m_rot: torch.Tensor, steps: int = 4) -> torch.Tensor:
        """Heun / Euler integration of learned conditional flow velocity from t=0 to t=1."""
        x = y_init
        dt = 1.0 / steps
        for i in range(steps):
            t_cur = torch.full((x.shape[0], 1), i * dt, device=x.device, dtype=x.dtype)
            v = self.vel_net(torch.cat([x, m_rot, t_cur], dim=-1))
            x = x + dt * v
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
        preds, dips_q, dips_k = [], [], []
        for k in self.field_names:
            pk, mq = self.heads[k](x_q_dict[k], x_k_dict[k], Yc_k, mask_self=mask_self)
            preds.append(pk)
            dips_q.append(mq)
            if self.backbone_type == "gnn":
                mk = mq if mask_self else F.normalize(self.heads[k].enc(x_k_dict[k]), p=2, dim=-1)
                dips_k.append(mk)

        P_stack = torch.stack(preds, dim=0)
        M_q_stack = torch.stack(dips_q, dim=0)
        gamma = F.softmax(self.gamma_logits, dim=0)

        P_in = P_stack.detach() if detach_heads else P_stack
        M_in = M_q_stack.detach() if detach_heads else M_q_stack
        y_mag = torch.einsum("k,kbg->bg", gamma, P_in)
        m_bar = F.normalize(torch.einsum("k,kbd->bd", gamma, M_in), p=2, dim=-1)
        m_rot = self.larmor(m_bar)

        if self.backbone_type == "vae":
            z_p = self.zeeman_prior(m_rot)
            y_res = self.res_dec(torch.cat([z_p, m_rot], dim=-1))
        elif self.backbone_type == "gnn":
            M_k_stack = torch.stack(dips_k, dim=0)
            M_k_in = M_k_stack.detach() if detach_heads else M_k_stack
            m_k_bar = F.normalize(torch.einsum("k,kbd->bd", gamma, M_k_in), p=2, dim=-1)
            y_res = self._inductive_gnn_residual(m_rot, self.larmor(m_k_bar), mask_self=mask_self)
        elif self.backbone_type == "transformer":
            tokens = M_in.permute(1, 0, 2)  # (B, K, D)
            h_tf = self.tf_enc(tokens).mean(dim=1)
            y_res = self.tf_head(self.larmor(F.normalize(h_tf, p=2, dim=-1)))
        else:  # flow_ode
            y_res = self._flow_ode_integrate(y_mag.detach(), m_rot, steps=4)

        delta_pred = y_mag + self.dec_scale.clamp(-0.6, 0.8) * y_res
        lv_pred = self.disp_head(m_rot).clamp(-2.0, 2.0)
        return delta_pred, P_stack, lv_pred, gamma


def make_psd_kernels(
    X: np.ndarray,
    tr: np.ndarray,
    K_prior: np.ndarray | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build strictly PSD multi-scale variance-preserving kernels (Schur + Bochner theorems)."""
    Xc = X - X[tr].mean(axis=0, keepdims=True)
    Xn = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
    C_all = (Xn @ Xn[tr].T).astype(np.float64)
    C_tr = (Xn[tr] @ Xn[tr].T).astype(np.float64)
    out = {
        "poly3": (((1.0 + C_all) * 0.5) ** 3, ((1.0 + C_tr) * 0.5) ** 3),
        "scube": (0.35 * C_all + 0.65 * (C_all ** 3), 0.35 * C_tr + 0.65 * (C_tr ** 3)),
        "rbf25": (
            np.exp(-2.5 * np.maximum(1.0 - C_all, 0.0)),
            np.exp(-2.5 * np.maximum(1.0 - C_tr, 0.0)),
        ),
        "rbf50": (
            np.exp(-5.0 * np.maximum(1.0 - C_all, 0.0)),
            np.exp(-5.0 * np.maximum(1.0 - C_tr, 0.0)),
        ),
    }
    if K_prior is not None:
        Ka = K_prior[:, tr].astype(np.float64)
        Kt = K_prior[np.ix_(tr, tr)].astype(np.float64)
        out["prior_mix"] = (
            0.4 * Ka + 0.6 * np.exp(-3.0 * np.maximum(1.0 - Ka, 0.0)),
            0.4 * Kt + 0.6 * np.exp(-3.0 * np.maximum(1.0 - Kt, 0.0)),
        )
    return out


def spectral_rkhs_exact_loo(
    K_all_tr: np.ndarray,
    K_tr_tr: np.ndarray,
    Z_tr: np.ndarray,
    device: torch.device | str = "cpu",
    bands: tuple[tuple[int, int], ...] | None = None,
    lam_grid: tuple[float, ...] = (0.04, 0.08, 0.16, 0.32, 0.65, 1.3, 2.6, 5.2, 10.5, 21.0, 42.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Zero-overfit Exact-LOO 5-Band Spectral RKHS with exact zero-shift GP epistemic variance."""
    dev = torch.device(device)
    if bands is None:
        bands = adaptive_spectral_bands(Z_tr.shape[1])

    Kt = torch.tensor(0.5 * (K_tr_tr + K_tr_tr.T), dtype=torch.float32, device=dev)
    Ka = torch.tensor(K_all_tr, dtype=torch.float32, device=dev)
    Zt = torch.tensor(Z_tr, dtype=torch.float32, device=dev)

    evals, Q = torch.linalg.eigh(Kt)
    evals = evals.clamp(min=0.0)
    Q2 = Q * Q

    Z_pred_all = torch.zeros((Ka.shape[0], Zt.shape[1]), dtype=torch.float32, device=dev)
    Z_pred_loo = torch.zeros_like(Zt)
    gp_var_loo = np.ones(len(K_tr_tr), dtype=np.float32)
    gp_var_all = np.ones(len(K_all_tr), dtype=np.float32)
    best_lams: list[float] = []
    ref_band = min(1, len(bands) - 1)

    for s, (b0, b1) in enumerate(bands):
        Zb = Zt[:, b0:b1]
        QtZ = Q.T @ Zb
        best_lam, best_mse, best_loo = lam_grid[0], 1e18, Zb
        for lam in lam_grid:
            inv_d = 1.0 / (evals + lam)
            A = Q @ (inv_d[:, None] * QtZ)
            di = (Q2 @ inv_d).clamp(min=1e-8)
            loo = Zb - A / di[:, None]
            mse = float(((loo - Zb) ** 2).mean().item())
            if mse < best_mse:
                best_mse, best_lam, best_loo = mse, lam, loo
        best_lams.append(best_lam)
        inv_d = 1.0 / (evals + best_lam)
        A = Q @ (inv_d[:, None] * QtZ)
        Z_pred_all[:, b0:b1] = Ka @ A
        Z_pred_loo[:, b0:b1] = best_loo
        if s == ref_band:
            di = (Q2 @ inv_d).clamp(min=1e-8)
            gp_var_loo = (1.0 / di - best_lam).clamp(0.0, 1.0).cpu().numpy()
            KaQ = Ka @ Q
            gp_var_all = (1.0 - (KaQ * KaQ * inv_d[None, :]).sum(dim=1)).clamp(0.0, 1.0).cpu().numpy()

    return Z_pred_all.cpu().numpy(), Z_pred_loo.cpu().numpy(), gp_var_all, gp_var_loo, best_lams


def fit_spectral_rkhs_bank(
    field_specs: list[tuple[str, np.ndarray, np.ndarray | None]],
    Z_tr: np.ndarray,
    tr: np.ndarray,
    device: torch.device | str = "cpu",
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[str]]:
    """Compute exact-LOO 5-band Spectral Multi-Kernel RKHS for every biological field."""
    bands = adaptive_spectral_bands(Z_tr.shape[1])
    Z_all_list, Z_loo_list, gpv_all_list, gpv_loo_list, names = [], [], [], [], []
    for fname, X, Kp in field_specs:
        kdict = make_psd_kernels(X, tr, K_prior=Kp)
        sub_all, sub_loo, sub_gva, sub_gvl = [], [], [], []
        for _, (Ka, Kt) in kdict.items():
            za, zl, gva, gvl, _ = spectral_rkhs_exact_loo(Ka, Kt, Z_tr, device=device, bands=bands)
            sub_all.append(za)
            sub_loo.append(zl)
            sub_gva.append(gva)
            sub_gvl.append(gvl)
        Z_f_all = np.zeros_like(sub_all[0])
        Z_f_loo = np.zeros_like(sub_loo[0])
        for b0, b1 in bands:
            L_b = np.stack([zl[:, b0:b1].ravel() for zl in sub_loo], axis=1)
            w_b, _ = nnls(L_b, Z_tr[:, b0:b1].ravel())
            if w_b.sum() > 1e-8:
                Z_f_all[:, b0:b1] = sum(w * za[:, b0:b1] for w, za in zip(w_b, sub_all))
                Z_f_loo[:, b0:b1] = sum(w * zl[:, b0:b1] for w, zl in zip(w_b, sub_loo))
        Z_all_list.append(Z_f_all)
        Z_loo_list.append(Z_f_loo)
        gpv_all_list.append(np.mean(sub_gva, axis=0))
        gpv_loo_list.append(np.mean(sub_gvl, axis=0))
        names.append(fname)
    return Z_all_list, Z_loo_list, gpv_all_list, gpv_loo_list, names
