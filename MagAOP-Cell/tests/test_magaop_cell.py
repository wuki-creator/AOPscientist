"""Unit and integration tests for MagAOP-Cell (CPU-only, zero external data required)."""
from __future__ import annotations

import numpy as np
import torch

from magaop_cell import (
    ExactGivensLarmor,
    GeometricParetoDial,
    MagAOPCell,
    ParetoSlider,
    build_control_aop_basis,
    certify_outer_gate,
    compute_pds,
    energy_distance_and_mmd,
    fit_connected_aop_propagator,
    fit_meta_rsi_smooth,
    make_psd_kernels,
    per_target_metrics,
    sample_fullcov_bimodal_cells,
    solve_ising_resolvent,
    spectral_rkhs_exact_loo,
)


def test_exact_givens_larmor_norm_conservation():
    """Theorem 9c: Exact 2D Givens Larmor rotation preserves Euclidean norm to machine precision."""
    torch.manual_seed(0)
    layer = ExactGivensLarmor(48)
    with torch.no_grad():
        layer.theta.uniform_(-2.5, 2.5)
    m = torch.randn(32, 48)
    assert (layer(m).norm(dim=-1) - m.norm(dim=-1)).abs().max().item() < 1e-5


def test_all_four_backbones_forward_and_dynamic_genes():
    """Unified MagAOPCell forward() supports all 4 backbones, arbitrary G, and small N_k."""
    torch.manual_seed(1)
    n_genes, B, N_k = 64, 12, 12
    field_dims = {"ctrl": 16, "coexp": 20, "aop": 12}
    for backbone in ("vae", "gnn", "transformer", "flow_ode"):
        model = MagAOPCell(n_genes=n_genes, field_dims=field_dims, backbone=backbone, dipole_dim=32)
        x_q = {k: torch.randn(B, d) for k, d in field_dims.items()}
        x_k = {k: torch.randn(N_k, d) for k, d in field_dims.items()}
        Yc_k = torch.randn(N_k, n_genes)
        delta, P_stack, lv, gamma = model(x_q, x_k, Yc_k, mask_self=True)
        assert delta.shape == (B, n_genes) and P_stack.shape == (3, B, n_genes) and lv.shape == (B, n_genes)
        assert abs(float(gamma.sum().item()) - 1.0) < 1e-5 and torch.isfinite(delta).all()


def test_aop_ising_spectral_radius_and_resolvent():
    """Theorem 8: O(M^3) precision-matrix J_AOP satisfies rho(J) < 1 and solves stably."""
    rng = np.random.default_rng(7)
    G = 40
    syms = [f"RPL{i}" for i in range(6)] + [f"G{i}" for i in range(G - 6)]
    ctrl_corr = np.corrcoef(rng.normal(size=(G, 80)))
    M, _, n_named = build_control_aop_basis(syms, ctrl_corr, n_modules=8, seed=7)
    assert M.shape[0] == G and n_named >= 1 and np.all((M > 0).sum(axis=1) <= 1)

    y_tr = rng.normal(size=(60, G)).astype(np.float32)
    J = fit_connected_aop_propagator(y_tr @ M, ridge=0.35, max_rho=0.85)
    assert float(np.max(np.abs(np.linalg.eigvals(J)))) <= 0.85 + 1e-4
    assert np.allclose(np.diag(J), 0.0)

    h = rng.normal(size=(10, M.shape[1])).astype(np.float32)
    assert solve_ising_resolvent(h, J, chi=0.5).shape == h.shape
    try:
        solve_ising_resolvent(h, np.eye(M.shape[1]) * 2.0, chi=0.6)
        assert False, "Expected ValueError for non-contractive resolvent"
    except ValueError:
        pass


def test_spectral_rkhs_exact_loo_and_zero_shift_gp_var():
    """Exact-LOO Spectral RKHS produces finite predictions and GP variance in [0, 1]."""
    rng = np.random.default_rng(3)
    N, D, G = 60, 16, 24
    X = rng.normal(size=(N, D)).astype(np.float32)
    tr = np.arange(45)
    Ka, Kt = make_psd_kernels(X, tr)["poly3"]
    za, zl, gva, gvl, lams = spectral_rkhs_exact_loo(Ka, Kt, rng.normal(size=(len(tr), G)), device="cpu")
    assert za.shape == (N, G) and zl.shape == (len(tr), G) and len(lams) >= 1
    assert np.all((gva >= -1e-5) & (gva <= 1.0 + 1e-5)) and np.all((gvl >= -1e-5) & (gvl <= 1.0 + 1e-5))


def test_theorem3_outer_gate_guards_and_calibration():
    """Theorem 3 Outer Gate rejects null/degenerate inputs and promotes genuine gains."""
    assert not certify_outer_gate(np.array([0.2]), np.array([0.5]))["promoted"]
    rng = np.random.default_rng(11)
    base = rng.normal(0.3, 0.05, size=100)
    assert not certify_outer_gate(base, base + rng.normal(0.0, 0.001, size=100))["promoted"]
    assert certify_outer_gate(base, base + 0.04)["promoted"]


def test_smooth_meta_rsi_and_metrics_edge_cases():
    """Smooth Meta-RSI returns simplex weights; vectorized metrics & ParetoSlider work cleanly."""
    rng = np.random.default_rng(5)
    P_in = rng.normal(size=(3, 18, 20)).astype(np.float32)
    D_in = rng.normal(size=(18, 20)).astype(np.float32)
    y_in = (0.6 * P_in[0] + 0.4 * P_in[1] + 0.1 * D_in).astype(np.float32)
    g, d = fit_meta_rsi_smooth(P_in, D_in, y_in, steps=40)
    assert abs(float(g.sum()) - 1.0) < 1e-5 and 0.0 <= d <= 0.35

    m = per_target_metrics(y_in, y_in, cis=np.arange(18))
    assert np.allclose(m[:, 0], 1.0, atol=1e-5)
    assert np.all(compute_pds(y_in, y_in, cis=np.arange(18)) > 0.99)
    # Single-gene masked edge case produces finite PDS (no NaN)
    assert np.isfinite(compute_pds(y_in[:, :1], y_in[:, :1], cis=np.zeros(18, dtype=int))).all()

    slider = ParetoSlider(mu_y=np.zeros(20), delta_prec=y_in, delta_neu=y_in * 1.1, conf=np.full(18, 0.5))
    assert np.allclose(slider(0.0), y_in) and slider(1.0).shape == y_in.shape

    dial = GeometricParetoDial.from_loo(
        mu_y=np.zeros(20), U_Y=np.eye(20), Z_all=y_in, Z_loo=y_in * 0.6, Z_tr=y_in,
        gpv_all=np.full(18, 0.2), tr=np.arange(18),
    )
    assert np.allclose(dial(0.0), y_in) and np.linalg.norm(dial(1.0)) > np.linalg.norm(dial(0.0))


def test_fullcov_bimodal_scgen_and_edistance():
    """Full-covariance bimodal SCGen produces SPD covariance and finite E-distance/MMD^2."""
    rng = np.random.default_rng(19)
    D = 12
    A = rng.normal(size=(D, D))
    ctrl_cov = (A @ A.T) / D + 0.1 * np.eye(D)
    d_cov = 0.05 * rng.normal(size=(D, D))
    cells, C_spd = sample_fullcov_bimodal_cells(
        rng.normal(size=D), ctrl_cov, 0.5 * (d_cov + d_cov.T), bimodality_score=0.55, skew_pc1=0.6, n_cells=80, rng=rng
    )
    assert cells.shape == (80, D) and np.isfinite(cells).all()
    assert float(np.min(np.linalg.eigvalsh(C_spd))) > 0.0
    ed, mmd = energy_distance_and_mmd(cells, cells + rng.normal(0, 0.05, size=cells.shape))
    assert ed >= 0.0 and mmd >= 0.0


if __name__ == "__main__":
    for fn in (
        test_exact_givens_larmor_norm_conservation,
        test_all_four_backbones_forward_and_dynamic_genes,
        test_aop_ising_spectral_radius_and_resolvent,
        test_spectral_rkhs_exact_loo_and_zero_shift_gp_var,
        test_theorem3_outer_gate_guards_and_calibration,
        test_smooth_meta_rsi_and_metrics_edge_cases,
        test_fullcov_bimodal_scgen_and_edistance,
    ):
        fn()
    print("ALL 7 MAGAOP-CELL UNIT TEST SUITES PASSED!")
