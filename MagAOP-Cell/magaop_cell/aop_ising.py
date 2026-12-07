"""Zero-leakage Adverse Outcome Pathway (AOP) Ising cascade field construction.

All module definitions are strictly control-only (zero duplicate genes, zero perturbation
leakage in module clustering), and all cross-KE propagators J_AOP are fitted exclusively
on the training split `tr` with spectral radius strictly below 1 (Theorem 8 contraction).
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import SpectralClustering


def build_control_aop_basis(
    gene_symbols: list[str] | np.ndarray,
    ctrl_corr: np.ndarray,
    n_modules: int = 32,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build strictly non-overlapping control-only AOP module basis M of shape (G, M).

    Combines biologically pure named Key Events (KEs) with spectral clusters built
    exclusively from the unperturbed control gene-gene correlation matrix `ctrl_corr`.
    """
    syms = [str(s) for s in gene_symbols]
    G = len(syms)
    named_specs = [
        ("KE01_CytoRibo", lambda s: s.startswith(("RPL", "RPS")) and not s.startswith(("MRPL", "MRPS")) and s != "RPLP0P6"),
        ("KE02_MitoRibo", lambda s: s.startswith(("MRPL", "MRPS"))),
        ("KE03_OXPHOS", lambda s: s.startswith(("MT-", "NDUF", "COX", "ATP5", "UQCR", "SDH", "CYC")) and s != "COX20"),
        ("KE04_Glycolysis", lambda s: s in {"LDHA", "PGK1", "PKM", "ENO1", "GAPDH", "TPI1", "ALDOA", "PFKP", "HK2", "SLC2A1", "PGAM1", "GPI"}),
        ("KE05_Proteasome", lambda s: s.startswith(("PSM", "UBB", "UBC", "UBE2", "SQSTM1"))),
        ("KE06_ER_UPR", lambda s: s in {"HSPA5", "DDIT3", "XBP1", "HERPUD1", "PDIA4", "PDIA6", "PDIA3", "CALR", "CANX", "HSP90B1", "MANF", "HYOU1", "ERP44", "SSR2", "SEC61G", "DNAJB9"}),
        ("KE07_HeatShock", lambda s: s.startswith(("HSPA1", "HSPB", "HSPH", "HSPE", "HSPD", "DNAJA", "DNAJB1", "BAG3")) or s in {"HSP90AA1", "HSP90AB1", "HSPA8", "HSPA6", "STIP1"}),
        ("KE08_ATF4_ISR", lambda s: s in {"ATF4", "ATF3", "ASNS", "TRIB3", "SLC7A11", "SLC3A2", "GDF15", "CHAC1", "SESN2", "MTHFD2", "PSAT1", "PHGDH", "SHMT2", "CEBPB", "CARS1", "GARS1", "VARS1", "YARS1", "EIF4EBP1"}),
        ("KE09_OxStress_AP1", lambda s: s in {"HMOX1", "NQO1", "GCLM", "GCLC", "TXNRD1", "FTL", "FTH1", "PRDX1", "SOD1", "SOD2", "FOS", "JUN", "JUNB", "JUND", "EGR1", "IER2", "DUSP1"}),
        ("KE10_CellCycle_S", lambda s: s in {"PCNA", "MCM2", "MCM3", "MCM4", "MCM5", "MCM6", "MCM7", "TYMS", "RRM1", "RRM2", "DUT", "UNG", "RFC4", "GINS2", "CLSPN", "FEN1", "HELLS", "GMNN", "DHFR", "TK1", "DTYMK"}),
        ("KE11_CellCycle_G2M", lambda s: s in {"MKI67", "TOP2A", "CDK1", "CCNB1", "CCNB2", "CCNA2", "UBE2C", "BIRC5", "AURKA", "AURKB", "PLK1", "CENPF", "CENPA", "TPX2", "NUSAP1", "PTTG1", "HMGB2", "SMC4", "KPNA2", "TUBA1B", "TUBB", "TUBB4B", "CKS1B", "CKS2", "CDC20"}),
        ("KE12_Erythroid_Globin", lambda s: s.startswith(("HBG", "HBA", "HBB", "HBZ", "HBE")) or s in {"ALAS2", "GYPA", "GYPB", "KLF1", "GATA1", "TAL1", "SLC25A37", "FECH", "HMBS", "CA1", "CA2", "RHAG", "ANK1", "SPTA1", "EPB42", "BLVRB", "PRDX2"}),
        ("KE13_Splice_RNA_IFN", lambda s: s.startswith(("SRSF", "HNRNP", "SNR", "SF3", "U2AF", "DDX", "ISG", "IFIT", "IFI", "MX", "OAS", "STAT1")) or s in {"MALAT1", "NEAT1", "NPM1", "NCL", "FBL", "NOP56", "NOP58", "B2M", "HLA-A", "HLA-B", "HLA-C"}),
    ]

    assigned: set[int] = set()
    ke_names: list[str] = []
    ke_lists: list[list[int]] = []
    for name, fn in named_specs:
        idx = [i for i, s in enumerate(syms) if (i not in assigned) and fn(s)]
        if len(idx) >= 3:
            ke_names.append(name)
            ke_lists.append(idx)
            assigned.update(idx)

    rem = [i for i in range(G) if i not in assigned]
    n_named = len(ke_names)
    n_spec = max(1, min(n_modules - n_named, len(rem)))
    if rem:
        aff = np.clip(ctrl_corr[np.ix_(rem, rem)], 0.0, 1.0)
        aff = 0.5 * (aff + aff.T) + 1e-3
        np.fill_diagonal(aff, 1.0)
        if n_spec == 1 or len(rem) <= n_spec:
            labels = np.arange(len(rem)) % n_spec
        else:
            labels = SpectralClustering(
                n_clusters=n_spec, affinity="precomputed", random_state=seed, assign_labels="kmeans"
            ).fit_predict(aff)
        for c in range(n_spec):
            idx = [rem[j] for j in range(len(rem)) if labels[j] == c]
            if idx:
                ke_names.append(f"CtrlMod_{c:02d}")
                ke_lists.append(idx)

    M = np.zeros((G, len(ke_names)), dtype=np.float32)
    for k, idx in enumerate(ke_lists):
        M[idx, k] = 1.0 / np.sqrt(len(idx))
    return M, np.array(ke_names), n_named


def fit_connected_aop_propagator(
    ke_tr: np.ndarray,
    ridge: float = 0.35,
    max_rho: float = 0.85,
) -> np.ndarray:
    """Fit full M x M asymmetric cross-KE propagator J strictly on training KE responses.

    Enforces zero diagonal and spectral radius rho(J) <= max_rho < 1 (Theorem 8).
    """
    N, M = ke_tr.shape
    Z = ke_tr - ke_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(Z.std(axis=0, keepdims=True), 1e-5)
    Zn = (Z / sd).astype(np.float64)
    G = (Zn.T @ Zn) / max(float(N), 1.0)
    J = np.zeros((M, M), dtype=np.float64)
    for m in range(M):
        idx = [j for j in range(M) if j != m]
        if not idx:
            continue
        w = np.linalg.solve(G[np.ix_(idx, idx)] + ridge * np.eye(len(idx)), G[idx, m])
        J[m, idx] = w
    eigvals = np.linalg.eigvals(J)
    rho = float(np.max(np.abs(eigvals))) if len(eigvals) > 0 else 0.0
    if rho > max_rho:
        J = J * (max_rho / rho)
    return J.astype(np.float32)


def solve_ising_resolvent(h: np.ndarray, J_aop: np.ndarray, chi: float = 0.25) -> np.ndarray:
    """Solve (I - chi J_AOP) m = h stably via np.linalg.solve with spectral check."""
    J64 = np.asarray(J_aop, dtype=np.float64)
    rho = float(np.max(np.abs(np.linalg.eigvals(J64)))) if J64.size else 0.0
    if chi * rho >= 0.99:
        raise ValueError(f"Non-contractive AOP-Ising resolvent: chi*rho(J)={chi*rho:.4f} >= 0.99")
    M = J64.shape[0]
    A = np.eye(M, dtype=np.float64) - chi * J64
    return np.linalg.solve(A, np.asarray(h, dtype=np.float64).T).T.astype(np.float32)


def build_aop_ising_v2_field(
    mie_ctrl: np.ndarray,
    y_tr: np.ndarray,
    tr: np.ndarray,
    M_aop: np.ndarray,
    ridge_cal: float = 14.0,
    chi_short: float = 0.25,
    chi_long: float = 0.60,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly zero-leakage dual-scale AOP-Ising v2 input cascade field.

    Uses exact hat-matrix LOO ridge calibration on `tr` so no training target sees
    its own perturbation response in `h0_all[tr]`, then propagates through dual-scale
    Ising resolvents (I - chi_short J)^(-1) and (I - chi_long J)^(-1).
    """
    M = M_aop.shape[1]
    ke_tr = (y_tr @ M_aop).astype(np.float64)
    ke_c = ke_tr - ke_tr.mean(axis=0, keepdims=True)
    J_aop = fit_connected_aop_propagator(ke_tr, ridge=0.35, max_rho=0.85)

    mu_m = mie_ctrl[tr].mean(axis=0, keepdims=True)
    rms_m = float(np.sqrt(np.mean((mie_ctrl[tr] - mu_m) ** 2))) + 1e-6
    X_all = ((mie_ctrl - mu_m) / rms_m).astype(np.float64)
    X_tr = X_all[tr]

    D_m = X_tr.shape[1]
    A = X_tr.T @ X_tr + ridge_cal * np.eye(D_m)
    W_cal = np.linalg.solve(A, X_tr.T @ ke_c)
    h0_all = X_all @ W_cal

    # Exact Hat-Matrix LOO on tr (zero self-target memorization)
    A_inv_Xt = np.linalg.solve(A, X_tr.T)
    hat_diag = np.sum(X_tr * A_inv_Xt.T, axis=1)
    h0_all[tr] = (h0_all[tr] - hat_diag[:, None] * ke_c) / np.maximum(1.0 - hat_diag, 1e-3)[:, None]

    m_raw_s = solve_ising_resolvent(mie_ctrl[:, :M], J_aop, chi=chi_short)
    m_cal_s = solve_ising_resolvent(h0_all, J_aop, chi=chi_short)
    m_cal_l = solve_ising_resolvent(h0_all, J_aop, chi=chi_long)
    field = np.concatenate([mie_ctrl.astype(np.float32), m_raw_s, m_cal_s, m_cal_l], axis=1)
    return field, J_aop


def expand_aop_ke_subspace(
    M_aop: np.ndarray,
    res_oof: np.ndarray,
    n_new: int = 12,
) -> np.ndarray:
    """Expand AOP KE basis with orthogonal residual SVD modes (Theorem 6b)."""
    M64 = np.asarray(M_aop, dtype=np.float64)
    Q_m, _ = np.linalg.qr(M64)
    res_orth = res_oof - (res_oof @ Q_m) @ Q_m.T
    _, _, Vt = np.linalg.svd(res_orth, full_matrices=False)
    k = min(n_new, Vt.shape[0])
    return np.concatenate([M64, Vt[:k].T], axis=1).astype(np.float32)
