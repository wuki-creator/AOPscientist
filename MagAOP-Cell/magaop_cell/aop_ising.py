"""Zero-leakage Adverse Outcome Pathway (AOP) Ising cascade field construction.

All module definitions are strictly control-only (non-overlapping genes, zero perturbation
leakage), and every cross-KE propagator J_AOP is fitted exclusively on training split `tr`
with spectral radius strictly below 1 (Theorem 8 contraction).
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import SpectralClustering

# (name, prefixes, exact_symbols, excluded_symbols)
_KE_RULES: tuple[tuple[str, tuple[str, ...], frozenset[str], frozenset[str]], ...] = (
    ("KE01_CytoRibo", ("RPL", "RPS"), frozenset(), frozenset({"RPLP0P6"})),
    ("KE02_MitoRibo", ("MRPL", "MRPS"), frozenset(), frozenset()),
    ("KE03_OXPHOS", ("MT-", "NDUF", "COX", "ATP5", "UQCR", "SDH", "CYC"), frozenset(), frozenset({"COX20"})),
    ("KE04_Glycolysis", (), frozenset({"LDHA", "PGK1", "PKM", "ENO1", "GAPDH", "TPI1", "ALDOA", "PFKP", "HK2", "SLC2A1", "PGAM1", "GPI"}), frozenset()),
    ("KE05_Proteasome", ("PSM", "UBB", "UBC", "UBE2", "SQSTM1"), frozenset(), frozenset()),
    ("KE06_ER_UPR", (), frozenset({"HSPA5", "DDIT3", "XBP1", "HERPUD1", "PDIA4", "PDIA6", "PDIA3", "CALR", "CANX", "HSP90B1", "MANF", "HYOU1", "ERP44", "SSR2", "SEC61G", "DNAJB9"}), frozenset()),
    ("KE07_HeatShock", ("HSPA1", "HSPB", "HSPH", "HSPE", "HSPD", "DNAJA", "DNAJB1", "BAG3"), frozenset({"HSP90AA1", "HSP90AB1", "HSPA8", "HSPA6", "STIP1"}), frozenset()),
    ("KE08_ATF4_ISR", (), frozenset({"ATF4", "ATF3", "ASNS", "TRIB3", "SLC7A11", "SLC3A2", "GDF15", "CHAC1", "SESN2", "MTHFD2", "PSAT1", "PHGDH", "SHMT2", "CEBPB", "CARS1", "GARS1", "VARS1", "YARS1", "EIF4EBP1"}), frozenset()),
    ("KE09_OxStress_AP1", (), frozenset({"HMOX1", "NQO1", "GCLM", "GCLC", "TXNRD1", "FTL", "FTH1", "PRDX1", "SOD1", "SOD2", "FOS", "JUN", "JUNB", "JUND", "EGR1", "IER2", "DUSP1"}), frozenset()),
    ("KE10_CellCycle_S", (), frozenset({"PCNA", "MCM2", "MCM3", "MCM4", "MCM5", "MCM6", "MCM7", "TYMS", "RRM1", "RRM2", "DUT", "UNG", "RFC4", "GINS2", "CLSPN", "FEN1", "HELLS", "GMNN", "DHFR", "TK1", "DTYMK"}), frozenset()),
    ("KE11_CellCycle_G2M", (), frozenset({"MKI67", "TOP2A", "CDK1", "CCNB1", "CCNB2", "CCNA2", "UBE2C", "BIRC5", "AURKA", "AURKB", "PLK1", "CENPF", "CENPA", "TPX2", "NUSAP1", "PTTG1", "HMGB2", "SMC4", "KPNA2", "TUBA1B", "TUBB", "TUBB4B", "CKS1B", "CKS2", "CDC20"}), frozenset()),
    ("KE12_Erythroid_Globin", ("HBG", "HBA", "HBB", "HBZ", "HBE"), frozenset({"ALAS2", "GYPA", "GYPB", "KLF1", "GATA1", "TAL1", "SLC25A37", "FECH", "HMBS", "CA1", "CA2", "RHAG", "ANK1", "SPTA1", "EPB42", "BLVRB", "PRDX2"}), frozenset()),
    ("KE13_Splice_RNA_IFN", ("SRSF", "HNRNP", "SNR", "SF3", "U2AF", "DDX", "ISG", "IFIT", "IFI", "MX", "OAS", "STAT1"), frozenset({"MALAT1", "NEAT1", "NPM1", "NCL", "FBL", "NOP56", "NOP58", "B2M", "HLA-A", "HLA-B", "HLA-C"}), frozenset()),
)


def rms_standardize(X: np.ndarray, tr: np.ndarray, dtype=np.float32) -> np.ndarray:
    """Train-only centering and global RMS scaling (strictly variance-preserving)."""
    mu = X[tr].mean(axis=0, keepdims=True)
    Xc = X - mu
    rms = float(np.sqrt(np.mean(Xc[tr] ** 2))) + 1e-6
    return (Xc / rms).astype(dtype)


def build_control_aop_basis(
    gene_symbols: list[str] | np.ndarray,
    ctrl_corr: np.ndarray,
    n_modules: int = 32,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build strictly non-overlapping control-only AOP module basis M of shape (G, M)."""
    syms = [str(s) for s in gene_symbols]
    G = len(syms)
    assigned: set[int] = set()
    ke_names: list[str] = []
    ke_lists: list[list[int]] = []

    for name, prefixes, exact, excl in _KE_RULES:
        idx = [
            i for i, s in enumerate(syms)
            if i not in assigned and s not in excl and (s in exact or (prefixes and s.startswith(prefixes)))
        ]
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
        labels = (
            np.arange(len(rem)) % n_spec
            if n_spec == 1 or len(rem) <= n_spec
            else SpectralClustering(
                n_clusters=n_spec, affinity="precomputed", random_state=seed, assign_labels="kmeans"
            ).fit_predict(aff)
        )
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
    """Fit M x M cross-KE propagator J strictly on `tr` in O(M^3) via exact precision inversion."""
    N, M = ke_tr.shape
    if M <= 1:
        return np.zeros((M, M), dtype=np.float32)
    Z = ke_tr - ke_tr.mean(axis=0, keepdims=True)
    Zn = (Z / np.maximum(Z.std(axis=0, keepdims=True), 1e-5)).astype(np.float64)
    G = (Zn.T @ Zn) / max(float(N), 1.0)
    # Block-inverse identity: A_{-m,-m}(-P_{-m,m}/P_{m,m}) = G_{-m,m} for A = G + ridge*I, P = A^{-1}
    P = np.linalg.inv(G + ridge * np.eye(M, dtype=np.float64))
    J = -P / np.diag(P)[:, None]
    np.fill_diagonal(J, 0.0)
    rho = float(np.max(np.abs(np.linalg.eigvals(J))))
    if rho > max_rho:
        J *= max_rho / rho
    return J.astype(np.float32)


def solve_ising_resolvent(h: np.ndarray, J_aop: np.ndarray, chi: float = 0.25) -> np.ndarray:
    """Solve (I - chi J_AOP) m = h stably with spectral contraction guard (Theorem 8)."""
    J64 = np.asarray(J_aop, dtype=np.float64)
    rho = float(np.max(np.abs(np.linalg.eigvals(J64)))) if J64.size else 0.0
    if chi * rho >= 0.99:
        raise ValueError(f"Non-contractive AOP-Ising resolvent: chi*rho(J)={chi*rho:.4f} >= 0.99")
    A = np.eye(J64.shape[0], dtype=np.float64) - chi * J64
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
    """Build strictly zero-leakage dual-scale AOP-Ising v2 input cascade field via exact hat-LOO."""
    M = M_aop.shape[1]
    ke_tr = (y_tr @ M_aop).astype(np.float64)
    ke_c = ke_tr - ke_tr.mean(axis=0, keepdims=True)
    J_aop = fit_connected_aop_propagator(ke_tr, ridge=0.35, max_rho=0.85)

    X_all = rms_standardize(mie_ctrl, tr, dtype=np.float64)
    X_tr = X_all[tr]
    A = X_tr.T @ X_tr + ridge_cal * np.eye(X_tr.shape[1])
    h0_all = X_all @ np.linalg.solve(A, X_tr.T @ ke_c)

    # Exact hat-matrix LOO on tr (zero self-target memorization)
    hat = np.sum(X_tr * np.linalg.solve(A, X_tr.T).T, axis=1)
    h0_all[tr] = (h0_all[tr] - hat[:, None] * ke_c) / np.maximum(1.0 - hat, 1e-3)[:, None]

    return (
        np.concatenate(
            [
                mie_ctrl.astype(np.float32),
                solve_ising_resolvent(mie_ctrl[:, :M], J_aop, chi=chi_short),
                solve_ising_resolvent(h0_all, J_aop, chi=chi_short),
                solve_ising_resolvent(h0_all, J_aop, chi=chi_long),
            ],
            axis=1,
        ),
        J_aop,
    )


def expand_aop_ke_subspace(M_aop: np.ndarray, res_oof: np.ndarray, n_new: int = 12) -> np.ndarray:
    """Expand AOP KE basis with orthogonal residual SVD modes (Theorem 6b)."""
    M64 = np.asarray(M_aop, dtype=np.float64)
    Q_m, _ = np.linalg.qr(M64)
    _, _, Vt = np.linalg.svd(res_oof - (res_oof @ Q_m) @ Q_m.T, full_matrices=False)
    return np.concatenate([M64, Vt[: min(n_new, Vt.shape[0])].T], axis=1).astype(np.float32)
