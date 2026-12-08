"""MagAOP-Cell: Zero-Leakage AOP-Ising Fields, Signed Dipole Physics, and Certified RSI."""
from .aop_ising import (
    build_aop_ising_v2_field,
    build_control_aop_basis,
    expand_aop_ke_subspace,
    fit_connected_aop_propagator,
    rms_standardize,
    solve_ising_resolvent,
)
from .losses import exact_cis_full_dpcc_mae_loss, exact_cis_pairwise_l1_pds_loss
from .metrics import compute_pds, compute_w2_sq, hash_target_names, make_sealed_split, per_target_metrics
from .model import (
    DipoleFieldHead,
    ExactGivensLarmor,
    MagAOPCell,
    fit_spectral_rkhs_bank,
    make_psd_kernels,
    spectral_rkhs_exact_loo,
)
from .rsi import certify_outer_gate, fit_meta_rsi_smooth, run_certified_connected_co_rsi
from .scgen import energy_distance_and_mmd, project_spd, sample_fullcov_bimodal_cells
from .trainer import GeometricParetoDial, ParetoSlider, fit_curie_weiss_gate, fit_magaop_v2, train_5fold_neural_magaop

__version__ = "2.5.0"

__all__ = [
    "DipoleFieldHead", "ExactGivensLarmor", "GeometricParetoDial", "MagAOPCell", "ParetoSlider",
    "build_aop_ising_v2_field", "build_control_aop_basis", "certify_outer_gate",
    "compute_pds", "compute_w2_sq", "energy_distance_and_mmd",
    "exact_cis_full_dpcc_mae_loss", "exact_cis_pairwise_l1_pds_loss",
    "expand_aop_ke_subspace", "fit_connected_aop_propagator", "fit_curie_weiss_gate",
    "fit_magaop_v2", "fit_meta_rsi_smooth", "fit_spectral_rkhs_bank",
    "hash_target_names", "make_psd_kernels", "make_sealed_split", "per_target_metrics",
    "project_spd", "rms_standardize", "run_certified_connected_co_rsi",
    "sample_fullcov_bimodal_cells", "solve_ising_resolvent", "spectral_rkhs_exact_loo",
    "train_5fold_neural_magaop",
]
