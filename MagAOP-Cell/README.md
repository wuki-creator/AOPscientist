# MagAOP-Cell (v2.5)

**Zero-Leakage AOP-Ising Cascade Fields, Signed Magnetic-Dipole Physics, Spectral Multi-Kernel RKHS, Full-Covariance Single-Cell Generation (`SCGen`), and Formally Certified RSI**

[Read the Full Manuscript (with Figures 1–9)](paper/MagAOP_Cell_Manuscript.md) · [Lean 4 Formal Proofs](proofs/CRD_RSI_Theorems.lean) · [Archived 5-Seed Benchmark Results](results/)

Part of [AOPscientist](https://github.com/wuki-creator/AOPscientist). All mathematical guarantees are machine-checked in **Lean 4.37.0-rc2 + Mathlib** (17 new theorems in [`proofs/CRD_RSI_Theorems.lean`](proofs/CRD_RSI_Theorems.lean), complementing the 20 theorems in [`../research/AOP/RSI形式验证/RiskEvidence.lean`](../research/AOP/RSI%E5%BD%A2%E5%BC%8F%E9%AA%8C%E8%AF%81/RiskEvidence.lean) for 37 total verified theorems).

---

## Key Verified Results (Replogle K562: 310,385 Cells, 1,835 Perturbations, 367 Cryptographically Sealed Targets, 5 Seeds)

| Model / Operating Regime | AOP & RSI | $\Delta\text{PCC} \uparrow$ | MAE $\downarrow$ | Top-50 Jaccard $\uparrow$ | VCC PDS $\uparrow$ | 10-Batch OOD $\Delta\text{PCC} \uparrow$ | Single-Cell $W_2^2 \downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Orig PerturbVAE` (S0) | No | 0.2326 | 0.0801 | 0.1190 | 0.5311 | 0.1609 | 0.01615 |
| `V3_GEARS_GNN` (Vanilla) | No | 0.2638 | 0.0789 | 0.1310 | 0.5725 | 0.1904 | — |
| `V4_Perturb_Transf` (Vanilla) | No | 0.2847 | 0.0755 | 0.1316 | 0.5042 | 0.1968 | — |
| `V5_FlowPerturb_ODE` (Vanilla) | No | 0.3265 | 0.0725 | 0.1532 | 0.5333 | 0.2261 | — |
| `V2_CPA_AE` (Vanilla) | No | 0.3305 | 0.0730 | 0.1625 | 0.5632 | 0.2343 | — |
| `V1_Linear_BioGraph` (*Nat. Methods* '25) | No | 0.3320 | 0.0719 | 0.1629 | 0.5503 | 0.2328 | — |
| `MagAOP-Cell v1` (E2E, 355k) | MagAOP | 0.3251 ± 0.0027 | 0.0740 | 0.1734 | 0.5992 ± 0.0061 | 0.2316 | 0.01358 |
| `MagAOP-Cell v1` (Meta-RSI) | **Yes** | 0.3463 ± 0.0024 | 0.0715 | 0.1712 | 0.5689 ± 0.0017 | 0.2433 | **0.01305** |
| `MagAOP-FlowODE v1` (Backbone Swap) | **Yes** | 0.3468 | 0.0712 | 0.1719 | 0.5682 | 0.2435 | — |
| **`MagAOP-Cell v2` (Precision, K562-only)** | **Yes** | 0.3491 ± 0.0017 | 0.0708 | 0.1736 | 0.5703 ± 0.0026 | 0.2475\* | 0.01307 |
| **`MagAOP-Cell v2` (Pareto, K562-only)** | **Yes** | 0.3469 ± 0.0024 | 0.0711 | 0.1760 | 0.5914 ± 0.0025 | 0.2485\* | 0.01309 |
| **`MagAOP-Cell v2.5` (Single Model, $\tau=0.00$)** | **Yes** | **0.3572 ± 0.0028** | **0.0706** | 0.1771 | 0.5795 ± 0.0030 | **0.2524\*** | **0.01292** |
| **`MagAOP-Cell v2.5` (Single Model, $\tau=0.65$)** | **Yes** | 0.3519 ± 0.0037 | 0.0712 | **0.1795** | **0.6054 ± 0.0041** | 0.2497\* | 0.01293 |
| **`MagAOP-Cell v2.5` (Single Model, $\tau=1.00$)** | **Yes** | 0.3410 ± 0.0044 | 0.0729 | 0.1782 | **0.6222 ± 0.0051** | 0.2429\* | — |

\* `v2` and `v2.5` OOD use a **strict 38-batch control-only** protocol (zero OOD-batch control cells). `v2.5` additionally fuses a zero-leakage unperturbed HepG2 DMSO control atlas + static MSigDB Hallmarks and exposes a single-model continuous Pareto slider $\tau \in [0, 1]$ (`predict_at_tau`) plus full-covariance/bimodal single-cell generation (`magaop_cell/scgen.py`), validated across HepG2 small-molecule drugs (`exp18`, Leave-One-Drug-Out `dPCC=0.7274`, `PDS=0.8571`), 5,000-gene scaling (`exp19`, `6.0 s`/seed, $p=2.67\times 10^{-6}$), and real single-cell E-distance (`exp21`, off-diagonal covariance PCC `0.275`, skewness PCC `0.719`).

---

## Architecture & What Changed in v2.0

1. **Multi-Scale Strictly Control-Only Biological Fields (`scripts/prepare_k562.py`)**:
   - Within-batch-only and within-batch+technical-covariate residualized full 8,563-gene control manifolds.
   - Multi-scale neighborhood diffusion ($k=12$ protein-complex, $k=25$ module, $k=45$ pathway) + exact strictly-PSD Personalized PageRank (PPR) and full-8,563-gene correlation-of-correlations Gram kernels.
   - Clean, non-overlapping 32-module control-only AOP-Ising v2 basis (`magaop_cell/aop_ising.py`) with exact hat-matrix LOO MIE calibration and dual-scale resolvents $(I - \chi J_{\text{AOP}})^{-1}$ ($\chi \in \{0.25, 0.60\}$, $\rho(J_{\text{AOP}}) \le 0.85$).
2. **Zero-Overfit 6-Band Spectral Multi-Kernel RKHS + 5-Fold Cross-Fitted Neural `MagAOPCell` (`magaop_cell/model.py`)**:
   - Eliminates Deep Kernel Learning LOO memorization via closed-form exact-LOO 6-band spectral multi-kernel RKHS spanning pathway to tight protein-complex scales (`poly3`, signed cubic $C^{\circ 3}$, RBF $\gamma \in \{2,5,9,15\}$, exact PPR Grams).
   - Unified `MagAOPCell` supporting all four plug-and-play backbones (`vae`, inductive `gnn`, `transformer`, `flow_ode`), **exact 2D Givens Larmor rotation** (strict norm conservation $< 1.2 \times 10^{-7}$, Theorem 9c), damped asymmetric dipole attention, and prior-supervised heteroscedastic single-cell dispersion head (Theorem 4).
3. **Target- & Band-Adaptive Curie-Weiss Susceptibility Gate + Certified Connected Co-RSI v2 (`magaop_cell/rsi.py`, `magaop_cell/trainer.py`)**:
   - Breaks the Amplitude Collapse trade-off via exact zero-shift GP epistemic precision gating + bounded pairwise L1-PDS loss (`+0.0224` PDS, $p = 1.84 \times 10^{-7}$, while improving $\Delta\text{PCC}$, MAE, Top-50 Jaccard, and strict 38-batch OOD simultaneously).
   - Theorem 3 Outer Certification Gate ($K=1, \alpha=0.05$) enforces $\text{FWER} \le 0.05$ and automatically abstains post-saturation.

---

## Quickstart & Verification

### 1. Verify Lean 4 Proof Receipt & Archived Results (Python stdlib only)
```bash
python verify_magaop.py
```

### 2. Install & Run Unit Tests + Synthetic CPU Smoke Test
```bash
pip install -e ".[dev]"
pytest -q tests/test_magaop_cell.py
python scripts/run_benchmark.py --synthetic --backbone vae --device cpu
```
All four backbones (`vae`, `gnn`, `transformer`, `flow_ode`) work out of the box via `--backbone`.

### 3. Reproduce Full Replogle K562 Benchmark
Download Replogle K562 Perturb-seq raw counts (`source.h5ad`, MD5 `d8cba17576d1a8afc0f7d71b79cad0f7`), build the control-only caches, and run:
```bash
python scripts/prepare_k562.py --h5ad /path/to/source.h5ad --out-dir ./data_k562
python scripts/run_benchmark.py --data-dir ./data_k562 --backbone vae --seed 0
```

## License
MIT License — see [`LICENSE`](LICENSE).
