# MagAOP-Cell

See the [control and ontology benchmark](CONTROL.md) for a CPU model, batch-restricted preprocessing and matched baseline comparisons. The v2.5 release below is retained for historical replication. Its batch holdout used a readout panel selected using controls across all batches. Its HepG2 experiment supplied part of the treated expression profile as input.

## Historical v2.5 release

**Physics-informed, zero-leakage virtual cell for unseen genetic and chemical perturbations — uniting control-only AOP-Ising cascade fields, exact Givens-Larmor dipole physics, full-covariance single-cell generation (`SCGen`), and Lean 4-certified RSI.**

[Manuscript (PDF)](paper/MagAOP_Cell_Manuscript.pdf) · [Slides (14-Slide PPTX)](paper/MagAOP_Cell_Advisor_Presentation.pptx) · [Markdown (Scheme 1 + Figs 1–9)](paper/MagAOP_Cell_Manuscript.md) · [Lean 4 Proofs (37 Theorems)](proofs/) · [Benchmark Receipts](results/) · [AOPscientist Root](../README.md)

---

## Core Idea in 10 Seconds

```text
Control-Only Atlas (K562 Controls + Unperturbed HepG2 DMSO + Static MSigDB)
  ├─► AOP-Ising Cascade Prior:  (I - χ J_AOP)⁻¹ h_MIE    [32 control-only KEs, ρ(J) ≤ 0.85, O(M³)]
  ├─► Spectral Multi-Kernel:    6-band exact-LOO RKHS     [protein complex → pathway, zero LOO leak]
  └─► Signed Magnetic Dipole:   exact 2D Givens Larmor    [pluggable: VAE / GNN / Transformer / Flow-ODE]
        │
        ▼
Single Model `predict_at_tau(τ ∈ [0, 1])` / Zero-Knob `GeometricParetoDial`
  ├─► Continuous Precision ↔ PDS Frontier + SCGen Full-Covariance Single Cells
  └─► Certified Co-RSI Gate (Lean 4 Theorem 3: FWER ≤ 0.05, auto-abstains post-saturation)
```

![MagAOP-Cell End-to-End Pipeline, Zero-Leakage Physics & Certified RSI Flowchart](paper/figures/scheme1_workflow_flowchart.png)
*End-to-end 4-stage pipeline (`Scheme 1`): control-only AOP-Ising cascade priors (Stage 1), signed Givens-Larmor dipoles & continuous `τ ∈ [0, 1]` geometric dial (Stage 2), Inner-Select / Outer-Certify RSI backed by 37 Lean 4 theorems (Stage 3), and record benchmarks, 367-gene screens & live-PubMed triage (Stage 4).*

---

## Master Benchmark (Replogle K562: 310,385 Cells, 1,835 Perturbations, 367 Sealed Targets, 5 Seeds)

| Architecture / Regime | AOP+RSI | $\Delta\text{PCC} \uparrow$ | MAE $\downarrow$ | Top-50 Jacc $\uparrow$ | VCC PDS $\uparrow$ | 10-Batch OOD $\uparrow$ | $W_2^2 \downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Orig PerturbVAE` (`S0`) | No | 0.2326 | 0.0801 | 0.1190 | 0.5311 | 0.1609 | 0.01615 |
| `GEARS-GNN` / `Transformer` (Vanilla) | No | 0.2638 / 0.2847 | 0.0789 / 0.0755 | 0.1310 / 0.1316 | 0.5725 / 0.5042 | 0.1904 / 0.1968 | — |
| `FlowPerturb-ODE` / `CPA-AE` (Vanilla) | No | 0.3265 / 0.3305 | 0.0725 / 0.0730 | 0.1532 / 0.1625 | 0.5333 / 0.5632 | 0.2261 / 0.2343 | — |
| `Linear-BioGraph` (*Nat. Methods* '25) | No | 0.3320 | 0.0719 | 0.1629 | 0.5503 | 0.2328 | — |
| `MagAOP-Cell v1` (Meta-RSI / FlowODE) | v1 | 0.3463 / 0.3468 | 0.0715 / 0.0712 | 0.1712 / 0.1719 | 0.5689 / 0.5682 | 0.2433 / 0.2435 | 0.01305 |
| `MagAOP-Cell v2` (Precision / Pareto, K562-only) | v2 | 0.3491 / 0.3469 | 0.0708 / 0.0711 | 0.1736 / 0.1760 | 0.5703 / 0.5914 | 0.2475 / 0.2485\* | 0.01307 |
| **`MagAOP-Cell v2.5 Lite`** (7-View Closed-Form, `5.6 s`/seed) | **Lite** | 0.3556 / 0.3420 | 0.0706 / 0.0739 | 0.1751 / 0.1755 | 0.5763 / 0.6110 | 0.2511 / 0.2457\* | **0.01290** |
| **`MagAOP-Cell v2.5`** (Single Model, $\tau = 0.00$) | **v2.5** | **0.3572 ± 0.0028** | **0.0706** | 0.1771 | 0.5795 ± 0.0030 | **0.2524\*** | 0.01292 |
| **`MagAOP-Cell v2.5`** (Single Model, $\tau = 0.65$ / $1.00$) | **v2.5** | 0.3519 / 0.3410 | 0.0712 / 0.0729 | **0.1795** / 0.1782 | 0.6054 / **0.6222** | 0.2497 / 0.2429\* | 0.01293 |

\*Strict 38-batch control-only OOD (zero OOD-batch control cells).

### Beyond K562 512-Gene CRISPRi
- **Cross-Cell-Line Drug Transfer (`exp18`, `TP53`-intact HepG2, 34 drugs / 43 conditions):** Leave-One-Drug-Out `ΔPCC = 0.7274`, `PDS = 0.8571` ($p = 3.12 \times 10^{-11}$ vs. Ridge); `74.5%` zero-shot K562 KER sign conservation ($n=216$).
- **5,000-Gene Genome Scaling (`exp19`):** Flat `6.0 s`/seed runtime; `+0.0153 ΔPCC` ($p = 2.67 \times 10^{-6}$) and `+0.0250 PDS` ($p = 6.65 \times 10^{-18}$) over `Linear-BioGraph`.
- **Full-Covariance & Bimodal Single-Cell Generation (`SCGen`, `exp21`):** Off-diagonal covariance PCC `0.275` (`16.9×` static controls), skewness shift PCC `0.719`, real single-cell E-distance $p = 8.15 \times 10^{-4}$.

---

## Quickstart & Verification

```bash
# 1. Verify Lean 4 proof receipts (37 theorems: 17 + 20), 17 archived JSONs, and manuscript PDF + 10 PNGs + PPTX (stdlib only)
python verify_magaop.py

# 2. Install, run all 7 CPU unit test suites, and run synthetic end-to-end smoke test
pip install -e ".[dev]"
pytest -q tests/test_magaop_cell.py
python scripts/run_benchmark.py --synthetic --backbone vae --device cpu   # or gnn | transformer | flow_ode

# 3. Reproduce full Replogle K562 benchmark (raw source.h5ad MD5: d8cba17576d1a8afc0f7d71b79cad0f7)
python scripts/prepare_k562.py --h5ad /path/to/source.h5ad --out-dir ./data_k562
python scripts/run_benchmark.py --data-dir ./data_k562 --backbone vae --seed 0
```

**Minimal Python API:**
```python
from magaop_cell import fit_magaop_v2, GeometricParetoDial, sample_fullcov_bimodal_cells
out = fit_magaop_v2(rkhs_specs, neural_fields, coreg_list, M_aop, mie_ctrl, y, y_lv, cis, tr, inner, outer)
pred_balanced = out["predict_at_tau"](0.65)   # Continuous Pareto slider, zero retraining!
```

---

## Repository Map

| Path | Role |
| :--- | :--- |
| `magaop_cell/` | Compact core library: `aop_ising.py`, `model.py`, `trainer.py` (`ParetoSlider`, `GeometricParetoDial`), `scgen.py`, `rsi.py`, `losses.py`, `metrics.py` |
| `proofs/` | Machine-checked Lean 4.37.0-rc2 proofs (`CRD_RSI_Theorems.lean`, 17 theorems + `RiskEvidence.lean`, 20 theorems = 37 total) & SHA-256 receipts |
| `results/` | Archived 5-seed benchmark JSON receipts (`exp7`–`exp24b`) |
| `paper/` | Self-contained manuscript (`MagAOP_Cell_Manuscript.pdf`, `MagAOP_Cell_Manuscript.md`), advisor slides (`MagAOP_Cell_Advisor_Presentation.pptx`), & publication figures (`scheme1`, `fig1`–`fig9`) |
| `scripts/` | `prepare_k562.py` (strictly control-only feature builder) & `run_benchmark.py` (CLI runner) |
| `verify_magaop.py` | Zero-dependency stdlib verifier for proofs, cross-domain JSON invariants, and figures |

## License
MIT License — see [`LICENSE`](LICENSE).
