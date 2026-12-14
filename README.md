# AOPscientist · MagAOP-Cell

## Predicting held-out CRISPRi responses

[Reproducible benchmark and CPU implementation](MagAOP-Cell/CONTROL.md) · [Model](MagAOP-Cell/magaop_cell/control_stack.py) · [Tests](MagAOP-Cell/tests/test_control_stack.py)

This branch adds a separate control and Gene Ontology kernel model. It evaluates target holdout, functional group holdout and batch shift, with feature-matched linear controls and paired uncertainty. Training batches determine the readout genes. The original v2.5 model files remain frozen.

## Historical v2.5 release

The claims, slides and numbers below describe the original experiments. Treat them as archival. The archive verifier checks stored artifacts, and does not rerun training or establish biological causality. The original readout selection used all batches. HepG2 prediction used a measured subset of the treated response. See [interpretation limits](MagAOP-Cell/CONTROL.md#interpretation).

**Physics-informed, zero-leakage virtual cell for unseen genetic and chemical perturbations — uniting control-only AOP-Ising cascade fields, exact Givens-Larmor dipole physics, full-covariance single-cell generation (`SCGen`), and Lean 4-certified RSI.**

[Manuscript (PDF)](MagAOP-Cell/paper/MagAOP_Cell_Manuscript.pdf) · [Slides (14-Slide PPTX)](MagAOP-Cell/paper/MagAOP_Cell_Advisor_Presentation.pptx) · [Markdown (Scheme 1 + Figs 1–9)](MagAOP-Cell/paper/MagAOP_Cell_Manuscript.md) · [Flowchart](MagAOP-Cell/paper/figures/scheme1_workflow_flowchart.png) · [Lean 4 Proofs (37 Theorems)](MagAOP-Cell/proofs/) · [Benchmark Receipts](MagAOP-Cell/results/) · [MagAOP-Cell Package](MagAOP-Cell/README.md)

![MagAOP-Cell End-to-End Pipeline, Zero-Leakage Physics & Certified RSI Flowchart](MagAOP-Cell/paper/figures/scheme1_workflow_flowchart.png)

---

## Headline Achievements

| Domain | Dataset & Scale | Headline Benchmark | Verification |
| :--- | :--- | :--- | :--- |
| **Genome-Scale CRISPRi** | Replogle K562 (`310,385` cells, `1,835` perturbations, `367` SHA-256 sealed targets, `5` seeds) | Record `ΔPCC = 0.3572 ± 0.0028`, MAE `0.0706`, strict 38-batch OOD `0.2524`, `W₂² = 0.01292` | `python MagAOP-Cell/verify_magaop.py` |
| **Continuous Pareto Slider (`τ ∈ [0,1]`)** | Single model, zero retraining (`v2.5`, `exp23`) | At `τ = 0.65`: simultaneous `ΔPCC = 0.3519` / `PDS = 0.6054` / Jaccard `0.1795` (`τ = 1.00`: `PDS = 0.6222`) | [exp23 JSON](MagAOP-Cell/results/exp23_magaop_v25_results.json) |
| **Zero-Neural Closed-Form (`v2.5 Lite`)** | 7 orthogonal views, closed-form dispersion (`exp24b`) | **`5.6 s`/seed**, all-time record `W₂² = 0.01290`, statistical parity on `ΔPCC` (`0.3556`, $p = 0.093$) | [exp24b JSON](MagAOP-Cell/results/exp24b_closed_form_dial_results.json) |
| **Cross-Cell-Line & Drug Transfer** | `TP53`-intact HepG2 (`GSE306429`, `35,410` cells, `34` drugs / `43` conds, `exp18`) | Leave-One-Drug-Out `ΔPCC = 0.7274`, `PDS = 0.8571` ($p = 3.12 \times 10^{-11}$ vs. Ridge); `74.5%` KER conservation | [exp18 JSON](MagAOP-Cell/results/exp18_hepg2_results.json) |
| **5,000-Gene Scaling & Full-Cov `SCGen`** | `G = 512 → 5,000` (`exp19`), `310,385` single cells (`exp21`) | Flat **`6.0 s`/seed** at 5,000 genes ($p = 2.67 \times 10^{-6}$); `16.9×` off-diag cov (`0.275`), skewness PCC `0.7194` | [exp19](MagAOP-Cell/results/exp19_genome_scale_results.json) · [exp21](MagAOP-Cell/results/exp21_scgen_results.json) |
| **Formal Verification (Lean 4.37.0-rc2)** | `CRD_RSI_Theorems.lean` (17) + `RiskEvidence.lean` (20) | **37 machine-checked theorems** (+ Mathlib, zero warnings/`sorry`), enforcing `FWER = 0.040 ≤ 0.05` | [Proofs & Receipts](MagAOP-Cell/proofs/) |

---

## Quickstart & Reproducibility

```bash
# 1. Verify all 37 Lean 4 theorems (17 + 20), 17 archived JSONs, PDF, PPTX & 10 PNGs (stdlib only)
python MagAOP-Cell/verify_magaop.py

# 2. Install & run unit tests / synthetic smoke benchmark
cd MagAOP-Cell
pip install -e ".[dev]"
pytest -q tests/test_magaop_cell.py
python scripts/run_benchmark.py --synthetic --backbone vae --device cpu   # or gnn | transformer | flow_ode
```

See [`MagAOP-Cell/README.md`](MagAOP-Cell/README.md) for the full architecture overview, API usage, and raw Replogle K562 reproduction commands.

## Repository Layout

| Path | Contents |
| :--- | :--- |
| [`MagAOP-Cell/magaop_cell/`](MagAOP-Cell/magaop_cell/) | Core PyTorch / NumPy library (`aop_ising.py`, `model.py`, `trainer.py`, `scgen.py`, `rsi.py`, `losses.py`, `metrics.py`) |
| [`MagAOP-Cell/proofs/`](MagAOP-Cell/proofs/) | All **37** Lean 4.37.0-rc2 theorems (`CRD_RSI_Theorems.lean` + `RiskEvidence.lean`) & SHA-256 verification receipts |
| [`MagAOP-Cell/results/`](MagAOP-Cell/results/) | Archived 5-seed benchmark JSON receipts (`exp7`–`exp24b`) |
| [`MagAOP-Cell/paper/`](MagAOP-Cell/paper/) | *Science*-style manuscript (`MagAOP_Cell_Manuscript.pdf` & `.md`), 14-slide presentation (`MagAOP_Cell_Advisor_Presentation.pptx`), & figures (`scheme1`, `fig1`–`fig9`) |
| [`MagAOP-Cell/scripts/`](MagAOP-Cell/scripts/) | Control-only K562 feature builder (`prepare_k562.py`) & CLI benchmark runner (`run_benchmark.py`) |
| [`MagAOP-Cell/verify_magaop.py`](MagAOP-Cell/verify_magaop.py) | Zero-dependency stdlib verifier for all 37 Lean 4 proofs, cross-domain invariants, manuscript, PPTX, and figures |

## License
MIT License — see [`MagAOP-Cell/LICENSE`](MagAOP-Cell/LICENSE).
