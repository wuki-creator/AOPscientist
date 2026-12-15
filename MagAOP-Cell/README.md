# MagAOP-Cell

**Pathway-informed spectral-neural perturbation prediction with out-of-fold certification**

MagAOP-Cell is a hybrid computational framework for predicting single-cell transcriptional perturbation responses across CRISPRi and CRISPRa screens. It combines:
1. **Stage 1 (Analytical Multi-Kernel Ridge Ensemble):** Closed-form leave-one-out ridge regression over positive semi-definite similarity kernels derived from control-cell co-expression covariances, 13 mechanistic Adverse Outcome Pathway (AOP) regulatory rules smoothed by a graph inverse-resolvent operator, and optional external gene representations (`K562` latent factors, `GenePT`, or `scGPT`).
2. **Stage 2 (Stop-Gradient Neural Residual & Co-RSI Gate):** A compact residual network (`MagAOPCell`, `355,482` parameters in the single variational encoder mode) conditioned on detached Stage-1 predictions, promoted out-of-fold only when a paired Student-$t$ lower-confidence-bound criterion (**Co-RSI**) certifies improvement; otherwise inference abstains cleanly back to Stage 1.

## Frozen-Code External Benchmark Summary (5-fold CV)

All five core model modules (`aop_ising.py`, `losses.py`, `model.py`, `rsi.py`, `trainer.py`) were SHA-256 frozen in `magaop_cell/FROZEN.json` (`2026-12-11T02:17:03+00:00`) prior to external evaluation (`folds=5`, `epochs=95`, `backbone=vae`, primary `magaop_precision_corsi`).

| Benchmark | $n$ | Baseline (`dPCC` / `cPCC` / `PDS`) | MagAOP-Cell (`dPCC` / `cPCC` / `PDS`) | Holm-adjusted contrast |
|---|---:|---|---|---|
| **Replogle K562** | 1,835 | Linear: `0.3193` / `0.1991` / `0.5391` | **`0.3345` / `0.2228` / `0.5648`** | `cPCC +0.0238` ($p_{\mathrm{Holm}}=1.18\times 10^{-13}$) |
| **Norman 2019** (targets dropped) | 230 | Additive: `0.7212` / `0.5610` / `0.7688` | **`0.8005` / `0.6893` / `0.8499`** | `cPCC +0.1282` ($p_{\mathrm{Holm}}=1.17\times 10^{-16}$) |
| **Norman vs. GEARS 0.1.2** | 228 | GEARS: `0.6623` / `0.5342` / `0.7587` | **`0.7999` / `0.6940` / `0.8515`** | `dPCC +0.1375` ($p_{\mathrm{Holm}}=2.89\times 10^{-32}$) |
| **Adamson 2016** | 87 | Linear: `0.4430` / `0.2306` / `0.5757` | **`0.5161` / `0.3334` / `0.5853`** | `dPCC +0.0731` ($9.71\times 10^{-5}$); `PDS` n.s. (`0.610`) |
| **Adamson vs. GEARS 0.1.2** | 82 | GEARS: `0.4038` / `0.2821` / `0.5799` | **`0.5208` / `0.3205` / `0.5849`** | `dPCC +0.1169` ($4.94\times 10^{-9}$); `cPCC`/`PDS` n.s. |
| **Replogle RPE1** | 1,928 | Linear: `0.5827` / `0.1966` / `0.5473` | **`0.5891` / `0.2422` / `0.5650`** | `cPCC +0.0456` ($5.72\times 10^{-18}$); `dPCC +0.0063` |
| **K562 -> RPE1 Transfer** | 1,628 | Linear+K562: `0.6532` / `0.5322` / `0.7447` | **`0.6607` / `0.5674` / `0.7571`** | `cPCC +0.0352` ($p_{\mathrm{Holm}}=1.80\times 10^{-33}$) |
| **K562 + GenePT (128-d)** | 1,820 | Linear+GenePT: `0.3472` / `0.2552` / `0.5733` | **`0.3911` / `0.3373` / `0.6071`** | `cPCC +0.0821` ($p_{\mathrm{Holm}}=4.78\times 10^{-89}$) |

- **Conservative gating:** Co-RSI promoted Stage-2 residuals in `7/30` core CV folds (`23/110` across all 22 fivefold runs), safely abstaining back to Stage 1 elsewhere.
- **Manuscript & Supplement:** See `paper/MagAOP_Cell_Manuscript.md` (`.pdf`) and `paper/MagAOP_Cell_Supplementary.md` (`.pdf`).

## Verification & Tests

Run from `MagAOP-Cell/`:

```bash
# Verify frozen model checksums
python scripts/freeze.py

# Verify unit tests (12 tests covering metrics, baselines, and core modules)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python -m pytest -q

# Verify Lean receipts, archived JSONs, external benchmarks, and manuscript integrity
python verify_magaop.py
```

In Windows PowerShell:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"; $env:PYTHONPATH="."; python -m pytest -q
python verify_magaop.py
python scripts/freeze.py
```
