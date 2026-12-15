# AOPscientist

Research repository for **MagAOP-Cell** (*Pathway-informed spectral-neural perturbation prediction with out-of-fold certification*).

## Repository Structure

- [`MagAOP-Cell/magaop_cell/`](MagAOP-Cell/magaop_cell/): Core library modules (`aop_ising.py`, `losses.py`, `model.py`, `rsi.py`, `trainer.py` sealed in [`FROZEN.json`](MagAOP-Cell/magaop_cell/FROZEN.json) prior to external validation, plus `metrics.py`, `baselines.py`, `scgen.py`).
- [`MagAOP-Cell/scripts/`](MagAOP-Cell/scripts/): Reproducible dataset preparation, external 5-fold CV runner (`run_external.py`), official `GEARS 0.1.2` benchmark runner (`run_gears_baseline.py`), foundation-model field builder (`make_fm_field.py`), statistical testing (`stats_external.py`), and checksum verification (`freeze.py`).
- [`MagAOP-Cell/results/external/`](MagAOP-Cell/results/external/): Archived per-perturbation predictions (`.npz`), fold diagnostics (`.json`), dataset metadata (`*_meta.json`), and Holm-adjusted statistical summaries (`stats_all.json`).
- [`MagAOP-Cell/proofs/`](MagAOP-Cell/proofs/): Lean 4.37.0-rc2 source proofs (`37` elementary algebraic and risk-bound identities) and SHA-256 verification receipts.
- [`MagAOP-Cell/paper/`](MagAOP-Cell/paper/): Manuscript (`MagAOP_Cell_Manuscript.md` / `.pdf`), Supplementary Information (`MagAOP_Cell_Supplementary.md` / `.pdf`), and six multi-panel main figures (`paper/figures/nm_fig1..6.{png,pdf}`).
- [`MagAOP-Cell/tests/`](MagAOP-Cell/tests/): Unit test suite (`test_magaop_cell.py`, `test_external.py`).

## Headline Frozen External Benchmark Results

| Dataset / Comparison | $n$ | `MagAOP-Cell` vs. Primary Baseline (`cPCC`, Systema) | Global `dPCC` | Holm $p$ (`cPCC`) |
|---|---:|---|---|---|
| Replogle K562 (`cv_k562`) | 1,835 | `0.2228` vs. `0.1991` (Linear) | `0.3345` vs. `0.3193` | `1.18e-13` |
| Norman 2019 (`cv_norman`, targets dropped) | 230 | `0.6893` vs. `0.5610` (Additive) | `0.8005` vs. `0.7212` | `1.17e-16` |
| Norman vs. Official GEARS 0.1.2 | 228 | `0.6940` vs. `0.5342` (GEARS) | `0.7999` vs. `0.6623` | `1.35e-17` |
| Adamson 2016 (`cv_adamson`) | 87 | `0.3334` vs. `0.2306` (Linear) | `0.5161` vs. `0.4430` | `1.57e-03` |
| Replogle RPE1 (`cv_rpe1`) | 1,928 | `0.2422` vs. `0.1966` (Linear) | `0.5891` vs. `0.5827` | `5.72e-18` |
| K562 -> RPE1 Transfer | 1,628 | `0.5674` vs. `0.5322` (Linear+K562) | `0.6607` vs. `0.6532` | `1.80e-33` |
| K562 + GenePT (128-d) | 1,820 | `0.3373` vs. `0.2552` (Linear+GenePT) | `0.3911` vs. `0.3472` | `4.78e-89` |

Full details—including non-significant contrasts (`Adamson` `PDS` vs linear/GEARS, `Adamson` `cPCC` vs GEARS), conservative Co-RSI fold promotion rates (`7/30` core folds), and adaptive reuse caveats on legacy development runs—are documented in [`MagAOP-Cell/paper/MagAOP_Cell_Manuscript.md`](MagAOP-Cell/paper/MagAOP_Cell_Manuscript.md).

## Quick Verification

```bash
cd MagAOP-Cell
python scripts/freeze.py
python verify_magaop.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python -m pytest -q
```
