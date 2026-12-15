# Supplementary Information: Pathway-informed spectral-neural perturbation prediction with out-of-fold certification

**MagAOP-Cell**

---

## Supplementary Note 1: Legacy K562 Development Series, Adaptive Reuse Caveat, and $W_2^2$ Clipping Fix

Prior to freezing the MagAOP-Cell model codebase (`FROZEN.json`, `2026-12-11T02:17:03+00:00`), algorithm development proceeded iteratively on a fixed 367-target hash-sealed holdout split of the `Replogle 2022 K562` essential Perturb-seq screen (`exp7`–`exp24b`). In those archived development benchmarks (`MagAOP-Cell/results/exp*.json`), `exp10` (`C3_magaop_evo`) reached `dPCC = 0.34626` (`PDS = 0.56892`), `exp13` compared alternative neural backbones (`VAE = 0.34622`, `GNN = 0.34617`, `Transformer = 0.34633`, `FlowODE = 0.34680`, whereas ungated E2E variants scored `0.21511`–`0.33482`), `exp14` evaluated ablations on the same 367 targets (Fig. 6b in main text), `exp17` (`V2S_3_Prec_RSI2`) reached `0.34907`, `exp22` swept the Pareto dial (`dPCC` `0.34806` at $t=0.00$ to `PDS` `0.61314` at $t=1.00$), `exp23` augmented `K562` with extra sharp RBF kernels plus `HepG2` DMSO and MSigDB fields (`dPCC` `0.35723` at $t=0.00$), and `exp24b` (`CF7_BW_Dial`) measured `w2_t0 = 0.01290`. Earlier exploratory analyses (`exp11`, `exp12`, `exp18`, `exp19`, `exp20`, `exp21`) examined virtual CRISPR screen rankings, exploratory literature novelty scoring, `HepG2` LODO drug transfer, 5,000-gene scaling, and full-covariance perturbation sampling (`edist = 0.34455` vs `0.46632` null).

Two critical methodological caveats apply to those legacy development runs:
1. **Adaptive test-set reuse**: Because architecture hyperparameters and kernel banks were refined against the same 367-target `K562` split across `exp7`–`exp24b`, legacy development scores are subject to adaptive overfitting and are **not** used to support any primary generalization claim. Evaluating our frozen fivefold CV predictions (`cv_k562.npz`) strictly on that historical 367-target slice recovers `dPCC = 0.34591`, whereas evaluation across all `1,835` `K562` perturbations yields `dPCC = 0.33448`. All primary claims in the main manuscript rely exclusively on the frozen fivefold external cross-validation benchmarks (`results/external/`).
2. **Symmetric $W_2^2$ clipping correction**: An audit of `magaop_cell/metrics.py` (`compute_w2_sq`) revealed that an earlier revision clipped only one side of delta matrices asymmetrically. This was fixed to clip both predicted and target delta matrices symmetrically to `[-6.0, 6.0]` prior to frozen benchmarking (`tests/test_external.py`).

---

## Supplementary Note 2: Lean 4 Machine-Checked Algebraic and Risk-Bound Identities (37 Theorems)

The repository includes two Lean 4 source modules (`proofs/CRD_RSI_Theorems.lean` with 17 theorems and `proofs/RiskEvidence.lean` with 20 theorems; 37 theorems total, zero `sorry`/`admit`/`axiom` statements) verified via deterministic SHA-256 receipts (`verify_magaop.py`). These machine-checked proofs establish **elementary finite-dimensional algebraic invariants and concentration-style union-bound accounting**—specifically norm preservation of Givens orthogonal rotations, symmetry/antisymmetry algebraic identities, contraction bounds on linear fixed-point resolvents, and additive risk/confidence-budget bookkeeping across gated update steps. They do **not** constitute formal proofs of statistical generalization on empirical biological data, which rests solely on the frozen fivefold cross-validation tests below.

---

## Supplementary Table 1: Complete Metrics Across All 24 External Fivefold Cross-Validation Benchmarks

All models used `folds = 5`, `epochs = 95`, `backbone = vae` under the SHA-256 frozen model manifest (`FROZEN.json`). Bold indicates the primary model (`magaop_precision_corsi`).

| Suite (`results/external/`) | $n$ | Method | `dPCC` | `dPCC_DE` | `cPCC` | `Dir_DE` | `PDS` | `MSE` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `cv_k562.json` | 1,835 | `mean` | 0.2785 | 0.4002 | 0.0000 | 0.7154 | 0.5015 | 0.01148 |
| | | `linear` | 0.3193 | 0.4459 | 0.1991 | 0.7375 | 0.5391 | 0.01077 |
| | | **`magaop_precision_corsi`** | **0.3345** | **0.4583** | **0.2228** | **0.7422** | **0.5648** | **0.01049** |
| | | `magaop_pareto_corsi` | 0.3348 | 0.4569 | 0.2242 | 0.7420 | 0.5729 | 0.01051 |
| | | `magaop_neural_e2e` | 0.3162 | 0.4303 | 0.2258 | 0.7307 | 0.5997 | 0.01114 |
| `cv_norman.json` | 230 | `mean` | 0.5551 | 0.5911 | 0.0000 | 0.8224 | 0.5000 | 0.01864 |
| | | `linear` | 0.7120 | 0.7744 | 0.5466 | 0.9061 | 0.7216 | 0.01252 |
| | | `additive` | 0.7212 | 0.7849 | 0.5610 | 0.9126 | 0.7688 | 0.01166 |
| | | **`magaop_precision_corsi`** | **0.8005** | **0.8524** | **0.6893** | **0.9511** | **0.8499** | **0.00820** |
| | | `magaop_pareto_corsi` | 0.8029 | 0.8555 | 0.6838 | 0.9533 | 0.8608 | 0.00832 |
| | | `magaop_neural_e2e` | 0.7515 | 0.8053 | 0.6025 | 0.9283 | 0.8073 | 0.01062 |
| `cv_norman_gears.json` | 228 | `gears` | 0.6623 | 0.7632 | 0.5342 | 0.8982 | 0.7587 | 0.01129 |
| | | **`magaop_precision_corsi`** | **0.7999** | **0.8518** | **0.6940** | **0.9509** | **0.8515** | **0.00821** |
| `cv_adamson.json` | 87 | `mean` | 0.4859 | 0.6136 | 0.0000 | 0.8402 | 0.5013 | 0.01315 |
| | | `linear` | 0.4430 | 0.5563 | 0.2306 | 0.7954 | 0.5757 | 0.01492 |
| | | **`magaop_precision_corsi`** | **0.5161** | **0.6293** | **0.3334** | **0.8471** | **0.5853** | **0.01241** |
| | | `magaop_pareto_corsi` | 0.5127 | 0.6257 | 0.3321 | 0.8402 | 0.5890 | 0.01314 |
| | | `magaop_neural_e2e` | 0.5094 | 0.6086 | 0.3088 | 0.8345 | 0.6120 | 0.01361 |
| `cv_adamson_gears.json` | 82 | `gears` | 0.4038 | 0.5674 | 0.2821 | 0.7872 | 0.5799 | 0.01351 |
| | | **`magaop_precision_corsi`** | **0.5208** | **0.6335** | **0.3205** | **0.8512** | **0.5849** | **0.01279** |
| `cv_rpe1.json` | 1,928 | `mean` | 0.5811 | 0.6617 | 0.0000 | 0.8456 | 0.5004 | 0.03679 |
| | | `linear` | 0.5827 | 0.6657 | 0.1966 | 0.8455 | 0.5473 | 0.03417 |
| | | **`magaop_precision_corsi`** | **0.5891** | **0.6698** | **0.2422** | **0.8470** | **0.5650** | **0.03285** |
| | | `magaop_pareto_corsi` | 0.5883 | 0.6706 | 0.2446 | 0.8480 | 0.5765 | 0.03288 |
| | | `magaop_neural_e2e` | 0.5807 | 0.6685 | 0.2324 | 0.8458 | 0.5880 | 0.03517 |
| `cv_rpe1_shared.json` | 1,628 | `linear` | 0.6128 | 0.7022 | 0.2162 | 0.8631 | 0.5655 | 0.03475 |
| | | **`magaop_precision_corsi`** | **0.6185** | **0.7030** | **0.2566** | **0.8632** | **0.5711** | **0.03392** |
| `cv_rpe1_transfer.json` | 1,628 | `linear_transfer` | 0.6532 | 0.7479 | 0.5322 | 0.8847 | 0.7447 | 0.02347 |
| | | **`magaop_precision_corsi`** | **0.6607** | **0.7497** | **0.5674** | **0.8856** | **0.7571** | **0.02162** |
| | | `magaop_pareto_corsi` | 0.6593 | 0.7528 | 0.5695 | 0.8842 | 0.7716 | 0.02146 |
| `cv_k562_genept.json` | 1,820 | `linear_transfer` | 0.3472 | 0.4788 | 0.2552 | 0.7547 | 0.5733 | 0.01020 |
| | | **`magaop_precision_corsi`** | **0.3911** | **0.5220** | **0.3373** | **0.7750** | **0.6071** | **0.00940** |
| `cv_k562_genept_shared.json` | 1,820 | **`magaop_precision_corsi`** | 0.3363 | 0.4582 | 0.2223 | 0.7429 | 0.5663 | 0.01042 |
| `cv_rpe1_genept.json` | 1,914 | `linear_transfer` | 0.5919 | 0.6819 | 0.2763 | 0.8515 | 0.5812 | 0.03191 |
| | | **`magaop_precision_corsi`** | **0.6035** | **0.6909** | **0.3751** | **0.8575** | **0.6183** | **0.02923** |
| `cv_rpe1_genept_shared.json` | 1,914 | **`magaop_precision_corsi`** | 0.5883 | 0.6696 | 0.2426 | 0.8479 | 0.5676 | 0.03279 |
| `cv_adamson_genept.json` | 87 | `linear_transfer` | 0.5357 | 0.6683 | 0.3284 | 0.8575 | 0.6168 | 0.01142 |
| | | **`magaop_precision_corsi`** | **0.5598** | **0.6724** | **0.4493** | **0.8695** | **0.6185** | **0.01110** |
| `cv_norman_genept.json` | 230 | `linear_transfer` | 0.6964 | 0.7687 | 0.5619 | 0.9022 | 0.7252 | 0.01220 |
| | | **`magaop_precision_corsi`** | **0.8012** | **0.8546** | **0.6958** | **0.9496** | **0.8459** | **0.00815** |
| `cv_k562_scgpt.json` | 1,805 | `linear_transfer` | 0.3236 | 0.4548 | 0.2121 | 0.7424 | 0.5557 | 0.01054 |
| | | **`magaop_precision_corsi`** | **0.3464** | **0.4728** | **0.2595** | **0.7487** | **0.5725** | **0.01017** |
| `cv_k562_scgpt_shared.json` | 1,805 | **`magaop_precision_corsi`** | 0.3310 | 0.4538 | 0.2162 | 0.7392 | 0.5627 | 0.01043 |
| `cv_rpe1_scgpt.json` | 1,901 | `linear_transfer` | 0.5828 | 0.6677 | 0.2310 | 0.8470 | 0.5615 | 0.03268 |
| | | **`magaop_precision_corsi`** | **0.5905** | **0.6730** | **0.2816** | **0.8494** | **0.5823** | **0.03129** |
| `cv_rpe1_scgpt_shared.json` | 1,901 | **`magaop_precision_corsi`** | 0.5882 | 0.6701 | 0.2541 | 0.8484 | 0.5692 | 0.03240 |
| `cv_adamson_scgpt.json` | 76 | `linear_transfer` | 0.2900 | 0.3530 | 0.1382 | 0.6855 | 0.5585 | 0.01709 |
| | | **`magaop_precision_corsi`** | **0.5039** | **0.6279** | **0.2350** | **0.8507** | **0.5398** | **0.01042** |
| `cv_adamson_scgpt_shared.json` | 76 | **`magaop_precision_corsi`** | 0.4930 | 0.6151 | 0.1888 | 0.8447 | 0.5293 | 0.01063 |
| `cv_norman_scgpt.json` | 225 | `linear_transfer` | 0.7139 | 0.7861 | 0.5537 | 0.9120 | 0.7168 | 0.01214 |
| | | **`magaop_precision_corsi`** | **0.8005** | **0.8550** | **0.6687** | **0.9511** | **0.8364** | **0.00858** |
| `cv_norman_scgpt_shared.json` | 225 | **`magaop_precision_corsi`** | 0.8007 | 0.8548 | 0.6673 | 0.9504 | 0.8382 | 0.00856 |

---

## Supplementary Table 2: Holm–Bonferroni Corrected Paired Perturbation Statistics (`stats_all.json`)

Two-sided Wilcoxon signed-rank test across independent perturbations with Holm–Bonferroni correction and 2,000-resample stratified bootstrap 95% CIs (`magaop_precision_corsi` minus stated baseline).

| Suite | Baseline | Metric | Gain | 95% CI | Win rate | $p_{\mathrm{Holm}}$ |
|---|---|---|---:|---|---:|---:|
| `cv_k562` | `linear` | `pearson_delta` | +0.0151 | `[+0.0121, +0.0183]` | 0.58 | `8.81e-18` |
| | `linear` | `centered_pearson` | +0.0238 | `[+0.0176, +0.0300]` | 0.58 | `1.18e-13` |
| | `linear` | `pds` | +0.0257 | `[+0.0221, +0.0295]` | 0.57 | `1.28e-40` |
| `cv_norman` | `additive` | `pearson_delta` | +0.0793 | `[+0.0603, +0.1005]` | 0.84 | `4.99e-22` |
| | `additive` | `centered_pearson` | +0.1282 | `[+0.0952, +0.1621]` | 0.77 | `1.17e-16` |
| | `additive` | `pds` | +0.0812 | `[+0.0522, +0.1107]` | 0.46 | `3.05e-06` |
| `cv_norman_gears` | `gears` | `pearson_delta` | +0.1375 | `[+0.1197, +0.1566]` | 0.93 | `2.89e-32` |
| | `gears` | `centered_pearson` | +0.1598 | `[+0.1262, +0.1933]` | 0.81 | `1.35e-17` |
| | `gears` | `pds` | +0.0927 | `[+0.0624, +0.1236]` | 0.61 | `1.10e-08` |
| `cv_adamson` | `linear` | `pearson_delta` | +0.0731 | `[+0.0413, +0.1088]` | 0.69 | `9.71e-05` |
| | `linear` | `centered_pearson` | +0.1028 | `[+0.0497, +0.1618]` | 0.68 | `1.57e-03` |
| | `linear` | `pds` | +0.0096 | `[-0.0210, +0.0400]` | 0.31 | `0.610` (n.s.) |
| `cv_adamson_gears` | `gears` | `pearson_delta` | +0.1169 | `[+0.0873, +0.1472]` | 0.80 | `4.94e-09` |
| | `gears` | `centered_pearson` | +0.0384 | `[-0.0738, +0.1506]` | 0.57 | `1.00` (n.s.) |
| | `gears` | `pds` | +0.0050 | `[-0.0381, +0.0491]` | 0.24 | `1.00` (n.s.) |
| `cv_rpe1` | `linear` | `pearson_delta` | +0.0063 | `[+0.0047, +0.0081]` | 0.61 | `3.62e-24` |
| | `linear` | `centered_pearson` | +0.0456 | `[+0.0314, +0.0597]` | 0.61 | `5.72e-18` |
| | `linear` | `pds` | +0.0177 | `[+0.0131, +0.0222]` | 0.55 | `7.01e-14` |
| `cv_rpe1_shared` | `linear` | `pds` | +0.0056 | `[+0.0003, +0.0112]` | 0.48 | `0.892` (n.s.) |
| `cv_rpe1_transfer` | `linear_transfer` | `pearson_delta` | +0.0075 | `[+0.0052, +0.0099]` | 0.66 | `2.42e-28` |
| | `linear_transfer` | `centered_pearson` | +0.0352 | `[+0.0269, +0.0435]` | 0.67 | `1.80e-33` |
| | `linear_transfer` | `pds` | +0.0124 | `[+0.0069, +0.0181]` | 0.52 | `9.79e-06` |
| `cv_k562_genept` | `linear_transfer` | `centered_pearson` | +0.0821 | `[+0.0739, +0.0904]` | 0.72 | `4.78e-89` |
| `cv_rpe1_genept` | `linear_transfer` | `centered_pearson` | +0.0988 | `[+0.0838, +0.1140]` | 0.68 | `5.15e-51` |
| `cv_adamson_genept` | `linear_transfer` | `centered_pearson` | +0.1209 | `[+0.0409, +0.2024]` | 0.59 | `0.121` (n.s.) |
| `cv_norman_genept` | `linear_transfer` | `centered_pearson` | +0.1339 | `[+0.1037, +0.1641]` | 0.83 | `4.14e-21` |
| `cv_k562_scgpt` | `linear_transfer` | `centered_pearson` | +0.0475 | `[+0.0402, +0.0548]` | 0.64 | `1.78e-40` |
| `cv_rpe1_scgpt` | `linear_transfer` | `centered_pearson` | +0.0506 | `[+0.0354, +0.0659]` | 0.64 | `1.29e-21` |
| `cv_adamson_scgpt` | `linear_transfer` | `centered_pearson` | +0.0968 | `[+0.0278, +0.1660]` | 0.59 | `0.159` (n.s.) |
| `cv_norman_scgpt` | `linear_transfer` | `centered_pearson` | +0.1150 | `[+0.0854, +0.1449]` | 0.82 | `4.87e-17` |

---

## Supplementary Table 3: Dataset Metadata and Pretrained Embedding Coverage

| Dataset | Total cells | Controls | Batches | Feature genes | Panel genes | Perturbations | Cis targets in panel |
|---|---:|---:|---:|---:|---:|---:|---:|
| `k562_essential` | — | — | — | — | 512 | 1,835 | — |
| `norman` (`NormanWeissman2019_filtered.h5ad`) | 111,445 | 11,855 | 8 | 8,047 | 512 | 230 (129 multi) | 0 (dropped) |
| `adamson` (`AdamsonWeissman2016_GSM2406681_10X010.h5ad`) | 62,724 | 7,295 | 1 | 8,005 | 512 | 87 (0 multi) | 10 |
| `rpe1` (`ReplogleWeissman2022_rpe1.h5ad`) | 247,914 | 11,485 | 56 | 8,076 | 512 | 1,928 (0 multi) | 132 |

- **GenePT coverage**: `GenePT_gene_embedding_ada_text.pickle` (Zenodo `10833191`, PCA-128) covers **7,670 / 10,309** union dataset genes (**74.4%**).
- **scGPT coverage**: `scGPT_human` token weight matrix (`encoder.embedding.weight`, PCA-128) covers **9,180 / 10,309** union dataset genes (**89.0%**).
