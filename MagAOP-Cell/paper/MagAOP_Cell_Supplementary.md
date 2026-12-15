# Supplementary Information: Pathway-informed spectral-neural perturbation prediction with out-of-fold certification

Zizhuo Wu¹\*

¹Shenzhen Huahaili Biotechnology Co., Ltd. (深圳华海丽生物科技有限公司), Shenzhen, China  
\*e-mail: wuzizhuosysu@sina.com

---

## Supplementary Note 1: Legacy K562 Development Series, Adaptive Reuse Caveat, and $W_2^2$ Clipping Fix

Prior to freezing the MagAOP-Cell model codebase on 11 December 2026 (UTC), algorithm development proceeded iteratively on a fixed 367-target hash-sealed holdout split of the Replogle 2022 K562 essential Perturb-seq screen (archived experiments 7 through 24b). In those development benchmarks, the earlier unified model (experiment 10) reached Pearson Δ of 0.34626 (PDS 0.56892); backbone comparisons (experiment 13) evaluated variational autoencoder (0.34622), graph neural network (0.34617), transformer (0.34633) and flow ODE (0.34680) backbones, whereas ungated end-to-end neural variants scored 0.21511–0.33482; component ablations (experiment 14) were measured on the same 367 targets (Main Fig. 6b); multi-kernel precision Co-RSI (experiment 17) reached 0.34907; the Pareto dial (experiment 22) swept from Pearson Δ 0.34806 at $t = 0.00$ to PDS 0.61314 at $t = 1.00$; an expanded kernel bank augmented with HepG2 DMSO and MSigDB fields (experiment 23) reached Pearson Δ 0.35723 at $t = 0.00$; and closed-form Bures–Wasserstein blending (experiment 24b) measured $W_2^2 = 0.01290$ at $t = 0.00$. Earlier exploratory analyses (experiments 11, 12, 18, 19, 20 and 21) examined virtual CRISPR screen rankings, exploratory literature novelty scoring, HepG2 leave-one-drug-out transfer, 5,000-gene scaling and full-covariance perturbation sampling (energy distance 0.34455 vs 0.46632 null).

Two methodological caveats apply to those legacy development runs:

1. **Adaptive test-set reuse**: Because architecture hyperparameters and kernel banks were refined against the same 367-target K562 split across experiments 7–24b, legacy development scores are subject to adaptive overfitting and are not used to support any primary generalization claim. Evaluating our frozen fivefold cross-validation predictions strictly on that historical 367-target slice recovers Pearson Δ of 0.34591, whereas evaluation across all 1,835 K562 perturbations yields Pearson Δ of 0.33448. All primary claims in the main manuscript rely exclusively on the frozen fivefold external cross-validation benchmarks.
2. **Symmetric $W_2^2$ clipping correction**: An audit of the Wasserstein evaluation function revealed that an earlier revision clipped only one side of expression-change matrices asymmetrically. This was corrected to clip both predicted and observed delta matrices symmetrically to [−6.0, 6.0] prior to frozen external benchmarking, and covered by unit tests.

---

## Supplementary Note 2: Lean 4 Machine-Checked Algebraic and Risk-Bound Identities (37 Theorems)

The repository includes two Lean 4 proof modules containing 37 machine-checked theorems in total (17 structural theorems and 20 risk-bound theorems, with zero incomplete axioms or placeholders) verified via deterministic SHA-256 receipts in the standalone verification script. These proofs establish elementary finite-dimensional algebraic invariants and union-bound risk accounting—specifically norm preservation of Givens orthogonal rotations, symmetry and antisymmetry algebraic identities, contraction bounds on linear fixed-point resolvents and additive confidence-budget bookkeeping across gated update steps. They do not constitute formal proofs of statistical generalization on empirical biological data, which rests solely on the frozen fivefold cross-validation experiments reported in the main manuscript and below.

---

## Supplementary Table 1: Complete Metrics Across All 24 External Fivefold Cross-Validation Benchmarks

All models used five folds, 95 training epochs and the variational residual backbone under the frozen codebase manifest. Bold indicates the primary precision-gated model.

| Benchmark | $n$ | Method | Pearson Δ | Pearson Δ (DE) | Centered Pearson | DE direction | PDS | MSE |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| K562 (core) | 1,835 | Perturbation mean | 0.2785 | 0.4002 | 0.0000 | 0.7154 | 0.5015 | 0.01148 |
| | | Linear ridge | 0.3193 | 0.4459 | 0.1991 | 0.7375 | 0.5391 | 0.01077 |
| | | **MagAOP-Cell (precision)** | **0.3345** | **0.4583** | **0.2228** | **0.7422** | **0.5648** | **0.01049** |
| | | MagAOP-Cell (Pareto) | 0.3348 | 0.4569 | 0.2242 | 0.7420 | 0.5729 | 0.01051 |
| | | Ungated neural variant | 0.3162 | 0.4303 | 0.2258 | 0.7307 | 0.5997 | 0.01114 |
| Norman et al. (core) | 230 | Perturbation mean | 0.5551 | 0.5911 | 0.0000 | 0.8224 | 0.5000 | 0.01864 |
| | | Linear ridge | 0.7120 | 0.7744 | 0.5466 | 0.9061 | 0.7216 | 0.01252 |
| | | Additive (seen singles) | 0.7212 | 0.7849 | 0.5610 | 0.9126 | 0.7688 | 0.01166 |
| | | **MagAOP-Cell (precision)** | **0.8005** | **0.8524** | **0.6893** | **0.9511** | **0.8499** | **0.00820** |
| | | MagAOP-Cell (Pareto) | 0.8029 | 0.8555 | 0.6838 | 0.9533 | 0.8608 | 0.00832 |
| | | Ungated neural variant | 0.7515 | 0.8053 | 0.6025 | 0.9283 | 0.8073 | 0.01062 |
| Norman vs GEARS (covered) | 228 | GEARS v0.1.2 | 0.6623 | 0.7632 | 0.5342 | 0.8982 | 0.7587 | 0.01129 |
| | | **MagAOP-Cell (precision)** | **0.7999** | **0.8518** | **0.6940** | **0.9509** | **0.8515** | **0.00821** |
| Adamson et al. (core) | 87 | Perturbation mean | 0.4859 | 0.6136 | 0.0000 | 0.8402 | 0.5013 | 0.01315 |
| | | Linear ridge | 0.4430 | 0.5563 | 0.2306 | 0.7954 | 0.5757 | 0.01492 |
| | | **MagAOP-Cell (precision)** | **0.5161** | **0.6293** | **0.3334** | **0.8471** | **0.5853** | **0.01241** |
| | | MagAOP-Cell (Pareto) | 0.5127 | 0.6257 | 0.3321 | 0.8402 | 0.5890 | 0.01314 |
| | | Ungated neural variant | 0.5094 | 0.6086 | 0.3088 | 0.8345 | 0.6120 | 0.01361 |
| Adamson vs GEARS (covered) | 82 | GEARS v0.1.2 | 0.4038 | 0.5674 | 0.2821 | 0.7872 | 0.5799 | 0.01351 |
| | | **MagAOP-Cell (precision)** | **0.5208** | **0.6335** | **0.3205** | **0.8512** | **0.5849** | **0.01279** |
| RPE1 (core) | 1,928 | Perturbation mean | 0.5811 | 0.6617 | 0.0000 | 0.8456 | 0.5004 | 0.03679 |
| | | Linear ridge | 0.5827 | 0.6657 | 0.1966 | 0.8455 | 0.5473 | 0.03417 |
| | | **MagAOP-Cell (precision)** | **0.5891** | **0.6698** | **0.2422** | **0.8470** | **0.5650** | **0.03285** |
| | | MagAOP-Cell (Pareto) | 0.5883 | 0.6706 | 0.2446 | 0.8480 | 0.5765 | 0.03288 |
| | | Ungated neural variant | 0.5807 | 0.6685 | 0.2324 | 0.8458 | 0.5880 | 0.03517 |
| RPE1 shared targets (no transfer) | 1,628 | Linear ridge | 0.6128 | 0.7022 | 0.2162 | 0.8631 | 0.5655 | 0.03475 |
| | | **MagAOP-Cell (precision)** | **0.6185** | **0.7030** | **0.2566** | **0.8632** | **0.5711** | **0.03392** |
| RPE1 + K562 prior | 1,628 | Linear ridge + K562 prior | 0.6532 | 0.7479 | 0.5322 | 0.8847 | 0.7447 | 0.02347 |
| | | **MagAOP-Cell (precision)** | **0.6607** | **0.7497** | **0.5674** | **0.8856** | **0.7571** | **0.02162** |
| | | MagAOP-Cell (Pareto) | 0.6593 | 0.7528 | 0.5695 | 0.8842 | 0.7716 | 0.02146 |
| K562 + GenePT | 1,820 | Linear ridge + GenePT | 0.3472 | 0.4788 | 0.2552 | 0.7547 | 0.5733 | 0.01020 |
| | | **MagAOP-Cell (precision)** | **0.3911** | **0.5220** | **0.3373** | **0.7750** | **0.6071** | **0.00940** |
| K562 + GenePT matched control | 1,820 | MagAOP-Cell (no FM) | 0.3363 | 0.4582 | 0.2223 | 0.7429 | 0.5663 | 0.01042 |
| RPE1 + GenePT | 1,914 | Linear ridge + GenePT | 0.5919 | 0.6819 | 0.2763 | 0.8515 | 0.5812 | 0.03191 |
| | | **MagAOP-Cell (precision)** | **0.6035** | **0.6909** | **0.3751** | **0.8575** | **0.6183** | **0.02923** |
| RPE1 + GenePT matched control | 1,914 | MagAOP-Cell (no FM) | 0.5883 | 0.6696 | 0.2426 | 0.8479 | 0.5676 | 0.03279 |
| Adamson + GenePT | 87 | Linear ridge + GenePT | 0.5357 | 0.6683 | 0.3284 | 0.8575 | 0.6168 | 0.01142 |
| | | **MagAOP-Cell (precision)** | **0.5598** | **0.6724** | **0.4493** | **0.8695** | **0.6185** | **0.01110** |
| Norman + GenePT | 230 | Linear ridge + GenePT | 0.6964 | 0.7687 | 0.5619 | 0.9022 | 0.7252 | 0.01220 |
| | | **MagAOP-Cell (precision)** | **0.8012** | **0.8546** | **0.6958** | **0.9496** | **0.8459** | **0.00815** |
| K562 + scGPT | 1,805 | Linear ridge + scGPT | 0.3236 | 0.4548 | 0.2121 | 0.7424 | 0.5557 | 0.01054 |
| | | **MagAOP-Cell (precision)** | **0.3464** | **0.4728** | **0.2595** | **0.7487** | **0.5725** | **0.01017** |
| K562 + scGPT matched control | 1,805 | MagAOP-Cell (no FM) | 0.3310 | 0.4538 | 0.2162 | 0.7392 | 0.5627 | 0.01043 |
| RPE1 + scGPT | 1,901 | Linear ridge + scGPT | 0.5828 | 0.6677 | 0.2310 | 0.8470 | 0.5615 | 0.03268 |
| | | **MagAOP-Cell (precision)** | **0.5905** | **0.6730** | **0.2816** | **0.8494** | **0.5823** | **0.03129** |
| RPE1 + scGPT matched control | 1,901 | MagAOP-Cell (no FM) | 0.5882 | 0.6701 | 0.2541 | 0.8484 | 0.5692 | 0.03240 |
| Adamson + scGPT | 76 | Linear ridge + scGPT | 0.2900 | 0.3530 | 0.1382 | 0.6855 | 0.5585 | 0.01709 |
| | | **MagAOP-Cell (precision)** | **0.5039** | **0.6279** | **0.2350** | **0.8507** | **0.5398** | **0.01042** |
| Adamson + scGPT matched control | 76 | MagAOP-Cell (no FM) | 0.4930 | 0.6151 | 0.1888 | 0.8447 | 0.5293 | 0.01063 |
| Norman + scGPT | 225 | Linear ridge + scGPT | 0.7139 | 0.7861 | 0.5537 | 0.9120 | 0.7168 | 0.01214 |
| | | **MagAOP-Cell (precision)** | **0.8005** | **0.8550** | **0.6687** | **0.9511** | **0.8364** | **0.00858** |
| Norman + scGPT matched control | 225 | MagAOP-Cell (no FM) | 0.8007 | 0.8548 | 0.6673 | 0.9504 | 0.8382 | 0.00856 |

---

## Supplementary Table 2: Holm–Bonferroni Corrected Paired Perturbation Statistics

Two-sided Wilcoxon signed-rank test across independent perturbations with Holm–Bonferroni correction and 10,000-resample stratified bootstrap 95% confidence intervals (MagAOP-Cell precision mode minus the stated baseline).

| Benchmark | Baseline | Metric | Gain | 95% CI | Win rate | $P_{\mathrm{Holm}}$ |
|---|---|---|---:|---|---:|---:|
| K562 (core) | Linear ridge | Pearson Δ | +0.0151 | +0.0121 to +0.0183 | 0.58 | $8.81\times 10^{-18}$ |
| | Linear ridge | Centered Pearson | +0.0238 | +0.0176 to +0.0300 | 0.58 | $1.18\times 10^{-13}$ |
| | Linear ridge | PDS | +0.0257 | +0.0221 to +0.0295 | 0.57 | $1.28\times 10^{-40}$ |
| Norman et al. (core) | Additive | Pearson Δ | +0.0793 | +0.0603 to +0.1005 | 0.84 | $4.99\times 10^{-22}$ |
| | Additive | Centered Pearson | +0.1282 | +0.0952 to +0.1621 | 0.77 | $1.17\times 10^{-16}$ |
| | Additive | PDS | +0.0812 | +0.0522 to +0.1107 | 0.46 | $3.05\times 10^{-6}$ |
| Norman vs GEARS | GEARS v0.1.2 | Pearson Δ | +0.1375 | +0.1197 to +0.1566 | 0.93 | $2.89\times 10^{-32}$ |
| | GEARS v0.1.2 | Centered Pearson | +0.1598 | +0.1262 to +0.1933 | 0.81 | $1.35\times 10^{-17}$ |
| | GEARS v0.1.2 | PDS | +0.0927 | +0.0624 to +0.1236 | 0.61 | $1.10\times 10^{-8}$ |
| Adamson et al. (core) | Linear ridge | Pearson Δ | +0.0731 | +0.0413 to +0.1088 | 0.69 | $9.71\times 10^{-5}$ |
| | Linear ridge | Centered Pearson | +0.1028 | +0.0497 to +0.1618 | 0.68 | $1.57\times 10^{-3}$ |
| | Linear ridge | PDS | +0.0096 | −0.0210 to +0.0400 | 0.31 | 0.610 (n.s.) |
| Adamson vs GEARS | GEARS v0.1.2 | Pearson Δ | +0.1169 | +0.0873 to +0.1472 | 0.80 | $4.94\times 10^{-9}$ |
| | GEARS v0.1.2 | Centered Pearson | +0.0384 | −0.0738 to +0.1506 | 0.57 | 1.00 (n.s.) |
| | GEARS v0.1.2 | PDS | +0.0050 | −0.0381 to +0.0491 | 0.24 | 1.00 (n.s.) |
| RPE1 (core) | Linear ridge | Pearson Δ | +0.0063 | +0.0047 to +0.0081 | 0.61 | $3.62\times 10^{-24}$ |
| | Linear ridge | Centered Pearson | +0.0456 | +0.0314 to +0.0597 | 0.61 | $5.72\times 10^{-18}$ |
| | Linear ridge | PDS | +0.0177 | +0.0131 to +0.0222 | 0.55 | $7.01\times 10^{-14}$ |
| RPE1 shared targets | Linear ridge | PDS | +0.0056 | +0.0003 to +0.0112 | 0.48 | 0.892 (n.s.) |
| RPE1 + K562 prior | Linear ridge + K562 prior | Pearson Δ | +0.0075 | +0.0052 to +0.0099 | 0.66 | $2.42\times 10^{-28}$ |
| | Linear ridge + K562 prior | Centered Pearson | +0.0352 | +0.0269 to +0.0435 | 0.67 | $1.80\times 10^{-33}$ |
| | Linear ridge + K562 prior | PDS | +0.0124 | +0.0069 to +0.0181 | 0.52 | $9.79\times 10^{-6}$ |
| K562 + GenePT | Linear ridge + GenePT | Centered Pearson | +0.0821 | +0.0739 to +0.0904 | 0.72 | $4.78\times 10^{-89}$ |
| RPE1 + GenePT | Linear ridge + GenePT | Centered Pearson | +0.0988 | +0.0838 to +0.1140 | 0.68 | $5.15\times 10^{-51}$ |
| Adamson + GenePT | Linear ridge + GenePT | Centered Pearson | +0.1209 | +0.0409 to +0.2024 | 0.59 | 0.121 (n.s.) |
| Norman + GenePT | Linear ridge + GenePT | Centered Pearson | +0.1339 | +0.1037 to +0.1641 | 0.83 | $4.14\times 10^{-21}$ |
| K562 + scGPT | Linear ridge + scGPT | Centered Pearson | +0.0475 | +0.0402 to +0.0548 | 0.64 | $1.78\times 10^{-40}$ |
| RPE1 + scGPT | Linear ridge + scGPT | Centered Pearson | +0.0506 | +0.0354 to +0.0659 | 0.64 | $1.29\times 10^{-21}$ |
| Adamson + scGPT | Linear ridge + scGPT | Centered Pearson | +0.0968 | +0.0278 to +0.1660 | 0.59 | 0.159 (n.s.) |
| Norman + scGPT | Linear ridge + scGPT | Centered Pearson | +0.1150 | +0.0854 to +0.1449 | 0.82 | $4.87\times 10^{-17}$ |

---

## Supplementary Table 3: Dataset Metadata and Pretrained Embedding Coverage

| Dataset | Total cells | Controls | Batches | Feature genes | Panel genes | Perturbations | Cis targets in panel |
|---|---:|---:|---:|---:|---:|---:|---:|
| Replogle 2022 K562 essential | — | — | — | — | 512 | 1,835 | — |
| Norman et al. 2019 CRISPRa | 111,445 | 11,855 | 8 | 8,047 | 512 | 230 (129 multi) | 0 (dropped) |
| Adamson et al. 2016 UPR | 62,724 | 7,295 | 1 | 8,005 | 512 | 87 (0 multi) | 10 |
| Replogle 2022 RPE1 essential | 247,914 | 11,485 | 56 | 8,076 | 512 | 1,928 (0 multi) | 132 |

- **GenePT coverage**: PCA-128 projection from the GenePT Ada text embedding resource (Zenodo record 10833191) covers **7,670 / 10,309** union dataset genes (**74.4%**).
- **scGPT coverage**: PCA-128 projection from the scGPT human gene-token embedding matrix covers **9,180 / 10,309** union dataset genes (**89.0%**).
