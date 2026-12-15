# Pathway-informed spectral-neural perturbation prediction with out-of-fold certification

[Author 1 Name]¹\*, [Author 2 Name]¹, [Corresponding Author Name]¹\*

¹[Department / Institution Placeholder, City, Country]  
\*e-mail: [corresponding.author@institution.edu]

---

## Abstract

Predicting transcriptional responses to genetic perturbations requires separating perturbation-specific signal from shared systematic stress responses while avoiding overconfident extrapolation. Here we present **MagAOP-Cell**, a two-stage hybrid framework that pairs analytical multi-kernel spectral ridge regression over pathway-derived, co-expression, and external gene-representation graphs with a stop-gradient neural residual gated out-of-fold by a Student-$t$ lower-confidence-bound criterion (Co-RSI). After freezing all model code via cryptographic SHA-256 checksums prior to external evaluation, we benchmarked MagAOP-Cell in fivefold perturbation cross-validation across four CRISPR screens (`K562`, $n=1,835$; `Norman 2019`, $n=230$; `Adamson 2016`, $n=87$; `RPE1`, $n=1,928$) and cross-cell-line `K562 -> RPE1` transfer ($n=1,628$). MagAOP-Cell outperformed linear ridge in Systema-debiased centered Pearson correlation (`cPCC`) across all four datasets (`0.223` vs `0.199` on K562, $p_{\mathrm{Holm}}=1.18\times 10^{-13}$; `0.689` vs `0.547` on Norman; `0.333` vs `0.231` on Adamson; `0.242` vs `0.197` on RPE1) and surpassed official `GEARS 0.1.2` on Norman (`dPCC` `0.800` vs `0.662`, `cPCC` `0.694` vs `0.534`, $p_{\mathrm{Holm}}=1.35\times 10^{-17}$). Incorporating cross-cell `K562` priors or `GenePT`/`scGPT` embeddings yielded further significant gains, while `Co-RSI` conservatively promoted neural residuals in 7/30 core folds and non-significant contrasts (such as Adamson `PDS` and `cPCC` vs `GEARS`) are reported alongside modest global `RPE1` `dPCC` lift (`+0.0063`).

---

## Main

Single-cell CRISPR perturbation atlases now profile hundreds of thousands of cells across genetic knockdowns and activations, creating an opportunity to train predictive models of cellular state transitions in silico¹–⁵. Yet systematic benchmarking has shown that complex deep-learning architectures frequently fail to outperform simple linear baselines when evaluated on unseen perturbations⁶,⁷. A central confounding factor is systematic transcriptional variation—shared stress, viability, or assay responses common across perturbations—which inflates uncentered correlation metrics even when perturbation-specific target regulation is poorly predicted⁷. At the same time, purely parametric neural models trained on small perturbation cohorts often overfit training targets and degrade relative to regularized linear or kernel estimators on rare or out-of-distribution perturbations.

To address both overfitting and missing mechanistic inductive bias, we developed **MagAOP-Cell**, a hybrid spectral-neural architecture governed by a statistical out-of-fold promotion gate (Fig. 1). In **Stage 1**, MagAOP-Cell constructs positive semi-definite (PSD) similarity kernels across perturbed genes using three complementary biological priors: (i) an unperturbed control-cell co-expression covariance and PCA subspace, (ii) a sparse signed regulatory graph curated from 13 mechanistic Adverse Outcome Pathway (AOP)¹³ key-event rules smoothed via a regularized graph inverse-resolvent kernel $(I - \lambda W)^{-1}$ (termed an Ising-resolvent field by analogy to coupled spin susceptibilities), and (iii) optional external representation fields derived from another cell line or pretrained foundation models (`GenePT`¹⁰ or `scGPT`⁸). Closed-form leave-one-out ridge regression yields exact analytical predictions across kernel channels, which are combined via non-negative weights tuned between geometric mean-squared accuracy (precision mode) and contrastive target discrimination (Pareto mode).

In **Stage 2**, a compact residual neural network (`MagAOPCell`, 355,482 parameters in the single variational encoder configuration) receives Stage-1 predictions under a strict stop-gradient detach and learns nonlinear residuals using skew-symmetric orthogonal latent mixing (`ExactGivensLarmor`, analogous to Larmor precession) and an antisymmetric attention readout (`DipoleFieldHead`). Rather than trusting the neural residual unconditionally, a certified out-of-fold Student-$t$ lower-confidence-bound test (**Co-RSI**, certified recursive self-improvement) checks whether blending Stage-2 residuals strictly improves held-out cross-validation performance by a margin $\tau$; otherwise, inference abstains safely back to the analytical Stage-1 predictor (Fig. 1c). Crucially, to eliminate adaptive hypothesis reuse after method development on a 367-target `K562` development split, we cryptographically froze the five core model modules (`aop_ising.py`, `losses.py`, `model.py`, `rsi.py`, `trainer.py` via `FROZEN.json`) before running any external dataset, baseline, or transfer evaluation.

![Overview of MagAOP-Cell](figures/nm_fig1_overview.png)
**Fig. 1 | Architecture and certified evaluation pipeline of MagAOP-Cell.** **a**, Multi-channel gene-graph priors constructed from control cells, 13 signed AOP regulatory rules smoothed by a graph inverse-resolvent operator, and optional external feature fields (`K562` transfer factors, `GenePT`, or `scGPT`). **b**, Two-stage hybrid estimator pairing closed-form leave-one-out multi-kernel ridge regression (Stage 1) with a stop-gradient neural residual module using skew-symmetric orthogonal mixing and antisymmetric attention (Stage 2). **c**, Out-of-fold Co-RSI Student-$t$ lower-confidence-bound gate promoting Stage-2 residuals only when inner cross-validation confirms significant improvement (7/30 core folds promoted), evaluated under a frozen-code SHA-256 manifest (`FROZEN.json`).

---

## Results

### Cross-dataset generalization across CRISPRi and CRISPRa screens

We evaluated the frozen MagAOP-Cell pipeline under uniform hash-ordered fivefold perturbation cross-validation across four single-cell CRISPR datasets spanning distinct cell types and modalities (Table 1; Fig. 2): `Replogle 2022 K562` essential CRISPRi ($n=1,835$ perturbations, 512-gene panel)³, `Norman 2019 K562` CRISPRa single and combinatorial perturbations ($n=230$ perturbations, 111,445 cells, with targeted genes excluded from the 512-gene readout panel)⁴, `Adamson 2016 K562` unfolded-protein-response CRISPRi ($n=87$ perturbations, 62,724 cells)⁵, and `Replogle 2022 RPE1` essential CRISPRi ($n=1,928$ perturbations, 247,914 cells)³. To guard against systematic response inflation, we track both uncentered `pearson_delta` (`dPCC`), differential-gene `pearson_delta_de`, and the Systema-style perturbation-mean-subtracted `centered_pearson` (`cPCC`), alongside contrastive perturbation discrimination score (`PDS`) and mean squared error (`MSE`) (Methods).

Across all four datasets, MagAOP-Cell in its primary precision-gated configuration (`magaop_precision_corsi`) significantly outperformed linear ridge (`linear`) and perturbation-mean (`mean`) baselines on perturbation-specific `cPCC` and global `dPCC` (Fig. 2a,b; Table 1). On `K562` ($n=1,835$), MagAOP-Cell achieved `dPCC = 0.3345` vs `0.3193` for linear (`+0.0151`, 95% CI `[+0.0121, +0.0183]`, $p_{\mathrm{Holm}} = 8.81\times 10^{-18}$), `cPCC = 0.2228` vs `0.1991` (`+0.0238`, $p_{\mathrm{Holm}} = 1.18\times 10^{-13}$), and `PDS = 0.5648` vs `0.5391` (`+0.0257`, $p_{\mathrm{Holm}} = 1.28\times 10^{-40}$). On `Norman 2019` ($n=230$), MagAOP-Cell reached `dPCC = 0.8005`, `cPCC = 0.6893`, and `PDS = 0.8499`, improving over linear ridge (`dPCC = 0.7120`, `cPCC = 0.5466`, `PDS = 0.7216`) as well as the additive single-perturbation baseline (`dPCC = 0.7212`, `cPCC = 0.5610`, `PDS = 0.7688`; all $p_{\mathrm{Holm}} \le 3.05\times 10^{-6}$). On `Adamson 2016` ($n=87$), linear ridge actually degraded below the perturbation mean (`dPCC = 0.4430` vs `0.4859`) owing to small training fold size, whereas MagAOP-Cell recovered to `dPCC = 0.5161` (`+0.0731` over linear, $p_{\mathrm{Holm}} = 9.71\times 10^{-5}$; `+0.0302` over mean, $p_{\mathrm{Holm}} = 1.52\times 10^{-2}$) and `cPCC = 0.3334` (`+0.1028` over linear, $p_{\mathrm{Holm}} = 1.57\times 10^{-3}$). On non-transformed `RPE1` cells ($n=1,928$), global `dPCC` gain over linear ridge was numerically modest (`0.5891` vs `0.5827`, `+0.0063`, $p_{\mathrm{Holm}} = 3.62\times 10^{-24}$), while `cPCC` increased by `+0.0456` (`0.2422` vs `0.1966`, $p_{\mathrm{Holm}} = 5.72\times 10^{-18}$) and `PDS` increased by `+0.0177` (`0.5650` vs `0.5473`, $p_{\mathrm{Holm}} = 7.01\times 10^{-14}$).

We next compared MagAOP-Cell directly against the official `cell-gears` (`v0.1.2`)¹¹ implementation under the identical fivefold CV partitions on the perturbations covered by GEARS's curated gene graph (`Norman`, $n=228/230$; `Adamson`, $n=82/87$; Fig. 2d). On `Norman` ($n=228$), MagAOP-Cell outperformed GEARS across every metric: `dPCC` `0.7999` vs `0.6623` (`+0.1375`, 95% CI `[+0.1197, +0.1566]`, $p_{\mathrm{Holm}} = 2.89\times 10^{-32}$), `cPCC` `0.6940` vs `0.5342` (`+0.1598`, 95% CI `[+0.1262, +0.1933]`, $p_{\mathrm{Holm}} = 1.35\times 10^{-17}$), `PDS` `0.8515` vs `0.7587` (`+0.0927`, $p_{\mathrm{Holm}} = 1.10\times 10^{-8}$), and `MSE` `0.00821` vs `0.01129`. On `Adamson` ($n=82$), MagAOP-Cell achieved higher `dPCC` than GEARS (`0.5208` vs `0.4038`, `+0.1169`, $p_{\mathrm{Holm}} = 4.94\times 10^{-9}$) and lower `MSE` (`0.01279` vs `0.01351`), whereas gains in `cPCC` (`0.3205` vs `0.2821`, `+0.0384`, 95% CI `[-0.0738, +0.1506]`, $p_{\mathrm{Holm}} = 1.00$) and `PDS` (`0.5849` vs `0.5799`, `+0.0050`, $p_{\mathrm{Holm}} = 1.00$) were statistically non-significant at $n=82$.

| Dataset & Split | Baseline / Model | `dPCC` | `dPCC_DE` | `cPCC` | `Dir_DE` | `PDS` | `MSE` |
|---|---|---:|---:|---:|---:|---:|---:|
| **K562** ($n=1,835$) | Perturbation Mean | 0.2785 | 0.4002 | 0.0000 | 0.7154 | 0.5015 | 0.01148 |
| | Linear (ridge) | 0.3193 | 0.4459 | 0.1991 | 0.7375 | 0.5391 | 0.01077 |
| | MagAOP-E2E (ungated) | 0.3162 | 0.4303 | 0.2258 | 0.7307 | **0.5997** | 0.01114 |
| | **MagAOP-Cell (Prec.)** | **0.3345** | **0.4583** | **0.2228** | **0.7422** | 0.5648 | **0.01049** |
| **Norman** ($n=230$) | Perturbation Mean | 0.5551 | 0.5911 | 0.0000 | 0.8224 | 0.5000 | 0.01864 |
| | Linear (ridge) | 0.7120 | 0.7744 | 0.5466 | 0.9061 | 0.7216 | 0.01252 |
| | Additive (seen singles) | 0.7212 | 0.7849 | 0.5610 | 0.9126 | 0.7688 | 0.01166 |
| | **MagAOP-Cell (Prec.)** | **0.8005** | **0.8524** | **0.6893** | **0.9511** | **0.8499** | **0.00820** |
| **Norman-GEARS** ($n=228$) | GEARS (v0.1.2) | 0.6623 | 0.7632 | 0.5342 | 0.8982 | 0.7587 | 0.01129 |
| | **MagAOP-Cell (Prec.)** | **0.7999** | **0.8518** | **0.6940** | **0.9509** | **0.8515** | **0.00821** |
| **Adamson** ($n=87$) | Perturbation Mean | 0.4859 | 0.6136 | 0.0000 | 0.8402 | 0.5013 | 0.01315 |
| | Linear (ridge) | 0.4430 | 0.5563 | 0.2306 | 0.7954 | 0.5757 | 0.01492 |
| | **MagAOP-Cell (Prec.)** | **0.5161** | **0.6293** | **0.3334** | **0.8471** | **0.5853** | **0.01241** |
| **Adamson-GEARS** ($n=82$) | GEARS (v0.1.2) | 0.4038 | 0.5674 | 0.2821 | 0.7872 | 0.5799 | 0.01351 |
| | **MagAOP-Cell (Prec.)** | **0.5208** | **0.6335** | **0.3205** | **0.8512** | **0.5849** | **0.01279** |
| **RPE1** ($n=1,928$) | Perturbation Mean | 0.5811 | 0.6617 | 0.0000 | 0.8456 | 0.5004 | 0.03679 |
| | Linear (ridge) | 0.5827 | 0.6657 | 0.1966 | 0.8455 | 0.5473 | 0.03417 |
| | **MagAOP-Cell (Prec.)** | **0.5891** | **0.6698** | **0.2422** | **0.8470** | **0.5650** | **0.03285** |

**Table 1 | Summary of fivefold cross-validation performance across frozen external benchmarks.** `dPCC`: Pearson delta correlation; `dPCC_DE`: Pearson delta on top 20 differentially expressed genes; `cPCC`: Systema-style perturbation-centered Pearson; `Dir_DE`: directional sign accuracy on top 20 DE genes; `PDS`: perturbation discrimination score; `MSE`: mean squared error. Bold highlights the best primary precision vs baseline result per block (`magaop_pareto_corsi` trades slightly higher `PDS` for slightly higher `MSE`; full variant tables in Supplementary Table 1).

![Cross-dataset 5-fold CV performance](figures/nm_fig2_cross_dataset.png)
**Fig. 2 | Cross-dataset perturbation prediction across four CRISPR screens and official GEARS benchmarks.** **a**, Systema-debiased centered Pearson (`cPCC`) comparing linear ridge, ungated end-to-end neural (`MagAOP-E2E`), and primary precision-gated `MagAOP-Cell`. **b**, Global delta correlation (`dPCC`) vs perturbation mean and linear ridge. **c**, Perturbation discrimination score (`PDS`) for precision (`Prec.`) and contrastive (`Pareto`) variants; dashed line marks random ranking (`0.5`). **d**, Head-to-head comparison against official `GEARS (0.1.2)` on covered perturbations in `Norman 2019` ($n=228$) and `Adamson 2016` ($n=82$).

---

### Combinatorial perturbation generalization with held-out target genes

In combinatorial CRISPRa screens, predicting expression changes without cheating via cis-target readout leakage requires excluding all targeted genes from the readout panel (`norman_meta.json`: `n_cis_in_panel = 0`, `dropped_targets_from_panel = True`). Stratified by perturbation novelty on `Norman 2019` ($n=230$; Fig. 3a–c), `MagAOP-Cell` improved over both linear ridge and the single-gene additive composition across all four difficulty strata: unseen single perturbations (`single`, $n=101$: `dPCC` `0.7026` vs `0.5870`, `cPCC` `0.5348` vs `0.3517`), double perturbations where neither gene was perturbed during training (`combo_seen0`, $n=18$: `dPCC` `0.8278` vs `0.7086`, `cPCC` `0.7632` vs `0.6176`, `PDS` `0.8333` vs `0.6753`), one-seen combinations (`combo_seen1`, $n=66$: `dPCC` `0.8704` vs `0.8097`, `cPCC` `0.7941` vs `0.6799`, `PDS` `0.8997` vs `0.7074`), and two-seen combinations (`combo_seen2`, $n=45$: `dPCC` `0.9070` vs `0.8977` additive and `0.8507` linear, `cPCC` `0.8529` vs `0.8339` additive). Notably, an additive sum of seen single profiles remained competitive on `combo_seen2` `PDS` (`0.966` range vs `0.916` for precision MagAOP), reflecting strong additive dosage effects when both individual guides were observed in training. On the per-perturbation `GEARS`-covered Norman subset ($n=228$; 100 singles, 128 combos; Fig. 3d), MagAOP-Cell outperformed `GEARS` on `81.1%` of perturbations (`185/228`) in `cPCC` (`+0.1598`, $p_{\mathrm{Holm}} = 1.35\times 10^{-17}$) and `93%` in `dPCC` (`+0.1375`, $p_{\mathrm{Holm}} = 2.89\times 10^{-32}$).

![Norman 2019 combinatorial perturbation breakdown](figures/nm_fig3_norman_subgroups.png)
**Fig. 3 | Combinatorial generalization on Norman 2019 with targeted genes excluded from the readout panel.** **a–c**, Subgroup performance across single perturbations ($n=101$) and two-gene combinations with zero (`combo_seen0`, $n=18$), one (`combo_seen1`, $n=66$), or two (`combo_seen2`, $n=45$) perturbed genes seen in training folds for `dPCC` (**a**), `cPCC` (**b**), and `PDS` (**c**). **d**, Per-perturbation `cPCC` comparison between `MagAOP-Cell` and official `GEARS (0.1.2)` across `Norman` ($n=228$: 100 singles, blue circles; 128 combos, green triangles).

---

### Cross-cell-line prior transfer and foundation-model plug-in compatibility

A practical advantage of Stage-1 multi-kernel spectral integration is modularity: external gene-level prior representations can be supplied as an additional kernel channel without retraining neural weights from scratch or altering Stage-2 gating. First, we evaluated cross-cell-line prior transfer from `K562` to `RPE1` across all $n=1,628$ shared target genes, keeping `RPE1` training and test splits identical (`rpe1_shared` vs `rpe1_transfer`; Fig. 4a). Providing `K562` perturbation latent factors lifted `MagAOP-Cell` from `dPCC = 0.6185`, `cPCC = 0.2566`, `PDS = 0.5711` (`RPE1`-only) to `dPCC = 0.6607`, `cPCC = 0.5674`, `PDS = 0.7571` (`MSE` reduced from `0.03392` to `0.02162`), while also beating the linear transfer baseline supplied with the identical `K562` factors (`linear_transfer`: `dPCC = 0.6532`, `cPCC = 0.5322`, `PDS = 0.7447`; paired gain vs `linear_transfer`: `dPCC +0.0075` $p_{\mathrm{Holm}} = 2.42\times 10^{-28}$, `cPCC +0.0352` $p_{\mathrm{Holm}} = 1.80\times 10^{-33}$, `PDS +0.0124` $p_{\mathrm{Holm}} = 9.79\times 10^{-6}$). Note that in the matched `RPE1`-only subset (`n=1,628`), the `PDS` difference vs plain linear ridge (`0.5711` vs `0.5655`) was non-significant ($p_{\mathrm{Holm}} = 0.892$).

Second, we tested plug-in integration of 128-dimensional gene embeddings from two biological foundation paradigms—literature text embeddings from `GenePT`¹⁰ (`7,670/10,309` union dataset genes covered, `74.4%`) and static gene token embeddings from `scGPT`⁸ (`9,180/10,309` genes covered, `89.0%`)—using matched `*_shared` no-embedding controls on the exact covered perturbation subsets (Fig. 4b,c). Adding `GenePT` embeddings boosted both linear models and MagAOP-Cell across every dataset, with `MagAOP + GenePT` outperforming both `Linear + GenePT` (`linear_transfer`) and `MagAOP (no FM)`: on `K562` ($n=1,820$), `cPCC` rose from `0.2223` (`shared`) and `0.2552` (`Linear + GenePT`) to `0.3373` (`dPCC = 0.3911`, `PDS = 0.6071`; gain vs `Linear + GenePT` `+0.0821`, $p_{\mathrm{Holm}} = 4.78\times 10^{-89}$); on `RPE1` ($n=1,914$), `cPCC` rose from `0.2426` (`shared`) and `0.2763` (`Linear + GenePT`) to `0.3751` (`+0.0988` vs `Linear + GenePT`, $p_{\mathrm{Holm}} = 5.15\times 10^{-51}$); and on `Adamson` ($n=87$) and `Norman` ($n=230$), `cPCC` reached `0.4493` and `0.6958`, respectively (though the `+0.1209` `cPCC` difference vs `Linear + GenePT` on small `Adamson` $n=87$ did not reach significance after Holm correction, $p_{\mathrm{Holm}} = 0.121$). Static `scGPT` gene token embeddings delivered smaller but positive gains over `shared` controls on `K562` (`n=1,805`: `cPCC` `0.2595` vs `0.2162` shared and `0.2121` `Linear + scGPT`, $p_{\mathrm{Holm}} = 1.78\times 10^{-40}$) and `RPE1` (`n=1,901`: `0.2816` vs `0.2541` shared and `0.2310` `Linear + scGPT`, $p_{\mathrm{Holm}} = 1.29\times 10^{-21}$). Thus, MagAOP-Cell serves as an effective pathway-regularized readout and fusion scaffold that amplifies pretrained gene representations rather than competing with them.

![Cross-cell-line transfer and foundation-model plug-in fields](figures/nm_fig4_transfer_and_fm.png)
**Fig. 4 | Cross-cell-line prior transfer and foundation-model embedding plug-in results.** **a**, Fivefold CV on shared `K562`/`RPE1` targets ($n=1,628$) comparing `RPE1`-only models (`cv_rpe1_shared`) against `K562` factor-augmented transfer models (`cv_rpe1_transfer`). **b,c**, Centered Pearson (`cPCC`) using plug-in 128-dimensional `GenePT` (**b**) or static `scGPT` (**c**) gene embedding kernels compared against matched-coverage `MagAOP (no FM)` controls (`*_shared`) and `Linear + FM` (`linear_transfer`).

---

### Perturbation-level hypothesis testing, gating behavior, and component attribution

Because cells or genes from the same perturbation are correlated, all statistical tests were executed strictly with perturbations as the independent unit (`stats_external.py`) using two-sided Wilcoxon signed-rank tests with Holm–Bonferroni family-wise error control and 2,000-resample stratified percentile bootstrap confidence intervals (Fig. 5). Summary forest plots highlight consistent perturbation-level improvements alongside cases where finite sample size or conservative baselines leave contrasts non-significant—specifically `Adamson` `cPCC` vs `GEARS` (`n=82`, `+0.0384`, 95% CI `[-0.0738, +0.1506]`, $p_{\mathrm{Holm}} = 1.00$) and `Adamson` `PDS` vs `linear` (`+0.0096`, $p_{\mathrm{Holm}} = 0.610$).

Inspecting internal Stage-2 Co-RSI gating logs across all cross-validation folds explained why MagAOP-Cell resists neural overfitting on noisy or small screens (Fig. 6a). Across the six core 5-fold CV benchmarks (30 folds total), Co-RSI promoted the neural residual in only `7/30` folds (`2/5` on `K562`, `3/5` on `Norman`, `0/5` on `Adamson`, `1/5` on `RPE1`, `1/5` on `RPE1-shared`, and `0/5` on `RPE1-transfer`; across all 22 5-fold runs including FM/shared suites, `23/110` folds were promoted). Whenever inner cross-validation could not certify a strictly positive Student-$t$ LCB gain, Co-RSI abstained cleanly to Stage 1, avoiding the degradation seen when running the neural branch ungated (`MagAOP-E2E` dropped below linear on `K562` `dPCC`, `0.3162` vs `0.3193`, and on `RPE1` `dPCC`, `0.5807` vs `0.5827`). In legacy component ablations conducted during architecture development on the `K562` 367-target split (`exp14`; Fig. 6b), removing the Stage-1 + Co-RSI hybrid (`Pure neural E2E`) produced by far the largest drop (`-21.15 x 10^-3` `dPCC`), followed by removing the AOP pathway prior kernel (`-2.05 x 10^-3`) and removing the stop-gradient bridge (`-1.01 x 10^-3`), whereas removing skew-symmetric Givens-Larmor mixing (`-0.04 x 10^-3`) or replacing antisymmetric attention with standard positive attention (`+0.73 x 10^-3`) had negligible or slightly positive impact on `dPCC`.

![Perturbation-level paired statistical contrasts](figures/nm_fig5_paired_stats.png)
**Fig. 5 | Perturbation-level paired differences and Holm-adjusted significance across benchmarks.** Forest plots show mean paired perturbation difference and 95% stratified bootstrap confidence intervals for `dPCC` (**a**) and `cPCC` (**b**). Teal markers denote $p_{\mathrm{Holm}} < 0.05$ (two-sided Wilcoxon signed-rank test across perturbations); gray marker denotes non-significant contrast (`Adamson` `cPCC` vs `GEARS`, $p_{\mathrm{Holm}}=1.00$).

![Co-RSI gate promotion behavior and development ablation](figures/nm_fig6_gating_ablation.png)
**Fig. 6 | Conservative Co-RSI gating behavior and development-set component attribution.** **a**, Inner CV out-of-fold gain ($\Delta \times 10^{-3}$) per fold across external CV tasks; green points mark Co-RSI-promoted folds where Student-$t$ LCB passed threshold (`n/5` annotated above), and gray points mark safe abstentions falling back to Stage 1. **b**, Component ablation on the development `K562` split (`exp14`, $n=367$ targets), demonstrating that Stage-1 spectral + Co-RSI integration and pathway AOP kernels dominate predictive gain while physics-inspired Stage-2 layers contribute minimally in isolation.

---

## Discussion

Benchmarking across four independent perturbation screens supports three practical conclusions for computational virtual cell modeling. First, analytical multi-kernel ridge estimators combining control-cell covariance, signed pathway priors, and external gene embeddings provide strong, sample-efficient baselines that outperform or match deep graph neural networks (`GEARS`) even on combinatorial CRISPRa perturbations with held-out target genes (`Norman 2019`). Second, evaluating with both global `dPCC` and Systema-style `centered_pearson` exposes real specificity gains that uncentered metrics can compress (`RPE1` `+0.0456` `cPCC` vs `+0.0063` `dPCC`), while showing that foundation-model text embeddings (`GenePT`) integrate synergistically with pathway-smoothed kernels. Third, statistical out-of-fold gating (`Co-RSI`) prevents the overconfident degradation common to end-to-end neural networks (`MagAOP-E2E` on `K562` and `RPE1`), providing built-in abstention when neural residuals are uninformative.

### Limitations

Several limitations should be considered when interpreting these results. First, **not all metric comparisons favor MagAOP-Cell significantly**: on `Adamson 2016` ($n=87$ and `GEARS`-covered $n=82$), `PDS` differences vs linear ridge (`+0.0096`, $p_{\mathrm{Holm}} = 0.610$) and `GEARS` (`+0.0050`, $p_{\mathrm{Holm}} = 1.00$) and `cPCC` vs `GEARS` (`+0.0384`, 95% CI `[-0.0738, +0.1506]`, $p_{\mathrm{Holm}} = 1.00$) were non-significant, as was `PDS` vs linear on `rpe1_shared` (`+0.0056`, $p_{\mathrm{Holm}} = 0.892$). Second, **uncentered global `dPCC` lift on `Replogle RPE1` over linear ridge is modest** (`+0.0063`, `0.5891` vs `0.5827`), indicating that when thousands of single perturbations are available without an external prior field, linear and kernel ridge models capture much of the shared mean response. Third, **Stage-2 Co-RSI abstained in 23 of 30 core CV folds** (promoting `7/30` core folds, and `23/110` across all 22 fivefold runs), and development ablation (`exp14`) showed that physics-named Stage-2 components (`ExactGivensLarmor`, antisymmetric `DipoleFieldHead`) contributed negligibly compared to Stage-1 kernel fusion and AOP priors; we therefore interpret these layers strictly as structured residual parameterizations rather than verified biophysical laws. Fourth, **our legacy `K562` development series (`exp1`–`exp24b`) reused a fixed 367-target split iteratively** (Supplementary Note 1); all primary claims in this paper rely solely on fivefold CV run under the SHA-256 frozen codebase (`FROZEN.json`). Fifth, **`scGPT` was evaluated solely via extracted 128-dimensional static gene token embeddings** rather than full contextual fine-tuning, which was precluded by `torchtext`/binary incompatibility in the cluster environment; full end-to-end foundation-model fine-tuning remains a distinct comparison regime. Finally, all benchmarks here focus on 512-gene variational readout panels under single- or dual-gene CRISPR perturbations rather than whole-transcriptome temporal dynamics or primary patient tissues.

---

## Methods

### Datasets and preprocessing

Four single-cell CRISPR Perturb-seq datasets were processed into harmonized pseudo-bulk perturbation delta matrices (`scripts/prepare_dataset.py`) over a 512-gene highly variable readout panel (`n_panel = 512`) alongside control cell matrices:
- **Replogle 2022 `K562` essential CRISPRi**³ (`k562_essential`): `1,835` single-gene perturbations across the `512`-gene panel (`prepare_k562.py`).
- **Norman 2019 `K562` CRISPRa**⁴ (`NormanWeissman2019_filtered.h5ad`): `111,445` total cells (`11,855` unperturbed controls, `8` batches), `8,047` feature genes, and `230` perturbations (`101` single-gene, `129` two-gene combinations: `18` `combo_seen0`, `66` `combo_seen1`, `45` `combo_seen2` under 5-fold CV). Crucially, all targeted perturbation genes were dropped from the 512-gene readout panel (`n_cis_in_panel = 0`, `dropped_targets_from_panel = True`) so models could not score trivial cis knock-up/knockdown of directly perturbed loci.
- **Adamson 2016 `K562` UPR CRISPRi**⁵ (`AdamsonWeissman2016_GSM2406681_10X010.h5ad`): `62,724` cells (`7,295` controls, `1` batch), `8,005` feature genes, and `87` perturbations (`10` targeted genes retained within the 512-gene panel; `dropped_targets_from_panel = False`).
- **Replogle 2022 `RPE1` essential CRISPRi**³ (`ReplogleWeissman2022_rpe1.h5ad`): `247,914` cells (`11,485` controls, `56` batches), `8,076` feature genes, and `1,928` single-gene perturbations (`132` cis genes in the 512-gene panel).

For cross-cell-line transfer (`rpe1_shared` vs `rpe1_transfer`), both runs evaluated the exact `1,628` perturbation targets shared between `K562` and `RPE1`. Partition assignments used deterministic SHA-256 hash ordering over perturbation names (`make_cv_split`) for reproducible fivefold cross-validation across all methods.

### Frozen-model protocol and safeguards

Prior to processing or inspecting `Norman 2019`, `Adamson 2016`, and `RPE1` benchmarks, all five core algorithm files in `magaop_cell/` were hashed and sealed in `magaop_cell/FROZEN.json` (`frozen_at: 2026-12-11T02:17:03+00:00`) via `scripts/freeze.py`:
- `aop_ising.py` (`020d56f928271ac85c1ec2c7f8beafa1b5b536b331dca5be0111a2f0876d85ab`)
- `losses.py` (`f000beac2beb229eb69e4071434b9628ec1110cf902a3e7ea143418c6f4c2b89`)
- `model.py` (`1cb92586a35cf8f24b359e63c090dd01ac4252064865b9098aa71de953697581`)
- `rsi.py` (`3f723f1f65020714f98f0269586e84d98b6d97f4552d7473ced20b7238569faa`)
- `trainer.py` (`ef188ce8c50041669d81cd2c17853c11653258f7017db89c3f390c001e24e431`)

All external benchmarks used the exact uniform configuration (`folds = 5`, `epochs = 95`, `backbone = vae`, primary output `magaop_precision_corsi`), with `scripts/freeze.py` and `verify_magaop.py` verifying zero post-freeze edits.

### Pathway-informed spectral regression (Stage 1) and neural residual (Stage 2)

For each perturbation, gene features were standardized via RMS scaling (`rms_standardize`), and unperturbed control co-expression covariance and PCA subspaces were computed strictly from control cells (`build_control_aop_basis`). Thirteen signed biological key-event (KE) regulatory rules (curated around proteasome/translation/mitochondrial stress/UPR axes; `aop_ising.py`) defined a directed prior matrix $W$, from which an inverse-resolvent smoothed graph operator $(I - \lambda W)^{-1}$ propagated target-gene priors onto downstream genes (`build_aop_ising_v2_field`). Multi-kernel PSD similarity matrices (`make_psd_kernels`) were formed over (i) linear dot-product and RBF gene-descriptor kernels, (ii) pathway/co-expression inverse-resolvent kernels, and (iii) optional external embedding kernels (cross-cell `K562` factors, `GenePT`, or `scGPT`). Analytical leave-one-out ridge regression (`spectral_rkhs_exact_loo`) evaluated exact closed-form LOO residuals for every kernel bandwidth without inner gradient loops, and non-negative channel weights combined precision-optimal (`MSE`/`dPCC`) and contrastive-optimal (`PDS`) solutions via a geometric Bures–Wasserstein / convex Pareto slider (`ParetoSlider`).

In Stage 2, the neural residual network (`MagAOPCell`, `backbone="vae"`, `355,482` trainable parameters) consumed Stage-1 predictions detached from backpropagation (`stop_grad`), mixed latent channels through an orthogonal skew-symmetric Givens rotation module (`ExactGivensLarmor`), and decoded residual deltas via an antisymmetric attention head (`DipoleFieldHead`) trained with correlation + MAE + contrastive pairwise PDS objectives (`exact_cis_full_dpcc_mae_loss`, `exact_cis_pairwise_l1_pds_loss`). Inner fivefold cross-validation produced out-of-fold Stage-1 + Stage-2 candidate predictions for Co-RSI certification (`certify_outer_gate` in `rsi.py`), which checks whether the paired per-perturbation Student-$t$ lower confidence bound meets threshold $\tau$:

$$\mathrm{LCB}(\Delta) = \bar{\Delta} - t_{n-1,\,1-\alpha}\,\frac{s_\Delta}{\sqrt{n}} \ge \tau$$

When satisfied, Stage-2 predictions are blended; otherwise inference abstains cleanly back to Stage 1.

### Baselines and external foundation-model embeddings

Each fivefold run evaluated three internal baselines (`magaop_cell/baselines.py`) using identical perturbation splits:
1. **`mean` (`mean_baseline`)**: Training-fold mean perturbation delta profile.
2. **`linear` (`ridge_loo`)**: Analytical LOO-tuned $L_2$-regularized ridge regression using target-gene co-expression descriptors (matching Ahlmann-Eltze *et al.*⁶). When external fields (`K562` transfer, `GenePT`, or `scGPT`) are present, **`linear_transfer`** equips the identical analytical linear ridge model with those external features.
3. **`additive` (`additive_combo_baseline`, Norman 2019)**: Sum of training-fold single-gene perturbation deltas for seen two-gene combinations (defaulting to linear ridge for unseen singles/`combo_seen0`).

External benchmarks:
- **Official `GEARS` (`v0.1.2`)**¹¹ (`scripts/run_gears_baseline.py`): Trained on identical fivefold hash-ordered splits for `Norman` (`228/230` perturbations in GEARS's graph) and `Adamson` (`82/87` perturbations).
- **`GenePT` (`128`-dim)**¹⁰ (`scripts/make_fm_field.py`): Projected via PCA-128 from `GenePT_gene_embedding_ada_text.pickle` (Zenodo `10833191`), covering `7,670/10,309` union dataset genes (`74.4%`). Matched `*_shared` controls (`K562 n=1,820`, `RPE1 n=1,914`, `Adamson n=87`, `Norman n=230`) evaluated identical perturbations without FM features.
- **`scGPT` (`128`-dim)**⁸: Projected via PCA-128 from `scGPT_human` static gene token weights (`encoder.embedding.weight`), covering `9,180/10,309` union genes (`89.0%`) with matched `*_shared` controls (`K562 n=1,805`, `RPE1 n=1,901`, `Adamson n=76`, `Norman n=225`). Full `scGPT` transformer fine-tuning was precluded by `torchtext`/PyTorch ABI incompatibility in the compute environment.

### Evaluation metrics and statistical testing

For each test perturbation $i$ with observed mean delta $\mathbf{y}_i \in \mathbb{R}^{512}$ and predicted delta $\hat{\mathbf{y}}_i$:
- **`pearson_delta` (`dPCC`)**: Pearson correlation between $\hat{\mathbf{y}}_i$ and $\mathbf{y}_i$.
- **`pearson_delta_de`**: Pearson correlation restricted to the top 20 differentially expressed genes of perturbation $i$.
- **`centered_pearson` (`cPCC`, Systema⁷)**: Pearson correlation after subtracting the test-fold mean perturbation vector ($\mathbf{y}_i - \bar{\mathbf{y}}$ vs $\hat{\mathbf{y}}_i - \bar{\hat{\mathbf{y}}}$), removing systematic background response.
- **`direction_de`**: Fraction of top 20 DE genes whose predicted sign matches the observed sign.
- **`pds`**: Contrastive rank fraction scoring how closely $\hat{\mathbf{y}}_i$ matches $\mathbf{y}_i$ relative to all other test perturbations.
- **`w2_sq`** (`compute_w2_sq`, used in development ablations): Gaussian Bures–Wasserstein distance after fixing an asymmetric clipping bug present in an earlier draft so both predictions and targets are clipped symmetrically to `[-6.0, 6.0]`.

All significance tests (`scripts/stats_external.py`) used perturbations as independent paired units (`two-sided Wilcoxon signed-rank test`), adjusted via Holm–Bonferroni correction within each contrast family, with 95% confidence intervals computed from 2,000 stratified bootstrap resamples across folds.

---

## Data availability

All external validation datasets are publicly available single-cell Perturb-seq studies: Replogle *et al.* `K562` and `RPE1` essential screens (GWPS/scPerturb²,³), Norman *et al.* 2019 (`NormanWeissman2019_filtered.h5ad`)⁴, and Adamson *et al.* 2016 (`AdamsonWeissman2016_GSM2406681_10X010.h5ad`)²,⁵. Pretrained embeddings were obtained from the official `GenePT` Zenodo deposit (`10833191`)¹⁰ and `scGPT_human` release⁸. Harmonized per-perturbation cross-validation outputs (`.json` and `.npz`) and Holm-adjusted statistical summaries (`stats_all.json`) are archived in the repository under `MagAOP-Cell/results/external/`.

## Code availability

Source code, SHA-256 frozen model manifest (`FROZEN.json`), unit tests (`pytest`), external benchmarking scripts, and the standalone verifier (`verify_magaop.py`) are available at **https://github.com/wuki-creator/AOPscientist** under `MagAOP-Cell/`.

## Acknowledgements and AI disclosure

[Funding and institutional acknowledgements placeholder.] Portions of code engineering, external evaluation pipeline scripting, figure generation, and manuscript editing were assisted by an AI coding assistant (Google Antigravity / Gemini); all experimental outputs, frozen checksums, statistical summaries, and scientific claims were independently verified against raw benchmark artifacts in `results/external/`.

## Author contributions

[Author 1 Name] and [Corresponding Author Name] conceived the study, directed computational experiments, verified all statistical analyses, and approved the final manuscript.

## Competing interests

The authors declare no competing interests.

---

## References

1. Bunne, C. *et al.* How to build the virtual cell with artificial intelligence: priorities and opportunities. *Cell* **187**, 7045–7063 (2024).
2. Peidli, S. *et al.* scPerturb: harmonized single-cell perturbation data. *Nat. Methods* **21**, 531–540 (2024).
3. Replogle, J. M. *et al.* Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. *Cell* **185**, 2559–2575.e28 (2022).
4. Norman, T. M. *et al.* Exploring genetic interaction manifolds constructed from rich single-cell phenotypes. *Science* **365**, 786–793 (2019).
5. Adamson, B. *et al.* A multiplexed single-cell CRISPR screening platform enables systematic dissection of the unfolded protein response. *Cell* **167**, 1867–1882.e21 (2016).
6. Ahlmann-Eltze, C., Huber, W. & Anders, S. Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines. *Nat. Methods* **22**, 1657–1661 (2025).
7. Viñas Torné, R. *et al.* Systema: a framework for evaluating genetic perturbation response prediction beyond systematic variation. *Nat. Biotechnol.* (2025). doi:10.1038/s41587-025-02777-8.
8. Cui, H. *et al.* scGPT: toward building a foundation model for single-cell multi-omics using generative AI. *Nat. Methods* **21**, 1470–1480 (2024).
9. Theodoris, C. V. *et al.* Transfer learning enables predictions in network biology. *Nature* **618**, 616–624 (2023).
10. Chen, Y. T. & Zou, J. Simple and effective embedding model for single-cell biology built from ChatGPT. *Nat. Biomed. Eng.* **9**, 483–493 (2025).
11. Roohani, Y., Huang, K. & Leskovec, J. Predicting transcriptional outcomes of novel multigene perturbations with GEARS. *Nat. Biotechnol.* **42**, 927–935 (2024).
12. Lotfollahi, M. *et al.* Predicting cellular responses to complex perturbations in high-throughput screens. *Mol. Syst. Biol.* **19**, e11517 (2023).
13. Ankley, G. T. *et al.* Adverse outcome pathways: a conceptual framework to support ecotoxicology research and risk assessment. *Environ. Toxicol. Chem.* **29**, 730–741 (2010).
14. Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I. & Zrnic, T. Prediction-powered inference. *Science* **382**, 669–674 (2023).
