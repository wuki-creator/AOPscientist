# Pathway-informed spectral-neural perturbation prediction with out-of-fold certification

Zizhuo Wu¹\*

¹Shenzhen Huahaili Biotechnology Co., Ltd. (深圳华海丽生物科技有限公司), Shenzhen, China  
\*e-mail: wuzizhuosysu@sina.com

---

## Abstract

Predicting transcriptional responses to genetic perturbations requires separating perturbation-specific signal from shared systematic stress responses while avoiding overconfident extrapolation. Here we present MagAOP-Cell, a two-stage hybrid framework that pairs analytical multi-kernel spectral ridge regression over pathway-derived, co-expression and external gene-representation graphs with a stop-gradient neural residual gated out-of-fold by a Student-$t$ lower-confidence-bound criterion (Co-RSI). After cryptographically sealing all core model code before external testing, we evaluated MagAOP-Cell in fivefold perturbation cross-validation across four CRISPR screens (Replogle K562 essential screen, $n = 1,835$; Norman et al. CRISPRa screen, $n = 230$; Adamson et al. screen, $n = 87$; Replogle RPE1 essential screen, $n = 1,928$) and K562-to-RPE1 transfer ($n = 1,628$). MagAOP-Cell outperformed linear ridge in centred Pearson correlation across all four screens (0.223 vs 0.199 on K562, $P_{\mathrm{Holm}} = 1.2\times 10^{-13}$; 0.689 vs 0.547 on Norman et al.; 0.333 vs 0.231 on Adamson et al.; 0.242 vs 0.197 on RPE1) and surpassed GEARS v0.1.2 on Norman et al. (Pearson Δ 0.800 vs 0.662; centred Pearson 0.694 vs 0.534, $P_{\mathrm{Holm}} = 1.4\times 10^{-17}$). Incorporating K562 priors or GenePT and scGPT embeddings yielded further significant gains, while Co-RSI conservatively promoted neural residuals in 7 of 30 core folds and non-significant contrasts (such as perturbation discrimination and centred Pearson vs GEARS on Adamson et al.) are reported alongside modest global RPE1 Pearson Δ gain (+0.006).

---

## Main

Single-cell CRISPR perturbation atlases now profile hundreds of thousands of cells across genetic knockdowns and activations, creating an opportunity to train predictive models of cellular state transitions in silico¹–⁵. Yet systematic benchmarking has shown that complex deep-learning architectures frequently fail to outperform simple linear baselines when evaluated on unseen perturbations⁶,⁷. A central confounding factor is systematic transcriptional variation—shared stress, viability or assay responses common across perturbations—which inflates uncentered correlation metrics even when perturbation-specific target regulation is poorly predicted⁷. At the same time, purely parametric neural models trained on small perturbation cohorts often overfit training targets and degrade relative to regularized linear or kernel estimators on rare or out-of-distribution perturbations.

To address both overfitting and missing mechanistic inductive bias, we developed MagAOP-Cell, a hybrid spectral-neural architecture governed by a statistical out-of-fold promotion gate (Fig. 1). In Stage 1, MagAOP-Cell constructs positive semi-definite similarity kernels across perturbed genes using three complementary biological priors: an unperturbed control-cell co-expression covariance and principal-component subspace; a sparse signed regulatory graph curated from 13 mechanistic Adverse Outcome Pathway (AOP)¹³ key-event rules smoothed via a regularized graph inverse-resolvent operator $(I - \lambda W)^{-1}$ (termed an Ising-resolvent field by analogy to coupled spin susceptibilities); and optional external representation fields derived from another cell line or pretrained foundation models (GenePT¹⁰ or scGPT⁸). Closed-form leave-one-out ridge regression yields exact analytical predictions across kernel channels, which are combined via non-negative weights tuned between geometric mean-squared accuracy (precision mode) and contrastive target discrimination (Pareto mode).

In Stage 2, a compact residual neural network (355,482 trainable parameters in the single variational encoder configuration) receives Stage-1 predictions detached from backpropagation and learns nonlinear residuals using an orthogonal Givens-rotation mixing layer (analogous to Larmor precession) and an antisymmetric attention head (dipole coupling). Rather than trusting the neural residual unconditionally, a certified out-of-fold Student-$t$ lower-confidence-bound test (Co-RSI, certified recursive self-improvement) checks whether blending Stage-2 residuals strictly improves held-out cross-validation performance by a margin $\tau$; otherwise, inference abstains safely back to the analytical Stage-1 predictor (Fig. 1c). Crucially, to eliminate adaptive hypothesis reuse after method development on a 367-target K562 development split, we sealed the five core algorithm modules with SHA-256 checksums before running any external dataset, baseline or transfer evaluation.

![Overview of MagAOP-Cell](figures/nm_fig1_overview.png)
**Fig. 1 | Architecture and certified evaluation pipeline of MagAOP-Cell.** **a**, Multi-channel gene-graph priors constructed from control cells, 13 signed AOP regulatory rules smoothed by a graph inverse-resolvent operator, and optional external feature fields (K562 transfer factors, GenePT or scGPT). **b**, Two-stage hybrid estimator pairing closed-form leave-one-out multi-kernel ridge regression (Stage 1) with a stop-gradient neural residual module using orthogonal Givens-rotation mixing and antisymmetric attention (Stage 2). **c**, Out-of-fold Co-RSI Student-$t$ lower-confidence-bound gate promoting Stage-2 residuals only when inner cross-validation confirms significant improvement (7 of 30 core folds promoted), evaluated under a SHA-256 frozen codebase.

---

## Results

### Cross-dataset generalization across CRISPRi and CRISPRa screens

We evaluated the frozen MagAOP-Cell pipeline under uniform hash-ordered fivefold perturbation cross-validation across four single-cell CRISPR screens spanning distinct cell types and modalities (Table 1; Fig. 2): the K562 essential screen ($n = 1,835$ perturbations, 512-gene readout panel)³, the Norman et al. CRISPRa screen of single and two-gene perturbations ($n = 230$ perturbations, 111,445 cells, with targeted genes excluded from the 512-gene panel)⁴, the Adamson et al. unfolded-protein-response screen ($n = 87$ perturbations, 62,724 cells)⁵ and the RPE1 essential screen ($n = 1,928$ perturbations, 247,914 cells)³. To guard against systematic response inflation, we report Pearson correlation of expression changes (Pearson Δ), Pearson Δ on the top 20 differentially expressed (DE) genes, centred Pearson correlation (after subtracting the mean perturbation response; Systema⁷), DE-direction accuracy, perturbation discrimination score (PDS) and mean squared error (MSE) (Methods).

Across all four screens, MagAOP-Cell (precision mode) significantly outperformed the linear ridge baseline and the perturbation-mean baseline on centred Pearson and Pearson Δ (Fig. 2a,b; Table 1). On the K562 essential screen ($n = 1,835$), MagAOP-Cell achieved Pearson Δ of 0.335 vs 0.319 for linear ridge (+0.015, 95% CI 0.012–0.018, $P_{\mathrm{Holm}} = 8.8\times 10^{-18}$), centred Pearson of 0.223 vs 0.199 (+0.024, $P_{\mathrm{Holm}} = 1.2\times 10^{-13}$) and PDS of 0.565 vs 0.539 (+0.026, $P_{\mathrm{Holm}} = 1.3\times 10^{-40}$). On the Norman et al. CRISPRa screen ($n = 230$), MagAOP-Cell reached Pearson Δ of 0.801, centred Pearson of 0.689 and PDS of 0.850, improving over both linear ridge (Pearson Δ 0.712, centred Pearson 0.547, PDS 0.722) and the additive baseline (Pearson Δ 0.721, centred Pearson 0.561, PDS 0.769; all $P_{\mathrm{Holm}} \le 3.1\times 10^{-6}$). On the Adamson et al. screen ($n = 87$), linear ridge degraded below the perturbation mean (Pearson Δ 0.443 vs 0.486) owing to small fold size, whereas MagAOP-Cell recovered to Pearson Δ of 0.516 (+0.073 over linear ridge, $P_{\mathrm{Holm}} = 9.7\times 10^{-5}$; +0.030 over perturbation mean, $P_{\mathrm{Holm}} = 0.015$) and centred Pearson of 0.333 (+0.103 over linear ridge, $P_{\mathrm{Holm}} = 1.6\times 10^{-3}$). On the non-transformed RPE1 essential screen ($n = 1,928$), global Pearson Δ lift over linear ridge was modest (0.589 vs 0.583, +0.006, $P_{\mathrm{Holm}} = 3.6\times 10^{-24}$), whereas centred Pearson increased by +0.046 (0.242 vs 0.197, $P_{\mathrm{Holm}} = 5.7\times 10^{-18}$) and PDS increased by +0.018 (0.565 vs 0.547, $P_{\mathrm{Holm}} = 7.0\times 10^{-14}$).

We next compared MagAOP-Cell directly against official GEARS v0.1.2¹¹ under identical fivefold cross-validation splits on the perturbations covered by GEARS's curated gene graph (Norman et al., $n = 228/230$; Adamson et al., $n = 82/87$; Fig. 2d). On Norman et al. ($n = 228$), MagAOP-Cell outperformed GEARS across all metrics: Pearson Δ 0.800 vs 0.662 (+0.138, 95% CI 0.120–0.157, $P_{\mathrm{Holm}} = 2.9\times 10^{-32}$), centred Pearson 0.694 vs 0.534 (+0.160, 95% CI 0.126–0.193, $P_{\mathrm{Holm}} = 1.4\times 10^{-17}$), PDS 0.852 vs 0.759 (+0.093, $P_{\mathrm{Holm}} = 1.1\times 10^{-8}$) and MSE 0.008 vs 0.011. On Adamson et al. ($n = 82$), MagAOP-Cell achieved higher Pearson Δ than GEARS (0.521 vs 0.404, +0.117, $P_{\mathrm{Holm}} = 4.9\times 10^{-9}$) and lower MSE (0.013 vs 0.014), whereas gains in centred Pearson (0.321 vs 0.282, +0.038, 95% CI −0.074 to 0.151, $P_{\mathrm{Holm}} = 1.0$) and PDS (0.585 vs 0.580, +0.005, $P_{\mathrm{Holm}} = 1.0$) were non-significant at $n = 82$.

| Dataset and split | Baseline or model | Pearson Δ | Pearson Δ (DE) | Centred Pearson | DE direction | PDS | MSE |
|---|---|---:|---:|---:|---:|---:|---:|
| K562 ($n = 1,835$) | Perturbation mean | 0.2785 | 0.4002 | 0.0000 | 0.7154 | 0.5015 | 0.01148 |
| | Linear ridge | 0.3193 | 0.4459 | 0.1991 | 0.7375 | 0.5391 | 0.01077 |
| | Ungated neural variant | 0.3162 | 0.4303 | 0.2258 | 0.7307 | **0.5997** | 0.01114 |
| | **MagAOP-Cell (precision)** | **0.3345** | **0.4583** | **0.2228** | **0.7422** | 0.5648 | **0.01049** |
| Norman et al. ($n = 230$) | Perturbation mean | 0.5551 | 0.5911 | 0.0000 | 0.8224 | 0.5000 | 0.01864 |
| | Linear ridge | 0.7120 | 0.7744 | 0.5466 | 0.9061 | 0.7216 | 0.01252 |
| | Additive (seen singles) | 0.7212 | 0.7849 | 0.5610 | 0.9126 | 0.7688 | 0.01166 |
| | **MagAOP-Cell (precision)** | **0.8005** | **0.8524** | **0.6893** | **0.9511** | **0.8499** | **0.00820** |
| Norman vs GEARS ($n = 228$) | GEARS v0.1.2 | 0.6623 | 0.7632 | 0.5342 | 0.8982 | 0.7587 | 0.01129 |
| | **MagAOP-Cell (precision)** | **0.7999** | **0.8518** | **0.6940** | **0.9509** | **0.8515** | **0.00821** |
| Adamson et al. ($n = 87$) | Perturbation mean | 0.4859 | 0.6136 | 0.0000 | 0.8402 | 0.5013 | 0.01315 |
| | Linear ridge | 0.4430 | 0.5563 | 0.2306 | 0.7954 | 0.5757 | 0.01492 |
| | **MagAOP-Cell (precision)** | **0.5161** | **0.6293** | **0.3334** | **0.8471** | **0.5853** | **0.01241** |
| Adamson vs GEARS ($n = 82$) | GEARS v0.1.2 | 0.4038 | 0.5674 | 0.2821 | 0.7872 | 0.5799 | 0.01351 |
| | **MagAOP-Cell (precision)** | **0.5208** | **0.6335** | **0.3205** | **0.8512** | **0.5849** | **0.01279** |
| RPE1 ($n = 1,928$) | Perturbation mean | 0.5811 | 0.6617 | 0.0000 | 0.8456 | 0.5004 | 0.03679 |
| | Linear ridge | 0.5827 | 0.6657 | 0.1966 | 0.8455 | 0.5473 | 0.03417 |
| | **MagAOP-Cell (precision)** | **0.5891** | **0.6698** | **0.2422** | **0.8470** | **0.5650** | **0.03285** |

**Table 1 | Summary of fivefold cross-validation performance across external benchmarks.** Bold indicates the top primary precision vs baseline result per comparison block (Pareto mode trades slightly higher PDS for slightly higher MSE; full variant tables are provided in Supplementary Table 1).

![Cross-dataset 5-fold CV performance](figures/nm_fig2_cross_dataset.png)
**Fig. 2 | Cross-dataset perturbation prediction across four CRISPR screens and official GEARS benchmarks.** **a**, Centred Pearson correlation comparing linear ridge, the ungated neural variant and MagAOP-Cell (precision mode). **b**, Global Pearson Δ vs the perturbation-mean and linear ridge baselines. **c**, Perturbation discrimination score (PDS) for precision and Pareto modes; the dashed line marks random ranking (0.5). **d**, Head-to-head comparison against official GEARS v0.1.2 on covered perturbations in the Norman et al. ($n = 228$) and Adamson et al. ($n = 82$) screens.

---

### Combinatorial perturbation generalization with held-out target genes

In combinatorial CRISPRa screens, predicting expression changes without leakage from directly targeted loci requires excluding all perturbed genes from the readout panel. Stratified by perturbation novelty on the Norman et al. screen ($n = 230$; Fig. 3a–c), MagAOP-Cell (precision mode) improved over both linear ridge and the additive baseline across all four strata: unseen single perturbations ($n = 101$: Pearson Δ 0.703 vs 0.587, centred Pearson 0.535 vs 0.352), two-gene combinations with zero genes seen in training ($n = 18$: Pearson Δ 0.828 vs 0.709, centred Pearson 0.763 vs 0.618, PDS 0.833 vs 0.675), combinations with one gene seen ($n = 66$: Pearson Δ 0.870 vs 0.810, centred Pearson 0.794 vs 0.680, PDS 0.900 vs 0.707) and combinations with both genes seen ($n = 45$: Pearson Δ 0.907 vs 0.898 additive and 0.851 linear ridge, centred Pearson 0.853 vs 0.834 additive). When both single perturbations were present in training, the additive baseline remained highly competitive on PDS (0.966 vs 0.916 for precision mode), reflecting strong additive dosage effects. Across the GEARS-covered subset ($n = 228$: 100 singles and 128 combinations; Fig. 3d), MagAOP-Cell outperformed GEARS on 81.1% of perturbations (185/228) in centred Pearson (+0.160, $P_{\mathrm{Holm}} = 1.4\times 10^{-17}$) and 93% in Pearson Δ (+0.138, $P_{\mathrm{Holm}} = 2.9\times 10^{-32}$).

![Norman 2019 combinatorial perturbation breakdown](figures/nm_fig3_norman_subgroups.png)
**Fig. 3 | Combinatorial generalization on the Norman et al. screen with targeted genes excluded from the readout panel.** **a–c**, Subgroup performance across unseen single perturbations ($n = 101$) and two-gene combinations with zero ($n = 18$), one ($n = 66$) or two ($n = 45$) constituent genes seen in training folds for Pearson Δ (**a**), centred Pearson (**b**) and PDS (**c**). **d**, Per-perturbation centred Pearson comparison between MagAOP-Cell and GEARS v0.1.2 ($n = 228$: 100 singles, blue circles; 128 combinations, green triangles).

---

### Cross-cell-line prior transfer and foundation-model plug-in compatibility

A practical advantage of Stage-1 multi-kernel spectral integration is modularity: external gene-level prior representations can be added as an additional kernel channel without retraining neural weights from scratch or altering Stage-2 gating. First, we evaluated cross-cell-line prior transfer from K562 to RPE1 across all $n = 1,628$ shared target genes while holding RPE1 training and test splits fixed (Fig. 4a). Supplying K562 perturbation latent factors improved MagAOP-Cell from Pearson Δ 0.619, centred Pearson 0.257 and PDS 0.571 (RPE1 alone) to Pearson Δ 0.661, centred Pearson 0.567 and PDS 0.757 (reducing MSE from 0.034 to 0.022), while also outperforming linear ridge with the same K562 external features (Pearson Δ 0.653, centred Pearson 0.532, PDS 0.745; paired gains over linear ridge with external features: Pearson Δ +0.008, $P_{\mathrm{Holm}} = 2.4\times 10^{-28}$; centred Pearson +0.035, $P_{\mathrm{Holm}} = 1.8\times 10^{-33}$; PDS +0.012, $P_{\mathrm{Holm}} = 9.8\times 10^{-6}$). On the RPE1-only shared subset ($n = 1,628$), the PDS difference relative to linear ridge (0.571 vs 0.566) was non-significant ($P_{\mathrm{Holm}} = 0.89$).

Second, we tested plug-in integration of 128-dimensional gene embeddings from two biological foundation paradigms—literature text embeddings from GenePT¹⁰ (7,670 of 10,309 union genes covered, 74.4%) and static gene-token embeddings from scGPT⁸ (9,180 of 10,309 genes covered, 89.0%)—against matched controls without embeddings on identical covered perturbation sets (Fig. 4b,c). Adding GenePT embeddings boosted both linear and MagAOP-Cell models across every screen, with MagAOP-Cell plus GenePT outperforming both linear ridge with GenePT and MagAOP-Cell without embeddings: on K562 ($n = 1,820$), centred Pearson increased from 0.222 (matched control without embeddings) and 0.255 (linear ridge with GenePT) to 0.337 (Pearson Δ 0.391, PDS 0.607; gain over linear ridge with GenePT +0.082, $P_{\mathrm{Holm}} = 4.8\times 10^{-89}$); on RPE1 ($n = 1,914$), centred Pearson increased from 0.243 and 0.276 to 0.375 (+0.099 vs linear ridge with GenePT, $P_{\mathrm{Holm}} = 5.2\times 10^{-51}$); and on Adamson et al. ($n = 87$) and Norman et al. ($n = 230$), centred Pearson reached 0.449 and 0.696, respectively (the +0.121 difference over linear ridge with GenePT on Adamson et al. did not reach significance after Holm correction, $P_{\mathrm{Holm}} = 0.12$). Static scGPT token embeddings yielded smaller positive gains over matched controls on K562 ($n = 1,805$: centred Pearson 0.260 vs 0.216 matched control and 0.212 linear ridge with scGPT, $P_{\mathrm{Holm}} = 1.8\times 10^{-40}$) and RPE1 ($n = 1,901$: 0.282 vs 0.254 matched control and 0.231 linear ridge with scGPT, $P_{\mathrm{Holm}} = 1.3\times 10^{-21}$). MagAOP-Cell therefore acts as a pathway-regularized readout and fusion scaffold that amplifies pretrained gene representations.

![Cross-cell-line transfer and foundation-model plug-in fields](figures/nm_fig4_transfer_and_fm.png)
**Fig. 4 | Cross-cell-line prior transfer and foundation-model embedding plug-in results.** **a**, Fivefold cross-validation on shared K562 and RPE1 targets ($n = 1,628$) comparing RPE1-only models against models augmented with K562 perturbation factors. **b,c**, Centred Pearson correlation using plug-in 128-dimensional GenePT (**b**) or static scGPT (**c**) gene embedding kernels compared against matched-coverage controls without embeddings and linear ridge with external features.

---

### Perturbation-level hypothesis testing, gating behavior and component attribution

Because cells and genes within a perturbation are correlated, all statistical tests treated perturbations as the independent unit using two-sided Wilcoxon signed-rank tests with Holm–Bonferroni correction and 2,000-resample stratified bootstrap 95% confidence intervals (Fig. 5). Summary forest plots highlight consistent perturbation-level improvements alongside contrasts where small sample size or strong baselines leave differences non-significant, such as centred Pearson vs GEARS on Adamson et al. ($n = 82$, +0.038, 95% CI −0.074 to 0.151, $P_{\mathrm{Holm}} = 1.0$) and PDS vs linear ridge on Adamson et al. (+0.010, $P_{\mathrm{Holm}} = 0.61$).

Inspecting Stage-2 Co-RSI gating across all folds clarified why MagAOP-Cell resists neural overfitting on noisy or small screens (Fig. 6a). Across the six core fivefold cross-validation tasks (30 folds total), Co-RSI promoted Stage-2 residuals in only 7 of 30 folds (2/5 on K562, 3/5 on Norman et al., 0/5 on Adamson et al., 1/5 on RPE1, 1/5 on the RPE1 shared subset and 0/5 on K562-to-RPE1 transfer; 23 of 110 folds across all 22 fivefold runs). Whenever inner cross-validation could not certify a positive Student-$t$ lower-confidence-bound gain, Co-RSI abstained cleanly back to Stage 1, avoiding the degradation seen when running the neural branch ungated (where Pearson Δ fell below linear ridge on K562, 0.316 vs 0.319, and on RPE1, 0.581 vs 0.583). In the development ablation on the K562 367-target split (Supplementary Note 1; Fig. 6b), removing the Stage-1 and Co-RSI hybrid caused by far the largest drop (−0.021 Pearson Δ), followed by removing the AOP pathway prior (−0.002) and removing the stop-gradient bridge (−0.001), whereas removing orthogonal Givens-rotation mixing (−0.00004) or replacing antisymmetric attention with standard positive attention (+0.0007) had minimal marginal effect on Pearson Δ.

![Perturbation-level paired statistical contrasts](figures/nm_fig5_paired_stats.png)
**Fig. 5 | Perturbation-level paired differences and Holm-adjusted significance across benchmarks.** Forest plots show mean paired perturbation differences and 95% stratified bootstrap confidence intervals for Pearson Δ (**a**) and centred Pearson (**b**). Teal markers denote $P_{\mathrm{Holm}} < 0.05$ (two-sided Wilcoxon signed-rank test across perturbations); the gray marker denotes a non-significant contrast (Adamson et al. centred Pearson vs GEARS, $P_{\mathrm{Holm}} = 1.0$).

![Co-RSI gate promotion behavior and development ablation](figures/nm_fig6_gating_ablation.png)
**Fig. 6 | Conservative Co-RSI gating behavior and development-set component attribution.** **a**, Inner cross-validation out-of-fold gain per fold across external tasks; green points mark Co-RSI-promoted folds where the Student-$t$ lower confidence bound met threshold (promotion fraction annotated above), and gray points mark safe abstentions falling back to Stage 1. **b**, Development-set component ablation on K562 ($n = 367$ targets; Supplementary Note 1), showing that Stage-1 kernel integration and AOP pathway priors account for most predictive gain while physics-inspired Stage-2 layers contribute minimally in isolation.

---

## Discussion

Benchmarking across four independent perturbation screens supports three practical conclusions for virtual cell modeling. First, analytical multi-kernel ridge estimators combining control-cell covariance, signed pathway priors and external gene embeddings provide strong, sample-efficient baselines that outperform or match deep graph neural networks (GEARS) even on combinatorial CRISPRa perturbations with held-out target genes. Second, evaluating with both global Pearson Δ and Systema-style centred Pearson exposes real perturbation-specific gains that uncentered metrics can compress (RPE1 +0.046 centred Pearson vs +0.006 Pearson Δ), while showing that foundation-model text embeddings (GenePT) integrate synergistically with pathway-smoothed kernels. Third, statistical out-of-fold gating (Co-RSI) prevents the overconfident degradation common to end-to-end neural networks, providing built-in abstention when neural residuals are uninformative.

### Limitations

Several limitations should be noted when interpreting these findings. First, not all metric comparisons favor MagAOP-Cell significantly: on Adamson et al. ($n = 87$ full; $n = 82$ GEARS overlap), PDS differences relative to linear ridge (+0.010, $P_{\mathrm{Holm}} = 0.61$) and GEARS (+0.005, $P_{\mathrm{Holm}} = 1.0$) and centred Pearson vs GEARS (+0.038, 95% CI −0.074 to 0.151, $P_{\mathrm{Holm}} = 1.0$) were non-significant, as was PDS vs linear ridge on the RPE1 shared subset (+0.006, $P_{\mathrm{Holm}} = 0.89$). Second, uncentered global Pearson Δ lift over linear ridge on the RPE1 screen is modest (+0.006, 0.589 vs 0.583), indicating that when thousands of single perturbations are available without an external prior field, linear and kernel models capture much of the shared response. Third, Stage-2 Co-RSI abstained in 23 of 30 core folds (7/30 promoted; 23/110 overall), and the development ablation showed that physics-named Stage-2 components (orthogonal Givens-rotation mixing and antisymmetric attention) contributed negligibly compared with Stage-1 kernel fusion and AOP priors; we therefore view these Stage-2 layers strictly as structured residual parameterizations rather than verified biophysical laws. Fourth, our legacy K562 development series reused a fixed 367-target split iteratively (Supplementary Note 1); all primary conclusions here rely exclusively on fivefold cross-validation conducted after freezing the model code. Fifth, scGPT was evaluated solely via extracted 128-dimensional static gene-token embeddings rather than full contextual fine-tuning, which was prevented by software incompatibilities in our computing environment; full end-to-end foundation-model fine-tuning remains a distinct comparison regime. Finally, all benchmarks focus on 512-gene variational readout panels under single- or dual-gene CRISPR perturbations rather than whole-transcriptome time courses or primary patient tissues.

---

## Methods

### Datasets and preprocessing

Four publicly available single-cell Perturb-seq screens were harmonized into pseudo-bulk perturbation delta matrices over a 512-gene highly variable readout panel alongside unperturbed control cells. The Replogle et al. K562 essential CRISPRi screen³ comprises 1,835 single-gene perturbations across the 512-gene panel. The Norman et al. K562 CRISPRa screen⁴ comprises 111,445 cells (11,855 control cells across 8 batches), 8,047 feature genes and 230 perturbations (101 single-gene and 129 two-gene perturbations: 18 combinations with neither gene perturbed in training, 66 with one gene perturbed and 45 with both genes perturbed across fivefold splits); all targeted genes were explicitly excluded from the 512-gene readout panel so models could not exploit trivial cis-target readouts. The Adamson et al. K562 unfolded-protein-response CRISPRi screen⁵ comprises 62,724 cells (7,295 controls in 1 batch), 8,005 feature genes and 87 perturbations (10 targeted genes retained in the 512-gene panel). The Replogle et al. RPE1 essential CRISPRi screen³ comprises 247,914 cells (11,485 controls across 56 batches), 8,076 feature genes and 1,928 single-gene perturbations (132 cis genes retained in the 512-gene panel). For cross-cell-line transfer between K562 and RPE1, evaluation was restricted to the exact 1,628 shared target perturbations. Perturbations were partitioned into five folds deterministically by SHA-256 hash order of perturbation identifiers so all methods shared identical splits.

### Model

MagAOP-Cell combines a closed-form Stage-1 spectral estimator with a gated Stage-2 neural residual module. In Stage 1, gene profiles are standardized by root-mean-square scaling, and unperturbed control co-expression covariances and principal-component subspaces are estimated strictly from control cells. Thirteen signed biological key-event regulatory rules spanning proteasomal, translational, mitochondrial stress and unfolded-protein-response axes define a sparse directed graph matrix $W$, from which a regularized inverse-resolvent operator $(I - \lambda W)^{-1}$ propagates target-gene priors onto downstream genes. Positive semi-definite similarity kernels are constructed across three channels: linear dot-product and radial-basis-function gene descriptors, pathway and co-expression inverse-resolvent priors, and optional external embedding kernels (K562 perturbation latent factors, GenePT or scGPT embeddings). Exact analytical leave-one-out ridge regression solves for closed-form residuals at every kernel bandwidth without inner gradient descent, and non-negative channel weights blend precision-optimal (MSE and Pearson Δ) and contrastive (PDS) objectives along a geometric Pareto trade-off dial.

In Stage 2, a variational residual encoder (355,482 trainable parameters) receives Stage-1 predictions detached from gradient backpropagation, applies an orthogonal Givens-rotation latent mixing layer and decodes residual deltas via an antisymmetric attention head trained jointly with correlation, L1 error and pairwise contrastive discrimination losses over 95 epochs.

### Out-of-fold certification gate

Inner fivefold cross-validation within each training fold generates out-of-fold Stage-1 and candidate blended Stage-1 + Stage-2 predictions for Co-RSI gating. Treating each training perturbation $i \in \{1, \dots, n\}$ as an independent observation, Co-RSI computes the paired validation improvement $\Delta_i$ and certifies promotion only when the Student-$t$ lower confidence bound satisfies threshold $\tau$:

$$\mathrm{LCB}(\Delta) = \bar{\Delta} - t_{n-1,\,1-\alpha}\,\frac{s_\Delta}{\sqrt{n}} \ge \tau$$

When the criterion passes, Stage-2 residuals are blended into final predictions; otherwise inference abstains cleanly back to the Stage-1 spectral ensemble.

### Code freezing before external evaluation

Prior to processing or inspecting the Norman et al., Adamson et al. and RPE1 benchmarks, the five core algorithm modules were sealed with SHA-256 checksums on 11 December 2026 (UTC) before any external evaluation, and the complete checksum manifest and standalone verification script are included in the code repository. All external evaluations ran under the identical frozen protocol (five folds, 95 epochs, variational residual backbone, primary precision-gated output).

### Baselines

Under identical fivefold perturbation splits, we evaluated three internal baselines: a perturbation-mean baseline returning the training-fold mean delta profile; an analytical leave-one-out tuned $L_2$-regularized linear ridge baseline using target-gene co-expression descriptors (matching Ahlmann-Eltze et al.⁶), extended to linear ridge with external features whenever K562 factors, GenePT or scGPT embeddings were supplied; and an additive baseline on Norman et al. that sums training-fold single-gene delta profiles for two-gene combinations where both genes were observed during training (falling back to linear ridge otherwise). We also evaluated official GEARS v0.1.2¹¹ on the identical fivefold splits for the perturbations covered by GEARS's curated gene graph (228 of 230 perturbations in Norman et al. and 82 of 87 perturbations in Adamson et al.).

### External gene embeddings

Pretrained 128-dimensional external gene fields were constructed by principal component analysis (PCA) from GenePT text embeddings (covering 7,670 of 10,309 union dataset genes, 74.4%) and from static scGPT gene-token weights extracted from the human pretrained checkpoint (covering 9,180 of 10,309 union genes, 89.0%). Each foundation-model run was paired with a matched-coverage control run evaluating the identical perturbation subset without external embeddings (GenePT subsets: K562 $n = 1,820$, RPE1 $n = 1,914$, Adamson et al. $n = 87$, Norman et al. $n = 230$; scGPT subsets: K562 $n = 1,805$, RPE1 $n = 1,901$, Adamson et al. $n = 76$, Norman et al. $n = 225$). Full end-to-end transformer fine-tuning of scGPT was not performed owing to software incompatibilities in our computing environment.

### Evaluation metrics

For each test perturbation $i$ with observed mean delta vector $\mathbf{y}_i \in \mathbb{R}^{512}$ and predicted delta $\hat{\mathbf{y}}_i$, we measured: Pearson Δ (Pearson correlation between $\hat{\mathbf{y}}_i$ and $\mathbf{y}_i$); Pearson Δ (DE) (Pearson correlation restricted to the top 20 differentially expressed genes of perturbation $i$); centred Pearson (Systema⁷ Pearson correlation after subtracting the test-fold mean perturbation vector $\bar{\mathbf{y}}$ from $\mathbf{y}_i$ and $\bar{\hat{\mathbf{y}}}$ from $\hat{\mathbf{y}}_i$ to remove shared background effects); DE-direction accuracy (fraction of top 20 DE genes matching observed sign); PDS (contrastive rank fraction measuring whether $\hat{\mathbf{y}}_i$ is closer to $\mathbf{y}_i$ than to other test perturbations); and MSE across the 512-gene panel.

### Statistical analysis

All statistical comparisons treated perturbations as the independent unit of analysis to avoid pseudoreplication across correlated cells or genes. Paired differences between MagAOP-Cell (precision mode) and each baseline were assessed using two-sided Wilcoxon signed-rank tests, controlled for multiple testing within each benchmark family using the Holm–Bonferroni procedure, with 95% confidence intervals computed from 2,000 stratified bootstrap resamples across folds.

---

## Data availability

All external validation datasets are publicly available single-cell Perturb-seq studies: the Replogle et al. K562 and RPE1 essential Perturb-seq screens²,³, the Norman et al. 2019 CRISPRa screen⁴ and the Adamson et al. 2016 UPR screen²,⁵. Pretrained GenePT text embeddings were obtained from Zenodo record 10833191¹⁰, and static scGPT gene-token weights were obtained from the scGPT human release⁸. Processed evaluation tables and statistical summaries are archived in the project repository.

## Code availability

Source code, SHA-256 frozen checksums, unit tests, external benchmarking scripts, per-perturbation predictions and the verification script are publicly available at https://github.com/wuki-creator/AOPscientist.

## Acknowledgements and AI disclosure

Portions of code engineering, external evaluation pipeline scripting, figure generation and manuscript editing were assisted by an AI coding assistant (Google Antigravity / Gemini); all experimental outputs, frozen checksums, statistical summaries and scientific claims were independently verified by the author against the archived benchmark results.

## Author contributions

Z.W. conceived the study, performed and verified all computational experiments and statistical analyses, and wrote and approved the manuscript.

## Competing interests

Z.W. is an employee of Shenzhen Huahaili Biotechnology Co., Ltd. The author declares no other competing interests.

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
