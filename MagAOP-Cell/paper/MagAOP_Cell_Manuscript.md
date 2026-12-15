# Pathway-informed spectral-neural perturbation prediction with out-of-fold certification

Zizhuo Wu¹\*

¹Shenzhen Huahaili Biotechnology Co., Ltd. (深圳华海丽生物科技有限公司), Shenzhen, China  
\*e-mail: wuzizhuosysu@sina.com

---

## Abstract

Predicting transcriptional responses to genetic perturbations requires separating perturbation-specific signals from shared background stress responses while avoiding neural overfitting. Here we introduce MagAOP-Cell, a two-stage hybrid model that couples analytical multi-kernel spectral ridge regression over pathway-derived, co-expression, and external gene-representation priors with a stop-gradient neural residual gated out-of-fold by a Student-$t$ lower-confidence-bound test (Co-RSI). After cryptographically sealing all core model code prior to external testing, we evaluated MagAOP-Cell across four Perturb-seq screens and cross-lineage transfer. In fivefold cross-validation, MagAOP-Cell outperformed linear ridge in centered Pearson correlation across all four screens (0.223 vs 0.199 on K562, $P_{\mathrm{Holm}} = 1.2\times 10^{-13}$; 0.689 vs 0.547 on Norman et al.) and exceeded GEARS v0.1.2 on Norman et al. (0.694 vs 0.534). Adding GenePT embeddings boosted centered Pearson to 0.375 on RPE1, while Co-RSI conservatively promoted residuals in 7 of 30 core folds and non-significant contrasts are reported candidly.

---

## Main

Pooled single-cell CRISPR perturbation technologies enable transcriptome-wide profiling across hundreds of thousands of cells following genetic repression (CRISPRi), activation (CRISPRa) or combinatorial perturbation ^1–7^. Advances in direct guide capture, combinatorial multiplexing, targeted enrichment and multimodal profiling ^8–12^ have produced genome-scale perturbation landscapes ^13,14^ alongside harmonized single-cell reference atlases and community virtual-cell initiatives ^15–18^. These resources motivated deep generative, compositional, graph-based, regulatory-network and neural optimal-transport models to predict cellular responses to unseen perturbations ^19–26^, as well as large transformer and text-derived single-cell foundation models ^27–31^.

However, systematic benchmarks indicate that complex deep-learning predictors and zero-shot foundation models frequently struggle to surpass regularized linear baselines once evaluation accounts for shared systematic variation ^32–35^. When most perturbations elicit common stress, cell-cycle or viability shifts across experiments, uncentered correlation metrics reward capturing the mean response even when target-specific gene regulation is poorly predicted ^32,33^. Conversely, parametric neural networks fit on dozens to hundreds of perturbations risk overfitting fold-specific noise unless bounded by explicit out-of-fold risk controls ^36–38^.

To combine mechanistic inductive bias with controlled nonlinear capacity, we developed MagAOP-Cell, a two-stage spectral-neural predictor governed by a certified out-of-fold selection gate (Fig. 1). In Stage 1, MagAOP-Cell constructs positive semi-definite similarity kernels ^39–41^ over perturbed genes from three priors: control-cell co-expression covariance and principal components; a sparse signed regulatory graph reflecting Adverse Outcome Pathway (AOP) key-event relationships ^42–44^ smoothed via a regularized graph inverse-resolvent operator ^45^ $(I - \lambda W)^{-1}$; and optional external gene representations from another cell lineage or pretrained models ^28,30^. Exact closed-form leave-one-out ridge regression yields analytical predictions per kernel channel blended via non-negative weights tuned between global precision and contrastive target discrimination.

In Stage 2, a residual variational encoder (355,482 trainable parameters) receives detached Stage-1 predictions and models residual structure using an orthogonal Givens-rotation mixing layer and an antisymmetric attention head. Rather than trusting neural residuals unconditionally, a Student-$t$ lower-confidence-bound test (Co-RSI) promotes Stage-2 blending only when inner fivefold cross-validation certifies strictly positive improvement; otherwise inference abstains cleanly back to the Stage-1 spectral ensemble (Fig. 1c). To prevent adaptive test-set reuse ^36,46,47^ after development on a 367-target K562 split, we cryptographically sealed the five core model modules with SHA-256 checksums before evaluating any external screen, baseline or transfer task.

![Overview of MagAOP-Cell](figures/nm_fig1_overview.png)
**Fig. 1 | Architecture and certified evaluation pipeline of MagAOP-Cell.** **a**, Multi-channel gene-graph priors derived from unperturbed control cells, 13 signed AOP key-event regulatory rules smoothed by a graph inverse-resolvent kernel and optional external feature fields (K562 transfer factors, GenePT or scGPT). **b**, Two-stage hybrid estimator combining closed-form leave-one-out multi-kernel ridge regression (Stage 1) with a stop-gradient variational residual encoder using orthogonal Givens-rotation mixing and antisymmetric attention (Stage 2). **c**, Co-RSI out-of-fold Student-$t$ lower-confidence-bound gate promoting Stage-2 residuals only when inner cross-validation certifies gain (7 of 30 core folds promoted), evaluated under a SHA-256 frozen codebase across all external screens.

---

## Results

### Cross-dataset generalization across CRISPRi and CRISPRa screens

We evaluated the frozen MagAOP-Cell pipeline in fivefold perturbation cross-validation across four Perturb-seq screens spanning distinct cell types, CRISPR modalities and perturbation scales (Table 1; Fig. 2): the K562 essential CRISPRi screen ($n = 1,835$ perturbations across a 512-gene panel) ^14^, the Norman et al. K562 CRISPRa screen of single and combinatorial perturbations ($n = 230$ perturbations, 111,445 cells, with targeted genes excluded from the 512-gene panel) ^13^, the Adamson et al. unfolded-protein-response (UPR) CRISPRi screen ($n = 87$ perturbations, 62,724 cells) ^5,48,49^ and the non-transformed RPE1 essential CRISPRi screen ($n = 1,928$ perturbations, 247,914 cells) ^14^. To disentangle perturbation specificity from shared background shifts ^33^, we evaluated Pearson correlation of expression changes (Pearson Δ), Pearson Δ on the top 20 differentially expressed (DE) genes, Systema-style centered Pearson correlation after subtracting the mean perturbation response ^33^, DE-direction accuracy, perturbation discrimination score (PDS) and mean squared error (MSE) (Methods).

Across all four screens, MagAOP-Cell (precision mode) outperformed the linear ridge and perturbation-mean baselines in centered Pearson and Pearson Δ (Fig. 2a,b; Table 1). On the K562 essential screen ($n = 1,835$), MagAOP-Cell achieved Pearson Δ of 0.335 vs 0.319 for linear ridge (+0.015, 95% CI 0.012–0.018, $P_{\mathrm{Holm}} = 8.8\times 10^{-18}$), centered Pearson of 0.223 vs 0.199 (+0.024, $P_{\mathrm{Holm}} = 1.2\times 10^{-13}$) and PDS of 0.565 vs 0.539 (+0.026, $P_{\mathrm{Holm}} = 1.3\times 10^{-40}$). On Norman et al. ($n = 230$), MagAOP-Cell reached Pearson Δ of 0.801, centered Pearson of 0.689 and PDS of 0.850, exceeding linear ridge (Pearson Δ 0.712, centered Pearson 0.547, PDS 0.722) and the additive single-perturbation baseline (Pearson Δ 0.721, centered Pearson 0.561, PDS 0.769; all $P_{\mathrm{Holm}} \le 3.1\times 10^{-6}$). On the smaller Adamson et al. UPR screen ($n = 87$), linear ridge underperformed the perturbation mean (Pearson Δ 0.443 vs 0.486), whereas MagAOP-Cell achieved Pearson Δ of 0.516 (+0.073 over linear ridge, $P_{\mathrm{Holm}} = 9.7\times 10^{-5}$; +0.030 over perturbation mean, $P_{\mathrm{Holm}} = 0.015$) and centered Pearson of 0.333 (+0.103 over linear ridge, $P_{\mathrm{Holm}} = 1.6\times 10^{-3}$). On RPE1 ($n = 1,928$), global Pearson Δ gain over linear ridge was modest (0.589 vs 0.583, +0.006, $P_{\mathrm{Holm}} = 3.6\times 10^{-24}$), while centered Pearson rose by +0.046 (0.242 vs 0.197, $P_{\mathrm{Holm}} = 5.7\times 10^{-18}$) and PDS rose by +0.018 (0.565 vs 0.547, $P_{\mathrm{Holm}} = 7.0\times 10^{-14}$).

In direct comparison against official GEARS v0.1.2 ^26^ under identical fivefold cross-validation splits on covered perturbations (Norman et al., $n = 228/230$; Adamson et al., $n = 82/87$; Fig. 2d), MagAOP-Cell outperformed GEARS across all metrics on Norman et al.: Pearson Δ 0.800 vs 0.662 (+0.138, 95% CI 0.120–0.157, $P_{\mathrm{Holm}} = 2.9\times 10^{-32}$), centered Pearson 0.694 vs 0.534 (+0.160, 95% CI 0.126–0.193, $P_{\mathrm{Holm}} = 1.4\times 10^{-17}$), PDS 0.852 vs 0.759 (+0.093, $P_{\mathrm{Holm}} = 1.1\times 10^{-8}$) and MSE 0.008 vs 0.011. On Adamson et al. ($n = 82$), MagAOP-Cell improved global Pearson Δ (0.521 vs 0.404, +0.117, $P_{\mathrm{Holm}} = 4.9\times 10^{-9}$) and reduced MSE (0.013 vs 0.014), whereas differences in centered Pearson (0.321 vs 0.282, +0.038, 95% CI −0.074 to 0.151, $P_{\mathrm{Holm}} = 1.0$) and PDS (0.585 vs 0.580, +0.005, $P_{\mathrm{Holm}} = 1.0$) were non-significant.

| Dataset and split | Baseline or model | Pearson Δ | Pearson Δ (DE) | Centered Pearson | DE direction | PDS | MSE |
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

**Table 1 | Summary of fivefold cross-validation performance across external benchmarks.** Bold highlights the top primary precision vs baseline entry per comparison block (Pareto mode trades slightly higher PDS for higher MSE; full results appear in Supplementary Table 1).

![Cross-dataset 5-fold CV performance](figures/nm_fig2_cross_dataset.png)
**Fig. 2 | Cross-dataset perturbation prediction across four CRISPR screens and official GEARS benchmarks.** **a**, Centered Pearson correlation for linear ridge, the ungated neural variant and MagAOP-Cell (precision mode) across K562 ($n = 1,835$), Norman et al. ($n = 230$), Adamson et al. ($n = 87$) and RPE1 ($n = 1,928$). **b**, Global Pearson Δ relative to the perturbation-mean and linear ridge baselines. **c**, Perturbation discrimination score (PDS) for precision and Pareto modes; the dotted line indicates random ranking (0.5). **d**, Direct comparison against GEARS v0.1.2 on covered perturbations in Norman et al. ($n = 228$) and Adamson et al. ($n = 82$). In **a–d**, bars show the mean across $n$ perturbations and error bars indicate 95% bootstrap confidence intervals (2,000 resamples); statistical significance is assessed via two-sided Wilcoxon signed-rank tests with Holm–Bonferroni correction ($P_{\mathrm{Holm}}$ reported in text and Fig. 5).

---

### Combinatorial perturbation generalization with held-out target genes

In combinatorial CRISPRa screens, evaluating trans-regulatory generalization requires removing all targeted genes from the readout panel so models cannot trivially score cis-gene activation ^13^. Across all four novelty strata on Norman et al. ($n = 230$; Fig. 3a–c), MagAOP-Cell improved over linear ridge and the additive baseline: unseen single perturbations ($n = 101$: Pearson Δ 0.703 vs 0.587, centered Pearson 0.535 vs 0.352), two-gene combinations with neither gene perturbed in training ($n = 18$: Pearson Δ 0.828 vs 0.709, centered Pearson 0.763 vs 0.618, PDS 0.833 vs 0.675), combinations with one gene seen ($n = 66$: Pearson Δ 0.870 vs 0.810, centered Pearson 0.794 vs 0.680, PDS 0.900 vs 0.707) and combinations with both genes seen ($n = 45$: Pearson Δ 0.907 vs 0.898 additive and 0.851 linear ridge, centered Pearson 0.853 vs 0.834 additive). When both individual perturbations were observed during training, the additive baseline remained competitive on PDS (0.966 vs 0.916), consistent with largely additive expression responses ^13^. Across individual perturbations in the GEARS-covered Norman et al. cohort ($n = 228$: 100 singles and 128 combinations; Fig. 3d), MagAOP-Cell outperformed GEARS on 81.1% of perturbations (185/228) in centered Pearson (+0.160, $P_{\mathrm{Holm}} = 1.4\times 10^{-17}$) and 93% in Pearson Δ (+0.138, $P_{\mathrm{Holm}} = 2.9\times 10^{-32}$).

![Norman 2019 combinatorial perturbation breakdown](figures/nm_fig3_norman_subgroups.png)
**Fig. 3 | Combinatorial generalization on the Norman et al. screen with targeted genes excluded from the readout panel.** **a–c**, Performance stratified into unseen single perturbations ($n = 101$) and two-gene combinations with zero ($n = 18$), one ($n = 66$) or two ($n = 45$) constituent genes seen in training folds for Pearson Δ (**a**), centered Pearson (**b**) and PDS (**c**). Bars denote means across subgroup perturbations and error bars denote 95% bootstrap confidence intervals (2,000 resamples). **d**, Per-perturbation centered Pearson comparison between MagAOP-Cell and GEARS v0.1.2 ($n = 228$: 100 singles, blue circles; 128 combinations, teal triangles; two-sided Wilcoxon $P_{\mathrm{Holm}} = 1.4\times 10^{-17}$).

---

### Cross-cell-line prior transfer and foundation-model plug-in compatibility

Because Stage-1 regression operates over modular similarity kernels, external gene-level priors can be integrated without redesigning the neural residual module. Evaluating cross-cell-line transfer from K562 to RPE1 across $n = 1,628$ shared target genes with RPE1 training and test splits held fixed (Fig. 4a), K562 perturbation latent factors elevated MagAOP-Cell from Pearson Δ 0.619, centered Pearson 0.257 and PDS 0.571 (RPE1 alone) to Pearson Δ 0.661, centered Pearson 0.567 and PDS 0.757 (reducing MSE from 0.034 to 0.022), outperforming linear ridge supplied with the identical K562 factors (Pearson Δ 0.653, centered Pearson 0.532, PDS 0.745; paired gains over linear ridge with K562 features: Pearson Δ +0.008, $P_{\mathrm{Holm}} = 2.4\times 10^{-28}$; centered Pearson +0.035, $P_{\mathrm{Holm}} = 1.8\times 10^{-33}$; PDS +0.012, $P_{\mathrm{Holm}} = 9.8\times 10^{-6}$). Without K562 transfer on the same $n = 1,628$ shared subset, the PDS difference relative to linear ridge (0.571 vs 0.566) was non-significant ($P_{\mathrm{Holm}} = 0.89$).

Integrating 128-dimensional external gene embeddings from GenePT ^30^ (covering 7,670 of 10,309 union genes, 74.4%) and static scGPT gene-token weights ^28^ (covering 9,180 of 10,309 genes, 89.0%) against matched-coverage controls without embeddings showed consistent synergy (Fig. 4b,c). Across all four screens, MagAOP-Cell plus GenePT surpassed both linear ridge with GenePT and MagAOP-Cell without embeddings: on K562 ($n = 1,820$), centered Pearson increased from 0.222 (no embedding) and 0.255 (linear ridge with GenePT) to 0.337 (Pearson Δ 0.391, PDS 0.607; gain over linear ridge with GenePT +0.082, $P_{\mathrm{Holm}} = 4.8\times 10^{-89}$); on RPE1 ($n = 1,914$), centered Pearson increased from 0.243 and 0.276 to 0.375 (+0.099 vs linear ridge with GenePT, $P_{\mathrm{Holm}} = 5.2\times 10^{-51}$); and on Adamson et al. ($n = 87$) and Norman et al. ($n = 230$), centered Pearson reached 0.449 and 0.696, respectively (the +0.121 difference over linear ridge with GenePT on Adamson et al. was non-significant after Holm correction, $P_{\mathrm{Holm}} = 0.12$). Static scGPT token embeddings provided smaller positive improvements over matched controls on K562 ($n = 1,805$: centered Pearson 0.260 vs 0.216 matched control and 0.212 linear ridge with scGPT, $P_{\mathrm{Holm}} = 1.8\times 10^{-40}$) and RPE1 ($n = 1,901$: 0.282 vs 0.254 matched control and 0.231 linear ridge with scGPT, $P_{\mathrm{Holm}} = 1.3\times 10^{-21}$).

![Cross-cell-line transfer and foundation-model plug-in fields](figures/nm_fig4_transfer_and_fm.png)
**Fig. 4 | Cross-cell-line prior transfer and foundation-model embedding plug-in results.** **a**, Fivefold cross-validation across shared K562 and RPE1 target genes ($n = 1,628$) comparing RPE1-only models against models augmented with K562 perturbation latent factors. **b,c**, Centered Pearson correlation with plug-in 128-dimensional GenePT (**b**) or static scGPT (**c**) embedding priors compared against matched-coverage controls without embeddings and linear ridge with external features across K562, RPE1, Adamson et al. and Norman et al. screens ($n$ indicated below bars). Bars represent means and error bars show 95% bootstrap confidence intervals (2,000 resamples).

---

### Perturbation-level hypothesis testing, gating behavior and component attribution

Because single cells and co-regulated genes within a perturbation are correlated, all statistical tests treated perturbations as the independent paired unit using two-sided Wilcoxon signed-rank tests ^50^ with Holm–Bonferroni family-wise error control ^51^ and 10,000-resample stratified bootstrap 95% confidence intervals ^52^ (Fig. 5). Summary forest plots highlight consistent gains across large screens alongside finite-sample contrasts that remain non-significant, including centered Pearson vs GEARS on Adamson et al. ($n = 82$, +0.038, 95% CI −0.074 to 0.151, $P_{\mathrm{Holm}} = 1.0$) and PDS vs linear ridge on Adamson et al. (+0.010, $P_{\mathrm{Holm}} = 0.61$).

Inspecting Stage-2 Co-RSI gating across folds explained how MagAOP-Cell prevents neural overfitting (Fig. 6a). Across the six core fivefold cross-validation benchmarks (30 folds total), Co-RSI promoted Stage-2 residuals in 7 of 30 folds (2/5 on K562, 3/5 on Norman et al., 0/5 on Adamson et al., 1/5 on RPE1, 1/5 on the RPE1 shared subset and 0/5 on K562-to-RPE1 transfer; 23 of 110 folds across all 22 fivefold runs). Whenever inner cross-validation could not certify a strictly positive Student-$t$ lower confidence bound, Co-RSI abstained back to Stage 1, avoiding the degradation seen when running the neural branch ungated (where Pearson Δ fell below linear ridge on K562, 0.316 vs 0.319, and on RPE1, 0.581 vs 0.583). In the development ablation on the K562 367-target split (Supplementary Note 1; Fig. 6b), removing the Stage-1 and Co-RSI hybrid produced the largest loss (−0.021 Pearson Δ), followed by removing the AOP pathway prior (−0.002) and removing the stop-gradient bridge (−0.001), whereas removing orthogonal Givens-rotation mixing (−0.00004) or replacing antisymmetric attention with standard positive attention (+0.0007) had minimal marginal effect on Pearson Δ.

![Perturbation-level paired statistical contrasts](figures/nm_fig5_paired_stats.png)
**Fig. 5 | Perturbation-level paired differences and Holm-adjusted significance across benchmarks.** Forest plots display mean paired perturbation differences and 95% stratified bootstrap confidence intervals (10,000 resamples) for Pearson Δ (**a**) and centered Pearson (**b**). Teal points denote $P_{\mathrm{Holm}} < 0.05$ (two-sided Wilcoxon signed-rank test across independent perturbations); the gray point marks the non-significant contrast (Adamson et al. centered Pearson vs GEARS, $P_{\mathrm{Holm}} = 1.0$). Right-hand annotations give mean gain, Holm-adjusted *P* value and per-perturbation win percentage.

![Co-RSI gate promotion behavior and development ablation](figures/nm_fig6_gating_ablation.png)
**Fig. 6 | Conservative Co-RSI gating behavior and development-set component attribution.** **a**, Inner cross-validation out-of-fold gain per fold ($\times 10^{-3}$) across external tasks; filled teal circles mark promoted folds passing the Student-$t$ lower-confidence-bound criterion (promotion count per five folds annotated at top), horizontal ticks indicate fold means, and open gray circles mark safe abstentions falling back to Stage 1 (shaded below zero). **b**, Component ablation on the K562 development split ($n = 367$ targets; Supplementary Note 1), showing change in Pearson Δ ($\times 10^{-3}$) relative to the full model when removing each architectural component.

---

## Discussion

Evaluation across four Perturb-seq screens supports three practical conclusions for virtual-cell modeling ^17,18^. First, analytical multi-kernel ridge estimators integrating control-cell covariance, signed AOP priors and external gene embeddings provide strong, sample-efficient predictors that outperform or match deep graph neural networks ^26^ even on combinatorial CRISPRa perturbations with held-out target genes. Second, evaluating with both global Pearson Δ and Systema-style centered Pearson ^33^ separates genuine target specificity from shared background stress responses (RPE1 +0.046 centered Pearson vs +0.006 Pearson Δ), while showing that literature-derived GenePT embeddings ^30^ complement pathway-smoothed kernels more effectively than static single-cell transformer token weights alone ^28,31,34,35^. Third, out-of-fold statistical gating via Co-RSI guards against the overconfident degradation seen in ungated end-to-end neural networks and preserves interpretability at the prior-graph level ^25^.

### Limitations

Several limitations should be noted when interpreting these findings. First, not all metric comparisons favor MagAOP-Cell significantly: on Adamson et al. ($n = 87$ full; $n = 82$ GEARS overlap), PDS differences relative to linear ridge (+0.010, $P_{\mathrm{Holm}} = 0.61$) and GEARS (+0.005, $P_{\mathrm{Holm}} = 1.0$) and centered Pearson vs GEARS (+0.038, 95% CI −0.074 to 0.151, $P_{\mathrm{Holm}} = 1.0$) were non-significant, as was PDS vs linear ridge on the RPE1 shared subset (+0.006, $P_{\mathrm{Holm}} = 0.89$). Second, uncentered global Pearson Δ lift over linear ridge on RPE1 is modest (+0.006, 0.589 vs 0.583), indicating that when thousands of single perturbations are available without an external prior field, linear and kernel models capture much of the shared response. Third, Stage-2 Co-RSI abstained in 23 of 30 core folds (7/30 promoted; 23/110 overall), and the development ablation showed that physics-named Stage-2 components (orthogonal Givens-rotation mixing and antisymmetric attention) contributed negligibly compared with Stage-1 kernel fusion and AOP priors; we therefore view these Stage-2 layers strictly as structured residual parameterizations rather than verified biophysical laws. Fourth, our legacy K562 development series reused a fixed 367-target split iteratively ^36,46,47^ (Supplementary Note 1); all primary conclusions here rely exclusively on fivefold cross-validation conducted after sealing the model code. Fifth, scGPT was evaluated solely via extracted 128-dimensional static gene-token embeddings rather than full contextual fine-tuning, which was prevented by software incompatibilities in our computing environment; full end-to-end foundation-model fine-tuning remains a distinct comparison regime ^28,29,35^. Finally, all benchmarks focus on 512-gene variational readout panels under single- or dual-gene CRISPR perturbations rather than whole-transcriptome time courses or primary patient tissues ^17,53^.

---

## Methods

### Datasets and preprocessing

Four publicly available single-cell Perturb-seq screens were processed following standard single-cell RNA-seq quality-control and normalization practices ^16,53–55^ into harmonized pseudo-bulk perturbation delta matrices over a 512-gene highly variable readout panel alongside unperturbed control cells. The Replogle et al. K562 essential CRISPRi screen ^14^ comprises 1,835 single-gene perturbations across the 512-gene panel. The Norman et al. K562 CRISPRa screen ^13^ comprises 111,445 cells (11,855 control cells across 8 batches), 8,047 feature genes and 230 perturbations (101 single-gene and 129 two-gene perturbations: 18 combinations with neither gene perturbed in training, 66 with one gene perturbed and 45 with both genes perturbed across fivefold splits); all targeted genes were excluded from the 512-gene readout panel so models could not exploit cis-target readouts. The Adamson et al. K562 unfolded-protein-response CRISPRi screen ^5^ comprises 62,724 cells (7,295 controls in 1 batch), 8,005 feature genes and 87 perturbations (10 targeted genes retained in the 512-gene panel). The Replogle et al. RPE1 essential CRISPRi screen ^14^ comprises 247,914 cells (11,485 controls across 56 batches), 8,076 feature genes and 1,928 single-gene perturbations (132 cis genes retained in the 512-gene panel). For cross-cell-line transfer between K562 and RPE1, evaluation was restricted to the exact 1,628 shared target perturbations. Perturbations were partitioned deterministically into five folds by SHA-256 hash order of perturbation identifiers so all methods shared identical splits.

### Model

MagAOP-Cell combines a closed-form Stage-1 spectral estimator with a gated Stage-2 neural residual module. In Stage 1, gene profiles are standardized by root-mean-square scaling, and unperturbed control co-expression covariances and principal-component subspaces are estimated strictly from control cells. Drawing on the Adverse Outcome Pathway concept ^42–44^ and curated with reference to functional gene ontology, pathway signature and protein-interaction resources ^56–59^, thirteen signed biological key-event regulatory rules spanning proteasomal, translational, mitochondrial stress and unfolded-protein-response axes ^48,49^ define a sparse directed graph matrix $W$, from which a regularized graph inverse-resolvent kernel ^45^ $(I - \lambda W)^{-1}$ propagates target-gene priors onto downstream genes. Positive semi-definite similarity kernels ^40^ are constructed across three channels: linear dot-product and radial-basis-function gene descriptors, pathway and co-expression inverse-resolvent priors, and optional external embedding kernels (K562 perturbation latent factors, GenePT or scGPT embeddings). Exact analytical leave-one-out ridge regression ^39,41^ solves for closed-form residuals across kernel bandwidths without inner gradient descent, and non-negative weights blend precision-optimal (MSE and Pearson Δ) and contrastive (PDS) objectives along a geometric Pareto trade-off dial.

In Stage 2, a variational residual encoder (355,482 trainable parameters) receives Stage-1 predictions detached from gradient backpropagation, applies an orthogonal Givens-rotation latent mixing layer and decodes residual deltas via an antisymmetric attention head trained jointly with correlation, L1 error and pairwise contrastive discrimination losses over 95 epochs.

### Out-of-fold certification gate

Nested inner fivefold cross-validation ^46,47^ within each training fold generates out-of-fold Stage-1 and candidate blended Stage-1 + Stage-2 predictions for Co-RSI gating, analogous to finite-sample risk-controlled model selection ^37,38^. Treating each training perturbation $i \in \{1, \dots, n\}$ as an independent observation, Co-RSI computes the paired validation improvement $\Delta_i$ and certifies promotion only when the Student-$t$ lower confidence bound satisfies threshold $\tau$:

$$\mathrm{LCB}(\Delta) = \bar{\Delta} - t_{n-1,\,1-\alpha}\,\frac{s_\Delta}{\sqrt{n}} \ge \tau$$

When the criterion passes, Stage-2 residuals are blended into final predictions; otherwise inference abstains cleanly back to the Stage-1 spectral ensemble.

### Code freezing before external evaluation

Prior to processing or inspecting the Norman et al., Adamson et al. and RPE1 benchmarks, the five core algorithm modules were sealed with SHA-256 checksums on 11 December 2026 (UTC) before any external evaluation, and the checksum manifest and standalone verification script are included in the code repository. All external evaluations ran under the identical frozen protocol (five folds, 95 epochs, variational residual backbone, primary precision-gated output).

### Baselines

Under identical fivefold perturbation splits, we evaluated three internal baselines: a perturbation-mean baseline returning the training-fold mean delta profile; an analytical leave-one-out tuned $L_2$-regularized linear ridge baseline using target-gene co-expression descriptors ^32,39^, extended to linear ridge with external features whenever K562 factors, GenePT or scGPT embeddings were supplied; and an additive baseline on Norman et al. ^13^ that sums training-fold single-gene delta profiles for two-gene combinations where both genes were observed during training (falling back to linear ridge otherwise). We also evaluated official GEARS v0.1.2 ^26^ on the identical fivefold splits for perturbations covered by GEARS's curated gene graph (228 of 230 perturbations in Norman et al. and 82 of 87 perturbations in Adamson et al.).

### External gene embeddings

Pretrained 128-dimensional external gene fields were constructed by principal component analysis (PCA) from GenePT text embeddings ^30^ (covering 7,670 of 10,309 union dataset genes, 74.4%) and from static scGPT gene-token weights extracted from the human pretrained checkpoint ^28^ (covering 9,180 of 10,309 union genes, 89.0%). Each foundation-model run was paired with a matched-coverage control evaluating the identical perturbation subset without external embeddings (GenePT subsets: K562 $n = 1,820$, RPE1 $n = 1,914$, Adamson et al. $n = 87$, Norman et al. $n = 230$; scGPT subsets: K562 $n = 1,805$, RPE1 $n = 1,901$, Adamson et al. $n = 76$, Norman et al. $n = 225$). Full end-to-end transformer fine-tuning of scGPT was not performed owing to software incompatibilities in our computing environment.

### Evaluation metrics

For each test perturbation $i$ with observed mean delta vector $\mathbf{y}_i \in \mathbb{R}^{512}$ and predicted delta $\hat{\mathbf{y}}_i$, we measured: Pearson Δ (Pearson correlation between $\hat{\mathbf{y}}_i$ and $\mathbf{y}_i$); Pearson Δ (DE) (Pearson correlation restricted to the top 20 differentially expressed genes of perturbation $i$); centered Pearson (Systema ^33^ Pearson correlation after subtracting the test-fold mean perturbation vector $\bar{\mathbf{y}}$ from $\mathbf{y}_i$ and $\bar{\hat{\mathbf{y}}}$ from $\hat{\mathbf{y}}_i$ to remove shared background effects); DE-direction accuracy (fraction of top 20 DE genes matching observed sign); PDS (contrastive rank fraction measuring whether $\hat{\mathbf{y}}_i$ is closer to $\mathbf{y}_i$ than to other test perturbations); and MSE across the 512-gene panel.

### Statistical analysis

All statistical comparisons treated perturbations as the independent unit of analysis to avoid pseudoreplication across correlated cells or genes. Paired differences between MagAOP-Cell (precision mode) and each baseline were assessed using two-sided Wilcoxon signed-rank tests ^50^, controlled for family-wise error within each benchmark family using the Holm–Bonferroni step-down procedure ^51^ rather than false discovery rate control ^60^, with 95% confidence intervals computed from 10,000 stratified bootstrap resamples ^52^ across perturbations. Analyses were implemented in Python using NumPy ^61^, SciPy ^62^, Scanpy ^54^ and the scverse ecosystem ^55^, figures were rendered with Matplotlib ^63^, and algebraic/risk-bound identities (Supplementary Note 2) were machine-checked in Lean 4 ^64^.

Further information on research design is available in the Nature Portfolio Reporting Summary linked to this article.

---

## Data availability

All external validation datasets are publicly available single-cell Perturb-seq studies: the Replogle et al. K562 and RPE1 essential Perturb-seq screens ^14,16^, the Norman et al. 2019 CRISPRa screen ^13^ and the Adamson et al. 2016 UPR screen ^5,16^. Pretrained GenePT text embeddings were obtained from Zenodo record 10833191 ^30^, and static scGPT gene-token weights were obtained from the scGPT human release ^28^. Processed evaluation tables and statistical summaries are archived in the project repository.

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

1. Qi, L. S. et al. Repurposing CRISPR as an RNA-Guided Platform for Sequence-Specific Control of Gene Expression. *Cell* **152**, 1173–1183 (2013).
2. Gilbert, L. A. et al. CRISPR-Mediated Modular RNA-Guided Regulation of Transcription in Eukaryotes. *Cell* **154**, 442–451 (2013).
3. Gilbert, L. A. et al. Genome-Scale CRISPR-Mediated Control of Gene Repression and Activation. *Cell* **159**, 647–661 (2014).
4. Dixit, A. et al. Perturb-Seq: Dissecting Molecular Circuits with Scalable Single-Cell RNA Profiling of Pooled Genetic Screens. *Cell* **167**, 1853–1866.e17 (2016).
5. Adamson, B. et al. A Multiplexed Single-Cell CRISPR Screening Platform Enables Systematic Dissection of the Unfolded Protein Response. *Cell* **167**, 1867–1882.e21 (2016).
6. Jaitin, D. A. et al. Dissecting Immune Circuits by Linking CRISPR-Pooled Screens with Single-Cell RNA-Seq. *Cell* **167**, 1883–1896.e15 (2016).
7. Datlinger, P. et al. Pooled CRISPR screening with single-cell transcriptome readout. *Nat. Methods* **14**, 297–301 (2017).
8. Replogle, J. M. et al. Combinatorial single-cell CRISPR screens by direct guide RNA capture and targeted sequencing. *Nat. Biotechnol.* **38**, 954–961 (2020).
9. Schraivogel, D. et al. Targeted Perturb-seq enables genome-scale genetic screens in single cells. *Nat. Methods* **17**, 629–635 (2020).
10. Srivatsan, S. R. et al. Massively multiplex chemical transcriptomics at single-cell resolution. *Science* **367**, 45–51 (2020).
11. Frangieh, C. J. et al. Multimodal pooled Perturb-CITE-seq screens in patient models define mechanisms of cancer immune evasion. *Nat. Genet.* **53**, 332–341 (2021).
12. Gasperini, M. et al. A Genome-wide Framework for Mapping Gene Regulation via Cellular Genetic Screens. *Cell* **176**, 377–390.e19 (2019).
13. Norman, T. M. et al. Exploring genetic interaction manifolds constructed from rich single-cell phenotypes. *Science* **365**, 786–793 (2019).
14. Replogle, J. M. et al. Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. *Cell* **185**, 2559–2575.e28 (2022).
15. Regev, A. et al. The Human Cell Atlas. *eLife* **6**, e27041 (2017).
16. Peidli, S. et al. scPerturb: harmonized single-cell perturbation data. *Nat. Methods* **21**, 531–540 (2024).
17. Rood, J. E., Hupalowska, A. & Regev, A. Toward a foundation model of causal cell and tissue biology with a Perturbation Cell and Tissue Atlas. *Cell* **187**, 4520–4545 (2024).
18. Bunne, C. et al. How to build the virtual cell with artificial intelligence: Priorities and opportunities. *Cell* **187**, 7045–7063 (2024).
19. Lopez, R., Regier, J., Cole, M. B., Jordan, M. I. & Yosef, N. Deep generative modeling for single-cell transcriptomics. *Nat. Methods* **15**, 1053–1058 (2018).
20. Lotfollahi, M., Wolf, F. A. & Theis, F. J. scGen predicts single-cell perturbation responses. *Nat. Methods* **16**, 715–721 (2019).
21. Ji, Y., Lotfollahi, M., Wolf, F. A. & Theis, F. J. Machine learning for perturbational single-cell omics. *Cell Syst.* **12**, 522–537 (2021).
22. Lotfollahi, M. et al. Predicting cellular responses to complex perturbations in high‐throughput screens. *Mol. Syst. Biol.* **19**, MSB202211517 (2023).
23. Bunne, C. et al. Learning single-cell perturbation responses using neural optimal transport. *Nat. Methods* **20**, 1759–1768 (2023).
24. Kamimoto, K. et al. Dissecting cell identity via network inference and in silico gene perturbation. *Nature* **614**, 742–751 (2023).
25. Lotfollahi, M. et al. Biologically informed deep learning to query gene programs in single-cell atlases. *Nat. Cell Biol.* (2023). doi:10.1038/s41556-022-01072-x
26. Roohani, Y., Huang, K. & Leskovec, J. Predicting transcriptional outcomes of novel multigene perturbations with GEARS. *Nat. Biotechnol.* **42**, 927–935 (2024).
27. Theodoris, C. V. et al. Transfer learning enables predictions in network biology. *Nature* **618**, 616–624 (2023).
28. Cui, H. et al. scGPT: toward building a foundation model for single-cell multi-omics using generative AI. *Nat. Methods* **21**, 1470–1480 (2024).
29. Hao, M. et al. Large-scale foundation model on single-cell transcriptomics. *Nat. Methods* **21**, 1481–1491 (2024).
30. Chen, Y. & Zou, J. Simple and effective embedding model for single-cell biology built from ChatGPT. *Nat. Biomed. Eng.* **9**, 483–493 (2025).
31. Szałata, A. et al. Transformers in single-cell omics: a review and new perspectives. *Nat. Methods* **21**, 1430–1443 (2024).
32. Ahlmann-Eltze, C., Huber, W. & Anders, S. Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines. *Nat. Methods* **22**, 1657–1661 (2025).
33. Viñas Torné, R. et al. Systema: a framework for evaluating genetic perturbation response prediction beyond systematic variation. *Nat. Biotechnol.* **44**, 1050–1059 (2026).
34. Boiarsky, R. et al. Deeper evaluation of a single-cell foundation model. *Nat. Mach. Intell.* **6**, 1443–1446 (2024).
35. Kedzierska, K. Z., Crawford, L., Amini, A. P. & Lu, A. X. Zero-shot evaluation reveals limitations of single-cell foundation models. *Genome Biol.* **26**, 101 (2025).
36. Dwork, C. et al. The reusable holdout: Preserving validity in adaptive data analysis. *Science* **349**, 636–638 (2015).
37. Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I. & Zrnic, T. Prediction-powered inference. *Science* **382**, 669–674 (2023).
38. Angelopoulos, A. N. & Bates, S. Conformal Prediction: A Gentle Introduction. *Found. Trends Mach. Learn.* **16**, 494–591 (2023).
39. Hoerl, A. E. & Kennard, R. W. Ridge Regression: Biased Estimation for Nonorthogonal Problems. *Technometrics* **12**, 55–67 (1970).
40. Hofmann, T., Schölkopf, B. & Smola, A. J. Kernel methods in machine learning. *Ann. Statist.* **36**, 1171–1220 (2008).
41. Hastie, T., Tibshirani, R. & Friedman, J. *The Elements of Statistical Learning* 2nd edn (Springer, 2009).
42. Ankley, G. T. et al. Adverse outcome pathways: A conceptual framework to support ecotoxicology research and risk assessment. *Environ. Toxicol. Chem.* **29**, 730–741 (2010).
43. Vinken, M. The adverse outcome pathway concept: A pragmatic tool in toxicology. *Toxicology* **312**, 158–165 (2013).
44. Villeneuve, D. L. et al. Adverse Outcome Pathway (AOP) Development I: Strategies and Principles. *Toxicol. Sci.* **142**, 312–320 (2014).
45. Smola, A. J. & Kondor, R. Kernels and Regularization on Graphs. In *Lect. Notes Comput. Sci.* (Springer Berlin Heidelberg, 2003), 144–158.
46. Varma, S. & Simon, R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics* **7**, 91 (2006).
47. Bates, S., Hastie, T. & Tibshirani, R. Cross-Validation: What Does It Estimate and How Well Does It Do It? *J. Am. Stat. Assoc.* **119**, 1434–1445 (2024).
48. Gardner, B. M. & Walter, P. Unfolded Proteins Are Ire1-Activating Ligands That Directly Induce the Unfolded Protein Response. *Science* **333**, 1891–1894 (2011).
49. Hetz, C. The unfolded protein response: controlling cell fate decisions under ER stress and beyond. *Nat. Rev. Mol. Cell Biol.* **13**, 89–102 (2012).
50. Wilcoxon, F. Individual Comparisons by Ranking Methods. *Biometrics Bull.* **1**, 80 (1945).
51. Holm, S. A simple sequentially rejective multiple test procedure. *Scand. J. Stat.* **6**, 65–70 (1979).
52. Efron, B. Bootstrap Methods: Another Look at the Jackknife. *Ann. Statist.* **7**, 1–26 (1979).
53. Luecken, M. D. & Theis, F. J. Current best practices in single‐cell RNA‐seq analysis: a tutorial. *Mol. Syst. Biol.* **15**, MSB188746 (2019).
54. Wolf, F. A., Angerer, P. & Theis, F. J. SCANPY: large-scale single-cell gene expression data analysis. *Genome Biol.* **19**, 15 (2018).
55. Virshup, I. et al. The scverse project provides a computational ecosystem for single-cell omics data analysis. *Nat. Biotechnol.* **41**, 604–606 (2023).
56. Ashburner, M. et al. Gene Ontology: tool for the unification of biology. *Nat. Genet.* **25**, 25–29 (2000).
57. Subramanian, A. et al. Gene set enrichment analysis: A knowledge-based approach for interpreting genome-wide expression profiles. *Proc. Natl. Acad. Sci. U.S.A.* **102**, 15545–15550 (2005).
58. Liberzon, A. et al. The Molecular Signatures Database Hallmark Gene Set Collection. *Cell Syst.* **1**, 417–425 (2015).
59. Szklarczyk, D. et al. STRING v11: protein–protein association networks with increased coverage, supporting functional discovery in genome-wide experimental datasets. *Nucleic Acids Res.* **47**, D607–D613 (2019).
60. Benjamini, Y. & Hochberg, Y. Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *J. R. Stat. Soc. B* **57**, 289–300 (1995).
61. Harris, C. R. et al. Array programming with NumPy. *Nature* **585**, 357–362 (2020).
62. Virtanen, P. et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nat. Methods* **17**, 261–272 (2020).
63. Hunter, J. D. Matplotlib: A 2D Graphics Environment. *Comput. Sci. Eng.* **9**, 90–95 (2007).
64. Moura, L. d. & Ullrich, S. The Lean 4 Theorem Prover and Programming Language. In *Lect. Notes Comput. Sci.* (Springer International Publishing, 2021), 625–635.
