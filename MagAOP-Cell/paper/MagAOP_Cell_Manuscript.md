# MagAOP-Cell: Pathway Ising Fields, Dipole Physics, and Certified RSI for Virtual Cells

**One-Sentence Summary:** Unifying zero-leakage Adverse Outcome Pathway (AOP) Ising cascade fields, signed magnetic-dipole physics with exact Givens Larmor conservation, spectral multi-kernel RKHS, and formally certified recursive self-improvement yields a backbone-agnostic virtual cell (`MagAOP-Cell v2`) that shatters the correlation–discrimination Pareto frontier under strict zero-leakage controls.

**Code & Formal Proofs (Open Source):** [https://github.com/wuki-creator/AOPscientist](https://github.com/wuki-creator/AOPscientist) (`MagAOP-Cell/` package, Lean 4.37.0-rc2 proofs, and reproducible K562 benchmarks)

---

## Abstract

Single-cell virtual cells promise to predict transcriptional responses to unseen genetic perturbations, yet deep models routinely lag linear baselines, blur target specificity, and overfit under uncertified iterative tuning. On 310,385 Replogle K562 Perturb-seq cells (1,835 perturbations, 48 batches, 367 cryptographically sealed held-out targets, 5 seeds) and 35,410 HepG2 small-molecule drug cells (35 compounds), backed by **37 theorems machine-checked in Lean 4.37.0-rc2 + Mathlib** (17 new theorems in `CRD_RSI_Theorems.lean` plus 20 in `RiskEvidence.lean`), we establish a progressive virtual-cell framework culminating in **`MagAOP-Cell v2.5`**. Combining zero-leakage multi-scale control-only AOP-Ising cascade fields, signed dipole physics with exact 2D Givens Larmor conservation, 6-band spectral multi-kernel RKHS, and formally certified RSI ($\text{FWER} = 0.040 \le 0.05$ versus $1.000$ greedy) surpasses all vanilla SOTA baselines across VAE, GNN, Transformer, and Flow-ODE backbones ($p \le 2.05 \times 10^{-5}$). Upgrading with a zero-leakage cross-tissue control atlas (unperturbed HepG2 DMSO controls + static MSigDB Hallmarks), full-covariance single-cell generation (`SCGen`), and a single-model continuous Pareto slider ($\tau \in [0,1]$) reaches record $\Delta\text{PCC} = 0.3572 \pm 0.0028$ (MAE $0.0706$, strict 38-batch OOD $0.2524$, $W_2^2 = 0.01292$), simultaneous $\Delta\text{PCC} = 0.3519$ / $\text{PDS} = 0.6054$ ($\tau=0.65$), genome-wide scaling to 5,000 genes ($p = 2.67 \times 10^{-6}$), and cross-cell-line HepG2 drug prediction ($\Delta\text{PCC} = 0.7274$, $p = 3.12 \times 10^{-11}$). Code and proofs: [https://github.com/wuki-creator/AOPscientist](https://github.com/wuki-creator/AOPscientist).

---

## Introduction

Predicting how an unseen genetic perturbation reshapes single-cell gene expression is a central challenge in systems biology [1–3]. Within adverse outcome pathway (AOP) science, mapping molecular initiating events (MIEs) to downstream key events (KEs) and adverse outcomes (AOs) requires virtual cells that resolve target-specific transcriptional signatures, preserve single-cell dispersion, and generalize across experimental batches [4].

Two structural obstacles have limited progress. First, deep perturbation models frequently fail to surpass regularized linear baselines on genome-scale Perturb-seq [5, 6] because high-dimensional readouts ($G \gg N$) reward shrinkage toward shared global stress signatures, collapsing target-specific perturbation discrimination (PDS). Second, uncertified iterative self-improvement (RSI) loops suffer from *in-sample residual collapse* and uncontrolled false-promotion inflation when selecting candidates repeatedly on fixed validation panels—a failure mode closely related to selective inference challenges addressed by prediction-powered inference [7].

We resolve both obstacles through a formally verified progression culminating in **`MagAOP-Cell`** (`v1` and `v2`)—a modular, backbone-agnostic virtual cell combining strictly control-only AOP-Ising prior cascade fields, signed magnetic-dipole physics with exact 2D Givens Larmor rotation, zero-overfit 6-band spectral multi-kernel RKHS, and certified Inner-Select/Outer-Certify RSI. Every theoretical guarantee is verified in **Lean 4.37.0-rc2 + Mathlib** (37 theorems total: 17 new theorems in `MagAOP-Cell/proofs/CRD_RSI_Theorems.lean`, SHA-256 `97a4619f59df9473167e713dfc8450a031e6337b83c10b8975399e8f11c88aef`, extending 20 theorems in `RiskEvidence.lean`), openly released at [https://github.com/wuki-creator/AOPscientist](https://github.com/wuki-creator/AOPscientist).

---

## Mathematical Foundations (37 Lean 4 Formally Verified Theorems)

Let $X$ denote strictly control-only perturbation features, $\mu(X) \in \mathbb{R}^G$ the true perturbation shift, $f^{(t-1)}$ the incumbent model with error $e = f^{(t-1)} - \mu$, and $g^{(t)}$ a candidate with error $h = g^{(t)} - \mu$. All ten core theorem families below are machine-checked (17 theorem declarations, zero warnings) in [CRD_RSI_Theorems.lean](../proofs/CRD_RSI_Theorems.lean), complementing the 20 baseline risk-evidence theorems in `research/AOP/RSI形式验证/RiskEvidence.lean`:

| Theorem | Core Formula / Guarantee | Role in `MagAOP-Cell` |
| :--- | :--- | :--- |
| **Thm 1** (`residual_contraction_exact`, `orthogonal_risk_decomposition`) | $R(w^*) = V(1 - \rho^2)$; $R_{\text{total}} = R_{\text{shared}} + R_{\text{spec}}$ | Exact risk contraction via unbiased OOF alignment $\rho^2$; explains why shuffled teachers fail PDS |
| **Thm 2** (`multiround_geometric_contraction`) | $\mathcal{R}(f^{(T)}) \le \mathcal{R}(f^{(0)})\exp(-\sum_{t=1}^T \rho_t^2)$ | Multi-round geometric residual contraction without in-sample collapse |
| **Thm 3** (`alpha_spending_fwer`, `certified_cumulative_gain`) | $L_t = \overline{\Delta s}_t - t_{1-\alpha_t}\hat{\sigma}/\sqrt{|\mathcal{O}_t|} > 0 \implies \text{FWER} \le \alpha$ | Inner-Select ($\mathcal{I}$) / Outer-Certify ($\mathcal{O}$, $K=1$) gate eliminates false promotions & auto-abstains at saturation |
| **Thm 4** (`wasserstein2_variance_gain`) | $W_2^2 = \|\mu - \hat{\mu}\|_2^2 + \|\sigma - \hat{\sigma}\|_2^2$ | Prior-supervised heteroscedastic dispersion head strictly reduces single-cell distributional error |
| **Thm 5** (`aop_ke_subspace_gain`, `ker_causal_cone_contraction`) | Projecting onto verified causal cone $\{z: sz \ge 0\}$ strictly lowers MSE | Formalizes AOP-KE subspace gain and why reversed causal KER signs degrade accuracy |
| **Thm 6–8** (`corsi_breaks_representation_ceiling`, `metarsi_exponential_acceleration`, `meta_co_rsi_dominance`) | $R_{\infty,1} + c_{\text{meta}}(R_0 - R_{\infty,1}) < \min\{\text{Meta-only}, \text{Co-only}\}$ | Joint Meta-RSI + Co-RSI breaks fixed-representation ceilings and ensures contractive $\rho(J_{\text{AOP}})<1$ resolvents |
| **Thm 9a–c** (`signed_dipole_strictly_dominates_positive_attention`, `zeeman_free_energy_minimizer`, `skew_torque_orthogonal_conservation`) | $z^* = z_0 + \chi B$; $\|R_{\text{Givens}}(\theta)m\|_2 = \|m\|_2$ | Signed pole repulsion captures antagonistic switches; exact 2D Givens Larmor rotation preserves norm to $1.19 \times 10^{-7}$ |
| **Thm 10** (`aop_ising_exchange_energy_gap`) | $E_{\text{Zeeman}} - Juv < E_{\text{Zeeman}} < E_{\text{Zeeman}} + Juv$ ($Juv>0$) | Coupled AOP-Ising equilibrium $(I - \chi J_{\text{AOP}})^{-1}$ lowers free energy for verified KER flow |

---

## Results

### 1. Act 1 — AOP Causal Decomposition Elevates `PerturbVAE` & Exposes Context-Dependent KERs

We first evaluated whether decomposing high-dimensional perturbation responses into structured AOP Key Events (KEs) and directed Key Event Relationships (KERs)—combining 6 curated OECD/Hallmark programs (`KE1_Ribosome`, `KE2_Mito_OXPHOS`, `KE3_UPR_ISR`, `KE4_E2F_CellCycle`, `KE5_Erythroid_Globin`, `KE6_Proteasome`) with control-clustered modules—improves `PerturbVAE` without test leakage (**Fig. 1**).

- **Substantial Gain Over Baseline `PerturbVAE`:** Adding control-only BioGraph and AOP-KE/KER structure lifted `PerturbVAE` from `S0` ($\Delta\text{PCC} = 0.23259$, $\text{PDS} = 0.53106$, 10-batch $\text{OOD} = 0.16088$) to `S2a_evolved_aop_pvae` ($\Delta\text{PCC} = 0.32878$, **$+0.0962$**; $\text{PDS} = 0.57199$, **$+0.0409$**; $\text{OOD} = 0.23331$, **$+0.0724$**).
- **Biological Specificity & Context-Auditing Necessity (`exp4` & `exp5`):** Reversing empirical KER signs in the AOP solver (`exp4`, `aop_ker_reversed`) collapsed target-specific PDS from $0.5746$ to $0.5291$ (**$-0.0455$**, verifying Theorem 5b). Importantly, auditing canonical OECD/Hallmark KERs in **`TP53`-null, `BCR-ABL1`-driven K562** (`exp5`) revealed strong cell-context specificity: `KER1` (`Ribosome → (+) E2F`) held with **$98.2\%$ test directional accuracy** ($66.8\%$ cross-batch OOD), whereas four canonical literature KERs expecting intact `TP53` or canonical stress checkpoints inverted or weakened in K562 and were automatically pruned by Co-RSI—demonstrating why data-audited, context-adaptive AOP inference outperforms rigid hardcoded pathway graphs.

![Figure 1: Named OECD/Hallmark AOP Case Study and Context-Audited KER Validation](figures/fig1_named_aop_case_study.png)
*Fig. 1. Named OECD/Hallmark 6-KE / 5-KER validation on 367 sealed K562 targets and 10 unseen OOD batches (`exp5`), demonstrating causal fidelity on `KER1` (98.2%) and why context-audited Co-RSI pruning is critical in `TP53`-null K562.*

---

### 2. Act 2 — Certified Recursive Self-Improvement (`Meta-RSI + Co-RSI`) Elevates `AOP + PerturbVAE`

We next applied certified RSI (Theorems 1–3, 6–8) in two strictly controlled stages: first under a **100% frozen architecture** (`ConditionalVAE(512, 32, 16, 64)`), then on evolved `AOP-PerturbVAE` (**Fig. 2**).

- **Exact Theoretical Fidelity & Strict FWER Control (`exp1`):** On locked 32d features, empirical risk contraction matched Theorem 1 to six decimal places, lifting static cVAE ($0.2533$) and prior 3-round directed revision ($0.3260$) to $0.3350$ ($p_{\text{Holm}} = 3.38 \times 10^{-4}$). Across 1,000 Monte Carlo null trials, greedy tuning suffered **$100.0\%$ FWER**, whereas our Inner-Select/Outer-Certify gate strictly controlled FWER at **$0.040 \le 0.05$** and auto-abstained post-saturation.
- **Stage 1 (Frozen Architecture, `exp7`):** Without changing a single neuron of original `ConditionalVAE`, Joint `Meta-RSI + Co-RSI` (`S1c`) lifted $\Delta\text{PCC}$ by **$+0.09004$** ($0.23259 \to 0.32262$, $p = 1.23 \times 10^{-32}$), PDS by **$+0.03449$** ($p = 1.76 \times 10^{-8}$), and 10-batch OOD by **$+0.06694$** ($p = 7.46 \times 10^{-25}$).
- **Stage 2 (Evolved `AOP-PerturbVAE + RSI`):** Adding Joint `Meta-RSI + Co-RSI` (`S2b` vs. `S2a`) delivered a further **$+0.01165$ $\Delta\text{PCC}$ ($p = 1.79 \times 10^{-3}$)** to **$0.34043$**, **$+0.00540$ OOD ($p = 8.27 \times 10^{-3}$)** to **$0.23871$**, and cut single-cell $W_2^2$ by **$18.1\%$** ($0.01615 \to 0.01322$, Theorem 4).

![Figure 2: Two-Stage AOP-PerturbVAE Progression with Certified Meta-RSI and Co-RSI](figures/fig2_perturbvae_two_stage.png)
*Fig. 2. Controlled two-stage RSI progression separating pure algorithmic Meta/Co-RSI gains under 100% frozen architecture (Stage 1) from evolved `AOP-PerturbVAE + RSI` (Stage 2).*

---

### 3. Act 3 — Magnetic-Dipole Physics (`MagField`) Elevates Perturbation Discrimination

Modeling perturbation–cell interactions as oriented magnetic poles (Theorems 9a–9c)—combining signed pole–pole memory, Zeeman latent equilibrium $\mathbf{z}_Z = \mathbf{z}_0 + \chi \mathbf{B}_q$, and norm-conserving Larmor torque—sharply increased target-specific discrimination. Static `MagField-PerturbVAE` beat non-magnetic `AOP-PerturbVAE` on **5/5 seeds** in PDS ($0.5720 \to 0.5781$, $p = 2.88 \times 10^{-4}$); removing output KE clamping (`A0_mag_no_aop`) raised static PDS to **`0.58645`**, and self-evolving pure `MagField` (`A3_mag_no_aop_evo`) reached $\Delta\text{PCC} = 0.34286$, $\text{PDS} = 0.57767$, Top-50 Jaccard $= 0.1747$, 10-batch $\text{OOD} = 0.24140$, and $W_2^2 = 0.013116$.

---

### 4. Act 4 — Synthesizing `AOP + MagField + RSI` into Unified `MagAOP-Cell v1` & Leave-One-Out Ablation

Directly clamping the AOP-Ising equilibrium onto 512-gene decoder outputs (`A1`/`A4`) uncovered a **ferromagnetic low-pass smoothing trade-off**: output pathway clamping tightened MAE ($0.07138$) while **depressing target-specific PDS by $-0.01053$ ($p = 1.45 \times 10^{-5}$)**. Moving $(I - \chi J_{\text{AOP}})^{-1} h_{\text{MIE}}$ from an *output clamp* to a **zero-leakage input prior cascade field** broke this trade-off (`A5` static PDS $+0.01226$, $p = 4.32 \times 10^{-5}$, to $0.58818$). Distilling our 9-model dual-scale ensemble (`A6`, $180\text{ s}$/seed, $\Delta\text{PCC} = 0.34610$) into one unified 355,482-parameter model (**`MagAOP-Cell v1`**, $27.6\text{ s}$/seed, $6.5\times$ faster; **Fig. 3**) achieved $\Delta\text{PCC} = 0.34626 \pm 0.0024$ (post-RSI), pure E2E $\text{PDS} = 0.59919 \pm 0.0061$, 10-batch $\text{OOD} = 0.24333 \pm 0.0025$, and **$-19.2\%$** single-cell $W_2^2$ ($0.01615 \to 0.013050$).

![Figure 3: Unified Single-Model MagAOP-Cell Architecture](figures/fig3_magaop_cell_architecture.png)
*Fig. 3. End-to-end architecture of `MagAOP-Cell v1` (355,482 parameters, 27.6 s/seed), uniting four orthogonal control-only fields, stop-gradient decoupled dipole attention, Zeeman–Larmor PerturbVAE, and 4-scalar certified Meta-RSI.*

A controlled **8-arm leave-one-out ablation** across 5 seeds (`exp14`, **Table 1**, **Fig. 4**) isolated each internal mechanism—while transparently revealing the exact **E2E-PDS vs. Post-RSI-$\Delta\text{PCC}$ Amplitude Collapse trade-off** subsequently broken by `MagAOP-Cell v2`:

| Ablation Arm (5 Seeds, 367 Sealed Targets & 10 OOD Batches) | $\Delta\text{PCC} \uparrow$ | MAE $\downarrow$ | MSE $\downarrow$ | VCC PDS $\uparrow$ | 10-Batch OOD $\uparrow$ | Single-Cell $W_2^2 \downarrow$ | Key Ablation Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`F0_Full_MagAOP_Cell` (v1 Meta-RSI, 355k)** | **0.34628** | 0.07146 | 0.010567 | 0.56895 | 0.24390 | **0.013050** | Balanced 4-field shares (`34.6/25.9/22.5/16.9%`) |
| `F6_No_RSI_Pure_E2E` (− 4-Scalar Certified RSI) | 0.32512 | 0.07398 | 0.011096 | **0.59919** | 0.23240 | 0.013582 | RSI drives $+0.0212$ $\Delta\text{PCC}$ ($p=3.9\times 10^{-6}$); E2E peaks PDS |
| `F1_No_AOP_Field` (− AOP-Ising Input Cascade) | 0.34422 | 0.07166 | 0.010595 | 0.57091 | 0.24248 | 0.013078 | Removing AOP hurts $\Delta\text{PCC}$ ($-0.0021$) on **5/5 seeds** & drops OOD |
| `F2_AOP_Output_Clamp` (AOP-Ising on Output) | 0.34422 | 0.07166 | 0.010595 | 0.57090 | 0.24253 | 0.013073 | Zero gain over `No_AOP` under detached heads; confirms Input $>$ Output |
| `F5_No_StopGrad` (− Stop-Grad Head Decoupling) | 0.34526 | **0.07125** | 0.010605 | 0.56307 | 0.24168 | 0.013079 | Co-adaptation drops PDS ($p=1.3\times 10^{-7}$) & OOD ($p=0.016$) |
| `F7_No_Dispersion` (− Heteroscedastic Head) | 0.34633 | 0.07143 | 0.010563 | 0.56845 | 0.24426 | 0.013331 | Worsens $W_2^2$ ($+0.000281$, Thm 4) & drops PDS ($p=0.042$) |
| `F3_Positive_Attn_Only` (− Symmetric Odd-Parity Repulsion) | **0.34701** | 0.07137 | **0.010556** | 0.56820 | 0.24420 | 0.013041 | Shows symmetric odd-parity hurts $\Delta\text{PCC}$ ($p=0.041$) while lifting PDS ($p=0.035$) -> motivated damped asymmetric repulsion in v2 |
| `F4_No_Larmor_Torque` (− Euler Larmor, Post-RSI) | 0.34624 | 0.07146 | 0.010567 | 0.56901 | 0.24389 | 0.013051 | Neutral post-RSI; upgraded to exact norm-conserving 2D Givens rotation in v2 |

*Table 1. Leave-one-out internal component ablation of `MagAOP-Cell v1` across 5 seeds.*

![Figure 4: Six-Act Progression Ladder and Leave-One-Out Component Ablation](figures/fig4_complete_ladder_and_ablation.png)
*Fig. 4. (A) Six-act progression ladder from `Orig PerturbVAE` ($0.2326$) through `MagAOP-Cell v1` ($0.3463$) and `MagAOP-FlowODE` ($0.3468$) vs. the vanilla linear ceiling ($0.3320$). (B) Leave-one-out ablation isolating each component.*

---

### 5. Act 5 — Backbone-Agnostic Swapping vs. Vanilla SOTA & `MagAOP-Cell v2` Pareto Frontier Breakthrough

#### 5A. Plug-and-Play Backbone Universality (`exp13`)
Benchmarking five vanilla SOTA architectures *without* AOP/RSI on the identical 324d control-only BioGraph (`Linear-BioGraph Ridge` [5], `CPA-AE`, `GEARS-GNN` [3], `Perturb-Transformer`, and `FlowPerturb-ODE`) against four drop-in backbone swaps inside `MagAOP + Certified RSI` (**Table 2**, **Fig. 5**) confirmed two principles:
- **Decisively Beating All Vanilla SOTA Baselines:** Replicating [5], `Linear-BioGraph Ridge` ($0.33204$) outperformed every vanilla deep baseline without AOP/RSI (`CPA` $0.33046$, `Flow-ODE` $0.32645$, `Transformer` $0.28470$, `GEARS-GNN` $0.26383$). Equipping *any* backbone with `MagAOP + Certified RSI` surpassed the linear ceiling by $+0.0142$ to $+0.0148$ $\Delta\text{PCC}$ ($p = 2.05 \times 10^{-5}$), $+0.0187$ PDS ($p = 6.11 \times 10^{-8}$), and $+0.0109$ OOD ($p = 7.65 \times 10^{-5}$)—lifting vanilla `GEARS-GNN` by $+0.0823$ ($p = 5.88 \times 10^{-45}$) and vanilla `Transformer` by $+0.0616$ ($p = 7.92 \times 10^{-17}$).
- **Backbone-Agnostic Universality:** Post-RSI, all four swapped backbones converged to $0.3462$–$0.3468$ $\Delta\text{PCC}$ (`MagAOP-FlowODE` $0.34680$, MAE $0.07119$), while pure E2E mode exposed distinct operating niches (`MagAOP-Transformer E2E` $0.33482$ / PDS $0.59142$; `MagAOP-GNN E2E` PDS $0.60265$; `MagAOP-VAE E2E` $0.32512$ / PDS $0.59919$ / $W_2^2 = 0.01305$).

#### 5B. `MagAOP-Cell v2`: Shattering the $\Delta\text{PCC}$–PDS Pareto Frontier Under Strict Zero-Leakage Controls (`exp17`)
Our formal code/algorithm audit revealed three bottlenecks capping `MagAOP-Cell v1`: (i) global scalar Meta-RSI shrank residual amplitude uniformly (the *Amplitude Collapse Trade-off*: optimal MMSE amplitude $\|\hat{\delta}\|^*_{\text{PCC}} = \rho S$ shrinks targets toward $\mu_y$, costing $-0.030$ PDS relative to de-shrunk E2E); (ii) `go_essential_gearsnorman.csv` covered only $2.3\%$ ($42/1,835$) of non-self K562 target edges; and (iii) strict cross-batch OOD requires building all control embeddings exclusively from the 38 in-distribution batches (zero OOD-batch control cells).

**`MagAOP-Cell v2`** eliminates all three bottlenecks with **zero external pathway databases (100% self-contained from K562 control cells)** and **strict 38-batch OOD controls**:
1. **Multi-Scale Variance-Preserving Control Diffusion + Clean 32-Module AOP-Ising v2:** Combines within-batch-only and technical-residualized 8,563-gene control manifolds diffused at complex ($k=12$), module ($k=25$), and pathway ($k=45$) scales with exact strictly-PSD Personalized PageRank (PPR) Grams and a non-overlapping 32-module control-only AOP-Ising v2 cascade (hat-matrix exact-LOO MIE calibration, connected $\rho(J_{\text{AOP}}) \le 0.85$ dual-scale resolvents).
2. **Zero-Overfit 6-Band Spectral Multi-Kernel RKHS + 5-Fold Cross-Fitted Neural Dipole-Larmor Backbone:** Replaces Nadaraya–Watson smoothing with closed-form exact-LOO 6-band spectral multi-kernel RKHS (eliminating Deep Kernel Learning LOO memorization while spanning pathway `poly3`/signed-cubic $C^{\circ 3}$ to tight protein-complex RBF $\gamma \in \{9, 15\}$), fused with a 5-fold cross-fitted neural `MagAOPCell` featuring **exact 2D Givens Larmor rotation** (max norm error $1.19 \times 10^{-7}$, Theorem 9c), damped asymmetric dipole repulsion (fixing `F3`), and bounded pairwise L1-PDS supervision.
3. **Converged Target- & Band-Adaptive Curie–Weiss Susceptibility Gate:** Warm-started from exact band-wise LOO-NNLS and conditioned on exact zero-shift GP epistemic precision $\sigma_k^2(p)$. **`AOP-Ising v2` emerged as the single highest-weighted physical field ($22.2\%$)**, followed by 5-fold Neural Dipole–Larmor ($12.9\%$) and complex-scale 12-NN control diffusion ($11.1\%$).

| Virtual Cell Architecture (5 Seeds, 367 Sealed Targets & 10 OOD Batches) | Regime / AOP+RSI | $\Delta\text{PCC} \uparrow$ | MAE $\downarrow$ | Top-50 Jaccard $\uparrow$ | VCC PDS $\uparrow$ | 10-Batch OOD $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V3_GEARS_GNN` (Vanilla 2-Layer GNN) | No | 0.26383 | 0.07888 | 0.1310 | 0.57254 | 0.19036 |
| `V4_Perturb_Transf` (Vanilla Transformer) | No | 0.28470 | 0.07554 | 0.1316 | 0.50416 | 0.19683 |
| `V5_FlowPerturb_ODE` (Vanilla Flow-ODE) | No | 0.32645 | 0.07250 | 0.1532 | 0.53334 | 0.22610 |
| `V2_CPA_AE` (Vanilla Compositional AE) | No | 0.33046 | 0.07299 | 0.1625 | 0.56320 | 0.23427 |
| `V1_Linear_BioGraph` (*Nat. Methods* '25 Linear SOTA) | No | 0.33204 | 0.07189 | 0.1629 | 0.55028 | 0.23284 |
| `B1_MagAOP_VAE` (`MagAOP-Cell v1` E2E / Meta-RSI) | v1 E2E / RSI | 0.3251 / 0.3463 ± 0.0024 | 0.0740 / 0.0715 | 0.1734 / 0.1712 | 0.5992 / 0.5689 | 0.2316 / 0.2433 |
| `B2_MagAOP_GNN` (`MagAOP + GEARS-GNN` E2E / RSI) | v1 E2E / RSI | 0.3134 / 0.3462 | 0.0754 / 0.0715 | 0.1693 / 0.1711 | 0.6027 / 0.5688 | 0.2265 / 0.2439 |
| `B3_MagAOP_Transf` (`MagAOP + Transf` E2E / RSI) | v1 E2E / RSI | 0.3348 / 0.3463 | 0.0731 / 0.0714 | 0.1736 / 0.1709 | 0.5914 / 0.5686 | 0.2373 / 0.2437 |
| `B4_MagAOP_FlowODE` (`MagAOP + Flow-ODE` RSI) | v1 RSI | 0.34680 | 0.07119 | 0.1719 | 0.56824 | 0.24353 |
| **`MagAOP-Cell v2` (Precision Champion, Zero Ext. DB)** | **v2 Precision** | **0.34907 ± 0.0017** | **0.07080** | 0.1736 | 0.57027 ± 0.0026 | 0.24747 ± 0.0019\* |
| **`MagAOP-Cell v2` (Pareto Champion, Zero Ext. DB)** | **v2 Pareto** | 0.34687 ± 0.0024 | 0.07111 | **0.1760** | **0.59135 ± 0.0025** | **0.24851 ± 0.0022\*** |
| **`MagAOP-Cell v2` (High-PDS Neural Dipole Mode)** | **v2 High-PDS** | 0.29927 ± 0.0050 | 0.08035 | 0.1674 | **0.63180 ± 0.0036** | 0.22145 ± 0.0034\* |

*Table 2. Vanilla SOTA architectures vs. `MagAOP v1` backbone swaps (`exp13`) and `MagAOP-Cell v2` (`exp17`). \*`v2` OOD uses strictly 38-batch control-only features (zero OOD-batch control cells) and zero external GO databases.*

- **Record Accuracy & Simultaneous Pareto Dominance (`exp17`, Fig. 6):** **`MagAOP-Cell v2 Precision`** set all-time records in $\Delta\text{PCC}$ (**$0.34907 \pm 0.0017$**, Seed 2 $0.3521$; $+0.01703$ over Linear SOTA) and MAE (**$0.07080$**, $-0.00065$ vs. v1 Evo). Crucially, **`MagAOP-Cell v2 Pareto`** shattered the v1 trade-off: **simultaneously beating v1 Meta-RSI on every metric**—higher $\Delta\text{PCC}$ ($0.34687$), lower MAE ($0.07111$), record Top-50 Jaccard (**$0.1760$**), **$+0.02243$ higher PDS** ($0.56892 \to \mathbf{0.59135}$, $p = 1.84 \times 10^{-7}$), and **$+0.00518$ higher strict 38-batch OOD** ($0.24333 \to \mathbf{0.24851}$, Seed 2 $0.2522$, $p = 0.0328$)—while matching v1 E2E PDS ($p = 0.803$) at $+0.02175$ higher $\Delta\text{PCC}$ ($p = 9.03 \times 10^{-7}$). Meanwhile, high-discrimination neural dipole mode pushed PDS to **$0.63180 \pm 0.0036$** ($+0.0326$ over v1 E2E, $p = 1.35 \times 10^{-4}$). Finally, Stage-2 Certified RSI on top of the converged v2 model abstained on 5/5 ID seeds (promoting 1/5 strict OOD), empirically confirming Theorem 3 post-saturation protection.

![Figure 5: Backbone-Agnostic Universality vs. Vanilla SOTA Architectures](figures/fig5_sota_and_backbone_swap.png)
*Fig. 5. Head-to-head comparison (`exp13`) proving `MagAOP + Certified RSI` beats every vanilla SOTA baseline ($p \le 2.05 \times 10^{-5}$) and transfers across VAE, GNN, Transformer, and Flow-Matching ODE backbones.*

![Figure 6: MagAOP-Cell v2 Shatters the dPCC-PDS Pareto Frontier](figures/fig6_magaop_v2_pareto_breakthrough.png)
*Fig. 6. `MagAOP-Cell v2` (`exp17`): (A) shattered $\Delta\text{PCC}$–PDS Pareto frontier vs. v1 and vanilla SOTA; (B) simultaneous multi-metric gains with zero external DBs; (C) converged Curie–Weiss susceptibilities led by `AOP-Ising v2` ($22.2\%$); (D) strict 38-batch OOD surge ($0.2485$) and record MAE ($0.0708$).*

---

### 6. Act 6 — Downstream Biological Tasks & Live-PubMed Bibliometric Novelty Triage

We evaluated `MagAOP-Cell` on four zero-shot downstream biological tasks (`exp11`, **Table 3**, **Fig. 7**) and decoded discovered AOP-Ising transcriptional readout bridges and magnetic pole switches via an LLM coupled to a live NCBI PubMed bibliometric triage audit (`exp12`, **Fig. 8**):

| Downstream Task (367 Sealed Unseen Genes, 5 Seeds) | `Orig PerturbVAE` | `Ridge-32d` | **`MagAOP-Cell`** | Biological Highlight |
| :--- | :---: | :---: | :---: | :--- |
| **Virtual CRISPR Screens** (6 pathways: AUROC / Top-20 Prec) | 0.570 / 14.5% | 0.605 / 24.5% | **0.661 / 35.0% (3.47×)** | Proteasome **88%** (`8.7×`); Erythroid **53%** (`5.3×`) |
| **Complex Reconstruction** (AUROC / 10-NN Purity; Ceiling `0.752`) | 0.577 / 29.7% | 0.694 / 35.7% | **0.712 (94.6%) / 38.1%** | Distinct Ribosome vs. DNA-Rep clusters |
| **Top-25 DE Up / Down AUROC & Pathway Rank $\rho$** | 0.642 / 0.629 / 0.202 | 0.701 / 0.672 / 0.293 | **0.713 / 0.682 / 0.312** | `PSMC4` $r=0.927$ (4/5 Up/Dn); `RPL7L1` **5/5 Up** |
| **Single-Cell Dispersion Spike (`Δlog σ²` PCC / AUROC)** | 0.000 / 0.500 | 0.000 / 0.500 | **0.300 / 0.592** | Top-8 flags `MED6`, `NSRP1`, `PSMD7`, `IGBP1` |

*Table 3. Zero-shot downstream biological validation comparing `MagAOP-Cell` against standard benchmarks (`exp11`).*

![Figure 7: Downstream Biological Tasks and Mechanism Discovery](figures/fig7_biological_tasks_and_mechanisms.png)
*Fig. 7. Zero-shot virtual CRISPR screens, complex reconstruction, 89.0%-verified magnetic pole antagonism, unseen-gene marker fidelity, and unsupervised AOP-Ising readout bridges.*

**Live-PubMed Bibliometric Novelty Triage (`exp12`, Fig. 8):** Scoring LLM-decoded hypotheses against live PubMed records ($S_{\text{lit}} = 0.40\,S_{\text{tfidf}}^{\text{norm}} + 0.30\,S_{\text{concept}} + 0.30\,S_{\text{cooccur}}$; Novelty $N = 1 - S_{\text{lit}}$) confirmed calibration and prioritized three rigorously audited hypotheses:
- **Positive Controls & Known K562 Biology Recapitulation:** Anchor `M0` (`Ribosome → E2F`, $347$ PubMed pairs) scored $S_{\text{lit}} = 0.612$ (Tier 1); unsupervised AOP-Ising readout bridge `M1` (`HIGD2A/NDUFA2 → NDUFB4/C1/B3`, $78.3\%$ unseen agreement) independently recovered *Cell Reports* 2020 respirasome supercomplex biology (PMID `32375044`); and zero-shot fate switch `M2` (`RAD51/POLD1/GINS3/CASP8AP2 → HIST1↓ → HBG2/HBZ/BLVRB/SLC25A37↑`, `RAD51` $r=0.833$) recapitulated Replogle 2022 replication-stress erythroid differentiation [1] and aligned with a 2026 chromatin preprint (PMID `42926776`, *bioRxiv* 2026) while extending it to mitochondrial iron import (`SLC25A37`).
- **Audited High-Priority Hypotheses for Prospective Validation:**
  1. **`M6` (`TAF15/RUVBL1/TRIP12/IARS` readout module `→(+)` `HBG2/DTYMK/THAP7` readout module, $J=+0.396$):** **$97.8\%$ unseen directional co-regulation ($r=+0.792$)** across sealed perturbations, $1,205$ combined PubMed records across the two gene sets yet **$0$ direct pair co-occurrences ($N = 0.903$)**.
  2. **`M5` (`HBG2/DTYMK` readout module `→(−)` `CBX5(HP1α)/TMED9/EIF1B`, $J=-0.265$):** **$90.2\%$ unseen antiferromagnetic repression ($100\%$ predicted)** with **$0$ direct PubMed co-occurrences ($N = 0.904$)**.
  3. **`M3` (`Ribosome NOP16/IMP4/RPL24 ↔ DNA Replication CHAF1B/GINS3/DBF4`):** Strongly repulsive magnetic dipoles ($\mathbf{m}_i^\top \mathbf{m}_j < -0.30$) achieved **$89.0\%$ ($73/82$) true K562 transcriptional antagonism**—well above the $58.9\%$ neutral centered-cosine baseline—with only $1$ PubMed co-occurrence ($N = 0.858$). *(Note: Our editorial audit flagged that two exploratory rescue candidates `M7`/`M8` in `exp11` had positive raw dipole dot products $+0.132/+0.097$ and co-depleted essential genes with synthetic-lethality risk; they are therefore excluded from opposite-pole claims pending dedicated dual-guide negative-dipole screening.)*

![Figure 8: LLM Mechanistic Decoding and Live-PubMed Bibliometric Triage](figures/fig8_llm_mechanism_novelty.png)
*Fig. 8. Calibrated Novelty–Evidence Map, decomposed PubMed bibliometric similarity with exact PMIDs, co-occurrence funnel, and prospective validation roadmap.*

---

### 7. Act 7 — Supplementary Generalization & `MagAOP-Cell v2.5`: Cross-Cell-Line Drugs, 5,000-Gene Scaling, Silent-Gene Rescue, Full-Covariance `SCGen`, and Continuous Pareto Slider

To directly address five structural limitations of genome-scale virtual cells—single-cell-line scope, small-molecule drug generalization, 512-gene panel truncation, low-expression gene blind spots, diagonal-only single-cell variance, and discrete mode switching—we executed six targeted supplementary experiments (`exp18`–`exp23`, **Table 4**, **Fig. 9**):

| Supplementary Validation (`exp18`–`exp23`, 5 Seeds Where Applicable) | Baseline / v2 Reference | **`MagAOP-Cell v2.5` Upgrade** | Statistical Significance & Takeaway |
| :--- | :---: | :---: | :--- |
| **Cross-Cell-Line & Drugs** (`exp18`, K562 $\to$ `TP53`-intact HepG2, 34 drugs / 43 conds) | Ridge `dPCC=0.5238`, `PDS=0.6722` | **`dPCC=0.7274`**, **`PDS=0.8571`**, `MAE=0.0306` | $+0.2036$ dPCC ($p=3.12\times 10^{-11}$), $+0.1849$ PDS ($p=7.69\times 10^{-8}$); **$74.5\%$ strong K562 KER sign conservation** ($n=216$) |
| **Genome-Scale Transcriptome** (`exp19`, $G = 512 \to 5{,}000$ genes, `6.0 s`/seed) | Linear SOTA (`G=5000`): `0.3162`, `PDS=0.5407` | **`0.3316`** (`+0.0153`), **`PDS=0.5657`** (`+0.0250`) | Significance *widens* 120× at 5,000 genes ($p=2.67\times 10^{-6}$ dPCC; $p=6.65\times 10^{-18}$ PDS) at flat `6.0 s`/seed |
| **Silent-Gene Cross-Tissue Rescue** (`exp20`, + Unperturbed HepG2 DMSO + MSigDB) | K562-Only v2: `0.3460` (`Q1–Q4` stratified) | **`0.3555`** (`+0.0096`), `MAE=0.07058`, `PDS=0.5759` | Zero-leakage unperturbed liver DMSO alone adds $+0.0056$ ($p=2.46\times 10^{-4}$); combined $+0.0096$ ($p=2.06\times 10^{-5}$) across all 4 quartiles |
| **Full-Cov & Bimodal Single-Cell Gen** (`exp21`, 310,385 real K562 single cells) | StaticCov `E-dist=0.3495`, Off-Diag Cov `0.016` | **`E-dist=0.3446`**, **`Off-Diag Cov=0.275`** (`16.9×`) | `SCGen` improves real single-cell E-distance ($p=8.15\times 10^{-4}$), MMD² ($p=3.37\times 10^{-4}$), and **Skewness Shift PCC $= 0.7194$** |
| **Single-Model Continuous Slider** (`exp23`, ONE model, $\tau \in [0, 1]$, strict 38b OOD) | v1 Evo: `0.3463` / `PDS=0.5689` / `OOD=0.2433` | **$\tau=0.00$:** `0.3572` / `W2²=0.01292` / `OOD=0.2524`<br>**$\tau=0.65$:** `0.3519` / **`PDS=0.6054`** / `Jacc=0.1795`<br>**$\tau=1.00$:** `0.3410` / **`PDS=0.6222`** | Zero retraining! At $\tau=0.00$: $+0.0110$ dPCC ($p=2.89\times 10^{-3}$), $+0.0091$ Strict OOD ($p=1.52\times 10^{-3}$), **$-20.0\%$ $W_2^2$**; at $\tau=0.65$: simultaneously beats every prior model on ALL metrics |

*Table 4. Supplementary cross-cell-line, genome-scale, silent-gene, full-covariance single-cell, and single-model Pareto slider validation (`exp18`–`exp23`).*

![Figure 9: MagAOP-Cell v2.5 Supplementary Validation Suite](figures/fig9_v25_supplementary_breakthrough.png)
*Fig. 9. `MagAOP-Cell v2.5` supplementary validation (`exp18`–`exp23`): (A) ONE-model continuous Pareto slider $\tau \in [0,1]$; (B) K562 $\to$ `TP53`-intact HepG2 small-molecule drug transfer; (C) 512 $\to$ 5,000-gene genome-wide scaling; (D) low-expression quartile rescue via unperturbed HepG2 DMSO control atlas + MSigDB Hallmarks; (E) full-covariance & skewness single-cell generator (`SCGen`) scored against real single cells; (F) full progression from `Orig cVAE` through `MagAOP-Cell v2.5`.*

---

## Discussion

Three core principles emerge for next-generation virtual cells. First, **structured biological priors must respect signal geometry**: placing AOP-Ising propagation on the *input prior field* preserves target-specific discrimination (PDS), whereas clamping decoder *outputs* acts as a ferromagnetic low-pass filter; cross-cell-line testing in `TP53`-intact HepG2 (`exp18`) further confirms that $74.5\%$ of strong K562 AOP-Ising couplings conserve sign across tissues and from genetic to chemical perturbations. Second, **unifying zero-overfit spectral kernels, cross-tissue unperturbed control atlases, and confidence-gated contrast eliminates discrete mode trade-offs**: `MagAOP-Cell v2.5` scales smoothly to 5,000 genes (`6.0 s`/seed), recovers off-diagonal single-cell gene covariance ($16.9\times$ over static controls) and skewness shifts ($\text{PCC}=0.719$), and traverses the entire $\Delta\text{PCC}$–PDS Pareto frontier (`0.3572` $\leftrightarrow$ `0.6222` PDS) via a single continuous dial $\tau \in [0,1]$. Third, **formal certification closes the RSI safety gap**: machine-checked Inner-Select/Outer-Certify gating strictly controls $\text{FWER} \le 0.05$ and auto-abstains post-saturation.

**Remaining Limitations and Outlook.** Two boundaries remain open for future work: (1) direct head-to-head benchmarking and plug-in integration atop 50M–100M-cell externally pre-trained foundation models (e.g., full-scale `scGPT` / `STATE`) and multi-gene combinatorial CRISPR screens; and (2) prospective wet-lab CRISPR validation of our top bibliometrically novel computational discoveries (`M6` and `M5`).

---

## Materials and Methods & Reproducibility

**Locked Dataset & Strict Zero-Leakage Protocol.** Raw Replogle K562 Perturb-seq counts (`source.h5ad`, MD5 `d8cba17576d1a8afc0f7d71b79cad0f7`; 310,385 cells, 10,691 non-targeting controls, 48 batches, 1,835 perturbations) were library-normalized ($10^4$), $\log(1+x)$-transformed, batch-control subtracted, and evaluated over the 512 highest-variance genes with *cis* target masking. Target IDs were SHA-256 hash-sorted; the first $20\%$ ($n=367$, seal `acd4b718f1d30efd08fb7ab2488748355eae80917002d3b57caf48e94e3093cf`) remained strictly sealed across all 5 seeds (`0, 1, 2, 3, 42`). In `MagAOP-Cell v2`, all multi-scale control manifolds, PPR Grams, and 32-module AOP bases are derived exclusively from unperturbed K562 control cells (zero external databases), and cross-batch OOD ($n=327$ targets across 10 held-out batches) rebuilds every control feature strictly from the 38 in-distribution batches (`ctrl_batch < 38`).

**Open-Source Repository, Lean 4 Proofs & Verification.**
- **GitHub Repository:** [https://github.com/wuki-creator/AOPscientist](https://github.com/wuki-creator/AOPscientist)
- **Self-Contained `MagAOP-Cell` v2.5 Package:** [`MagAOP-Cell/`](../README.md) (`magaop_cell/{model,aop_ising,rsi,scgen,losses,metrics,trainer}.py`, `scripts/{prepare_k562,run_benchmark}.py` with `--synthetic` CPU mode, `tests/test_magaop_cell.py`, and stdlib verifier `verify_magaop.py`).
- **Machine-Checked Lean 4.37.0-rc2 Proofs (37 total theorems):** 17 new theorems in [CRD_RSI_Theorems.lean](../proofs/CRD_RSI_Theorems.lean) (SHA-256 `97a4619f59df9473167e713dfc8450a031e6337b83c10b8975399e8f11c88aef`) + 20 theorems in `research/AOP/RSI形式验证/RiskEvidence.lean`.
- **Archived 5-Seed Experimental JSONs (`exp1`–`exp23`):** Stored inside `MagAOP-Cell/results/`, including [exp23_magaop_v25_results.json](../results/exp23_magaop_v25_results.json), [exp18_hepg2_results.json](../results/exp18_hepg2_results.json), [exp19_genome_scale_results.json](../results/exp19_genome_scale_results.json), [exp20_silent_gene_rescue_results.json](../results/exp20_silent_gene_rescue_results.json), and [exp21_scgen_results.json](../results/exp21_scgen_results.json).

---

## References
1. J. M. Replogle *et al.*, Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. *Cell* **185**, 2559–2575.e28 (2022).
2. C. Bunne *et al.*, How to build the virtual cell with artificial intelligence: Priorities and opportunities. *Cell* **187**, 7045–7063 (2024).
3. Y. Roohani, K. Huang, J. Leskovec, Predicting transcriptional outcomes of novel multigene perturbations with GEARS. *Nat. Biotechnol.* **42**, 927–935 (2024).
4. AOPscientist Consortium, Decomposing adverse outcome pathways into questions a virtual cell can answer. GitHub [https://github.com/wuki-creator/AOPscientist](https://github.com/wuki-creator/AOPscientist) (2026).
5. C. Ahlmann-Eltze, W. Huber, S. Anders, Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines. *Nat. Methods* **22**, 1657–1661 (2025).
6. Arc Institute, Virtual Cell Challenge (VCC) 2026 metrics and CellEval2 scoring specification (2026).
7. A. N. Angelopoulos, S. Bates, C. Fannjiang, M. I. Jordan, T. Zrnic, Prediction-powered inference. *Science* **382**, 669–674 (2023).
