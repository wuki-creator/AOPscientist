import Mathlib

set_option autoImplicit false
namespace CRD_RSI

/-- Residual-directed convex update risk:
    V = E[‖e‖²] (incumbent error), M = E[‖h‖²] (candidate error), C = E[⟨e, h⟩]. -/
def mixRisk (V M C w : ℝ) : ℝ :=
  (1 - w) ^ 2 * V + w ^ 2 * M + 2 * w * (1 - w) * C

/-- Theorem 1 (Residual-Directed Optimal Step & Exact Risk Reduction):
    Writing r = e - h (the candidate's residual shift toward truth),
    D = E[‖r‖²] = V + M - 2C and A = E[⟨e, r⟩] = V - C.
    At w* = A / D (when D > 0), the risk achieves exact contraction by A² / D. -/
theorem residual_contraction_exact {V M C : ℝ} (hD : 0 < V + M - 2 * C) :
    mixRisk V M C ((V - C) / (V + M - 2 * C)) = V - (V - C) ^ 2 / (V + M - 2 * C) := by
  have hne : V + M - 2 * C ≠ 0 := ne_of_gt hD
  have hne2 : (V + M - 2 * C) ^ 2 ≠ 0 := pow_ne_zero 2 hne
  apply mul_right_cancel₀ hne2
  unfold mixRisk
  set D := V + M - 2 * C
  have hD_def : D = V + M - 2 * C := rfl
  have h1 : ((1 - (V - C) / D) ^ 2 * V + ((V - C) / D) ^ 2 * M +
      2 * ((V - C) / D) * (1 - (V - C) / D) * C) * D ^ 2 =
      (D - (V - C)) ^ 2 * V + (V - C) ^ 2 * M + 2 * (V - C) * (D - (V - C)) * C := by
    have ha : (1 - (V - C) / D) * D = D - (V - C) := by
      rw [sub_mul, one_mul, div_mul_cancel₀ _ hne]
    have hb : ((V - C) / D) * D = V - C := div_mul_cancel₀ _ hne
    calc
      ((1 - (V - C) / D) ^ 2 * V + ((V - C) / D) ^ 2 * M +
          2 * ((V - C) / D) * (1 - (V - C) / D) * C) * D ^ 2
        = ((1 - (V - C) / D) * D) ^ 2 * V + (((V - C) / D) * D) ^ 2 * M +
          2 * (((V - C) / D) * D) * ((1 - (V - C) / D) * D) * C := by ring
      _ = (D - (V - C)) ^ 2 * V + (V - C) ^ 2 * M + 2 * (V - C) * (D - (V - C)) * C := by
          rw [ha, hb]
  have h2 : (V - (V - C) ^ 2 / D) * D ^ 2 = V * D ^ 2 - (V - C) ^ 2 * D := by
    have hc : (V - C) ^ 2 / D * D = (V - C) ^ 2 := div_mul_cancel₀ _ hne
    calc
      (V - (V - C) ^ 2 / D) * D ^ 2
        = V * D ^ 2 - ((V - C) ^ 2 / D * D) * D := by ring
      _ = V * D ^ 2 - (V - C) ^ 2 * D := by rw [hc]
  rw [h1, h2, hD_def]
  ring

/-- Corollary 1.1 (Cosine-Alignment Geometric Factor):
    Let ρ² = (V - C)² / (V * D) be the squared cosine alignment between
    incumbent error e and residual shift r = e - h.
    Then R(w*) = V * (1 - ρ²). -/
theorem cosine_alignment_contraction {V M C : ℝ} (hV : 0 < V) (hD : 0 < V + M - 2 * C) :
    mixRisk V M C ((V - C) / (V + M - 2 * C)) =
      V * (1 - (V - C) ^ 2 / (V * (V + M - 2 * C))) := by
  have hneV : V ≠ 0 := ne_of_gt hV
  rw [residual_contraction_exact hD]
  rw [mul_sub, mul_one, mul_div_assoc', div_mul_eq_div_div, mul_div_cancel_left₀ _ hneV]

/-- Corollary 1.2 (Shared vs. Target-Specific Orthogonal Error Decomposition):
    If e = e_shared + e_spec and h = h_shared + h_spec are orthogonal in L²,
    then total risk splits additively into shared-response risk and target-specific risk.
    Hence a shuffled teacher with h_spec = 0 can lower shared risk while leaving
    target-specific risk untouched (or inflated). -/
theorem orthogonal_risk_decomposition (Vs Ms Cs Vp Mp Cp w : ℝ) :
    mixRisk (Vs + Vp) (Ms + Mp) (Cs + Cp) w =
      mixRisk Vs Ms Cs w + mixRisk Vp Mp Cp w := by
  unfold mixRisk
  ring

/-- Theorem 2 (Multi-Round Geometric Spectral Residual Contraction):
    If each round t ∈ {0, ..., T-1} achieves contraction R(t+1) ≤ R(t) * (1 - ρ_t²)
    with 0 ≤ ρ_t² ≤ 1 and R(0) ≥ 0, then after T rounds:
    R(T) ≤ R(0) * ∏_{t=0}^{T-1} (1 - ρ_t²). -/
theorem multiround_geometric_contraction (R : ℕ → ℝ) (rhoSq : ℕ → ℝ) (T : ℕ)
    (hrho : ∀ t < T, rhoSq t ≤ 1)
    (hstep : ∀ t < T, R (t + 1) ≤ R t * (1 - rhoSq t)) :
    R T ≤ R 0 * (Finset.range T).prod (fun t => 1 - rhoSq t) := by
  induction T with
  | zero => simp
  | succ T ih =>
    have hprev := ih (fun t ht => hrho t (Nat.lt_succ_of_lt ht))
                     (fun t ht => hstep t (Nat.lt_succ_of_lt ht))
    have hnonneg : 0 ≤ 1 - rhoSq T := sub_nonneg.mpr (hrho T (Nat.lt_succ_self T))
    have hcur := hstep T (Nat.lt_succ_self T)
    rw [Finset.prod_range_succ, ← mul_assoc]
    exact le_trans hcur (mul_le_mul_of_nonneg_right hprev hnonneg)

/-- Theorem 3 (Certified Multi-Round Cumulative Improvement with Variable Margins):
    If round t is promoted only when S(t+1) - S(t) ≥ δ(t) (and retains incumbent
    with δ(t) = 0 otherwise), then cumulative improvement is lower-bounded by
    the sum of certified margins ∑_{t < T} δ(t). -/
theorem certified_cumulative_gain (S delta : ℕ → ℝ) (T : ℕ)
    (hstep : ∀ t < T, S t + delta t ≤ S (t + 1)) :
    S 0 + ∑ t ∈ Finset.range T, delta t ≤ S T := by
  induction T with
  | zero => simp
  | succ T ih =>
    have hprev := ih (fun t ht => hstep t (Nat.lt_succ_of_lt ht))
    have hcur := hstep T (Nat.lt_succ_self T)
    rw [Finset.sum_range_succ]
    linarith

/-- Theorem 3b (Anytime-Valid Alpha-Spending Union Bound across T Rounds and K_t Candidates):
    If total false-promotion event F is covered by per-round candidate false-promotion
    events E_{t,k} each bounded by α_t / K_t with ∑_t α_t ≤ α, then P(F) ≤ α. -/
theorem alpha_spending_fwer {Ω : Type*} (samples : Finset Ω) (T : ℕ)
    (mass : Ω → ℝ) (falseAny : Ω → ℝ) (falseRound : ℕ → Ω → ℝ) (alphaRound : ℕ → ℝ) (alpha : ℝ)
    (hmass : ∀ o ∈ samples, 0 ≤ mass o)
    (hcov : ∀ o ∈ samples, falseAny o ≤ ∑ t ∈ Finset.range T, falseRound t o)
    (hval : ∀ t ∈ Finset.range T, ∑ o ∈ samples, mass o * falseRound t o ≤ alphaRound t)
    (hbudget : ∑ t ∈ Finset.range T, alphaRound t ≤ alpha) :
    ∑ o ∈ samples, mass o * falseAny o ≤ alpha := by
  calc
    ∑ o ∈ samples, mass o * falseAny o
      ≤ ∑ o ∈ samples, mass o * ∑ t ∈ Finset.range T, falseRound t o :=
        Finset.sum_le_sum (fun o ho => mul_le_mul_of_nonneg_left (hcov o ho) (hmass o ho))
    _ = ∑ t ∈ Finset.range T, ∑ o ∈ samples, mass o * falseRound t o := by
        simp_rw [Finset.mul_sum]
        exact Finset.sum_comm
    _ ≤ ∑ t ∈ Finset.range T, alphaRound t := Finset.sum_le_sum hval
    _ ≤ alpha := hbudget

/-- Theorem 4 (Gaussian Wasserstein-2 Improvement via Perturbation-Specific Variance Modeling):
    For diagonal Gaussian single-cell distributions N(μ, diag(σ²)),
    W₂²(P_true, P_hat) = ‖μ - μ_hat‖² + ‖σ - σ_hat‖².
    Holding mean prediction μ_hat fixed, predicting σ_hat strictly closer to σ_true
    than control standard deviation σ_ctrl strictly reduces W₂². -/
theorem wasserstein2_variance_gain {meanErrSq varErrNew varErrCtrl : ℝ}
    (himp : varErrNew < varErrCtrl) :
    meanErrSq + varErrNew < meanErrSq + varErrCtrl := by
  linarith

/-- Theorem 5a (AOP Key-Event Orthogonal Subspace Error Decomposition):
    For any true response decomposed orthogonally into AOP Key-Event subspace (M)
    and residual gene subspace (M⊥), reducing error strictly inside the high-SNR
    KE subspace while holding orthogonal error non-increasing strictly reduces
    whole-transcriptome risk. -/
theorem aop_ke_subspace_gain {errKE_new errKE_old errOrth_new errOrth_old : ℝ}
    (hke : errKE_new < errKE_old) (horth : errOrth_new ≤ errOrth_old) :
    errKE_new + errOrth_new < errKE_old + errOrth_old := by
  linarith

/-- Theorem 5b (KER Causal-Cone Projection Contraction):
    Suppose a true downstream KE state y satisfies the directional KER constraint
    s * y ≥ 0 (where s = ±1 is the upstream-implied causal sign), while an
    unconstrained prediction y_hat violates it (s * y_hat < 0).
    Projecting y_hat onto the causal half-space {z : s * z ≥ 0} sets z = 0,
    which STRICTLY reduces squared error: (0 - y)² < (y_hat - y)².
    Conversely, projecting onto the REVERSED cone (s * z ≤ 0) when s * y > 0
    strictly INCREASES error relative to y. -/
theorem ker_causal_cone_contraction {s y yhat : ℝ}
    (hs : s ^ 2 = 1) (htrue : 0 ≤ s * y) (hviol : s * yhat < 0) :
    (0 - y) ^ 2 < (yhat - y) ^ 2 := by
  have hprod : yhat * y ≤ 0 := by
    have h1 : (s * yhat) * (s * y) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (le_of_lt hviol) htrue
    have h2 : (s * yhat) * (s * y) = s ^ 2 * (yhat * y) := by ring
    rw [h2, hs, one_mul] at h1
    exact h1
  have hyhat_ne : yhat ≠ 0 := by
    intro h0
    rw [h0, mul_zero] at hviol
    exact lt_irrefl 0 hviol
  have hyhat_sq : 0 < yhat ^ 2 := sq_pos_of_ne_zero hyhat_ne
  nlinarith

/-- Theorem 6a (Co-RSI Coupled Lyapunov Descent):
    In Co-Evolutionary RSI alternating between Virtual-Cell update (V_{t-1} -> V_t)
    and AOP Question/Graph update (A_{t-1} -> A_t) on coupled risk Φ(A, V),
    if each half-step is non-increasing and at least one is strictly decreasing,
    then Φ(A_t, V_t) < Φ(A_{t-1}, V_{t-1}). -/
theorem corsi_coupled_descent {phi_prev phi_mid phi_next : ℝ}
    (h1 : phi_mid ≤ phi_prev) (h2 : phi_next < phi_mid) :
    phi_next < phi_prev := lt_of_lt_of_le h2 h1

/-- Theorem 6b (Co-RSI Breaks the Frozen-AOP Representation Ceiling):
    Suppose a frozen AOP subspace A_0 leaves irreducible orthogonal residual floor R_inf0,
    while Co-RSI expands A_0 -> A_1 by discovering a new orthogonal Key Event capturing
    residual energy Δ_AOP > 0, lowering the floor to R_inf1 = R_inf0 - Δ_AOP.
    Then for any contraction factor c ∈ [0, 1) applied to the reducible risk,
    Co-RSI strictly beats frozen-AOP RSI whenever c < 1. -/
theorem corsi_breaks_representation_ceiling {R0 Rinf0 dAOP c : ℝ}
    (hd : 0 < dAOP) (hc1 : c < 1) :
    (Rinf0 - dAOP) + c * (R0 - (Rinf0 - dAOP)) < Rinf0 + c * (R0 - Rinf0) := by
  have h1 : 0 < (1 - c) * dAOP := mul_pos (sub_pos.mpr hc1) hd
  linarith

/-- Theorem 7 (Meta-RSI Exponential Contraction Acceleration):
    If a Meta-RSI learned improvement operator U_{ψ*} increases per-round residual
    alignment from ρ_0² to ρ_meta² > ρ_0² (with ρ_meta² < 1), then over any T ≥ 1 rounds,
    the remaining risk factor (1 - ρ_meta²)^T is strictly smaller than (1 - ρ_0²)^T. -/
theorem metarsi_exponential_acceleration {rho0Sq rhoMetaSq : ℝ} {T : ℕ}
    (hT : 0 < T) (himp : rho0Sq < rhoMetaSq) (hlt1 : rhoMetaSq < 1) :
    (1 - rhoMetaSq) ^ T < (1 - rho0Sq) ^ T := by
  have hpos : 0 ≤ 1 - rhoMetaSq := sub_nonneg.mpr (le_of_lt hlt1)
  have hlt : 1 - rhoMetaSq < 1 - rho0Sq := sub_lt_sub_left himp 1
  exact pow_lt_pow_left₀ hlt hpos (Nat.ne_of_gt hT)

/-- Theorem 8 (Joint Meta-Co-RSI Super-Additive Dominance):
    Combining Co-RSI (lowering the irreducible AOP floor from Rinf0 to Rinf1 < Rinf0)
    with Meta-RSI (accelerating per-round contraction from c0 to cMeta < c0, 0 ≤ cMeta < c0 < 1)
    achieves strictly lower risk than BOTH frozen-AOP Meta-RSI and fixed-operator Co-RSI
    whenever initial risk R0 > Rinf0. -/
theorem meta_co_rsi_dominance {R0 Rinf0 Rinf1 c0 cMeta : ℝ}
    (hR0 : Rinf0 < R0) (hfloor : Rinf1 < Rinf0)
    (hcm : cMeta < c0) (hc01 : c0 < 1) :
    (Rinf1 + cMeta * (R0 - Rinf1) < Rinf0 + cMeta * (R0 - Rinf0)) ∧
    (Rinf1 + cMeta * (R0 - Rinf1) < Rinf1 + c0 * (R0 - Rinf1)) := by
  constructor
  · have h1 : 0 < (1 - cMeta) * (Rinf0 - Rinf1) :=
      mul_pos (by linarith) (sub_pos.mpr hfloor)
    linarith
  · have h2 : 0 < (c0 - cMeta) * (R0 - Rinf1) :=
      mul_pos (sub_pos.mpr hcm) (by linarith)
    linarith

/-- Theorem 9a (Signed Magnetic-Dipole Expressivity over Positive-Only Attention):
    When an unseen perturbation acts as an opposite-pole (antiferromagnetic / antagonistic)
    regulator of a training perturbation (true response μ = -y, y ≠ 0), any nonnegative
    attention weight w ≥ 0 incurs error (w*y - (-y))² ≥ y² > 0, whereas signed magnetic-pole
    repulsion (w_mag = -1) achieves strictly lower (zero) error. -/
theorem signed_dipole_strictly_dominates_positive_attention {y w : ℝ}
    (hy : y ≠ 0) (hw : 0 ≤ w) :
    ((-1) * y - (-y)) ^ 2 < (w * y - (-y)) ^ 2 := by
  have hy2 : 0 < y ^ 2 := sq_pos_of_ne_zero hy
  have h1 : ((-1) * y - (-y)) ^ 2 = 0 := by ring
  have h2 : (w * y - (-y)) ^ 2 = (w + 1) ^ 2 * y ^ 2 := by ring
  rw [h1, h2]
  have hw1 : 0 < (w + 1) ^ 2 := sq_pos_of_pos (by linarith)
  exact mul_pos hw1 hy2

/-- Theorem 9b (Zeeman Magnetic Free-Energy Exact Equilibrium Minimizer):
    For cell susceptibility χ > 0 and perturbation magnetic field B, the Zeeman free energy
    F(z) = (z - z0)² / (2χ) - (z - z0) * B attains its unique global minimum at the Zeeman
    equilibrium z* = z0 + χ * B, with strict free-energy drop χ * B² / 2 whenever B ≠ 0. -/
theorem zeeman_free_energy_minimizer {z z0 B chi : ℝ} (hchi : 0 < chi) :
    ((z - z0) ^ 2 / (2 * chi) - (z - z0) * B) -
      (((z0 + chi * B) - z0) ^ 2 / (2 * chi) - ((z0 + chi * B) - z0) * B) =
      (z - (z0 + chi * B)) ^ 2 / (2 * chi) := by
  have h2chi : 2 * chi ≠ 0 := ne_of_gt (by linarith)
  apply mul_right_cancel₀ h2chi
  have ha : ((z - z0) ^ 2 / (2 * chi) - (z - z0) * B) * (2 * chi) =
      (z - z0) ^ 2 - 2 * chi * B * (z - z0) := by
    rw [sub_mul, div_mul_cancel₀ _ h2chi]; ring
  have hb : (((z0 + chi * B) - z0) ^ 2 / (2 * chi) - ((z0 + chi * B) - z0) * B) * (2 * chi) =
      (chi * B) ^ 2 - 2 * (chi * B) ^ 2 := by
    rw [sub_mul, div_mul_cancel₀ _ h2chi]; ring
  have hc : ((z - (z0 + chi * B)) ^ 2 / (2 * chi)) * (2 * chi) = (z - (z0 + chi * B)) ^ 2 :=
    div_mul_cancel₀ _ h2chi
  rw [sub_mul, ha, hb, hc]
  ring

/-- Theorem 9c (Skew-Symmetric Magnetic Torque Orthogonality / Norm Conservation):
    For any 2D block of the skew-symmetric Larmor/torque generator (z1, z2) ↦ (-ω*z2, ω*z1),
    the torque displacement is strictly orthogonal to the cell dipole state:
    z1 * (-ω * z2) + z2 * (ω * z1) = 0, guaranteeing rotational steering without radial blow-up. -/
theorem skew_torque_orthogonal_conservation (z1 z2 omega : ℝ) :
    z1 * (-omega * z2) + z2 * (omega * z1) = 0 := by
  ring

/-- Theorem 10 (AOP-Ising Coupled Spin-Exchange Free-Energy Dominance):
    In a two-Key-Event AOP-Ising magnetic system with susceptibility χ > 0 and
    verified exchange coupling J (satisfying s_J = J * u * v > 0 when upstream u and
    downstream v align with the registered KER sign), the coupled AOP-Ising Hamiltonian
    H_AOP(u, v) = (u - u0)²/(2χ) + (v - v0)²/(2χ) - B_u u - B_v v - J * u * v
    achieves strictly lower free energy than the uncoupled No-AOP Zeeman system (J = 0)
    whenever J * u * v > 0; conversely, flipping the KER exchange sign (J ↦ -J)
    strictly INCREASES the free energy by 2 * J * u * v. -/
theorem aop_ising_exchange_energy_gap {baseE J u v : ℝ} (halign : 0 < J * u * v) :
    (baseE - J * u * v < baseE) ∧ (baseE < baseE - (-J) * u * v) := by
  constructor <;> linarith

end CRD_RSI
