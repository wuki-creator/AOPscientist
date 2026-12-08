import Mathlib

set_option autoImplicit false
namespace RiskEvidence

/-- Risk of a convex combination, in terms of the two error second moments
and their raw cross moment. Bias is included in these moments. -/
def mixRisk (v m c w : ℝ) : ℝ :=
  (1-w)^2*v + w^2*m + 2*w*(1-w)*c

theorem risk_from_errors {ι : Type*} (s : Finset ι) (p x z : ι → ℝ) (w : ℝ) :
    (∑ i ∈ s, p i * ((1-w)*x i + w*z i)^2) =
      mixRisk (∑ i ∈ s, p i * x i^2) (∑ i ∈ s, p i * z i^2)
        (∑ i ∈ s, p i * (x i*z i)) w := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [mixRisk]
  | @insert i s hi ih =>
    simp only [Finset.sum_insert hi]
    rw [ih]
    unfold mixRisk
    ring

theorem risk_gain (v m c w : ℝ) :
    v - mixRisk v m c w = w * (2*(v-c)-w*(v+m-2*c)) := by
  unfold mixRisk
  ring

theorem strict_gain {v m c w : ℝ} (hw : 0 < w)
    (margin : w*(v+m-2*c) < 2*(v-c)) : mixRisk v m c w < v := by
  have h := mul_pos hw (sub_pos.mpr margin)
  rw [← risk_gain] at h
  linarith

theorem optimal_weight {v m c : ℝ} (h : 0 < v+m-2*c) (w : ℝ) :
    mixRisk v m c w - mixRisk v m c ((v-c)/(v+m-2*c)) =
      (v+m-2*c) * (w-(v-c)/(v+m-2*c))^2 := by
  unfold mixRisk
  field_simp [ne_of_gt h]
  ring

theorem optimizer_minimizes {v m c : ℝ} (h : 0 < v+m-2*c) (w : ℝ) :
    mixRisk v m c ((v-c)/(v+m-2*c)) ≤ mixRisk v m c w := by
  have hn := mul_nonneg h.le (sq_nonneg (w-(v-c)/(v+m-2*c)))
  rw [← optimal_weight h w] at hn
  linarith

theorem duplicate_no_gain (v w : ℝ) : mixRisk v v v w = v := by
  unfold mixRisk
  ring

/-- Squared-loss training with a real and a soft label has exactly the
same minimizers as training on their mixture for fixed labels and weights. -/
theorem training_target_identity (f y z w : ℝ) :
    (1-w)*(f-y)^2+w*(f-z)^2 =
      (f-((1-w)*y+w*z))^2 + w*(1-w)*(y-z)^2 := by ring

theorem optimum_admissible {v m c : ℝ} (hc : c < v) (hm : c ≤ m) :
    0 < (v-c)/(v+m-2*c) ∧ (v-c)/(v+m-2*c) ≤ 1 ∧
    mixRisk v m c ((v-c)/(v+m-2*c)) < v := by
  have hd : 0 < v+m-2*c := by linarith
  have hw := div_pos (sub_pos.mpr hc) hd
  refine ⟨hw, (div_le_one hd).mpr (by linarith), strict_gain hw ?_⟩
  rw [div_mul_cancel₀ _ (ne_of_gt hd)]
  linarith

theorem independent_label_equivalent {n m : ℝ} (noise : ℝ) (hn : 0 < n) (hm : 0 < m) :
    mixRisk (noise/n) (noise/m) 0 (m/(n+m)) = noise/(n+m) := by
  have hs : 0 < n+m := by linarith
  unfold mixRisk
  field_simp [ne_of_gt hn, ne_of_gt hm, ne_of_gt hs]
  ring

theorem effective_sample_gain {n v r : ℝ} (hn : 0 < n) (hr : 0 < r) (hi : r < v) :
    n < n*v/r := (lt_div_iff₀ hr).2 (mul_lt_mul_of_pos_left hi hn)

/-- A one-step sufficient decrease from an L-smooth upper bound along an
update direction. The squared norm and the gradient pairing are scalar inputs. -/
theorem training_descent {risk next eta L pairing normSq : ℝ} (he : 0 < eta)
    (smooth : next ≤ risk - eta * pairing + L*eta^2*normSq/2)
    (alignment : L*eta*normSq < 2*pairing) : next < risk := by
  have hm := mul_pos he (sub_pos.mpr alignment)
  nlinarith

theorem adoption_sound {truth observed radius delta : ℝ}
    (lower : observed-radius ≤ truth) (adopt : delta < observed-radius) :
    delta < truth := lt_of_lt_of_le adopt lower

/-- Induction accumulates only the separately certified gains. -/
theorem cumulative_gain (score : ℕ → ℝ) (delta : ℝ) (n : ℕ)
    (step : ∀ i < n, score i + delta ≤ score (i+1)) :
    score 0 + (n : ℝ)*delta ≤ score n := by
  induction n with
  | zero => simp
  | succ n ih =>
    have ha := ih (fun i hi => step i (Nat.lt_succ_of_lt hi))
    have hb := step n (Nat.lt_succ_self n)
    push_cast
    linarith

structure Evidence where
  unseenAtCutoff : Bool
  preregistered : Bool
  directTest : Bool
  replicated : Bool

def passes (e : Evidence) : Bool :=
  e.unseenAtCutoff && e.preregistered && e.directTest && e.replicated

theorem evidence_required (e : Evidence) :
    passes e = true ↔ e.unseenAtCutoff = true ∧ e.preregistered = true ∧
      e.directTest = true ∧ e.replicated = true := by
  simp [passes, and_assoc]

/-- A confirmed count is a lower bound on true discoveries IF the external
adjudication is sound. The candidate universe is a finite set of unique IDs. -/
theorem discovery_count_bound {ι : Type*} (s : Finset ι) (e : ι → Evidence)
    (genuine : ι → Bool) (sound : ∀ i ∈ s, passes (e i) = true → genuine i = true) :
    (s.filter (fun i => passes (e i) = true)).card ≤
      (s.filter (fun i => genuine i = true)).card := by
  apply Finset.card_le_card
  intro i hi
  obtain ⟨his, hp⟩ := Finset.mem_filter.mp hi
  exact Finset.mem_filter.mpr ⟨his, sound i his hp⟩

/-- The two structures produce identical observational pairs and different
second coordinates after setting the first coordinate to true. -/
def forwardObs (u : Bool) := (u,u)
def reverseObs (u : Bool) := (u,u)
def forwardSet (x _u : Bool) := (x,x)
def reverseSet (x u : Bool) := (x,u)

theorem observation_insufficient :
    (∀ u, forwardObs u = reverseObs u) ∧
    (forwardSet true false).2 ≠ (reverseSet true false).2 := by decide

theorem at_least_one_genuine {ι : Type*} (s : Finset ι) (e : ι → Evidence)
    (genuine : ι → Bool) (sound : ∀ i ∈ s, passes (e i) = true → genuine i = true)
    (nonempty : 0 < (s.filter (fun i => passes (e i) = true)).card) :
    ∃ i ∈ s, genuine i = true := by
  obtain ⟨i, hi⟩ := Finset.card_pos.mp nonempty
  obtain ⟨his, hp⟩ := Finset.mem_filter.mp hi
  exact ⟨i, his, sound i his hp⟩

/-- Finite-population union bound. A false causal claim must trigger at least
one of the constituent false positives. No independence between tests is used. -/
theorem family_error_bound {Ω ι : Type*} (samples : Finset Ω) (tests : Finset ι)
    (mass : Ω → ℝ) (falseAny : Ω → ℝ) (falseHit : ι → Ω → ℝ) (budget : ι → ℝ)
    (mass_pos : ∀ o ∈ samples, 0 ≤ mass o)
    (covered : ∀ o ∈ samples, falseAny o ≤ ∑ i ∈ tests, falseHit i o)
    (valid : ∀ i ∈ tests, ∑ o ∈ samples, mass o * falseHit i o ≤ budget i) :
    ∑ o ∈ samples, mass o * falseAny o ≤ ∑ i ∈ tests, budget i := by
  calc
    _ ≤ ∑ o ∈ samples, mass o * ∑ i ∈ tests, falseHit i o :=
      Finset.sum_le_sum (fun o ho => mul_le_mul_of_nonneg_left (covered o ho) (mass_pos o ho))
    _ = ∑ i ∈ tests, ∑ o ∈ samples, mass o * falseHit i o := by
      simp_rw [Finset.mul_sum]
      exact Finset.sum_comm
    _ ≤ _ := Finset.sum_le_sum valid

/-- In a local linear structural model with an isolated manipulation and
matched backgrounds, two distinct input values identify the direct slope. -/
theorem paired_slope_identified {a b u x₁ x₀ : ℝ} (hx : x₁ ≠ x₀) :
    ((a*x₁+b+u) - (a*x₀+b+u))/(x₁-x₀) = a := by
  apply (div_eq_iff (sub_ne_zero.mpr hx)).2
  ring

/-- With bounded residual imbalance, an observed contrast exceeding the bias
budget and a prespecified minimum effect certifies a positive direct slope. -/
theorem direct_effect_lower_bound {a dx bias obs radius threshold : ℝ}
    (hx : 0 < dx) (contrast : obs = a*dx + bias) (hb : bias ≤ radius)
    (hit : threshold*dx + radius < obs) : threshold < a := by
  apply (mul_lt_mul_iff_left₀ hx).mp
  linarith

end RiskEvidence
#print axioms RiskEvidence.risk_from_errors
#print axioms RiskEvidence.risk_gain
#print axioms RiskEvidence.strict_gain
#print axioms RiskEvidence.optimal_weight
#print axioms RiskEvidence.optimizer_minimizes
#print axioms RiskEvidence.duplicate_no_gain
#print axioms RiskEvidence.training_target_identity
#print axioms RiskEvidence.optimum_admissible
#print axioms RiskEvidence.independent_label_equivalent
#print axioms RiskEvidence.effective_sample_gain
#print axioms RiskEvidence.training_descent
#print axioms RiskEvidence.adoption_sound
#print axioms RiskEvidence.cumulative_gain
#print axioms RiskEvidence.evidence_required
#print axioms RiskEvidence.discovery_count_bound
#print axioms RiskEvidence.observation_insufficient
#print axioms RiskEvidence.at_least_one_genuine
#print axioms RiskEvidence.family_error_bound
#print axioms RiskEvidence.paired_slope_identified
#print axioms RiskEvidence.direct_effect_lower_bound
