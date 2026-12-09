/-
Copyright (c) 2026 Tomasz Kania, Szymon Wąsowicz. All rights reserved.
Released under the license described in the repository's LICENSE file.
Authors: Tomasz Kania, Szymon Wąsowicz
-/
module

public import GaussLobattoBounds.Reduction
public import Mathlib.Order.Filter.Basic
public import Mathlib.Topology.Algebra.Order.Field
public import Mathlib.Topology.Instances.Real.Lemmas

/-!
# Sections 4 and 5: the refined bracket and the certified estimator

A `GLPair k` packages two quadrature rules `G` (Gauss) and `L` (Lobatto) on `[-1,1]`, together
with the facts that the paper uses about them:

* both have nodes in `[-1,1]`, and both error functionals `E^G = I - G`, `E^L = L - I`
  annihilate `Π_k` (with `k = 2n - 1`);
* the Gauss kernel is non-negative, `K_G ≥ 0` (Lemma 4.4);
* **kernel dominance** `K_G ≤ K_L` (Lemma 4.5, due to Brass–Schmeisser for general `n`).

For general `n` the last two are quoted results. For `n = 1, 2` they are proved in
`GaussLobattoBounds.Rules`, which gives complete instances.

From these we derive, for every `f` with a Popoviciu representation of order `k` (i.e. every
`k`-convex `f`):

* **Theorem 4.1** (classical bracket) `G[f] ≤ I[f] ≤ L[f]`;
* **Theorem 4.7** (refined bracket) `I[f] ≤ (G[f] + L[f]) / 2`;
* **Proposition 5.1** (certified estimator) `|I[f] - Q[f]| ≤ |L[f] - G[f]| / 4`, `Q = ¾G + ¼L`,
  also for `k`-concave `f`;
* **Proposition 5.2** (optimality of the interval centre), a statement about real numbers;
* **Proposition 5.3** (sharpness of `1/4`), for any pair whose rules have the endpoint structure of
  Gauss and Lobatto;
* **Proposition 5.5** (composite bound), summing local certificates.
-/

@[expose] public section

open MeasureTheory Set Filter Topology

noncomputable section

namespace GaussLobatto

open QFun

/-- The integral `I[f] = ∫_{-1}^1 f`. -/
abbrev I : QFun := QFun.integral

/-- A Gauss/Lobatto pair of order `k = 2n - 1`, with the properties used in the paper. -/
structure GLPair (k : ℕ) where
  /-- the Gauss rule `G_n` -/
  G : QFun
  /-- the Lobatto rule `L_{n+1}` -/
  L : QFun
  G_nodes : G.NodesIn
  L_nodes : L.NodesIn
  /-- `E^G = I - G` annihilates `Π_k` -/
  G_exact : (I - G).Annihilates k
  /-- `E^L = L - I` annihilates `Π_k` -/
  L_exact : (L - I).Annihilates k
  /-- Lemma 4.4: `K_G ≥ 0` -/
  KG_nonneg : ∀ t ∈ Icc (-1 : ℝ) 1, 0 ≤ (I - G).kernel k t
  /-- Lemma 4.5: `K_G ≤ K_L` -/
  KG_le_KL : ∀ t ∈ Icc (-1 : ℝ) 1, (I - G).kernel k t ≤ (L - I).kernel k t

namespace GLPair

variable {k : ℕ} (P : GLPair k)

/-- The certified estimator `Q_n = ¾ G_n + ¼ L_{n+1}`. -/
def Q : QFun := (3 / 4 : ℝ) • P.G + (1 / 4 : ℝ) • P.L

lemma eval_Q (f : ℝ → ℝ) : P.Q.eval f = 3 / 4 * P.G.eval f + 1 / 4 * P.L.eval f := by
  simp [Q]

lemma eval_neg (Λ : QFun) (f : ℝ → ℝ) : Λ.eval (fun x => -f x) = -Λ.eval f := by
  have := Λ.eval_const_mul (-1) f
  simpa using this

/-- **Theorem 4.1, lower half**: `G[f] ≤ I[f]` for `k`-convex `f`. -/
theorem G_le_I {f : ℝ → ℝ} (hf : HasPopoviciuRep k f) : P.G.eval f ≤ I.eval f := by
  have := eval_nonneg (nodesIn_sub nodesIn_integral P.G_nodes) P.G_exact P.KG_nonneg hf
  rw [eval_sub] at this
  linarith

/-- **Theorem 4.1, upper half**: `I[f] ≤ L[f]` for `k`-convex `f`. -/
theorem I_le_L {f : ℝ → ℝ} (hf : HasPopoviciuRep k f) : I.eval f ≤ P.L.eval f := by
  have := eval_nonneg (nodesIn_sub P.L_nodes nodesIn_integral) P.L_exact
    (fun t ht => (P.KG_nonneg t ht).trans (P.KG_le_KL t ht)) hf
  rw [eval_sub] at this
  linarith

/-- **Theorem 4.7** (refined Gauss–Lobatto inequality): `I[f] ≤ (G[f] + L[f]) / 2` for
`k`-convex `f`. Equivalently `E^G[f] ≤ E^L[f]`. -/
theorem I_le_mid {f : ℝ → ℝ} (hf : HasPopoviciuRep k f) :
    I.eval f ≤ (P.G.eval f + P.L.eval f) / 2 := by
  have := eval_le_eval (nodesIn_sub nodesIn_integral P.G_nodes)
    (nodesIn_sub P.L_nodes nodesIn_integral) P.G_exact P.L_exact P.KG_le_KL hf
  rw [eval_sub, eval_sub] at this
  linarith

/-- **Theorem 4.7**, full chain: `G[f] ≤ I[f] ≤ (G[f] + L[f]) / 2 ≤ L[f]` for `k`-convex `f`. -/
theorem refined_bracket {f : ℝ → ℝ} (hf : HasPopoviciuRep k f) :
    P.G.eval f ≤ I.eval f ∧ I.eval f ≤ (P.G.eval f + P.L.eval f) / 2 ∧
      (P.G.eval f + P.L.eval f) / 2 ≤ P.L.eval f := by
  have h₁ := P.G_le_I hf
  have h₂ := P.I_le_mid hf
  exact ⟨h₁, h₂, by linarith⟩

/-- **Theorem 4.7**, concave case: if `-f` is `k`-convex, all inequalities reverse. -/
theorem refined_bracket_concave {f : ℝ → ℝ} (hf : HasPopoviciuRep k (fun x => -f x)) :
    I.eval f ≤ P.G.eval f ∧ (P.G.eval f + P.L.eval f) / 2 ≤ I.eval f ∧
      P.L.eval f ≤ (P.G.eval f + P.L.eval f) / 2 := by
  obtain ⟨h₁, h₂, h₃⟩ := P.refined_bracket hf
  simp only [eval_neg] at h₁ h₂ h₃
  refine ⟨by linarith, by linarith, by linarith⟩

/-- **Proposition 5.1** (certified estimator), convex case. -/
theorem abs_I_sub_Q_le {f : ℝ → ℝ} (hf : HasPopoviciuRep k f) :
    |I.eval f - P.Q.eval f| ≤ |P.L.eval f - P.G.eval f| / 4 := by
  obtain ⟨h₁, h₂, h₃⟩ := P.refined_bracket hf
  rw [eval_Q, abs_of_nonneg (by linarith : 0 ≤ P.L.eval f - P.G.eval f), abs_le]
  constructor <;> linarith

/-- **Proposition 5.1** (certified estimator), concave case. -/
theorem abs_I_sub_Q_le_of_concave {f : ℝ → ℝ} (hf : HasPopoviciuRep k (fun x => -f x)) :
    |I.eval f - P.Q.eval f| ≤ |P.L.eval f - P.G.eval f| / 4 := by
  have := P.abs_I_sub_Q_le hf
  simp only [eval_Q, eval_neg] at this ⊢
  rw [show -I.eval f - -(3 / 4 * P.G.eval f + 1 / 4 * P.L.eval f) =
      -(I.eval f - (3 / 4 * P.G.eval f + 1 / 4 * P.L.eval f)) by ring,
    show -P.L.eval f - -P.G.eval f = -(P.L.eval f - P.G.eval f) by ring, abs_neg, abs_neg] at this
  exact this

/-- **Proposition 5.1**: if `f` is `k`-convex or `k`-concave, `|I[f] - Q_n[f]| ≤ ¼ |L[f] - G[f]|`. -/
theorem certified {f : ℝ → ℝ} (hf : HasPopoviciuRep k f ∨ HasPopoviciuRep k (fun x => -f x)) :
    |I.eval f - P.Q.eval f| ≤ |P.L.eval f - P.G.eval f| / 4 :=
  hf.elim P.abs_I_sub_Q_le P.abs_I_sub_Q_le_of_concave

/-! ### Proposition 5.3: sharpness of `1/4` -/

/-- **Proposition 5.3** (sharpness). Suppose that near `t = 1` only the endpoint `1` of `L`
contributes, with weight `v > 0`, while `G` has no node there. That is, for `t ∈ (1 - δ, 1)`,
`G[(· - t)_+^k] = 0` and `L[(· - t)_+^k] = v (1 - t)^k`. Then for the `k`-convex functions
`f_ε = (· - (1 - ε))_+^k`,
`|I[f_ε] - Q[f_ε]| / |L[f_ε] - G[f_ε]| → 1/4` as `ε ↓ 0`. So the constant `1/4` in
Proposition 5.1 cannot be improved. -/
theorem sharpness (hk : k ≠ 0) {v δ : ℝ} (hv : 0 < v) (hδ : 0 < δ) (hδ2 : δ ≤ 2)
    (hG : ∀ t ∈ Ioo (1 - δ) 1, P.G.eval (tpow t k) = 0)
    (hL : ∀ t ∈ Ioo (1 - δ) 1, P.L.eval (tpow t k) = v * (1 - t) ^ k) :
    (∀ ε ∈ Ioo 0 δ, HasPopoviciuRep k (tpow (1 - ε) k)) ∧
    Tendsto (fun ε => |I.eval (tpow (1 - ε) k) - P.Q.eval (tpow (1 - ε) k)| /
        |P.L.eval (tpow (1 - ε) k) - P.G.eval (tpow (1 - ε) k)|) (𝓝[>] 0) (𝓝 (1 / 4)) := by
  refine ⟨fun ε hε => hasPopoviciuRep_tpow ⟨by linarith [hε.2], by linarith [hε.1]⟩ k, ?_⟩
  have hformula : ∀ ε ∈ Ioo 0 δ,
      |I.eval (tpow (1 - ε) k) - P.Q.eval (tpow (1 - ε) k)| /
        |P.L.eval (tpow (1 - ε) k) - P.G.eval (tpow (1 - ε) k)| = |ε / ((k + 1) * v) - 1 / 4| := by
    rintro ε ⟨hε0, hεδ⟩
    have ht : 1 - ε ∈ Ioo (1 - δ) 1 := ⟨by linarith, by linarith⟩
    have hI : I.eval (tpow (1 - ε) k) = ε ^ (k + 1) / (k + 1) := by
      rw [eval_integral, integral_tpow ⟨by linarith, by linarith⟩ hk]
      simp
    rw [eval_Q, hG _ ht, hL _ ht, hI, sub_sub_cancel, sub_zero]
    have hvε : 0 < v * ε ^ k := by positivity
    have e : ε ^ (k + 1) / (k + 1) - (3 / 4 * 0 + 1 / 4 * (v * ε ^ k)) =
        (v * ε ^ k) * (ε / ((k + 1) * v) - 1 / 4) := by
      field_simp
      ring
    rw [e, abs_mul, mul_div_cancel_left₀ _ (abs_pos.mpr hvε.ne').ne']
  have hlim : Tendsto (fun ε : ℝ => |ε / ((k + 1) * v) - 1 / 4|) (𝓝[>] 0) (𝓝 (1 / 4)) := by
    have hc : Continuous fun ε : ℝ => |ε / ((k + 1) * v) - 1 / 4| := by fun_prop
    have := (hc.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    simpa [abs_of_neg (by norm_num : (-(1 : ℝ) / 4) < 0)] using this
  refine hlim.congr' ?_
  filter_upwards [Ioo_mem_nhdsGT hδ] with ε hε
  exact (hformula ε hε).symm

end GLPair

/-! ### Proposition 5.2: optimality of the interval centre -/

/-- The worst-case distance from a point `a` to an interval `[lo, hi]`: the largest `|a - y|` with
`y ∈ [lo, hi]`. -/
def worstDist (a lo hi : ℝ) : ℝ := max |a - lo| |a - hi|

/-- `worstDist a lo hi` is indeed the largest distance from `a` to a point of `[lo, hi]`. -/
lemma isGreatest_worstDist {a lo hi : ℝ} (h : lo ≤ hi) :
    IsGreatest ((fun y => |a - y|) '' Icc lo hi) (worstDist a lo hi) := by
  refine ⟨?_, ?_⟩
  · rcases le_total |a - lo| |a - hi| with h' | h'
    · exact ⟨hi, ⟨h, le_rfl⟩, (max_eq_right h').symm⟩
    · exact ⟨lo, ⟨le_rfl, h⟩, (max_eq_left h').symm⟩
  · rintro _ ⟨y, ⟨hy₁, hy₂⟩, rfl⟩
    simp only [worstDist, le_max_iff, abs_le]
    rcases le_total a y with hay | hay
    · right; constructor <;> cases abs_cases (a - hi) <;> linarith [abs_nonneg (a - hi)]
    · left; constructor <;> cases abs_cases (a - lo) <;> linarith [abs_nonneg (a - lo)]

/-- **Proposition 5.2** (best interval-based affine estimate). Let `G ≤ L` and `D = L - G`, and put
`A_θ = (1 - θ) G + θ L`. Among all `θ ∈ ℝ`, `θ = 1/4` uniquely minimises the worst-case distance
from `A_θ` to the certified interval `[G, (G + L)/2]`, and the minimal value is `D / 4`. -/
theorem interval_centre {G L : ℝ} (hGL : G < L) :
    worstDist ((1 - 1 / 4) * G + 1 / 4 * L) G ((G + L) / 2) = (L - G) / 4 ∧
    ∀ θ : ℝ, θ ≠ 1 / 4 →
      (L - G) / 4 < worstDist ((1 - θ) * G + θ * L) G ((G + L) / 2) := by
  have hD : 0 < L - G := sub_pos.mpr hGL
  refine ⟨?_, fun θ hθ => ?_⟩
  · simp only [worstDist]
    rw [show (1 - 1 / 4) * G + 1 / 4 * L - G = (L - G) / 4 by ring,
      show (1 - 1 / 4) * G + 1 / 4 * L - (G + L) / 2 = -((L - G) / 4) by ring, abs_neg,
      abs_of_pos (by positivity), max_self]
  · simp only [worstDist]
    rw [show (1 - θ) * G + θ * L - G = θ * (L - G) by ring,
      show (1 - θ) * G + θ * L - (G + L) / 2 = (θ - 1 / 2) * (L - G) by ring, abs_mul, abs_mul,
      abs_of_pos hD]
    rcases lt_or_gt_of_ne hθ with h | h
    · refine lt_max_of_lt_right ?_
      rw [abs_of_neg (by linarith : θ - 1 / 2 < 0)]
      nlinarith
    · refine lt_max_of_lt_left ?_
      rw [abs_of_pos (by linarith : 0 < θ)]
      nlinarith

/-! ### Proposition 5.5: composite rules -/

/-- **Proposition 5.5** (composite certified bound), the summation step. If on each subinterval
`j` the local integral `I_j` satisfies the local refined bracket (convex or concave case), then
`|∑ I_j - ∑ Q_j| ≤ ¼ ∑ |L_j - G_j|` with `Q_j = ¾ G_j + ¼ L_j`. -/
theorem composite_bound {m : ℕ} (Ij Gj Lj : Fin m → ℝ)
    (hloc : ∀ j, (Gj j ≤ Ij j ∧ Ij j ≤ (Gj j + Lj j) / 2) ∨
      (Ij j ≤ Gj j ∧ (Gj j + Lj j) / 2 ≤ Ij j)) :
    |∑ j, Ij j - ∑ j, (3 / 4 * Gj j + 1 / 4 * Lj j)| ≤ (1 / 4) * ∑ j, |Lj j - Gj j| := by
  have hj : ∀ j, |Ij j - (3 / 4 * Gj j + 1 / 4 * Lj j)| ≤ |Lj j - Gj j| / 4 := by
    intro j
    rcases hloc j with ⟨h₁, h₂⟩ | ⟨h₁, h₂⟩
    · rw [abs_of_nonneg (by linarith : 0 ≤ Lj j - Gj j), abs_le]
      constructor <;> linarith
    · rw [abs_of_nonpos (by linarith : Lj j - Gj j ≤ 0), abs_le]
      constructor <;> linarith
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  linarith [hj j]

/-- **Proposition 5.5**, additivity of the integral over a partition
`a 0 ≤ a 1 ≤ ⋯ ≤ a m`: `∫_{a_0}^{a_m} f = ∑_j ∫_{a_j}^{a_{j+1}} f`. -/
theorem integral_partition {f : ℝ → ℝ} (hf : Continuous f) (a : ℕ → ℝ) (m : ℕ) :
    ∫ x in a 0..a m, f x = ∑ j ∈ Finset.range m, ∫ x in a j..a (j + 1), f x :=
  (intervalIntegral.sum_integral_adjacent_intervals fun _ _ =>
    hf.intervalIntegrable _ _).symm

end GaussLobatto
