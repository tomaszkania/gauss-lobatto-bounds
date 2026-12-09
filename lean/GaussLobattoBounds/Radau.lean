/-
Copyright (c) 2026 Tomasz Kania, Szymon Wąsowicz. All rights reserved.
Released under the license described in the repository's LICENSE file.
Authors: Tomasz Kania, Szymon Wąsowicz
-/
module

public import GaussLobattoBounds.Pairs

/-!
# Section 7: even order, Radau rules and the midpoint obstruction

Let `R^ℓ` be a rule with weights `w` and nodes `x`, and `R^r` its reflection (nodes `-x`). Put
`M = ½ (R^ℓ + R^r)` and `K(t) = (M - I)[(· - t)_+^k]`.

* **Theorem 7.3** (`radau_kernel_odd`): if `k` is even and `M - I` annihilates `Π_k`, then
  `K(-t) = -K(t)`. This is the paper's reflection argument, for any reflected pair of rules.
* `radau_kernel_sign_change`: if moreover only the endpoint `1` (weight `β > 0`) contributes near
  `t = 1`, then `K` takes both signs on `(-1,1)`.
* **Corollary 7.4** (`no_universal_refinement`): no sign `σ = ±1` makes `σ (M - I)[f] ≥ 0` for every
  `k`-convex `f`.
* Explicit left Radau rules for `n = 1` (nodes `-1, 1/3`) and `n = 2` (nodes `-1, (1 ∓ √6)/5`),
  with exactness on `Π_{2n}` and the obstruction. For `n = 1` we also prove the **Radau bracket**
  (Theorem 7.1) `R^ℓ[f] ≤ I[f] ≤ R^r[f]` for `2`-convex `f`.
-/

@[expose] public section

-- the exactness checks use uniform `interval_cases j <;> simp <;> norm_num` scripts
set_option linter.unusedTactic false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedSimpArgs false

open MeasureTheory Set Filter Topology Polynomial

noncomputable section

namespace GaussLobatto

open QFun

/-- The reflection of a rule: nodes `x ↦ -x`, same weights. -/
def reflect {m : ℕ} (w x : Fin m → ℝ) : QFun := rule w (fun i => -x i)

/-- The Radau midpoint `M = ½ (R^ℓ + R^r)`. -/
def radauMid {m : ℕ} (w x : Fin m → ℝ) : QFun :=
  (1 / 2 : ℝ) • rule w x + (1 / 2 : ℝ) • reflect w x

lemma eval_radauMid_comp_neg {m : ℕ} (w x : Fin m → ℝ) (f : ℝ → ℝ) :
    (radauMid w x - I).eval (fun y => f (-y)) = (radauMid w x - I).eval f := by
  simp only [radauMid, reflect, eval_sub, eval_add, eval_smul, eval_rule, eval_integral, neg_neg,
    intervalIntegral.integral_comp_neg (fun y => f y)]
  norm_num
  ring

lemma tpow_neg_add_tpow {t x : ℝ} {k : ℕ} (hk : Even k) (hk0 : k ≠ 0) :
    tpow (-t) k (-x) = (x - t) ^ k - tpow t k x := by
  rcases le_total x t with h | h
  · rw [tpow_of_le hk0 h, tpow_of_ge (by linarith), sub_zero,
      show -x - -t = -(x - t) by ring, hk.neg_pow]
  · rw [tpow_of_ge h, tpow_of_le hk0 (by linarith), sub_self]

/-- **Theorem 7.3** (oddness). If `k` is even and `M - I` annihilates `Π_k`, the Radau midpoint
kernel `K(t) = (M - I)[(· - t)_+^k]` is odd. -/
theorem radau_kernel_odd {m : ℕ} (w x : Fin m → ℝ) {k : ℕ} (hk : Even k) (hk0 : k ≠ 0)
    (hann : (radauMid w x - I).Annihilates k) (t : ℝ) :
    (radauMid w x - I).kernel k (-t) = -(radauMid w x - I).kernel k t := by
  set Λ := radauMid w x - I
  -- `(· + t)`-reflection: `tpow (-t) k = g ∘ neg` with `g y = (y - t)^k - tpow t k y`
  have h₁ : Λ.kernel k (-t) = Λ.eval (fun y => (y - t) ^ k - tpow t k y) := by
    rw [kernel, ← eval_radauMid_comp_neg w x]
    congr 1
    funext y
    exact tpow_neg_add_tpow hk hk0
  have hpoly : Λ.eval (fun y => (y - t) ^ k) = 0 := by
    have := hann ((X - C t) ^ k) (by
      rw [natDegree_pow]; simp)
    simpa using this
  have h₂ : Λ.eval (fun y => (y - t) ^ k - tpow t k y) =
      Λ.eval (fun y => (y - t) ^ k) - Λ.eval (tpow t k) := by
    have := Λ.eval_add_fun (f := fun y => (y - t) ^ k) (g := fun y => -1 * tpow t k y)
      (((continuous_id.sub continuous_const).pow k).intervalIntegrable _ _)
      ((continuous_const.mul (continuous_tpow t k)).intervalIntegrable _ _)
    rw [eval_const_mul] at this
    simp only [neg_one_mul, ← sub_eq_add_neg] at this
    rw [this]
  rw [h₁, h₂, hpoly, zero_sub]
  rfl

/-- Near `t = 1`, if only the endpoint `1` contributes to `M` (with weight `β/2`, `β > 0`), the
kernel is positive; by oddness it is negative near `-1`. So `K` changes sign. -/
theorem radau_kernel_sign_change {m : ℕ} (w x : Fin m → ℝ) {k : ℕ} (hk : Even k) (hk0 : k ≠ 0)
    (hann : (radauMid w x - I).Annihilates k) {β δ : ℝ} (hβ : 0 < β) (hδ : 0 < δ) (hδ1 : δ ≤ 1)
    (hM : ∀ t ∈ Ioo (1 - δ) 1, (radauMid w x).eval (tpow t k) = β / 2 * (1 - t) ^ k) :
    ∃ t ∈ Ioo (0 : ℝ) 1, 0 < (radauMid w x - I).kernel k t ∧
      (radauMid w x - I).kernel k (-t) < 0 := by
  set ε := min δ ((k + 1) * β / 2) / 2 with hε
  have hε0 : 0 < ε := by positivity
  have hεδ : ε < δ := by
    have := min_le_left δ ((k + 1) * β / 2); linarith
  have hεβ : ε < (k + 1) * β / 2 := by
    have := min_le_right δ ((k + 1) * β / 2); linarith
  refine ⟨1 - ε, ⟨by linarith, by linarith⟩, ?_⟩
  have hpos : 0 < (radauMid w x - I).kernel k (1 - ε) := by
    have ht : 1 - ε ∈ Icc (-1 : ℝ) 1 := ⟨by linarith, by linarith⟩
    rw [kernel, eval_sub, hM _ ⟨by linarith, by linarith⟩, eval_integral, integral_tpow ht hk0,
      sub_sub_cancel]
    have hk1 : (0 : ℝ) < k + 1 := by positivity
    have : ε ^ (k + 1) / (k + 1) < β / 2 * ε ^ k := by
      rw [div_lt_iff₀ hk1, pow_succ]
      have := pow_pos hε0 k
      nlinarith
    linarith
  exact ⟨hpos, by rw [radau_kernel_odd w x hk hk0 hann]; linarith⟩

/-- **Corollary 7.4** (no universal refinement in even order). Under the hypotheses of
`radau_kernel_sign_change`, there is no sign `σ ∈ {-1, 1}` such that `σ (M[f] - I[f]) ≥ 0` for
every `k`-convex `f`. -/
theorem no_universal_refinement {m : ℕ} (w x : Fin m → ℝ) {k : ℕ} (hk : Even k) (hk0 : k ≠ 0)
    (hann : (radauMid w x - I).Annihilates k) {β δ : ℝ} (hβ : 0 < β) (hδ : 0 < δ) (hδ1 : δ ≤ 1)
    (hM : ∀ t ∈ Ioo (1 - δ) 1, (radauMid w x).eval (tpow t k) = β / 2 * (1 - t) ^ k) :
    ¬ ∃ σ : ℝ, (σ = 1 ∨ σ = -1) ∧
      ∀ f : ℝ → ℝ, HasPopoviciuRep k f → 0 ≤ σ * (radauMid w x - I).eval f := by
  rintro ⟨σ, hσ, hall⟩
  obtain ⟨t, ht, hpos, hneg⟩ := radau_kernel_sign_change w x hk hk0 hann hβ hδ hδ1 hM
  have hmem : t ∈ Icc (-1 : ℝ) 1 := ⟨by linarith [ht.1], ht.2.le⟩
  have h₁ := hall _ (hasPopoviciuRep_tpow hmem k)
  have h₂ := hall _ (hasPopoviciuRep_tpow (neg_mem hmem) k)
  change 0 ≤ σ * (radauMid w x - I).kernel k t at h₁
  change 0 ≤ σ * (radauMid w x - I).kernel k (-t) at h₂
  rcases hσ with rfl | rfl <;> nlinarith

/-! ### `n = 1`: Radau rules with nodes `-1, 1/3` -/

/-- Weights `1/2, 3/2` of the left Radau rule `R^ℓ_2`. -/
def wR₂ : Fin 2 → ℝ := ![1 / 2, 3 / 2]
/-- Nodes `-1, 1/3` of the left Radau rule `R^ℓ_2`. -/
def xR₂ : Fin 2 → ℝ := ![-1, 1 / 3]

theorem radauLeft₂_exact : (rule wR₂ xR₂ - I).Annihilates 2 := by
  refine annihilates_of_monomials _ _ fun j hj => ?_
  rw [eval_rule_sub_I_monomial]
  interval_cases j <;> simp [wR₂, xR₂, Fin.sum_univ_succ] <;> norm_num

theorem radauRight₂_exact : (reflect wR₂ xR₂ - I).Annihilates 2 := by
  refine annihilates_of_monomials _ _ fun j hj => ?_
  rw [reflect, eval_rule_sub_I_monomial]
  interval_cases j <;> simp [wR₂, xR₂, Fin.sum_univ_succ] <;> norm_num

theorem radauMid₂_exact : (radauMid wR₂ xR₂ - I).Annihilates 2 := by
  refine annihilates_of_monomials _ _ fun j hj => ?_
  simp only [radauMid, reflect, eval_sub, eval_add, eval_smul, eval_rule, eval_integral,
    integral_monomial]
  interval_cases j <;> simp [wR₂, xR₂, Fin.sum_univ_succ] <;> norm_num

lemma radauMid₂_endpoint (t : ℝ) (ht : t ∈ Ioo (1 - 2 / 3) 1) :
    (radauMid wR₂ xR₂).eval (tpow t 2) = (1 / 2) / 2 * (1 - t) ^ 2 := by
  obtain ⟨ht₁, ht₂⟩ := ht
  simp only [radauMid, reflect, eval_add, eval_smul, eval_rule, Fin.sum_univ_succ,
    Fin.sum_univ_zero, wR₂, xR₂, Matrix.cons_val_zero, Matrix.cons_val_succ]
  rw [tpow_of_le (by norm_num) (by linarith : (-1 : ℝ) ≤ t),
    tpow_of_le (by norm_num) (by linarith : (1 / 3 : ℝ) ≤ t),
    tpow_of_ge (by linarith : t ≤ -(-1 : ℝ)),
    tpow_of_le (by norm_num) (by linarith : -(1 / 3 : ℝ) ≤ t)]
  ring

/-- **Theorem 7.3 and Corollary 7.4** for `n = 1`. -/
theorem radau₁_obstruction :
    (∀ t, (radauMid wR₂ xR₂ - I).kernel 2 (-t) = -(radauMid wR₂ xR₂ - I).kernel 2 t) ∧
    ¬ ∃ σ : ℝ, (σ = 1 ∨ σ = -1) ∧
      ∀ f : ℝ → ℝ, HasPopoviciuRep 2 f → 0 ≤ σ * (radauMid wR₂ xR₂ - I).eval f :=
  ⟨radau_kernel_odd wR₂ xR₂ even_two (by norm_num) radauMid₂_exact,
    no_universal_refinement wR₂ xR₂ even_two (by norm_num) radauMid₂_exact (β := 1 / 2)
      (δ := 2 / 3) (by norm_num) (by norm_num) (by norm_num) radauMid₂_endpoint⟩

/-- **Theorem 7.1** (Radau bracket) for `n = 1`: if `f` is `2`-convex then
`R^ℓ_2[f] ≤ I[f] ≤ R^r_2[f]`. -/
theorem radau₁_bracket {f : ℝ → ℝ} (hf : HasPopoviciuRep 2 f) :
    (rule wR₂ xR₂).eval f ≤ I.eval f ∧ I.eval f ≤ (reflect wR₂ xR₂).eval f := by
  have hnodesL : (rule wR₂ xR₂).NodesIn := by
    intro i; fin_cases i <;> simp [rule, xR₂] <;> norm_num
  have hnodesR : (reflect wR₂ xR₂).NodesIn := by
    intro i; fin_cases i <;> simp [reflect, rule, xR₂] <;> norm_num
  have hL := eval_nonneg (nodesIn_sub nodesIn_integral hnodesL)
    (fun p hp => by
        have := radauLeft₂_exact p hp
        rw [eval_sub] at this ⊢; linarith)
    (fun t ht => by
      rw [kernel_I_sub_rule _ _ (by norm_num) ht]
      simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, wR₂, xR₂, Matrix.cons_val_zero,
        Matrix.cons_val_succ]
      obtain ⟨ht₁, ht₂⟩ := ht
      rw [tpow_of_le (by norm_num) ht₁]
      rcases le_total t (1 / 3) with h | h
      · rw [tpow_of_ge h]; norm_num; nlinarith [sq_nonneg (t + 1), sq_nonneg (3 * t - 1)]
      · rw [tpow_of_le (by norm_num) h]; norm_num; positivity) hf
  have hR := eval_nonneg (nodesIn_sub hnodesR nodesIn_integral) radauRight₂_exact
    (fun t ht => by
      rw [reflect, kernel_rule_sub_I _ _ (by norm_num) ht]
      simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, wR₂, xR₂, Matrix.cons_val_zero,
        Matrix.cons_val_succ]
      obtain ⟨ht₁, ht₂⟩ := ht
      rw [tpow_of_ge (by linarith : t ≤ -(-1 : ℝ))]
      rcases le_total t (-(1 / 3)) with h | h
      · rw [tpow_of_ge h]; norm_num; nlinarith [sq_nonneg (t + 1), sq_nonneg (3 * t + 1)]
      · rw [tpow_of_le (by norm_num) h]; norm_num; nlinarith [sq_nonneg (t - 1), sq_nonneg (t + 1)])
    hf
  rw [eval_sub] at hL hR
  exact ⟨by linarith, by linarith⟩

/-! ### `n = 2`: Radau rules with nodes `-1, (1 ∓ √6)/5` -/

/-- `√6`. -/
def r₆ : ℝ := Real.sqrt 6
lemma r₆_sq : r₆ ^ 2 = 6 := Real.sq_sqrt (by norm_num)
lemma r₆_lo : (2449 / 1000 : ℝ) ≤ r₆ := le_sqrt_of_sq_le (by norm_num)
lemma r₆_hi : r₆ ≤ 2450 / 1000 := sqrt_le_of_le_sq (by norm_num) (by norm_num)

/-- Weights `2/9, (16 + √6)/18, (16 - √6)/18` of `R^ℓ_3`. -/
def wR₃ : Fin 3 → ℝ := ![2 / 9, (16 + r₆) / 18, (16 - r₆) / 18]
/-- Nodes `-1, (1 - √6)/5, (1 + √6)/5` of `R^ℓ_3`. -/
def xR₃ : Fin 3 → ℝ := ![-1, (1 - r₆) / 5, (1 + r₆) / 5]

theorem radauMid₃_exact : (radauMid wR₃ xR₃ - I).Annihilates 4 := by
  refine annihilates_of_monomials _ _ fun j hj => ?_
  simp only [radauMid, reflect, eval_sub, eval_add, eval_smul, eval_rule, eval_integral,
    integral_monomial]
  have h := r₆_sq
  have h3 : r₆ ^ 3 = 6 * r₆ := by rw [pow_succ, h]
  have h4 : r₆ ^ 4 = 36 := by rw [show r₆ ^ 4 = (r₆ ^ 2) ^ 2 by ring, h]; norm_num
  interval_cases j <;> simp [wR₃, xR₃, Fin.sum_univ_succ] <;> ring_nf <;> simp [h, h3, h4] <;>
    ring_nf

lemma radauMid₃_endpoint (t : ℝ) (ht : t ∈ Ioo (1 - 1 / 5) 1) :
    (radauMid wR₃ xR₃).eval (tpow t 4) = (2 / 9) / 2 * (1 - t) ^ 4 := by
  obtain ⟨ht₁, ht₂⟩ := ht
  have := r₆_lo
  have := r₆_hi
  simp only [radauMid, reflect, eval_add, eval_smul, eval_rule, Fin.sum_univ_succ,
    Fin.sum_univ_zero, wR₃, xR₃, Matrix.cons_val_zero, Matrix.cons_val_succ]
  rw [tpow_of_le (by norm_num) (by linarith : (-1 : ℝ) ≤ t),
    tpow_of_le (by norm_num) (by linarith : (1 - r₆) / 5 ≤ t),
    tpow_of_le (by norm_num) (by linarith : (1 + r₆) / 5 ≤ t),
    tpow_of_ge (by linarith : t ≤ -(-1 : ℝ)),
    tpow_of_le (by norm_num) (by linarith : -((1 - r₆) / 5) ≤ t),
    tpow_of_le (by norm_num) (by linarith : -((1 + r₆) / 5) ≤ t)]
  ring

/-- **Theorem 7.3 and Corollary 7.4** for `n = 2`. -/
theorem radau₂_obstruction :
    (∀ t, (radauMid wR₃ xR₃ - I).kernel 4 (-t) = -(radauMid wR₃ xR₃ - I).kernel 4 t) ∧
    ¬ ∃ σ : ℝ, (σ = 1 ∨ σ = -1) ∧
      ∀ f : ℝ → ℝ, HasPopoviciuRep 4 f → 0 ≤ σ * (radauMid wR₃ xR₃ - I).eval f :=
  ⟨radau_kernel_odd wR₃ xR₃ (by decide) (by norm_num) radauMid₃_exact,
    no_universal_refinement wR₃ xR₃ (by decide) (by norm_num) radauMid₃_exact (β := 2 / 9)
      (δ := 1 / 5) (by norm_num) (by norm_num) (by norm_num) radauMid₃_endpoint⟩

end GaussLobatto
