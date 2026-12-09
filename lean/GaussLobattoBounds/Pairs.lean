/-
Copyright (c) 2026 Tomasz Kania, Szymon Wąsowicz. All rights reserved.
Released under the license described in the repository's LICENSE file.
Authors: Tomasz Kania, Szymon Wąsowicz
-/
module

public import GaussLobattoBounds.KernelBounds

/-!
# Complete instances for `n = 1, 2, 3`

We assemble the explicit rules of `GaussLobattoBounds.Rules` into `GLPair`s and derive the main
results of Sections 4–6 for `n = 1, 2, 3` with no outside hypotheses.
-/

@[expose] public section

-- the exactness checks use uniform `interval_cases j <;> simp <;> norm_num` scripts
set_option linter.unusedTactic false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedSimpArgs false

open MeasureTheory Set Filter Topology

noncomputable section

namespace GaussLobatto

open QFun

/-! ### Exactness on `Π_{2n-1}` -/

theorem G₁_exact : (I - G₁).Annihilates 1 := by
  refine annihilates_of_monomials _ _ fun j hj => ?_
  rw [G₁, eval_I_sub_rule_monomial]
  interval_cases j <;> simp [Fin.sum_univ_succ] <;> norm_num

theorem L₂_exact : (L₂ - I).Annihilates 1 := by
  refine annihilates_of_monomials _ _ fun j hj => ?_
  rw [L₂, eval_rule_sub_I_monomial]
  interval_cases j <;> simp [Fin.sum_univ_succ]

theorem G₂_exact : (I - G₂).Annihilates 3 := by
  refine annihilates_of_monomials _ _ fun j hj => ?_
  rw [G₂, eval_I_sub_rule_monomial]
  have h := s₃_sq
  interval_cases j <;> simp [Fin.sum_univ_succ] <;> norm_num <;> nlinarith [h]

theorem L₃_exact : (L₃ - I).Annihilates 3 := by
  refine annihilates_of_monomials _ _ fun j hj => ?_
  rw [L₃, eval_rule_sub_I_monomial]
  interval_cases j <;> simp [Fin.sum_univ_succ] <;> norm_num

theorem G₃_exact : (I - G₃).Annihilates 5 := by
  refine annihilates_of_monomials _ _ fun j hj => ?_
  rw [G₃, eval_I_sub_rule_monomial]
  have h := c₅_sq
  interval_cases j <;> simp [Fin.sum_univ_succ] <;> norm_num <;> nlinarith [h]

theorem L₄_exact : (L₄ - I).Annihilates 5 := by
  refine annihilates_of_monomials _ _ fun j hj => ?_
  rw [L₄, eval_rule_sub_I_monomial]
  have h := d₅_sq
  interval_cases j <;> simp [Fin.sum_univ_succ] <;> norm_num <;> nlinarith [h]

/-! ### Nodes lie in `[-1,1]` -/

lemma s₃_mem : s₃ ∈ Icc (-1 : ℝ) 1 := ⟨by linarith [s₃_lo], by linarith [s₃_hi]⟩
lemma c₅_mem : c₅ ∈ Icc (-1 : ℝ) 1 := ⟨by linarith [c₅_lo], by linarith [c₅_hi]⟩
lemma d₅_mem : d₅ ∈ Icc (-1 : ℝ) 1 := ⟨by linarith [d₅_lo], by linarith [d₅_hi]⟩
lemma neg_mem {x : ℝ} (h : x ∈ Icc (-1 : ℝ) 1) : -x ∈ Icc (-1 : ℝ) 1 := ⟨by linarith [h.2], by linarith [h.1]⟩

lemma G₁_nodes : G₁.NodesIn := by intro i; fin_cases i <;> simp [G₁, rule]
lemma L₂_nodes : L₂.NodesIn := by intro i; fin_cases i <;> simp [L₂, rule]
lemma G₂_nodes : G₂.NodesIn := by
  intro i; fin_cases i
  · exact neg_mem s₃_mem
  · exact s₃_mem
lemma L₃_nodes : L₃.NodesIn := by intro i; fin_cases i <;> simp [L₃, rule]
lemma G₃_nodes : G₃.NodesIn := by
  intro i; fin_cases i
  · exact neg_mem c₅_mem
  · simp [G₃, rule]
  · exact c₅_mem
lemma L₄_nodes : L₄.NodesIn := by
  intro i; fin_cases i
  · simp [L₄, rule]
  · exact neg_mem d₅_mem
  · exact d₅_mem
  · simp [L₄, rule]

/-! ### `n = 1`: the kernels (midpoint and trapezoid) -/

theorem kernelG₁_nonneg (t : ℝ) (ht : t ∈ Icc (-1 : ℝ) 1) : 0 ≤ (I - G₁).kernel 1 t := by
  rw [G₁, kernel_I_sub_rule _ _ (by norm_num) ht]
  simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, Matrix.cons_val_zero]
  obtain ⟨ht₁, ht₂⟩ := ht
  rcases le_total t 0 with h | h
  · rw [tpow_of_ge h]; norm_num; nlinarith
  · rw [tpow_of_le (by norm_num) h]; norm_num; positivity

theorem kernel₁_dominance (t : ℝ) (ht : t ∈ Icc (-1 : ℝ) 1) :
    (I - G₁).kernel 1 t ≤ (L₂ - I).kernel 1 t := by
  rw [G₁, L₂, kernel_I_sub_rule _ _ (by norm_num) ht, kernel_rule_sub_I _ _ (by norm_num) ht]
  simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, Matrix.cons_val_zero, Matrix.cons_val_succ]
  obtain ⟨ht₁, ht₂⟩ := ht
  rw [tpow_of_le (by norm_num) ht₁, tpow_of_ge ht₂]
  rcases le_total t 0 with h | h
  · rw [tpow_of_ge h]; norm_num; nlinarith
  · rw [tpow_of_le (by norm_num) h]; norm_num; nlinarith

/-! ### The three pairs -/

/-- `n = 1`: midpoint rule and trapezoid rule. -/
def pair₁ : GLPair 1 where
  G := G₁
  L := L₂
  G_nodes := G₁_nodes
  L_nodes := L₂_nodes
  G_exact := G₁_exact
  L_exact := L₂_exact
  KG_nonneg := kernelG₁_nonneg
  KG_le_KL := kernel₁_dominance

/-- `n = 2`: two-point Gauss rule and Simpson's rule. -/
def pair₂ : GLPair 3 where
  G := G₂
  L := L₃
  G_nodes := G₂_nodes
  L_nodes := L₃_nodes
  G_exact := G₂_exact
  L_exact := L₃_exact
  KG_nonneg := kernelG₂_nonneg
  KG_le_KL := kernel₂_dominance

/-- `n = 3`: three-point Gauss rule and four-point Lobatto rule. -/
def pair₃ : GLPair 5 where
  G := G₃
  L := L₄
  G_nodes := G₃_nodes
  L_nodes := L₄_nodes
  G_exact := G₃_exact
  L_exact := L₄_exact
  KG_nonneg := kernelG₃_nonneg
  KG_le_KL := kernel₃_dominance

/-! ### Sharpness hypotheses (endpoint structure) -/

lemma pair₁_sharp_G (t : ℝ) (ht : t ∈ Ioo (1 - 1) 1) : pair₁.G.eval (tpow t 1) = 0 := by
  simp only [pair₁, G₁, eval_rule, Fin.sum_univ_succ, Fin.sum_univ_zero, Matrix.cons_val_zero]
  rw [tpow_of_le (by norm_num) (by linarith [ht.1])]; norm_num

lemma pair₁_sharp_L (t : ℝ) (ht : t ∈ Ioo (1 - 1) 1) :
    pair₁.L.eval (tpow t 1) = 1 * (1 - t) ^ 1 := by
  simp only [pair₁, L₂, eval_rule, Fin.sum_univ_succ, Fin.sum_univ_zero, Matrix.cons_val_zero,
    Matrix.cons_val_succ]
  rw [tpow_of_le (by norm_num) (by linarith [ht.1]), tpow_of_ge ht.2.le]; norm_num

lemma pair₂_sharp_G (t : ℝ) (ht : t ∈ Ioo (1 - (1 - s₃)) 1) : pair₂.G.eval (tpow t 3) = 0 := by
  have := s₃_lo
  simp only [pair₂, G₂, eval_rule, Fin.sum_univ_succ, Fin.sum_univ_zero, Matrix.cons_val_zero,
    Matrix.cons_val_succ]
  rw [tpow_of_le (by norm_num) (by linarith [ht.1]), tpow_of_le (by norm_num) (by linarith [ht.1])]
  norm_num

lemma pair₂_sharp_L (t : ℝ) (ht : t ∈ Ioo (1 - (1 - s₃)) 1) :
    pair₂.L.eval (tpow t 3) = 1 / 3 * (1 - t) ^ 3 := by
  have := s₃_lo
  simp only [pair₂, L₃, eval_rule, Fin.sum_univ_succ, Fin.sum_univ_zero, Matrix.cons_val_zero,
    Matrix.cons_val_succ]
  rw [tpow_of_le (by norm_num) (by linarith [ht.1]), tpow_of_le (by norm_num) (by linarith [ht.1]),
    tpow_of_ge ht.2.le]
  norm_num

lemma pair₃_sharp_G (t : ℝ) (ht : t ∈ Ioo (1 - (1 - c₅)) 1) : pair₃.G.eval (tpow t 5) = 0 := by
  have := c₅_lo
  simp only [pair₃, G₃, eval_rule, Fin.sum_univ_succ, Fin.sum_univ_zero, Matrix.cons_val_zero,
    Matrix.cons_val_succ]
  rw [tpow_of_le (by norm_num) (by linarith [ht.1]), tpow_of_le (by norm_num) (by linarith [ht.1]),
    tpow_of_le (by norm_num) (by linarith [ht.1])]
  norm_num

lemma pair₃_sharp_L (t : ℝ) (ht : t ∈ Ioo (1 - (1 - c₅)) 1) :
    pair₃.L.eval (tpow t 5) = 1 / 6 * (1 - t) ^ 5 := by
  have := c₅_lo
  have := d₅_hi
  have := d₅_lo
  simp only [pair₃, L₄, eval_rule, Fin.sum_univ_succ, Fin.sum_univ_zero, Matrix.cons_val_zero,
    Matrix.cons_val_succ]
  rw [tpow_of_le (by norm_num) (by linarith [ht.1]), tpow_of_le (by norm_num) (by linarith [ht.1]),
    tpow_of_le (by norm_num) (by linarith [ht.1]), tpow_of_ge ht.2.le]
  norm_num

/-! ### Section 6: error constants and the degree-raising combination -/

/-- `c_n = 2^{2n+1} (n!)^4 / ((2n+1) ((2n)!)^3)`. -/
def cConst (n : ℕ) : ℝ := 2 ^ (2 * n + 1) * (n.factorial : ℝ) ^ 4 /
  ((2 * n + 1) * ((2 * n).factorial : ℝ) ^ 3)

/-- **Proposition 6.1** on `x^{2n}`, `n = 1`: `(I - G)[x²] = 2! c₁` and
`(L - I)[x²] = 2 · 2! c₁`. -/
theorem errorConst₁ :
    (I - G₁).eval (fun x => x ^ 2) = (2 : ℕ).factorial * cConst 1 ∧
      (L₂ - I).eval (fun x => x ^ 2) = (1 + 1) / 1 * ((2 : ℕ).factorial * cConst 1) := by
  rw [G₁, L₂, eval_I_sub_rule_monomial, eval_rule_sub_I_monomial]
  simp [Fin.sum_univ_succ, cConst, Nat.factorial]
  norm_num

/-- **Proposition 6.1** on `x^{2n}`, `n = 2`. -/
theorem errorConst₂ :
    (I - G₂).eval (fun x => x ^ 4) = (4 : ℕ).factorial * cConst 2 ∧
      (L₃ - I).eval (fun x => x ^ 4) = (2 + 1) / 2 * ((4 : ℕ).factorial * cConst 2) := by
  rw [G₂, L₃, eval_I_sub_rule_monomial, eval_rule_sub_I_monomial]
  have h4 : s₃ ^ 4 = 1 / 9 := by rw [show s₃ ^ 4 = (s₃ ^ 2) ^ 2 by ring, s₃_sq]; norm_num
  have h4' : (-s₃) ^ 4 = 1 / 9 := by rw [show (-s₃) ^ 4 = s₃ ^ 4 by ring, h4]
  simp [Fin.sum_univ_succ, cConst, Nat.factorial, h4, h4']
  norm_num

/-- **Proposition 6.1** on `x^{2n}`, `n = 3`. -/
theorem errorConst₃ :
    (I - G₃).eval (fun x => x ^ 6) = (6 : ℕ).factorial * cConst 3 ∧
      (L₄ - I).eval (fun x => x ^ 6) = (3 + 1) / 3 * ((6 : ℕ).factorial * cConst 3) := by
  rw [G₃, L₄, eval_I_sub_rule_monomial, eval_rule_sub_I_monomial]
  have hc6 : c₅ ^ 6 = 27 / 125 := by rw [show c₅ ^ 6 = (c₅ ^ 2) ^ 3 by ring, c₅_sq]; norm_num
  have hd6 : d₅ ^ 6 = 1 / 125 := by rw [show d₅ ^ 6 = (d₅ ^ 2) ^ 3 by ring, d₅_sq]; norm_num
  have hc6' : (-c₅) ^ 6 = 27 / 125 := by rw [show (-c₅) ^ 6 = c₅ ^ 6 by ring, hc6]
  have hd6' : (-d₅) ^ 6 = 1 / 125 := by rw [show (-d₅) ^ 6 = d₅ ^ 6 by ring, hd6]
  simp [Fin.sum_univ_succ, cConst, Nat.factorial, hc6, hd6, hc6', hd6']
  norm_num

/-- **Proposition 6.2** on `x^{2n}`: `(I - Q_n)[x^{2n}] = (2n)! c_n (2n-1)/(4n)` for
`n = 1, 2, 3`. -/
theorem principalConst_Q :
    (I - pair₁.Q).eval (fun x => x ^ 2) = (2 : ℕ).factorial * cConst 1 * ((2 * 1 - 1) / (4 * 1)) ∧
    (I - pair₂.Q).eval (fun x => x ^ 4) = (4 : ℕ).factorial * cConst 2 * ((2 * 2 - 1) / (4 * 2)) ∧
    (I - pair₃.Q).eval (fun x => x ^ 6) = (6 : ℕ).factorial * cConst 3 * ((2 * 3 - 1) / (4 * 3)) := by
  obtain ⟨g₁, l₁⟩ := errorConst₁
  obtain ⟨g₂, l₂⟩ := errorConst₂
  obtain ⟨g₃, l₃⟩ := errorConst₃
  simp only [eval_sub] at g₁ l₁ g₂ l₂ g₃ l₃
  refine ⟨?_, ?_, ?_⟩ <;> simp only [eval_sub, GLPair.eval_Q] <;> simp only [pair₁, pair₂, pair₃]
  · linear_combination (3 / 4 : ℝ) * g₁ - (1 / 4 : ℝ) * l₁
  · linear_combination (3 / 4 : ℝ) * g₂ - (1 / 4 : ℝ) * l₂
  · linear_combination (3 / 4 : ℝ) * g₃ - (1 / 4 : ℝ) * l₃

/-- The degree-raising combination `P_n = (n+1)/(2n+1) G_n + n/(2n+1) L_{n+1}`. -/
def Pcomb (n : ℕ) (G L : QFun) : QFun :=
  ((n + 1 : ℝ) / (2 * n + 1)) • G + ((n : ℝ) / (2 * n + 1)) • L

/-- **Proposition 6.3** for `n = 1`: `P₁ = (2/3) G₁ + (1/3) L₂` (Simpson's rule) is exact on
`Π₃`. -/
theorem P₁_exact : (I - Pcomb 1 G₁ L₂).Annihilates 3 := by
  refine annihilates_of_monomials _ _ fun j hj => ?_
  simp only [Pcomb, eval_sub, eval_add, eval_smul, G₁, L₂, eval_rule, eval_integral,
    integral_monomial]
  interval_cases j <;> simp [Fin.sum_univ_succ] <;> norm_num

/-- **Proposition 6.3** for `n = 2`: `P₂ = (3/5) G₂ + (2/5) L₃` is exact on `Π₅`. -/
theorem P₂_exact : (I - Pcomb 2 G₂ L₃).Annihilates 5 := by
  refine annihilates_of_monomials _ _ fun j hj => ?_
  simp only [Pcomb, eval_sub, eval_add, eval_smul, G₂, L₃, eval_rule, eval_integral,
    integral_monomial]
  have h := s₃_sq
  interval_cases j <;> simp [Fin.sum_univ_succ] <;> norm_num <;> nlinarith [h]

/-- **Proposition 6.3** for `n = 3`: `P₃ = (4/7) G₃ + (3/7) L₄` is exact on `Π₇`. -/
theorem P₃_exact : (I - Pcomb 3 G₃ L₄).Annihilates 7 := by
  refine annihilates_of_monomials _ _ fun j hj => ?_
  simp only [Pcomb, eval_sub, eval_add, eval_smul, G₃, L₄, eval_rule, eval_integral,
    integral_monomial]
  have hc := c₅_sq
  have hd := d₅_sq
  have hc4 : c₅ ^ 4 = 9 / 25 := by rw [show c₅ ^ 4 = (c₅ ^ 2) ^ 2 by ring, hc]; norm_num
  have hd4 : d₅ ^ 4 = 1 / 25 := by rw [show d₅ ^ 4 = (d₅ ^ 2) ^ 2 by ring, hd]; norm_num
  have hc6 : c₅ ^ 6 = 27 / 125 := by rw [show c₅ ^ 6 = (c₅ ^ 2) ^ 3 by ring, hc]; norm_num
  have hd6 : d₅ ^ 6 = 1 / 125 := by rw [show d₅ ^ 6 = (d₅ ^ 2) ^ 3 by ring, hd]; norm_num
  have e2 : (-c₅) ^ 2 = c₅ ^ 2 := by ring
  have e4 : (-c₅) ^ 4 = c₅ ^ 4 := by ring
  have e6 : (-c₅) ^ 6 = c₅ ^ 6 := by ring
  have f2 : (-d₅) ^ 2 = d₅ ^ 2 := by ring
  have f4 : (-d₅) ^ 4 = d₅ ^ 4 := by ring
  have f6 : (-d₅) ^ 6 = d₅ ^ 6 := by ring
  interval_cases j <;> simp [Fin.sum_univ_succ, e2, e4, e6, f2, f4, f6, hc, hd, hc4, hd4, hc6,
    hd6] <;> norm_num <;> ring

end GaussLobatto
