/-
Copyright (c) 2026 Tomasz Kania, Szymon Wąsowicz. All rights reserved.
Released under the license described in the repository's LICENSE file.
Authors: Tomasz Kania, Szymon Wąsowicz
-/
module

public import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
public import Mathlib.Algebra.Polynomial.Eval.Defs
public import Mathlib.Topology.Algebra.Polynomial

/-!
# Basic objects: truncated powers, quadrature functionals, Popoviciu representations

* `tpow t k x = (x - t)_+^k`, the truncated power.
* `QFun`: a linear functional on functions `[-1,1] → ℝ` of the form
  `Λ[f] = ∑ᵢ cᵢ f(xᵢ) + κ ∫_{-1}^1 f`. Quadrature rules (`κ = 0`), the integral `I`, and the error
  functionals `I - G_n`, `L_{n+1} - I`, … are all of this form. The type is closed under `+`, `-`
  and scalar multiplication.
* `QFun.Annihilates Λ k`: `Λ` vanishes on `Π_k`, the polynomials of degree `≤ k`.
* `HasPopoviciuRep k f`: `f = p + ∫ (· - t)_+^k dμ(t)` on `[-1,1]`, with `deg p ≤ k` and `μ` a
  finite (non-negative) Borel measure. By the Popoviciu–Boas–Widder theorem (Theorem 2.4 of the
  paper) every `k`-convex function on `[-1,1]` has this form. The theorems in this project are
  stated for functions with a Popoviciu representation.
-/

@[expose] public section

open MeasureTheory Set intervalIntegral Polynomial

noncomputable section

namespace GaussLobatto

/-! ### Truncated powers -/

/-- The truncated power `(x - t)_+^k`. -/
def tpow (t : ℝ) (k : ℕ) (x : ℝ) : ℝ := (max (x - t) 0) ^ k

lemma tpow_of_le {t x : ℝ} {k : ℕ} (hk : k ≠ 0) (h : x ≤ t) : tpow t k x = 0 := by
  rw [tpow, max_eq_right (by linarith), zero_pow hk]

lemma tpow_of_ge {t x : ℝ} {k : ℕ} (h : t ≤ x) : tpow t k x = (x - t) ^ k := by
  rw [tpow, max_eq_left (by linarith)]

lemma tpow_nonneg (t : ℝ) (k : ℕ) (x : ℝ) : 0 ≤ tpow t k x :=
  pow_nonneg (le_max_right _ _) _

lemma continuous_tpow_uncurry (k : ℕ) : Continuous fun p : ℝ × ℝ => tpow p.2 k p.1 :=
  ((continuous_fst.sub continuous_snd).max continuous_const).pow k

lemma continuous_tpow (t : ℝ) (k : ℕ) : Continuous (tpow t k) :=
  ((continuous_id.sub continuous_const).max continuous_const).pow k

lemma continuous_tpow_left (x : ℝ) (k : ℕ) : Continuous fun t => tpow t k x :=
  ((continuous_const.sub continuous_id).max continuous_const).pow k

/-- `∫_{-1}^1 (x - t)_+^k dx = (1 - t)^{k+1} / (k+1)` for `t ∈ [-1,1]`. -/
lemma integral_tpow {t : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) {k : ℕ} (hk : k ≠ 0) :
    ∫ x in (-1 : ℝ)..1, tpow t k x = (1 - t) ^ (k + 1) / (k + 1) := by
  have hi : ∀ a b : ℝ, IntervalIntegrable (tpow t k) volume a b :=
    fun a b => (continuous_tpow t k).intervalIntegrable a b
  rw [← integral_add_adjacent_intervals (hi (-1) t) (hi t 1)]
  have h₁ : ∫ x in (-1 : ℝ)..t, tpow t k x = 0 := by
    rw [integral_congr (g := fun _ => (0 : ℝ)) fun x hx => ?_]
    · simp
    · rw [uIcc_of_le ht.1] at hx
      exact tpow_of_le hk hx.2
  have h₂ : ∫ x in t..1, tpow t k x = (1 - t) ^ (k + 1) / (k + 1) := by
    rw [integral_congr (g := fun x => (x - t) ^ k) fun x hx => ?_]
    · rw [intervalIntegral.integral_comp_sub_right (fun x => x ^ k), integral_pow]
      simp
    · rw [uIcc_of_le ht.2] at hx
      exact tpow_of_ge hx.1
  rw [h₁, h₂, zero_add]

/-! ### Quadrature-type linear functionals -/

/-- A linear functional `Λ[f] = ∑ᵢ cᵢ f(xᵢ) + κ ∫_{-1}^1 f`. -/
structure QFun where
  /-- number of point evaluations -/
  {len : ℕ}
  /-- coefficients `cᵢ` -/
  coef : Fin len → ℝ
  /-- nodes `xᵢ` -/
  node : Fin len → ℝ
  /-- coefficient of the integral -/
  κ : ℝ

namespace QFun

/-- Evaluation `Λ[f]`. -/
def eval (Λ : QFun) (f : ℝ → ℝ) : ℝ :=
  ∑ i, Λ.coef i * f (Λ.node i) + Λ.κ * ∫ x in (-1 : ℝ)..1, f x

/-- The quadrature rule `f ↦ ∑ᵢ wᵢ f(xᵢ)`. -/
def rule {k : ℕ} (w x : Fin k → ℝ) : QFun := ⟨w, x, 0⟩

/-- The integral `I[f] = ∫_{-1}^1 f`. -/
def integral : QFun := ⟨(![] : Fin 0 → ℝ), ![], 1⟩

instance : Add QFun := ⟨fun Λ₁ Λ₂ =>
  ⟨Fin.append Λ₁.coef Λ₂.coef, Fin.append Λ₁.node Λ₂.node, Λ₁.κ + Λ₂.κ⟩⟩

instance : SMul ℝ QFun := ⟨fun c Λ => ⟨fun i => c * Λ.coef i, Λ.node, c * Λ.κ⟩⟩

instance : Sub QFun := ⟨fun Λ₁ Λ₂ => Λ₁ + (-1 : ℝ) • Λ₂⟩

@[simp] lemma eval_rule {k : ℕ} (w x : Fin k → ℝ) (f : ℝ → ℝ) :
    (rule w x).eval f = ∑ i, w i * f (x i) := by
  show ∑ i, w i * f (x i) + 0 * _ = _
  rw [zero_mul, add_zero]

@[simp] lemma eval_integral (f : ℝ → ℝ) : integral.eval f = ∫ x in (-1 : ℝ)..1, f x := by
  show ∑ i : Fin 0, _ + 1 * _ = _
  simp

@[simp] lemma eval_add (Λ₁ Λ₂ : QFun) (f : ℝ → ℝ) :
    (Λ₁ + Λ₂).eval f = Λ₁.eval f + Λ₂.eval f := by
  show ∑ i, Fin.append Λ₁.coef Λ₂.coef i * f (Fin.append Λ₁.node Λ₂.node i) +
      (Λ₁.κ + Λ₂.κ) * _ = _
  rw [Fin.sum_univ_add]
  simp only [Fin.append_left, Fin.append_right, eval]
  ring

@[simp] lemma eval_smul (c : ℝ) (Λ : QFun) (f : ℝ → ℝ) : (c • Λ).eval f = c * Λ.eval f := by
  show ∑ i, c * Λ.coef i * f (Λ.node i) + c * Λ.κ * _ =
    c * (∑ i, Λ.coef i * f (Λ.node i) + Λ.κ * _)
  rw [mul_add, Finset.mul_sum]
  simp only [mul_assoc]

@[simp] lemma eval_sub (Λ₁ Λ₂ : QFun) (f : ℝ → ℝ) :
    (Λ₁ - Λ₂).eval f = Λ₁.eval f - Λ₂.eval f := by
  show (Λ₁ + (-1 : ℝ) • Λ₂).eval f = _
  rw [eval_add, eval_smul]; ring

/-- All nodes lie in `[-1,1]`. -/
def NodesIn (Λ : QFun) : Prop := ∀ i, Λ.node i ∈ Icc (-1 : ℝ) 1

lemma nodesIn_add {Λ₁ Λ₂ : QFun} (h₁ : Λ₁.NodesIn) (h₂ : Λ₂.NodesIn) : (Λ₁ + Λ₂).NodesIn := by
  intro i
  show Fin.append Λ₁.node Λ₂.node i ∈ _
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · rw [Fin.append_left]; exact h₁ j
  · rw [Fin.append_right]; exact h₂ j

lemma nodesIn_smul {Λ : QFun} (c : ℝ) (h : Λ.NodesIn) : (c • Λ).NodesIn := h

lemma nodesIn_sub {Λ₁ Λ₂ : QFun} (h₁ : Λ₁.NodesIn) (h₂ : Λ₂.NodesIn) : (Λ₁ - Λ₂).NodesIn :=
  nodesIn_add h₁ (nodesIn_smul _ h₂)

lemma nodesIn_integral : integral.NodesIn := fun i => i.elim0

/-- `Λ[f]` only depends on `f` on `[-1,1]`. -/
lemma eval_congr {Λ : QFun} (hΛ : Λ.NodesIn) {f g : ℝ → ℝ} (h : EqOn f g (Icc (-1) 1)) :
    Λ.eval f = Λ.eval g := by
  unfold eval
  congr 1
  · exact Finset.sum_congr rfl fun i _ => by rw [h (hΛ i)]
  · rw [integral_congr]
    rw [uIcc_of_le (by norm_num)]
    exact h

lemma eval_const_mul (Λ : QFun) (c : ℝ) (f : ℝ → ℝ) :
    Λ.eval (fun x => c * f x) = c * Λ.eval f := by
  simp only [eval, intervalIntegral.integral_const_mul, mul_add, Finset.mul_sum]
  congr 1
  · exact Finset.sum_congr rfl fun i _ => by ring
  · ring

lemma eval_add_fun (Λ : QFun) {f g : ℝ → ℝ} (hf : IntervalIntegrable f volume (-1) 1)
    (hg : IntervalIntegrable g volume (-1) 1) :
    Λ.eval (fun x => f x + g x) = Λ.eval f + Λ.eval g := by
  simp only [eval, integral_add hf hg, mul_add, Finset.sum_add_distrib]
  ring

lemma eval_sum_fun (Λ : QFun) {ι : Type*} (s : Finset ι) (f : ι → ℝ → ℝ)
    (hf : ∀ i ∈ s, IntervalIntegrable (f i) volume (-1) 1) :
    Λ.eval (fun x => ∑ i ∈ s, f i x) = ∑ i ∈ s, Λ.eval (f i) := by
  simp only [eval, intervalIntegral.integral_finsetSum hf, Finset.mul_sum,
    Finset.sum_add_distrib]
  rw [Finset.sum_comm]

/-- `Λ` annihilates `Π_k`. -/
def Annihilates (Λ : QFun) (k : ℕ) : Prop :=
  ∀ p : ℝ[X], p.natDegree ≤ k → Λ.eval (fun x => p.eval x) = 0

/-- To check that `Λ` annihilates `Π_k` it suffices to test the monomials `x^j`, `j ≤ k`. -/
lemma annihilates_of_monomials (Λ : QFun) (k : ℕ)
    (h : ∀ j ≤ k, Λ.eval (fun x => x ^ j) = 0) : Λ.Annihilates k := by
  intro p hp
  have hp' : p.natDegree < k + 1 := Nat.lt_succ_of_le hp
  have : (fun x => p.eval x) = fun x => ∑ j ∈ Finset.range (k + 1), p.coeff j * x ^ j :=
    funext fun x => eval_eq_sum_range' hp' x
  rw [this, eval_sum_fun Λ _ (fun j x => p.coeff j * x ^ j)
    fun j _ => (continuous_const.mul (continuous_pow j)).intervalIntegrable _ _]
  refine Finset.sum_eq_zero fun j hj => ?_
  rw [eval_const_mul, h j (Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)), mul_zero]

lemma Annihilates.add {Λ₁ Λ₂ : QFun} {k : ℕ} (h₁ : Λ₁.Annihilates k) (h₂ : Λ₂.Annihilates k) :
    (Λ₁ + Λ₂).Annihilates k := fun p hp => by rw [eval_add, h₁ p hp, h₂ p hp, add_zero]

lemma Annihilates.smul {Λ : QFun} {k : ℕ} (c : ℝ) (h : Λ.Annihilates k) :
    (c • Λ).Annihilates k := fun p hp => by rw [eval_smul, h p hp, mul_zero]

lemma Annihilates.sub {Λ₁ Λ₂ : QFun} {k : ℕ} (h₁ : Λ₁.Annihilates k) (h₂ : Λ₂.Annihilates k) :
    (Λ₁ - Λ₂).Annihilates k := fun p hp => by rw [eval_sub, h₁ p hp, h₂ p hp, sub_zero]

/-- The Peano kernel `t ↦ Λ[(· - t)_+^k]` (without the factor `1/k!`). -/
def kernel (Λ : QFun) (k : ℕ) (t : ℝ) : ℝ := Λ.eval (tpow t k)

end QFun

/-! ### Popoviciu representations -/

/-- `f` has a **Popoviciu representation of order `k`** on `[-1,1]`:
`f(x) = p(x) + ∫_{[-1,1]} (x - t)_+^k dμ(t)` with `deg p ≤ k` and `μ` a finite non-negative
measure. Every `k`-convex function has one (Theorem 2.4); conversely every such `f` is `k`-convex. -/
def HasPopoviciuRep (k : ℕ) (f : ℝ → ℝ) : Prop :=
  ∃ p : ℝ[X], p.natDegree ≤ k ∧ ∃ μ : Measure ℝ, IsFiniteMeasure μ ∧
    ∀ x ∈ Icc (-1 : ℝ) 1, f x = p.eval x + ∫ t in Icc (-1 : ℝ) 1, tpow t k x ∂μ

/-- A truncated power `(· - s)_+^k` with `s ∈ [-1,1]` has a Popoviciu representation
(with `p = 0`, `μ = δ_s`). -/
lemma hasPopoviciuRep_tpow {s : ℝ} (hs : s ∈ Icc (-1 : ℝ) 1) (k : ℕ) :
    HasPopoviciuRep k (tpow s k) := by
  refine ⟨0, by simp, Measure.dirac s, inferInstance, fun x _ => ?_⟩
  have : (Measure.dirac s).restrict (Icc (-1 : ℝ) 1) = Measure.dirac s := by
    rw [restrict_dirac' measurableSet_Icc]
    simp [hs]
  rw [this, integral_dirac]
  simp

end GaussLobatto
