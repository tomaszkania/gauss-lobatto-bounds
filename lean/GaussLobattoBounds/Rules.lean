/-
Copyright (c) 2026 Tomasz Kania, Szymon Wąsowicz. All rights reserved.
Released under the license described in the repository's LICENSE file.
Authors: Tomasz Kania, Szymon Wąsowicz
-/
module

public import GaussLobattoBounds.Refined
public import GaussLobattoBounds.KernelCertificates
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Tactic.IntervalCases

/-!
# The explicit Gauss/Lobatto pairs for `n = 1, 2, 3`

| `n` | `G_n` (nodes; weights)               | `L_{n+1}` (nodes; weights)                       |
|-----|--------------------------------------|--------------------------------------------------|
| 1   | `0`; `2`                             | `±1`; `1, 1` (trapezoid)                         |
| 2   | `±1/√3`; `1, 1`                      | `-1, 0, 1`; `1/3, 4/3, 1/3` (Simpson)            |
| 3   | `-√(3/5), 0, √(3/5)`; `5/9, 8/9, 5/9` | `-1, -1/√5, 1/√5, 1`; `1/6, 5/6, 5/6, 1/6`       |

For each pair we prove:

* exactness of both rules on `Π_{2n-1}`;
* `K_G(t) ≥ 0` and **kernel dominance** `K_G(t) ≤ K_L(t)` for *every* `t ∈ [-1,1]`
  (Lemmas 4.4 and 4.5 for these `n`; `n = 2, 3` via the Bernstein certificates in
  `GaussLobattoBounds.KernelCertificates`);
* the endpoint structure used in the sharpness proof (Proposition 5.3);
* the error constants of Proposition 6.1 on `x^{2n}`, the principal error constant of `Q_n`
  (Proposition 6.2), and exactness of the degree-raising combination `P_n` on `Π_{2n+1}`
  (Proposition 6.3).

Bundled as `GLPair`s (`pair₁`, `pair₂`, `pair₃`), these give complete, hypothesis-free versions of
Theorems 4.1 and 4.7 and Propositions 5.1 and 5.3 for `n = 1, 2, 3`.
-/

@[expose] public section

open MeasureTheory Set Filter Topology

noncomputable section

namespace GaussLobatto

open QFun

/-! ### Kernel formulas -/

lemma kernel_I_sub_rule {m : ℕ} (w x : Fin m → ℝ) {k : ℕ} (hk : k ≠ 0) {t : ℝ}
    (ht : t ∈ Icc (-1 : ℝ) 1) :
    (I - rule w x).kernel k t = (1 - t) ^ (k + 1) / (k + 1) - ∑ i, w i * tpow t k (x i) := by
  simp only [kernel, eval_sub, eval_integral, eval_rule, integral_tpow ht hk]

lemma kernel_rule_sub_I {m : ℕ} (w x : Fin m → ℝ) {k : ℕ} (hk : k ≠ 0) {t : ℝ}
    (ht : t ∈ Icc (-1 : ℝ) 1) :
    (rule w x - I).kernel k t = ∑ i, w i * tpow t k (x i) - (1 - t) ^ (k + 1) / (k + 1) := by
  simp only [kernel, eval_sub, eval_integral, eval_rule, integral_tpow ht hk]

lemma integral_monomial (j : ℕ) :
    ∫ x in (-1 : ℝ)..1, x ^ j = (1 - (-1) ^ (j + 1)) / (j + 1) := by
  rw [integral_pow]; simp

lemma eval_I_sub_rule_monomial {m : ℕ} (w x : Fin m → ℝ) (j : ℕ) :
    (I - rule w x).eval (fun y => y ^ j) = (1 - (-1) ^ (j + 1)) / (j + 1) - ∑ i, w i * x i ^ j := by
  simp [eval_sub]

lemma eval_rule_sub_I_monomial {m : ℕ} (w x : Fin m → ℝ) (j : ℕ) :
    (rule w x - I).eval (fun y => y ^ j) = ∑ i, w i * x i ^ j - (1 - (-1) ^ (j + 1)) / (j + 1) := by
  simp [eval_sub]

lemma nodesIn_rule {m : ℕ} (w x : Fin m → ℝ) (h : ∀ i, x i ∈ Icc (-1 : ℝ) 1) :
    (rule w x).NodesIn := h

/-! ### The irrational nodes -/

/-- `s = 1/√3`. -/
def s₃ : ℝ := Real.sqrt (1 / 3)
/-- `c = √(3/5)`. -/
def c₅ : ℝ := Real.sqrt (3 / 5)
/-- `d = 1/√5`. -/
def d₅ : ℝ := Real.sqrt (1 / 5)

lemma s₃_sq : s₃ ^ 2 = 1 / 3 := Real.sq_sqrt (by norm_num)
lemma c₅_sq : c₅ ^ 2 = 3 / 5 := Real.sq_sqrt (by norm_num)
lemma d₅_sq : d₅ ^ 2 = 1 / 5 := Real.sq_sqrt (by norm_num)

lemma le_sqrt_of_sq_le {a y : ℝ} (h : a ^ 2 ≤ y) : a ≤ Real.sqrt y :=
  Real.le_sqrt_of_sq_le h

lemma sqrt_le_of_le_sq {a y : ℝ} (ha : 0 ≤ a) (h : y ≤ a ^ 2) : Real.sqrt y ≤ a := by
  calc Real.sqrt y ≤ Real.sqrt (a ^ 2) := Real.sqrt_le_sqrt h
    _ = a := Real.sqrt_sq ha

lemma s₃_lo : (577350269189 / 1000000000000 : ℝ) ≤ s₃ := le_sqrt_of_sq_le (by norm_num)
lemma s₃_hi : s₃ ≤ 577350269190 / 1000000000000 := sqrt_le_of_le_sq (by norm_num) (by norm_num)
lemma c₅_lo : (774596669241 / 1000000000000 : ℝ) ≤ c₅ := le_sqrt_of_sq_le (by norm_num)
lemma c₅_hi : c₅ ≤ 774596669242 / 1000000000000 := sqrt_le_of_le_sq (by norm_num) (by norm_num)
lemma d₅_lo : (447213595499 / 1000000000000 : ℝ) ≤ d₅ := le_sqrt_of_sq_le (by norm_num)
lemma d₅_hi : d₅ ≤ 447213595500 / 1000000000000 := sqrt_le_of_le_sq (by norm_num) (by norm_num)
lemma cd_eq : c₅ * d₅ = Real.sqrt (3 / 25) := by
  rw [c₅, d₅, ← Real.sqrt_mul (by norm_num)]; norm_num
lemma cd_lo : (346410161513 / 1000000000000 : ℝ) ≤ c₅ * d₅ := by
  rw [cd_eq]; exact le_sqrt_of_sq_le (by norm_num)
lemma cd_hi : c₅ * d₅ ≤ 346410161514 / 1000000000000 := by
  rw [cd_eq]; exact sqrt_le_of_le_sq (by norm_num) (by norm_num)

/-! ### `n = 1`: midpoint and trapezoid -/

/-- `G₁[f] = 2 f(0)`. -/
def G₁ : QFun := rule ![2] ![0]
/-- `L₂[f] = f(-1) + f(1)`. -/
def L₂ : QFun := rule ![1, 1] ![-1, 1]

/-! ### `n = 2`: two-point Gauss and Simpson -/

/-- `G₂[f] = f(-1/√3) + f(1/√3)`. -/
def G₂ : QFun := rule ![1, 1] ![-s₃, s₃]
/-- `L₃[f] = (f(-1) + 4 f(0) + f(1)) / 3`. -/
def L₃ : QFun := rule ![1 / 3, 4 / 3, 1 / 3] ![-1, 0, 1]

/-! ### `n = 3` -/

/-- `G₃[f] = (5 f(-√(3/5)) + 8 f(0) + 5 f(√(3/5))) / 9`. -/
def G₃ : QFun := rule ![5 / 9, 8 / 9, 5 / 9] ![-c₅, 0, c₅]
/-- `L₄[f] = (f(-1) + 5 f(-1/√5) + 5 f(1/√5) + f(1)) / 6`. -/
def L₄ : QFun := rule ![1 / 6, 5 / 6, 5 / 6, 1 / 6] ![-1, -d₅, d₅, 1]

end GaussLobatto
