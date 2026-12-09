/-
Copyright (c) 2026 Tomasz Kania, Szymon Wąsowicz. All rights reserved.
Released under the license described in the repository's LICENSE file.
Authors: Tomasz Kania, Szymon Wąsowicz
-/
module

public import GaussLobattoBounds.Basic
public import Mathlib.MeasureTheory.Integral.Prod
public import Mathlib.MeasureTheory.Integral.DominatedConvergence
public import Mathlib.MeasureTheory.Integral.Bochner.Set

/-!
# The reduction principle (Remark 2.5)

Let `Λ` be a quadrature-type functional with nodes in `[-1,1]` that annihilates `Π_k`. If
`f = p + ∫ (· - t)_+^k dμ(t)` is a Popoviciu representation, then

  `Λ[f] = ∫_{[-1,1]} Λ[(· - t)_+^k] dμ(t)`        (`QFun.eval_eq_integral_kernel`).

So if the Peano kernel `t ↦ Λ[(· - t)_+^k]` is non-negative on `[-1,1]`, then `Λ[f] ≥ 0` for every
`f` with a Popoviciu representation of order `k` (`QFun.eval_nonneg`). Comparing two functionals
reduces likewise to comparing their kernels (`QFun.eval_le_eval`).

The interchange of `Λ` with the `μ`-integral is Fubini's theorem for the integral part of `Λ` and
linearity of the integral for the point evaluations.
-/

@[expose] public section

open MeasureTheory Set intervalIntegral Polynomial

noncomputable section

namespace GaussLobatto

namespace QFun

variable {k : ℕ} (μ : Measure ℝ) [IsFiniteMeasure μ]

/-- The integral part of `f ↦ ∫ (x - t)_+^k dμ(t)` as a function of `x`. -/
def tpowIntegral (k : ℕ) (x : ℝ) : ℝ := ∫ t in Icc (-1 : ℝ) 1, tpow t k x ∂μ

lemma continuous_tpowIntegral (k : ℕ) : Continuous (tpowIntegral μ k) :=
  continuous_parametric_integral_of_continuous
    (f := fun x t => tpow t k x) (continuous_tpow_uncurry k) isCompact_Icc

/-- **Fubini**: `∫_{-1}^1 ∫_{[-1,1]} (x - t)_+^k dμ(t) dx = ∫_{[-1,1]} ∫_{-1}^1 (x - t)_+^k dx dμ(t)`. -/
lemma integral_tpowIntegral (k : ℕ) :
    ∫ x in (-1 : ℝ)..1, tpowIntegral μ k x =
      ∫ t in Icc (-1 : ℝ) 1, (∫ x in (-1 : ℝ)..1, tpow t k x) ∂μ := by
  rw [intervalIntegral.integral_of_le (by norm_num)]
  have hint : Integrable (Function.uncurry fun (x t : ℝ) => tpow t k x)
      ((volume.restrict (Ioc (-1 : ℝ) 1)).prod (μ.restrict (Icc (-1 : ℝ) 1))) := by
    rw [Measure.prod_restrict]
    have hc : IntegrableOn (fun z : ℝ × ℝ => tpow z.2 k z.1) (Icc (-1 : ℝ) 1 ×ˢ Icc (-1 : ℝ) 1)
        (volume.prod μ) :=
      (continuous_tpow_uncurry k).continuousOn.integrableOn_compact
        (isCompact_Icc.prod isCompact_Icc)
    exact hc.mono_set (prod_mono Ioc_subset_Icc_self le_rfl)
  unfold tpowIntegral
  rw [integral_integral_swap hint]
  congr 1
  ext t
  rw [intervalIntegral.integral_of_le (by norm_num)]

variable {μ} in
/-- **Reduction principle.** If `Λ` annihilates `Π_k` and has its nodes in `[-1,1]`, then for
`f = p + ∫ (· - t)_+^k dμ(t)` on `[-1,1]` with `deg p ≤ k`,
`Λ[f] = ∫_{[-1,1]} Λ[(· - t)_+^k] dμ(t)`. -/
theorem eval_eq_integral_kernel {Λ : QFun} (hΛ : Λ.NodesIn) (hann : Λ.Annihilates k)
    {p : ℝ[X]} (hp : p.natDegree ≤ k) {f : ℝ → ℝ}
    (hf : ∀ x ∈ Icc (-1 : ℝ) 1, f x = p.eval x + ∫ t in Icc (-1 : ℝ) 1, tpow t k x ∂μ) :
    Λ.eval f = ∫ t in Icc (-1 : ℝ) 1, Λ.kernel k t ∂μ := by
  -- reduce to the integral part
  have h₁ : Λ.eval f = Λ.eval (fun x => p.eval x + tpowIntegral μ k x) :=
    eval_congr hΛ fun x hx => hf x hx
  have h₂ : Λ.eval (fun x => p.eval x + tpowIntegral μ k x) =
      Λ.eval (fun x => p.eval x) + Λ.eval (tpowIntegral μ k) :=
    eval_add_fun Λ (p.continuous.intervalIntegrable _ _)
      ((continuous_tpowIntegral μ k).intervalIntegrable _ _)
  rw [h₁, h₂, hann p hp, zero_add]
  -- integrability facts
  have hint_pt : ∀ x : ℝ, Integrable (fun t => tpow t k x) (μ.restrict (Icc (-1 : ℝ) 1)) :=
    fun x => (continuous_tpow_left x k).integrableOn_Icc
  have hint_int : Integrable (fun t => ∫ x in (-1 : ℝ)..1, tpow t k x)
      (μ.restrict (Icc (-1 : ℝ) 1)) :=
    (intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
      (f := fun t x => tpow t k x) (by
        have := continuous_tpow_uncurry k
        exact this.comp continuous_swap) (-1) 1).integrableOn_Icc
  -- expand both sides
  have hR : ∫ t in Icc (-1 : ℝ) 1, Λ.kernel k t ∂μ =
      ∑ i, Λ.coef i * ∫ t in Icc (-1 : ℝ) 1, tpow t k (Λ.node i) ∂μ +
        Λ.κ * ∫ t in Icc (-1 : ℝ) 1, (∫ x in (-1 : ℝ)..1, tpow t k x) ∂μ := by
    simp only [kernel, eval]
    rw [integral_add (integrable_finsetSum _ fun i _ => (hint_pt _).const_mul _)
      (hint_int.const_mul _), integral_finsetSum _ fun i _ => (hint_pt _).const_mul _,
      MeasureTheory.integral_const_mul]
    congr 1
    exact Finset.sum_congr rfl fun i _ => MeasureTheory.integral_const_mul _ _
  rw [hR, ← integral_tpowIntegral]
  rfl

/-- If the Peano kernel of `Λ` is non-negative on `[-1,1]`, then `Λ[f] ≥ 0` for every `f` with a
Popoviciu representation of order `k`. -/
theorem eval_nonneg {Λ : QFun} (hΛ : Λ.NodesIn) (hann : Λ.Annihilates k)
    (hker : ∀ t ∈ Icc (-1 : ℝ) 1, 0 ≤ Λ.kernel k t) {f : ℝ → ℝ} (hf : HasPopoviciuRep k f) :
    0 ≤ Λ.eval f := by
  obtain ⟨p, hp, μ, hμ, hrep⟩ := hf
  rw [eval_eq_integral_kernel hΛ hann hp hrep]
  exact setIntegral_nonneg measurableSet_Icc hker

/-- Kernel comparison implies comparison of the functionals on the Popoviciu cone. -/
theorem eval_le_eval {Λ₁ Λ₂ : QFun} (h₁ : Λ₁.NodesIn) (h₂ : Λ₂.NodesIn)
    (hann₁ : Λ₁.Annihilates k) (hann₂ : Λ₂.Annihilates k)
    (hker : ∀ t ∈ Icc (-1 : ℝ) 1, Λ₁.kernel k t ≤ Λ₂.kernel k t) {f : ℝ → ℝ}
    (hf : HasPopoviciuRep k f) : Λ₁.eval f ≤ Λ₂.eval f := by
  have := eval_nonneg (nodesIn_sub h₂ h₁) (hann₂.sub hann₁)
    (fun t ht => by
      show 0 ≤ (Λ₂ - Λ₁).eval (tpow t k)
      rw [eval_sub]; exact sub_nonneg.mpr (hker t ht)) hf
  rw [eval_sub] at this
  linarith

end QFun

end GaussLobatto
