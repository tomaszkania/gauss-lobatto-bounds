/-
Copyright (c) 2026 Tomasz Kania, Szymon Wąsowicz. All rights reserved.
Released under the license described in the repository's LICENSE file.
Authors: Tomasz Kania, Szymon Wąsowicz
-/
module

public import GaussLobattoBounds.Radau

/-!
# Main results, in the paper's numbering

  T. Kania, S. Wąsowicz, *Refined Gauss–Lobatto bounds for odd-order convexity*,
  J. Comput. Appl. Math. 494 (2026), 118206.

Each statement below is proved elsewhere in the project. This file gives one place to see what has
been verified. "`k`-convex" means "has a Popoviciu representation of order `k`"
(`HasPopoviciuRep k f`). By Theorem 2.4 this is equivalent to `k`-convexity via divided
differences.
-/

@[expose] public section

open Set Filter Topology

noncomputable section

namespace GaussLobatto.Paper

open QFun

/-- **Remark 2.5** (reduction principle). A quadrature-type functional with nodes in `[-1,1]`
that annihilates `Π_k` and has a non-negative Peano kernel is non-negative on all `k`-convex
functions. -/
theorem remark2_5 {Λ : QFun} {k : ℕ} (hΛ : Λ.NodesIn) (hann : Λ.Annihilates k)
    (hker : ∀ t ∈ Icc (-1 : ℝ) 1, 0 ≤ Λ.kernel k t) {f : ℝ → ℝ} (hf : HasPopoviciuRep k f) :
    0 ≤ Λ.eval f :=
  eval_nonneg hΛ hann hker hf

/-- **Theorem 4.1** for `n = 1, 2, 3`: `G_n[f] ≤ I[f] ≤ L_{n+1}[f]` for `(2n-1)`-convex `f`. -/
theorem theorem4_1 :
    (∀ f, HasPopoviciuRep 1 f → G₁.eval f ≤ I.eval f ∧ I.eval f ≤ L₂.eval f) ∧
    (∀ f, HasPopoviciuRep 3 f → G₂.eval f ≤ I.eval f ∧ I.eval f ≤ L₃.eval f) ∧
    (∀ f, HasPopoviciuRep 5 f → G₃.eval f ≤ I.eval f ∧ I.eval f ≤ L₄.eval f) :=
  ⟨fun _ hf => ⟨pair₁.G_le_I hf, pair₁.I_le_L hf⟩, fun _ hf => ⟨pair₂.G_le_I hf, pair₂.I_le_L hf⟩,
    fun _ hf => ⟨pair₃.G_le_I hf, pair₃.I_le_L hf⟩⟩

/-- **Lemmas 4.4 and 4.5** for `n = 1, 2, 3`: `0 ≤ K_G(t) ≤ K_L(t)` for every `t ∈ [-1,1]`. -/
theorem lemma4_5 (t : ℝ) (ht : t ∈ Icc (-1 : ℝ) 1) :
    (0 ≤ (I - G₁).kernel 1 t ∧ (I - G₁).kernel 1 t ≤ (L₂ - I).kernel 1 t) ∧
    (0 ≤ (I - G₂).kernel 3 t ∧ (I - G₂).kernel 3 t ≤ (L₃ - I).kernel 3 t) ∧
    (0 ≤ (I - G₃).kernel 5 t ∧ (I - G₃).kernel 5 t ≤ (L₄ - I).kernel 5 t) :=
  ⟨⟨kernelG₁_nonneg t ht, kernel₁_dominance t ht⟩, ⟨kernelG₂_nonneg t ht, kernel₂_dominance t ht⟩,
    ⟨kernelG₃_nonneg t ht, kernel₃_dominance t ht⟩⟩

/-- **Theorem 4.7** (refined Gauss–Lobatto inequality), for any Gauss/Lobatto pair satisfying
kernel dominance. -/
theorem theorem4_7 {k : ℕ} (P : GLPair k) {f : ℝ → ℝ} (hf : HasPopoviciuRep k f) :
    P.G.eval f ≤ I.eval f ∧ I.eval f ≤ (P.G.eval f + P.L.eval f) / 2 ∧
      (P.G.eval f + P.L.eval f) / 2 ≤ P.L.eval f :=
  P.refined_bracket hf

/-- **Theorem 4.7** for `n = 2` (two-point Gauss, Simpson), with no outside hypotheses. -/
theorem theorem4_7_n2 {f : ℝ → ℝ} (hf : HasPopoviciuRep 3 f) :
    G₂.eval f ≤ I.eval f ∧ I.eval f ≤ (G₂.eval f + L₃.eval f) / 2 ∧
      (G₂.eval f + L₃.eval f) / 2 ≤ L₃.eval f :=
  pair₂.refined_bracket hf

/-- **Theorem 4.7** for `n = 3`, with no outside hypotheses. -/
theorem theorem4_7_n3 {f : ℝ → ℝ} (hf : HasPopoviciuRep 5 f) :
    G₃.eval f ≤ I.eval f ∧ I.eval f ≤ (G₃.eval f + L₄.eval f) / 2 ∧
      (G₃.eval f + L₄.eval f) / 2 ≤ L₄.eval f :=
  pair₃.refined_bracket hf

/-- **Proposition 5.1** (certified estimator), for any Gauss/Lobatto pair satisfying kernel
dominance, in the convex and the concave case. -/
theorem proposition5_1 {k : ℕ} (P : GLPair k) {f : ℝ → ℝ}
    (hf : HasPopoviciuRep k f ∨ HasPopoviciuRep k (fun x => -f x)) :
    |I.eval f - P.Q.eval f| ≤ |P.L.eval f - P.G.eval f| / 4 :=
  P.certified hf

/-- **Proposition 5.1** for `n = 1, 2, 3`, with no outside hypotheses. -/
theorem proposition5_1_explicit {f : ℝ → ℝ} :
    (HasPopoviciuRep 1 f ∨ HasPopoviciuRep 1 (fun x => -f x) →
      |I.eval f - (3 / 4 * G₁.eval f + 1 / 4 * L₂.eval f)| ≤ |L₂.eval f - G₁.eval f| / 4) ∧
    (HasPopoviciuRep 3 f ∨ HasPopoviciuRep 3 (fun x => -f x) →
      |I.eval f - (3 / 4 * G₂.eval f + 1 / 4 * L₃.eval f)| ≤ |L₃.eval f - G₂.eval f| / 4) ∧
    (HasPopoviciuRep 5 f ∨ HasPopoviciuRep 5 (fun x => -f x) →
      |I.eval f - (3 / 4 * G₃.eval f + 1 / 4 * L₄.eval f)| ≤ |L₄.eval f - G₃.eval f| / 4) := by
  refine ⟨fun hf => ?_, fun hf => ?_, fun hf => ?_⟩
  · simpa [GLPair.eval_Q, pair₁] using pair₁.certified hf
  · simpa [GLPair.eval_Q, pair₂] using pair₂.certified hf
  · simpa [GLPair.eval_Q, pair₃] using pair₃.certified hf

/-- **Proposition 5.2** (best interval-based affine estimate). -/
theorem proposition5_2 {G L : ℝ} (hGL : G < L) :
    worstDist ((1 - 1 / 4) * G + 1 / 4 * L) G ((G + L) / 2) = (L - G) / 4 ∧
    ∀ θ : ℝ, θ ≠ 1 / 4 →
      (L - G) / 4 < worstDist ((1 - θ) * G + θ * L) G ((G + L) / 2) :=
  interval_centre hGL

/-- **Proposition 5.3** (sharpness of `1/4`) for `n = 2`: with `f_ε = (· - (1 - ε))_+^3`,
`|I - Q_2| / |L_3 - G_2| → 1/4` as `ε ↓ 0`. -/
theorem proposition5_3_n2 :
    Tendsto (fun ε => |I.eval (tpow (1 - ε) 3) - pair₂.Q.eval (tpow (1 - ε) 3)| /
        |pair₂.L.eval (tpow (1 - ε) 3) - pair₂.G.eval (tpow (1 - ε) 3)|) (𝓝[>] 0) (𝓝 (1 / 4)) :=
  (pair₂.sharpness (by norm_num) (v := 1 / 3) (δ := 1 - s₃) (by norm_num)
    (by linarith [s₃_hi]) (by linarith [s₃_lo]) pair₂_sharp_G pair₂_sharp_L).2

/-- **Proposition 5.3** for `n = 3`. -/
theorem proposition5_3_n3 :
    Tendsto (fun ε => |I.eval (tpow (1 - ε) 5) - pair₃.Q.eval (tpow (1 - ε) 5)| /
        |pair₃.L.eval (tpow (1 - ε) 5) - pair₃.G.eval (tpow (1 - ε) 5)|) (𝓝[>] 0) (𝓝 (1 / 4)) :=
  (pair₃.sharpness (by norm_num) (v := 1 / 6) (δ := 1 - c₅) (by norm_num)
    (by linarith [c₅_hi]) (by linarith [c₅_lo]) pair₃_sharp_G pair₃_sharp_L).2

/-- **Proposition 5.3** for `n = 1`. -/
theorem proposition5_3_n1 :
    Tendsto (fun ε => |I.eval (tpow (1 - ε) 1) - pair₁.Q.eval (tpow (1 - ε) 1)| /
        |pair₁.L.eval (tpow (1 - ε) 1) - pair₁.G.eval (tpow (1 - ε) 1)|) (𝓝[>] 0) (𝓝 (1 / 4)) :=
  (pair₁.sharpness (by norm_num) (v := 1) (δ := 1) (by norm_num) (by norm_num) (by norm_num)
    pair₁_sharp_G pair₁_sharp_L).2

/-- **Proposition 5.5** (composite certified bound), summation step. -/
theorem proposition5_5 {m : ℕ} (Ij Gj Lj : Fin m → ℝ)
    (hloc : ∀ j, (Gj j ≤ Ij j ∧ Ij j ≤ (Gj j + Lj j) / 2) ∨
      (Ij j ≤ Gj j ∧ (Gj j + Lj j) / 2 ≤ Ij j)) :
    |∑ j, Ij j - ∑ j, (3 / 4 * Gj j + 1 / 4 * Lj j)| ≤ (1 / 4) * ∑ j, |Lj j - Gj j| :=
  composite_bound Ij Gj Lj hloc

/-- **Proposition 6.3** for `n = 1, 2, 3`: `P_n` is exact on `Π_{2n+1}`. -/
theorem proposition6_3 :
    (I - Pcomb 1 G₁ L₂).Annihilates 3 ∧ (I - Pcomb 2 G₂ L₃).Annihilates 5 ∧
      (I - Pcomb 3 G₃ L₄).Annihilates 7 :=
  ⟨P₁_exact, P₂_exact, P₃_exact⟩

/-- **Theorem 7.3** (oddness of the Radau midpoint kernel), for any reflected pair of rules. -/
theorem theorem7_3 {m : ℕ} (w x : Fin m → ℝ) {k : ℕ} (hk : Even k) (hk0 : k ≠ 0)
    (hann : (radauMid w x - I).Annihilates k) (t : ℝ) :
    (radauMid w x - I).kernel k (-t) = -(radauMid w x - I).kernel k t :=
  radau_kernel_odd w x hk hk0 hann t

/-- **Corollary 7.4** for `n = 1, 2`: the Radau midpoint admits no universal one-sided bound on
`2n`-convex functions. -/
theorem corollary7_4 :
    (¬ ∃ σ : ℝ, (σ = 1 ∨ σ = -1) ∧
      ∀ f : ℝ → ℝ, HasPopoviciuRep 2 f → 0 ≤ σ * (radauMid wR₂ xR₂ - I).eval f) ∧
    (¬ ∃ σ : ℝ, (σ = 1 ∨ σ = -1) ∧
      ∀ f : ℝ → ℝ, HasPopoviciuRep 4 f → 0 ≤ σ * (radauMid wR₃ xR₃ - I).eval f) :=
  ⟨radau₁_obstruction.2, radau₂_obstruction.2⟩

end GaussLobatto.Paper
