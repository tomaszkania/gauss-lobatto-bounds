# Lean 4 verification

This folder is a self-contained [Lean 4](https://lean-lang.org) / Mathlib project. It
machine-checks the mathematics of

> T. Kania, S. Wąsowicz, *Refined Gauss–Lobatto bounds for odd-order convexity*,
> J. Comput. Appl. Math. 494 (2026), 118206.

It is independent of the Python package one level up. The Python tests check the Peano-kernel
inequalities numerically on grids; here they are *proved* for every `t ∈ [-1, 1]` (for
`n = 1, 2, 3`), and the theory built on them is proved in full.

Everything builds with no `sorry` and no axioms beyond Lean's standard ones (`propext`,
`Classical.choice`, `Quot.sound`). Run `lake env lean scripts/CheckAxioms.lean` to check.

## What is verified

`GaussLobattoBounds/MainResults.lean` restates the results under the paper's numbering
(`GaussLobatto.Paper.*`).

| Paper | Lean | Scope |
|---|---|---|
| Remark 2.5 (reduction to truncated powers) | `remark2_5`, `QFun.eval_eq_integral_kernel` | general, including Fubini for the integral part |
| Theorem 4.1 (Gauss/Lobatto bracket) | `theorem4_1`, `GLPair.G_le_I`, `GLPair.I_le_L` | general pair; `n = 1, 2, 3` unconditional |
| Lemmas 4.4 and 4.5 (`0 ≤ K_G ≤ K_L`) | `lemma4_5` | **proved for every `t`**, `n = 1, 2, 3` |
| Theorem 4.7 (refined bracket), convex and concave | `theorem4_7`, `theorem4_7_n2`, `theorem4_7_n3`, `GLPair.refined_bracket_concave` | general pair; `n = 1, 2, 3` unconditional |
| Proposition 5.1 (certified estimator `Q_n`) | `proposition5_1`, `proposition5_1_explicit` | general pair; `n = 1, 2, 3` unconditional |
| Proposition 5.2 (optimality of the interval centre) | `proposition5_2` | general |
| Proposition 5.3 (the constant `1/4` is sharp) | `GLPair.sharpness`, `proposition5_3_n1/n2/n3` | general pair with endpoint structure; `n = 1, 2, 3` |
| Proposition 5.5 (composite bound) | `proposition5_5`, `integral_partition` | summation and additivity steps |
| Propositions 6.1–6.3: error constants on `x^{2n}`, principal constant of `Q_n`, `P_n` exact on `Π_{2n+1}` | `errorConst₁/₂/₃`, `principalConst_Q`, `proposition6_3` | `n = 1, 2, 3` |
| Theorem 7.1 (Radau bracket) | `radau₁_bracket` | `n = 1` |
| Theorem 7.3 (Radau midpoint kernel is odd and changes sign) | `theorem7_3`, `radau_kernel_sign_change` | any reflected pair of rules |
| Corollary 7.4 (no even-order refinement) | `corollary7_4`, `no_universal_refinement` | general; `n = 1, 2` unconditional |

**General pair.** A `GLPair k` (`k = 2n - 1`) packages two quadrature rules `G`, `L` with nodes in
`[-1,1]`, exactness on `Π_k`, `K_G ≥ 0` and kernel dominance `K_G ≤ K_L`. For general `n`, the paper
takes dominance from Brass–Schmeisser, and Gauss/Lobatto rules of every order are not in Mathlib.
So the general theorems take a `GLPair` as input, and `pair₁`, `pair₂`, `pair₃` are complete
instances with every field proved.

**Convexity.** Results are stated for functions with a Popoviciu representation
`f = p + ∫ (· - t)_+^k dμ(t)` on `[-1,1]` (`HasPopoviciuRep k f`), with `deg p ≤ k` and `μ ≥ 0`
finite. By Theorem 2.4 (Popoviciu, Boas–Widder), these are exactly the `k`-convex functions. That
equivalence is cited in the paper and not re-proved here.

**Not formalised:**
- Theorem 2.4 itself.
- The mean-value form of Proposition 6.1 (only the constants are checked, on `x^{2n}`).
- Section 6.2 (analytic functions).
- The numerical experiments of Section 8.

## How kernel dominance is proved

For `n = 2, 3` the nodes are irrational (`1/√3`; `√(3/5)`, `1/√5`). On each interval between
consecutive nodes the kernel is a polynomial. `scripts/gen_certificates.py` (sympy) writes it in
the Bernstein basis of that interval and emits a Lean proof. Lean then checks:

1. the polynomial identity, by `linear_combination` modulo `s² = 1/3` (respectively
   `c² = 3/5`, `d² = 1/5`);
2. non-negativity of every Bernstein coefficient, from 12-digit rational enclosures of the nodes.

So Lean checks everything the script produces; nothing computed in Python is trusted. The generated
files are `KernelCertificates.lean` and `KernelBounds.lean`; regenerate with
`python3 scripts/gen_certificates.py` from this folder.

## Building

```bash
cd lean
lake exe cache get      # prebuilt Mathlib
lake build
lake env lean scripts/CheckAxioms.lean
```

Pinned to Lean `v4.36.0` and Mathlib `v4.36.0`.

## Layout

```
lean/
├── GaussLobattoBounds.lean          # root import
├── GaussLobattoBounds/
│   ├── Basic.lean                   # truncated powers, quadrature functionals, Popoviciu representations
│   ├── Reduction.lean               # Remark 2.5 (reduction to truncated powers, Fubini)
│   ├── Refined.lean                 # Theorems 4.1, 4.7; Propositions 5.1–5.3, 5.5 for a general pair
│   ├── Rules.lean                   # explicit rules for n = 1, 2, 3; kernel formulas
│   ├── KernelCertificates.lean      # generated: Bernstein certificates
│   ├── KernelBounds.lean            # generated: Lemmas 4.4, 4.5 for n = 2, 3
│   ├── Pairs.lean                   # exactness, n = 1 kernels, the three pairs, Section 6
│   ├── Radau.lean                   # Section 7
│   └── MainResults.lean             # headline statements in the paper's numbering
└── scripts/
    ├── gen_certificates.py
    └── CheckAxioms.lean
```
