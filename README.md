# Gauss-Lobatto Bounds

Companion code for the manuscript

> **Refined Gauss-Lobatto bounds for odd-order convexity**  
> Tomasz Kania and Szymon Wąsowicz

The package implements the quadrature rules, certified estimators, Peano-kernel diagnostics, and reproducible experiments used in the paper.  The focus is certified integration under a higher-order convexity or concavity assumption, not merely high-order approximation of analytic test functions.

## What is included

- Gauss-Legendre, Gauss-Lobatto, and Gauss-Radau rules on `[-1, 1]`, with affine rescaling to arbitrary intervals.
- The certified estimator
  
  ```text
  Q_n = (3/4) G_n + (1/4) L_{n+1}
  ```
  with the a posteriori certificate
  
  ```text
  |I[f] - Q_n[f]| <= (1/4) |L_{n+1}[f] - G_n[f]|,
  ```
  valid for `(2n-1)`-convex or `(2n-1)`-concave integrands.
- Uniform and greedy-bisection composite strategies.
- Peano-kernel evaluators for the Gauss/Lobatto dominance check and the Radau quadrature midpoint obstruction.
- Application-focused benchmarks, including truncated powers from spline models and near-pole Stieltjes kernels.
- Pytest coverage for rule exactness, kernel properties, certified error bounds, and experiment helpers.

## Installation

```bash
python -m pip install -e .
```

Optional experiment and development dependencies are available with extras:

```bash
python -m pip install -e ".[experiments]"
python -m pip install -e ".[dev]"
```

The package requires Python 3.10 or newer and NumPy.

## Quick start

```python
from __future__ import annotations

import math

from gauss_lobatto_bounds import CertifiedAdaptiveIntegrator, integrate_uniform

# Certified composite integration on a fixed uniform partition.
result = integrate_uniform(
    f=math.exp,
    interval=(0.0, 1.0),
    n=4,
    n_intervals=5,
)
print(result.approx)
print(result.bound)

# Greedy bisection until the certified global bound is below tolerance.
integrator = CertifiedAdaptiveIntegrator(n=4, tol=1e-8)
result = integrator.integrate(f=lambda x: 1.0 / (x + 1e-6), interval=(0.0, 1.0))
print(result)
```

A truncated-power diagnostic from the revised numerical section:

```python
from gauss_lobatto_bounds import CertifiedAdaptiveIntegrator

f = lambda x: max(x - 0.37, 0.0) ** 7
exact = 0.63 ** 8 / 8.0

result = CertifiedAdaptiveIntegrator(n=4, tol=1e-8).integrate(
    f=f,
    interval=(0.0, 1.0),
)

assert abs(result.approx - exact) <= result.bound + 1e-15
print(result.num_evals, result.bound)
```


A cost comparison for the Stieltjes kernels can be produced as follows.  The
certified row is a genuine a posteriori bound under the higher-convexity
hypothesis; the adaptive Simpson row is included only as a familiar empirical
comparator.

```python
from gauss_lobatto_bounds import compare_stieltjes_adaptive_costs

df = compare_stieltjes_adaptive_costs(tol=1e-8)
print(df[[
    "delta", "method", "evaluations", "n_intervals",
    "error_indicator", "abs_error", "certified",
]])
```

For `tol=1e-8` the current implementation gives the following reproducible
cost profile.

| delta | method | evaluations | subintervals | indicator | true error | certified |
|---:|---|---:|---:|---:|---:|:---:|
| 1e-2 | certified `Q_4` greedy | 219 | 16 | 9.132e-09 | 7.067e-09 | yes |
| 1e-2 | adaptive Simpson | 757 | 189 | 3.388e-09 | 5.261e-12 | no |
| 1e-4 | certified `Q_4` greedy | 513 | 37 | 7.890e-09 | 6.109e-09 | yes |
| 1e-4 | adaptive Simpson | 3157 | 789 | 3.326e-09 | 5.073e-12 | no |
| 1e-6 | certified `Q_4` greedy | 807 | 58 | 7.776e-09 | 6.023e-09 | yes |
| 1e-6 | adaptive Simpson | 10657 | 2664 | 3.334e-09 | 5.087e-12 | no |

## Repository layout

```text
src/gauss_lobatto_bounds/
├── __init__.py       # Public exports
├── rules.py          # Quadrature rules and Peano kernels
├── adaptive.py       # Certified integration strategies
└── experiments.py    # Benchmark suites and experiment runners

tests/
├── test_rules.py
├── test_adaptive.py
└── test_experiments.py

notebooks/
├── numerical_experiments_frontend.ipynb
└── classical_error_exercise.ipynb

lean/                 # Lean 4 / Mathlib verification (see lean/README.md)
```

## Core API

### Rules and kernels

- `gauss_legendre_rule(n)` returns the `n`-point Gauss-Legendre rule.
- `gauss_lobatto_rule(n)` returns the `(n+1)`-point Gauss-Lobatto rule in the paper's indexing.
- `gauss_radau_left_rule(n)` and `gauss_radau_right_rule(n)` return the `(n+1)`-point Radau endpoint rules.
- `peano_kernel_gauss_legendre(n, t)` and `peano_kernel_gauss_lobatto(n, t)` evaluate the Peano kernels used in the refined bracket.
- `radau_quadrature_kernel_midpoint(n, t)` evaluates the sign-changing Radau quadrature midpoint kernel.  The older name `radau_curvature_kernel_midpoint` is retained as a deprecated alias for backwards compatibility.

### Certified integration

- `integrate_uniform(f, interval, n, n_intervals)` evaluates a fixed uniform composite rule.
- `find_min_intervals_uniform(f, interval, n, tol)` searches for the smallest uniform partition size reaching the certificate.
- `CertifiedAdaptiveIntegrator(n, tol).integrate(f, interval)` performs greedy bisection using local certified bounds.
- `CompositeRule.create(...)` constructs a reusable composite rule object.

### Experiments

- `default_benchmark_suite()` contains smooth sanity checks.
- `application_benchmark_suite()` contains the truncated-power and Stieltjes-kernel examples used to address the revised numerical discussion.
- `adaptive_simpson_integral(...)` implements a dependency-free adaptive Simpson comparator.  Its error indicator is not a certificate.
- `compare_stieltjes_adaptive_costs(...)` produces the cost-comparison table for `integral_0^1 dx/(x+delta)` with `delta = 1e-2, 1e-4, 1e-6`.
- `compare_with_global_gauss_legendre(...)` compares the certified estimator with a global Gauss-Legendre rule when an exact integral is available.
- `run_suite(...)` and `convergence_table(...)` produce pandas DataFrames for notebooks and manuscript tables.

## Running checks

```bash
pytest
ruff check src tests
mypy src
```

The main mathematical checks covered by the tests are:

- polynomial exactness of Gauss, Lobatto, and Radau rules;
- positivity and dominance of Peano kernels on stable grids;
- oddness/sign change of the Radau quadrature midpoint kernel;
- validity of the certified bound on convex and concave examples;
- exact integral metadata for the application benchmark suite.

## Formal verification in Lean

The `lean/` folder is a self-contained Lean 4 / Mathlib project that machine-checks the mathematics
of the paper. It is independent of the Python package.

- The reduction principle, the classical and refined brackets (Theorems 4.1 and 4.7), the
  certified estimate for `Q_n` (Proposition 5.1), the optimality and sharpness of the constant
  `1/4` (Propositions 5.2 and 5.3), the composite bound, and the Radau obstruction (Theorem 7.3,
  Corollary 7.4) are proved for any Gauss/Lobatto pair satisfying kernel dominance.
- For `n = 1, 2, 3` the explicit rules are verified as well: exactness, and `0 <= K_G(t) <= K_L(t)`
  for **every** `t` in `[-1, 1]`, not only on a grid. The proof uses exact Bernstein certificates,
  so these cases hold with no outside hypotheses.

```bash
cd lean
lake exe cache get
lake build
```

See [`lean/README.md`](lean/README.md) for the full list of verified statements.

## Numerical precision

The implementation uses double precision (`float64`) and NumPy's polynomial routines.  This is appropriate for the small and moderate orders used in the paper.  For very high-order global rules or tolerances far below `1e-14`, arbitrary precision or a specialised node generator may be preferable.

## Citation

If you use this code, cite the associated paper and the metadata in `CITATION.cff`.
