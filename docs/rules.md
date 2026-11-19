# The rules, for mathematical readers

This page lists the cubature rules that `shapcub` implements, what each costs, what it computes and
when it is exact, and the orthogonal arrays behind the array rules. It is the reference behind the
section "For mathematical readers" of the [README](../README.md); the statements of the
accompanying paper, in words, are in [What is guaranteed](guarantees.md#for-mathematical-readers).
Practitioners do not need this page: [choosing a method](choosing_a_method.md) says what each method
costs and guarantees in plain words.

Notation. `v` is a game on the subsets of the `n` players (features), `m(T)` its Harsanyi dividends,
`g_i(p) = Σ_{T∋i} m(T) p^{|T|-1}`, so that the Shapley value is `phi_i = ∫₀¹ g_i(p) dp`. A rule is
*exact to order t* if it returns the Shapley values of every game whose dividends vanish above size
`t`.

## The rules

`N5(n)` is the number of rows of the strength-5 array ([table below](#strength-5-arrays)). Counts
are numbers of **distinct** coalitions, including `v(∅)` and `v(N)`.

| rule | function | distinct coalitions | n = 16 / 30 / 101 | exact when dividends vanish above size | null player gets 0 |
|---|---|---|---|---|---|
| H(1,1) | `hermite(game, n, 1, 1)` | 2n + 2 | 34 / 62 / 204 | 2 | yes |
| H(2,1) | `hermite(game, n, 2, 1)` | C(n,2) + 2n + 2 | 154 / 497 / 5 254 | 3 | yes |
| H(2,2) | `hermite(game, n, 2, 2)` | n² + n + 2 | 274 / 932 / 10 304 | 4 | yes |
| H(a,b) | `hermite(game, n, a, b)` | Σ_{j≤a} C(n,j) + Σ_{j≤b} C(n,j) | H(3,2): 834 / 4 992 / 176 954 | a + b | yes |
| Simpson, shared array | `simpson_oa(game, n)` | N5(n) + 2n + 2 − overlap | 288 / 2 108 / 32 970 | 4 | no |
| **Hybrid** | `hybrid(game, n)` | N5(n) + n² + n + 2 − overlap | 528 / 2 978 / 43 070 | 4 | no |
| FFD-RD (Zhou et al. 2025), as published | `ffd_rd(game, n, seed=s)` | ≤ 4n² − 4 (≤ 2n² − 2 if n = 2^h + 1); depends on the seed | 538–544 / 1 984 / 26 112 | 4 | yes |
| FFD-RD, unpermuted design | `ffd_rd(game, n)` | 2n² − 18 if n = 2^h + 1 | 528 / 1 968 / 26 096 | 4 | yes |
| lower bound R(n, 4) | `theory.lower_bound(n, 4)` | n² − n + 2 | 242 / 872 / 10 102 | — | — |

*overlap* = array rows that already are end-layer coalitions: for most n ≥ 12 just the empty and
the grand coalition (overlap 2), more for small n and when few columns of a large array are used
(so for some n below 30 the count depends on `seed`: 304 to 346 for the hybrid at n = 10, 410 or
412 at n = 12, 2 466 or 2 468 at n = 20; the three columns of the table hold for every seed tried).
`theory.n_evaluations(rule, n, array=..., seed=...)` returns the exact count for the same
arguments as the rule call, `upper_bound=True` the closed form without the overlap. The FFD-RD
count at n = 16 is 544 for about two seeds in three, 542 for most others and 538 or 540 for a few
per cent; at n = 17 it is 570–576. "Null player gets 0" and the exactness statements hold up to
floating-point rounding. (The table's counts are checked by `tests/test_readme.py`.)

## What the rules compute

* **H(a,b)** integrates the two-point Hermite interpolant of `g_i`: coalitions of size `≤ a` give
  the derivatives `g_i^(k)(0)`, `k < a`; coalitions of size `≥ n-b` give `g_i^(k)(1)`, `k < b`.
  H(1,1) = ½[v(i) − v(∅)] + ½[v(N) − v(N∖i)], H(2,1) = ⅔g(0) + ⅙g′(0) + ⅓g(1),
  H(2,2) = ½[g(0) + g(1)] + [g′(0) − g′(1)]/12. For every game
  `phî_i − phi_i = Σ_{T∋i} m(T) e_{a,b}(|T|)` with `theory.error_constant(a, b, k)`:
  e₁,₁(k) = (k−2)/(2k), e₂,₁(k) = (k−3)/(3k), e₂,₂(k) = −(k−3)(k−4)/(12k). Efficiency fails off
  the class by `Σ_k k·e(k)·M_k` (`M_k` = sum of the size-k dividends).
* **Simpson, shared array**: `[g(0) + 4 g(½) + g(1)]/6`, with the midpoint `g_i(½)` (the Banzhaf
  value) of all players read from one shared orthogonal array of strength 5, exactly on games of
  order `≤ 4`.
* **Hybrid**: `7/30 g(0) + 1/60 g′(0) + 8/15 g(½) + 7/30 g(1) − 1/60 g′(1)`. The quadrature is
  exact up to size 6; the first error is array aliasing of size-5 dividends. From size 7 on the
  quadrature constant is `8/15·2^(1−k) + 7/30 − (k−1)/60 − 1/k`: −1/840 at 7, −0.033 at 12, −0.13
  at 20, −0.60 at 50. It is **unbounded** (linear in k), whereas Simpson's constant
  `(4·2^(1−k) + 1)/6 − 1/k` stays below 1/6; the hybrid's is the smaller of the two only for
  dividend sizes 5 to 18 (`theory.quadrature_error_constant`).
* **FFD-RD**: Algorithm 1 and Theorem 3 of Zhou, Mee, Hamers, Zheng, *Fast approximation of
  Shapley values through fractional factorial designs*, JASA 2025: one base recursive design,
  one random permutation of its non-focal columns (only with a `seed`), focal column moved per
  player. It equals Simpson's rule with a per-player strength-3 fold-over array as midpoint
  (tested). Only Algorithm 1 is implemented: the paper's bias-correction step (their Algorithm 2,
  a further O(n²) coalitions) is not. The port was checked against the paper, against the
  published R code by reading it (R was not run), and against an independent implementation.

The symmetric levels H(1,1) and H(2,2) are not new as *designs*: H(1,1) is the classical rule for
2-additive games, and `shapiq`'s kADD-SHAP selects the same coalitions at the matching budgets.
The shared-array Simpson rule is a variant of FFD-RD. They are here as members of one family, with
closed forms, exact evaluation counts and error constants.

## Strength-5 arrays

`designs.oa_strength5(n)` returns an orthogonal array of strength 5 with `n` columns.

| columns n | construction | rows N5 |
|---|---|---|
| ≤ 5 | full factorial | 2ⁿ |
| 6–8 | even-weight code | 2ⁿ⁻¹ |
| 9 | dual of the [9,2,6] code | 128 |
| 10–16 | Nordstrom–Robinson code (Gray image of the Z₄ octacode) | 256 |
| 17–18 | dual of the extended quadratic-residue code [18,9,6] | 512 |
| 19–32 | dual of the extended BCH code [32,21,6] | 2 048 |
| 33–64 | Kerdock code of length 64 (Gray image of the Z₄-Kerdock code) | 4 096 |
| 65–128 | dual of the extended BCH code [128,113,6] | 32 768 |
| 129–256 | Kerdock code of length 256 | 65 536 |
| 257–512 | dual of the extended BCH code [512,493,6] | 524 288 |

`designs.array_strength(A, max_strength)` checks the strength of an array exactly (by enumerating
column subsets, or through the distance distribution). The arrays for 9 ≤ n ≤ 256 columns have
been verified this way to have strength exactly 5; the test suite re-checks those up to 101
columns on every run and the 256-column Kerdock array with `--runslow`. In addition every BCH
array is built from a generator matrix whose construction asserts that any five columns are
linearly independent (for a linear array that is a proof of strength 5, and it is what covers the
512-column array), and the Kerdock and Nordstrom–Robinson arrays assert at construction that the
MacWilliams transform of their weight enumerator vanishes up to order 5.

`designs.oa_strength5(n)` is the first `n` columns of the mother array
(`designs.oa_strength5_mother(n)`). That subset is structured: just above a power of two
(n = 65–80, 257–300) the first columns of a BCH array carry up to twice as many weight-6 dual
words (each of which aliases the midpoint with a size-5 interaction) as `n` random columns.
Seeded rule calls therefore draw their columns from the whole mother array
(`designs.assign_columns`).

A user-supplied `array` must have entries 0/1 (the ±1 coding is rejected, not cast) and is checked
for strength 5 when that is cheap (up to roughly 20 000 rows × 50 columns); larger arrays are used
with a warning that the strength is assumed, and `check_array=False` skips the check.

## With shapiq

`shapcub.shapiq_compat.HermiteSHAP` and `HybridSHAP` wrap the rules as shapiq approximators (see the
code block "With shapiq" in the [README](../README.md#4-with-shapiq)).

* **Fixed budgets.** `HybridSHAP` uses `approx.required_budget()` coalitions (528 at `n = 16`) and
  ignores any budget above that. `shapiq_benchmark.run` tabulates the *requested* budget, so
  request exactly `required_budget()` there or read `estimation_budget` from the estimate.
* **Fall-back.** If the budget is smaller, a `UserWarning` names the rule used instead:
  `HybridSHAP` falls back to the shared-array Simpson rule when that fits (also exact to order 4;
  288 values at n = 16), otherwise, like `HermiteSHAP`, to the end-layer level `H(a', b')` of the
  *highest exactness order* that fits (ties: the most balanced level; this is not always the most
  expensive level that fits), and below `2n + 2` to the uniform split of `v(N) − v(∅)`. They never
  evaluate more than `budget` coalitions.
* **Not efficient.** Unlike KernelSHAP or kADD-SHAP, the values do not sum to `v(N) − v(∅)` off the
  exactness class; pass `efficient=True` for the uniform additive correction.
* **Shapley values only.** `index` other than `"SV"`, `max_order` other than 1 and unknown keyword
  arguments raise an error. `random_state=None` means the deterministic column order (not fresh
  randomness as elsewhere in shapiq); `HermiteSHAP` ignores `random_state`.
* At budgets of exactly `2n + 2` and `n² + n + 2`, shapiq's own `kADDSHAP` (orders 2 and 3)
  evaluates the same coalitions as H(1,1) and H(2,2) and is efficient; outside the exactness class
  it was at least as accurate as the closed forms in our runs. `HermiteSHAP` adds the asymmetric
  levels and the diagnostics, not a better symmetric estimator.
* Tested against shapiq 1.8.0 only (bare games, `MarginalImputer`, `TabularExplainer`,
  `shapiq_benchmark.run`).
