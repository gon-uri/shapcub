# What is guaranteed

Every number `shapcub` returns carries a **guarantee label**: a short phrase that says when the
number equals what it claims to be. This page explains the labels in plain words first, then
precisely. It then lists every check the verdict can print, what each one detects, and what it does
not prove. The last section states the underlying results for readers who want the mathematics.

Related pages: [choosing a method](choosing_a_method.md) (how the method and its cost are picked)
and the [FAQ](faq.md).

All outputs on this page are real: they are what the code blocks print. The blocks run in order in
one Python session; the first one loads the data.

```python
import numpy as np
import shapcub
from shapcub.games import DividendGame, threshold_game, exact_shapley_bruteforce
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor

X, y = load_diabetes(return_X_y=True, as_frame=True)   # 442 rows, 10 features
x, background = X.iloc[0], X.iloc[1:101]               # one row to explain, 100 reference rows
```

**Contents**

- [Three words first](#three-words-first)
- [The guarantee labels](#the-guarantee-labels)
- [Interaction order](#interaction-order)
- [The exactness class of each method](#the-exactness-class-of-each-method)
- [The parts that are exact for every model](#the-parts-that-are-exact-for-every-model)
- [The adjustment: values that add up](#the-adjustment-values-that-add-up)
- [The pair index](#the-pair-index)
- [The verdict](#the-verdict)
- [What the checks cannot do](#what-the-checks-cannot-do)
- [For mathematical readers](#for-mathematical-readers)

## Three words first

- **Background** (also *reference rows*): rows of your data, usually from the training set. A
  feature that is "absent" takes its values from these rows; the **baseline** is the model's
  average prediction over them. At most 100 rows are used by default (`max_background`).
- **Coalition**: a set of features that keep the values of the row being explained; all other
  features take the values of one background row at a time, together as they occur in that row and
  independently of the features in the coalition (marginal, also called interventional, imputation). The model's average over the background rows
  is the *value* of the coalition. One coalition costs one prediction per background row.
- **Explained output**: the model's output on the chosen scale (probability, log-odds, raw score,
  regression prediction), averaged over the background rows as above. Every guarantee is about this
  function, not about "the model" in general: the same model can be inside a class on its raw score
  and outside it on the probability scale.

A Shapley value of a feature is its average contribution when it joins a coalition, averaged over
all coalitions in a specific way. Computing it from scratch needs all 2^n coalitions of n features.
`shapcub` evaluates a fixed, much smaller set of coalitions and combines their values with fixed
weights. Whether that gives the Shapley values depends on how the features of the explained output
interact, which is what the labels say.

## The guarantee labels

| label | what it means |
|---|---|
| `exact for every model` | Holds whatever the model is, up to floating-point rounding. Used for quantities read directly from coalition values, and for all quantities when every coalition was evaluated. |
| `exact if interaction order <= k` | Equal to the Shapley quantity, up to rounding, whenever no group of k+1 or more features interacts in the explained output. Otherwise approximate, with **no error bound**. The library cannot check that your model is in this class. |
| `random estimate; exact if interaction order <= 2` | Permutation sampling: a random estimate with an estimated standard error and no error bound. When no group of 3 or more features interacts, every run is exact (each antithetic pair of orders is). |
| `estimate, no guarantee` | An estimate without a stated class. |
| `interval over rows (sampling of the data set, not estimation error)` | Whiskers of global plots: how much the average moves with the sample of rows, not an error of the values. |
| `not repeatable: no guarantee` | Replaces every label of a row whose model output changed between identical inputs ([check D0](#d0-repeatability)). |

An explanation keeps the label of each of its fields in `.guarantees`. The figures print the
labels and the verdict in their notes when they are created (also in `fig.notes`); the figure itself
is clean by default and draws them only with `annotations=True` (see
[Where did the guarantee words go?](reading_the_figures.md#where-did-the-guarantee-words-go)). Here is the hybrid rule (the
default when there are too many features to evaluate every coalition; see
[choosing a method](choosing_a_method.md)) on a gradient-boosting regressor with trees of depth 6,
forced with `method="hybrid"` on its 10 features:

```python
deep = GradientBoostingRegressor(max_depth=6, n_estimators=50, random_state=0).fit(X, y)
expl = shapcub.explain(deep, x, background, method="hybrid")
for field, label in expl.guarantees.items():
    print(f"{field:<16} {label}")
```

```text
ShapcubWarning: WARNING: interactions of 5 or more features detected; the values are approximate.
prediction       exact for every model
baseline         exact for every model
efficiency_gap   exact for every model
values           exact if interaction order <= 4
raw_values       exact if interaction order <= 4
alone            exact for every model
full_context     exact for every model
pairs_part       exact for every model
higher_part      exact if interaction order <= 4
pair_absent      exact for every model
pair_present     exact for every model
pair_index       exact if interaction order <= 3
pair_index_raw   exact if interaction order <= 3
```

Read it as follows. The prediction, the baseline, and the parts named `alone`, `full_context`,
`pairs_part`, `pair_absent` and `pair_present` hold for every model. The values (and the
`higher_part`, which carries their error, see [below](#the-parts-that-are-exact-for-every-model))
hold if no group of 5 or more features interacts. The pair indices have a smaller class: order 3.
The warning printed above says that the checks found larger groups here, so for this model the
values are approximate. A label never says that your model is in its class.

## Interaction order

**In plain words.** A model has *interaction order* k if its output can be written as a sum of
terms, each of which depends on at most k features jointly, and k is the smallest such number. A
linear model has order 1. `3·x0·x1 + x2` has order 2: features 0 and 1 act jointly, feature 2 acts
alone. A sum of decision trees of depth d, on its raw output (the sum of leaf values, before any
link function such as the logistic), has order at most d: each leaf is reached through at most d
tests, so each leaf value depends on at most d features jointly. The background averaging used by
`shapcub` does not raise the order.

**The two-feature example.** For `3·x0·x1 + x2`, the end-layer rule H(1,1), labelled `exact if
interaction order <= 2`, reads 14 coalitions of 6 features instead of 64:

```python
rng = np.random.default_rng(0)
Z = rng.normal(size=(101, 6))                          # synthetic data, 6 features

def f(rows):                                           # any function of a batch of rows
    return 3 * rows[:, 0] * rows[:, 1] + rows[:, 2]    # only features 0 and 1 act jointly

h11 = shapcub.explain(f, Z[0], Z[1:], method="H(1,1)")  # 14 coalitions
full = shapcub.explain(f, Z[0], Z[1:], goal="exact")    # all 2^6 = 64 coalitions
print(h11.guarantees["values"])
print("coalitions:", h11.n_evaluations, "vs", full.n_evaluations)
print("largest difference:", np.abs(h11.values - full.values).max())
```

```text
exact if interaction order <= 2
coalitions: 14 vs 64
largest difference: 6.938893903907228e-18
```

The values agree with those from all 64 coalitions up to rounding, as the label promises for a
model of order 2.

**The tree-depth example.** A gradient-boosting regressor with trees of depth 3 has order at most 3
on its prediction; with depth 6 it can have order up to 6. The rule H(2,1) is labelled `exact if
interaction order <= 3`:

```python
for depth in (3, 6):
    model = GradientBoostingRegressor(max_depth=depth, n_estimators=50, random_state=0).fit(X, y)
    h21 = shapcub.explain(model, x, background, method="H(2,1)")  # exact if order <= 3
    full = shapcub.explain(model, x, background, goal="exact")    # all 1,024 coalitions
    print(f"depth {depth}: largest difference {np.abs(h21.values - full.values).max():.1e}")
    print("  ", h21.verdict.headline)
```

```text
depth 3: largest difference 2.8e-14
   No warning: no check detected interactions outside the exactness class of the end-layer rule H(2,1) (exact if interaction order <= 3). This does not prove the values exact.
ShapcubWarning: WARNING: interactions of 4 or more features detected; the values are approximate.
depth 6: largest difference 9.6e-01
   WARNING: interactions of 4 or more features detected; the values are approximate.
```

With depth 3 the values agree with all 1,024 coalitions up to rounding. With depth 6 they do not,
and the verdict warns. The warning is how you learn that this output is outside the class; nothing
in the label itself would tell you.

**Precisely.** For a set function v on the subsets of the n features (here: v(S) = the explained
output with the features of S taken from the row and the others from the background), the
*Harsanyi dividend* of a set T is m(T) = Σ_{S⊆T} (−1)^{|T|−|S|} v(S): the part of v that only all
features of T together create. The *interaction order* is the largest |T| with m(T) ≠ 0. "Class k"
is the set of all v of order at most k. The Shapley value is φ_i = Σ_{T∋i} m(T)/|T|. Applying a
non-linear link (for example turning log-odds into a probability) generally creates dividends of
every size: the probability of a depth-3 boosted classifier is usually not in class 3, its log-odds
are.

## The exactness class of each method

| method (as printed) | coalitions read | values | pair index |
|---|---|---|---|
| all coalitions (`goal="exact"`) | all 2^n | exact for every model (up to rounding) | exact for every model |
| hybrid rule | sizes ≤ 2 and ≥ n−2, plus the rows of one orthogonal array of strength 5 | exact if interaction order <= 4 | exact if interaction order <= 3 |
| end-layer rule H(2,2) | sizes ≤ 2 and ≥ n−2 | exact if interaction order <= 4 | exact if interaction order <= 3 |
| end-layer rule H(2,1) | sizes ≤ 2 and ≥ n−1 | exact if interaction order <= 3 | none |
| end-layer rule H(1,2) | sizes ≤ 1 and ≥ n−2 | exact if interaction order <= 3 | none |
| end-layer rule H(1,1) | sizes ≤ 1 and ≥ n−1 | exact if interaction order <= 2 | none |
| antithetic permutation sampling | random | random estimate; exact if interaction order <= 2 | none |

H(a,b) reads all coalitions with at most a features present or at most b features absent. The
orthogonal array of the hybrid rule is a list of coalitions in which every set of 5 features shows
each of its 2^5 present/absent patterns equally often. Two small-n details: with 5 or fewer
features the hybrid reads every coalition, and at 7 and 8 features the shipped arrays happen to
have a higher strength, so the hybrid's class is larger there (orders 5 and 6). The labels state the class that
holds for every n. The cost of each method in coalitions is in
[choosing a method](choosing_a_method.md#what-each-method-costs).

## The parts that are exact for every model

Each value is split into three parts, shown in the bars and the table:

- **on its own** (`alone`): the value of the feature alone minus the baseline, v({i}) − v(∅).
- **in pairs** (`pairs_part`): half the sum of the feature's pair interactions with all other
  features absent, ½ Σ_j [v({i,j}) − v({i}) − v({j}) + v(∅)].
- **in groups of 3+** (`higher_part`): the remainder, value − alone − pairs.

The first two, the effect in full context (`full_context` = v(N) − v(N without i)), and the two
**pair ends** (`pair_absent`: the interaction of a pair with all other features absent;
`pair_present`: with all others present) are read directly from coalitions of size ≤ 2 and ≥ n−2.
Every method that reads those coalitions gives them exactly, for every model. The remainder is
where all of the error goes: whatever the error of a value, its `higher_part` has the same error.
Compare with all coalitions on the depth-6 model:

```python
full = shapcub.explain(deep, x, background, goal="exact")
for part in ("alone", "full_context", "pairs_part", "pair_absent", "pair_present", "values", "higher_part"):
    diff = np.abs(getattr(expl, part) - getattr(full, part)).max()
    print(f"{part:<13} largest difference from all coalitions: {diff:.1e}")
```

```text
alone         largest difference from all coalitions: 0.0e+00
full_context  largest difference from all coalitions: 0.0e+00
pairs_part    largest difference from all coalitions: 0.0e+00
pair_absent   largest difference from all coalitions: 0.0e+00
pair_present  largest difference from all coalitions: 0.0e+00
values        largest difference from all coalitions: 9.7e-03
higher_part   largest difference from all coalitions: 9.7e-03
```

The four exact-for-every-model parts agree to the last bit; the values and the remainder differ by
the same amount. The local figure draws this split (from
[`examples/adult_census.py`](../examples/adult_census.py), a gradient-boosting classifier explained
on the probability scale):

![Bars split into on its own, in pairs, and groups of 3+, above a ledger of pair interactions](../examples/adult_census/local_composite.png)

*What to read.* The thick bars are the values, coral when a feature raises the probability and
indigo when it lowers it. Under each, three thin lanes in shades of the same colours: the effect on
its own (solid), the share of pair interactions (lighter), and the remainder from groups of 3 or
more (lightest, hatched); each lane takes the colour of its own direction. The lower panel shows,
for the largest pairs, the interaction with all other features absent (open circle) and present
(filled circle), and the pair index (ink tick). *What not to conclude.* This explanation was warned
(interactions of 5 or more features), but the figure, drawn clean by default, does not say so: the
guarantees and the warning are in the notes printed with it (`fig.notes`), and in the figure only
with `annotations=True`. The notes call "on its own", "+ in pairs" and the circles "exact for every
model"; that does not extend to the thick bars or the ticks. A small hatched lane does not show that
the value is accurate: the remainder is part of the explanation, not a measure of its error.

## The adjustment: values that add up

The true Shapley values add up to the prediction minus the baseline. A rule outside its class
generally does not; the difference is the **gap** (`efficiency_gap`). By default (`adjust=True`)
`shapcub` subtracts the same share, gap / n, from every value so that the values add up; the rule's
own output stays in `raw_values`. On the depth-6 model:

```python
gap = expl.efficiency_gap                      # sum of raw values - (prediction - baseline)
print(f"gap {gap:+.4f}; each value moved by {-gap / len(expl.values):+.5f}")
print(np.round(expl.values - expl.raw_values, 5))
print(f"values add up to the difference: {expl.values.sum():.4f} = {expl.difference:.4f}")
```

```text
gap -0.0093; each value moved by +0.00093
[0.00093 0.00093 0.00093 0.00093 0.00093 0.00093 0.00093 0.00093 0.00093
 0.00093]
values add up to the difference: 34.9964 = 34.9964
```

What the adjustment does and does not do:

- It never increases the sum of squared errors over the features: it is the orthogonal projection
  onto the values that add up, and the true values add up. A single value can still move away
  from its true value.
- Every feature receives the same share, including a feature the model ignores. That is one reason
  why a feature the model ignores can get a small non-zero value ([note I1](#notes-i1-to-i6)).
- It does not touch `alone`, `pairs_part` or the pair ends. Pass `adjust=False` to get the raw
  values as `values`.
- Inside the method's class the gap is zero up to rounding, so the adjustment changes nothing.

## The pair index

`expl.pair_index[i, j]` estimates the **pairwise Shapley interaction index** I_ij: the average
interaction of features i and j, averaged over the other features in the same way as the Shapley
value averages contributions. The library computes it from the same coalitions (no extra model
call) for the hybrid rule and the end-layer rules H(a,b) with a, b ≥ 2, and from all coalitions
with `goal="exact"`. Its class is
order 3, one less than the values of these two rules: for n ≥ 6, no linear formula on the
coalitions of H(2,2) gives the index exactly for every model of order 4, and adding the midpoint of
an array of strength exactly 5 (the Simpson estimate below) does not reach order 4 either.

The estimate starts from the two pair ends (with others absent and present) and, with the hybrid,
from a midpoint read off the orthogonal array; it is then corrected so that each row adds up to the
feature's full-context effect minus its effect alone, an identity that holds for every model:

```python
print(expl.to_pandas("pairs", top=4).round(3).to_string())
row_sums = expl.pair_index.sum(axis=1)         # the diagonal is 0
print("rows add up to full context - alone:", np.abs(row_sums - expl.interaction_total).max())
```

```text
           absent  present   index  index_trapezoid  index_simpson
bmi × s5  -29.507  -41.975 -33.841          -35.741        -33.838
bmi × bp   23.948   13.286  21.306           18.617         21.306
age × bmi  -9.413   -9.825  -9.007           -9.619         -9.020
bmi × s6   -4.058  -12.601  -8.731           -8.330         -8.733
rows add up to full context - alone: 7.105427357601002e-15
```

`absent` and `present` are the pair ends (exact for every model). `index_trapezoid` is their
average; `index_simpson` adds the array midpoint; `index` is the Simpson estimate after the row-sum
correction (all three exact if interaction order <= 3). The row-sum identity holds up to rounding. Two cautions. Outside order 3
the index of a feature the model ignores can be non-zero; `pair_index_raw["trapezoid"]`, the
average of the two pair ends, gives such a feature zero for every model. And the share of the
"groups of 3+" part says nothing about whether the index is in its class.

`expl.to_shap_interactions()` returns the matrix in the layout of shap's `shap_interaction_values`
(see the [FAQ](faq.md#how-do-i-get-interaction-values-like-shap_interaction_values)).

## The verdict

Every explanation runs a set of checks on the coalition values it already has (no extra model
call) and prints the result as its **verdict**: `print(expl.verdict)`. The verdict has a status
(`no_warning`, `warning` or `fallback`), a headline, a remedy when one applies, one line starting
with `!` per check that fired (D0 to D6), and one line starting with `i` per note (I1 to I6). Notes
never change the status. **The checks can only warn.** No warning never proves the values exact;
see [What the checks cannot do](#what-the-checks-cannot-do).

Thresholds: D0 to D3 compare a statistic with a rounding level estimated from the model's output
type and size; D4 to D6 compare a ratio with a fixed level. All thresholds are heuristics.

### Headlines without a warning

For a rule (here H(1,1) on the two-feature model):

```text
No warning: no check detected interactions outside the exactness class of the end-layer rule
H(1,1) (exact if interaction order <= 2). This does not prove the values exact.
```

For all coalitions (here the depth-6 model with `goal="exact"`):

```text
No warning: all 1,024 coalitions were evaluated, so the values are exact up to rounding.
```

For permutation sampling (here a depth-4 model with `method="permutation", budget=400`):

```text
Sampling estimate: no error bound; estimated standard error up to 0.33 (from 37 pairs of
orders).
```

The rule headline says that no check fired, and says explicitly that this is not a proof. The
all-coalitions headline is a statement about the method and holds for every model. The sampling
headline reports an estimated standard error, not a bound.

### D0 repeatability

```python
noise = np.random.default_rng(1)

def noisy_model(rows):                         # like dropout left on at prediction time
    return f(rows) + 0.01 * noise.normal(size=len(rows))

print(shapcub.explain(noisy_model, Z[0], Z[1:51]).verdict)
```

```text
ShapcubWarning: WARNING: the model's output is not repeatable; these values are unreliable.
WARNING: the model's output is not repeatable; these values are unreliable.
Remedy: make the model's output repeatable (fix its random seed), or pass noisy=True.
  ! The model returned different outputs for the same input (50 copies of the instance spread
    by 0.046). The rules and their checks assume a deterministic output and cannot tell noise
    from interactions; use noisy=True.
```

- **Detected:** the full coalition is the row itself, repeated once per background row; their
  predictions differed by more than rounding. The model gives different answers for the same input.
- **Not proved:** nothing about the size of the noise in the values. Every guarantee label of the
  row becomes `not repeatable: no guarantee`, and notes I1 and I2 are dropped.
- **What to do:** make the output repeatable (fix the random seed, switch dropout off, call the
  model in evaluation mode). If the noise is part of the model, pass `noisy=True`: D0 still fires
  and the labels still read "no guarantee", but the headline then gives the sampling estimate's
  standard error and no remedy (see [choosing a method](choosing_a_method.md#noisytrue)).

### D1 efficiency, D2 nested rules, D3 pairs

The depth-6 regressor with the hybrid rule fires all three:

```text
WARNING: interactions of 5 or more features detected; the values are approximate.
Remedy: goal="exact" (1,024 coalitions, 102,400 predictions; exact for every model).
  ! The values did not add up to the prediction minus the baseline before adjustment (gap
    −0.0093, 0.018% of the sum of their absolute values). A gap above the rounding level
    assumed for this model (1.5e-12) means that groups of 5 or more features interact in the
    explained output (this model, output scale and background), outside the exactness class of
    the hybrid rule, or that the model output is not deterministic. The size of the gap is not
    an error bound.
  ! Two rules computed from the same model calls disagree: the hybrid rule and H(2,2) differ by
    up to 0.12 (age), 0.79% of the largest value. Above the rounding level this means groups of
    5 or more interacting features.
  ! The pair checks exceed the rounding level (largest row-sum defect 8.3, bp; largest midpoint
    defect 4.5, bp × s5): groups of 4 or more features interact and the pairwise interaction
    indices are estimates without guarantee.
  i A feature the model ignores need not get zero here: the adjustment gives every feature the
    share +0.00093 of the gap, and outside the exactness class the array midpoint and the
    row-sum correction of the pair indices also leak. Small values and small pair indices are
    not evidence that a feature matters; "alone", "pairs" and pair_index_raw["trapezoid"] give
    zero to such a feature for every model.
  i "alone", "pairs" and the pair values with all other features absent or present are exact
    for every model; the approximation is entirely in "3+ groups", the values and the indices.
```

- **D1 (efficiency) detected:** the raw values did not add up to prediction minus baseline. Inside
  the class they always do, so a gap above rounding shows that the explained output is outside the
  class (or not deterministic). **Not proved:** the size of the error; the gap is not an error bound
  and can be zero while values are wrong. **To do:** use the remedy (all coalitions when n ≤ 20,
  otherwise a cross-check with `method="permutation"`), or a scale that is closer to additive (for
  a classifier, `output="log_odds"`).
- **D2 (nested rules) detected:** the hybrid rule and H(2,2), computed from the same coalitions,
  disagree. Both are exact if interaction order <= 4, so a disagreement above rounding shows groups
  of 5 or more. **Not proved:** which of the two is closer, or how close either is. **To do:** as
  D1.
- **D3 (pairs) detected:** two identities that hold for order 3 failed. The pair indices are then
  estimates without guarantee; the values may still be in their class (see the next example).
  **Not proved:** anything about the values. **To do:** read pair indices as rough; the pair ends
  (`absent`, `present`) remain exact for every model.

When only D3 fires the headline says so; here, the hybrid on trees of depth 4:

```python
print(shapcub.explain(model4, x, background, method="hybrid").verdict)   # depth-4 trees
```

```text
ShapcubWarning: WARNING: interactions of 4 or more features detected; the pair indices are approximate. No check concerns the values (exact if interaction order <= 4; this is not confirmed).
WARNING: interactions of 4 or more features detected; the pair indices are approximate. No
check concerns the values (exact if interaction order <= 4; this is not confirmed).
  ! The pair checks exceed the rounding level (largest row-sum defect 2.3, bp; largest midpoint
    defect 1.2, sex × bmi): groups of 4 or more features interact and the pairwise interaction
    indices are estimates without guarantee.
  i A feature the model ignores need not get zero here: outside the exactness class the array
    midpoint and the row-sum correction of the pair indices leak. Small values and small pair
    indices are not evidence that a feature matters; "alone", "pairs" and
    pair_index_raw["trapezoid"] give zero to such a feature for every model.
  i "alone", "pairs" and the pair values with all other features absent or present are exact
    for every model; the approximation is entirely in "3+ groups", the values and the indices.
```

Trees of depth 4 have order at most 4: the values are in the hybrid's class, the pair indices
(class 3) are not. The headline says that no check concerns the values.

### D4 threshold-like

A model that is 1 when 5 or more of 9 features are present and 0 otherwise: only large groups
interact.

```python
game = threshold_game(12, 5, members=range(9))  # 1 when 5 or more of features 0..8 are present
step = shapcub.explain_game(game, 12, method="hybrid")
print(step.verdict)
print("values:", np.round(step.values, 3))
print("true:  ", np.round(exact_shapley_bruteforce(game, 12), 3))
```

```text
ShapcubWarning: WARNING: the explained output behaves like a threshold; the values are unreliable.
WARNING: the explained output behaves like a threshold; the values are unreliable.
Remedy: goal="exact" (4,096 coalitions, 4,096 predictions; exact for every model).
  ! The values did not add up to the prediction minus the baseline before adjustment (gap
    +0.37, 27% of the sum of their absolute values). A gap above the rounding level assumed for
    this model (7.2e-15) means that groups of 5 or more features interact in the explained
    output (this model, output scale and background), outside the exactness class of the hybrid
    rule, or that the model output is not deterministic. The size of the gap is not an error
    bound.
  ! Two rules computed from the same model calls disagree: the hybrid rule and H(2,2) differ by
    up to 0.16 (x1), 100% of the largest value. Above the rounding level this means groups of 5
    or more interacting features.
  ! The explained output behaves like a threshold: the coalitions with few features present or
    absent account for almost none of the change from the baseline (0%). Rules of this kind can
    return near-zero values for every feature in such models; see expl.plot.context() and use
    goal="exact" (4,096 coalitions, exact for every model), or method="permutation" with a
    large budget.
  i A feature the model ignores need not get zero here: the adjustment gives every feature the
    share −0.031 of the gap, and outside the exactness class the array midpoint and the row-sum
    correction of the pair indices also leak. Small values and small pair indices are not
    evidence that a feature matters; "alone", "pairs" and pair_index_raw["trapezoid"] give zero
    to such a feature for every model.
values: [ 0.094  0.128  0.128  0.094  0.094  0.128  0.128  0.128  0.128 -0.039
 -0.006 -0.006]
true:   [0.111 0.111 0.111 0.111 0.111 0.111 0.111 0.111 0.111 0.    0.    0.   ]
```

- **Detected:** almost none of the change from the baseline is visible in the coalitions with few
  features present or few absent (the statistic in brackets), while D1 or D2 also fired. This is
  the signature of a hard threshold on many features, a single deep tree, or a probability that
  jumps from 0 to 1. The status is `fallback`, and the headline calls the values unreliable.
- **Not proved:** that the values are near zero or far from the truth; in this example they are
  not zero, but features with the same role get different values and features the model ignores
  get non-zero values. The check can also miss threshold-like models.
- **What to do:** do not read these values. Look at `expl.plot.context()`, and use all coalitions
  (`goal="exact"`) when n ≤ 20, as the remedy says; otherwise `method="permutation"` with a large
  budget.

### D5 sampling error

Permutation sampling only. The first verdict is a sampling run on a game with a group of 6 features;
the second has too few samples to estimate the error:

```python
game6 = DividendGame(10, [range(6), (0, 1)], [1.0, 0.5])  # a group of 6 and a pair
print(shapcub.explain_game(game6, 10, method="permutation", budget=200).verdict)
print()
print(shapcub.explain(deep, x, background, method="permutation", budget=60).verdict)
```

```text
ShapcubWarning: WARNING: large sampling error; increase the budget.
WARNING: large sampling error; increase the budget.
  ! The sampling error is large: the standard error reaches 16% of the largest value. Increase
    the budget.

ShapcubWarning: WARNING: too few samples to estimate the sampling error; increase the budget.
WARNING: too few samples to estimate the sampling error; increase the budget.
  ! Too few samples (2 pairs of orders) to estimate the sampling error; pass a larger budget.
```

- **Detected:** the estimated standard error is above 10% of the largest value, or there were
  fewer than 10 pairs of orders to estimate it from.
- **Not proved:** a small standard error is itself an estimate; it is not a bound.
- **What to do:** a larger `budget=`.

### D6 far outside the class

H(2,2) on a function in which one group of 10 features acts jointly:

```python
game = DividendGame(12, [range(10)], [1.0])    # one group of 10 features acting jointly
print(shapcub.explain_game(game, 12, method="H(2,2)").verdict)
```

```text
ShapcubWarning: WARNING: interactions of 5 or more features detected; the values are approximate.
WARNING: interactions of 5 or more features detected; the values are approximate.
Remedy: goal="exact" (4,096 coalitions, 4,096 predictions; exact for every model).
  ! The values did not add up to the prediction minus the baseline before adjustment (gap −3.5,
    140% of the sum of their absolute values). A gap above the rounding level assumed for this
    model (1.5e-14) means that groups of 5 or more features interact in the explained output
    (this model, output scale and background), outside the exactness class of the end-layer
    rule H(2,2), or that the model output is not deterministic. The size of the gap is not an
    error bound.
  ! The pair checks exceed the rounding level (largest row-sum defect 3.5, x0): groups of 4 or
    more features interact and the pairwise interaction indices are estimates without
    guarantee.
  ! Before adjustment the values missed the prediction minus the baseline by 140% of their
    total absolute size. The end-layer rule H(2,2) is far outside its exactness class on this
    model; treat the values as unreliable and use goal="exact" (exact for every model).
  i A feature the model ignores need not get zero here: the adjustment gives every feature the
    share +0.29 of the gap, and outside the exactness class the row-sum correction of the pair
    indices also leaks. Small values and small pair indices are not evidence that a feature
    matters; "alone", "pairs" and pair_index_raw["trapezoid"] give zero to such a feature for
    every model.
  i "alone", "pairs" and the pair values with all other features absent or present are exact
    for every model; the approximation is entirely in "3+ groups", the values and the indices.
```

- **Detected:** the gap is at least half of the larger of |prediction − baseline| and the sum of
  the absolute raw values. Fires only with D1.
- **Not proved:** a smaller gap is no evidence of accuracy.
- **What to do:** treat the values as unreliable; with n ≤ 20 use all coalitions
  (`goal="exact"`), otherwise a larger budget (the hybrid rule) or `method="permutation"`.

### Notes I1 to I6

**I1 null features** and **I2 exact parts** appear with D1, D2 or D3 (see the D1 example above).
I1: a feature the model ignores need not get zero, because the adjustment gives every feature the
same share of the gap and, outside the class, the array midpoint and the row-sum correction of the
pair indices also leak. Small values are therefore not evidence that a feature matters; `alone`,
`pairs_part` and `pair_index_raw["trapezoid"]` give such a feature zero for every model. I2
restates which parts are exact for every model and that the approximation is entirely in "3+
groups", the values and the indices.

**I3 benchmark context** is shown only by `.verdict.long()` for the hybrid rule:

```text
WARNING: interactions of 5 or more features detected; the values are approximate.
Remedy: goal="exact" (1,024 coalitions, 102,400 predictions; exact for every model).
  ! The values did not add up to the prediction minus the baseline before adjustment (gap
    −0.0093, 0.018% of the sum of their absolute values). A gap above the rounding level
    assumed for this model (1.5e-12) means that groups of 5 or more features interact in the
    explained output (this model, output scale and background), outside the exactness class of
    the hybrid rule, or that the model output is not deterministic. The size of the gap is not
    an error bound.
  ! Two rules computed from the same model calls disagree: the hybrid rule and H(2,2) differ by
    up to 0.12 (age), 0.79% of the largest value. Above the rounding level this means groups of
    5 or more interacting features.
  ! The pair checks exceed the rounding level (largest row-sum defect 8.3, bp; largest midpoint
    defect 4.5, bp × s5): groups of 4 or more features interact and the pairwise interaction
    indices are estimates without guarantee.
  i A feature the model ignores need not get zero here: the adjustment gives every feature the
    share +0.00093 of the gap, and outside the exactness class the array midpoint and the
    row-sum correction of the pair indices also leak. Small values and small pair indices are
    not evidence that a feature matters; "alone", "pairs" and pair_index_raw["trapezoid"] give
    zero to such a feature for every model.
  i "alone", "pairs" and the pair values with all other features absent or present are exact
    for every model; the approximation is entirely in "3+ groups", the values and the indices.
  i In the authors' benchmark (tabular models with 12 to 101 features) the hybrid rule had
    lower median error at its own budget than the best of 13 sampling and regression estimators
    in all 32 settings outside its exactness class; this describes those models, it is not a
    bound for this one.
```

It describes the models of the authors' benchmark; it is not a bound for yours.

**I4 rounding** appears when the model returns 32-bit or 16-bit numbers:

```python
def float32_model(rows):
    return f(rows).astype(np.float32)

print(shapcub.explain(float32_model, Z[0], Z[1:51], method="hybrid").verdict)
```

```text
No warning: no check detected interactions outside the exactness class of the hybrid rule
(exact if interaction order <= 4). This does not prove the values exact.
  i The model returns 32-bit numbers; differences below 6.0e-7 are treated as rounding.
```

Rounding inside the model cannot be undone; differences below the stated level are not reported.

**I5 dependent features** appears when two numeric background columns have a rank correlation of
0.9 or more:

```python
Zd = Z.copy()
Zd[:, 1] = Zd[:, 0] + 0.05 * rng.normal(size=len(Zd))     # feature 1 nearly equals feature 0
print(shapcub.explain(f, Zd[0], Zd[1:51]).verdict)
```

```text
No warning: all 64 coalitions were evaluated, so the values are exact up to rounding.
  i Some features are strongly dependent in the background (x0 and x1, rank correlation +1.0).
    The replaced features take the values of one background row, independently of the kept
    ones, so some coalitions combine values that rarely occur together; the values describe the
    model on such combinations too.
```

Absent features are replaced independently of the present ones, so some coalitions put together values that rarely occur
together (here a large `x0` with a small `x1`). The values then describe the model on such rows
too. This is a property of marginal imputation, not an error of the method; no option changes it.

**I6 small reference** appears with 2 to 9 background rows:

```python
print(shapcub.explain(model4, x, background.iloc[:5]).verdict)
```

```text
No warning: all 1,024 coalitions were evaluated, so the values are exact up to rounding.
  i The reference is only 5 background rows; the baseline and the values depend on this choice,
    and another reference can change the ranking.
```

I6 is printed for every model explained against background rows, a scikit-learn style estimator or a
plain Python function (not for `explain_game`). Use more background rows when the ranking matters.

## What the checks cannot do

**1. No warning is not a proof.** The checks look only at the coalitions that were evaluated. A
model can differ from a well-behaved one only on coalitions that were not evaluated, and then every
check passes. The example below is contrived for clarity: a function that is 1 on one coalition of
8 features that the hybrid does not read, and 0 everywhere else.

```python
n = 16
probe = shapcub.explain_game(lambda S: np.zeros(len(S)), n, method="hybrid")
seen, _ = probe.coalition_table()                          # the coalitions the hybrid reads
print("coalitions read:", len(seen), "of", 2 ** n)
seen = {tuple(row) for row in seen}
S0 = rng.permutation(n) < 8                                # a coalition of 8 features...
while tuple(S0) in seen:                                   # ...that the hybrid does not read
    S0 = rng.permutation(n) < 8

def spike(S):                                              # 1 on that one coalition, 0 elsewhere
    return np.all(S == S0, axis=1).astype(float)

e = shapcub.explain_game(spike, n, method="hybrid")
print(e.verdict.headline)
print("largest value returned:", np.abs(e.values).max())
print("true values:", " ".join(f"{v:+.1e}" for v in exact_shapley_bruteforce(spike, n)))
```

```text
coalitions read: 528 of 65536
No warning: no check detected interactions outside the exactness class of the hybrid rule (exact if interaction order <= 4). This does not prove the values exact.
largest value returned: 0.0
true values: -9.7e-06 +9.7e-06 +9.7e-06 -9.7e-06 +9.7e-06 +9.7e-06 -9.7e-06 +9.7e-06 +9.7e-06 -9.7e-06 +9.7e-06 +9.7e-06 -9.7e-06 -9.7e-06 -9.7e-06 -9.7e-06
```

The verdict has no warning and every value is 0; the true values are all non-zero. The same
argument applies to every method that does not evaluate all coalitions.

**2. A warning does not measure the error, and does not even prove a large one.** In the next
example one group of 5 features acts jointly. The hybrid warns (D2, D3), yet in this example its
values match the true ones up to rounding; and the gap is exactly 0, so D1 stays silent although
the function is outside the class.

```python
game = DividendGame(10, [range(5)], [1.0])     # one group of 5: outside the class of order 4
e = shapcub.explain_game(game, 10, method="hybrid")
print(e.verdict.headline)
print("fired:", [c.id for c in e.verdict.checks if c.id.startswith("D")], f"gap {e.efficiency_gap:.1e}")
print("largest error of the values:", np.abs(e.values - exact_shapley_bruteforce(game, 10)).max())
```

```text
ShapcubWarning: WARNING: interactions of 5 or more features detected; the values are approximate.
WARNING: interactions of 5 or more features detected; the values are approximate.
fired: ['D2', 'D3'] gap 0.0e+00
largest error of the values: 2.7755575615628914e-17
```

**3. The checks cannot tell noise from interactions.** A model that is not repeatable is caught by
D0 only if the identical rows of the full coalition differ; noise that depends on the batch, or
on the order of calls, can escape it.

**4. The checks say nothing about the background or the imputation.** Dependent features (I5), a
small or unrepresentative reference (I6), or another choice of reference rows all change what the
values mean, without any check firing.

**5. Nothing certifies.** No statistic of the evaluated coalitions can prove that values are exact.
If you need values that are exact for every model, evaluate all coalitions (`goal="exact"`, up to
20 features). For tree ensembles, an algorithm that reads the trees (`shap.TreeExplainer` with
`feature_perturbation="interventional"`) computes the same Shapley values without this limit.

## For mathematical readers

The statements below are those of the accompanying paper, in words, without proofs. Notation as
[above](#interaction-order): v is a game on the subsets of N = {1, …, n}, m(T) its dividends, 𝒱_t the
games of order at most t; v(∅) is not assumed to be 0. A rule is *exact on 𝒱_t* if it returns φ(v)
for every v in 𝒱_t.

**Lower bound per interaction order (Theorem "What an interaction order costs").** Let
R(n,t) = max{ Σ_{j≤⌈t/2⌉} C(n,j), 2 Σ_{j≤⌊t/2⌋} C(n−1,j) }. Every algorithm that sees the model
only through coalition values, chooses its coalitions adaptively or not, and returns the Shapley
values of all players for every game of order at most t, queries at least R(n,t) distinct
coalitions; so does a randomised algorithm with zero error, with probability one. In particular
R(n,2) = 2n, R(n,3) = C(n,2)+n+1 and R(n,4) = n²−n+2. The bound concerns exact recovery by
value-query methods (not approximate estimators, not algorithms that read a tree's structure), and
it is not attained in general.

**End-layer rules (Theorem "End-layer rules").** H(a,b) reads the coalitions with at most a
features present or at most b absent, and is exact on 𝒱_{a+b} (n > a+b). For the balanced rule
(a = ⌈t/2⌉, b = ⌊t/2⌋) its number of coalitions is R(n,t)(1+O(1/n)). For n ≥ a+b+2, no linear rule
on those coalitions is exact on 𝒱_{a+b+1}.

**Beyond the class (Theorem "Error of H(a,b) on arbitrary games").** Outside its class, H(a,b)
weights each dividend of size k > a+b by an explicit constant instead of 1/k; the error, the
efficiency gap (Σ_k k·e_{a,b}(k)·M_k, with M_k the sum of the size-k dividends), the failure on
threshold games (for a threshold q with a < q ≤ n − b: all values 0 while every true value is 1/n) and the noise amplification are given
in closed form.

**The hybrid rule (Proposition "Simpson, published and hybrid rules").** With an orthogonal array of
strength 5, the array's main-effect contrast gives the Banzhaf value of every player on games of
order at most 4. The hybrid rule
φ̂_i = 7/30·g_i(0) + 1/60·g_i'(0) + 8/15·Bz_i + 7/30·g_i(1) − 1/60·g_i'(1), where g_i(0), g_i'(0),
g_i(1), g_i'(1) come from the end layers and Bz_i from the array, is exact on 𝒱_4 with at most
N_A + n² + n + 2 coalitions (N_A rows of the array). Outside 𝒱_4 its quadrature error vanishes for
dividends of sizes 5 and 6, leaving only the array's aliasing there, and grows like k/60 for large
k; the theory does not predict that it beats any other method outside its class. For n ≥ 5,
strength 5 is necessary for the shared-array Simpson rule to be exact on 𝒱_4.

**Order split and pair index (Propositions "Order split and row sums" and "Pairwise interaction
index").** For every game, φ_i = m({i}) + ½ Σ_j m({i,j}) + ρ_i, where the first two terms are read
from coalitions of size at most 2, so any estimate's remainder has exactly the estimate's error;
and Σ_{j≠i} I_ij = g_i(1) − g_i(0). The average of the two pair ends is exact on 𝒱_3 and gives 0 to
a null player; for n ≥ 6 no linear combination of the coalitions read by H(2,2) gives I_ij on 𝒱_4,
and the Simpson pair rule with a midpoint from an array of strength exactly 5 is not exact on 𝒱_4
either (it is exact on 𝒱_4 if and only if the array has strength 6).

**The checks are necessary conditions only.** A non-zero statistic proves that the game is outside
the corresponding class; the converse fails, and no statistic of the evaluated coalitions can
certify exactness (the example in [What the checks cannot do](#what-the-checks-cannot-do) is the
paper's construction). A game of order 5 can pass every check.

For orientation, the lower bounds R(n,t) for t = 2, 3, 4, the costs of H(1,1), H(2,1), H(2,2), and
of the hybrid rule as shipped, at n = 10, 30, 100:

```python
from shapcub import theory
for n in (10, 30, 100):
    print(n, [theory.lower_bound(n=n, t=t) for t in (2, 3, 4)],
          [theory.n_evaluations("hermite", n, a=a, b=b) for a, b in ((1, 1), (2, 1), (2, 2))],
          theory.n_evaluations("hybrid", n))
```

```text
10 [20, 56, 92] [22, 67, 112] 340
30 [60, 466, 872] [62, 497, 932] 2978
100 [200, 5051, 9902] [202, 5152, 10102] 42868
```
