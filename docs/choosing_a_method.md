# Choosing a method

`shapcub` picks the method for you, before calling the model, from the number of features, the
number of background rows and the options you pass. This page explains that choice, what each
method costs, how to steer it, and when another tool is the better choice.

Terms (defined in [What is guaranteed](guarantees.md#three-words-first)): a **coalition** is the row
being explained with some features replaced by background values; one coalition costs one
**prediction** per background row. The **budget** is the number of coalitions per explained row,
the same unit as shap's `max_evals` and shapiq's `budget`.

All outputs on this page are real: they are what the code blocks print when run in order in one
Python session. The first block trains the model used throughout:

```python
import time
import numpy as np
import shapcub
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

X, y = load_breast_cancer(return_X_y=True, as_frame=True)          # 569 rows, 30 features
model = GradientBoostingClassifier(max_depth=3, random_state=0).fit(X, y)
x, background = X.iloc[0], X.iloc[1:101]                            # 100 reference rows
```

## The plan: see the choice before any model call

`shapcub.plan(x, background, model=model)` prints what `shapcub.explain(model, x, background)`
would do, without calling the model (`model=` is only used for notes about the model type and the
output scale). `Explainer(model, background).plan(X)` does the same for a data set and adds the
number of model calls and the memory of the results.

```python
print(shapcub.plan(x, background, model=model))
```

```text
shapcub plan · 30 features · background of 100 rows
  method        hybrid rule
  why           no budget given: the hybrid is exact if no group of 5 or more features
                interacts; in the authors' benchmark (tabular models with 12 to 101
                features) its median error at its own budget was lower than that of the best
                of 13 sampling and regression estimators in all 32 settings outside that
                class; this is not a bound for this model
  cost          2,978 coalitions × 100 background rows = 297,800 predictions (no model call
                yet)
  exact when    no group of 5 or more features interacts (for example tree models of depth
                <= 4 on their raw output or margin); otherwise approximate, with no error
                bound
  also gives    each feature's effect alone and in full context, the pair values with all
                other features absent and present (exact for every model); pairwise
                interaction indices (exact if interaction order <= 3); checks that can only
                warn
  alternatives  end-layer rule H(1,1): 62 (6,200 predictions); exact when no group of 3 or
                more interacts
                sampling: from 170 (17,000 predictions); random estimate with a standard
                error
  notes         This looks like a tree ensemble: tree-specific algorithms (for example
                shap.TreeExplainer with feature_perturbation="interventional") are the
                better choice.
                Probabilities add interactions of every order through the link function;
                output="log_odds" is often within the class.
  terms         coalition = the instance with some features replaced by background values;
                details and the full option table: plan.details()
```

*What to read.* `method` and `why`: the choice and its reason. `cost`: coalitions per row times
background rows. `exact when`: the guarantee of the values, in words. `also gives`: what comes
free with the same coalitions. `alternatives`: cheaper or more thorough options with their costs.
`notes`: here, that a tree-specific algorithm is the better choice for this model (see
[below](#when-to-use-something-else)), and that the probability scale is harder than log-odds.
*What not to conclude.* The benchmark sentence in `why` describes the models of that benchmark; it
is not a bound for this one. `plan.details()` adds a table of every option with its cost and the
lower bound for order 4.

## How the plan chooses

The plan goes down this list and takes the first line that applies. "Budget" is `budget=`, in
coalitions per row; "all coalitions" means 2^n for n features.

1. **One feature**: its value is the whole difference; 2 coalitions.
2. **You named a method** (`method="hybrid"`, `"H(2,2)"`, `"H(2,1)"`, `"H(1,2)"`, `"H(1,1)"`,
   `"permutation"`, `"enumeration"`): that method, never silently replaced; an error if the budget
   is below its cost.
3. **`goal="exact"`**: all coalitions (up to 20 features, otherwise an error).
4. **`noisy=True`**: permutation sampling with a standard error (all coalitions only if the budget
   covers them).
5. **Budget below 2n + 2** (the cost of H(1,1)): an error that says the minimum.
6. **Small problems: all coalitions.** Up to 20 features, all coalitions are evaluated when the
   budget covers them or, with no budget, when they cost at most `max_predictions` (1,000,000
   predictions by default) or no more than the method chosen below would. This line comes before
   `assume_order=` and `goal="rough"`: on a small problem those two options change nothing.
7. **`assume_order=k`**: the cheapest end-layer rule exact if interaction order <= k (H(1,1) for 2,
   H(2,1) for 3, H(2,2) for 4). For k ≥ 5 that rule is used only if it is cheaper than the hybrid
   rule; otherwise the plan continues, with a note.
8. **`goal="rough"`**: permutation sampling (default budget: the cost of H(2,1)).
9. **No budget, or a budget that covers it** (up to 512 features): the **hybrid rule**, exact if no
   group of 5 or more features interacts.
10. **Budget below the hybrid's cost but at least n² + n + 2**, or more than 512 features: H(2,2),
    the same class at a lower cost, without the second check of the hybrid
    ([D2](guarantees.md#d1-efficiency-d2-nested-rules-d3-pairs)).
11. **Budget at least C(n,2) + 2n + 2**: H(2,1), exact if interaction order <= 3.
12. **Budget at least 6n − 10**: permutation sampling.
13. **Otherwise**: H(1,1), exact if interaction order <= 2.

Lines 11 to 13 follow measurements of the authors' benchmark, quoted in the plan's `why` line;
they are not guarantees. The method is chosen per row: a data set never changes it.

## What each method costs

Coalitions per explained row, computed with `shapcub.plan` (no model call). "Chosen" is the
default with 100 background rows and no option; "predictions per row" is its coalitions times 100.
The lower bound is the number of coalitions below which no method that only queries the model can
be exact for every model of interaction order 4 (see
[the mathematical statements](guarantees.md#for-mathematical-readers)).

```python
print("| features | chosen (100 reference rows) | coalitions per row | predictions per row "
      "| H(1,1) | H(2,1) | H(2,2) | hybrid | all coalitions | lower bound, order 4 |")
print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for n in (4, 6, 8, 10, 12, 13, 14, 16, 20, 24, 30, 50, 64, 65, 100, 200, 512):
    p = shapcub.plan(np.zeros(n), np.zeros((100, n)))               # no model call
    cost = {m: shapcub.plan(n, method=m).n_evaluations for m in ("H(1,1)", "H(2,1)", "H(2,2)")}
    hybrid = shapcub.plan(n, method="hybrid").n_evaluations
    every = f"{2 ** n:,}" if n <= 30 else f"2^{n}"
    print(f"| {n} | {p.method} | {p.n_evaluations:,} | {p.n_predictions:,} | {cost['H(1,1)']:,} "
          f"| {cost['H(2,1)']:,} | {cost['H(2,2)']:,} | {hybrid:,} | {every} | {p.lower_bound_order4:,} |")
```

| features | chosen (100 reference rows) | coalitions per row | predictions per row | H(1,1) | H(2,1) | H(2,2) | hybrid | all coalitions | lower bound, order 4 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | enumeration | 16 | 1,600 | 10 | 16 | 16 | 16 | 16 | 14 |
| 6 | enumeration | 64 | 6,400 | 14 | 29 | 44 | 44 | 64 | 32 |
| 8 | enumeration | 256 | 25,600 | 18 | 46 | 74 | 144 | 256 | 58 |
| 10 | enumeration | 1,024 | 102,400 | 22 | 67 | 112 | 340 | 1,024 | 92 |
| 12 | enumeration | 4,096 | 409,600 | 26 | 92 | 158 | 412 | 4,096 | 134 |
| 13 | enumeration | 8,192 | 819,200 | 28 | 106 | 184 | 438 | 8,192 | 158 |
| 14 | hybrid | 466 | 46,600 | 30 | 121 | 212 | 466 | 16,384 | 184 |
| 16 | hybrid | 528 | 52,800 | 34 | 154 | 274 | 528 | 65,536 | 242 |
| 20 | hybrid | 2,468 | 246,800 | 42 | 232 | 422 | 2,468 | 1,048,576 | 382 |
| 24 | hybrid | 2,648 | 264,800 | 50 | 326 | 602 | 2,648 | 16,777,216 | 554 |
| 30 | hybrid | 2,978 | 297,800 | 62 | 497 | 932 | 2,978 | 1,073,741,824 | 872 |
| 50 | hybrid | 6,646 | 664,600 | 102 | 1,327 | 2,552 | 6,646 | 2^50 | 2,452 |
| 64 | hybrid | 8,256 | 825,600 | 130 | 2,146 | 4,162 | 8,256 | 2^64 | 4,034 |
| 65 | hybrid | 37,056 | 3,705,600 | 132 | 2,212 | 4,292 | 37,056 | 2^65 | 4,162 |
| 100 | hybrid | 42,868 | 4,286,800 | 202 | 5,152 | 10,102 | 42,868 | 2^100 | 9,902 |
| 200 | hybrid | 105,736 | 10,573,600 | 402 | 20,302 | 40,202 | 105,736 | 2^200 | 39,802 |
| 512 | hybrid | 786,944 | 78,694,400 | 1,026 | 131,842 | 262,658 | 786,944 | 2^512 | 261,634 |

*What to read.* Up to 13 features (with 100 background rows) every coalition is affordable
(`enumeration` is the internal name of "all coalitions") and the values are exact for every model. From 14 features on, the hybrid rule is the default. Its cost
jumps where the library switches to a larger orthogonal array (between 16 and 20, and between 64
and 65 features); in two ranges the plan adds a note:

```python
print(shapcub.plan(np.zeros(20), np.zeros((100, 20))).notes[0])
noted = [n for n in range(14, 130)
         if any(note.startswith("At n =") for note in shapcub.plan(np.zeros(n), np.zeros((100, n))).notes)]
print("note at n =", noted)
```

```text
At n = 20 the library's strength-5 array has 2,048 rows, so the hybrid costs 2,468 coalitions, 6.5 times the lower bound for order 4. H(2,2) (422) has the same exactness class.
note at n = [19, 20, 21, 22, 23, 24, 65, 66, 67, 68, 69, 70]
```

*What not to conclude.* Cost is not accuracy: outside its class no method in the table has an error
bound, and a cheaper method with a smaller class is not "almost exact".

## Steering the choice

### budget=

The number of coalitions per row you are willing to pay for. The plan takes the method with the
largest class that fits:

```python
for budget in (None, 1000, 600, 300, 100):
    p = shapcub.plan(x, background, budget=budget)
    print(f"budget={budget}: {p.method}, {p.n_evaluations:,} coalitions, {p.guarantee.label}")
try:
    shapcub.plan(x, background, budget=50)
except ValueError as err:                                  # BudgetError is a ValueError
    print(f"budget=50: {type(err).__name__}: {err}")
```

```text
budget=None: hybrid, 2,978 coalitions, exact if interaction order <= 4
budget=1000: hermite(2,2), 932 coalitions, exact if interaction order <= 4
budget=600: hermite(2,1), 497 coalitions, exact if interaction order <= 3
budget=300: permutation, 278 coalitions, random estimate; exact if interaction order <= 2
budget=100: hermite(1,1), 62 coalitions, exact if interaction order <= 2
budget=50: BudgetError: budget 50 is too small: every method needs at least 62 coalitions for 30 features; pass budget >= 62, or omit budget to let shapcub choose
```

The plan never evaluates more coalitions than the budget. A budget is not a target accuracy.

### goal=

`goal="exact"` evaluates all coalitions (up to 20 features). `goal="rough"` asks for permutation
sampling with a standard error:

```python
p = shapcub.plan(x, background, goal="rough")
print(f'goal="rough": {p.method}, {p.n_evaluations:,} coalitions, {p.guarantee.label}')
try:
    shapcub.plan(x, background, goal="exact")
except ValueError as err:
    print(f'goal="exact": {type(err).__name__}: {err}')
Xd, yd = load_diabetes(return_X_y=True, as_frame=True)              # 10 features
p = shapcub.plan(Xd.iloc[0], Xd.iloc[1:101], goal="exact")
print(f'goal="exact", 10 features: {p.method}, {p.n_evaluations:,} coalitions, {p.guarantee.label}')
```

```text
goal="rough": permutation, 494 coalitions, random estimate; exact if interaction order <= 2
goal="exact": ValueError: goal="exact" evaluates all 2^n coalitions and needs n <= 20; here n = 30
goal="exact", 10 features: enumeration, 1,024 coalitions, exact for every model
```

On a small problem, line 6 of [the list](#how-the-plan-chooses) comes first: the plan evaluates all
coalitions whatever `goal="rough"` or `assume_order=` says, unless you also give a budget:

```python
for kw in ({}, {"goal": "rough"}, {"assume_order": 3}, {"budget": 300}):
    p = shapcub.plan(Xd.iloc[0], Xd.iloc[1:101], **kw)
    print(f"10 features, {kw}: {p.method}, {p.n_evaluations:,} coalitions")
```

```text
10 features, {}: enumeration, 1,024 coalitions
10 features, {'goal': 'rough'}: enumeration, 1,024 coalitions
10 features, {'assume_order': 3}: enumeration, 1,024 coalitions
10 features, {'budget': 300}: hermite(2,2), 112 coalitions
```

### assume_order=

If you know the interaction order of the explained output, say so: for trees of depth 3 on their
raw score, `assume_order=3`. The plan then picks the cheapest rule that is exact for that order.
If the checks contradict the assumption, the verdict says so.

```python
for k in (2, 3, 4, 6):
    p = shapcub.plan(x, background, assume_order=k)
    print(f"assume_order={k}: {p.method}, {p.n_evaluations:,} coalitions, {p.guarantee.label}")
    for note in p.notes:
        print("   note:", note)
```

```text
assume_order=2: hermite(1,1), 62 coalitions, exact if interaction order <= 2
assume_order=3: hermite(2,1), 497 coalitions, exact if interaction order <= 3
assume_order=4: hermite(2,2), 932 coalitions, exact if interaction order <= 4
assume_order=6: hybrid, 2,978 coalitions, exact if interaction order <= 4
   note: assume_order=6: H(3,3) needs 9,052 coalitions, not fewer than the hybrid rule or all coalitions; the method was chosen as without assume_order.
```

The assumption is yours: the library cannot check it, and the checks can only warn.

### noisy=True

For a model that gives different outputs for the same input (sampling at prediction time, dropout
left on). The rules and their checks assume a deterministic output, so the plan switches to
permutation sampling with a standard error, by default with 30 pairs of orders where the budget
allows:

```python
p = shapcub.plan(x, background, noisy=True)
print(p.method, f"{p.n_evaluations:,} coalitions;", p.reason)
```

```text
permutation 1,676 coalitions; noisy=True: the checks of the rules assume a deterministic output and cannot tell noise from interactions; a sampling estimator with a standard error is used
```

The explanation of a noisy model still prints the not-repeatable warning (check
[D0](guarantees.md#d0-repeatability)) and labels every number "not repeatable: no guarantee": no
guarantee holds for a noisy output. With `noisy=True` the headline reports the sampling estimate and
its largest standard error instead of a remedy; the standard error is the number to read (it includes
the model's noise, except the noise of the prediction and the baseline, which every sample shares).

### max_background

How many background rows are used; more rows are sampled (deterministically, with a note). Cost
is proportional to it:

```python
for mb in (20, 100, None):
    ex = shapcub.Explainer(model, X, max_background=mb)
    p = ex.plan(x)
    print(f"max_background={mb}: {p.background_rows} rows, {p.n_predictions:,} predictions per row")
```

```text
ShapcubNote: background: 20 rows sampled from 569 (max_background); to choose the reference rows yourself, pass at most 20 rows or a larger max_background=
max_background=20: 20 rows, 59,560 predictions per row
ShapcubNote: background: 100 rows sampled from 569 (max_background); to choose the reference rows yourself, pass at most 100 rows or a larger max_background=
max_background=100: 100 rows, 297,800 predictions per row
max_background=None: 569 rows, 1,694,482 predictions per row
```

Fewer rows are cheaper but make the baseline and the values depend more on which rows were drawn
(note [I6](guarantees.md#notes-i1-to-i6) below 10 rows). To choose the rows yourself, pass at most
`max_background` rows as `background`.

### interactions=False

Does not change the method or the coalitions. It skips the pair tables (pair ends and pair
indices), which take memory proportional to n² per row in a data set:

```python
for inter in (True, False):
    ex = shapcub.Explainer(model, background, interactions=inter)
    p = ex.plan(X.iloc[:1000] if len(X) >= 1000 else X)
    print(f"interactions={inter}: {p.method}, {p.n_evaluations:,} coalitions per row; "
          f"results {p.result_bytes:,} bytes, pair storage {p.pair_storage!r}")
```

```text
interactions=True: hybrid, 2,978 coalitions per row; results 4,120,022 bytes, pair storage 'full'
interactions=False: hybrid, 2,978 coalitions per row; results 1,125,482 bytes, pair storage 'none'
```

### groups=

Features that belong together (a one-hot block, a family of measurements) can be explained as one
player. Fewer players are cheaper, and with few enough players every coalition is evaluated:

```python
groups = {kind: [c for c in X.columns if c.startswith(kind)] for kind in ("mean", "worst")}
p = shapcub.plan(x, background, groups=groups)          # "error" columns stay single players
print(p.n, "players;", p.method, f"{p.n_evaluations:,} coalitions")
```

```text
12 players; enumeration 4,096 coalitions
```

A group's value is the Shapley value of the game played by groups; it is not the sum of the values
its columns would get on their own.

## When to use something else

**Tree ensembles.** An algorithm that reads the trees computes the same Shapley values (with the
same background and marginal imputation) at a fraction of the cost: `shap.TreeExplainer(model,
background, feature_perturbation="interventional")`. The plan says so for models that look like
tree ensembles. In this example both agree:

```python
import shap

reg = GradientBoostingRegressor(max_depth=3, n_estimators=100, random_state=0).fit(Xd, yd)
X32 = Xd.astype("float32")          # scikit-learn trees compare feature values in float32
t0 = time.perf_counter()
tree = shap.TreeExplainer(reg, X32.iloc[1:101], feature_perturbation="interventional")
tree_values = tree.shap_values(X32.iloc[:1])[0]
t_tree = time.perf_counter() - t0
t0 = time.perf_counter()
ours = shapcub.explain(reg, Xd.iloc[0], Xd.iloc[1:101], goal="exact")    # all 1,024 coalitions
t_ours = time.perf_counter() - t0
print(f"largest difference: {np.abs(ours.values - tree_values).max():.1e}")
print(f"time on the machine that built this page: TreeExplainer {t_tree:.3f} s, shapcub {t_ours:.3f} s")
```

```text
largest difference: 2.5e-07
time on the machine that built this page: TreeExplainer 0.003 s, shapcub 0.054 s
```

(The small difference is float32 rounding: scikit-learn trees compare feature values in float32.)
`shapcub` remains useful on trees for its split into parts and its pair ends, but for the values
alone a tree-specific algorithm is the better choice.

**Noisy outputs.** Do not use the rules; use `noisy=True` (permutation sampling) or another
sampling estimator. The checks cannot tell noise from interactions.

**Threshold-like models.** A hard cut on a sum of many features, a single deep tree, or a
probability that jumps from 0 to 1 involves interactions of every order. The rules can return
unreliable values there; the checks usually warn ([D4](guarantees.md#d4-threshold-like)) but can
miss it. Use sampling, or all coalitions when n ≤ 20.

**A loose target on a small budget.** If about 10% relative error is enough, sampling and
regression estimators (the KernelSHAP family, permutation sampling) are as cheap or cheaper: in the
authors' benchmark they reached about 10% relative error with as few or fewer evaluations in 54 of
58 settings. The rules are for when you want the stated guarantee, or more accuracy than that.

**Very many features.** The hybrid rule needs an array that ships up to 512 features; beyond that
the plan uses H(2,2), whose cost grows like n²:

```python
for n in (600, 2000):
    p = shapcub.plan(np.zeros(n), np.zeros((100, n)))
    print(f"{n} features: {p.method}, {p.n_evaluations:,} coalitions, {p.n_predictions:,} predictions per row")
```

```text
600 features: hermite(2,2), 360,602 coalitions, 36,060,200 predictions per row
2000 features: hermite(2,2), 4,002,002 coalitions, 400,200,200 predictions per row
```

At that size, group features (`groups=`), or use a sampling estimator.

**What the benchmark does and does not show.** Outside its class, the hybrid rule had a lower
median error than the best of 13 sampling and regression estimators at its own budget in all 32
benchmark settings (tabular models with 12 to 101 features). That is a measured statement about
those models,
not a bound for yours, and it does not make the hybrid the best choice in general: see the cases
above.
