# Frequently asked questions

Short answers for users who know shap. Details are in [What is guaranteed](guarantees.md) and
[Choosing a method](choosing_a_method.md). The snippets run in order in one Python session; every
output shown is what they printed. Setup used below:

```python
import time
import numpy as np
import shapcub
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

X, y = load_breast_cancer(return_X_y=True, as_frame=True)          # 569 rows, 30 features
model = GradientBoostingClassifier(max_depth=3, random_state=0).fit(X, y)
x, background = X.iloc[0], X.iloc[1:101]                            # 100 reference rows
```

**Contents**

1. [Why does my explanation carry a warning?](#why-does-my-explanation-carry-a-warning)
2. [Does "No warning" mean the values are exact?](#does-no-warning-mean-the-values-are-exact)
3. [Why are values different from shap's KernelExplainer?](#why-are-values-different-from-shaps-kernelexplainer)
4. [Can I use it with PyTorch, or any function?](#can-i-use-it-with-pytorch-or-any-function)
5. [It says "not repeatable"](#it-says-not-repeatable)
6. [What is the background and how many rows do I need?](#what-is-the-background-and-how-many-rows-do-i-need)
7. [Why is the probability scale harder than log-odds?](#why-is-the-probability-scale-harder-than-log-odds)
8. [How do I get interaction values like shap_interaction_values?](#how-do-i-get-interaction-values-like-shap_interaction_values)
9. [How long will it take?](#how-long-will-it-take)
10. [Why does a feature my model ignores get a non-zero value?](#why-does-a-feature-my-model-ignores-get-a-non-zero-value)
11. [How do I explain a whole data set?](#how-do-i-explain-a-whole-data-set)
12. [Can I use shap's plots?](#can-i-use-shaps-plots)
13. [How do I explain one-hot or grouped columns?](#how-do-i-explain-one-hot-or-grouped-columns)
14. [Will I get the same numbers twice?](#will-i-get-the-same-numbers-twice)
15. [Should I use it on my XGBoost or LightGBM model?](#should-i-use-it-on-my-xgboost-or-lightgbm-model)
16. [My classifier has no predict_proba (SVC, LinearSVC)](#my-classifier-has-no-predict_proba-svc-linearsvc)
17. [Error: "a reference set is needed"](#error-a-reference-set-is-needed)
18. [Error: "budget … is too small"](#error-budget--is-too-small)
19. [Error: "nsamples is shap's evaluation budget"](#error-nsamples-is-shaps-evaluation-budget)
20. [Error: "the model returns 3 classes"](#error-the-model-returns-3-classes)
21. [Error: "the model … is not fitted"](#error-the-model--is-not-fitted)

### Why does my explanation carry a warning?

The checks found that the explained output is outside the class in which the method's values are
exact, most often because groups of 5 or more features interact. On a classifier, the usual cause
is the probability scale ([question 7](#why-is-the-probability-scale-harder-than-log-odds)).
`print(expl.verdict)` says which check fired and what to do; [the verdict](guarantees.md#the-verdict)
lists every check.

```python
expl = shapcub.explain(model, x, background)                        # predicted probability
print(expl.verdict.headline)
print(shapcub.explain(model, x, background, output="log_odds").verdict.headline)
```

```text
ShapcubWarning: WARNING: interactions of 5 or more features detected; the values are approximate.
WARNING: interactions of 5 or more features detected; the values are approximate.
No warning: no check detected interactions outside the exactness class of the hybrid rule (exact if interaction order <= 4). This does not prove the values exact.
```

### Does "No warning" mean the values are exact?

No. It means that no check detected interactions outside the class; the headline says "This does
not prove the values exact". The checks only see the coalitions that were evaluated. Values are
exact for every model only when every coalition was evaluated (`goal="exact"`, up to 20 features).
See [What the checks cannot do](guarantees.md#what-the-checks-cannot-do).

### Why are values different from shap's KernelExplainer?

KernelExplainer is a random estimate, and in this shap version its default `l1_reg` keeps only 10
features. Below, both explain the same log-odds (depth-3 trees: order at most 3, inside the hybrid's
class) with the same background rows and number of coalitions:

```python
import shap

f = model.decision_function                                         # log-odds, for both libraries
ours = shapcub.explain(f, x, background)                            # hybrid, 2,978 coalitions
row = x.to_numpy()[None, :]
for l1_reg in ("num_features(10)", False):                          # the first is shap's default
    runs = []
    for seed in (0, 1):
        np.random.seed(seed)                                        # KernelExplainer's sampling
        kernel = shap.KernelExplainer(f, background)
        runs.append(kernel.shap_values(row, nsamples=ours.n_evaluations, l1_reg=l1_reg, silent=True)[0])
    print(f"l1_reg={l1_reg!r}: {np.count_nonzero(runs[0])} non-zero values; largest difference "
          f"run 0 vs run 1 {np.abs(runs[0] - runs[1]).max():.3f}, vs shapcub {np.abs(runs[0] - ours.values).max():.3f}")
print("shap", shap.__version__, "|", ours.verdict.headline)
```

```text
l1_reg='num_features(10)': 10 non-zero values; largest difference run 0 vs run 1 0.034, vs shapcub 0.487
l1_reg=False: 30 non-zero values; largest difference run 0 vs run 1 0.044, vs shapcub 0.026
shap 0.54.1 | No warning: no check detected interactions outside the exactness class of the hybrid rule (exact if interaction order <= 4). This does not prove the values exact.
```

With `l1_reg=False`, KernelExplainer differs from `shapcub` by about as much as from its own second
run. Other sources of difference: another background (`shap.kmeans` summaries), another output
scale (`link="logit"`).

### Can I use it with PyTorch, or any function?

Yes. `model` can be any function that takes a 2-D NumPy array of rows and returns one number per
row (or one column per output). A float32 output is fine; note I4 states the rounding level used.

```python
import torch

torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(30, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1)).eval()
Xs = ((X - X.mean()) / X.std()).to_numpy()                          # standardised features

def predict(rows):                                                  # (rows, 30) -> (rows,)
    with torch.no_grad():
        return net(torch.as_tensor(rows, dtype=torch.float32)).squeeze(1).numpy()

e = shapcub.explain(predict, Xs[0], Xs[1:101])
print(e.verdict.headline)
print(next(c.sentence for c in e.verdict.checks if c.id == "I4"))
```

```text
ShapcubWarning: WARNING: interactions of 5 or more features detected; the values are approximate.
WARNING: interactions of 5 or more features detected; the values are approximate.
The model returns 32-bit numbers; differences below 6.8e-7 are treated as rounding.
```

This network, with ReLU units on 30 features, interacts beyond order 4, as the warning says.

### It says "not repeatable"

The model returned different predictions for identical rows (check
[D0](guarantees.md#d0-repeatability)): typically dropout left on, or sampling at prediction time.
The rules cannot tell noise from interactions. Call the model in evaluation mode or fix its seed;
if the noise is intended, pass `noisy=True`.

```python
torch.manual_seed(0)
drop = torch.nn.Sequential(torch.nn.Linear(30, 16), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                           torch.nn.Linear(16, 1))                  # still in training mode

def predict_drop(rows):
    with torch.no_grad():
        return drop(torch.as_tensor(rows, dtype=torch.float32)).squeeze(1).numpy()

print(shapcub.explain(predict_drop, Xs[0], Xs[1:101]).verdict.headline)
drop.eval()                                                         # dropout off: repeatable
print(shapcub.explain(predict_drop, Xs[0], Xs[1:101]).verdict.headline)
```

```text
ShapcubWarning: WARNING: the model's output is not repeatable; these values are unreliable.
WARNING: the model's output is not repeatable; these values are unreliable.
ShapcubWarning: WARNING: interactions of 5 or more features detected; the values are approximate.
WARNING: interactions of 5 or more features detected; the values are approximate.
```

After `.eval()` the output is repeatable; the remaining warning is an ordinary one about
interactions.

### What is the background and how many rows do I need?

The background (reference rows) supplies the values of "absent" features; the baseline is the
model's average over it. At most `max_background=100` rows are used: larger sets are sampled
deterministically, with a note. Cost is proportional to the number of rows. Below 10 rows the
verdict of a model adds note I6 (another reference can change the ranking).

```python
ex = shapcub.Explainer(model, X)                                    # 569 rows -> 100 sampled
print(ex.plan(x).background_rows)
print(shapcub.explain(model, x, X.iloc[1:6], output="log_odds").verdict)
```

```text
ShapcubNote: background: 100 rows sampled from 569 (max_background); to choose the reference rows yourself, pass at most 100 rows or a larger max_background=
100
No warning: no check detected interactions outside the exactness class of the hybrid rule
(exact if interaction order <= 4). This does not prove the values exact.
  i The reference is only 5 background rows; the baseline and the values depend on this choice,
    and another reference can change the ranking.
```

### Why is the probability scale harder than log-odds?

A boosted classifier adds trees on the log-odds scale; trees of depth d give interaction order at
most d there. The logistic function that turns log-odds into a probability mixes all features
together and creates interactions of every order, so the probability is usually outside every
class. Use `output="log_odds"` (or `output="margin"`, the raw score) when you can; the
[first answer](#why-does-my-explanation-carry-a-warning) shows the warning disappear.

### How do I get interaction values like shap_interaction_values?

`expl.to_shap_interactions()` returns an n × n matrix in shap's layout: half the pair index off the
diagonal, and rows that add up to the values. `expl.pair_index` is the index itself and
`expl.to_pandas("pairs")` the table with both pair ends. The index is exact if interaction order
<= 3, one order less than the values; the pair ends are exact for every model.

```python
Xd, yd = load_diabetes(return_X_y=True, as_frame=True)              # 10 features
reg = GradientBoostingRegressor(max_depth=3, random_state=0).fit(Xd, yd)
e = shapcub.explain(reg, Xd.iloc[0], Xd.iloc[1:101], method="hybrid")
M = e.to_shap_interactions()                                         # (10, 10), like shap's
print(M.shape, "rows add up to the values:", np.allclose(M.sum(axis=1), e.values))
print(e.guarantees["pair_index"])
print(e.to_pandas("pairs", top=3).round(2).to_string())
```

```text
(10, 10) rows add up to the values: True
exact if interaction order <= 3
           absent  present  index  index_trapezoid  index_simpson
bmi × s3   -11.45    -7.81  -9.63            -9.63          -9.63
bmi × bp    10.08     8.69   9.39             9.39           9.39
age × sex    4.41     5.65   5.03             5.03           5.03
```

### How long will it take?

Almost all the time is spent in the model. `shapcub.plan` gives the number of predictions without
calling the model; time your model on that many rows. For a data set, `Explainer.plan(X)` gives the
total and `progress=` reports the remaining time while it runs.

```python
p = shapcub.plan(x, background, model=model)                        # no model call
rows = background.sample(p.n_predictions, replace=True, random_state=0)
t0 = time.perf_counter()
model.predict_proba(rows)                                           # as many rows as the plan needs
print(f"{p.n_predictions:,} predictions: {time.perf_counter() - t0:.1f} s of model time "
      f"on the machine that built this page")
```

```text
297,800 predictions: 0.3 s of model time on the machine that built this page
```

### Why does a feature my model ignores get a non-zero value?

Outside the method's class, the adjustment that makes the values add up gives every feature the
same share of the gap, and the hybrid's array midpoint lets other interactions leak in (note I1).
So a small value is not evidence that a feature matters. `alone`, `pairs_part` and
`pair_index_raw["trapezoid"]` give such a feature zero for every model.

```python
rng = np.random.default_rng(0)
Z = rng.normal(size=(101, 12))

def g(rows):                                                        # ignores features 8 to 11
    return np.prod(np.tanh(rows[:, :8]), axis=1)                    # 8 features act jointly

e = shapcub.explain(g, Z[0], Z[1:], method="hybrid")
print(e.verdict.headline)
print("values of the ignored features:", " ".join(f"{v:+.1e}" for v in e.values[8:]))
print("'alone' of the ignored features:", e.alone[8:])
print(f"largest value: {np.abs(e.values).max():.1e}")
```

```text
ShapcubWarning: WARNING: interactions of 5 or more features detected; the values are approximate.
WARNING: interactions of 5 or more features detected; the values are approximate.
values of the ignored features: -1.9e-05 -5.6e-05 +3.3e-05 +2.2e-05
'alone' of the ignored features: [0. 0. 0. 0.]
largest value: 6.1e-04
```

### How do I explain a whole data set?

Create an `Explainer` once and call it on the rows: one plan, one design, model calls shared across
rows. The result is an `ExplanationSet` (plots, text, `es[i]` for one row). For long runs pass
`checkpoint="folder"` to resume after an interruption.

```python
ex = shapcub.Explainer(model, background, output="log_odds")
es = ex(X.iloc[:50], progress=False)                                # one plan, shared model calls
print(es.verdict)
print(es[3].verdict.headline)
```

```text
No row was warned: no check detected interactions outside the exactness class of the hybrid
rule (exact if interaction order <= 4). This does not prove the values exact.
  rows by status: 50 without warning, 0 warning, 0 fallback
  largest gap relative to the sum of absolute values: rows 7, 27, 28, 23, 1
  i Some features are strongly dependent in the background (mean radius and mean area, rank
    correlation +1.0). The replaced features take the values of one background row,
    independently of the kept ones, so some coalitions combine values that rarely occur
    together; the values describe the model on such combinations too.
No warning: no check detected interactions outside the exactness class of the hybrid rule (exact if interaction order <= 4). This does not prove the values exact.
```

### Can I use shap's plots?

Yes: `expl.to_shap()` (and `es.to_shap()` for a data set) returns a `shap.Explanation`, so
`shap.plots.waterfall`, `shap.plots.beeswarm` and the others work. The guarantee labels and the
verdict do not travel with it: check `expl.verdict` first. The same holds for a clean shapcub
figure pasted elsewhere: keep its `fig.notes` with it, or draw it with `annotations=True`.

```python
sx = expl.to_shap()                                                 # a shap.Explanation
print(type(sx).__name__, sx.values.shape, round(float(sx.base_values), 4))
# shap.plots.waterfall(sx) draws it with shap's own plotting
```

```text
Explanation (30,) 0.3522
```

### How do I explain one-hot or grouped columns?

Pass `groups={"name": [columns]}`: each group is one player, and unlisted columns stay single
players. A group's value is the Shapley value of the game played by groups, not the sum of its
columns' values. A scikit-learn pipeline that encodes inside can be explained on its raw columns.

```python
groups = {"mean": [c for c in X.columns if c.startswith("mean")],      # 10 columns each
          "error": [c for c in X.columns if c.endswith("error")],
          "worst": [c for c in X.columns if c.startswith("worst")]}
e = shapcub.explain(model, x, background, groups=groups, output="log_odds")
print(e.feature_names, np.round(e.values, 3))
```

```text
['mean', 'error', 'worst'] [-0.391 -1.538 -3.027]
```

### Will I get the same numbers twice?

Yes. With `seed=None` (the default) the rules make no random choice, and the background sample is
drawn with a fixed seed. An integer `seed=` changes the assignment of array columns to features,
and the background sample.

```python
a = shapcub.explain(model, x, background)
b = shapcub.explain(model, x, background)
print("identical:", np.array_equal(a.values, b.values))
```

```text
ShapcubWarning: WARNING: interactions of 5 or more features detected; the values are approximate.
ShapcubWarning: WARNING: interactions of 5 or more features detected; the values are approximate.
identical: True
```

### Should I use it on my XGBoost or LightGBM model?

For the values alone, a tree-specific algorithm is the better choice: `shap.TreeExplainer(model,
background, feature_perturbation="interventional")` computes the same Shapley values faster (see
[When to use something else](choosing_a_method.md#when-to-use-something-else)). The plan prints a
note when the model looks like a tree ensemble. `shapcub` adds the split into parts and the pair
ends; use `output="margin"` there.

### My classifier has no predict_proba (SVC, LinearSVC)

With `output="auto"` (the default), a classifier without `predict_proba` but with
`decision_function`, such as `LinearSVC` or `SVC()`, is explained through its `decision_function`
score (the same as `output="margin"`; the echo says "raw score (margin)"). Its `predict` would give
the predicted class label coded as a number: a threshold-like step function, which the rules do not
handle well. Pass `output="predict"` only if that label is really what you want explained:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

svm = make_pipeline(StandardScaler(), LinearSVC()).fit(X, y)       # no predict_proba
for output in ("auto", "predict"):
    e = shapcub.explain(svm, x, background, output=output)
    print(f"output={output!r}: explains {e.output_label!r}; prediction {e.prediction:.3f}")
    print("   ", e.verdict.headline)
```

```text
output='auto': explains "raw score (margin) of class '1'"; prediction -10.827
    No warning: no check detected interactions outside the exactness class of the hybrid rule (exact if interaction order <= 4). This does not prove the values exact.
ShapcubWarning: WARNING: interactions of 5 or more features detected; the values are approximate.
output='predict': explains 'prediction'; prediction 0.000
    WARNING: interactions of 5 or more features detected; the values are approximate.
```

A linear SVM is additive in its margin (interaction order 1), so on that scale no check fires.

### Error: "a reference set is needed"

One row cannot be explained without reference rows. Pass rows of your training data:

```python
try:
    shapcub.explain(model, x)
except ValueError as err:
    print(f"{type(err).__name__}: {err}")
```

```text
ValueError: a reference set is needed: pass background=<rows of the training data>, for example background=X_train; at most 100 rows are used (max_background)
```

### Error: "budget … is too small"

The cheapest method, H(1,1), needs 2n + 2 coalitions. Raise the budget or omit it:

```python
try:
    shapcub.explain(model, x, background, budget=40)
except ValueError as err:                                           # BudgetError is a ValueError
    print(f"{type(err).__name__}: {err}")
```

```text
BudgetError: budget 40 is too small: every method needs at least 62 coalitions for 30 features; pass budget >= 62, or omit budget to let shapcub choose
```

### Error: "nsamples is shap's evaluation budget"

Options from shap or shapiq raise a `TypeError` that names the `shapcub` equivalent:

```python
for kw in ({"nsamples": 500}, {"max_evals": 500}, {"link": "logit"}):
    try:
        shapcub.explain(model, x, background, **kw)
    except TypeError as err:
        print(f"{type(err).__name__}: {err}")
```

```text
TypeError: nsamples is shap's evaluation budget; here it is budget= (coalitions per explained row).
TypeError: max_evals is shap's evaluation budget; here it is budget= (coalitions per explained row).
TypeError: link: use output='log_odds' or output='proba' (the probability).
```

The probability scale is spelled `output="proba"` (the default for a classifier with
`predict_proba`).

### Error: "the model returns 3 classes"

A multi-class model needs `target=`: a class label, or `"all"` for one explanation per class from
the same model calls. On `output="log_odds"`, a multi-class model is explained on log p_k minus
the mean of the log-probabilities over classes.

```python
Xw, yw = load_wine(return_X_y=True, as_frame=True)                  # 3 classes, 13 features
clf = LogisticRegression(max_iter=5000).fit(Xw, yw)
try:
    shapcub.explain(clf, Xw.iloc[0], Xw.iloc[1:101])
except ValueError as err:
    print(f"{type(err).__name__}: {err}")
by_class = shapcub.explain(clf, Xw.iloc[0], Xw.iloc[1:101], target="all", output="log_odds")
print({label: round(float(e.prediction), 3) for label, e in by_class.items()})
```

```text
ValueError: the model returns 3 classes [0, 1, 2]; choose one with target=0 (a class label) or target='all' (one explanation per class)
{0: 6.425, 1: -4.165, 2: -2.26}
```

### Error: "the model … is not fitted"

Fit the model first:

```python
try:
    shapcub.explain(GradientBoostingClassifier(), x, background)
except Exception as err:
    print(f"{type(err).__name__}: {err}")
```

```text
ModelError: the model GradientBoostingClassifier is not fitted: call model.fit(...) first, then explain it
```
