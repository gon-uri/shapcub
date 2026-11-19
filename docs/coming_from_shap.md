# Coming from shap or shapiq

If you already use [shap](https://shap.readthedocs.io) or [shapiq](https://shapiq.readthedocs.io),
most of shapcub will feel familiar. This page maps what you know to shapcub, shows that the two
compute the same quantity, lists what differs, and shows how to move results both ways.

Every snippet on this page runs offline on data bundled with scikit-learn. The outputs shown were
printed with shap 0.54.1, shapiq 1.8.0 and shapcub 0.2.0.

## The map

| you know | in shapcub |
|---|---|
| `shap.Explainer(model, background)(X)` | `shapcub.Explainer(model, background)(X)` → `ExplanationSet` |
| `explainer(x)` for one row | `shapcub.explain(model, x, background)` → `Explanation` |
| `KernelExplainer(...).shap_values(x, nsamples=...)`, `max_evals=` | `budget=` (distinct coalitions per row), `goal="exact"`, `goal="rough"` |
| no preview of the cost | `shapcub.plan(x, background, model=model)`: method, cost and guarantee, no model call |
| `shap.plots.waterfall(sv[i])` | `expl.plot.waterfall()` (or `es[i].plot.waterfall()`) |
| `shap.plots.bar(sv[i])` | `expl.plot.bars()` |
| `shap.plots.bar(sv)` (global) | `es.plot.importance()` |
| `shap.plots.beeswarm(sv)` | `es.plot.beeswarm()` |
| `shap.plots.scatter(sv[:, "f"], color=sv)` | `es.plot.dependence("f")` |
| `shap_interaction_values` (TreeExplainer) | `expl.pair_index`, `expl.to_shap_interactions()`, `es.plot.interactions()` |
| shapiq `InteractionValues`, index `"SII"` or `"k-SII"`, order 2 | `expl.to_shapiq(index="SII")`, `expl.to_shapiq()` (k-SII) |
| `sv.values`, `sv.base_values`, `sv.data` | `es.values`, `es.base_values` (alias of `es.baseline`), `es.data` |

A **coalition** is the explained row with some features kept and the others taken from the
background rows. Each coalition costs one prediction per background row. shap's `max_evals` and
shapiq's `budget` count in the same unit as shapcub's `budget=`.

shap's plot names also work as hints on a set:

```
AttributeError: es.plot has no 'bar'; use es.plot.importance() (reliance, shap's global bar)
```

### Reading shapcub's figures with shap's in mind

shapcub has its own style, but a shap user should be able to read it at a glance. The house-price
example of [reading_the_figures.md](reading_the_figures.md), drawn by both libraries:

<table><tr>
<td><img src="img/shap_beeswarm.png" alt="shap's beeswarm: blue to red for the feature value"></td>
<td><img src="img/global_beeswarm.png" alt="shapcub's beeswarm: a teal ramp, light to dark, for the feature value"></td>
</tr><tr><td><code>shap.plots.beeswarm(es.to_shap())</code></td><td><code>es.plot.beeswarm()</code></td></tr>
<tr>
<td><img src="img/shap_waterfall.png" alt="shap's waterfall, bottom-up, red and blue arrows"></td>
<td><img src="img/local_waterfall.png" alt="shapcub's waterfall, top-down, coral and indigo steps"></td>
</tr><tr><td><code>shap.plots.waterfall(expl.to_shap())</code></td><td><code>expl.plot.waterfall()</code></td></tr></table>

| in shap's figures | in shapcub's figures |
|---|---|
| red bar or arrow: pushes the output up; blue: pushes it down | the same convention: warm coral pushes the prediction up, cool indigo pushes it down; the zero line carries a cue in words ("← lowers the prediction ■ \| ■ raises the prediction →") |
| feature value in the beeswarm and the scatter plot: blue (low) to red (high) | feature value: a one-hue **teal** ramp, light (low) to dark (high); categories in up to five fixed colours, the rest and missing values grey |
| waterfall bottom-up, from E[f(X)] at the bottom to f(x) at the top, arrow-shaped bars | waterfall top-down, from "reference average" in the first row to "prediction" in the last, bars rounded at the end where they arrive |
| label "131 = size (m²)" | label "size (m²)  131" (name in ink, value muted) |
| one bar per feature | one thick bar per feature with three thin lanes under it: on its own, + in pairs, + in groups of 3+ (shade and hatch of the direction colour, never a new hue) |
| global bar of mean \|SHAP value\| | importance (reliance) in neutral slate, because it has no sign, with a 95% interval over rows |
| E[f(X)], f(x) in the axes | the result in the title ("Prediction 594, against an average of 398") |

Why a different ramp for the feature value: in shapcub, warm and cool (coral and indigo) always mean
direction, in every view. If the beeswarm also coloured feature values cool to warm, a warm dot could
mean "high value" in one figure and "pushes up" in the next, and in a beeswarm a reader would naturally read it as the
second. A single-hue ramp (light to dark) cannot be mistaken for a direction, reads in grey-scale
print, and is tested to stay apart from the indigo of "pushes down" under the common forms of colour
blindness.

Two more habits differ. shapcub's default figure is clean: how it was computed, what is guaranteed
and the verdict of the checks are printed as notes when the figure is created (also in `fig.notes`)
and drawn into the figure only with `annotations=True` (see
[Where did the guarantee words go?](reading_the_figures.md#where-did-the-guarantee-words-go)).
And shapcub never draws through pyplot: each view returns a `Figure`, created at 200 dpi, which a
notebook shows once, at its logical size; you do not need `show=False`.

## What is the same: the quantity

shapcub computes **interventional** Shapley values with a background: the absent features take the
values of one background row at a time, together as they occur in that row and independently of the
present features, and the output is averaged over the background rows. shap calls this
the `Independent` masker; shapcub's echo says "features replaced independently". It is what
`shap.Explainer(f, X_background)` uses for a plain function in shap 0.54:

```
10 features: ExactExplainer with masker Independent (background rows used: 100)
30 features: PermutationExplainer with masker Independent (background rows used: 100)
```

Both libraries use at most 100 background rows by default (shapcub: `max_background=100`).

Here is the agreement with shap's exact explainer on a small case: 10 features of the diabetes
data, 20 background rows, 10 explained rows, two models:

```python
import numpy as np
import shap
import shapcub
from sklearn.datasets import load_diabetes
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

X, y = load_diabetes(return_X_y=True, as_frame=True)       # 10 features, bundled with scikit-learn
background, rows = X.iloc[:20], X.iloc[400:410]

models = {
    "cubic ridge (interaction order <= 3)": make_pipeline(PolynomialFeatures(3), Ridge(alpha=1.0)),
    "RBF kernel ridge (all orders)": make_pipeline(StandardScaler(), KernelRidge(kernel="rbf", gamma=0.1)),
}
for name, model in models.items():
    model.fit(X.iloc[:300], y.iloc[:300])
    # shap's exact explainer: all 2^10 coalitions, features replaced independently from the background
    ref = shap.explainers.Exact(model.predict, shap.maskers.Independent(background, max_samples=20))(rows)
    print(f"{name}; largest |value| {np.abs(ref.values).max():.1f}")
    for method in ("auto", "hybrid"):
        es = shapcub.Explainer(model, background, method=method)(rows, progress=False)
        print(f"  shapcub {es.plan.method:<12} {es.plan.n_evaluations:>5} coalitions per row: "
              f"largest |shapcub - shap| = {np.abs(es.values - ref.values).max():.1e}, "
              f"baselines differ by {np.abs(es.baseline - ref.base_values).max():.1e}, "
              f"rows warned: {int(es.warned.sum())} of {len(es)}")
```

```
cubic ridge (interaction order <= 3); largest |value| 33.3
  shapcub enumeration   1024 coalitions per row: largest |shapcub - shap| = 2.6e-13, baselines differ by 2.8e-14, rows warned: 0 of 10
  shapcub hybrid         340 coalitions per row: largest |shapcub - shap| = 2.7e-13, baselines differ by 2.8e-14, rows warned: 0 of 10
RBF kernel ridge (all orders); largest |value| 37.7
  shapcub enumeration   1024 coalitions per row: largest |shapcub - shap| = 1.3e-13, baselines differ by 0.0e+00, rows warned: 0 of 10
ShapcubWarning: WARNING: 10 of 10 rows warned (D1: 10, D2: 10, D3: 10); their values are approximate, and so are the averages that include them. See es.verdict.
  shapcub hybrid         340 coalitions per row: largest |shapcub - shap| = 9.4e-03, baselines differ by 2.8e-14, rows warned: 10 of 10
```

How to read it:

- With 10 features and 20 background rows, shapcub's default is **enumeration** (all 1,024
  coalitions, "exact for every model"). It agrees with shap's exact explainer to rounding on both
  models.
- The **hybrid rule** (forced here with `method="hybrid"`; it becomes the default when all
  coalitions would cost more than `max_predictions`, one million predictions by default) uses 340 coalitions. Its label is "exact if interaction order <= 4". The cubic ridge has
  interaction order at most 3, inside that class, and the hybrid agrees to rounding.
- The RBF kernel ridge has interactions of every order, outside the class. The hybrid's values then
  differ from the exact ones (largest difference 9.4e-03, against values up to 37.7), and the
  checks warned on all 10 rows. In general the checks can only warn: a row without a warning is not
  proven exact.

## What differs

**Deterministic evaluations and guarantee labels.** shapcub evaluates a fixed set of coalitions,
chosen before the model is called, and every number carries a label that states its guarantee:
"exact for every model", "exact if interaction order <= k" (the **interaction order** is the size of
the largest group of features that act jointly), or "random estimate" for the sampling fallback.
`shapcub.plan(...)` shows the method, its cost and its label without calling the model. shap's
`ExactExplainer` is exact for every model; its `PermutationExplainer` and `KernelExplainer` sample
coalitions.

With 30 features of the breast-cancer data:

```python
for options in ({}, {"budget": 1000}, {"budget": 500}, {"budget": 100}, {"goal": "rough"}):
    plan = shapcub.plan(X.iloc[0], background, model=model, **options)   # no model call
    print(f"{options!s:<18} -> {plan.method:<13} {plan.n_evaluations:>5} coalitions per row; {plan.guarantee.label}")
```

```
{}                 -> hybrid         2978 coalitions per row; exact if interaction order <= 4
{'budget': 1000}   -> hermite(2,2)    932 coalitions per row; exact if interaction order <= 4
{'budget': 500}    -> hermite(2,1)    497 coalitions per row; exact if interaction order <= 3
{'budget': 100}    -> hermite(1,1)     62 coalitions per row; exact if interaction order <= 2
{'goal': 'rough'}  -> permutation     494 coalitions per row; random estimate; exact if interaction order <= 2
```

A smaller budget gives a smaller class, not a noisier estimate. Budgets are lumpy: a rule uses
exactly its design, so `budget=1000` uses 932 coalitions.

**When to prefer something else.** These are measured statements from the authors' benchmark,
not bounds for your model:

- Outside its exactness class, the hybrid rule had lower median error than the best of 13 sampling
  and regression estimators at its own budget in all 32 benchmark settings (tabular models with 12
  to 101 features). That is not a bound for any other model.
- For a loose target (about 10% relative error), sampling and regression estimators (the KernelSHAP
  family, permutation sampling) reached it with as few or fewer evaluations in 54 of 58 settings.
- Do not use the rules for noisy model outputs (pass `noisy=True`, which uses sampling with a
  standard error), and do not rely on them for threshold-like models.
- For tree ensembles, a tree-specific algorithm (`shap.TreeExplainer`, for example with
  `feature_perturbation="interventional"`) is the better choice; the plan says so when the model
  looks like one.

**Conventions of interaction values.** shapcub's `pair_index` is the Shapley interaction index of
each pair (shapiq's "SII" at order 2). `to_shap_interactions()` returns it in shap's matrix
convention: each off-diagonal entry is half the pair index, and each row sums to the feature's
value. `to_shapiq()` (k-SII, the default) keeps the pairs and replaces each single by the value
minus half the feature's interactions, so that all entries, including the baseline, sum to the
prediction. Checked numerically:

```
to_shap_interactions: (10, 10) | M[i, j] - pair_index[i, j] / 2: 0.0e+00 | rows sum to the values: 4.4e-16
InteractionValues k-SII max_order 2 | k-SII entries sum to the prediction: 0.0e+00
SII | singles equal the values: 0.0e+00
es[0]: k-SII entries sum to the prediction: 2.8e-10
```

The last line is a row of a data set: sets store pair tables in float32 to save memory, so the
sums hold less tightly there.

Against shapiq's `ExactComputer` on the same value function (cubic ridge, one row), the singles and pairs agree to
rounding for both indices, with all coalitions and with the hybrid rule (whose pair index is labelled
"exact if interaction order <= 3"; this model has order at most 3):

```
enumeration  SII    largest difference: singles 4.2e-14, pairs 1.9e-14
enumeration  k-SII  largest difference: singles 4.4e-14, pairs 1.9e-14
hybrid       SII    largest difference: singles 4.2e-14, pairs 2.0e-14
hybrid       k-SII  largest difference: singles 3.6e-14, pairs 2.0e-14
```

In shap, interaction values come from `TreeExplainer`. Compare numbers between libraries only when
both use the same value function (same background, same masking).

**What shap has that shapcub does not.** `TreeExplainer` (fast algorithms for tree ensembles),
`DeepExplainer` and `GradientExplainer` for neural networks, hierarchical (`Partition`) masking, and
force plots. shapcub explains tabular rows, images and texts (and any set function through
`shapcub.explain_game`) with flat players: features replaced independently, segments or words removed
independently; `groups=` makes a block of columns, such as a one-hot encoding, a single player.

**Images and text: shap's maskers and shapcub's games.** shap's `maskers.Image(mask_value, shape)`
fills masked pixels with a constant, a blur (`"blur(kx,ky)"`) or an OpenCV inpainting, and its
`Partition` explainer computes Owen values on a tree of rectangles from a recursive split of the pixel
grid, up to `max_evals`; `maskers.Text(tokenizer)` replaces masked tokens by the tokenizer's mask token
(or `"..."`), on a tree built from the tokens. shapcub instead uses flat players chosen from the
content (merged SLIC segments, your masks, words, sentences, spans), evaluates all coalitions up to 14
players, so the values are Shapley values, exact for every model, and adds each pair's interaction with
the others absent and present, a pair card that shows the inputs behind each pair as the model received
them, and chosen triples. Masking is done at token-id level, which avoids an artifact of string masking
(a mask string glued to the next word changes how it is tokenized). What differs in practice: with more
than 14 players shapcub's values are approximate and the checks will usually warn, while shap's
hierarchy scales to many pixels or tokens at a fixed budget, with Owen values, which are another
quantity. Explanations of the two libraries agree only for the same game (same players, same removal,
same output). See [Explaining images](images.md) and [Explaining text](text.md).

**What shapiq has that shapcub does not.** Many interaction indices (for example STII, FSII and
Banzhaf-based ones), interactions of order 3 and higher with named groups, tree-specific
interaction algorithms, and a range of approximators. shapcub returns pairs, as SII or k-SII, and,
on request, triples (`expl.triple(i, j, k)`, `expl.interactions(order=3)`); otherwise groups of 3 or
more appear only as the summed remainder "groups of 3+". shapcub also ships two
shapiq approximators for Shapley values (`shapcub.shapiq_compat.HybridSHAP`, `HermiteSHAP`; see the
[README](../README.md#4-with-shapiq)).

## Moving results both ways

### To shap: `to_shap()`

`es.to_shap()` returns a 2-D `shap.Explanation` (rows × features); `expl.to_shap()` a 1-D one. Any
shap plot then works. On the house-price example of
[reading_the_figures.md](reading_the_figures.md):

```python
sv = es.to_shap()                                  # 300 rows, 14 features
shap.plots.beeswarm(sv, max_display=8, show=False)
```

![shap's beeswarm drawn from shapcub values](img/shap_beeswarm.png)

```python
shap.plots.waterfall(expl.to_shap(), max_display=8, show=False)
```

![shap's waterfall drawn from one shapcub explanation](img/shap_waterfall.png)

The values are the same numbers that shapcub's own views draw; what shap's plots do not show is
the split into "on its own", "pairs" and "groups of 3+" and the guarantee labels (in shapcub, in
`fig.notes`). Note the colours: in shap's beeswarm red means a high feature value; in shap's
waterfall, as in all of shapcub's signed views, red (coral) means the contribution pushes up.

### To shapiq: `to_shapiq()`

```python
iv = expl.to_shapiq(index="SII")                   # singles = the values, pairs = the pair index
shapiq.plot.upset_plot(iv, n_interactions=8, feature_names=list(expl.feature_names), show=False)
```

![shapiq's upset plot drawn from one shapcub explanation](img/shapiq_upset.png)

The bar for building age × renovated is the pair index that shapcub's ledger shows for the same
row (−12 there; −12.45 in `expl.to_pandas("pairs")`). `to_shapiq()` without arguments gives
k-SII; there the singles are the value minus half
the feature's interactions, and the empty entry is the baseline.

### From shap or shapiq into shapcub

shapcub reads models, not other libraries' results: give it the same model and background. To
explain something that is not a model on rows (for example a shapiq game), pass a function of
boolean coalitions to `shapcub.explain_game(v, n)`.
