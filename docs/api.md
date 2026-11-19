# shapcub API reference

Version 0.2.0. Generated from the docstrings. `help(shapcub.explain)` and `help(shapcub.Explainer)` show the same
text in Python.

Every example runs (tests/test_docstrings.py executes them). Names used below: `expl` is
an `Explanation` (one row), `es` an `ExplanationSet` (several rows), `ex` an `Explainer`.

## Contents

- [Entry points](#entry-points)
  - [`shapcub.explain`](#shapcub.explain)
  - [`shapcub.Explainer`](#shapcub.Explainer)
  - [`ex()`](#ex-call)
  - [`ex.plan`](#ex.plan)
  - [`shapcub.plan`](#shapcub.plan)
  - [`shapcub.explain_game`](#shapcub.explain_game)
- [Images](#images)
  - [`shapcub.explain_image`](#shapcub.explain_image)
  - [`shapcub.image.players`](#shapcub.image.players)
  - [`shapcub.image.ImagePlayers`](#shapcub.image.ImagePlayers)
  - [`shapcub.image.from_torchvision`](#shapcub.image.from_torchvision)
  - [`shapcub.image.from_transformers`](#shapcub.image.from_transformers)
  - [`shapcub.image.sam_masks`](#shapcub.image.sam_masks)
  - [`shapcub.image.renderer`](#shapcub.image.renderer)
- [Text](#text)
  - [`shapcub.explain_text`](#shapcub.explain_text)
  - [`shapcub.language.units`](#shapcub.language.units)
  - [`shapcub.language.TextUnits`](#shapcub.language.TextUnits)
  - [`shapcub.language.from_transformers`](#shapcub.language.from_transformers)
  - [`shapcub.language.from_causal_lm`](#shapcub.language.from_causal_lm)
  - [`shapcub.language.model_input`](#shapcub.language.model_input)
  - [`shapcub.language.renderer`](#shapcub.language.renderer)
- [Results](#results)
  - [`shapcub.Explanation`](#shapcub.Explanation)
  - [`expl.difference`](#expl.difference)
  - [`expl.interaction_total`](#expl.interaction_total)
  - [`expl.output_label`](#expl.output_label)
  - [`expl.units`](#expl.units)
  - [`expl.base_values`](#expl.base_values)
  - [`expl.data`](#expl.data)
  - [`expl.display_data`](#expl.display_data)
  - [`expl.coalition_table`](#expl.coalition_table)
  - [`expl.triple`](#expl.triple)
  - [`expl.interactions`](#expl.interactions)
  - [`shapcub.ExplanationSet`](#shapcub.ExplanationSet)
  - [`es[rows]`](#es-getitem)
  - [`es.row_verdict`](#es.row_verdict)
  - [`es.cohort`](#es.cohort)
  - [`es.warned`](#es.warned)
  - [`es.interaction_total`](#es.interaction_total)
  - [`es.base_values`](#es.base_values)
  - [`es.display`](#es.display)
  - [`es.display_data`](#es.display_data)
  - [`es.output_label`](#es.output_label)
  - [`es.units`](#es.units)
  - [`shapcub.Plan`](#shapcub.Plan)
  - [`plan.details`](#plan.details)
  - [`shapcub.Verdict`](#shapcub.Verdict)
  - [`verdict.long`](#verdict.long)
  - [`verdict.warnings`](#verdict.warnings)
- [Local views](#local-views)
  - [`expl.plot`](#expl.plot)
  - [`shapcub.plots.LocalPlots`](#shapcub.plots.LocalPlots)
  - [`expl.plot()`](#expl.plot-call)
  - [`expl.plot.bars`](#expl.plot.bars)
  - [`expl.plot.waterfall`](#expl.plot.waterfall)
  - [`expl.plot.ledger`](#expl.plot.ledger)
  - [`expl.plot.context`](#expl.plot.context)
- [Image figures](#image-figures)
  - [`shapcub.media_plots.MediaPlots`](#shapcub.media_plots.MediaPlots)
  - [`shapcub.media_plots.image_plot`](#shapcub.media_plots.image_plot)
  - [`shapcub.media_plots.image_overlay`](#shapcub.media_plots.image_overlay)
  - [`shapcub.media_plots.image_links`](#shapcub.media_plots.image_links)
  - [`shapcub.media_plots.image_pair`](#shapcub.media_plots.image_pair)
  - [`shapcub.media_plots.image_triple`](#shapcub.media_plots.image_triple)
- [Text figures](#text-figures)
  - [`shapcub.media_plots.text_plot`](#shapcub.media_plots.text_plot)
  - [`shapcub.media_plots.text_arcs`](#shapcub.media_plots.text_arcs)
  - [`shapcub.media_plots.text_pair`](#shapcub.media_plots.text_pair)
  - [`shapcub.media_plots.text_triple`](#shapcub.media_plots.text_triple)
  - [`shapcub.compare_cards`](#shapcub.compare_cards)
- [Global views](#global-views)
  - [`es.plot`](#es.plot)
  - [`shapcub.plots_global.GlobalPlots`](#shapcub.plots_global.GlobalPlots)
  - [`es.plot()`](#es.plot-call)
  - [`es.plot.importance`](#es.plot.importance)
  - [`es.plot.beeswarm`](#es.plot.beeswarm)
  - [`es.plot.dependence`](#es.plot.dependence)
  - [`es.plot.interactions`](#es.plot.interactions)
  - [`es.plot.waterfall`](#es.plot.waterfall)
  - [`es.plot.compare`](#es.plot.compare)
  - [`es.plot.group_difference`](#es.plot.group_difference)
- [Texts](#texts)
  - [`expl.text`](#expl.text)
  - [`es.text`](#es.text)
- [Tables and conversions](#tables-and-conversions)
  - [`expl.to_pandas`](#expl.to_pandas)
  - [`es.to_pandas`](#es.to_pandas)
  - [`expl.to_shap`](#expl.to_shap)
  - [`es.to_shap`](#es.to_shap)
  - [`expl.to_shap_interactions`](#expl.to_shap_interactions)
  - [`expl.to_shapiq`](#expl.to_shapiq)
  - [`expl.to_dict`](#expl.to_dict)
  - [`expl.to_json`](#expl.to_json)
  - [`plan.to_dict`](#plan.to_dict)
  - [`shapcub.Plan.from_dict`](#shapcub.Plan.from_dict)
  - [`verdict.to_dict`](#verdict.to_dict)
  - [`shapcub.Verdict.from_dict`](#shapcub.Verdict.from_dict)
- [Persistence](#persistence)
  - [`expl.save`](#expl.save)
  - [`es.save`](#es.save)
  - [`shapcub.load`](#shapcub.load)
- [Warnings and errors](#warnings-and-errors)
  - [`shapcub.ShapcubWarning`](#shapcub.ShapcubWarning)
  - [`shapcub.ShapcubNote`](#shapcub.ShapcubNote)
  - [`shapcub.ShapcubError`](#shapcub.ShapcubError)
  - [`shapcub.BudgetError`](#shapcub.BudgetError)
  - [`shapcub.ModelError`](#shapcub.ModelError)
  - [`shapcub.FeatureNameError`](#shapcub.FeatureNameError)
  - [`shapcub.OptionalDependencyError`](#shapcub.OptionalDependencyError)
  - [`shapcub.MissingCoalitionError`](#shapcub.MissingCoalitionError)
- [Cubature rules (low-level layer)](#cubature-rules-low-level-layer)
  - [`shapcub.hybrid`](#shapcub.hybrid)
  - [`shapcub.hermite`](#shapcub.hermite)
  - [`shapcub.simpson_oa`](#shapcub.simpson_oa)
  - [`shapcub.ffd_rd`](#shapcub.ffd_rd)
  - [`shapcub.CubatureResult`](#shapcub.CubatureResult)
  - [`shapcub.lower_bound`](#shapcub.lower_bound)
  - [`shapcub.n_evaluations`](#shapcub.n_evaluations)
  - [`shapcub.error_constant`](#shapcub.error_constant)
  - [`shapcub.rules`](#shapcub.rules)
  - [`shapcub.designs`](#shapcub.designs)
  - [`shapcub.games`](#shapcub.games)
  - [`shapcub.theory`](#shapcub.theory)

<a id="entry-points"></a>

## Entry points

Explain one prediction, a data set or a set function; preview the cost.

<a id="shapcub.explain"></a>

### `shapcub.explain`

```python
shapcub.explain(model, x, background=None, **options)
```

Explain one prediction, or a data set, with Shapley values that carry a stated guarantee.

A feature's Shapley value is its share of `prediction - baseline`: the model's output for
`x` minus the average output over the background (the reference rows). The values add up
to that difference. shapcub computes them from a fixed set of coalitions (`x` with some
features replaced by background values) chosen before any model call, and states for every
number when it is exact.

`explain(model, x, background, **options)` is `Explainer(model, background,
**options)(x)`. Use `Explainer` to explain several inputs with the same settings.

**Parameters**

- `model` : estimator or callable
  A fitted estimator with `predict_proba` or `predict`, or any function from a batch
  of rows to one output per row. The output must be deterministic. See `Explainer`.
- `x` : row(s)
  One row (Series, 1-D array or list, one-row DataFrame) gives an `Explanation`;
  several rows (DataFrame, 2-D array) give an `ExplanationSet`.
- `background` : DataFrame, 2-D array or None, default None
  Reference rows, usually a sample of the training data; at most `max_background` (100)
  are used, sampled deterministically, with a note. None is allowed only for several
  rows, which then serve as their own reference.
- `**options`
  Any option of `Explainer` (`budget`, `goal`, `assume_order`, `method`,
  `noisy`, `interactions`, `output`, `target`, `units`, `feature_names`,
  `categorical`, `groups`, `adjust`, `seed`, `max_background`,
  `max_predictions`, `max_memory`, `max_result_memory`, `n_jobs`, `verbose`)
  and of its call (`progress`, `checkpoint`).

**Returns**

- `Explanation or ExplanationSet or dict`
  One row: `Explanation`. Several rows: `ExplanationSet`. With
  `target="all"`: a dict from class label to one of these.

**Raises**

- `TypeError`
  An unknown option, an option of the wrong type, or a model without the needed method.
- `ValueError`
  One row without a background, columns that do not match, an out-of-range option, a
  multi-class model without `target`, or NaN or infinite model outputs.
- `BudgetError`
  `budget` below the cost of the method (a `ValueError`).
- `ModelError`
  The model is not fitted, or raised on the masked rows (a `RuntimeError`).

**Warns**

- `ShapcubWarning`
  Once, with the verdict headline, when a check fired.
- `ShapcubNote`
  When the background was subsampled or taken from the explained rows.

**See Also**

- `Explainer` : all options in detail.
- `plan` : the method, cost and guarantee before any model call.
- `explain_game` : a set function instead of a model.

**Notes**

Cost: `plan.n_evaluations` coalitions per row, each predicted on every background row,
batched into few model calls (`expl.n_model_calls`). With few features all `2**n`
coalitions are used (exact for every model). Otherwise the default hybrid rule is exact if
no group of 5 or more features interacts, for example 466 coalitions instead of 16,384 at
14 features. Whether your model is in that class cannot be checked: the checks run on
every row and can only warn, and a row without warning is not proven exact. Do not use the
rules for noisy outputs (pass `noisy=True`) and do not rely on them for threshold-like
models; for tree ensembles a tree-specific algorithm (`shap.TreeExplainer`) is the better
choice, and for a loose target (about 10% error) sampling estimators are as cheap or cheaper.

**Examples**

A model on scikit-learn's bundled diabetes data (10 features, so all 1,024 coalitions fit
within the default `max_predictions`):

```pycon
>>> import shapcub
>>> from sklearn.datasets import load_diabetes
>>> from sklearn.svm import SVR
>>> X, y = load_diabetes(return_X_y=True, as_frame=True)
>>> model = SVR(C=50.0).fit(X[:300], y[:300])
>>> expl = shapcub.explain(model, X.iloc[300], X[:300])
>>> print(expl.verdict)
No warning: all 1,024 coalitions were evaluated, so the values are exact up to rounding.
>>> expl.guarantees["values"]
'exact for every model'
>>> round(float(expl.values.sum() - (expl.prediction - expl.baseline)), 9)
0.0
```

Read on with `expl` (the echo), `expl.plot()`, `print(expl.text())` and
`expl.to_pandas()`. Several rows give an ExplanationSet:

```pycon
>>> es = shapcub.explain(model, X.iloc[300:320], X[:300], progress=False)
>>> len(es), es.verdict.n_warned
(20, 0)
```

<a id="shapcub.Explainer"></a>

### `shapcub.Explainer`

```python
shapcub.Explainer(model, background=None, *, budget=None, goal='default', assume_order=None,
    method='auto', noisy=False, interactions=True, output='auto', target=None, units=None,
    feature_names=None, categorical=None, groups=None, adjust=True, seed=None,
    max_background=100, max_predictions=1000000, max_memory='256MB', max_result_memory='512MB',
    n_jobs=1, verbose=False)
```

Configure once, then explain one row or a whole data set with the same plan.

An Explainer holds a model, a background (the reference rows) and the options. Calling it on
rows computes Shapley values: `Explainer(model, background)(x)` returns an
`Explanation` for one row and an `ExplanationSet` for several rows. All rows of
a call share one plan, one set of coalitions and batched model calls. `.plan(x)` shows the
method, the cost and the guarantee before any model call.

Terms used below:

* **background**: reference rows, usually a sample of the training data. A feature that is
  "absent" takes its values from these rows (features replaced independently, also called
  marginal or interventional imputation), and the model output is averaged over them.
* **coalition**: the row being explained with some features kept and the others replaced by
  background values. Each coalition costs one prediction per background row.
* **interaction order**: the size of the largest group of features that acts jointly in the
  explained output. A sum of single-feature effects has order 1; `x1 * x2` has order 2.
* **guarantee label**: every number carries one. "exact for every model" holds for any model.
  "exact if interaction order <= 4" means: equal to the Shapley values of the explained
  output, up to rounding, whenever no group of 5 or more features interacts. The library
  cannot check the order of your model; the checks run on every row and can only warn. No
  warning never proves the values exact.

**Parameters**

- `model` : estimator or callable
  A fitted estimator with `predict_proba` or `predict` (scikit-learn style, xgboost,
  LightGBM, a Pipeline), or any function that maps a batch of rows (array or DataFrame, the
  same kind as the background) to one output per row (shape `(m,)`) or several
  (`(m, K)`). The output must be deterministic: the same row must give the same output
  (checked on the instance's copies; with one background row the instance is predicted
  twice). An unfitted scikit-learn estimator is refused here, before any call.
- `background` : DataFrame, 2-D array, one row, or None, default None
  Reference rows. If x or the background is a pandas object, columns are matched by name;
  otherwise by position. More than `max_background` rows are subsampled
  deterministically (a `ShapcubNote` says so). None: allowed only when several
  rows are explained; then a sample of the explained rows is used, with a note.
- `budget` : int or None, default None
  Coalitions per explained row (not predictions). None lets the planner choose. A budget
  below the cheapest method (`2n + 2` coalitions for H(1,1)) raises `BudgetError`.
- `goal` : {"default", "rough", "exact"}, default "default"
  "exact" evaluates all `2**n` coalitions (exact for every model; at most 20 features).
  "rough" uses a sampling estimator with a standard error, except for small problems,
  whose coalitions all fit within `max_predictions` and are then all evaluated.
- `assume_order` : int or None, default None
  Your own assumption that no group of more than `assume_order` features interacts. The
  planner then picks the cheapest rule exact under that assumption (small problems are
  still evaluated on all coalitions). The checks still run and say when the results
  contradict it.
- `method` : str, default "auto"
  "auto" (the planner decides), "hybrid", "enumeration" (all coalitions, at most 20
  features), "permutation" (sampling with a standard error) or "H(a,b)" with
  `a, b >= 1` (end-layer rule, exact if interaction order <= a + b). A named method is
  never silently replaced.
- `noisy` : bool, default False
  True for a model whose output is random at prediction time. Uses a sampling estimator
  with a standard error (all coalitions only when `budget` covers `2**n`). The rules
  and their checks assume a deterministic output and must not be used for noisy outputs.
- `interactions` : bool, default True
  Keep the pair tables (pair effects and the pairwise interaction index). False saves
  memory; pair views then raise `ValueError`.
- `output` : str, default "auto"
  Which model output is explained: "auto", "proba", "predict", "decision_function",
  "margin" or "log_odds". "auto": `predict_proba` for a classifier with
  `classes_`, else `decision_function` for a classifier without `predict_proba`
  (`LinearSVC`, `SVC()`: its score, not the class label `predict` returns), else
  `predict`, else the callable itself. "margin": the raw score
  (xgboost `output_margin`, LightGBM `raw_score`, else `decision_function`).
  "log_odds": log-odds of the target class. A probability adds interactions of every
  order through the link function, so for classifiers "log_odds" or "margin" usually
  stays closer to the exactness class. A model without the needed method raises
  `TypeError`.
- `target` : int, str or None, default None
  The output column to explain: a class label as in `classes_`, a column index, or
  "all" (one result per class, from the same model calls, returned as a dict). Needed
  when the model returns more than two columns; a binary classifier explains column 1.
- `units` : str or None, default None
  Units of a regression output (for example "EUR"), used in texts and axis labels.
- `feature_names` : list of str or None, default None
  Names for the columns of an array input. Default: the DataFrame's column names, or
  `x0, x1, ...`.
- `categorical` : list of str or None, default None
  Columns to treat as categorical in the global views, in addition to those detected from
  the dtypes (category, object, string, bool).
- `groups` : dict of str to list, or None, default None
  Groups of columns explained as one player, for example a one-hot block:
  `{"colour": ["red", "green", "blue"]}`. A group's value is the Shapley value of the
  game played by the groups; it is not the sum of its columns' values in general.
- `adjust` : bool, default True
  Spread the efficiency gap (the amount by which the raw values miss
  `prediction - baseline`) equally over the features, so that the values add up. The raw
  rule output stays in `raw_values`. Inside the exactness class the gap is rounding only.
- `seed` : int or None, default None
  Seed of every random choice: background subsampling and sampling estimators (None uses
  the fixed seed 0 for those, so repeated runs are identical either way). For the hybrid
  rule an int also assigns features to the columns of its array at random; None keeps
  the deterministic assignment. Must be None or an int >= 0.
- `max_background` : int or None, default 100
  Most background rows used. None keeps every row (cost grows linearly with it).
- `max_predictions` : int, default 1_000_000
  Per-row number of predictions up to which the planner evaluates all coalitions (exact
  for every model) instead of a rule.
- `max_memory` : int or str, default "256MB"
  Memory cap of one model call (bytes, or a string such as "512MB" or "1GiB"); sets how
  many coalitions are batched into a call. It never changes the values of a row-wise
  deterministic model.
- `max_result_memory` : int or str, default "512MB"
  Memory cap of the pair tables kept by an `ExplanationSet`. Above it the set keeps
  only the pair index, or only its sums over rows; views that need more then raise
  `ValueError` naming the memory needed.
- `n_jobs` : int, default 1
  Only 1 is accepted in this version (row batching already fills each model call).
- `verbose` : bool, default False
  Print the plan before evaluating.

**Raises**

- `TypeError`
  An option of the wrong type (booleans accept only True or False), an unknown keyword, or
  a model that is neither callable nor has the method `output` needs.
- `ValueError`
  An out-of-range option (unknown `goal`, `method` or `output`, `assume_order < 1`,
  `n_jobs != 1`) or an empty background.
- `ModelError`
  The estimator is not fitted (a `RuntimeError` subclass).

**Warns**

- `ShapcubNote`
  When the background has more than `max_background` rows and is subsampled.

**See Also**

- `explain` : the same in one call.
- `plan` : the plan preview without an Explainer.

**Notes**

Creating an Explainer calls no model. Each call `ex(x)` evaluates `plan.n_evaluations`
coalitions per row, that is `rows * coalitions * background rows` predictions, batched
into as few model calls as `max_memory` allows; with one background row, one more
prediction per row (the instance again, in the same call) checks that the output is
repeatable. Every view, text and table afterwards
costs no model call.

How the method is chosen (`plan.details()` shows every option): small problems, whose
`2**n` coalitions cost at most `max_predictions` predictions, use all coalitions and are
exact for every model. Otherwise the default is the hybrid rule, exact if no group of 5 or
more features interacts. Outside that class no rule has an error bound. In the authors'
benchmark (tabular models with 12 to 101 features) the hybrid had lower median error than
the best of 13 sampling and regression estimators at its own budget in all 32 settings
outside its exactness class; that describes those models, not yours. When about 10%
relative error is enough, sampling and regression estimators (KernelSHAP family, permutation
sampling) are as cheap or cheaper. For tree ensembles a tree-specific algorithm such as
`shap.TreeExplainer` is the better choice. Do not rely on the rules for threshold-like
models (a hard cut, a single deep tree): the checks usually warn but can miss it.

A data set keeps pair tables only for methods with a pair index (all coalitions, hybrid,
H(a, b) with a, b >= 2) and `interactions=True`.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(200, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> ex = shapcub.Explainer(f, X[:100])
>>> ex.plan(X[100]).method                  # no model call yet
'enumeration'
>>> expl = ex(X[100])                       # one row -> Explanation
>>> expl.guarantees["values"]
'exact for every model'
>>> bool(np.isclose(expl.values.sum(), expl.prediction - expl.baseline))
True
>>> es = ex(X[100:130])                     # several rows -> ExplanationSet
>>> len(es), es.values.shape
(30, (30, 4))
```

The rule instead of all coalitions, and what it promises:

```pycon
>>> ex = shapcub.Explainer(f, X[:100], method="hybrid")
>>> ex.plan(X[100]).guarantee.label
'exact if interaction order <= 4'
```

<a id="ex-call"></a>

### `ex()`

```python
ex(x, *, progress='auto', checkpoint=None)
```

Explain one row, several rows, or every class of a classifier.

The rows are evaluated with the plan that `self.plan(x)` shows; the options are those
given when the Explainer was created.

**Parameters**

- `x` : row(s)
  One row (pandas Series, 1-D array or list, one-row DataFrame) or several (DataFrame,
  2-D array). Columns must match the background (by name for pandas, else by
  position).
- `progress` : "auto", bool or callable, default "auto"
  Progress lines on stderr. "auto" prints them only for runs above one million
  predictions and while more than 10 s are left; True always; False never. A callable
  receives a `Progress` record (calls, predictions and rows done, seconds left)
  after every model call.
- `checkpoint` : str, Path or None, default None
  Folder for a data set run: results are written every 100 rows, and a later call
  with the same folder and inputs resumes where it stopped, with bit-identical
  results. A folder from another run raises `ValueError` naming what differs. The
  model itself cannot be fingerprinted: do not reuse a folder after refitting it.

**Returns**

- `Explanation or ExplanationSet or dict`
  `Explanation` for one row, `ExplanationSet` for several. With
  `target="all"` a dict from class label (or output column) to one of these, all
  computed from the same model calls.

**Raises**

- `TypeError`
  An option that belongs to the constructor (`budget`, `method`, ...), an unknown
  keyword, or a wrong type for `progress` or `checkpoint`.
- `ValueError`
  Rows that do not match the background (missing or extra columns), one row without a
  background, a model with more than two output columns and no `target`, or NaN or
  infinite model outputs.
- `BudgetError`
  `budget` is below the cost of the method (a `ValueError`).
- `ModelError`
  The model raised on the masked rows; chained to the original exception.

**Warns**

- `ShapcubWarning`
  Once per call, with the verdict headline, when any check fired (for a data set: in
  any row).
- `ShapcubNote`
  When the background is sampled from the explained rows, or a probability had to be
  clipped for `output="log_odds"`.

**Notes**

Cost: `rows * plan.n_evaluations * background rows` predictions, batched across rows
into `plan.n_model_calls` model calls (see `self.plan(x)`); with one background row,
one more prediction per row, in the same calls, checks that the output is repeatable.
Everything computed afterwards (views, texts, tables, `es[i]`) costs no model call.

Guarantee: each number carries the label in `.guarantees`. The checks run on every row
and can only warn; when none fires, the values are still not proven exact.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(200, 4))
>>> ex = shapcub.Explainer(lambda Z: Z[:, 0] * Z[:, 1], X[:100])
>>> type(ex(X[100])).__name__, type(ex(X[100:110])).__name__
('Explanation', 'ExplanationSet')
>>> ex(X[100], budget=50)
Traceback (most recent call last):
...
TypeError: budget is set when the Explainer is created: ...
```

<a id="ex.plan"></a>

### `ex.plan`

```python
ex.plan(x=None)
```

Preview the method, cost and guarantee of explaining `x`, without any model call.

The plan is what `self(x)` would do: which method, why, how many coalitions per row,
predictions and model calls, and the guarantee label. `print(plan)` gives the text;
`plan.details()` adds the table of every option and the lower bound.

**Parameters**

- `x` : row(s) or None, default None
  One row (Series, 1-D array, one-row frame) gives the per-row plan. Several rows add
  the data-set lines: rows, total predictions, model calls and result memory. None
  plans for one row shaped like the background.

**Returns**

- `Plan`
  The plan; see `Plan`.

**Raises**

- `ValueError`
  `x` is None and the Explainer has no background, or the rows do not match the
  background's columns.
- `BudgetError`
  `budget` is below the cost of the requested or cheapest method (a `ValueError`).

**Notes**

No model call. The plan depends on the number of features, the background rows used
and the options, never on the model's outputs.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(200, 14))
>>> ex = shapcub.Explainer(lambda Z: Z.sum(axis=1), X[:100])
>>> p = ex.plan(X[100])
>>> p.method, p.n_evaluations, p.guarantee.label
('hybrid', 466, 'exact if interaction order <= 4')
>>> p.n_predictions                         # 466 coalitions x 100 background rows
46600
>>> ex.plan(X[100:200]).n_rows
100
```

<a id="shapcub.plan"></a>

### `shapcub.plan`

```python
shapcub.plan(x_or_n, background=None, *, budget=None, goal='default', assume_order=None,
    method='auto', noisy=False, groups=None, model=None, seed=None, max_background=100,
    max_predictions=1000000, max_memory='256MB', max_result_memory='512MB', output='auto',
    target=None)
```

Preview the method, cost and guarantee for some rows or a number of features; no model call.

Use it before a long run: it says which method would be used and why, how many coalitions
per row, predictions and model calls it costs, and what the results will guarantee.
`print(shapcub.plan(...))` gives the text; `.details()` adds every option.

**Parameters**

- `x_or_n` : row(s) or int
  One row gives the per-row plan; several rows add the data-set lines (rows, total
  predictions, model calls, result memory). An int `n` plans for `n` features.
  The rows come first: `plan(X, background, model=model)`.
- `background` : DataFrame, 2-D array or None, default None
  Reference rows; their number (after `max_background`) multiplies the cost. None with
  one row or an int counts one background row; None with several rows samples the
  background from them, as `explain` would.
- `budget`, `goal`, `assume_order`, `method`, `noisy`, `groups`, `seed` : see Explainer
  As in `Explainer`.
- `max_background`, `max_predictions`, `max_memory`, `max_result_memory` : see Explainer
  As in `Explainer`.
- `model` : estimator, callable or None, default None
  Only used to name the output scale and to add the note that recommends a tree-specific
  algorithm for tree ensembles. Never called.
- `output`, `target` : see Explainer
  Accepted so that the options of `explain` can be passed unchanged. `output` (with
  `model`) names the output scale; neither changes the method or the number of model
  calls.

**Returns**

- `Plan`
  The plan; see `Plan`.

**Raises**

- `TypeError`
  A model passed first (`plan(model, X)`), or an option of the wrong type.
- `ValueError`
  `x_or_n < 1`, an out-of-range option, `goal="exact"` with more than 20 features, or
  rows that do not match the background.
- `BudgetError`
  `budget` below the cost of the requested or cheapest method (a `ValueError`).

**Notes**

No model call. The method depends only on the number of features, the background size and
the options: a data set changes the cost lines, never the method.

**Examples**

```pycon
>>> import shapcub
>>> p = shapcub.plan(14)                    # 14 features, one background row
>>> p.method, p.n_evaluations
('enumeration', 16384)
>>> p = shapcub.plan(14, budget=1000)       # a budget below 2**14 coalitions
>>> p.method, p.n_evaluations, p.guarantee.label
('hybrid', 466, 'exact if interaction order <= 4')
>>> shapcub.plan(14, budget=150).method     # below the hybrid's 466 and H(2,2)'s 212
'hermite(2,1)'
```

<a id="shapcub.explain_game"></a>

### `shapcub.explain_game`

```python
shapcub.explain_game(game, n, *, feature_names=None, feature_values=None, background_rows=1,
    output_name='game', output_kind='game', output_dtype=np.float64, budget=None,
    goal='default', assume_order=None, method='auto', noisy=False, interactions=True,
    adjust=True, seed=None, max_predictions=1000000, keep_game=False)
```

Explain a set function (a cooperative game) instead of a model.

A game gives a number for every coalition of `n` players. Here it is a function that
receives a boolean array of shape `(m, n)` (row `r` marks the players present in
coalition `r`) and returns `m` floats. The result is an `Explanation` with the
same views, texts and checks as for a model; the echo says "players removed from the
coalition" instead of "features replaced independently".

**Parameters**

- `game` : callable
  `game(S) -> values` with `S` a bool array `(m, n)` and `values` of shape
  `(m,)`. It must be deterministic (checked on the full coalition, see Notes); pass
  `noisy=True` for a random game.
- `n` : int
  Number of players, at least 1.
- `feature_names` : list of str or None, default None
  One name per player; default `x0, x1, ...`. Names must be distinct.
- `feature_values` : sequence or None, default None
  One value per player, shown beside its name in tables and figures.
- `background_rows` : int, default 1
  Number of model outputs averaged behind each game value, if the game stands for such an
  average. Used only for the cost accounting and the rounding level of the checks.
- `output_name` : str, default "game"
  Name of the output in texts and axis labels.
- `output_kind` : str, default "game"
  Kind of output for the wording: "game", "prediction", "probability", "log_odds" or
  "margin".
- `output_dtype` : numpy dtype, default np.float64
  Precision of the game's values; float32 raises the rounding level of the checks.
- `budget`, `goal`, `assume_order`, `method`, `noisy` : see Explainer
  As in `Explainer`.
- `interactions`, `adjust`, `seed`, `max_predictions` : see Explainer
  As in `Explainer`.
- `keep_game` : bool, default False
  Keep a reference to `game` on the explanation (never saved), so that
  `Explanation.triple` and `Explanation.interactions` can evaluate the
  coalitions of size 3 and n - 3 that a rule did not evaluate (two per triple).

**Returns**

- `Explanation`
  The values of the `n` players, with guarantee labels and verdict.

**Raises**

- `TypeError`
  `game` is not callable, or an option has the wrong type.
- `ValueError`
  `n < 1`, a wrong number of names or values, duplicate names, a game that returns
  several columns, an out-of-range option, or NaN or infinite values.
- `BudgetError`
  `budget` below the cost of the method (a `ValueError`).

**Warns**

- `ShapcubWarning`
  Once, with the verdict headline, when a check fired.

**Notes**

Cost: one call of `game` with `plan.n_evaluations` coalitions plus the full coalition a
second time, which checks that the game is repeatable (D0: a game that returns different values
for the same coalition is warned about, and its labels say "not repeatable: no guarantee").
A `shapcub.games.TableGame` or `shapcub.games.DividendGame` is deterministic by
construction and is called on the `plan.n_evaluations` coalitions only. With
`keep_game=True` the game is called again only by `expl.triple` and `expl.interactions`,
for coalitions the plan did not evaluate; the echo and the notes count them.

**Examples**

A game with one pair interaction: the pair's value is split equally.

```pycon
>>> import numpy as np, shapcub
>>> def v(S):
...     return 2.0 * S[:, 0] + 1.0 * (S[:, 1] & S[:, 2])
>>> expl = shapcub.explain_game(v, 4, feature_names=["a", "b", "c", "d"])
>>> expl.values.round(6).tolist()
[2.0, 0.5, 0.5, 0.0]
>>> expl.guarantees["values"]
'exact for every model'
```

With a rule, a kept game lets a triple be evaluated later (2 more game evaluations):

```pycon
>>> def w(S):
...     return S.sum(axis=1) + 3.0 * (S[:, 0] & S[:, 1] & S[:, 2])
>>> expl = shapcub.explain_game(w, 16, method="hybrid", keep_game=True)
>>> t = expl.triple(0, 1, 2)
>>> t.absent, t.present, t.extra_evaluations
(3.0, 3.0, 2)
```

<a id="images"></a>

## Images

Explain a prediction on an image: segments as players, a removal, an output, adapters.

<a id="shapcub.explain_image"></a>

### `shapcub.explain_image`

```python
shapcub.explain_image(model, image, players=None, *, k=12, segmenter='slic', removal='blur',
    baseline=None, output='log_odds', target=None, class_names=None, batch_size=32,
    budget=None, method='auto', max_predictions=20000, noisy=False, seed=None, scores='logits',
    output_name=None)
```

Explain a model's output on one image with segments as players.

Each planned coalition of segments is rendered (absent segments replaced by the removal's
fill), scored by the model in batches of exactly `batch_size` images, and reduced to one
number: by default the log-odds of the class the model predicts on the full image (fixed once,
never re-chosen per coalition). With up to 14 segments every coalition is evaluated (4,096 at
k = 12) and every number is exact for every model; with more, the hybrid rule is used, with
its label and checks. Everything holds for the game defined by these players, this removal
and this output, and the echo and every note name them.

**Parameters**

- `model` : callable
  `model(batch) -> scores` with `batch` a float32 array (m, H, W, 3) in [0, 1] and
  `scores` of shape (m,) or (m, classes); or an adapter from `from_torchvision`
  or `from_transformers`. Called with exactly `batch_size` images each time.
- `image` : ndarray or PIL image
  (H, W, 3), (H, W) (grey, given to the model as three equal channels) or (H, W, 4)
  (alpha dropped, with a note), uint8 or float in [0, 1].
- `players` : ImagePlayers, ndarray of int (H, W), list of boolean masks, or None, default None
  The players; None segments the image with `segmenter` into exactly `k` segments
  (see `players`).
- `k` : int, default 12
  Number of segments when `players` is None (a square number or (r, c) for "grid").
- `segmenter` : str, default "slic"
  The method of `players` when `players` is None.
- `removal` : {"blur", "mean", "grey", "black", "baseline"} or callable, default "blur"
  What an absent segment looks like: a Gaussian blur of the whole image (sigma 5 % of the
  shorter side) pasted into absent segments; the image's mean colour; grey 0.5; black (with
  a note: the fill draws the segment's outline); the `baseline` image; or a callable
  `fill(image, absent_mask) -> image` (only its absent pixels are used).
- `baseline` : ndarray or PIL image or None, default None
  An image of the same size whose pixels replace absent segments; implies
  `removal="baseline"`.
- `output` : {"log_odds", "logit", "probability"}, default "log_odds"
  For (m, classes) scores: z_c minus the log-sum-exp of the other logits, the logit z_c,
  or the probability of class c (the probability scale has a note). Ignored for (m,)
  scores, which are explained as they are.
- `target` : int, str or None, default None
  The class c (position, or name in `class_names`); None takes the model's top class
  on the full image.
- `class_names` : sequence of str or None, default None
  Names of the classes (None reads `model.class_names` when the adapter sets it).
- `batch_size` : int, default 32
  Images per model call; the last batch is padded so that every call has this size.
- `budget`, `method`, `noisy`, `seed` : see shapcub.Explainer
  As in `shapcub.explain_game`; `seed` also seeds stochastic segmenters (default 0).
  A callable fill that is not deterministic needs `noisy=True`.
- `max_predictions` : int, default 20_000
  All coalitions when `2**n` fits, else the planner's rule (the hybrid).
- `scores` : {"logits", "probability"}, default "logits"
  What the model returns.
- `output_name` : str or None, default None
  A short noun phrase naming the explained output, such as `'log-odds of "two cats"'` (at
  most 80 characters). It replaces the generic words ("the model's score", or the class
  words) in the echo, the table, the notes, the figure titles and the axis labels, and is
  saved with the explanation. None keeps the generic words; a function's `__name__` is
  never used to guess them.

**Returns**

- `Explanation`
  With `media` set: the image as the model sees it (float32 (H, W, 3)), the label map,
  player labels, removal and output, `arrays` with the segments' anchors and centroids,
  and `render`. `expl.media.render(coalition)` returns any coalition's input.

**Raises**

- `ValueError`
  Wrong image or baseline shape, unknown removal or output, a target out of range, a
  model returning the wrong shape or non-finite scores, `output="logit"` with
  probabilities, a non-deterministic fill without `noisy=True`.
- `TypeError`
  A model that is not callable, or options of the wrong type.
- `OptionalDependencyError`
  When scikit-image is needed for the segmenter and missing.

**Notes**

Cost: one model call with the full image and the empty coalition (fixes the number of classes
and the target; both scores are used for these two coalitions; the full image alone when
`batch_size` is 1), the other `m - 2` coalitions of the plan in
`ceil((m - 2) / batch_size)` calls, and the full image again in one separate call, in a
batch of copies of it (the repeatability check, which also catches scores that depend on the
other images of the batch).
Each distinct coalition is scored once. Memory: one batch of
`batch_size` x H x W x 3 float32 images at a time (a note when it exceeds 1 GiB: resize a
large photograph to about the model's input size first). When the first model call predicts a
run longer than 10 s, an estimate and then progress lines are printed on stderr.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> img = np.random.default_rng(0).random((16, 16, 3))
>>> def model(batch):                       # two logits: brightness of the top half, constant
...     top = batch[:, :8].mean(axis=(1, 2, 3))
...     return np.stack([4 * top, np.zeros(len(batch))], axis=1)
>>> P = shapcub.image.players(img, method="grid", k=4)
>>> expl = shapcub.explain_image(model, img, P, removal="grey", batch_size=8)
>>> expl.method, expl.n_evaluations, expl.media.removal
('enumeration', 16, 'grey')
>>> bool(np.isclose(expl.values.sum(), expl.prediction - expl.baseline))
True
```

<a id="shapcub.image.players"></a>

### `shapcub.image.players`

```python
shapcub.image.players(image, method='slic', k=12, *, compactness=10.0, labels=None, masks=None,
    leftover='nearest', patch=None, seed=0, grow=0, names=None)
```

Split an image into players: segments numbered top-left to bottom-right.

The built-in segmenters over-segment the image (SLIC with `slic_zero=True`, Felzenszwalb,
quickshift or compact watershed, at most 512 px on the longer side, labels scaled back by
nearest neighbour), split it into 4-connected regions and merge adjacent regions by colour
similarity (Ward's criterion on the mean CIELAB colour, so small regions go first) until
**exactly k** connected regions remain. `"grid"` cuts r x c cells. `labels=` and
`masks=` take the user's own players (for example from a learned segmenter, see
`sam_masks`); `patch=` snaps any result to a pixel grid.

**Parameters**

- `image` : ndarray or PIL image
  (H, W, 3), (H, W) or (H, W, 4) (alpha dropped), uint8 or float in [0, 1].
- `method` : {"slic", "grid", "felzenszwalb", "quickshift", "watershed"}, default "slic"
  Ignored when `labels` or `masks` is given.
- `k` : int or (int, int), default 12
  Number of segments (exact for every method); for `"grid"` a square number or
  `(rows, columns)`.
- `compactness` : float, default 10.0
  SLIC's compactness (starting value; `slic_zero` adapts it per region).
- `labels` : ndarray of int (H, W) or None, default None
  A user label map; its distinct non-negative values become the players (relabelled);
  negative values mark pixels no player covers (see `leftover`).
- `masks` : sequence of boolean arrays (H, W), or an array (m, H, W), or None, default None
  User masks, possibly overlapping or incomplete: painted largest first so that smaller
  masks win; masks under 0.1 % of the pixels are dropped.
- `leftover` : {"nearest", "rest"}, default "nearest"
  Pixels no label or mask covers go to the nearest segment, or form one extra player
  named "rest" (always last). The share of such pixels is stored and printed.
- `patch` : int or None, default None
  Snap the label map to a `patch` x `patch` pixel grid by majority vote (for models
  that see the image in patches); players that vanish are dropped and n is re-reported.
- `seed` : int, default 0
  Seed of the stochastic segmenters (quickshift).
- `grow` : int, default 0
  With `masks=` only: dilate each mask by this many pixels (a disc, never outside the
  image) before painting; smaller masks still win where they overlap. Learned masks often
  stop 1-2 px inside an object's outline; growing them gives the outline to the object
  instead of to the leftover pixels. The sizes that order the painting and drop tiny masks
  are those of the masks as given; the leftover share is measured after growing.
- `names` : sequence of str or None, default None
  Distinct, non-empty names for the players, used instead of "segment 1".."segment n". With
  `masks=` give them in the order of the masks, with `labels=` in the order of the
  increasing label values: each name stays on its own mask or label although the players are
  renumbered by position (a mask that gives no player drops its name, with a note). The
  "rest" player is named "rest", or by one extra name given last. With a built-in method
  give them in player order (segment 1 first): look at the segmentation first (for example
  draw `P.labels`). Recorded as `params["named"] = True`.

**Returns**

- `ImagePlayers`
  The label map (values 0..n-1), names ("segment 1".."segment n" unless `names` is given),
  centroids, anchors, the method, its parameters and the leftover share.

**Raises**

- `ValueError`
  For a wrong image shape, an unknown method or leftover, k larger than the pixels allow,
  a grid larger than the image, labels or masks of the wrong shape, no player left, a
  negative grow or a grow without masks, or names of the wrong number, empty or repeated.
- `TypeError`
  For a k, labels, patch, grow or names of the wrong type.
- `OptionalDependencyError`
  When scikit-image (the segmenters) or scipy (`leftover="nearest"`) is missing:
  `pip install 'shapcub[image]'`.

**Notes**

No model call; cost is the segmentation (about 0.1 s for SLIC at 224 x 224, see the build
notes for measured times). The players define the explained game: every guarantee of
`explain` holds for these players.

**Examples**

```pycon
>>> import numpy as np
>>> from shapcub import image
>>> img = np.zeros((30, 30, 3)); img[:, 15:] = 1.0
>>> image.players(img, method="grid", k=4)
ImagePlayers(4 grid segments (2 x 2 cells); 30 x 30 px)
>>> masks = [np.zeros((30, 30), bool), np.zeros((30, 30), bool)]
>>> masks[0][:20, :20] = True; masks[1][10:30, 10:30] = True
>>> P = image.players(img, masks=masks, leftover="rest")
>>> P.names, round(P.leftover_fraction, 3)
(('segment 1', 'segment 2', 'rest'), 0.222)
>>> image.players(img, masks=masks, leftover="rest", names=("upper left", "lower right")).names
('upper left', 'lower right', 'rest')
```

<a id="shapcub.image.ImagePlayers"></a>

### `shapcub.image.ImagePlayers`

```python
class shapcub.image.ImagePlayers
```

The players of an image: an integer label map with values 0..n-1 and how it was made.

Returned by `players`; `explain` takes it as `players=`. Player `i` is the set
of pixels labelled `i`; players are numbered in reading order of their centroids (top-left to
bottom-right, by horizontal bands) and named "segment 1" .. "segment n". A "rest" player (the
pixels no mask covers, `leftover="rest"`) is always last.

**Attributes**

- `labels` : ndarray of int64, shape (H, W)
  The label map, read-only.
- `names` : tuple of str
  One name per player.
- `method` : str
  "slic", "grid", "felzenszwalb", "quickshift", "watershed", "labels" or "masks".
- `params` : dict
  How the players were made (JSON-ready): the method's options, the number of regions
  before the merge, the patch size and the share of pixels the snapping reassigned.
- `leftover_fraction` : float
  Share of the pixels that no user label or mask covered (0 for the built-in methods).
- `centroids` : ndarray of float, shape (n, 2)
  Centroid (row, column) of each player; may lie outside a non-convex segment.
- `anchors` : ndarray of int64, shape (n, 2)
  A pixel (row, column) inside each player, as far as possible from its border: where figures
  place the player's number.

**Examples**

```pycon
>>> import numpy as np
>>> from shapcub import image
>>> P = image.players(np.zeros((40, 60, 3)), method="grid", k=(2, 3))
>>> P
ImagePlayers(6 grid segments (2 x 3 cells); 40 x 60 px)
>>> P.n, P.names[:2], P.labels[0, 25], P.labels[39, 59]
(6, ('segment 1', 'segment 2'), np.int64(1), np.int64(5))
```

<a id="shapcub.image.from_torchvision"></a>

### `shapcub.image.from_torchvision`

```python
shapcub.image.from_torchvision(model, transform=None, *, device=None, batch_size=32, half=False)
```

Wrap a PyTorch image classifier (for example a torchvision model) as a model for explain.

The returned callable takes a float32 batch (m, H, W, 3) in [0, 1], turns it into a tensor
(m, 3, H, W) on `device`, applies `transform` (for example `weights.transforms()`, which
resizes, crops and normalises a batched tensor) and returns the network's logits as a float32
array (m, K). The network runs in eval mode under `torch.inference_mode()`, and every forward
pass gets exactly `batch_size` images (the last batch padded), so an image's score does not
depend on how many images were scored with it.

**Parameters**

- `model` : torch.nn.Module
  The classifier; it is moved to `device` and put in eval mode (both in place).
- `transform` : callable or None, default None
  `transform(x)` on a float tensor (m, 3, H, W) in [0, 1]; None passes it unchanged.
- `device` : str, torch.device or None, default None
  None picks "cuda" when available, else "mps" (Apple GPUs), else "cpu".
- `batch_size` : int, default 32
  Images per forward pass. Pass the same `batch_size` to `explain`.
- `half` : bool, default False
  Run in float16 (faster on GPUs, rounding of about 1e-3 relative in the outputs).
  Converts the model's weights to float16 in place (`model.half()`); the logits are
  returned as float16, so the checks use the 16-bit rounding level. Weights already in
  16 bits need `half=True`.

**Returns**

- `callable`
  `f(batch) -> logits` with attributes `model_name`, `device`, `batch_size` and
  `class_names` (None; pass `class_names=` to `explain`).

**Raises**

- `OptionalDependencyError`
  When torch is not installed.
- `ValueError`
  For an unknown device or a batch_size below 1.

**Notes**

Cost: one forward pass per `batch_size` images. Licences: torchvision code is BSD-3; check
the licence of the weights you load.

**Examples**

```pycon
>>> import numpy as np, torch
>>> from shapcub import image
>>> torch.manual_seed(0)
<torch._C.Generator object at ...>
>>> net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1),
...                           torch.nn.Flatten(), torch.nn.Linear(4, 5))
>>> f = image.from_torchvision(net, device="cpu", batch_size=4)
>>> f(np.zeros((6, 16, 16, 3), np.float32)).shape
(6, 5)
```

<a id="shapcub.image.from_transformers"></a>

### `shapcub.image.from_transformers`

```python
shapcub.image.from_transformers(model, processor=None, *, device=None, batch_size=32,
    half=False)
```

Wrap a Hugging Face image classifier and its image processor as a model for explain.

The returned callable takes a float32 batch (m, H, W, 3) in [0, 1], prepares it with
`processor(images=..., do_rescale=False)` (resizing and normalising as the model was
trained; pixel values are already in [0, 1]), and returns `model(pixel_values).logits` as a
float32 array (m, K). Eval mode, `torch.inference_mode()`, fixed-size batches as in
`from_torchvision`. The class names are read from `model.config.id2label`.

**Parameters**

- `model` : transformers PreTrainedModel
  An image classification model (for example `AutoModelForImageClassification`); moved
  to `device` and put in eval mode (in place).
- `processor` : image processor or None, default None
  The model's image processor; None feeds the tensor (m, 3, H, W) unchanged.
- `device` : str, torch.device or None, default None
  None picks "cuda", else "mps", else "cpu".
- `batch_size` : int, default 32
  Images per forward pass. Pass the same `batch_size` to `explain`.
- `half` : bool, default False
  Run in float16; as in `from_torchvision` (weights converted in place, float16 logits).

**Returns**

- `callable`
  `f(batch) -> logits` with attributes `model_name`, `device`, `batch_size` and
  `class_names`.

**Raises**

- `OptionalDependencyError`
  When torch is not installed.
- `ValueError`
  For an unknown device or a batch_size below 1.

**Notes**

Cost: one forward pass per `batch_size` images. Licences: transformers is Apache-2.0;
check the licence of the checkpoint you load (its model card).

**Examples**

```pycon
>>> import numpy as np, torch, transformers
>>> from shapcub import image
>>> cfg = transformers.ViTConfig(image_size=16, patch_size=8, hidden_size=8,
...     num_hidden_layers=1, num_attention_heads=2, intermediate_size=8, num_labels=3)
>>> torch.manual_seed(0)
<torch._C.Generator object at ...>
>>> net = transformers.ViTForImageClassification(cfg)
>>> f = image.from_transformers(net, device="cpu", batch_size=4)
>>> f(np.zeros((2, 16, 16, 3), np.float32)).shape
(2, 3)
```

<a id="shapcub.image.sam_masks"></a>

### `shapcub.image.sam_masks`

```python
shapcub.image.sam_masks(image, model_id='facebook/sam-vit-base', *, points_per_batch=64,
    device=None, **pipeline_kw)
```

Masks of the objects and parts of an image from Segment Anything, for `players(masks=)`.

Runs the `transformers` mask-generation pipeline (automatic mask generation on a grid of
point prompts) and returns its masks, largest first. The masks overlap and leave pixels
uncovered; `players` turns them into players (smaller masks win, leftover pixels to the
nearest segment or to a "rest" player).

Default checkpoint: `facebook/sam-vit-base` (SAM ViT-B, Meta; licence Apache-2.0, weights
about 375 MB, downloaded once by Hugging Face). Smaller Apache-2.0 alternatives with the same
interface: `Zigeng/SlimSAM-uniform-77` (about 39 MB). Only permissively licensed checkpoints
should be used; SAM 3 (custom licence) and FastSAM or Ultralytics models (AGPL) are not
supported here.

**Parameters**

- `image` : ndarray or PIL image
  As for `players`.
- `model_id` : str, default "facebook/sam-vit-base"
  A SAM checkpoint on the Hugging Face hub (or a local directory).
- `points_per_batch` : int, default 64
  Point prompts per forward pass (memory against speed).
- `device` : str or None, default None
  None picks "cuda", else "mps", else "cpu".
- `**pipeline_kw`
  Passed to the pipeline call, for example `pred_iou_thresh=0.9`.

**Returns**

- `list of ndarray of bool`
  Masks (H, W), largest first.

**Raises**

- `OptionalDependencyError`
  When torch, transformers or pillow is not installed.

**Notes**

No call of the explained model; cost is SAM's automatic mask generation (seconds per image
on a laptop). The masks depend on the checkpoint and its version; the guarantee of an
explanation built on them is conditional on the stored segmentation (it is stored with the
explanation).

**Examples**

```pycon
>>> import numpy as np
>>> from shapcub import image
>>> img = np.zeros((64, 64, 3), np.uint8)
>>> masks = image.sam_masks(img)
>>> P = image.players(img, masks=masks)
```

<a id="shapcub.image.renderer"></a>

### `shapcub.image.renderer`

```python
shapcub.image.renderer(media)
```

The render function of an image explanation, rebuilt from its stored fields.

`render(coalition)` (a bool array (n,)) returns the image exactly as the model saw it: the
original pixels of present segments, the removal's fill in absent ones. Defined for the
built-in removals "blur", "mean", "grey", "black" and "baseline" (the baseline image is stored
in `media.arrays`); None for a user callable, which is not saved. `explain` uses the
same function, so live and loaded renders are identical. Cheap: the fill image is computed on
the first call.

**Parameters**

- `media` : MediaInfo
  `Explanation.media` of an image explanation.

**Returns**

- `callable or None`
  `render(coalition) -> ndarray float32 (H, W, 3)`.

**Raises**

- `ValueError`
  When `media` is not an image's (on the call: a coalition of the wrong length).

**Notes**

No model call; one Gaussian blur of the image on the first call for "blur".

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> from shapcub import image
>>> img = np.random.default_rng(0).random((8, 8, 3))
>>> def model(batch):
...     return batch[:, :4].mean(axis=(1, 2, 3))
>>> expl = image.explain(model, img, image.players(img, method="grid", k=4), removal="grey")
>>> render = image.renderer(expl.media)
>>> bool((render(np.array([True, False, False, False]))[4:, :] == 0.5).all())
True
```

<a id="text"></a>

## Text

Explain a prediction on a text: words, sentences or spans as players, a removal, an output, adapters.

<a id="shapcub.explain_text"></a>

### `shapcub.explain_text`

```python
shapcub.explain_text(model, text, units=None, *, unit='word', removal='auto', placeholder=None,
    output='log_odds', target=None, class_names=None, batch_size=32, budget=None,
    method='auto', max_predictions=20000, noisy=False, seed=None, scores='logits',
    output_name=None)
```

Explain a model's output on a text: words, sentences or spans are the players.

`shapcub.explain_text` is this function.

The explanation is that of a game: the players (`units`), the removal (what an absent unit
looks like) and the output (which number of the model); every guarantee holds for the game
defined by these three, and the echo and every note name them. With 14 units or fewer all
coalitions are evaluated and every number is exact for every model; above, the planner's rule is
used, with its label and checks (values from the cheaper rules are approximate on language
models, which carry interactions of high order, and the checks will often warn). Each unit's
effect alone and in full context, and each pair's interaction with the others absent and
present, are exact for every model in every case, as are `expl.triple(i, j, k)` (absent and
present).

**Parameters**

- `model` : callable or adapter
  `f(list_of_str) -> scores` of shape (m,) or (m, classes); or `from_transformers` (a
  classifier: logits, token-id removal) or `from_causal_lm` (the answer's
  log-probability).
- `text` : str
  The text.
- `units` : TextUnits or None, default None
  The players (`units`); None builds them with `unit` (aligned to the classifier's
  tokenizer for `removal="mask"`).
- `unit` : {"word", "sentence"}, default "word"
  The unit when `units` is None.
- `removal` : {"auto", "mask", "delete", "placeholder"}, default "auto"
  "auto": "mask" with a classifier adapter, "delete" for a causal LM or for sentences, else
  "placeholder". "mask" needs the classifier adapter (a plain callable receives strings: use
  `placeholder="[MASK]"`).
- `placeholder` : str or None, default None
  The string of `"placeholder"` ("…" when None).
- `output` : {"log_odds", "logit", "probability"}, default "log_odds"
  For scores (m, classes): the log-odds of the target class (its logit minus the log-sum-exp
  of the others), its logit, or its probability. For scores (m,) and for a causal LM the score
  itself (`output` is then not used).
- `target` : int, str or None, default None
  The class explained; None takes the class with the largest score on the full text (fixed
  once, never re-chosen per coalition).
- `class_names` : sequence of str or None, default None
  Class names; None uses the classifier's `id2label`.
- `batch_size` : int, default 32
  Inputs per model call (every call gets exactly this many, padded).
- `budget`, `method`, `noisy`, `seed` : see `shapcub.explain_game`
  Cost and rule options.
- `max_predictions` : int, default 20_000
  All coalitions when `2**n` fits (n <= 14); a plan costing more raises BudgetError.
- `scores` : {"logits", "probability"}, default "logits"
  What a plain callable returns for (m, classes) outputs.
- `output_name` : str or None, default None
  A short noun phrase naming the explained output, such as `'log-odds of the answer "2"'`
  (at most 80 characters). It replaces the generic words ("the model's score", or the
  class or answer words) in the echo, the table, the notes, the figure titles and the axis
  labels, and is saved with the explanation. None keeps the generic words; a function's
  `__name__` is never used to guess them.

**Returns**

- `Explanation`
  With `expl.media`: the text, the spans, labels, removal, output and `render`; see
  `model_input` for the exact model input of any coalition.

**Raises**

- `TypeError`, `ValueError`
  Bad arguments; an empty or punctuation-only text; a text the model would truncate.
- `BudgetError`
  The plan needs more than `max_predictions` model evaluations (a very long text: use
  `unit="sentence"`, a part with `units(text, spans=...)`, or `budget=`).

**Notes**

Cost: the plan's coalitions (`2**n` up to 14 units), in batches of `batch_size`, plus the
full text again in a separate call (repeatability check). For a plain callable or a classifier
adapter one more call, on the full text alone and before the plan, reads the shape of the scores
and fixes the target class (`expl.media.output_params["target_fixed_by"]`); it is not part of
`expl.n_model_calls`, which counts the calls that produced the explanation's numbers. When the
first model call predicts a run longer than 10 s, an estimate and then progress lines are
printed on stderr.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> def score(texts):                         # 'good' +1, 'not' x 'good' -2
...     out = []
...     for t in texts:
...         w = t.split()
...         out.append(1.0 * ("good" in w) - 2.0 * ("not" in w and "good" in w))
...     return np.array(out)
>>> expl = shapcub.explain_text(score, "the film was not good", removal="delete")
>>> expl.values.round(6).tolist()
[0.0, 0.0, 0.0, -1.0, 0.0]
>>> float(expl.pair_absent[3, 4])
-2.0
>>> expl.media.render(np.array([True, True, True, False, True]))
'the film was good'
```

<a id="shapcub.language.units"></a>

### `shapcub.language.units`

```python
shapcub.language.units(text, unit='word', *, tokenizer=None, spans=None, punctuation=False,
    names=None)
```

Split a text into units (the players): words, sentences, or spans given by the user.

Words: runs of Unicode word characters (letters, digits, underscore and combining marks), joined
across an apostrophe or a hyphen ("don't", "well-known") and across a point or comma between
digits ("3.14", "1,000"). Each emoji or other symbol (with its modifiers, ZWJ sequences and
flags kept whole) is a unit of its own. Punctuation is attached to no unit and always kept; with
`punctuation=True` each run of punctuation marks ("...", "!?") is a unit too. Scripts written
without spaces (Chinese, Japanese, Thai) give one word per run of letters: pass `spans=`.

Sentences: a built-in splitter. A sentence ends at ".", "!", "?", "…", "..." (or "।", "؟"),
followed by closing quotes or brackets, then white space and a sentence start (an upper-case
letter, a digit, an opening quote or bracket, a letter without case), or at "。", "！", "？"; a
blank line always ends one. It does not split after the abbreviations of a built-in
list, after single initials ("J. Smith") or dotted acronyms ("U.S."), inside decimals ("3.14"),
or before a lower-case word ("... and then"). Abbreviations that are also ordinary words count
only in their own form: titles and name parts with a capital ("Dr. Smith", "St. Louis", "Gen.
Grant", "Inc."), weekdays and months with a capital and a number next ("Jan. 5", "Sat. 3 May"),
"No.", "Fig.", "Vol.", "Art.", "Eq.", "est." in any case with a number next ("fig. 3", also
"Fig. S2", "Eq. A.3", "Vol. II"; a lone letter as in "Sec. B" is not one), "ed." in
lower case, "al." after "et"; "e.g.", "i.e.", "etc.", "vs.", "cf.", "a.m." always. So "The cat
sat. The dog ran.", "She said no. We left." and "I met Ed. He waved." are two sentences each.
Still ambiguous: such a word ending a sentence before a number ("The answer was no. 5 people
came." is one sentence), a title or street word that does end one ("along Oak Dr. The house"
is one), "etc." or "a.m." ending a sentence (not split). It does NOT handle:
abbreviations outside its list followed by a capitalised word ("esp. Five" is split), sentences
that start in lower case or end without punctuation (a single line break does not split),
quotations that contain several sentences (split inside the quote), dotted acronyms that really
end a sentence ("in the U.S. The" is not split), or languages whose sentences end otherwise. For
such texts pass `spans=`.

Spans: `spans=[(start, stop), ...]` character ranges of the text, non-empty and not
overlapping; text outside every span is always kept. `unit` is then "span".

With a `tokenizer` (a Hugging Face fast tokenizer: it must return offsets) the units are
aligned to its tokens: each unit takes every token that overlaps it (word pieces "un ##believ
##able" stay one unit), its span grows to the tokens' characters, and units that share a token
are merged into one (they could not be removed apart at token level). Special tokens and tokens
outside every unit belong to no unit and are never removed. The alignment is stored in
`token_ids`, `token_offsets` and `token_unit`.

**Parameters**

- `text` : str
  The text (at least one unit).
- `unit` : {"word", "sentence", "span"}, default "word"
  The unit; "span" needs `spans=` (which also implies it).
- `tokenizer` : tokenizer or None, default None
  A Hugging Face fast tokenizer to align the units to.
- `spans` : sequence of (int, int) or None, default None
  User-given character ranges `[start, stop)`.
- `punctuation` : bool, default False
  Words only: make each run of punctuation marks a unit.
- `names` : sequence of str or None, default None
  Your own distinct names for the units, one per unit in reading order (for example
  `("weather", "sister", "library")` for three sentences). They are the player names
  everywhere (tables, figures, `expl.triple("sister", ...)`); each unit's text stays in
  `labels` and the figures still show it. None names words and spans by their text and
  sentences "sentence k". Recorded as `params["named"] = True`. With a tokenizer that
  merges units the names no longer fit and an error is raised.

**Returns**

- `TextUnits`

**Raises**

- `TypeError`
  `text` is not a str, or the tokenizer gives no offsets (a slow tokenizer).
- `ValueError`
  Unknown `unit`, a text with no unit (empty, white space or punctuation only), bad spans;
  `names` not one distinct non-empty name per unit.

**Notes**

Cost: no model call; splitting and aligning to a tokenizer are string operations. The units
define the players of the game, so every guarantee of an explanation holds for these units.

**Examples**

```pycon
>>> from shapcub import language
>>> language.units("Dr. Smith arrived at 3.30 p.m. on Monday. It rained... Then it stopped!",
...                unit="sentence").labels
('Dr. Smith arrived at 3.30 p.m. on Monday.', 'It rained...', 'Then it stopped!')
>>> u = language.units("I love it 😀 !!", punctuation=True)
>>> u.labels
('I', 'love', 'it', '😀', '!!')
>>> language.units("not bad at all", spans=[(0, 7), (8, 14)]).names
('not bad', 'at all')
>>> u = language.units("The cat sat. The dog ran.", unit="sentence", names=("cat", "dog"))
>>> u.names, u.labels
(('cat', 'dog'), ('The cat sat.', 'The dog ran.'))
```

<a id="shapcub.language.TextUnits"></a>

### `shapcub.language.TextUnits`

```python
class shapcub.language.TextUnits
```

The players of a text: character spans into the original text, labels and names.

Built by `units`. Repeated words stay separate players: `labels` may repeat, `names`
are made distinct by position ("the (1)", "the (5)").

**Attributes**

- `text` : str
  The original text.
- `spans` : ndarray of int, shape (n, 2)
  `[start, stop)` character offsets of each unit into `text`, in reading order for words
  and sentences (as given for `spans=`).
- `labels` : tuple of str
  The text of each unit (`text[start:stop]`; may repeat).
- `names` : tuple of str
  Distinct display names ("good", "the (5)", "sentence 2").
- `unit` : str
  "word", "sentence" or "span".
- `params` : dict
  How the units were formed (JSON-ready): `unit`, `punctuation`, `tokenizer` (name or
  None), `merged` (units merged because a token straddled them).
- `token_ids`, `token_offsets`, `token_unit` : ndarray or None
  With a tokenizer: the token ids of the whole text (special tokens included, shape (L,)),
  their character offsets (L, 2) and the unit of each token (L,), -1 for tokens that belong to
  no unit (special tokens, punctuation, white space), which are never removed. None without a
  tokenizer.

**Examples**

```pycon
>>> from shapcub import language
>>> u = language.units("The film was not good, but the acting was great.")
>>> len(u), u.names[:5], u.names[-1]
(10, ('The', 'film', 'was (3)', 'not', 'good'), 'great')
>>> u.spans[4].tolist(), u.text[17:21]
([17, 21], 'good')
```

<a id="shapcub.language.from_transformers"></a>

### `shapcub.language.from_transformers`

```python
shapcub.language.from_transformers(model, tokenizer, *, max_length=None)
```

Wrap a transformers sequence classifier (and its fast tokenizer) for `explain`.

The result scores texts (`adapter(list_of_str) -> logits (m, K)`) and token ids
(`adapter.score_ids`). With it, `explain` removes units at token-id level by default
(`removal="mask"`): every token of an absent unit is replaced by the tokenizer's mask token
(the unknown token when it has none); special tokens are never removed and the text is never
re-tokenized. Inputs are padded to a fixed length with an attention mask, in fixed-size batches;
nothing is truncated (a longer text raises). torch and transformers are imported only when it
runs. The model runs on the device it is on (move it first, e.g. `model.to("mps")`); a model
in float16 gives float16 scores (the checks then use the 16-bit rounding level).

**Parameters**

- `model` : transformers model
  A sequence classifier (`AutoModelForSequenceClassification`); put in evaluation mode.
- `tokenizer` : transformers tokenizer
  Its fast tokenizer (offsets are needed to align words to tokens).
- `max_length` : int or None, default None
  The longest input; None reads it from the model's config and the tokenizer.

**Returns**

- `TextClassifier`

**Raises**

- `TypeError`
  `model` or `tokenizer` is not callable.

**Notes**

Cost: no model call until the adapter runs; each call of the adapter is one forward pass per
batch of `batch_size` padded inputs. The adapter adds no approximation: a guarantee of the
explanation holds for the game it defines (these units, this removal, this output).

**Examples**

```pycon
>>> from shapcub import language
>>> # model = AutoModelForSequenceClassification.from_pretrained(name)
>>> # tok = AutoTokenizer.from_pretrained(name)
>>> # expl = language.explain(language.from_transformers(model, tok), "not a good film")
>>> language.from_transformers is not None
True
```

<a id="shapcub.language.from_causal_lm"></a>

### `shapcub.language.from_causal_lm`

```python
shapcub.language.from_causal_lm(model, tokenizer, *, answer, template=None, reduce='sum',
    max_length=None, rival=None)
```

Wrap a causal language model: the output is a fixed answer's log-probability, teacher forced.

For each text (with `template`, the template with `{text}` replaced by it) the score is
`sum over the answer's tokens a_t of log p(a_t | prompt, a_1 .. a_(t-1))` (`reduce="mean"`
divides by their number), from one forward pass. With `rival` the score is
`log p(answer) - log p(rival)`, each teacher forced from the start of the reply after the same
prompt: the log-odds of the answer against the rival, in which an opening the two replies share
cancels (" The answer is 2" against " The answer is 3" compares the last tokens). Only the
positions that predict the reply's tokens are turned into vocabulary scores when the model
supports it (`logits_to_keep`), with the same scores as the full computation up to
floating-point rounding. The answer is tokenized once, alone; the prompt's tokens follow the
tokenizer's rules plus a BOS token in front when the tokenizer has one and does not add it.
Batches are padded on the left to a fixed length with an attention mask and position ids from
the first real token, so padding cannot change a score. Nothing is
truncated. With it, `explain` removes units by deletion by default (`"placeholder"` also
works; `"mask"` does not).

**Parameters**

- `model` : transformers model
  A causal LM (`AutoModelForCausalLM`); put in evaluation mode.
- `tokenizer` : transformers tokenizer
  Its tokenizer.
- `answer` : str
  The fixed answer (for example the model's own greedy answer, with its leading space).
- `template` : str or None, default None
  A prompt with `{text}`, e.g. `"Review: {text}\nSentiment:"`; the template is always
  kept.
- `reduce` : {"sum", "mean"}, default "sum"
  Sum or mean over the answer's tokens.
- `max_length` : int or None, default None
  The longest input; None reads it from the model's config and the tokenizer.
- `rival` : str or None, default None
  A second reply (tokenized alone, like `answer`); the score becomes the log-odds
  `log p(answer) - log p(rival)` and the explanation's output words say so ("log-odds of
  the answer 'yes' against 'no'"). Needs `reduce="sum"`; costs two forward passes per input.

**Returns**

- `CausalLMScorer`

**Raises**

- `ValueError`
  Empty answer or rival, a rival with the answer's tokens, a template without `{text}`,
  unknown `reduce`, `reduce="mean"` with a rival.

**Notes**

Cost: no model call until the scorer runs; each call is one forward pass per padded batch (the
answer's tokens are scored by teacher forcing in that pass, not generated), two with a rival.
The scorer adds no approximation: a guarantee holds for the game defined by the units, the
removal and this output.

**Examples**

```pycon
>>> from shapcub import language
>>> # lm = AutoModelForCausalLM.from_pretrained(name); tok = AutoTokenizer.from_pretrained(name)
>>> # scorer = language.from_causal_lm(lm, tok, answer=" positive",
>>> #                                  template="Review: {text}\nSentiment:")
>>> # expl = language.explain(scorer, "The plot was thin but the acting was superb.",
>>> #                         unit="sentence")
>>> language.from_causal_lm is not None
True
```

<a id="shapcub.language.model_input"></a>

### `shapcub.language.model_input`

```python
shapcub.language.model_input(expl, coalition)
```

What the model received for a coalition: token ids for `removal="mask"`, else the string.

For `"mask"` the int64 ids (special tokens included) with every token of an absent unit
replaced by the mask (or unknown) token id. For `"delete"` and `"placeholder"` the rendered
text, with a causal language model the full prompt (the template filled; the answer's tokens
follow it). For a causal language model with a rival reply (`from_causal_lm(...,
rival=...)`) a dict `{"answer": prompt + answer, "rival": prompt + rival}`: the two texts
the model was teacher forced on (each reply's tokens are those of the reply tokenized alone).

**Parameters**

- `expl` : Explanation or MediaInfo
  A text explanation (or its `media`).
- `coalition` : array of bool (n,), or sequence of player names or positions
  The players present.

**Returns**

- `str`, `ndarray of int64`, `or dict of str to str`

**Raises**

- `ValueError`
  Not a text explanation, or a removal this function cannot rebuild.

**Notes**

Cost: no model call; the input is rebuilt from the stored fields (`media`).

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> def score(texts):
...     w = [t.split() for t in texts]
...     return np.array([1.0 * ("good" in x) - 2.0 * ("not" in x and "good" in x) for x in w])
>>> expl = shapcub.explain_text(score, "not good at all", removal="delete")
>>> shapcub.language.model_input(expl, ["good", "all"])
'good all'
```

<a id="shapcub.language.renderer"></a>

### `shapcub.language.renderer`

```python
shapcub.language.renderer(media)
```

The render function of a text explanation's `media` (built-in removals; else None).

`render(coalition)` (a bool array (n,)) returns the text as the model saw it: absent units
deleted (white space tidied), replaced by the placeholder, or, for `"mask"`, every token of an
absent unit shown as the mask token's text (the exact ids are `model_input`). It reads
only the stored fields, so a loaded explanation renders exactly as the live one;
`shapcub.persist` calls it on load. Imports nothing optional.

**Parameters**

- `media` : MediaInfo
  `expl.media` of a text explanation.

**Returns**

- `callable or None`
  None for another modality or an unknown removal.

**Raises**

- `ValueError`
  From the returned function, for a coalition whose length is not the number of units.

**Notes**

Cost: no model call; rendering is a string operation on the stored fields.

**Examples**

```pycon
>>> import numpy as np
>>> from shapcub import language
>>> from shapcub._types import MediaInfo
>>> media = MediaInfo(modality="text", input="not bad, really",
...     players=np.array([[0, 3], [4, 7], [9, 15]]), player_labels=("not", "bad", "really"),
...     player_kind="word", player_params={}, removal="delete", removal_params={},
...     output="score", output_params={})
>>> language.renderer(media)(np.array([True, False, True]))
'not, really'
```

<a id="results"></a>

## Results

What a call returns: values, parts, guarantee labels, checks.

<a id="shapcub.Explanation"></a>

### `shapcub.Explanation`

```python
class shapcub.Explanation
```

The Shapley values of one prediction, with their parts, guarantee labels and checks.

Returned by `explain` for one row (and by `es[i]` for a row of a data set). All
numbers are in the units of the explained output. Typing `expl` prints a summary (what
was explained, against which reference, by which method at which cost, and the verdict);
`print(expl)` prints the table of values and parts.

Each value is split into three parts that add up to it:

* **alone**: the feature's effect on its own, with every other feature absent (replaced by
  background values). Exact for every model.
* **pairs**: half of each pair interaction the feature takes part in, read with all other
  features absent. Exact for every model.
* **3+ groups**: the remainder, from groups of 3 or more features. It carries all of the
  error of the values when the method is a rule outside its exactness class.

**Attributes**

- `values` : ndarray, shape (n,)
  The Shapley values. They add up to `prediction - baseline` (with `adjust=True`).
- `raw_values` : ndarray, shape (n,)
  The rule's output before the efficiency gap was spread over the features.
- `prediction` : float
  The explained output for the row, averaged over the background rows (it equals the
  model's output when features act only through the model). Exact for every model.
- `baseline` : float
  The average explained output over the background rows. Exact for every model.
- `efficiency_gap` : float
  `sum(raw_values) - (prediction - baseline)`, measured. Rounding only inside the
  exactness class; a larger gap is a warning, not an error bound.
- `alone`, `full_context` : ndarray, shape (n,)
  Each feature's effect with all other features absent, and with all present. Exact for
  every model.
- `pairs_part`, `higher_part` : ndarray, shape (n,) or None
  The pairs and 3+ groups parts (None for methods without the order split).
- `pair_absent`, `pair_present` : ndarray, shape (n, n) or None
  Pair interaction effects with all other features absent, and with all present. Exact
  for every model.
- `pair_index` : ndarray, shape (n, n) or None
  The pairwise interaction index, under its own guarantee label (`guarantees`).
- `standard_error` : ndarray, shape (n,) or None
  Estimated standard error of each value (sampling methods only).
- `guarantees` : dict of str to str
  Guarantee label of each field, for example `{"values": "exact if interaction order
  <= 4", "alone": "exact for every model", ...}`. When the output was not repeatable,
  every label reads "not repeatable: no guarantee".
- `verdict` : Verdict
  The checks in words; see `Verdict`.
- `plan` : Plan
  The plan the row was explained with.
- `method` : str
  The method used ("enumeration", "hybrid", "hermite(a,b)", "permutation", "trivial").
- `feature_names` : list of str
  Player names (group names for groups).
- `feature_values` : ndarray of object
  The row's values (a tuple per group).
- `n_evaluations`, `n_predictions`, `n_model_calls`, `background_rows` : int
  Cost of this explanation (`n_model_calls` is None for a row of a data set, whose
  calls are shared).
- `levels` : dict
  For the hybrid rule: the nested rules' raw values (used by the checks).
- `provenance` : dict
  Versions, method, parameters and a hash of the background, for reproducibility.
- `media` : MediaInfo or None
  For an image or text explanation: the input, the players, the removal and the output
  that define the explained game (every guarantee holds for that game). None for tabular
  explanations.

**See Also**

- `ExplanationSet` : the results of several rows.

**Notes**

Nothing on an Explanation calls the model again: views, texts, tables and conversions read
the stored results.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> (expl.values.round(3) + 0.0).tolist()
[0.124, -0.051, -0.008, 0.0]
>>> (expl.alone.round(3) + 0.0).tolist()           # x1 and x2 alone
[0.124, 0.044, 0.088, 0.0]
>>> (expl.pairs_part.round(3) + 0.0).tolist()      # half of the x1 x x2 interaction each
[0.0, -0.096, -0.096, 0.0]
>>> expl.method, expl.n_evaluations, expl.n_model_calls
('enumeration', 16, 1)
```

Do not read a feature with value near 0 as unused by the model from a rule's output alone:
outside the exactness class small values carry leaked error. "alone" and "pairs" are exact
for every model.

<a id="expl.difference"></a>

### `expl.difference` (property)

```python
expl.difference
```

`prediction - baseline` (float), the amount the values share; exact for every model.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> bool(np.isclose(expl.values.sum(), expl.difference))
True
```

<a id="expl.interaction_total"></a>

### `expl.interaction_total` (property)

```python
expl.interaction_total
```

`full_context - alone` per feature, ndarray (n,). Exact for every model.

How much the feature's effect changes when every other feature is present instead of
absent: the sum of all interactions it takes part in, at the full coalition.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> (expl.interaction_total.round(3) + 0.0).tolist()
[0.0, -0.191, -0.191, 0.0]
```

<a id="expl.output_label"></a>

### `expl.output_label` (property)

```python
expl.output_label
```

Name of the explained output as used on axes, for example "P(class 1)" (str).

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> expl.output_label
'model output'
```

<a id="expl.units"></a>

### `expl.units` (property)

```python
expl.units
```

Units of the explained output (str), from `units=` or the output kind.

`units=` applies to regression models and plain functions of rows (default "units of the
target" and "units of the output"); classifier outputs have fixed units, and
`explain_game` reports "game units".

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> shapcub.explain(f, X[0], X).units
'units of the output'
>>> shapcub.Explainer(f, X, units="euros")(X[0]).units
'euros'
```

<a id="expl.base_values"></a>

### `expl.base_values` (property)

```python
expl.base_values
```

Alias of `baseline` under shap's name (float).

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> expl.base_values == expl.baseline
True
```

<a id="expl.data"></a>

### `expl.data` (property)

```python
expl.data
```

The row's values as floats under shap's name, ndarray (n,); NaN for text and groups.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> expl.data.round(3).tolist()
[0.126, -0.132, 0.64, 0.105]
```

<a id="expl.display_data"></a>

### `expl.display_data` (property)

```python
expl.display_data
```

The row's values as display strings under shap's name (list of str, or None).

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> expl.display_data
['0.126', '−0.132', '0.64', '0.105']
```

<a id="expl.coalition_table"></a>

### `expl.coalition_table`

```python
expl.coalition_table()
```

The coalitions that were evaluated and the explained output on each.

This is the raw material every number of the explanation was computed from.

**Returns**

- `coalitions` : ndarray of bool, shape (m, n)
  One row per coalition; True marks the features kept from `x`.
- `values` : ndarray of float, shape (m,)
  The explained output of each coalition, averaged over the background rows.

**Raises**

- `ValueError`
  For a row of a data set (`es[i]`): the tables are not kept there; explain the row
  on its own.

**Notes**

No model call; copies of the stored arrays. Useful to recompute the values with
another method, for example the rules in `shapcub.rules`.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> S, v = expl.coalition_table()
>>> S.shape, v.shape
((16, 4), (16,))
```

<a id="expl.triple"></a>

### `expl.triple`

```python
expl.triple(i, j, k)
```

The interaction of three players, with the others absent and present, and its index.

`absent` is the third difference over the 8 coalitions of the triple with every other
player absent: `v(ijk) - v(ij) - v(ik) - v(jk) + v(i) + v(j) + v(k) - v(empty)`;
`present` is the same with every other player present. Both are exact for every model.
`index` is the Shapley interaction index of the triple, given when all coalitions
were evaluated, else None.

**Parameters**

- `i`, `j`, `k` : int or str
  Three different players, by position or name.

**Returns**

- `Triple`
  `absent`, `present`, `index`, their `guarantees`, the 16 `coalitions`
  used and the explained `outputs` on them.

**Raises**

- `ValueError`
  Fewer than 3 players, a player given twice, a row of a data set (its coalitions
  are not kept), or coalitions the plan did not evaluate while no game is attached.
- `FeatureNameError`
  An unknown player name (a `KeyError`).

**Notes**

No model call when the plan evaluated the coalitions of size 3 and n - 3 (all
coalitions: up to 14 players for images and texts, up to 20 by default for tables).
The other rules evaluate sizes up to 2 and from n - 2 only, so each new triple needs
the triple itself and the others alone: 2 more evaluations of the game, made here when
the game is still attached (`explain_game(..., keep_game=True)`, or an image or text
explanation in the session that made it) and counted in `extra_evaluations`, in the
echo and in the notes. Otherwise the error says to explain again with all coalitions.

**Examples**

A game with one three-way term: its interaction is 1 with the others absent or present.

```pycon
>>> import numpy as np, shapcub
>>> def v(S):
...     return 1.0 * (S[:, 0] & S[:, 1] & S[:, 2]) + 0.5 * S[:, 3]
>>> expl = shapcub.explain_game(v, 5, feature_names=list("abcde"))
>>> t = expl.triple("a", "b", "c")
>>> t.absent, t.present, t.index
(1.0, 1.0, 1.0)
>>> t.guarantees["index"]
'exact for every model'
```

<a id="expl.interactions"></a>

### `expl.interactions`

```python
expl.interactions(order=3, top=10)
```

A table of the largest interactions among groups of `order` players.

With all coalitions evaluated, the Shapley interaction index of every group of that
size is computed and the `top` largest are listed with their values with the others
absent and present. With a rule (order 3 only), the candidates are the triples formed
from the largest pairs, listed with their values with the others absent and present
(the index needs all coalitions).

**Parameters**

- `order` : int, default 3
  Group size, at least 2 (2 lists the pairs).
- `top` : int, default 10
  Number of groups listed, at least 1.

**Returns**

- `pandas.DataFrame or list of dict`
  One row per group, largest first (by `|index|`, else by the larger of
  `|absent|` and `|present|`): `players` (positions), `absent`, `present`,
  `index` (NaN when not available), indexed by `"a × b × c"`.
  `df.attrs["guarantees"]` maps each column to its guarantee label. Without pandas,
  a list of dicts with the same keys plus `"group"` and `"guarantees"`.

**Raises**

- `TypeError`
  `order` or `top` is not an int.
- `ValueError`
  `order` below 2 or above the number of players, `top < 1`, an order above 3
  without all coalitions, a row of a data set, or coalitions the plan did not evaluate
  while no game is attached.

**Notes**

No model call with all coalitions (fast Moebius transforms of the stored table).
With a rule, 2 game evaluations per candidate triple that the plan did not evaluate,
made when the game is attached (at most `4 * top` candidates) and stated in the echo
and the notes. The absent and present values are exact for every model; the index is
exact for every model and exists only with all coalitions.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> def v(S):
...     return 2.0 * (S[:, 0] & S[:, 2] & S[:, 4]) + 0.3 * (S[:, 1] & S[:, 3])
>>> expl = shapcub.explain_game(v, 6, feature_names=list("abcdef"))
>>> rows = expl.interactions(order=3, top=2)       # a pandas DataFrame
>>> list(rows.index)[0], float(rows["index"].iloc[0])
('a × c × e', 2.0)
```

<a id="shapcub.ExplanationSet"></a>

### `shapcub.ExplanationSet`

```python
class shapcub.ExplanationSet
```

The Shapley values of N rows, explained with one plan; global views without model calls.

Returned by `explain` or an `Explainer` for several rows. Per-row results are
stored as arrays of N rows (`values` is (N, n)). Typing `es` prints a summary;
`es.plot()` draws reliance (mean absolute value) beside a beeswarm; `es.text()`
describes the set in words; `es[i]` is the `Explanation` of row `i`.

Global views are reductions of the stored rows. Their intervals are over rows: they show
how much another sample of rows would move a mean, not an estimation error of the values.

**Attributes**

- `values`, `raw_values`, `alone`, `full_context` : ndarray, shape (N, n)
  As on `Explanation`, one row per explained row.
- `pairs_part`, `higher_part`, `standard_error` : ndarray, shape (N, n) or None
  As on `Explanation`.
- `prediction`, `baseline`, `efficiency_gap` : ndarray, shape (N,)
  Per row.
- `pairs` : PairStore
  Pair quantities. Which are kept per row depends on `max_result_memory` (tier "full",
  "index", "sums" or "none", see `plan.pair_storage`).
- `data` : ndarray, shape (N, n)
  Feature values as floats (NaN for text and groups); `codes` and `categories` hold
  the categories.
- `index` : list
  Row labels (the DataFrame index, or positions).
- `verdict` : SetVerdict
  How many rows warned and which checks fired; `print(es.verdict)`.
- `guarantees` : dict of str to str
  Guarantee label of each field (demoted when any row's output was not repeatable).
- `plan` : Plan
  The plan of the run, with its data-set lines.
- `n_model_calls`, `n_predictions` : int
  Cost of the whole run.

**See Also**

- `Explanation` : one row.

**Notes**

Views, texts, tables, `es[i]` and row subsets cost no model call.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> len(es), es.values.shape
(20, (20, 4))
>>> es.verdict.n_warned
0
>>> type(es[3]).__name__, len(es[:5])
('Explanation', 5)
```

<a id="es-getitem"></a>

### `es[rows]`

```python
es[rows]
```

One row as an `Explanation`, or a subset of rows as an `ExplanationSet`.

Rows are selected by position, as in numpy; features cannot be selected this way.

**Parameters**

- `rows` : int, slice, list of int, or bool array
  An int gives the row's `Explanation` (`row_label` set, no coalition
  table, `n_model_calls` None). A slice, a list of positions or a boolean mask of
  length N gives a set of those rows.

**Returns**

- `Explanation or ExplanationSet`

**Raises**

- `TypeError`
  A tuple such as `es[:, "age"]` (feature subsets do not add up to the difference;
  the message names what to use instead), a bool, or another type.
- `IndexError`
  A position out of range.

**Notes**

No model call. A subset recomputes pair means from per-row tables; if the set kept
only their sums (large sets, see `max_result_memory`), pair views of the subset raise
`ValueError` naming the memory needed.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> es[0].row_label, len(es[es.prediction > 0])
(0, 6)
```

<a id="es.row_verdict"></a>

### `es.row_verdict`

```python
es.row_verdict(i)
```

The `Verdict` of row `i`, rebuilt from its stored check record.

Use it to read why a row in `es.verdict.worst_rows` or `es.warned` was flagged.

**Parameters**

- `i` : int
  Row position, 0 to N - 1 (negative positions count from the end).

**Returns**

- `Verdict`
  The same verdict the row would have had if explained on its own with the same plan.

**Raises**

- `IndexError`
  `i` out of range (the message of `es[i]`).
- `TypeError`
  `i` is not an int.

**Notes**

No model call.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> es.row_verdict(0).status
'no_warning'
```

<a id="es.cohort"></a>

### `es.cohort`

```python
es.cohort(labels)
```

Split the set into one set per label.

Useful to compare cohorts, for example the views of rows predicted positive and negative.

**Parameters**

- `labels` : sequence of length N, or a feature name or position
  One label per row (for example `model.predict(X) > 0.5`), or a feature whose
  display strings serve as labels (useful for categorical features).

**Returns**

- `dict of str to ExplanationSet`
  Keys are `str(label)`, in order of first appearance.

**Raises**

- `ValueError`
  `labels` has the wrong length.
- `FeatureNameError`
  No feature with that name (a `KeyError`; the message suggests close names).

**Notes**

No model call. Each subset is a row selection (see `es[rows]`).

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> groups = es.cohort(X[:20, 3] > 0)
>>> {k: len(v) for k, v in groups.items()}
{'True': 13, 'False': 7}
```

<a id="es.warned"></a>

### `es.warned` (property)

```python
es.warned
```

Which rows have a fired check, ndarray of bool (N,).

A row without a fired check is not proven exact; see `row_verdict`.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> int(es.warned.sum())
0
```

<a id="es.interaction_total"></a>

### `es.interaction_total` (property)

```python
es.interaction_total
```

`full_context - alone` per row and feature, ndarray (N, n). Exact for every model.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> es.interaction_total.shape
(20, 4)
```

<a id="es.base_values"></a>

### `es.base_values` (property)

```python
es.base_values
```

Alias of `baseline` under shap's name, ndarray (N,).

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> es.base_values.shape
(20,)
```

<a id="es.display"></a>

### `es.display` (property)

```python
es.display
```

Feature values as display strings, ndarray of str (N, n), built on demand.

Numbers with 3 significant digits, categories in full.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> es.display[0].tolist()
['0.126', '−0.132', '0.64', '0.105']
```

<a id="es.display_data"></a>

### `es.display_data` (property)

```python
es.display_data
```

Alias of `display` under shap's name, ndarray of str (N, n).

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> es.display_data.shape
(20, 4)
```

<a id="es.output_label"></a>

### `es.output_label` (property)

```python
es.output_label
```

Name of the explained output as used on axes (str).

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> es.output_label
'model output'
```

<a id="es.units"></a>

### `es.units` (property)

```python
es.units
```

Units of the explained output (str).

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> es.units
'units of the output'
```

<a id="shapcub.Plan"></a>

### `shapcub.Plan`

```python
class shapcub.Plan
```

The method chosen before any model call, with its cost, guarantee and reasons.

Returned by `plan` and `Explainer.plan`, and kept on every result
(`expl.plan`, `es.plan`). `print(plan)` shows the method, why it was chosen, the
cost in coalitions, predictions and model calls, the guarantee and the alternatives;
`details` adds the table of every option and the lower bound.

**Attributes**

- `n` : int
  Number of players (features, a group counted once).
- `background_rows` : int
  Background rows used (after `max_background`).
- `method` : str
  The canonical name: "trivial" (one feature), "enumeration" (all coalitions), "hybrid",
  "hermite(a,b)" or "permutation". Every spelling `method=` accepts maps to it:
  "H(2,2)" and "hermite(2,2)" give "hermite(2,2)" (printed "end-layer rule H(2,2)"), and
  "enumeration" is printed "all coalitions". Any of these names can be passed back as
  `method=plan.method`.
- `params` : dict
  Parameters of the method, for example `{"a": 2, "b": 1}` or `{"seed": None}`.
- `n_evaluations` : int
  Coalitions per row, the empty and full coalitions included.
- `n_predictions` : int
  Predictions per row: `n_evaluations * background_rows`.
- `guarantee` : Guarantee
  `guarantee.label` (for example "exact if interaction order <= 4"), `.kind`,
  `.order` and `.words`.
- `row`, `reason` : str
  The decision rule that applied and the reason in words.
- `notes` : tuple of str
  Notes such as a subsampled background or a tree ensemble.
- `options` : tuple of PlanOption
  The alternatives: `name`, `n_evaluations` and `guarantee_short`.
- `lower_bound_order4` : int
  Fewest coalitions with which any method that sees the model only through coalition
  values can be exact for every model of interaction order 4 or less.
- `budget`, `goal`, `assume_order`, `noisy`
  The options the plan was made with.
- `output_kind` : str
  "probability", "log_odds", "margin", "prediction" or "game".
- `n_rows`, `n_model_calls`, `coalitions_per_call`, `result_bytes`, `pair_storage`
  Data-set lines (None for one row): rows, model calls of the whole run, coalitions per
  call, memory of the results, and which pair tables a set keeps ("full", "index",
  "sums" or "none").
- `n_columns` : int or None
  Columns of the input (more than `n` when groups are used).

**Examples**

```pycon
>>> import shapcub
>>> p = shapcub.plan(14, budget=1000)
>>> p.method, p.n_evaluations, p.lower_bound_order4
('hybrid', 466, 184)
>>> print(p)
shapcub plan · 14 features · background of 1 row
  method        hybrid rule
...
```

<a id="plan.details"></a>

### `plan.details`

```python
plan.details()
```

The plan text followed by the table of every option and the lower bound.

Use it to compare the cost and guarantee of the alternatives before choosing one.

**Returns**

- `str`
  `str(plan)`, then one line per option (coalitions per row, predictions,
  guarantee; `*` marks the chosen one), the lower bound for order 4 and the scope of
  the benchmark behind the hybrid rule.

**Notes**

No model call.

**Examples**

```pycon
>>> import shapcub
>>> text = shapcub.plan(14, budget=1000).details()
>>> [line for line in text.splitlines() if line.startswith("* ")]
['* hybrid             466           466   exact if interaction order <= 4']
```

<a id="shapcub.Verdict"></a>

### `shapcub.Verdict`

```python
class shapcub.Verdict
```

The result of the checks of one explained row, in plain words.

Every explained row is checked from the same model calls (no extra cost). The checks look for
signs that the explained output lies outside the method's exactness class: values that do not
add up, two rules that disagree, pair checks above the rounding level, a threshold-like
output, a large sampling error, or an output that changes for the same input. They can only
warn: a verdict without warning does not prove the values exact, and nothing certifies them.

`print(verdict)` gives the headline, the remedy and one sentence per fired check;
`long` adds the benchmark context of the hybrid rule.

**Attributes**

- `status` : {"no_warning", "warning", "fallback"}
  "warning": a check fired; "fallback": the output behaves like a threshold and the
  values should not be read (use `method="permutation"`).
- `headline` : str
  One sentence; also the text of the `ShapcubWarning`.
- `remedy` : str
  What to do next, or "" when nothing is needed.
- `checks` : tuple of Check
  Every check and note that applies, fired or not: `id` (D0 to D6 checks, I1 to I6
  notes), `fired`, `statistic`, `threshold`, `sentence` and `source`.

**Examples**

A product of six features is outside the hybrid rule's class (order 4 or less):

```pycon
>>> import warnings
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(60, 8))
>>> def f(Z):
...     return np.prod(Z[:, :6], axis=1) + Z.sum(axis=1)
>>> with warnings.catch_warnings():
...     warnings.simplefilter("ignore")
...     expl = shapcub.explain(f, X[0], X, method="hybrid")
>>> expl.verdict.status
'warning'
>>> print(expl.verdict.headline)
WARNING: interactions of 5 or more features detected; the values are approximate.
>>> [c.id for c in expl.verdict.checks if c.fired and c.id.startswith("D")]
['D2', 'D3']
```

<a id="verdict.long"></a>

### `verdict.long`

```python
verdict.long()
```

The verdict text with the benchmark context of the hybrid rule added.

For the hybrid rule this adds what the authors' benchmark measured (black-box models up
to 16 features, tree models up to 101, features replaced independently) and that this
describes those models, not a bound for yours. For other methods it equals
`str(verdict)`.

**Returns**

- `str`
  Lines of text, wrapped at 100 columns.

**Notes**

No model call: the text is built from the stored checks.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 8))
>>> expl = shapcub.explain(lambda Z: Z.sum(axis=1), X[0], X, method="hybrid")
>>> print(expl.verdict)
No warning: no check detected interactions outside the exactness class of the hybrid rule
(exact if interaction order <= 4). This does not prove the values exact.
>>> "benchmark" in expl.verdict.long()
True
```

<a id="verdict.warnings"></a>

### `verdict.warnings` (property)

```python
verdict.warnings
```

The sentences of the checks that fired, one string per check (list of str).

Empty when no check fired, which does not prove the values exact. Notes (I1 to I6) are
not included; see `str(verdict)` for them.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> expl = shapcub.explain(lambda Z: Z[:, 0] * Z[:, 1], X[0], X)
>>> expl.verdict.warnings
[]
```

<a id="local-views"></a>

## Local views

Figures of one explanation (matplotlib; no model call).

<a id="expl.plot"></a>

### `expl.plot` (property)

```python
expl.plot
```

The figures of this explanation: call it, or pick a view (needs matplotlib).

`expl.plot()` draws the default composite; `expl.plot.bars()`,
`.waterfall()`, `.ledger()` and `.context()` draw one view each. Typing
`expl.plot` lists them. Every view returns a matplotlib Figure and costs no model
call. `width=6.5` (inches) draws a figure for a paper's page, `width=3.3` for a
column: the type keeps its size, never below 7 pt. `width=` sets only the width; a
figure taller than a page (9 in) warns, and `max_display=` (and `top=`) shorten it.
`compact=True` draws lower rows and `title=False` leaves out the title (a paper's
caption carries it): for a figure in a paper, `width=6.5, compact=True, title=False`.
See `shapcub.plots.LocalPlots`.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> fig = expl.plot(notes=False)
>>> type(fig).__name__
'Figure'
```

<a id="shapcub.plots.LocalPlots"></a>

### `shapcub.plots.LocalPlots`

```python
class shapcub.plots.LocalPlots
```

The figures of one explanation: `expl.plot()` and `expl.plot.<view>()`.

Calling the accessor draws the composite (bars with their parts above the largest pair
interactions); each method draws one view. Every view returns a matplotlib Figure, needs
matplotlib and costs no model call. Typing `expl.plot` lists the views. The same
functions exist as `shapcub.plots.bars(expl, ...)` and so on.

Common to all views: the title states the result, the subtitle names the scale and the
reference rows, each panel names its unit. The figure is clean; how it was computed and
what is guaranteed is printed as notes (`fig.notes`) and drawn only with
`annotations=True`. Numbers below 100 times their rounding level print as 0 and are
not drawn.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> expl = shapcub.explain(lambda Z: Z[:, 0] + Z[:, 1] * Z[:, 2], X[0], X)
>>> fig = expl.plot(notes=False)
>>> fig.savefig("explanation.png")
```

<a id="expl.plot-call"></a>

### `expl.plot()`

```python
expl.plot(*, ax=None, width=None, compact=False, title=True, theme='auto', show=False,
    annotations=False, notes=True, max_display=10, split=True, top=8, share=0.9, xlim=None)
```

Draw the default figure: contribution bars above the largest pair interactions.

The bars show each feature's net contribution with its three parts beneath (see
`bars`); the lower panel shows the leading pairs (see `ledger`). The two
panels share one x scale when the extent of the pair panel's data is 0.5 to 1.5 times
that of the bars; otherwise each has its own scale and ticks. When the pair indices are
all at the rounding level, or the method computes no pair tables, the figure has the bars
only and the notes say why.
In "fallback" status (threshold-like output) the context view is drawn above the bars
instead: the contributions should not be read then.

**Parameters**

- `annotations` : bool, default False
  Also draw the guarantee words under the legend entries, the explanation's
  `Explanation.text` as a caption and the verdict (a card when it warns). The
  default figure is clean: no method, guarantee or warning words in it.
- `notes` : bool, default True
  Print the notes once: what the figure shows, the method and its cost, the guarantee
  labels, the verdict, the short text, shortened labels and parts too small to draw.
  The same text is `fig.notes`; False prints nothing.
- `max_display` : int, default 10
  Features drawn as bars; the rest are summed in one row "r other features", a net
  bar only (its summed parts are in the notes).
- `split` : bool, default True
  Draw the three parts under each bar.
- `top` : int, default 8
  Most pairs in the lower panel.
- `share` : float, default 0.9
  The lower panel shows the fewest pairs whose absolute indices reach this share of
  the total (at most `top`).
- `xlim` : tuple of float or None, default None
  Shared x-axis limits; None fits the data and the printed numbers.
- `ax` : sequence of Axes or None, default None
  One Axes per panel (two with the pair panel or in fallback status, else one).
- `width` : float or None, default None
  Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
  type keeps its size (no text below 7 pt) and the layout reflows. None: the
  default width. At least 3 in; ignored, with a warning, when `ax` is given.
- `compact` : bool, default False
  Draw the rows at the least height that keeps every text legible and apart,
  with thinner bars and lanes and tighter spaces (the type keeps its size), so
  that the figure takes less of a page. Ignored, with a warning, with `ax`.
- `title` : bool, default True
  Draw the title and subtitle; False leaves them out and gives their space back
  (the notes keep them), for a paper whose caption carries the title. For a
  figure in a paper: `width=6.5, compact=True, title=False`.
- `theme` : {"auto", "light", "dark"}, default "auto"
  Colour theme; "auto" follows matplotlib's current background.
- `show` : bool, default False
  Also show the figure with `plt.show()`.

**Returns**

- `matplotlib.figure.Figure`
  Save it with `fig.savefig(path)` (200 dpi). `fig.notes` holds the notes.

**Raises**

- `TypeError`
  An unknown keyword, or `text=` (removed: use `annotations=True`).
- `ValueError`
  `ax` with the wrong number of Axes.
  Also `width` below 3 in, the smallest this view supports.
- `OptionalDependencyError`
  matplotlib is not installed (an `ImportError`).

**Notes**

No model call. Read the bar lengths under the values' guarantee label (in the notes);
"on its own" and "+ in pairs" are exact for every model, and any error of a rule sits
in "+ in groups of 3+".

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> fig = expl.plot(max_display=3, notes=False)
>>> len(fig.axes) >= 2
True
```

<a id="expl.plot.bars"></a>

### `expl.plot.bars`

```python
expl.plot.bars(*, max_display=10, split=True, ax=None, width=None, compact=False, title=True,
    xlim=None, theme='auto', show=False, annotations=False, notes=True)
```

Bars of the contributions, each with its three parts beneath.

One row per feature, largest absolute contribution first. The thick bar is the net
contribution. Beneath it three thin lanes chain its parts: the feature on its own
(exact for every model), + its share of pair interactions (exact for every model),
+ the remainder from groups of 3 or more features, which ends exactly at the end of
the bar. Each lane takes its own direction colour, since a part can push the other way.

What to read: the sign and size of each contribution, and whether it comes from the
feature on its own or from interactions. What not to conclude: a contribution is not a
causal effect, and a small one from a rule outside its exactness class does not show
that the model ignores the feature; the "+ in groups of 3+" lane carries all of the
rule's error.

**Parameters**

- `max_display` : int, default 10
  Features drawn; the rest are summed in one row "r other features", a net bar only
  (its summed parts are in the notes).
- `split` : bool, default True
  Draw the three lanes; False draws the bars only (with standard-error whiskers for
  sampling methods).
- `xlim` : tuple of float or None, default None
  x-axis limits; None fits the data and the printed numbers.
- `ax` : matplotlib Axes or None, default None
  Draw into this Axes of your own figure; None creates a new figure.
- `width` : float or None, default None
  Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
  type keeps its size (no text below 7 pt) and the layout reflows. None: the
  default width. At least 3 in; ignored, with a warning, when `ax` is given.
- `compact` : bool, default False
  Draw the rows at the least height that keeps every text legible and apart,
  with thinner bars and lanes and tighter spaces (the type keeps its size), so
  that the figure takes less of a page. Ignored, with a warning, with `ax`.
- `title` : bool, default True
  Draw the title and subtitle; False leaves them out and gives their space back
  (the notes keep them), for a paper whose caption carries the title. For a
  figure in a paper: `width=6.5, compact=True, title=False`.
- `theme` : {"auto", "light", "dark"}, default "auto"
  Colour theme; "auto" follows matplotlib's current background.
- `annotations` : bool, default False
  Also draw the guarantee words, the text as a caption and the verdict.
- `notes` : bool, default True
  Print the notes once (also `fig.notes`); False prints nothing.
- `show` : bool, default False
  Also show the figure with `plt.show()` (for scripts). In a notebook the returned
  Figure displays by itself.

**Returns**

- `matplotlib.figure.Figure`
  Save it with `fig.savefig(path)`.

**Raises**

- `ValueError`
  `width` below 3 in, the smallest this view supports.
- `TypeError`
  An unknown keyword.
- `OptionalDependencyError`
  matplotlib is not installed (an `ImportError`).

**Notes**

No model call.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> fig = expl.plot.bars(max_display=2, notes=False)
>>> type(fig).__name__
'Figure'
```

<a id="expl.plot.waterfall"></a>

### `expl.plot.waterfall`

```python
expl.plot.waterfall(*, max_display=10, ax=None, width=None, compact=False, title=True,
    xlim=None, theme='auto', show=False, annotations=False, notes=True)
```

Waterfall from the reference average to the prediction, one step per feature.

The first row is the reference average, each following row adds one feature's
contribution (largest absolute value first), and the last row is the prediction; the
steps add up to the difference. With `adjust=False` a grey final step shows the raw
rule's gap.

What not to conclude: the order of the steps is by size, not a sequence in which
features act; another order gives the same values.

**Parameters**

- `max_display` : int, default 10
  Features drawn as steps; the rest are summed in one step.
- `xlim` : tuple of float or None, default None
  x-axis limits; None fits the data and the printed numbers.
- `ax` : matplotlib Axes or None, default None
  Draw into this Axes of your own figure; None creates a new figure.
- `width` : float or None, default None
  Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
  type keeps its size (no text below 7 pt) and the layout reflows. None: the
  default width. At least 3 in; ignored, with a warning, when `ax` is given.
- `compact` : bool, default False
  Draw the rows at the least height that keeps every text legible and apart,
  with thinner bars and lanes and tighter spaces (the type keeps its size), so
  that the figure takes less of a page. Ignored, with a warning, with `ax`.
- `title` : bool, default True
  Draw the title and subtitle; False leaves them out and gives their space back
  (the notes keep them), for a paper whose caption carries the title. For a
  figure in a paper: `width=6.5, compact=True, title=False`.
- `theme` : {"auto", "light", "dark"}, default "auto"
  Colour theme; "auto" follows matplotlib's current background.
- `annotations` : bool, default False
  Also draw the guarantee words, the text as a caption and the verdict.
- `notes` : bool, default True
  Print the notes once (also `fig.notes`); False prints nothing.
- `show` : bool, default False
  Also show the figure with `plt.show()` (for scripts). In a notebook the returned
  Figure displays by itself.

**Returns**

- `matplotlib.figure.Figure`
  Save it with `fig.savefig(path)`.

**Raises**

- `ValueError`
  `width` below 3 in, the smallest this view supports.
- `TypeError`
  An unknown keyword.
- `OptionalDependencyError`
  matplotlib is not installed (an `ImportError`).

**Notes**

No model call.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> type(expl.plot.waterfall(notes=False)).__name__
'Figure'
```

<a id="expl.plot.ledger"></a>

### `expl.plot.ledger`

```python
expl.plot.ledger(*, top=8, share=0.9, ax=None, width=None, compact=False, title=True,
    xlim=None, theme='auto', show=False, annotations=False, notes=True)
```

The interaction ledger: the leading pairs, with and without the other features.

One row per pair, largest absolute pair index first. A stem runs from the pair's
interaction effect with all other features absent (open circle) to the effect with all
present (filled circle), each in its direction colour; an ink tick marks the pairwise
interaction index. The three numbers are printed in columns at the right.

What to read: which pairs interact and how much the context changes that. What not to
conclude: the index is one summary between the two ends, not a third measurement; a
long stem means the pair's effect depends on the other features.

**Parameters**

- `top` : int, default 8
  Most pairs drawn.
- `share` : float, default 0.9
  Draw the fewest pairs whose absolute indices reach this share of the total (at most
  `top`); the rest are summed in a last row.
- `xlim` : tuple of float or None, default None
  x-axis limits; None fits the data and the printed numbers.
- `ax` : matplotlib Axes or None, default None
  Draw into this Axes of your own figure; None creates a new figure.
- `width` : float or None, default None
  Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
  type keeps its size (no text below 7 pt) and the layout reflows. None: the
  default width. At least 3 in; ignored, with a warning, when `ax` is given.
- `compact` : bool, default False
  Draw the rows at the least height that keeps every text legible and apart,
  with thinner bars and lanes and tighter spaces (the type keeps its size), so
  that the figure takes less of a page. Ignored, with a warning, with `ax`.
- `title` : bool, default True
  Draw the title and subtitle; False leaves them out and gives their space back
  (the notes keep them), for a paper whose caption carries the title. For a
  figure in a paper: `width=6.5, compact=True, title=False`.
- `theme` : {"auto", "light", "dark"}, default "auto"
  Colour theme; "auto" follows matplotlib's current background.
- `annotations` : bool, default False
  Also draw the guarantee words, the text as a caption and the verdict.
- `notes` : bool, default True
  Print the notes once (also `fig.notes`); False prints nothing.
- `show` : bool, default False
  Also show the figure with `plt.show()` (for scripts). In a notebook the returned
  Figure displays by itself.

**Returns**

- `matplotlib.figure.Figure`
  Save it with `fig.savefig(path)`.
  When every pair index is at the rounding level, a small figure with one line saying
  so.

**Raises**

- `ValueError`
  No pair tables: the method does not evaluate the pair coalitions (H(a, 1),
  H(1, b), sampling), or `interactions=False`, or a row of a large data set.
  Also `width` below 3 in, the smallest this view supports.
- `TypeError`
  An unknown keyword.
- `OptionalDependencyError`
  matplotlib is not installed (an `ImportError`).

**Notes**

No model call.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> type(expl.plot.ledger(top=3, notes=False)).__name__
'Figure'
```

<a id="expl.plot.context"></a>

### `expl.plot.context`

```python
expl.plot.context(*, max_display=10, ax=None, width=None, compact=False, title=True, xlim=None,
    theme='auto', show=False, annotations=False, notes=True)
```

Each feature's effect on its own and in full context, both exact for every model.

For each feature: an open circle at its effect with all other features absent ("on
its own") and a filled circle at its effect with all other features present ("in full
context"), joined by a stem, in direction colours, with both numbers at the right.
Features are ranked by the size of both. This view needs no assumption on the model
and is the one to read when the verdict says the output behaves like a threshold.

What not to conclude: neither end is the Shapley value; the value lies in between only
in simple cases.

**Parameters**

- `max_display` : int, default 10
  Features drawn.
- `xlim` : tuple of float or None, default None
  x-axis limits; None fits the data and the printed numbers.
- `ax` : matplotlib Axes or None, default None
  Draw into this Axes of your own figure; None creates a new figure.
- `width` : float or None, default None
  Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
  type keeps its size (no text below 7 pt) and the layout reflows. None: the
  default width. At least 3 in; ignored, with a warning, when `ax` is given.
- `compact` : bool, default False
  Draw the rows at the least height that keeps every text legible and apart,
  with thinner bars and lanes and tighter spaces (the type keeps its size), so
  that the figure takes less of a page. Ignored, with a warning, with `ax`.
- `title` : bool, default True
  Draw the title and subtitle; False leaves them out and gives their space back
  (the notes keep them), for a paper whose caption carries the title. For a
  figure in a paper: `width=6.5, compact=True, title=False`.
- `theme` : {"auto", "light", "dark"}, default "auto"
  Colour theme; "auto" follows matplotlib's current background.
- `annotations` : bool, default False
  Also draw the guarantee words, the text as a caption and the verdict.
- `notes` : bool, default True
  Print the notes once (also `fig.notes`); False prints nothing.
- `show` : bool, default False
  Also show the figure with `plt.show()` (for scripts). In a notebook the returned
  Figure displays by itself.

**Returns**

- `matplotlib.figure.Figure`
  Save it with `fig.savefig(path)`.

**Raises**

- `ValueError`
  `width` below 3 in, the smallest this view supports.
- `TypeError`
  An unknown keyword.
- `OptionalDependencyError`
  matplotlib is not installed (an `ImportError`).

**Notes**

No model call.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> type(expl.plot.context(notes=False)).__name__
'Figure'
```

<a id="image-figures"></a>

## Image figures

Figures of an image explanation: expl.plot() and expl.plot.<view>() call these.

<a id="shapcub.media_plots.MediaPlots"></a>

### `shapcub.media_plots.MediaPlots`

```python
class shapcub.media_plots.MediaPlots
```

The figures of an image or text explanation: `expl.plot()` and `expl.plot.<view>()`.

Calling the accessor draws the composite of the modality (images: the original beside the
value overlay, then the largest pair interactions with a thumbnail per pair; text: the
highlighted text, then the pair ledger). The views of the modality are methods; the tabular
views `bars`, `waterfall`, `ledger` and `context` are inherited and name the segments
or units. Every view returns a matplotlib Figure, needs matplotlib and costs no model call.
Typing `expl.plot` lists the views.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> img = np.random.default_rng(0).random((24, 32, 3))
>>> P = shapcub.image.players(img, method="grid", k=(2, 2))
>>> def model(batch):                       # how bright the right half is
...     return batch[:, :, 16:].mean(axis=(1, 2, 3))
>>> expl = shapcub.explain_image(model, img, P, removal="grey")
>>> type(expl.plot).__name__
'MediaPlots'
>>> fig = expl.plot.pair(0, 1, notes=False)
```

<a id="shapcub.media_plots.image_plot"></a>

### `shapcub.media_plots.image_plot`

```python
shapcub.media_plots.image_plot(expl, *, top=8, share=0.9, triples=False, top_triples=5,
    ax=None, width=None, compact=False, title=True, theme='auto', show=False,
    annotations=False, notes=True)
```

The default figure of an image explanation (`expl.plot()`).

The image beside its value overlay, then "Largest pair interactions": one dumbbell row per pair
(others absent, others present, pair index) that starts with a thumbnail of the image with the
two segments outlined, and the three numbers in columns. In the overlay the image is greyed and
lightened; each segment is filled in the direction colour of its contribution (warm raises the
output, cool lowers it) with an opacity proportional to its size (0.6 for the largest), and a
numbered chip names it. `triples=True` adds the largest three-way interactions.

**Parameters**

- `expl` : Explanation
  An image explanation (`expl.media.modality == "image"`).
- `top` : int, default 8
  Most pair rows.
- `share` : float, default 0.9
  The fewest pairs whose absolute indices reach this share of the total (at most `top`).
- `triples` : bool, default False
  Also draw the largest three-way interactions (`expl.interactions(order=3)`). Without all
  coalitions this evaluates the missing coalitions of the candidate triples with the game kept
  for the session (said in the notes), or raises ValueError when no game is kept.
- `top_triples` : int, default 5
  Most triple rows.
- `ax` : sequence of two Axes or None, default None
  Draw the image and the overlay into these Axes of your figure (the pair rows are then not
  drawn; the notes say so); None composes a figure.
- `width` : float or None, default None
  Figure width in inches (6.5 for a page, 3.3 for a column; at least 3); type keeps its size.
- `compact` : bool, default False
  Lower rows and smaller thumbnails, for a paper.
- `title` : bool, default True
  Draw the title and subtitle (False: the notes keep them).
- `theme` : {"auto", "light", "dark"}, default "auto"
  Colour theme of the figure; the photo itself is not themed.
- `show` : bool, default False
  Also show the figure with `plt.show()`.
- `annotations` : bool, default False
  Also draw the guarantee words, the short text and the verdict.
- `notes` : bool, default True
  Print the notes once (also `fig.notes`); False prints nothing.

**Returns**

- `matplotlib.figure.Figure`

**Raises**

- `ValueError`
  Not an image explanation; `width` below 3 in; `ax` not two Axes; `triples=True`
  without all coalitions and without the game.
- `OptionalDependencyError`
  matplotlib is not installed (an `ImportError`).

**Notes**

No model call, except with `triples=True` and a rule that did not evaluate the coalitions the
triples need (two per triple, in one call of the kept game, counted in the notes and the echo).

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> img = np.random.default_rng(0).random((24, 32, 3))
>>> P = shapcub.image.players(img, method="grid", k=(2, 2))
>>> def model(batch):                     # how bright the left half is
...     return batch[:, :, :16].mean(axis=(1, 2, 3))
>>> expl = shapcub.explain_image(model, img, P, removal="grey")
>>> fig = expl.plot(notes=False)
>>> type(fig).__name__
'Figure'
```

<a id="shapcub.media_plots.image_overlay"></a>

### `shapcub.media_plots.image_overlay`

```python
shapcub.media_plots.image_overlay(expl, *, ax=None, width=None, compact=False, title=True,
    theme='auto', show=False, annotations=False, notes=True)
```

The value overlay of an image explanation (`expl.plot.overlay()`).

The image, greyed and lightened, with each segment filled in the direction colour of its
contribution (warm raises the output, cool lowers it) at an opacity proportional to its size
(0.6 for the largest; none below the rounding level), hairline boundaries and a numbered chip
per segment placed where the segment is widest. The legend row keys the colours with the range.

**Parameters**

- `expl` : Explanation
  An image explanation (`expl.media.modality == "image"`).
- `ax` : Axes or None, default None
  Draw into this Axes of your figure; None composes a figure.
- `width`, `compact`, `title`, `theme`, `show`, `annotations`, `notes`
  As for `image_plot`.

**Returns**

- `matplotlib.figure.Figure`

**Raises**

- `ValueError`
  Not an image explanation, or `width` below 3 in.

**Notes**

No model call.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> img = np.random.default_rng(0).random((24, 32, 3))
>>> P = shapcub.image.players(img, method="grid", k=(2, 2))
>>> def model(batch):
...     return batch[:, :, :16].mean(axis=(1, 2, 3))
>>> expl = shapcub.explain_image(model, img, P, removal="grey")
>>> type(expl.plot.overlay(notes=False)).__name__
'Figure'
```

<a id="shapcub.media_plots.image_links"></a>

### `shapcub.media_plots.image_links`

```python
shapcub.media_plots.image_links(expl, *, ax=None, width=None, compact=False, title=True,
    theme='auto', show=False, annotations=False, notes=True)
```

The largest pair interactions as links between the segments (`expl.plot.links()`).

Over the greyed image with the segment chips, each pair whose index is above the rounding level
and at least 10 % of the largest (at most 8 pairs) is a link between the two chips: its width
grows with |pair index| (1 to 7 px), its colour is the direction (warm: the pair raises the
output together). A link that would pass over a chip it does not join bends around it. The
list beside the image gives each link's pair index.

**Parameters**

- `expl` : Explanation
  An image explanation (`expl.media.modality == "image"`).
- `ax` : Axes or None, default None
  Draw into this Axes of your figure (the list is then only in the notes).
- `width`, `compact`, `title`, `theme`, `show`, `annotations`, `notes`
  As for `image_plot`.

**Returns**

- `matplotlib.figure.Figure`

**Raises**

- `ValueError`
  Not an image explanation, no pair tables, or `width` below 3 in.

**Notes**

No model call. A link cannot show the pair's effect with the others absent and present; the
composite's rows and `MediaPlots.pair` do.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> img = np.random.default_rng(0).random((24, 32, 3))
>>> P = shapcub.image.players(img, method="grid", k=(2, 2))
>>> def model(batch):                     # segments 1 and 4 matter together
...     return batch[:, :12, :16].mean(axis=(1, 2, 3)) * batch[:, 12:, 16:].mean(axis=(1, 2, 3))
>>> expl = shapcub.explain_image(model, img, P, removal="grey")
>>> type(expl.plot.links(notes=False)).__name__
'Figure'
```

<a id="shapcub.media_plots.image_pair"></a>

### `shapcub.media_plots.image_pair`

```python
shapcub.media_plots.image_pair(expl, i, j, *, ax=None, width=None, compact=False, title=True,
    theme='auto', show=False, annotations=False, notes=True)
```

The pair card of segments i and j (`expl.plot.pair(i, j)`).

Two rows, the other segments absent and present, of four cells each: neither of the two, only
i, only j, both. Each cell is the input as the model saw it (`media.render` of that
coalition; nothing greyed or recoloured), with the output the explanation stored for it; the two
segments are outlined, solid when present and dashed when absent. Each row states its
interaction, both − only i − only j + neither (`expl.pair_absent` and `expl.pair_present`),
and the title the pair index. All eight coalitions are part of every plan, so the card makes no
model call.

**Parameters**

- `expl` : Explanation
  An image explanation (`expl.media.modality == "image"`).
- `i`, `j` : int or str
  The two segments, by position or name ("segment 3").
- `ax` : sequence of 8 Axes or None, default None
  Draw the cells into these Axes (others absent first); None composes a figure.
- `width`, `compact`, `title`, `theme`, `show`, `annotations`, `notes`
  As for `image_plot`.

**Returns**

- `matplotlib.figure.Figure`
  `fig.notes` lists every cell's output.

**Raises**

- `ValueError`
  Not an image explanation; the same segment twice; no render function (a loaded explanation
  whose removal was a callable); `width` below 3 in.

**Notes**

No model call: the eight coalitions are part of every plan and their outputs are stored. The
row interactions are exact for every model.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> img = np.random.default_rng(0).random((24, 32, 3))
>>> P = shapcub.image.players(img, method="grid", k=(2, 2))
>>> def model(batch):
...     return batch[:, :12].mean(axis=(1, 2, 3))
>>> expl = shapcub.explain_image(model, img, P, removal="grey")
>>> fig = expl.plot.pair(0, 1, notes=False)
>>> type(fig).__name__
'Figure'
```

<a id="shapcub.media_plots.image_triple"></a>

### `shapcub.media_plots.image_triple`

```python
shapcub.media_plots.image_triple(expl, i, j, k, *, ax=None, width=None, compact=False,
    title=True, theme='auto', show=False, annotations=False, notes=True)
```

The triple card of segments i, j and k (`expl.plot.triple(i, j, k)`).

As the pair card, with eight cells per row (every subset of the three, the others absent, then
present), each drawn as the model saw it with its stored output, and each row's three-way
interaction (`expl.triple(i, j, k).absent` and `.present`); the title gives the triple index
when all coalitions were evaluated. Under a rule the two coalitions a triple needs beyond the
plan are evaluated with the game kept for the session (said in the notes).

**Parameters**

- `expl` : Explanation
  An image explanation (`expl.media.modality == "image"`).
- `i`, `j`, `k` : int or str
  The three segments, by position or name; drawn in the order of their positions.
- `ax` : sequence of 16 Axes or None, default None
  Draw the cells into these Axes; None composes a figure.
- `width`, `compact`, `title`, `theme`, `show`, `annotations`, `notes`
  As for `image_plot`.

**Returns**

- `matplotlib.figure.Figure`

**Raises**

- `ValueError`
  As `image_pair`; also a rule without the kept game (see `Explanation.triple`).

**Notes**

No model call with all coalitions; under a rule, at most two model evaluations (one call of the
kept game) for the coalitions of sizes 3 and n - 3, said in the notes and counted in the echo.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> img = np.random.default_rng(0).random((24, 32, 3))
>>> P = shapcub.image.players(img, method="grid", k=(2, 2))
>>> expl = shapcub.explain_image(lambda b: b.min(axis=(1, 2, 3)), img, P, removal="grey")
>>> type(expl.plot.triple(0, 1, 2, notes=False)).__name__
'Figure'
```

<a id="text-figures"></a>

## Text figures

Figures of a text explanation: expl.plot() and expl.plot.<view>() call these.

<a id="shapcub.media_plots.text_plot"></a>

### `shapcub.media_plots.text_plot`

```python
shapcub.media_plots.text_plot(expl, *, top=8, share=0.9, triples=False, top_triples=4,
    bars=True, ax=None, width=None, compact=False, title=True, theme='auto', show=False,
    annotations=False, notes=True)
```

The composite of a text explanation: the highlighted text, then the pair ledger.

The text is wrapped to the figure width; each unit (word, sentence or span) is highlighted in
the direction colour (warm raises the output, cool lowers it) with a fill whose share of the
colour is proportional to the unit's \|value\| (at most 0.6, so the text stays readable), and
a small bar under it whose length is the value on one scale for all units (bars counter the
bias of long words; a positive bar sits above the hairline zero, a negative one below it).
Punctuation and text outside every unit are drawn in muted ink. Below, "Largest pair
interactions": one dumbbell row per pair (others absent, others present, pair index) with the
three numbers, each labelled with the two units' names and an excerpt of the text in which they
are marked. `triples=True` adds the largest three-way interactions.

**Parameters**

- `expl` : Explanation
  A text explanation (`expl.media.modality == "text"`).
- `top` : int, default 8
  Most pairs in the ledger.
- `share` : float, default 0.9
  The ledger shows the fewest pairs whose \|index\| reach this share of the total.
- `triples` : bool, default False
  Also draw the largest three-way interactions (`expl.interactions(order=3)`). With a
  rule that did not evaluate every coalition this evaluates two coalitions per candidate
  triple with the kept game (the notes say how many).
- `top_triples` : int, default 4
  Most triples drawn.
- `bars` : bool, default True
  Draw the bar under each unit.
- `ax` : Axes or sequence of Axes, optional
  Draw into the caller's axes: the text into the first, the pair ledger into the second.
- `width` : float, optional
  Figure width in inches (6.5 a page, 3.3 a column); the type keeps its size, the text wraps.
- `compact` : bool, default False
  Tighter lines and rows (for a paper).
- `title` : bool, default True
  Draw the title and subtitle (the notes keep them when False).
- `theme` : {"auto", "light", "dark"}, default "auto"
- `show` : bool, default False
- `annotations` : bool, default False
  Draw the guarantee words, the short text and the verdict into the figure.
- `notes` : bool, default True
  Print the notes (also `fig.notes`): what is drawn, the game (players, removal,
  output), the method, the guarantees, the verdict, and the largest units and pairs in words.

**Returns**

- `matplotlib.figure.Figure`

**Raises**

- `ValueError`
  Not a text explanation; `width` below 3 in; `ax` with the wrong number of Axes.
- `TypeError`
  An unknown keyword.
- `OptionalDependencyError`
  matplotlib is not installed (an `ImportError`).

**Notes**

No model call, except `triples=True` under a rule (two coalitions per candidate triple, with
the kept game). Read the highlights and bars under the values' guarantee label, which holds
for the game defined by these players, this removal and this output. Right-to-left scripts
are not supported (drawn left to right in stored order); characters without a glyph in the
fonts (most emoji) are drawn as empty boxes; the notes say both.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> def score(texts):
...     w = [set(t.split()) for t in texts]
...     return np.array([1.0 * ("good" in s) - 2.0 * ({"not", "good"} <= s) for s in w])
>>> expl = shapcub.explain_text(score, "the plot was not good at all", removal="delete")
>>> fig = expl.plot(notes=False)
>>> "Largest pairs: not × good (index −2.0" in " ".join(fig.notes.split())
True
```

<a id="shapcub.media_plots.text_arcs"></a>

### `shapcub.media_plots.text_arcs`

```python
shapcub.media_plots.text_arcs(expl, *, top=6, min_share=0.1, ax=None, width=None,
    compact=False, title=True, theme='auto', show=False, annotations=False, notes=True)
```

The largest pair interactions as arcs over the text.

Each arc joins two units; its width is proportional to the pair index's absolute value and
its colour is the index's direction (warm: the pair together adds to the output beyond the two
units' separate effects; cool: it takes away). The value is printed at the top of the arc.
Only pairs above the rounding level and at least `min_share` of the largest are drawn, at
most `top`. On a wrapped text, two units on different lines are joined by two halves of one
arc: one leaves the first unit towards the right edge of the text, the other comes in from the
left edge to the second; each half carries the value and the partner's name.

**Parameters**

- `expl` : Explanation
  A text explanation with pair indices.
- `top` : int, default 6
  Most arcs.
- `min_share` : float, default 0.1
  Smallest \|index\| drawn, as a share of the largest.
- `ax`, `width`, `compact`, `title`, `theme`, `show`, `annotations`, `notes`
  As in `text_plot`.

**Returns**

- `matplotlib.figure.Figure`

**Raises**

- `ValueError`
  Not a text explanation, or one without pair indices; `width` below 3 in.
- `OptionalDependencyError`
  matplotlib is not installed (an `ImportError`).

**Notes**

No model call. The pair index's guarantee label (in the notes) holds for the game defined by
these players, this removal and this output; `expl.plot()` gives each pair's two contexts.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> def score(texts):
...     w = [set(t.split()) for t in texts]
...     return np.array([1.0 * ("good" in s) - 2.0 * ({"not", "good"} <= s) for s in w])
>>> expl = shapcub.explain_text(score, "the plot was not good at all", removal="delete")
>>> fig = expl.plot.arcs(notes=False)
>>> "not × good" in fig.notes
True
```

<a id="shapcub.media_plots.text_pair"></a>

### `shapcub.media_plots.text_pair`

```python
shapcub.media_plots.text_pair(expl, i, j, *, context=None, ax=None, width=None, compact=False,
    title=True, theme='auto', show=False, annotations=False, notes=True)
```

The text pair card of units i and j: the eight inputs behind the pair, with their outputs.

Two blocks, others absent and others present, with one row per coalition of the pair (neither,
only i, only j, both): the text exactly as the model received it (`media.render` of that
coalition: absent units as the mask token or the placeholder, or deleted, with a small mark
under the gap), the two units in semibold ink, text made by the removal in muted ink, and the
stored output. Under each block the pair's interaction in that context (both − only i −
only j + neither). All eight are evaluations the plan already made. With deletion, the block
with the others absent says once that every other unit is deleted, and the marks (keyed in
the legend row) show only where one of the pair's units was deleted.

**Parameters**

- `expl` : Explanation
  A text explanation.
- `i`, `j` : int or str
  The two units (positions or names, e.g. `"good (10)"`).
- `context` : None, "full" or int, default None
  "full": the whole strings; an int: that much context around the pair's units (and around
  the places where one of them was deleted), counted in words for word units and in units
  (neighbouring sentences or spans) for sentence and span units; each stretch left out is
  one […] and the full strings are in `fig.card`. A row with neither unit keeps only that
  context (with 0, just […]). None: "full" up to 40 units, else 8 words or 1 unit.
- `ax`, `width`, `compact`, `title`, `theme`, `show`, `annotations`, `notes`
  As in `text_plot`.

**Returns**

- `matplotlib.figure.Figure`
  `fig.card` holds the coalitions, the input strings, the outputs and the two interactions.

**Raises**

- `ValueError`
  Not a text explanation; the same unit twice; `context` not "full", None or a count;
  no `media.render` (a user-supplied removal of a loaded explanation); `width` below
  3.3 in.
- `FeatureNameError`
  A unit name that does not exist (with suggestions).

**Notes**

No model call: the eight outputs are stored. The interactions with others absent and present
are exact for every model, for the game defined by these players, this removal and this output.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> def score(texts):
...     w = [set(t.split()) for t in texts]
...     return np.array([1.0 * ("good" in s) - 2.0 * ({"not", "good"} <= s) for s in w])
>>> expl = shapcub.explain_text(score, "the plot was not good at all", removal="delete")
>>> fig = expl.plot.pair("not", "good", notes=False)
>>> fig.card["inputs"][3], float(fig.card["absent"])
('not good', -2.0)
```

<a id="shapcub.media_plots.text_triple"></a>

### `shapcub.media_plots.text_triple`

```python
shapcub.media_plots.text_triple(expl, i, j, k, *, context=None, ax=None, width=None,
    compact=False, title=True, theme='auto', show=False, annotations=False, notes=True)
```

The text triple card of units i, j and k: the sixteen inputs behind the triple, with outputs.

As `text_pair` with eight rows per block (every subset of the three units, others absent
and others present) and under each block the three-way interaction in that context (inclusion
and exclusion over the eight outputs); with all coalitions evaluated, also the triple's
Shapley interaction index. The values are those of `expl.triple(i, j, k)`; with a rule the
two missing coalitions are evaluated with the kept game (the notes say so).

**Parameters**

- `expl` : Explanation
  A text explanation.
- `i`, `j`, `k` : int or str
  The three units (positions or names).
- `context`, `ax`, `width`, `compact`, `title`, `theme`, `show`, `annotations`, `notes`
  As in `text_pair`.

**Returns**

- `matplotlib.figure.Figure`
  `fig.card` holds the coalitions, the input strings, the outputs and the two interactions.

**Raises**

- `ValueError`
  Not a text explanation; a unit twice; fewer than 3 units; no `media.render`; the two
  missing coalitions are needed and no game is kept (explain again with all coalitions).
- `FeatureNameError`
  A unit name that does not exist (with suggestions).

**Notes**

No model call with all coalitions evaluated; under a rule, the two coalitions of size 3 and
n - 3 the plan did not make are evaluated with the kept game (the notes say so). The
three-way interactions are exact for every model, for the game defined by these players, this
removal and this output.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> def score(texts):
...     w = [set(t.split()) for t in texts]
...     return np.array([1.5 * ({"not", "bad", "all"} <= s) - 1.0 * ("bad" in s) for s in w])
>>> expl = shapcub.explain_text(score, "not bad at all", removal="delete")
>>> fig = expl.plot.triple("not", "bad", "all", notes=False)
>>> float(fig.card["absent"])
1.5
```

<a id="shapcub.compare_cards"></a>

### `shapcub.compare_cards`

```python
shapcub.compare_cards(explanations, group, *, labels=None, rows='both', context=None,
    width=None, compact=False, title=True, theme='auto', show=False, annotations=False,
    notes=True)
```

One pair's (or triple's) cards under two or more outputs of one input, one under the other.

The same group of players explained for several outputs of the same model input (two questions
about one photo, two answers to one prompt): each explanation gets a heading with its output's
name (or its label) and its pair or triple index, then the rows "every other player absent"
and "every other player present", each with its interaction and formula and the cells
(images) or texts (text) exactly as the model saw them, with their stored outputs. One key
serves every card.
The explanations must share the input, the players and the removal (only the output differs);
otherwise a ValueError says what differs. Numbers follow the cards' rule: interactions and
indices with the decimals of the cell outputs, 2 to 3 significant digits.

**Parameters**

- `explanations` : sequence of Explanation
  Two or more image or text explanations of the same input, players and removal.
- `group` : sequence of 2 or 3 int or str
  The pair or triple, by position or name (e.g. `("left cat", "right cat")`).
- `labels` : sequence of str or None, default None
  A heading per explanation (e.g. `["Q1 'Is there a cat?'", "Q2 'How many cats?'"]`); the
  output's name follows it when it fits. None: the output's name alone.
- `rows` : {"both", "absent", "present"}, default "both"
  Draw both rows of each card, or only the one with the other players absent or present.
- `context` : None, "full" or int, default None
  Text only, as in `text_pair`: how much of each text is shown around the group.
- `width` : float or None, default None
  Figure width in inches (6.5 for a page; at least 3.3); type keeps its size.
- `compact`, `title`, `theme`, `show`, `annotations`, `notes`
  As for `image_pair` and `text_pair`.

**Returns**

- `matplotlib.figure.Figure`
  `fig.cards` holds, per explanation, its coalitions, outputs, interactions and index.

**Raises**

- `ValueError`
  Fewer than two explanations; not image or text explanations; a different input, other
  players or another removal; the same player twice; `rows` or `labels` not accepted;
  `width` too narrow.
- `TypeError`
  `explanations` or `labels` not a sequence.

**Notes**

No model call when every explanation evaluated all coalitions (or the pair's eight, which every
plan has); a triple under a rule evaluates its two missing coalitions with each kept game, as
`expl.triple` does. The interactions are exact for every model, for the game defined by these
players, this removal and each output.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> img = np.random.default_rng(0).random((24, 32, 3))
>>> P = shapcub.image.players(img, method="grid", k=(2, 2))
>>> def left(b):                          # how bright the left half is
...     return b[:, :, :16].mean(axis=(1, 2, 3))
>>> a = shapcub.explain_image(left, img, P, removal="grey")
>>> b = shapcub.explain_image(lambda b: b.min(axis=(1, 2, 3)), img, P, removal="grey")
>>> fig = shapcub.compare_cards([a, b], (0, 1), labels=["left half", "darkest"], notes=False)
>>> len(fig.cards)
2
```

<a id="global-views"></a>

## Global views

Figures of a data set (matplotlib; no model call).

<a id="es.plot"></a>

### `es.plot` (property)

```python
es.plot
```

The figures of the data set: call it, or pick a view (needs matplotlib).

`es.plot()` draws reliance beside the beeswarm and prints the notes (the method, the
guarantees and the text; `notes=False` prints nothing); `es.plot.importance()`,
`.beeswarm()`, `.dependence(feature)`, `.interactions()`, `.waterfall()`,
`.compare(rows)` and
`.group_difference(mask)` draw one view each. Typing `es.plot` lists them. Every
view returns a matplotlib Figure and costs no model call. `width=6.5` (inches) draws
a figure for a paper's page, `width=3.3` for a column (bars-like views; the two-panel
views need 4.5 in): the type keeps its size, never below 7 pt. `width=` sets only the
width; a figure taller than a page (9 in) warns, and `max_display=` (and `top=`)
shorten it. `compact=True` draws lower rows (the views with a row per feature or pair
list) and `title=False` leaves out the title (a paper's caption carries it): for a
figure in a paper, `width=6.5, compact=True, title=False`.
See `shapcub.plots_global.GlobalPlots`.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> type(es.plot(notes=False)).__name__
'Figure'
```

<a id="shapcub.plots_global.GlobalPlots"></a>

### `shapcub.plots_global.GlobalPlots`

```python
class shapcub.plots_global.GlobalPlots
```

The figures of a data set: `es.plot()` and `es.plot.<view>()`.

Calling the accessor draws the summary (reliance beside the beeswarm); each method draws one
view. Every view returns a matplotlib Figure, needs matplotlib and costs no model call: views
are reductions of the stored rows. The figure is clean; how it was computed, what is
guaranteed and the verdict are printed as notes (`notes=False` prints nothing, the text is
also `fig.notes`) and drawn into the figure with `annotations=True`. Typing `es.plot`
lists the views. shap's names (`bar`, `bars`, `scatter`, `heatmap`, `force`) raise
`AttributeError` naming the view to use instead.

Common keywords: `rows` (an int, slice, list or boolean mask) restricts a view to some
rows; `highlight=i` marks row `i`; `features` picks features by name or position.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> es = shapcub.explain(lambda Z: Z[:, 0] + Z[:, 1] * Z[:, 2], X[:20], X)
>>> fig = es.plot(notes=False)
>>> es.plot.bar
Traceback (most recent call last):
...
AttributeError: es.plot has no 'bar'; use es.plot.importance() (reliance, shap's global bar)
```

<a id="es.plot-call"></a>

### `es.plot()`

```python
es.plot(*, ax=None, width=None, title=True, theme='auto', show=False, annotations=False,
    notes=True, max_display=20, split=True, ci=0.95, rows=None, features=None, highlight=None,
    xlim=None)
```

Draw the default figure: reliance with its parts beside the beeswarm.

Left: `importance`; right: `beeswarm`, on the same feature rows. The global
text (`ExplanationSet.text`) is printed in the notes, and drawn under the figure
with `annotations=True`.

**Parameters**

- `max_display` : int, default 20
  Features drawn.
- `split` : bool, default True
  Draw the split of reliance into alone, pairs and 3+ groups.
- `ci` : float or None, default 0.95
  Level of the intervals over rows; None draws none.
- `rows` : int, slice, list or bool array, or None, default None
  Only these rows.
- `features` : list of str or int, or None, default None
  Only these features.
- `highlight` : int or None, default None
  Mark this row in both panels.
- `xlim` : tuple of float or None, default None
  x-axis limits of the beeswarm.
- `ax` : sequence of two Axes or None, default None
  Draw into these Axes (importance, beeswarm).
- `width` : float or None, default None
  Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
  type keeps its size (no text below 7 pt) and the layout reflows. None: the
  default width. At least 4.5 in; ignored, with a warning, when `ax` is given.
- `title` : bool, default True
  Draw the title and subtitle; False leaves them out and gives their space back
  (the notes keep them), for a paper whose caption carries the title. For a
  figure in a paper: `width=6.5, title=False`.
- `theme` : {"auto", "light", "dark"}, default "auto"
  Colour theme.
- `show` : bool, default False
  Also show the figure with `plt.show()`.
- `annotations` : bool, default False
  Draw the guarantee labels, the text and the verdict into the figure.
- `notes` : bool, default True
  Print the notes of the figure once (also `fig.notes`); False prints nothing.

**Returns**

- `matplotlib.figure.Figure`
  Save it with `fig.savefig(path)`.

**Raises**

- `TypeError`
  An unknown keyword, or `text=` (replaced by `annotations=`).
- `ValueError`
  `ax` with the wrong number of Axes, or an invalid `rows` or `ci`.
  Also `width` below 4.5 in, the smallest this view supports.
- `OptionalDependencyError`
  matplotlib is not installed (an `ImportError`).

**Notes**

No model call.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> type(es.plot(max_display=3, notes=False)).__name__
'Figure'
```

<a id="es.plot.importance"></a>

### `es.plot.importance`

```python
es.plot.importance(*, max_display=20, split=True, ci=0.95, rows=None, features=None,
    highlight=None, ax=None, width=None, compact=False, title=True, xlim=None, theme='auto',
    show=False, annotations=False, notes=True)
```

Reliance per feature (mean absolute value over rows), with its parts and intervals.

Each slate bar is a feature's reliance: the mean over rows of the absolute value, that is
how much the output moves with the feature, not how much accuracy depends on it. It carries
the values' guarantee. Beneath it, the same three parts as the local bars (on its own,
+ in pairs, + in groups of 3+), averaged after turning each row's value to point right:
they add up to the reliance and can be negative. The whisker is a bootstrap interval over
rows: how much another sample of rows would move the mean, not an estimation error.
Features whose difference in reliance has an interval containing 0 cannot be ranked
apart: they are listed in the notes and joined by a bracket marked ≈ with
`annotations=True`, as is the gap share line (reliance below it is not evidence that the
model uses the feature).

**Parameters**

- `max_display` : int, default 20
  Features drawn; the rest are summed up in one row.
- `split` : bool, default True
  Draw the three parts.
- `ci` : float or None, default 0.95
  Interval level, in (0, 1); None draws no intervals and finds no ties.
- `rows` : int, slice, list or bool array, or None, default None
  Only these rows.
- `features` : list of str or int, or None, default None
  Only these features.
- `highlight` : int or None, default None
  Ring row `highlight`'s absolute values on the bars.
- `xlim` : tuple of float or None, default None
  x-axis limits; None fits the data and the printed numbers.
- `ax` : matplotlib Axes or None, default None
  Draw into this Axes of your own figure; None creates a new figure.
- `width` : float or None, default None
  Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
  type keeps its size (no text below 7 pt) and the layout reflows. None: the
  default width. At least 3 in; ignored, with a warning, when `ax` is given.
- `compact` : bool, default False
  Draw the rows at the least height that keeps every text legible and apart,
  with thinner bars and lanes and tighter spaces (the type keeps its size), so
  that the figure takes less of a page. Ignored, with a warning, with `ax`.
- `title` : bool, default True
  Draw the title and subtitle; False leaves them out and gives their space back
  (the notes keep them), for a paper whose caption carries the title. For a
  figure in a paper: `width=6.5, compact=True, title=False`.
- `theme` : {"auto", "light", "dark"}, default "auto"
  Colour theme; "auto" follows matplotlib's current background.
- `show` : bool, default False
  Also show the figure with `plt.show()` (for scripts). In a notebook the returned
  Figure displays by itself.
- `annotations` : bool, default False
  Draw the guarantee labels, the tie brackets, the gap share line, the text and the
  verdict into the figure.
- `notes` : bool, default True
  Print the notes of the figure once (also `fig.notes`); False prints nothing.

**Returns**

- `matplotlib.figure.Figure`
  Save it with `fig.savefig(path)`.

**Raises**

- `TypeError`
  An unknown keyword.
- `ValueError`
  An invalid `rows` or a `ci` outside (0, 1).
  Also `width` below 3 in, the smallest this view supports.
- `IndexError`
  `highlight` out of range.
- `FeatureNameError`
  An unknown feature name (a `KeyError`).

**Notes**

No model call. The table behind it: `es.to_pandas("importance")`.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> type(es.plot.importance(ci=None, notes=False)).__name__
'Figure'
```

<a id="es.plot.beeswarm"></a>

### `es.plot.beeswarm`

```python
es.plot.beeswarm(*, max_display=20, rows=None, features=None, highlight=None, ax=None,
    width=None, title=True, xlim=None, theme='auto', show=False, annotations=False, notes=True)
```

One dot per row and feature at its value, coloured by the feature's value.

Rows of the figure are features in importance order. Numeric features are coloured by
rank within the feature on a teal ramp (missing values grey); categorical features show
their five most frequent categories in their own colours (the rest and missing values
grey), listed at the right of the row; groups are grey.

What to read: the spread of values across rows and whether high feature values go with
positive or negative values. What not to conclude: a colour trend is an association
across rows, not a causal effect.

**Parameters**

- `max_display` : int, default 20
  Features drawn.
- `rows` : int, slice, list or bool array, or None, default None
  Only these rows.
- `features` : list of str or int, or None, default None
  Only these features.
- `highlight` : int or None, default None
  Ring row `highlight`'s dots and join them by a line.
- `xlim` : tuple of float or None, default None
  x-axis limits; None fits the data.
- `ax` : matplotlib Axes or None, default None
  Draw into this Axes of your own figure; None creates a new figure.
- `width` : float or None, default None
  Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
  type keeps its size (no text below 7 pt) and the layout reflows. None: the
  default width. At least 4.5 in; ignored, with a warning, when `ax` is given.
- `title` : bool, default True
  Draw the title and subtitle; False leaves them out and gives their space back
  (the notes keep them), for a paper whose caption carries the title. For a
  figure in a paper: `width=6.5, title=False`.
- `theme` : {"auto", "light", "dark"}, default "auto"
  Colour theme; "auto" follows matplotlib's current background.
- `show` : bool, default False
  Also show the figure with `plt.show()` (for scripts). In a notebook the returned
  Figure displays by itself.
- `annotations` : bool, default False
  Draw the guarantee label, the text and the verdict into the figure.
- `notes` : bool, default True
  Print the notes of the figure once (also `fig.notes`); False prints nothing.

**Returns**

- `matplotlib.figure.Figure`
  Save it with `fig.savefig(path)`.

**Raises**

- `TypeError`
  An unknown keyword.
- `ValueError`
  An invalid `rows`.
  Also `width` below 4.5 in, the smallest this view supports.
- `IndexError`
  `highlight` out of range.
- `FeatureNameError`
  An unknown feature name (a `KeyError`).

**Notes**

No model call.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> type(es.plot.beeswarm(notes=False)).__name__
'Figure'
```

<a id="es.plot.dependence"></a>

### `es.plot.dependence`

```python
es.plot.dependence(feature, *, color='auto', show_alone=True, show_pair=False, rows=None,
    highlight=None, ax=None, width=None, title=True, xlim=None, theme='auto',
    annotations=False, notes=True, show=False)
```

A feature's value per row against the feature's own value.

One dot per row at (feature value, Shapley value), coloured by the value of the partner
feature with the largest mean absolute pair index (chosen under the pair index's own
guarantee label; teal ramp for a numeric partner, category colours otherwise). With
`show_alone` the feature's effect on its own (exact for every model) is a thin ink line
through the observed values, labelled "on its own" at its end. A categorical feature
draws a compact swarm per category (equal values side by side) with one short level mark
at the "on its own" value. The vertical gap from the line to a dot is the feature's
interactions.

What not to conclude: the curve is not a causal response; and with dependent features
a feature's value reflects the model at combinations of values that may be rare in the
data (features are replaced independently).

**Parameters**

- `feature` : str or int
  The feature, by name or position.
- `color` : str, int, "auto" or None, default "auto"
  Colour by this feature; "auto" picks the partner; None uses one colour.
- `show_alone` : bool, default True
  Draw the "on its own" values.
- `show_pair` : bool, default False
  Add a panel with the per-row pair index of the feature and its partner (needs the
  per-row pair tables of the set).
- `rows` : int, slice, list or bool array, or None, default None
  Only these rows.
- `highlight` : int or None, default None
  Ring row `highlight`.
- `xlim` : tuple of float or None, default None
  x-axis limits; None fits the data and the printed numbers.
- `ax` : matplotlib Axes or None, default None
  One Axes (two with `show_pair`) of your own figure; None creates a new figure.
- `width` : float or None, default None
  Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
  type keeps its size (no text below 7 pt) and the layout reflows. None: the
  default width. At least 3 in; ignored, with a warning, when `ax` is given.
- `title` : bool, default True
  Draw the title and subtitle; False leaves them out and gives their space back
  (the notes keep them), for a paper whose caption carries the title. For a
  figure in a paper: `width=6.5, title=False`.
- `theme` : {"auto", "light", "dark"}, default "auto"
  Colour theme; "auto" follows matplotlib's current background.
- `show` : bool, default False
  Also show the figure with `plt.show()` (for scripts). In a notebook the returned
  Figure displays by itself.
- `annotations` : bool, default False
  Draw the guarantee labels, the text and the verdict into the figure.
- `notes` : bool, default True
  Print the notes of the figure once (also `fig.notes`); False prints nothing.

**Returns**

- `matplotlib.figure.Figure`
  Save it with `fig.savefig(path)`.

**Raises**

- `FeatureNameError`
  An unknown feature name (a `KeyError`; the message lists the features).
- `ValueError`
  `show_pair` or `rows` when the set did not keep per-row pair tables (the
  message names the `max_result_memory` needed), or an invalid `rows`.
  Also `width` below 3 in, the smallest this view supports.
- `TypeError`
  An unknown keyword.

**Notes**

No model call.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> type(es.plot.dependence("x1", notes=False)).__name__
'Figure'
```

<a id="es.plot.interactions"></a>

### `es.plot.interactions`

```python
es.plot.interactions(*, kind='abs', max_display=20, top=10, rows=None, highlight=None, ax=None,
    width=None, compact=False, title=True, theme='auto', annotations=False, notes=True,
    show=False)
```

Matrix of mean absolute pair index, and the top pairs beside it.

A lower-triangle matrix of the mean absolute pairwise interaction index over rows for
the most important features, on the slate ramp, its colour key above it. The cells at or
above 45% of the largest carry their number when every one of them fits at 10 px or
more; else no cell does and the "Top pairs" list carries the numbers (every cell is
numbered with `annotations=True`). Beside the matrix (up to 20 features; below it
beyond) the top pairs as slate bars of mean absolute index with that number printed,
and the columns "mean index" (the signed mean) and "same sign" (the share of rows in
which the index has the sign of that mean). `kind="signed"` draws the mean signed
index in the direction colours; `kind="both"` draws both matrices side by side.

What not to conclude: a mean absolute index hides sign changes across rows (see the
same-sign share); the index carries its own guarantee label.

**Parameters**

- `kind` : {"abs", "signed", "both"}, default "abs"
  Mean absolute index, mean signed index, or both matrices.
- `max_display` : int, default 20
  Features in the matrix.
- `top` : int, default 10
  Pairs in the list.
- `rows` : int, slice, list or bool array, or None, default None
  Only these rows.
- `highlight` : int or None, default None
  Ring row `highlight`'s three largest pair indices (needs per-row pair tables).
- `ax` : Axes or sequence of Axes, or None, default None
  One Axes per panel, or one Axes for the matrix alone (kind "abs" or "signed").
- `width` : float or None, default None
  Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
  type keeps its size (no text below 7 pt) and the layout reflows. None: the
  default width. At least 4.5 in; ignored, with a warning, when `ax` is given.
- `compact` : bool, default False
  Draw the Top pairs list in lower rows and tighten the spaces between
  blocks (the type keeps its size), so that the figure takes less of a page.
  Ignored, with a warning, when `ax` is given.
- `title` : bool, default True
  Draw the title and subtitle; False leaves them out and gives their space back
  (the notes keep them), for a paper whose caption carries the title. For a
  figure in a paper: `width=6.5, compact=True, title=False`.
- `theme` : {"auto", "light", "dark"}, default "auto"
  Colour theme.
- `show` : bool, default False
  Also show the figure with `plt.show()`.
- `annotations` : bool, default False
  Draw the guarantee labels, every cell's number, the text and the verdict into the
  figure.
- `notes` : bool, default True
  Print the notes of the figure once (also `fig.notes`); False prints nothing.

**Returns**

- `matplotlib.figure.Figure`
  Save it with `fig.savefig(path)`.

**Raises**

- `ValueError`
  The set has no pair index (method without one, or `interactions=False`), an
  unknown `kind`, or `rows`/`highlight` needing per-row tables not kept.
  Also `width` below 4.5 in, the smallest this view supports.
- `TypeError`
  An unknown keyword.

**Notes**

No model call. The table behind it: `es.to_pandas("pairs")`.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> type(es.plot.interactions(top=3, notes=False)).__name__
'Figure'
```

<a id="es.plot.waterfall"></a>

### `es.plot.waterfall`

```python
es.plot.waterfall(*, rows=None, label=None, max_display=10, highlight=None, ax=None,
    width=None, compact=False, title=True, xlim=None, theme='auto', show=False,
    annotations=False, notes=True)
```

Waterfall of the average values, from the mean baseline to the mean prediction.

One step per feature, ordered by the absolute mean value, in the direction colours. Use
`rows=` for a cohort.

What not to conclude: positive and negative contributions of different rows cancel in
this average, so a short step does not mean a feature matters little; see
`importance` for reliance.

**Parameters**

- `rows` : int, slice, list or bool array, or None, default None
  Only these rows.
- `label` : str or None, default None
  Name of the selection in the title.
- `max_display` : int, default 10
  Features drawn as steps; the rest are summed in one step.
- `highlight` : int or None, default None
  Mark row `highlight`'s values, each from the start of its step.
- `xlim` : tuple of float or None, default None
  x-axis limits; None fits the data and the printed numbers.
- `ax` : matplotlib Axes or None, default None
  Draw into this Axes of your own figure; None creates a new figure.
- `width` : float or None, default None
  Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
  type keeps its size (no text below 7 pt) and the layout reflows. None: the
  default width. At least 3 in; ignored, with a warning, when `ax` is given.
- `compact` : bool, default False
  Draw the rows at the least height that keeps every text legible and apart,
  with thinner bars and lanes and tighter spaces (the type keeps its size), so
  that the figure takes less of a page. Ignored, with a warning, with `ax`.
- `title` : bool, default True
  Draw the title and subtitle; False leaves them out and gives their space back
  (the notes keep them), for a paper whose caption carries the title. For a
  figure in a paper: `width=6.5, compact=True, title=False`.
- `theme` : {"auto", "light", "dark"}, default "auto"
  Colour theme; "auto" follows matplotlib's current background.
- `show` : bool, default False
  Also show the figure with `plt.show()` (for scripts). In a notebook the returned
  Figure displays by itself.
- `annotations` : bool, default False
  Draw the guarantee label, the text and the verdict into the figure.
- `notes` : bool, default True
  Print the notes of the figure once (also `fig.notes`); False prints nothing.

**Returns**

- `matplotlib.figure.Figure`
  Save it with `fig.savefig(path)`.

**Raises**

- `ValueError`
  An invalid or empty `rows`.
  Also `width` below 3 in, the smallest this view supports.
- `TypeError`
  An unknown keyword.

**Notes**

No model call.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> fig = es.plot.waterfall(rows=es.prediction > 0, label="positive", notes=False)
>>> type(fig).__name__
'Figure'
```

<a id="es.plot.compare"></a>

### `es.plot.compare`

```python
es.plot.compare(rows, *, max_display=10, ax=None, width=None, compact=False, title=True,
    theme='auto', show=False, annotations=False, notes=True)
```

Local bars of up to six rows side by side, with one x axis and one feature order.

The features are the union of the rows' largest values, in one order for all panels,
so that the rows can be compared bar by bar. Each panel is titled with its row, its
prediction and the difference from the reference.

**Parameters**

- `rows` : sequence of int
  One to six row positions.
- `max_display` : int, default 10
  Features per panel, ranked by mean absolute value over the rows.
- `ax` : sequence of Axes or None, default None
  One Axes per row.
- `width` : float or None, default None
  Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
  type keeps its size (no text below 7 pt) and the layout reflows. None: the
  default width. At least 3 in; ignored, with a warning, when `ax` is given.
- `compact` : bool, default False
  Draw the rows at the least height that keeps every text legible and apart,
  with thinner bars and lanes and tighter spaces (the type keeps its size), so
  that the figure takes less of a page. Ignored, with a warning, with `ax`.
- `title` : bool, default True
  Draw the title and subtitle; False leaves them out and gives their space back
  (the notes keep them), for a paper whose caption carries the title. For a
  figure in a paper: `width=6.5, compact=True, title=False`.
- `theme` : {"auto", "light", "dark"}, default "auto"
  Colour theme.
- `show` : bool, default False
  Also show the figure with `plt.show()`.
- `annotations` : bool, default False
  Draw the guarantee labels, the text and the verdict into the figure.
- `notes` : bool, default True
  Print the notes of the figure once (also `fig.notes`); False prints nothing.

**Returns**

- `matplotlib.figure.Figure`
  Save it with `fig.savefig(path)`.

**Raises**

- `ValueError`
  No rows, or more than six.
  Also `width` below 3 in, the smallest this view supports.
- `IndexError`
  A position out of range.
- `TypeError`
  An unknown keyword.

**Notes**

No model call.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> type(es.plot.compare([0, 1, 2], notes=False)).__name__
'Figure'
```

<a id="es.plot.group_difference"></a>

### `es.plot.group_difference`

```python
es.plot.group_difference(mask, *, names=('group A', 'group B'), max_display=20, ax=None,
    width=None, compact=False, title=True, theme='auto', show=False, annotations=False,
    notes=True)
```

Per feature, the mean value in one group of rows minus the mean in the other.

Bars in the direction colours, the direction named at zero ("higher for B | higher for
A"), with a bootstrap interval that resamples rows within each group; a value whose
interval includes 0 is printed in muted ink. The difference carries the values'
guarantee; the interval is over rows, not an estimation error.

**Parameters**

- `mask` : array of bool, length N
  True for group A, False for group B.
- `names` : tuple of two str, default ("group A", "group B")
  Names of the two groups.
- `max_display` : int, default 20
  Features drawn (the most important), largest |difference| first.
- `ax` : Axes or None, default None
  Draw into this Axes.
- `width` : float or None, default None
  Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
  type keeps its size (no text below 7 pt) and the layout reflows. None: the
  default width. At least 3 in; ignored, with a warning, when `ax` is given.
- `compact` : bool, default False
  Draw the rows at the least height that keeps every text legible and apart,
  with thinner bars and lanes and tighter spaces (the type keeps its size), so
  that the figure takes less of a page. Ignored, with a warning, with `ax`.
- `title` : bool, default True
  Draw the title and subtitle; False leaves them out and gives their space back
  (the notes keep them), for a paper whose caption carries the title. For a
  figure in a paper: `width=6.5, compact=True, title=False`.
- `theme` : {"auto", "light", "dark"}, default "auto"
  Colour theme.
- `show` : bool, default False
  Also show the figure with `plt.show()`.
- `annotations` : bool, default False
  Draw the guarantee labels, the text and the verdict into the figure.
- `notes` : bool, default True
  Print the notes of the figure once (also `fig.notes`); False prints nothing.

**Returns**

- `matplotlib.figure.Figure`
  Save it with `fig.savefig(path)`.

**Raises**

- `ValueError`
  A mask of the wrong length, or an empty group.
  Also `width` below 3 in, the smallest this view supports.
- `TypeError`
  An unknown keyword.

**Notes**

No model call.

**Examples**

```pycon
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> fig = es.plot.group_difference(X[:20, 3] > 0, names=("x3 > 0", "x3 <= 0"), notes=False)
>>> type(fig).__name__
'Figure'
```

<a id="texts"></a>

## Texts

Short descriptions in plain words.

<a id="expl.text"></a>

### `expl.text`

```python
expl.text(*, max_words=60, coverage=0.8, k_max=3, floor=0.05, pair_share=0.1, high_share=0.33)
```

A short description of the explanation in plain words (at most 60 words by default).

It names the prediction and the reference, the largest contributions, at most one
notable pattern (a feature whose interactions reverse its own effect, a strong pair, or
a large share from groups of 3 or more) and the guarantee in the verdict's terms. The
verbs describe contributions, not causes. Deterministic.

**Parameters**

- `max_words` : int, default 60
  Word limit. Over it, fewer features are listed and the pattern is dropped.
- `coverage` : float, default 0.8
  List the fewest features whose absolute values reach this share of the total, in
  (0, 1].
- `k_max` : int, default 3
  Most features listed, at least 1.
- `floor` : float, default 0.05
  Share of the largest value below which a feature's sign change is not mentioned.
- `pair_share` : float, default 0.1
  Share of the total absolute value a pair index needs to be mentioned.
- `high_share` : float, default 0.33
  Share of a feature's absolute parts that groups of 3 or more need to be mentioned.

**Returns**

- `str`
  One paragraph.

**Raises**

- `ValueError`
  `max_words` below the shortest possible text (the message gives its length),
  `coverage` outside (0, 1], or `k_max < 1`.

**Notes**

No model call. The text never certifies the values: a rule's text says when they are
exact and that no check fired, not that they are exact.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> print(expl.text(max_words=40))
Output 0.0411 against an average of −0.0243 over 50 reference rows (+0.0655). Largest
contributions: x0 = 0.126 +0.12 and x1 = −0.132 −0.051 (96% of all absolute
contributions). Computed from all 16 coalitions, so exact up to rounding.
```

<a id="es.text"></a>

### `es.text`

```python
es.text(*, max_words=80, coverage=0.5, k_max=3, rho_min=0.5, pair_share=0.25, highlight=None,
    rows=None)
```

A short description of the data set in plain words (at most 80 words by default).

It gives the mean prediction and reference, the features with the largest mean absolute
value (reliance), how the top feature's value goes with its contribution, the strongest
pair, ties, and the guarantee in the verdict's terms. Deterministic.

**Parameters**

- `max_words` : int, default 80
  Word limit. Over it, sentences are dropped (tie, pair, pattern, highlight), then
  fewer features are listed.
- `coverage` : float, default 0.5
  List the fewest features whose reliance reaches this share of the total, in (0, 1].
- `k_max` : int, default 3
  Most features listed, at least 1.
- `rho_min` : float, default 0.5
  Smallest absolute rank correlation between a feature's value and its contribution
  that is mentioned, in [0, 1].
- `pair_share` : float, default 0.25
  Share of the reliance of the more important member that a pair needs to be
  mentioned.
- `highlight` : int or None, default None
  A row position: adds where that row's largest contribution sits among the others.
- `rows` : int, slice, list or bool array, or None, default None
  Describe only these rows.

**Returns**

- `str`
  One paragraph.

**Raises**

- `ValueError`
  `max_words` below the shortest possible text, `coverage` outside (0, 1],
  `k_max < 1`, `rho_min` outside [0, 1], or `rows` needing pair tables the set
  did not keep.

**Notes**

No model call. Words such as "went with" describe association across rows, not
cause.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> print(es.text(max_words=50))
Over 20 rows, the model output averaged −0.2753 against a reference average of −0.0243
(50 background rows). Largest mean absolute contribution (reliance): x0 0.67, 53% of
the total reliance. Computed from all 16 coalitions for every row, so exact up to
rounding.
```

<a id="tables-and-conversions"></a>

## Tables and conversions

pandas tables, shap and shapiq objects, dicts and JSON.

<a id="expl.to_pandas"></a>

### `expl.to_pandas`

```python
expl.to_pandas(kind='features', top=None)
```

A table of the values and parts per feature, or of the pairs (needs pandas).

The same numbers as the figures, for your own analysis, with their guarantee labels.

**Parameters**

- `kind` : {"features", "pairs"}, default "features"
  "features": one row per feature, ordered by absolute value, with columns
  `value_display`, `value`, `alone`, `pairs`, `larger_groups` (when the
  order split exists), `raw_value`, `full_context`, `interaction_total` and
  `standard_error` (sampling only). "pairs": one row per pair `"a × b"`, ordered
  by absolute pair index, with `absent`, `present` and `index` (plus the raw
  rule estimates for rules).
- `top` : int or None, default None
  Keep only the first `top` rows; None keeps all.

**Returns**

- `pandas.DataFrame`
  `df.attrs["guarantees"]` maps each labelled column to its guarantee label.

**Raises**

- `ValueError`
  An unknown `kind`, or `kind="pairs"` when no pair tables exist (method without
  them, or `interactions=False`).
- `OptionalDependencyError`
  pandas is not installed (an `ImportError`).

**Notes**

No model call.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> df = expl.to_pandas()
>>> list(df.index), df.attrs["guarantees"]["value"]
(['x0', 'x1', 'x2', 'x3'], 'exact for every model')
>>> expl.to_pandas("pairs", top=1).index[0]
'x1 × x2'
```

<a id="es.to_pandas"></a>

### `es.to_pandas`

```python
es.to_pandas(kind='wide', **kw)
```

A table of the set (needs pandas).

Per-row values, per-row status, or the reductions behind the importance and interaction
views, with their guarantee labels.

**Parameters**

- `kind` : {"wide", "long", "rows", "importance", "pairs"}, default "wide"
  "wide": values, one row per explained row and one column per feature. "long": one
  row per (row, feature) with `value_display`, `data`, `value`, `alone`,
  `pairs`, `larger_groups` and `standard_error` where they exist. "rows": per
  row `prediction`, `baseline`, `gap`, `status`, `warned_checks`.
  "importance": per feature reliance, its parts and intervals over rows. "pairs": per
  pair mean absolute and mean index, mean pair effects with the others absent and
  present, and the share of rows with the same sign.
- `**kw`
  Only for "importance": `rows`, `ci` (interval level, default 0.95, None for
  none), `n_boot` (resamples, default 1000) and `ci_seed` (default 0). Only for
  "pairs": `rows` and `top`.

**Returns**

- `pandas.DataFrame`
  `df.attrs["guarantees"]` maps each labelled column to its guarantee label.

**Raises**

- `ValueError`
  An unknown `kind` (the message suggests the nearest).
- `TypeError`
  Keywords for a kind that takes none ("wide", "long", "rows").
- `OptionalDependencyError`
  pandas is not installed (an `ImportError`).

**Notes**

No model call. The intervals of "importance" are over rows (another sample of rows),
not an estimation error.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> es.to_pandas().shape, es.to_pandas("long").shape
((20, 4), (80, 8))
>>> es.to_pandas("rows").columns.tolist()
['prediction', 'baseline', 'gap', 'status', 'warned_checks']
>>> es.to_pandas("pairs").index[0]
'x1 × x2'
```

<a id="expl.to_shap"></a>

### `expl.to_shap`

```python
expl.to_shap()
```

The values as a `shap.Explanation`, for shap's plots (needs shap).

Lets you use shap's figures and tools on values computed by shapcub.

**Returns**

- `shap.Explanation`
  `values`, `base_values` (the baseline), `data` and `display_data` in shap's
  convention, feature names, and the standard error for sampling methods.

**Raises**

- `OptionalDependencyError`
  shap is not installed (an `ImportError`).

**Warns**

- `ShapcubWarning`
  When the values were not adjusted (`adjust=False`) and so miss the difference by
  the gap, or when the status is "fallback": shap's figures do not show either.

**Notes**

No model call. shap's figures show the values only, without guarantee labels or
verdict.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> sv = expl.to_shap()
>>> sv.values.shape
(4,)
```

<a id="es.to_shap"></a>

### `es.to_shap`

```python
es.to_shap()
```

The values as a 2-D `shap.Explanation` (N, n), for shap's plots (needs shap).

Lets you use shap's figures, for example `shap.plots.beeswarm`, on shapcub's values.

**Returns**

- `shap.Explanation`
  `values`, `base_values`, `data` and `display_data` in shap's convention
  (category codes as numbers in `data`), feature names.

**Raises**

- `OptionalDependencyError`
  shap is not installed (an `ImportError`).

**Notes**

No model call. shap's figures show the values only, without guarantee labels or
verdict.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> es.to_shap().values.shape
(20, 4)
```

<a id="expl.to_shap_interactions"></a>

### `expl.to_shap_interactions`

```python
expl.to_shap_interactions()
```

An (n, n) matrix in the layout of shap's interaction values.

Off the diagonal `M[i, j] = pair_index[i, j] / 2`; on the diagonal the rest of the
value, so that every row sums to `values`.

**Returns**

- `ndarray`, `shape (n`, `n)`
  Symmetric matrix of floats.

**Raises**

- `ValueError`
  No pair index exists (method without one, or `interactions=False`).

**Warns**

- `ShapcubWarning`
  When the values were not adjusted (`adjust=False`), or the status is "fallback".

**Notes**

No model call. The pair entries carry the pair index's guarantee label
(`guarantees["pair_index"]`).

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> M = expl.to_shap_interactions()
>>> bool(np.allclose(M.sum(axis=1), expl.values))
True
```

<a id="expl.to_shapiq"></a>

### `expl.to_shapiq`

```python
expl.to_shapiq(index='k-SII')
```

The values and pair indices as `shapiq.InteractionValues` of order 2 (needs shapiq).

Lets you use shapiq's figures and tools on values computed by shapcub.

**Parameters**

- `index` : {"k-SII", "SII"}, default "k-SII"
  "k-SII": the singles are corrected so that singles and pairs add up to the
  prediction; "SII": the singles are the Shapley values. The pairs are
  `pair_index` in both.

**Returns**

- `shapiq.InteractionValues`

**Raises**

- `ValueError`
  Another `index`, or no pair index exists.
- `OptionalDependencyError`
  shapiq is not installed (an `ImportError`; shapiq needs Python 3.12 or newer).

**Warns**

- `ShapcubWarning`
  When the values were not adjusted (`adjust=False`), or the status is "fallback".

**Notes**

No model call.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> iv = expl.to_shapiq()
>>> iv.index, iv.max_order
('k-SII', 2)
```

<a id="expl.to_dict"></a>

### `expl.to_dict`

```python
expl.to_dict()
```

Every public field as a JSON-ready dict (arrays as nested lists).

For storage or exchange as text; `save` keeps the arrays exactly and is smaller.

**Returns**

- `dict`
  Non-finite numbers as the strings "nan", "inf", "-inf". The coalition table is not
  included.

**Notes**

No model call.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> d = expl.to_dict()
>>> d["method"], len(d["values"])
('enumeration', 4)
```

<a id="expl.to_json"></a>

### `expl.to_json`

```python
expl.to_json()
```

`to_dict` as JSON text.

Strict JSON that any language can read.

**Returns**

- `str`
  Strict JSON (non-finite numbers as strings).

**Notes**

No model call.

**Examples**

```pycon
>>> import json
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> json.loads(expl.to_json())["feature_names"]
['x0', 'x1', 'x2', 'x3']
```

<a id="plan.to_dict"></a>

### `plan.to_dict`

```python
plan.to_dict()
```

The plan as a JSON-ready dict (non-finite numbers as "nan", "inf", "-inf").

For logging the plan of a run beside its results.

**Returns**

- `dict`
  One key per attribute; `guarantee` and `options` as nested dicts.

**Notes**

No model call. `Plan.from_dict(p.to_dict()) == p`.

**Examples**

```pycon
>>> import shapcub
>>> d = shapcub.plan(14).to_dict()
>>> d["method"], d["n_evaluations"]
('enumeration', 16384)
```

<a id="shapcub.Plan.from_dict"></a>

### `shapcub.Plan.from_dict`

```python
shapcub.Plan.from_dict(d)
```

Rebuild a plan from `to_dict` output.

The inverse of `to_dict`.

**Parameters**

- `d` : mapping
  A dict as returned by `to_dict`.

**Returns**

- `Plan`
  Equal to the plan that was converted.

**Raises**

- `ValueError`
  A field is missing or unknown.

**Notes**

No model call.

**Examples**

```pycon
>>> import shapcub
>>> p = shapcub.plan(14)
>>> shapcub.Plan.from_dict(p.to_dict()) == p
True
```

<a id="verdict.to_dict"></a>

### `verdict.to_dict`

```python
verdict.to_dict()
```

The verdict as a JSON-ready dict (non-finite numbers as "nan", "inf", "-inf").

For logging the checks of a row beside its values.

**Returns**

- `dict`
  Keys `status`, `headline`, `remedy` and `checks` (a list of dicts).

**Notes**

No model call. `Verdict.from_dict(v.to_dict()) == v`.

**Examples**

```pycon
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> v = shapcub.explain(lambda Z: Z[:, 0] * Z[:, 1], X[0], X).verdict
>>> sorted(v.to_dict())
['checks', 'headline', 'remedy', 'status']
>>> shapcub.Verdict.from_dict(v.to_dict()) == v
True
```

<a id="shapcub.Verdict.from_dict"></a>

### `shapcub.Verdict.from_dict`

```python
shapcub.Verdict.from_dict(d)
```

Rebuild a verdict from `to_dict` output.

The inverse of `to_dict`.

**Parameters**

- `d` : mapping
  A dict as returned by `to_dict` (for example after `json.loads`).

**Returns**

- `Verdict`
  Equal to the verdict that was converted.

**Raises**

- `ValueError`
  A field is missing or unknown.

**Notes**

No model call.

**Examples**

```pycon
>>> import json
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> v = shapcub.explain(lambda Z: Z[:, 0] * Z[:, 1], X[0], X).verdict
>>> shapcub.Verdict.from_dict(json.loads(json.dumps(v.to_dict()))) == v
True
```

<a id="persistence"></a>

## Persistence

Save results to one .npz file and read them back.

<a id="expl.save"></a>

### `expl.save`

```python
expl.save(path)
```

Write the explanation to one `.npz` file; read it back with `shapcub.load`.

The file keeps everything needed for the views, texts and tables, so a result can be
looked at later without the model.

**Parameters**

- `path` : str or Path
  File name; `.npz` is appended when missing. An existing file is replaced.

**Returns**

- `Path`
  The path written.

**Notes**

No model call. numpy arrays plus a JSON header, no pickle; the write is atomic (a
temporary file, then a rename).

**Examples**

```pycon
>>> import os, tempfile
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> expl = shapcub.explain(f, X[0], X)
>>> expl.save(os.path.join(tempfile.mkdtemp(), "row0")).name
'row0.npz'
```

<a id="es.save"></a>

### `es.save`

```python
es.save(path)
```

Write the set to one `.npz` file; read it back with `shapcub.load`.

The file keeps everything needed for the global views, texts and tables, and every
row's verdict, so the set can be looked at later without the model.

**Parameters**

- `path` : str or Path
  File name; `.npz` is appended when missing. An existing file is replaced.

**Returns**

- `Path`
  The path written.

**Notes**

No model call. numpy arrays plus a JSON header, no pickle; the write is atomic.

**Examples**

```pycon
>>> import os, tempfile
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 4))
>>> def f(Z):
...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
>>> es = shapcub.explain(f, X[:20], X)
>>> path = es.save(os.path.join(tempfile.mkdtemp(), "set"))
>>> len(shapcub.load(path))
20
```

<a id="shapcub.load"></a>

### `shapcub.load`

```python
shapcub.load(path)
```

Read an Explanation or ExplanationSet written by `.save(path)`.

The result has the same values, labels, verdict and views as the one saved.

**Parameters**

- `path` : str or Path
  A `.npz` file written by `Explanation.save` or `ExplanationSet.save`.

**Returns**

- `Explanation or ExplanationSet`
  Arrays come back bit-identical, and the plan, verdict and labels equal. Instance values
  of unusual types (for example datetimes) come back as None, and row labels other than
  numbers and strings as their `str`.

**Raises**

- `FileNotFoundError`
  No file at `path`.
- `ValueError`
  The file was written by a newer format version, or is not a file written by shapcub.

**Notes**

No model call, and no pickle: the file holds numpy arrays and a JSON header only, so
loading a file from someone else does not run code.

**Examples**

```pycon
>>> import os, tempfile
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(50, 3))
>>> expl = shapcub.explain(lambda Z: Z[:, 0] * Z[:, 1], X[0], X)
>>> path = expl.save(os.path.join(tempfile.mkdtemp(), "row0"))
>>> path.name
'row0.npz'
>>> back = shapcub.load(path)
>>> bool(np.array_equal(back.values, expl.values))
True
```

<a id="warnings-and-errors"></a>

## Warnings and errors

Warning categories, and the errors raised (all importable from shapcub, e.g. ``except shapcub.BudgetError``).

<a id="shapcub.ShapcubWarning"></a>

### `shapcub.ShapcubWarning`

```python
class shapcub.ShapcubWarning
```

Warning that a check fired: the values may be outside the method's exactness class.

Emitted once per call of `explain` or an `Explainer` (once per data set, not
per row) with the verdict headline, when any check fired. The full story is in
`expl.verdict` (`es.verdict` for a set). Also emitted by the shap and shapiq
conversions when the values were not adjusted or the status is "fallback". The absence of
this warning does not prove the values exact.

A subclass of `UserWarning`: filter it with the `warnings` module.

**Examples**

```pycon
>>> import warnings
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(60, 8))
>>> def f(Z):
...     return np.prod(Z[:, :6], axis=1)
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter("always")
...     expl = shapcub.explain(f, X[0], X, method="hybrid")
>>> [str(w.message) for w in caught if w.category is shapcub.ShapcubWarning]
['WARNING: interactions of 5 or more features detected; the values are approximate.']
```

<a id="shapcub.ShapcubNote"></a>

### `shapcub.ShapcubNote`

```python
class shapcub.ShapcubNote
```

Information that does not question the values, such as a subsampled background.

Emitted when the background has more than `max_background` rows and is subsampled, when
the background is taken from the explained rows, or when a probability is clipped to
compute log-odds. A subclass of `UserWarning`, separate from `ShapcubWarning` so
that it can be silenced on its own.

**Examples**

```pycon
>>> import warnings
>>> import numpy as np, shapcub
>>> X = np.random.default_rng(0).normal(size=(500, 3))
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter("always")
...     ex = shapcub.Explainer(lambda Z: Z.sum(axis=1), X)
>>> print(caught[0].message)
background: 100 rows sampled from 500 (max_background); to choose the reference rows
yourself, pass at most 100 rows or a larger max_background=
```

To silence notes only: `warnings.simplefilter("ignore", shapcub.ShapcubNote)`.

<a id="shapcub.ShapcubError"></a>

### `shapcub.ShapcubError`

```python
class shapcub.ShapcubError
```

Base class of the errors shapcub raises itself.

Each subclass also derives from the matching built-in error (`ValueError`, `KeyError`,
`ImportError`, `RuntimeError`), so `except ValueError` catches a `BudgetError`.

<a id="shapcub.BudgetError"></a>

### `shapcub.BudgetError`

```python
class shapcub.BudgetError
```

The budget is below the cost of the requested or the cheapest method.

Raised by `explain`, `Explainer` and `plan` before any model call; the
message gives the smallest budget accepted. A `ValueError`.

<a id="shapcub.ModelError"></a>

### `shapcub.ModelError`

```python
class shapcub.ModelError
```

The model is not fitted, or raised an exception on the masked rows.

The message says how many rows were sent and how to reproduce the call; the model's own
exception is chained (`raise ... from`), so the traceback shows it too. A `RuntimeError`.

<a id="shapcub.FeatureNameError"></a>

### `shapcub.FeatureNameError`

```python
class shapcub.FeatureNameError
```

A feature name that does not exist; the message lists or suggests the names.

Raised by views and tables that take a feature by name (`es.plot.dependence("age")`).
A `KeyError` whose message is printed without quotes.

<a id="shapcub.OptionalDependencyError"></a>

### `shapcub.OptionalDependencyError`

```python
class shapcub.OptionalDependencyError
```

An optional dependency (pandas, matplotlib, shap, shapiq) is missing.

Raised by the method that needs it (`to_pandas`, `plot`, `to_shap`, `to_shapiq`); the
message names the package and the extra to install. An `ImportError`.

<a id="shapcub.MissingCoalitionError"></a>

### `shapcub.MissingCoalitionError`

```python
class shapcub.MissingCoalitionError
```

A coalition value was requested that was not evaluated.

Raised when a method asks the stored coalitions for one outside the evaluated design; no
model call is ever made after evaluation. Seen only when combining a stored table with
another rule. A `KeyError` whose message is printed without quotes.

<a id="cubature-rules-low-level-layer"></a>

## Cubature rules (low-level layer)

The rules underneath, on a game given as a function of boolean coalitions. Their docstrings follow the paper's notation.

<a id="shapcub.hybrid"></a>

### `shapcub.hybrid`

```python
shapcub.hybrid(game, n, array=None, seed=None, levels=False, batch_size=None, check_array=True)
```

Hybrid rule: end-layer derivatives plus an orthogonal-array midpoint.

The five-condition Hermite-Birkhoff rule

    `phi_i = 7/30 g(0) + 1/60 g'(0) + 8/15 g(1/2) + 7/30 g(1) - 1/60 g'(1)`

with `g, g'` at 0 and 1 from the coalitions of size `<= 2` and `>= n - 2` and
`g(1/2)` from one shared strength-5 array.

Evaluations: `N5(n) + n^2 + n + 2` minus the array rows that already are coalitions of
size `<= 2` or `>= n - 2` (usually 2); exact count from
`shapcub.theory.n_evaluations` (`"hybrid"`, same `array` and `seed`).

Exact on: games whose dividends vanish above size 4.

Fails on: games with dividends of size >= 5.  The quadrature itself is exact up to size 6,
so the first error is array aliasing of size-5 dividends; from size 7 on the quadrature
constant is `8/15 * 2^(1-k) + 7/30 - (k-1)/60 - 1/k` (-1/840 at 7, -0.033 at 12, -0.13 at
20, -0.60 at 50), which is UNBOUNDED: it grows linearly through the `g'(1)` term and
exceeds Simpson's bounded constant in absolute value from size 19 on.  The hybrid has the
smallest quadrature constants of the three families only for dividend sizes 5 to 18.
Like `simpson_oa` it does not give null players 0, does not preserve symmetry, is
not efficient off the class and is far off on threshold and majority games.  Noisy value
functions: the end-layer derivatives enter with weight 1/60, so the weight norm grows
linearly, about `(n - 15) / 30` (0.34 at n = 24, 1.1 at n = 48, 2.9 at n = 101;
`shapcub.theory.weight_norm`), against about `n / 6` for H(2,2).

`array`, `seed` and `check_array` as in `simpson_oa`.  With `levels=True` the
result carries the rules that the same evaluations give for free: H(1,1), H(2,1), H(1,2),
H(2,2) and the array Simpson rule.

<a id="shapcub.hermite"></a>

### `shapcub.hermite`

```python
shapcub.hermite(game, n, a, b, levels=False, batch_size=None)
```

End-layer Hermite rule H(a, b).

Evaluates all coalitions of size `<= a` and `>= n - b` (`a, b >= 1`).  The small
coalitions give the derivatives `g_i^(k)(0)`, `k < a`, the large ones `g_i^(k)(1)`,
`k < b`; the rule integrates the two-point Hermite interpolant.  It is exact when all
dividends above size `a + b` vanish, e.g.

* H(1,1) = [v(i) - v(empty)]/2 + [v(N) - v(N-i)]/2                       (2n + 2 values)
* H(2,1) = 2/3 g(0) + 1/6 g'(0) + 1/3 g(1)                                (C(n,2) + 2n + 2)
* H(2,2) = [g(0) + g(1)]/2 + [g'(0) - g'(1)]/12                           (n^2 + n + 2)

Evaluations: `sum_{j<=a} C(n, j) + sum_{j<=b} C(n, j)` distinct coalitions when
`n > a + b` (`shapcub.theory.hermite_count`; overlapping ends are evaluated once).

Exact on: games whose dividends vanish above size `a + b`.

Fails on: everything else.  For every game
`phi_hat_i - phi_i = sum_{T containing i} m(T) e_{a,b}(|T|)` with the constants of
`shapcub.theory.error_constant`, which grow like `|T|^(b-1)` (bounded only for
`b = 1`); a deeper level is not guaranteed to be better on a high-order game (in the
authors' experiments H(3,2) was worse than H(2,2) on neural networks).  Null players get 0 and symmetric players
equal values (up to rounding), but efficiency fails off the class.  On threshold and
majority games with quota in `(a, n - b]` every H(a, b) returns 0 for all players.
Noisy value functions: the l2-norm of the weights grows like `n^(max(a,b)-1)` (constant
for H(1,1), linear for depth 2, quadratic for depth 3; see
`shapcub.theory.weight_norm`), so independent noise in the coalition values is
amplified by that factor.  Round-off grows with depth and `n` (about 1e-8 relative for
`max(a, b) >= 4` at `n >= 60`).

With `levels=True` the result carries every nested level H(a', b'), `a' <= a`,
`b' <= b`, computed from the same evaluations.

`a`, `b` and `batch_size` must be integers (`TypeError` otherwise).

<a id="shapcub.simpson_oa"></a>

### `shapcub.simpson_oa`

```python
shapcub.simpson_oa(game, n, array=None, seed=None, batch_size=None, check_array=True)
```

Simpson's rule with the midpoint read from one shared orthogonal array.

`phi_i = [g_i(0) + 4 g_i(1/2) + g_i(1)] / 6` with `g_i(0) = v(i) - v(empty)`,
`g_i(1) = v(N) - v(N - i)` and `g_i(1/2)` (the Banzhaf value) estimated for all players
from the same strength-5 array.  This is the shared-array variant of the FFD-RD rule of
Zhou et al. (2025), which uses a strength-3 fold-over array per player; it is not a new
method.

Evaluations: `N5(n) + 2n + 2` minus the array rows that already are coalitions of size
0, 1, n-1 or n (usually 2: the empty and the grand coalition); exact count from
`shapcub.theory.n_evaluations` (`"simpson_oa"`, same `array` and `seed`).

Exact on: games whose dividends vanish above size 4.

Fails on: games with dividends of size >= 5.  The error has a quadrature part with the
bounded constants `(4 * 2^(1-k) + 1)/6 - 1/k` (+1/120 at size 5, tending to +1/6) and an
array-aliasing part that depends on the column assignment (`seed`).  Off the class the
rule does NOT give null players 0, does not treat symmetric players equally and is not
efficient; on threshold and majority games it is far off.  Noise in the coalition values is
not amplified (weight norm 0.33 to 0.35 for every `n >= 10`).

Args:
    array: `(N, >= n)` orthogonal array of strength >= 5 with entries 0/1 or bool (an
        array in -1/+1 coding is rejected); default: the mother array of
        `shapcub.designs.oa_strength5`.
    seed: assignment of array columns to players.  `None` (default) uses the first `n`
        columns in order, so the rule is deterministic; an integer or a
        `numpy.random.Generator` uses columns `default_rng(seed).permutation(n_columns)[:n]`
        of the WHOLE array (for the default array: of the mother array, e.g. 30 of its 32
        columns at `n = 30`).  Off the exactness class the error depends on this
        assignment; the first `n` columns are a structured subset (see
        `shapcub.designs.oa_strength5`).
    check_array: verify that a user-supplied `array` has strength 5 (exactly, when
        affordable; otherwise a warning says the strength is assumed) and raise
        `ValueError` if not.  With `check_array=False` any 0/1 array is accepted and
        the reported `exact_order = 4` is the caller's responsibility.

<a id="shapcub.ffd_rd"></a>

### `shapcub.ffd_rd`

```python
shapcub.ffd_rd(game, n, seed=None, batch_size=None)
```

FFD-RD: the recursive-design rule of Zhou, Mee, Hamers and Zheng (JASA 2025), Algorithm 1.

IMPORTANT: only a call with an explicit `seed` is Algorithm 1 as published.  The default
`seed=None` skips the random column permutation of step 4 (unpermuted design): it is
deterministic and still exact on order-4 games, but it is not the published configuration
and uses fewer coalitions.  Pass `seed=<int>` whenever the result is labelled "FFD-RD".

For each player `i` the design `R*_i` (`shapcub.designs.ffd_recursive_design`) has
`2^(h+2)` runs and `phi_i = l' v(R*_i)` with the weights of their Theorem 3.  Only
Algorithm 1 is implemented; the paper's bias-correction step (their Algorithm 2, which
spends further O(n^2) coalitions) is not.

Evaluations: coalitions shared between players are evaluated once; at most `4n^2 - 4`
distinct coalitions, `2n^2 - 2` when `n = 2^h + 1` (their Theorem 4).  The count depends
on the permutation: 538-544 at n = 16, 1 984 at n = 30, 26 112 at n = 101 for seeded runs;
528, 1 968 and 26 096 (and `2n^2 - 18` at `n = 2^h + 1`) for `seed=None`.  Exact
count from `shapcub.theory.n_evaluations` (`"ffd_rd"`, same `seed`).

Exact on: games whose dividends vanish above size 4 (their Theorem 5).

Fails on: games with dividends of size >= 5; the per-player strength-3 array aliases a
player's main effect with every odd interaction of size >= 5 containing that player.  The
estimate of player `i` is a combination of marginal contributions of `i`, so null
players get 0, but efficiency fails off the class (the authors' own example: a weighted
voting game at n = 129 with estimates summing to about 10 against v(N) = 1).  Noise in the
coalition values is not amplified (weight norm 0.34 to 0.41 for `n >= 10`).

The result's `params["permuted"]` records whether step 4 was applied.

<a id="shapcub.CubatureResult"></a>

### `shapcub.CubatureResult`

```python
class shapcub.CubatureResult
```

Output of a cubature rule.

Attributes:
    values: estimated Shapley values, shape `(n,)`.
    n_evaluations: number of DISTINCT coalitions the rule needs (for a nested level: the
        number its own design needs, a subset of the coalitions actually evaluated).
    efficiency_gap: `sum(values) - (v(N) - v(empty))`.  It is 0 (up to rounding) on the
        rule's exactness class; a large gap flags a game outside the class.  A small gap
        does not prove accuracy (it is 0 on some games where the estimate is wrong).
    rule: name of the rule, e.g. `"hermite(2,2)"`.
    exact_order: the rule is exact when all dividends above this size vanish.
    empty_value, grand_value: `v(empty)` and `v(N)`.
    params: rule parameters (`a`, `b`, `seed` ...).
    levels: nested lower levels computed from a subset of the same evaluations (no extra
        game calls), or `None`.  See `level_gaps`.
    nodes: the per-player node data that entered the quadrature (`g0`, `dg0`, `mid`,
        `g1`, `dg1`, as available).

<a id="shapcub.lower_bound"></a>

### `shapcub.lower_bound`

```python
shapcub.lower_bound(n, t)
```

Rao-type lower bound `R(n, t)` on the number of coalition values (Theorem 2).

Any algorithm that returns the exact Shapley values of all `n` players for every game
whose dividends vanish above size `t` queries at least

    `max( sum_{j <= ceil(t/2)} C(n, j),  2 sum_{j <= floor(t/2)} C(n-1, j) )`

coalitions (`v(empty)` counted as a query).  This is Rao's bound for binary orthogonal
arrays of strength `t + 1`.  `R(n, 2) = 2n`, `R(n, 3) = C(n, 2) + n + 1`,
`R(n, 4) = n^2 - n + 2`.  The bound is a worst case over the whole class, for all players
jointly and exact output; it is not attained in general.

<a id="shapcub.n_evaluations"></a>

### `shapcub.n_evaluations`

```python
shapcub.n_evaluations(rule, n, *, upper_bound=False, **params)
```

Number of distinct coalitions a rule evaluates on `n` players.

`rule` and parameters:

* `"hermite"`, `a=..., b=...`: `hermite_count`.
* `"simpson_oa"` (optional `array`, `seed`): rows of the array plus the 2n + 2
  coalitions of size 0, 1, n-1, n, minus the array rows that already are such coalitions (a
  linear array always contains the empty coalition, and often the grand coalition).
* `"hybrid"` (optional `array`, `seed`): rows of the array plus the coalitions of size
  <= 2 and >= n-2, minus overlaps.
* `"ffd_rd"` (optional `seed`): the distinct coalitions of the concatenated recursive
  design; this depends on the random permutation, hence on `seed` (`seed=None` is the
  unpermuted design, which is not Algorithm 1 as published and has fewer coalitions).

For the array rules the count is taken AFTER the column assignment of
`shapcub.designs.assign_columns` with the same `array` and `seed` as the rule
call, so it is the number the rule will report.  It can depend on `seed` when the array
has more than `n` columns (the selected columns may repeat rows or produce further
end-layer coalitions); with an integer seed it is reproducible.  With `upper_bound=True`
the closed-form upper bounds are returned instead: `N5(n) + 2n + 2`,
`N5(n) + n^2 + n + 2` (for n > 4) and, for FFD-RD, the published `4n^2 - 4`
(`2n^2 - 2` when `n = 2^h + 1`; the rule's 2 evaluations for n = 1, where the paper's
Theorem 4 does not apply).

<a id="shapcub.error_constant"></a>

### `shapcub.error_constant`

```python
shapcub.error_constant(a, b, k)
```

Error constant `e_{a,b}(k) = Q_{a,b}[p^(k-1)] - 1/k` of the Hermite rule H(a, b).

For every game, `phi_hat_i - phi_i = sum_{T containing i} m(T) e_{a,b}(|T|)`; the constant
is 0 for `k <= a + b`.  Closed forms: `e_{1,1}(k) = (k-2)/(2k)`,
`e_{2,1}(k) = (k-3)/(3k)`, `e_{2,2}(k) = -(k-3)(k-4)/(12k)`.  For `k > a` only the
data at 1 contribute, so the constants grow like `k^(b-1)`: they are bounded for `b = 1`
(limit `1/(a+1)`) and unbounded otherwise.

<a id="shapcub.rules"></a>

### `shapcub.rules`

```python
import shapcub.rules
```

Exact Shapley cubature rules.

<a id="shapcub.designs"></a>

### `shapcub.designs`

```python
import shapcub.designs
```

Coalition designs: end layers, strength-5 orthogonal arrays, the FFD recursive design.

<a id="shapcub.games"></a>

### `shapcub.games`

```python
import shapcub.games
```

Testing utilities: synthetic games with known Shapley values, table games, brute force.

<a id="shapcub.theory"></a>

### `shapcub.theory`

```python
import shapcub.theory
```

Exact theory helpers: lower bound, quadrature weights, error constants, evaluation counts.
