<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/shapcub_logo_dark.svg">
    <img src="docs/img/shapcub_logo.svg" alt="shapcub" width="360">
  </picture>
</p>

# shapcub: Shapley values with a stated guarantee

**`shapcub` explains the predictions of a machine-learning model with Shapley values, computed from a
fixed, planned set of model evaluations, and says for every number when it is exact.**

Version 0.2.0 · MIT licence ([LICENSE](LICENSE)) · Python 3.11 or later · the only required
dependency is numpy · [Figures](#what-the-figures-look-like) · [Install](#install) ·
[Quick start](#quick-start) ·
[Tutorials by kind of data](#tutorials-by-kind-of-data) · [The paper](#the-paper) ·
[How to cite](#how-to-cite)

**The name.** `shapcub` is short for *Shapley cubature*. Its core methods are cubature rules: they
compute a weighted average over all coalitions of features exactly from a small, planned set of them.
The default rule is ArraySHAP (under the key `method="hybrid"`), introduced in [the paper](#the-paper).

## What you get

What you get that other Shapley libraries do not state:

* **A guarantee label on every number.** Each value says under which condition it is exact, for
  example "exact for every model" or "exact if interaction order <= 4" (exact as long as no group of
  5 or more features acts jointly in the model). Checks run on every explained row and warn when they
  see that the condition fails. They can only warn: no warning does not prove the values exact.
* **Each value split into three parts:** the feature's effect on its own, its share of pair
  interactions, and the remainder from groups of 3 or more features. The first two parts are exact
  for every model, so any error of a value sits in the third part.
* **Pair interactions from the same model evaluations,** at no extra cost: for each pair of features,
  its interaction with the other features absent and present (exact for every model) and a pair
  interaction index (exact if interaction order <= 3).

And around them:

* **A plan before any model call** (`shapcub.plan`): the method, why it was chosen, its cost and its
  guarantee label.
* **Tables, images and text:** one prediction or a whole data set of a tabular model
  (`shapcub.explain`, `shapcub.Explainer`), one prediction of an image model
  (`shapcub.explain_image`) or of a text model (`shapcub.explain_text`), or any set function
  (`shapcub.explain_game`).
* **Figures and words:** local and global figures, a short text and a verdict for every explanation;
  saving and loading; conversion to pandas, `shap` and `shapiq`.

## What the figures look like

Three figures that shapcub drew for the paper, one per kind of data. The image and text figures come
from the paper and explain large open models (2 and 4 billion parameters, whose weights are not part
of this repository), while the [quick start](#quick-start) below runs in seconds on a scikit-learn
model.

### Tabular data

![One prediction of a neural network on Adult census: each value split into its parts, then the largest pair interactions](docs/img/paper_tabular.png)

One prediction of a neural network on Adult census, drawn by `expl.plot()`: each feature's value
(thick bar) split into its parts alone, in pairs and in larger groups, and below it the four largest
pair interactions with the other features absent (open circle) and present (filled circle), and
their pair index (tick); the diamonds, the exact index from all 2^14 coalitions, were added for the
paper. Tutorial: [02 Interactions](notebooks/02_interactions.ipynb); every mark is explained in
[Reading the figures](docs/reading_the_figures.md).

### Images

![A photo of two cats under two questions: the four combinations of the two cats, blurred or kept, with the model's output for each](docs/img/paper_image.png)

A vision-language model (Qwen3-VL-2B-Instruct) asked about a photo of two cats, drawn by
`shapcub.compare_cards`: every combination of the two cats, blurred or kept, with the model's output
beside it, shows that the cats act together for "How many cats?" (positive pair index) and stand in
for each other for "Is there a cat?" (negative). Tutorial: [05 Images](notebooks/05_images.ipynb);
guide: [Explaining images](docs/images.md), where a vision-language model is a
[recipe](docs/images.md#recipes), not a built-in adapter. Photo:
[Ehrenbach, two cats, one stretching](https://commons.wikimedia.org/wiki/File:Ehrenbach,_two_cats,_one_stretching.jpg)
(Wikimedia Commons, CC0).

### Text

![Eight sentences highlighted by their Shapley values, then the largest pair and three-way interactions](docs/img/paper_text.png)

A language model (Qwen3.5-4B) answering a question about eight sentences, each deleted when absent,
drawn by `expl.plot(triples=True)`: each sentence highlighted by its value, then the largest pair and
three-way interactions, where the three facts the answer needs form the largest triple although the
sister sentence alone is almost uncoloured. Tutorial: [06 Text](notebooks/06_text.ipynb); guide:
[Explaining text](docs/text.md).

## Install

shapcub is not on PyPI. Install it from its repository:

```bash
pip install "git+https://github.com/gon-uri/shapcub"                       # the only dependency is numpy
pip install "shapcub[pandas,plot] @ git+https://github.com/gon-uri/shapcub"  # tables and figures
```

For development, from the root of a clone of this repository:

```bash
pip install -e .                    # from the repository root; the only dependency is numpy
pip install -e ".[pandas,plot]"     # tables and figures: what the quick start needs
pip install -e ".[shap]"            # adds shap, for to_shap() and shap's own plots
pip install -e ".[shapiq]"          # adds shapiq, for to_shapiq() and the shapiq wrappers (Python >= 3.12)
pip install -e ".[image]"           # images: scikit-image, pillow, matplotlib (+ torch for the adapters)
pip install -e ".[language]"        # text: matplotlib (+ torch and transformers for the adapters)
pip install -e ".[all]"             # pandas, matplotlib, shap, shapiq, scikit-image and pillow
pip install -e ".[notebooks]"       # what the notebooks need (Jupyter kernel, scikit-learn, pandas, matplotlib)
pip install -e ".[test]"            # pytest and scikit-learn
python -m pytest -q tests           # needs [test]; [all,test,notebooks] for every test
python -m pytest -q tests --runslow # also the exhaustive check of the 256-column array
```

Python 3.11 or later (tested on 3.11, 3.12 and 3.14, on macOS and, in continuous integration, on
Linux). The lowest versions tested are numpy 1.25, pandas 2.1, matplotlib 3.11, scikit-learn 1.4 and
shap 0.47; figures need matplotlib 3.11 or later, which itself needs Python 3.11. The `[shapiq]` extra
pins `shapiq>=1.8,<1.9`, which needs Python 3.12; on 3.11 the extra installs nothing and
`shapcub.shapiq_compat` is unavailable (the rest of the package and its tests work). With only
`[test]` installed, the tests that need pandas, matplotlib, shap or shapiq are skipped, each naming
the missing package. The test suite also runs the code blocks of this README.

## Quick start

```pycon
>>> import shapcub
>>> expl = shapcub.explain(model, X_test.iloc[0], X_train)
>>> expl.plot()
```

`model` is a fitted estimator (anything with `predict_proba` or `predict`) or any function of a batch
of rows (a function that returns several columns, such as `clf.predict_proba`, needs `target=` to
choose one; a classifier without `predict_proba`, such as `LinearSVC`, is explained by its
`decision_function` score, see the [FAQ](docs/faq.md#my-classifier-has-no-predict_proba-svc-linearsvc)). `X_train` supplies the **background**: reference rows from your data. When a feature is
"absent", it takes its values from these rows, and the **reference average** is the model's average
prediction over them. At most 100 rows are used (`max_background`); a note says when they are sampled.

![One prediction of a gradient-boosting classifier on Adult census](examples/adult_census/local_composite.png)

The figure comes from [`examples/adult_census.py`](examples/adult_census.py), which trains a
gradient-boosting classifier (trees of depth 3) on Adult census, explains one prediction, then
explains 300 rows. Its printed output is in
[`examples/adult_census/output.txt`](examples/adult_census/output.txt); the numbers below are taken
from it. The script reads the copy of Adult census cached by `shapiq_benchmark` (no download; that
module comes with shapiq, `pip install "shapiq>=1.8,<1.9"` on Python 3.12 or later, and is not a
dependency of shapcub). `plot()` returns a matplotlib Figure, made at 200 dpi:
`fig.savefig(path)` saves it sharp, `show=True` displays it outside a notebook; `plot(width=6.5)` (or 3.3)
makes it that many inches wide for a paper, with the type kept readable.

*What to read.* This person's predicted probability of earning above 50K is 0.155, against a
reference average of 0.269. Each thick bar is a feature's Shapley value, its share of that difference;
colour gives the direction: coral bars raise the prediction, indigo bars lower it (occupation, −0.088,
moved it most). The three thin lanes under a bar split it into parts that add up to it, always in the
same order: the feature's effect on its own (solid; the feature switched to this person's value, all
others absent), its share of pair interactions (lighter tint) and the remainder from groups of 3 or
more (palest tint, hatched). Each lane starts where the previous one ended and takes the colour of its
own direction, so a part that pushes against its bar shows in the other colour: for sex = Female the
hatched remainder is coral. The lower panel, on the same axis, lists the largest pairs: the open circle
is the pair's interaction with all other features absent, the filled circle with all present, the ink
tick the pair index, and the three numbers are printed on the right. Relationship = Wife and sex =
Female have the largest pair index: averaged over contexts, together they add +0.045 beyond their
separate contributions.

*What not to conclude.* The values describe this model's output, not causes in the world. The figure
itself carries no guarantee words; the notes printed with it (and the verdict) say that groups of 5 or
more features interact in this output, so the thick bars, the hatched lanes and the ticks are
approximate, with no error bound; the solid and tinted lanes and the circles are exact for every model. A
short hatched lane does not show that a value is accurate. Here the warning comes from the probability
scale: the logistic link that turns the model's raw score into a probability creates interactions of
every order. The same prediction explained on the raw score (`output="margin"`) gets no warning (see
the output file).

*Notes and annotations.* The figure is clean by default, ready for a slide or a paper. What it leaves
out is printed once when it is made and kept as `fig.notes`: the method, cost and reference, the
guarantee label of each mark, the verdict with its remedy and the short text. `expl.plot(annotations=True)`
draws the same into the figure ([example](examples/adult_census/local_composite_annotated.png)), and
`notes=False` prints nothing.

A whole data set takes three lines too:

```pycon
>>> ex = shapcub.Explainer(model, X_train, output="margin")
>>> es = ex(X_test)
>>> es.plot()
```

![300 rows of the same classifier, explained on its raw score](examples/adult_census/global_summary.png)

*What to read.* The example script explains 300 test rows on the model's raw score (the log-odds it
computes before the logistic link). A sum of trees of depth 3 has interaction order at most 3 on its
raw score, inside the class of the default rule (order <= 4), and no row was warned. Left: the
**reliance** of the model on each feature, the mean absolute value over the 300 rows (age is first,
0.64), as a slate bar with the same three parts as thin lanes in lighter slate. The ink whiskers are
95% intervals over rows: they show how much the choice of rows moves the mean, not an estimation error.
Neighbours whose order the rows do not settle are listed as ties in the printed notes (drawn as "≈"
brackets with `annotations=True`). Right: one dot per row at its contribution; a numeric feature's dots
go from light to dark teal as its value rises (higher age went with higher contributions), a
categorical feature's dots take one colour per category, with the key at the right.

*What not to conclude.* Reliance is how much this model uses a feature on these rows, not how much the
feature matters in the world. Features listed as tied are not ranked. "No row was warned" does not
prove the values exact.

## Is it for my problem?

| It works well when | Use something else when |
|---|---|
| You want each number with a stated condition for exactness, or more accuracy than about 10% relative error. | About 10% relative error is enough: sampling and regression estimators (the KernelSHAP family, permutation sampling) are as cheap or cheaper. |
| The explained output has low interaction order: an additive or pairwise model, or a sum of trees of depth 4 or less on its raw score. | You explain a tree ensemble and want only the values: a tree-specific algorithm (`shap.TreeExplainer` with `feature_perturbation="interventional"`) is the better choice, and the plan says so. |
| You want the split into parts and the pair interactions, from the same evaluations. | The model is noisy (different outputs for the same row): pass `noisy=True` or use another sampling estimator. |
| You want to see the cost and the guarantee before calling the model (`shapcub.plan`). | The model is threshold-like (a hard cut on a sum of features, a single deep tree, a probability that jumps from 0 to 1): use sampling, or all coalitions when there are few features. |

The evidence, and what it does not show. In the authors' benchmark (tabular models with 12 to 101
features), sampling and regression estimators reached about 10% relative error with as few or fewer
evaluations in 54 of 58 settings. Outside its exactness class, ArraySHAP (the default, under the key
`hybrid`) had lower median error than the best of 13 sampling and regression estimators at its own
budget in all 32 benchmark settings. That is a measured statement about
those settings, not a bound for your model, and not a claim that the rule is the better choice in
general.

## Explaining a model, step by step

```pycon
>>> expl                        # values, guarantee label, verdict, next steps
>>> print(expl.text())          # the same in at most 60 words
>>> print(expl.verdict)         # every check, in words
>>> expl.plot.bars(), expl.plot.ledger(), expl.plot.context(), expl.plot.waterfall()
>>> expl.to_pandas()            # one row per feature (needs pandas)
```

**Guarantee labels.** "Exact for every model" (a feature's effect on its own or in full context, pair
interactions with the other features absent or present) holds for any model. "Exact if interaction
order <= 4" (the default rule, ArraySHAP) means that the values equal the Shapley values of the explained
output, up to rounding, whenever no group of 5 or more features acts jointly. The **interaction
order** is the size of the largest group of features that acts jointly; a sum of trees of depth 4 or
less on its raw score is an example of order 4 or less. The explained output is the model on the
chosen scale, averaged over the background rows. The label does not say that your model has order 4
or less: the library cannot check that. The checks run on every row and can only warn. When none
fires, the verdict says so and adds "This does not prove the values exact". Outside its class a
rule has no error bound. For a binary classifier the verdict suggests `output="log_odds"`; with
`decision_function`, `output="log_odds"` reads that method when it agrees with the probabilities,
and `output="margin"` always reads the raw score.

```pycon
>>> print(shapcub.plan(X_test.iloc[0], X_train, model=model))    # no model call
>>> ex = shapcub.Explainer(model, X_train, output="margin")
>>> print(ex.plan(X_test))                                         # whole-run cost, still no call
```

**The plan** names the method, why it was chosen, its cost and its guarantee label, before the model
is called. A **coalition** is the explained row with some features replaced by background values;
each coalition costs one prediction per background row. With 14 features ArraySHAP evaluates
466 coalitions per row instead of all 2^14 = 16,384. Give `budget=` (coalitions per row),
`goal="exact"` (all coalitions), `goal="rough"` (sampling) or `assume_order=k` to change the choice;
`plan.details()` lists every option. Small problems are evaluated on all coalitions (exact for every
model).

```pycon
>>> es = ex(X_test, checkpoint="runs/adult")   # many rows: one plan, model calls shared
>>> es                                          # echo; the set verdict counts warned rows
>>> es.plot.importance(), es.plot.beeswarm()
>>> es.plot.dependence("age"), es.plot.interactions(), es.plot.waterfall()
>>> print(es.text())                            # at most 80 words
>>> es[0].plot()                                # one row of the set
>>> path = es.save("adult_300.npz")
>>> es = shapcub.load(path)
```

**Global views** are summaries of the stored rows and cost no model call. The dependence plot shows
each row's value against the feature's value, coloured by the partner with the largest mean pair
index, with a line for the feature's part on its own (the gap from the line to a dot is its
interactions); the interaction matrix shows the mean absolute pair index of every pair, and the
top-pairs list adds the mean signed index and the share of rows with the same sign. A
run with `checkpoint=` writes every 100 rows to disk and resumes where it stopped, with bit-identical
results. For long runs, start Python in a detached session that survives a closed terminal.
`shapcub.explain_game(v, n)` explains a set function on boolean coalitions instead of a model.

**When not to use the rules.** Noisy outputs: a model that gives different answers for the same row
(sampling at prediction time, dropout left on). The checks assume a deterministic output and cannot
tell noise from interactions. When the same input gives different outputs, the verdict says so and
every guarantee label of that row reads "not repeatable: no guarantee". Pass `noisy=True`, which uses
a sampling estimator with a standard error. Threshold-like models: they interact at every order. The
checks usually warn on such rows, and call the values "unreliable" when the output behaves like a
step, but they can miss it; such values should not be read. Tree ensembles and loose targets: see
[Is it for my problem?](#is-it-for-my-problem).

## Learn more

### Tutorials by kind of data

| Kind of data | Notebooks | Example script | Guide |
|---|---|---|---|
| Tabular | [01 Quick start](notebooks/01_quickstart.ipynb) · [02 Interactions](notebooks/02_interactions.ipynb) · [03 Explaining a data set](notebooks/03_explaining_a_dataset.ipynb) · [04 Guarantees and limits](notebooks/04_guarantees_and_limits.ipynb) | [`examples/adult_census.py`](examples/adult_census.py) ([output](examples/adult_census/output.txt)) | [Reading the figures](docs/reading_the_figures.md) · [Choosing a method](docs/choosing_a_method.md) |
| Images | [05 Images](notebooks/05_images.ipynb) | | [Explaining images](docs/images.md) |
| Text | [06 Text](notebooks/06_text.ipynb) | | [Explaining text](docs/text.md) |
| Any set function | [04 Guarantees and limits](notebooks/04_guarantees_and_limits.ipynb) (brute-force checks) | | [The rules](docs/rules.md) · [For mathematical readers](#for-mathematical-readers) |

**Notebooks** (in [`notebooks/`](notebooks/); offline, fixed seeds):

* [`01_quickstart`](notebooks/01_quickstart.ipynb): explain one prediction in three lines; read the
  figure, table, text and verdict; see the plan before any model call; probability or log-odds;
  groups, categorical columns, saving, and handing over to `shap`.
* [`02_interactions`](notebooks/02_interactions.ipynb): the split into on its own / in pairs /
  groups of 3+, the pair ledger, which of these numbers are exact for every model, strongest pairs
  over a data set, and shapcub's pair index next to shapiq's.
* [`03_explaining_a_dataset`](notebooks/03_explaining_a_dataset.ipynb): explain a few hundred rows
  of Adult census in one call, read the global figures and what they do not support, and run long
  jobs safely (checkpoints, resume). Needs the cached Adult census copy described above.
* [`04_guarantees_and_limits`](notebooks/04_guarantees_and_limits.ipynb): check the labels against
  brute-force Shapley values, see cases where the values are wrong and the checks stay silent, and
  when to use sampling or a tree algorithm instead.
* [`05_images`](notebooks/05_images.ipynb) and [`06_text`](notebooks/06_text.ipynb): a pretrained
  image classifier and a sentiment classifier (and a small generative model), every figure, removals,
  cost. They need open-licence weights already on disk; each says which, with licence and size.

**Guides** (in [`docs/`](docs/index.md), with a suggested reading order):
[what is guaranteed](docs/guarantees.md) ·
[choosing a method](docs/choosing_a_method.md) ·
[reading the figures](docs/reading_the_figures.md) ·
[coming from shap or shapiq](docs/coming_from_shap.md) ·
[explaining images](docs/images.md) ·
[explaining text](docs/text.md) ·
[FAQ](docs/faq.md) ·
[API reference](docs/api.md) ·
[the rules, for mathematical readers](docs/rules.md).

**Example script:** [`examples/adult_census.py`](examples/adult_census.py) and its
[output](examples/adult_census/output.txt).

## Images and text

The same machinery explains one prediction of an image or a text model. What is explained is a
**game** defined by three choices: the players (segments of the image, or words, sentences or spans of
the text), the removal (what an absent player looks like: a blurred patch, the mask token, deletion)
and the output (by default the log-odds of the predicted class). Every guarantee holds for that game.
With up to 14 players all coalitions are evaluated and every number is exact for every model; with
more, the values are approximate and the checks will usually warn. Each player's effect on its own,
and each pair's interaction with the others absent and present, are exact in every case. These pair
quantities are known (the two contexts of Archipelago's detection step; the self-context interaction
of MoXI); shapcub gives them all from one planned set of evaluations, with labels and figures.

```pycon
>>> from shapcub import image, language
>>> expl = shapcub.explain_image(image.from_transformers(net, processor), photo)   # 12 segments, blur
>>> expl.plot()                      # the photo, the value overlay, the largest pairs
>>> te = shapcub.explain_text(language.from_transformers(clf, tok), "The film was not bad at all.")
>>> te.plot.pair("not", "bad")       # the eight inputs behind the pair, as the model received them
```

![A cat photo beside its 12 segments filled by contribution to the log-odds of 'tiger cat', then the largest pair interactions](docs/img/image_composite.png)

![Eight versions of "The film was not bad at all." with the other words masked or kept, each with its log-odds](docs/img/text_pair.png)

The figures come from `microsoft/resnet-18` on scikit-image's `chelsea` photo and
`distilbert/distilbert-base-uncased-finetuned-sst-2-english` (both Apache-2.0); the pair card shows
the interaction of "not" and "bad": +15 with the other words masked, +21 with them present. Read
[Explaining images](docs/images.md) and [Explaining text](docs/text.md) for the options, adapters,
licences and limits. Install with `pip install -e ".[image]"` or `".[language]"`, plus `torch` and
`transformers` for the adapters. The model weights are not part of this repository; the photo of
these two figures (scikit-image's `chelsea`, CC0) appears in them, in the figures of
[Explaining images](docs/images.md) and in the outputs of notebook 05.

## How it works

A Shapley value averages a feature's contribution over all 2^n subsets ("coalitions") of the n
features. Instead of evaluating all of them, shapcub evaluates a fixed set chosen in advance: the
coalitions with very few features present, those with very few absent, and the rows of a small
combinatorial design (an orthogonal array). It then combines their values with fixed weights. If
the features of the explained output interact only in small groups (at most 4 features for the
default rule), these weights give the Shapley values exactly; otherwise they give an approximation
with no error bound, while the parts read directly from the evaluated coalitions stay exact.

## For mathematical readers

The rules are quadrature rules for the Owen integral `phi_i = ∫₀¹ g_i(p) dp`, where
`g_i(p) = Σ_{T∋i} m(T) p^{|T|-1}` and `m(T)` are the Harsanyi dividends (Möbius coefficients) of the
game. A rule of degree `t` returns the exact Shapley values of every game whose dividends vanish above
size `t`:

* coalitions of size `≤ a` give the derivatives `g_i^(k)(0)`, `k < a`; coalitions of size `≥ n-b`
  give `g_i^(k)(1)`, `k < b` (**end layers**, rule `H(a,b)`, exact to order `a + b`);
* one shared orthogonal array of strength 5 gives the midpoint `g_i(1/2)` (the Banzhaf value) of all
  players at once, exactly on games of order `≤ 4`; **ArraySHAP** (the rule with the key
  `hybrid`: `shapcub.hybrid`, `method="hybrid"`) combines it with H(2,2).

A *game* is any callable that takes a boolean NumPy array of shape `(m, n)` (rows = coalitions) and
returns `m` floats, the convention of `shapiq` games. Every rule builds its design, removes duplicates
and calls the game **once** on the distinct coalitions. The table of rules with their costs and error
constants, the strength-5 arrays and the notes on the shapiq wrappers are in
[docs/rules.md](docs/rules.md); the statements of the paper, in words, are in
[What is guaranteed](docs/guarantees.md#for-mathematical-readers).

### 1. A model prediction through the low-level rules

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
import shapcub
from shapcub.games import ImputationGame, exact_shapley_bruteforce

X, y = load_diabetes(return_X_y=True)                 # 10 features
model = RandomForestRegressor(n_estimators=20, max_depth=4, random_state=0).fit(X[:300], y[:300])
game = ImputationGame(model.predict, x=X[400], background=X[:20])   # v(S) = mean_b f(x_S, b_-S)

res = shapcub.hybrid(game, n=10)          # end layers of depth 2 + strength-5 array midpoint
print(res.values)                         # 10 Shapley values
print(res.n_evaluations)                  # 340 distinct coalitions (of 1024)
print(res.efficiency_gap)                 # sum(values) - (v(N) - v(empty)): ~1e-13 here

exact = exact_shapley_bruteforce(game, 10)
print(np.abs(res.values - exact).max())   # ~1e-13: depth-4 trees give an order-4 game
```

`shapcub.hermite(game, n, a, b)`, `shapcub.simpson_oa(game, n)` and `shapcub.ffd_rd(game, n, seed=0)`
have the same interface and return the same result object.

**`seed`.** The only random choice in the rules is which array column goes to which player, and
`seed=None` (the default) means *no random choice*: the rule uses the columns in their natural order.
With an integer `seed`, `simpson_oa` and `hybrid` draw `n` columns from the whole mother array (30 of
32 at n = 30, 101 of 128 at n = 101), and `ffd_rd` applies the random column permutation of the
published algorithm. **`ffd_rd` with `seed=None` is the unpermuted design, not Algorithm 1 as
published**; pass a seed whenever a result is reported as "FFD-RD". (In
`shapcub.games.random_k_additive`, a generator of random test games, `seed=None` does draw fresh
entropy.)

### 2. Knowing when not to trust the answer

Off its exactness class a rule is biased. Two free diagnostics come with every result: the
efficiency gap, and (with `levels=True`) the estimates of all nested lower levels computed from the
same evaluations.

```python
import shapcub
from shapcub.games import DividendGame, random_k_additive, threshold_game

game = random_k_additive(n=20, t=8, seed=0)           # dividends up to size 8: outside every class
res = shapcub.hermite(game, n=20, a=3, b=2, levels=True)
print(res.efficiency_gap)                             # far from 0: the game is not of order <= 5
for row in res.level_gaps():                          # |phi - phi_level|^2 / |phi|^2
    print(row["rule"], row["n_evaluations"], row["gap"])
print(res.efficient_values().sum())                   # additive efficiency correction

# Neither diagnostic is a guarantee, and they fail on different games:
res = shapcub.hermite(threshold_game(15, 8), n=15, a=2, b=2, levels=True)
print(res.values.max(), [row["gap"] for row in res.level_gaps()])   # 0.0 [0.0, 0.0, 0.0]: all levels agree on a wrong answer
print(res.efficiency_gap)                                           # -1.0: only the efficiency gap flags it

game = DividendGame(12, [range(0, 6), range(6, 12)], [1.0, -1.0])   # two opposite size-6 interactions
res = shapcub.hermite(game, n=12, a=2, b=2, levels=True)
print(res.efficiency_gap)                                           # 0.0, yet every value is off by 1/12 (true values +-1/6)
print(max(row["gap"] for row in res.level_gaps()))                  # 25.0: here the level gaps flag it
```

Both diagnostics are heuristics. On `threshold_game(15, 8)` every `hermite` rule returns 0 for all
players and all level gaps are exactly 0, so the level gaps are blind; the efficiency gap (−1) does
flag that failure. The efficiency gap is in turn exactly 0 whenever `Σ_k k·e(k)·M_k = 0` (`M_k` = sum
of the size-k dividends), as in the second example, although the estimate is wrong. Both can vanish
together: for the difference of two threshold games on disjoint halves of 16 players
(`threshold_game(16, 4, members=range(8))` minus the same on `range(8, 16)`) every `hermite` level
returns 0 with efficiency gap 0 and level gaps 0, while the true values are ±1/8.

### 3. What an interaction order costs

```python
from shapcub import theory

theory.lower_bound(n=30, t=4)                 # 872: no exact method for order 4 can use fewer values
theory.n_evaluations("hermite", 30, a=2, b=2) # 932 = n^2 + n + 2
theory.n_evaluations("hybrid", 30)            # 2978
theory.hermite_weights(2, 2)                  # ((1/2, 1/12), (1/2, -1/12)) as Fractions
theory.error_constant(2, 2, k=10)             # Fraction(-7, 20): weight error of a size-10 dividend
theory.birkhoff_weights(theory.HYBRID_CONDITIONS)   # (7/30, 1/60, 8/15, 7/30, -1/60)
```

### 4. With shapiq

```python
from shapcub.games import random_k_additive
from shapcub.shapiq_compat import HermiteSHAP, HybridSHAP

game = random_k_additive(n=16, t=6, seed=0)      # any shapiq game or callable works
approx = HybridSHAP(n=16, random_state=0)
iv = approx.approximate(budget=600, game=game)   # shapiq InteractionValues, index "SV", order 1
iv[(3,)]                                         # Shapley value of player 3
iv.estimation_budget                             # 528: the coalitions actually used, not the 600 requested
approx.last_result_.efficiency_gap               # the shapcub result of the last call
```

The wrappers use a fixed budget, fall back to a cheaper rule (with a warning) when the budget is too
small, and are not efficient off the class; the details are in
[docs/rules.md](docs/rules.md#with-shapiq). `HybridSHAP` is ArraySHAP as a shapiq approximator.

### Modules

* `shapcub.rules`: `hermite`, `simpson_oa`, `hybrid` (ArraySHAP), `ffd_rd`, `CubatureResult`.
* `shapcub.designs`: `layer`, `end_layers`, `oa_strength5`, `oa_strength5_mother`,
  `assign_columns`, `array_strength`, `check_strength5`, `ffd_recursive_design`,
  `unique_coalitions`.
* `shapcub.theory`: `lower_bound`, `n_evaluations`, `weight_norm`, `hermite_weights`,
  `birkhoff_weights`, `error_constant`, `quadrature_error_constant`, `predicted_efficiency_gap`,
  `design_is_exact`.
* `shapcub.games`: `random_k_additive` / `DividendGame` (exact Shapley values from the dividends),
  `table_game`, `exact_shapley_bruteforce`, `ImputationGame`, `threshold_game`, `CountingGame`.
* `shapcub.shapiq_compat`: `HermiteSHAP`, `HybridSHAP` (needs `shapiq`).
* The practitioner layer: `shapcub.explain`, `shapcub.plan`, `shapcub.Explainer`,
  `shapcub.explain_game`, `shapcub.load` ([API reference](docs/api.md)).

## Limitations

* **Exactness is a statement about low-order games only.** On games with large high-order
  dividends all rules are biased. The end-layer rules are the most fragile: their error constants
  grow like `k^(b−1)` in the dividend size k (bounded only for b = 1: below 1/2 for H(1,1) and 1/3
  for H(2,1); about −k/12 for H(2,2), k²/120 for H(3,3)). A deeper level is not guaranteed to be
  better on such games: in the authors' experiments H(3,2) was worse than H(2,2) on the
  neural-network games, although each of its constants is smaller. ArraySHAP is not immune: its
  quadrature constant grows like `−(k−1)/60` and exceeds Simpson's bounded constant in absolute
  value for dividends of size 19 or more. On threshold/majority games every rule here fails.
* **No efficiency off the class.** `Σ phî_i ≠ v(N) − v(∅)` in general; `efficient_values()` applies
  a uniform additive correction, which does not repair the individual values. (The practitioner
  layer applies the same adjustment by default and keeps the raw values in `raw_values`.)
* **The diagnostics are heuristics.** The efficiency gap and the nested-level gaps can each be
  exactly 0 on a wrong estimate ([section 2](#2-knowing-when-not-to-trust-the-answer) above).
* **Fixed, lumpy budgets.** A rule needs exactly its design; nothing useful is done with a budget
  between two levels. ArraySHAP needs about `N5(n) + n²` values — 1.9× the H(2,2) budget at
  n = 16, 3.2× at n = 30, 4.2× at n = 101 — and `N5` jumps at n = 7, 8, 10, 17, 19, 33, 65, 129, 257.
  The arrays are not always the smallest known (a 1 024-row array exists for 19 ≤ n ≤ 24 and is
  not implemented); at most 512 players are supported by the array rules.
* **Deterministic value functions.** If each coalition value carries independent noise of standard
  deviation σ (e.g. sampled imputation), an estimate has standard deviation σ times the ℓ2-norm of
  its weights, `theory.weight_norm(rule, n, ...)`. That norm grows like `n^(max(a,b)−1)` for
  H(a,b): it is 1 for H(1,1), about n/6 for H(2,2) (15.8 at n = 101), about n²/46 for H(3,2) (218
  at n = 101) and n²/66 for H(3,3) (149 at n = 101). For ArraySHAP it grows linearly, about
  (n − 15)/30 (0.34 at n = 24, 2.9 at n = 101); for `simpson_oa` and `ffd_rd` it stays
  between 0.33 and 0.41 for every n ≥ 10. The rules have no variance estimate (`noisy=True` in the
  practitioner layer switches to a sampling estimator that has one).
* **Array rules depend on the column assignment.** Off the class, `simpson_oa` and `hybrid` give
  different values for different `seed`s (`seed=None` uses the first columns in order, a
  structured subset); they do not give null players 0 and do not preserve symmetry.
* **FFD-RD baseline.** Only Algorithm 1 of Zhou et al. is implemented (no bias correction), and
  only seeded calls are the published algorithm.
* **Lower bound scope.** `theory.lower_bound` is a worst-case bound for exact recovery of all
  players' values on the whole class; it says nothing about approximate or randomised
  estimators, or sparse sub-classes, and it is not attained in general.
  `theory.design_is_exact` is a floating-point least-squares check for small n, not a proof.
* **Round-off.** The end-layer formulas subtract large multiples of layer sums; relative errors
  on in-class games are around 1e-14 for H(2,2) and ArraySHAP at n = 101, 1e-11 for H(3,2) at
  n = 101, but about 1e-8 for levels with `max(a, b) ≥ 4` at n ≥ 60 (H(4,1) at n = 101, H(5,1) at
  n = 60), just short of the 1e-9 that the tests assert for shallower levels.
* **Memory.** Designs are materialised as boolean `(m, n)` arrays and de-duplicated in one piece,
  which costs about four times the design. Measured peak memory: 0.16 GB for ArraySHAP at
  n = 101 (43 070 coalitions); 1.0 GB for ArraySHAP at n = 257 and 1.8 GB at n = 512 (the
  512-column array alone is 524 288 rows, 0.27 GB); 1.2 GB for H(3,2) at n = 200 (1.35 million
  coalitions); 2.0 GB for H(4,1) at n = 101 (4.25 million); 1.7 GB for `ffd_rd` at n = 512, which
  stacks all n per-player designs before de-duplication (4n³ to 8n³ bytes: 0.5 GB at n = 512,
  4 GB at n = 1000, and about three times that at peak). Use `batch_size` to
  bound the size of each game call; it does not reduce the design itself.
* **Evidence.** The test suite checks the rules against brute-force Shapley values and pins their
  values on synthetic games at n = 16, 30 and 101 against an independent implementation. The
  benchmark results quoted above are measured statements about those settings; they do not
  establish that any rule beats sampling-based estimators on a given model class.

## The paper

shapcub accompanies the paper

> *The Price of Exact Shapley Values: Lower Bounds by Interaction Order, Deterministic Rules, and
> ArraySHAP*, Gonzalo Uribarri and Antonis Matakos (Stockholm University), 2026.

In the library, the lower bounds are `shapcub.theory.lower_bound`, the deterministic rules are
`shapcub.hermite`, `shapcub.simpson_oa` and `shapcub.hybrid`, and ArraySHAP is the default rule
(under the key `method="hybrid"`). [What is guaranteed](docs/guarantees.md#for-mathematical-readers)
states the paper's results in words.

The code of the paper's experiments and its online appendix are in the companion repository
[arrayshap-paper](https://github.com/gon-uri/arrayshap-paper).

## How to cite

If you use shapcub, please cite the paper above. Its full reference is in
[CITATION.cff](CITATION.cff), in the Citation File Format.

## Licence

MIT, see [LICENSE](LICENSE). Changes: [CHANGELOG.md](CHANGELOG.md). Contributing and running the
tests: [CONTRIBUTING.md](CONTRIBUTING.md). The logo files are in [`branding/logo/`](branding/logo/).
