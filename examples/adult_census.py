"""Worked example: explaining a gradient-boosting classifier on Adult census with shapcub.

Read it top to bottom. It
  1. loads Adult census with examples/_data.py (shapiq_benchmark's cached copy, no network; the
     split of experiments/common.py, readable column names and decoded categories);
  2. trains a gradient-boosting classifier (histogram trees of depth <= 3);
  3. explains one prediction: plan, echo, text, verdict and the local figures;
  4. explains it again on the model's raw score (the log-odds it computes before the logistic
     link), where trees of depth <= 3 lie inside the rule's exactness class;
  5. explains 300 test rows at once: echo, verdict, global text and the global figures.

Every figure is written as PNG into examples/adult_census/. The figures are clean (title, legend, marks,
value labels): how they were computed, what is guaranteed and the verdict are kept out of the figure as
notes, printed below for the main figures (fig.notes), and drawn into the figure only with
annotations=True (local_composite_annotated.png). Run from the project root:

    python examples/adult_census.py

It takes about a minute on a laptop (most of it in the 300-row run: 300 x 466 coalitions x 100
background rows = 14 million predictions).
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")                     # files only; shapcub never draws through pyplot itself

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

import shapcub  # noqa: E402

OUT = Path(__file__).with_suffix("")      # examples/adult_census/
OUT.mkdir(exist_ok=True)
warnings.simplefilter("always", shapcub.ShapcubNote)     # print every note and warning of every call
warnings.simplefilter("always", shapcub.ShapcubWarning)
# one line per warning, without the absolute path of this script (output.txt is shared)
warnings.formatwarning = lambda message, category, *args, **kwargs: f"{category.__name__}: {message}\n"


def section(title: str) -> None:
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def save(fig, name: str, *, show_notes: bool = False) -> None:
    """Write the figure (created at 200 dpi, so savefig needs no dpi) and, for the main figures, print
    its notes: what it shows, the method and reference, what is guaranteed, and the verdict. Every
    figure below is made with notes=False, so that nothing is printed twice; fig.notes holds the
    text either way."""
    fig.savefig(OUT / f"{name}.png")
    print(f"[figure] {OUT.name}/{name}.png")
    if show_notes:
        print(f"[notes of {name}.png]")
        print(fig.notes)


# ---------------------------------------------------------------------------------------------- 1. data
# examples/_data.py, shared with the notebooks, reads the copy of Adult census cached by
# shapiq_benchmark (no network) and splits it as the paper's experiments do (experiments/common.py of
# the companion repository arrayshap-paper): a fixed permutation
# seeded by [20261110, crc32("adult_census")], the first min(4000, 0.8 N) rows for training and every
# other row for testing. It returns pandas objects: 14 columns with readable names, the 8 categorical
# columns as pandas categoricals with their original strings (the benchmark copy is ordinal-coded and
# standardised; the loader reads the raw values from the same cache and checks them against the
# codes), and 0/1 labels (1 = income above 50K).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _data import load_adult  # noqa: E402

N_EXPLAINED = 300
try:
    X_train, X_rest, y_train, y_rest = load_adult(n_train=4000)
except (FileNotFoundError, ImportError) as err:      # no cached copy of the data: stop with the message
    raise SystemExit(f"examples/adult_census.py cannot run: {err}") from None
X_test = X_rest.iloc[:N_EXPLAINED]                       # the explained rows: the first 300 test rows
label = np.array(["<=50K", ">50K"])

# ---------------------------------------------------------------------------------------------- 2. model
model = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.1,
                                       categorical_features="from_dtype", random_state=0)
model.fit(X_train, label[y_train.to_numpy()])
section("Data and model")
print(f"Adult census: {len(X_train) + len(X_rest):,} rows, {X_train.shape[1]} features; "
      f"trained on {len(X_train):,} rows")
print(f"model: {type(model).__name__}(max_depth=3), test accuracy "
      f"{(model.predict(X_rest) == label[y_rest.to_numpy()]).mean():.3f}")

# ---------------------------------------------------------------------------------------------- 3. one prediction
x = X_test.iloc[0]
explainer = shapcub.Explainer(model, X_train)            # 4,000 rows -> a 100-row reference sample (note)

section("Plan (no model call yet)")
print(explainer.plan(x))

section("One prediction: echo")
t0 = time.perf_counter()
expl = explainer(x)
print(f"({time.perf_counter() - t0:.1f} s)")
print(repr(expl))

section("One prediction: table")
print(expl)

section("One prediction: text (at most 60 words)")
print(expl.text())

section("One prediction: verdict")
print(expl.verdict)

section("One prediction: figures")
save(expl.plot(notes=False), "local_composite", show_notes=True)
# the same figure with the notes drawn in: guarantee labels under the legend entries, the text as a
# caption and the verdict as a card (amber when it warns)
save(expl.plot(annotations=True, notes=False), "local_composite_annotated")
save(expl.plot.bars(notes=False), "local_bars")
save(expl.plot.ledger(notes=False), "local_ledger")
save(expl.plot.context(notes=False), "local_context")
save(expl.plot.waterfall(notes=False), "local_waterfall")

# ---------------------------------------------------------------------------------------------- 4. raw score
# The verdict above points to the log-odds: a sum of trees of depth <= 3 has interaction order <= 3
# on its raw score, inside the hybrid rule's class (exact if interaction order <= 4), while the
# probability adds interactions of every order through the logistic link. output="margin" reads the
# raw score from decision_function. output="log_odds" gives the same numbers here: for a binary
# classifier it reads decision_function when that agrees with logit(predict_proba) on the first call,
# and otherwise recomputes the log-odds from predict_proba with round-off floors scaled to 1/min(p, 1-p).
section("The same prediction on the raw score (log-odds before the link)")
log_explainer = shapcub.Explainer(model, X_train, output="margin")
expl_lo = log_explainer(x)
print(repr(expl_lo))
print()
print(expl_lo.text())
print()
print(expl_lo.verdict)
save(expl_lo.plot(notes=False), "local_raw_score_composite", show_notes=True)

# ---------------------------------------------------------------------------------------------- 5. 300 rows
section(f"{N_EXPLAINED} rows: plan")
print(log_explainer.plan(X_test))

section(f"{N_EXPLAINED} rows: echo")
t0 = time.perf_counter()
es = log_explainer(X_test)                               # one plan, one design, model calls shared by rows
print(f"({time.perf_counter() - t0:.1f} s)")
print(repr(es))

section(f"{N_EXPLAINED} rows: verdict")
print(es.verdict)

section(f"{N_EXPLAINED} rows: global text (at most 80 words)")
print(es.text())

section(f"{N_EXPLAINED} rows: importance table")
print(es.to_pandas("importance").round(3).to_string())

# every view below reads the stored results only: no further model call
section(f"{N_EXPLAINED} rows: figures")
save(es.plot(notes=False), "global_summary", show_notes=True)
save(es.plot.importance(notes=False), "global_importance")
save(es.plot.beeswarm(notes=False), "global_beeswarm")
save(es.plot.dependence("age", notes=False), "global_dependence_age")
save(es.plot.dependence("age", show_pair=True, notes=False), "global_dependence_age_pair")
save(es.plot.dependence("relationship", notes=False), "global_dependence_relationship")
save(es.plot.interactions(notes=False), "global_interactions", show_notes=True)
save(es.plot.waterfall(notes=False), "global_waterfall_average")
save(es.plot.compare([0, 1, 2], notes=False), "global_compare")
save(es.plot.group_difference((X_test["sex"] == "Female").to_numpy(), names=("female", "male"), notes=False),
     "global_group_difference_sex")
# the explained prediction of section 3 (row 0) within the population: its |value| on each importance
# bar and its point on each swarm (es[0].plot() would repeat local_raw_score_composite exactly)
save(es.plot(highlight=0, notes=False), "global_summary_highlight_row0")
