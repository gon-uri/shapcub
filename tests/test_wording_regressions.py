"""Regression tests of the wording of plans, notes and errors."""
from __future__ import annotations

import io
import contextlib
import warnings

import numpy as np
import pytest

import shapcub
from shapcub import _common as C
from shapcub import diagnostics as D
from shapcub import games
from shapcub import planning as P

from test_diagnostics import run_row


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


@pytest.fixture(scope="module")
def svm_data():
    from sklearn.datasets import make_classification
    from sklearn.svm import LinearSVC
    X, y = make_classification(200, 6, random_state=0)
    return LinearSVC().fit(X, y), X


def test_auto_explains_score_of_classifier_without_predict_proba(svm_data):
    m, X = svm_data
    e = _quiet(shapcub.explain, m, X[0], X[:50])
    assert "margin" in e.output_label                      # not 'prediction' (the class label as a number)
    assert np.isclose(e.prediction, m.decision_function(X[:1])[0])
    assert shapcub.plan(X[:3], X[:50], model=m).output_kind == "margin"


def test_link_message_suggests_an_accepted_output(svm_data):
    m, X = svm_data
    with pytest.raises(TypeError, match="output='proba'") as err:
        shapcub.explain(m, X[0], X[:50], link="logit")
    assert "output='probability'" not in str(err.value)
    assert "proba" in shapcub.masking.OUTPUTS


def test_plan_accepts_output_and_target():
    X = np.random.default_rng(0).normal(size=(30, 6))
    base = shapcub.plan(X[:3], X)
    p = shapcub.plan(X[:3], X, output="margin", target=1)
    assert (p.method, p.n_evaluations) == (base.method, base.n_evaluations)
    with pytest.raises(ValueError, match="unknown output"):
        shapcub.plan(X[:3], X, output="probability")


def test_benchmark_statements_carry_the_claims_scope():
    why = P.choose(30, background_rows=100).reason
    for text in (why, D.I3_SENTENCE):
        assert "lowest median error" not in text
        assert "best of 13 sampling and regression estimators" in text and "32 settings" in text
        assert "four baselines were not run" not in text
    rough = shapcub.plan(14, goal="rough")
    assert "33 of 52" not in str(rough) and "33 of 52" not in rough.details()
    assert "32 settings" in shapcub.plan(14).details()


def test_independence_wording():
    assert "independently of each other" not in C.FOREIGN_KEYWORDS["feature_perturbation"]
    assert "one background row" in C.FOREIGN_KEYWORDS["feature_perturbation"]
    X = np.random.default_rng(0).normal(size=(60, 4))
    X[:, 1] = X[:, 0] + 1e-3 * X[:, 1]
    check = D.dependence_note(X, ["a", "b", "c", "d"])
    assert check.fired and "independently of each other" not in check.sentence
    assert "one background row, independently of the kept ones" in check.sentence


def test_permutation_guarantee_is_per_run_below_order_three():
    g = C.guarantee_for("permutation", {})
    assert "mean is exact" not in g.words
    assert "each run is exact if no group of 3 or more features interacts" in g.words
    assert not C.wording_violations(g.words)
    rng = np.random.default_rng(1)
    n = 8
    W = np.triu(rng.normal(size=(n, n)), 1)
    b = rng.normal(size=n)

    def f(Z):
        Z = np.asarray(Z, float)
        return Z @ b + np.einsum("ri,ij,rj->r", Z, W, Z)

    x, bg = np.ones(n), np.zeros((1, n))
    exact = shapcub.explain(f, x, bg, goal="exact").values
    for seed in range(3):                       # every seed, not only on average
        v = _quiet(shapcub.explain, f, x, bg, method="permutation", budget=40, seed=seed).values
        assert np.allclose(v, exact, atol=1e-12)


def test_d6_names_its_denominator():
    n = 10
    g = games.DividendGame(n, [tuple(range(n))], [1.0])
    r = run_row(g, n, "hermite(1,1)")
    d6 = next(c for c in r.verdict.checks if c.id == "D6")
    s_raw, delta = float(r.record["s_raw"]), float(r.record["delta"])
    want = "of their total absolute size" if s_raw >= abs(delta) else "of the prediction minus the baseline"
    assert want in d6.sentence


# The floor of the matrix cell numbers (>= Scale().pt(10)) is tested in test_plots_pairs.py.


def test_progress_line_singular():
    X = np.random.default_rng(0).normal(size=(20, 3))
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        _quiet(shapcub.explain, lambda Z: Z.sum(axis=1), X[0], X[:1], progress=True)
    first = buf.getvalue().splitlines()[0]
    assert first.startswith("shapcub: 1 row, 1 model call, ")
    assert " rows" not in first and " calls" not in first


def test_compare_titles_share_precision():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from shapcub import plots_global as PG
    X = np.random.default_rng(0).normal(size=(40, 4))
    es = _quiet(shapcub.explain, lambda Z: Z[:, 0] + 0.001 * Z[:, 1], X[:6], X)
    dec = PG._compare_decimals(es, [0, 1, 2])
    heads = [PG._compare_head(es, r, 10.0, dec) for r in (0, 1, 2)]
    numbers = [h.split("\n")[1].split(" · difference ") for h in heads]
    lengths = {len(s.split(".")[-1]) for pair in numbers for s in pair if "." in s}
    assert len(lengths) == 1


def test_compare_title_shares_the_heads_precision():
    """The compare title's levels use the decimals of the panel heads (_compare_decimals), so that the
    title never prints −1.693 above heads printing −1.6931."""
    pytest.importorskip("matplotlib")
    import re
    import matplotlib
    matplotlib.use("Agg")
    from shapcub import plots_global as PG
    X = np.random.default_rng(0).normal(size=(40, 4))
    es = _quiet(shapcub.explain, lambda Z: Z[:, 0] + 0.001 * Z[:, 1], X[:6], X)
    dec = PG._compare_decimals(es, [0, 1, 2])
    assert dec is not None
    title = PG._compare_title(es, [0, 1, 2], dec)
    decimals = {len(m) for m in re.findall(r"\d\.(\d+)", title)}
    assert decimals == {dec}, title
