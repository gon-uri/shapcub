"""Tests of specific behaviours of the public API.

Each test goes through the public API (shapcub.explain / Explainer / plan) unless the behaviour is in
a private helper that the public path cannot reach deterministically.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

import shapcub
import shapcub._common
from shapcub import reductions as R
from shapcub._common import G_ALL, _fmt_difference, fmt_levels, fmt_sig


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def _noisy(eps: float, seed: int = 0):
    rng = np.random.default_rng(seed)

    def f(Z):
        Z = np.asarray(Z, dtype=np.float64)
        return Z.sum(1) + eps * rng.normal(size=len(Z))
    return f


def _cubic(Z):
    Z = np.asarray(Z, dtype=np.float64)
    return np.tanh(Z @ np.linspace(-1, 1, Z.shape[1])) + Z[:, 0] * Z[:, 1] * Z[:, 2] * Z[:, 3] * Z[:, 4]


# ------------------------------------------------------------------ D0: nothing certifies exactness
def test_not_repeatable_output_has_no_exact_remedy_and_no_i1():
    rng = np.random.default_rng(1)
    bg, x = rng.normal(size=(20, 6)), rng.normal(size=6)
    e = _quiet(shapcub.explain, _noisy(1e-2), x, bg, method="hybrid", progress=False)
    assert e.verdict.status == "warning" and any(c.id == "D0" for c in e.verdict.checks)
    assert "goal=\"exact\"" not in e.verdict.remedy and "exact for every model" not in e.verdict.remedy
    assert e.verdict.remedy == "Remedy: make the model's output repeatable (fix its random seed), or pass noisy=True."
    assert not any(c.id in ("I1", "I2") for c in e.verdict.checks)
    for s in (str(e), repr(e), str(e.verdict), e.verdict.long(), e.text()):
        assert not re.search(r"exact for every model|exact up to rounding|values exact", s), s


def test_set_headline_omits_other_rows_when_every_row_warned():
    rng = np.random.default_rng(2)
    es = _quiet(shapcub.explain, _noisy(1e-2), rng.normal(size=(6, 5)), rng.normal(size=(10, 5)),
                progress=False)
    assert es.verdict.n_warned == 6
    assert "The other rows passed" not in es.verdict.headline
    assert es.verdict.headline.endswith("include them. See es.verdict.")


def test_derived_global_labels_follow_a_demoted_set():
    pytest.importorskip("pandas")
    rng = np.random.default_rng(3)
    es = _quiet(shapcub.explain, _noisy(1e-2), rng.normal(size=(8, 5)), rng.normal(size=(10, 5)),
                progress=False)
    imp, mat = R.importance(es), R.interaction_matrix(es)
    for g in (imp.guarantees, mat.guarantees, es.to_pandas("pairs").attrs["guarantees"],
              es.to_pandas("importance").attrs["guarantees"]):
        assert G_ALL not in g.values(), g
        assert not any("exact" in v for v in g.values()), g


# ------------------------------------------------------------------ pair tables of a set and notes I1/I2
def test_set_rows_without_pair_tables_name_no_pair_quantities():
    rng = np.random.default_rng(4)
    X, bg = rng.normal(size=(5, 6)), rng.normal(size=(5, 6))
    es = _quiet(shapcub.Explainer(_cubic, bg, method="H(2,1)", seed=2), X, progress=False)
    assert es.pairs.tier == "none" and es.verdict_context.has_pairs is False
    for i in range(len(X)):
        for c in es[i].verdict.checks:
            assert "pair_index_raw" not in c.sentence and "pair values" not in c.sentence
    es = _quiet(shapcub.Explainer(_cubic, bg, method="hybrid", seed=2), X, progress=False)
    assert es.pairs.tier == "full" and es.verdict_context.has_pairs is True


# ------------------------------------------------------------------ sampling: default budget, NaN se
@pytest.mark.parametrize("n", [2, 3, 4, 6, 8, 10, 14])
def test_default_sampling_budget_estimates_the_standard_error(n):
    for kw in ({"noisy": True}, {"method": "permutation"}):
        p = shapcub.plan(np.zeros(n), np.zeros((5, n)), **kw)
        assert p.method == "permutation"
        assert p.params["n_pairs"] >= (30 if n >= 8 else 10), (n, kw, p.params)
        assert not any("cannot be estimated" in note for note in p.notes)


def test_noisy_default_reports_a_finite_standard_error():
    rng = np.random.default_rng(5)
    e = _quiet(shapcub.explain, _noisy(1e-3), rng.normal(size=10), rng.normal(size=(10, 10)), noisy=True,
               progress=False)
    assert np.isfinite(e.standard_error).all()
    assert not any(c.id == "D5" and not np.isfinite(c.statistic) for c in e.verdict.checks)


def test_too_few_pairs_texts_say_the_standard_error_cannot_be_estimated():
    rng = np.random.default_rng(6)
    X, bg = rng.normal(size=(4, 10)), rng.normal(size=(10, 10))
    e = _quiet(shapcub.explain, _cubic, X[0], bg, method="permutation", budget=60, seed=0, progress=False)
    assert e.plan.params["n_pairs"] < 10 and np.isnan(e.standard_error).all()
    assert "nan" not in e.text().lower()
    assert e.text().endswith("too few samples to estimate the standard error; no error bound.")
    es = _quiet(shapcub.explain, _cubic, X, bg, method="permutation", budget=60, seed=0, progress=False)
    t = es.text()
    assert "exceeds 10%" not in t and "too few samples to estimate the standard error" in t


# ------------------------------------------------------------------ levels: echo = title = text
def test_echo_title_and_text_print_the_same_levels():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(200, 4))

    def model(Z):
        Z = np.asarray(Z, dtype=np.float64)
        return 11222.0 + 60 * Z[:, 0] + 40 * Z[:, 1] + 25 * Z[:, 2] * Z[:, 3]

    x = np.array([2.0, 1.5, 0.3, 0.2])
    e = _quiet(shapcub.explain, model, x, X[:50], progress=False)
    vN, v0 = fmt_levels([e.prediction, e.baseline])
    assert f"prediction {vN} · difference {_fmt_difference([e.prediction, e.baseline], e.difference)}" in repr(e)
    assert f"= {v0} (" in repr(e)
    assert e.text().split(" (")[0].endswith(f"{vN} against an average of {v0} over 50 reference rows")
    es = _quiet(shapcub.explain, model, X[:30], X[50:100], progress=False)
    mN, m0 = fmt_levels([es.prediction.mean(), es.baseline.mean()])
    assert f"mean prediction {mN}" in repr(es) and f"= {m0} (" in repr(es)
    assert f"averaged {mN} against a reference average of {m0}" in es.text()


# ------------------------------------------------------------------ messages say what to do
def test_wrong_calls_say_what_to_do():
    sk = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(8)
    X = rng.normal(size=(40, 4))
    reg = sk.LinearRegression().fit(X, X[:, 0])
    clf = sk.LogisticRegression().fit(X, (X[:, 0] > 0).astype(int))
    cases = [
        (lambda: shapcub.explain(reg, X[0], X, output="proba"), TypeError, "omit output"),
        (lambda: shapcub.explain(clf, X[0], X, target=5), ValueError, "pass for example target=1"),
        (lambda: shapcub.explain(reg, X[0], X, feature_names=["a", "b"]), ValueError, "pass 4 names"),
        (lambda: shapcub.explain(reg, X[0, :3], X), ValueError, "pass x with the background's columns"),
        (lambda: shapcub.explain_game(lambda Z: Z.sum(1), 3, feature_names=["a"]), ValueError,
         "1 name for 3 players; pass 3 names"),
    ]
    for call, exc, words in cases:
        with pytest.raises(exc) as err:
            _quiet(call)
        assert words in str(err.value), str(err.value)


def test_unfitted_plain_model_gets_a_fit_hint():
    class Plain:
        def predict(self, Z):
            raise AttributeError("model has no attribute 'weights_'; was fit() called?")

    rng = np.random.default_rng(9)
    X = rng.normal(size=(10, 3))
    with pytest.raises(shapcub._common.ModelError) as err:
        _quiet(shapcub.explain, Plain(), X[0], X)
    assert str(err.value).endswith("call it on background.head() to check; it looks unfitted: call model.fit(...) first")
