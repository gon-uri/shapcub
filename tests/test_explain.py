"""Integration tests of the public entry points (15 "integration"): explain_game
against brute force for every method, models end to end, warnings, errors, plan previews, imports."""
from __future__ import annotations

import inspect
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import shapcub
from shapcub import games
from shapcub._common import (FOREIGN_KEYWORDS, G_ALL, BudgetError, ModelError, ShapcubNote, ShapcubWarning,
                             wording_violations)
from shapcub.interactions import exact_from_table

ROOT = Path(__file__).resolve().parents[1]
# method -> (interaction order inside its class, plan method name)
IN_CLASS = {"enumeration": (6, "enumeration"), "hybrid": (4, "hybrid"), "H(2,2)": (4, "hermite(2,2)"),
            "H(2,1)": (3, "hermite(2,1)"), "H(1,2)": (3, "hermite(1,2)"), "H(1,1)": (2, "hermite(1,1)"),
            "permutation": (2, "permutation")}


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ShapcubWarning)
        warnings.simplefilter("ignore", ShapcubNote)
        return fn(*a, **k)


def _scale(game, n):
    t = games.game_table(game, n)
    return t, max(1.0, float(np.abs(t).max()))


# ------------------------------------------------------------------ explain_game against brute force
@pytest.mark.parametrize("method", list(IN_CLASS))
@pytest.mark.parametrize("n", [5, 9, 13])
def test_explain_game_exact_inside_the_class(method, n):
    order, name = IN_CLASS[method]
    for seed in range(4):
        game = games.random_k_additive(n, min(order, n), seed=1000 * n + seed, n_terms=40)
        table, scale = _scale(game, n)
        phi, I = exact_from_table(table)
        # 10 pairs or more: below that the sampling error is not estimated and D5 fires
        budget = 30 * n if method == "permutation" else None
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            e = shapcub.explain_game(game, n, method=method, budget=budget, seed=seed)
        assert e.method == name
        fired = {c.id for c in e.verdict.checks if c.fired and c.id.startswith("D")}
        # no check fires on order <= 3; on order 4 only D3 (the pair indices leave their class)
        assert fired <= ({"D3"} if order == 4 and n >= 4 else set()), (method, n, seed, str(e.verdict))
        sw = [x for x in w if issubclass(x.category, ShapcubWarning)]
        assert len(sw) == (1 if fired else 0)
        if not fired:
            assert e.verdict.status == "no_warning"
        np.testing.assert_allclose(e.values, phi, atol=1e-10 * scale)
        np.testing.assert_allclose(e.raw_values, phi, atol=1e-10 * scale)
        full = 2 ** n - 1
        np.testing.assert_allclose(e.alone, [table[1 << i] - table[0] for i in range(n)], atol=1e-12 * scale)
        np.testing.assert_allclose(e.full_context, [table[full] - table[full - (1 << i)] for i in range(n)],
                                   atol=1e-12 * scale)
        assert e.prediction == pytest.approx(table[full], abs=1e-12 * scale)
        assert e.baseline == pytest.approx(table[0], abs=1e-12 * scale)
        if e.pair_index is not None and order <= 3 or method == "enumeration":
            off = ~np.eye(n, dtype=bool)
            np.testing.assert_allclose(e.pair_index[off], I[off], atol=1e-9 * scale)
        for s in (repr(e), str(e), e.text(), str(e.verdict)):
            assert not wording_violations(s), s


@pytest.mark.parametrize("method,order", [("hybrid", 5), ("H(2,2)", 5), ("H(2,1)", 4), ("H(1,1)", 3)])
def test_explain_game_outside_the_class_warns(method, order):
    n = 10
    for seed in range(3):
        game = games.random_k_additive(n, order, seed=seed, n_terms=60, sizes=[order])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            e = shapcub.explain_game(game, n, method=method)
        sw = [x for x in w if issubclass(x.category, ShapcubWarning)]
        assert e.verdict.status != "no_warning"
        assert len(sw) == 1 and str(sw[0].message) == e.verdict.headline


def test_explain_game_evaluates_each_planned_coalition_once():
    # once each, except the full coalition: evaluated a second time in the same call (D0)
    n = 12
    full = np.packbits(np.ones(n, bool)).tobytes()
    for method in ("hybrid", "H(2,2)", "H(2,1)", "H(1,1)", "enumeration"):
        cg = games.CountingGame(games.random_k_additive(n, 3, seed=1))
        e = _quiet(shapcub.explain_game, cg, n, method=method)
        assert cg.n_calls == 1 and cg.max_multiplicity == 2 and cg.counts[full] == 2
        assert cg.n_distinct == e.n_evaluations == e.plan.n_evaluations == cg.n_rows - 1


def test_explain_game_defaults_and_values():
    n = 4
    game = games.random_k_additive(n, 4, seed=3)
    e = shapcub.explain_game(game, n, feature_values=[1.5, "red", True, 2])
    assert e.method == "enumeration" and e.guarantees["values"] == G_ALL
    assert e.feature_names == ["x0", "x1", "x2", "x3"] and e.display_values == ["1.5", "red", "True", "2"]
    assert e.model_name == "game" and e.provenance["game"] is True
    assert "players removed from the coalition" in repr(e)
    one = shapcub.explain_game(lambda c: c[:, 0] * 3.0 + 1, 1)
    assert one.method == "trivial" and one.values[0] == pytest.approx(3.0)
    with pytest.raises(ValueError):
        shapcub.explain_game(game, 0)
    with pytest.raises(ValueError, match="seed=-1 is not accepted"):
        shapcub.explain_game(game, n, seed=-1)
    with pytest.raises(TypeError):
        shapcub.explain_game(game, n, budget=100.0)
    with pytest.raises(ValueError, match="one"):
        shapcub.explain_game(lambda c: np.ones((len(c), 2)), 3)


# ------------------------------------------------------------------ models end to end
@pytest.fixture(scope="module")
def diabetes():
    pd = pytest.importorskip("pandas")
    sk = pytest.importorskip("sklearn.datasets")
    from sklearn.ensemble import RandomForestRegressor
    X, y = sk.load_diabetes(return_X_y=True, as_frame=True)
    model = RandomForestRegressor(n_estimators=20, max_depth=4, random_state=0).fit(X, y)
    return pd, X, y, model


class _Counted:
    """A model whose predict counts the rows it was asked for."""

    def __init__(self, model):
        self.model, self.rows, self.calls = model, 0, 0

    def predict(self, Z):
        self.rows += len(Z)
        self.calls += 1
        return self.model.predict(Z)


def test_random_forest_on_diabetes_end_to_end(diabetes):
    _, X, _, model = diabetes
    x, bg = X.iloc[0], X.iloc[100:130]
    cm = _Counted(model)
    e = _quiet(shapcub.explain, cm, x, bg)
    n = X.shape[1]
    assert e.method == "enumeration" and e.n_evaluations == 2 ** n          # 2^10 * 30 <= 10^6 (R6)
    assert cm.rows == e.n_evaluations * 30 == e.n_predictions and cm.calls == e.n_model_calls == 1
    game = games.ImputationGame(lambda Z: model.predict(X.iloc[:0].__class__(Z, columns=X.columns)),
                                x.to_numpy(), bg.to_numpy())
    np.testing.assert_allclose(e.values, games.exact_shapley_bruteforce(game, n), atol=1e-9)
    assert e.prediction == pytest.approx(model.predict(X.iloc[[0]])[0])
    assert e.output_kind == "prediction" and "prediction" in repr(e)
    # a rule on the same model: the parts exact for every model match brute force
    cm2 = _Counted(model)
    h = _quiet(shapcub.explain, cm2, x, bg, method="hybrid")
    assert cm2.rows == h.n_evaluations * 30 and h.n_evaluations == h.plan.n_evaluations
    np.testing.assert_allclose(h.alone, e.alone, atol=1e-9)
    np.testing.assert_allclose(h.full_context, e.full_context, atol=1e-9)
    np.testing.assert_allclose(h.pair_absent, e.pair_absent, atol=1e-9)
    np.testing.assert_allclose(h.values.sum(), e.values.sum(), atol=1e-9)


def test_set_rows_equal_single_row_explanations(diabetes):
    _, X, _, model = diabetes
    bg = X.iloc[200:220]
    ex = shapcub.Explainer(model, bg, method="hybrid")
    es = _quiet(ex, X.iloc[:7], progress=False)
    assert len(es) == 7 and es.n_model_calls == es.plan.n_model_calls
    for i in (0, 3, 6):
        e = _quiet(ex, X.iloc[i], progress=False)
        np.testing.assert_array_equal(es.values[i], e.values)
        np.testing.assert_array_equal(es[i].alone, e.alone)
        assert es[i].verdict == e.verdict


def test_one_warning_per_call_and_model_error(diabetes):
    _, X, _, model = diabetes

    def step(Z):                                   # threshold-like: interactions of every order
        return (np.asarray(Z)[:, :6].sum(axis=1) > 0.05).astype(float)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        e = shapcub.explain(step, X.iloc[1].to_numpy(), X.iloc[50:90].to_numpy(), method="hybrid")
    sw = [x for x in w if issubclass(x.category, ShapcubWarning)]
    assert e.verdict.status != "no_warning" and len(sw) == 1

    def broken(Z):
        raise ZeroDivisionError("boom")

    with pytest.raises(ModelError, match="the model raised on") as info:
        shapcub.explain(broken, X.iloc[1], X.iloc[50:60])
    assert isinstance(info.value.__cause__, ZeroDivisionError)


# ------------------------------------------------------------------ one row on a synthetic frame
@pytest.fixture(scope="module")
def adultish():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    N, d = 400, 14
    X = pd.DataFrame(rng.normal(size=(N, d)), columns=[f"f{j:02d}" for j in range(d)])
    y = (X.f00 + X.f01 * X.f02 + 0.5 * rng.normal(size=N) > 0).map({True: ">50K", False: "<=50K"})
    model = LogisticRegression().fit(X, y)
    return X, model


def test_session1_formats(adultish):
    X, model = adultish
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        e = shapcub.explain(model, X.iloc[0], X.iloc[:300])
    notes = [str(x.message) for x in w if issubclass(x.category, ShapcubNote)]
    # the background WAS passed, so the note must not tell the user to pass background=
    assert notes == ["background: 100 rows sampled from 300 (max_background); to choose the reference rows "
                     "yourself, pass at most 100 rows or a larger max_background="]
    lines = repr(e).splitlines()
    flat = " ".join(repr(e).split())
    assert max(map(len, lines)) <= 100
    assert lines[0] == "Explanation · LogisticRegression → predicted probability of class '>50K' (probability, 0 to 1)"
    assert lines[1].startswith("  reference   average over 100 background rows (sampled from 300) = ")
    assert "(features replaced independently) explained 1 row, 14 features · prediction " in flat
    assert "hybrid rule, exact if interaction order <= 4 · 466 coalitions, 46,600 predictions, 1 model call" in flat
    assert lines[-1] == "  next        .plot()   .text()   .plot.waterfall()   .to_pandas()   .verdict"
    assert e.plan.notes[0] == "background subsampled from 300 to 100 rows (max_background)"
    if e.verdict.status != "no_warning":
        assert e.verdict.remedy == ('Remedy: goal="exact" (16,384 coalitions, 1,638,400 predictions; '
                                    'exact for every model).')
    for s in (repr(e), str(e), e.text(), str(e.verdict), str(e.plan)):
        assert not wording_violations(s), s


def test_background_errors_and_defaults(adultish):
    X, model = adultish
    with pytest.raises(ValueError) as info:
        shapcub.explain(model, X.iloc[0])
    assert str(info.value) == ("a reference set is needed: pass background=<rows of the training data>, for "
                               "example background=X_train; at most 100 rows are used (max_background)")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        es = shapcub.explain(model, X.iloc[:150], progress=False, method="H(2,1)")
    notes = [str(x.message) for x in w if issubclass(x.category, ShapcubNote)]
    assert notes == ["background: 100 rows sampled from the 150 rows being explained (pass background= to "
                     "choose the reference)"]
    assert es.reference == "average over 100 background rows (sampled from the 150 explained rows)"
    assert es.pairs.tier == "none"
    with pytest.raises(ValueError, match="empty"):
        shapcub.Explainer(model, X.iloc[:0])


def test_keywords_and_option_errors(adultish):
    X, model = adultish
    x, bg = X.iloc[0], X.iloc[:20]
    for key in FOREIGN_KEYWORDS:
        with pytest.raises(TypeError) as info:
            shapcub.explain(model, x, bg, **{key: 1})
        text = FOREIGN_KEYWORDS[key]       # the key is named once
        expected = text if text.startswith(f"{key} ") else f"{key}: {text}"
        assert str(info.value) == expected
        with pytest.raises(TypeError) as info:
            shapcub.Explainer(model, bg, **{key: 1})
        assert str(info.value) == expected and str(info.value).count(key) == text.count(key) + (expected != text)
    ex = shapcub.Explainer(model, bg)
    with pytest.raises(TypeError) as info:
        ex(x, budget=300)
    assert str(info.value) == "budget is set when the Explainer is created: Explainer(model, background, budget=…)"
    with pytest.raises(TypeError, match="^nsamples is shap's evaluation budget"):
        ex(x, nsamples=10)
    with pytest.raises(TypeError, match="did you mean 'budget'"):
        shapcub.Explainer(model, bg, budgte=10)
    with pytest.raises(ValueError) as info:
        shapcub.Explainer(model, bg, n_jobs=2)
    assert str(info.value) == ("n_jobs=2 is not accepted: n_jobs > 1 is not implemented (row batching "
                               "already fills each model call); omit n_jobs")
    with pytest.raises(TypeError):
        shapcub.Explainer(model, bg, budget=300.0)
    with pytest.raises(TypeError):
        shapcub.Explainer(model, bg, budget=True)
    with pytest.raises(TypeError):
        shapcub.Explainer(model, bg, seed=1.5)
    with pytest.raises(ValueError):
        shapcub.Explainer(model, bg, goal="fast")
    with pytest.raises(ValueError):
        shapcub.Explainer(model, bg, assume_order=0)
    with pytest.raises(ValueError):
        shapcub.Explainer(model, bg, method="kernel")
    with pytest.raises(TypeError):
        shapcub.Explainer(object(), bg)
    with pytest.raises(BudgetError):
        _quiet(shapcub.explain, model, x, bg, budget=10)
    with pytest.raises(ValueError, match="n <= 20|20"):
        shapcub.explain(lambda Z: Z[:, 0], np.zeros(21), np.ones((2, 21)), goal="exact")


def test_multiclass_target(adultish):
    X, _ = adultish
    from sklearn.linear_model import LogisticRegression
    y = np.array(["setosa", "versicolor", "virginica"])[np.argmax(X.iloc[:, :3].to_numpy(), axis=1)]
    model = LogisticRegression().fit(X.iloc[:, :5], y)
    Xs = X.iloc[:, :5]
    with pytest.raises(ValueError) as info:
        shapcub.explain(model, Xs.iloc[0], Xs.iloc[:20])
    assert str(info.value) == ("the model returns 3 classes ['setosa', 'versicolor', 'virginica']; choose one with "
                               "target='setosa' (a class label) or target='all' (one explanation per class)")
    one = _quiet(shapcub.explain, model, Xs.iloc[0], Xs.iloc[:20], target="virginica")
    every = _quiet(shapcub.explain, model, Xs.iloc[0], Xs.iloc[:20], target="all")
    assert list(every) == ["setosa", "versicolor", "virginica"]
    np.testing.assert_array_equal(every["virginica"].values, one.values)
    assert "class 'virginica'" in repr(one) and "class 'setosa'" in every["setosa"].output_label
    sets = _quiet(shapcub.explain, model, Xs.iloc[:5], Xs.iloc[:20], target="all", progress=False)
    assert list(sets) == ["setosa", "versicolor", "virginica"]
    assert {s.n_model_calls for s in sets.values()} == {sets["setosa"].plan.n_model_calls}
    np.testing.assert_array_equal(sets["virginica"].values[0], one.values)


# ------------------------------------------------------------------ plan previews (no model call)
class _Raises:
    classes_ = np.array([0, 1])

    def predict_proba(self, Z):
        raise AssertionError("plan must not call the model")

    def predict(self, Z):
        raise AssertionError("plan must not call the model")


def test_plan_previews_make_no_model_call(adultish):
    X, _ = adultish
    p = shapcub.plan(X.iloc[0], background=X.iloc[:20], budget=150)
    assert p.method == "hermite(2,1)" and p.n_evaluations == 121 and p.n_predictions == 2420
    s = str(p)
    assert s.startswith("shapcub plan · 14 features · background of 20 rows")
    assert "121 coalitions × 20 background rows = 2,420 predictions (no model call yet)" in " ".join(s.split())
    assert shapcub.plan(X.iloc[0], background=X.iloc[:20]).method == "enumeration"   # R6
    assert shapcub.plan(X.iloc[0], background=X.iloc[:20], budget=300).method == "hermite(2,2)"
    assert shapcub.plan(X.iloc[0], background=X.iloc[:20], budget=100).method == "permutation"
    assert shapcub.plan(X.iloc[0], background=X.iloc[:20], assume_order=3, budget=500).method == "hermite(2,1)"
    big = shapcub.plan(X, background=X, model=_Raises())
    assert big.n_rows == 400 and big.n_model_calls >= 1 and big.background_rows == 100
    assert big.notes[0] == "background subsampled from 400 to 100 rows (max_background)"
    assert big.output_kind == "probability"
    assert shapcub.plan(14).n_evaluations == 2 ** 14 and shapcub.plan(14).background_rows == 1
    ex = _quiet(shapcub.Explainer, _Raises(), X)
    assert ex.plan().n_rows is None and ex.plan(X.iloc[:250]).n_rows == 250
    with pytest.raises(ValueError) as info:
        shapcub.Explainer(_Raises()).plan()
    assert str(info.value) == "plan needs x or a background to count the background rows"
    with pytest.raises(TypeError, match="rows first"):
        shapcub.plan(_Raises(), X)
    for q in (p, big):
        assert not wording_violations(str(q)) and not wording_violations(q.details())


def test_session4_plan_lines():
    pd = pytest.importorskip("pandas")
    cols = {f"c{j}": np.zeros(1000) for j in range(14)}
    X = pd.DataFrame(cols)
    X["c13"] = pd.Categorical(["a"] * 1000)
    X["c12"] = X["c12"].astype(np.float32)
    # 12 float64 + 1 float32 + 1 category = 96 + 4 + 16 bytes
    p = shapcub.plan(X, background=X.iloc[:100], method="hybrid")
    assert p.n_rows == 1000 and p.n_predictions == 46_600
    assert "1,000 rows × 466 coalitions × 100 background rows = 46,600,000 predictions" in " ".join(str(p).split())


def test_save_and_load_round_trip(tmp_path):
    e = _quiet(shapcub.explain_game, games.random_k_additive(6, 3, seed=2), 6, method="hybrid")
    back = shapcub.load(e.save(tmp_path / "one"))
    assert repr(back) == repr(e) and str(back) == str(e)
    np.testing.assert_array_equal(back.values, e.values)


def test_composite_figure_of_an_explanation(adultish):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    X, model = adultish
    e = _quiet(shapcub.explain, model, X.iloc[3], X.iloc[:40])
    fig = e.plot(annotations=True, notes=False)                           # caption on request
    texts = " ".join(t.get_text() for t in fig.findobj(matplotlib.text.Text))
    assert " ".join(e.text().split()) in " ".join(texts.split())          # the caption is the local text
    assert " ".join(e.text().split()) in " ".join(e.plot(notes=False).notes.split())   # clean figure: in the notes
    for view in ("bars", "ledger", "context", "waterfall"):
        f = getattr(e.plot, view)(notes=False)
        assert f is not None
        joined = " ".join(" ".join(t.get_text() for t in f.findobj(matplotlib.text.Text)).split())
        assert not wording_violations(joined), joined
    assert plt.get_fignums() == []


def test_import_loads_no_optional_library():
    code = ("import sys, shapcub\n"
            "print(sorted(k for k in ('pandas', 'matplotlib', 'shap', 'shapiq') if k in sys.modules))\n"
            "print(shapcub.__version__)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert out.stdout.split() == ["[]", "0.2.0"]
    for name in ("Explainer", "explain", "explain_game", "plan", "load", "Explanation", "ExplanationSet", "Plan",
                 "Verdict", "ShapcubWarning", "ShapcubNote", "hybrid", "hermite", "CubatureResult"):
        assert hasattr(shapcub, name) and name in shapcub.__all__


# ------------------------------------------------------------------ api: edge cases
def _bruteforce(f, x, bg):
    """Independent ground truth from the definitions, same masking (features from x or a background
    row, averaged): Shapley values, pair Shapley interaction index, a, c, pair ends g(0), g(1)."""
    from math import factorial as fac
    n = len(x)
    masks = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(bool)
    Z = np.where(masks[:, None, :], x[None, None, :], bg[None, :, :]).reshape(-1, n)
    v = np.asarray(f(Z), dtype=np.float64).reshape(1 << n, len(bg)).mean(axis=1)
    full = (1 << n) - 1
    phi, I = np.zeros(n), np.zeros((n, n))
    for S in range(1 << n):
        s = bin(S).count("1")
        for i in range(n):
            if not S >> i & 1:
                phi[i] += fac(s) * fac(n - s - 1) / fac(n) * (v[S | 1 << i] - v[S])
                for j in range(i + 1, n):
                    if not S >> j & 1:
                        d = v[S | 1 << i | 1 << j] - v[S | 1 << i] - v[S | 1 << j] + v[S]
                        I[i, j] += fac(s) * fac(n - s - 2) / fac(n - 1) * d
    I = I + I.T
    w = v - v[0]
    a = np.array([w[1 << i] for i in range(n)])
    c = np.array([w[full] - w[full ^ 1 << i] for i in range(n)])
    g0, g1 = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                g0[i, j] = w[1 << i | 1 << j] - w[1 << i] - w[1 << j]
                g1[i, j] = w[full] - w[full ^ 1 << i] - w[full ^ 1 << j] + w[full ^ 1 << i ^ 1 << j]
    return dict(phi=phi, I=I, a=a, c=c, g0=g0, g1=g1, pred=v[full], base=v[0])


@pytest.mark.parametrize("depth", [2, 3])
def test_tree_models_against_independent_bruteforce(depth):
    """A gradient-boosting model of depth d has interaction order <= d under this masking: every rule
    whose class contains d is exact to rounding; the parts labelled G_ALL are exact for every method."""
    pytest.importorskip("sklearn")
    from sklearn.ensemble import GradientBoostingRegressor
    rng = np.random.default_rng(depth)
    n = 7
    X = rng.normal(size=(300, n))
    y = X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3] * X[:, 4] + X[:, 5]
    model = GradientBoostingRegressor(max_depth=depth, n_estimators=30, random_state=0).fit(X, y)
    x, bg = X[0], X[100:108]
    T = _bruteforce(model.predict, x, bg)
    tol = 1e-12 * max(1.0, abs(T["pred"]), abs(T["base"]))
    classes = {"enumeration": 99, "hybrid": 4, "H(2,2)": 4, "H(2,1)": 3, "H(1,2)": 3, "H(1,1)": 2}
    for method, k in classes.items():
        e = _quiet(shapcub.explain, model, x, bg, method=method, seed=1)
        assert e.prediction == pytest.approx(T["pred"], abs=tol) and e.baseline == pytest.approx(T["base"], abs=tol)
        np.testing.assert_allclose(e.alone, T["a"], atol=tol)
        np.testing.assert_allclose(e.full_context, T["c"], atol=tol)
        if e.pairs_part is not None:
            np.testing.assert_allclose(e.pairs_part, 0.5 * T["g0"].sum(axis=1), atol=tol)
            np.testing.assert_allclose(e.alone + e.pairs_part + e.higher_part, e.values, atol=tol)
        if e.pair_absent is not None:
            np.testing.assert_allclose(e.pair_absent, T["g0"], atol=tol)
        if e.pair_present is not None:
            np.testing.assert_allclose(e.pair_present, T["g1"], atol=tol)
        err = np.abs(e.values - T["phi"]).max()
        if depth <= k:
            assert err < 100 * tol, (method, err)
            assert e.verdict.status == "no_warning", (method, str(e.verdict))
            if e.pair_index is not None and depth <= 3:
                np.testing.assert_allclose(e.pair_index, T["I"], atol=100 * tol)
        else:
            assert err > 1e-6 and e.verdict.status != "no_warning", (method, err)
        assert (e.guarantees["values"] == G_ALL) == (method == "enumeration")


def test_set_rows_equal_single_rows_for_every_method():
    """es[i] equals ex(X[i]) bit for bit in the float64 fields and within float32 in the pair tables."""
    rng = np.random.default_rng(4)
    n = 6
    W = rng.normal(size=n)

    def f(Z):
        return np.tanh(Z @ W) + Z[:, 0] * Z[:, 1] * Z[:, 2] * Z[:, 3] * Z[:, 4]

    X, bg = rng.normal(size=(9, n)), rng.normal(size=(5, n))
    for method in ("enumeration", "hybrid", "H(2,2)", "H(2,1)", "H(1,2)", "H(1,1)", "permutation"):
        ex = shapcub.Explainer(f, bg, method=method, seed=2, max_memory="8KB",
                               budget=40 if method == "permutation" else None)
        es = _quiet(ex, X, progress=False)
        for i in range(len(X)):
            e, r = _quiet(ex, X[i], progress=False), es[i]
            for name in ("values", "raw_values", "alone", "full_context", "pairs_part", "higher_part",
                         "standard_error"):
                a, b = getattr(e, name), getattr(r, name)
                assert (a is None) == (b is None), (method, name)
                if a is not None:
                    assert a.tobytes() == b.tobytes(), (method, name)
            for name in ("prediction", "baseline", "efficiency_gap", "roundoff_floor"):
                assert getattr(e, name) == getattr(r, name), (method, name)
            assert e.diagnostics.tobytes() == es.diagnostics[i].tobytes()
            if es.pairs.tier != "none" or e.pair_index is None and e.pair_absent is None:
                assert e.verdict == r.verdict, method
            else:   # the set keeps no pair tables: notes I1/I2 of its rows name none
                assert (e.verdict.status, e.verdict.headline) == (r.verdict.status, r.verdict.headline)
                assert [c.id for c in e.verdict.checks] == [c.id for c in r.verdict.checks], method
                for c in r.verdict.checks:
                    if c.id in ("I1", "I2"):
                        assert "pair_index_raw" not in c.sentence and "pair values" not in c.sentence, method
            if r.pair_index is not None:
                scale = np.abs(e.pair_index).max()
                np.testing.assert_allclose(r.pair_index, e.pair_index, atol=2 ** -23 * scale)


class _Regressor:
    """predict only (no classes_), row-wise deterministic, can be interrupted after a number of rows."""

    def __init__(self, fail_after_rows=None, raise_now=False):
        self.rows, self.fail_after_rows, self.raise_now = 0, fail_after_rows, raise_now

    def predict(self, Z):
        Z = np.asarray(Z)
        if self.raise_now:
            raise AssertionError("a fully resumed run called the model")
        if self.fail_after_rows is not None and self.rows + len(Z) > self.fail_after_rows:
            raise KeyboardInterrupt
        self.rows += len(Z)
        return np.c_[Z[:, 0] * Z[:, 1] * Z[:, 2] * Z[:, 3] * Z[:, 4] + np.tanh(Z.sum(axis=1)), Z[:, 0]]


def test_checkpoint_resume_of_a_model_without_classes(tmp_path):
    """checkpoint= works with a regressor or a plain callable (a model without classes), and a fully
    resumed set keeps its output name."""
    rng = np.random.default_rng(5)
    n = 7
    X, bg = rng.normal(size=(230, n)), rng.normal(size=(4, n))
    opts = dict(method="hybrid", seed=1, max_memory="20KB", target=1)
    full = _quiet(shapcub.Explainer(_Regressor(), bg, **opts), X, progress=False)
    m = full.plan.n_evaluations
    ck = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):                     # dies at row 137, inside the second chunk
        _quiet(shapcub.Explainer(_Regressor(fail_after_rows=137 * m * 4), bg, **opts), X, progress=False,
               checkpoint=ck)
    assert sorted(p.name for p in ck.glob("rows_*.npz")) == ["rows_0000000_0000100.npz"]
    good = _Regressor()
    resumed = _quiet(shapcub.Explainer(good, bg, **opts), X, progress=False, checkpoint=ck)
    assert good.rows == 130 * m * 4
    again = _quiet(shapcub.Explainer(_Regressor(raise_now=True), bg, **opts), X, progress=False, checkpoint=ck)
    for es in (resumed, again):
        for name in ("values", "raw_values", "alone", "pairs_part", "higher_part", "prediction", "baseline"):
            assert getattr(es, name).tobytes() == getattr(full, name).tobytes(), name
        assert es.diagnostics.tobytes() == full.diagnostics.tobytes()
        assert es.output_name == full.output_name == "predict[:, 1]"
        assert repr(es) == repr(full) and es.text() == full.text()


def test_checkpoint_class_directories_never_collide(tmp_path):
    """Class labels that sanitise to the same directory name ('a b', 'a_b') get distinct checkpoint
    directories, so the run is not refused as 'another run'."""
    from shapcub.api import _class_dirs
    d = _class_dirs(["a b", "a_b", ">50K", "x"])
    assert len(set(d.values())) == 4 and d["x"] == "class_x" and d[">50K"] == "class__50K"
    assert len({v.lower() for v in _class_dirs(["A", "a"]).values()}) == 2

    class Three:
        classes_ = np.array(["a b", "a_b", "c"])

        def predict_proba(self, Z):
            s = np.c_[Z[:, 0], Z[:, 1] * Z[:, 2], -Z[:, 0]]
            p = np.exp(s - s.max(axis=1, keepdims=True))
            return p / p.sum(axis=1, keepdims=True)

    rng = np.random.default_rng(6)
    X, bg = rng.normal(size=(5, 4)), rng.normal(size=(3, 4))
    first = _quiet(shapcub.explain, Three(), X, bg, target="all", checkpoint=tmp_path / "ck", progress=False)
    second = _quiet(shapcub.explain, Three(), X, bg, target="all", checkpoint=tmp_path / "ck", progress=False)
    assert list(first) == ["a b", "a_b", "c"]
    for k in first:
        assert first[k].values.tobytes() == second[k].values.tobytes()


def test_max_background_must_be_an_int():
    bg = np.zeros((5, 3))
    for bad in (2.5, "3", True):
        with pytest.raises(TypeError, match="max_background"):
            shapcub.Explainer(lambda Z: Z[:, 0], bg, max_background=bad)
    with pytest.raises(ValueError, match="at least 1"):
        shapcub.Explainer(lambda Z: Z[:, 0], bg, max_background=0)
    assert _quiet(shapcub.Explainer, lambda Z: Z[:, 0], bg, max_background=np.int64(2)).max_background == 2


def test_lambda_model_has_no_angle_brackets_in_words():
    """A model given as a lambda never prints '<lambda> → <lambda>' in the echo, nor '<lambda> −5' /
    'change in <lambda> vs ...' in the figure titles."""
    rng = np.random.default_rng(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = shapcub.explain(lambda Z: Z[:, 0] + 3 * Z[:, 1], np.array([1.0, -2.0]), rng.normal(size=(30, 2)))
    assert "<" not in repr(e).splitlines()[0] and "<lambda>" not in str(e) + e.text()
    assert e.output_label == "model output"
    assert repr(e).startswith("Explanation · lambda → model output")


def test_new_user_mistakes_say_what_to_do():
    """Fifteen plausible mistakes; each message names the problem and the fix."""
    pd = pytest.importorskip("pandas")
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from shapcub._common import BudgetError, FeatureNameError, ModelError
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"sqm": rng.uniform(30, 200, 120), "rooms": rng.integers(1, 6, 120).astype(float),
                       "age": rng.uniform(0, 100, 120), "dist": rng.uniform(0, 30, 120)})
    y = df.sqm * 50 + df.rooms * 1000
    m = RandomForestRegressor(5, max_depth=3, random_state=0).fit(df, y)
    clf = RandomForestClassifier(5, max_depth=3, random_state=0).fit(df, y > y.median())
    bg, x = df.iloc[:40], df.iloc[60]
    cases = [
        (lambda: shapcub.explain(m, x.to_numpy()[:3], bg), ValueError, "x has 3 columns and the background 4"),
        (lambda: shapcub.explain(m, x.rename({"sqm": "sqmm"}), bg), ValueError, "did you mean 'sqmm'"),
        (lambda: shapcub.explain(m, pd.concat([x, pd.Series({"id": 7})]), bg), ValueError, "not in the background: 'id'"),
        (lambda: shapcub.explain(clf.predict_proba, x, bg), ValueError, "target=0"),
        (lambda: shapcub.explain(m, x, bg, budget=3), BudgetError, "pass budget >= 10, or omit budget to let shapcub choose"),
        (lambda: shapcub.explain(m, x, bg, nsamples=100), TypeError, "budget="),
        (lambda: shapcub.explain(m, x, bg, max_evals=100), TypeError, "budget="),
        (lambda: shapcub.explain(LinearRegression(), x, bg), ModelError, "LinearRegression is not fitted: call model.fit(...) first"),
        (lambda: shapcub.explain(m, x, bg, budget="500"), TypeError, "an int"),
        (lambda: shapcub.Explainer(m, bg)(df.iloc[60:62]).plot.dependence("sqmm"), FeatureNameError, "did you mean 'sqm'"),
        (lambda: shapcub.explain(m, x), ValueError, "background=X_train"),
        (lambda: shapcub.explain(m, x, bg, output="log_odds"), TypeError, "needs a model with predict_proba"),
        (lambda: shapcub.explain(m, x, bg, target=1), ValueError, "single output column"),
        (lambda: shapcub.explain(clf, x, bg, link="logit"), TypeError, "output='log_odds'"),
        (lambda: shapcub.explain(lambda Z: np.ones(3), x, bg), ValueError, "expected"),
        (lambda: shapcub.explain(m, x, bg, goal="exactt"), ValueError, 'goal="exact"'),
    ]
    import importlib.util
    if importlib.util.find_spec("matplotlib") is None:     # the dependence-plot case draws a figure
        cases = [c for c in cases if c[1] is not FeatureNameError]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for call, exc, phrase in cases:
            with pytest.raises(exc) as info:
                call()
            assert phrase in str(info.value), (phrase, str(info.value))


# ------------------------------------------------------------------ keyword validation
def _validation_cases():
    """(entry point, keyword, bad value, exception): every keyword of explain / Explainer / plan /
    explain_game with a wrong type or an out-of-range value."""
    E, G, P = "explainer", "game", "plan"
    cases = [(E, "interactions", "none", TypeError), (E, "interactions", 1, TypeError),
             (E, "interactions", None, TypeError), (E, "noisy", "yes", TypeError), (E, "adjust", 0, TypeError),
             (E, "verbose", "loud", TypeError), (E, "budget", 300.0, TypeError), (E, "budget", True, TypeError),
             (E, "budget", 0, ValueError), (E, "seed", 1.5, TypeError), (E, "seed", -1, ValueError),
             (E, "goal", "fast", ValueError), (E, "goal", 3, ValueError), (E, "method", 3, TypeError),
             (E, "assume_order", 2.0, TypeError), (E, "assume_order", 0, ValueError),
             (E, "output", 1, ValueError), (E, "output", "probs", ValueError), (E, "target", 1.5, TypeError),
             (E, "units", 5, TypeError), (E, "feature_names", "abc", TypeError),
             (E, "feature_names", [1.5, 2.5], TypeError), (E, "categorical", "sex", TypeError),
             (E, "groups", ["a", "b"], TypeError), (E, "groups", {"g": "ab"}, TypeError),
             (E, "max_background", 2.5, TypeError), (E, "max_background", 0, ValueError),
             (E, "max_predictions", 1e6, TypeError), (E, "max_predictions", 0, ValueError),
             (E, "max_memory", "lots", ValueError), (E, "max_memory", 1.5, TypeError),
             (E, "max_result_memory", -1, ValueError), (E, "n_jobs", True, TypeError),
             (E, "n_jobs", "1", TypeError), (E, "n_jobs", 2, ValueError),
             ("call", "progress", "yes", ValueError), ("call", "checkpoint", 5, TypeError),
             (G, "interactions", "none", TypeError), (G, "noisy", 1, TypeError), (G, "adjust", "no", TypeError),
             (G, "n", 2.5, TypeError), (G, "n", 0, ValueError), (G, "background_rows", 1.5, TypeError),
             (G, "background_rows", 0, ValueError), (G, "output_name", 3, TypeError),
             (G, "output_kind", "prob", ValueError), (G, "output_dtype", "text", TypeError),
             (G, "output_dtype", np.bool_, ValueError), (G, "feature_names", "abc", TypeError),
             (G, "feature_values", 7, TypeError), (G, "budget", "500", TypeError), (G, "seed", -2, ValueError),
             (G, "max_predictions", 0, ValueError), (G, "goal", "fastest", ValueError),
             (P, "noisy", "no", TypeError), (P, "budget", 2.0, TypeError), (P, "seed", "0", TypeError),
             (P, "groups", "ab", TypeError), (P, "max_background", 0, ValueError),
             (P, "max_predictions", "1e6", TypeError), (P, "max_memory", "lots", ValueError),
             (P, "max_result_memory", [1], TypeError), (P, "x_or_n", 0, ValueError)]
    return cases


@pytest.mark.parametrize("where,key,bad,exc", _validation_cases())
def test_every_keyword_is_validated(where, key, bad, exc):
    """Interactions='none' went through bool() and silently kept the pair tables. Every
    keyword refuses a wrong type or range with a message that names the value passed, what is
    accepted, and what to do, in at most 3 lines."""
    rng = np.random.default_rng(0)
    bg = rng.normal(size=(20, 4))
    model = lambda Z: Z[:, 0] + Z[:, 1] * Z[:, 2]                      # noqa: E731
    game = lambda c: c[:, 0] * 2.0 + c[:, 1] * c[:, 2]                 # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(exc) as info:
            if where == "explainer":
                shapcub.Explainer(model, bg, **{key: bad})
            elif where == "call":
                shapcub.explain(model, bg[0], bg, **{key: bad})
            elif where == "game":
                if key == "n":
                    shapcub.explain_game(game, bad)
                else:
                    shapcub.explain_game(game, 4, **{key: bad})
            elif key == "x_or_n":
                shapcub.plan(bad)
            else:
                shapcub.plan(4, **{key: bad})
    msg = str(info.value)
    assert msg.count("\n") <= 2 and len(msg) <= 3 * 100, msg
    shown = {"[1.5, 2.5]": "1.5", "<class 'numpy.bool'>": "bool", "<class 'numpy.bool_'>": "bool",   # numpy 2 / 1
             "0": "plan(0)" if key == "x_or_n" else "0"}.get(repr(bad), repr(bad)[:20])
    assert (key in msg or key == "x_or_n") and shown in msg, msg      # what was passed
    assert any(w in msg for w in ("pass ", "use ", "omit", "accepted", "choose")), msg   # what to do
    assert not wording_violations(msg), msg


def test_interactions_false_drops_the_pair_tables_and_true_keeps_them():
    bg = np.random.default_rng(0).normal(size=(20, 4))
    model = lambda Z: Z[:, 0] * Z[:, 1] + Z[:, 2]                      # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        on = shapcub.explain(model, bg[0], bg, interactions=True)
        off = shapcub.explain(model, bg[0], bg, interactions=False)
        assert shapcub.Explainer(model, bg, interactions=np.bool_(False)).interactions is False
    assert on.pair_index is not None and off.pair_index is None


def test_messages_name_the_fix():
    """Plain BudgetError, foreign keywords named once, unfitted model by class."""
    pytest.importorskip("sklearn")
    from sklearn.ensemble import GradientBoostingRegressor
    bg = np.random.default_rng(0).normal(size=(20, 4))
    with pytest.raises(BudgetError) as info:
        shapcub.explain(lambda Z: Z[:, 0], bg[0], bg, budget=3)
    assert str(info.value) == ("budget 3 is too small: every method needs at least 10 coalitions for 4 features; "
                               "pass budget >= 10, or omit budget to let shapcub choose")
    with pytest.raises(TypeError) as info:
        shapcub.explain(lambda Z: Z[:, 0], bg[0], bg, nsamples=100)
    assert str(info.value).count("nsamples") == 1 and "budget=" in str(info.value)
    for unfitted in (GradientBoostingRegressor(),):
        with pytest.raises(ModelError) as info:
            shapcub.explain(unfitted, bg[0], bg)
        assert str(info.value) == ("the model GradientBoostingRegressor is not fitted: call model.fit(...) first, "
                                   "then explain it")
        with pytest.raises(ModelError, match="call model.fit"):
            shapcub.plan(bg[0], bg, model=unfitted)


def test_error_classes_are_exported_at_top_level():
    """Users catch shapcub.BudgetError etc. without importing a private module."""
    from shapcub import _common
    for name in ("ShapcubError", "BudgetError", "ModelError", "FeatureNameError", "OptionalDependencyError",
                 "MissingCoalitionError"):
        assert getattr(shapcub, name) is getattr(_common, name) and name in shapcub.__all__
    with pytest.raises(shapcub.BudgetError):
        shapcub.plan(12, budget=5)


def test_plan_with_model_first_in_explain_order_names_the_order():
    """plan(model, x, background) raises a TypeError that names the order, not Python's bare
    positional-count TypeError."""
    X = np.zeros((20, 5))
    with pytest.raises(TypeError, match=r"plan takes the rows first: shapcub\.plan\(X, background, model=model\)"):
        shapcub.plan(lambda Z: Z[:, 0], X[:1], X)
    assert list(inspect.signature(shapcub.plan).parameters)[:2] == ["x_or_n", "background"]


def test_plain_function_model_is_not_labelled_a_game():
    """A function of rows explained with a background is a model: no 'game units', units= honoured,
    no '{fn} → {fn}' echo, and note I6 for a small reference."""
    X = np.random.default_rng(0).normal(size=(101, 6))

    def price(Z):
        return Z[:, 0] * Z[:, 1] + Z[:, 2]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = shapcub.explain(price, X[0], X[1:51])
        assert e.units == "units of the output"
        assert repr(e).split("\n")[0] == "Explanation · output of price (units of the output)"
        e = shapcub.Explainer(price, X[1:51], units="thousand euros")(X[0])
        assert e.units == "thousand euros" and "(thousand euros)" in repr(e).split("\n")[0]
        es = shapcub.Explainer(lambda Z: Z[:, 0], X[1:51])(X[:3])
        assert repr(es).split("\n")[0] == "ExplanationSet · lambda → model output (units of the output)"
        small = shapcub.explain(lambda Z: Z[:, 0] * Z[:, 1], X[0], X[1:6])
        assert "I6" in {c.id for c in small.verdict.checks if c.fired}
        g = shapcub.explain_game(lambda S: S.sum(1).astype(float), 4, background_rows=5)
        assert g.units == "game units" and "I6" not in {c.id for c in g.verdict.checks if c.fired}


def test_row_positions_out_of_range_give_the_message_of_es_i():
    """es.plot.compare([99]) and es.row_verdict(30) raised numpy's 'index 99 is out of bounds for axis 0'."""
    X = np.random.default_rng(0).normal(size=(50, 4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = shapcub.explain(lambda Z: Z[:, 0] + Z[:, 1] * Z[:, 2], X[:20], X)
    with pytest.raises(IndexError, match=r"^row 30 is out of range for 20 rows$"):
        es.row_verdict(30)
    with pytest.raises(IndexError, match=r"^row 99 is out of range for 20 rows$"):
        es.plot.compare([99])
    assert es.row_verdict(-1) == es.row_verdict(19)
