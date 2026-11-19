"""The repeatability check D0 when nothing repeats an input.

With B >= 2 background rows the full coalition is B identical inputs, and their spread is D0's
statistic. With one background row, or for a game, the full coalition is evaluated a second time
in the same call; a noisy output is then detected and every label demoted, a deterministic one
gets no warning and unchanged values, and the extra prediction is stated wherever a count is shown.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import shapcub
from shapcub import ShapcubWarning, games
from shapcub import evaluation as E
from shapcub import masking as M
from shapcub import planning as P
from shapcub.diagnostics import verdict_from_record

N_FEAT = 6
NOT_REPEATABLE = "not repeatable: no guarantee"
REPEAT = "+1 prediction for the repeatability check"


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def _data(n=N_FEAT, rows=4, seed=0):
    return np.random.default_rng(seed).normal(size=(rows, n))


class Recorder:
    """A plain-function model that records the rows of every call."""

    def __init__(self, noise: float = 0.0, seed: int = 1) -> None:
        self.noise, self.rng, self.calls = noise, np.random.default_rng(seed), []

    def __call__(self, Z):
        Z = np.asarray(Z, dtype=float)
        self.calls.append(Z.copy())
        out = Z.sum(axis=1) + Z[:, 0] * Z[:, 1]
        return out + self.noise * self.rng.normal(size=len(Z)) if self.noise else out


# ------------------------------------------------------------------ the reported case
def test_noisy_model_with_one_background_row_is_detected_and_demoted():
    X = _data()
    f = Recorder(noise=1e-2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        e = shapcub.explain(f, X[0], X[1:2])                     # n = 6, default plan: all coalitions
    assert e.method == "enumeration" and e.background_rows == 1
    assert e.verdict.status == "warning"
    assert e.verdict.headline == "WARNING: the model's output is not repeatable; these values are unreliable."
    assert set(e.guarantees.values()) == {NOT_REPEATABLE}
    d0 = [c for c in e.verdict.checks if c.id == "D0"]
    assert len(d0) == 1 and d0[0].fired and d0[0].statistic > d0[0].threshold > 0
    assert d0[0].sentence.startswith("The model returned different outputs for the same input (the instance, "
                                     "predicted twice, gave outputs ")
    assert "use noisy=True" in d0[0].sentence
    assert e.verdict.remedy == "Remedy: make the model's output repeatable (fix its random seed), or pass noisy=True."
    sw = [x for x in w if issubclass(x.category, ShapcubWarning)]
    assert len(sw) == 1 and str(sw[0].message) == e.verdict.headline
    # the verdict is rebuilt from the record and the context alone (persistence, es[i])
    ctx = shapcub.Explainer(f, X[1:2])._context(_quiet(M.Masker, f, X[0], X[1:2]), e.plan, None)
    assert verdict_from_record(e.diagnostics, ctx).checks[0].sentence == d0[0].sentence


def test_deterministic_model_with_one_background_row_no_warning_exact_values():
    X = _data()
    f = Recorder()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        e = shapcub.explain(f, X[0], X[1:2])
    assert not [x for x in w if issubclass(x.category, ShapcubWarning)]
    assert e.verdict.status == "no_warning" and e.guarantees["values"] == "exact for every model"
    assert e.diagnostics["spread"] == 0.0 and e.diagnostics["floor_spread"] > 0
    assert not e.diagnostics["fired"]
    # exact: all coalitions of f(x_S, b_-S) by brute force
    exact = games.exact_shapley_bruteforce(games.ImputationGame(f, X[0], X[1:2]), N_FEAT)
    np.testing.assert_allclose(e.values, exact, rtol=0, atol=1e-12)
    # the copy changes no value: the full coalition's value is its first prediction
    assert e.prediction == f(X[:1])[0]


# ------------------------------------------------------------------ cost: calls and predictions
def test_one_row_counts_and_the_copy_rides_in_the_same_call():
    X = _data()
    f = Recorder()
    ex = shapcub.Explainer(f, X[1:2])
    plan = ex.plan(X[0])
    assert P._repeat_predictions(plan) == 1 and P._REPEAT_NOTE in plan.notes
    assert plan.n_predictions == plan.n_evaluations == 64
    text = str(plan)
    assert f"64 coalitions × 1 background row = 64 predictions, {REPEAT} (no model call yet)" in " ".join(text.split())
    e = _quiet(ex, X[0])
    assert len(f.calls) == e.n_model_calls == 1
    rows = f.calls[0]
    assert len(rows) == plan.n_evaluations + 1                      # 64 coalitions + the copy
    np.testing.assert_array_equal(rows[-1], X[0])                    # the copy is the instance itself
    assert sum(np.array_equal(r, X[0]) for r in rows) == 2
    assert e.n_predictions == 64                                     # coalitions x background rows ...
    assert f"64 predictions, {REPEAT}, 1 model call" in " ".join(repr(e).split())   # ... and the extra one, said
    assert f"= 64 predictions, {REPEAT}, in 1 model call" in str(e).splitlines()[0]


def test_data_set_counts_match_the_plan():
    X = _data(rows=7)
    f = Recorder()
    ex = shapcub.Explainer(f, X[:1], max_memory=6 * 8 * 10)       # 10 coalitions per call: many calls
    plan = ex.plan(X)
    m = plan.n_evaluations
    assert plan.coalitions_per_call == 10 and plan.n_model_calls == -(-7 * m // 10)
    text = " ".join(str(plan).split())
    assert f"7 rows × {m} coalitions × 1 background row = {7 * m} predictions, +7 predictions for the " \
           f"repeatability check, in {plan.n_model_calls} model calls" in text
    es = _quiet(ex, X)
    assert len(f.calls) == es.n_model_calls == plan.n_model_calls
    assert sum(len(c) for c in f.calls) == 7 * m + 7
    assert es.n_predictions == 7 * m
    assert f"{7 * m} predictions, +7 predictions for the repeatability check, {plan.n_model_calls} model calls" \
           in " ".join(repr(es).split())
    assert es.verdict.n_warned == 0
    # every row's values equal the row explained alone
    one = _quiet(ex, X[3])
    np.testing.assert_array_equal(es.values[3], one.values)


def test_noisy_model_with_one_background_row_is_detected_in_every_row_of_a_set():
    X = _data(rows=5)
    es = _quiet(shapcub.explain, Recorder(noise=1e-2), X, X[:1])
    assert es.verdict.n_warned == 5 and es.verdict.headline.startswith("WARNING: 5 of 5 rows warned (D0: 5")


def test_masker_counts_the_copy_and_keeps_values_bit_identical():
    X = _data()
    f = Recorder()
    coal = np.array([[True] * N_FEAT, [False] * N_FEAT, [True, False] * 3, [True] * N_FEAT])
    m1 = M.Masker(f, X[0], X[1:2])
    v1 = m1(coal)
    assert m1.n_model_calls == 1 and m1.n_predictions == 4 + 2               # two full coalitions, two copies
    np.testing.assert_array_equal(m1.grand_spread, [0.0])
    np.testing.assert_array_equal(v1[:, 0], f(np.where(coal, X[0], X[1])))
    m2 = M.Masker(f, X[0], X[1:3])                                            # B = 2: no copy
    m2(coal)
    assert m2.n_predictions == 8 and not m2._repeat_check


def test_two_or_more_background_rows_unchanged():
    X = _data(rows=6)
    f = Recorder()
    ex = shapcub.Explainer(f, X[1:4])
    plan = ex.plan(X[0])
    assert P._repeat_predictions(plan) == 0 and P._REPEAT_NOTE not in plan.notes
    assert "repeatability" not in str(plan)
    e = _quiet(ex, X[0])
    assert sum(len(c) for c in f.calls) == plan.n_evaluations * 3 and len(f.calls) == 1
    assert "repeatability" not in repr(e) and "repeatability" not in str(e)
    noisy = _quiet(shapcub.explain, Recorder(noise=1e-2), X[0], X[1:4])
    d0 = [c for c in noisy.verdict.checks if c.id == "D0"][0]
    assert d0.sentence.startswith("The model returned different outputs for the same input (3 copies of the "
                                  "instance spread by ")


def test_log_odds_classifier_with_one_background_row():
    sklearn = pytest.importorskip("sklearn.linear_model")
    X = _data(rows=80)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    clf = sklearn.LogisticRegression().fit(X, y)
    e = _quiet(shapcub.explain, clf, X[0], X[1:2], output="log_odds")
    assert e.verdict.status == "no_warning" and e.diagnostics["spread"] == 0.0


def test_pandas_one_background_row():
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame(_data(), columns=list("abcdef"))
    f = Recorder()
    e = _quiet(shapcub.explain, lambda Z: f(Z.to_numpy()), X.iloc[0], X.iloc[1:2])
    assert e.verdict.status == "no_warning" and len(f.calls[0]) == 65


# ------------------------------------------------------------------ games
def test_noisy_game_is_detected():
    rng = np.random.default_rng(3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        e = shapcub.explain_game(lambda S: S.sum(1) + 1e-2 * rng.normal(size=len(S)), N_FEAT)
    assert e.verdict.status == "warning" and set(e.guarantees.values()) == {NOT_REPEATABLE}
    d0 = [c for c in e.verdict.checks if c.id == "D0"][0]
    assert d0.sentence.startswith("The game returned different values for the same coalition (the full "
                                  "coalition, evaluated twice, gave values ")
    assert [str(x.message) for x in w if issubclass(x.category, ShapcubWarning)] == [e.verdict.headline]


@pytest.mark.parametrize("B", [1, 50])
def test_deterministic_game_is_called_once_with_the_full_coalition_twice(B):
    cg = games.CountingGame(lambda S: S.sum(1) + 2.0 * (S[:, 0] & S[:, 1]))
    e = _quiet(shapcub.explain_game, cg, N_FEAT, background_rows=B)
    m = e.plan.n_evaluations
    assert cg.n_calls == 1 and cg.n_rows == m + 1 and cg.n_distinct == m and cg.max_multiplicity == 2
    assert cg.counts[np.packbits(np.ones(N_FEAT, bool)).tobytes()] == 2
    assert e.verdict.status == "no_warning" and e.diagnostics["spread"] == 0.0
    assert P._REPEAT_NOTE_GAME in e.plan.notes and P._REPEAT_NOTE not in e.plan.notes
    plus = f"+{B} prediction{'' if B == 1 else 's'} for the repeatability check"
    assert plus in " ".join(str(e.plan).split()) and plus in " ".join(repr(e).split())
    np.testing.assert_allclose(e.values, [2.0, 2.0, 1.0, 1.0, 1.0, 1.0], atol=1e-12)


class _CountingTable(games.TableGame):
    rows = 0

    def __call__(self, coalitions):
        self.rows += len(np.atleast_2d(coalitions))
        return super().__call__(coalitions)


@pytest.mark.parametrize("make", [
    lambda: _CountingTable(games.game_table(lambda S: S.sum(1) * 1.0, N_FEAT)),
    lambda: games.random_k_additive(N_FEAT, 3, seed=2),
])
def test_table_and_dividend_games_are_not_evaluated_twice(make):
    g = make()
    e = _quiet(shapcub.explain_game, g, N_FEAT)
    if isinstance(g, _CountingTable):
        assert g.rows == e.plan.n_evaluations
    assert np.isnan(e.diagnostics["spread"]) and e.verdict.status == "no_warning"
    assert P._repeat_predictions(e.plan) == 0 and "repeatability" not in str(e.plan) + repr(e)


def test_repeat_check_wrapper():
    g = games.CountingGame(lambda S: S.sum(1) * 1.0)
    w = E._RepeatCheck(g)
    out = w(np.array([[True, True], [False, True]]))
    assert out.tolist() == [2.0, 1.0] and g.n_rows == 3 and w.n_predictions == 3 and w.n_model_calls == 1
    np.testing.assert_array_equal(w.grand_spread, [0.0])
    w2 = E._RepeatCheck(g)
    w2(np.array([[False, True]]))                                   # no full coalition: no copy
    assert w2.grand_spread is None and w2.n_predictions == 1
    with pytest.raises(ValueError, match="returned shape"):
        E._RepeatCheck(lambda S: np.zeros(len(S) - 1))(np.ones((2, 2), bool))


def test_noisy_true_with_a_noisy_game_says_the_noise_was_declared():
    rng = np.random.default_rng(4)
    e = _quiet(shapcub.explain_game, lambda S: S.sum(1) + 1e-2 * rng.normal(size=len(S)), 8, noisy=True,
               budget=200)
    assert e.method == "permutation" and e.verdict.status == "warning"
    d0 = [c for c in e.verdict.checks if c.id == "D0"][0]
    assert d0.sentence.startswith("The game returned different values") and "With noisy=True" in d0.sentence
    assert e.verdict.remedy == ""


def test_set_headline_says_unreliable_when_d0_fired():
    """The set headline uses the single-row D0 word: 'unreliable' when every warned row has D0."""
    import warnings
    import shapcub
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 6))
    noise = np.random.default_rng(1)
    f = lambda R: R @ np.arange(6.0) + 0.01 * noise.normal(size=len(R))  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = shapcub.Explainer(f, X[1:2])(X[:3])
        one = shapcub.explain(f, X[0], X[1:2])
    assert "D0: 3" in es.verdict.headline and "values are unreliable" in es.verdict.headline
    assert "approximate" not in es.verdict.headline
    assert "unreliable" in one.verdict.headline
