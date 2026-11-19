"""A data set on a synthetic frame, explained once, then every global view,
text and conversion runs with a model that raises (zero model calls after ex(...)); checkpoint and
resume give a set bit-identical to an uninterrupted run."""
from __future__ import annotations

import io
import warnings
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np
import pytest

import shapcub
from shapcub._common import ModelError, ShapcubNote, ShapcubWarning, word_count, wording_violations

pd = pytest.importorskip("pandas")
N_ROWS, N_TRAIN = 250, 300


class Stub:
    """Row-wise deterministic binary classifier on a frame; can be told to raise."""

    classes_ = np.array(["<=50K", ">50K"])

    def __init__(self, fail_after_rows=None):
        self.calls = self.rows = 0
        self.fail_after_rows = fail_after_rows
        self.raise_now = False

    def predict_proba(self, Z):
        if self.raise_now:
            raise AssertionError("a global view or text called the model")
        if self.fail_after_rows is not None and self.rows + len(Z) > self.fail_after_rows:
            raise RuntimeError("interrupted")
        self.calls += 1
        self.rows += len(Z)
        a, h, c, e = (Z[k].to_numpy(np.float64) for k in ("age", "hours", "capital", "education"))
        w, s = Z["weight"].to_numpy(np.float64), Z["score"].to_numpy(np.float64)
        colour = Z["colour"].map({"red": 0.8, "green": -0.3, "blue": 0.0}).to_numpy(np.float64)
        flag = Z["flag"].to_numpy(np.float64)
        z = (0.04 * (a - 40) + 0.6 * np.tanh(c) + 0.3 * e * h + colour * flag + 0.2 * w
             + 0.15 * a / 40 * h * c * e * s)                      # one term of order 5
        p = 1.0 / (1.0 + np.exp(-z))
        return np.c_[1.0 - p, p]


def frame(n_rows, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age": rng.integers(18, 80, n_rows).astype(np.int64),
        "hours": rng.normal(0, 1, n_rows),
        "capital": rng.normal(0, 1, n_rows).astype(np.float32),
        "education": rng.normal(0, 1, n_rows),
        "colour": pd.Categorical(rng.choice(["red", "green", "blue"], n_rows)),
        "flag": rng.random(n_rows) > 0.5,
        "weight": rng.normal(0, 1, n_rows),
        "score": rng.normal(0, 1, n_rows),
        "relation": pd.Series(rng.choice(["Husband", "Wife", "Own-child", "Unmarried"], n_rows), dtype=object),
    })


OPTIONS = dict(output="log_odds", max_predictions=1000, max_memory="400KB")


def make(model, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ShapcubNote)
        return shapcub.Explainer(model, frame(N_TRAIN, 1), **{**OPTIONS, **kw})


def run(ex, X, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ShapcubWarning)
        return ex(X, progress=False, **kw)


@pytest.fixture(scope="module")
def X():
    return frame(N_ROWS, 2).set_index(pd.Index([f"p{i:03d}" for i in range(N_ROWS)]))


@pytest.fixture(scope="module")
def session(X, tmp_path_factory):
    model = Stub()
    ex = make(model)
    model.raise_now = True
    plan = ex.plan(X)                                  # no model call
    model.raise_now = False
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        es = ex(X, checkpoint=tmp_path_factory.mktemp("ck") / "run", progress=False)
    model.raise_now = True                             # from here on, any model call fails the test
    return model, ex, plan, es, w


# ------------------------------------------------------------------ a data set, every global view
def test_plan_and_cost(session, X):
    model, ex, plan, es, w = session
    assert plan.method == "hybrid" and plan.n_rows == N_ROWS and plan.background_rows == 100
    assert plan.notes[0] == "background subsampled from 300 to 100 rows (max_background)"
    assert es.n_model_calls == plan.n_model_calls == model.calls > 1
    assert es.n_predictions == N_ROWS * plan.n_evaluations * 100 == model.rows
    s = " ".join(str(plan).split())
    assert f"{N_ROWS:,} rows × {plan.n_evaluations:,} coalitions × 100 background rows" in s
    assert not wording_violations(str(plan))


def test_echo_and_one_set_warning(session):
    model, ex, plan, es, w = session
    sw = [x for x in w if issubclass(x.category, ShapcubWarning)]
    assert es.verdict.n_warned > 0 and len(sw) == 1 and str(sw[0].message) == es.verdict.headline
    lines = repr(es).splitlines()
    assert lines[0] == "ExplanationSet · Stub → log-odds of class '>50K' (log-odds, natural log)"
    assert lines[1].startswith("  reference   average over 100 background rows (sampled from 300) = ")
    assert lines[3].startswith(f"  explained   {N_ROWS} rows, 9 features · mean prediction ")
    assert "hybrid rule, exact if interaction order <= 4" in lines[4]
    assert lines[-1].startswith("  next        .plot()   .plot.dependence(name)   .plot.interactions()")
    assert max(map(len, lines)) <= 110 and not wording_violations(repr(es))


def test_every_global_view_and_text_makes_no_model_call(session, X, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model, ex, plan, es, _ = session
    calls = model.calls
    figs = [es.plot(), es.plot.importance(), es.plot.beeswarm(highlight=0), es.plot.dependence("age"),
            es.plot.dependence("age", show_pair=True), es.plot.dependence("colour"), es.plot.interactions(),
            es.plot.waterfall(), es.plot.waterfall(rows=es.warned, label="warned rows"),
            es.plot.importance(rows=np.arange(N_ROWS) < 100), es.plot.compare([0, 1, 2]),
            es.plot.group_difference(X["flag"].to_numpy(), names=("flag", "no flag")),
            es[0].plot(), es[0].plot.ledger(), es[0].plot.waterfall(), es[0].plot.context(), es[3].plot.bars()]
    assert all(f is not None for f in figs)
    for f in figs:
        for t in f.findobj(matplotlib.text.Text):
            assert not wording_violations(t.get_text()), t.get_text()
    plt.close("all")
    text = es.text()
    assert word_count(text) <= 80 and text.startswith(f"Over {N_ROWS} rows, the log-odds of >50K averaged")
    assert not wording_violations(text, text=True)
    for s in (es[0].text(), str(es[0]), repr(es[0]), str(es.verdict), str(es[5].verdict), es.text(highlight=0)):
        assert not wording_violations(s), s
    for kind in ("wide", "long", "rows", "importance", "pairs"):
        assert len(es.to_pandas(kind)) > 0
    cohorts = es.cohort("relation")
    assert sum(len(c) for c in cohorts.values()) == N_ROWS
    sub = es[es.warned]
    assert len(sub) == es.verdict.n_warned
    back = shapcub.load(es.save(tmp_path / "set"))
    np.testing.assert_array_equal(back.values, es.values)
    assert repr(back) == repr(es) and back.text() == es.text()
    assert model.calls == calls                        # zero model calls after ex(...)


def test_row_of_the_set_reads_its_own_instance_values(session, X):
    _, _, _, es, _ = session
    e = es[7]
    assert e.row_label == "p007"
    assert e.display_values[es.feature_names.index("relation")] == X["relation"].iloc[7]
    assert e.display_values[es.feature_names.index("colour")] == str(X["colour"].iloc[7])


# ------------------------------------------------------------------ checkpoint and resume
FIELDS = ("values", "raw_values", "alone", "full_context", "pairs_part", "higher_part", "prediction", "baseline",
          "efficiency_gap", "roundoff_floor", "data", "codes")


def assert_identical(a, b):
    for f in FIELDS:
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f), err_msg=f)
        assert getattr(a, f).tobytes() == getattr(b, f).tobytes(), f
    assert a.diagnostics.tobytes() == b.diagnostics.tobytes()
    assert a.pairs.tier == b.pairs.tier == "full"
    for k in ("index", "absent", "present"):
        assert getattr(a.pairs, k).tobytes() == getattr(b.pairs, k).tobytes(), k
    for k, v in a.pairs.sums.items():
        assert v.tobytes() == b.pairs.sums[k].tobytes(), k
    assert a.pairs.n_positive.tobytes() == b.pairs.n_positive.tobytes()
    assert a.verdict == b.verdict and a.index == b.index
    assert (a.n_model_calls, a.n_predictions) == (b.n_model_calls, b.n_predictions)
    assert repr(a) == repr(b) and a.text() == b.text() and str(a.verdict) == str(b.verdict)


def test_resume_after_interruption_is_bit_identical(X, tmp_path):
    full = run(make(Stub()), X)                                        # uninterrupted
    one_call = run(make(Stub(), max_memory="256MB"), X)                # values do not depend on max_memory
    assert one_call.n_model_calls == one_call.plan.n_model_calls < full.n_model_calls
    np.testing.assert_array_equal(one_call.values, full.values)
    m = make(Stub()).plan(X).n_evaluations
    ck = tmp_path / "run"
    broken = Stub(fail_after_rows=int(2.3 * 100 * m * 100))             # dies inside the third chunk
    with pytest.raises(ModelError):
        run(make(broken), X, checkpoint=ck)
    assert sorted(p.name for p in ck.glob("rows_*.npz")) == ["rows_0000000_0000100.npz",
                                                             "rows_0000100_0000200.npz"]
    good = Stub()
    resumed = run(make(good), X, checkpoint=ck)
    assert good.rows == 50 * m * 100                                     # only the last chunk was computed
    assert_identical(resumed, full)
    again = Stub()
    again.raise_now = True                                              # everything done: no model call
    assert_identical(run(make(again), X, checkpoint=ck), full)


def test_checkpoint_of_another_run_is_refused(X, tmp_path):
    ck = tmp_path / "run"
    run(make(Stub()), X.iloc[:120], checkpoint=ck)
    with pytest.raises(ValueError, match="belongs to another run"):
        run(make(Stub(), budget=500), X.iloc[:120], checkpoint=ck)
    with pytest.raises(ValueError, match="belongs to another run"):
        run(make(Stub()), X.iloc[1:121], checkpoint=ck)


def test_progress_lines_on_stderr(X):
    err = io.StringIO()
    with redirect_stderr(err), warnings.catch_warnings():
        warnings.simplefilter("ignore", ShapcubWarning)
        es = make(Stub())(X.iloc[:30], progress=True)
    lines = err.getvalue().splitlines()
    assert lines[0] == (f"shapcub: 30 rows, {es.plan.n_model_calls:,} model calls, "
                        f"{es.n_predictions:,} predictions planned")
    assert lines[-1].startswith(f"shapcub: {es.plan.n_model_calls}/{es.plan.n_model_calls} model calls · rows 30/30")
    seen = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ShapcubWarning)
        make(Stub())(X.iloc[:30], progress=seen.append)
    assert seen[-1].rows_done == 30 and seen[-1].calls_done == seen[-1].calls_total
    err = io.StringIO()
    with redirect_stderr(err), warnings.catch_warnings():
        warnings.simplefilter("ignore", ShapcubWarning)
        make(Stub())(X.iloc[:30])                                       # auto: small run, silent
    assert err.getvalue() == ""


def test_interactions_false_keeps_no_pair_tables(X):
    es = run(make(Stub(), interactions=False), X.iloc[:20])
    assert es.plan.pair_storage == "none" and es.pairs.tier == "none"
    assert es.pairs_part is not None
    assert ".plot.interactions()" not in repr(es)
