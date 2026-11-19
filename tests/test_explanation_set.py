"""Tests of shapcub.explanation_set.

Reference sets come from ``_set_factory`` (built directly, not through SetBuilder). The
verdict functions of ``diagnostics`` are replaced by the factories' stand-ins, so these tests
depend on the lower modules only.
"""
from __future__ import annotations

import dataclasses
import sys
import types

import numpy as np
import pytest

import _factory as F
import _set_factory as SF
from shapcub import diagnostics as REAL_D
from shapcub import explanation_set as XS
from shapcub import games
from shapcub._common import (G_ALL, G_ORDER, FeatureNameError, fmt_bytes, fmt_sig, fmt_value, output_words,
                             wording_violations)
from shapcub._types import CHECK_BITS, Explanation, ExplanationSet, SetVerdict, VerdictContext

N = 150                        # two checkpoint chunks of 100 rows (the second one partial)
P = 28                         # pairs of the factory's 8 players
LIMITS = {"full": "512MB", "index": 20_000, "sums": 1_000, "none": "512MB"}   # bytes; 12*N*P = 50,400
PER_ROW = ("values", "raw_values", "alone", "full_context", "pairs_part", "higher_part", "standard_error",
           "prediction", "baseline", "efficiency_gap", "roundoff_floor", "data", "codes")


# ------------------------------------------------------------------ stand-in for diagnostics
def _summarize(records, context, row_labels):
    return SF.set_verdict(np.asarray(records), context.plan.method, context.plan.params)


def _verdict_from_record(record, context):
    p = context.plan
    return F.make_verdict(record, p.method, p.params, list(context.feature_names), n=p.n,
                          background_rows=context.background_rows, output_kind=context.output_kind,
                          assume_order=context.assume_order)


@pytest.fixture(autouse=True)
def stub_diagnostics(monkeypatch):
    mod = types.ModuleType("shapcub.diagnostics")
    mod.summarize = _summarize
    mod.verdict_from_record = _verdict_from_record
    monkeypatch.setitem(sys.modules, "shapcub.diagnostics", mod)


# ------------------------------------------------------------------ helpers
@pytest.fixture(scope="module")
def canonical():
    rows = SF.set_rows("canonical", N)
    return rows, [SF.row_explanation(rows, r) for r in range(N)]


@pytest.fixture(scope="module")
def factory_sets():
    return {t: SF.make_set("canonical", N, tier=t) for t in ("full", "index", "sums", "none")}


def builder_for(ref: ExplanationSet, *, max_result_memory="512MB", chunk_rows=100, n_rows=None) -> XS.SetBuilder:
    return XS.SetBuilder(ref.plan, len(ref) if n_rows is None else n_rows, names=ref.feature_names,
                         groups=ref.groups, is_group=ref.is_group, categorical=ref.categorical,
                         categories=ref.categories, index=ref.index if n_rows is None else list(range(n_rows)),
                         output_name=ref.output_name, output_kind=ref.output_kind, output_words=ref.output_words,
                         model_name=ref.model_name, reference=ref.reference, verdict_context=ref.verdict_context,
                         provenance=ref.provenance, max_result_memory=max_result_memory, chunk_rows=chunk_rows)


def build(ref: ExplanationSet, rows, expls, **kw) -> ExplanationSet:
    b = builder_for(ref, **kw)
    for r, e in enumerate(expls):
        b.add(r, e, data=rows.data[r], codes=rows.codes[r])
    return b.finish(n_model_calls=ref.n_model_calls, n_predictions=ref.n_predictions)


def assert_same_set(es: ExplanationSet, ref: ExplanationSet) -> None:
    """Every field equal: float64 per-row fields and pair sums bit-identical, float32 tables equal."""
    for f in dataclasses.fields(ExplanationSet):
        a, b = getattr(es, f.name), getattr(ref, f.name)
        if f.name == "pairs":
            for g in ("n", "n_rows", "tier", "rule", "unavailable"):
                assert getattr(a, g) == getattr(b, g), g
            for g in ("index", "absent", "present", "n_positive", "n_negative"):
                x, y = getattr(a, g), getattr(b, g)
                assert (x is None) == (y is None), g
                if x is not None:
                    assert x.dtype == y.dtype, g
                    np.testing.assert_array_equal(x, y, err_msg=g)
            assert a.sums.keys() == b.sums.keys()
            for k in a.sums:
                np.testing.assert_array_equal(a.sums[k], b.sums[k], err_msg=k)
        elif isinstance(b, np.ndarray):
            assert isinstance(a, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape, f.name
            assert a.tobytes() == b.tobytes(), f.name          # bit-identical, NaN included
        elif b is None:
            assert a is None, f.name
        else:
            assert a == b, f.name


# ------------------------------------------------------------------ SetBuilder = factory sets
@pytest.mark.parametrize("tier", ["full", "index", "sums", "none"])
def test_builder_equals_factory_set(tier, canonical, factory_sets):
    rows, expls = canonical
    ref = factory_sets[tier]
    es = build(ref, rows, expls, max_result_memory=LIMITS[tier])
    assert es.pairs.tier == tier
    assert_same_set(es, ref)


def test_builder_equals_factory_random_kind():
    ref = SF.make_set("random", 120, tier="full", seed=3)
    rows = SF.set_rows("random", 120, seed=3)
    es = build(ref, rows, [SF.row_explanation(rows, r) for r in range(120)])
    assert_same_set(es, ref)


def test_builder_pair_tables_within_float32_rounding(canonical, factory_sets):
    rows, expls = canonical
    es = build(factory_sets["full"], rows, expls)
    iu, ju = np.triu_indices(8, 1)
    for kind, field in (("index", "pair_index"), ("absent", "pair_absent"), ("present", "pair_present")):
        exact = np.stack([getattr(e, field)[iu, ju] for e in expls])
        stored = getattr(es.pairs, kind).astype(np.float64)
        assert np.all(np.abs(stored - exact) <= 2.0 ** -24 * np.abs(exact))


def _game_rows(n: int, N: int, method: str, seed: int = 5):
    rng = np.random.default_rng(seed)
    expls = []
    for _ in range(N):
        terms, coef = [], []
        for _ in range(10):
            k = int(rng.integers(1, 4))
            terms.append(tuple(int(i) for i in rng.choice(n, size=k, replace=False)))
            coef.append(float(rng.standard_normal()))
        g = games.DividendGame(n, terms, coef, constant=0.3)
        expls.append(F.make_explanation(g, n, method, seed=0, background_rows=4))
    return expls


@pytest.mark.parametrize("method", ["enumeration", "hermite(2,2)", "hermite(2,1)", "hermite(1,1)", "permutation"])
def test_builder_every_method(method):
    n, N_ = 6, 23
    expls = _game_rows(n, N_, method)
    e0 = expls[0]
    plan = dataclasses.replace(e0.plan, n_rows=N_)
    ctx = VerdictContext(plan=plan, feature_names=tuple(e0.feature_names), output_kind="game",
                            output_dtype="float64", background_rows=4, assume_order=None, dependence=None)
    b = XS.SetBuilder(plan, N_, names=e0.feature_names, groups=None, is_group=np.zeros(n, bool),
                      categorical=np.zeros(n, bool), categories={}, index=[f"r{r}" for r in range(N_)],
                      output_name="game", output_kind="game", output_words=e0.output_words, model_name="game",
                      reference=e0.reference, verdict_context=ctx, provenance={}, chunk_rows=10)
    data = np.arange(n, dtype=float)
    for r, e in enumerate(expls):
        b.add(r, e, data=data + r, codes=np.full(n, -1))
    es = b.finish(n_model_calls=3, n_predictions=N_ * e0.n_predictions)
    for f in ("values", "raw_values", "alone", "full_context", "pairs_part", "higher_part", "standard_error"):
        if getattr(e0, f) is None:
            assert getattr(es, f) is None, f
        else:
            np.testing.assert_array_equal(getattr(es, f), np.stack([getattr(e, f) for e in expls]), err_msg=f)
    has_pairs = e0.pair_index is not None
    assert es.pairs.tier == ("full" if has_pairs else "none")
    assert es.pairs.rule == e0.pair_index_rule
    dropped = {"pair_index_raw"} | (set() if has_pairs else {"pair_absent", "pair_present"})  # tier none keeps no ends
    expected = {k: v for k, v in e0.guarantees.items() if k not in dropped}
    assert es.guarantees == expected
    if has_pairs:
        iu, ju = np.triu_indices(n, 1)
        packed = np.stack([e.pair_index[iu, ju] for e in expls])
        step = 10   # chunk_rows: float64 sums per chunk in row order, chunks combined in order
        want = np.sum(np.stack([packed[s:s + step].sum(axis=0) for s in range(0, N_, step)]), axis=0)
        np.testing.assert_array_equal(es.pairs.sums["index"], want)
        np.testing.assert_array_equal(es.pairs.n_positive, np.count_nonzero(packed > 0, axis=0))
        mean = es.pairs.mean("index")
        np.testing.assert_allclose(mean.sum(axis=1), es.interaction_total.mean(axis=0), atol=1e-12)
    r3 = es[3]
    np.testing.assert_array_equal(r3.values, expls[3].values)
    assert r3.row_label == "r3"
    assert (r3.pair_index is None) == (not has_pairs)


def test_builder_rejects_inconsistent_input(canonical, factory_sets):
    rows, expls = canonical
    ref = factory_sets["full"]
    b = builder_for(ref)
    with pytest.raises(ValueError, match="increasing order"):
        b.add(1, expls[1], data=rows.data[1], codes=rows.codes[1])
    b.add(0, expls[0], data=rows.data[0], codes=rows.codes[0])
    with pytest.raises(ValueError, match="already added"):
        b.add(0, expls[0], data=rows.data[0], codes=rows.codes[0])
    with pytest.raises(IndexError):
        b.add(N, expls[0], data=rows.data[0], codes=rows.codes[0])
    bad = dataclasses.replace(expls[1], pair_index_rule="trapezoid+projection")
    with pytest.raises(ValueError, match="pair index rule"):
        b.add(1, bad, data=rows.data[1], codes=rows.codes[1])
    no_pairs = dataclasses.replace(expls[1], pair_index=None)
    with pytest.raises(ValueError, match="no pair tables"):
        b.add(1, no_pairs, data=rows.data[1], codes=rows.codes[1])
    with pytest.raises(ValueError, match="were all added"):
        b.add(100, expls[100], data=rows.data[100], codes=rows.codes[100])
    with pytest.raises(ValueError, match="were not added"):
        b.finish(n_model_calls=1, n_predictions=1)
    with pytest.raises(ValueError, match="names for a plan"):
        builder_for(dataclasses.replace(ref, feature_names=ref.feature_names[:7]))
    with pytest.raises(ValueError, match="at least one row"):     # was an IndexError in finish()
        builder_for(ref, n_rows=0)


# ------------------------------------------------------------------ es[i]
@pytest.mark.parametrize("tier", ["full", "index", "sums", "none"])
def test_row_rebuild(tier, canonical, factory_sets):
    rows, expls = canonical
    es = factory_sets[tier]
    for i in (0, 17, N - 1, -1):
        e, src = es[i], expls[i % N]
        assert isinstance(e, Explanation)
        for f in ("values", "raw_values", "alone", "full_context", "pairs_part", "higher_part"):
            np.testing.assert_array_equal(getattr(e, f), getattr(src, f), err_msg=f)
        for f in ("prediction", "baseline", "efficiency_gap", "roundoff_floor"):
            assert getattr(e, f) == getattr(src, f), f
        assert e.diagnostics.tobytes() == src.diagnostics.tobytes()
        kept = {"full": ("index", "absent", "present"), "index": ("index",)}.get(tier, ())
        for kind in ("index", "absent", "present"):
            t = getattr(e, "pair_" + kind)
            if kind in kept:
                exact = getattr(src, "pair_" + kind)
                assert t.dtype == np.float64 and t.shape == (8, 8)
                assert np.all(np.abs(t - exact) <= 2.0 ** -24 * np.abs(exact))
            else:
                assert t is None
        assert e.pair_index_rule == (src.pair_index_rule if "index" in kept else None)
        assert e.levels == {} and e.pair_index_raw == {}
        assert e.n_model_calls is None
        assert e.row_label == es.index[i]
        assert e.verdict == es.row_verdict(i % N) == src.verdict
        assert e.display_values == list(es.display[i % N])
        assert e.method == es.plan.method and e.plan == es.plan
        assert e.n_evaluations == src.n_evaluations and e.n_predictions == src.n_predictions
        assert e.background_rows == src.background_rows
        assert set(e.guarantees) == {k for k in src.guarantees if getattr(e, k) is not None} - {"pair_index_raw"}
        assert all(e.guarantees[k] == src.guarantees[k] for k in e.guarantees)
        np.testing.assert_array_equal(e.data, es.data[i % N])
        assert e.feature_values[7] == SF.CATEGORIES[rows.codes[i % N, 7]]
        assert e.feature_values[0] == rows.data[i % N, 0]
        with pytest.raises(ValueError, match="coalition tables are not kept for rows of a data set; "
                                             "explain the row on its own"):
            e.coalition_table()
    with pytest.raises(IndexError):
        es[N]


def test_tuple_and_bad_index(factory_sets):
    es = factory_sets["full"]
    msg = ('feature subsets do not add up to the difference; use es.plot.dependence("x3"), '
           'es.to_pandas("wide")["x3"] or features=[…] in a view')
    with pytest.raises(TypeError) as err:
        es[:, "x3"]
    assert str(err.value) == msg
    with pytest.raises(TypeError):
        es[True]
    with pytest.raises(TypeError):
        es["x3"]
    with pytest.raises(TypeError):
        XS.select(es, [0.5, 1.5])


# ------------------------------------------------------------------ slicing
@pytest.mark.parametrize("selector", [slice(10, 40, 3), [5, 0, 149, -2], range(3, 9),
                                      np.arange(N) % 7 == 2, [True] * 20 + [False] * (N - 20)])
def test_select(selector, factory_sets):
    es = factory_sets["full"]
    ids = np.arange(N)[selector if isinstance(selector, slice) else np.asarray(selector)]
    sub = es[selector]
    assert isinstance(sub, ExplanationSet) and len(sub) == len(ids)
    assert sub.index == [es.index[k] for k in ids]
    for f in PER_ROW:
        a, b = getattr(sub, f), getattr(es, f)
        if b is None:
            assert a is None
        else:
            np.testing.assert_array_equal(a, b[ids], err_msg=f)
    assert sub.diagnostics.tobytes() == es.diagnostics[ids].tobytes()
    for kind in ("index", "absent", "present"):
        np.testing.assert_array_equal(getattr(sub.pairs, kind), getattr(es.pairs, kind)[ids])
    assert sub.verdict == SF.set_verdict(es.diagnostics[ids], es.plan.method, es.plan.params)
    assert sub.n_predictions == len(ids) * es.plan.n_evaluations * SF.BACKGROUND_ROWS
    assert sub.n_model_calls == es.n_model_calls
    assert sub.plan == es.plan and sub.guarantees == es.guarantees
    m = sub.pairs.mean("index")
    np.testing.assert_allclose(m.sum(axis=1), sub.interaction_total.mean(axis=0),
                               atol=4 * 2.0 ** -24 * np.abs(sub.pairs.index).max() * 7)


def test_select_all_rows_keeps_sums_and_verdict(factory_sets):
    for tier in ("full", "index", "sums"):
        es = factory_sets[tier]
        sub = es[:]
        assert sub.pairs.unavailable is None and sub.verdict is es.verdict
        for k in es.pairs.sums:
            np.testing.assert_array_equal(sub.pairs.sums[k], es.pairs.sums[k])
        assert sub.n_predictions == es.n_predictions


def test_select_errors(factory_sets):
    es = factory_sets["full"]
    with pytest.raises(IndexError):
        es[[0, N]]
    with pytest.raises(IndexError):
        es[np.ones(N - 1, dtype=bool)]
    assert len(es[[]]) == 0


def test_tiers_sums_equal_full_means(factory_sets):
    full = factory_sets["full"]
    for tier in ("index", "sums"):
        es = factory_sets[tier]
        for kind in ("index", "abs_index", "absent", "abs_absent", "present", "abs_present"):
            want = full.pairs.mean(kind, rows=np.arange(N))         # from the float32 tables
            got = es.pairs.mean(kind)                                # from the float64 sums
            assert np.abs(got - want).max() <= 1e-6 * np.abs(want).max(), (tier, kind)
        np.testing.assert_array_equal(es.pairs.n_positive, full.pairs.n_positive)


def test_subset_behaviour_per_tier(factory_sets):
    rows = np.arange(0, N, 2)
    full = factory_sets["full"][rows]
    want = np.mean(factory_sets["full"].pairs.absent[rows].astype(np.float64), axis=0)
    np.testing.assert_allclose(full.pairs.mean("absent")[np.triu_indices(8, 1)], want, rtol=1e-12, atol=1e-15)
    assert full.pairs.unavailable is None

    idx = factory_sets["index"][rows]
    idx.pairs.mean("index")
    assert idx[0].pair_index is not None and idx[0].pair_absent is None
    msg_ends = ("pair quantities of a row subset need per-row pair tables; explain with "
                f"max_result_memory >= {fmt_bytes(51_000)}")          # 12*N*P = 50,400 rounded up
    with pytest.raises(ValueError) as err:
        idx.pairs.mean("absent")
    assert str(err.value) == msg_ends

    sums = factory_sets["sums"][rows]
    msg_index = ("pair quantities of a row subset need per-row pair tables; explain with "
                 f"max_result_memory >= {fmt_bytes(17_000)}")         # 4*N*P = 16,800 rounded up
    with pytest.raises(ValueError) as err:
        sums.pairs.mean("index")
    assert str(err.value) == msg_index
    with pytest.raises(ValueError) as err:          # a subset of a subset keeps the first message
        sums[[0, 1]].pairs.mean("index")
    assert str(err.value) == msg_index

    with pytest.raises(ValueError, match=r"per-row pair values \(index\) are not kept in pair storage tier 'sums'"):
        factory_sets["sums"].pairs.table(0)
    with pytest.raises(ValueError, match=r"no pair quantities were computed"):
        factory_sets["none"].pairs.mean("index")


# ------------------------------------------------------------------ chunks (checkpoint support)
@pytest.mark.parametrize("tier", ["full", "sums", "none"])
def test_export_load_chunks_round_trip(tier, canonical, factory_sets):
    rows, expls = canonical
    ref = factory_sets[tier]
    lim = LIMITS[tier]
    b1 = builder_for(ref, max_result_memory=lim, chunk_rows=40)
    for r, e in enumerate(expls):
        b1.add(r, e, data=rows.data[r], codes=rows.codes[r])
    chunks = [(s, min(s + 40, N)) for s in range(0, N, 40)]
    exported = {c: b1.export_chunk(*c) for c in chunks}
    uninterrupted = b1.finish(n_model_calls=ref.n_model_calls, n_predictions=ref.n_predictions)

    b2 = builder_for(ref, max_result_memory=lim, chunk_rows=40)
    for c in chunks[:2]:                                   # resumed: two chunks from the checkpoint
        b2.load_chunk(*c, {k: v.copy() for k, v in exported[c].items()})
    for r in range(80, N):
        b2.add(r, expls[r], data=rows.data[r], codes=rows.codes[r])
    for c in chunks:
        again = b2.export_chunk(*c)
        assert again.keys() == exported[c].keys()
        for k in again:
            assert again[k].dtype == exported[c][k].dtype and again[k].tobytes() == exported[c][k].tobytes(), k
    resumed = b2.finish(n_model_calls=ref.n_model_calls, n_predictions=ref.n_predictions)
    assert_same_set(resumed, uninterrupted)

    b3 = builder_for(ref, max_result_memory=lim, chunk_rows=40)
    for c in chunks:                                       # every chunk from the checkpoint
        b3.load_chunk(*c, exported[c])
    assert_same_set(b3.finish(n_model_calls=ref.n_model_calls, n_predictions=ref.n_predictions), uninterrupted)


def test_chunk_errors(canonical, factory_sets):
    rows, expls = canonical
    ref = factory_sets["full"]
    b = builder_for(ref)
    b.add(0, expls[0], data=rows.data[0], codes=rows.codes[0])
    with pytest.raises(ValueError, match="not all added"):
        b.export_chunk(0, 100)
    with pytest.raises(ValueError, match="are not a chunk"):
        b.export_chunk(0, 50)
    full = builder_for(ref)
    for r, e in enumerate(expls):
        full.add(r, e, data=rows.data[r], codes=rows.codes[r])
    chunk = full.export_chunk(100, 150)
    b2 = builder_for(ref)
    with pytest.raises(ValueError, match="does not match this run"):
        b2.load_chunk(100, 150, {k: v for k, v in chunk.items() if k != "sum_index"})
    with pytest.raises(ValueError, match="dtype"):
        b2.load_chunk(100, 150, dict(chunk, values=chunk["values"].astype(np.float32)))
    other = builder_for(ref, max_result_memory=LIMITS["sums"])      # another tier: other keys
    with pytest.raises(ValueError, match="does not match this run"):
        other.load_chunk(100, 150, chunk)


# ------------------------------------------------------------------ display, frames, cohorts
def test_display(factory_sets):
    es = factory_sets["full"]
    d = es.display
    assert d.shape == (N, 8)
    assert d[3, 0] == fmt_value(es.data[3, 0], 3)
    assert d[3, 7] == SF.CATEGORIES[es.codes[3, 7]]
    np.testing.assert_array_equal(es.display_data, d)
    es2 = dataclasses.replace(es, data=es.data.copy(), codes=es.codes.copy())
    es2.data[0, 1] = np.nan
    es2.codes[1, 7] = -1
    assert es2.display[0, 1] == "nan" and es2.display[1, 7] == "nan"
    assert es2[1].feature_values[7] is None


def test_to_pandas(factory_sets):
    pd = pytest.importorskip("pandas")
    es = factory_sets["full"]
    wide = es.to_pandas()
    assert wide.shape == (N, 8) and list(wide.columns) == es.feature_names and list(wide.index) == es.index
    np.testing.assert_array_equal(wide.to_numpy(), es.values)
    assert wide.attrs["guarantees"] == {c: G_ORDER(4) for c in es.feature_names}

    long = es.to_pandas("long")
    assert list(long.columns) == ["row", "feature", "value_display", "data", "value", "alone", "pairs",
                                  "larger_groups"]
    assert len(long) == N * 8
    k = 3 * 8 + 5
    assert long["row"].iloc[k] == es.index[3] and long["feature"].iloc[k] == "x5"
    assert long["value"].iloc[k] == es.values[3, 5] and long["larger_groups"].iloc[k] == es.higher_part[3, 5]
    assert long["value_display"].iloc[k] == es.display[3, 5]
    assert long.attrs["guarantees"] == {"value": G_ORDER(4), "alone": G_ALL, "pairs": G_ALL,
                                        "larger_groups": G_ORDER(4)}

    diag = es.diagnostics.copy()
    diag["fired"][2] = CHECK_BITS["D1"] | CHECK_BITS["D3"]
    diag["fired"][4] = CHECK_BITS["D2"] | CHECK_BITS["D4"]
    rows = dataclasses.replace(es, diagnostics=diag).to_pandas("rows")
    assert list(rows.columns) == ["prediction", "baseline", "gap", "status", "warned_checks"]
    assert rows["status"].iloc[2] == "warning" and rows["warned_checks"].iloc[2] == "D1, D3"
    assert rows["status"].iloc[4] == "fallback" and rows["warned_checks"].iloc[4] == "D2, D4"
    assert rows["status"].iloc[0] == "no_warning" and rows["warned_checks"].iloc[0] == ""
    np.testing.assert_array_equal(rows["gap"].to_numpy(), es.efficiency_gap)
    assert rows.attrs["guarantees"] == {"prediction": G_ALL, "baseline": G_ALL, "gap": G_ALL}

    with pytest.raises(ValueError) as err:
        es.to_pandas("rowz")
    assert "did you mean 'rows'?" in str(err.value) and "wide, long, rows, importance, pairs" in str(err.value)
    with pytest.raises(TypeError):
        es.to_pandas("wide", top=3)


def test_to_pandas_long_without_split():
    pytest.importorskip("pandas")
    expls = _game_rows(5, 4, "permutation")
    e0 = expls[0]
    plan = dataclasses.replace(e0.plan, n_rows=4)
    ctx = VerdictContext(plan=plan, feature_names=tuple(e0.feature_names), output_kind="game",
                            output_dtype="float64", background_rows=4, assume_order=None, dependence=None)
    b = XS.SetBuilder(plan, 4, names=e0.feature_names, groups=None, is_group=np.zeros(5, bool),
                      categorical=np.zeros(5, bool), categories={}, index=list("abcd"), output_name="game",
                      output_kind="game", output_words=e0.output_words, model_name="game", reference=e0.reference,
                      verdict_context=ctx, provenance={})
    for r, e in enumerate(expls):
        b.add(r, e, data=np.zeros(5), codes=np.full(5, -1))
    long = b.finish(n_model_calls=1, n_predictions=1).to_pandas("long")
    assert list(long.columns) == ["row", "feature", "value_display", "data", "value", "alone", "standard_error"]


def test_cohort(factory_sets):
    es = factory_sets["full"]
    by_col = es.cohort("colour")
    first = []
    for c in es.codes[:, 7]:
        if SF.CATEGORIES[c] not in first:
            first.append(SF.CATEGORIES[c])
    assert list(by_col) == first
    for name, sub in by_col.items():
        ids = np.flatnonzero(np.asarray([SF.CATEGORIES[c] for c in es.codes[:, 7]]) == name)
        np.testing.assert_array_equal(sub.values, es.values[ids])
        assert sub.index == [es.index[k] for k in ids]
    assert sum(len(s) for s in by_col.values()) == N
    assert list(es.cohort(-1)) == first
    labels = ["b" if r % 3 else "a" for r in range(N)]
    split = es.cohort(labels)
    assert list(split) == ["a", "b"] and len(split["a"]) == 50
    with pytest.raises(ValueError, match="one per row"):
        es.cohort(labels[:-1])
    with pytest.raises(FeatureNameError, match="did you mean 'colour'"):
        es.cohort("colur")


def test_to_shap(factory_sets):
    shap = pytest.importorskip("shap")
    es = factory_sets["full"]
    s = es.to_shap()
    assert isinstance(s, shap.Explanation) and s.values.shape == (N, 8)
    np.testing.assert_array_equal(s.base_values, es.baseline)
    # numbers as they are, category codes for the coded player, original values on display
    j = es.feature_names.index("colour")
    num = [k for k in range(8) if k != j]
    np.testing.assert_array_equal(s.data[:, num], es.data[:, num])
    np.testing.assert_array_equal(s.data[:, j], es.codes[:, j].astype(float))
    assert np.isnan(es.data[:, j]).all()                  # the set's own data column is unchanged
    assert s.display_data[0, j] == es.categories["colour"][es.codes[0, j]]
    assert isinstance(s.display_data[0, 0], float) and s.display_data[0, 0] == es.data[0, 0]
    assert list(s.feature_names) == es.feature_names
    # tested with shap's bar, waterfall and beeswarm; a row slice keeps one base value
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    assert np.ndim(s[3].base_values) == 0 and s[3].base_values == es.baseline[3]
    for fn, arg in ((shap.plots.bar, s), (shap.plots.beeswarm, s), (shap.plots.waterfall, s[3]),
                    (shap.plots.bar, s[3])):
        fn(arg, show=False)
        plt.close("all")
    # shap.plots.scatter on the categorical column labels its ticks with the categories
    ax = shap.plots.scatter(s[:, "colour"], show=False)
    ticks = {t.get_text() for t in ax.get_xticklabels()}
    assert ticks == {es.categories["colour"][c] for c in np.unique(es.codes[:, j])}
    plt.close("all")
    ax = shap.plots.scatter(s[:, "x0"], show=False)      # a numeric column keeps a numeric axis
    assert not ({t.get_text() for t in ax.get_xticklabels()} & set(es.categories["colour"]))
    plt.close("all")
    shap.plots.beeswarm(s, show=False)
    plt.close("all")


def test_set_verdict_names_rows_by_label(canonical, factory_sets, monkeypatch):
    """SetBuilder passes the row labels; the set verdict prints them, not positions, and
    keeps them through select and save / load."""
    from shapcub import persist
    monkeypatch.setattr(sys.modules["shapcub.diagnostics"], "summarize", REAL_D.summarize, raising=False)
    monkeypatch.setattr(sys.modules["shapcub.diagnostics"], "set_verdict_text", REAL_D.set_verdict_text,
                        raising=False)
    rows, expls = canonical
    ref = dataclasses.replace(factory_sets["full"], index=[f"id-{100 + r}" for r in range(N)])
    es = build(ref, rows, expls)
    sv = es.verdict
    assert sv.worst_labels == tuple(f"id-{100 + r}" for r in sv.worst_rows)
    text = REAL_D.set_verdict_text(sv)
    assert "rows " + ", ".join(sv.worst_labels) in " ".join(text.split()) and "positions" not in text
    sub = es[[5, 3, 9]]
    assert set(sub.verdict.worst_labels) == {"id-105", "id-103", "id-109"}


# ------------------------------------------------------------------ echo
SESSION4 = """\
ExplanationSet · MLPClassifier → log-odds of class '>50K' (log-odds, natural log)
  reference   average over 100 background rows (sampled from 32,561) = −1.92
              (features replaced independently)
  explained   1,000 rows, 14 features · mean prediction −2.17
  method      hybrid rule, exact if interaction order <= 4 · 466 coalitions per row,
              46,600,000 predictions, 33 model calls
  status      WARNING: 214 of 1,000 rows warned (D1: 214, D2: 160, D3: 305); see .verdict
  next        .plot()   .plot.dependence(name)   .plot.interactions()   .text()   [i]"""


def test_echo_session4(factory_sets):
    es = factory_sets["full"]
    plan = dataclasses.replace(es.plan, n=14, n_evaluations=466, background_rows=100, n_rows=1000)
    sv = SetVerdict(n_rows=1000, n_warned=214, counts={"D1": 214, "D2": 160, "D3": 305},
                    status_counts={"no_warning": 786, "warning": 214, "fallback": 0}, headline="WARNING: …",
                    worst_rows=(), notes=())
    s4 = dataclasses.replace(
        es, feature_names=[f"f{i}" for i in range(14)], plan=plan, index=list(range(1000)),
        prediction=np.full(1000, -2.17), baseline=np.full(1000, -1.92), model_name="MLPClassifier",
        output_words=output_words("log_odds", "predict_proba[:, 1]", target_label=">50K"),
        reference="average over 100 background rows (sampled from 32,561)", verdict=sv,
        n_predictions=46_600_000, n_model_calls=33)
    assert repr(s4) == SESSION4


def test_echo_no_warning_and_wording(factory_sets):
    for tier in ("full", "none"):
        es = factory_sets[tier]
        text = repr(es)
        lines = text.splitlines()
        assert lines[0] == "ExplanationSet · canonical model → prediction (units of the target)"
        # the two mean levels share fmt_levels' decimals, as the global titles and text
        from shapcub._common import fmt_levels
        vN, v0 = fmt_levels([es.prediction.mean(), es.baseline.mean()])
        assert lines[2] == f"  explained   150 rows, 8 features · mean prediction {vN}"
        assert f" = {v0} (" in lines[1] or lines[1].endswith(f" = {v0}")
        assert lines[1].endswith("(features replaced independently)")
        game = dataclasses.replace(es, provenance={**es.provenance, "game": True})
        assert repr(game).splitlines()[1].endswith("(players removed from the coalition)")
        flat = " ".join(text.split())
        assert f"status {es.verdict.headline} next" in flat     # the headline may wrap
        nxt = next(x for x in lines if x.startswith("  next"))
        assert (".plot.interactions()" in nxt) == (tier != "none")
        assert wording_violations(text) == []
        assert max(len(x) for x in lines) <= 100
    one = factory_sets["full"][[0]]
    assert "  explained   1 row, 8 features" in repr(one)


# ------------------------------------------------------------------ not repeatable rows
@pytest.fixture
def real_diagnostics(monkeypatch):
    """The api run needs the real diagnostics module (the autouse stub replaces it)."""
    monkeypatch.setitem(sys.modules, "shapcub.diagnostics", REAL_D)


def _partly_noisy_set():
    import warnings
    import shapcub
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 6))
    noise = np.random.default_rng(1)
    model = lambda Z: Z.sum(1) + (Z[:, 0] > 1.0) * 1e-2 * noise.normal(size=len(Z))  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return shapcub.Explainer(model, X[:20])(X[20:40], progress=False)


def test_not_repeatable_rows_are_demoted_row_by_row(real_diagnostics):
    from shapcub import explanation as X_
    es = _partly_noisy_set()
    d0 = (es.diagnostics["fired"].astype(int) & CHECK_BITS["D0"]) != 0
    assert 0 < d0.sum() < len(es)
    # set level: exact only if no row was demoted
    assert set(es.guarantees.values()) == {X_._G_NOISY}
    assert "not repeatable in" in repr(es) and "exact" not in repr(es).split("method")[1].split("\n")[0]
    for i in range(len(es)):
        labels = set(es[i].guarantees.values())
        assert labels == ({X_._G_NOISY} if d0[i] else {G_ALL})
        if d0[i]:
            assert "exact" not in repr(es[i]).replace("exactness", "")
    clean = es[np.flatnonzero(~d0)]
    assert set(clean.guarantees.values()) == {G_ALL}
    assert set(es[np.flatnonzero(d0)].guarantees.values()) == {X_._G_NOISY}
    pytest.importorskip("pandas")
    assert set(es.to_pandas("wide").attrs["guarantees"].values()) == {X_._G_NOISY}
    assert set(clean.to_pandas("wide").attrs["guarantees"].values()) == {G_ALL}


def test_repeatable_set_keeps_exact_labels(real_diagnostics):
    import warnings
    import shapcub
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = shapcub.Explainer(lambda Z: Z.sum(1), X[:20])(X[20:30], progress=False)
    assert set(es.guarantees.values()) == {G_ALL} and set(es[0].guarantees.values()) == {G_ALL}

