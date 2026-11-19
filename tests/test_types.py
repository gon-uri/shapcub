"""Tests of shapcub._types (test plan 15, package _types)."""
import dataclasses
import importlib.util
import inspect
import json
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import shapcub
from shapcub import _common as C
from shapcub import _types as T

ROOT = Path(__file__).resolve().parents[1]
ALIASES = ["Method", "Goal", "OutputKind", "Status", "Theme", "Tier", "RowSelector", "ProgressArg"]


def test_dataclasses_are_the_same_objects_in_common_and_types():
    assert T.OutputWords is C.OutputWords and T.Guarantee is C.Guarantee and T.Progress is C.Progress


def test_import_is_light():
    code = ("import sys, shapcub._types; "
            "assert not {'pandas', 'matplotlib', 'shap', 'shapiq'} & set(sys.modules), "
            "sorted({'pandas', 'matplotlib', 'shap', 'shapiq'} & set(sys.modules))")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_diagnostics_dtype_and_bits():
    assert T.DIAGNOSTICS_DTYPE.itemsize == 146   # 138 + floor_spread
    assert T.DIAGNOSTICS_DTYPE.itemsize + 4 * 8 == 178  # record + four scalars per row
    assert dict(T.CHECK_BITS) == {f"D{i}": 2 ** i for i in range(7)}


# ------------------------------------------------------------------ to_dict / from_dict
NAN, INF = float("nan"), float("inf")


def _check(i="D1", stat=NAN, thr=INF, fired=True):
    return T.Check(i, fired, stat, thr, f"sentence of {i}", "thm:beyond(iv)")


def _plan(**kw):
    base = dict(n=14, background_rows=20, method="hybrid", params={"seed": 0, "levels": [1, 2]},
                n_evaluations=466, n_predictions=9320, guarantee=C.guarantee_for("hybrid", {}),
                row="R9", reason="no budget given", notes=("note one", "note two"),
                options=(T.PlanOption("all coalitions", 16384, C.G_ALL), T.PlanOption("sampling", None, "random")),
                lower_bound_order4=184, budget=None, goal="default", assume_order=None, noisy=False)
    base.update(kw)
    return T.Plan(**base)


def _descriptor_samples():
    plan = _plan()
    plan2 = _plan(budget=150, assume_order=3, output_kind="probability", n_columns=14, n_rows=1000,
                  n_model_calls=33, coalitions_per_call=14545, result_bytes=2_107_096, pair_storage="full")
    checks = (_check("D1", 0.0068, 5.3e-15), _check("D2", NAN, -INF, False), _check("I5", INF, NAN))
    verdict = T.Verdict("warning", "WARNING: …", "Remedy: …", checks)
    ctx = T.VerdictContext(plan2, ("a", "b"), "probability", "float32", 20, 3, _check("I5", 0.95, 0.9))
    ctx_none = T.VerdictContext(plan, ("a",), "game", "float64", 1, None, None)
    sv = T.SetVerdict(1000, 214, {"D1": 214, "D3": 305}, {"warning": 214, "no_warning": 786},
                      "WARNING: 214 of 1,000 rows warned", (3, 1, 4, 1, 5), ("note",))
    return [
        _check(), _check(stat=-INF, thr=0.5), verdict, T.Verdict("no_warning", "No warning", "", ()),
        sv, plan, plan2, ctx, ctx_none,
        T.Floors(5.3e-15, NAN, INF, -INF, 1e-16),
        C.Guarantee("all", None, C.G_ALL, "w"), C.OutputWords("a", "b", "c", "d"),
        C.Progress(1, 33, 100, 3300, 3, 1000, NAN), C.Progress(1, 33, 100, 3300, 3, 1000, None),
        T.PlanOption("x", 3, "y"),
    ]


@pytest.mark.parametrize("obj", _descriptor_samples(), ids=lambda o: type(o).__name__)
def test_to_dict_round_trip(obj):
    d = T.to_dict(obj)
    text = json.dumps(d, allow_nan=False)
    back = T.from_dict(type(obj), json.loads(text))
    if isinstance(obj, C.Progress) and obj.seconds_left is not None:  # Progress keeps fieldwise equality
        assert math.isnan(back.seconds_left)
        return
    assert back == obj
    assert type(back) is type(obj)
    if hasattr(obj, "from_dict"):
        assert type(obj).from_dict(obj.to_dict()) == obj
        assert obj.to_dict() == d


def test_round_trip_restores_tuples_and_types():
    ctx = _descriptor_samples()[7]
    back = T.VerdictContext.from_dict(json.loads(json.dumps(ctx.to_dict(), allow_nan=False)))
    assert isinstance(back.feature_names, tuple) and isinstance(back.plan.notes, tuple)
    assert isinstance(back.plan.options[0], T.PlanOption) and isinstance(back.plan.guarantee, C.Guarantee)
    assert isinstance(back.dependence, T.Check)
    assert hash(_check()) == hash(T.Check.from_dict(_check().to_dict()))


def test_nan_equality_is_fieldwise():
    assert _check(stat=NAN) == _check(stat=float("nan"))
    assert _check(stat=NAN) != _check(stat=1.0)
    assert _check() != "D1"
    assert T.Floors(NAN, 1, 1, 1, 1) == T.Floors(float("nan"), 1, 1, 1, 1)


def test_from_dict_errors():
    d = _check().to_dict()
    with pytest.raises(ValueError, match="unknown fields"):
        T.Check.from_dict({**d, "extra": 1})
    d.pop("sentence")
    with pytest.raises(ValueError, match="missing fields"):
        T.Check.from_dict(d)
    with pytest.raises(TypeError):
        T.to_dict(T.PairStore(3, 1, "none", None))


def test_verdict_warnings():
    v = T.Verdict("warning", "h", "r", (_check("D1"), _check("D3", fired=False), _check("I1"), _check("D2")))
    assert v.warnings == ["sentence of D1", "sentence of D2"]


# ------------------------------------------------------------------ PairStore
def _packed_tables(N, n, seed):
    rng = np.random.default_rng(seed)
    p = n * (n - 1) // 2
    full = {k: rng.standard_normal((N, p)) for k in ("index", "absent", "present")}
    return full, p


def _store(full, n, tier):
    N = full["index"].shape[0]
    sums = {}
    for k in ("index", "absent", "present"):
        sums[k] = full[k].sum(axis=0)
        sums["abs_" + k] = np.abs(full[k]).sum(axis=0)
    t32 = {k: v.astype(np.float32) for k, v in full.items()}
    kw = dict(n_positive=(full["index"] > 0).sum(axis=0), n_negative=(full["index"] < 0).sum(axis=0))
    if tier == "full":
        return T.PairStore(n, N, "full", "simpson+projection", index=t32["index"], absent=t32["absent"],
                           present=t32["present"], sums={}, **kw)
    if tier == "index":
        keep = {k: sums[k] for k in ("absent", "abs_absent", "present", "abs_present")}
        return T.PairStore(n, N, "index", "simpson+projection", index=t32["index"], sums=keep, **kw)
    if tier == "sums":
        return T.PairStore(n, N, "sums", "simpson+projection", sums=sums, **kw)
    return T.PairStore(n, N, "none", None)


def _square(n, vec):
    out = np.zeros((n, n))
    for k, (i, j) in enumerate(zip(*np.triu_indices(n, 1))):
        out[i, j] = out[j, i] = vec[k]
    return out


N_ROWS, N_FEAT = 250, 6  # more rows than one checkpoint chunk


@pytest.mark.parametrize("tier", ["full", "index", "sums", "none"])
def test_pairstore_tiers(tier):
    full, p = _packed_tables(N_ROWS, N_FEAT, 0)
    st = _store(full, N_FEAT, tier)
    f32 = {k: v.astype(np.float32).astype(np.float64) for k, v in full.items()}
    kept = {"full": ("index", "absent", "present"), "index": ("index",), "sums": (), "none": ()}[tier]
    for kind in ("index", "absent", "present"):
        if kind in kept:
            for r in (0, 7, N_ROWS - 1, -1):
                tab = st.table(r, kind)
                assert tab.dtype == np.float64 and np.array_equal(tab, tab.T)
                assert np.all(np.diag(tab) == 0)
                assert np.array_equal(tab, _square(N_FEAT, f32[kind][r]))
            for (i, j) in [(0, 1), (4, 2), (5, 0)]:
                col = st.column(i, j, kind)
                assert np.array_equal(col, np.array([_square(N_FEAT, f32[kind][r])[i, j] for r in range(N_ROWS)]))
            rows = np.array([3, 1, 200])
            mask = np.zeros(N_ROWS, bool)
            mask[rows] = True
            for k2, fn in ((kind, lambda a: a), ("abs_" + kind, np.abs)):
                expected = _square(N_FEAT, fn(f32[kind][rows]).mean(axis=0))
                assert np.allclose(st.mean(k2, rows=rows), expected, rtol=0, atol=1e-14)
                assert np.allclose(st.mean(k2, rows=mask), expected, rtol=0, atol=1e-14)
        else:
            with pytest.raises(ValueError, match="max_result_memory" if tier != "none" else "no pair quantities"):
                st.table(0, kind)
            with pytest.raises(ValueError):
                st.column(0, 1, kind)
            with pytest.raises(ValueError):
                st.mean(kind, rows=np.array([0, 1]))
    for kind in ("index", "abs_index", "absent", "abs_absent", "present", "abs_present"):
        base = kind.replace("abs_", "")
        fn = np.abs if kind.startswith("abs_") else (lambda a: a)
        if tier == "none":
            with pytest.raises(ValueError):
                st.mean(kind)
            continue
        if kind in st.sums:      # sums from float64 values
            expected = _square(N_FEAT, fn(full[base]).mean(axis=0))
        else:                    # recomputed from the float32 tables
            expected = _square(N_FEAT, fn(f32[base]).mean(axis=0))
        assert np.allclose(st.mean(kind), expected, rtol=0, atol=1e-13)


def test_pairstore_argument_errors():
    full, _ = _packed_tables(5, 4, 1)
    st = _store(full, 4, "full")
    with pytest.raises(ValueError):
        st.table(0, "mid")
    with pytest.raises(ValueError):
        st.mean("signed")
    with pytest.raises(IndexError):
        st.table(5)
    with pytest.raises(IndexError):
        st.column(0, 4)
    with pytest.raises(ValueError, match="two different"):
        st.column(2, 2)
    with pytest.raises(ValueError):
        st.mean("index", rows=np.array([], dtype=int))
    msg = None
    try:
        _store(full, 4, "sums").table(0)
    except ValueError as e:
        msg = str(e)
    assert msg == "per-row pair values (index) are not kept in pair storage tier 'sums'; explain with max_result_memory >= 120 bytes"


@pytest.mark.parametrize("tier", ["full", "index", "sums", "none"])
def test_pairstore_select(tier):
    full, p = _packed_tables(N_ROWS, N_FEAT, 2)
    st = _store(full, N_FEAT, tier)
    f32 = {k: v.astype(np.float32).astype(np.float64) for k, v in full.items()}
    rows = np.r_[0:120, 130:245:3]
    sub = st.select(rows)
    assert sub.n_rows == len(rows) and sub.tier == tier and sub.rule == st.rule
    if tier in ("full", "index"):
        assert np.array_equal(sub.index, st.index[rows])
        assert np.array_equal(sub.n_positive, (f32["index"][rows] > 0).sum(axis=0))
        assert np.array_equal(sub.n_negative, (f32["index"][rows] < 0).sum(axis=0))
        for kind in ("index", "abs_index"):
            fn = np.abs if kind.startswith("abs_") else (lambda a: a)
            assert np.allclose(sub.mean(kind), _square(N_FEAT, fn(f32["index"][rows]).mean(axis=0)),
                               rtol=0, atol=1e-14)
            assert np.allclose(sub.sums[kind], fn(f32["index"][rows]).sum(axis=0), rtol=1e-13, atol=1e-12)
    if tier == "full":
        assert sub.unavailable is None
        for kind in ("absent", "abs_present"):
            base = kind.replace("abs_", "")
            fn = np.abs if kind.startswith("abs_") else (lambda a: a)
            assert np.allclose(sub.mean(kind), _square(N_FEAT, fn(f32[base][rows]).mean(axis=0)), rtol=0, atol=1e-14)
    if tier == "index":
        need = 12 * N_ROWS * p
        expected = ("pair quantities of a row subset need per-row pair tables; explain with "
                    f"max_result_memory >= {C.fmt_bytes(need)}")
        assert need == 45_000 and sub.unavailable == expected
        for kind in ("absent", "abs_present"):
            with pytest.raises(ValueError) as e:
                sub.mean(kind)
            assert str(e.value) == expected
        with pytest.raises(ValueError, match="row subset"):
            sub.table(0, "absent")
    if tier == "sums":
        assert sub.sums == {} and sub.n_positive is None
        assert sub.unavailable == ("pair quantities of a row subset need per-row pair tables; explain with "
                                   "max_result_memory >= 15 KB")
        for kind in ("index", "abs_index", "absent"):
            with pytest.raises(ValueError, match="row subset"):
                sub.mean(kind)
        # a subset of a subset keeps the original need
        assert sub.select(np.array([0, 1])).unavailable == sub.unavailable
    if tier == "none":
        assert sub.sums == {} and sub.index is None
    # every row in order keeps the store as it is
    same = st.select(np.arange(N_ROWS))
    assert same.sums.keys() == st.sums.keys() and same.unavailable == st.unavailable
    for k in st.sums:
        assert np.array_equal(same.sums[k], st.sums[k])
    bool_sub = st.select(np.isin(np.arange(N_ROWS), rows))
    assert bool_sub.n_rows == len(rows)


def test_pairstore_need_never_rounds_down():
    full, p = _packed_tables(7, 9, 3)  # 4*7*36 = 1008 bytes
    sub = _store(full, 9, "sums").select(np.array([0, 2]))
    assert sub.unavailable.endswith(">= 1.1 KB")
    assert 1100 >= 4 * 7 * p


def test_pairstore_sums_are_chunk_ordered():
    """Recomputed sums equal per-chunk (100 rows) float64 sums combined in chunk order."""
    full, p = _packed_tables(N_ROWS, N_FEAT, 4)
    st = _store(full, N_FEAT, "full")
    rows = np.arange(1, N_ROWS)
    sub = st.select(rows)
    t = st.index[rows].astype(np.float64)
    chunks = [t[s:s + 100].sum(axis=0) for s in range(0, len(rows), 100)]
    assert np.array_equal(sub.sums["index"], np.sum(np.stack(chunks), axis=0))


# ------------------------------------------------------------------ Explanation and ExplanationSet
def _record():
    rec = np.zeros(1, dtype=T.DIAGNOSTICS_DTYPE)[0]
    rec["gap"] = 0.0068
    rec["fired"] = T.CHECK_BITS["D1"]
    return rec


def _explanation(**kw):
    n = 3
    plan = _plan(n=n)
    base = dict(
        feature_names=["age", "sex", "grp"], feature_values=np.array([39, "Female", ("a", 1)], dtype=object),
        display_values=["39", "Female", "a, 1"], groups={"grp": ["c1", "c2"]}, output_name="f",
        output_kind="game", output_words=C.output_words("game", "f"), model_name="f",
        reference="average over 20 background rows", method="hybrid", plan=plan, n_evaluations=8,
        n_predictions=160, n_model_calls=1, background_rows=20, prediction=0.5, baseline=0.2,
        values=np.array([0.1, 0.1, 0.1]), raw_values=np.array([0.1, 0.1, 0.1]), efficiency_gap=0.0,
        roundoff_floor=1e-15, alone=np.array([0.05, 0.1, 0.2]), full_context=np.array([0.15, 0.1, 0.0]),
        pairs_part=None, higher_part=None, pair_absent=None, pair_present=None, pair_index=None,
        pair_index_rule=None, pair_index_raw={}, levels={}, standard_error=None, diagnostics=_record(),
        verdict=T.Verdict("no_warning", "No warning", "", ()), guarantees={"values": C.G_ORDER(4)})
    base.update(kw)
    return T.Explanation(**base)


def test_explanation_properties():
    e = _explanation()
    assert e.difference == pytest.approx(0.3)
    assert np.allclose(e.interaction_total, [0.1, 0.0, -0.2])
    assert e.output_label == "model output" and e.units == "game units" and e.base_values == 0.2
    assert e.display_data == ["39", "Female", "a, 1"]
    d = e.data
    assert d.dtype == np.float64 and d[0] == 39.0 and np.isnan(d[1]) and np.isnan(d[2])
    e2 = _explanation(feature_values=np.array([1.5, True, 2.0], dtype=object), groups=None)
    assert e2.data[0] == 1.5 and np.isnan(e2.data[1]) and e2.data[2] == 2.0
    with pytest.raises(ValueError) as err:
        e.coalition_table()
    assert str(err.value) == "coalition tables are not kept for rows of a data set; explain the row on its own"
    coal = np.array([[0, 0, 0], [1, 1, 1]], bool)
    e3 = _explanation(_coalitions=coal, _raw_table=np.array([0.2, 0.5]))
    c, r = e3.coalition_table()
    assert np.array_equal(c, coal) and np.array_equal(r, [0.2, 0.5]) and c is not coal


def _fake(monkeypatch, name, **funcs):
    mod = types.ModuleType(f"shapcub.{name}")
    for k, v in funcs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, f"shapcub.{name}", mod)
    monkeypatch.setattr(shapcub, name, mod, raising=False)
    return mod


def test_missing_owner_module_is_named(monkeypatch):
    monkeypatch.delitem(sys.modules, "shapcub.explanation", raising=False)
    monkeypatch.delattr(shapcub, "explanation", raising=False)
    real = importlib.import_module

    def fake_import(name, *a, **k):
        if name == "shapcub.explanation":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real(name, *a, **k)

    monkeypatch.setattr(T.importlib, "import_module", fake_import)
    with pytest.raises(ImportError, match=r"shapcub\.explanation is not available"):
        repr(_explanation())
    # an import error raised inside an existing owner module is not masked
    def broken(name, *a, **k):
        raise ModuleNotFoundError("No module named 'pandas'", name="pandas")

    monkeypatch.setattr(T.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="pandas"):
        str(_explanation())


def test_explanation_delegates(monkeypatch):
    e = _explanation()
    _fake(monkeypatch, "explanation", echo=lambda x: f"echo {x.model_name}", table_text=lambda x: "table",
          to_pandas=lambda x, kind, top: (kind, top), to_shap=lambda x: "shap",
          to_shap_interactions=lambda x: "M", to_shapiq=lambda x, index: index,
          to_dict=lambda x: {"v": float("nan"), "t": (1, 2)})
    _fake(monkeypatch, "text", short_text=lambda x, **kw: f"text {kw}")
    _fake(monkeypatch, "persist", save=lambda x, p: Path(p))
    _fake(monkeypatch, "plots", LocalPlots=lambda x: ("plots", x))
    assert repr(e) == "echo f" and str(e) == "table"
    assert e.to_pandas("pairs", top=6) == ("pairs", 6) and e.to_pandas() == ("features", None)
    assert e.to_shap() == "shap" and e.to_shap_interactions() == "M"
    assert e.to_shapiq() == "k-SII" and e.to_shapiq("SII") == "SII"
    assert e.text(max_words=10) == "text {'max_words': 10}"
    assert e.save("a.npz") == Path("a.npz")
    assert e.plot == ("plots", e)
    assert json.loads(e.to_json()) == {"v": "nan", "t": [1, 2]}


def test_plan_and_verdict_delegates(monkeypatch):
    _fake(monkeypatch, "planning", plan_text=lambda p: f"plan {p.n}", plan_details=lambda p: "details")
    _fake(monkeypatch, "diagnostics", verdict_text=lambda v, long=False: f"verdict long={long}",
          set_verdict_text=lambda sv: "set verdict",
          verdict_from_record=lambda rec, ctx: ("rebuilt", int(rec["fired"]), ctx))
    p = _plan()
    assert str(p) == "plan 14" and p.details() == "details"
    v = T.Verdict("warning", "h", "r", ())
    assert str(v) == "verdict long=False" and v.long() == "verdict long=True"
    sv = _descriptor_samples()[4]
    assert str(sv) == "set verdict"


def _set(N=4, n=3):
    rng = np.random.default_rng(0)
    diag = np.zeros(N, dtype=T.DIAGNOSTICS_DTYPE)
    diag["fired"][1] = T.CHECK_BITS["D3"]
    ctx = T.VerdictContext(_plan(n=n), tuple("abc"), "game", "float64", 20, None, None)
    return T.ExplanationSet(
        feature_names=["age", "sex", "grp"], groups=None, is_group=np.zeros(n, bool), plan=ctx.plan,
        output_name="f", output_kind="game", output_words=C.output_words("game", "f"), model_name="f",
        reference="average over 20 background rows", index=[f"r{i}" for i in range(N)],
        data=rng.standard_normal((N, n)), codes=-np.ones((N, n), np.int32), categorical=np.zeros(n, bool),
        categories={}, prediction=rng.standard_normal(N), baseline=np.full(N, 0.2),
        efficiency_gap=np.zeros(N), roundoff_floor=np.zeros(N), values=rng.standard_normal((N, n)),
        raw_values=rng.standard_normal((N, n)), alone=rng.standard_normal((N, n)),
        full_context=rng.standard_normal((N, n)), pairs_part=None, higher_part=None, standard_error=None,
        pairs=T.PairStore(n, N, "none", None), diagnostics=diag, verdict_context=ctx,
        verdict=_descriptor_samples()[4], guarantees={}, n_model_calls=1, n_predictions=N * 8 * 20)


def test_explanation_set_properties_and_indexing(monkeypatch):
    es = _set()
    assert len(es) == 4
    assert np.array_equal(es.warned, [False, True, False, False])
    assert np.array_equal(es.interaction_total, es.full_context - es.alone)
    assert es.base_values is es.baseline and es.output_label == "model output" and es.units == "game units"
    _fake(monkeypatch, "explanation_set", row=lambda s, i: ("row", i), select=lambda s, r: ("select", r),
          echo=lambda s: "echo", display=lambda s: "display", to_pandas=lambda s, kind, **kw: (kind, kw),
          to_shap=lambda s: "shap", cohort=lambda s, labels: {"x": labels})
    _fake(monkeypatch, "diagnostics", verdict_from_record=lambda rec, ctx: ("rebuilt", int(rec["fired"])))
    _fake(monkeypatch, "text_global", global_text=lambda s, **kw: f"global {kw}")
    _fake(monkeypatch, "plots_global", GlobalPlots=lambda s: "global plots")
    _fake(monkeypatch, "persist", save=lambda s, p: Path(p))
    assert es[2] == ("row", 2) and es[np.int64(1)] == ("row", 1) and es[-1] == ("row", -1)
    assert es[1:3][0] == "select" and es[[0, 2]] == ("select", [0, 2])
    assert es[es.warned][0] == "select"
    with pytest.raises(TypeError):
        es[True]
    with pytest.raises(TypeError):
        es["age"]
    with pytest.raises(TypeError) as e:
        es[:, "age"]
    assert str(e.value) == ('feature subsets do not add up to the difference; use es.plot.dependence("age"), '
                            'es.to_pandas("wide")["age"] or features=[…] in a view')
    with pytest.raises(TypeError, match='dependence\\("sex"\\)'):
        es[:, 1]
    assert es.row_verdict(1) == ("rebuilt", T.CHECK_BITS["D3"])
    assert repr(es) == "echo" and es.display == "display" and es.display_data == "display"
    assert es.to_pandas() == ("wide", {}) and es.to_pandas("importance", ci=None) == ("importance", {"ci": None})
    assert es.to_shap() == "shap" and es.cohort([1, 2]) == {"x": [1, 2]}
    assert es.text(max_words=5) == "global {'max_words': 5}" and es.plot == "global plots"
    assert es.save("s") == Path("s")
