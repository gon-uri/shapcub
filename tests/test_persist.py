"""Tests of shapcub.persist: save/load round trips and the checkpoint directory."""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest

import _factory as F
import _set_factory as SF
from shapcub import games, persist
from shapcub._types import DIAGNOSTICS_DTYPE, Check, ExplanationSet, PairStore, Verdict

TIERS = ("full", "index", "sums", "none")
METHODS = ("hybrid", "enumeration", "permutation", "hermite(2,2)", "hermite(2,1)", "hermite(1,2)", "hermite(1,1)")


# ------------------------------------------------------------------ comparison helpers
def same_array(a, b) -> bool:
    """Bit-identical: same dtype, shape and bytes."""
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def same_scalar(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return np.float64(a).tobytes() == np.float64(b).tobytes()
    return type(a) is type(b) and a == b


def same_value(a, b) -> bool:
    if isinstance(a, tuple):
        return isinstance(b, tuple) and len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    if isinstance(a, np.generic):
        return isinstance(b, np.generic) and same_array(a, b)
    if a is None:
        return b is None
    return same_scalar(a, b)


def assert_field(name, a, b):
    if isinstance(a, np.ndarray) and a.dtype.hasobject:
        assert len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b)), name
    elif isinstance(a, (np.ndarray, np.void)):
        assert isinstance(b, type(a)) and same_array(a, b), name
    elif isinstance(a, dict) and a and all(isinstance(v, np.ndarray) for v in a.values()):
        assert list(a) == list(b) and all(same_array(a[k], b[k]) for k in a), name
    elif isinstance(a, PairStore):
        for f in dataclasses.fields(a):
            assert_field(f"pairs.{f.name}", getattr(a, f.name), getattr(b, f.name))
    elif isinstance(a, float):
        assert same_scalar(float(a), float(b)), name
    else:
        assert a == b, name


def assert_same(x, y):
    assert type(x) is type(y)
    for f in dataclasses.fields(x):
        assert_field(f.name, getattr(x, f.name), getattr(y, f.name))


def roundtrip(obj, tmp_path, name="r"):
    p = persist.save(obj, tmp_path / name)
    return p, persist.load(p)


# ------------------------------------------------------------------ Explanation
@pytest.mark.parametrize("method", METHODS)
def test_explanation_roundtrip_every_method(method, tmp_path):
    n = 7
    g = games.random_k_additive(n, 3, seed=11, n_terms=40)
    e = F.make_explanation(g, n, method, seed=1)
    p, back = roundtrip(e, tmp_path)
    assert p == tmp_path / "r.npz" and p.exists()
    assert_same(e, back)
    assert back.verdict == e.verdict and back.plan == e.plan
    c0, r0 = e.coalition_table()
    c1, r1 = back.coalition_table()
    assert same_array(c0, c1) and same_array(r0, r1)
    if method == "hybrid":
        assert list(back.levels) == list(e.levels)
        assert set(back.levels) == {"hermite(1,1)", "hermite(2,1)", "hermite(1,2)", "hermite(2,2)", "simpson_oa"}
        assert set(back.pair_index_raw) == {"trapezoid", "simpson"}


def test_explanation_session3_roundtrip(tmp_path):
    t = np.load(Path(__file__).parent / "data" / "worked_example_table.npy")
    names = ["age", "capital gain", "capital loss", "hours per week", "sampling weight", "work class",
             "education", "marital status", "occupation", "relationship", "race", "sex", "native country",
             "education (years)"]
    e = F.make_explanation(games.TableGame(t), 14, "hybrid", seed=0, names=names, output_kind="probability",
                           background_rows=20, output_name="predict_proba[:, 1] (class '>50K')")
    _, back = roundtrip(e, tmp_path)
    assert_same(e, back)
    assert back.output_words == e.output_words


def test_explanation_instance_values_labels_and_nonfinite(tmp_path):
    """Kept: None, bools, numbers (numpy dtype kept), strings, tuples; dropped: other objects."""
    n = 6
    e = F.make_explanation(games.random_k_additive(n, 2, seed=3, n_terms=20), n, "hermite(2,2)")
    fv = np.empty(n, dtype=object)
    fv[:] = [np.float32(1.5), "Private", (np.int64(3), "a", None), np.datetime64("2024-01-02"), float("nan"),
             np.bool_(True)]
    checks = (Check("D1", True, float("nan"), float("inf"), "s", "x"),
              Check("I3", False, -0.0, float("-inf"), "t", "y"))
    e2 = dataclasses.replace(
        e, feature_values=fv, display_values=["1.5", "Private", "3, a", "2024-01-02", "nan", "True"],
        groups={"g": ["x2", "x3"]}, row_label=np.int64(42), prediction=float("inf"), baseline=-0.0,
        roundoff_floor=float("nan"), verdict=Verdict("warning", "h", "r", checks),
        provenance={"note": "nan", "tuple": (1, 2), "n": 3})
    _, back = roundtrip(e2, tmp_path)
    expected = fv.copy()
    expected[3] = None  # datetime: not kept (documented)
    assert all(same_value(a, b) for a, b in zip(expected, back.feature_values))
    assert type(back.feature_values[0]) is np.float32 and type(back.row_label) is np.int64
    assert back.row_label == 42
    assert np.isinf(back.prediction) and np.signbit(back.baseline) and np.isnan(back.roundoff_floor)
    assert back.verdict == e2.verdict  # Check compares NaN fields as equal
    assert back.provenance == {"note": "nan", "tuple": [1, 2], "n": 3}  # 'nan' only decoded in float fields
    assert back.display_values == e2.display_values and back.groups == e2.groups


def test_row_label_of_unknown_type_comes_back_as_text(tmp_path):
    e = F.make_explanation(games.random_k_additive(5, 2, seed=1, n_terms=10), 5, "hermite(1,1)",
                           row_label=np.datetime64("2024-01-02"))
    _, back = roundtrip(e, tmp_path)
    assert back.row_label == "2024-01-02"


def test_plan_params_tuples_come_back_as_lists(tmp_path):
    e = F.make_explanation(games.random_k_additive(5, 2, seed=1, n_terms=10), 5, "hermite(2,1)")
    e = dataclasses.replace(e, plan=dataclasses.replace(e.plan, params={"a": 2, "b": 1, "t": (1, 2),
                                                                        "x": float("nan")}))
    _, back = roundtrip(e, tmp_path)
    assert back.plan.params["t"] == [1, 2] and np.isnan(back.plan.params["x"])


# ------------------------------------------------------------------ ExplanationSet
@pytest.fixture(scope="module", params=TIERS)
def tier_set(request):
    return SF.make_set("canonical", 120, tier=request.param)


def test_set_roundtrip_each_tier(tier_set, tmp_path):
    _, back = roundtrip(tier_set, tmp_path)
    assert_same(tier_set, back)
    assert back.verdict == tier_set.verdict and back.verdict_context == tier_set.verdict_context
    assert back.pairs.tier == tier_set.pairs.tier
    if tier_set.pairs.index is not None:
        assert back.pairs.index.dtype == np.float32
    if tier_set.pairs.tier != "none":
        assert np.array_equal(back.pairs.mean("index"), tier_set.pairs.mean("index"))
    assert back.diagnostics.dtype == DIAGNOSTICS_DTYPE


@pytest.mark.parametrize("tier", TIERS)
def test_random_set_roundtrip_with_standard_error_and_labels(tier, tmp_path):
    es = SF.make_set("random", 30, tier=tier, seed=2)
    N, n = es.values.shape
    es = dataclasses.replace(es, standard_error=np.linspace(0, 1, N * n).reshape(N, n),
                             index=[f"r{i}" if i % 3 else np.int64(i) for i in range(N)],
                             groups=None, provenance=dict(es.provenance, extra=[1, "a"]))
    _, back = roundtrip(es, tmp_path)
    assert_same(es, back)
    assert type(back.index[0]) is np.int64 and back.index[1] == "r1"


@pytest.mark.parametrize("tier", ("full", "index", "sums"))
def test_set_with_subset_pairs_keeps_unavailable(tier, tmp_path):
    es = SF.make_set("canonical", 40, tier=tier)
    sub = es.pairs.select(np.arange(39, -1, -1))
    es2 = dataclasses.replace(es, pairs=sub)
    _, back = roundtrip(es2, tmp_path)
    assert_same(es2, back)
    assert back.pairs.unavailable == sub.unavailable
    if tier != "full":
        assert back.pairs.unavailable is not None


# ------------------------------------------------------------------ file format
def test_no_pickle_and_meta_entry(tmp_path):
    es = SF.make_set("canonical", 20, tier="full")
    p = persist.save(es, str(tmp_path / "s.data"))
    assert isinstance(p, Path) and p.name == "s.data.npz"
    with np.load(p, allow_pickle=False) as z:
        for k in z.files:
            assert not z[k].dtype.hasobject, k
        meta = json.loads(str(z["__meta__"][()]))
        assert z["__meta__"].ndim == 0 and z["__meta__"].dtype.kind == "U"
    assert meta["format_version"] == persist.FORMAT_VERSION and meta["kind"] == "ExplanationSet"
    assert "plan" in meta and "verdict" in meta and "categories" in meta and "guarantees" in meta
    assert persist.load(tmp_path / "s.data").plan == es.plan  # '.npz' appended on load too


def test_load_uses_allow_pickle_false(tmp_path, monkeypatch):
    e = F.make_explanation(games.random_k_additive(5, 2, seed=1, n_terms=10), 5, "hybrid")
    p = persist.save(e, tmp_path / "e.npz")
    seen = []
    real = np.load

    def spy(*a, **kw):
        seen.append(kw.get("allow_pickle"))
        return real(*a, **kw)

    monkeypatch.setattr(persist.np, "load", spy)
    persist.load(p)
    assert seen == [False]


def test_save_through_dataclass_methods(tmp_path):
    e = F.make_explanation(games.random_k_additive(5, 2, seed=1, n_terms=10), 5, "hermite(2,2)")
    p = e.save(tmp_path / "e")
    assert p.suffix == ".npz"
    assert_same(e, persist.load(p))
    es = SF.make_set("canonical", 10, tier="index")
    assert_same(es, persist.load(es.save(tmp_path / "s.npz")))


def test_newer_format_version_error(tmp_path):
    e = F.make_explanation(games.random_k_additive(5, 2, seed=1, n_terms=10), 5, "hermite(1,1)")
    p = persist.save(e, tmp_path / "e")
    with np.load(p, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays["__meta__"][()]))
    meta.update(format_version=persist.FORMAT_VERSION + 1, shapcub="9.9.0")
    arrays["__meta__"] = np.array(json.dumps(meta))
    np.savez(p, **arrays)
    with pytest.raises(ValueError, match=r"^written by shapcub 9\.9\.0; upgrade to read it$"):
        persist.load(p)


def test_foreign_files_and_types(tmp_path):
    np.savez(tmp_path / "plain.npz", a=np.arange(3))
    with pytest.raises(ValueError, match="not a file written by shapcub"):
        persist.load(tmp_path / "plain.npz")
    with pytest.raises(TypeError, match="Explanation or an ExplanationSet"):
        persist.save({"a": 1}, tmp_path / "x")


def test_failed_save_leaves_no_file(tmp_path, monkeypatch):
    e = F.make_explanation(games.random_k_additive(5, 2, seed=1, n_terms=10), 5, "hermite(1,1)")
    p = persist.save(e, tmp_path / "e")
    before = p.read_bytes()

    def boom(f, array, **kw):
        f.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(persist.np.lib.format, "write_array", boom)
    with pytest.raises(OSError, match="disk full"):
        persist.save(dataclasses.replace(e, model_name="other"), p)
    assert p.read_bytes() == before and sorted(os.listdir(tmp_path)) == ["e.npz"]


# ------------------------------------------------------------------ Checkpoint
FP = {"shapcub": "0.2.0", "plan": {"method": "hybrid", "params": {"seed": None}}, "options": {"adjust": True},
      "background_sha1": "ab" * 20, "rows_sha1": "cd" * 20, "model": "RandomForestRegressor"}


def chunk_columns(es: ExplanationSet, packed64: dict[str, np.ndarray], start: int, stop: int
                  ) -> dict[str, np.ndarray]:
    """Stand-in for SetBuilder.export_chunk: columns of the rows plus the chunk's float64 pair sums,
    accumulated from the float64 per-row tables."""
    cols = {k: getattr(es, k)[start:stop] for k in ("prediction", "baseline", "efficiency_gap", "roundoff_floor",
                                                    "values", "raw_values", "alone", "full_context",
                                                    "pairs_part", "higher_part", "data", "codes", "diagnostics")}
    for k, t64 in packed64.items():
        if getattr(es.pairs, k) is not None:
            cols[f"pairs.{k}"] = getattr(es.pairs, k)[start:stop]
        cols[f"pairs.sum.{k}"] = t64[start:stop].sum(axis=0)
        cols[f"pairs.abs_sum.{k}"] = np.abs(t64[start:stop]).sum(axis=0)
    return cols


def test_checkpoint_chunks_roundtrip_factory_set(tmp_path):
    es = SF.make_set("canonical", 250, tier="full")
    rows = SF.set_rows("canonical", 250)
    expls = [SF.row_explanation(rows, r) for r in range(250)]
    iu, ju = np.triu_indices(es.pairs.n, 1)
    packed64 = {k: np.stack([getattr(e, f"pair_{k}")[iu, ju] for e in expls]).astype(np.float64)
                for k in ("index", "absent", "present")}
    ck = persist.Checkpoint(tmp_path / "run", FP, 250, chunk_rows=100)
    assert (tmp_path / "run" / "manifest.json").exists() and ck.done_chunks() == []
    grid = [(0, 100), (100, 200), (200, 250)]
    for s, t in grid[:2]:
        ck.write_chunk(s, t, chunk_columns(es, packed64, s, t))
    assert ck.done_chunks() == grid[:2]
    assert sorted(os.listdir(tmp_path / "run")) == ["manifest.json", "rows_0000000_0000100.npz",
                                                     "rows_0000100_0000200.npz"]
    # resume: a new Checkpoint on the same directory sees the done chunks; write the rest
    ck2 = persist.Checkpoint(str(tmp_path / "run"), dict(FP), 250, chunk_rows=100)
    assert ck2.done_chunks() == grid[:2]
    ck2.write_chunk(200, 250, chunk_columns(es, packed64, 200, 250))
    assert ck2.done_chunks() == grid
    for s, t in grid:
        got, want = ck2.read_chunk(s, t), chunk_columns(es, packed64, s, t)
        assert list(got) == list(want)
        assert all(same_array(got[k], want[k]) for k in want)
    rebuilt = np.concatenate([ck2.read_chunk(s, t)["values"] for s, t in grid])
    assert same_array(rebuilt, es.values)
    for k in ("index", "absent", "present"):  # chunk sums combined in chunk order
        sums = np.sum(np.stack([ck2.read_chunk(s, t)[f"pairs.sum.{k}"] for s, t in grid]), axis=0)
        abs_sums = np.sum(np.stack([ck2.read_chunk(s, t)[f"pairs.abs_sum.{k}"] for s, t in grid]), axis=0)
        assert same_array(sums, es.pairs.sums[k]) and same_array(abs_sums, es.pairs.sums["abs_" + k])


@pytest.mark.parametrize("field,value", [("shapcub", "0.3.0"), ("plan", {"method": "hermite(2,2)"}),
                                         ("options", {"adjust": False}), ("background_sha1", "00" * 20),
                                         ("rows_sha1", "11" * 20), ("model", "XGBRegressor")])
def test_checkpoint_mismatch_names_field(field, value, tmp_path):
    persist.Checkpoint(tmp_path / "run", FP, 10, chunk_rows=5)
    with pytest.raises(ValueError) as err:
        persist.Checkpoint(tmp_path / "run", dict(FP, **{field: value}), 10, chunk_rows=5)
    assert str(err.value) == f"checkpoint {tmp_path / 'run'} belongs to another run: {field} differs"


def test_checkpoint_mismatch_rows_chunking_and_fields(tmp_path):
    d = tmp_path / "run"
    persist.Checkpoint(d, FP, 10, chunk_rows=5)
    for kw, name in (({"n_rows": 11}, "n_rows"), ({"chunk_rows": 4}, "chunk_rows")):
        args = dict(fingerprint=FP, n_rows=10, chunk_rows=5) | kw
        with pytest.raises(ValueError, match=f"belongs to another run: {name} differs$"):
            persist.Checkpoint(d, **args)
    with pytest.raises(ValueError, match="extra differs$"):
        persist.Checkpoint(d, dict(FP, extra=1), 10, chunk_rows=5)
    fp = dict(FP)
    del fp["model"]
    with pytest.raises(ValueError, match="model differs$"):
        persist.Checkpoint(d, fp, 10, chunk_rows=5)
    # tuples and lists are the same after JSON
    persist.Checkpoint(d, dict(FP), 10, chunk_rows=5)


def test_checkpoint_tuple_fingerprint_matches_itself(tmp_path):
    fp = dict(FP, options={"categorical": ("a", "b"), "x": float("nan")})
    persist.Checkpoint(tmp_path / "r", fp, 10)
    persist.Checkpoint(tmp_path / "r", fp, 10)


def test_checkpoint_newer_manifest_and_foreign_directory(tmp_path):
    d = tmp_path / "run"
    persist.Checkpoint(d, FP, 10, chunk_rows=5)
    m = json.loads((d / "manifest.json").read_text())
    m.update(format_version=persist.FORMAT_VERSION + 1, shapcub="9.9.0")
    (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match=r"^written by shapcub 9\.9\.0; upgrade to read it$"):
        persist.Checkpoint(d, FP, 10, chunk_rows=5)
    other = tmp_path / "other"
    other.mkdir()
    np.savez(other / "rows_0000000_0000005.npz", a=np.arange(2))
    with pytest.raises(ValueError, match="belongs to another run: manifest differs$"):
        persist.Checkpoint(other, FP, 10, chunk_rows=5)
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "manifest.json").write_text("{not json")
    with pytest.raises(ValueError, match="manifest differs$"):
        persist.Checkpoint(tmp_path / "bad", FP, 10, chunk_rows=5)


def test_checkpoint_write_is_atomic(tmp_path, monkeypatch):
    ck = persist.Checkpoint(tmp_path / "run", FP, 10, chunk_rows=5)
    good = {"values": np.arange(10.0).reshape(5, 2)}
    ck.write_chunk(0, 5, good)

    def boom(f, array, **kw):
        f.write(b"PK\x03\x04 half a zip")
        raise KeyboardInterrupt  # interruption in the middle of the write

    monkeypatch.setattr(persist.np.lib.format, "write_array", boom)
    with pytest.raises(KeyboardInterrupt):
        ck.write_chunk(5, 10, good)
    with pytest.raises(KeyboardInterrupt):
        ck.write_chunk(0, 5, {"values": np.zeros((5, 2))})  # overwrite interrupted
    monkeypatch.undo()
    assert ck.done_chunks() == [(0, 5)]
    assert sorted(os.listdir(tmp_path / "run")) == ["manifest.json", "rows_0000000_0000005.npz"]
    assert same_array(ck.read_chunk(0, 5)["values"], good["values"])

    def fail_replace(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(persist.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        ck.write_chunk(5, 10, good)
    monkeypatch.undo()
    assert ck.done_chunks() == [(0, 5)]
    assert sorted(os.listdir(tmp_path / "run")) == ["manifest.json", "rows_0000000_0000005.npz"]


def test_checkpoint_grid_stray_files_and_bad_columns(tmp_path):
    ck = persist.Checkpoint(tmp_path / "run", FP, 12, chunk_rows=5)
    for s, t in ((1, 6), (0, 4), (10, 15), (12, 12), (-5, 0)):
        with pytest.raises(ValueError, match="not a chunk"):
            ck.write_chunk(s, t, {"a": np.zeros(1)})
    ck.write_chunk(10, 12, {"a": np.zeros(2)})
    np.savez(tmp_path / "run" / "rows_0000003_0000008.npz", a=np.zeros(1))  # off the grid: ignored
    (tmp_path / "run" / "notes.txt").write_text("x")
    assert ck.done_chunks() == [(10, 12)]
    with pytest.raises(ValueError, match="Python objects"):
        ck.write_chunk(0, 5, {"labels": np.array(["a", None], dtype=object)})
    assert ck.done_chunks() == [(10, 12)]
    rec = np.zeros(5, dtype=DIAGNOSTICS_DTYPE)
    rec["gap"] = np.nan
    ck.write_chunk(5, 10, {"diagnostics": rec})
    assert same_array(ck.read_chunk(5, 10)["diagnostics"], rec)


def test_checkpoint_empty_run(tmp_path):
    ck = persist.Checkpoint(tmp_path / "e", FP, 0)
    assert ck.done_chunks() == []
    with pytest.raises(ValueError):
        persist.Checkpoint(tmp_path / "f", FP, 5, chunk_rows=0)


def test_any_array_name_kept_and_pickle_never_written(tmp_path):
    """Np.savez(file, **arrays) swallows an array named 'allow_pickle' (and fails on
    'file'); the writer must keep every name, write plain .npz members and refuse object arrays."""
    ck = persist.Checkpoint(tmp_path / "run", FP, 4, chunk_rows=4)
    cols = {"allow_pickle": np.arange(4.0), "file": np.arange(4, dtype=np.int32), "a.b": np.ones((4, 2))}
    ck.write_chunk(0, 4, cols)
    back = ck.read_chunk(0, 4)
    assert list(back) == list(cols) and all(same_array(back[k], v) for k, v in cols.items())
    with np.load(tmp_path / "run" / "rows_0000000_0000004.npz", allow_pickle=False) as z:
        assert sorted(z.files) == sorted(cols)
    bad = tmp_path / "foreign.npz"
    np.savez(bad, __meta__=np.array("{}"), x=np.array([{"a": 1}], dtype=object))
    with pytest.raises(ValueError):
        persist.load(bad)
