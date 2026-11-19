"""Tests of shapcub.masking (15 'masking'): every value against a brute-force average."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from shapcub import masking
from shapcub._common import FeatureNameError, ModelError, ShapcubNote
from shapcub.games import ImputationGame
from shapcub.masking import Masker


def _linear(d: int):
    w = np.arange(1, d + 1, dtype=float)
    return lambda Z: np.asarray(Z, dtype=float) @ w + np.asarray(Z, dtype=float)[:, 0] * np.asarray(Z, dtype=float)[:, 1]


def _brute(predict, x, bg, coalitions, col_player=None):
    """v(S) by a double loop over coalitions and background rows."""
    out = []
    for s in coalitions:
        cm = s if col_player is None else s[col_player]
        rows = [np.where(cm, x, b) for b in bg]
        out.append(np.mean(predict(np.array(rows))))
    return np.array(out)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return rng.standard_normal((6, 5)), rng.standard_normal((9, 5)), rng.random((40, 5)) < 0.5


# ------------------------------------------------------------------ numpy path
def test_numpy_path_equals_imputation_game(data):
    X, bg, c = data
    f = _linear(5)
    m = Masker(f, X, bg)
    v = m(c)
    assert v.shape == (40, 1) and v.dtype == np.float64
    np.testing.assert_allclose(v[:, 0], ImputationGame(f, X[0], bg)(c), rtol=0, atol=1e-12)
    np.testing.assert_allclose(v[:, 0], _brute(f, X[0], bg, c), rtol=0, atol=1e-12)
    assert m.output_kind == "game" and m.n == 5 and m.feature_names == [f"x{j}" for j in range(5)]
    assert m.n_model_calls == 1 and m.n_predictions == 40 * 9


def test_rows_equal_single_row_evaluations(data):
    X, bg, c = data
    f = _linear(5)
    many = Masker(f, X, bg, max_memory=7 * 9 * 40).rows(c, [0, 3, 5])
    for k, r in enumerate([0, 3, 5]):
        np.testing.assert_allclose(many[k, :, 0], _brute(f, X[r], bg, c), rtol=0, atol=1e-12)


@pytest.mark.parametrize("max_memory", [1, 9 * 40 * 2, 9 * 40 * 7, "1MB", "256MB"])
def test_memory_cap_batches_and_bit_identity(data, max_memory):
    X, bg, c = data
    calls = []

    def f(Z):
        calls.append(len(Z))
        return _linear(5)(Z)

    m = Masker(f, X, bg, max_memory=max_memory)
    assert m.bytes_per_row == 5 * 8
    from shapcub._common import parse_bytes
    k = max(1, parse_bytes(max_memory) // (9 * 40))
    v = m.rows(c, [0, 1, 2])
    assert len(calls) == int(np.ceil(3 * 40 / k)) == m.n_model_calls
    assert max(calls) == min(k, 120) * 9 and all(z % 9 == 0 for z in calls)
    ref = Masker(_linear(5), X, bg, max_memory="1GB").rows(c, [0, 1, 2])
    assert np.array_equal(v, ref)  # bit-identical across max_memory


def test_float32_model_recorded_and_bit_identical():
    rng = np.random.default_rng(3)
    X, bg = rng.standard_normal((2, 7)), rng.standard_normal((23, 7))
    c = rng.random((50, 7)) < 0.5
    f = lambda Z: (np.tanh(Z) @ np.linspace(-1, 1, 7)).astype(np.float32)
    small, big = Masker(f, X, bg, max_memory=23 * 56 * 3), Masker(f, X, bg)
    a, b = small.rows(c, [0, 1]), big.rows(c, [0, 1])
    assert np.array_equal(a, b)
    assert small.output_dtype == np.float32 and a.dtype == np.float64
    expect = [np.mean(f(np.where(s, X[0], bg)), dtype=np.float64) for s in c]
    np.testing.assert_allclose(a[0, :, 0], expect, rtol=1e-15)


# ------------------------------------------------------------------ pandas
@pytest.fixture
def frame():
    pd = pytest.importorskip("pandas")
    return pd.DataFrame({
        "f": [1.5, 2.5, -3.0, 0.25],
        "i": np.array([1, 2, 3, 4], dtype=np.int64),
        "b": [True, False, True, False],
        "c": pd.Categorical(["a", "b", "a", "c"], categories=["c", "b", "a"]),
        "o": pd.Series(["x", "y", "z", "y"], dtype=object),
        "s": pd.Series(["p", "q", "r", "q"], dtype="str"),
        "I": pd.array([1, None, 3, 4], dtype="Int64"),
    })


def test_pandas_block_names_order_dtypes_and_provenance(frame):
    pd = pytest.importorskip("pandas")
    x, bg = frame.iloc[[0]], frame.iloc[1:]
    seen = []

    def model(Z):
        assert isinstance(Z, pd.DataFrame)
        assert list(Z.columns) == list(frame.columns)
        assert all(Z[col].dtype == frame[col].dtype for col in frame.columns)
        assert isinstance(Z.index, pd.RangeIndex)
        seen.append(Z.copy())
        return Z["f"].to_numpy() + Z["i"].to_numpy() + Z["I"].fillna(0).to_numpy(dtype=float)

    rng = np.random.default_rng(1)
    c = rng.random((30, 7)) < 0.5
    m = Masker(model, x, bg)
    v = m(c)
    block = seen[0]
    B = len(bg)
    for u, s in enumerate(c):
        for b in range(B):
            row = block.iloc[u * B + b]
            for j, col in enumerate(frame.columns):
                want = frame[col].iloc[0] if s[j] else bg[col].iloc[b]
                got = row[col]
                assert (pd.isna(want) and pd.isna(got)) or got == want, (u, b, col)
    expect = [np.mean([(x.iloc[0] if s[0] else bg.iloc[b])["f"] + (x.iloc[0] if s[1] else bg.iloc[b])["i"]
                       + (0 if pd.isna(w := (x.iloc[0] if s[6] else bg.iloc[b])["I"]) else w)
                       for b in range(B)]) for s in c]
    np.testing.assert_allclose(v[:, 0], expect, rtol=0, atol=1e-12)
    assert m.bytes_per_row == 8 + 8 + 1 + 16 + 16 + 16 + 8


def test_pandas_alignment_by_name_and_series_x(frame):
    shuffled = frame[list(reversed(frame.columns))]
    order = []
    m = Masker(lambda Z: order.append(list(Z.columns)) or Z["f"].to_numpy(), shuffled.iloc[0], frame.iloc[1:])
    v = m(np.ones((1, 7), bool))
    assert order[0] == list(frame.columns) and m.feature_names == list(frame.columns)
    assert v[0, 0] == 1.5


def test_pandas_column_mismatch_error(frame):
    x = frame.rename(columns={"f": "ff"}).iloc[[0]]
    with pytest.raises(ValueError, match=r"missing from x: 'f' \(did you mean 'ff'\?\); not in the background: 'ff'"):
        Masker(lambda Z: Z["f"].to_numpy(), x, frame)


def test_pandas_category_not_in_dtype(frame):
    x = frame.iloc[[0]].astype({"c": object})
    x.loc[x.index[0], "c"] = "zz"
    with pytest.raises(ValueError, match="column 'c'"):
        Masker(lambda Z: Z["f"].to_numpy(), x, frame)


def test_data_codes_categories(frame):
    pd = pytest.importorskip("pandas")
    x = frame.copy()
    long_a, long_b = "native-country-United-States", "native-country-United-Kingdom"
    x["o"] = pd.Series([long_a, long_b, long_a, None], dtype=object)
    m = Masker(lambda Z: Z["f"].to_numpy(), x, frame)
    names = m.feature_names
    assert m.data.shape == m.codes.shape == (4, 7) and m.codes.dtype == np.int32
    np.testing.assert_array_equal(m.data[:, names.index("f")], frame["f"].to_numpy())
    np.testing.assert_array_equal(m.data[:, names.index("I")], [1, np.nan, 3, 4])
    assert np.isnan(m.data[:, [names.index(k) for k in "bcos"]]).all()
    assert (m.codes[:, [names.index(k) for k in "fiI"]] == -1).all()
    assert m.categories["c"] == ["c", "b", "a"]  # pandas categories in dtype order
    np.testing.assert_array_equal(m.codes[:, names.index("c")], [2, 1, 2, 0])
    assert m.categories["o"] == [long_a, long_b]  # same 12-character prefix, distinct, untruncated
    np.testing.assert_array_equal(m.codes[:, names.index("o")], [0, 1, 0, -1])
    assert m.categories["b"] == ["True", "False"]
    assert m.categorical.tolist() == [False, False, True, True, True, True, False]
    assert m.display_values == ["1.5", "1", "True", "a", long_a, "p", "1"]
    data, codes = m.row_data([2, 0])
    np.testing.assert_array_equal(data, m.data[[2, 0]])
    np.testing.assert_array_equal(codes, m.codes[[2, 0]])
    m2 = Masker(lambda Z: Z["f"].to_numpy(), x, frame, categorical=["i"])
    assert m2.categorical[names.index("i")] and np.isfinite(m2.data[:, names.index("i")]).all()
    np.testing.assert_array_equal(m.background_numeric, frame[["f", "i", "I"]].to_numpy(dtype=float, na_value=np.nan))


def test_groups_pandas(frame):
    rng = np.random.default_rng(2)
    groups = {"num": ["i", "f"], "text": ["o", "s"]}
    seen = []
    m = Masker(lambda Z: seen.append(Z) or Z["f"].to_numpy() * Z["i"].to_numpy(), frame, frame.iloc[1:],
               groups=groups)
    assert m.feature_names == ["num", "b", "c", "text", "I"]
    assert m.is_group.tolist() == [True, False, False, True, False]
    assert m.groups == {"num": ["f", "i"], "text": ["o", "s"]}
    c = rng.random((12, 5)) < 0.5
    fx = frame[["f", "i"]].to_numpy(dtype=float)
    v = m(c)[:, 0]
    expect = _brute(lambda Z: Z[:, 0] * Z[:, 1], fx[0], fx[1:], c, np.array([0, 0]))
    np.testing.assert_allclose(v, expect, rtol=0, atol=1e-12)
    assert np.isnan(m.data[:, 0]).all() and m.categories["num"][0] == "1.5, 1"
    assert m.categories["text"] == ["x, p", "y, q", "z, r"]
    np.testing.assert_array_equal(m.codes[:, 3], [0, 1, 2, 1])
    assert m.feature_values[0] == (1.5, 1) and m.display_values[0] == "1.5, 1"
    assert not m.categorical[0]


def test_groups_numpy_and_errors():
    rng = np.random.default_rng(4)
    X, bg = rng.standard_normal((1, 5)), rng.standard_normal((6, 5))
    f = _linear(5)
    m = Masker(f, X, bg, groups={"g": [3, 1]})
    assert m.feature_names == ["x0", "g", "x2", "x4"]
    c = rng.random((15, 4)) < 0.5
    np.testing.assert_allclose(m(c)[:, 0], _brute(f, X[0], bg, c, np.array([0, 1, 2, 1, 3])), rtol=0, atol=1e-12)
    names, inc, cols = masking.resolve_players(X, bg, groups={"g": ["x3", "x1"]})
    assert names == ["x0", "g", "x2", "x4"] and cols == [f"x{j}" for j in range(5)]
    np.testing.assert_array_equal(inc, [[1, 0, 0, 0, 0], [0, 1, 0, 1, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 1]])
    with pytest.raises(ValueError, match="appears in group"):
        masking.resolve_players(X, bg, groups={"g": [1, 2], "h": [2]})
    with pytest.raises(FeatureNameError, match="did you mean 'x3'"):
        masking.resolve_players(X, bg, groups={"g": ["x33"]})
    with pytest.raises(ValueError, match="duplicate feature names"):
        masking.resolve_players(X, bg, feature_names=["a", "a", "b", "c", "d"])
    names, _, cols = masking.resolve_players(X, None, feature_names=list("abcde"))
    assert names == cols == list("abcde")


# ------------------------------------------------------------------ outputs
class _Clf:
    """Stub classifier: softmax of a fixed linear map; float64 or float32 output."""

    def __init__(self, classes, dtype=np.float64):
        self.classes_ = np.array(classes)
        self.W = np.linspace(-1, 1, 3 * len(classes)).reshape(3, len(classes))
        self.dtype = dtype

    def predict_proba(self, Z):
        s = np.asarray(Z, float) @ self.W
        e = np.exp(s - s.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True)).astype(self.dtype)

    def predict(self, Z):
        return self.classes_[self.predict_proba(Z).argmax(1)]


@pytest.fixture
def xb():
    rng = np.random.default_rng(5)
    return rng.standard_normal((2, 3)), rng.standard_normal((8, 3)), rng.random((10, 3)) < 0.5


def test_binary_proba_explains_column_one(xb):
    X, bg, c = xb
    clf = _Clf(["<=50K", ">50K"])
    m = Masker(clf, X, bg)
    assert m.output_kind == "probability" and m.target_label == ">50K"
    assert m.output_name == "predict_proba[:, 1] (class '>50K')"
    np.testing.assert_allclose(m(c)[:, 0], _brute(lambda Z: clf.predict_proba(Z)[:, 1], X[0], bg, c), rtol=0, atol=1e-14)


def test_multiclass_needs_target(xb):
    X, bg, c = xb
    clf = _Clf(["setosa", "versicolor", "virginica"])
    with pytest.raises(ValueError) as e:
        Masker(clf, X, bg)
    assert str(e.value) == ("the model returns 3 classes ['setosa', 'versicolor', 'virginica']; choose one with "
                            "target='setosa' (a class label) or target='all' (one explanation per class)")
    m = Masker(clf, X, bg, target="all")
    v = m(c)
    assert v.shape == (10, 3) and m.output_labels == ["setosa", "versicolor", "virginica"]
    for k in range(3):
        np.testing.assert_allclose(v[:, k], _brute(lambda Z: clf.predict_proba(Z)[:, k], X[0], bg, c), rtol=0, atol=1e-14)
    for target, k in (("versicolor", 1), (2, 2)):
        mk = Masker(clf, X, bg, target=target)
        np.testing.assert_array_equal(mk(c)[:, 0], v[:, k])
    assert mk.target_label == "virginica" and mk.output_name == "predict_proba[:, 2] (class 'virginica')"
    with pytest.raises(ValueError, match="not a class label"):
        Masker(clf, X, bg, target="rose")


def test_log_odds(xb):
    X, bg, c = xb
    for classes in (["no", "yes"], ["a", "b", "c", "d"]):
        clf = _Clf(classes)
        target = None if len(classes) == 2 else "c"
        m = Masker(clf, X, bg, output="log_odds", target=target)
        k = 1 if len(classes) == 2 else 2

        def lo(Z):
            p = np.clip(clf.predict_proba(Z), 1e-12, 1 - 1e-12)
            if len(classes) == 2:
                return np.log(p[:, k] / (1 - p[:, k]))
            return np.log(p[:, k]) - np.log(p).mean(1)

        assert m.output_kind == "log_odds"
        np.testing.assert_allclose(m(c)[:, 0], _brute(lo, X[0], bg, c), rtol=0, atol=1e-13)


def test_single_output_target_and_other_outputs(xb):
    X, bg, c = xb

    class Reg:
        def predict(self, Z):
            return np.asarray(Z) @ [1.0, 2.0, 3.0]

        def decision_function(self, Z):
            return np.asarray(Z) @ [3.0, 2.0, 1.0]

    m = Masker(Reg(), X, bg)
    assert m.output_kind == "prediction" and m.output_name == "predict"
    np.testing.assert_allclose(m(c)[:, 0], _brute(Reg().predict, X[0], bg, c), rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="single output column"):
        Masker(Reg(), X, bg, target=0)(c)
    mm = Masker(Reg(), X, bg, output="margin")
    assert mm.output_kind == "margin"
    np.testing.assert_allclose(mm(c)[:, 0], _brute(Reg().decision_function, X[0], bg, c), rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="unknown output"):
        Masker(Reg(), X, bg, output="probability")
    with pytest.raises(TypeError, match="predict_proba"):
        Masker(Reg(), X, bg, output="proba")
    with pytest.raises(TypeError, match="neither callable"):
        Masker(object(), X, bg)
    two = Masker(lambda Z: np.stack([Z[:, 0], Z[:, 1]], 1), X, bg)
    with pytest.raises(ValueError, match="2 output columns"):
        two(c)
    np.testing.assert_array_equal(Masker(lambda Z: np.stack([Z[:, 0], Z[:, 1]], 1), X, bg, target=1)(c)[:, 0],
                                  Masker(lambda Z: Z[:, 1], X, bg)(c)[:, 0])


def test_bad_outputs(xb):
    X, bg, c = xb
    with pytest.raises(ValueError, match="NaN or infinite"):
        Masker(lambda Z: np.full(len(Z), np.nan), X, bg)(c)
    with pytest.raises(ValueError, match="expected 80 rows"):
        Masker(lambda Z: np.zeros(3), X, bg)(c)


def test_model_error_text_and_chaining(xb):
    X, bg, c = xb

    def broken(Z):
        raise KeyError("feature mismatch")

    with pytest.raises(ModelError) as e:
        Masker(broken, X, bg)(c)
    assert str(e.value) == ("the model raised on 80 masked rows built from x and the background "
                            "(columns 3 float64); call it on background.head() to check")
    assert isinstance(e.value.__cause__, KeyError) and isinstance(e.value, RuntimeError)


def test_never_calls_model_at_construction(xb):
    X, bg, _ = xb
    calls = []
    clf = _Clf(["a", "b"])
    clf.predict_proba = lambda Z: calls.append(1)
    Masker(clf, X, bg)
    Masker(lambda Z: calls.append(1), X, bg)
    assert calls == []


# ------------------------------------------------------------------ background
def test_one_row_background(xb):
    X, bg, c = xb
    f = _linear(3)
    for one in (bg[0], bg[:1], list(bg[0])):
        m = Masker(f, X, one)
        assert m.background_rows == 1
        np.testing.assert_allclose(m(c)[:, 0], f(np.where(c, X[0], bg[0])), rtol=0, atol=1e-13)


def test_one_row_series_background(frame):
    m = Masker(lambda Z: Z["f"].to_numpy() * 2, frame.iloc[[0]], frame.iloc[2])
    assert m.background_rows == 1
    assert m(np.zeros((1, 7), bool))[0, 0] == -6.0


def test_grand_spread(xb):
    X, bg, c = xb
    m = Masker(_linear(3), X, bg)
    m(c[~c.all(axis=1)])
    assert m.grand_spread is None  # full coalition not among c
    m(np.ones((1, 3), bool))
    assert m.grand_spread.tolist() == [0.0]
    rng = np.random.default_rng(0)
    noisy = Masker(lambda Z: Z[:, 0] + rng.standard_normal(len(Z)), X, bg)
    noisy(np.ones((2, 3), bool))
    assert noisy.grand_spread[0] > 0


def test_background_none():
    rng = np.random.default_rng(6)
    X = rng.standard_normal((250, 4))
    with pytest.warns(ShapcubNote, match=r"^background: 100 rows sampled from the 250 rows being explained "
                                         r"\(pass background= to choose the reference\)$"):
        m = Masker(_linear(4), X, None)
    idx = np.sort(np.random.default_rng(0).choice(250, 100, replace=False))
    assert m.background_rows == 100 and m.background_rows_given == 250 and m.n_rows == 250
    v = m(np.zeros((1, 4), bool))
    assert np.isclose(v[0, 0], _linear(4)(X[idx]).mean(), atol=1e-12)
    np.testing.assert_array_equal(masking.default_background(X, 100, None), X[idx])
    np.testing.assert_array_equal(masking.default_background(X, 100, 3),
                                  X[np.sort(np.random.default_rng(3).choice(250, 100, replace=False))])
    assert masking.default_background(X, None, None) is not None and len(masking.default_background(X, 300, 0)) == 250
    with pytest.raises(ValueError) as e:
        Masker(_linear(4), X[0], None)
    assert str(e.value) == ("a reference set is needed: pass background=<rows of the training data>, for example "
                            "background=X_train; at most 100 rows are used (max_background)")


def test_max_background_subsample_silent():
    rng = np.random.default_rng(7)
    X, bg = rng.standard_normal((1, 3)), rng.standard_normal((150, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = Masker(_linear(3), X, bg, max_background=40, seed=5)
    idx = np.sort(np.random.default_rng(5).choice(150, 40, replace=False))
    assert m.background_rows == 40 and m.background_rows_given == 150
    assert np.isclose(m(np.zeros((1, 3), bool))[0, 0], _linear(3)(bg[idx]).mean(), atol=1e-12)
    assert Masker(_linear(3), X, bg, max_background=None).background_rows == 150


def test_empty_and_zero_columns():
    with pytest.raises(ValueError, match="background is empty"):
        Masker(_linear(3), np.zeros(3), np.zeros((0, 3)))
    with pytest.raises(ValueError, match="n = 0"):
        Masker(lambda Z: np.zeros(len(Z)), np.zeros((1, 0)), np.zeros((2, 0)))


def test_background_sha1_deterministic(xb, frame):
    X, bg, _ = xb
    a, b = Masker(_linear(3), X, bg), Masker(_linear(3), X, bg.copy())
    assert a.background_sha1 == b.background_sha1 and len(a.background_sha1) == 40
    assert Masker(_linear(3), X, bg + 1).background_sha1 != a.background_sha1
    f = lambda Z: Z["f"].to_numpy()
    assert Masker(f, frame, frame).background_sha1 == Masker(f, frame, frame.copy()).background_sha1


# ------------------------------------------------------------------ names
def test_model_names_and_tree_heuristic():
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def my_model(Z):
        return Z[:, 0]

    assert masking.model_name(my_model) == "my_model"
    assert masking.model_name(make_pipeline(StandardScaler(), LogisticRegression())) == "Pipeline(LogisticRegression)"
    assert masking.model_name(RandomForestRegressor()) == "RandomForestRegressor"
    assert masking.is_tree_model(RandomForestRegressor())
    assert masking.is_tree_model(make_pipeline(StandardScaler(), RandomForestRegressor()))
    assert not masking.is_tree_model(LogisticRegression()) and not masking.is_tree_model(my_model)
    X = np.random.default_rng(0).standard_normal((30, 3))
    y = (X[:, 0] > 0).astype(int)
    pipe = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    m = Masker(pipe, X[:1], X[1:])
    assert m.model_name == "Pipeline(LogisticRegression)" and m.output_kind == "probability"
    assert m.output_name == "predict_proba[:, 1] (class '1')" and m.target_label == "1"
    c = np.random.default_rng(1).random((5, 3)) < 0.5
    np.testing.assert_allclose(m(c)[:, 0], _brute(lambda Z: pipe.predict_proba(Z)[:, 1], X[0], X[1:], c), rtol=0, atol=1e-14)


def test_bytes_per_row_session4():
    pd = pytest.importorskip("pandas")
    cols = {f"n{j}": np.arange(3, dtype=np.int64) for j in range(6)}
    cols.update({f"c{j}": pd.Categorical(["a", "b", "a"]) for j in range(8)})
    df = pd.DataFrame(cols)
    m = Masker(lambda Z: np.zeros(len(Z)), df, df, max_memory="256MB", max_background=100)
    assert m.bytes_per_row == 176
    assert m._per_call == 256_000_000 // (3 * 176)
    assert m.categories["c0"] == ["a", "b"]


def test_mixed_frame_with_datetime_group_and_unused_column_equals_naive_loop():
    """Every masked cell and value against a row-by-row loop on a frame with float32, int32,
    bool, category, pandas str, object, Int64 with NA, datetime, a group and a column the model ignores."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(5)
    N = 7
    df = pd.DataFrame({
        "num": rng.standard_normal(N), "i32": rng.integers(0, 5, N).astype(np.int32), "boo": rng.random(N) < .5,
        "cat": pd.Categorical(rng.choice(["lo", "mid", "hi"], N), categories=["lo", "mid", "hi"]),
        "s": pd.Series(rng.choice(["aa", "bb", "cc"], N), dtype="str"),
        "obj": pd.Series(rng.choice(["u", "v"], N), dtype=object),
        "I64": pd.array(list(rng.integers(0, 3, N - 1)) + [None], dtype="Int64"),
        "dt": pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 100, N), unit="D"),
        "unused": rng.standard_normal(N), "f32": rng.standard_normal(N).astype(np.float32)})
    catmap, smap = {"lo": 0.1, "mid": 1.3, "hi": -2.0}, {"aa": 0.7, "bb": -0.4, "cc": 2.2}

    def score(r):
        v = r["num"] * 1.7 + r["i32"] * 0.3 + (1.1 if r["boo"] else -0.2) + catmap[r["cat"]] + smap[r["s"]]
        v += (0.5 if r["obj"] == "u" else 0.0) + (0.0 if pd.isna(r["I64"]) else r["I64"] * 0.9)
        v += (r["dt"] - pd.Timestamp("2020-01-01")).days * 0.01 + float(r["f32"]) * 0.2
        return v + r["num"] * catmap[r["cat"]] * smap[r["s"]]

    def model(Z):
        assert list(Z.columns) == list(df.columns)
        assert all(Z[c].dtype == df[c].dtype for c in df.columns)
        return np.array([score(Z.iloc[k]) for k in range(len(Z))])

    x, bg = df.iloc[0], df.iloc[1:]
    m = Masker(model, x, bg, groups={"grp": ["obj", "I64"]}, max_memory=300)
    assert m.feature_names == ["num", "i32", "boo", "cat", "s", "grp", "dt", "unused", "f32"]
    assert m.bytes_per_row == 8 + 4 + 1 + 16 + 16 + 16 + 8 + 8 + 8 + 4
    c = rng.random((25, m.n)) < 0.5
    v = m(c)[:, 0]
    assert m.n_model_calls == 25  # 300 bytes allow one coalition (6 rows of 89 bytes) per call
    naive = []
    for s in c:
        rows = []
        for b in range(len(bg)):
            r = bg.iloc[b].copy()
            for j, col in enumerate(df.columns):
                if s[m._col_player[j]]:
                    r[col] = x[col]
            rows.append(score(r))
        naive.append(np.mean(rows))
    np.testing.assert_allclose(v, naive, rtol=0, atol=1e-12)
    i_dt = m.feature_names.index("dt")
    assert np.isnan(m.data[:, i_dt]).all() and m.categorical[i_dt] and m.codes[0, i_dt] == 0


def test_numeric_display_strings_not_built_for_every_cell(monkeypatch):
    """Data and codes need no display string for numeric players; building one per
    cell made Masker construction take ~10 s at N = 20,000, n = 512 (only row 0 and groups need them)."""
    calls = []
    real = masking.fmt_sig
    monkeypatch.setattr(masking, "fmt_sig", lambda *a, **k: calls.append(1) or real(*a, **k))
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 12))
    m = Masker(lambda Z: Z.sum(1), X, X[:10])
    assert len(calls) <= 12 and m.display_values[3] == real(X[0, 3], 3)
    calls.clear()
    g = Masker(lambda Z: Z.sum(1), X, X[:10], groups={"g": [0, 1]})
    assert len(calls) <= 2 * 300 + 12 and g.categories["g"][0] == f"{real(X[0, 0], 3)}, {real(X[0, 1], 3)}"


# ------------------------------------------------------------------ log-odds rounding
class _Proba:
    """Binary classifier stub: predict_proba from a fixed function of the first column."""

    classes_ = np.array([0, 1])

    def __init__(self, p_of, decision=None):
        self._p, self._d = p_of, decision
        if decision is not None:
            self.decision_function = lambda X: self._d(np.asarray(X, dtype=float))

    def predict_proba(self, X):
        p = self._p(np.asarray(X, dtype=float))
        return np.column_stack([1.0 - p, p])


def _logit_data(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(200, 6))
    y = (X @ np.array([3.0, -2.0, 1.5, 0.0, 2.5, -1.0]) + 0.3 * rng.normal(size=200) > 0).astype(int)
    return X, y


def test_log_odds_uses_an_agreeing_decision_function():
    sk = pytest.importorskip("sklearn.linear_model")
    X, y = _logit_data()
    m = sk.LogisticRegression(C=100.0).fit(X, y)
    mk = Masker(m, X[:1], X[:30], output="log_odds")
    c = np.random.default_rng(0).random((20, 6)) < 0.5
    v = mk(c)
    assert mk._log_odds_source == "decision_function"
    blocks = [np.where(s, X[0], X[:30]) for s in c]
    ref = np.array([m.decision_function(b).mean() for b in blocks])
    np.testing.assert_allclose(v[:, 0], ref, rtol=0, atol=1e-13)
    assert mk.n_model_calls == 1 and mk._max_scale is not None
    assert "log-odds" in mk.output_name


def test_log_odds_disagreeing_decision_function_is_not_used():
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731
    m = _Proba(lambda X: sig(X[:, 0]), decision=lambda X: 2.0 * X[:, 0] + 1.0)   # Platt-like: not the log-odds
    X = np.random.default_rng(1).normal(size=(10, 3))
    mk = Masker(m, X[:1], X, output="log_odds")
    v = mk(np.array([[True, False, False], [False, False, False]]))
    assert mk._log_odds_source == "predict_proba"
    np.testing.assert_allclose(v[0, 0], np.mean(np.where(True, X[0, 0], X[:, 0])), rtol=1e-9)
    # rounding scale 1 / min(p, 1 - p) of the predictions carried to the store
    p = sig(X[:, 0])
    assert mk._max_scale[0] >= float(np.max(1.0 / np.minimum(p, 1.0 - p))) * (1 - 1e-12)


@pytest.mark.parametrize("p", [1e-17, 0.0, 1.0, 1.0 - 1e-17])
def test_log_odds_at_probabilities_zero_and_one_are_finite_with_a_note(p):
    m = _Proba(lambda X: np.where(X[:, 0] > 0, p, 0.5))
    X = np.abs(np.random.default_rng(2).normal(size=(5, 2))) + 0.1        # every row has p
    mk = Masker(m, X[:1], X, output="log_odds")
    with pytest.warns(ShapcubNote, match="clipped"):
        v = mk(np.array([[True, True], [False, False]]))
    assert np.isfinite(v).all()
    assert abs(v[0, 0]) == pytest.approx(np.log((1 - masking.PROBABILITY_CLIP) / masking.PROBABILITY_CLIP), rel=1e-6)


def test_log_odds_moderate_probabilities_give_no_clipping_note():
    m = _Proba(lambda X: np.full(len(X), 0.3))
    X = np.random.default_rng(3).normal(size=(5, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ShapcubNote)
        v = Masker(m, X[:1], X, output="log_odds")(np.array([[True, True]]))
    assert v[0, 0] == pytest.approx(np.log(0.3 / 0.7), rel=1e-12)


class _NoDecision:
    """A classifier seen through predict_proba only (decision_function hidden)."""

    def __init__(self, m):
        self.m, self.classes_ = m, m.classes_

    def predict_proba(self, X):
        return self.m.predict_proba(X)


def _warned_rows(model, X, rows):
    import shapcub
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = shapcub.Explainer(model, X[:30], output="log_odds", method="hybrid")(X[100:100 + rows], progress=False)
    return es.verdict.n_warned


@pytest.mark.parametrize("seed", [0, 3])
def test_log_odds_of_additive_classifiers_do_not_warn(seed):
    """An additive model in log-odds is in every rule's class: no check may fire on a logistic
    regression (the floors account for the cancellation in log(p / (1 - p)))."""
    lm = pytest.importorskip("sklearn.linear_model")
    ens = pytest.importorskip("sklearn.ensemble")
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(400, 10))
    y = (X @ rng.normal(size=10) + 0.5 * rng.normal(size=400) > 0).astype(int)
    lr = lm.LogisticRegression().fit(X, y)
    stumps = ens.HistGradientBoostingClassifier(max_depth=1, max_iter=50, random_state=0).fit(X, y)
    assert _warned_rows(lr, X, 40) == 0
    assert _warned_rows(_NoDecision(lr), X, 40) == 0          # predict_proba path: floors carry 1/min(p, 1-p)
    assert _warned_rows(stumps, X, 40) == 0
    deep = ens.HistGradientBoostingClassifier(max_depth=6, max_iter=50, random_state=0).fit(X, y)
    assert _warned_rows(deep, X, 20) == 20                    # interactions are still detected


@pytest.mark.slow
def test_log_odds_of_additive_classifiers_do_not_warn_500_rows():
    lm = pytest.importorskip("sklearn.linear_model")
    ens = pytest.importorskip("sklearn.ensemble")
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(400, 10))
        y = (X @ rng.normal(size=10) + 0.5 * rng.normal(size=400) > 0).astype(int)
        for m in (lm.LogisticRegression().fit(X, y),
                  ens.HistGradientBoostingClassifier(max_depth=1, max_iter=50, random_state=0).fit(X, y)):
            assert _warned_rows(m, X, 100) == 0
            assert _warned_rows(_NoDecision(m), X, 100) == 0
