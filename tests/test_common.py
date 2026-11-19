"""Tests of shapcub._common (test plan 15, package _common)."""
import itertools
import json
import math

import numpy as np
import pytest

from shapcub import _common as C


# ------------------------------------------------------------------ formatting
@pytest.mark.parametrize("x, kw, expected", [
    (0.0298, {}, "0.030"),
    (1.0, {}, "1.0"),
    (-0.997, {"signed": True}, "−1.0"),
    (2.0, {"signed": True}, "+2.0"),
    (20.0, {}, "20"),
    (100.0, {}, "100"),
    (3.1e-14, {}, "3.1e-14"),
    (0.0041, {"signed": True}, "+0.0041"),
    (-1e-17, {"signed": True}, "0"),
    (0.0, {"signed": True}, "0"),
    (-0.0, {}, "0"),
    (-0.2159, {}, "−0.22"),
    (-0.2159, {"signed": True}, "−0.22"),
    (0.0068, {"signed": True}, "+0.0068"),
    (5.3e-15, {}, "5.3e-15"),
    (0.0161, {"digits": 3}, "0.0161"),
    (0.232, {"digits": 3}, "0.232"),
    (99.96, {}, "100"),
    (12345.6, {}, "12000"),
    (1.2e5, {}, "1.2e5"),
    (-4.5e-7, {}, "−4.5e-7"),
    (1.5, {"digits": 3}, "1.50"),
    (2.0, {"digits": 3}, "2.00"),
    (1e-4, {}, "0.00010"),
    (55.000000001, {}, "55"),
])
def test_fmt_sig_cases(x, kw, expected):
    assert C.fmt_sig(x, **kw) == expected


@pytest.mark.parametrize("x, kw, expected", [
    (9.0, {}, "9"), (43, {}, "43"), (143000.0, {}, "1.43e5"), (0.0, {}, "0"), (-0.0, {}, "0"),
    (2.25, {}, "2.25"), (1.5, {}, "1.5"), (0.8, {}, "0.8"), (-3.0, {}, "−3"), (0.0298, {}, "0.0298"), (1e-20, {}, "0"),
])
def test_fmt_value_cases(x, kw, expected):
    """Values from the data keep the integer rule: 'education (years) = 9', not '9.00'."""
    assert C.fmt_value(x, **kw) == expected


def test_fmt_sig_keeps_digits_where_fmt_value_drops_them():
    """−0.997 next to −0.56 prints '−1.0', not '−1': a contribution keeps its 2 significant digits."""
    assert C.fmt_sig(-0.997, 2, signed=True) == "−1.0" and C.fmt_value(-0.997, 2) == "−1"
    assert C.fmt_sig(2.0, 2, signed=True) == "+2.0" and C.fmt_value(2.0, 2, signed=True) == "+2"
    for x in (20.0, 100.0, 0.0):
        assert C.fmt_sig(x) == C.fmt_value(x, 2)


def test_fmt_sig_never_signed_zero_and_nonfinite():
    for x in (0.0, -0.0, 1e-30, -1e-30):
        for s in (False, True):
            assert C.fmt_sig(x, signed=s) == "0"
    assert C.fmt_sig(float("nan")) == "nan"
    assert C.fmt_sig(float("inf"), signed=True) == "+inf"
    assert C.fmt_sig(float("-inf")) == "−inf"


def test_fmt_sig_round_trips_to_two_significant_digits():
    rng = np.random.default_rng(0)
    for x in rng.standard_normal(500) * 10.0 ** rng.integers(-8, 8, 500):
        s = C.fmt_sig(x, 2).replace("−", "-")
        assert math.isclose(float(s), float(f"{x:.1e}"), rel_tol=1e-12)


@pytest.mark.parametrize("x, kw, expected", [
    (-0.13554, {}, "−0.1355"),
    (0.1088, {}, "+0.1088"),
    (0.0, {}, "+0.0000"),
    (-0.00001, {}, "+0.0000"),
    (0.00004, {}, "+0.0000"),
    (0.5, {"signed": False}, "0.5000"),
    (-2.5, {"decimals": 2, "signed": False}, "−2.50"),
])
def test_fmt_fixed(x, kw, expected):
    assert C.fmt_fixed(x, **kw) == expected


def test_fmt_pct_int_bytes():
    assert C.fmt_pct(0.0116) == "1.2%"
    assert C.fmt_pct(0.55) == "55%"
    assert C.fmt_pct(0.16) == "16%"
    assert C.fmt_int(16384) == "16,384"
    assert C.fmt_int(1_638_400) == "1,638,400"
    assert C.fmt_bytes(2_107_096) == "2.1 MB"
    assert C.fmt_bytes(2_100_000) == "2.1 MB"
    assert C.fmt_bytes(59_400_000) == "59 MB"
    assert C.fmt_bytes(1_500_000_000) == "1.5 GB"
    assert C.fmt_bytes(512) == "512 bytes"


@pytest.mark.parametrize("s, expected", [
    ("256MB", 256_000_000), ("1GB", 10 ** 9), ("512KB", 512_000), ("512kb", 512_000),
    ("1MiB", 2 ** 20), ("2 GiB", 2 ** 31), ("100", 100), ("100B", 100), ("1.5MB", 1_500_000),
    (4096, 4096), (np.int64(7), 7),
])
def test_parse_bytes(s, expected):
    assert C.parse_bytes(s) == expected


def test_parse_bytes_errors():
    for bad in ("256 megabytes", "MB", "-5MB", ""):
        with pytest.raises(ValueError):
            C.parse_bytes(bad)
    with pytest.raises(ValueError):
        C.parse_bytes(-1)
    for bad in (True, 1.5, None):
        with pytest.raises(TypeError):
            C.parse_bytes(bad)
    assert C.parse_bytes(C.DEFAULTS["MAX_RESULT_MEMORY"]) == 512_000_000


def test_word_count_and_truncate():
    assert C.word_count("a  b\nc ") == 3
    assert C.word_count("") == 0
    assert C.truncate_words("a b c", 3) == "a b c"
    assert C.truncate_words("one two three four", 3) == "one two three…"
    assert C.truncate_words("predict_proba[:, 1] (class '>50K')", 4) == "predict_proba[:, 1] (class '>50K')"


# ------------------------------------------------------------------ wording rule
ALLOWED = [
    "exact for every model",
    "hybrid rule, exact if interaction order <= 4 · 466 coalitions",
    "exact if no group of 5 or more interacts",
    "exact when    no group of 4 or more features interacts",
    "No warning: all 16,384 coalitions were evaluated, so the values are exact up to rounding.",
    "outside the exactness class of the hybrid rule",
    "This does not prove the values exact.",
    'Remedy: goal="exact" (16,384 coalitions, 327,680 predictions; exact for every model).',
    "guarantees: alone, pairs exact for every\n    model; value and 3+ groups approximate",  # wrapped line
    "exact if interaction\n                order <= 3",
    "EXACT FOR EVERY MODEL",
    C.G_ALL, C.G_RANDOM, C.G_EST, C.G_ROWS, C.G_ORDER(4),
]
FORBIDDEN = [
    "the values are exact",
    "exactly additive",
    "Exactness: high",
    "exact if interaction order is small",
    "exact for most models",
    "values exact up to 2 digits",
    "goal='exact'",
]


@pytest.mark.parametrize("s", ALLOWED)
def test_wording_allowed(s):
    assert C.wording_violations(s) == []


@pytest.mark.parametrize("s", FORBIDDEN)
def test_wording_forbidden(s):
    assert len(C.wording_violations(s)) == 1


def test_wording_counts_each_occurrence_and_causal_only_in_texts():
    s = "exact for every model, but the rest is exact and exactly so"
    assert len(C.wording_violations(s)) == 2
    t = "Age drives the prediction; this leads to a higher value, due to sex. Makes sense."
    assert C.wording_violations(t) == []
    assert len(C.wording_violations(t, text=True)) == 4
    assert C.wording_violations("The derivative is large; drivers matter.", text=True) == []


def test_guarantee_words_pass_the_rule():
    for m, p in [("hybrid", {}), ("hermite(2,1)", {"a": 2, "b": 1}), ("enumeration", {}),
                 ("permutation", {}), ("trivial", {})]:
        g = C.guarantee_for(m, p)
        assert C.wording_violations(g.label) == []
        assert C.wording_violations(g.words, text=True) == []
    for k in range(1, 10):
        assert C.wording_violations(C.exact_when(k)) == []


# ------------------------------------------------------------------ method vocabulary
@pytest.mark.parametrize("s, method, params", [
    ("hybrid", "hybrid", {}), ("HYBRID", "hybrid", {}), (" Enumeration ", "enumeration", {}),
    ("permutation", "permutation", {}), ("H(2,1)", "hermite(2,1)", {"a": 2, "b": 1}),
    ("h(1, 3)", "hermite(1,3)", {"a": 1, "b": 3}), ("hermite(2,2)", "hermite(2,2)", {"a": 2, "b": 2}),
    ("Hermite( 3 ,1 )", "hermite(3,1)", {"a": 3, "b": 1}),
])
def test_parse_method(s, method, params):
    assert C.parse_method(s) == (method, params)


@pytest.mark.parametrize("s", ["H(0,1)", "H(2,0)", "hermite(2)", "hybird", "auto", "trivial", "simpson", ""])
def test_parse_method_errors(s):
    with pytest.raises(ValueError):
        C.parse_method(s)
    with pytest.raises(TypeError):
        C.parse_method(3)


def test_parse_method_suggests():
    with pytest.raises(ValueError, match="did you mean 'hybrid'"):
        C.parse_method("hybird")


def test_rule_words_and_class_order():
    assert C.rule_words("hermite(2,1)", {"a": 2, "b": 1}, "plan") == "end-layer rule H(2,1)"
    assert C.rule_words("hermite(2,1)", {}, "short") == "H(2,1)"
    assert C.rule_words("hybrid", {}, "sentence") == "the hybrid rule"
    assert C.rule_words("hybrid", {}, "plan") == "hybrid rule"
    assert C.rule_words("enumeration", {}, "plan") == "all coalitions"
    for m in ("hybrid", "enumeration", "permutation", "trivial", "hermite(1,2)"):
        for form in ("plan", "short", "sentence"):
            assert C.wording_violations(C.rule_words(m, {}, form), text=True) == []
    with pytest.raises(ValueError):
        C.rule_words("hybrid", {}, "long")
    assert C.class_order("hybrid", {}) == 4
    assert C.class_order("hermite(2,1)", {"a": 2, "b": 1}) == 3
    assert C.class_order("hermite(3,2)", {}) == 5
    assert C.class_order("permutation", {"n_pairs": 4}) == 2
    assert C.class_order("enumeration", {}) is None
    assert C.class_order("trivial", {}) is None
    with pytest.raises(ValueError):
        C.class_order("magic", {})


def test_guarantee_for():
    g = C.guarantee_for("hybrid", {})
    assert (g.kind, g.order, g.label) == ("order", 4, "exact if interaction order <= 4")
    g = C.guarantee_for("hermite(2,1)", {"a": 2, "b": 1})
    assert (g.kind, g.order, g.label) == ("order", 3, C.G_ORDER(3))
    assert "no group of 4 or more features interacts" in g.words
    g = C.guarantee_for("enumeration", {})
    assert (g.kind, g.order, g.label) == ("all", None, C.G_ALL)
    g = C.guarantee_for("trivial", {})
    assert (g.kind, g.label) == ("all", C.G_ALL)
    g = C.guarantee_for("permutation", {})
    assert (g.kind, g.order, g.label) == ("random", 2, C.G_RANDOM)
    assert C.exact_when(4) == "no group of 5 or more features interacts"


def test_labels_frozen():
    assert C.G_ALL == "exact for every model"
    assert C.G_ORDER(3) == "exact if interaction order <= 3"
    assert C.G_RANDOM == "random estimate; exact if interaction order <= 2"
    assert C.G_EST == "estimate, no guarantee"
    assert C.G_ROWS == "interval over rows (sampling of the data set, not estimation error)"


# ------------------------------------------------------------------ output words
def test_output_words_table():
    w = C.output_words("probability", "predict_proba", ">50K")
    assert w == C.OutputWords("predicted probability of class '>50K'", "probability",
                              "predicted probability of >50K", "probability, 0 to 1")
    w = C.output_words("log_odds", "x", ">50K")
    assert w == C.OutputWords("log-odds of class '>50K'", "log-odds", "log-odds of >50K", "log-odds, natural log")
    w = C.output_words("margin", "x", "yes")
    assert w == C.OutputWords("raw score (margin) of class 'yes'", "raw score", "raw score of yes", "model's raw score")
    w = C.output_words("margin", "x")
    assert w == C.OutputWords("raw score (margin)", "raw score", "raw score", "model's raw score")
    assert C.output_words("prediction", "predict").units == "units of the target"
    w = C.output_words("prediction", "predict", units="USD")
    assert w == C.OutputWords("prediction", "prediction", "prediction", "USD")
    w = C.output_words("game", "my game value")
    assert w == C.OutputWords("my game value", "output", "my game value", "game units")


def test_output_words_truncation_and_class_from_name():
    w = C.output_words("probability", "p", "very long class label here")
    assert w.label == "predicted probability of class 'very long class label here'"
    assert w.text == "predicted probability of very long class…"
    w = C.output_words("game", "one two three four five")
    assert w.label == "one two three four five"
    assert w.text == "one two three four…"
    # worked example: explain_game has no target; the class is read from the output name.
    w = C.output_words("probability", "predict_proba[:, 1] (class '>50K')")
    assert w.label == "predicted probability of class '>50K'"
    assert w.text == "predicted probability of >50K"
    assert C.output_words("probability", "proba", 1).label == "predicted probability of class '1'"
    with pytest.raises(ValueError):
        C.output_words("odds", "x")


def test_output_words_plain_callable_without_a_meaningful_name():
    """A function without a meaningful name (f, a lambda, a partial) is called "model output", so a
    text never reads "the f averaged 0.13"."""
    for name in ("f", "g", "<lambda>", "lambda", "partial", "functools.partial(<function f at 0x1>, a=2)", ""):
        w = C.output_words("game", name)
        assert (w.label, w.text) == ("model output", "model output"), name
    assert C.output_words("game", "f[:, 1]").label == "model output[:, 1]"
    assert C.output_words("game", "score_fn").text == "score_fn"
    assert C.output_words("game", "game").text == "game"


# ------------------------------------------------------------------ fmt_levels (levels printed together)
@pytest.mark.parametrize("values, diff, expected", [
    ([11401.3, 11222.0], None, ["11,400", "11,220"]),             # "11000 against 11000"
    ([0.0161, 0.2320], None, ["0.0161", "0.2320"]),
    ([-1.6, -1.99], None, ["−1.60", "−1.99"]),                   # "-1.99" in the title, "(-2)" below
    ([-1.99], None, ["−1.99"]),
    ([3.2, 0.0], None, ["3.20", "0.00"]),
    ([0.5, 0.5], None, ["0.500", "0.500"]),
    ([12345.6, 12345.9], None, ["12,345.60", "12,345.90"]),
    ([1.05, 1.15], None, ["1.050", "1.150"]),                    # difference 0.10: one more decimal
    ([9999.6, 9000.0], None, ["10,000", "9000"]),
    ([1234.5, 1200.0], None, ["1234", "1200"]),
    ([-0.0004, 0.0004], None, ["−0.000400", "0.000400"]),
    ([1e-7, 0.5], None, ["1.00e-7", "0.500"]),                   # mixed scales: fmt_sig per level
    ([2e15, 1e15], None, ["2.00e15", "1.00e15"]),
    ([float("nan"), 1.0], None, ["nan", "1.00"]),
    ([0.0, 0.0], None, ["0", "0"]),
    ([1.0, 2.0, 1.5], 1.0, ["1.00", "2.00", "1.50"]),
    ([0.123, 0.125], 0.5, ["0.123", "0.125"]),                   # the level's 3 figures win
])
def test_fmt_levels_cases(values, diff, expected):
    assert C.fmt_levels(values, diff) == expected


def test_fmt_levels_rule():
    """One number of decimals d for all levels; every non-zero level keeps 3 significant figures and
    the printed levels differ by at least 10 units of their last digit (2 significant figures)."""
    rng = np.random.default_rng(0)
    for _ in range(5000):
        scale = 10.0 ** rng.integers(-3, 7)
        a, b = scale * rng.uniform(-2, 2, size=2)
        if abs(a - b) < 1e-3 * scale:
            continue
        d = C._level_decimals([a, b], abs(a - b))
        sa, sb = C.fmt_levels([a, b])
        if d > 6:
            continue
        ra, rb = round(a, d), round(b, d)
        for v, r, t in ((a, ra, sa), (b, rb, sb)):
            assert float(t.replace("−", "-").replace(",", "")) == pytest.approx(r, abs=1e-9 * scale)
            assert abs(v) * 10.0 ** d >= 99.5                      # 3 significant figures
            assert ("," in t) == (abs(r) >= 10_000)
            assert (len(t.split(".")[1]) if "." in t else 0) == max(d, 0)
        assert abs(ra - rb) * 10.0 ** d >= 10 - 1e-6               # 2 significant figures of the difference


# ------------------------------------------------------------------ feature_index, keywords
NAMES = ["age", "work class", "sampling weight", "education", "education (years)", "marital status",
         "occupation", "relationship", "race", "sex", "capital gain", "capital loss", "hours per week",
         "native country"]


def test_feature_index():
    assert C.feature_index("sex", NAMES) == 9
    assert C.feature_index(3, NAMES) == 3
    assert C.feature_index(np.int64(2), NAMES) == 2
    assert C.feature_index(-1, NAMES) == 13
    assert C.feature_index("SEX", NAMES) == 9          # case-insensitive exact match
    assert C.feature_index("Age", ["age", "Age"]) == 1  # exact before case-insensitive
    with pytest.raises(IndexError):
        C.feature_index(14, NAMES)
    with pytest.raises(TypeError):
        C.feature_index(True, NAMES)
    with pytest.raises(TypeError):
        C.feature_index(1.0, NAMES)


def test_feature_index_suggestions():
    with pytest.raises(C.FeatureNameError) as e:
        C.feature_index("agee", NAMES)
    msg = str(e.value)
    assert msg.startswith("no feature named 'agee'; did you mean 'age'")
    assert msg.endswith("(14 features: age, work class, sampling weight, education, education (years), "
                        "marital status, occupation, relationship, …)")
    with pytest.raises(C.FeatureNameError) as e:
        C.feature_index("educaton", NAMES)
    assert "did you mean 'education' or 'education (years)'?" in str(e.value)
    with pytest.raises(KeyError) as e:
        C.feature_index("zzz", ["a", "b"])
    assert str(e.value) == "no feature named 'zzz' (2 features: a, b)"


@pytest.mark.parametrize("key", list(C.FOREIGN_KEYWORDS))
def test_unknown_keyword_error_foreign(key):
    err = C.unknown_keyword_error(key, ["budget", "seed", "target"])
    assert isinstance(err, TypeError)
    text = C.FOREIGN_KEYWORDS[key]
    # the key is named once: a message that already starts with it is not prefixed again
    assert str(err) == (text if text.startswith(f"{key} ") else f"{key}: {text}")
    assert str(err).count(key) == text.count(key) + (0 if text.startswith(f"{key} ") else 1)
    assert str(err).startswith(key)
    assert C.wording_violations(str(err)) == []


def test_unknown_keyword_error_nearest():
    err = C.unknown_keyword_error("budjet", ["budget", "goal", "seed"])
    assert isinstance(err, TypeError) and "did you mean 'budget'?" in str(err)
    err = C.unknown_keyword_error("zzzz", ["budget", "goal"])
    assert "accepted: budget, goal" in str(err)


def test_foreign_keywords_frozen():
    assert set(C.FOREIGN_KEYWORDS) == {"max_order", "max_evals", "nsamples", "random_state", "class_index",
                                       "link", "model_output", "feature_perturbation", "index",
                                       "approximator", "show"}
    with pytest.raises(TypeError):
        C.FOREIGN_KEYWORDS["x"] = "y"


# ------------------------------------------------------------------ spearman
def _naive_avg_ranks(a):
    return np.array([np.sum(a < v) + (np.sum(a == v) + 1) / 2.0 for v in a])


def test_spearman_against_naive_ranks():
    rng = np.random.default_rng(1)
    for _ in range(50):
        m = int(rng.integers(3, 40))
        x = rng.integers(0, 5, m).astype(float)          # many ties
        y = x + rng.integers(0, 3, m)
        rx, ry = _naive_avg_ranks(x), _naive_avg_ranks(y)
        if rx.std() == 0 or ry.std() == 0:
            assert math.isnan(C.spearman(x, y))
            continue
        expected = np.corrcoef(rx, ry)[0, 1]
        assert abs(C.spearman(x, y) - expected) < 1e-12


def test_spearman_edge_cases():
    x = np.arange(10.0)
    assert C.spearman(x, x ** 3) == pytest.approx(1.0, abs=1e-15)
    assert C.spearman(x, -x) == pytest.approx(-1.0, abs=1e-15)
    assert math.isnan(C.spearman(x, np.ones(10)))
    assert math.isnan(C.spearman([1.0], [2.0]))
    y = x.copy()
    y[3] = np.nan
    x2 = x.copy()
    x2[3] = 100.0  # dropped with the NaN row
    assert C.spearman(x2, y) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        C.spearman(np.arange(3.0), np.arange(4.0))


# ------------------------------------------------------------------ JSON
def test_jsonable_round_trip():
    obj = {"a": (1, 2.5, float("nan")), "b": np.float32(1.5), "c": np.int64(3), "d": np.bool_(True),
           "e": [float("inf"), float("-inf")], "f": np.array([1.0, np.nan]), "g": None, "h": "x"}
    j = C.to_jsonable(obj)
    text = json.dumps(j, allow_nan=False)
    back = C.from_jsonable(json.loads(text))
    assert back["a"][:2] == [1, 2.5] and math.isnan(back["a"][2])
    assert back["b"] == 1.5 and back["c"] == 3 and back["d"] is True
    assert back["e"] == [float("inf"), float("-inf")]
    assert back["f"][0] == 1.0 and math.isnan(back["f"][1])
    assert back["g"] is None and back["h"] == "x"
    assert C.to_jsonable(C.DEFAULTS) == dict(C.DEFAULTS)
    with pytest.raises(TypeError):
        C.to_jsonable(object())


# ------------------------------------------------------------------ result memory
def test_result_bytes_session4():
    # 178 bytes per row: the diagnostics record (146, with floor_spread) and four float64 scalars
    assert C.result_bytes(14, 1000, "full", has_split=True, has_se=False) == 2_115_096
    assert C.fmt_bytes(C.result_bytes(14, 1000, "full", has_split=True, has_se=False)) == "2.1 MB"


def test_result_bytes_row_overhead_follows_the_diagnostics_record():
    """The per-row overhead counts every field of the diagnostics record (floor_spread included)."""
    from shapcub._types import DIAGNOSTICS_DTYPE
    per_row = C.result_bytes(3, 2, "none", has_split=False, has_se=False) - C.result_bytes(3, 1, "none",
                                                                                         has_split=False, has_se=False)
    assert per_row - 44 * 3 == DIAGNOSTICS_DTYPE.itemsize + 4 * 8 == 178


def test_result_bytes_formula():
    for n, N, tier, split, se in itertools.product([1, 2, 14, 100], [1, 1000], ["full", "index", "sums", "none"],
                                                  [True, False], [True, False]):
        p = n * (n - 1) // 2
        cell = 8 * (6 if split else 4) + 12 + (8 if se else 0)
        pair = {"full": 12 * N * p + 56 * p, "index": 4 * N * p + 56 * p, "sums": 56 * p, "none": 0}[tier]
        assert C.result_bytes(n, N, tier, has_split=split, has_se=se) == N * (cell * n + 178) + pair
    with pytest.raises(ValueError):
        C.result_bytes(3, 3, "half", has_split=True, has_se=False)


def test_pair_tier():
    p = 14 * 13 // 2
    assert C.pair_tier(14, 1000, "512MB", True) == "full"
    assert C.pair_tier(14, 1000, 12 * 1000 * p, True) == "full"
    assert C.pair_tier(14, 1000, 12 * 1000 * p - 1, True) == "index"
    assert C.pair_tier(14, 1000, 4 * 1000 * p, True) == "index"
    assert C.pair_tier(14, 1000, 4 * 1000 * p - 1, True) == "sums"
    assert C.pair_tier(14, 1000, "512MB", False) == "none"
    assert C.pair_tier(1, 1000, "512MB", True) == "none"
    # at N = 1,000 the full tier holds to n = 292 and the index tier to n = 506.
    assert C.pair_tier(292, 1000, "512MB", True) == "full"
    assert C.pair_tier(293, 1000, "512MB", True) == "index"
    assert C.pair_tier(506, 1000, "512MB", True) == "index"
    assert C.pair_tier(507, 1000, "512MB", True) == "sums"


# ------------------------------------------------------------------ defaults, errors, imports
def test_defaults_are_section_17():
    assert dict(C.DEFAULTS) == {
        "ENUMERATE_MAX_PREDICTIONS": 1_000_000, "ENUMERATE_MAX_N": 20, "CLASSIFIER_OUTPUT": "probability",
        "SEED": None, "THRESHOLD_POLICY": "flag", "PAIR_INDEX": "simpson+projection", "WASTEFUL_N": "hybrid",
        "MAX_BACKGROUND": 100, "MAX_RESULT_MEMORY": "512MB", "N_BOOT": 1000, "CI_SEED": 0,
        "CHECKPOINT_ROWS": 100, "MAX_CATEGORIES": 5,
    }
    with pytest.raises(TypeError):
        C.DEFAULTS["SEED"] = 1


def test_exception_hierarchy():
    assert issubclass(C.BudgetError, C.ShapcubError) and issubclass(C.BudgetError, ValueError)
    assert issubclass(C.MissingCoalitionError, KeyError)
    assert issubclass(C.OptionalDependencyError, ImportError)
    assert issubclass(C.FeatureNameError, KeyError)
    assert issubclass(C.ModelError, RuntimeError)
    assert issubclass(C.ShapcubWarning, UserWarning) and issubclass(C.ShapcubNote, UserWarning)
    assert not issubclass(C.ShapcubNote, C.ShapcubWarning)
    assert str(C.MissingCoalitionError("coalition 3 was not evaluated")) == "coalition 3 was not evaluated"


def test_optional_import():
    assert C.optional_import("json", "all") is json
    with pytest.raises(C.OptionalDependencyError) as e:
        C.optional_import("shapcub_no_such_module.sub", "plot")
    assert str(e.value) == "shapcub_no_such_module is needed for this; pip install 'shapcub[plot]'"
    assert isinstance(e.value.__cause__, ImportError)


def test_difference_of_levels_has_the_levels_decimals():
    """The difference is printed with the decimals of the levels: +103 for a true difference of 102.6
    next to 'prediction 245', not +100."""
    from shapcub._common import _fmt_difference
    assert _fmt_difference([245.1, 142.5], 102.6) == "+103"
    assert _fmt_difference([594.2, 398.54], 195.66) == "+196"
    assert _fmt_difference([0.0161, 0.2320], -0.2159) == "−0.2159"
    assert _fmt_difference([1.0, 1.0], 0.0) == "0"
    assert _fmt_difference([1e-9, 3e-9], -2e-9) == "−2.00e-9"
