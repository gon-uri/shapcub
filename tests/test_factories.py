"""Tests of the test helpers: _truth, _factory, _set_factory and the worked-example table."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import _factory as F
import _set_factory as SF
import _truth as T
from shapcub import designs, games, rules, theory
from shapcub._common import (G_ALL, G_ORDER, G_RANDOM, MissingCoalitionError, spearman, wording_violations)
from shapcub._types import CHECK_BITS, DIAGNOSTICS_DTYPE, Explanation, ExplanationSet, Quantities

DATA = Path(__file__).parent / "data"
TABLE_SHA1 = "c5b32c5760c31745b3ed7222d0ffc133d57f998f"
NAMES = ["age", "capital gain", "capital loss", "hours per week", "sampling weight", "work class", "education",
         "marital status", "occupation", "relationship", "race", "sex", "native country", "education (years)"]
SESSION3_KW = dict(seed=0, names=NAMES, output_kind="probability", background_rows=20,
                   output_name="predict_proba[:, 1] (class '>50K')")
TOL = 1e-10


def close(a, b, scale=1.0, tol=TOL):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    s = max(scale, float(np.max(np.abs(b), initial=0.0)), 1.0)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= tol * s))


def direct_ends(table: np.ndarray) -> dict:
    """a, c, pair ends read directly from coalition values."""
    n = T.n_players(table)
    full, v0, vN = (1 << n) - 1, table[0], table[-1]
    a = np.array([table[1 << i] - v0 for i in range(n)])
    c = np.array([vN - table[full ^ (1 << i)] for i in range(n)])
    g0, g1 = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                K = (1 << i) | (1 << j)
                g0[i, j] = table[K] - table[1 << i] - table[1 << j] + v0
                g1[i, j] = vN - table[full ^ (1 << i)] - table[full ^ (1 << j)] + table[full ^ K]
    return {"a": a, "c": c, "g0": g0, "g1": g1, "delta": vN - v0}


def kadd(n, t, seed, n_terms=40):
    return games.random_k_additive(n, t, seed=seed, n_terms=n_terms)


# ============================================================================ worked-example table
def test_table_sha1_and_sums_file():
    path = DATA / "worked_example_table.npy"
    digest = hashlib.sha1(path.read_bytes()).hexdigest()
    assert digest == TABLE_SHA1
    line = (DATA / "SHA1SUMS").read_text().split("\n")[0].split()
    assert line == [TABLE_SHA1, "worked_example_table.npy"]
    t = np.load(path)
    assert t.shape == (1 << 14,) and t.dtype == np.float64
    assert f"{t[0]:.6f}" == "0.231969" and f"{t[-1]:.6f}" == "0.016076"


# ============================================================================ _truth
@pytest.mark.parametrize("seed", range(10))
def test_truth_values_and_indices_against_dividend_games(seed):
    n = 4 + seed % 6
    g = kadd(n, min(n, 5), seed)
    t = T.table_of(g, n)
    assert close(T.shapley(t), g.shapley_values())
    assert close(T.shapley(t), games.exact_shapley_from_table(t))
    I = np.zeros((n, n))
    for terms, m in zip(g.terms, g.coefficients):
        for i in terms:
            for j in terms:
                if i != j:
                    I[i, j] += m / (len(terms) - 1)
    assert close(T.interaction_index(t), I)
    e = T.end_parts(t)
    d = direct_ends(t)
    for k_t, k_d in (("a", "a"), ("c", "c"), ("pair_absent", "g0"), ("pair_present", "g1")):
        assert close(e[k_t], d[k_d])
    assert close(e["d0"], d["g0"].sum(1)) and close(e["d1"], d["g1"].sum(1))
    assert close(T.interaction_index(t).sum(1), e["interaction_total"])          # row-sum identity
    assert T.order(t) == g.order


@pytest.mark.parametrize("seed", range(8))
def test_truth_projection_closed_form_equals_least_squares(seed):
    rng = np.random.default_rng(seed)
    n = 3 + seed
    X = rng.standard_normal((n, n))
    I_hat = X + X.T
    np.fill_diagonal(I_hat, 0.0)
    target = rng.standard_normal(n)
    P = T.project_rowsums(I_hat, target)
    assert close(P, T.projection_closed_form(I_hat, target))
    assert close(P.sum(1), target) and close(P, P.T) and np.all(np.diag(P) == 0)
    assert close(T.project_rowsums(I_hat, I_hat.sum(1)), I_hat)                 # unchanged if already exact


@pytest.mark.parametrize("seed", range(6))
def test_truth_statistics_vanish_exactly_on_their_classes(seed):
    n = 9
    for order, zero in ((2, ("A", "B", "C", "F", "R")), (3, ("C", "F", "R")), (4, ("R",))):
        st = T.statistics_from_dividends(T.table_of(kadd(n, order, seed), n))
        for k in zero:
            assert np.abs(st[k]).max() < 1e-10, (order, k)
        st_hi = T.statistics_from_dividends(T.table_of(kadd(n, order + 1, seed, n_terms=200), n))
        assert any(np.abs(st_hi[k]).max() > 1e-6 for k in zero)
    # strength-5 array: m-hat = g(1/2) on class 4, g-hat = g_ij(1/2) on class 3
    A = F.array_for(10, seed)
    t4, t3 = T.table_of(kadd(10, 4, seed), 10), T.table_of(kadd(10, 3, seed), 10)
    assert close(T.array_midpoint(t4, A), T.g_curve(t4, 0.5))
    assert close(T.array_pair_midpoint(t3, A), T.pair_curve(t3, 0.5))


@pytest.mark.parametrize("seed", range(6))
def test_rules_equal_their_formulas_on_any_game(seed):
    n = 7 + seed
    g = kadd(n, n, seed, n_terms=300)
    t = T.table_of(g, n)
    for a, b in ((1, 1), (2, 1), (1, 2), (2, 2), (3, 2)):
        assert close(rules.hermite(g, n, a, b).values, T.hermite_values(t, a, b)), (a, b)
    A = F.array_for(n, seed)
    res = rules.hybrid(g, n, array=A, seed=None, levels=True, check_array=False)
    assert close(res.values, T.hybrid_values(t, A))
    lev = {r.rule: r.values for r in res.levels}
    assert set(lev) == {"hermite(1,1)", "hermite(2,1)", "hermite(1,2)", "hermite(2,2)", "simpson_oa"}
    assert close(lev["simpson_oa"], T.simpson_values(t, A))
    assert close(lev["hermite(2,2)"], T.hermite_values(t, 2, 2))


# ============================================================================ _factory: quantities
METHODS = ["enumeration", "hybrid", "hermite(2,2)", "hermite(2,1)", "hermite(1,2)", "hermite(1,1)", "permutation"]
AVAILABLE = {  # availability table: (dg0/absent, dg1/present, mid, index rule, raw keys)
    "enumeration": (True, True, False, "exact", set()),
    "hybrid": (True, True, True, "simpson+projection", {"trapezoid", "simpson"}),
    "hermite(2,2)": (True, True, False, "trapezoid+projection", {"trapezoid"}),
    "hermite(2,1)": (True, False, False, None, set()),
    "hermite(1,2)": (False, True, False, None, set()),
    "hermite(1,1)": (False, False, False, None, set()),
    "permutation": (False, False, False, None, set()),
}


@pytest.mark.parametrize("method", METHODS)
def test_quantities_availability_and_brute_force(method):
    n = 9
    g = kadd(n, 6, 3, n_terms=100)
    t = T.table_of(g, n)
    q = F.make_quantities(g, n, method, seed=1)
    assert isinstance(q, Quantities) and q.n == n
    d = direct_ends(t)
    assert close(q.alone, d["a"]) and close(q.full_context, d["c"]) and close(q.delta, d["delta"])
    lo, hi, mid, rule, _ = AVAILABLE[method]
    assert (q.dg0 is not None, q.pair_absent is not None) == (lo, lo)
    assert (q.dg1 is not None, q.pair_present is not None) == (hi, hi)
    assert (q.pair_mid is not None) == mid and (q.banzhaf_mid is not None) == mid
    assert q.pair_index_rule == rule and (q.pair_index is not None) == (rule is not None)
    if lo:
        assert close(q.pair_absent, d["g0"]) and close(q.dg0, d["g0"].sum(1))
    if hi:
        assert close(q.pair_present, d["g1"]) and close(q.dg1, d["g1"].sum(1))
    if q.pair_index is not None:
        assert close(q.pair_index, q.pair_index.T) and np.all(np.diag(q.pair_index) == 0)
        assert close(q.pair_index.sum(1), d["c"] - d["a"])                       # row-sum identity
    if method == "hybrid":
        A = F.array_for(n, 1)
        w = t[T.bitmask(A)] - t[0]
        chi = 2.0 * A - 1.0
        assert close(q.banzhaf_mid, 2.0 / len(A) * chi.T @ w)
        assert close(q.pair_simpson, (d["g0"] + 4 * q.pair_mid + d["g1"]) / 6)
        assert close(q.pair_index, T.projection_closed_form(q.pair_simpson, d["c"] - d["a"]))
    if method == "enumeration":
        assert close(q.exact_values, g.shapley_values()) and close(q.pair_index, T.interaction_index(t))


def test_quantities_small_n_and_trivial():
    q = F.make_quantities(kadd(2, 2, 0), 2, "hybrid")
    assert q.pair_index_rule == "row-sum"
    assert close(q.pair_index[0, 1], q.full_context[0] - q.alone[0])
    g1 = games.DividendGame(1, [(0,)], [2.5], constant=1.0)
    q1 = F.make_quantities(g1, 1, "trivial")
    assert q1.alone.tolist() == [2.5] and q1.full_context.tolist() == [2.5] and q1.dg0 is None


# ============================================================================ _factory: explanations
def _check_explanation(e: Explanation, g, n: int, method: str):
    t = T.table_of(g, n)
    d = direct_ends(t)
    delta = d["delta"]
    scale = float(np.abs(t).max())
    assert e.method == method and len(e.feature_names) == n
    assert close(e.prediction, t[-1]) and close(e.baseline, t[0])
    assert close(e.values.sum(), delta, scale)                                    # adjusted sum = delta
    assert close(e.efficiency_gap, e.raw_values.sum() - delta, scale)
    assert close(e.values, e.raw_values - e.efficiency_gap / n, scale)
    assert close(e.alone, d["a"]) and close(e.full_context, d["c"])
    if e.pairs_part is not None:
        assert close(e.pairs_part, 0.5 * d["g0"].sum(1))
        assert close(e.alone + e.pairs_part + e.higher_part, e.values)
    coal, raw = e.coalition_table()
    assert len(coal) == e.n_evaluations == len(np.unique(T.bitmask(coal))) == e.plan.n_evaluations
    assert close(raw, t[T.bitmask(coal)])
    assert e.n_predictions == e.n_evaluations * e.background_rows
    assert e.diagnostics.dtype == DIAGNOSTICS_DTYPE
    assert close(e.diagnostics["gap"], e.efficiency_gap) and close(e.diagnostics["delta"], delta)
    assert e.roundoff_floor == e.diagnostics["floor_G"] > 0
    assert e.guarantees["alone"] == G_ALL and e.guarantees["values"] == e.plan.guarantee.label
    for s in [e.verdict.headline, e.verdict.remedy, *[c.sentence for c in e.verdict.checks], e.plan.reason]:
        assert wording_violations(s) == []


@pytest.mark.parametrize("seed", range(50))
def test_explanations_match_brute_force_property(seed):
    """Seeded loop over 50 games, n 4..16: every factory field against brute force."""
    n = 4 + seed % 13
    method = ["hybrid", "hermite(2,2)", "hermite(2,1)", "enumeration", "permutation"][seed % 5]
    if method == "enumeration" and n > 12:
        method = "hybrid"
    g = kadd(n, 1 + seed % 6, seed, n_terms=60)
    e = F.make_explanation(g, n, method, seed=seed % 3)
    _check_explanation(e, g, n, method)
    if method.startswith("hermite("):
        a, b = int(method[8]), int(method[10])
        assert e.n_evaluations == theory.hermite_count(n, a, b)
    if method == "hybrid":
        assert e.n_evaluations == theory.n_evaluations("hybrid", n, seed=seed % 3)
        assert set(e.levels) == {"hermite(1,1)", "hermite(2,1)", "hermite(1,2)", "hermite(2,2)", "simpson_oa"}


@pytest.mark.parametrize("method,order", [("hybrid", 3), ("hermite(2,2)", 3), ("hermite(2,1)", 3),
                                          ("hermite(1,1)", 2), ("permutation", 2), ("enumeration", 9)])
def test_in_class_values_exact_and_no_check_fires(method, order):
    n = 9
    for seed in range(4):
        g = kadd(n, order, seed, n_terms=80)
        e = F.make_explanation(g, n, method, seed=seed)
        assert close(e.raw_values, g.shapley_values(), tol=1e-9)
        assert int(e.diagnostics["fired"]) == 0 and e.verdict.status == "no_warning" and e.verdict.checks == ()
        assert e.verdict.remedy == ""


@pytest.mark.parametrize("method", ["hybrid", "hermite(2,2)"])
def test_order4_values_exact_only_pair_check_fires(method):
    """On class 4 the values are exact (no D1, D2); the pair indices (class 3) are not, so D3 fires."""
    n = 9
    for seed in range(4):
        g = kadd(n, 4, seed, n_terms=80)
        e = F.make_explanation(g, n, method, seed=seed)
        assert close(e.raw_values, g.shapley_values(), tol=1e-9)
        assert int(e.diagnostics["fired"]) == CHECK_BITS["D3"]
        assert e.verdict.headline == ("WARNING: interactions of 4 or more features detected; the pair indices are "
                                      "approximate. No check concerns the values (exact if interaction order <= 4; "
                                      "this is not confirmed).")


def test_out_of_class_hybrid_warns_with_remedy():
    n = 10
    g = kadd(n, 7, 5, n_terms=300)
    e = F.make_explanation(g, n, "hybrid", seed=0)
    fired = int(e.diagnostics["fired"])
    assert fired & CHECK_BITS["D1"] and fired & CHECK_BITS["D2"] and fired & CHECK_BITS["D3"]
    assert e.verdict.status == "warning"
    assert e.verdict.headline == "WARNING: interactions of 5 or more features detected; the values are approximate."
    assert e.verdict.remedy == ('Remedy: goal="exact" (1,024 coalitions, 1,024 predictions; '
                                'exact for every model).')
    assert [c.id for c in e.verdict.checks] == ["D1", "D2", "D3"]
    st = T.statistics_with_array(T.table_of(g, n), F.array_for(n, 0))
    assert close(e.diagnostics["R"], np.abs(st["R"]).max())
    assert close(8 / 15 * st["R"], e.raw_values - e.levels["hermite(2,2)"])        # hybrid - H(2,2) = 8/15 R


def test_threshold_game_is_fallback():
    n = 10
    g = games.threshold_game(n, 5)
    e = F.make_explanation(g, n, "hermite(2,2)")
    assert int(e.diagnostics["fired"]) & CHECK_BITS["D4"]
    assert e.verdict.status == "fallback"


def test_permutation_standard_error_and_guarantee():
    n = 8
    g = kadd(n, 5, 2, n_terms=100)
    e = F.make_explanation(g, n, "permutation", seed=3)
    assert e.standard_error.shape == (n,) and np.all(e.standard_error >= 0)
    assert e.guarantees["values"] == G_RANDOM and e.plan.params == {"n_pairs": F.PERMUTATION_PAIRS, "seed": 3}
    assert e.diagnostics["se_max"] == e.standard_error.max()
    assert e.pairs_part is None and e.higher_part is None and e.pair_index is None


def test_values_and_fields_overrides():
    n = 6
    g = kadd(n, 3, 0)
    v = np.arange(n, dtype=float)
    e = F.make_explanation(g, n, "hermite(2,2)", values=v, model_name="stub", row_label="r7")
    assert np.array_equal(e.raw_values, v) and e.model_name == "stub" and e.row_label == "r7"
    with pytest.raises(TypeError):
        F.make_explanation(g, n, "hybrid", not_a_field=1)


def test_store_lookups_and_replay():
    n = 9
    g = kadd(n, 4, 1)
    store = F.make_store(g, n, "hybrid", seed=2)
    coal = store.coalitions()
    assert len(coal) == theory.n_evaluations("hybrid", n, seed=2) and store.raw.shape == (len(coal), 1)
    t = T.table_of(g, n)
    assert store.v_empty[0] == t[0] and store.v_grand[0] == t[-1] and store.n_model_calls == 1
    replay = store.replay()
    A = F.array_for(n, 2)
    via_store = rules.hybrid(replay, n, array=A, seed=None, check_array=False).values
    assert close(via_store, rules.hybrid(g, n, array=A, seed=None, check_array=False).values)
    have = set(T.bitmask(coal).tolist())
    absent = next(k for k in range(1 << n) if k not in have)
    with pytest.raises(MissingCoalitionError):
        store.centred(T.coalition_matrix(n)[[absent]])


def test_factory_imports_no_higher_module():
    code = ("import sys; sys.path.insert(0, 'tests'); import _factory, _set_factory; "
            "bad = [m for m in ('diagnostics', 'interactions', 'evaluation', 'explanation', 'explanation_set', "
            "'planning', 'masking', 'sampling', 'reductions', 'persist', 'plots', 'text') "
            "if 'shapcub.' + m in sys.modules]; assert not bad, bad")
    root = Path(__file__).parent.parent
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)


# ============================================================================ worked example
SESSION3_TABLE = """\
sex                 −0.1355   −0.1066   +0.0796    −0.1085
relationship        +0.1088   +0.2066   −0.1076    +0.0098
native country      −0.0788   +0.0298   −0.1451    +0.0365
occupation          −0.0610   −0.1540   +0.3319    −0.2389
hours per week      −0.0498   −0.0388   −0.0943    +0.0833
age                 +0.0369   −0.0052   +0.1238    −0.0817
marital status      +0.0366   −0.0346   +0.2951    −0.2239
capital gain        −0.0300   −0.0122   −0.0436    +0.0259
education (years)   −0.0226   −0.0402   +0.1255    −0.1079
capital loss        −0.0140   +0.0365   −0.1240    +0.0735
education           −0.0048   −0.0792   +0.2606    −0.1862
work class          −0.0039   +0.0002   −0.0391    +0.0350
sampling weight     +0.0033   −0.0594   +0.1946    −0.1319
race                −0.0011   +0.0000   +0.0000    −0.0011"""

SESSION3_PAIRS = [  # absent, present, index (projected Simpson), exact index from all coalitions
    ("relationship", "sex", -0.1679, -0.2451, -0.1673, -0.1671),
    ("relationship", "native country", -0.2869, 0.1150, -0.1604, -0.1641),
    ("sex", "native country", -0.0075, 0.4646, 0.1306, 0.1325),
    ("marital status", "relationship", 0.2141, 0.0101, 0.0806, 0.0852),
    ("occupation", "native country", 0.0790, 0.2988, 0.0721, 0.0723),
    ("age", "sex", -0.0179, -0.1454, -0.0595, -0.0539),
]


def f4(x: float) -> str:
    s = f"{x:+.4f}".replace("-", "−")
    return "+0.0000" if s == "−0.0000" else s


@pytest.fixture(scope="module")
def worked():
    t = np.load(DATA / "worked_example_table.npy")
    return t, F.make_explanation(games.TableGame(t), 14, "hybrid", **SESSION3_KW)


def test_session3_numbers(worked):
    t, e = worked
    assert e.n_evaluations == 466 and e.n_predictions == 9320 and e.n_model_calls == 1
    assert f"{e.efficiency_gap:+.2e}" == "+6.79e-03"
    assert (f"{e.prediction:.4f}", f"{e.baseline:.4f}", f4(e.difference)) == ("0.0161", "0.2320", "−0.2159")
    assert e.output_words.label == "predicted probability of class '>50K'"
    order = np.argsort(-np.abs(e.values), kind="stable")
    lines = [f"{e.feature_names[i]:<18}  {f4(e.values[i])}   {f4(e.alone[i])}   {f4(e.pairs_part[i])}    "
             f"{f4(e.higher_part[i])}" for i in order]
    assert "\n".join(lines) == SESSION3_TABLE
    for a, b, absent, present, index, exact in SESSION3_PAIRS:
        i, j = NAMES.index(a), NAMES.index(b)
        assert round(e.pair_absent[i, j], 4) == absent and round(e.pair_present[i, j], 4) == present
        assert round(e.pair_index[i, j], 4) == index
        assert round(T.interaction_index(t)[i, j], 4) == exact
    assert e.guarantees["pair_index"] == G_ORDER(3) and e.guarantees["pair_absent"] == G_ALL


def test_session3_record_and_verdict(worked):
    _, e = worked
    r = e.diagnostics
    assert f"{r['floor_G']:.1e}" == "5.3e-15"
    assert int(r["fired"]) == CHECK_BITS["D1"] | CHECK_BITS["D2"] | CHECK_BITS["D3"]
    assert e.verdict.headline == "WARNING: interactions of 5 or more features detected; the values are approximate."
    assert e.verdict.remedy == ('Remedy: goal="exact" (16,384 coalitions, 327,680 predictions; '
                                'exact for every model).')
    d1, d2, d3 = e.verdict.warnings
    assert d1.startswith("The values did not add up to the prediction minus the baseline before adjustment (gap "
                         "+0.0068, 1.2% of the sum of their absolute values). A gap above the rounding level "
                         "assumed for this model (5.3e-15) means that groups of 5 or more features interact")
    assert d1.endswith('output="log_odds" is often within the class.')
    assert "differ by up to 0.021 (education (years)), 16% of the largest value" in d2
    assert ("(largest row-sum defect 0.39, occupation; largest midpoint defect 0.17, occupation × native "
            "country)") in d3
    assert f"{-e.efficiency_gap / 14:.5f}" == "-0.00048"


def test_session3_unseeded_ends_identical(worked):
    t, e = worked
    e2 = F.make_explanation(games.TableGame(t), 14, "hybrid", **dict(SESSION3_KW, seed=None))
    assert f"{e2.efficiency_gap:+.4f}" == "+0.0041"
    for f in ("alone", "pairs_part", "pair_absent", "pair_present", "full_context"):
        assert np.array_equal(getattr(e2, f), getattr(e, f)), f


# ============================================================================ _set_factory
@pytest.fixture(scope="module")
def canonical():
    return SF.set_rows("canonical", 200), SF.make_set("canonical", 200)


def closed_form_values(rows: SF.SetRows) -> tuple[np.ndarray, np.ndarray]:
    """phi and I_12 of the canonical model under marginal imputation, written out by hand."""
    x, z = rows.x, rows.background
    zbar = z.mean(0)
    phi = np.zeros_like(x)
    phi[:, :7] = SF.BETA * (x[:, :7] - zbar[:7])
    e12 = np.mean(z[:, 1] * z[:, 2])
    x1, x2 = x[:, 1], x[:, 2]
    phi[:, 1] += 0.5 * SF.GAMMA * (x1 * zbar[2] - e12 + x1 * x2 - zbar[1] * x2)
    phi[:, 2] += 0.5 * SF.GAMMA * (zbar[1] * x2 - e12 + x1 * x2 - x1 * zbar[2])
    eff = SF.CATEGORY_EFFECT
    phi[:, 7] = eff[x[:, 7].astype(int)] - eff[z[:, 7].astype(int)].mean()
    I12 = SF.GAMMA * (x1 * x2 - x1 * zbar[2] - zbar[1] * x2 + e12)
    return phi, I12


def test_canonical_set_expected_values(canonical):
    rows, es = canonical
    assert isinstance(es, ExplanationSet) and len(es) == 200 and es.values.shape == (200, 8)
    phi, I12 = closed_form_values(rows)
    assert close(es.values, phi, 10.0) and close(es.raw_values, phi, 10.0)
    i, j = SF.PAIR
    M = es.pairs.mean("index")
    expect = np.zeros((8, 8))
    expect[i, j] = expect[j, i] = I12.mean()
    assert close(M, expect, 10.0)
    assert close(es.pairs.column(i, j), I12, 10.0, tol=1e-6)                     # float32 table
    assert close(es.pairs_part[:, i], 0.5 * I12, 10.0) and close(es.higher_part, 0 * phi, 10.0)
    assert close(es.interaction_total[:, i], I12, 10.0)
    # known before computing: partner of x1, top pair, top feature, its rank correlation
    Mabs = es.pairs.mean("abs_index")
    np.fill_diagonal(Mabs, -1)
    assert int(np.argmax(Mabs[i])) == j
    assert np.unravel_index(np.argmax(Mabs), Mabs.shape) in ((i, j), (j, i))
    reliance = np.abs(es.values).mean(0)
    assert int(np.argmax(reliance)) == 0
    assert spearman(es.data[:, 0], es.values[:, 0]) == pytest.approx(1.0, abs=1e-12)
    # row-sum identity over rows: float64 sums
    assert np.abs(M.sum(1) - es.interaction_total.mean(0)).max() < 1e-12


def test_canonical_set_columns_and_descriptors(canonical):
    rows, es = canonical
    assert es.feature_names == ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "colour"]
    assert es.categorical.tolist() == [False] * 7 + [True] and not es.is_group.any()
    assert np.isnan(es.data[:, 7]).all() and (es.codes[:, :7] == -1).all()
    assert set(es.codes[:, 7]) <= set(range(len(SF.CATEGORIES))) and es.categories == {"colour": SF.CATEGORIES}
    assert es.codes.dtype == np.int32 and es.data.dtype == np.float64
    assert es.diagnostics.dtype == DIAGNOSTICS_DTYPE and not es.warned.any()
    assert es.verdict.n_warned == 0 and es.verdict.headline.startswith("No row was warned")
    assert wording_violations(es.verdict.headline) == []
    assert es.plan.n_rows == 200 and es.plan.pair_storage == "full"
    assert es.n_predictions == 200 * es.plan.n_evaluations * SF.BACKGROUND_ROWS
    assert es.verdict_context.feature_names == tuple(es.feature_names)
    for r in (0, 57, 199):  # each row equals make_explanation of its game
        e = SF.row_explanation(rows, r)
        assert np.array_equal(es.values[r], e.values) and np.array_equal(es.alone[r], e.alone)
        assert es.diagnostics[r].tobytes() == e.diagnostics.tobytes()
        assert np.array_equal(es.pairs.table(r, "absent"), e.pair_absent.astype(np.float32).astype(np.float64))


@pytest.mark.parametrize("tier", ["full", "index", "sums", "none"])
def test_set_tiers(tier):
    es = SF.make_set("canonical", 30, tier=tier, categorical=False)
    full = SF.make_set("canonical", 30, tier="full", categorical=False)
    p = es.pairs
    assert p.tier == tier and es.plan.pair_storage == tier
    assert (p.index is not None) == (tier in ("full", "index"))
    assert (p.absent is not None) == (p.present is not None) == (tier == "full")
    assert es.feature_names[7] == "x7" and not es.categorical.any() and es.categories == {}
    if tier == "none":
        assert p.sums == {} and "pair_index" not in es.guarantees
        return
    for kind in ("index", "abs_index", "absent", "present", "abs_absent", "abs_present"):
        assert np.array_equal(p.sums[kind], full.pairs.sums[kind])
    iu = np.triu_indices(8, 1)
    exact = np.stack([SF.row_explanation(SF.set_rows("canonical", 30, categorical=False), r).pair_index[iu]
                      for r in range(30)])
    assert np.array_equal(p.sums["index"], SF.chunked_sum(exact))
    assert np.array_equal(p.n_positive, np.count_nonzero(exact > 0, axis=0))


def test_random_set_has_negative_larger_groups_share():
    es = SF.make_set("random", 120, tier="index")
    sgn = np.sign(es.values)
    H = (sgn * es.higher_part).mean(0)
    R = np.abs(es.values).mean(0)
    assert H[0] / R[0] < 0                                                        # planted: H/R < 0
    i, j = SF.PAIR
    Mabs = es.pairs.mean("abs_index")
    np.fill_diagonal(Mabs, -1)
    assert np.unravel_index(np.argmax(Mabs), Mabs.shape) in ((i, j), (j, i))
    rows = SF.set_rows("random", 120)
    for r in (0, 119):
        assert close(es.values[r], T.shapley(rows.games[r].table), 10.0)
        assert close(es.pairs.table(r), T.interaction_index(rows.games[r].table), 10.0, tol=1e-6)
    assert not es.warned.any() and es.pairs.index.shape == (120, 28)


def test_set_factory_headline_uses_the_allowed_wording():
    """The factory's warned headline is the wording of diagnostics.summarize, which passes
    the wording rule ('does not prove them exact' did not)."""
    from shapcub import diagnostics as D
    from shapcub._types import VerdictContext
    es = SF.make_set("canonical", 20, tier="none")
    rec = es.diagnostics.copy()
    rec["fired"][[2, 5]] = CHECK_BITS["D1"]
    rec["fired"][7] = CHECK_BITS["D1"] | CHECK_BITS["D3"]
    sv = SF.set_verdict(rec, es.plan.method, es.plan.params)
    assert sv.n_warned == 3 and wording_violations(sv.headline) == []
    assert "does not prove the values exact" in sv.headline and "prove them" not in sv.headline
    ctx = VerdictContext(plan=es.plan, feature_names=tuple(es.feature_names), output_kind=es.output_kind,
                         output_dtype="float64", background_rows=es.verdict_context.background_rows,
                         assume_order=None, dependence=None)
    assert sv.headline == D.summarize(rec, ctx, list(range(20))).headline


def test_set_factory_rejects_unknown_kind_and_tier():
    with pytest.raises(ValueError):
        SF.make_set("other", 5)
    with pytest.raises(ValueError):
        SF.make_set("canonical", 5, tier="all")


def test_array_for_is_assign_columns():
    for n, seed in ((10, 1), (14, 0), (9, None)):
        assert np.array_equal(F.array_for(n, seed), designs.assign_columns(n, None, seed))
