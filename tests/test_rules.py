import time
import warnings
from math import comb

import numpy as np
import pytest

import shapcub as sc
from shapcub import designs, games, theory

from conftest import rel_err

NS = [9, 12, 16, 17, 30]
LEVELS = [(1, 1), (2, 1), (1, 2), (2, 2), (3, 2)]
ARRAY_RULES = {"simpson_oa": sc.simpson_oa, "hybrid": sc.hybrid}
ORDER4_RULES = {**ARRAY_RULES, "ffd_rd": sc.ffd_rd}


# --------------------------------------------------------------------------- exactness
@pytest.mark.parametrize("n", NS)
@pytest.mark.parametrize("a,b", LEVELS)
def test_hermite_exact_on_class_and_not_above(n, a, b):
    t = a + b
    g = games.random_k_additive(n, t, seed=1000 * n + 10 * a + b)
    assert g.order == t
    r = sc.hermite(g, n, a, b)
    assert rel_err(r.values, g.shapley_values()) <= 1e-9
    assert abs(r.efficiency_gap) <= 1e-9 * max(1.0, abs(r.grand_value - r.empty_value))
    assert r.exact_order == t and r.rule == f"hermite({a},{b})"
    # one order higher: a single dividend of size t + 1 already breaks exactness
    g1 = games.random_k_additive(n, t + 1, seed=7, sizes=[t + 1], n_terms=50)
    assert rel_err(sc.hermite(g1, n, a, b).values, g1.shapley_values()) > 1e-3


@pytest.mark.parametrize("a,b", [(3, 3), (4, 2), (1, 3), (4, 4), (5, 1)])
def test_deeper_hermite_levels(a, b):
    n = 14
    g = games.random_k_additive(n, a + b, seed=1, n_terms=300)
    r = sc.hermite(g, n, a, b)
    assert rel_err(r.values, g.shapley_values()) <= 1e-9
    assert r.n_evaluations == theory.hermite_count(n, a, b)
    g1 = games.random_k_additive(n, a + b + 1, seed=1, sizes=[a + b + 1], n_terms=50)
    assert rel_err(sc.hermite(g1, n, a, b).values, g1.shapley_values()) > 1e-3


@pytest.mark.parametrize("n", NS)
@pytest.mark.parametrize("name", list(ORDER4_RULES))
@pytest.mark.parametrize("seed", [None, 3])
def test_order4_rules_exact_on_class_and_not_above(n, name, seed):
    rule = ORDER4_RULES[name]
    g = games.random_k_additive(n, 4, seed=n)
    assert g.order == 4
    r = rule(g, n, seed=seed)
    assert rel_err(r.values, g.shapley_values()) <= 1e-9
    assert abs(r.efficiency_gap) <= 1e-9 * max(1.0, abs(r.grand_value - r.empty_value))
    assert r.exact_order == 4
    g5 = games.random_k_additive(n, 5, seed=11, sizes=[5], n_terms=300)
    assert rel_err(rule(g5, n, seed=seed).values, g5.shapley_values()) > 1e-3


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7])
def test_small_n(n):
    g = games.random_k_additive(n, 4, seed=n, n_terms=30)
    exact = g.shapley_values()
    scale = max(1.0, np.abs(exact).max())
    for a, b in [(1, 1), (2, 2), (3, 2)]:
        if a + b >= min(n, 4):
            assert np.abs(sc.hermite(g, n, a, b).values - exact).max() <= 1e-9 * scale
    assert np.abs(sc.simpson_oa(g, n).values - exact).max() <= 1e-9 * scale
    assert np.abs(sc.hybrid(g, n).values - exact).max() <= 1e-9 * scale
    assert np.abs(sc.ffd_rd(g, n, seed=0).values - exact).max() <= 1e-9 * scale


def test_exactness_is_independent_of_scale_and_offset():
    n = 12
    g = games.random_k_additive(n, 4, seed=5)
    shifted = lambda c: 1e3 + 50.0 * g(c)  # noqa: E731
    for rule in (lambda f: sc.hermite(f, n, 2, 2), lambda f: sc.hybrid(f, n), lambda f: sc.ffd_rd(f, n)):
        assert rel_err(rule(shifted).values, 50.0 * g.shapley_values()) <= 1e-9


# --------------------------------------------------------------------------- evaluation counts
@pytest.mark.parametrize("n", NS)
@pytest.mark.parametrize("a,b", LEVELS)
def test_hermite_counts(n, a, b):
    c = games.CountingGame(games.random_k_additive(n, 3, seed=0))
    r = sc.hermite(c, n, a, b)
    formula = sum(comb(n, j) for j in range(a + 1)) + sum(comb(n, j) for j in range(b + 1))
    assert r.n_evaluations == formula == theory.n_evaluations("hermite", n, a=a, b=b)
    assert c.n_distinct == r.n_evaluations == c.n_rows
    assert c.max_multiplicity == 1 and c.n_calls == 1


@pytest.mark.parametrize("n,a,b", [(4, 2, 2), (5, 3, 3), (6, 5, 1), (3, 1, 2), (10, 5, 5), (2, 1, 1),
                                    (1, 1, 1), (7, 4, 3), (8, 8, 8)])
def test_overlapping_end_layers_are_evaluated_once(n, a, b):
    # n <= a + b: the two ends share coalitions; each is still requested exactly once
    g = games.random_k_additive(n, min(n, 3), seed=0, n_terms=40)
    c = games.CountingGame(g)
    r = sc.hermite(c, n, a, b, levels=True)
    expected = sum(comb(n, k) for k in range(n + 1) if k <= a or k >= n - b)
    assert c.max_multiplicity == 1 and c.n_calls == 1
    assert c.n_distinct == c.n_rows == r.n_evaluations == theory.hermite_count(n, a, b) == expected
    if a + b >= min(n, 3):
        assert np.abs(r.values - g.shapley_values()).max() <= 1e-9 * max(1.0, np.abs(g.shapley_values()).max())


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8])
def test_small_n_array_and_ffd_rules_evaluate_each_coalition_once(n):
    for rule in (sc.simpson_oa, sc.hybrid, sc.ffd_rd):
        for seed in (None, 1):
            c = games.CountingGame(games.random_k_additive(n, min(n, 4), seed=1, n_terms=20))
            r = rule(c, n, seed=seed)
            assert c.max_multiplicity == 1 and c.n_calls == 1
            assert c.n_distinct == r.n_evaluations <= 2**n


@pytest.mark.parametrize("n", NS)
@pytest.mark.parametrize("name,depth", [("simpson_oa", 1), ("hybrid", 2)])
@pytest.mark.parametrize("seed", [None, 0, 4])
def test_array_rule_counts(n, name, depth, seed):
    c = games.CountingGame(games.random_k_additive(n, 3, seed=0))
    r = ARRAY_RULES[name](c, n, seed=seed)
    # formula: rows of the array + end layers - array rows that already lie in the end layers,
    # for the columns the rule actually uses (the first n, or n drawn from the mother array)
    A = designs.unique_coalitions(designs.assign_columns(n, seed=seed))[0]
    size = A.sum(1)
    overlap = int(((size <= depth) | (size >= n - depth)).sum())
    ends = 2 * sum(comb(n, j) for j in range(depth + 1))
    formula = len(A) + ends - overlap
    assert overlap >= 1  # the empty coalition is always shared
    assert r.n_evaluations == formula == theory.n_evaluations(name, n, seed=seed)
    assert r.n_evaluations <= theory.n_evaluations(name, n, upper_bound=True)
    assert c.n_distinct == r.n_evaluations == c.n_rows
    assert c.max_multiplicity == 1 and c.n_calls == 1


def test_known_counts_at_n16_and_30():
    for n, simpson, hyb in [(16, 288, 528), (30, 2108, 2978)]:
        g = games.random_k_additive(n, 2, seed=0, n_terms=20)
        assert sc.simpson_oa(g, n).n_evaluations == simpson
        assert sc.hybrid(g, n, seed=1).n_evaluations == hyb
    assert sc.hermite(g, 30, 2, 2).n_evaluations == 932


@pytest.mark.parametrize("n", [2, 3, 5, 9, 12, 16, 17, 30])
@pytest.mark.parametrize("seed", [None, 0, 1])
def test_ffd_counts(n, seed):
    c = games.CountingGame(games.random_k_additive(n, 3, seed=0))
    r = sc.ffd_rd(c, n, seed=seed)
    assert r.n_evaluations <= 4 * n * n - 4
    assert r.n_evaluations <= theory.n_evaluations("ffd_rd", n, upper_bound=True)
    assert r.n_evaluations == theory.n_evaluations("ffd_rd", n, seed=seed)
    assert c.n_distinct == r.n_evaluations == c.n_rows
    assert c.max_multiplicity == 1 and c.n_calls == 1


def test_ffd_published_counts():
    g = games.random_k_additive(17, 4, seed=0)
    r = sc.ffd_rd(g, 17)
    assert r.n_evaluations == 2 * 17**2 - 18       # unpermuted, as in the paper's Section 3.2
    assert r.params["permuted"] is False            # ... which is not Algorithm 1 as published
    r = sc.ffd_rd(g, 17, seed=0)
    assert r.n_evaluations <= 2 * 17**2 - 2 and r.params["permuted"] is True   # their Theorem 4
    # exact reference counts, per seed
    g16 = games.random_k_additive(16, 4, seed=0)
    assert [sc.ffd_rd(g16, 16, seed=s).n_evaluations for s in (0, 1, 2)] == [542, 542, 544]
    assert sc.ffd_rd(g16, 16).n_evaluations == 528
    g30 = games.random_k_additive(30, 4, seed=0)
    assert sc.ffd_rd(g30, 30, seed=0).n_evaluations == 1984
    assert sc.ffd_rd(g30, 30).n_evaluations == 1968


def test_overlapping_arrays_and_wide_arrays_are_evaluated_once():
    n = 12
    g = games.random_k_additive(n, 4, seed=3)
    wide = designs.oa_strength5(16)                # 16 columns: 12 are drawn with the seed
    c = games.CountingGame(g)
    r = sc.hybrid(c, n, array=wide, seed=2)
    assert c.max_multiplicity == 1 and c.n_distinct == r.n_evaluations
    assert rel_err(r.values, g.shapley_values()) <= 1e-9
    doubled = np.vstack([designs.oa_strength5(n)] * 2)   # repeated rows are still an OA
    c = games.CountingGame(g)
    r2 = sc.simpson_oa(c, n, array=doubled)
    assert c.max_multiplicity == 1 and r2.n_evaluations == theory.n_evaluations("simpson_oa", n)
    assert rel_err(r2.values, g.shapley_values()) <= 1e-9
    with pytest.raises(ValueError):
        sc.hybrid(g, n, array=designs.oa_strength5(8))


def test_user_array_must_be_binary_and_of_strength_5():
    n = 16
    g = games.random_k_additive(n, 4, seed=0)
    exact = g.shapley_values()
    A = designs.oa_strength5(n)
    for rule in (sc.simpson_oa, sc.hybrid):
        # the usual -1/+1 coding is rejected instead of being cast to all-True
        with pytest.raises(ValueError, match="0/1"):
            rule(g, n, array=2 * A.astype(int) - 1)
        # 0/1 integers and floats are fine and give the same result as booleans
        r = rule(g, n, array=A.astype(int))
        assert rel_err(r.values, exact) <= 1e-9 and r.params["array_checked"] is True
        assert np.array_equal(r.values, rule(g, n, array=A).values)
        assert rule(g, n).params["array_checked"] is True
        # an array that is not of strength 5 is refused ...
        weak = np.random.default_rng(0).random((64, n)) < 0.5
        with pytest.raises(ValueError, match="strength"):
            rule(g, n, array=weak)
        strength3 = designs.ffd_recursive_design(n + 1).backgrounds()      # fold-over [H; -H]
        assert designs.array_strength(strength3, 5) == 3
        with pytest.raises(ValueError, match="strength 3"):
            rule(g, n, array=strength3)
        # ... unless the caller takes responsibility; the result then says it was not checked
        r = rule(g, n, array=strength3, check_array=False)
        assert r.params["array_checked"] is False
        assert rel_err(r.values, exact) > 1e-6     # and indeed it is not exact on order 4
    # an array too large to verify cheaply: used, with a warning that strength is assumed
    big = designs.oa_strength5(128)
    g70 = games.random_k_additive(70, 4, seed=0)
    with pytest.warns(UserWarning, match="strength 5 is ASSUMED"):
        r = sc.simpson_oa(g70, 70, array=big, seed=0)
    assert r.params["array_checked"] is False and rel_err(r.values, g70.shapley_values()) <= 1e-9
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sc.simpson_oa(g70, 70, array=big, seed=0, check_array=False)
        sc.simpson_oa(g70, 70, seed=0)                     # the default array never warns


def test_argument_validation():
    n = 8
    g = games.random_k_additive(n, 3, seed=0)
    for bad in ((2.7, 1), (1, 2.0), ("2", 1), (True, 1)):
        with pytest.raises(TypeError):
            sc.hermite(g, n, *bad)                         # no silent truncation of a = 2.7
    for bad_n in (6.0, "6", None):
        with pytest.raises(TypeError):
            sc.hermite(g, bad_n, 1, 1)
    with pytest.raises(ValueError):
        sc.hermite(g, 0, 1, 1)
    with pytest.raises(ValueError):
        sc.hermite(g, n, 1, 0)
    for rule in (lambda **k: sc.hermite(g, n, 1, 1, **k), lambda **k: sc.hybrid(g, n, **k),
                 lambda **k: sc.simpson_oa(g, n, **k), lambda **k: sc.ffd_rd(g, n, **k)):
        with pytest.raises(TypeError, match="batch_size"):
            rule(batch_size=2.5)
        with pytest.raises(ValueError):
            rule(batch_size=0)
        assert np.allclose(rule(batch_size=np.int64(7)).values, rule().values, rtol=0, atol=1e-12)
    assert sc.hermite(g, np.int64(n), np.int32(2), 1).rule == "hermite(2,1)"


def test_batch_size_and_bad_game():
    n = 10
    g = games.random_k_additive(n, 6, seed=1)
    c = games.CountingGame(g)
    r = sc.hybrid(c, n, batch_size=37)
    assert c.n_calls == int(np.ceil(r.n_evaluations / 37)) and c.max_multiplicity == 1
    assert np.allclose(r.values, sc.hybrid(g, n).values, rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        sc.hermite(lambda coalitions: np.zeros(3), n, 1, 1)
    with pytest.raises(ValueError):
        sc.hermite(g, n, 0, 2)


# --------------------------------------------------------------------------- seeds
def test_seed_controls_column_assignment():
    n = 16
    g = games.random_k_additive(n, 7, seed=0, n_terms=300)
    for rule in (sc.simpson_oa, sc.hybrid, sc.ffd_rd):
        a, b, c = rule(g, n, seed=1), rule(g, n, seed=1), rule(g, n, seed=2)
        assert np.array_equal(a.values, b.values)
        assert not np.allclose(a.values, c.values)
        d, e = rule(g, n), rule(g, n)              # seed=None: deterministic
        assert np.array_equal(d.values, e.values)
    # seed semantics for the array rules: default_rng(seed).permutation(n_columns)[:n]
    A = designs.oa_strength5(n)
    cols = np.random.default_rng(5).permutation(n)
    assert np.allclose(sc.hybrid(g, n, seed=5).values, sc.hybrid(g, n, array=A[:, cols]).values)
    assert np.allclose(sc.hybrid(g, n, seed=np.random.default_rng(5)).values,
                       sc.hybrid(g, n, seed=5).values)


def test_seeded_runs_draw_columns_from_the_whole_mother_array():
    # n = 30: a seeded run uses 30 of the 32 columns of the BCH array (the benchmark protocol),
    # i.e. it equals the explicit wide-array call; seed=None uses the first 30 columns
    n = 30
    g = games.random_k_additive(n, 7, seed=0, n_terms=300)
    wide = designs.oa_strength5(32)
    for rule in (sc.simpson_oa, sc.hybrid):
        for seed in (0, 3):
            a, b = rule(g, n, seed=seed), rule(g, n, array=wide, seed=seed)
            assert np.array_equal(a.values, b.values) and a.n_evaluations == b.n_evaluations
            cols = np.random.default_rng(seed).permutation(32)[:n]
            assert np.array_equal(a.values, rule(g, n, array=wide[:, cols]).values)
        first = rule(g, n)
        assert np.array_equal(first.values, rule(g, n, array=wide[:, :n]).values)
        assert not np.allclose(first.values, rule(g, n, seed=0).values)
    assert theory.n_evaluations("hybrid", n, seed=0) == sc.hybrid(g, n, seed=0).n_evaluations == 2978


# --------------------------------------------------------------------------- Theorem 4
def _arbitrary_game_with_structure(n, rng):
    """High-order game in which player 0 is null and players 1, 2 are symmetric."""
    w = rng.standard_normal(n)
    u = rng.standard_normal(n)
    w[0] = u[0] = 0.0
    w[2], u[2] = w[1], u[1]

    def game(coalitions):
        x = np.asarray(coalitions, dtype=float)
        s, r = x @ w, x @ u
        pair = x[:, 1] * x[:, 2]
        return np.tanh(s) + 0.3 * r**3 + np.sin(2.0 * s * r) + 0.7 * pair * np.cos(r) + 0.25

    return game


@pytest.mark.parametrize("n", [8, 11])
@pytest.mark.parametrize("a,b", LEVELS)
def test_hermite_null_player_and_symmetry(n, a, b):
    game = _arbitrary_game_with_structure(n, np.random.default_rng(n))
    exact = games.exact_shapley_bruteforce(game, n)
    assert abs(exact[0]) < 1e-12 and abs(exact[1] - exact[2]) < 1e-12
    r = sc.hermite(game, n, a, b)
    scale = np.abs(exact).max()
    assert rel_err(r.values, exact) > 1e-6          # the game is far outside the class
    assert abs(r.values[0]) <= 1e-10 * scale        # null player: exactly 0
    assert abs(r.values[1] - r.values[2]) <= 1e-10 * scale


def test_ffd_null_player():
    n = 11
    game = _arbitrary_game_with_structure(n, np.random.default_rng(3))
    r = sc.ffd_rd(game, n, seed=0)
    assert abs(r.values[0]) <= 1e-12


@pytest.mark.parametrize("n", [10, 14, 20])
@pytest.mark.parametrize("a,b", LEVELS)
def test_error_formula_and_efficiency_gap(n, a, b):
    g = games.random_k_additive(n, 9, seed=n + a + 3 * b, n_terms=250)
    r = sc.hermite(g, n, a, b)
    exact = g.shapley_values()
    # phi_hat_i - phi_i = sum_{T containing i} m(T) e_{a,b}(|T|)
    e = np.array([float(theory.error_constant(a, b, k)) if k else 0.0 for k in range(n + 1)])
    predicted = np.zeros(n)
    for T, m in zip(g.terms, g.coefficients):
        predicted[list(T)] += m * e[len(T)]
    scale = np.abs(predicted).max()
    assert scale > 1e-3
    assert np.abs((r.values - exact) - predicted).max() <= 1e-9 * scale
    # efficiency gap = sum_{k > t} k e(k) M_k
    M = g.dividend_layer_sums()
    gap = sum(k * e[k] * M[k] for k in range(a + b + 1, n + 1))
    assert abs(gap) > 1e-6
    assert abs(r.efficiency_gap - gap) <= 1e-9 * max(1.0, abs(gap))
    assert abs(theory.predicted_efficiency_gap(a, b, M) - gap) <= 1e-12 * max(1.0, abs(gap))
    assert abs(r.efficiency_gap - (r.values.sum() - (r.grand_value - r.empty_value))) < 1e-12
    assert abs(r.efficient_values().sum() - (r.grand_value - r.empty_value)) <= 1e-9 * max(1.0, abs(gap))


def test_majority_game_is_a_total_failure_with_zero_values():
    n = 15
    game = games.threshold_game(n, 8)
    for a, b in [(1, 1), (2, 2), (3, 2), (3, 3)]:
        r = sc.hermite(game, n, a, b, levels=True)
        assert np.abs(r.values).max() < 1e-12      # every H(a,b) returns 0 for all players
        assert abs(r.efficiency_gap + 1.0) < 1e-12  # ... and the efficiency gap exposes it
        # the nested-level gaps do NOT: all levels agree on the same wrong answer
        assert all(row["gap"] == 0.0 for row in r.level_gaps())
    # the array and FFD rules are also far off, with a large efficiency gap
    exact = np.full(n, 1.0 / n)
    for r in (sc.simpson_oa(game, n), sc.hybrid(game, n), sc.ffd_rd(game, n, seed=0)):
        assert rel_err(r.values, exact) > 0.5 and abs(r.efficiency_gap) > 0.5


def test_efficiency_gap_can_vanish_on_a_wrong_estimate():
    # two disjoint size-6 dividends +1 and -1: sum_k k e(k) M_k = 0, so the efficiency gap is 0
    # although every player's value is off by e(6) = +-1/12 (true values +-1/6)
    n = 12
    g = games.DividendGame(n, [range(0, 6), range(6, 12)], [1.0, -1.0])
    exact = g.shapley_values()
    assert np.allclose(np.abs(exact), 1 / 6)
    r = sc.hermite(g, n, 2, 2, levels=True)
    assert abs(r.efficiency_gap) < 1e-12
    e6 = float(theory.error_constant(2, 2, 6))
    assert e6 == pytest.approx(-1 / 12)
    assert np.allclose(r.values - exact, e6 * np.sign(exact), rtol=0, atol=1e-12)
    # here the nested levels do disagree, so the two diagnostics fail on different games
    assert max(row["gap"] for row in r.level_gaps()) > 0.1
    for rule in (sc.simpson_oa, sc.hybrid):
        assert abs(rule(g, n).efficiency_gap) < 1e-9


def test_both_diagnostics_can_vanish_on_a_wrong_estimate():
    # difference of two threshold games on disjoint halves: every level returns 0, the
    # efficiency gap is 0 and all level gaps are 0, but the true values are +-1/8
    n = 16
    first = games.threshold_game(n, 4, members=range(8))
    second = games.threshold_game(n, 4, members=range(8, 16))
    game = lambda coalitions: first(coalitions) - second(coalitions)  # noqa: E731
    exact = games.exact_shapley_bruteforce(game, n)
    assert np.allclose(exact, np.r_[np.full(8, 1 / 8), np.full(8, -1 / 8)])
    for a, b in [(1, 1), (2, 2), (3, 2), (3, 3)]:
        r = sc.hermite(game, n, a, b, levels=True)
        assert np.abs(r.values).max() == 0.0 and r.efficiency_gap == 0.0
        assert all(row["gap"] == 0.0 for row in r.level_gaps())


# --------------------------------------------------------------------------- nodes and levels
def test_midpoint_is_the_banzhaf_value_on_order4_games():
    n = 16
    g = games.random_k_additive(n, 4, seed=2)
    banzhaf = np.zeros(n)
    for T, m in zip(g.terms, g.coefficients):
        banzhaf[list(T)] += m * 0.5 ** (len(T) - 1)
    for res in (sc.simpson_oa(g, n, seed=0), sc.hybrid(g, n, seed=0), sc.ffd_rd(g, n, seed=0)):
        assert rel_err(res.nodes["mid"], banzhaf) <= 1e-9


def test_ffd_rd_is_the_simpson_member_of_the_family():
    # phi = [g(0) + 4 mid + g(1)] / 6 with mid = mean marginal contribution over its own array
    n = 13
    game = _arbitrary_game_with_structure(n, np.random.default_rng(0))
    r = sc.ffd_rd(game, n, seed=4)
    eye = np.eye(n, dtype=bool)
    g0 = game(eye) - r.empty_value
    g1 = r.grand_value - game(~eye)
    assert np.allclose(r.values, (g0 + 4.0 * r.nodes["mid"] + g1) / 6.0, rtol=0, atol=1e-12)


def test_hermite_levels():
    n = 12
    g = games.random_k_additive(n, 8, seed=4)
    c = games.CountingGame(g)
    r = sc.hermite(c, n, 3, 2, levels=True)
    assert c.n_distinct == r.n_evaluations          # levels cost no extra evaluations
    names = [lev.rule for lev in r.levels]
    assert sorted(names) == sorted(f"hermite({a},{b})" for a in (1, 2, 3) for b in (1, 2) if (a, b) != (3, 2))
    for lev in r.levels:
        a, b = lev.params["a"], lev.params["b"]
        direct = sc.hermite(g, n, a, b)
        assert np.allclose(lev.values, direct.values, rtol=0, atol=1e-9)
        assert lev.n_evaluations == direct.n_evaluations < r.n_evaluations
        assert abs(lev.efficiency_gap - direct.efficiency_gap) < 1e-9
    gaps = r.level_gaps()
    assert len(gaps) == len(r.levels) and all(x["gap"] > 0 for x in gaps)
    assert sc.hermite(g, n, 2, 2).levels is None
    # on the class of the lowest level all levels agree
    g2 = games.random_k_additive(n, 2, seed=4)
    assert max(x["gap"] for x in sc.hermite(g2, n, 3, 2, levels=True).level_gaps()) < 1e-18


def test_hybrid_levels_are_free_byproducts():
    n = 16
    g = games.random_k_additive(n, 8, seed=6)
    c = games.CountingGame(g)
    r = sc.hybrid(c, n, seed=3, levels=True)
    assert c.n_distinct == r.n_evaluations
    by_name = {lev.rule: lev for lev in r.levels}
    assert set(by_name) == {"hermite(1,1)", "hermite(2,1)", "hermite(1,2)", "hermite(2,2)", "simpson_oa"}
    assert np.allclose(by_name["hermite(2,2)"].values, sc.hermite(g, n, 2, 2).values, atol=1e-9, rtol=0)
    s = sc.simpson_oa(g, n, seed=3)
    assert np.allclose(by_name["simpson_oa"].values, s.values, atol=1e-9, rtol=0)
    assert by_name["simpson_oa"].n_evaluations == s.n_evaluations
    # hybrid = 7/30 g(0) + 1/60 g'(0) + 8/15 g(1/2) + 7/30 g(1) - 1/60 g'(1)
    nd = r.nodes
    manual = 7 / 30 * nd["g0"] + nd["dg0"] / 60 + 8 / 15 * nd["mid"] + 7 / 30 * nd["g1"] - nd["dg1"] / 60
    assert np.allclose(r.values, manual, atol=1e-12, rtol=0)


def test_hybrid_beats_end_layers_on_high_order_games():
    # the qualitative finding on random 12-additive games (n = 16): H(2,2) fails
    # (error > 0.1), the array rules do not; the hybrid is the most accurate of the three
    n = 16
    errs = {"h22": [], "simpson": [], "hybrid": []}
    for rep in range(3):
        g = games.random_k_additive(n, 12, seed=rep, n_terms=400, constant=False)
        ex = g.shapley_values()
        nmse = lambda p: float(np.sum((p - ex) ** 2) / np.sum(ex**2))  # noqa: E731
        errs["h22"].append(nmse(sc.hermite(g, n, 2, 2).values))
        errs["simpson"].append(nmse(sc.simpson_oa(g, n, seed=rep).values))
        errs["hybrid"].append(nmse(sc.hybrid(g, n, seed=rep).values))
    med = {k: float(np.median(v)) for k, v in errs.items()}
    assert med["hybrid"] < med["simpson"] < med["h22"]
    assert med["h22"] > 0.1 and med["hybrid"] < 0.05


# --------------------------------------------------------------------------- scale
@pytest.mark.parametrize("name,n,seed", [("hybrid", 200, None), ("simpson_oa", 200, 1),
                                         ("hybrid", 256, 1), ("simpson_oa", 300, 2)])
def test_arrays_above_128_columns_are_exact_on_order4(name, n, seed):
    # n = 200, 256: Kerdock code of length 256 (seeded draws use all its columns);
    # n = 300: 300 columns drawn from the 512-column BCH array (524 288 rows)
    g = games.random_k_additive(n, 4, seed=n, n_terms=600)
    c = games.CountingGame(g)
    r = ARRAY_RULES[name](c, n, seed=seed)
    assert rel_err(r.values, g.shapley_values()) <= 1e-9
    assert abs(r.efficiency_gap) <= 1e-9 * max(1.0, abs(r.grand_value - r.empty_value))
    assert c.max_multiplicity == 1 and c.n_calls == 1 and c.n_distinct == r.n_evaluations
    assert r.params["array_rows"] == designs.oa_strength5_rows(n) == (65536 if n <= 256 else 524288)
    depth = 1 if name == "simpson_oa" else 2
    assert r.n_evaluations == r.params["array_rows"] + theory.hermite_count(n, depth, depth) - 2
    # not exact one order higher (so the test is not vacuous)
    if n == 200:
        g5 = games.random_k_additive(n, 5, seed=1, sizes=[5], n_terms=300)
        assert rel_err(ARRAY_RULES[name](g5, n, seed=seed).values, g5.shapley_values()) > 1e-4


def test_n101_is_fast_and_exact():
    n = 101
    g = games.random_k_additive(n, 4, seed=0, n_terms=400)
    exact = g.shapley_values()
    t0 = time.perf_counter()
    c = games.CountingGame(g)
    r1 = sc.hermite(c, n, 2, 2)
    assert r1.n_evaluations == c.n_distinct == 10304
    c = games.CountingGame(g)
    r2 = sc.hybrid(c, n, seed=0)
    assert r2.n_evaluations == c.n_distinct == theory.n_evaluations("hybrid", n) <= 43072
    assert c.max_multiplicity == 1
    r3 = sc.ffd_rd(g, n, seed=0)
    elapsed = time.perf_counter() - t0
    assert rel_err(r1.values, exact) <= 1e-9
    assert rel_err(r2.values, exact) <= 1e-9
    assert rel_err(r3.values, exact) <= 1e-9
    assert r3.n_evaluations <= 4 * n * n - 4
    assert elapsed < 30.0
