from fractions import Fraction as F
from math import comb

import numpy as np
import pytest

import shapcub as sc
from shapcub import designs, games, theory


@pytest.mark.parametrize("n", [3, 5, 8, 16, 17, 30, 101])
def test_lower_bound_closed_forms(n):
    assert theory.lower_bound(n, 2) == 2 * n
    assert theory.lower_bound(n, 3) == comb(n, 2) + n + 1
    assert theory.lower_bound(n, 4) == n * n - n + 2
    assert theory.lower_bound(n, 5) == comb(n, 3) + comb(n, 2) + n + 1


def test_lower_bound_is_rao_bound_and_below_hermite_cost():
    for n in range(6, 40):
        for t in range(2, 6):
            a, b = (t + 1) // 2, t // 2
            first = sum(comb(n, j) for j in range(a + 1))
            second = 2 * sum(comb(n - 1, j) for j in range(b + 1))
            assert theory.lower_bound(n, t) == max(first, second)
            assert theory.lower_bound(n, t) <= theory.hermite_count(n, a, b)
    # leading-order optimality: the ratio tends to 1
    assert theory.hermite_count(400, 2, 2) / theory.lower_bound(400, 4) < 1.01
    with pytest.raises(ValueError):
        theory.lower_bound(0, 2)


def test_quadrature_weights_exact():
    assert theory.birkhoff_weights(theory.SIMPSON_CONDITIONS) == (F(1, 6), F(2, 3), F(1, 6))
    assert theory.birkhoff_weights(theory.HYBRID_CONDITIONS) == (
        F(7, 30), F(1, 60), F(8, 15), F(7, 30), F(-1, 60))
    assert theory.hermite_weights(1, 1) == ((F(1, 2),), (F(1, 2),))
    assert theory.hermite_weights(2, 1) == ((F(2, 3), F(1, 6)), (F(1, 3),))
    assert theory.hermite_weights(2, 2) == ((F(1, 2), F(1, 12)), (F(1, 2), F(-1, 12)))
    assert all(isinstance(w, F) for w in theory.birkhoff_weights([(0, 0), (0.5, 0), (1, 0)]))


def test_birkhoff_not_poised():
    with pytest.raises(ValueError):
        theory.birkhoff_weights([(0, 1), (1, 1)])  # derivatives only: constants are lost
    with pytest.raises(ValueError):
        theory.birkhoff_weights([])


@pytest.mark.parametrize("a,b", [(1, 1), (2, 1), (1, 2), (2, 2), (3, 2), (3, 3), (4, 2)])
def test_error_constant_vanishes_exactly_up_to_order(a, b):
    for k in range(1, a + b + 1):
        assert theory.error_constant(a, b, k) == 0
    assert theory.error_constant(a, b, a + b + 1) != 0


def test_error_constant_closed_forms():
    for k in range(1, 40):
        if k >= 2:
            assert theory.error_constant(1, 1, k) == F(k - 2, 2 * k)
        if k >= 3:
            assert theory.error_constant(2, 1, k) == F(k - 3, 3 * k)
            assert theory.error_constant(2, 2, k) == F(-(k - 3) * (k - 4), 12 * k)
    # the example quoted in the README: the weight of a size-10 dividend is off by -0.35
    # (it is weighted -0.25 instead of +0.10)
    assert theory.error_constant(2, 2, 10) == F(-7, 20)
    assert isinstance(theory.error_constant(3, 2, 9), F)


def test_simpson_and_hybrid_quadrature_constants():
    for k in range(1, 5):
        assert theory.quadrature_error_constant(theory.SIMPSON_CONDITIONS, k) == 0
    assert theory.quadrature_error_constant(theory.SIMPSON_CONDITIONS, 5) == F(1, 120)
    for k in range(1, 7):  # the hybrid quadrature is exact up to size 6
        assert theory.quadrature_error_constant(theory.HYBRID_CONDITIONS, k) == 0
    assert theory.quadrature_error_constant(theory.HYBRID_CONDITIONS, 7) != 0
    # Simpson's constants stay bounded (limit +1/6 in the phi_hat - phi convention), those of
    # H(2,2) do not
    assert abs(theory.quadrature_error_constant(theory.SIMPSON_CONDITIONS, 200) - F(1, 6)) < F(1, 100)
    assert abs(theory.error_constant(2, 2, 200)) > 15


def test_hermite_error_constants_grow_like_k_to_the_b_minus_1():
    # bounded for b = 1 (limit 1/(a+1)), otherwise of order k^(b-1) -- not k^(max(a,b)-1)
    for a in (1, 2, 3, 4, 5):
        assert abs(theory.error_constant(a, 1, 2000) - F(1, a + 1)) < F(1, 500)
        assert all(0 < theory.error_constant(a, 1, k) < F(1, a + 1) for k in range(a + 2, 300))
    for (a, b) in [(1, 2), (2, 2), (3, 2), (4, 2), (1, 3), (2, 3), (3, 3), (4, 4)]:
        ratio = float(theory.error_constant(a, b, 4000) / theory.error_constant(a, b, 2000))
        assert ratio == pytest.approx(2.0 ** (b - 1), rel=0.02), (a, b)
    assert float(theory.error_constant(2, 2, 600)) == pytest.approx(-600 / 12, rel=0.02)
    assert float(theory.error_constant(3, 3, 600)) == pytest.approx(600**2 / 120, rel=0.03)
    # each H(3,2) constant is smaller than the H(2,2) one (the MLP result is empirical)
    assert all(abs(theory.error_constant(3, 2, k)) < abs(theory.error_constant(2, 2, k)) for k in range(6, 200))


def test_hybrid_quadrature_constant_is_unbounded_and_overtakes_simpson_at_19():
    simpson = lambda k: theory.quadrature_error_constant(theory.SIMPSON_CONDITIONS, k)  # noqa: E731
    hybrid = lambda k: theory.quadrature_error_constant(theory.HYBRID_CONDITIONS, k)    # noqa: E731
    for k in range(3, 60):   # closed forms quoted in the docstrings
        assert simpson(k) == F(4 * F(1, 2) ** (k - 1) + 1, 6) - F(1, k)
        assert hybrid(k) == F(8, 15) * F(1, 2) ** (k - 1) + F(7, 30) - F(k - 1, 60) - F(1, k)
    assert hybrid(7) == F(-1, 840)
    assert all(0 < simpson(k) < F(1, 6) for k in range(5, 200))
    # the hybrid has the smaller constant only for sizes 5..18
    assert all(abs(hybrid(k)) < abs(simpson(k)) for k in range(5, 19))
    assert all(abs(hybrid(k)) > abs(simpson(k)) for k in range(19, 200))
    assert float(hybrid(50)) == pytest.approx(-0.6033, abs=1e-4)
    assert float(hybrid(101)) < -1.4


def test_hermite_count_closed_forms():
    for n in (6, 9, 16, 30, 101):
        assert theory.n_evaluations("hermite", n, a=1, b=1) == 2 * n + 2
        assert theory.n_evaluations("hermite", n, a=2, b=1) == comb(n, 2) + 2 * n + 2
        assert theory.n_evaluations("hermite", n, a=2, b=2) == n * n + n + 2
        assert theory.n_evaluations("hermite", n, a=3, b=2) == comb(n, 3) + n * n + n + 2
    assert theory.hermite_count(16, 2, 2) == 274
    assert theory.hermite_count(30, 2, 2) == 932
    assert theory.hermite_count(101, 2, 2) == 10304
    assert theory.hermite_count(4, 3, 3) == 16  # overlapping ends: every coalition once
    with pytest.raises(ValueError):
        theory.n_evaluations("nonsense", 5)


def test_array_rule_counts():
    # values quoted in the project documents: nominal 290 / 530 at n = 16, 2110 / 2980 at n = 30,
    # 32972 / 43072 at n = 101; the arrays contain the empty and the grand coalition, which are
    # shared with the end layers, so two fewer distinct coalitions are evaluated.
    assert theory.n_evaluations("simpson_oa", 16, upper_bound=True) == 290
    assert theory.n_evaluations("hybrid", 16, upper_bound=True) == 530
    assert theory.n_evaluations("simpson_oa", 16) == 288
    assert theory.n_evaluations("hybrid", 16) == 528
    assert theory.n_evaluations("simpson_oa", 30) == 2108
    assert theory.n_evaluations("hybrid", 30) == 2978
    assert theory.n_evaluations("hybrid", 101, upper_bound=True) == 43072
    assert theory.n_evaluations("ffd_rd", 17, upper_bound=True) == 2 * 17**2 - 2
    assert theory.n_evaluations("ffd_rd", 16, upper_bound=True) == 4 * 16**2 - 4
    # exact FFD-RD counts depend on the seed; seed=None is the unpermuted design
    assert theory.n_evaluations("ffd_rd", 16, seed=0) == 542
    assert theory.n_evaluations("ffd_rd", 16, seed=2) == 544
    assert theory.n_evaluations("ffd_rd", 16) == 528
    assert theory.n_evaluations("ffd_rd", 30, seed=0) == 1984
    assert theory.n_evaluations("ffd_rd", 101, seed=0) == 26112
    assert theory.n_evaluations("ffd_rd", 101) == 26096


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 9, 16, 17])
def test_ffd_counts_and_bounds_are_consistent_with_the_rule(n):
    g = games.random_k_additive(n, min(n, 3), seed=0, n_terms=20)
    for seed in (None, 0):
        used = sc.ffd_rd(g, n, seed=seed).n_evaluations
        assert theory.n_evaluations("ffd_rd", n, seed=seed) == used     # also at n = 1 (2 values)
        assert used <= theory.n_evaluations("ffd_rd", n, upper_bound=True)
    assert theory.n_evaluations("ffd_rd", 1, upper_bound=True) == 2
    with pytest.raises(ValueError):
        theory.n_evaluations("ffd_rd", 0)


def test_array_rule_counts_follow_the_column_assignment():
    # (array, seed) are counted after the column selection, exactly as the rules do
    wide = designs.oa_strength5(32)
    g = games.random_k_additive(30, 3, seed=0)
    for name, rule in (("simpson_oa", sc.simpson_oa), ("hybrid", sc.hybrid)):
        for seed in (None, 0, 5):
            assert theory.n_evaluations(name, 30, seed=seed) == rule(g, 30, seed=seed).n_evaluations
            assert theory.n_evaluations(name, 30, array=wide, seed=seed) == \
                rule(g, 30, array=wide, seed=seed).n_evaluations
    g10 = games.random_k_additive(10, 3, seed=0)
    for seed in (None, 0, 1, 2):     # 10 of 16 columns: the overlap with the end layers varies
        assert theory.n_evaluations("hybrid", 10, seed=seed) == sc.hybrid(g10, 10, seed=seed).n_evaluations
    assert theory.n_evaluations("hybrid", 10) == 340
    assert theory.n_evaluations("simpson_oa", 101, seed=3) == 32970
    assert theory.n_evaluations("hybrid", 101, seed=3) == 43070
    with pytest.raises(ValueError):
        theory.n_evaluations("hybrid", 30, array=designs.oa_strength5(16))


# --------------------------------------------------------------------------- weight norms
def _bruteforce_weight_norm(rule, n, player):
    weights = np.zeros(1 << n)
    for index in range(1 << n):
        table = np.zeros(1 << n)
        table[index] = 1.0
        weights[index] = rule(games.table_game(table)).values[player]
    return float(np.sqrt(np.sum(weights**2)))


@pytest.mark.parametrize("n", [1, 2, 4, 6, 7])
def test_weight_norm_matches_the_weights_of_the_rules(n):
    for a, b in [(1, 1), (2, 1), (1, 2), (2, 2), (3, 2), (3, 3), (5, 5)]:
        ref = _bruteforce_weight_norm(lambda g: sc.hermite(g, n, a, b), n, n - 1)
        assert theory.weight_norm("hermite", n, a=a, b=b) == pytest.approx(ref, rel=1e-9)
    for seed in (None, 1):
        for name, rule in (("simpson_oa", sc.simpson_oa), ("hybrid", sc.hybrid), ("ffd_rd", sc.ffd_rd)):
            for player in {0, n - 1}:
                ref = _bruteforce_weight_norm(lambda g: rule(g, n, seed=seed), n, player)
                got = theory.weight_norm(name, n, seed=seed, player=player)
                assert got == pytest.approx(ref, rel=1e-9), (name, seed, player)


def test_weight_norm_wide_array_and_monte_carlo():
    n = 9
    wide = designs.oa_strength5(16)
    ref = _bruteforce_weight_norm(lambda g: sc.hybrid(g, n, array=wide, seed=1), n, 2)
    assert theory.weight_norm("hybrid", n, array=wide, seed=1, player=2) == pytest.approx(ref, rel=1e-9)
    # the norm is the standard deviation of an estimate under i.i.d. unit noise on the values
    rng = np.random.default_rng(0)
    noise = lambda coalitions: rng.standard_normal(len(coalitions))  # noqa: E731
    for name, run, kw in (("hermite", lambda: sc.hermite(noise, 24, 3, 2), dict(a=3, b=2)),
                          ("hybrid", lambda: sc.hybrid(noise, 24), {})):
        draws = np.array([run().values for _ in range(150)])
        assert draws.std(0).mean() == pytest.approx(theory.weight_norm(name, 24, **kw), rel=0.08)


def test_weight_norm_growth_laws():
    norm = theory.weight_norm
    # H(1,1): exactly 1; depth 2: linear in n; depth 3: quadratic; depth 4: cubic
    assert all(norm("hermite", n, a=1, b=1) == pytest.approx(1.0) for n in (3, 12, 101, 400))
    for (a, b), power in (((2, 1), 1), ((2, 2), 1), ((3, 2), 2), ((3, 3), 2), ((4, 1), 3), ((4, 4), 3)):
        ratio = norm("hermite", 400, a=a, b=b) / norm("hermite", 200, a=a, b=b)
        assert ratio == pytest.approx(2.0**power, rel=0.08), (a, b)
    assert norm("hermite", 101, a=2, b=2) == pytest.approx(15.76, abs=0.01)
    assert norm("hermite", 101, a=2, b=2) == pytest.approx(101 / 6, rel=0.08)
    assert norm("hermite", 101, a=3, b=2) == pytest.approx(217.7, abs=0.1)
    assert norm("hermite", 101, a=3, b=3) == pytest.approx(149.3, abs=0.1)
    # hybrid: linear, (n - 15) / 30 up to the O(1/sqrt(N5)) array part; far below H(2,2)
    for n in (48, 101, 200):
        assert norm("hybrid", n) == pytest.approx((n - 15) / 30, rel=0.03)
        assert norm("hybrid", n) < norm("hermite", n, a=2, b=2) / 5
    assert norm("hybrid", 24, seed=0) == pytest.approx(0.34, abs=0.01)
    # Simpson rules: flat
    for n in (12, 30, 101, 200):
        assert 0.33 < norm("simpson_oa", n) < 0.36
        assert 0.33 < norm("ffd_rd", n, seed=0) < 0.42
    with pytest.raises(ValueError):
        norm("hermite", 10)
    with pytest.raises(ValueError):
        norm("nonsense", 10)
    with pytest.raises(ValueError):
        norm("hybrid", 10, player=10)


@pytest.mark.parametrize("n", [6, 7, 8])
@pytest.mark.parametrize("a,b", [(1, 1), (2, 1), (2, 2)])
def test_end_layers_estimable_exactly_to_order_a_plus_b(n, a, b):
    E = designs.end_layers(n, a, b)
    assert theory.design_is_exact(E, a + b)
    assert not theory.design_is_exact(E, a + b + 1)  # no linear rule on these coalitions


def test_tight_design_n8_attains_the_bound():
    tight = np.vstack([designs.layer(8, k) for k in (0, 2, 6, 8)])
    assert len(tight) == theory.lower_bound(8, 4) == 58
    assert theory.design_is_exact(tight, 4)
    assert not theory.design_is_exact(tight[1:], 4)


@pytest.mark.parametrize("n", [5, 6, 9])
def test_sizes_1_and_n_minus_1_attain_the_bound_at_order_2(n):
    # the 2n coalitions of size 1 and n-1 (no end points) are exact on order-2 games ...
    paired = np.vstack([designs.layer(n, 1), designs.layer(n, n - 1)])
    assert len(paired) == theory.lower_bound(n, 2) == 2 * n
    assert theory.design_is_exact(paired, 2)
    # ... not on order-3 games, and no coalition can be dropped
    assert not theory.design_is_exact(paired, 3)
    assert not theory.design_is_exact(paired[1:], 2)
