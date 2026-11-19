"""Tests of shapcub.sampling: design, budget search, estimator, standard error."""
from __future__ import annotations

from math import sqrt

import numpy as np
import pytest

import _factory
import _truth
from shapcub import games, sampling
from shapcub._common import BudgetError


def _keys(design: np.ndarray) -> list[bytes]:
    return [r.tobytes() for r in np.packbits(design, axis=1)]


def _size(n: int, k: int, seed) -> int:
    return len(sampling.antithetic_design(n, k, seed)[0])


# ------------------------------------------------------------------ design
@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 12, 40])
@pytest.mark.parametrize("seed", [None, 0, 5])
def test_design_structure(n, seed):
    k = 5
    design, perms = sampling.antithetic_design(n, k, seed)
    assert design.dtype == bool and design.shape[1] == n
    assert perms.shape == (2 * k, n)
    assert len(set(_keys(design))) == len(design)                      # distinct
    if n >= 3:
        assert len(design) <= 2 * n + 2 + k * (2 * n - 6)
    assert len(design) <= 2 ** n
    for p in perms:
        assert sorted(p.tolist()) == list(range(n))
    np.testing.assert_array_equal(perms[1::2], perms[0::2, ::-1])     # antithetic pairs
    keys = set(_keys(design))
    eye = np.eye(n, dtype=bool)
    d11 = np.concatenate([np.zeros((1, n), bool), eye, ~eye, np.ones((1, n), bool)])
    assert set(_keys(d11)) <= keys
    for p in perms:                                                    # every prefix is in the design
        rank = np.argsort(p)
        prefixes = rank[None, :] < np.arange(n + 1)[:, None]
        assert set(_keys(prefixes)) <= keys


def test_design_bound_tight_for_large_n():
    for n in (30, 64):
        for k in (2, 3, 10):
            assert _size(n, k, 3) == 2 * n + 2 + k * (2 * n - 6)        # no collisions at this n
    assert _size(30, 2, None) == 6 * 30 - 10


def test_design_nested_and_deterministic():
    n = 9
    for seed in (None, 0, 11):
        d4, p4 = sampling.antithetic_design(n, 4, seed)
        d5, p5 = sampling.antithetic_design(n, 5, seed)
        np.testing.assert_array_equal(p5[:8], p4)
        np.testing.assert_array_equal(d5[:len(d4)], d4)                # design(k) is a leading block
        d4b, p4b = sampling.antithetic_design(n, 4, seed)
        np.testing.assert_array_equal(d4, d4b)
        np.testing.assert_array_equal(p4, p4b)
    np.testing.assert_array_equal(sampling.antithetic_design(n, 3, None)[0], sampling.antithetic_design(n, 3, 0)[0])
    assert not np.array_equal(sampling.antithetic_design(n, 3, 1)[1], sampling.antithetic_design(n, 3, 0)[1])


def test_design_argument_errors():
    with pytest.raises(ValueError):
        sampling.antithetic_design(0, 2, None)
    with pytest.raises(ValueError):
        sampling.antithetic_design(4, 0, None)
    with pytest.raises(TypeError):
        sampling.antithetic_design(4, 2.0, None)
    with pytest.raises(TypeError):
        sampling.n_pairs_for_budget(4, True, None)


# ------------------------------------------------------------------ budget search
@pytest.mark.parametrize("n", [5, 8, 13, 30])
def test_n_pairs_for_budget_is_largest_fitting(n):
    rng = np.random.default_rng(n)
    lo = _size(n, 2, 0)
    for budget in [lo, lo + 1, 6 * n - 10] + rng.integers(lo, 40 * n, 8).tolist():
        k = sampling.n_pairs_for_budget(n, int(budget), 0)
        assert k >= 2
        assert _size(n, k, 0) <= budget
        assert k <= max(2, budget // 2)
        if k < budget // 2:  # stopped by the budget (or by saturation, where size(k+1) = size(k))
            assert _size(n, k + 1, 0) > budget or _size(n, k + 1, 0) == _size(n, k, 0)


def test_n_pairs_minimum_budget_and_error():
    for n in (4, 6, 10, 25):
        size2 = _size(n, 2, None)
        assert size2 <= 6 * n - 10
        assert sampling.n_pairs_for_budget(n, 6 * n - 10, None) >= 2
        assert sampling.n_pairs_for_budget(n, size2, None) == 2 or _size(n, 3, None) == size2
        with pytest.raises(BudgetError) as e:
            sampling.n_pairs_for_budget(n, size2 - 1, None)
        assert f"budget {size2 - 1:,} is below {size2:,}" in str(e.value)
        assert str(e.value).endswith(f"pass budget >= {size2:,}, or omit budget to let shapcub choose")
        assert isinstance(e.value, ValueError)


def test_n_pairs_terminates_on_saturation_and_cap():
    # n = 3: D(1,1) is every coalition; the design never grows, so the search stops after
    # max(n, 10) pairs (free pairs: from 10 on the standard error is reported)
    assert sampling.n_pairs_for_budget(3, 10 ** 9, 0) == 10
    k = sampling.n_pairs_for_budget(5, 10 ** 9, 0)
    assert 2 <= k < 1000 and _size(5, k, 0) <= 32
    assert sampling.n_pairs_for_budget(2, 4, 0) == 2  # cap at budget // 2


# ------------------------------------------------------------------ estimator
def _games(count: int):
    rng = np.random.default_rng(2024)
    for s in range(count):
        n = int(rng.integers(4, 17))
        yield s, n


def test_exact_and_efficient_on_order_two_games():
    worst = 0.0
    for s, n in _games(50):
        g = games.random_k_additive(n, 2, seed=s)
        exact = games.exact_shapley_bruteforce(g, n)
        budget = int(np.random.default_rng(s).integers(6 * n - 10, 30 * n))
        res = sampling.permutation(g, n, budget=budget, seed=s)
        scale = max(1.0, float(np.abs(exact).max()))
        worst = max(worst, float(np.abs(res.values - exact).max()) / scale)
        assert abs(res.efficiency_gap) <= 1e-10 * scale
        se = res.params["standard_error"]
        if res.params["n_pairs"] < 10:
            assert np.isnan(se).all()                                   # too few pairs: not estimated
        else:
            assert float(np.abs(se).max()) <= 1e-10 * scale             # every pair exact
    assert worst <= 1e-10


def test_efficient_on_every_game_and_offset():
    for s, n in _games(20):
        g = games.random_k_additive(n, min(n, 6), seed=s)
        table = _truth.table_of(g, n) + 1e3
        res = sampling.permutation(games.table_game(table), n, budget=12 * n, seed=s)
        assert abs(res.efficiency_gap) <= 1e-10 * max(1.0, abs(table[-1] - table[0]), 1e3)
        np.testing.assert_allclose(res.values.sum(), table[-1] - table[0], atol=1e-9)


def test_matches_factory_estimator_and_standard_error():
    n = 9
    g = games.random_k_additive(n, 4, seed=1)
    for seed in (None, 0, 3):
        res = sampling._estimate(g, n, _factory.PERMUTATION_PAIRS, seed)
        raw, _, se, _ = _factory.run_method(g, n, "permutation", seed=seed)
        np.testing.assert_allclose(res.values, raw, rtol=0, atol=1e-13)
        if _factory.PERMUTATION_PAIRS < 10:          # no standard error below 10 pairs
            assert np.isnan(res.params["standard_error"]).all()
        else:
            np.testing.assert_allclose(res.params["standard_error"], se, rtol=0, atol=1e-13)


def test_standard_error_definition_and_result_fields():
    n, k, seed = 8, 12, 2
    g = games.random_k_additive(n, 5, seed=7)
    budget = _size(n, k, seed)
    res = sampling.permutation(g, n, budget=budget, seed=seed)
    assert res.params["n_pairs"] == sampling.n_pairs_for_budget(n, budget, seed)
    k = res.params["n_pairs"]
    _, perms = sampling.antithetic_design(n, k, seed)
    table = _truth.table_of(g, n)
    marg = np.zeros((2 * k, n))
    for r, p in enumerate(perms):
        mask = 0
        for player in p:
            marg[r, player] = table[mask | (1 << player)] - table[mask]
            mask |= 1 << player
    np.testing.assert_allclose(res.values, marg.mean(axis=0), atol=1e-12)
    per_pair = marg.reshape(k, 2, n).mean(axis=1)
    np.testing.assert_allclose(res.params["standard_error"], per_pair.std(axis=0, ddof=1) / sqrt(k), atol=1e-12)
    assert res.rule == "permutation" and res.exact_order == 2
    assert set(res.params) == {"n_pairs", "seed", "standard_error"} and res.params["seed"] == seed
    assert res.empty_value == pytest.approx(table[0]) and res.grand_value == pytest.approx(table[-1])


def test_one_call_each_coalition_once():
    n = 11
    g = games.CountingGame(games.random_k_additive(n, 3, seed=0))
    res = sampling.permutation(g, n, budget=200, seed=4)
    assert g.n_calls == 1
    assert g.n_distinct == res.n_evaluations == _size(n, res.params["n_pairs"], 4)
    assert g.max_multiplicity == 1
    assert res.n_evaluations <= 200


def test_not_exact_on_order_three():
    n = 10
    g = games.random_k_additive(n, 3, seed=3)
    res = sampling.permutation(g, n, budget=6 * n - 10, seed=0)
    assert np.abs(res.values - games.exact_shapley_bruteforce(g, n)).max() > 1e-6


def test_budget_error_from_permutation():
    with pytest.raises(BudgetError):
        sampling.permutation(games.random_k_additive(10, 2, seed=0), 10, budget=20, seed=0)


def test_small_n_estimates_are_exact():
    """n <= 2: every game has interaction order <= 2, so the estimate equals the exact values."""
    rng = np.random.default_rng(0)
    for n in (1, 2):
        for _ in range(5):
            table = rng.standard_normal(2 ** n) + 50.0
            res = sampling.permutation(games.table_game(table), n, budget=2 ** n, seed=1)
            np.testing.assert_allclose(res.values, _truth.shapley(table), atol=1e-12)
            assert res.n_evaluations == 2 ** n and res.params["n_pairs"] >= 2
            se = res.params["standard_error"]
            assert np.isnan(se).all() if res.params["n_pairs"] < 10 else float(np.abs(se).max()) <= 1e-12


# ------------------------------------------------------------------ standard error
def test_standard_error_is_nan_below_ten_pairs():
    """Below ten pairs the standard error is NaN: with 2 pairs it would read 0.0000 for a value 0.049
    off (a player at an end of both orders has the same pair mean in both pairs), and err/se would have
    a standard deviation of 1e9."""
    n = 10
    g = games.random_k_additive(n, 4, seed=3)
    for k in (2, 5, 9):
        res = sampling._estimate(g, n, k, 0)
        assert np.isnan(res.params["standard_error"]).all() and np.isfinite(res.values).all()
    for k in (10, 11, 40):
        se = sampling._estimate(g, n, k, 0).params["standard_error"]
        assert np.isfinite(se).all() and (se > 0).all()
    res = sampling.permutation(g, n, budget=6 * n, seed=0)          # a budget of 2 pairs
    assert res.params["n_pairs"] == 2 and np.isnan(res.params["standard_error"]).all()


def test_whisker_multiplier_is_student_t():
    stats = pytest.importorskip("scipy.stats")
    for m in range(1, 10):
        assert np.isnan(sampling._whisker_multiplier(m))
    for m in range(10, 30):
        assert sampling._whisker_multiplier(m) == pytest.approx(stats.t.ppf(0.975, m - 1), abs=6e-4)
    assert sampling._whisker_multiplier(30) == sampling._whisker_multiplier(10 ** 6) == 2.0


def _model_tables(n: int = 10):
    """Coalition tables of three fitted models (marginal imputation, 20 background rows), keyed by name."""
    pytest.importorskip("sklearn")
    from sklearn.datasets import make_classification
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LinearRegression, LogisticRegression
    X, y = make_classification(400, n, n_informative=6, random_state=0)
    bg, x = X[:20], X[100]
    coal = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(bool)
    Z = np.where(coal[:, None, :], x, bg[None]).reshape(-1, n)
    fns = {"linear": LinearRegression().fit(X, y).predict,
           "logistic probability": LogisticRegression(C=10).fit(X, y).predict_proba,
           "boosting depth 4": GradientBoostingClassifier(max_depth=4, n_estimators=50,
                                                          random_state=0).fit(X, y).predict_proba}
    out = {}
    for name, f in fns.items():
        pred = np.asarray(f(Z))
        pred = pred[:, 1] if pred.ndim == 2 else pred
        out[name] = pred.reshape(2 ** n, -1).mean(axis=1)
    return out


def test_standard_error_is_calibrated():
    """Over 300 seeds the z-scores err/se have a standard deviation in [0.8, 1.3] and
    |z| > 2 in 2% to 12% of the cases, at 10, 30 and 100 pairs (n = 10). The linear model is
    additive, so every antithetic pair is exact: error and se are both at rounding level."""
    n = 10
    for name, table in _model_tables(n).items():
        exact = _truth.shapley(table)
        game = games.table_game(table)
        for k in (10, 30, 100):
            z = []
            for seed in range(300):
                res = sampling._estimate(game, n, k, seed)
                err, se = res.values - exact, res.params["standard_error"]
                if name == "linear":
                    assert np.abs(err).max() <= 1e-12 and np.abs(se).max() <= 1e-12
                    continue
                assert np.isfinite(se).all()
                live = se > 1e-12 * max(1.0, np.abs(exact).max())
                z.extend(err[live] / se[live])
            if name == "linear":
                continue
            z = np.asarray(z)
            assert len(z) >= 0.9 * 300 * n, (name, k, len(z))
            assert 0.8 <= z.std() <= 1.3, (name, k, z.std())
            assert 0.02 <= np.mean(np.abs(z) > 2) <= 0.12, (name, k, np.mean(np.abs(z) > 2))


def _reference_pairs(n: int, budget: int, seed) -> int:
    """The pair search written as a loop over Python sets (the rule n_pairs_for_budget implements)."""
    seen = {r.tobytes() for r in np.packbits(sampling._d11(n), axis=1)}
    gen = sampling._orders(n, seed)
    k, still = 0, 0
    while True:
        before = len(seen)
        pair = np.array([next(gen), next(gen)], dtype=np.intp)
        seen.update(r.tobytes() for r in sampling._packed_prefixes(pair))
        k += 1
        if len(seen) > budget:
            return k - 1
        still = still + 1 if len(seen) == before else 0
        if k >= 2 and (k >= budget // 2 or still >= max(n, 10)):
            return k


def test_pair_search_matches_reference_and_is_fast():
    """Choose(goal='rough') took 0.8 s at budget 1e6 and 4 s at 4e6 (n = 45)."""
    import time
    from shapcub._common import BudgetError
    rng = np.random.default_rng(1)
    for n in (1, 2, 3, 4, 5, 8, 13, 45, 70):
        for seed in (None, 7):
            for budget in sorted({1, 4, 14, 6 * n - 10, *rng.integers(1, 60 * n + 100, 5).tolist()}):
                try:
                    k = sampling.n_pairs_for_budget(n, int(budget), seed)
                except BudgetError:
                    k = -1
                ref = _reference_pairs(n, int(budget), seed)
                assert k == (ref if ref >= 2 else -1), (n, seed, budget)
                if k > 0:
                    assert sampling._search(n, int(budget), seed) == (k, _size(n, k, seed))
    t = time.perf_counter()
    assert sampling.n_pairs_for_budget(45, 4_000_000, None) == 53_172
    assert time.perf_counter() - t < 2.0


def test_budget_for_standard_error():
    for n in (4, 5, 10, 45):
        for seed in (None, 3):
            b = sampling._budget_for_se(n, seed)
            assert sampling.n_pairs_for_budget(n, b, seed) >= 10
            if b > 20:
                assert sampling.n_pairs_for_budget(n, b - 1, seed) < 10


def test_plan_is_fast_and_notes_too_few_pairs():
    """Choose(goal='rough') took 0.8 s at budget 1e6 and 4 s at 4e6 (n = 45) in the
    sampler's pair search; and a plan with fewer than 10 pairs said nothing about the error."""
    import time
    from shapcub import planning
    for budget, k in ((1_000_000, 12_881), (4_000_000, 53_172)):
        t = time.perf_counter()
        p = planning.choose(45, goal="rough", budget=budget)
        assert time.perf_counter() - t < 2.0
        assert p.params["n_pairs"] == k and p.n_evaluations == sampling._search(45, budget, None)[1] <= budget
    p = planning.choose(10, budget=60)                                  # 2 pairs
    assert (p.method, p.params["n_pairs"]) == ("permutation", 2)
    b = sampling._budget_for_se(10, None)
    assert f"only 2 sample pairs: the sampling error cannot be estimated; a budget of at least {b:,} gives 10 pairs" \
        in p.notes
    assert planning.choose(10, method="permutation", budget=b).params["n_pairs"] >= 10
