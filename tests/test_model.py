"""The rules on a real model: a scikit-learn random forest on the 10 diabetes features."""
import numpy as np
import pytest

import shapcub as sc
from shapcub import games

from conftest import rel_err

sklearn = pytest.importorskip("sklearn")


def _forest_game(max_depth, seed=0):
    from sklearn.datasets import load_diabetes
    from sklearn.ensemble import RandomForestRegressor

    X, y = load_diabetes(return_X_y=True)
    model = RandomForestRegressor(n_estimators=20, max_depth=max_depth, random_state=seed, n_jobs=1)
    model.fit(X[:300], y[:300])
    rng = np.random.default_rng(seed)
    background = X[rng.choice(300, 20, replace=False)]
    return games.ImputationGame(model.predict, X[400], background)


@pytest.fixture(scope="module")
def shallow():
    game = _forest_game(max_depth=4)
    return game, games.exact_shapley_bruteforce(game, 10)


@pytest.fixture(scope="module")
def deep():
    game = _forest_game(max_depth=None)
    return game, games.exact_shapley_bruteforce(game, 10)


def test_depth4_forest_is_an_order4_game(shallow):
    # every root-to-leaf path uses at most 4 features, so dividends above size 4 vanish and
    # all order-4 rules must reproduce the brute-force Shapley values
    game, exact = shallow
    n = 10
    results = {
        "H(2,2)": sc.hermite(game, n, 2, 2),
        "H(3,2)": sc.hermite(game, n, 3, 2),
        "simpson_oa": sc.simpson_oa(game, n, seed=0),
        "hybrid": sc.hybrid(game, n, seed=0),
        "ffd_rd": sc.ffd_rd(game, n, seed=0),
    }
    for name, r in results.items():
        assert rel_err(r.values, exact) <= 1e-9, name
        assert abs(r.efficiency_gap) <= 1e-9 * abs(r.grand_value - r.empty_value), name
    assert results["H(2,2)"].n_evaluations == 112
    # lower-order rules are not exact on it, and their efficiency gap says so
    low = sc.hermite(game, n, 1, 1)
    assert rel_err(low.values, exact) > 1e-3
    assert abs(low.efficiency_gap) > 1e-3 * abs(low.grand_value - low.empty_value)


def test_deep_forest_agrees_with_bruteforce(deep):
    game, exact = deep
    n = 10
    nmse = lambda r: float(np.sum((r.values - exact) ** 2) / np.sum(exact**2))  # noqa: E731
    # complete enumeration through the end layers: exact for any game
    full = sc.hermite(game, n, 5, 5)
    assert full.n_evaluations == 1024
    assert rel_err(full.values, exact) <= 1e-9
    # beyond the exactness class: small but non-zero errors
    hyb = sc.hybrid(game, n)                      # first 10 columns of the 16-column array
    assert hyb.n_evaluations == 340
    assert 0 < nmse(hyb) < 1e-4
    hyb = sc.hybrid(game, n, seed=0)              # 10 columns drawn from the 16
    assert hyb.n_evaluations == sc.theory.n_evaluations("hybrid", n, seed=0) <= 256 + 112
    assert 0 < nmse(hyb) < 1e-4
    assert 0 < nmse(sc.simpson_oa(game, n, seed=0)) < 1e-3
    assert 0 < nmse(sc.ffd_rd(game, n, seed=0)) < 1e-3
    assert 0 < nmse(sc.hermite(game, n, 2, 2)) < 1e-2
    assert 0 < nmse(sc.hermite(game, n, 3, 2)) < 1e-4
