import numpy as np
import pytest

from shapcub import games

from conftest import rel_err


def test_dividend_game_matches_bruteforce():
    n = 9
    g = games.random_k_additive(n, 5, seed=0, n_terms=60)
    table = games.game_table(g, n)
    assert table.shape == (512,)
    assert np.isclose(table[0], g.constant)
    assert rel_err(games.exact_shapley_from_table(table), g.shapley_values()) < 1e-12
    assert rel_err(games.exact_shapley_bruteforce(g, n), g.shapley_values()) < 1e-12
    M = g.dividend_layer_sums()
    assert np.isclose(M[1:].sum() + M[0], g(np.ones((1, n), bool))[0])
    assert g.order == 5 and g.n_players == n


def test_dividend_game_explicit():
    g = games.DividendGame(4, [(0,), (0, 1), (1, 2, 3)], [1.0, 2.0, 3.0], constant=0.5)
    c = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [0, 1, 1, 1]], dtype=bool)
    assert np.allclose(g(c), [0.5, 1.5, 3.5, 6.5, 3.5])
    assert np.allclose(g.shapley_values(), [2.0, 2.0, 1.0, 1.0])
    assert np.allclose(g(c[1]), [1.5])            # a single coalition as a 1-d array
    with pytest.raises(ValueError):
        g(np.zeros((2, 5), bool))
    with pytest.raises(ValueError):
        games.DividendGame(3, [(0, 5)], [1.0])


def test_table_game_roundtrip():
    rng = np.random.default_rng(0)
    table = rng.standard_normal(1 << 7)
    g = games.table_game(table)
    assert g.n == 7
    assert np.array_equal(games.game_table(g, 7), table)
    c = np.zeros((1, 7), bool)
    c[0, [0, 3]] = True
    assert g(c)[0] == table[1 + 8]                 # bit i <-> player i
    exact = g.shapley_values()
    assert np.isclose(exact.sum(), table[-1] - table[0])   # efficiency
    with pytest.raises(ValueError):
        games.table_game(np.zeros(12))


def test_bruteforce_on_known_games():
    n = 7
    maj = games.threshold_game(n, 4)
    assert np.allclose(games.exact_shapley_bruteforce(maj, n), 1.0 / n)
    unanimity = games.DividendGame(6, [(1, 2, 4)], [3.0])
    assert np.allclose(games.exact_shapley_bruteforce(unanimity, 6), [0, 1, 1, 0, 1, 0])


def test_counting_game():
    g = games.random_k_additive(6, 2, seed=0)
    c = games.CountingGame(g)
    a = np.eye(6, dtype=bool)
    assert np.array_equal(c(a), g(a))
    c(a[:2])
    assert (c.n_calls, c.n_rows, c.n_distinct, c.max_multiplicity) == (2, 8, 6, 2)


def test_imputation_game():
    rng = np.random.default_rng(0)
    beta = rng.standard_normal(5)
    x, bg = rng.standard_normal(5), rng.standard_normal((7, 5))
    g = games.ImputationGame(lambda Z: Z @ beta, x, bg, batch_rows=20)
    # linear model: Shapley values are beta_i (x_i - mean background_i)
    exact = games.exact_shapley_bruteforce(g, 5)
    assert np.allclose(exact, beta * (x - bg.mean(0)))


def test_random_k_additive_seed_keyword_and_alias():
    a = games.random_k_additive(8, 4, seed=3)
    b = games.random_k_additive(8, 4, rng=3)                  # backward-compatible alias
    c = games.random_k_additive(8, 4, np.random.default_rng(3))
    assert a.terms == b.terms == c.terms and np.array_equal(a.coefficients, b.coefficients)
    assert a.constant == b.constant == c.constant and a.order == 4
    with pytest.raises(TypeError):
        games.random_k_additive(8, 4, seed=1, rng=2)
    # seed=None draws a new game each time (unlike the rules, where None = no random choice)
    x, y = games.random_k_additive(8, 4), games.random_k_additive(8, 4)
    assert not np.array_equal(x.coefficients, y.coefficients)
