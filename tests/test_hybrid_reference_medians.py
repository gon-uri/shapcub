"""Regression against reference medians of an independent implementation (random t-additive games,
n = 16).

The games are generated with a fixed random stream (seed 0, 400 terms per game, column
assignment drawn after each game); the reference medians are the errors
|phi_hat - phi|^2 / |phi|^2 of that implementation, median over 3 games.
"""
import numpy as np
import pytest

import shapcub as sc
from shapcub import designs, games

REFERENCE_MEDIANS = {  # t: (H(2,2), H(3,2), hybrid, OA-Simpson)
    5: (3.981e-03, None, 6.625e-05, 4.026e-04),
    6: (5.104e-02, 1.693e-03, 2.020e-04, 3.553e-03),
    8: (3.499e-01, 4.964e-02, 4.607e-04, 1.962e-02),
    12: (1.632e00, 2.824e-01, 2.697e-03, 7.153e-02),
}


@pytest.fixture(scope="module")
def errors_of_rules():
    n = 16
    rng = np.random.default_rng(0)
    array = designs.oa_strength5(16)
    errors = {}
    for t in (4, 5, 6, 8, 12):
        for _ in range(3):
            terms, coef = [], []
            for _ in range(400):
                k = rng.integers(1, t + 1)
                terms.append(tuple(rng.choice(n, k, replace=False)))
                coef.append(rng.standard_normal())
            game = games.DividendGame(n, terms, coef)
            exact = game.shapley_values()
            A = array[:, rng.permutation(16)]
            estimates = (
                sc.hermite(game, n, 2, 2).values,
                sc.hermite(game, n, 3, 2).values,
                sc.hybrid(game, n, array=A).values,
                sc.simpson_oa(game, n, array=A).values,
            )
            errors.setdefault(t, []).append(
                [float(np.sum((p - exact) ** 2) / np.sum(exact**2)) for p in estimates]
            )
    return {t: np.median(np.array(v), axis=0) for t, v in errors.items()}


def test_exact_on_order4(errors_of_rules):
    assert errors_of_rules[4].max() < 1e-24


def test_h32_exact_on_order5(errors_of_rules):
    assert errors_of_rules[5][1] < 1e-24


@pytest.mark.parametrize("t", sorted(REFERENCE_MEDIANS))
def test_medians_match_the_reference(errors_of_rules, t):
    for got, ref in zip(errors_of_rules[t], REFERENCE_MEDIANS[t]):
        if ref is not None:
            assert got == pytest.approx(ref, rel=2e-3)


# --------------------------------------------------------------------------- n = 30 and 101
# Reference values: an independent implementation of the rules (with its own BCH arrays) was run
# on these very games and agreed with the package to 2e-14 in every value and exactly in every count.
# The seeded calls draw n of the 32 / 128 array columns.
PINNED = {  # (n, seed): {rule: (distinct coalitions, error)}
    (30, 0): {"hybrid": (2978, 6.311977e-05), "simpson_oa": (2108, 7.402933e-03), "ffd_rd": (1984, 1.129333e-02)},
    (30, 1): {"hybrid": (2978, 7.931897e-05), "simpson_oa": (2108, 7.281737e-03), "ffd_rd": (1984, 1.097561e-02)},
    (101, 0): {"hybrid": (43070, 6.817664e-05), "simpson_oa": (32970, 1.142623e-02), "ffd_rd": (26112, 1.206220e-02)},
}
PINNED_H22 = {30: (932, 1.336232e-01), 101: (10304, 2.127391e-01)}


@pytest.mark.parametrize("n,seed", sorted(PINNED))
def test_sparse_order8_game_matches_the_reference_implementation(n, seed):
    game = games.random_k_additive(n, 8, seed=0, n_terms=300)
    exact = game.shapley_values()
    nmse = lambda r: float(np.sum((r.values - exact) ** 2) / np.sum(exact**2))  # noqa: E731
    results = {"hybrid": sc.hybrid(game, n, seed=seed), "simpson_oa": sc.simpson_oa(game, n, seed=seed),
               "ffd_rd": sc.ffd_rd(game, n, seed=seed)}
    for name, (count, error) in PINNED[n, seed].items():
        assert results[name].n_evaluations == count, name
        assert nmse(results[name]) == pytest.approx(error, rel=1e-5), name
    h22 = sc.hermite(game, n, 2, 2)
    assert h22.n_evaluations == PINNED_H22[n][0] and nmse(h22) == pytest.approx(PINNED_H22[n][1], rel=1e-5)
    # the same numbers through the explicit wide-array route
    wide = designs.oa_strength5(32 if n == 30 else 128)
    explicit = sc.hybrid(game, n, array=wide, seed=seed, check_array=False)
    assert np.array_equal(explicit.values, results["hybrid"].values)
