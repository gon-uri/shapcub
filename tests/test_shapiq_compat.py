import warnings

import numpy as np
import pytest

shapiq = pytest.importorskip("shapiq")
compat = pytest.importorskip("shapcub.shapiq_compat")

import shapcub as sc  # noqa: E402
from shapcub import designs, games, theory  # noqa: E402

N = 12


def _sv(iv, n=N):
    return np.array([iv[(i,)] for i in range(n)])


@pytest.fixture()
def game():
    return games.random_k_additive(N, 4, seed=0)


def test_is_a_shapiq_approximator(game):
    for ap in (compat.HermiteSHAP(N), compat.HybridSHAP(N)):
        assert isinstance(ap, shapiq.approximator.base.Approximator)
        assert ap.index == "SV" and ap.max_order == 1


def test_hermite_shap_full_budget(game):
    c = games.CountingGame(game)
    ap = compat.HermiteSHAP(N, a=2, b=2)
    assert ap.required_budget() == N * N + N + 2 == 158
    with warnings.catch_warnings():
        warnings.simplefilter("error")             # no warning when the budget suffices
        iv = ap.approximate(158, c)
    assert isinstance(iv, shapiq.InteractionValues)
    assert iv.index == "SV" and iv.max_order == 1 and iv.n_players == N
    assert np.abs(_sv(iv) - game.shapley_values()).max() < 1e-9
    assert iv.estimation_budget == 158 == c.n_distinct
    assert np.isclose(iv.baseline_value, game.constant)
    assert ap.last_result_.rule == "hermite(2,2)" and ap.last_result_.levels


def test_larger_budget_is_not_spent(game):
    c = games.CountingGame(game)
    iv = compat.HermiteSHAP(N)(budget=10_000, game=c)
    assert c.n_distinct == 158 and iv.estimation_budget == 158


@pytest.mark.parametrize("budget,rule,cost", [(157, "hermite(2,1)", 92), (100, "hermite(2,1)", 92),
                                              (91, "hermite(1,1)", 26), (26, "hermite(1,1)", 26)])
def test_hermite_shap_falls_back_with_warning(game, budget, rule, cost):
    c = games.CountingGame(game)
    ap = compat.HermiteSHAP(N, a=2, b=2)
    with pytest.warns(UserWarning, match="falling back to the end-layer rule"):
        iv = ap.approximate(budget, c)
    assert ap.last_result_.rule == rule
    assert c.n_distinct == cost == iv.estimation_budget
    assert c.n_distinct <= budget and c.max_multiplicity == 1


def test_hybrid_shap_full_budget(game):
    c = games.CountingGame(game)
    ap = compat.HybridSHAP(N, random_state=3)
    need = ap.required_budget()
    # random_state=3 draws 12 of the 16 columns: counted after the column selection
    assert need == theory.n_evaluations("hybrid", N, seed=3) == 410
    assert compat.HybridSHAP(N).required_budget() == theory.n_evaluations("hybrid", N) == 412
    iv = ap.approximate(need, c)
    assert np.abs(_sv(iv) - game.shapley_values()).max() < 1e-9
    assert c.n_distinct == need == iv.estimation_budget and c.max_multiplicity == 1
    assert ap.last_result_.rule == "hybrid"


@pytest.mark.parametrize("budget,rule,cost", [(411, "simpson_oa", 280), (280, "simpson_oa", 280),
                                              (279, "hermite(2,2)", 158), (158, "hermite(2,2)", 158),
                                              (157, "hermite(2,1)", 92), (40, "hermite(1,1)", 26)])
def test_hybrid_shap_fallback_chain(game, budget, rule, cost):
    # hybrid (412) -> shared-array Simpson rule (280, also exact to order 4) -> end layers
    c = games.CountingGame(game)
    ap = compat.HybridSHAP(N)
    with pytest.warns(UserWarning, match=r"budget \d+ is below the 412 coalitions") as record:
        iv = ap.approximate(budget, c)
    assert ap.last_result_.rule == rule
    assert c.n_distinct == cost <= budget and c.n_distinct == iv.estimation_budget
    message = str(record[0].message)
    if rule == "simpson_oa":
        assert "shared-array Simpson rule with 280 coalitions" in message
        assert np.abs(_sv(iv) - game.shapley_values()).max() < 1e-9      # still exact on order 4
    else:
        assert f"H({rule[8]},{rule[10]}) with {cost} coalitions" in message


def test_hybrid_fallback_to_simpson_is_more_accurate_than_h22():
    # at n = 16: at 288 values the Simpson rule beats H(2,2) (274 values)
    n = 16
    errs = {"simpson_oa": [], "hermite(2,2)": []}
    for rep_ in range(3):
        g = games.random_k_additive(n, 8, seed=rep_, n_terms=400)
        exact = g.shapley_values()
        for budget in (400, 287):
            ap = compat.HybridSHAP(n, random_state=rep_)
            with pytest.warns(UserWarning):
                iv = ap.approximate(budget, g)
            assert iv.estimation_budget <= budget
            errs[ap.last_result_.rule].append(float(np.sum((_sv(iv, n) - exact) ** 2) / np.sum(exact**2)))
    assert len(errs["simpson_oa"]) == len(errs["hermite(2,2)"]) == 3
    assert np.median(errs["simpson_oa"]) < np.median(errs["hermite(2,2)"]) / 3


def test_hermite_fallback_prefers_the_highest_exactness_order():
    # H(4,3) at n = 20 with budget 6300: H(4,1) (6217 values, order 5) is the most expensive
    # level that fits, but H(3,3) (2702 values, order 6) has the higher order and is used
    n = 20
    g = games.random_k_additive(n, 6, seed=0)
    assert theory.hermite_count(n, 4, 1) == 6217 and theory.hermite_count(n, 3, 3) == 2702
    ap = compat.HermiteSHAP(n, a=4, b=3)
    with pytest.warns(UserWarning, match=r"H\(3,3\) with 2702 coalitions, the level of the highest"):
        iv = ap.approximate(6300, g)
    assert ap.last_result_.rule == "hermite(3,3)" and iv.estimation_budget == 2702
    assert np.abs(_sv(iv, n) - g.shapley_values()).max() < 1e-9     # exact: the game has order 6
    # among levels of equal order the most balanced one: H(2,2) rather than H(3,1) or H(1,3)
    ap = compat.HermiteSHAP(n, a=3, b=3)
    with pytest.warns(UserWarning):
        ap.approximate(theory.hermite_count(n, 3, 1) + 5, g)
    assert ap.last_result_.rule == "hermite(2,2)"
    # the chosen level never has a lower order than any level that fits
    for budget in range(42, 9000, 97):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ap = compat.HermiteSHAP(n, a=4, b=3)
            ap.approximate(budget, g)
        fits = [aa + bb for aa in range(1, 5) for bb in range(1, 4) if theory.hermite_count(n, aa, bb) <= budget]
        assert ap.last_result_.exact_order == max(fits) and ap.last_result_.n_evaluations <= budget


def test_constructor_rejects_what_the_rules_cannot_do():
    for cls in (compat.HermiteSHAP, compat.HybridSHAP):
        for bad in (dict(index="k-SII", max_order=2), dict(index="SII"), dict(max_order=2),
                    dict(top_order=True)):
            with pytest.raises(ValueError, match="only estimates Shapley values"):
                cls(N, **bad)
        with pytest.raises(TypeError):
            cls(N, pairing_trick=True)                 # unknown keywords are not swallowed
        ap = cls(N, index="SV", max_order=1, top_order=False, random_state=0)   # shapiq_benchmark's call
        assert ap.index == "SV" and ap.max_order == 1
    with pytest.raises(TypeError):
        compat.HermiteSHAP(N, a=2.5)
    with pytest.raises(ValueError):
        compat.HermiteSHAP(N, a=0)
    A = designs.oa_strength5(16)
    with pytest.raises(ValueError, match="0/1"):
        compat.HybridSHAP(N, array=2 * A.astype(int) - 1)
    with pytest.raises(ValueError, match="strength"):
        compat.HybridSHAP(N, array=np.random.default_rng(0).random((64, N)) < 0.5)
    with pytest.raises(ValueError, match="at least n"):
        compat.HybridSHAP(N, array=designs.oa_strength5(8))
    compat.HybridSHAP(N, array=np.random.default_rng(0).random((64, N)) < 0.5, check_array=False)


def test_wide_array_and_seed_are_counted_after_column_selection(game):
    wide = designs.oa_strength5(16)
    for seed in (None, 0, 5):
        ap = compat.HybridSHAP(N, array=wide, random_state=seed)
        need = ap.required_budget()
        assert need == theory.n_evaluations("hybrid", N, array=wide, seed=seed)
        c = games.CountingGame(game)
        iv = ap.approximate(need, c)
        assert c.n_distinct == need == iv.estimation_budget and c.max_multiplicity == 1
        assert np.abs(_sv(iv) - game.shapley_values()).max() < 1e-9
        direct = sc.hybrid(game, N, array=wide, seed=seed)
        assert np.array_equal(ap.last_result_.values, direct.values)


def test_equality_hash_and_repr_distinguish_the_rules():
    H, Y = compat.HermiteSHAP, compat.HybridSHAP
    assert H(N) == H(N) and hash(H(N)) == hash(H(N))
    assert H(N) != Y(N) and H(N) != H(N, a=3, b=2) and H(N, a=2, b=1) != H(N, a=1, b=2)
    assert H(N) != H(N, efficient=True) and Y(N) != Y(N, random_state=1)
    assert Y(N) == Y(N) and Y(N, array=designs.oa_strength5(16)) != Y(N)
    assert Y(N, array=designs.oa_strength5(16)) == Y(N, array=designs.oa_strength5(16).astype(int))
    assert H(N) != shapiq.KernelSHAP(N) and len({H(N), H(N), H(N, a=3, b=2), Y(N)}) == 3
    assert repr(H(N, a=3, b=2)) == "HermiteSHAP(n=12, a=3, b=2, random_state=None)"
    assert repr(Y(N, random_state=4, efficient=True)) == "HybridSHAP(n=12, array=None, random_state=4, efficient=True)"
    assert "256 x 16" in repr(Y(N, array=designs.oa_strength5(16)))
    with pytest.raises(TypeError):
        H(N) == 3  # noqa: B015  (same behaviour as shapiq's base class)


def test_efficient_option_and_batch_size():
    g = games.random_k_additive(N, 8, seed=1)                   # outside every class
    total = float(g(np.ones((1, N), bool))[0] - g(np.zeros((1, N), bool))[0])
    for cls in (compat.HermiteSHAP, compat.HybridSHAP):
        plain = cls(N).approximate(1000, g)
        ap = cls(N, efficient=True)
        eff = ap.approximate(1000, g)
        assert abs(_sv(plain).sum() - total) > 1e-3             # not efficient off the class ...
        assert abs(_sv(eff).sum() - total) < 1e-9               # ... unless asked for
        assert np.allclose(_sv(eff), ap.last_result_.efficient_values())
        assert np.allclose(_sv(plain), ap.last_result_.values)
        c = games.CountingGame(g)
        batched = cls(N, batch_size=50)
        iv = batched.approximate(1000, c)
        assert c.n_calls == int(np.ceil(iv.estimation_budget / 50)) and c.max_multiplicity == 1
        assert np.allclose(_sv(iv), _sv(plain), rtol=0, atol=1e-12)


def test_large_default_array_is_not_built_for_small_budgets(monkeypatch):
    # n = 300 would need the 524 288 x 512 array; budgets below Rao's bound never build it
    n = 300
    g = games.random_k_additive(n, 2, seed=0, n_terms=50)

    def boom(*args, **kwargs):
        raise AssertionError("the mother array must not be built")

    monkeypatch.setattr(designs, "oa_strength5_mother", boom)
    ap = compat.HybridSHAP(n)                                    # the cost is computed lazily
    with pytest.warns(UserWarning, match=r"falling back to the end-layer rule H\(1,1\)"):
        iv = ap.approximate(5000, g)
    assert iv.estimation_budget == 2 * n + 2
    assert np.abs(_sv(iv, n) - g.shapley_values()).max() < 1e-9


def test_metadata_matches_kernelshap(game):
    ours = compat.HybridSHAP(N, random_state=0).approximate(1000, game)
    ref = shapiq.KernelSHAP(n=N, random_state=0).approximate(1000, game)
    for field in ("index", "min_order", "max_order", "n_players", "estimated"):
        assert getattr(ours, field) == getattr(ref, field), field
    assert ours.interaction_lookup == ref.interaction_lookup
    assert ours.values.shape == ref.values.shape
    assert np.isclose(ours.baseline_value, ref.baseline_value) and np.isclose(ours[()], ref[()])
    assert ours.estimation_budget == 410 and ref.estimation_budget == 1000   # budget used, not requested
    assert np.abs(_sv(ours) - game.shapley_values()).max() < 1e-9


def test_shapiq_internals_used_by_the_wrappers_exist():
    # smoke test for a shapiq update: the wrappers rely on these names
    import inspect

    from shapiq.approximator.base import Approximator
    from shapiq.interaction_values import InteractionValues

    init = inspect.signature(Approximator.__init__).parameters
    assert {"n", "max_order", "index", "top_order", "random_state"} <= set(init)
    made = inspect.signature(InteractionValues.__init__).parameters
    assert {"values", "index", "interaction_lookup", "baseline_value", "min_order", "max_order",
            "n_players", "estimated", "estimation_budget", "target_index"} <= set(made)
    ap = compat.HermiteSHAP(5)
    assert isinstance(ap.approximation_index, str) and ap._random_state is None
    assert set(ap._interaction_lookup) == {()} | {(i,) for i in range(5)}
    iv = ap.approximate(100, games.random_k_additive(5, 2, seed=0))
    assert iv.index == "SV" and iv.max_order == 1 and iv.min_order == 0


def test_shapiq_benchmark_runner():
    bench_mod = pytest.importorskip("shapiq_benchmark")
    soum = pytest.importorskip("shapiq_games").SOUM
    bench = bench_mod.Benchmark(soum(n=10, n_basis_games=20, random_state=0))
    approximators = {"HermiteSHAP": compat.HermiteSHAP, "HybridSHAP": compat.HybridSHAP,
                     "KernelSHAP": shapiq.KernelSHAP}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = bench_mod.run(bench, approximators, budgets=[112, 400], index="SV", order=1, seeds=[0, 1])
        unsupported = bench_mod.run(bench, {"HermiteSHAP": compat.HermiteSHAP, "HybridSHAP": compat.HybridSHAP},
                                    budgets=[400], index="k-SII", order=2)
    assert len(res) == 12 and (res["status"] == "ok").all()
    assert np.isfinite(res["mse"]).all()
    assert (unsupported["status"] == "unsupported").all()
    # at 400 values the hybrid (<= 368 used) is far more accurate than H(2,2) (112 used)
    mse = res.groupby(["approximator", "budget"])["mse"].mean()
    assert mse["HybridSHAP", 400] < mse["HermiteSHAP", 400] / 10


def test_tabular_explainer_and_marginal_imputer():
    pytest.importorskip("sklearn")
    from sklearn.datasets import load_diabetes
    from sklearn.ensemble import RandomForestRegressor

    X, y = load_diabetes(return_X_y=True)
    n = X.shape[1]
    model = RandomForestRegressor(n_estimators=10, max_depth=4, random_state=0, n_jobs=1).fit(X[:200], y[:200])
    # (1) directly on shapiq's MarginalImputer game: depth-4 trees give an order-4 game
    imputer = shapiq.imputer.MarginalImputer(model=model.predict, data=X[:200], x=X[300],
                                             sample_size=20, random_state=0)
    exact = shapiq.ExactComputer(imputer)("SV", 1)
    for ap in (compat.HybridSHAP(n, random_state=0), compat.HermiteSHAP(n)):
        c = games.CountingGame(imputer)
        iv = ap.approximate(600, c)
        assert c.n_distinct == iv.estimation_budget == ap.required_budget() <= 600
        scale = max(abs(exact[(i,)]) for i in range(n))
        assert max(abs(iv[(i,)] - exact[(i,)]) for i in range(n)) < 1e-8 * scale
        assert np.isclose(iv.baseline_value, exact.baseline_value)
    # (2) through TabularExplainer.explain and explain_X
    for ap in (compat.HybridSHAP(n, random_state=0), compat.HermiteSHAP(n)):
        explainer = shapiq.TabularExplainer(model=model.predict, data=X[:200], index="SV", max_order=1,
                                            approximator=ap, imputer="marginal", sample_size=20,
                                            random_state=0)
        iv = explainer.explain(X[300], budget=600)
        assert iv.index == "SV" and iv.max_order == 1 and iv.n_players == n
        assert iv.estimation_budget == ap.required_budget() <= 600
        ivs = explainer.explain_X(X[300:302], budget=600)
        assert len(ivs) == 2 and all(v.estimation_budget <= 600 for v in ivs)


@pytest.mark.parametrize("budget", range(2, 30, 3))
def test_tiny_budgets_never_exceeded(game, budget):
    for ap in (compat.HermiteSHAP(N), compat.HybridSHAP(N)):
        c = games.CountingGame(game)
        with pytest.warns(UserWarning):
            iv = ap.approximate(budget, c)
        assert c.n_distinct <= budget
        sv = _sv(iv)
        if budget < 2 * N + 2:                     # uniform split of v(N) - v(empty)
            assert c.n_distinct == 2
            assert np.allclose(sv, sv[0])
            full, empty = game(np.ones((1, N), bool))[0], game(np.zeros((1, N), bool))[0]
            assert np.isclose(sv.sum(), full - empty)


def test_budget_below_two_raises(game):
    with pytest.raises(ValueError):
        compat.HermiteSHAP(N).approximate(1, game)


@pytest.mark.parametrize("budget", [2, 25, 26, 27, 91, 92, 157, 158, 159, 411, 412, 413, 5000])
def test_budget_is_respected_for_every_budget(game, budget):
    for ap in (compat.HermiteSHAP(N, a=3, b=2), compat.HybridSHAP(N, random_state=1)):
        c = games.CountingGame(game)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            iv = ap.approximate(budget, c)
        assert c.n_distinct <= budget
        assert iv.estimation_budget == c.n_distinct


def test_with_a_shapiq_game_and_exact_computer():
    base = games.random_k_additive(8, 4, seed=5)

    class Wrapped(shapiq.Game):
        def __init__(self):
            super().__init__(n_players=8, normalize=False)

        def value_function(self, coalitions):
            return base(coalitions)

    game = Wrapped()
    exact = shapiq.ExactComputer(game)("SV", 1)
    for ap, budget in ((compat.HermiteSHAP(8), 74), (compat.HybridSHAP(8), 200)):
        iv = ap.approximate(budget, game)
        assert max(abs(iv[(i,)] - exact[(i,)]) for i in range(8)) < 1e-9
