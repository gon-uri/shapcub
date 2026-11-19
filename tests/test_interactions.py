"""Tests of shapcub.interactions against brute force from the 2^n table (_truth).

Stores are the test helpers' FactoryStore (coalitions recorded while run_rule plays the game), so every
quantity is checked as a store lookup: a coalition the method did not evaluate raises
MissingCoalitionError. For n > 63 (bitmask keys overflow) a small packed-bytes store is used.
"""
from __future__ import annotations

import numpy as np
import pytest

import _factory
import _truth
from shapcub import designs, games, interactions, rules, sampling, theory
from shapcub._common import MissingCoalitionError
from shapcub._types import Quantities

TOL = 1e-10
METHODS = ["hybrid", "hermite(1,1)", "hermite(2,1)", "hermite(1,2)", "hermite(2,2)", "hermite(3,2)",
           "hermite(2,3)", "permutation", "enumeration"]
FIELDS = ["alone", "full_context", "dg0", "dg1", "pair_absent", "pair_present", "pair_mid", "banzhaf_mid",
          "pair_trapezoid", "pair_simpson", "pair_index", "exact_values", "exact_pairs"]


def run(table: np.ndarray, method: str, *, seed=0, interactions_: bool = True):
    """(quantities, result, store, plan) of a method run on a table game through run_rule."""
    n = _truth.n_players(table)
    rec = _factory._Recorder(games.table_game(table), n)
    plan = _factory.make_plan(n, method, seed=seed, n_evaluations=1)
    res = interactions.run_rule(plan, rec)
    store = rec.store(1)
    return interactions.compute(store, plan, res, interactions=interactions_), res, store, plan


def scale_of(table: np.ndarray) -> float:
    return max(1.0, float(np.abs(_truth.moebius(table)[1:]).max()))


def close(a, b, scale: float = 1.0) -> bool:
    return float(np.abs(np.asarray(a) - np.asarray(b)).max()) <= TOL * scale


class BytesStore:
    """Minimal duck-typed store for any n: packed-row dictionary (tests with n > 63)."""

    def __init__(self, coalitions: np.ndarray, values: np.ndarray) -> None:
        self._rows = {r.tobytes(): k for k, r in enumerate(np.packbits(coalitions, axis=1))}
        self.raw = np.asarray(values, dtype=np.float64).reshape(-1, 1)
        n = coalitions.shape[1]
        self.v_empty = self.raw[self._rows[np.packbits(np.zeros((1, n), bool), axis=1)[0].tobytes()]]

    def centred(self, coalitions: np.ndarray, column: int = 0) -> np.ndarray:
        try:
            idx = [self._rows[r.tobytes()] for r in np.packbits(coalitions, axis=1)]
        except KeyError:
            raise MissingCoalitionError("not evaluated") from None
        return self.raw[idx, column] - self.v_empty[column]


def _table_games(count: int, *, n_lo: int = 4, n_hi: int = 16, orders=None, seed: int = 0):
    """Seeded loop of table games with v(empty) offset 1e3: (n, order, table)."""
    rng = np.random.default_rng(seed)
    for s in range(count):
        n = int(rng.integers(n_lo, n_hi + 1))
        t = int(rng.integers(1, n + 1)) if orders is None else int(rng.choice(orders))
        g = games.random_k_additive(n, min(t, n), seed=1000 * seed + s, n_terms=60)
        yield n, min(t, n), _truth.table_of(g, n) + 1e3


# ------------------------------------------------------------------ array and rule dispatch
@pytest.mark.parametrize("n,seed", [(6, None), (10, 1), (16, 0), (30, 3)])
def test_array_for(n, seed):
    A = interactions.array_for(n, seed)
    np.testing.assert_array_equal(A, designs.assign_columns(n, None, seed))
    assert A.dtype == bool and A.shape == (designs.oa_strength5_rows(n), n)
    assert interactions.array_for(n, seed) is A
    assert not A.flags.writeable


def test_node_keys_pinned():
    n = 9
    g = games.random_k_additive(n, 5, seed=0)
    hy = rules.hybrid(g, n, levels=True)
    assert set(hy.nodes) == {"g0", "dg0", "mid", "g1", "dg1"}
    assert all(v.shape == (n,) for v in hy.nodes.values())
    assert set(rules.simpson_oa(g, n).nodes) == {"g0", "mid", "g1"}
    for a, b in [(1, 1), (2, 1), (2, 3), (3, 2)]:
        h = rules.hermite(g, n, a, b)
        assert set(h.nodes) == {"d0", "d1"}
        assert h.nodes["d0"].shape == (a, n) and h.nodes["d1"].shape == (b, n)
    assert {lev.rule for lev in hy.levels} == {"hermite(1,1)", "hermite(2,1)", "hermite(1,2)", "hermite(2,2)",
                                               "simpson_oa"}


@pytest.mark.parametrize("n", [6, 10, 16, 30])
@pytest.mark.parametrize("seed", [None, 0, 1])
def test_run_rule_hybrid_uses_array_for(n, seed):
    """The probe design is the union of the end layers and the rows of array_for(n, seed)."""
    g = games.CountingGame(games.random_k_additive(n, 6, seed=2))
    plan = _factory.make_plan(n, "hybrid", seed=seed, n_evaluations=1)
    res = interactions.run_rule(plan, g)
    expected = np.concatenate([designs.end_layers(n, 2, 2), interactions.array_for(n, seed)])
    exp_keys = {r.tobytes() for r in np.packbits(expected, axis=1)}
    assert set(g.counts) == exp_keys
    assert g.n_calls == 1 and g.max_multiplicity == 1
    assert res.n_evaluations == len(exp_keys) == theory.n_evaluations("hybrid", n, seed=seed)
    np.testing.assert_allclose(res.values, rules.hybrid(g.game, n, seed=seed).values, rtol=0, atol=1e-12)
    assert res.params["seed"] == seed
    assert [lev.rule for lev in res.levels][-1] == "simpson_oa" and res.levels[-1].params["seed"] == seed
    if seed is not None and n >= 10:
        # array= together with seed= permutes the columns a second time (at n = 6 the 32-row array
        # is invariant under column permutations, so the hazard shows only from n = 10 on)
        twice = games.CountingGame(g.game)
        rules.hybrid(twice, n, array=interactions.array_for(n, seed), seed=seed, check_array=False)
        assert set(twice.counts) != exp_keys


def test_run_rule_dispatch_other_methods():
    n = 8
    g = games.random_k_additive(n, 4, seed=5)
    for a, b in [(1, 1), (2, 1), (2, 2), (3, 2)]:
        plan = _factory.make_plan(n, f"hermite({a},{b})", n_evaluations=1)
        res = interactions.run_rule(plan, g)
        np.testing.assert_array_equal(res.values, rules.hermite(g, n, a, b).values)
        assert res.rule == f"hermite({a},{b})" and (res.levels is not None)
    plan = _factory.make_plan(n, "permutation", seed=3, n_evaluations=1)
    res = interactions.run_rule(plan, g)
    assert res.params["n_pairs"] == _factory.PERMUTATION_PAIRS
    np.testing.assert_array_equal(res.values, sampling._estimate(g, n, _factory.PERMUTATION_PAIRS, 3).values)
    budget = len(sampling.antithetic_design(n, 5, 3)[0])
    plan_b = _factory.make_plan(n, "permutation", seed=3, n_evaluations=budget, params={"seed": 3})
    res_b = interactions.run_rule(plan_b, g)
    assert res_b.params["n_pairs"] == sampling.n_pairs_for_budget(n, budget, 3)
    res = interactions.run_rule(_factory.make_plan(n, "enumeration", n_evaluations=2 ** n), g)
    assert res.rule == "enumeration" and res.n_evaluations == 2 ** n
    np.testing.assert_allclose(res.values, games.exact_shapley_bruteforce(g, n), atol=1e-12)
    one = games.DividendGame(1, [(0,)], [2.5], constant=1.0)
    res = interactions.run_rule(_factory.make_plan(1, "trivial", n_evaluations=2), one)
    assert res.values.tolist() == [2.5] and res.n_evaluations == 2 and res.efficiency_gap == 0.0
    with pytest.raises(ValueError):
        interactions.run_rule(_factory.make_plan(3, "trivial", n_evaluations=2), g)


# ------------------------------------------------------------------ quantities against brute force
def test_compute_matches_bruteforce_every_method():
    """Property test: 60 seeded games of every order (offset v(empty) = 1e3), every method, every field."""
    for n, _, table in _table_games(60, n_hi=12, seed=1):
        sc = scale_of(table)
        for method in METHODS:
            seed = n % 3 if method in ("hybrid", "permutation") else 0
            q, _, _, _ = run(table, method, seed=seed)
            ref = _factory.quantities_from_table(table, method, seed=seed)
            assert q.n == n and abs(q.delta - ref.delta) <= TOL * sc
            for f in FIELDS:
                got, want = getattr(q, f), getattr(ref, f)
                assert (got is None) == (want is None), (method, n, f)
                if got is not None:
                    assert got.shape == want.shape and close(got, want, sc), (method, n, f)
            assert q.pair_index_rule == ref.pair_index_rule


def test_end_quantities_identities_every_game():
    """Identities from dividends, for every game: c - a = sum_j I_ij, E_ij = sum over T > {i,j}."""
    for n, _, table in _table_games(50, seed=2):
        sc = scale_of(table)
        q, _, _, _ = run(table, "hermite(2,2)")
        e = _truth.end_parts(table)
        assert close(q.alone, e["a"], sc) and close(q.full_context, e["c"], sc)
        assert close(q.dg0, e["d0"], sc) and close(q.dg1, e["d1"], sc)
        assert close(q.full_context - q.alone, _truth.interaction_index(table).sum(axis=1), sc)
        for M in (q.pair_absent, q.pair_present, q.pair_trapezoid, q.pair_index):
            assert np.array_equal(M, M.T) and not np.diag(M).any()


def test_banzhaf_mid_equals_rule_midpoint():
    for n, _, table in _table_games(20, seed=3):
        q, res, _, _ = run(table, "hybrid", seed=n % 2)
        assert close(q.banzhaf_mid, res.nodes["mid"], scale_of(table))


def test_exactness_on_classes():
    """Pair estimates are exact on order-3 games; enumeration on every game; values of each rule on its class."""
    for n, _, table in _table_games(50, orders=[1, 2, 3], seed=4):
        sc = scale_of(table)
        exact = _truth.interaction_index(table)
        for method in ("hybrid", "hermite(2,2)", "hermite(2,3)", "hermite(3,2)"):
            q, res, _, _ = run(table, method, seed=n % 3)
            assert close(q.pair_trapezoid, exact, sc), method
            assert close(q.pair_index, exact, sc), method
            if q.pair_simpson is not None:
                assert close(q.pair_simpson, exact, sc)
                assert close(q.pair_mid, _truth.pair_curve(table, 0.5), sc)
            assert close(res.values, _truth.shapley(table), sc)
    for n, _, table in _table_games(20, n_hi=10, seed=5):
        q, res, _, _ = run(table, "enumeration")
        sc = scale_of(table)
        assert close(q.exact_pairs, _truth.interaction_index(table), sc)
        assert close(q.exact_values, _truth.shapley(table), sc) and close(res.values, q.exact_values, sc)
        assert close(q.pair_index, q.exact_pairs, sc) and q.pair_index_rule == "exact"


def test_pair_estimates_not_exact_on_order_four():
    n = 9
    table = _truth.table_of(games.random_k_additive(n, 4, seed=8, n_terms=60), n)
    q, _, _, _ = run(table, "hybrid", seed=0)
    exact = _truth.interaction_index(table)
    assert np.abs(q.pair_trapezoid - exact).max() > 1e-6
    assert np.abs(q.pair_index - exact).max() > 1e-6


def test_multiset_array_n10_seed1():
    """Array quantities use the array rows with their repeats (224 distinct of 256)."""
    n = 10
    A = interactions.array_for(n, 1)
    distinct, _ = designs.unique_coalitions(A)
    assert len(A) == 256 and len(distinct) == 224
    for s in range(5):
        table = _truth.table_of(games.random_k_additive(n, 3, seed=s), n)
        q, _, _, _ = run(table, "hybrid", seed=1)
        exact = _truth.interaction_index(table)
        sc = scale_of(table)
        assert close(q.pair_mid, _truth.array_pair_midpoint(table, A), sc)
        assert close(q.banzhaf_mid, _truth.array_midpoint(table, A), sc)
        assert close(q.pair_simpson, exact, sc)
        assert np.abs(_truth.simpson_pairs(table, distinct) - exact).max() > 0.1  # the distinct-row mistake


def test_add_array_quantities_chunking_and_shape(monkeypatch):
    n = 12
    table = _truth.table_of(games.random_k_additive(n, 6, seed=1), n) + 1e3
    q, _, store, _ = run(table, "hybrid", seed=2)
    small = Quantities(n=n, delta=q.delta, alone=q.alone, full_context=q.full_context)
    monkeypatch.setattr(interactions, "_CHUNK_CELLS", 5 * n)
    interactions.add_array_quantities(small, store, interactions.array_for(n, 2), 0)
    sc = scale_of(table)
    assert close(small.pair_mid, q.pair_mid, sc) and close(small.banzhaf_mid, q.banzhaf_mid, sc)
    assert np.array_equal(small.pair_mid, small.pair_mid.T) and not np.diag(small.pair_mid).any()
    with pytest.raises(ValueError):
        interactions.add_array_quantities(small, store, interactions.array_for(n, 2)[:, :5], 0)


# ------------------------------------------------------------------ projection and row sums
def test_projection_properties():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(3, 16))
        M = rng.standard_normal((n, n))
        M = M + M.T
        np.fill_diagonal(M, 0.0)
        target = rng.standard_normal(n)
        P = interactions.project_rowsums(M, target)
        assert close(P, _truth.project_rowsums(M, target), 10.0)
        assert close(P, _truth.projection_closed_form(M, target), 10.0)
        assert close(P.sum(axis=1), target, 10.0)
        assert np.array_equal(P, P.T) and not np.diag(P).any()
        assert close(interactions.project_rowsums(P, P.sum(axis=1)), P, 10.0)   # unchanged if sums match
    for n in (1, 2):
        with pytest.raises(ValueError):
            interactions.project_rowsums(np.zeros((n, n)), np.zeros(n))


def test_projection_never_increases_squared_error():
    """app:eff(d): with exact row sums the projection is an orthogonal projection onto a set containing I."""
    for n, _, table in _table_games(60, seed=6):
        if n < 3:
            continue
        exact = _truth.interaction_index(table)
        iu = np.triu_indices(n, 1)
        for method in ("hybrid", "hermite(2,2)"):
            q, _, _, _ = run(table, method, seed=0)
            raw = q.pair_simpson if q.pair_simpson is not None else q.pair_trapezoid
            before = float(np.sum((raw - exact)[iu] ** 2))
            after = float(np.sum((q.pair_index - exact)[iu] ** 2))
            assert after <= before + 1e-18 + 1e-12 * before


def test_row_sum_identity_every_model():
    """Sum_{j != i} pair_index_ij = c_i - a_i for every model and every method with an index."""
    cases = list(_table_games(30, seed=7))
    for n in (5, 8, 11):
        cases.append((n, n, _truth.table_of(games.threshold_game(n, (n + 1) // 2), n)))
    for n, _, table in cases:
        sc = scale_of(table)
        for method in ("hybrid", "hermite(2,2)", "hermite(3,2)", "enumeration"):
            q, _, _, _ = run(table, method, seed=1)
            assert close(q.pair_index.sum(axis=1), q.full_context - q.alone, sc), method


def test_null_feature():
    """A null feature: alone, full context, pair ends and the trapezoid are 0 for every model; the
    projected index can leak (I1)."""
    n = 9
    rng = np.random.default_rng(3)
    terms = [tuple(rng.choice(np.arange(1, n), size=int(k), replace=False)) for k in rng.integers(1, 8, 80)]
    g = games.DividendGame(n, terms, rng.standard_normal(80), constant=2.0)
    table = _truth.table_of(g, n)
    leaked = 0.0
    for method in ("hybrid", "hermite(2,2)"):
        q, _, _, _ = run(table, method, seed=0)
        for v in (q.alone[0], q.full_context[0], q.dg0[0], q.dg1[0]):
            assert abs(v) <= 1e-12
        for M in (q.pair_absent, q.pair_present, q.pair_trapezoid):
            assert np.abs(M[0]).max() <= 1e-12
        leaked = max(leaked, float(np.abs(q.pair_index[0]).max()))
    assert leaked > 1e-6


# ------------------------------------------------------------------ availability
@pytest.mark.parametrize("method,present", [
    ("enumeration", {"dg0", "dg1", "pair_absent", "pair_present", "pair_index", "exact_values", "exact_pairs"}),
    ("hybrid", {"dg0", "dg1", "pair_absent", "pair_present", "pair_mid", "banzhaf_mid", "pair_trapezoid",
                "pair_simpson", "pair_index"}),
    ("hermite(2,2)", {"dg0", "dg1", "pair_absent", "pair_present", "pair_trapezoid", "pair_index"}),
    ("hermite(3,2)", {"dg0", "dg1", "pair_absent", "pair_present", "pair_trapezoid", "pair_index"}),
    ("hermite(2,1)", {"dg0", "pair_absent"}),
    ("hermite(3,1)", {"dg0", "pair_absent"}),
    ("hermite(1,2)", {"dg1", "pair_present"}),
    ("hermite(1,1)", set()),
    ("permutation", set()),
])
def test_availability_table(method, present):
    n = 7
    table = _truth.table_of(games.random_k_additive(n, 5, seed=4), n)
    q, _, _, _ = run(table, method)
    have = {f for f in FIELDS if getattr(q, f) is not None}
    assert have == present | {"alone", "full_context"}
    rules_ = {"enumeration": "exact", "hybrid": "simpson+projection"}
    expected_rule = rules_.get(method, "trapezoid+projection" if "pair_index" in present else None)
    assert q.pair_index_rule == expected_rule
    q, _, _, _ = run(table, method, interactions_=False)
    have = {f for f in FIELDS if getattr(q, f) is not None}
    assert have == ({"dg0", "dg1", "exact_values", "exact_pairs"} & present) | {"alone", "full_context"}
    assert q.pair_index_rule is None


def test_small_n():
    one = _truth.table_of(games.DividendGame(1, [(0,)], [1.5], constant=4.0), 1)
    q, res, _, _ = run(one, "trivial")
    assert q.n == 1 and q.delta == 1.5 and q.alone.tolist() == [1.5] and q.full_context.tolist() == [1.5]
    assert q.dg0 is None and q.pair_index is None and res.values.tolist() == [1.5]
    two = _truth.table_of(games.DividendGame(2, [(0,), (1,), (0, 1)], [1.0, -2.0, 0.75]), 2)
    for method in ("hybrid", "hermite(2,2)"):
        q, _, _, _ = run(two, method)
        assert q.pair_index_rule == "row-sum"
        np.testing.assert_allclose(q.pair_index, [[0.0, 0.75], [0.75, 0.0]], atol=1e-14)
    q, _, _, _ = run(two, "enumeration")
    np.testing.assert_allclose(q.pair_index, [[0.0, 0.75], [0.75, 0.0]], atol=1e-14)
    three = _truth.table_of(games.random_k_additive(3, 3, seed=1), 3)
    q, _, _, _ = run(three, "hybrid")
    assert close(q.pair_index, _truth.interaction_index(three), scale_of(three))  # hybrid = enumeration at n <= 5


def test_hybrid_above_256_uses_projected_trapezoid():
    """n > 256: no array pair midpoints; the index is the projected trapezoid (end layers only)."""
    n = 257
    g = games.random_k_additive(n, 2, seed=0, n_terms=300)
    ends = designs.end_layers(n, 2, 2)
    store = BytesStore(ends, g(ends))
    plan = _factory.make_plan(n, "hybrid", seed=None, n_evaluations=len(ends))
    stub = rules.CubatureResult(values=np.zeros(n), n_evaluations=0, efficiency_gap=0.0, rule="hybrid",
                                exact_order=4, empty_value=0.0, grand_value=0.0)
    q = interactions.compute(store, plan, stub)
    assert q.pair_mid is None and q.banzhaf_mid is None and q.pair_simpson is None
    assert q.pair_index_rule == "trapezoid+projection"
    pair_div = np.zeros((n, n))
    for T, c in zip(g.terms, g.coefficients):
        if len(T) == 2:
            pair_div[T[0], T[1]] += c
            pair_div[T[1], T[0]] += c
    assert close(q.pair_absent, pair_div) and close(q.pair_present, pair_div)
    assert close(q.pair_index, pair_div)                       # order 2: every estimate is exact
    assert close(q.pair_index.sum(axis=1), q.full_context - q.alone)


def test_missing_coalition_raises():
    n = 8
    table = _truth.table_of(games.random_k_additive(n, 3, seed=0), n)
    _, res, store, _ = run(table, "hermite(1,1)")
    with pytest.raises(MissingCoalitionError):
        interactions.compute(store, _factory.make_plan(n, "hybrid", seed=0, n_evaluations=1), res)
    _, res, store, _ = run(table, "hybrid", seed=0)
    with pytest.raises(MissingCoalitionError):
        interactions.compute(store, _factory.make_plan(n, "enumeration", n_evaluations=1), res)
    with pytest.raises(ValueError):
        interactions.compute(store, _factory.make_plan(n + 1, "hybrid", seed=0, n_evaluations=1), res)


# ------------------------------------------------------------------ Moebius, exact values, enumeration
def test_moebius_and_exact_from_table():
    rng = np.random.default_rng(9)
    for n in range(1, 11):
        table = rng.standard_normal(2 ** n) + 1e3
        np.testing.assert_allclose(interactions.moebius(table), _truth.moebius(table), rtol=0, atol=1e-9)
        phi, I = interactions.exact_from_table(table)
        sc = scale_of(table)
        assert close(phi, _truth.shapley(table), sc)
        assert close(I, _truth.interaction_index(table), sc)
        assert np.array_equal(I, I.T) and not np.diag(I).any()
        assert close(phi, games.exact_shapley_from_table(table), sc)
    with pytest.raises(ValueError):
        interactions.moebius(np.zeros(6))


def test_enumeration_rule():
    for n in (1, 4, 9):
        g = games.CountingGame(games.random_k_additive(n, n, seed=n))
        res = interactions.enumeration(g, n)
        assert g.n_calls == 1 and g.n_distinct == 2 ** n == res.n_evaluations
        np.testing.assert_allclose(res.values, games.exact_shapley_bruteforce(g.game, n), atol=1e-12)
        assert abs(res.efficiency_gap) <= 1e-12 and res.rule == "enumeration" and res.exact_order == n
    with pytest.raises(ValueError):
        interactions.enumeration(games.random_k_additive(21, 2, seed=0), 21)


@pytest.mark.slow
def test_large_n_end_quantities_and_enumeration():
    n = 512
    g = games.random_k_additive(n, 2, seed=1, n_terms=400)
    ends = designs.end_layers(n, 2, 2)
    store = BytesStore(ends, g(ends))
    q = interactions.end_quantities(store, n, 0, 2, 2)
    assert close(q.pair_absent, q.pair_present)
    assert close(q.full_context - q.alone, q.dg0)
    res = interactions.enumeration(games.random_k_additive(20, 3, seed=0), 20)
    assert res.n_evaluations == 2 ** 20


# ------------------------------------------------------------------ regression and class-boundary tests
def test_pair_tables_exactly_symmetric_without_offset():
    """(T_ij - a_i) - a_j is not symmetric in floating point; with v(empty) = 1e3 every
    centred value is a multiple of one ulp and the defect is hidden, so these games have no offset.
    A null player also gets exactly 0 in both pair ends and the trapezoid."""
    seen = 0
    for s in range(30):
        n = 3 + s % 8
        table = _truth.table_of(games.random_k_additive(n, n, seed=s), n)          # v(empty) = 0
        for method in ("hybrid", "hermite(2,2)", "hermite(3,2)", "enumeration"):
            q, _, _, _ = run(table, method, seed=s % 2)
            for f in ("pair_absent", "pair_present", "pair_mid", "pair_trapezoid", "pair_simpson", "pair_index",
                      "exact_pairs"):
                M = getattr(q, f)
                if M is not None:
                    seen += 1
                    assert np.array_equal(M, M.T) and not np.diag(M).any(), (n, method, f)
    assert seen > 300
    for n in (4, 7, 9):
        inner = _truth.table_of(games.random_k_additive(n - 1, n - 1, seed=n), n - 1)
        table = np.concatenate([inner, inner])                                     # the last player is null
        for method in ("hybrid", "hermite(2,2)"):
            q, _, _, _ = run(table, method)
            for M in (q.pair_absent, q.pair_present, q.pair_trapezoid):
                assert not M[n - 1].any() and not M[:, n - 1].any()
            assert q.alone[n - 1] == 0.0 and q.full_context[n - 1] == 0.0 and q.dg0[n - 1] == 0.0 and q.dg1[n - 1] == 0.0


@pytest.mark.parametrize("method,k", [("hermite(1,1)", 2), ("hermite(2,1)", 3), ("hermite(1,2)", 3),
                                      ("hermite(2,2)", 4), ("hybrid", 4), ("hermite(3,2)", 5), ("permutation", 2)])
def test_value_class_holds_at_k_and_fails_at_k_plus_one(method, k):
    """The class a result carries is neither too weak nor too strong (n = 10 >= 9): exact on
    random games of order exactly k, wrong on random games of order exactly k + 1."""
    from shapcub._common import class_order
    n = 10
    name, params = _factory.normalise_method(method)
    assert class_order(name, _factory.method_params(name, 0)) == k
    for s in range(4):
        for order, exact in ((k, True), (k + 1, False)):
            terms = [T for T in _all_subsets(n, order, 120, seed=10 * s + order)]
            g = games.DividendGame(n, terms, np.random.default_rng(s).uniform(0.5, 1.5, len(terms)), constant=3.0)
            assert g.order == order
            table = _truth.table_of(g, n)
            _, res, _, _ = run(table, method, seed=s % 2)
            assert res.exact_order == k
            err = float(np.abs(res.values - _truth.shapley(table)).max())
            assert (err <= TOL * scale_of(table)) == exact, (method, order, err)


def _all_subsets(n: int, size: int, count: int, seed: int) -> list[tuple[int, ...]]:
    """``count`` distinct random coalitions of exactly ``size`` players (all of them when there are fewer)."""
    from itertools import combinations
    every = list(combinations(range(n), size))
    pick = np.random.default_rng(seed).permutation(len(every))[:count]
    return [every[i] for i in sorted(pick)]


def test_pair_class_holds_at_three_and_fails_at_four():
    """Trapezoid, Simpson and projected index: exact on order exactly 3, wrong on order exactly 4; the
    array midpoint equals g_ij(1/2) on order 3 only; the row sums stay exact in both cases."""
    n = 10
    for s in range(4):
        for order, exact in ((3, True), (4, False)):
            terms = _all_subsets(n, order, 100, seed=s + 50 * order)
            g = games.DividendGame(n, terms, np.random.default_rng(s).uniform(0.5, 1.5, len(terms)), constant=-2.0)
            table = _truth.table_of(g, n)
            truth, sc = _truth.interaction_index(table), scale_of(table)
            for method in ("hybrid", "hermite(2,2)"):
                q, _, _, _ = run(table, method, seed=s % 2)
                for f in ("pair_trapezoid", "pair_simpson", "pair_index"):
                    M = getattr(q, f)
                    if M is not None:
                        assert close(M, truth, sc) == exact, (method, f, order)
                if q.pair_mid is not None:
                    assert close(q.pair_mid, _truth.pair_curve(table, 0.5), sc) == exact
                assert close(q.pair_index.sum(axis=1), q.full_context - q.alone, sc)
