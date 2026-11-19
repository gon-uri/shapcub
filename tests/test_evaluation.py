"""Tests of shapcub.evaluation (15 'evaluation'), against brute force."""
from __future__ import annotations

import math
import time

import numpy as np
import pytest

import _factory as F
import _truth as T
from shapcub import designs, evaluation, games, rules, theory
from shapcub._common import MissingCoalitionError, ModelError, Progress
from shapcub.evaluation import CoalitionStore, evaluate_rows, probe_design, roundoff_floors
from shapcub.masking import Masker

U32 = 2.0 ** -24


def _rule(method: str, n: int, seed: int | None = 0):
    """The rule of a method as a function of the game."""
    if method == "hybrid":
        return lambda g: rules.hybrid(g, n, array=designs.assign_columns(n, None, seed), seed=None,
                                      levels=True, check_array=False)
    _, p = F.normalise_method(method)
    return lambda g: rules.hermite(g, n, p["a"], p["b"], levels=True)


def _count(method: str, n: int, seed: int | None = 0) -> int:
    if method == "hybrid":
        return theory.n_evaluations("hybrid", n, seed=seed)
    _, p = F.normalise_method(method)
    return theory.n_evaluations("hermite", n, a=p["a"], b=p["b"])


# ------------------------------------------------------------------ store
@pytest.mark.parametrize("method,n", [("hybrid", 8), ("hybrid", 14), ("hermite(2,1)", 9), ("hermite(2,2)", 12),
                                      ("hermite(1,1)", 7)])
def test_each_coalition_once_and_count(method, n):
    game = games.random_k_additive(n, 3, seed=n)
    design = probe_design(_rule(method, n), n)
    assert len(design) == _count(method, n)
    doubled = np.concatenate([design, design[::3]])  # repeated requests are evaluated once
    cg = games.CountingGame(game)
    store = CoalitionStore.evaluate(cg, doubled)
    assert cg.n_calls == 1 and cg.max_multiplicity == 1 and cg.n_distinct == len(store.raw) == len(design)
    assert store.n_model_calls == 1 and store.n_predictions == len(design)
    np.testing.assert_array_equal(store.coalitions(), design)  # first-request order kept
    np.testing.assert_array_equal(store.raw[:, 0], game(design))


def test_empty_and_full_added_and_counted():
    n = 6
    game = games.random_k_additive(n, 2, seed=1)
    c = np.eye(n, dtype=bool)
    store = CoalitionStore.evaluate(game, c)
    assert len(store.raw) == n + 2
    assert store.v_empty[0] == game(np.zeros((1, n), bool))[0]
    assert math.isclose(store.v_grand[0], game(np.ones((1, n), bool))[0], rel_tol=1e-14)
    assert store.packed.shape == (n + 2, 1) and store.packed.dtype == np.uint8
    assert store.n_outputs == 1 and store.output_dtype == np.float64 and store.grand_spread is None
    np.testing.assert_allclose(store.max_abs_raw, np.abs(store.raw).max(0), rtol=0, atol=0)


def test_replay_raises_and_centres():
    n = 7
    game = games.random_k_additive(n, 2, seed=2)
    design = probe_design(_rule("hermite(1,1)", n), n)
    store = CoalitionStore.evaluate(game, design)
    w = store.replay()
    np.testing.assert_array_equal(w(design), game(design) - game(np.zeros((1, n), bool))[0])
    np.testing.assert_array_equal(store.centred(design[[0, 0, 1]]), w(design)[[0, 0, 1]])
    other = np.zeros((1, n), bool)
    other[0, :3] = True
    with pytest.raises(MissingCoalitionError) as e:
        w(other)
    assert isinstance(e.value, KeyError)
    with pytest.raises(MissingCoalitionError):
        store.index(np.concatenate([design, other]))
    with pytest.raises(IndexError):
        store.replay(1)


@pytest.mark.parametrize("method", ["hybrid", "hermite(2,1)", "hermite(2,2)", "hermite(1,2)"])
def test_rules_on_replay_equal_rules_on_game(method):
    for seed in range(5):
        n = 8 + seed
        for constant in (False, True):
            game = games.random_k_additive(n, 4, seed=seed, constant=constant)
            rule = _rule(method, n)
            store = CoalitionStore.evaluate(game, probe_design(rule, n))
            on_store, on_game = rule(store.replay()), rule(game)
            if not constant:  # v(empty) = 0: centring changes nothing
                np.testing.assert_array_equal(on_store.values, on_game.values)
            scale = np.abs(on_game.values).max()
            np.testing.assert_allclose(on_store.values, on_game.values, rtol=0, atol=1e-10 * scale)
            if method in ("hybrid", "hermite(2,2)"):  # in class: equal to the exact values
                np.testing.assert_allclose(on_store.values, game.shapley_values(), rtol=0, atol=1e-10 * scale)


def test_probe_design_hybrid_is_end_layers_and_array():
    for n, seed in ((10, 1), (14, 0), (14, None), (20, 3)):
        design = probe_design(_rule("hybrid", n, seed), n)
        A = designs.assign_columns(n, None, seed)
        ends = []
        for k in [k for k in range(n + 1) if k <= 2 or k >= n - 2]:
            idx = designs.combinations_array(n, k)
            layer = np.zeros((len(idx), n), bool)
            np.put_along_axis(layer, idx, True, axis=1)
            ends.append(layer)
        ends = np.concatenate(ends)
        expected = {r.tobytes() for r in np.packbits(np.concatenate([ends, A]), axis=1)}
        got = {r.tobytes() for r in np.packbits(design, axis=1)}
        assert got == expected and len(design) == theory.n_evaluations("hybrid", n, seed=seed)
    assert probe_design(lambda g: None, 4).shape == (0, 4)


def test_from_table_and_large_n():
    for n in (5, 64, 65, 130):
        rng = np.random.default_rng(n)
        c = rng.random((300, n)) < 0.5
        c = np.concatenate([np.zeros((1, n), bool), c, np.ones((1, n), bool)])
        c = designs.unique_coalitions(c)[0]
        raw = rng.standard_normal((len(c), 2))
        store = CoalitionStore.from_table(c, raw, n_model_calls=3, n_predictions=7)
        assert store.n_outputs == 2 and store.n_model_calls == 3 and store.n_predictions == 7
        perm = rng.permutation(len(c))
        np.testing.assert_array_equal(store.index(c[perm]), perm)
        np.testing.assert_array_equal(store.centred(c[perm], 1), raw[perm, 1] - raw[0, 1])
        np.testing.assert_array_equal(store.coalitions(), c)
        miss = c[1:2].copy()
        miss[0] = ~miss[0]
        if not (store.coalitions() == miss).all(1).any():
            with pytest.raises(MissingCoalitionError):
                store.index(miss)
    one = CoalitionStore.from_table(np.array([[0, 0], [1, 1], [0, 0]], bool), np.array([1.0, 2.0, 1.0]))
    assert len(one.raw) == 2 and one.v_empty[0] == 1.0 and one.v_grand[0] == 2.0
    with pytest.raises(ValueError, match="twice with different values"):
        CoalitionStore.from_table(np.array([[0, 0], [1, 1], [0, 0]], bool), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="empty and the full"):
        CoalitionStore.from_table(np.array([[0, 1], [1, 1]], bool), np.array([1.0, 2.0]))


def test_from_table_reproduces_worked_example_store():
    table = np.load(__import__("pathlib").Path(__file__).parent / "data" / "worked_example_table.npy")
    n = 14
    C = T.coalition_matrix(n)
    store = CoalitionStore.from_table(C, table)
    res = rules.hybrid(store.replay(), n, array=designs.assign_columns(n, None, 0), seed=None,
                       levels=True, check_array=False)
    direct = rules.hybrid(games.TableGame(table), n, array=designs.assign_columns(n, None, 0), seed=None,
                          levels=True, check_array=False)
    np.testing.assert_allclose(res.values, direct.values, rtol=0, atol=1e-14)
    assert math.isclose(float(res.values.sum() - (table[-1] - table[0])), 6.79e-3, abs_tol=5e-6)


# ------------------------------------------------------------------ rows through a masker
def _masker(n=6, N=5, B=7, max_memory="256MB", dtype=np.float64, seed=0):
    rng = np.random.default_rng(seed)
    X, bg = rng.standard_normal((N, n)), rng.standard_normal((B, n))
    w = rng.standard_normal(n)
    model = lambda Z: (np.tanh(Z) @ w + Z[:, 0] * Z[:, 1] * Z[:, 2]).astype(dtype)
    return Masker(model, X, bg, max_memory=max_memory), model, X, bg


@pytest.mark.parametrize("max_memory", [1, 7 * 48 * 5, 7 * 48 * 31, 7 * 48 * 200, "256MB"])
def test_evaluate_rows_calls_and_bit_identity(max_memory):
    n, B = 6, 7
    design = probe_design(_rule("hermite(2,1)", n), n)
    m_eval = len(design)
    masker, model, X, bg = _masker(max_memory=max_memory)
    rows = [0, 2, 3, 4]
    progress: list[Progress] = []
    out = list(evaluate_rows(masker, design[::-1], rows, progress=progress.append))
    k = masker._per_call
    assert k == max(1, (max_memory if isinstance(max_memory, int) else 256_000_000) // (B * n * 8))
    calls = math.ceil(len(rows) * m_eval / k)
    assert masker.n_model_calls == calls == len(progress) and masker.n_predictions == len(rows) * m_eval * B
    assert [r for r, _ in out] == rows
    assert progress[-1].rows_done == len(rows) and progress[-1].calls_done == calls
    assert progress[-1].predictions_done == progress[-1].predictions_total == len(rows) * m_eval * B
    assert [p.calls_total for p in progress] == [calls] * calls
    for r, store in out:
        single = CoalitionStore.evaluate(_row_masker(r), design[::-1])
        assert np.array_equal(store.raw, single.raw)  # bit-identical to one-row evaluation
        assert np.array_equal(store.coalitions(), single.coalitions())
        assert store.n_predictions == m_eval * B and 1 <= store.n_model_calls <= calls
        assert store.grand_spread.tolist() == [0.0] and store.output_dtype == np.float64
        expect = [np.mean(model(np.where(s, X[r], bg))) for s in store.coalitions()]
        np.testing.assert_allclose(store.raw[:, 0], expect, rtol=0, atol=1e-13)


def _row_masker(r: int) -> Masker:
    """A one-row masker of explained row r of the default _masker data, with a large memory cap."""
    _, model, X, bg = _masker()
    return Masker(model, X[r], bg, max_memory="1GB")


def test_each_coalition_once_per_row_through_masker():
    n, B = 5, 4
    rng = np.random.default_rng(9)
    X, bg = rng.standard_normal((3, n)), rng.standard_normal((B, n))
    blocks = []
    masker = Masker(lambda Z: blocks.append(Z.copy()) or Z.sum(1), X, bg, max_memory=B * n * 8 * 10)
    design = probe_design(_rule("hybrid", n), n)
    stores = dict(evaluate_rows(masker, design, [0, 1, 2]))
    Z = np.concatenate(blocks)
    assert len(Z) == 3 * len(design) * B
    units = Z.reshape(-1, B, n)
    for r in range(3):
        mine = units[r * len(design):(r + 1) * len(design)]
        masks = mine[:, 0, :] == X[r]  # x and the background differ in every cell
        np.testing.assert_array_equal(mine, np.where(masks[:, None, :], X[r], bg[None]))
        keys = [k.tobytes() for k in masks]
        assert len(set(keys)) == len(design)  # m distinct coalitions, each once, for this row
        assert len(stores[r].raw) == len(design) == theory.n_evaluations("hybrid", n, seed=0)


def test_store_evaluate_with_masker_reads_dtype_spread_and_counts():
    masker, model, X, bg = _masker(dtype=np.float32, max_memory=7 * 48 * 10)
    design = probe_design(_rule("hermite(2,2)", 6), 6)
    seen: list[Progress] = []
    store = CoalitionStore.evaluate(masker, design, progress=seen.append)
    assert store.output_dtype == np.float32 and store.grand_spread.tolist() == [0.0]
    assert store.n_model_calls == math.ceil(len(design) / 10) == len(seen) == masker.n_model_calls
    assert store.n_predictions == len(design) * 7
    assert CoalitionStore.evaluate(masker, design, output_dtype=np.dtype("float16")).output_dtype == np.float16


def test_model_error_through_evaluate_rows():
    rng = np.random.default_rng(0)
    X, bg = rng.standard_normal((2, 4)), rng.standard_normal((3, 4))
    count = []

    def flaky(Z):
        count.append(1)
        if len(count) == 2:
            raise ValueError("boom")
        return Z.sum(1)

    masker = Masker(flaky, X, bg, max_memory=3 * 32 * 5)
    design = probe_design(_rule("hermite(1,1)", 4), 4)
    with pytest.raises(ModelError, match="the model raised on 15 masked rows") as e:
        list(evaluate_rows(masker, design, [0, 1]))
    assert isinstance(e.value.__cause__, ValueError)


def test_multi_output_store_columns():
    rng = np.random.default_rng(4)
    X, bg = rng.standard_normal((1, 5)), rng.standard_normal((6, 5))
    masker = Masker(lambda Z: np.stack([Z[:, 0], Z[:, 1] * Z[:, 2], Z.sum(1)], 1), X, bg, target="all")
    design = probe_design(_rule("hermite(2,2)", 5), 5)
    store = CoalitionStore.evaluate(masker, design)
    assert store.n_outputs == 3 and store.grand_spread.shape == (3,)
    for k in range(3):
        one = Masker(lambda Z, k=k: np.stack([Z[:, 0], Z[:, 1] * Z[:, 2], Z.sum(1)], 1)[:, k], X, bg)
        np.testing.assert_array_equal(store.centred(design, k), CoalitionStore.evaluate(one, design).centred(design))


# ------------------------------------------------------------------ floors
FLOOR_METHODS = [("hybrid", 0), ("hybrid", None), ("hermite(2,1)", 0), ("hermite(1,2)", 0), ("hermite(2,2)", 0),
                 ("hermite(1,1)", 0), ("hermite(3,2)", 0), ("enumeration", 0), ("permutation", 3)]


@pytest.mark.parametrize("method,seed", FLOOR_METHODS)
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.float16])
def test_floors_equal_factory(method, seed, dtype):
    n, B = 11, 20
    plan = F.make_plan(n, method, seed=seed, background_rows=B, n_evaluations=100)
    rng = np.random.default_rng(1)
    c = designs.unique_coalitions(np.concatenate([np.zeros((1, n), bool), rng.random((50, n)) < .5,
                                                  np.ones((1, n), bool)]))[0]
    raw = rng.standard_normal(len(c)) * 3
    store = CoalitionStore.from_table(c, raw, output_dtype=np.dtype(dtype))
    floors = roundoff_floors(store, plan)
    u, kappa = {np.float64: (2.0 ** -53, 1.0), np.float32: (U32, 8.0), np.float16: (2.0 ** -11, 8.0)}[dtype]
    ref = F.make_floors(n, method, seed=seed, max_abs_raw=float(np.abs(raw).max()), background_rows=B,
                        unit_roundoff=u, kappa=kappa)
    for field in ("G", "R", "C", "F", "sigma"):
        a, b = getattr(floors, field), getattr(ref, field)
        assert (np.isnan(a) and np.isnan(b)) or math.isclose(a, b, rel_tol=1e-12), field


def test_worked_example_floor():
    table = np.load(__import__("pathlib").Path(__file__).parent / "data" / "worked_example_table.npy")
    n = 14
    design = probe_design(_rule("hybrid", n, 0), n)
    store = CoalitionStore.from_table(design, table[T.bitmask(design)])
    plan = F.make_plan(n, "hybrid", seed=0, background_rows=20, n_evaluations=len(design))
    assert f"{roundoff_floors(store, plan).G:.1e}" == "5.3e-15"


def _end_stats(w, n: int) -> dict[str, np.ndarray]:
    """a, c, d0, d1, g_ij(0), g_ij(1) from the centred game on layers <= 2 and >= n-2."""
    eye = np.eye(n, dtype=bool)
    iu, ju = np.triu_indices(n, 1)
    pairs = np.zeros((len(iu), n), bool)
    pairs[np.arange(len(iu)), iu] = pairs[np.arange(len(iu)), ju] = True
    full = w(np.ones((1, n), bool))[0]
    a, c = w(eye), full - w(~eye)
    g0 = np.zeros((n, n))
    g1 = np.zeros((n, n))
    g0[iu, ju] = w(pairs) - a[iu] - a[ju]
    g1[iu, ju] = full - w(~eye)[iu] - w(~eye)[ju] + w(~pairs)
    g0, g1 = g0 + g0.T, g1 + g1.T
    return {"a": a, "c": c, "d0": g0.sum(1), "d1": g1.sum(1), "g0": g0, "g1": g1, "delta": full}


def _float_game(game, dtype, offset):
    return lambda c: (game(c) + offset).astype(dtype)


@pytest.mark.slow
@pytest.mark.parametrize("dtype,offset", [(np.float64, 0.0), (np.float64, 1e6), (np.float32, 0.0),
                                          (np.float32, 1e3)])
def test_floor_property_in_class(dtype, offset):
    """No floor is exceeded on in-class games (200 seeded games per rule, n = 6..30)."""
    worst: dict[str, float] = {}
    for g in range(200):
        n = 6 + g % 25
        for method, order in (("hybrid", 4), ("hybrid", 3), ("hermite(2,1)", 3), ("hermite(2,2)", 4),
                              ("hermite(2,2)", 3), ("hermite(1,1)", 2)):
            seed = g % 3 if method == "hybrid" else None
            game = games.random_k_additive(n, order, seed=1000 * g + order, n_terms=60)
            rule = _rule(method, n, seed)
            store = CoalitionStore.evaluate(_float_game(game, dtype, offset), probe_design(rule, n))
            plan = F.make_plan(n, method, seed=seed, background_rows=1, n_evaluations=len(store.raw))
            floors = roundoff_floors(store, plan)
            res = rule(store.replay())
            stats = {"G": abs(res.values.sum() - (store.v_grand[0] - store.v_empty[0]))}
            if method == "hybrid":
                lv = {lev.rule: lev.values for lev in res.levels}
                stats["R"] = np.abs(res.values - lv["hermite(2,2)"]).max()  # = 8/15 max|R_i|
            if order <= 3 and method in ("hybrid", "hermite(2,2)"):
                e = _end_stats(store.replay(), n)
                stats["C"] = np.abs(0.5 * (e["d0"] + e["d1"]) - (e["c"] - e["a"])).max()
            if order <= 3 and method == "hybrid":
                A = designs.assign_columns(n, None, seed)
                chi = 2.0 * A - 1.0
                ghat = 4.0 / len(A) * (chi.T @ (chi * store.centred(A)[:, None]))
                Fm = ghat - 0.5 * (e["g0"] + e["g1"])
                np.fill_diagonal(Fm, 0.0)
                stats["F"] = np.abs(Fm).max()
            for key, value in stats.items():
                ratio = value / getattr(floors, key)
                worst[key] = max(worst.get(key, 0.0), ratio)
                assert ratio <= 1.0, (g, n, method, order, key, value, getattr(floors, key))
    assert set(worst) == {"G", "R", "C", "F"}


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_floor_property_enumeration(dtype):
    for g in range(50):
        n = 4 + g % 8
        game = games.random_k_additive(n, n, seed=g, n_terms=40)
        C = T.coalition_matrix(n)
        store = CoalitionStore.evaluate(_float_game(game, dtype, 10.0 * g), C)
        plan = F.make_plan(n, "enumeration", background_rows=1, n_evaluations=len(C))
        table = store.centred(C)
        gap = abs(T.shapley(table).sum() - (table[-1] - table[0]))
        assert gap <= roundoff_floors(store, plan).G


# ------------------------------------------------------------------ scale
@pytest.mark.slow
@pytest.mark.parametrize("B", [20, 100])
def test_smoke_n101(B):
    """n = 101 hybrid (43,070 coalitions): memory cap respected, values exact on a linear model."""
    n, max_memory = 101, 64_000_000
    rng = np.random.default_rng(0)
    X, bg = rng.standard_normal((2, n)), rng.standard_normal((B, n))
    w = rng.standard_normal(n)
    sizes = []
    masker = Masker(lambda Z: sizes.append(Z.nbytes) or Z @ w, X, bg, max_memory=max_memory)
    t = time.perf_counter()
    design = probe_design(_rule("hybrid", n, 0), n)
    assert len(design) == 43_070
    stores = list(evaluate_rows(masker, design, [0, 1]))
    elapsed = time.perf_counter() - t
    assert max(sizes) <= max_memory
    assert masker.n_model_calls == math.ceil(2 * 43_070 / (max_memory // (B * n * 8)))
    for r, store in stores:
        values = rules.hybrid(store.replay(), n, array=designs.assign_columns(n, None, 0), seed=None,
                              check_array=False).values
        np.testing.assert_allclose(values, w * (X[r] - bg.mean(0)), rtol=0, atol=1e-9)
    assert elapsed < 60, elapsed


# ------------------------------------------------------------------ log-odds rounding scale
def test_floors_use_the_log_odds_rounding_scale():
    """The floor of a log-odds value from predict_proba is set by 1 / min(p, 1 - p) of the predictions
    behind it when that exceeds max |value| (cancellation in 1 - p); other stores are unchanged."""
    n, B = 8, 20
    plan = F.make_plan(n, "hybrid", seed=0, background_rows=B, n_evaluations=100)
    rng = np.random.default_rng(4)
    c = designs.unique_coalitions(np.concatenate([np.zeros((1, n), bool), rng.random((40, n)) < .5,
                                                  np.ones((1, n), bool)]))[0]
    raw = rng.standard_normal(len(c))
    store = CoalitionStore.from_table(c, raw)
    plain = roundoff_floors(store, plan)
    store._roundoff_scale = np.array([1e6])
    scaled = roundoff_floors(store, plan)
    ref = F.make_floors(n, "hybrid", seed=0, max_abs_raw=1e6, background_rows=B)
    for field in ("G", "R", "C", "F", "sigma"):
        assert getattr(scaled, field) == pytest.approx(getattr(ref, field), rel=1e-12)
    assert scaled.G > 1e5 * plain.G
    store._roundoff_scale = np.array([1e-3])                  # below max |value|: no change
    assert roundoff_floors(store, plan) == plain


def test_rows_store_carries_the_largest_rounding_scale_of_its_row():
    class Clf:
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            p = 1.0 / (1.0 + np.exp(-4.0 * np.asarray(X)[:, 0]))
            return np.column_stack([1.0 - p, p])

    rng = np.random.default_rng(5)
    x, bg = rng.normal(size=(3, 3)), rng.normal(size=(6, 3))
    mk = Masker(Clf(), x, bg, output="log_odds")
    design = np.array([[False] * 3, [True, False, False], [True] * 3])
    stores = dict(evaluate_rows(mk, design, [0, 1, 2]))
    for r, st in stores.items():
        ps = [1.0 / (1.0 + np.exp(-4.0 * np.where(s[0], x[r, 0], bg[:, 0]))) for s in design]
        want = max(float(np.max(np.maximum(np.abs(np.log(p / (1 - p))), 1.0 / np.minimum(p, 1 - p)))) for p in ps)
        assert st._roundoff_scale[0] == pytest.approx(want, rel=1e-9)
