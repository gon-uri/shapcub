"""Triples and higher orders (shapcub/higher.py): every number against brute force from the
definitions, on random games (n = 3 to 10), on games with a planted three-way term, against shapiq's exact
computer, and the evaluation of missing coalitions with a kept game."""
from __future__ import annotations

import itertools
import math
import sys
import warnings

import numpy as np
import pytest

import shapcub
from shapcub import higher
from shapcub._common import G_ALL

NOISY = "not repeatable: no guarantee"


# ------------------------------------------------------------------ brute force from the definitions
class Table:
    """A game given by a table of 2**n values indexed by bitmask; counts its calls and coalitions."""

    def __init__(self, values: np.ndarray) -> None:
        self.t = np.asarray(values, dtype=np.float64)
        self.n = int(len(self.t)).bit_length() - 1
        self.calls: list[int] = []

    def mask(self, S) -> int:
        return int(sum(1 << i for i in S))

    def v(self, S) -> float:
        return float(self.t[self.mask(S)])

    def __call__(self, S: np.ndarray) -> np.ndarray:
        S = np.asarray(S, dtype=bool)
        self.calls.append(len(S))
        return self.t[S.astype(np.int64) @ (1 << np.arange(self.n))]


def random_table(n: int, seed: int) -> Table:
    return Table(np.random.default_rng(seed).normal(size=1 << n))


def brute_derivative(g: Table, T, context) -> float:
    """sum over S in T of (-1)**(|T|-|S|) v(S + context)."""
    k = len(T)
    return math.fsum((-1) ** (k - r) * g.v(set(S) | set(context))
                     for r in range(k + 1) for S in itertools.combinations(T, r))


def brute_index(g: Table, T) -> float:
    """Shapley interaction index: sum over S in N - T of |S|! (n-|S|-k)! / (n-k+1)! Delta_T v(S)."""
    n, k = g.n, len(T)
    rest = [p for p in range(n) if p not in T]
    tot = []
    for r in range(len(rest) + 1):
        w = math.factorial(r) * math.factorial(n - r - k) / math.factorial(n - k + 1)
        for S in itertools.combinations(rest, r):
            tot.append(w * brute_derivative(g, T, S))
    return math.fsum(tot)


def quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


# ------------------------------------------------------------------ all coalitions: brute force
@pytest.mark.parametrize("n", [3, 4, 5, 6, 7, 8, 9, 10])
def test_triple_matches_definitions_on_random_games(n):
    g = random_table(n, seed=n)
    expl = quiet(shapcub.explain_game, g, n)
    rng = np.random.default_rng(100 + n)
    triples = list(itertools.combinations(range(n), 3))
    for T in (triples if len(triples) <= 12 else [triples[i] for i in rng.choice(len(triples), 12, replace=False)]):
        t = expl.triple(*T)
        rest = [p for p in range(n) if p not in T]
        assert t.players == T and t.extra_evaluations == 0
        assert t.absent == pytest.approx(brute_derivative(g, T, ()), abs=1e-12)
        assert t.present == pytest.approx(brute_derivative(g, T, rest), abs=1e-12)
        assert t.index == pytest.approx(brute_index(g, T), abs=1e-10)
        assert t.guarantees == {"absent": G_ALL, "present": G_ALL, "index": G_ALL}
        # the 16 coalitions and outputs are what the record says
        assert t.coalitions.shape == (16, n) and t.outputs.shape == (16,)
        for c, o in zip(t.coalitions, t.outputs):
            assert o == g.v(np.flatnonzero(c))
        assert not t.coalitions[:8][:, rest].any() and t.coalitions[8:][:, rest].all()


def test_triple_by_name_in_any_order_and_errors():
    g = random_table(5, 0)
    expl = quiet(shapcub.explain_game, g, 5, feature_names=list("abcde"))
    a, b = expl.triple("e", "a", "c"), expl.triple(0, 2, 4)
    assert a.players == b.players == (0, 2, 4) and a.names == ("a", "c", "e")
    assert a.absent == b.absent and a.present == b.present and a.index == b.index
    with pytest.raises(ValueError, match="three different players"):
        expl.triple("a", "a", "b")
    with pytest.raises(KeyError):
        expl.triple("a", "b", "zz")
    two = quiet(shapcub.explain_game, random_table(2, 1), 2)
    with pytest.raises(ValueError, match="at least 3 players"):
        two.triple(0, 1, 1)
    assert "others absent" in repr(a) and "index" in repr(a)


@pytest.mark.parametrize("n, order", [(5, 2), (5, 3), (6, 3), (6, 4), (7, 3), (8, 5)])
def test_interactions_with_all_coalitions_are_exact_for_every_group(n, order):
    pytest.importorskip("pandas")
    g = random_table(n, seed=10 * n + order)
    expl = quiet(shapcub.explain_game, g, n)
    groups = list(itertools.combinations(range(n), order))
    df = expl.interactions(order=order, top=len(groups))
    assert len(df) == len(groups)
    brute = {T: brute_index(g, T) for T in groups}
    for players, row in zip(df["players"], df.itertuples()):
        assert row.index == pytest.approx(brute[players], abs=1e-10)
        rest = [p for p in range(n) if p not in players]
        assert row.absent == pytest.approx(brute_derivative(g, players, ()), abs=1e-12)
        assert row.present == pytest.approx(brute_derivative(g, players, rest), abs=1e-12)
    # ranked by |index|, largest first; top= keeps the first rows
    assert np.all(np.diff(np.abs(df["index"].to_numpy())) <= 1e-15)
    assert list(expl.interactions(order=order, top=3)["players"]) == list(df["players"][:3])
    assert df.attrs["guarantees"] == {"absent": G_ALL, "present": G_ALL, "index": G_ALL}
    if order == 2:                                   # the pair index of the explanation
        for (i, j), row in zip(df["players"], df.itertuples()):
            assert row.index == pytest.approx(expl.pair_index[i, j], abs=1e-12)
            assert row.absent == pytest.approx(expl.pair_absent[i, j], abs=1e-12)


def test_triple_and_table_agree_exactly():
    pytest.importorskip("pandas")
    expl = quiet(shapcub.explain_game, random_table(6, 3), 6)
    df = expl.interactions(order=3, top=5)
    for players, row in zip(df["players"], df.itertuples()):
        t = expl.triple(*players)
        assert (t.absent, t.present, t.index) == (row.absent, row.present, row.index)


@pytest.mark.parametrize("n", [4, 6, 8])
def test_order3_index_matches_shapiq_exact_computer(n):
    shapiq = pytest.importorskip("shapiq")
    g = random_table(n, seed=50 + n)
    expl = quiet(shapcub.explain_game, g, n)
    iv = shapiq.ExactComputer(g, n_players=n)("SII", order=3)
    for T in itertools.combinations(range(n), 3):
        assert expl.triple(*T).index == pytest.approx(iv[T], abs=1e-10)


# ------------------------------------------------------------------ planted three-way terms
def planted(n: int, triple=(1, 4, 6), c=2.5, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    B = np.triu(rng.normal(scale=0.2, size=(n, n)), 1)
    i, j, k = triple

    def game(S):
        S = np.asarray(S, dtype=bool)
        X = S.astype(np.float64)
        return X @ a + np.einsum("mi,ij,mj->m", X, B, X) + c * (S[:, i] & S[:, j] & S[:, k])
    return game


def test_planted_triple_found_with_all_coalitions():
    pytest.importorskip("pandas")
    expl = quiet(shapcub.explain_game, planted(9), 9)
    assert expl.method == "enumeration"
    df = expl.interactions(order=3, top=3)
    assert df["players"].iloc[0] == (1, 4, 6)
    assert df["index"].iloc[0] == pytest.approx(2.5, abs=1e-12)
    assert df["absent"].iloc[0] == pytest.approx(2.5, abs=1e-12)
    assert df["present"].iloc[0] == pytest.approx(2.5, abs=1e-12)
    assert np.allclose(df["index"].iloc[1:], 0.0, atol=1e-12)        # nothing else of order 3


def test_planted_triple_with_a_rule_and_a_kept_game():
    pytest.importorskip("pandas")
    n = 16
    game = planted(n, triple=(2, 9, 13), c=-3.0, seed=1)
    calls: list[int] = []

    def counted(S):
        calls.append(len(S))
        return game(S)
    expl = quiet(shapcub.explain_game, counted, n, method="hybrid", keep_game=True)
    before = len(calls)
    t = expl.triple(13, 2, 9)
    assert (t.absent, t.present) == (pytest.approx(-3.0, abs=1e-12), pytest.approx(-3.0, abs=1e-12))
    assert t.index is None and set(t.guarantees) == {"absent", "present"}
    assert t.extra_evaluations == 2 and calls[before:] == [2]       # one call, the two missing coalitions
    assert expl.triple(2, 9, 13).extra_evaluations == 0              # now stored
    assert len(calls) == before + 1
    assert "+2 evaluations for triples" in repr(expl)
    df = expl.interactions(order=3, top=3)
    assert df["players"].iloc[0] == (2, 9, 13) and np.isnan(df["index"].iloc[0])
    assert df["absent"].iloc[0] == pytest.approx(-3.0, abs=1e-12)
    assert df.attrs["extra_evaluations"] > 0 and "candidate triples" in df.attrs["groups"]
    # every extra value equals the game on that coalition
    assert np.array_equal(expl._extra_raw, game(expl._extra_coalitions))


def test_a_rule_without_a_kept_game_raises_a_clear_error():
    expl = quiet(shapcub.explain_game, planted(15), 15, method="hybrid")
    assert expl._game is None
    with pytest.raises(ValueError, match=r"did not evaluate the coalitions of size 3 and n-3.*keep_game=True"):
        expl.triple(1, 4, 6)
    with pytest.raises(ValueError, match="all coalitions"):
        expl.interactions(order=3)
    with pytest.raises(ValueError, match="order=4 needs all coalitions"):
        expl.interactions(order=4)


def test_order2_with_a_rule_lists_the_pairs():
    pytest.importorskip("pandas")
    expl = quiet(shapcub.explain_game, planted(15), 15, method="hybrid")
    df = expl.interactions(order=2, top=4)
    i, j = df["players"].iloc[0]
    assert df["index"].iloc[0] == expl.pair_index[i, j] and df["absent"].iloc[0] == expl.pair_absent[i, j]
    assert df.attrs["guarantees"]["index"] == expl.guarantees["pair_index"]


def test_extra_evaluations_are_saved_and_reused_after_load(tmp_path):
    expl = quiet(shapcub.explain_game, planted(16), 16, method="hybrid", keep_game=True)
    t = expl.triple(1, 4, 6)
    back = shapcub.load(expl.save(tmp_path / "e"))
    assert back._game is None
    u = back.triple(1, 4, 6)
    assert (u.absent, u.present, u.extra_evaluations) == (t.absent, t.present, 0)
    assert np.array_equal(back._extra_raw, expl._extra_raw)
    assert "+2 evaluations for triples" in repr(back)
    with pytest.raises(ValueError, match="no game is attached"):
        back.triple(0, 1, 2)


def test_not_repeatable_game_demotes_the_triple_labels():
    rng = np.random.default_rng(0)

    def noisy(S):
        return S.sum(axis=1) + rng.normal(scale=1e-3, size=len(S))
    expl = quiet(shapcub.explain_game, noisy, 5)
    assert expl.guarantees["values"] == NOISY
    assert set(expl.triple(0, 1, 2).guarantees.values()) == {NOISY}


def test_rows_of_a_data_set_have_no_triples():
    X = np.random.default_rng(0).normal(size=(30, 4))
    es = quiet(shapcub.explain, lambda Z: Z[:, 0] * Z[:, 1] * Z[:, 2], X[:3], X, progress=False)
    with pytest.raises(ValueError, match="rows of a data set"):
        es[0].triple(0, 1, 2)
    with pytest.raises(ValueError, match="rows of a data set"):
        es[0].interactions()


def test_tabular_model_triple_matches_its_three_way_product():
    """A model with a product of three features: the triple's absent value is the product of the three
    differences from the background row (one background row), exact for every model."""
    X = np.random.default_rng(1).normal(size=(5, 4))
    expl = quiet(shapcub.explain, lambda Z: Z[:, 0] * Z[:, 1] * Z[:, 3], X[0], X[1:2])
    t = expl.triple(0, 1, 3)
    d = X[0] - X[1]
    assert t.absent == pytest.approx(d[0] * d[1] * d[3], abs=1e-12)
    assert t.present == pytest.approx(d[0] * d[1] * d[3], abs=1e-12)
    assert t.index == pytest.approx(d[0] * d[1] * d[3], abs=1e-12)


def test_option_errors_and_records_without_pandas(monkeypatch):
    expl = quiet(shapcub.explain_game, random_table(5, 2), 5)
    with pytest.raises(TypeError):
        expl.interactions(order=3.0)
    with pytest.raises(ValueError, match="at least 2"):
        expl.interactions(order=1)
    with pytest.raises(ValueError, match="has 5 players"):
        expl.interactions(order=6)
    with pytest.raises(ValueError, match="at least 1"):
        expl.interactions(top=0)
    monkeypatch.setitem(sys.modules, "pandas", None)
    rows = expl.interactions(order=3, top=2)
    assert isinstance(rows, list) and len(rows) == 2
    assert set(rows[0]) == {"group", "players", "absent", "present", "index", "guarantees"}
    assert rows[0]["index"] == expl.triple(*rows[0]["players"]).index


def test_subsets_and_group_coalitions_order():
    assert higher.subsets(3) == [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
    C, signs = higher.group_coalitions(5, [0, 2, 4])
    assert signs.tolist() == [-1, 1, 1, 1, -1, -1, -1, 1]
    assert C[7].tolist() == [True, False, True, False, True] and C[8].tolist() == [False, True, False, True, False]
