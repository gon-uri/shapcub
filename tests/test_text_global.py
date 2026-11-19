"""Tests of shapcub.text_global (15 'text_global').

Sets come from tests/_set_factory.py (no model). Every sentence is pinned to the reduction it reports;
every optional sentence is shown to survive the default cap of 80 words; the cap and the bound of the
shortest text (63 + L words, L the most words of a label) are checked over a grid of long labels and
every closing sentence.
"""
from __future__ import annotations

import dataclasses
import itertools
import re
import subprocess
import sys

import numpy as np
import pytest

from shapcub import reductions as R
from shapcub import text_global as TG
from shapcub._common import (fmt_int, fmt_levels, fmt_pct, fmt_sig, output_words, spearman, word_count,
                             wording_violations)
from shapcub._types import CHECK_BITS

import _set_factory as SF

N_PLAYERS = SF.N_PLAYERS
SENTENCE = re.compile(r"(?<=[.)])\s+(?=[A-Z])")
EMITTED: list[str] = []     # every string the tests saw; checked against the wording rule at the end


def text(es, **kw) -> str:
    t = TG.global_text(es, **kw)
    EMITTED.append(t)
    return t


@pytest.fixture(scope="module")
def canonical():
    return SF.make_set("canonical", 200)


@pytest.fixture(scope="module")
def random_set():
    return SF.make_set("random", 120, tier="full")


@pytest.fixture(scope="module")
def pair_set():
    """A random set whose listed features are not tied with the next one where G4 is asked to print:
    a tie costs G2 its "(tied with …)" mark, and in the seed-0 set two ties push G4 past the cap."""
    return SF.make_set("random", 120, tier="full", seed=3)


@pytest.fixture(scope="module")
def numeric_set():
    return SF.make_set("canonical", 200, categorical=False)


def with_values(es, V, **fields):
    kw = dict(values=V, raw_values=V, alone=V, pairs_part=np.zeros_like(V), higher_part=np.zeros_like(V))
    kw.update(fields)
    return dataclasses.replace(es, **kw)


def with_fired(es, rows, bits):
    rec = es.diagnostics.copy()
    rec["fired"][rows] = bits
    return dataclasses.replace(es, diagnostics=rec)


def has(t: str, start: str) -> bool:
    return any(s.startswith(start) for s in SENTENCE.split(t))


# ============================================================================ sentences
def test_g1_g2_numbers_are_the_reductions(canonical):
    t = text(canonical)
    imp = R.importance(canonical)
    o = imp.order
    p = canonical.prediction.mean()
    b = canonical.baseline.mean()
    vN, v0 = fmt_levels([p, b])                                # levels: one number of decimals
    assert t.startswith(f"Over 200 rows, the prediction averaged {vN} against a reference average of "
                        f"{v0} (50 background rows). ")
    Rl = imp.reliance
    cum = np.cumsum(Rl[o]) / Rl.sum()
    K = int(np.argmax(cum >= 0.5)) + 1
    ties = TG._ties(imp)
    items = [f"{canonical.feature_names[i]} {fmt_sig(Rl[i])}"
             + (f" (tied with {canonical.feature_names[ties[i]]})" if i in ties else "") for i in o[:K]]
    listed = ", ".join(items[:-1]) + " and " + items[-1]
    assert (f"Largest mean absolute contributions (reliance): {listed}, together "
            f"{fmt_pct(Rl[o[:K]].sum() / Rl.sum())} of the total reliance.") in t
    assert word_count(t) <= 80


def test_coverage_and_k_max(canonical):
    t1 = text(canonical, coverage=0.01)
    assert "Largest mean absolute contribution (reliance): x0 " in t1 and "together" not in t1
    t3 = text(canonical, coverage=1.0, k_max=2)
    assert re.search(r"reliance\): x0 \S+ and x3 \S+, together", t3)
    for bad in (dict(coverage=0.0), dict(coverage=1.5), dict(k_max=0), dict(rho_min=1.5), dict(pair_share=-1)):
        with pytest.raises(ValueError):
            TG.global_text(canonical, **bad)


def test_g3_numeric_rank_correlation(canonical):
    t = text(canonical)
    rho = spearman(canonical.data[:, 0], canonical.values[:, 0])
    assert f"Higher values of x0 went with higher contributions (rank correlation {fmt_sig(rho, 2, signed=True)})." in t
    rng = np.random.default_rng(0)
    V = canonical.values.copy()
    V[:, 0] = rng.permutation(V[:, 0])           # same reliance, no relation with x0
    t2 = text(with_values(canonical, V))
    assert "Higher values" not in t2


def test_g3_all_negative_rising(canonical):
    """All contributions negative and rising with the value: 'higher contributions, all of them negative'."""
    x = canonical.data[:, 0]
    V = canonical.values.copy()
    V[:, 0] = -10.0 + 0.5 * (x - x.min())        # in (-10, -10 + 0.5 * range), all < 0
    assert (V[:, 0] < 0).all()
    t = text(with_values(canonical, V))
    assert f"Higher values of x0 went with higher contributions, all of them negative (rank correlation {fmt_sig(1.0, 2, signed=True)})." in t
    V[:, 0] = 10.0 - 0.5 * (x - x.min())
    t = text(with_values(canonical, V))
    assert f"Higher values of x0 went with lower contributions, all of them positive (rank correlation {fmt_sig(-1.0, 2, signed=True)})." in t


def test_g3_categorical(canonical):
    V = canonical.values.copy()
    V[:, 7] *= 10.0                              # colour becomes the top feature
    es = with_values(canonical, V)
    assert R.importance(es).order[0] == 7
    t = text(es)
    codes = canonical.codes[:, 7]
    means = {c: V[codes == k, 7].mean() for k, c in enumerate(SF.CATEGORIES)
             if np.count_nonzero(codes == k) >= 10}
    hi, lo = max(means, key=means.get), min(means, key=means.get)
    assert (f"For colour, {hi} had the highest average contribution ({fmt_sig(means[hi], 2, signed=True)}) and "
            f"{lo} the lowest ({fmt_sig(means[lo], 2, signed=True)}).") in t
    assert word_count(t) <= 80


def test_g3_categorical_needs_enough_rows(canonical):
    """Categories with fewer than max(10, 1% of N) rows are not named; fewer than two left: no G3."""
    V = canonical.values.copy()
    V[:, 7] *= 10.0
    codes = canonical.codes.copy()
    codes[:, 7] = 0
    codes[:9, 7] = 2                              # 'blue' in 9 rows: too few
    V[:9, 7] = 100.0                              # its mean would be the highest
    es = with_values(canonical, V, codes=codes)
    t = text(es)
    assert "For colour" not in t and "blue" not in t
    codes[9:30, 7] = 1                            # 'green' in 21 rows: two categories qualify
    V[9:30, 7] = 50.0
    t = text(with_values(canonical, V, codes=codes))
    assert ("For colour (categories with at least 10 rows), green had the highest average contribution (+50) "
            f"and red the lowest ({fmt_sig(V[30:, 7].mean(), 2, signed=True)}).") in t


def test_g3_numeric_player_named_categorical(canonical):
    rng = np.random.default_rng(8)
    data = canonical.data.copy()
    data[:, 3] = rng.choice([0.0, 1.0, 2.0, 12.5], size=200, p=[.3, .3, .3, .1])
    V = canonical.values.copy()
    V[:, 3] = 5.0 * data[:, 3] + 0.01 * rng.standard_normal(200)
    cat = canonical.categorical.copy()
    cat[3] = True
    es = with_values(canonical, V, data=data, categorical=cat)
    assert R.importance(es).order[0] == 3
    t = text(es)
    m = {v: V[data[:, 3] == v, 3].mean() for v in (0.0, 12.5)}
    assert (f"For x3, 12.5 had the highest average contribution ({fmt_sig(m[12.5], 2, signed=True)}) and 0 "
            f"the lowest ({fmt_sig(m[0.0], 2, signed=True)}).") in t


def test_g3_group_player_has_none(canonical):
    isg = canonical.is_group.copy()
    isg[0] = True
    t = text(dataclasses.replace(canonical, is_group=isg))
    assert "Higher values" not in t


def test_g4_strongest_pair(random_set):
    t = text(random_set)
    mat = R.interaction_matrix(random_set)
    a, b = mat.top_pairs[0]
    a, b = min(a, b), max(a, b)          # index order, as es.to_pandas("pairs") names it
    idx = random_set.pairs.index[:, TG._packed(N_PLAYERS, min(a, b), max(a, b))]
    pos, neg = np.count_nonzero(idx > 0), np.count_nonzero(idx < 0)
    sign, share = ("positive", pos) if pos >= neg else ("negative", neg)
    assert (f"Strongest pair interaction: x{a} × x{b} (mean absolute pair index {fmt_sig(mat.mean_abs[a, b])}; "
            f"{sign} in {fmt_pct(share / 120)} of rows).") in t
    assert word_count(t) <= 80
    # below pair_share: no pair sentence
    assert "Strongest pair" not in text(random_set, pair_share=1e6)


def test_packed_position():
    n = 7
    iu, ju = np.triu_indices(n, 1)
    for k, (i, j) in enumerate(zip(iu, ju)):
        assert TG._packed(n, int(i), int(j)) == k


def test_g4_estimate_suffix_and_d3_closing(pair_set):
    random_set = pair_set
    es = with_fired(random_set, [0, 5, 7], CHECK_BITS["D3"])
    t = text(es)
    assert has(t, "Strongest pair") and "an estimate" not in t       # the closing sentence says it
    assert t.endswith("Warning: in 3 of 120 rows interactions of 4 or more features were detected; pair indices "
                      "approximate, values exact if no group of 5 or more interacts.")
    assert word_count(t) <= 80
    es = with_fired(es, [9, 11], CHECK_BITS["D1"] | CHECK_BITS["D3"])
    t = text(es)
    assert "; an estimate: pair checks fired in 5 rows)." in t
    assert t.endswith("Warning: 2 of 120 rows were flagged (interactions of 5 or more features); their values, and "
                      "the averages above, are approximate.")
    assert word_count(t) <= 80
    t1 = text(with_fired(random_set, [4], CHECK_BITS["D3"] | CHECK_BITS["D2"]))
    assert "pair checks fired in 1 row)." in t1


def test_g4_absent_without_pair_index(random_set):
    es = SF.make_set("random", 40, tier="none")
    assert "Strongest pair" not in text(es)


def test_g4_tier_errors_pass_through():
    es = SF.make_set("random", 40, tier="sums", seed=2)
    with pytest.raises(ValueError) as e_view:
        R.interaction_matrix(es, rows=slice(0, 20))
    with pytest.raises(ValueError) as e_text:
        TG.global_text(es, rows=slice(0, 20))
    assert str(e_text.value) == str(e_view.value)
    assert "Strongest pair" in text(es)                          # all rows: the float64 sums suffice
    for tier in ("full", "index"):
        assert word_count(text(SF.make_set("random", 40, tier=tier, seed=2), rows=slice(0, 20))) <= 80


def tied_set(es):
    """x3 and x5 with the same reliance (x5 = x3 on the reversed rows); no pair tables, so that the
    factory's pair indices do not outweigh the replaced values."""
    es = dataclasses.replace(es, pairs=SF.pair_store(np.zeros((len(es), 28)), np.zeros((len(es), 28)),
                                                     np.zeros((len(es), 28)), "none", None))
    rng = np.random.default_rng(2)
    V = 0.01 * rng.standard_normal((len(es), N_PLAYERS))
    V[:, 3] = 2.0 * rng.standard_normal(len(es))
    V[:, 5] = V[:, 3][::-1].copy()                              # same reliance, other rows
    return with_values(es, V)


def test_g5_tie(canonical):
    es = tied_set(canonical)
    imp = R.importance(es)
    assert set(imp.order[:2].tolist()) == {3, 5} and imp.tied_with_next[imp.order[0]]
    a, b = (f"x{int(i)}" for i in imp.order[:2])
    t = text(es)
    assert f"reliance): {a} {fmt_sig(imp.reliance[int(imp.order[0])])} (tied with {b}) and {b} " in t
    assert ("Tied features cannot be ranked apart: over resamples of the rows, the difference in their "
            "reliance includes zero.") in t
    assert word_count(t) <= 80
    # no interval below 10 rows: no tie mark, no tie sentence
    t9 = text(es, rows=slice(0, 9))
    assert "cannot be ranked apart" not in t9 and "tied with" not in t9
    # a tie between the last listed feature and the first one not listed is marked, so that
    # the cut-off of the list does not rank one of two tied features above the other
    assert f"reliance): {a} {fmt_sig(imp.reliance[int(imp.order[0])])} (tied with {b}), " in text(es, k_max=1)
    # a tie between two features that are both not listed is not reported
    V = np.asarray(es.values, dtype=np.float64).copy()
    V[:, 1] = 10.0 * np.random.default_rng(3).standard_normal(len(es))
    es2 = with_values(es, V)
    imp2 = R.importance(es2)
    assert int(imp2.order[0]) == 1 and not imp2.tied_with_next[1] and imp2.tied_with_next[imp2.order[1]]
    t2 = text(es2, k_max=1)
    assert "cannot be ranked apart" not in t2 and "tied with" not in t2


def test_every_tie_of_the_list_is_marked_and_survives_the_cap(random_set):
    """Two ties among the listed features (x2 ~ x1, x4 ~ x3 in the seed-0 random set): each is marked
    in the list itself, so that at 80 words, where the cap drops G5 first, the text never ranks tied
    features without saying so."""
    imp = R.importance(random_set)
    ties = TG._ties(imp)
    order = [int(i) for i in imp.order]
    assert ties.get(order[0]) == order[1] and ties.get(order[2]) == order[3]
    for m in (500, 80, 60):
        t = text(random_set, max_words=m)
        assert word_count(t) <= m
        for r in (0, 2):
            if f"x{order[r]} " in t.split("reliance): ")[1].split(" of the total")[0]:
                assert f"x{order[r]} {fmt_sig(imp.reliance[order[r]])} (tied with x{order[r + 1]})" in t, t
    # the shortest text keeps the mark: K = 1 and the shorter of "(tied with x1)" and "(tied with the next)"
    for compact in (False, True):
        shortest = TG._join([TG._g1(random_set, np.arange(120)),
                             TG._g2(TG._names(random_set), imp.reliance, order[:1], ties, compact=compact),
                             TG._g6(random_set, np.arange(120))])
        assert "(tied with " in shortest
    t = TG.global_text(random_set, max_words=word_count(shortest) - 1)   # one-word names: the named mark
    assert f"x{order[0]} {fmt_sig(imp.reliance[order[0]])} (tied with x{order[1]})" in t
    with pytest.raises(ValueError):
        TG.global_text(random_set, max_words=word_count(t) - 1)


def test_highlight(canonical):
    i = 7
    t = text(canonical, highlight=i)
    V = canonical.values
    f = int(np.argmax(np.abs(V[i])))
    others = np.delete(np.arange(200), i)
    pct = fmt_pct(np.count_nonzero(np.abs(V[others, f]) < abs(V[i, f])) / 199)
    val = fmt_sig(canonical.data[i, f], 3) if f < 7 else SF.CATEGORIES[canonical.codes[i, f]]
    s = (f"Row {i}: largest contribution {canonical.feature_names[f]} = {val} "
         f"({fmt_sig(V[i, f], 2, signed=True)}), larger in absolute size than in {pct} of the other rows.")
    assert s in t and word_count(t) <= 80
    assert text(canonical, highlight=-193) == t                 # negative positions as es[i]
    with pytest.raises(IndexError):
        TG.global_text(canonical, highlight=200)
    with pytest.raises(TypeError):
        TG.global_text(canonical, highlight=True)


def test_highlight_among_selected_rows_and_alone(canonical):
    t = text(canonical, highlight=3, rows=[3, 4, 5])
    assert "of the other rows" in t and "Over 3 rows" in t
    t1 = text(canonical, highlight=3, rows=[3])
    assert "Over 1 row," in t1 and "Row 3: largest contribution" in t1 and "other rows" not in t1


def test_highlight_outlives_g3(canonical):
    """The highlight is asked for by name: the cap drops G3 before it."""
    t = text(canonical, highlight=7)
    assert has(t, "Row 7:")
    assert "Higher values" not in t                            # 67 + 19 words > 80: G3 dropped first


# ============================================================================ every clause survives 80 words
def test_every_optional_sentence_prints_at_the_default_cap(canonical, pair_set):
    seen = {
        "G3 numeric": has(text(canonical), "Higher values of"),
        "G3 categorical": has(text(with_values(canonical, canonical.values * np.r_[np.ones(7), 10.0])), "For colour"),
        "G4": has(text(pair_set), "Strongest pair interaction"),
        "G4 estimate": "an estimate:" in text(with_fired(pair_set, [1], CHECK_BITS["D3"] | CHECK_BITS["D1"])),
        "G4 with D3 closing": has(text(with_fired(pair_set, [1], CHECK_BITS["D3"])), "Strongest pair"),
        "G5": has(text(tied_set(canonical)), "Tied features cannot be ranked apart"),
        "highlight": has(text(canonical, highlight=0), "Row 0:"),
    }
    assert all(seen.values()), seen


@pytest.mark.filterwarnings("ignore:highlight=:shapcub.ShapcubNote")  # the row sentence left out at a small cap
def test_cap_order(random_set):
    """Drop G5, then G4, then G3, then the highlight, then shorten K (to 1)."""
    rng = np.random.default_rng(5)
    V = random_set.values.copy()
    V[:, 6] = V[:, 2][::-1] * 1.0                              # tie partner for the top feature x2
    es = dataclasses.replace(random_set, values=V)
    full = text(es, highlight=0, max_words=500)
    assert all(has(full, s) for s in ("Strongest pair", "Row 0:")) and "cannot be ranked apart" in full
    words = word_count(full)
    seq = []
    for m in range(words, 0, -1):
        try:
            t = TG.global_text(es, highlight=0, max_words=m)
        except ValueError:
            break
        assert word_count(t) <= m
        state = ("cannot be ranked apart" in t, has(t, "Strongest pair"), has(t, "Higher values"), has(t, "Row 0:"),
                 t.count(" and ") + t.count(", "))
        if not seq or seq[-1] != state:
            seq.append(state)
    tie, pair, g3, hl = (list(x) for x in zip(*[s[:4] for s in seq]))
    for flags in (tie, pair, g3, hl):                          # once dropped, never back
        assert flags == sorted(flags, reverse=True)
    first_false = lambda f: f.index(False) if False in f else len(f)  # noqa: E731
    assert first_false(tie) <= first_false(pair) <= first_false(hl)


def test_shortest_text_error(canonical):
    shortest = TG._join([TG._g1(canonical, np.arange(200)),
                         TG._g2([f"x{i}" for i in range(7)] + ["colour"], R.importance(canonical).reliance, [0]),
                         TG._g6(canonical, np.arange(200))])
    k = word_count(shortest)
    assert text(canonical, max_words=k) == shortest
    with pytest.raises(ValueError, match=re.escape(f"max_words={k - 1} is below the shortest text ({k} words)")):
        TG.global_text(canonical, max_words=k - 1)


# ============================================================================ closing sentence (G6)
def test_g6_variants(canonical):
    es = canonical
    t = text(es)
    assert t.endswith("No check flagged a problem in any row; values exact if no group of 5 or more features interacts.")
    w = with_fired(es, [1, 2, 3], CHECK_BITS["D1"] | CHECK_BITS["D3"])
    w = with_fired(w, [9], CHECK_BITS["D3"])
    assert text(w).endswith("Warning: 3 of 200 rows were flagged (interactions of 5 or more features); their values, "
                            "and the averages above, are approximate.")
    d0 = with_fired(w, [4], CHECK_BITS["D0"])
    assert text(d0).endswith("Warning: 5 of 200 rows were flagged, 1 with model output that was not repeatable; "
                             "their values, and the averages above, are unreliable.")
    enum = dataclasses.replace(es, plan=dataclasses.replace(es.plan, method="enumeration", params={}))
    assert text(enum).endswith("Computed from all 256 coalitions for every row, so exact up to rounding.")
    perm = dataclasses.replace(es, plan=dataclasses.replace(es.plan, method="permutation", params={}))
    assert text(perm).endswith("Sampling estimates; no error bound.")
    d5 = with_fired(perm, [0, 1], CHECK_BITS["D5"])
    rec = d5.diagnostics.copy()
    rec["se_max"][[0, 1]] = 0.5
    assert text(dataclasses.replace(d5, diagnostics=rec)).endswith(
        "Sampling estimates with no error bound; in 2 of 200 rows the standard error exceeds 10% of the row's largest value.")
    # a NaN standard error (fewer than 10 pairs) is not "exceeds 10%"
    rec["se_max"][[0, 1]] = np.nan
    assert text(dataclasses.replace(d5, diagnostics=rec)).endswith(
        "Sampling estimates with no error bound; too few samples to estimate the standard error; pass a larger budget.")
    rec["se_max"][0] = 0.5
    assert text(dataclasses.replace(d5, diagnostics=rec)).endswith(
        "in 2 of 200 rows the standard error exceeds 10% of the row's largest value or cannot be estimated.")
    h21 = dataclasses.replace(es, plan=dataclasses.replace(es.plan, method="hermite(2,1)", params={"a": 2, "b": 1}))
    assert text(h21).endswith("values exact if no group of 4 or more features interacts.")
    fb = with_fired(es, [0], CHECK_BITS["D1"] | CHECK_BITS["D4"])
    assert "Warning: 1 of 200 rows were flagged" in text(fb)
    # rows= counts only the selected rows
    assert text(w, rows=~w.warned).endswith("No check flagged a problem in any row; values exact if no group of 5 or "
                                            "more features interacts.")


def test_all_zero_values(canonical):
    Z = np.zeros_like(canonical.values)
    es = with_values(canonical, Z)
    t = text(es, highlight=2)
    assert "No feature has a non-zero contribution in any row." in t and "Row 2: no feature" in t
    assert "Largest" not in t


def test_small_sets(canonical):
    for N in (1, 2, 5):
        es = SF.make_set("canonical", N, seed=4)
        t = text(es, highlight=0)
        assert word_count(t) <= 80 and "cannot be ranked apart" not in t
        assert t.startswith(f"Over {N} row" + ("," if N == 1 else "s,"))


# ============================================================================ caps and the long-label grid
LONG = ["a", "two words", "three long words", "four words in name", "a name of six words here",
        "x" * 60, "Married-civ-spouse with a very long tail of extra words"]


def relabel(es, name_len, cat_len, out_kind, out_len, label_len, B=50):
    names = [f"{LONG[name_len]} {i}" if name_len else f"f{i}" for i in range(N_PLAYERS)]
    names = [n if len(set(names)) == N_PLAYERS else f"{n}{i}" for i, n in enumerate(names)]
    cats = {names[7]: [f"{LONG[cat_len]} {c}" for c in SF.CATEGORIES]}
    ow = output_words(out_kind, f"{LONG[out_len]} output",
                      target_label=LONG[out_len] if out_kind in ("probability", "log_odds") else None)
    idx = [f"{LONG[label_len]} {r}" for r in range(len(es))]
    plan = dataclasses.replace(es.plan, background_rows=B)
    return dataclasses.replace(es, feature_names=names, categories=cats, output_words=ow, index=idx, plan=plan)


GRID = list(itertools.product([0, 3, 5, 6], [2, 6], ["probability", "game"], [4, 6], [0, 4]))


@pytest.fixture(scope="module")
def grid_sets():
    base = SF.make_set("random", 30, seed=1)
    cat = SF.make_set("canonical", 30, seed=1)
    V = cat.values.copy()
    V[:, 7] *= 20.0
    cat = with_values(cat, V)
    tied = tied_set(SF.make_set("canonical", 30, seed=1))
    return [base, cat, tied]


CLOSINGS = {
    "none": lambda es: es,
    "D1": lambda es: with_fired(es, list(range(0, len(es), 2)), CHECK_BITS["D1"]),
    "D3": lambda es: with_fired(es, [0, 1], CHECK_BITS["D3"]),
    "D0": lambda es: with_fired(es, [0], CHECK_BITS["D0"] | CHECK_BITS["D1"]),
    "enumeration": lambda es: dataclasses.replace(es, plan=dataclasses.replace(es.plan, method="enumeration")),
    "permutation": lambda es: with_fired(dataclasses.replace(es, plan=dataclasses.replace(es.plan, method="permutation")),
                                         [0], CHECK_BITS["D5"]),
}


@pytest.mark.filterwarnings("ignore:highlight=:shapcub.ShapcubNote")  # the row sentence left out at a small cap
@pytest.mark.parametrize("closing", list(CLOSINGS))
def test_long_label_grid(grid_sets, closing):
    """Shortest text <= 63 + L words (L the most words of a label) for any labels and counts; the cap is
    never exceeded; wording rule."""
    longest_shortest = 0
    for es0 in grid_sets:
        es0 = CLOSINGS[closing](es0)
        for g in GRID:
            es = relabel(es0, *g, B=1 if g[0] == 6 else 123456)
            N = len(es)
            ids = np.arange(N)
            imp = R.importance(es)
            names = TG._names(es)
            shortest = TG._join([TG._g1(es, ids),
                                 TG._g2(names, imp.reliance, [int(imp.order[0])], TG._ties(imp), compact=True),
                                 TG._g6(es, ids)])
            k = word_count(shortest)
            longest_shortest = max(longest_shortest, k)
            L = max(word_count(n) for n in names)
            assert k <= 63 + L <= 78, shortest
            for m in (k, k + 7, 78, 80, 100):
                t = text(es, max_words=m, highlight=N - 1)
                assert word_count(t) <= m
                assert not wording_violations(t, text=True), t
    assert longest_shortest > 40      # the grid reaches long texts


def test_fifteen_word_labels_keep_the_default_cap(canonical):
    """Labels follow the figures (30 characters): a label can be 15 words. With a tie at the top,
    the longest closing sentence and the longest output words the default cap still holds (63 + 15)."""
    es = with_fired(tied_set(canonical), [0, 1], CHECK_BITS["D3"])
    names = [" ".join("abcdefghijklmn") + f" {i}" for i in range(N_PLAYERS)]
    assert all(len(n) <= 30 and word_count(n) == 15 for n in names)
    ow = output_words("probability", "p", target_label="three long words")
    es = dataclasses.replace(es, feature_names=names, categories={names[7]: list(SF.CATEGORIES)}, output_words=ow,
                             plan=dataclasses.replace(es.plan, background_rows=123456))
    t = text(es)
    assert word_count(t) <= 80 and "(tied with" in t
    shortest = text(es, max_words=78)
    assert "(tied with the next)" in shortest or "(tied with a b c" in shortest


def test_counts_with_thousands_are_one_word(canonical):
    es = dataclasses.replace(canonical, plan=dataclasses.replace(canonical.plan, background_rows=1_234_567))
    t = text(es)
    assert "(1,234,567 background rows)" in t
    assert "(1 background row)" in text(dataclasses.replace(canonical, plan=dataclasses.replace(canonical.plan,
                                                                                                 background_rows=1)))


# ============================================================================ house rules
def test_deterministic_and_set_unchanged(random_set):
    before = random_set.values.copy(), random_set.diagnostics.copy()
    a = text(random_set, highlight=3)
    b = text(random_set, highlight=3)
    assert a == b
    np.testing.assert_array_equal(random_set.values, before[0])
    assert random_set.diagnostics.tobytes() == before[1].tobytes()


def test_es_text_delegates(canonical):
    assert canonical.text(highlight=4) == TG.global_text(canonical, highlight=4)


def test_import_is_numpy_only():
    code = ("import sys, shapcub.text_global; "
            "assert not {'pandas', 'matplotlib', 'shap', 'shapiq'} & set(sys.modules), sorted(sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_zz_every_emitted_string_follows_the_wording_rule():
    """Runs last in the file: every text produced above, and every error message."""
    assert len(EMITTED) > 100
    for t in EMITTED:
        assert not wording_violations(t, text=True), t
    msgs = ["max_words=3 is below the shortest text (40 words)", "coverage must lie in (0, 1], not 2",
            "k_max must be >= 1, not 0", "highlight is a row position (an int)"]
    for m in msgs:
        assert not wording_violations(m, text=True)


def test_highlight_kept_before_the_list_is_shortened_and_noted_when_dropped(random_set):
    """es.text(highlight=0) keeps the asked-for row sentence: the cap shortens the feature list before
    it drops the highlight, and a note says when the highlight is dropped."""
    import warnings
    from shapcub._common import ShapcubNote
    ids = np.arange(len(random_set))
    imp = R.importance(random_set)
    names = TG._names(random_set)
    top = [int(imp.order[0])]
    m = min(word_count(TG._join([TG._g1(random_set, ids), TG._g2(names, imp.reliance, top, TG._ties(imp), compact=c),
                                 TG._highlight(random_set, ids, 0, names), TG._g6(random_set, ids)]))
            for c in (False, True))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ShapcubNote)              # it fits: no note
        assert has(TG.global_text(random_set, highlight=0, max_words=m), "Row 0:")
    with pytest.warns(ShapcubNote, match=r"highlight=0: the row sentence does not fit in max_words="):
        t = TG.global_text(random_set, highlight=0, max_words=m - 1)
    assert not has(t, "Row 0:") and word_count(t) <= m - 1
