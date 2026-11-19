"""Tests of shapcub.text: the worked example verbatim, clause selection, the closing guarantee
sentence per method and status, the word cap, determinism, numbers and the wording rule."""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest

import _factory as F
from shapcub import games
from shapcub import text as TX
from shapcub import style
from shapcub._common import _fmt_difference, fmt_int, fmt_levels, fmt_pct, fmt_sig, word_count, wording_violations
from shapcub._types import CHECK_BITS

from test_diagnostics import NAMES14, run_row

SESSION3_TEXT = ("Predicted probability 0.0161 against an average of 0.2320 over 20 reference rows (−0.2159). Largest "
                 "contributions: sex −0.14, relationship +0.11 and native country −0.079 (55% of all absolute "
                 "contributions). On its own, native country would raise the probability (+0.030); its interactions "
                 "reverse this. Warning: the checks detected interactions of 5 or more features, so the values are "
                 "approximate.")
METHODS = ["hybrid", "hermite(2,2)", "hermite(2,1)", "hermite(1,2)", "hermite(1,1)", "permutation", "enumeration"]


def explain(game, n, method, *, seed=0, names=None, background_rows=1, output_kind="game", grand_spread=None,
            **fields):
    """A factory Explanation carrying the verdict of shapcub.diagnostics (step 4)."""
    r = run_row(game, n, method, seed=seed, names=names, background_rows=background_rows, output_kind=output_kind,
                grand_spread=grand_spread)
    e = F.make_explanation(game, n, method, seed=seed, names=names, output_kind=output_kind,
                           background_rows=background_rows, verdict=r.verdict, **fields)
    return dataclasses.replace(e, diagnostics=r.record)


def kadd(n, t, seed, n_terms=60):
    return games.random_k_additive(n, t, seed=seed, n_terms=n_terms)


def dividend(n, terms):
    return games.DividendGame(n, list(terms), list(terms.values()))


def numbers(s: str) -> list[str]:
    return re.findall(r"(?<!\w)[+−]?\d(?:[\d,]*\d)?(?:\.\d+)?(?:e-?\d+)?%?", s)


def allowed_numbers(e) -> set[str]:
    """Every number the text may print: fmt_sig / fmt_pct / fmt_int of a field of the explanation."""
    n = len(e.values)
    phi = np.asarray(e.values)
    xs = [e.prediction - e.baseline, *phi, *e.alone]
    if e.pair_index is not None:
        xs += list(e.pair_index[np.triu_indices(n, 1)])
    if e.standard_error is not None:
        xs.append(float(np.max(e.standard_error)))
    out = {fmt_sig(x, 2, signed=s) for x in xs for s in (True, False)}
    out |= set(fmt_levels([e.prediction, e.baseline]))           # the two levels, printed together
    out.add(_fmt_difference([e.prediction, e.baseline], e.prediction - e.baseline))  # their difference
    order = np.argsort(-np.abs(phi), kind="stable")
    S = np.abs(phi).sum()
    out |= {fmt_pct(np.abs(phi[order[:k]]).sum() / S) for k in range(1, n + 1)} if S > 0 else set()
    if e.higher_part is not None:
        tot = np.abs(e.alone) + np.abs(e.pairs_part) + np.abs(e.higher_part)
        out |= {fmt_pct(h / t) for h, t in zip(np.abs(e.higher_part), tot) if t > 0}
    out |= {fmt_pct(e.diagnostics["s_end"])} if np.isfinite(e.diagnostics["s_end"]) else set()
    out |= {fmt_int(e.background_rows), fmt_int(2 ** n), fmt_int(e.n_evaluations), "3", "4", "5", str(n + 1)}
    out |= {str(k + 1) for k in range(1, 9)}  # class orders k + 1 of the methods
    return out


# ------------------------------------------------------------------ worked example
@pytest.fixture(scope="module")
def session3():
    t = np.load(Path(__file__).parent / "data" / "worked_example_table.npy")
    return explain(games.TableGame(t), 14, "hybrid", seed=0, names=NAMES14, background_rows=20,
                   output_kind="probability", output_name="predict_proba[:, 1] (class '>50K')")


def test_session3_text_verbatim(session3):
    s = TX.short_text(session3)
    assert s == SESSION3_TEXT and word_count(s) == 57
    assert session3.text() == s  # the Explanation delegate


def test_session3_with_instance_values(session3):
    shown = [f"v{i}" for i in range(14)]
    shown[11] = "Female"
    shown[9] = "Not-in-family-and-more"
    e = dataclasses.replace(session3, display_values=shown)
    s = TX.short_text(e)
    assert "sex = Female −0.14, relationship = Not-in-family-… +0.11" in s   # the figures' labels
    assert style._fit_labels(["relationship"], ["Not-in-family-and-more"]) == ["relationship = Not-in-family-…"]


# ------------------------------------------------------------------ clauses
def test_masked_clause():
    n = 6
    g = dividend(n, {(0,): 3.0, (1,): 2.0, (2,): 0.1, (3,): 2.0, (3, 4): -4.0, (5,): 0.05})
    e = explain(g, n, "hermite(2,2)")
    s = TX.short_text(e)
    assert abs(e.values[3]) < 1e-12  # zero up to rounding, printed as fmt_sig gives it
    assert (f"On its own x3 would give {fmt_sig(2.0, 2, signed=True)}, but it gets only {fmt_sig(e.values[3], 2, signed=True)}; its "
            "interactions offset this.") in s


def test_pair_clause_and_no_warning_ending():
    n = 6
    g = dividend(n, {(0,): 1.0, (1,): 1.0, (0, 1): 2.0, (2,): 0.2, (3,): 0.1, (4,): 0.1, (5,): 0.1})
    e = explain(g, n, "hybrid")
    pair = f"On average, x0 and x1 interact to add {fmt_sig(2.0, 2, signed=True)} to the output beyond their separate contributions."
    assert word_count(pair) <= 18  # the pair sentence is short
    s = TX.short_text(e, max_words=80)
    assert word_count(s) == 65 and pair in s
    assert s.endswith("No check flagged a problem; values exact if no group of 5 or more features interacts; the "
                      "pair effect exact if no group of 4 or more features interacts.")
    # at the default cap the compact ending keeps the pair clause
    s60 = TX.short_text(e)
    assert pair in s60 and word_count(s60) == 55
    assert s60.endswith("No check fired; values exact if no group of 5 or more features interacts (pair effect: 4 "
                        "or more).")
    assert wording_violations(s60, text=True) == []
    s50 = TX.short_text(e, max_words=50)  # only then is the clause dropped
    assert " interact:" not in s50 and f"x0 {fmt_sig(2.0, 2, signed=True)} and x1 {fmt_sig(2.0, 2, signed=True)}" in s50


def test_high_clause_and_its_skip_when_values_warned():
    n = 6
    g = dividend(n, {(0, 1, 2): 3.0, (3,): 0.1, (4,): 0.1, (5,): 0.1})
    e = explain(g, n, "hermite(2,1)")  # no pair index; the order split is available
    s = TX.short_text(e)
    assert "For x0, groups of three or more features account for 100% of the absolute size of its three parts." in s
    assert s.endswith("No check flagged a problem; values exact if no group of 4 or more features interacts.")
    g6 = games.DividendGame(n, [tuple(range(n))], [3.0])  # far outside H(2,1): D1 fired, the clause is skipped
    e6 = explain(g6, n, "hermite(2,1)")
    assert int(e6.diagnostics["fired"]) & CHECK_BITS["D1"]
    assert "groups of three or more" not in TX.short_text(e6)


def test_flip_clause_lower():
    n = 5
    g = dividend(n, {(0,): -1.0, (0, 1): 3.0, (1,): 0.5, (2,): 0.2})
    s = TX.short_text(explain(g, n, "hermite(2,2)"))
    assert f"On its own, x0 would lower the output ({fmt_sig(-1.0, 2, signed=True)}); its interactions reverse this." in s


def test_d3_only_with_pair_clause():
    n = 9
    for seed in range(20):
        e = explain(kadd(n, 4, seed, n_terms=80), n, "hybrid", seed=seed % 2)
        s = TX.short_text(e, max_words=90)
        assert int(e.diagnostics["fired"]) == CHECK_BITS["D3"]
        if " interact to add " in s:
            assert s.endswith("Warning: interactions of 4 or more features were detected, so the pair effect is "
                              "approximate.")
            return
    pytest.fail("no order-4 game produced a pair clause")


# ------------------------------------------------------------------ closing sentence and special cases
def test_endings_per_method():
    n = 7
    g = kadd(n, 2, 3)
    assert TX.short_text(explain(g, n, "enumeration")).endswith("Computed from all 128 coalitions, so exact up to "
                                                                 "rounding.")
    e = explain(g, n, "permutation", seed=1)
    assert TX.short_text(e).endswith(f"Sampling estimate from {e.n_evaluations} coalitions, estimated standard error "
                                     f"up to {fmt_sig(e.standard_error.max())}; no error bound.")
    e = explain(kadd(n, 6, 3, n_terms=100), n, "hermite(1,1)")
    assert TX.short_text(e).endswith("Warning: the checks detected interactions of 3 or more features, so the values "
                                     "are approximate.")
    e = explain(g, n, "hybrid", background_rows=20, output_kind="probability", grand_spread=np.array([0.3]))
    assert TX.short_text(e).endswith("Warning: the model's output is not repeatable, so these values are unreliable.")


def test_one_reference_row_and_labels():
    n = 5
    g = kadd(n, 2, 0)
    for kind, label in (("probability", "Predicted probability"), ("log_odds", "Predicted log-odds"),
                        ("margin", "Raw score"), ("prediction", "Prediction"), ("game", "Output")):
        e = explain(g, n, "hermite(2,2)", output_kind=kind)
        s = TX.short_text(e)
        vN, v0 = fmt_levels([e.prediction, e.baseline])
        assert s.startswith(f"{label} {vN} against the reference row's {v0} "
                            f"({_fmt_difference([e.prediction, e.baseline], e.prediction - e.baseline)}).")


def test_fallback_text():
    n = 10
    e = explain(games.threshold_game(n, 5), n, "hermite(2,2)", background_rows=20, output_kind="probability")
    assert e.verdict.status == "fallback"
    s = TX.short_text(e)
    vN, v0 = fmt_levels([e.prediction, e.baseline])
    assert (vN, v0) == ("1.00", "0.00")
    assert s == (f"Predicted probability {vN} against an average of {v0} over 20 "
                 f"reference rows ({_fmt_difference([e.prediction, e.baseline], e.difference)}). The explained output behaves like a "
                 "threshold: the coalitions with few features present or absent account for almost none of the "
                 f"change from the baseline ({fmt_pct(e.diagnostics['s_end'])}). Use goal=\"exact\".")
    with pytest.raises(ValueError, match=r"max_words=10 is below the shortest text \(\d+ words\)"):
        TX.short_text(e, max_words=10)


def test_all_values_zero():
    n = 5
    g = games.DividendGame(n, [], [], constant=2.0)
    s = TX.short_text(explain(g, n, "hermite(2,2)"))
    assert "No feature receives a non-zero value." in s and "Largest" not in s


def test_labels_are_the_figures_labels():
    """The text cuts names and values by the rule of the figures (30-character labels), not to 3
    words and 12 characters ("occupation = Machine-op-...")."""
    from shapcub import plots
    n = 4
    names = ["occupation", "a very long feature name", "b", "c"]
    shown = ["Machine-op-inspct", "value", "1", "2"]
    g = dividend(n, {(0,): 2.0, (1,): 1.0, (2,): 0.5, (3,): 0.25})
    e = explain(g, n, "hermite(2,2)", names=names, display_values=shown)
    s = TX.short_text(e)
    assert TX._names(e) == plots._labels(e)
    assert (f"occupation = Machine-op-inspct {fmt_sig(2.0, 2, signed=True)} and {plots._labels(e)[1]} "
            f"{fmt_sig(1.0, 2, signed=True)} (") in s
    long = ["x" * 40, "native-country-of-birth-and-more", "b", "c"]
    e2 = explain(g, n, "hermite(2,2)", names=long)
    assert TX._names(e2) == plots._labels(e2) == style._fit_labels(long, [None] * n)
    assert all(len(x) <= style.LABEL_WIDTH for x in TX._names(e2))


def test_long_labels_keep_the_default_cap():
    """Labels of 30 characters can be 15 words: the shortest text (T1 + one contribution + the longest
    ending) stays within 60 words, and every text within the cap."""
    n = 6
    names = [" ".join("abcdefghijklmn") + f" {i}" for i in range(n)]
    shown = [" ".join("pqrstuvwxyzabc") for _ in range(n)]
    for kw in ({}, {"display_values": shown}):
        for method in ("hybrid", "hermite(1,1)", "permutation"):
            for order in (2, 4, 6):
                e = explain(kadd(n, order, 7), n, method, names=names, background_rows=123456,
                            output_kind="probability", **kw)
                s = TX.short_text(e)
                assert word_count(s) <= 60, s
                assert wording_violations(s, text=True) == []


# ------------------------------------------------------------------ cap, determinism, numbers, wording
def test_cap_order_list_then_compact_ending_then_clause(session3):
    """Over the cap K is reduced first (never below the feature a flip clause names), then
    the ending takes its compact form, and only then is the clause dropped."""
    full = TX.short_text(session3)
    assert word_count(full) == 57
    s52 = TX.short_text(session3, max_words=52)  # the flip names native country (third): K stays 3
    assert "On its own, native country" in s52 and word_count(s52) == 52
    assert s52.endswith("Warning: interactions of 5 or more features detected; values approximate.")
    assert wording_violations(s52, text=True) == []
    s50 = TX.short_text(session3, max_words=50)
    assert "On its own" not in s50 and "native country −0.079" in s50 and word_count(s50) == 43
    s40 = TX.short_text(session3, max_words=40)
    assert "Largest contributions: sex −0.14 and relationship +0.11 (" in s40 and word_count(s40) <= 40
    s37 = TX.short_text(session3, max_words=37)
    assert "Largest contribution: sex −0.14 (" in s37 and word_count(s37) == 37
    with pytest.raises(ValueError, match=r"^max_words=36 is below the shortest text \(37 words\)$"):
        TX.short_text(session3, max_words=36)


def test_compact_endings_keep_the_allowed_wording():
    n = 7
    g = kadd(n, 2, 3)
    for method in METHODS:
        e = explain(g, n, method, seed=1)
        fired = int(e.diagnostics["fired"])
        for pair in (False, True):
            full, short = TX._t4(e, fired, pair), TX._t4(e, fired, pair, compact=True)
            assert word_count(short) <= word_count(full)
            assert wording_violations(short, text=True) == []


def _pair_population():
    """Factory explanations with the names users have: x0.., census names, census names with values."""
    values = ["39", "Private", "Bachelors", "13", "Married-civ-spouse", "Exec-managerial", "Husband", "White"]
    n = 8
    for k, method in enumerate(METHODS):
        for order in (2, 3, 4, 6):
            for seed in range(6):
                kw = {} if seed % 3 == 0 else dict(names=NAMES14[:n])
                if seed % 3 == 2:
                    kw["display_values"] = values
                yield explain(kadd(n, order, 900 + 13 * k + seed), n, method, seed=seed % 2,
                              background_rows=1 + 19 * (seed % 2), output_kind=("probability", "game")[seed % 2],
                              **kw)


def test_pair_clause_survives_the_default_cap():
    """Where a pair clause is selected it prints at max_words=60 in at least 90% of cases;
    the text never exceeds the cap."""
    selected = printed = 0
    for e in _pair_population():
        s = TX.short_text(e)
        assert word_count(s) <= 60
        if " interact to add " in TX.short_text(e, max_words=10 ** 6):
            selected += 1
            printed += " interact to add " in s
    assert selected >= 30
    assert printed >= 0.9 * selected, (printed, selected)


def _grid():
    n = 8
    for k, method in enumerate(METHODS):
        for order in (1, 2, 3, 4, 6, 8):
            for seed in range(2):
                g = kadd(n, order, 1000 + 7 * k + seed, n_terms=100)
                yield explain(g, n, method, seed=seed, names=[f"feature {chr(97 + i)} name" for i in range(n)],
                              display_values=[f"value {chr(97 + i)} that is long" for i in range(n)],
                              background_rows=1 + 19 * seed, output_kind=("probability", "game")[seed])
    yield explain(games.threshold_game(10, 5), 10, "hybrid")
    yield explain(kadd(n, 3, 1), n, "hybrid", background_rows=4, output_kind="prediction",
                  grand_spread=np.array([1.0]))


def test_grid_cap_determinism_numbers_and_wording():
    statuses = set()
    for e in _grid():
        s = TX.short_text(e)
        statuses.add(e.verdict.status)
        assert word_count(s) <= 60
        assert TX.short_text(e) == s
        assert wording_violations(s, text=True) == [], s
        ok = allowed_numbers(e)
        stray = [x for x in numbers(s) if x not in ok and x.lstrip("+−") not in ok]
        assert stray == [], (s, stray)
    assert statuses == {"no_warning", "warning", "fallback"}


# ------------------------------------------------------------------ clause thresholds and arguments
def _with_parts(values, alone, pairs=None, higher=None):
    """An in-class factory explanation (no check fired) whose values and parts are replaced; no pair index."""
    n = len(values)
    e = explain(kadd(n, 2, 1), n, "hermite(2,1)")
    values, alone = np.asarray(values, dtype=float), np.asarray(alone, dtype=float)
    pairs = np.zeros(n) if pairs is None else np.asarray(pairs, dtype=float)
    higher = values - alone - pairs if higher is None else np.asarray(higher, dtype=float)
    assert int(e.diagnostics["fired"]) == 0 and e.pair_index is None
    return dataclasses.replace(e, values=values, raw_values=values, alone=alone, pairs_part=pairs, higher_part=higher)


def test_masked_clause_thresholds():
    """masked: first i outside K with |a_i| >= min_K |phi| and |phi_i| <= 0.5 |a_i|."""
    masked = lambda phi2, a2: "gets only" in TX.short_text(  # noqa: E731
        _with_parts([10.0, 6.0, phi2, 0.1], [10.0, 6.0, a2, 0.1]))
    assert masked(3.0, 6.1)            # 3.0 <= 3.05 and 6.1 >= 6
    assert not masked(3.2, 6.1)        # 3.2 > 0.5 * 6.1
    assert not masked(2.9, 5.9)        # |a| below the smallest listed contribution
    s = TX.short_text(_with_parts([10.0, 6.0, 3.0, 0.1], [10.0, 6.0, 6.1, 0.1]))
    assert f"On its own x2 would give +6.1, but it gets only {fmt_sig(3.0, 2, signed=True)}; its interactions offset this." in s
    assert f"x0 {fmt_sig(10.0, 2, signed=True)} and x1 {fmt_sig(6.0, 2, signed=True)} (84% of all absolute contributions)" in s


def test_high_clause_thresholds():
    """high: |h_i| >= high_share (|a_i| + |p_i| + |h_i|) and >= floor max|phi|."""
    text = lambda p0, h0, **kw: TX.short_text(  # noqa: E731
        _with_parts([10.0, 1.0, 1.0], [4.0, 1.0, 1.0], pairs=[p0, 0.0, 0.0], higher=[h0, 0.0, 0.0]), **kw)
    assert "For x0, groups of three or more features account for 35% of the absolute size" in text(2.5, 3.5)
    assert "groups of three or more" not in text(2.8, 3.2)             # 32% < 33%
    assert "groups of three or more" in text(2.8, 3.2, high_share=0.3)
    assert "groups of three or more" not in text(2.5, 3.5, floor=0.4)  # 3.5 < 0.4 * 10


def test_coverage_and_k_max_arguments(session3):
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="coverage must lie in"):
            TX.short_text(session3, coverage=bad)
    with pytest.raises(ValueError, match="k_max must be >= 1"):
        TX.short_text(session3, k_max=0)
    e = _with_parts([5.0, 3.0, 1.0, 1.0], [5.0, 3.0, 1.0, 1.0])
    assert f"Largest contribution: x0 {fmt_sig(5.0, 2, signed=True)} (50% of" in TX.short_text(e, coverage=0.5)
    assert (f"x0 {fmt_sig(5.0, 2, signed=True)} and x1 {fmt_sig(3.0, 2, signed=True)} (80% of"
            in TX.short_text(e, coverage=0.8))
    s5, s3, s1 = (fmt_sig(v, 2, signed=True) for v in (5.0, 3.0, 1.0))
    assert f"x0 {s5}, x1 {s3}, x2 {s1} and x3 {s1} (100% of" in TX.short_text(e, coverage=1.0, k_max=4)
    assert f"x0 {s5}, x1 {s3} and x2 {s1} (90% of" in TX.short_text(e, coverage=1.0)       # k_max = 3 caps the list
