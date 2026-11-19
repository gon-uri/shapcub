"""Tests of shapcub.diagnostics: statistics and records against brute force
(tests/_truth), checks on and off their classes, notes, verdict texts and the set verdict."""
from __future__ import annotations

import dataclasses
import math
import textwrap
import warnings
from itertools import combinations
from typing import Any, NamedTuple

import numpy as np
import pytest

import _factory as F
import _truth as T
from shapcub import diagnostics as D
from shapcub import games, rules
from shapcub._common import G_ORDER, fmt_sig, spearman, wording_violations
from shapcub._types import CHECK_BITS, DIAGNOSTICS_DTYPE, Floors, SetVerdict, Verdict, VerdictContext
from shapcub.rules import CubatureResult

TOL = 1e-10
NAMES14 = ["age", "capital gain", "capital loss", "hours per week", "sampling weight", "work class", "education",
           "marital status", "occupation", "relationship", "race", "sex", "native country", "education (years)"]
U32 = 2.0 ** -24

SESSION3_VERDICT = """\
WARNING: interactions of 5 or more features detected; the values are approximate.
Remedy: goal="exact" (16,384 coalitions, 327,680 predictions; exact for every model).
  ! The values did not add up to the prediction minus the baseline before adjustment (gap
    +0.0068, 1.2% of the sum of their absolute values). A gap above the rounding level assumed
    for this model (5.3e-15) means that groups of 5 or more features interact in the explained
    output (this model, output scale and background), outside the exactness class of the hybrid
    rule, or that the model output is not deterministic. The size of the gap is not an error
    bound. Probabilities add interactions of every order through the link function;
    output="log_odds" is often within the class.
  ! Two rules computed from the same model calls disagree: the hybrid rule and H(2,2) differ by
    up to 0.021 (education (years)), 16% of the largest value. Above the rounding level this
    means groups of 5 or more interacting features.
  ! The pair checks exceed the rounding level (largest row-sum defect 0.39, occupation; largest
    midpoint defect 0.17, occupation × native country): groups of 4 or more features interact
    and the pairwise interaction indices are estimates without guarantee.
  i A feature the model ignores need not get zero here: the adjustment gives every feature the
    share −0.00048 of the gap, and outside the exactness class the array midpoint and the
    row-sum correction of the pair indices also leak. Small values and small pair indices are
    not evidence that a feature matters; "alone", "pairs" and pair_index_raw["trapezoid"] give
    zero to such a feature for every model.
  i "alone", "pairs" and the pair values with all other features absent or present are exact
    for every model; the approximation is entirely in "3+ groups", the values and the indices."""


# ------------------------------------------------------------------ the pipeline step 4, on factory stores
class Row(NamedTuple):
    table: np.ndarray
    q: Any
    result: CubatureResult
    stats: dict
    floors: Floors
    context: VerdictContext
    verdict: Verdict
    record: np.void
    store: Any


def make_result(game, n: int, method: str, seed, store) -> CubatureResult:
    """The rule's CubatureResult on the store's replay (written out for the factory)."""
    method, params = F.normalise_method(method)
    replay = store.replay()
    if method == "hybrid":
        return rules.hybrid(replay, n, array=F.array_for(n, seed), seed=None, levels=True, check_array=False)
    if method.startswith("hermite("):
        return rules.hermite(replay, n, params["a"], params["b"], levels=True)
    raw, _, se, _ = F.run_method(game, n, method, seed=seed)
    delta = float(store.v_grand[0] - store.v_empty[0])
    p = {"n_pairs": F.PERMUTATION_PAIRS, "seed": seed, "standard_error": se} if method == "permutation" else {}
    return CubatureResult(values=raw, n_evaluations=len(store.raw), efficiency_gap=float(raw.sum() - delta),
                          rule=method, exact_order=2 if method == "permutation" else n, empty_value=0.0,
                          grand_value=delta, params=p)


def run_row(game, n: int, method: str, *, seed=0, names=None, background_rows: int = 1, output_kind: str = "game",
            output_dtype: str = "float64", assume_order=None, dependence=None, grand_spread=None,
            values=None, is_game: bool = False) -> Row:
    method_n, _ = F.normalise_method(method)
    table = T.table_of(game, n)
    store = F.make_store(game, n, method_n, seed=seed, background_rows=background_rows)
    result = make_result(game, n, method_n, seed, store)
    if values is not None:
        result = dataclasses.replace(result, values=np.asarray(values, dtype=float))
    q = F.quantities_from_table(table, method_n, seed=seed)
    plan = F.make_plan(n, method_n, seed=seed, background_rows=background_rows, n_evaluations=len(store.raw),
                       output_kind=output_kind, assume_order=assume_order)
    small = output_dtype in ("float32", "float16")
    u = {"float32": U32, "float16": 2.0 ** -11}.get(output_dtype, F.U64)
    M = float(store.max_abs_raw[0])
    floors = F.make_floors(n, method_n, seed=seed, max_abs_raw=M, background_rows=background_rows,
                           unit_roundoff=u, kappa=8.0 if small else 1.0)
    ctx = VerdictContext(plan=plan, feature_names=tuple(names or [f"x{i}" for i in range(n)]),
                         output_kind=output_kind, output_dtype=output_dtype, background_rows=background_rows,
                         assume_order=assume_order, dependence=dependence, is_game=is_game)
    stats = D.statistics(q, result, plan)
    v, rec = D.run(q, result, stats, floors=floors, grand_spread=grand_spread, max_abs_raw=M, context=ctx)
    return Row(table, q, result, stats, floors, ctx, v, rec, store)


def kadd(n, t, seed, n_terms=60):
    return games.random_k_additive(n, t, seed=seed, n_terms=n_terms)


def close(a, b, tol=TOL):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    s = max(1.0, float(np.max(np.abs(np.nan_to_num(b)), initial=0.0)))
    return a.shape == b.shape and bool(np.all((np.abs(a - b) <= tol * s) | (np.isnan(a) & np.isnan(b))))


def fired_ids(rec) -> set[str]:
    return {k for k, bit in CHECK_BITS.items() if int(rec["fired"]) & bit}


METHODS = ["hybrid", "hermite(2,2)", "hermite(2,1)", "hermite(1,2)", "hermite(1,1)", "permutation", "enumeration"]


# ------------------------------------------------------------------ statistics and records against brute force
@pytest.mark.parametrize("method", METHODS)
def test_record_equals_brute_force_property(method):
    """The record (statistics with argmax, floors, fired bits) equals the one computed by brute force from
    the 2^n table (tests/_factory.make_record), over 10 games per method, orders 2..7, n 6..11."""
    for seed in range(10):
        n, order = 6 + seed % 6, 2 + seed % 6
        g = kadd(n, order, 100 + seed)
        r = run_row(g, n, method, seed=seed % 3)
        truth = F.make_record(r.table, method, np.asarray(r.result.values), r.floors, seed=seed % 3,
                              standard_error=r.result.params.get("standard_error"))
        scale = float(np.abs(r.table).max())
        arg_of = {"R_arg": "R", "C_arg": "C", "F_a": "F", "F_b": "F"}
        for name in DIAGNOSTICS_DTYPE.names:
            if name in arg_of and not truth[arg_of[name]] > 1e-9 * scale:
                continue  # the argmax of a statistic at rounding level is arbitrary
            if DIAGNOSTICS_DTYPE[name].kind in "iu":
                assert int(r.record[name]) == int(truth[name]), (method, seed, name)
            else:
                assert close(r.record[name], truth[name]), (method, seed, name, r.record[name], truth[name])


@pytest.mark.parametrize("seed", range(6))
def test_statistics_against_dividend_formulas(seed):
    n = 7 + seed % 4
    g = kadd(n, 3 + seed % 5, 300 + seed)
    r = run_row(g, n, "hybrid", seed=seed % 2)
    t = r.table
    div = T.statistics_from_dividends(t)
    arr = T.statistics_with_array(t, F.array_for(n, seed % 2))
    e = T.end_parts(t)
    s = r.stats
    assert close(s["C"], div["C"]) and close(s["A"], div["A"]) and close(s["B"], div["B"])
    assert close(s["R"], arr["R"]) and close(s["F"], arr["F"])
    assert close(s["E"], e["pair_present"] - e["pair_absent"])
    assert close(s["gap"], r.result.values.sum() - e["delta"])
    assert close(s["gap_h22"], T.hermite_values(t, 2, 2).sum() - e["delta"])
    assert close(s["s_end"], T.s_end(t))
    assert s["se"] is None
    # D2's identity: hybrid - H(2,2) = 8/15 R (app:diag(b,c)); H(2,1) - H(1,2) = C/3
    lev = {lv.rule: lv.values for lv in r.result.levels}
    assert close(r.result.values - lev["hermite(2,2)"], 8 / 15 * s["R"])
    assert close(lev["hermite(2,1)"] - lev["hermite(1,2)"], s["C"] / 3)


def test_statistics_availability_per_method():
    n = 8
    g = kadd(n, 4, 7)
    have = {}
    for m in METHODS:
        s = run_row(g, n, m).stats
        have[m] = {k for k, v in s.items() if v is not None}
    base = {"gap", "s_end"}
    assert have["hybrid"] == base | {"gap_h22", "R", "C", "F", "A", "B", "E"}
    assert have["hermite(2,2)"] == have["enumeration"] == base | {"gap_h22", "C", "A", "B", "E"}
    assert have["hermite(2,1)"] == base | {"A"}
    assert have["hermite(1,2)"] == have["hermite(1,1)"] == base
    assert have["permutation"] == base | {"se"}


@pytest.mark.parametrize("seed", range(4))
def test_statistics_vanish_on_their_classes(seed):
    """G on the rule's class, G22, R on V4, C, F on V3, A, B on V2."""
    n = 9
    for order in (2, 3, 4):
        r = run_row(kadd(n, order, 40 + seed, n_terms=80), n, "hybrid", seed=seed)
        s, scale = r.stats, float(np.abs(r.table).max())
        z = lambda x: float(np.max(np.abs(x))) <= 1e-11 * scale
        assert z(s["gap"]) and z(s["gap_h22"]) and z(s["R"])
        assert z(s["C"]) == (order <= 3) and z(s["F"]) == (order <= 3)
        assert z(s["A"]) == (order <= 2) and z(s["B"]) == (order <= 2)


# ------------------------------------------------------------------ checks on and off the classes
@pytest.mark.parametrize("method,order", [("hybrid", 3), ("hermite(2,2)", 3), ("hermite(2,1)", 3), ("hermite(1,2)", 3),
                                          ("hermite(1,1)", 2), ("permutation", 2), ("enumeration", 8)])
def test_no_check_fires_inside_class(method, order):
    for seed in range(6):
        n = 8 + seed % 4
        r = run_row(kadd(n, min(order, n), seed, n_terms=80), n, method, seed=seed % 3)
        assert int(r.record["fired"]) == 0, (method, seed, fired_ids(r.record))
        v = r.verdict
        assert v.status == "no_warning" and v.warnings == [] and v.remedy == ""
        assert {c.id for c in v.checks} <= {"I3"}
        assert ("I3" in {c.id for c in v.checks}) == (method == "hybrid")


@pytest.mark.parametrize("method", ["hybrid", "hermite(2,2)"])
def test_only_d3_on_generic_order4_games(method):
    """C_i vanishes only on V3, so on generic V4 games the pair check fires and nothing else."""
    for seed in range(6):
        n = 9 + seed % 3
        r = run_row(kadd(n, 4, 10 + seed, n_terms=80), n, method, seed=seed % 2)
        assert fired_ids(r.record) == {"D3"}, (seed, fired_ids(r.record))
        v = r.verdict
        assert v.status == "warning" and v.remedy == ""
        assert v.headline == ("WARNING: interactions of 4 or more features detected; the pair indices are "
                              "approximate. No check concerns the values (exact if interaction order <= 4; "
                              "this is not confirmed).")
        assert [c.id for c in v.checks if c.id.startswith("D")] == ["D3"]
        assert {"I1", "I2"} <= {c.id for c in v.checks}


def test_out_of_class_warnings_match_factory_stand_in():
    """Status, headline, remedy and D-sentences agree with the factory's independent stand-in."""
    cases = [("hybrid", 7), ("hybrid", 6), ("hermite(2,2)", 6), ("hermite(2,1)", 5), ("hermite(1,1)", 4),
             ("hermite(1,2)", 5), ("permutation", 6), ("enumeration", 6)]
    for k, (method, order) in enumerate(cases):
        for seed in range(3):
            n = 9 + seed
            g = kadd(n, order, 500 + 10 * k + seed, n_terms=200)
            r = run_row(g, n, method, seed=seed, names=[f"f{i}" for i in range(n)], background_rows=3,
                        output_kind="probability")
            m, params = F.normalise_method(method)
            ref = F.make_verdict(r.record, m, F.method_params(m, seed), list(r.context.feature_names), n=n,
                                 background_rows=3, output_kind="probability")
            assert (r.verdict.status, r.verdict.headline, r.verdict.remedy) == (ref.status, ref.headline, ref.remedy)
            assert r.verdict.warnings == ref.warnings
            ours = [c for c in r.verdict.checks if c.id.startswith("D")]
            assert ours == list(ref.checks)


def test_far_outside_class_d6_and_remedy_for_large_n():
    n = 10
    g = games.DividendGame(n, [tuple(range(n))], [1.0])  # one dividend of size n: H(1,1) misses most of it
    r = run_row(g, n, "hermite(1,1)")
    has = fired_ids(r.record)
    assert {"D1", "D6"} <= has
    d6 = next(c for c in r.verdict.checks if c.id == "D6")
    assert d6.sentence.startswith("Before adjustment the values missed the prediction minus the baseline by ")
    assert "The end-layer rule H(1,1) is far outside its exactness class" in d6.sentence
    assert r.verdict.remedy == 'Remedy: goal="exact" (1,024 coalitions, 1,024 predictions; exact for every model).'
    # n > 20: the remedy is the permutation cross-check (record rebuilt in a 24-feature context)
    plan = dataclasses.replace(r.context.plan, n=24)
    ctx = dataclasses.replace(r.context, plan=plan, feature_names=tuple(f"x{i}" for i in range(24)))
    assert D.verdict_from_record(r.record, ctx).remedy == 'Remedy: cross-check with method="permutation".'


def test_threshold_game_is_fallback_with_d4_sentence():
    n = 10
    for method in ("hybrid", "hermite(2,2)", "hermite(1,1)"):
        r = run_row(games.threshold_game(n, 5), n, method)
        has = fired_ids(r.record)
        assert "D4" in has and has & {"D1", "D2"}
        assert r.record["s_end"] <= 0.05
        v = r.verdict
        assert v.status == "fallback"
        assert v.headline == "WARNING: the explained output behaves like a threshold; the values are unreliable."
        d4 = next(c for c in v.checks if c.id == "D4")
        assert d4.sentence.startswith("The explained output behaves like a threshold: the coalitions with few "
                                      "features present or absent account for almost none of the change from the "
                                      "baseline (")
        # n <= 20: the same switch as the remedy (permutation is not better than the hybrid there)
        assert d4.sentence.endswith(f'see expl.plot.context() and use goal="exact" ({2 ** n:,} coalitions, exact '
                                    'for every model), or method="permutation" with a large budget.')
        assert v.remedy.startswith('Remedy: goal="exact"')


def test_d4_needs_d1_or_d2_and_s_end_of_additive_games():
    n = 9
    for seed in range(5):
        r = run_row(kadd(n, 1, seed, n_terms=20), n, "hermite(1,1)")
        assert r.record["s_end"] >= 1 - 1e-12 and fired_ids(r.record) == set()
    rec = run_row(kadd(n, 3, 1), n, "hybrid").record.copy()
    rec["s_end"] = 0.0  # a tiny s_end alone fires nothing: D4 is evaluated in run() only after D1 or D2
    ctx = run_row(kadd(n, 3, 1), n, "hybrid").context
    assert D.verdict_from_record(rec, ctx).status == "no_warning"


def _null_space_order5_game(n: int, seed: int) -> games.DividendGame:
    """An order-5 game on which every statistic of the hybrid vanishes but the values are wrong
    (necessity, app:rem-necessary): dividends of sizes 4 and 5 in the null space of the checks."""
    terms = list(combinations(range(n), 4)) + list(combinations(range(n), 5))
    stat_rows, err_rows = [], []
    for T5 in terms:
        g = games.DividendGame(n, [T5], [1.0])
        r = run_row(g, n, "hybrid", seed=seed)
        s = r.stats
        iu, ju = np.triu_indices(n, 1)
        stat_rows.append(np.concatenate([[s["gap"], s["gap_h22"]], s["R"], s["C"], s["F"][iu, ju]]))
        err_rows.append(r.result.values - g.shapley_values())
    S, E = np.array(stat_rows).T, np.array(err_rows).T          # (stats, terms), (n, terms)
    _, sv, vt = np.linalg.svd(S)
    null = vt[int(np.sum(sv > 1e-10 * sv[0])):].T                # (terms, k)
    coef = null @ (null.T @ E[0])                                # largest error on player 0 in the null space
    coef /= np.abs(coef).max()
    return games.DividendGame(n, terms, coef)


def test_checks_are_necessary_only():
    """A game of order 5 can pass every check (necessary conditions only)."""
    n = 9
    g = _null_space_order5_game(n, seed=0)
    r = run_row(g, n, "hybrid", seed=0)
    assert g.order == 5
    assert int(r.record["fired"]) == 0 and r.verdict.status == "no_warning"
    err = np.abs(r.result.values - g.shapley_values()).max()
    assert err > 1e3 * r.floors.G and err > 1e-3 * np.abs(g.shapley_values()).max()
    assert r.verdict.headline.endswith("This does not prove the values exact.")


def test_d0_repeatability():
    n = 8
    g = kadd(n, 3, 2)
    quiet = run_row(g, n, "hybrid", background_rows=20, output_kind="probability", grand_spread=np.array([0.0]))
    assert "D0" not in fired_ids(quiet.record) and quiet.record["spread"] == 0.0
    r = run_row(g, n, "hybrid", background_rows=20, output_kind="probability", grand_spread=np.array([0.012]))
    assert "D0" in fired_ids(r.record) and r.verdict.status == "warning"
    assert r.verdict.headline == "WARNING: the model's output is not repeatable; these values are unreliable."
    d0 = r.verdict.checks[0]
    assert d0.id == "D0" and d0.sentence == (
        "The model returned different outputs for the same input (20 copies of the instance spread by 0.012). "
        "The rules and their checks assume a deterministic output and cannot tell noise from interactions; "
        "use noisy=True.")
    assert "I2" not in {c.id for c in r.verdict.checks}
    # one background row: the spread of the instance predicted twice is checked too
    one = run_row(g, n, "hybrid", background_rows=1, grand_spread=np.array([0.5]))
    assert one.record["spread"] == 0.5 and "D0" in fired_ids(one.record)
    assert one.verdict.checks[0].sentence.startswith(
        "The model returned different outputs for the same input (the instance, predicted twice, gave outputs "
        "0.50 apart).")
    none = run_row(g, n, "hybrid", background_rows=1, grand_spread=None)      # nothing evaluated twice
    assert math.isnan(none.record["spread"]) and "D0" not in fired_ids(none.record)
    # threshold 64 u max|v|: just below and just above
    M = float(r.store.max_abs_raw[0])
    for spread, fires in ((60 * F.U64 * M, False), (70 * F.U64 * M, True)):
        x = run_row(g, n, "hybrid", background_rows=5, grand_spread=np.array([spread]))
        assert ("D0" in fired_ids(x.record)) == fires
    # Check.threshold records the number the spread was compared against, not NaN
    assert d0.threshold == r.record["floor_spread"] == 64 * F.U64 * M
    x32 = run_row(g, n, "hybrid", background_rows=5, output_dtype="float32", grand_spread=np.array([1.0]))
    assert x32.verdict.checks[0].threshold == 64 * 2.0 ** -24 * float(x32.store.max_abs_raw[0])
    assert math.isnan(none.record["floor_spread"])         # D0 not computed: NaN, as every unused field
    assert D.verdict_from_record(r.record, r.context) == r.verdict


def test_d5_large_sampling_error():
    n = 8
    seen = set()
    for seed in range(8):
        g = kadd(n, (2, 3, 3, 6)[seed % 4], 900 + seed, n_terms=150)
        r = run_row(g, n, "permutation", seed=seed)
        se = r.result.params["standard_error"]
        fires = se.max() / np.abs(r.result.values).max() > 0.10
        seen.add(fires)
        assert ("D5" in fired_ids(r.record)) == fires
        if fires:
            assert r.verdict.headline == "WARNING: large sampling error; increase the budget."
            assert r.verdict.warnings[0].startswith("The sampling error is large: the standard error reaches ")
            assert r.verdict.warnings[0].endswith(" of the largest value. Increase the budget.")
        else:
            assert r.verdict.headline.startswith("Sampling estimate: no error bound; estimated standard error up to ")
            assert r.verdict.headline.endswith(f"(from {F.PERMUTATION_PAIRS} pairs of orders).")
    assert seen == {True, False}


def test_d1_sentence_assume_order_and_classifier():
    n = 9
    g = kadd(n, 6, 3, n_terms=100)
    r = run_row(g, n, "hermite(2,1)", assume_order=3, output_kind="probability")
    d1 = r.verdict.warnings[0]
    assert d1.endswith(" This contradicts assume_order=3. " + D.CLASSIFIER_SENTENCE)
    assert "outside the exactness class of the end-layer rule H(2,1)" in d1
    r2 = run_row(g, n, "hermite(2,1)")
    assert "assume_order" not in r2.verdict.warnings[0] and "Probabilities" not in r2.verdict.warnings[0]


# ------------------------------------------------------------------ notes
def test_i1_share_and_hermite_wording():
    n = 9
    g = kadd(n, 6, 4, n_terms=120)
    for method in ("hybrid", "hermite(2,2)"):
        r = run_row(g, n, method)
        i1 = next(c for c in r.verdict.checks if c.id == "I1")
        assert close(i1.statistic, -r.record["gap"] / n)
        assert ("array midpoint" in i1.sentence) == (method == "hybrid")


PAIR_WORDS = ("pair ind", "pair_index", "present")


@pytest.mark.parametrize("method", ["hermite(2,1)", "hermite(1,2)", "hermite(1,1)", "permutation"])
def test_notes_without_a_pair_index_name_no_pair_index(method):
    """I1 and I2 of a method without a pair index mention neither pair indices nor a pair
    end the method does not evaluate (H(2,1) has the absent end, H(1,2) the present end only)."""
    n = 8
    seen = set()
    for seed in range(6):
        r = run_row(kadd(n, 6, 40 + seed, n_terms=120), n, method, seed=seed)
        for c in r.verdict.checks:
            if c.id in ("I1", "I2"):
                seen.add(c.id)
                assert not any(w in c.sentence for w in PAIR_WORDS), c.sentence
                assert wording_violations(c.sentence) == []
                if c.id == "I1":
                    assert close(c.statistic, -r.record["gap"] / n)
                    assert ('"pairs"' in c.sentence) == (method == "hermite(2,1)")
                    assert ('"full context"' in c.sentence) == (method != "hermite(2,1)")
                else:
                    assert c.sentence == D.I2_ABSENT_ONLY and "absent" in c.sentence
    expect = {"hermite(2,1)": {"I1", "I2"}, "hermite(1,2)": {"I1"}, "hermite(1,1)": {"I1"}, "permutation": set()}
    assert seen == expect[method]


def test_notes_with_a_pair_index_keep_their_pair_words():
    n = 8
    for method in ("hybrid", "hermite(2,2)"):
        r = run_row(kadd(n, 6, 41, n_terms=120), n, method)
        ids = {c.id: c.sentence for c in r.verdict.checks}
        assert "pair_index_raw" in ids["I1"] and ids["I2"] == D.I2_SENTENCE


def test_i5_dependent_and_independent_columns():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4))
    assert not D.dependence_note(X, ["a", "b", "c", "d"]).fired
    Xd = np.column_stack([X, 3 * X[:, 1] + 1])
    chk = D.dependence_note(Xd, ["a", "b", "c", "d", "b3"])
    assert chk.fired and chk.id == "I5" and chk.threshold == 0.9 and close(chk.statistic, 1.0)
    assert chk.sentence.startswith("Some features are strongly dependent in the background (b and b3, rank "
                                   f"correlation {fmt_sig(1.0, 2, signed=True)}).")
    # equals the largest |spearman| over pairs, also with ties and missing values
    Xt = np.round(rng.normal(size=(30, 5)), 0)
    Xt[3, 2] = np.nan
    Xt[:, 4] = -Xt[:, 0] + 0.1 * rng.normal(size=30)
    chk = D.dependence_note(Xt, list("abcde"))
    best = max(abs(spearman(Xt[:, i], Xt[:, j])) for i, j in combinations(range(5), 2))
    assert close(chk.statistic, best, tol=1e-12)
    assert D.dependence_note(X[:9], list("abcd")) is None          # fewer than 10 background rows
    assert D.dependence_note(X[:, :1], ["a"]) is None              # one numeric column
    assert D.dependence_note(None, []) is None
    with pytest.raises(ValueError):
        D.dependence_note(X, ["a"])


def test_notes_i4_i5_i6_and_order():
    n = 8
    dep = D.dependence_note(np.column_stack([np.arange(20.0), np.arange(20.0) ** 2]), ["u", "v"])
    r = run_row(kadd(n, 6, 8, n_terms=100), n, "hybrid", background_rows=5, output_kind="prediction",
                output_dtype="float32", dependence=dep)
    ids = [c.id for c in r.verdict.checks]
    assert ids == sorted(ids, key=lambda s: (s[0] != "D", s))
    assert {"I3", "I4", "I5", "I6"} <= set(ids)
    i4 = next(c for c in r.verdict.checks if c.id == "I4")
    assert i4.sentence.startswith("The model returns 32-bit numbers; differences below ")
    i6 = next(c for c in r.verdict.checks if c.id == "I6")
    assert i6.sentence == ("The reference is only 5 background rows; the baseline and the values depend on this "
                           "choice, and another reference can change the ranking.")
    assert "I6" not in {c.id for c in run_row(kadd(n, 3, 8), n, "hybrid", background_rows=10,
                                              output_kind="prediction").verdict.checks}
    # explain_game (a set function) never gets I6; a plain function of rows (output kind "game") does
    assert "I6" not in {c.id for c in run_row(kadd(n, 3, 8), n, "hybrid", background_rows=5,
                                              is_game=True).verdict.checks}
    assert "I6" in {c.id for c in run_row(kadd(n, 3, 8), n, "hybrid", background_rows=5).verdict.checks}
    text = str(r.verdict)
    assert "  i The reference is only 5" in text and "authors' benchmark" not in text
    assert "authors' benchmark" in r.verdict.long()


def test_record_rebuild_equals_run_verdict():
    n = 9
    for k, method in enumerate(METHODS):
        for order in (3, 6):
            r = run_row(kadd(n, order, 70 + k, n_terms=120), n, method, background_rows=4, output_kind="probability",
                        grand_spread=np.array([1e-3 * (order == 6)]))
            assert D.verdict_from_record(r.record, r.context) == r.verdict
            assert D.verdict_from_record(r.record.copy(), r.context) == r.verdict


# ------------------------------------------------------------------ worked example
@pytest.fixture(scope="module")
def session3():
    from pathlib import Path
    t = np.load(Path(__file__).parent / "data" / "worked_example_table.npy")
    return run_row(games.TableGame(t), 14, "hybrid", seed=0, names=NAMES14, background_rows=20,
                   output_kind="probability")


def test_session3_verdict_verbatim(session3):
    v = session3.verdict
    assert str(v) == SESSION3_VERDICT
    i3 = textwrap.fill(D.I3_SENTENCE, width=95, initial_indent="  i ", subsequent_indent="    ",
                       break_long_words=False, break_on_hyphens=False)
    assert v.long() == SESSION3_VERDICT + "\n" + i3
    assert session3.store.raw.shape[0] == 466
    assert f"{session3.record['floor_G']:.1e}" == "5.3e-15"


# ------------------------------------------------------------------ set verdict
def _records(rows: list[Row]) -> np.ndarray:
    return np.array([r.record for r in rows], dtype=DIAGNOSTICS_DTYPE)


def test_set_verdict_counts_and_headline():
    n = 9
    rows = [run_row(kadd(n, order, 200 + i, n_terms=120), n, "hybrid", output_kind="probability", background_rows=20)
            for i, order in enumerate([3, 6, 4, 3, 7, 4, 3])]
    rows.append(run_row(games.threshold_game(n, 5), n, "hybrid", output_kind="probability", background_rows=20))
    ctx = rows[0].context
    labels = [f"r{i}" for i in range(len(rows))]
    sv = D.summarize(_records(rows), ctx, labels)
    fired = [fired_ids(r.record) for r in rows]
    expect = {cid: sum(cid in f for f in fired) for cid in CHECK_BITS if any(cid in f for f in fired)}
    assert sv.counts == expect and list(sv.counts) == sorted(sv.counts)
    assert sv.n_rows == 8 and sv.n_warned == sum(bool(f) for f in fired)
    statuses = [r.verdict.status for r in rows]
    assert sv.status_counts == {s: statuses.count(s) for s in ("no_warning", "warning", "fallback")}
    listed = ", ".join(f"{k}: {v}" for k, v in expect.items())
    assert sv.headline == (f"WARNING: {sv.n_warned} of 8 rows warned ({listed}); their values are approximate, and "
                           "so are the averages that include them. The other rows passed the checks, which does "
                           "not prove the values exact. See es.verdict.")
    rel = [abs(r.record["gap"]) / r.record["s_raw"] for r in rows]
    assert list(sv.worst_rows) == list(np.argsort(-np.array(rel), kind="stable")[:5])
    note_ids = []
    for r in rows:
        for c in r.verdict.checks:
            if c.id.startswith("I") and c.id != "I3" and c.id not in note_ids:
                note_ids.append(c.id)
    assert len(sv.notes) == len(set(sv.notes)) == len(note_ids)
    first_i1 = next(c.sentence for r in rows for c in r.verdict.checks if c.id == "I1")
    assert sv.notes[0] == first_i1
    text = D.set_verdict_text(sv)
    assert text.startswith("WARNING: ") and "rows by status:" in text and "rows at positions" not in text
    # the rows are named by their labels (the index of the explained frame)
    assert sv.worst_labels == tuple(labels[i] for i in sv.worst_rows)
    assert ("largest gap relative to the sum of absolute values: rows " + ", ".join(sv.worst_labels)) in text
    assert str(sv) == text
    assert SetVerdict.from_dict(sv.to_dict()) == sv
    old = dataclasses.replace(sv, worst_labels=None)   # a set verdict without labels: positions
    assert "rows at positions " + ", ".join(str(i) for i in sv.worst_rows) in D.set_verdict_text(old)
    assert SetVerdict.from_dict(old.to_dict()) == old
    d = sv.to_dict()
    del d["worst_labels"]                               # older dicts without the field still load
    assert SetVerdict.from_dict(d) == old


def test_set_verdict_headlines_without_warnings():
    n = 8
    for method, expect in [
        ("hybrid", "No row was warned: no check detected interactions outside the exactness class of the hybrid "
                   f"rule ({G_ORDER(4)}). This does not prove the values exact."),
        ("hermite(2,1)", "No row was warned: no check detected interactions outside the exactness class of the "
                         f"end-layer rule H(2,1) ({G_ORDER(3)}). This does not prove the values exact."),
        ("enumeration", "All 256 coalitions were evaluated for every row, so the values are exact up to rounding."),
    ]:
        rows = [run_row(kadd(n, 2, s), n, method) for s in range(3)]
        sv = D.summarize(_records(rows), rows[0].context, [0, 1, 2])
        assert sv.headline == expect and sv.n_warned == 0 and sv.counts == {}
        assert sv.status_counts == {"no_warning": 3, "warning": 0, "fallback": 0}
    rows = [run_row(kadd(n, 2, s), n, "permutation", seed=s) for s in range(3)]
    sv = D.summarize(_records(rows), rows[0].context, [0, 1, 2])
    assert sv.headline.startswith("No row was warned: sampling estimates with no error bound")
    with pytest.raises(ValueError):
        D.summarize(_records(rows), rows[0].context, [0, 1])


def test_set_verdict_one_row_equals_row_status():
    n = 9
    r = run_row(kadd(n, 6, 5, n_terms=150), n, "hybrid")
    sv = D.summarize(_records([r]), r.context, ["only"])
    assert sv.n_warned == 1 and sv.worst_rows == (0,)
    assert sv.status_counts[r.verdict.status] == 1


# ------------------------------------------------------------------ wording
def test_wording_rule_on_every_emitted_string():
    n = 9
    dep = D.dependence_note(np.column_stack([np.arange(20.0), np.arange(20.0)]), ["u", "v"])
    texts = []
    for k, method in enumerate(METHODS):
        for order in (2, 4, 7):
            for kind, dtype, B, spread in (("probability", "float64", 20, None), ("prediction", "float32", 5, 1.0)):
                r = run_row(kadd(n, order, 600 + k, n_terms=150), n, method, output_kind=kind, output_dtype=dtype,
                            background_rows=B, grand_spread=None if spread is None else np.array([spread]),
                            dependence=dep, assume_order=3 if order == 7 else None)
                texts += [str(r.verdict), r.verdict.long(), r.verdict.headline, r.verdict.remedy]
                texts += [c.sentence for c in r.verdict.checks]
                texts.append(D.set_verdict_text(D.summarize(_records([r, r]), r.context, [0, 1])))
    r = run_row(games.threshold_game(n, 5), n, "hybrid")
    texts += [r.verdict.long()]
    bad = [(t, wording_violations(t)) for t in texts if wording_violations(t)]
    assert bad == []


def test_verdict_text_lines_and_width():
    n = 9
    r = run_row(kadd(n, 7, 9, n_terms=200), n, "hybrid", output_kind="probability", background_rows=20)
    lines = r.verdict.long().split("\n")
    assert max(len(s) for s in lines) <= D.WIDTH
    assert lines[0] == r.verdict.headline and lines[1] == r.verdict.remedy
    starts = [s[:4] for s in lines if not s.startswith("    ")][2:]
    assert starts == ["  ! "] * len(r.verdict.warnings) + ["  i "] * (len(starts) - len(r.verdict.warnings))


# ------------------------------------------------------------------ thresholds, gating, precedence, necessity
def _rerun(r: Row, result: CubatureResult, *, grand_spread=None, context=None):
    """diagnostics.run on a row with a replaced rule result (same quantities, floors and context)."""
    ctx = context or r.context
    stats = D.statistics(r.q, result, ctx.plan)
    return D.run(r.q, result, stats, floors=r.floors, grand_spread=grand_spread,
                 max_abs_raw=float(r.store.max_abs_raw[0]), context=ctx)


@pytest.mark.parametrize("method", ["hybrid", "hermite(2,2)", "hermite(2,1)", "hermite(1,1)"])
def test_d1_fires_just_above_the_floor_and_not_below(method):
    """D1 compares |G| with floor_G itself: a gap of 0.9 floor passes, 1.1 floor fires (either sign)."""
    n = 9
    r = run_row(kadd(n, 2, 11), n, method)
    assert abs(r.record["gap"]) < 0.2 * r.floors.G                     # in class: the gap is rounding
    for factor, fires in ((0.9, False), (1.1, True), (-0.9, False), (-1.1, True)):
        values = np.asarray(r.result.values, dtype=float).copy()
        values[3] += factor * r.floors.G - r.record["gap"]             # the gap becomes factor * floor_G
        v, rec = _rerun(r, dataclasses.replace(r.result, values=values))
        assert ("D1" in fired_ids(rec)) == fires, (method, factor)
        assert (v.status == "warning") == fires
        if fires:
            d1 = next(c for c in v.checks if c.id == "D1")
            assert d1.threshold == r.floors.G and d1.statistic == abs(rec["gap"])
        assert rec["gap"] == pytest.approx(factor * r.floors.G, rel=1e-2)


def test_d2_compares_eight_fifteenths_of_r_with_the_floor():
    """D2 fires when 8/15 max|R_i| > floor_R (the record stores max|R_i|): 0.9 floor passes, 1.1 fires;
    max|R_i| = 1.5 floor (8/15 of it = 0.8 floor) passes."""
    n = 9
    r = run_row(kadd(n, 3, 12), n, "hybrid")
    assert r.record["R"] < 0.2 * r.floors.R                            # in class: R is rounding
    for factor, fires in ((0.9, False), (1.1, True), (-1.1, True), (0.8, False)):
        mid = np.asarray(r.result.nodes["mid"], dtype=float) - r.stats["R"]      # R becomes 0 ...
        mid[5] += factor * r.floors.R * 15.0 / 8.0                               # ... then R_5 = factor * 15/8 floor_R
        res = dataclasses.replace(r.result, nodes={**r.result.nodes, "mid": mid})
        v, rec = _rerun(r, res)
        assert ("D2" in fired_ids(rec)) == fires, factor
        assert rec["R"] > r.floors.R                                             # max|R_i| alone is above the floor
        assert rec["R"] == pytest.approx(abs(factor) * r.floors.R * 15.0 / 8.0, rel=1e-2) and rec["R_arg"] == 5
        assert "D1" not in fired_ids(rec)                               # the values were not touched
        if fires:
            d2 = next(c for c in v.checks if c.id == "D2")
            assert d2.statistic == pytest.approx(8.0 / 15.0 * rec["R"], rel=1e-12) and d2.threshold == r.floors.R


def _silent_ends_game(n: int) -> games.DividendGame:
    """Order 3, a_i = c_i = 0 for every player and Delta != 0: equal pair dividends p and equal triple
    dividends t = -2p/(n-2), so that c_i = (n-1)p + C(n-1,2)t = 0 and Delta = p n(n-1)/6."""
    pairs, triples = list(combinations(range(n), 2)), list(combinations(range(n), 3))
    return games.DividendGame(n, pairs + triples, [1.0] * len(pairs) + [-2.0 / (n - 2)] * len(triples))


@pytest.mark.parametrize("method", ["hybrid", "hermite(2,2)", "hermite(2,1)", "hermite(1,2)"])
def test_d4_cannot_fire_inside_the_class(method):
    """D4 needs D1 or D2: an order-3 game whose end layers carry none of the change
    (s_end = 0, |Delta| far above the floor) is inside the class and must not be called a threshold."""
    n = 10
    g = _silent_ends_game(n)
    r = run_row(g, n, method)
    assert abs(r.record["delta"] - n * (n - 1) / 6) < 1e-9 and r.record["s_end"] < 1e-12
    assert abs(r.record["delta"]) > 1e6 * r.floors.G
    assert fired_ids(r.record) == set() and r.verdict.status == "no_warning"
    assert np.abs(r.result.values - g.shapley_values()).max() < 1e-10


def test_d4_threshold_on_s_end_is_five_percent():
    """Out of class (D1 fired): s_end = 0.04 is the fallback, s_end = 0.06 a plain warning."""
    n = 10
    step = games.threshold_game(n, 5)
    for s_end, status in ((0.04, "fallback"), (0.06, "warning")):
        eps = s_end / (1.0 - s_end) / n                                 # s_end = n eps / (1 + n eps)
        r = run_row(lambda c, eps=eps: step(c) + eps * np.asarray(c, dtype=float).sum(axis=1), n, "hermite(2,2)")
        assert close(r.record["s_end"], s_end, tol=1e-9) and "D1" in fired_ids(r.record)
        assert ("D4" in fired_ids(r.record)) == (status == "fallback") and r.verdict.status == status


def test_d0_takes_precedence_over_the_fallback():
    n = 10
    r = run_row(games.threshold_game(n, 5), n, "hybrid", background_rows=20, output_kind="prediction",
                grand_spread=np.array([0.3]))
    assert {"D0", "D4"} <= fired_ids(r.record)
    assert r.verdict.status == "warning"
    assert r.verdict.headline == "WARNING: the model's output is not repeatable; these values are unreliable."
    assert [c.id for c in r.verdict.checks][0] == "D0" and "I2" not in {c.id for c in r.verdict.checks}
    sv = D.summarize(_records([r]), r.context, ["a"])
    assert sv.status_counts == {"no_warning": 0, "warning": 1, "fallback": 0} and sv.counts["D4"] == 1


def test_i6_applies_from_two_to_nine_reference_rows_of_a_model():
    n = 8
    g = kadd(n, 3, 8)
    has = lambda B, kind, game=False: "I6" in {c.id for c in run_row(  # noqa: E731
        g, n, "hybrid", background_rows=B, output_kind=kind, is_game=game).verdict.checks}
    assert [has(B, "prediction") for B in (1, 2, 9, 10, 11)] == [False, True, True, False, False]
    assert has(9, "game")                 # a plain function of rows is a model with a background
    assert not has(9, "game", game=True)  # explain_game is not


@pytest.mark.parametrize("method", ["hybrid", "hermite(2,2)", "hermite(2,1)", "hermite(1,1)"])
def test_unevaluated_coalition_passes_every_check(method):
    """app:rem-necessary(1): the indicator of a coalition the rule never evaluates is zero on every
    evaluated coalition, so every statistic is 0 and every value is 0, while no exact value is 0.
    The verdict then reports the absence of a warning and nothing stronger."""
    n = 10
    S0 = np.array([1, 1, 0, 1, 0, 0, 1, 0, 1, 0], dtype=bool)
    g = lambda c: np.all(np.asarray(c, dtype=bool) == S0, axis=1).astype(float)  # noqa: E731
    r = run_row(g, n, method, seed=0)
    assert not r.store.raw.any()                                        # S0 is not among the evaluated coalitions
    assert int(r.record["fired"]) == 0 and not np.asarray(r.result.values).any()
    exact = T.shapley(r.table)
    assert np.abs(exact).min() > 1e-4                                   # every value is wrong
    v = r.verdict
    assert v.status == "no_warning" and v.remedy == "" and v.warnings == []
    assert v.headline.startswith("No warning: no check detected interactions outside the exactness class of ")
    assert v.headline.endswith("This does not prove the values exact.")
    assert wording_violations(str(v)) == [] and wording_violations(v.long()) == []


def test_dependence_note_with_missing_values_in_many_columns():
    """The vectorised pairwise-complete path equals _common.spearman pair by pair (ties, NaN in every
    column, a constant column, a column that is mostly missing)."""
    rng = np.random.default_rng(5)
    for trial in range(40):
        m, d = int(rng.integers(10, 40)), int(rng.integers(2, 9))
        X = np.round(rng.normal(size=(m, d)), int(rng.integers(0, 3)))
        X[rng.random((m, d)) < rng.choice([0.05, 0.3])] = np.nan
        if trial % 4 == 0:
            X[:, 0] = 2.0
        if trial % 5 == 0:
            X[2:, d - 1] = np.nan
        vals = np.array([abs(spearman(X[:, i], X[:, j])) for i, j in combinations(range(d), 2)])
        chk = D.dependence_note(X, [f"c{i}" for i in range(d)])
        if np.isnan(vals).all():
            assert chk is None
        else:
            assert close(chk.statistic, np.nanmax(vals), tol=1e-12)
            assert chk.fired == (np.nanmax(vals) >= 0.9)
    wide = rng.normal(size=(100, 300))
    wide[rng.integers(0, 100, 300), np.arange(300)] = np.nan            # a missing value in every column
    wide[:, 299] = wide[:, 0]
    chk = D.dependence_note(wide, [f"c{i}" for i in range(300)])
    assert chk.fired and f"(c0 and c299, rank correlation {fmt_sig(1.0, 2, signed=True)})" in chk.sentence


def test_d3_needs_a_pair_index():
    """D3 applies to methods with a pair index. With interactions=False the record still holds
    C (above its floor on an order-4 game), but no pair index exists and nothing is flagged."""
    n = 9
    r = run_row(kadd(n, 4, 21, n_terms=80), n, "hybrid")
    assert fired_ids(r.record) == {"D3"} and r.record["C"] > r.record["floor_C"]
    q = F.quantities_from_table(r.table, "hybrid", seed=0, interactions=False)
    assert q.pair_index is None and q.dg0 is not None
    stats = D.statistics(q, r.result, r.context.plan)
    v, rec = D.run(q, r.result, stats, floors=r.floors, grand_spread=None,
                   max_abs_raw=float(r.store.max_abs_raw[0]), context=r.context)
    assert rec["C"] == r.record["C"] and int(rec["fired"]) == 0 and v.status == "no_warning"
    assert math.isnan(rec["F"]) and stats["F"] is None and stats["E"] is None


# ------------------------------------------------------------------ not repeatable output
def test_d5_fires_when_the_standard_error_cannot_be_estimated():
    """Sampling with too few antithetic pairs reports se = NaN: D5 fires with its own sentence, and
    the headline never prints 'standard error up to nan'."""
    n = 6
    r = run_row(kadd(n, 2, 3), n, "permutation", seed=0)
    nan_se = dataclasses.replace(r.result, params={**r.result.params, "standard_error": np.full(n, np.nan)})
    stats = D.statistics(r.q, nan_se, r.context.plan)
    v, rec = D.run(r.q, nan_se, stats, floors=r.floors, grand_spread=None,
                   max_abs_raw=float(r.store.max_abs_raw[0]), context=r.context)
    assert "D5" in fired_ids(rec) and math.isnan(float(rec["se_max"]))
    assert v.status == "warning"
    assert v.headline == "WARNING: too few samples to estimate the sampling error; increase the budget."
    assert v.warnings[0] == (f"Too few samples ({F.PERMUTATION_PAIRS} pairs of orders) to estimate the sampling "
                             "error; pass a larger budget.")
    assert D.verdict_from_record(rec, r.context) == v
    assert "nan" not in D.verdict_text(v, long=True)
    assert not wording_violations(D.verdict_text(v, long=True))
    sv = D.summarize(np.array([rec, r.record]), r.context, ["a", "b"])       # set verdict: no NaN warning
    assert sv.counts.get("D5", 0) >= 1 and "nan" not in D.set_verdict_text(sv)
    sv_all = D.summarize(np.array([rec, rec]), r.context, ["a", "b"])
    assert sv_all.n_warned == 2


@pytest.mark.parametrize("has_pairs", [True, False])
def test_i1_i2_follow_whether_pair_tables_are_kept(has_pairs):
    """I1 and I2 name pair indices and pair values only when the explanation has pair tables
    (interactions=True); a hybrid run with interactions=False gets the split-only wording."""
    n = 8
    r = run_row(kadd(n, 5, 11), n, "hybrid", seed=0)
    assert r.verdict.status == "warning"
    ctx = dataclasses.replace(r.context, has_pairs=has_pairs)
    v = D.verdict_from_record(r.record, ctx)
    notes = {c.id: c.sentence for c in v.checks if c.id in ("I1", "I2")}
    assert set(notes) == {"I1", "I2"}
    if has_pairs:
        assert "pair indices" in notes["I1"] and notes["I2"] == D.I2_SENTENCE
    else:
        assert "pair ind" not in notes["I1"] and "pair_index_raw" not in notes["I1"]
        assert notes["I2"] == D.I2_SPLIT_ONLY
        assert "pair values" not in notes["I2"] and "indices" not in notes["I2"]
    assert not wording_violations(" ".join(notes.values()))
    assert VerdictContext.from_dict(ctx.to_dict()) == ctx


def test_i1_leaves_out_the_share_of_a_gap_at_rounding_level():
    """I1 never prints 'the share 0 of the gap' or 'the share −5.0e-16 of the gap'."""
    import shapcub
    X = np.random.default_rng(0).normal(size=(60, 8))
    f = lambda Z: np.prod(Z[:, :6], 1) + Z.sum(1)  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = shapcub.explain(f, X[0], X, method="hybrid")
        assert abs(e.efficiency_gap) <= e.diagnostics["floor_G"]
        i1 = next(c for c in e.verdict.checks if c.id == "I1")
        assert "share" not in i1.sentence and i1.sentence.startswith(
            "A feature the model ignores need not get zero here: outside the exactness class the array midpoint")
        assert wording_violations(i1.sentence) == []
        e = shapcub.explain(f, X[0], X, method="H(2,1)")          # a real gap keeps the share clause
        assert abs(e.efficiency_gap) > e.diagnostics["floor_G"]
        assert "the share" in next(c for c in e.verdict.checks if c.id == "I1").sentence


def test_noisy_true_sampling_reports_the_standard_error_not_the_noisy_remedy():
    """With noisy=True the notes print neither 'these values are unreliable' nor 'Remedy: ... or pass
    noisy=True'. D0 still demotes the labels (no guarantee for a noisy output)."""
    import shapcub
    from shapcub._common import wording_violations
    rng = np.random.default_rng(1)
    f = lambda Z: Z[:, 0] * Z[:, 1] + Z[:, 2] + 0.01 * rng.normal(size=len(Z))  # noqa: E731
    X = np.random.default_rng(0).normal(size=(101, 6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = shapcub.explain(f, X[0], X[1:51], noisy=True)
        assert e.method == "permutation" and "D0" in {c.id for c in e.verdict.checks}
        v = e.verdict
        assert "pass noisy=True" not in str(v) and "unreliable" not in str(v) + e.text() and v.remedy == ""
        assert v.headline.startswith("WARNING: the model's output is not repeatable; with noisy=True, a sampling "
                                     "estimate with no error bound, estimated standard error up to ")
        assert set(e.guarantees.values()) == {"not repeatable: no guarantee"}
        for t in (str(v), e.text(), repr(e)):
            assert wording_violations(t) == []
        # noisy=True, but a budget that covers all coalitions: no standard error; the remedy says how to get one
        e = shapcub.explain(f, X[0], X[1:51], noisy=True, budget=100)
        assert e.method == "enumeration" and "pass noisy=True" not in e.verdict.remedy
        assert "budget below 64" in e.verdict.remedy
        # without noisy=True the remedy still asks for it
        assert "pass noisy=True" in shapcub.explain(f, X[0], X[1:51]).verdict.remedy
