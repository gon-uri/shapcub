"""Tests of shapcub.explanation: construction against brute force, guarantees, echo, table,
frames and conversions."""
from __future__ import annotations

import dataclasses
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import _factory as F
import _truth as T
from shapcub import explanation as X
from shapcub import games, rules
from shapcub._common import (G_ALL, G_ORDER, G_RANDOM, ShapcubWarning, output_words, wording_violations)
from shapcub._types import Explanation

DATA = Path(__file__).parent / "data"
NAMES = ["age", "capital gain", "capital loss", "hours per week", "sampling weight", "work class", "education",
         "marital status", "occupation", "relationship", "race", "sex", "native country", "education (years)"]
SESSION3_KW = dict(seed=0, names=NAMES, output_kind="probability", background_rows=20,
                   output_name="predict_proba[:, 1] (class '>50K')")
METHODS = ["hybrid", "hermite(2,2)", "hermite(2,1)", "hermite(1,2)", "hermite(1,1)", "enumeration", "permutation"]
TOL = 1e-10

SESSION3_TEXT = """\
shapcub · hybrid rule · 466 coalitions × 20 background rows = 9,320 predictions in 1 model call
predicted probability of class '>50K' 0.0161 · reference average 0.2320 · difference −0.2159
values adjusted to add up to the difference (raw gap +0.0068 spread equally; raw values in .raw_values)
value = alone + pairs + 3+ groups

feature               value     alone     pairs  3+ groups
sex                 −0.1355   −0.1066   +0.0796    −0.1085
relationship        +0.1088   +0.2066   −0.1076    +0.0098
native country      −0.0788   +0.0298   −0.1451    +0.0365
occupation          −0.0610   −0.1540   +0.3319    −0.2389
hours per week      −0.0498   −0.0388   −0.0943    +0.0833
age                 +0.0369   −0.0052   +0.1238    −0.0817
marital status      +0.0366   −0.0346   +0.2951    −0.2239
capital gain        −0.0300   −0.0122   −0.0436    +0.0259
education (years)   −0.0226   −0.0402   +0.1255    −0.1079
capital loss        −0.0140   +0.0365   −0.1240    +0.0735
education           −0.0048   −0.0792   +0.2606    −0.1862
work class          −0.0039   +0.0002   −0.0391    +0.0350
sampling weight     +0.0033   −0.0594   +0.1946    −0.1319
race                −0.0011   +0.0000   +0.0000    −0.0011
guarantees: alone, pairs exact for every model; value and 3+ groups approximate (see warning)

WARNING: interactions of 5 or more features detected; the values are approximate. See expl.verdict.
Remedy: goal="exact" (16,384 coalitions, 327,680 predictions; exact for every model)."""

SESSION3_PAIRS = [("relationship × sex", -0.1679, -0.2451, -0.1673, -0.2065, -0.1647),
                  ("relationship × native country", -0.2869, 0.1150, -0.1604, -0.0860, -0.1623),
                  ("sex × native country", -0.0075, 0.4646, 0.1306, 0.2286, 0.1314),
                  ("marital status × relationship", 0.2141, 0.0101, 0.0806, 0.1121, 0.0843),
                  ("occupation × native country", 0.0790, 0.2988, 0.0721, 0.1889, 0.0740),
                  ("age × sex", -0.0179, -0.1454, -0.0595, -0.0816, -0.0591)]


# ------------------------------------------------------------------ helpers
def kadd(n: int, order: int, seed: int, n_terms: int = 30) -> games.DividendGame:
    return games.random_k_additive(n, order, n_terms=n_terms, seed=seed)


def close(a, b, scale: float = 1.0) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    s = max(scale, float(np.max(np.abs(b), initial=0.0)), 1.0)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= TOL * s))


def built(game, n: int, method: str, *, seed: int | None = 0, adjust: bool = True, names=None,
          display_values=None, groups=None, output_kind: str = "game", output_name: str = "game",
          background_rows: int = 1, feature_values=None) -> Explanation:
    """build_explanation from the factory's raw ingredients (rules on the game, brute-force quantities)."""
    method, _ = F.normalise_method(method)
    params = F.method_params(method, seed)
    names = F._feature_names(n, names)
    table = T.table_of(game, n)
    raw, levels, se, store = F.run_method(game, n, method, seed=seed, background_rows=background_rows)
    v0, vN = float(store.v_empty[0]), float(store.v_grand[0])
    lev = [rules.CubatureResult(values=v, n_evaluations=0, efficiency_gap=0.0, rule=k, exact_order=0,
                                empty_value=v0, grand_value=vN) for k, v in levels.items()]
    result = rules.CubatureResult(values=raw, n_evaluations=len(store.raw), efficiency_gap=float(raw.sum() - vN + v0),
                                  rule=method, exact_order=0, empty_value=v0, grand_value=vN,
                                  params={} if se is None else {"standard_error": se}, levels=lev or None)
    q = F.quantities_from_table(table, method, seed=seed)
    floors = F.make_floors(n, method, seed=seed, max_abs_raw=float(store.max_abs_raw[0]),
                           background_rows=background_rows)
    record = F.make_record(table, method, raw, floors, seed=seed, standard_error=se)
    verdict = F.make_verdict(record, method, params, names, n=n, background_rows=background_rows,
                             output_kind=output_kind)
    plan = F.make_plan(n, method, seed=seed, background_rows=background_rows, n_evaluations=len(store.raw),
                       output_kind=output_kind)
    return X.build_explanation(
        plan=plan, store=store, result=result, q=q, verdict=verdict, record=record, floors=floors, column=0,
        names=names, feature_values=np.full(n, None, dtype=object) if feature_values is None else feature_values,
        display_values=display_values,
        groups=groups, output_name=output_name, output_kind=output_kind,
        output_words=output_words(output_kind, output_name), model_name="game",
        reference=f"average over {background_rows} background rows", adjust=adjust,
        provenance={"background_sha1": "abc"})


@pytest.fixture(scope="module")
def worked() -> Explanation:
    t = np.load(DATA / "worked_example_table.npy")
    return built(games.TableGame(t), 14, "hybrid", seed=0, names=NAMES, output_kind="probability",
                 output_name="predict_proba[:, 1] (class '>50K')", background_rows=20)


# ------------------------------------------------------------------ construction
@pytest.mark.parametrize("seed", range(50))
def test_build_matches_brute_force_property(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 11))
    method = METHODS[seed % len(METHODS)]
    g = kadd(n, int(rng.integers(2, 7)), seed)
    t = T.table_of(g, n)
    e = built(g, n, method, seed=seed % 3)
    ref = F.make_explanation(g, n, method, seed=seed % 3)
    delta = float(t[-1] - t[0])
    scale = float(np.abs(t).max())
    # adjusted values add up to the difference; raw output kept; gap measured
    assert abs(e.values.sum() - delta) <= TOL * max(scale, 1)
    assert close(e.raw_values, ref.raw_values, scale)
    assert abs(e.efficiency_gap - (e.raw_values.sum() - delta)) <= TOL * max(scale, 1)
    assert close(e.values, e.raw_values - e.efficiency_gap / n, scale)
    # squared error never increases, by exactly G^2/n
    phi = T.shapley(t)
    before, after = np.sum((e.raw_values - phi) ** 2), np.sum((e.values - phi) ** 2)
    assert after <= before + TOL * max(scale, 1) ** 2
    assert abs((before - after) - e.efficiency_gap ** 2 / n) <= 1e-8 * max(scale, 1) ** 2
    # exact-for-every-model parts against brute force
    ends = T.end_parts(t)
    assert close(e.alone, ends["a"], scale) and close(e.full_context, ends["c"], scale)
    # two floating-point computations of the same value: equal up to the last bits
    assert e.prediction == pytest.approx(float(t[-1]), rel=1e-12, abs=1e-12)
    assert e.baseline == pytest.approx(float(t[0]), rel=1e-12, abs=1e-12)
    if e.pairs_part is not None:
        assert close(e.pairs_part, 0.5 * ends["d0"], scale)
        # the split is exact: higher_part has exactly the error of the values
        assert close(e.alone + e.pairs_part + e.higher_part, e.values, scale)
        assert close(e.higher_part - (phi - ends["a"] - 0.5 * ends["d0"]), e.values - phi, scale)
    for f in ("pair_absent", "pair_present", "pair_index"):
        a, b = getattr(e, f), getattr(ref, f)
        assert (a is None) == (b is None), f
        if a is not None:
            assert close(a, b, scale), f
    if e.pair_absent is not None:
        assert close(e.pair_absent, ends["pair_absent"], scale)
    if e.pair_index is not None:   # row-sum identity
        assert close(e.pair_index.sum(axis=1), ends["c"] - ends["a"], scale)
    assert e.n_evaluations == len(ref._raw_table) and e.n_predictions == e.n_evaluations
    assert e.coalition_table()[0].shape == (e.n_evaluations, n)


@pytest.mark.parametrize("method,order", [("hybrid", 4), ("hermite(2,2)", 4), ("hermite(2,1)", 3),
                                          ("hermite(1,1)", 2), ("enumeration", 7), ("permutation", 2)])
def test_values_exact_inside_class(method, order):
    n = 9
    g = kadd(n, min(order, n), 3)
    e = built(g, n, method)
    assert close(e.values, g.shapley_values(), float(np.abs(T.table_of(g, n)).max()))


def test_order_split_formula_and_availability():
    g = kadd(7, 5, 1)
    t = T.table_of(g, 7)
    ends = T.end_parts(t)
    for method in METHODS:
        q = F.quantities_from_table(t, method)
        v = np.arange(7.0)
        a, p, h = X.order_split(v, q)
        assert np.array_equal(a, ends["a"])
        if method in ("hermite(1,2)", "hermite(1,1)", "permutation"):
            assert p is None and h is None
        else:
            assert close(p, 0.5 * ends["d0"]) and close(a + p + h, v)


def test_adjust_false_keeps_raw():
    g = kadd(10, 9, 2)
    e = built(g, 10, "hybrid", adjust=False)
    assert np.array_equal(e.values, e.raw_values) and e.provenance["adjust"] is False
    assert abs(e.efficiency_gap) > 1e-6
    assert "values not adjusted (adjust=False)" in str(e)


def test_guarantees_levels_provenance_per_method():
    g = kadd(8, 3, 4)
    for method in METHODS:
        e = built(g, 8, method)
        gl = e.guarantees
        val = {"hybrid": G_ORDER(4), "hermite(2,2)": G_ORDER(4), "hermite(2,1)": G_ORDER(3),
               "hermite(1,2)": G_ORDER(3), "hermite(1,1)": G_ORDER(2), "enumeration": G_ALL,
               "permutation": G_RANDOM}[method]
        assert gl["values"] == gl["raw_values"] == val
        assert gl["alone"] == gl["full_context"] == gl["prediction"] == gl["baseline"] == G_ALL
        for f in ("pairs_part", "higher_part", "pair_absent", "pair_present", "pair_index"):
            assert (f in gl) == (getattr(e, f) is not None), (method, f)
        if e.pair_index is not None:
            assert gl["pair_index"] == (G_ALL if method == "enumeration" else G_ORDER(3))
        assert ("pair_index_raw" in gl) == bool(e.pair_index_raw)
        assert "levels" not in gl
        if method == "hybrid":
            assert sorted(e.levels) == sorted(["hermite(1,1)", "hermite(2,1)", "hermite(1,2)", "hermite(2,2)",
                                               "simpson_oa"])
            assert sorted(e.pair_index_raw) == ["simpson", "trapezoid"]
            assert close(e.levels["hermite(2,2)"], T.hermite_values(T.table_of(g, 8), 2, 2))
        else:
            assert e.levels == {}
        assert (e.standard_error is not None) == (method == "permutation")
        p = e.provenance
        assert p["method"] == method and p["background_sha1"] == "abc" and p["adjust"] is True
        assert p["numpy"] == np.__version__ and p["model"] == "game" and p["n_evaluations"] == e.n_evaluations


def test_trivial_and_small_n():
    e = built(lambda c: 3.0 * np.asarray(c, dtype=float)[:, 0] + 1.0, 1, "trivial")
    assert e.values.tolist() == [3.0] and e.pairs_part is None and e.guarantees["values"] == G_ALL
    assert "every column exact for every model" in str(e)
    e2 = built(kadd(2, 2, 0), 2, "enumeration")
    assert e2.pair_index.shape == (2, 2)


# ------------------------------------------------------------------ echo and table
def test_echo_session1_format(worked):
    lines = repr(worked).split("\n")
    assert lines[0] == "Explanation · game → predicted probability of class '>50K' (probability, 0 to 1)"
    # a game (explain_game path) removes players; nothing is replaced
    assert lines[1] == "  reference   average over 20 background rows = 0.2320 (players removed from the coalition)"
    assert lines[2] == "  explained   1 row, 14 features · prediction 0.0161 · difference −0.2159"
    # the echo wraps at 100 columns, continuation at the value column
    assert lines[3] == "  method      hybrid rule, exact if interaction order <= 4 · 466 coalitions, 9,320 predictions,"
    assert lines[4] == "              1 model call"
    assert lines[5] == "  status      WARNING: interactions of 5 or more features detected (see .verdict)"
    assert lines[6] == "  next        .plot()   .text()   .plot.waterfall()   .to_pandas()   .verdict"
    assert max(len(x) for x in lines) <= 100


def test_echo_model_words_and_width(worked):
    """A model's echo says features are replaced independently; every line fits 100 columns,
    also with long names, long output words and big counts."""
    model = dataclasses.replace(worked, model_name="MLPClassifier",
                                reference="average over 100 background rows (sampled from 32,561)",
                                provenance={**worked.provenance, "game": False})
    lines = repr(model).split("\n")
    assert lines[0] == "Explanation · MLPClassifier → predicted probability of class '>50K' (probability, 0 to 1)"
    assert lines[1] == "  reference   average over 100 background rows (sampled from 32,561) = 0.2320"
    assert lines[2] == "              (features replaced independently)"
    assert "players removed" not in repr(model)
    flagged = dataclasses.replace(model, provenance={**worked.provenance, "game": True})
    assert "(players removed from the coalition)" in repr(flagged)
    longer = dataclasses.replace(model, model_name="HistGradientBoostingClassifierWithAVeryLongName",
                                 output_name="predict_proba[:, 1] of a class with a long label",
                                 n_evaluations=10 ** 9, n_predictions=10 ** 12, n_model_calls=10 ** 6)
    for e in (model, longer):
        text = repr(e)
        assert max(len(x) for x in text.split("\n")) <= 100, text
        assert all(x.startswith("  ") or x.startswith("Explanation") for x in text.split("\n")[1:])
        assert wording_violations(text) == []


def test_echo_row_of_a_set(worked):
    plan = dataclasses.replace(worked.plan, n_model_calls=33)
    row = dataclasses.replace(worked, n_model_calls=None, row_label=7, plan=plan, _coalitions=None,
                              _raw_table=None)
    s = repr(row)
    assert "  explained   row 7 of a data set (33 model calls in all), 14 features" in s
    assert "model call," not in s.split("\n")[3]
    assert "row 7 of a data set (33 model calls in all)" in str(row)
    with pytest.raises(ValueError, match="coalition tables are not kept"):
        row.coalition_table()


def test_table_session3_verbatim(worked):
    assert str(worked) == SESSION3_TEXT


def test_table_no_warning_enumeration_permutation_lines():
    g = kadd(8, 3, 5)
    s = str(built(g, 8, "hybrid"))
    assert ("guarantees: alone, pairs exact for every model; value, 3+ groups exact if no group of 5 or more "
            "features interacts") in s
    assert s.endswith("This does not prove the values exact. See expl.verdict.")
    assert "guarantees: every column exact for every model" in str(built(g, 8, "enumeration"))
    sp = str(built(g, 8, "permutation"))
    assert "std. error" in sp and f"value: {G_RANDOM}" in sp and "value = alone" not in sp
    s11 = str(built(g, 8, "hermite(1,1)"))
    assert "full context" in s11 and "value = alone" not in s11


def test_table_top15_and_remainder():
    # 2^24 brute force is too large: a 24-feature explanation by hand whose parts satisfy the split
    n = 24
    rng = np.random.default_rng(0)
    base = built(kadd(8, 3, 1), 8, "hybrid")
    a, p, h = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    names = [f"f{i}" for i in range(n)]
    e = dataclasses.replace(base, feature_names=names, feature_values=np.full(n, None, dtype=object),
                            values=a + p + h, raw_values=a + p + h, alone=a, pairs_part=p, higher_part=h,
                            full_context=a + 1.0, pair_absent=None, pair_present=None, pair_index=None)
    s = str(e).split("\n")
    head = next(k for k, line in enumerate(s) if line.startswith("feature "))
    assert s[head].split() == ["feature", "value", "alone", "pairs", "3+", "groups"]
    rows = s[head + 1:]
    order = np.argsort(-np.abs(a + p + h), kind="stable")
    assert [r.split()[0] for r in rows[:15]] == [names[i] for i in order[:15]]
    rest = order[15:]
    tail = rows[15]
    assert tail.startswith("sum of 9 other features")
    assert tail.split()[-4] == X.fmt_fixed(float((a + p + h)[rest].sum()), 4)
    assert tail.split()[-1] == X.fmt_fixed(float(h[rest].sum()), 4)


def test_table_fallback_first_line():
    g = games.threshold_game(8, 6)
    e = built(g, 8, "hybrid")
    assert e.verdict.status == "fallback"
    assert str(e).split("\n")[0] == "values unreliable (see warning)"


def test_display_values_and_groups_in_table():
    g = kadd(6, 3, 2)
    names = ["native-country-of-birth-United-States", "b", "c", "d", "e", "grp"]
    disp = ["United-States-of-America", "1", "2", "3", "4", "x"]
    e = built(g, 6, "hybrid", names=names, display_values=disp, groups={"grp": ["g1", "g2", "g3"]})
    labels = X.row_labels(e)
    assert labels[0] == "native-cou…ed-States = United-Stat…" and labels[5] == "grp = (3 columns)"
    assert "grp = (3 columns)" in str(e)


def test_group_feature_values_stay_one_tuple_per_player():
    # every player a group of 2 columns made np.asarray build an (n, 2) array
    groups = {f"g{i}": [f"c{2 * i}", f"c{2 * i + 1}"] for i in range(4)}
    vals = [(1.0, "a"), (2.0, "b"), (3.0, "c"), (4.0, "d")]
    e = built(kadd(4, 2, 0), 4, "enumeration", names=list(groups), groups=groups, feature_values=vals)
    assert e.feature_values.shape == (4,) and e.feature_values[2] == (3.0, "c")
    assert "g0 = (2 columns)" in str(e)


@pytest.mark.parametrize("method", METHODS)
def test_wording_rule_on_echo_and_table(method):
    for g in (kadd(8, 3, 1), kadd(8, 7, 2)):
        e = built(g, 8, method)
        assert wording_violations(repr(e)) == [] and wording_violations(str(e)) == []


# ------------------------------------------------------------------ pandas
def test_to_pandas_features(worked):
    pytest.importorskip("pandas")
    df = worked.to_pandas()
    assert list(df.columns) == ["value_display", "value", "alone", "pairs", "larger_groups", "raw_value",
                                "full_context", "interaction_total"]
    order = np.argsort(-np.abs(worked.values), kind="stable")
    assert list(df.index) == [NAMES[i] for i in order]
    assert np.array_equal(df["value"].to_numpy(), worked.values[order])
    assert np.array_equal(df["interaction_total"].to_numpy(), worked.interaction_total[order])
    assert df.attrs["guarantees"] == {"value": G_ORDER(4), "alone": G_ALL, "pairs": G_ALL,
                                      "larger_groups": G_ORDER(4), "raw_value": G_ORDER(4),
                                      "full_context": G_ALL, "interaction_total": G_ALL}
    assert len(worked.to_pandas("features", top=3)) == 3
    sp = built(kadd(6, 2, 1), 6, "permutation").to_pandas()
    assert "standard_error" in sp.columns and "pairs" not in sp.columns


def test_to_pandas_pairs_session3(worked):
    pytest.importorskip("pandas")
    df = worked.to_pandas("pairs", top=6).round(4)
    # the raw trapezoid and Simpson estimates follow the projected index
    assert list(df.columns) == ["absent", "present", "index", "index_trapezoid", "index_simpson"]
    assert [(i, *r) for i, r in zip(df.index, df.itertuples(index=False))] == SESSION3_PAIRS
    assert df.attrs["guarantees"] == {"absent": G_ALL, "present": G_ALL, "index": G_ORDER(3),
                                      "index_trapezoid": G_ORDER(3), "index_simpson": G_ORDER(3)}
    assert len(worked.to_pandas("pairs")) == 91
    full = worked.to_pandas("pairs")
    i, j = 9, 11  # relationship × sex
    assert full.loc["relationship × sex", "index_trapezoid"] == worked.pair_index_raw["trapezoid"][i, j]
    assert full.loc["relationship × sex", "index_simpson"] == worked.pair_index_raw["simpson"][i, j]
    h22 = built(kadd(6, 3, 1), 6, "hermite(2,2)").to_pandas("pairs")    # no array midpoint: no Simpson
    assert list(h22.columns) == ["absent", "present", "index", "index_trapezoid"]
    ex = built(kadd(6, 3, 1), 6, "enumeration").to_pandas("pairs")      # exact index: no raw estimates
    assert list(ex.columns) == ["absent", "present", "index"]


def test_pair_views_need_end_layers():
    pytest.importorskip("pandas")
    e = built(kadd(6, 2, 1), 6, "hermite(1,1)")
    msg = ("pair quantities need the coalitions of size 2 and the coalitions of size n-2; method hermite(1,1) "
           "does not evaluate the coalitions of size 2 or n-2")
    with pytest.raises(ValueError, match=msg.replace("(", r"\(").replace(")", r"\)")):
        e.to_pandas("pairs")
    with pytest.raises(ValueError, match="coalitions of size n-2"):
        e.to_shap_interactions()
    with pytest.raises(ValueError, match="unknown kind"):
        e.to_pandas("wide")


# ------------------------------------------------------------------ conversions
def test_to_shap_interactions_rows_sum_to_values():
    for method in ("hybrid", "hermite(2,2)", "enumeration"):
        g = kadd(8, 5, 3)
        e = built(g, 8, method)
        M = e.to_shap_interactions()
        assert close(M, M.T) and close(M.sum(axis=1), e.values)
        assert close(np.diag(M), e.values - 0.5 * (e.full_context - e.alone))


def test_to_shapiq_k_sii_and_sii():
    pytest.importorskip("shapiq")
    g = kadd(7, 4, 2)
    e = built(g, 7, "hybrid")
    iv = e.to_shapiq()
    assert iv.index == "k-SII" and iv.max_order == 2 and iv.min_order == 0 and iv.estimated
    assert iv.estimation_budget == e.n_evaluations and iv.baseline_value == e.baseline
    assert abs(float(np.sum(iv.values)) - e.prediction) <= TOL * max(1.0, abs(e.prediction))
    assert iv[()] == e.baseline
    assert abs(iv[(2, 5)] - e.pair_index[2, 5]) <= TOL
    assert abs(iv[(3,)] - (e.values[3] - 0.5 * e.interaction_total[3])) <= TOL
    sii = e.to_shapiq("SII")
    assert sii.min_order == 1 and abs(sii[(3,)] - e.values[3]) <= TOL and () not in sii.interaction_lookup
    ex = built(g, 7, "enumeration").to_shapiq()
    assert not ex.estimated
    one = built(g, 7, "hermite(1,1)").to_shapiq()
    assert one.max_order == 1 and abs(one[(0,)] - built(g, 7, "hermite(1,1)").values[0]) <= TOL


def test_to_shapiq_works_with_shapiq_plots(worked):
    pytest.importorskip("shapiq")
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for index in ("k-SII", "SII"):
        iv = worked.to_shapiq(index)
        for draw in (iv.plot_waterfall, iv.plot_force, iv.plot_upset, iv.plot_network, iv.plot_stacked_bar):
            draw(show=False)
            plt.close("all")
    one = built(kadd(7, 2, 1), 7, "hermite(1,1)").to_shapiq()     # first order only
    one.plot_waterfall(show=False)
    plt.close("all")


def test_to_shap_and_shap_plots(worked):
    shap = pytest.importorskip("shap")
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = worked.to_shap()
    assert np.array_equal(s.values, worked.values) and s.base_values == worked.baseline
    assert list(s.feature_names) == NAMES and s.output_names == [worked.output_label]
    assert np.all(np.isnan(s.data))
    for fn in (shap.plots.bar, shap.plots.waterfall):
        fn(s, show=False)
        plt.close("all")
    # a non-numeric player gets an integer code in .data and its value in .display_data;
    # the Explanation.data alias keeps NaN
    fv = np.empty(14, dtype=object)
    fv[:] = [39, 1.5e4, 0, 40, 2e5, "Private", "Bachelors", "Married", "Sales", "Husband", "White", "Female",
             None, 13]
    shown = ["39", "15000", "0", "40", "200000", "Private", "Bachelors", "Married", "Sales", "Husband", "White",
             "Female", "nan", "13"]
    cat = dataclasses.replace(worked, feature_values=fv, display_values=shown)
    sc = cat.to_shap()
    assert np.isnan(cat.data[5]) and cat.data[0] == 39.0
    assert sc.data[5] == 0.0 and sc.data[11] == 0.0 and sc.data[0] == 39.0 and np.isnan(sc.data[12])
    assert sc.display_data[11] == "Female" and sc.display_data[0] == 39.0 and sc.display_data[12] == "nan"
    for fn in (shap.plots.bar, shap.plots.waterfall):
        fn(sc, show=False)
        plt.close("all")
    perm = built(kadd(6, 2, 1), 6, "permutation").to_shap()
    assert perm.error_std is not None


def test_conversions_warn_without_adjustment_and_in_fallback():
    pytest.importorskip("shapiq")
    e = built(kadd(10, 9, 2), 10, "hybrid", adjust=False)
    for conv in (e.to_shap_interactions, e.to_shapiq):
        with pytest.warns(ShapcubWarning, match="adjust=False"):
            conv()
    with pytest.warns(ShapcubWarning, match="adjust=False"):
        iv = e.to_shapiq()
    assert abs(float(np.sum(iv.values)) - e.prediction - e.efficiency_gap) <= 1e-9
    fb = built(games.threshold_game(8, 6), 8, "hybrid")
    with pytest.warns(ShapcubWarning, match="behaves like a threshold"):
        fb.to_shap_interactions()
    ok = built(kadd(8, 3, 2), 8, "hybrid")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ok.to_shap_interactions()


# ------------------------------------------------------------------ dict / json
def test_to_dict_and_json(worked):
    d = worked.to_dict()
    back = json.loads(worked.to_json())
    assert back["feature_names"] == NAMES and back["method"] == "hybrid"
    assert np.allclose(back["values"], worked.values) and np.allclose(back["pair_index"], worked.pair_index)
    assert back["verdict"]["headline"] == worked.verdict.headline
    assert back["diagnostics"]["fired"] == int(worked.diagnostics["fired"])
    assert set(back["levels"]) == set(worked.levels) and d["guarantees"] == worked.guarantees
    assert back["plan"]["method"] == "hybrid" and back["n_evaluations"] == 466
    # non-finite record fields and odd feature values survive as strings
    e = built(kadd(5, 2, 1), 5, "hermite(1,1)")
    e = dataclasses.replace(e, feature_values=np.array([np.datetime64("2020-01-01"), 1, "a", None, 2.5],
                                                      dtype=object))
    back = json.loads(e.to_json())
    assert back["diagnostics"]["R"] == "nan" and back["feature_values"][1:] == [1, "a", None, 2.5]


# ------------------------------------------------------------------ not repeatable output
@pytest.mark.parametrize("method, missing", [("hermite(1,2)", "2"), ("hermite(2,1)", "n-2"),
                                             ("permutation", "2 or n-2")])
def test_pair_error_names_the_sizes_the_method_lacks(method, missing):
    """H(1,2) evaluates the coalitions of size n-2 and lacks those of size 2, and the message says so;
    H(2,1) the reverse."""
    pytest.importorskip("pandas")
    e = built(kadd(6, 2, 1), 6, method)
    with pytest.raises(ValueError) as err:
        e.to_pandas("pairs") if e.pair_absent is None or e.pair_present is None else X.pair_rows(
            dataclasses.replace(e, pair_index=None))
    assert str(err.value).endswith(f"does not evaluate the coalitions of size {missing}")


def test_pair_error_without_kept_tables_says_so():
    import shapcub
    rng = np.random.default_rng(0)
    Xd = rng.normal(size=(30, 6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = shapcub.Explainer(lambda Z: Z.sum(1), Xd[:10], method="hybrid", interactions=False)(Xd[20])
    with pytest.raises(ValueError, match="were not kept for this explanation .*interactions=True"):
        X.pair_rows(e)


def _noisy_explanation():
    import shapcub
    rng = np.random.default_rng(0)
    Xd = rng.normal(size=(50, 6))
    noise = np.random.default_rng(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return shapcub.Explainer(lambda Z: Z.sum(1) + 1e-2 * noise.normal(size=len(Z)), Xd[:20])(Xd[30])


def test_not_repeatable_output_demotes_every_label():
    """when D0 fires no label says exact: guarantees, the echo, the table's
    guarantee line, the frames' attrs and the legends that read expl.guarantees."""
    pytest.importorskip("pandas")
    e = _noisy_explanation()
    assert e.method == "enumeration" and "D0" in {c.id for c in e.verdict.checks}
    assert set(e.guarantees.values()) == {X._G_NOISY}
    assert {"values", "alone", "pairs_part", "pair_absent", "pair_present", "pair_index"} <= set(e.guarantees)
    for s in (repr(e), str(e)):
        assert "exact" not in s.replace("exactness", "")
        assert X._G_NOISY in s
    assert set(e.to_pandas().attrs["guarantees"].values()) == {X._G_NOISY}
    assert set(e.to_pandas("pairs").attrs["guarantees"].values()) == {X._G_NOISY}
    assert X.to_dict(e)["guarantees"] == e.guarantees
    assert not wording_violations(repr(e) + str(e))


def test_not_repeatable_legends_follow_the_explanation():
    pytest.importorskip("matplotlib")
    from shapcub import plots as P
    e = _noisy_explanation()
    entries = P._bars_section(e, 10, True, True).legend + P._context_section(e, 10, True).legend
    texts = [x.sub for x in entries if x.sub]                     # annotated legends: guarantee words as second lines
    assert not any("exact" in t for t in texts)
    assert sum(X._G_NOISY in t for t in texts) >= 3


def test_repeatable_output_keeps_its_labels():
    import shapcub
    rng = np.random.default_rng(0)
    Xd = rng.normal(size=(50, 6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = shapcub.Explainer(lambda Z: Z.sum(1), Xd[:20])(Xd[30])
    assert set(e.guarantees.values()) == {G_ALL}
    assert "guarantees: every column exact for every model" in str(e)


def _nan_se_explanation():
    from shapcub import diagnostics as D
    from shapcub._types import CHECK_BITS, VerdictContext
    n = 6
    e = F.make_explanation(kadd(n, 3, 1), n, "permutation")
    rec = e.diagnostics.copy()
    rec["se_max"] = np.nan
    rec["fired"] = int(rec["fired"]) | CHECK_BITS["D5"]
    ctx = VerdictContext(plan=e.plan, feature_names=tuple(e.feature_names), output_kind="game",
                         output_dtype="float64", background_rows=1, assume_order=None, dependence=None)
    return dataclasses.replace(e, standard_error=np.full(n, np.nan), diagnostics=rec,
                               verdict=D.verdict_from_record(rec, ctx))


def test_nan_standard_error_downstream(tmp_path):
    """se = NaN (too few antithetic pairs): D5 says so; the table, the echo, to_pandas and
    save/load work; the table prints 'n/a' rather than nan."""
    pytest.importorskip("pandas")
    e = _nan_se_explanation()
    assert e.verdict.status == "warning" and "too few samples" in e.verdict.headline
    table = str(e)
    assert "n/a" in table and " nan" not in table
    assert "too few samples" in repr(e)
    df = e.to_pandas()
    assert df["standard_error"].isna().all()
    back = type(e).load(e.save(tmp_path / "e.shapcub")) if hasattr(type(e), "load") else None
    if back is None:
        from shapcub import persist
        back = persist.load(e.save(tmp_path / "e.shapcub"))
    assert np.isnan(back.standard_error).all() and back.verdict == e.verdict
    e.text()                                                    # no exception (wording: text.py)


def test_nan_standard_error_plots():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    e = _nan_se_explanation()
    for fig in (e.plot.bars(), e.plot.waterfall(), e.plot()):
        assert fig is not None
