"""The worked example through the public entry point: shapcub.explain_game on the paper's
running example (neural network on Adult census, 14 features, 20 background rows, hybrid rule, seed 0).

Every string is compared verbatim with the expected output."""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import shapcub
from shapcub import games
from shapcub._common import G_ALL, G_ORDER, ShapcubWarning, word_count, wording_violations

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
NAMES = ["age", "capital gain", "capital loss", "hours per week", "sampling weight", "work class", "education",
         "marital status", "occupation", "relationship", "race", "sex", "native country", "education (years)"]
KW = dict(feature_names=NAMES, background_rows=20, output_kind="probability",
          output_name="predict_proba[:, 1] (class '>50K')", method="hybrid")

TABLE = """\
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

TEXT = ("Predicted probability 0.0161 against an average of 0.2320 over 20 reference rows (−0.2159). Largest "
        "contributions: sex −0.14, relationship +0.11 and native country −0.079 (55% of all absolute "
        "contributions). On its own, native country would raise the probability (+0.030); its interactions "
        "reverse this. Warning: the checks detected interactions of 5 or more features, so the values are "
        "approximate.")

VERDICT = """\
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

PAIRS = """\
                               absent  present   index  index_trapezoid  index_simpson
relationship × sex            -0.1679  -0.2451 -0.1673          -0.2065        -0.1647
relationship × native country -0.2869   0.1150 -0.1604          -0.0860        -0.1623
sex × native country          -0.0075   0.4646  0.1306           0.2286         0.1314
marital status × relationship  0.2141   0.0101  0.0806           0.1121         0.0843
occupation × native country    0.0790   0.2988  0.0721           0.1889         0.0740
age × sex                     -0.0179  -0.1454 -0.0595          -0.0816        -0.0591"""


@pytest.fixture(scope="module")
def table():
    return np.load(DATA / "worked_example_table.npy")


@pytest.fixture(scope="module")
def worked(table):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        e = shapcub.explain_game(games.TableGame(table), 14, seed=0, **KW)
    return e, w


def test_one_shapcub_warning_with_the_headline(worked):
    e, w = worked
    sw = [x for x in w if issubclass(x.category, ShapcubWarning)]
    assert len(sw) == 1 and str(sw[0].message) == e.verdict.headline


def test_table_text_and_verdict_verbatim(worked):
    e, _ = worked
    assert str(e) == TABLE
    assert e.text() == TEXT and word_count(e.text()) == 57
    assert str(e.verdict) == VERDICT


def test_pairs_frame_verbatim(worked):
    pytest.importorskip("pandas")
    e, _ = worked
    df = e.to_pandas("pairs", top=6)
    assert df.round(4).to_string() == PAIRS
    assert df.attrs["guarantees"] == {"absent": G_ALL, "present": G_ALL, "index": G_ORDER(3),
                                      "index_trapezoid": G_ORDER(3), "index_simpson": G_ORDER(3)}


def test_cost_and_echo(worked):
    e, _ = worked
    assert e.n_evaluations == 466 and e.n_predictions == 9320 and e.n_model_calls == 1
    r = repr(e)
    assert "(players removed from the coalition)" in r and "features replaced" not in r
    assert r.splitlines()[0] == ("Explanation · game → predicted probability of class '>50K' "
                                 "(probability, 0 to 1)")
    assert max(map(len, r.splitlines())) <= 100
    assert "average over 20 background rows = 0.232" in r
    for s in (r, str(e), e.text(), str(e.verdict), e.verdict.long(), str(e.plan)):
        assert not wording_violations(s), s


def test_seed_none_changes_only_the_array_parts(table, worked):
    e0, _ = worked
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ShapcubWarning)
        e1 = shapcub.explain_game(games.TableGame(table), 14, seed=None, **KW)
    assert f"{e1.efficiency_gap:+.2g}" == "+0.0041"
    for f in ("alone", "pairs_part", "pair_absent", "pair_present", "full_context"):
        np.testing.assert_array_equal(getattr(e1, f), getattr(e0, f))


def test_remedy_goal_exact_matches_brute_force(table):
    e = shapcub.explain_game(games.TableGame(table), 14, goal="exact", **{k: v for k, v in KW.items()
                                                                         if k != "method"})
    np.testing.assert_allclose(e.values, games.exact_shapley_from_table(table), atol=1e-12)
    assert e.verdict.status == "no_warning" and e.n_evaluations == 2 ** 14
