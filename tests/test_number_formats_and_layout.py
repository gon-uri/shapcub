"""Regression tests of numbers, notes and the local and global views: number formats
split by job (fmt_sig for computed quantities, fmt_value for values from the data), the drawn '≤', the
notes budget, the composite's scale rule, round ticks, and views side by side in a caller's figure.
Numbers are compared with the formatters' output, never with literal strings."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

import _factory as F  # noqa: E402
import _set_factory as SF  # noqa: E402
from _artists import artists, overlapping_texts, text_boxes, texts_outside  # noqa: E402
import shapcub  # noqa: E402
from shapcub import games, plots, plots_global as PG, reductions as R, style  # noqa: E402
from shapcub._common import fmt_sig, fmt_value, wording_violations  # noqa: E402


def _dividend(n, terms):
    return games.DividendGame(n, list(terms), list(terms.values()))


# ------------------------------------------------------------------ 1. number formats by job
def test_values_from_the_data_keep_the_integer_rule_and_contributions_keep_their_digits():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.integers(20, 60, 40).astype(float), rng.normal(size=40), np.full(40, 9.0)])
    e = shapcub.explain(lambda Z: Z[:, 0] * 0.1 + Z[:, 1] + 0.01 * Z[:, 2], X[0], X[1:], verbose=False)
    # feature values: '43', '9', not '43.0' / '9.00'
    assert e.display_values[0] == fmt_value(X[0, 0]) and "." not in e.display_values[0]
    assert e.display_values[2] == fmt_value(9.0)
    # the category labels of numbers (reductions) and the set's display table take the same job
    _, labels = R._codes_from_numbers(np.array([9.0, 43.0, 1.5]))
    assert labels == [fmt_value(1.5), fmt_value(9.0), fmt_value(43.0)]
    # a contribution that rounds to an integer keeps its two significant digits in every figure label
    g = _dividend(3, {(0,): -0.997, (1,): -0.56, (2,): 2.0})
    ex = F.make_explanation(g, 3, "hybrid")
    fig = plots.bars(ex, notes=False)
    values = {t.get_text() for t in fig.findobj(matplotlib.text.Text)}
    assert {fmt_sig(-0.997, 2, signed=True), fmt_sig(2.0, 2, signed=True)} <= values
    assert fmt_sig(-0.997, 2, signed=True) != fmt_value(-0.997, 2, signed=True)


# ------------------------------------------------------------------ 2. '≤' drawn, ASCII elsewhere
def test_guarantee_words_are_drawn_with_the_sign_and_stay_ascii_in_strings():
    assert style.display_text("exact if interaction order <= 4") == "exact if interaction order ≤ 4"
    assert wording_violations("values exact if interaction order ≤ 4") == []     # read as its ASCII form
    es = SF.make_set("canonical", 30)
    fig = PG.importance(es, annotations=True, notes=False)
    drawn = " ".join(t.get_text() for t in fig.findobj(matplotlib.text.Text))
    assert "≤" in drawn and "<=" not in drawn
    assert "<=" in es.guarantees["values"] and "≤" not in fig.notes and "≤" not in repr(es)


# ------------------------------------------------------------------ 5. round ticks
@pytest.mark.parametrize("lo, hi", [(-0.1, 0.07), (0.0, 0.47), (-2.39, -1.99), (-25.0, 55.0), (0.0, 1e6)])
def test_nice_ticks_give_about_four_to_six_ticks(lo, hi):
    for n in range(style.TICKS_MIN, style.TICKS_MAX + 1):
        t = style.nice_ticks(lo, hi, n)
        assert style.TICKS_MIN <= len(t) <= style.TICKS_MAX + 1, (lo, hi, n, t)


def test_axes_have_three_to_seven_ticks():
    es = SF.make_set("canonical", 30)
    for fig in (PG.waterfall_average(es, notes=False), PG.importance(es, notes=False),
                plots.plot(F.make_explanation(_dividend(4, {(0,): 3.0, (1,): -1.0, (0, 1): 2.0}), 4, "hybrid"),
                           notes=False)):
        for ax in fig.axes:
            if not ax.axison or not ax.get_xticklabels():
                continue
            lo, hi = sorted(ax.get_xlim())
            shown = [v for v in ax.get_xticks() if lo - 1e-12 <= v <= hi + 1e-12]
            if ax.get_position().width * fig.get_figwidth() >= 1.6:
                assert style.TICKS_MIN <= len(shown) <= style.TICKS_MAX + 1, shown


def test_no_space_before_percent_in_the_views():
    es = SF.make_set("canonical", 30)
    for fig in (PG.importance(es, notes=False), PG.group_difference(es, np.arange(len(es)) % 2 == 0, notes=False)):
        drawn = " ".join(t.get_text() for t in fig.findobj(matplotlib.text.Text))
        assert " %" not in drawn and " %" not in fig.notes


# ------------------------------------------------------------------ 6. views side by side in a caller's figure
def _box(fig, gid_prefix):
    return [b for t, b in text_boxes(fig) if (t.get_gid() or "").startswith(gid_prefix)]


@pytest.mark.parametrize("font", ["system", "fallback"])
def test_sibling_views_have_level_titles_and_legends_inside_their_panels(font):
    e = F.make_explanation(_dividend(6, {(0,): 3.0, (1,): -2.0, (2,): 1.0, (0, 1): 0.5, (1, 2, 3): 0.4}), 6,
                           "hybrid")
    long = dataclasses.replace(e, feature_names=[f"feature number {i} with a longer name" for i in range(6)])
    style.use_font(None if font == "system" else style.FALLBACK_FONT)
    try:
        fig = Figure(figsize=(14, 8), dpi=100, layout="constrained")
        a, b = fig.subplots(1, 2)
        plots.bars(e, ax=a, notes=False)
        plots.bars(long, ax=b, notes=False, split=False)        # a shorter legend: a different header height
        fig.draw_without_rendering()
        r = fig._get_renderer()
        titles = [t for t in fig.findobj(matplotlib.text.Text) if (t.get_gid() or "") == style.gid("plot", "title", 0)]
        assert len(titles) == 2
        tops = sorted(t.get_window_extent(r).y1 for t in titles)
        assert tops[1] - tops[0] < 1.0                             # level titles
        for ax in (a, b):
            right = ax.get_window_extent(r).x1
            for t in ax.texts + [c for c in ax.get_children() if isinstance(c, matplotlib.text.Text)]:
                if "/legend/" in (t.get_gid() or ""):
                    assert t.get_window_extent(r).x1 <= right + 1.0, t.get_text()
        assert overlapping_texts(fig) == [] and texts_outside(fig) == []
    finally:
        style.use_font(style.FALLBACK_FONT)          # as tests/conftest.py sets it


def test_sibling_global_views_have_level_titles():
    es = SF.make_set("canonical", 30)
    fig = Figure(figsize=(14, 7), dpi=100, layout="constrained")
    a, b = fig.subplots(1, 2)
    PG.importance(es, ax=a, notes=False)
    PG.beeswarm(es, ax=b, notes=False)
    fig.draw_without_rendering()
    r = fig._get_renderer()
    titles = [t for t in fig.findobj(matplotlib.text.Text) if "/title/" in (t.get_gid() or "")
              and t.get_gid().endswith("/title/0")]
    tops = [t.get_window_extent(r).y1 for t in titles]
    assert len(tops) == 2 and abs(tops[0] - tops[1]) < 1.0
    assert overlapping_texts(fig) == []


def test_single_view_into_a_caller_axes_is_unchanged_by_the_header_registry():
    e = F.make_explanation(_dividend(4, {(0,): 3.0, (1,): -1.0, (0, 1): 2.0}), 4, "hybrid")
    fig = Figure(figsize=(7, 5), layout="constrained")
    ax = fig.subplots()
    plots.bars(e, ax=ax, notes=False)
    titles = [t for t in fig.findobj(matplotlib.text.Text) if (t.get_gid() or "") == style.gid("plot", "title", 0)]
    assert len(titles) == 1                                      # redrawing never leaves a stale copy
    assert overlapping_texts(fig) == [] and texts_outside(fig) == []
