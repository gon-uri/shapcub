"""Figures for a paper: the ``width=`` option of every view (style.Scale.fixed, style.check_width).

With ``width`` the figure is exactly that wide, the type keeps the size it has at the default width
(no text below style.MIN_PT), the layout reflows (labels cut in the middle, legends wrapped, panels
stacked, rows with their labels above them) and no text overlaps another or leaves the figure; a
width below style.MIN_WIDTH[view] raises a ValueError naming that width. ``width=None`` leaves the
default figure unchanged.
"""
from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import numpy as np  # noqa: E402

import shapcub
from shapcub import plots, plots_global as PG, plots_pairs as PP, style as S

import _artists
import _set_factory as SF
from test_plots import wide
from test_plots_pairs import wide_set

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
# ------------------------------------------------------------------ the views
def _local(e):
    out = {"plot": lambda **k: plots.plot(e, **k), "bars": lambda **k: plots.bars(e, **k),
           "waterfall": lambda **k: plots.waterfall(e, **k), "context": lambda **k: plots.context(e, **k)}
    if e.pair_index is not None:
        out["ledger"] = lambda **k: plots.ledger(e, **k)
    return out


def _global(es):
    half = np.arange(len(es)) % 2 == 0
    return {"importance": lambda **k: PG.importance(es, **k), "beeswarm": lambda **k: PG.beeswarm(es, **k),
            "average_waterfall": lambda **k: PG.waterfall_average(es, **k),
            "compare": lambda **k: PG.compare(es, [0, 1, 2], **k),
            "group_difference": lambda **k: PG.group_difference(es, half, **k),
            "summary": lambda **k: PG.summary(es, **k),
            "dependence": lambda **k: PP.dependence(es, 0, show_pair=True, **k),
            "interactions": lambda **k: PP.interactions(es, **k)}


def _widths(view: str) -> list[float]:
    return [w for w in (6.5, 3.3) if w >= S.MIN_WIDTH[view]]


def _check(fig, width: float) -> None:
    assert fig.get_figwidth() == pytest.approx(width, abs=1e-9)
    small = sorted({round(t.get_fontsize(), 2) for t in _artists.visible_texts(fig) if t.get_fontsize() < S.MIN_PT - 1e-9})
    assert small == [], f"text below {S.MIN_PT} pt: {small}"
    assert _artists.overlapping_texts(fig) == []
    assert _artists.texts_outside(fig) == []


@pytest.fixture(scope="module")
def local14():
    return wide(14, 3)


@pytest.fixture(scope="module")
def set14():
    return wide_set(14)


# ------------------------------------------------------------------ the target widths
def test_required_widths_are_supported():
    """6.5 in for every view; 3.3 in for bars, waterfall, importance, the ledger and dependence."""
    assert max(S.MIN_WIDTH.values()) <= 6.5
    for view in ("bars", "waterfall", "importance", "ledger", "dependence"):
        assert S.MIN_WIDTH[view] <= 3.3


@pytest.mark.parametrize("view", ["plot", "bars", "waterfall", "context", "ledger"])
def test_local_views_at_paper_widths(local14, view):
    for width in _widths(view):
        _check(_local(local14)[view](width=width, notes=False), width)


@pytest.mark.parametrize("view", list(_global(SF.make_set("canonical", 20))))
def test_global_views_at_paper_widths(set14, view):
    for width in _widths(view):
        _check(_global(set14)[view](width=width, notes=False), width)


def test_categorical_set_at_paper_widths():
    es = SF.make_set("canonical", 60)               # categorical features: category keys, category ticks
    for view, fn in _global(es).items():
        for width in _widths(view):
            _check(fn(width=width, theme="dark", annotations=True, notes=False), width)


@pytest.mark.slow
@pytest.mark.parametrize("n", [6, 14, 40])
@pytest.mark.parametrize("theme,annotations", [("light", False), ("dark", False), ("light", True)])
def test_every_view_every_size(n, theme, annotations):
    """6 / 14 / 40 features (long names), light and dark, clean and annotated."""
    views = {**_local(wide(n, 3)), **_global(wide_set(n))}
    if n == 40:
        views["interactions"] = lambda **k: PP.interactions(wide_set(40), max_display=40, **k)
        views["summary"] = lambda **k: PG.summary(wide_set(40), max_display=40, **k)
    for view, fn in views.items():
        for width in _widths(view):
            _check(fn(width=width, theme=theme, annotations=annotations, notes=False), width)


def test_system_font_stack(local14, set14):
    """The layout measures the face it draws with: the font stack as well as the fallback."""
    S.use_font(None)
    try:
        _check(plots.plot(local14, width=3.3, notes=False), 3.3)
        _check(PG.summary(set14, width=6.5, notes=False), 6.5)
    finally:
        S.use_font(S.FALLBACK_FONT)


# ------------------------------------------------------------------ type size
def test_type_keeps_the_default_size_with_a_floor():
    sc, sc0 = S.Scale.fixed(), S.Scale()
    for role in S.TYPE_PX:
        assert sc.size(role) == pytest.approx(max(sc0.size(role), S.MIN_PT))
    assert sc.inch(10) == sc0.inch(10)                  # marks and gaps keep their size too
    assert sc0.floor == 0.0 and S.Scale(9.5).size("small") == S.Scale(9.5).pt(S.TYPE_PX["small"])


def test_label_size_is_the_default_size(local14):
    fig0 = plots.bars(local14, notes=False)
    fig = plots.bars(local14, width=3.3, notes=False)
    size = lambda f: {round(a.get_fontsize(), 3) for a in _artists.artists(f, "bars", "label")}  # noqa: E731
    assert size(fig) == size(fig0) == {round(S.Scale().size("label"), 3)}


# ------------------------------------------------------------------ errors and ax=
@pytest.mark.parametrize("view", ["summary", "beeswarm", "interactions"])
def test_two_panel_views_refuse_a_column(set14, view):
    with pytest.raises(ValueError, match=rf"smallest supported width is {S.MIN_WIDTH[view]:g} in"):
        _global(set14)[view](width=3.3, notes=False)


def test_too_narrow_names_the_smallest_width(local14):
    with pytest.raises(ValueError, match=r"too narrow for the bars view.*3 in"):
        plots.bars(local14, width=2.0, notes=False)


@pytest.mark.parametrize("bad,err", [(0.0, ValueError), (-3.0, ValueError), (float("nan"), ValueError),
                                     ("6.5", TypeError), (True, TypeError)])
def test_invalid_width(local14, bad, err):
    with pytest.raises(err):
        plots.bars(local14, width=bad, notes=False)


def test_width_with_ax_is_ignored_with_a_warning(local14, set14):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7, 4), layout="constrained")
    ax = fig.subplots()
    with pytest.warns(UserWarning, match="width=6.5 is ignored"):
        out = plots.bars(local14, ax=ax, width=6.5, notes=False)
    assert out is fig and fig.get_figwidth() == 7
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # without width: no warning
        PG.importance(set14, ax=Figure(figsize=(7, 4)).subplots(), notes=False)


def test_accessors_take_width(local14, set14):
    assert local14.plot(width=6.5, notes=False).get_figwidth() == pytest.approx(6.5)
    assert local14.plot.ledger(width=3.3, notes=False).get_figwidth() == pytest.approx(3.3)
    assert set14.plot(width=6.5, notes=False).get_figwidth() == pytest.approx(6.5)
    assert set14.plot.dependence(0, width=3.3, notes=False).get_figwidth() == pytest.approx(3.3)


# ------------------------------------------------------------------ the reflow, one regression each
def test_wrap_text_cuts_words_wider_than_the_line():
    size = S.Scale.fixed().size("title")
    lines = S.wrap_text("Pair feature_004_with_a_very_long_name_indeed", 1.5, size, "bold", cut=True)
    assert all(S.text_width(ln, size, "bold") <= 1.5 + 1e-9 for ln in lines) and any("…" in ln for ln in lines)
    assert "…" not in "".join(S.wrap_text("feature_004_with_a_very_long_name_indeed", 1.5, size))  # default: whole


def test_narrow_ledger_puts_labels_above_rows(local14):
    """At 3.3 in the number columns are kept and each pair label goes on its own line above its row."""
    fig = plots.ledger(local14, width=3.3, notes=False)
    fig.draw_without_rendering()
    r = fig._get_renderer()
    heads = _artists.artists(fig, "ledger", "header")
    assert len(heads) == 3                              # absent, present, index
    rows = [a for a in _artists.artists(fig, "ledger", "label") if a.get_gid().endswith(",0")]
    cols = [a for a in _artists.artists(fig, "ledger", "index") if hasattr(a, "get_text")]
    assert rows and cols
    first_label, first_value = rows[0].get_window_extent(r), cols[0].get_window_extent(r)
    assert first_label.y0 > first_value.y1 - 0.5        # the label is above its row's numbers
    assert first_label.x0 < cols[0].axes.get_window_extent(r).x0 + 1.0     # left-aligned with the plot
    # at 6.5 in the labels stay at the left of the rows
    fig = plots.ledger(local14, width=6.5, notes=False)
    fig.draw_without_rendering()
    lab = [a for a in _artists.artists(fig, "ledger", "label") if a.get_gid().endswith(",0")][0]
    assert lab.get_window_extent(fig._get_renderer()).x1 < lab.axes.get_window_extent(fig._get_renderer()).x0


def test_summary_stacks_at_a_page_width(set14):
    fig = PG.summary(set14, width=6.5, notes=False)
    ax_i = [a for a in fig.axes if any(c.get_gid() and "/importance/" in str(c.get_gid()) for c in a.get_children())][0]
    ax_b = [a for a in fig.axes if any(c.get_gid() and "/beeswarm/point" in str(c.get_gid()) for c in a.get_children())][0]
    assert ax_i.get_position().y0 > ax_b.get_position().y1      # importance above the beeswarm
    default = PG.summary(set14, notes=False)
    ai = [a for a in default.axes if any(c.get_gid() and "/importance/" in str(c.get_gid()) for c in a.get_children())][0]
    ab = [a for a in default.axes if any(c.get_gid() and "/beeswarm/point" in str(c.get_gid()) for c in a.get_children())][0]
    assert ai.get_position().x1 < ab.get_position().x0          # the default: side by side


def test_compare_stacks_panels_in_a_column(set14):
    fig = PG.compare(set14, [0, 1, 2], width=3.3, notes=False)
    xs = {round(a.get_position().x0, 3) for a in fig.axes}
    assert len(fig.axes) == 3 and len(xs) == 1                  # one column of three panels
    fig = PG.compare(set14, [0, 1, 2], notes=False)
    assert len({round(a.get_position().x0, 3) for a in fig.axes}) == 3


def test_fewer_ticks_on_a_narrow_axes(local14):
    n = lambda f: len(f.axes[0].get_xticks())               # noqa: E731
    assert n(plots.bars(local14, width=3.3, notes=False)) <= n(plots.bars(local14, notes=False))


def test_legend_wraps_long_guarantee_words():
    es = SF.make_set("canonical", 40)
    fig = PG.importance(es, width=3.3, annotations=True, notes=False)
    _check(fig, 3.3)
    subs = [a for a in _artists.artists(fig, "importance", "legend") if "sub" in a.get_gid()]
    assert any(a.get_gid().count(",") >= 2 for a in subs)      # a second line of an entry's words


def test_axis_title_moves_left_to_stay_inside():
    cv = S.Canvas(3.3, "light", scale=S.Scale.fixed())
    P = cv.panel(1.6, 0.3, 1.48, 1.0, xlim=(0.0, 1.0), ylim=(1.0, 0.0))
    t = S.axis_title(P, "Predicted probability of the class '>50K' of the census")
    fig = cv.close(1.8)
    assert _artists.texts_outside(fig) == [] and t.xyann[0] < 0          # moved left, under the labels
    cv = S.Canvas(8.0, "light")
    P = cv.panel(1.6, 0.3, 6.18, 1.0, xlim=(0.0, 1.0), ylim=(1.0, 0.0))
    assert S.axis_title(P, "Predicted probability").xyann[0] == 0.0      # the default position


# ------------------------------------------------------------------ distinct row labels
_LONG = [f"very long measurement name number {i:02d} (units per thousand residents)" for i in range(12)]


def test_fit_row_labels_keeps_different_names_apart_whatever_the_values():
    """Names alike at both ends, each with its own value: the shown names stay pairwise distinct (the
    clash is judged on the names, not on 'name value'), and every cut name keeps its number."""
    items = [(nm, f"{0.1 * i:.3f}") for i, nm in enumerate(_LONG)]
    for width in (1.2, 2.0, 2.9):
        fit = S.fit_row_labels(items, width)
        shown = [n for n, _ in fit.labels]
        assert len(set(shown)) == len(_LONG), (width, shown)
        assert all(f"{i:02d}" in n for i, n in enumerate(shown)), shown
    per_row = S._fit_labels_widths([(nm, None) for nm in _LONG], [1.0 + 0.1 * i for i in range(12)])
    assert len({n for n, _ in per_row.labels}) == len(_LONG)
    short = S.fit_row_labels([("age", "37"), ("sex", "Male")], 2.0)       # short names: unchanged
    assert short.labels == [("age", "37"), ("sex", "Male")] and short.shortened == []


@pytest.fixture(scope="module")
def local_long():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(8, 12))
    w = np.geomspace(1.0, 0.05, 12)
    return shapcub.explain(lambda A: A @ w + 0.5 * A[:, 0] * A[:, 1] - 0.3 * A[:, 2] * A[:, 3] * A[:, 4],
                           Z[0], Z[1:], feature_names=_LONG)


@pytest.mark.parametrize("width", [None, 6.5, 3.3])
def test_local_views_show_distinct_labels_for_long_alike_names(local_long, width):
    """Local views with names alike at both ends: no two rows show the same name text (not every label
    'very lo…idents)' at 3.3 in)."""
    import matplotlib.pyplot as plt
    kw = {} if width is None else {"width": width}
    for view in ("bars", "waterfall", "context"):
        fig = getattr(local_long.plot, view)(notes=False, **kw)
        fig.canvas.draw()
        labels = [t.get_text().strip() for t in fig.findobj(matplotlib.text.Text)
                  if isinstance(t.get_gid(), str) and "/label/" in t.get_gid() and "value" not in t.get_gid()
                  and t.get_visible() and t.get_text().strip()]
        names = [s for s in labels if "number" in s or s.startswith("ve")]
        assert names and len(set(names)) == len(names), (view, width, names)
        plt.close(fig)
