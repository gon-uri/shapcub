"""Figures for a paper: the tail row, ``compact=`` and ``title=``.

* The row "r other features" is a net bar only (its value and muted label, no lanes): the summed parts of
  many features cancel and would stretch the x scale. Its summed parts are one line of the notes; the x
  limits are fitted without them (local bars and composite, compare; the waterfalls have no lanes).
* ``compact=True`` (local views, and the global views with a row per feature or a list of pairs) draws
  the rows at style.COMPACT_ROW_PX with the thinner marks of style.COMPACT_MARK_PX and the spaces between
  blocks times style.COMPACT_SPACE; no text gets smaller; with ``ax=`` it is ignored with a warning.
* ``title=False`` (every view) leaves out the title and subtitle and gives their space back; the legend
  row and everything else stay, and the notes carry the title (notes.header_line).
* The defaults (compact=False, title=True) draw exactly the figures of before: test_plot_width's golden
  extents, and here the same pixels whether the defaults are passed or not.
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import warnings
from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import numpy as np  # noqa: E402

import shapcub
from shapcub import plots, plots_global as PG, plots_pairs as PP, style as S
from shapcub._common import fmt_sig

import _artists
from test_plots import wide
from test_plots_pairs import wide_set

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore:width=.*taller than a page")
LOCAL_COMPACT = ("plot", "bars", "waterfall", "context", "ledger")
GLOBAL_COMPACT = ("importance", "average_waterfall", "compare", "group_difference", "interactions")
GLOBAL_TITLE_ONLY = ("summary", "beeswarm", "dependence")


def _views(e, es) -> dict:
    half = np.arange(len(es)) % 2 == 0
    return {"plot": lambda **k: plots.plot(e, **k), "bars": lambda **k: plots.bars(e, **k),
            "waterfall": lambda **k: plots.waterfall(e, **k), "context": lambda **k: plots.context(e, **k),
            "ledger": lambda **k: plots.ledger(e, **k),
            "importance": lambda **k: PG.importance(es, **k),
            "average_waterfall": lambda **k: PG.waterfall_average(es, **k),
            "compare": lambda **k: PG.compare(es, [0, 1, 2], **k),
            "group_difference": lambda **k: PG.group_difference(es, half, **k),
            "interactions": lambda **k: PP.interactions(es, **k),
            "summary": lambda **k: PG.summary(es, **k), "beeswarm": lambda **k: PG.beeswarm(es, **k),
            "dependence": lambda **k: PP.dependence(es, 0, show_pair=True, **k)}


@pytest.fixture(scope="module")
def local14():
    return wide(14, 3)


@pytest.fixture(scope="module")
def set14():
    return wide_set(14)


@pytest.fixture(scope="module")
def views14(local14, set14):
    return _views(local14, set14)


def _check(fig, width: float | None) -> None:
    if width is not None:
        assert fig.get_figwidth() == pytest.approx(width, abs=1e-9)
        small = sorted({round(t.get_fontsize(), 2) for t in _artists.visible_texts(fig)
                        if t.get_fontsize() < S.MIN_PT - 1e-9})
        assert small == [], f"text below {S.MIN_PT} pt: {small}"
    assert _artists.overlapping_texts(fig) == []
    assert _artists.texts_outside(fig) == []


def _sizes(fig) -> set:
    return {round(t.get_fontsize(), 3) for t in _artists.visible_texts(fig)}


def _pixels(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="rgba", dpi=72)
    return hashlib.sha256(buf.getvalue()).hexdigest()


# ------------------------------------------------------------------ 1. the tail row
def _stretched(e, max_display: int = 4):
    """e with the parts of the features beyond max_display made large and cancelling (+40 on its own,
    -40 in pairs each): the values, and so the tail's net bar, are unchanged."""
    order = np.argsort(-np.abs(e.values), kind="stable")
    rest = order[max_display:]
    a, p = np.array(e.alone, dtype=float), np.array(e.pairs_part, dtype=float)
    a[rest] += 40.0
    p[rest] -= 40.0
    return dataclasses.replace(e, alone=a, pairs_part=p), rest


def _tail_parts(fig, view: str, key) -> list:
    return [a for role in ("alone", "pairs", "higher", "small", "joint", "drop")
            for a in _artists.artists(fig, view, role) if str(a.get_gid()).split("/")[-1].startswith(str(key))]


@pytest.mark.parametrize("view", ["bars", "plot"])
def test_local_tail_row_is_a_net_bar_only(local14, view):
    fig = getattr(plots, view)(local14, max_display=4, notes=False)
    assert _tail_parts(fig, "bars", "tail") == []
    assert len(_artists.artists(fig, "bars", "tail", "tail")) == 1                       # its net bar
    assert len(_artists.artists(fig, "bars", "tail", ("tail", "value"))) == 1            # its value
    label = _artists.artists(fig, "bars", "label", "tail")
    assert [t.get_text() for t in label] == ["10 other features"]
    assert _artists.hex_colour(label[0].get_color()) == S.TOKENS["light"].ink2.lower()  # muted
    # the shown rows keep their lanes
    assert _artists.artists(fig, "bars", "alone") and _artists.artists(fig, "bars", "higher")


@pytest.mark.parametrize("view", ["bars", "plot"])
def test_local_x_limits_ignore_the_tail_parts(local14, view):
    e, rest = _stretched(local14)
    fig = getattr(plots, view)(e, max_display=4, notes=False)
    ax = _artists.artists(fig, "bars", "tail", "tail")[0].axes
    lo, hi = ax.get_xlim()
    shown = np.argsort(-np.abs(e.values), kind="stable")[:4]
    reach = max(np.abs(np.cumsum([e.alone[shown], e.pairs_part[shown], e.higher_part[shown]], axis=0)).max(),
                abs(float(e.values[rest].sum())))
    assert max(abs(lo), abs(hi)) < 2.0 * reach < 40.0          # the ±40 parts of the tail are not in the scale
    assert fig is not None and _tail_parts(fig, "bars", "tail") == []


def test_local_tail_parts_are_one_line_of_the_notes(local14):
    e, rest = _stretched(local14)
    fig = plots.bars(e, max_display=4, notes=False)
    sums = [float(np.sum(np.asarray(f)[rest])) for f in (e.alone, e.pairs_part, e.higher_part)]
    flat = " ".join(fig.notes.split())
    want = (f"is a net bar only; its summed parts: on its own "
            f"{fmt_sig(sums[0], 2, signed=True)}, + in pairs {fmt_sig(sums[1], 2, signed=True)}, + in groups of 3+ "
            f"{fmt_sig(sums[2], 2, signed=True)}")
    assert want in flat and "The row \"10 other features\"" in flat
    assert flat.count("is a net bar only") == 1
    # after the tail-flag sentence it is the same paragraph ("It is a net bar only"), else its own line
    flagged = "larger than the smallest bar above it" in flat
    assert ("It is a net bar only" in flat) == flagged
    # without the split, or without a tail, no such line
    assert "net bar only" not in plots.bars(e, max_display=4, split=False, notes=False).notes
    assert "net bar only" not in plots.bars(e, max_display=20, notes=False).notes


def test_local_tail_in_a_callers_axes_has_no_lanes(local14):
    from matplotlib.figure import Figure
    ax = Figure(figsize=(8, 7)).subplots()
    fig = plots.bars(local14, max_display=4, ax=ax, notes=False)
    assert _tail_parts(fig, "bars", "tail") == []


def test_compare_tail_row_is_a_net_bar_only():
    es = wide_set(40)
    fig = PG.compare(es, [0, 1, 2], max_display=4, notes=False)
    for r in (0, 1, 2):
        assert _tail_parts(fig, "compare", f"{r},tail") == []
        assert len(_artists.artists(fig, "compare", "tail", (r, "tail"))) == 1
    assert _artists.artists(fig, "compare", "alone")               # the shown rows keep their lanes
    flat = " ".join(fig.notes.split())
    assert "The last row of each panel adds" in flat and "is a net bar only; its summed parts" in flat


def test_compare_x_limits_ignore_the_tail_parts():
    es = wide_set(40)
    V = np.abs(np.asarray(es.values)[[0, 1, 2]])
    union = set()
    for r in range(3):
        union |= set(np.argsort(-V[r], kind="stable")[:4].tolist())
    rest = [i for i in range(40) if i not in union]
    a, p = np.array(es.alone, dtype=float), np.array(es.pairs_part, dtype=float)
    a[:, rest] += 40.0
    p[:, rest] -= 40.0
    es2 = dataclasses.replace(es, alone=a, pairs_part=p)
    fig = PG.compare(es2, [0, 1, 2], max_display=4, notes=False)
    ax = _artists.artists(fig, "compare", "tail", (0, "tail"))[0].axes
    assert max(np.abs(ax.get_xlim())) < 40.0


def test_waterfalls_tail_has_no_lanes(local14, set14):
    fig = plots.waterfall(local14, max_display=4, notes=False)
    assert not [a for a in fig.findobj() if "/waterfall/" in str(a.get_gid())
                and str(a.get_gid()).split("/")[2] in ("alone", "pairs", "higher", "joint", "drop")]
    fig = PG.waterfall_average(set14, max_display=4, notes=False)
    assert not [a for a in fig.findobj() if "/average/" in str(a.get_gid())
                and str(a.get_gid()).split("/")[2] in ("alone", "pairs", "higher", "joint", "drop")]


# ------------------------------------------------------------------ 2. defaults unchanged
# ------------------------------------------------------------------ 3. compact geometry
def _row_centres(fig, view: str, role: str = "label") -> list[float]:
    """y (display px at the figure's dpi) of the row labels' centres, top down."""
    fig.draw_without_rendering()
    r = fig._get_renderer()
    ys = []
    for t in _artists.artists(fig, view, role):
        g = t.get_gid().split("/")[-1]
        if "value" in g or g.endswith(",1"):
            continue
        b = t.get_window_extent(r)
        ys.append(0.5 * (b.y0 + b.y1))
    return sorted(ys, reverse=True)


def _pitch_px(fig, view: str) -> float:
    """Median distance between neighbouring row labels in design px of a default-width figure (its
    Scale is Scale(figure width): 1 design px = width / DISPLAY_PX inches)."""
    ys = _row_centres(fig, view)
    d = np.median(-np.diff(ys))
    return float(d / fig.dpi / S.Scale(fig.get_figwidth()).inch(1))


@pytest.mark.parametrize("view,kind,kw", [
    ("bars", "split", {}), ("bars", "plain", {"split": False}), ("waterfall", "waterfall", {}),
    ("context", "context", {}), ("ledger", "pair", {})])
def test_local_compact_pitch(local14, view, kind, kw):
    fn = getattr(plots, view)
    n, c = _pitch_px(fn(local14, notes=False, **kw), view), _pitch_px(fn(local14, compact=True, notes=False, **kw), view)
    want = S.COMPACT_ROW_PX[kind]
    assert c == pytest.approx(want, abs=0.6)
    assert c < n
    if kind == "split":
        assert c / n == pytest.approx(0.70, abs=0.02)             # bar rows with lanes: about 70 %


def test_compact_marks_are_thinner_and_lanes_keep_3px(local14):
    def heights(fig, role):
        out = []
        for a in _artists.artists(fig, "bars", role):
            if hasattr(a, "get_path") and a.get_gid().count("/") == 3 and "," not in a.get_gid().split("/")[-1]:
                y0, y1 = _artists.path_extent(a)[2:]
                out.append(round(y1 - y0, 3))                      # the panel's y data unit is one design px
        return out
    f0, f1 = plots.bars(local14, notes=False), plots.bars(local14, compact=True, notes=False)
    assert set(heights(f0, "net")) == {S.MARK_PX["net"]} and set(heights(f1, "net")) == {S.COMPACT_MARK_PX["net"]}
    lanes = heights(f1, "alone") + heights(f1, "pairs") + heights(f1, "higher")
    assert lanes and min(lanes) >= 3.0 and set(lanes) == {S.COMPACT_MARK_PX["lane"]}
    assert S.COMPACT_MARK_PX["lane"] >= 3.0
    assert all(a.get_hatch() == S.HATCH for a in _artists.artists(f1, "bars", "higher") if hasattr(a, "get_hatch"))
    assert S.COMPACT_MARK_PX["net"] / S.MARK_PX["net"] == pytest.approx(0.7, abs=0.02)


def test_split_offsets_compact():
    geo, geo_c = S.split_offsets(), S.split_offsets(S.COMPACT_MARK_PX["net"], compact=True)
    assert geo_c["below"] + geo_c["above"] < S.COMPACT_ROW_PX["split"] - 4          # room between rows
    assert geo["below"] + geo["above"] < S.ROW_PX["split"]
    assert S.split_offsets(compact=False) == geo


def test_scale_compact_methods():
    sc, sc_c = S.Scale(), S.Scale(compact=True)
    for k in S.ROW_PX:
        assert sc.row(k) == S.ROW_PX[k] and sc_c.row(k) == S.COMPACT_ROW_PX[k]
    for k in S.MARK_PX:
        assert sc.mark(k) == S.MARK_PX[k]
        assert sc_c.mark(k) == S.COMPACT_MARK_PX.get(k, S.MARK_PX[k])
    assert sc.space(12) == sc.inch(12) and sc_c.space(12) == pytest.approx(sc.inch(12) * S.COMPACT_SPACE)
    for role in S.TYPE_PX:                                        # no text gets smaller
        assert sc_c.size(role) == sc.size(role)
    assert S.Scale.fixed().compact is False


@pytest.mark.parametrize("view", LOCAL_COMPACT + GLOBAL_COMPACT)
def test_compact_is_shorter_with_the_same_type(views14, view):
    fn = views14[view]
    for kw in ({}, {"width": 6.5}, {"width": 3.3}):
        if kw.get("width", 9) < S.MIN_WIDTH[view]:
            continue
        f0, f1 = fn(notes=False, **kw), fn(compact=True, notes=False, **kw)
        assert f1.get_figheight() < f0.get_figheight() - 0.1, (view, kw)
        assert f1.get_figwidth() == f0.get_figwidth()
        assert _sizes(f1) <= _sizes(f0) | {round(S.Scale.fixed().size("tick"), 3)}, (view, kw)
        assert min(_sizes(f1)) >= min(_sizes(f0))


def test_global_compact_pitch(set14):
    def pitch(fig, view):
        return _pitch_px(fig, view)
    for view, fn, kind in (("importance", PG.importance, "split"), ("average", PG.waterfall_average, "waterfall")):
        assert pitch(fn(set14, compact=True, notes=False), view) == pytest.approx(S.COMPACT_ROW_PX[kind], abs=0.6)
    half = np.arange(len(set14)) % 2 == 0
    fig = PG.group_difference(set14, half, compact=True, notes=False)
    assert pitch(fig, "group_difference") == pytest.approx(S.COMPACT_ROW_PX["plain"], abs=0.6)
    gd = [a for a in _artists.artists(fig, "group_difference", "net") if hasattr(a, "get_path")]
    # a row is one data unit of COMPACT_ROW_PX['plain'] design px: the bars are COMPACT_MARK_PX['group'] thick
    thick = {round((_artists.path_extent(a)[3] - _artists.path_extent(a)[2]) * S.COMPACT_ROW_PX["plain"], 3)
             for a in gd}
    assert gd and thick == {S.COMPACT_MARK_PX["group"]}


def test_interactions_compact_list(set14):
    f0 = PP.interactions(set14, width=6.5, notes=False)
    f1 = PP.interactions(set14, width=6.5, compact=True, notes=False)
    assert f1.get_figheight() < f0.get_figheight()
    assert _artists.overlapping_texts(f1) == []


@pytest.mark.parametrize("view", LOCAL_COMPACT + GLOBAL_COMPACT)
def test_compact_with_ax_is_ignored_with_a_warning(local14, set14, view):
    from matplotlib.figure import Figure
    n = {"plot": 2, "compare": 3, "interactions": 2}.get(view, 1)
    fig = Figure(figsize=(9, 9), layout="constrained")
    axes = fig.subplots(n, 1) if n > 1 else fig.subplots()
    with pytest.warns(UserWarning, match="compact=True is ignored"):
        out = _views(local14, set14)[view](ax=axes, compact=True, notes=False)
    assert out is fig


# ------------------------------------------------------------------ 4. title=False
def _titles(fig) -> list:
    return [a for a in fig.findobj() if isinstance(a.get_gid(), str) and a.get_gid().split("/")[2:3]
            in (["title"], ["subtitle"])]


@pytest.mark.parametrize("view", LOCAL_COMPACT + GLOBAL_COMPACT + GLOBAL_TITLE_ONLY)
def test_title_false_draws_no_title_and_gives_its_space_back(views14, view):
    fn = views14[view]
    for kw in ({}, {"width": 6.5}):
        f0, f1 = fn(notes=False, **kw), fn(title=False, notes=False, **kw)
        assert _titles(f0) and not _titles(f1)
        fig_text = {t.get_text() for t in _titles(f0)}
        drawn = {t.get_text() for t in _artists.visible_texts(f1)}
        assert not fig_text & drawn
        # the space of the title block is given back: the figure is shorter by about its height
        f0.draw_without_rendering()
        r = f0._get_renderer()
        top = min(f0.bbox.height - t.get_window_extent(r).y1 for t in _titles(f0)) / f0.dpi
        legend0 = [a for a in f0.findobj() if "/legend/" in str(a.get_gid()) and hasattr(a, "get_text")]
        cut = f0.get_figheight() - f1.get_figheight()
        assert cut > 0.2, (view, kw, cut)
        if legend0:                                                  # the legend row stays
            legend1 = [a for a in f1.findobj() if "/legend/" in str(a.get_gid()) and hasattr(a, "get_text")]
            assert sorted(t.get_text() for t in legend1) == sorted(t.get_text() for t in legend0)
        assert top == pytest.approx(S.MARGIN, abs=0.12)
        # the notes carry the title
        head = " ".join(t.get_text() for t in _titles(f0) if "/title/" in t.get_gid())
        flat = " ".join(f1.notes.split())
        assert flat.startswith("shapcub ·") and "Title (not drawn): " in flat
        assert " ".join(head.split()).split(",")[0].rstrip("…") in flat


def test_title_false_legend_at_the_top_margin(local14):
    fig = plots.bars(local14, title=False, width=6.5, notes=False)
    fig.draw_without_rendering()
    r = fig._get_renderer()
    tops = [fig.bbox.height - a.get_window_extent(r).y1 for a in fig.findobj()
            if "/legend/" in str(a.get_gid()) and hasattr(a, "get_text")]
    assert min(tops) / fig.dpi == pytest.approx(S.MARGIN, abs=0.05)


def test_title_false_in_a_callers_axes(local14, set14):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8, 6), layout="constrained")
    plots.bars(local14, ax=fig.subplots(), title=False, notes=False)
    assert not _titles(fig) and [a for a in fig.findobj() if "/legend/" in str(a.get_gid())]
    fig = Figure(figsize=(8, 6), layout="constrained")
    PG.importance(set14, ax=fig.subplots(), title=False, notes=False)
    assert not _titles(fig)


def test_header_line():
    from shapcub import notes
    assert notes.header_line("A title", "Its subtitle.") == "Title (not drawn): A title. Its subtitle."
    assert notes.header_line("A title") == "Title (not drawn): A title."


def test_accessors_take_compact_and_title(local14, set14):
    h0 = local14.plot(width=6.5, notes=False).get_figheight()
    assert local14.plot(width=6.5, compact=True, title=False, notes=False).get_figheight() < h0 - 1.0
    assert not _titles(local14.plot.waterfall(title=False, notes=False))
    assert set14.plot.importance(compact=True, notes=False).get_figheight() < set14.plot.importance(
        notes=False).get_figheight()
    assert not _titles(set14.plot(title=False, notes=False))
    assert not _titles(set14.plot.dependence(0, title=False, notes=False))


def test_paper_composite_fits_a_page(local14):
    """The paper's Figure 3 layout: 14 features, ten bars and six pairs at 6.5 in fit a page with
    compact=True and title=False (without them it is taller than a page)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tall = plots.plot(local14, width=6.5, max_display=10, top=6, notes=False).get_figheight()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fig = plots.plot(local14, width=6.5, compact=True, title=False, max_display=10, top=6, notes=False)
    assert tall > S.PAGE_HEIGHT_IN and fig.get_figheight() <= S.PAGE_HEIGHT_IN
    _check(fig, 6.5)


# ------------------------------------------------------------------ 5. layout of every combination
def _combos(view: str):
    out = []
    for width in (None, 6.5, 3.3):
        if width is not None and width < S.MIN_WIDTH[view]:
            continue
        for compact in ((False, True) if view in LOCAL_COMPACT + GLOBAL_COMPACT else (False,)):
            for title in (True, False):
                if compact or not title:
                    out.append((width, compact, title))
    return out


@pytest.mark.parametrize("view", LOCAL_COMPACT + GLOBAL_COMPACT + GLOBAL_TITLE_ONLY)
def test_layout_of_every_option(views14, view):
    """14 features, light, clean and annotated: no text overlaps another or leaves the figure, none below
    7 pt with width=."""
    for width, compact, title in _combos(view):
        for ann in (False, True):
            kw = dict(notes=False, annotations=ann, title=title)
            if compact:
                kw["compact"] = True
            if width:
                kw["width"] = width
            _check(views14[view](**kw), width)


@pytest.mark.slow
@pytest.mark.parametrize("n", [6, 14, 40])
@pytest.mark.parametrize("theme,annotations", [("light", False), ("dark", False), ("light", True), ("dark", True)])
def test_layout_every_size_theme_and_option(n, theme, annotations):
    """6 / 14 / 40 features (long names), light and dark, clean and annotated, every option with
    width None / 6.5 / 3.3."""
    V = _views(wide(n, 3), wide_set(n))
    for view, fn in V.items():
        for width, compact, title in _combos(view):
            kw = dict(notes=False, theme=theme, annotations=annotations, title=title)
            if compact:
                kw["compact"] = True
            if width:
                kw["width"] = width
            _check(fn(**kw), width)


def test_system_font_stack_with_the_options(local14, set14):
    """The layout measures the face it draws with: the font stack as well as the fallback."""
    S.use_font(None)
    try:
        _check(plots.plot(local14, width=3.3, compact=True, title=False, notes=False), 3.3)
        _check(plots.plot(local14, width=6.5, compact=True, title=False, max_display=10, top=6, notes=False), 6.5)
        _check(PG.compare(set14, [0, 1, 2], width=6.5, compact=True, title=False, notes=False), 6.5)
        _check(PP.interactions(set14, width=6.5, compact=True, title=False, notes=False), 6.5)
    finally:
        S.use_font(S.FALLBACK_FONT)
