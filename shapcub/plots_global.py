"""Global views of an ExplanationSet.

Every view is a reduction of the per-row fields stored in the set (``shapcub.reductions``) and
costs zero model calls. matplotlib is imported lazily through ``shapcub.style`` (``pip install
'shapcub[plot]'``); figures are built outside pyplot and returned.

The figures follow the style of ``shapcub.style``: a Canvas laid out in
inches with every text measured (``style.Canvas``), a bold title that states the result, a quiet
subtitle naming the scale, one legend row, hairline grid, thin rounded bars and direct value labels.
The default figure is clean: the method, the guarantee labels and the verdict are printed as notes
(``notes=True``, also ``fig.notes``) and drawn into the figure only with ``annotations=True``.

Colour has one job per view: unsigned magnitude in slate (importance), the feature value on the teal
ramp or the categorical colours (beeswarm), the direction (average waterfall, compare, group
difference). Common keywords: ``rows=`` restricts the rows (any selector);
``highlight=i`` (a position in the whole set, ``es.index[i]`` names it) places one row in its
population with an ink ring and a connecting line; ``features=`` restricts the features drawn;
``ax=``, ``xlim=``, ``theme=``, ``show=``, ``annotations=``, ``notes=``. Features are in importance
order (reliance) in every view except the average waterfall (|mean value|).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from . import notes as _notes
from . import reductions as _red
from . import style as S
from ._common import (G_ROWS, Theme, _fmt_difference, feature_index, fmt_levels, fmt_sig, optional_import,
                      unknown_keyword_error)
from ._types import ExplanationSet

__all__ = ["importance", "beeswarm", "waterfall_average", "compare", "group_difference", "summary", "GlobalPlots"]

_LEVEL = 100.0               # a number below 100 x its round-off floor is printed as 0 and not drawn
_MAX_COMPARE = 6
_COMPARE_PANEL_MIN_IN = 1.6  # width=: compare panels narrower than this are stacked into more grid rows
_SUMMARY_MAX_WIDTH = 9.5     # inches: the smallest text stays >= 10 px when the figure is shown 900 px wide
_SWARM_PITCH = 34.0          # px per beeswarm row
_SWARM_HALF = 12.5           # px: half height of a swarm
_KEY_GAP = 14.0              # px between the axes and the category keys
_KEY_DOT = 7.0               # px: dot of a category key
_KEY_ENTRY_GAP = 12.0        # px between two entries of a key
_TIE_ROOM = 34.0             # px right of the importance axes for the tie brackets (annotations=True)
_HL_BELOW = 12.0             # px: highlight segment of the average waterfall, under the step's centre
_PITCH_WATERFALL_HL = 36.0   # px per waterfall row with highlight= (room for the segment)
_PITCH_WATERFALL_HL_COMPACT = 28.0   # the same with compact=True (thinner steps)
_NOTES_LIMIT = _notes.NOTES_MAX_LINES
_TAIL_NOTE = ("The row \"{label}\" is larger than the smallest bar above it only because it adds {r} values; "
              "each of them alone is smaller.")
_PARTS_NOTE = ("Parts: each row's bar is turned so that its value points right, then averaged; the parts add up "
               "to the reliance and can cancel across rows (absolute sizes: es.to_pandas(\"importance\")).")
_TIE_WORDS = "difference includes 0 (interval over rows)"
_GAP_WORDS = ("gap share {g}: the share of the efficiency gap spread to every feature; reliance below it is not "
              "evidence that the model uses the feature")
_SHAP_HINTS = {
    "bar": "es.plot.importance() (reliance, shap's global bar)",
    "bars": "one row: es[i].plot.bars(); several rows: es.plot.compare(rows)",
    "scatter": "es.plot.dependence(feature)",
    "heatmap": "es.plot.interactions()",
    "force": "no force plot; es.to_shap() for shap's",
}


# ------------------------------------------------------------------ rows, labels, levels
def _ids(es: ExplanationSet, rows) -> np.ndarray:
    return _red._row_ids(es, rows)


def _subset(es: ExplanationSet, rows) -> ExplanationSet:
    """The set of the selected rows (its own verdict); the set itself for rows=None."""
    if rows is None:
        return es
    return es[_ids(es, rows)]


def _highlight(es: ExplanationSet, highlight: int | None) -> tuple[int, str] | None:
    """(position, label) of the highlighted row of the whole set, or None."""
    if highlight is None:
        return None
    if isinstance(highlight, (bool, np.bool_)) or not isinstance(highlight, (int, np.integer)):
        raise TypeError("highlight is the integer position of one row (es.index[i] names it)")
    N = len(es)
    if not -N <= int(highlight) < N:
        raise IndexError(f"highlight={int(highlight)} is out of range for {N:,} rows")
    i = int(highlight) % N
    return i, str(es.index[i])


def _floor(x) -> float:
    x = float(x)
    return x if math.isfinite(x) and x > 0 else 0.0


def _level(es: ExplanationSet) -> float:
    """Rounding level of means of values and parts: 100 x the largest floor_G over the rows."""
    f = np.asarray(es.roundoff_floor, dtype=np.float64)
    f = f[np.isfinite(f) & (f > 0)]
    return _LEVEL * (float(f.max()) if f.size else 0.0)


def _z(x: float, level: float) -> float:
    x = float(x)
    return 0.0 if abs(x) < level else x


def _feature_label(es: ExplanationSet, i: int) -> tuple[str, str | None]:
    """(name, value) of a feature row: groups carry '(d columns)' as their muted value."""
    name = str(es.feature_names[i])
    groups = es.groups or {}
    return name, (f"({len(groups[name])} columns)" if name in groups else None)


def _feature_rows(order: np.ndarray, features, es: ExplanationSet) -> list[int]:
    """Players in `order`, restricted to `features` (names or positions) when given."""
    order = [int(i) for i in order]
    if features is None:
        return order
    if isinstance(features, (str, int, np.integer)):
        features = [features]
    keep = {feature_index(f, es.feature_names) for f in features}
    if not keep:
        raise ValueError("features= selects no feature")
    return [i for i in order if i in keep]


def _mean(a) -> float:
    return float(np.mean(np.asarray(a, dtype=np.float64)))


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}" + ("" if n == 1 else "s")


def _upper(s: str) -> str:
    return s[:1].upper() + s[1:]


def _check_kw(kw: dict, accepted: Sequence[str]) -> None:
    for key in kw:
        if key not in accepted:
            raise unknown_keyword_error(key, accepted)


def _axes_list(ax, n: int, what: str) -> list:
    axes = list(ax) if isinstance(ax, (list, tuple, np.ndarray)) else [ax]
    axes = list(np.ravel(np.asarray(axes, dtype=object)))
    if len(axes) != n:
        raise ValueError(f"{what} has {n} panel(s); pass ax= as a sequence of {n} Axes")
    return axes


def _what(es: ExplanationSet) -> str:
    """The output in a title: 'predicted probability' or the output's short words."""
    return "predicted probability" if es.output_kind == "probability" else es.output_words.short


def _reference(es: ExplanationSet) -> str:
    B = int(es.verdict_context.background_rows)
    return "the reference row" if B == 1 else f"the average of {B:,} reference rows"


def _set_text(es: ExplanationSet, rows=None, highlight: int | None = None) -> str:
    """The 80-word text of the set (caption of an annotated figure)."""
    try:
        return es.text(rows=rows, highlight=highlight)
    except (ImportError, ValueError):
        return es.text() if rows is None else _subset(es, rows).text()


# ------------------------------------------------------------------ notes
def _compose_notes(es: ExplanationSet, view: str, *, truncated=(), undrawn=(), extra: Sequence[str] = (),
                   shows: str | None = None, title: str | None = None) -> str:
    """The notes of a global figure: notes.global_notes with the view's own sentences (`extra`, most
    important first) and, for a figure drawn with title=False, its title (notes.header_line). Budget:
    notes._compose (about NOTES_MAX_LINES; full labels never dropped)."""
    return _notes.global_notes(es, view, truncated=truncated, undrawn=undrawn, shows=shows,
                               extras=[p for p in extra if p], title=title)


# what each view shows (the first line of its notes, kept to one line of 100 columns)
_SHOWS = {
    "summary": "the mean |contribution| of each feature beside its contribution in each row",
    "importance": "each feature's mean |contribution|, its parts and a 95% interval over rows",
    "beeswarm": "each feature's contribution in each row, coloured by the feature's value",
    "group_difference": "the difference of two groups' mean contributions, with 95% intervals",
}


def _emit(fig, es: ExplanationSet, view: str, notes: bool, **kw):
    kw.setdefault("shows", _SHOWS.get(view))
    text = _compose_notes(es, view, **kw)
    return _notes.emit(fig, text, notes)


# ------------------------------------------------------------------ layout pieces
@dataclass
class _Row:
    """One row of a view: its label (name in ink, value in muted ink) and gid key."""

    name: str
    value: str | None = None
    key: Any = 0
    muted: bool = False
    weight: str = "normal"


@dataclass
class _Label:
    """A value label for limit fitting: printed `side` of x with `extra_px` more gap."""

    x: float
    text: str
    side: float = 1.0
    weight: str = "normal"
    extra_px: float = 0.0


def _tick_range(width: float, sc: S.Scale) -> range:
    """Tick counts to try for an axes `width` inches wide: from style.tick_count (as style.set_xticks)
    up to TICKS_MAX (about 4 to 6 ticks)."""
    n0 = S.tick_count(width, sc)
    return range(n0, max(n0, S.TICKS_MAX) + 1)


def _covers(ticks: Sequence[float], lo: float, hi: float) -> bool:
    if len(ticks) < 2:
        return False
    eps = 1e-9 * (ticks[1] - ticks[0])
    return ticks[-1] >= hi - eps and ticks[0] <= lo + eps


def _limits(marks: Sequence[float], width: float, sc: S.Scale, labels: Sequence[_Label] = (), *,
            pad_px: float = 4.0, beyond: bool = True,
            ends: Sequence[float] | None = None) -> tuple[tuple[float, float], int | None]:
    """(x-limits, tick count) for an axes `width` inches wide: every mark inside, every value label fits
    (style.fit_xlim), and (beyond=True) round ticks reaching past the largest and the smallest mark
    (every axis has a tick beyond its longest bar; `ends` = the bar ends when not every mark
    counts, e.g. a small part pushing below 0), with the least widening of the limits.
    Pass the tick count to style.set_xticks(n=)."""
    marks = [float(m) for m in marks if m is not None and np.isfinite(m)] or [0.0]
    right = [(lb.x, S.text_width(lb.text, sc.size("value"), lb.weight) + sc.inch(lb.extra_px))
             for lb in labels if lb.side >= 0 and np.isfinite(lb.x)]
    left = [(lb.x, S.text_width(lb.text, sc.size("value"), lb.weight) + sc.inch(lb.extra_px))
            for lb in labels if lb.side < 0 and np.isfinite(lb.x)]
    gap, pad = sc.inch(S.MARK_PX["value_gap"]), sc.inch(pad_px)

    def fit(pts):
        return S.fit_xlim(pts, width, right=right, left=left, gap=gap, pad=pad)

    lim0 = fit(marks)
    if not beyond:
        return lim0, None
    ends = [float(e) for e in ends if np.isfinite(e)] if ends else marks     # what the ticks must reach
    lo_m, hi_m = min(ends), max(ends)
    found = []
    for n in _tick_range(width, sc):
        lim = lim0
        for _ in range(3):
            ticks = S.fitted_ticks(min(lim), max(lim), n, width, sc)[0]
            if len(ticks) < 2 or _covers(ticks, lo_m, hi_m):
                break
            step = ticks[1] - ticks[0]
            add = [math.ceil(hi_m / step - 1e-9) * step, math.floor(lo_m / step + 1e-9) * step]
            lim = fit(marks + add)
        ticks = S.fitted_ticks(min(lim), max(lim), n, width, sc)[0]     # the ticks set_xticks(n=) draws
        if not _covers(ticks, lo_m, hi_m):
            continue
        found.append(((lim[1] - lim[0]) / max(lim0[1] - lim0[0], 1e-300), lim, n))
    if not found:
        return lim0, None
    least = min(c for c, _, _ in found)
    _, lim, n = next(f for f in found if f[0] <= least + 0.12)     # fewest ticks within 12 % of the least widening
    return lim, n


def _settle(fig) -> None:
    if fig.get_layout_engine() is not None:
        fig.draw_without_rendering()


def _fit_caller(P: S.Panel, marks, labels, *, view: str, pad_px: float = 4.0, beyond: bool = True,
                ends=None) -> tuple:
    """On a caller's axes: settle its layout, fit the limits to the axes width, set the ticks; repeated
    until the width is stable (tick labels can move it)."""
    width = None
    lim = P.ax.get_xlim()
    for _ in range(4):
        _settle(P.fig)
        w = P.size()[0]
        if width is not None and abs(w - width) < 1e-3:
            break
        width = w
        lim, n = _limits(marks, w, P.scale, labels, pad_px=pad_px, beyond=beyond, ends=ends)
        P.ax.set_xlim(*lim)
        S.set_xticks(P, n=n, view=view)
    return lim


def _header(frame, x: float, y: float, width: float, title: str | None, subtitle: str | None, legend: Sequence,
            view: str, *, draw: bool = True) -> float:
    """Title, subtitle and the legend row; returns the y below. `title` None (title=False): the legend
    row alone, at y."""
    sc = frame.scale
    if title is None:
        return S.legend_row(frame, x, y, width, list(legend), view=view, draw=draw) if legend else y
    y = S.title_block(frame, x, y, width, title, subtitle, view=view, draw=draw)
    if legend:
        y += sc.space(12)
        y = S.legend_row(frame, x, y, width, list(legend), view=view, draw=draw)
    return y


def _annotated(frame, x: float, y: float, width: float, paragraphs: Sequence[str], es: ExplanationSet,
               view: str) -> float:
    """annotations=True: the caption (the global text and the view's sentences) and the verdict card."""
    sc = frame.scale
    y = S.caption_block(frame, x, y, width, [p for p in paragraphs if p], view=view)
    y += sc.space(12)
    warned = int(es.verdict.n_warned) > 0
    return S.verdict_card(frame, x, y, width, es.verdict.headline, None, warning=warned, view=view)


def _bottom_frame(ax, t: S.Tokens, sc: S.Scale) -> S.Frame:
    """A Frame anchored at the bottom-left corner of a caller's axes (y downwards from there)."""
    tr = optional_import("matplotlib.transforms", "plot")
    fig = ax.figure
    transform = tr.Affine2D().scale(1.0, -1.0) + fig.dpi_scale_trans + tr.ScaledTranslation(0.0, 0.0, ax.transAxes)
    return S.Frame(fig, transform, t, sc, host=ax)


def _side_x(P: S.Panel, px: float) -> float:
    """Axes-fraction x of a point `px` display px right of the axes' right edge."""
    return 1.0 + P.scale.inch(px) / max(P.size()[0], 1e-6)


@dataclass
class _Plan:
    """A one-panel view of rows: what the generic composer (_compose_single) draws."""

    view: str
    title: str | None                        # None: title=False (not drawn, its space given back)
    subtitle: str | None
    legend: list
    rows: list[_Row]
    marks: list[float]
    labels: list[_Label]
    draw: Callable[[S.Panel], list]          # draws the marks, returns the undrawn parts (row index, kind)
    axis: str
    pitch: float = S.ROW_PX["plain"]
    centre: float = 0.5                      # row fraction of the marks' centre (and of the labels)
    top_pad: float = 0.0                     # rows of room above the first row
    cue: tuple[str, str] | None = None
    side: Callable[[S.Panel, float], Any] | None = None    # draws right of the axes (keys, ties)
    side_width: Callable[[S.Scale], float] | None = None   # inches it needs
    ends: list[float] | None = None          # bar ends the ticks must reach (default: every mark)
    adapt: Callable[[float], None] | None = None   # caller's axes: told the row height (px) before drawing
    captions: list[str] = field(default_factory=list)
    width: float = S.WIDTH
    pad_px: float = 4.0
    label_share: float = 0.36
    compact: bool = False                    # compact=True: compact spaces (the view sets pitch and marks)


_PLOT_MIN_IN = 1.2           # width=: the plot keeps at least this many inches; labels are cut to make room
_LABEL_MIN_IN = 0.6          # width=: the label budget never goes below this


def _given_canvas(width: float, t: S.Tokens, compact: bool = False) -> S.Canvas:
    """The Canvas of a view drawn at a given width: the type of the default width (Scale.fixed);
    compact=True: a compact Scale (Scale.row, mark, space)."""
    return S.Canvas(width, t, scale=dataclasses.replace(S.Scale.fixed(), compact=bool(compact)))


def _canvas(width: float, t: S.Tokens, compact: bool = False) -> S.Canvas:
    """The Canvas of a view at its default width (compact=True: a compact Scale)."""
    return S.Canvas(width, t, scale=S.Scale(width, compact=True) if compact else None)


def _scale_of(width: float | None, compact: bool) -> S.Scale:
    """The Scale a view's Canvas will have (before it exists), for pitch and marks."""
    if width is not None:
        return dataclasses.replace(S.Scale.fixed(), compact=bool(compact))
    return S.Scale(compact=bool(compact))


def _given_label_budget(width: float, share: float, other: float, sc: S.Scale) -> float:
    """Label budget of a view drawn at a given width: `share` of it unless the `other` inches beside the
    labels (keys, brackets) and a plot of _PLOT_MIN_IN need more of it; at least _LABEL_MIN_IN."""
    room = width - 2 * S.MARGIN - sc.inch(S.MARK_PX["label_gap"]) - other - _PLOT_MIN_IN
    return max(min(share * width, room), _LABEL_MIN_IN)


def _compose_single(plan: _Plan, es: ExplanationSet, *, ax, theme: Theme, xlim, annotations: bool,
                    width: float | None = None):
    """Figure of one row panel (owned Canvas, or the caller's axes). Returns (fig, fitted labels, undrawn).
    `width` (inches, width=): a figure of that width with the type of the default width."""
    t = S.tokens(theme)
    rows, view = plan.rows, plan.view
    n = len(rows)
    if ax is None:
        cv = _canvas(plan.width, t, plan.compact) if width is None else _given_canvas(width, t, plan.compact)
        sc = cv.scale
        x0, cw = cv.margin, cv.content_width
        side_w = plan.side_width(sc) if plan.side_width else 0.0
        budget = (plan.label_share * cv.width if width is None
                  else _given_label_budget(width, plan.label_share, side_w, sc))
        fit = S.fit_row_labels([(r.name, r.value) for r in rows], budget, scale=sc)
        label_col = max(S.label_width(sc, nm, v, weight=r.weight) for (nm, v), r in zip(fit.labels, rows))
        ax_left = x0 + label_col + sc.inch(S.MARK_PX["label_gap"])
        ax_w = cv.width - cv.margin - ax_left - side_w
        y = _header(cv, x0, cv.margin, cw, plan.title, plan.subtitle, plan.legend, view)
        y += sc.space(S._SPACE_PX["after_legend"] + (S._SPACE_PX["cue"] if plan.cue else 0.0))
        h = sc.inch((n + plan.top_pad) * plan.pitch)
        lim, nt = ((tuple(xlim), None) if xlim is not None
                   else _limits(plan.marks, ax_w, sc, plan.labels, pad_px=plan.pad_px, ends=plan.ends))
        P = cv.panel(ax_left, y, ax_w, h, xlim=lim, ylim=(n, -plan.top_pad))
        S.set_xticks(P, n=nt, view=view)
        if plan.cue:
            S.direction_cue(P, *plan.cue, room_left=label_col, view=view)
        undrawn = plan.draw(P)
        for k, (r, (nm, v)) in enumerate(zip(rows, fit.labels)):
            S.row_label(P, k + plan.centre, nm, v, muted=r.muted, weight=r.weight, view=view, key=r.key)
        if plan.side:
            plan.side(P, side_w)
        y += h + S.axis_space(sc)
        S.axis_title(P, plan.axis, view=view)
        if annotations:
            y = _annotated(cv, x0, y, cw, plan.captions, es, view)
        fig = cv.close(y)
    else:
        fig = ax.figure
        sc = S.Scale.of(fig)
        S.style_axes(ax, t, sc)
        P = S.Panel(ax, t, sc)
        ax.set_ylim(n, -plan.top_pad)
        fit = S.fit_row_labels([(r.name, r.value) for r in rows], 0.75 * plan.label_share * fig.get_figwidth(),
                               scale=sc)
        for k, (r, (nm, v)) in enumerate(zip(rows, fit.labels)):
            S.row_label(P, k + plan.centre, nm, v, muted=r.muted, weight=r.weight, view=view, key=r.key)
        S.axis_title(P, plan.axis, view=view)
        fr = S.Frame.on_axes(ax, t, sc)
        top = _header(fr, 0.0, 0.0, P.size()[0], plan.title, plan.subtitle, plan.legend, view, draw=False)
        top += sc.inch(S._SPACE_PX["after_legend"] + (S._SPACE_PX["cue"] if plan.cue else 0.0))
        row_px = _caller_row_px(P, top, n + plan.top_pad)
        if plan.adapt:
            plan.adapt(row_px)
        side_w = plan.side_width(sc) if plan.side_width else 0.0
        if plan.side:
            plan.side(P, side_w, _key_max_lines(row_px, sc))
        below = sc.inch(S._SPACE_PX["after_legend"] + (S._SPACE_PX["cue"] if plan.cue else 0.0))
        # redrawn at the settled width; views side by side in one row reserve one header height
        S.caller_header(ax, lambda: _header(fr, 0.0, 0.0, P.size()[0], plan.title, plan.subtitle, plan.legend, view,
                                            draw=False) + below,
                        lambda top: _header(fr, 0.0, -top, P.size()[0], plan.title, plan.subtitle, plan.legend, view))
        w = P.size()[0]
        if annotations:
            _annotated(_bottom_frame(ax, t, sc), 0.0, S.axis_space(sc) + sc.inch(4), w, plan.captions, es, view)
        if xlim is not None:
            ax.set_xlim(*xlim)
            S.set_xticks(P, view=view)
        else:
            _fit_caller(P, plan.marks, plan.labels, view=view, pad_px=plan.pad_px, ends=plan.ends)
        if plan.cue:
            S.direction_cue(P, *plan.cue, view=view)
        undrawn = plan.draw(P)
        S.refresh_caller_headers(fig)
    return fig, fit, undrawn


def _caller_row_px(P: S.Panel, header: float, rows: float) -> float:
    """Estimated display px per row of a caller's axes once its layout has made room for the header
    (inches) above it (the layout settled with the labels and axis title; a cautious 90 %)."""
    _settle(P.fig)
    h = P.size()[1] - header
    return max(0.9 * h / max(rows, 1.0) / P.scale.inch(1.0), 4.0)


def _key_max_lines(row_px: float, sc: S.Scale) -> int:
    return max(1, int((row_px - 2.0) // _key_line_px(sc)))


def _undrawn_named(undrawn, fit: S.FittedLabels) -> list[tuple[str, str]]:
    """(label, kind) for the notes from (row index, kind) pairs."""
    out = []
    for k, kind in undrawn:
        nm, v = fit.labels[k]
        out.append((nm if v is None else f"{nm} = {v}", kind))
    return out


# ------------------------------------------------------------------ importance
def _importance_rows(es: ExplanationSet, imp, max_display: int, features) -> tuple[list[int], list[int]]:
    feats = _feature_rows(imp.order, features, es)
    k = max(1, int(max_display))
    return feats[:k], feats[k:]


def _importance_data(es: ExplanationSet, *, rows, ci, split, max_display, features):
    sub = _subset(es, rows)
    imp = _red.importance(sub, ci=ci)
    has_split = bool(split) and imp.alone is not None
    shown, rest = _importance_rows(es, imp, max_display, features)
    return sub, imp, has_split, shown, rest


def _gap_line_shown(es: ExplanationSet) -> bool:
    g = np.abs(np.asarray(es.efficiency_gap, dtype=np.float64))
    f = np.asarray(es.roundoff_floor, dtype=np.float64)
    f = np.where(np.isfinite(f), f, 0.0)
    return bool(np.any(g > f))


def _tie_pairs(imp, shown: list[int]) -> list[tuple[int, int, int]]:
    """(row y, a, b) for each shown row tied with the next shown row, which is the next feature in
    importance order (its paired difference has an interval containing 0)."""
    if imp.tied_with_next is None:
        return []
    pos = {int(p): k for k, p in enumerate(imp.order)}
    out = []
    for y in range(len(shown) - 1):
        a, b = shown[y], shown[y + 1]
        if imp.tied_with_next[a] and pos[b] == pos[a] + 1:
            out.append((y, int(a), int(b)))
    return out


def _rest_text(imp, shown, rest) -> str:
    big, last = float(imp.reliance[rest[0]]), float(imp.reliance[shown[-1]])
    d = 2
    while d < 6 and fmt_sig(big, d) == fmt_sig(last, d) and big != last:
        d += 1                       # "largest 0.17, all below 0.17" read as a contradiction
    return f"largest {fmt_sig(big, d)}, all below {fmt_sig(last, d)}"


class _ImportanceMarks:
    """The importance marks of a set: slate net bars of reliance with the three parts in slate tints,
    whiskers, value labels, the highlighted row, the rest row and (annotations=True) ties and the gap
    share line. Used by importance() and summary()."""

    def __init__(self, es, sub, imp, shown, rest, *, has_split, hl, annotations, view="importance",
                 scale: S.Scale | None = None):
        self.es, self.sub, self.imp, self.shown, self.rest = es, sub, imp, shown, rest
        self.has_split, self.hl, self.annotations, self.view = has_split, hl, annotations, view
        self.level = _level(sub)
        sc = scale or S.Scale()                 # a compact Scale (compact=True): compact rows and marks
        self.pitch = sc.row("split") if has_split else sc.row("plain")
        self.thick = sc.mark("net")
        geo = S.split_offsets(self.thick, compact=sc.compact) if sc.compact else S.split_offsets()
        self.centre = (geo["above"] + 2.0) / self.pitch if has_split else 0.5
        self.ties = _tie_pairs(imp, shown) if annotations else []
        self.gap = annotations and _gap_line_shown(sub)
        self.hl_x = ([abs(float(es.values[hl[0], i])) for i in shown] if hl is not None else None)

    def compact(self, row_px: float) -> None:
        """A caller's axes with rows too low for the three lanes: net bars only, thinner if need be
        (the parts stay in the notes and to_pandas)."""
        below = S.split_offsets()["below"]
        if self.has_split and row_px < 2 * below + 6.0:
            self.has_split = False
        self.thick = float(min(S.MARK_PX["net"], max(3.0, 0.45 * row_px)))

    def net(self, i: int) -> float:
        return _z(self.imp.reliance[i], self.level)

    def parts(self, i: int):
        if not self.has_split:
            return None
        return tuple(float(v[i]) for v in (self.imp.alone, self.imp.pairs, self.imp.larger_groups))

    def interval(self, i: int):
        if self.imp.ci_low is None:
            return None
        return float(self.imp.ci_low[i]), float(self.imp.ci_high[i])

    def rows(self) -> list[_Row]:
        out = [_Row(*_feature_label(self.es, i), key=int(i)) for i in self.shown]
        if self.rest:
            out.append(_Row(f"{_plural(len(self.rest), 'other feature')}", key="rest", muted=True))
        return out

    def marks(self) -> list[float]:
        pts = [0.0]
        for k, i in enumerate(self.shown):
            net = self.net(i)
            pts.append(net)
            p = self.parts(i)
            if p is not None:
                pts += list(np.cumsum(S._chain_parts(net, [0.0 if abs(v) <= self.level else v for v in p])))
            iv = self.interval(i)
            if iv is not None:
                pts += list(iv)
            if self.hl_x is not None:
                pts.append(self.hl_x[k])
        if self.gap:
            pts.append(self.imp.gap_share)
        return pts

    def ends(self) -> list[float]:
        """The net bars and whiskers (a part pushing below 0 needs no tick of its own)."""
        return [0.0] + [self.end(k, i) for k, i in enumerate(self.shown)]

    def end(self, k: int, i: int) -> float:
        iv = self.interval(i)
        return max(self.net(i), iv[1] if iv is not None else 0.0)

    def labels(self) -> list[_Label]:
        out = []
        for k, i in enumerate(self.shown):
            text = fmt_sig(self.net(i), 2)
            out.append(_Label(self.end(k, i), text, 1.0, "semibold"))
            if self.hl_x is not None:
                out.append(_Label(self.hl_x[k], text, 1.0, "semibold", extra_px=7.0))
        if self.rest:
            out.append(_Label(0.0, _rest_text(self.imp, self.shown, self.rest), 1.0, "normal"))
        return out

    def draw(self, P: S.Panel) -> list:
        undrawn = []
        view = self.view
        ys = []
        for k, i in enumerate(self.shown):
            yc = k + self.centre
            ys.append(yc)
            ch = S.bar_row(P, yc, self.net(i), self.parts(i), thick_px=self.thick, palette="slate",
                           interval=self.interval(i),
                           label=False, signed=False, rounding=self.level, view=view, key=int(i))
            undrawn += [(k, kind) for kind in ch.small]
            x = self.end(k, i)
            if self.hl_x is not None:
                x = max(x, self.hl_x[k] + P.dx(7.0))
            S.value_label(P, x, yc, fmt_sig(self.net(i), 2), side=1.0, weight="semibold", view=view,
                          gid_role="net", key=(int(i), "value"))
        if self.rest:
            P.annotate(_rest_text(self.imp, self.shown, self.rest), (0.0, len(self.shown) + self.centre),
                       offset=(S.MARK_PX["value_gap"], 0.0), role="small", ink="muted", va="center", view=view,
                       gid_role="tail", key="rest").set_in_layout(False)
        if self.gap:
            t = P.tokens
            ln = P.ax.axvline(self.imp.gap_share, color=t.muted, linewidth=P.scale.pt(1.1), linestyle=(0, (1, 1.6)),
                              zorder=1.6)
            S._tag(ln, view, "gap_line", "gap_share")
        if self.hl_x is not None:
            S.highlight_marks(P, self.hl_x, ys, view=view, key="points")
        return undrawn

    def tie_width(self, sc: S.Scale) -> float:
        return sc.inch(_TIE_ROOM) if self.ties else 0.0

    def draw_ties(self, P: S.Panel, width: float = 0.0, max_lines: int | None = None) -> None:
        """The tie brackets right of the axes: a hairline bracket joining the two rows and '≈'."""
        if not self.ties:
            return
        tr = optional_import("matplotlib.transforms", "plot")
        lines = optional_import("matplotlib.lines", "plot")
        t, sc, ax = P.tokens, P.scale, P.ax
        xform = tr.blended_transform_factory(ax.transAxes, ax.transData)
        x_arm, x_bar = _side_x(P, 7.0), _side_x(P, 12.0)
        for y, a, b in self.ties:
            y0, y1 = y + self.centre, y + 1 + self.centre
            ln = lines.Line2D([x_arm, x_bar, x_bar, x_arm], [y0, y0, y1, y1], transform=xform, color=t.ink2,
                              linewidth=sc.pt(1.0), clip_on=False, solid_joinstyle="miter")
            ax.add_line(ln)
            S._tag(ln, self.view, "tie", (a, b))
            P.annotate("≈", (1.0, 0.5 * (y0 + y1)), xycoords=("axes fraction", "data"), offset=(16.0, 0.0),
                       role="label", ink="ink2", ha="left", va="center", view=self.view, gid_role="tie",
                       key=(a, b, "mark"))

    def legend(self, annotations: bool) -> list:
        g = self.imp.guarantees
        sub = (lambda k: g.get(k)) if annotations else (lambda k: None)
        out = [S.LegendEntry("slate", "mean |contribution|", sub("reliance"))]
        if self.has_split:
            out += [S.LegendEntry("slate_alone", "on its own", sub("alone")),
                    S.LegendEntry("slate_pairs", "+ in pairs", sub("pairs")),
                    S.LegendEntry("slate_higher", "+ in groups of 3+", sub("larger_groups"))]
        if self.imp.ci_low is not None:
            out.append(S.LegendEntry("whisker", "95% interval over rows", G_ROWS if annotations else None))
        if self.ties:
            out.append(S.LegendEntry(("text", "≈", "ink2"), _TIE_WORDS))
        if self.gap:
            out.append(S.LegendEntry("dotted", f"gap share {fmt_sig(self.imp.gap_share, 2)}"))
        if self.hl is not None:
            out.append(S.LegendEntry("ring", f"row {self.hl[1]}: its |contribution|"))
        return out

    def note_lines(self, ci) -> list[str]:
        out = []
        imp = self.imp
        if imp.n_warned:
            out.append(f"{imp.n_warned:,} warned rows included in the means.")
        if ci is not None and imp.ci_low is None:
            out.append(_upper(_red.NO_INTERVAL_FOOTER) + ".")
        ties = _tie_pairs(imp, self.shown)
        if ties:
            names = self.es.feature_names
            chains: list[list[int]] = []
            for y, a, b in ties:            # consecutive ties form one chain: a ≈ b ≈ c
                if chains and chains[-1][-1] == a:
                    chains[-1].append(b)
                else:
                    chains.append([a, b])
            folded = _notes._fold("Tied (the difference's interval over rows includes 0): ",
                                  [" ≈ ".join(names[i] for i in c) for c in chains], 2)
            out.append(" ".join(ln.strip() for ln in folded))
        if _gap_line_shown(self.sub):
            out.append(_upper(_GAP_WORDS.format(g=fmt_sig(imp.gap_share, 2))) + ".")
        if self.has_split:
            out.append(_PARTS_NOTE)
        return out


def importance(es: ExplanationSet, *, max_display: int = 20, split: bool = True, ci: float | None = 0.95,
               rows=None, features: Sequence[int | str] | None = None, highlight: int | None = None, ax=None,
               width: float | None = None, compact: bool = False, title: bool = True,
               xlim: tuple[float, float] | None = None, theme: Theme = "auto", show: bool = False,
               annotations: bool = False, notes: bool = True):
    """Reliance per feature as slate bars with the three parts, intervals over rows.

    Bar length: reliance R_i = mean_r |phi_ri| (how much the output moves with the feature; not
    importance for accuracy), with the values' guarantee. The parts are signed averages after
    turning each row's bar so that its value points right; they add up to the total, can be
    negative, and can cancel across rows. The absolute sizes are in to_pandas('importance').
    Neither describes whether the guarantee holds. The whisker is a bootstrap interval over rows
    (another sample of rows from the same population; not estimation error). Ties (neighbours whose
    paired difference in reliance has an interval containing 0; overlapping whiskers are not the
    criterion) are listed in the notes and drawn as '≈' brackets with annotations=True, as is the gap
    share line (reliance below it is not evidence that the model uses the feature).
    """
    width = S.check_width(width, "importance", ax)
    compact = S._check_compact(compact, ax)
    t = S.tokens(theme)
    hl = _highlight(es, highlight)
    sub, imp, has_split, shown, rest = _importance_data(es, rows=rows, ci=ci, split=split, max_display=max_display,
                                                        features=features)
    M = _ImportanceMarks(es, sub, imp, shown, rest, has_split=has_split, hl=hl, annotations=annotations,
                         scale=_scale_of(width, compact))
    names = [es.feature_names[i] for i in shown]
    lead = names[0] if len(names) == 1 else f"{names[0]} and {names[1]}"
    verb = "moves" if len(names) == 1 else "move"
    head = f"Over {len(sub):,} rows, {lead} {verb} the {_what(es)} most"
    plan = _Plan(
        view="importance", compact=compact,
        title=head if title else None,
        subtitle=(f"Mean absolute contribution of each feature to the {es.output_label}, away from "
                  f"{_reference(es)}" + (", with its three parts" if has_split else "")),
        legend=M.legend(annotations), rows=M.rows(), marks=M.marks(), labels=M.labels(), draw=M.draw,
        ends=M.ends(),
        axis=f"Mean |contribution| ({es.output_words.short})", pitch=M.pitch, centre=M.centre,
        side=M.draw_ties, side_width=M.tie_width, captions=[_set_text(es, rows, highlight)] + M.note_lines(ci)[:2])
    if ax is not None:              # rows of unknown height: centred marks, lanes only when they fit
        M.centre = plan.centre = 0.5

        def adapt(row_px: float) -> None:
            M.compact(row_px)
            plan.legend = M.legend(annotations)
        plan.adapt = adapt
    with S.rc(t.name):
        fig, fit, undrawn = _compose_single(plan, sub, ax=ax, theme=t, xlim=xlim, annotations=annotations,
                                            width=width)
    _emit(fig, sub, "importance", notes, truncated=fit.shortened, undrawn=_undrawn_named(undrawn, fit),
          extra=M.note_lines(ci), title=None if title else _notes.header_line(head, plan.subtitle))
    return S.finish(fig, show=show)


# ------------------------------------------------------------------ beeswarm
@dataclass
class _SwarmRow:
    i: int
    order: np.ndarray            # colour value used to order the dots inside a bin
    rgba: np.ndarray             # (N, 4)
    fc: Any
    n_missing: int
    entries: list                # category key: (colour, text, cuttable)


def _swarm_row(sub: ExplanationSet, i: int, t: S.Tokens) -> _SwarmRow:
    mpl_colors = optional_import("matplotlib.colors", "plot")
    fc = _red.feature_colours(sub, i, max_categories=len(t.categories))
    N = len(sub)
    other = np.array(mpl_colors.to_rgba(t.other))
    if fc.kind == "numeric":
        rank = np.asarray(fc.rank, dtype=np.float64)
        missing = ~np.isfinite(rank)
        rgba = S.teal_cmap(t)(np.where(missing, 0.0, rank))
        rgba[missing] = other
        return _SwarmRow(i, rank, rgba, fc, int(missing.sum()), [])
    if fc.kind == "categorical":
        codes = np.asarray(fc.codes)
        palette = np.array([mpl_colors.to_rgba(c) for c in (*t.categories[:len(fc.categories)], t.other)])
        rgba = palette[np.where(codes >= 0, codes, len(fc.categories))]
        n_missing = int(np.count_nonzero(codes == -1))
        value = np.where(codes >= 0, codes, len(fc.categories)).astype(np.float64)
        entries = [(t.categories[k], str(c), True) for k, c in enumerate(fc.categories)]
        if fc.n_other and n_missing:
            entries.append((t.other, f"other ({fc.n_other}) or missing", False))
        elif fc.n_other:
            entries.append((t.other, f"other ({fc.n_other})", False))
        elif n_missing:
            entries.append((t.other, "missing", False))
        return _SwarmRow(i, value, rgba, fc, n_missing, entries)
    return _SwarmRow(i, np.zeros(N), np.tile(other, (N, 1)), fc, 0, [(t.other, "group: no single value", False)])


def _key_line_px(sc: S.Scale) -> float:
    """Display px of one line of a category key (more when the small size is raised to Scale.floor)."""
    px = S.TYPE_PX["small"]
    if sc.size("small") > sc.pt(px):
        px = sc.size("small") / sc.pt(1.0)
    return px * 1.28


def _key_lines(texts: Sequence[str], width: float, max_lines: int, sc: S.Scale) -> list[list[int]] | None:
    """Entries of a category key wrapped into at most max_lines balanced lines no wider than `width`
    inches and without an orphan last entry; None when they do not fit."""
    size = sc.size("small")
    ws = [sc.inch(_KEY_DOT + 4) + S.text_width(s, size) for s in texts]
    gap = sc.inch(_KEY_ENTRY_GAP)
    if not ws or max(ws) > width:
        return None
    lines = S._balanced_items(ws, gap, width)
    if len(lines) > 1 and len(lines[-1]) == 1 and len(lines[-2]) > 1:      # no orphan: one more entry down
        moved = [lines[-2][-1], *lines[-1]]
        if sum(ws[i] for i in moved) + gap * (len(moved) - 1) <= width:
            lines[-2:] = [lines[-2][:-1], moved]
    if len(lines) > max_lines or (len(lines) > 1 and len(lines[-1]) == 1):
        return None
    return lines


def _key_fit(entries, width: float, max_lines: int, sc: S.Scale):
    """(texts, lines) of a key that fits `width` x max_lines: the full category names when they fit,
    else every name cut (middle ellipsis) to the longest length that fits."""
    full = [e[1] for e in entries]
    lines = _key_lines(full, width, max_lines, sc)
    if lines is not None:
        return full, lines
    size = sc.size("small")
    lo, hi = sc.inch(18), max(S.text_width(s, size) for s in full)
    best = None
    for _ in range(18):
        cap = 0.5 * (lo + hi)
        texts = [S._cut_middle(s, cap, size, head_share=0.7) if e[2] else s for s, e in zip(full, entries)]
        got = _key_lines(texts, width, max_lines, sc)
        if got is not None:
            best, lo = (texts, got), cap
        else:
            hi = cap
    if best is not None:
        return best
    texts = [S._cut_middle(s, sc.inch(18), size, head_share=0.7) if e[2] else s for s, e in zip(full, entries)]
    ws = [sc.inch(_KEY_DOT + 4) + S.text_width(s, size) for s in texts]
    lines = S._wrap_widths(ws, sc.inch(_KEY_ENTRY_GAP), max(width, max(ws)))
    return texts, lines[:max(1, max_lines)]     # a cramped caller's axes: the key keeps what fits


def _key_natural(entries, max_lines: int, sc: S.Scale) -> float:
    """Narrowest width (inches) at which the full names fit in max_lines lines without an orphan."""
    if not entries:
        return 0.0
    size = sc.size("small")
    ws = [sc.inch(_KEY_DOT + 4) + S.text_width(e[1], size) for e in entries]
    lo, hi = max(ws), sum(ws) + sc.inch(_KEY_ENTRY_GAP) * len(ws)
    if _key_lines([e[1] for e in entries], lo, max_lines, sc) is not None:
        return lo
    if _key_lines([e[1] for e in entries], hi, max_lines, sc) is None:
        return hi
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        if _key_lines([e[1] for e in entries], mid, max_lines, sc) is None:
            lo = mid
        else:
            hi = mid
    return hi


def _draw_key(P: S.Panel, yc: float, entries, width: float, max_lines: int, *, view: str, key: int) -> list:
    """The category key of one swarm row right of the axes, vertically centred on the row: a dot in the
    category colour and the name in secondary ink. Returns the (short, full) names that were cut."""
    tr = optional_import("matplotlib.transforms", "plot")
    lines_mod = optional_import("matplotlib.lines", "plot")
    sc, ax = P.scale, P.ax
    texts, lines = _key_fit(entries, width, max_lines, sc)
    size = sc.size("small")
    lp = _key_line_px(sc)
    xform = tr.blended_transform_factory(ax.transAxes, ax.transData)
    for j, line in enumerate(lines):
        dy = ((len(lines) - 1) / 2.0 - j) * lp
        x = _KEY_GAP
        for idx in line:
            colour = entries[idx][0]
            off = tr.ScaledTranslation(sc.inch(x + _KEY_DOT / 2), sc.inch(dy), P.fig.dpi_scale_trans)
            m = lines_mod.Line2D([1.0], [yc], transform=xform + off, linestyle="none", marker="o",
                                 markersize=sc.pt(_KEY_DOT), markerfacecolor=colour, markeredgewidth=0.0,
                                 clip_on=False)
            ax.add_line(m)
            S._tag(m, view, "key", (key, idx, "dot"))
            P.annotate(texts[idx], (1.0, yc), xycoords=("axes fraction", "data"), offset=(x + _KEY_DOT + 4, dy),
                       role="small", ink="ink2", ha="left", va="center", view=view, gid_role="key", key=(key, idx))
            x += (_KEY_DOT + 4) + S.text_width(texts[idx], size) / sc.inch(1) + _KEY_ENTRY_GAP
    return [(f"{s}", f"{e[1]}") for s, e in zip(texts, entries) if s != e[1]]


class _SwarmMarks:
    """The beeswarm marks of a set: one row of dots per feature at its values, coloured by the feature
    value (teal ramp, categories, 'other' grey), category keys right of the axes, the highlighted row.
    Used by beeswarm() and summary()."""

    def __init__(self, es, sub, shown, rest, t, *, hl, view="beeswarm", pitch=_SWARM_PITCH, centre=0.5,
                 half_px=_SWARM_HALF, scale: S.Scale | None = None):
        self.es, self.sub, self.shown, self.rest, self.t, self.hl, self.view = es, sub, shown, rest, t, hl, view
        self.pitch, self.centre, self.half = pitch, centre, half_px / pitch
        self.layout = [_swarm_row(sub, i, t) for i in shown]
        self.V = np.asarray(sub.values, dtype=np.float64)
        self.hl_x = [float(es.values[hl[0], i]) for i in shown] if hl is not None else None
        self.cut: list[tuple[str, str]] = []
        self.max_lines = max(1, int((pitch - 2.0) // _key_line_px(scale or S.Scale())))

    @property
    def top_pad(self) -> float:
        return max(0.0, self.half - self.centre + 0.05)

    @property
    def has_keys(self) -> bool:
        return any(r.entries for r in self.layout)

    def rows(self) -> list[_Row]:
        out = [_Row(*_feature_label(self.es, i), key=int(i)) for i in self.shown]
        if self.rest:
            out.append(_Row(_plural(len(self.rest), "other feature"), key="rest", muted=True))
        return out

    def marks(self) -> list[float]:
        v = self.V[:, self.shown].ravel()
        pts = [0.0] + [float(x) for x in v[np.isfinite(v)]]
        if self.hl_x is not None:
            pts += self.hl_x
        return [min(pts), max(pts)]

    def ends(self) -> list[float]:
        """What the round ticks must reach (_limits): 0 and the dot farthest from 0. The short side of a
        swarm only needs to fit, so a lopsided swarm is not squeezed into half the axes (e.g. −2.6…7.3 is
        not drawn on −5…10)."""
        m = self.marks()
        return [0.0, max(m, key=abs)]

    def key_width(self, sc: S.Scale, cap: float) -> float:
        if not self.has_keys:
            return 0.0
        nat = max(_key_natural(r.entries, self.max_lines, sc) for r in self.layout if r.entries)
        return sc.inch(_KEY_GAP) + min(nat, cap)

    def _dense(self, x: np.ndarray, P: S.Panel) -> bool:
        """More dots in the fullest column of the row than fit twice over in its height."""
        x = x[np.isfinite(x)]
        if x.size < 2:
            return False
        d_px = math.sqrt(S.dot_style(P.scale, len(self.sub), P.tokens)["s"]) / P.scale.pt(1.0)
        col_px = P.dx(d_px)
        counts = np.bincount(np.floor((x - x.min()) / max(col_px, 1e-300)).astype(np.int64))
        return float(counts.max()) * d_px > 4.0 * self.half * self.pitch

    def draw(self, P: S.Panel) -> list:
        ds = S.dot_style(P.scale, len(self.sub), P.tokens)
        ys = []
        for k, r in enumerate(self.layout):
            yc = k + self.centre
            ys.append(yc)
            x = self.V[:, r.i]
            off = S.beeswarm_offsets(x, r.order, half_height=self.half)
            o = np.argsort(-np.abs(off), kind="stable")          # dots near the centre on top
            kw = dict(ds)
            if self._dense(x, P):           # stacked rings read as stripes: no ring in a dense swarm
                kw["linewidths"] = 0.0
            coll = P.ax.scatter(x[o], yc + off[o], c=r.rgba[o], zorder=3, clip_on=False, **kw)
            S._tag(coll, self.view, "point", int(r.i))
        if self.rest:
            P.annotate("not shown", (0.0, len(self.shown) + self.centre), xycoords=("axes fraction", "data"),
                       offset=(4.0, 0.0),
                       role="small", ink="muted", va="center", view=self.view, gid_role="tail",
                       key="rest").set_in_layout(False)
        if self.hl_x is not None:
            S.highlight_marks(P, self.hl_x, ys, view=self.view, key="points")
        return []

    def draw_keys(self, P: S.Panel, width: float, max_lines: int | None = None) -> None:
        if not self.has_keys:
            return
        w = width - P.scale.inch(_KEY_GAP)
        for k, r in enumerate(self.layout):
            if r.entries:
                self.cut += _draw_key(P, k + self.centre, r.entries, w, max_lines or self.max_lines, view=self.view,
                                      key=int(r.i))

    def legend(self, annotations: bool) -> list:
        t = self.t
        out = []
        if any(r.fc.kind == "numeric" for r in self.layout):
            out.append(S.LegendEntry("ramp", "feature value"))
        if any(r.fc.kind == "numeric" and r.n_missing for r in self.layout):
            out.append(S.LegendEntry(("dot", t.other), "missing value"))
        if annotations:
            out.append(S.LegendEntry(("dot", t.teal[2]), "one dot per row", self.sub.guarantees.get("values")))
        if self.hl is not None:
            out.append(S.LegendEntry("ring", f"row {self.hl[1]}"))
        return out


def beeswarm(es: ExplanationSet, *, max_display: int = 20, rows=None,
             features: Sequence[int | str] | None = None, highlight: int | None = None, ax=None,
             width: float | None = None, title: bool = True, xlim: tuple[float, float] | None = None,
             theme: Theme = "auto", show: bool = False, annotations: bool = False, notes: bool = True):
    """One dot per row and feature at its value, coloured by the feature value.

    Numeric features: rank within the feature on the teal ramp (missing values in the 'other' grey);
    categorical features: the 5 most frequent categories in their own colours, ordered by mean value,
    listed at the right of the row (the rest, and missing values, in the 'other' grey); groups grey.
    Rows in importance order. No direction cue: the dots are coloured by the feature value."""
    given = S.check_width(width, "beeswarm", ax)
    t = S.tokens(theme)
    hl = _highlight(es, highlight)
    sub = _subset(es, rows)
    imp = _red.importance(sub, ci=None)
    shown, rest = _importance_rows(es, imp, max_display, features)
    sc_g = S.Scale.fixed() if given is not None else None
    M = _SwarmMarks(es, sub, shown, rest, t, hl=hl, scale=sc_g)
    width = given if given is not None else (9.0 if M.has_keys else S.WIDTH)
    if M.has_keys:          # keys that need three lines at the key column's width: taller rows, not cut names
        sc_w = sc_g or S.Scale(width)
        cap = 0.30 * width - sc_w.inch(_KEY_GAP)
        if max(_key_natural(r.entries, M.max_lines, sc_w) for r in M.layout if r.entries) > cap:
            M = _SwarmMarks(es, sub, shown, rest, t, hl=hl, pitch=S.ROW_PX["split"], half_px=_SWARM_HALF + 2.5,
                            scale=sc_g)
    vN, v0 = fmt_levels([_mean(sub.prediction), _mean(sub.baseline)])
    head = f"Average {_what(es)} {vN} over {len(sub):,} rows, against a reference average of {v0}"
    plan = _Plan(
        view="beeswarm",
        title=head if title else None,
        subtitle=(f"Contribution of each feature to the {es.output_label} in each row, away from {_reference(es)}; "
                  "colour shows the feature's value"),
        legend=M.legend(annotations), rows=M.rows(), marks=M.marks(), labels=[], draw=M.draw,
        axis=f"Contribution to the {es.output_words.short}, one dot per row", pitch=M.pitch, centre=M.centre,
        top_pad=M.top_pad, side=M.draw_keys,
        side_width=lambda sc: M.key_width(sc, 0.30 * (given if given is not None else sc.width)),
        captions=[_set_text(es, rows, highlight)], width=width, pad_px=6.0, ends=M.ends(),
        label_share=0.30 if M.has_keys else 0.36)
    if ax is not None:
        def adapt(row_px: float) -> None:
            M.max_lines = _key_max_lines(row_px, S.Scale.of(ax.figure))
        plan.adapt = adapt
    with S.rc(t.name):
        fig, fit, _ = _compose_single(plan, sub, ax=ax, theme=t, xlim=xlim, annotations=annotations, width=given)
    _emit(fig, sub, "beeswarm", notes, truncated=fit.shortened + M.cut,
          title=None if title else _notes.header_line(head, plan.subtitle))
    return S.finish(fig, show=show)


# ------------------------------------------------------------------ average waterfall
def _tail_flagged(values: np.ndarray, shown, rest, level: float) -> bool:
    """The tail's |sum| exceeds the smallest shown |value| beyond the rounding level."""
    excess = abs(float(np.sum(values[rest]))) - float(np.min(np.abs(values[shown])))
    return excess > level


def waterfall_average(es: ExplanationSet, *, rows=None, label: str | None = None, max_display: int = 10,
                      highlight: int | None = None, ax=None, width: float | None = None, compact: bool = False,
                      title: bool = True, xlim: tuple[float, float] | None = None, theme: Theme = "auto",
                      show: bool = False, annotations: bool = False, notes: bool = True):
    """Average waterfall over the selected rows: from the mean baseline to the mean
    prediction, one step per feature by |mean value| (an exception to the importance order: reliance
    and |mean value| differ), in the direction colours. Contributions of opposite sign cancel in this
    average."""
    width = S.check_width(width, "average_waterfall", ax)
    compact = S._check_compact(compact, ax)
    sc_c = _scale_of(width, compact)
    t = S.tokens(theme)
    hl = _highlight(es, highlight)
    avg = _red.average(es, rows, label)
    sub = _subset(es, rows)
    level = _level(sub)
    order = [int(i) for i in avg.order]
    k = max(1, int(max_display))
    shown, rest = (order, []) if len(order) <= k + 1 else (order[:k], order[k:])
    steps = [float(avg.values[i]) for i in shown]
    rows_: list[_Row] = [_Row("reference average", key="start", weight="bold")]
    rows_ += [_Row(*_feature_label(es, i), key=int(i)) for i in shown]
    keys: list[Any] = list(shown)
    colours: list[str | None] = [None] * len(shown)
    if rest:
        steps.append(float(np.sum(avg.values[rest])))
        rows_.append(_Row(_plural(len(rest), "other feature"), key="tail", muted=True))
        keys.append("tail")
        colours.append(None)
    if not es.provenance.get("adjust", True):
        steps.append(avg.prediction - avg.baseline - float(np.sum(avg.values)))
        rows_.append(_Row("unexplained gap (raw rule)", key="gap", muted=True))
        keys.append("gap")
        colours.append(t.other)
    rows_.append(_Row("average prediction", key="end", weight="bold"))
    totals = avg.baseline + np.concatenate(([0.0], np.cumsum(steps)))
    vN, v0 = fmt_levels([avg.prediction, avg.baseline])
    if hl is not None:
        pitch = _PITCH_WATERFALL_HL_COMPACT if compact else _PITCH_WATERFALL_HL
    else:
        pitch = sc_c.row("waterfall")
    phi = np.asarray(es.values[hl[0]], dtype=np.float64) if hl is not None else None
    hl_end = {}
    if phi is not None:
        for s, key in enumerate(keys):
            if key != "gap":
                d = float(np.sum(phi[rest])) if key == "tail" else float(phi[key])
                hl_end[s] = (float(totals[s]), float(totals[s]) + d)
    marks = list(totals) + [e for _, e in hl_end.values()]
    labels = [_Label(float(totals[s + 1]), "0" if abs(st) < level else fmt_sig(st, 2, signed=True),
                     1.0 if (st >= 0 or abs(st) < level) else -1.0) for s, st in enumerate(steps)]
    labels += [_Label(avg.baseline, v0, 1.0, "bold"), _Label(avg.prediction, vN, 1.0, "bold")]

    def draw(P: S.Panel) -> list:
        S.waterfall_endpoint(P, 0.5, avg.baseline, v0, view="average", key="start")
        for s, (st, key) in enumerate(zip(steps, keys)):
            yc = s + 1.5
            S.waterfall_step(P, yc, float(totals[s]), st, next_y=yc + 1.0, thick_px=P.scale.mark("waterfall"),
                             colour=colours[s], zero=abs(st) < level, view="average", key=key)
            if s in hl_end:
                x0, x1 = hl_end[s]
                yh = yc + P.down * _HL_BELOW * P.dy()
                lines = optional_import("matplotlib.lines", "plot")
                seg = lines.Line2D([x0, x1], [yh, yh], color=P.tokens.ink, linewidth=P.scale.pt(1.1), zorder=6.3)
                P.ax.add_line(seg)
                S._tag(seg, "average", "highlight", (key, "segment"))
                S.highlight_marks(P, [x1], [yh], line=False, view="average", key=key)
        S.waterfall_endpoint(P, len(steps) + 1.5, avg.prediction, vN, view="average", key="end")
        return []

    legend = []
    if annotations:
        legend.append(S.LegendEntry("net", "mean contribution", sub.guarantees.get("values")))
    if hl is not None:
        legend.append(S.LegendEntry("ring", f"row {hl[1]}, from the same start"))
    cohort = "" if avg.label == "all rows" else f" ({avg.label})"
    extra = []
    if rest and _tail_flagged(avg.values, shown, rest, level):
        extra.append(_TAIL_NOTE.format(label=rows_[len(shown) + 1].name, r=len(rest)))
    extra.append("Reliance (es.plot.importance) shows the size of contributions that cancel in this average.")
    head = f"On average over {avg.n_rows:,} rows{cohort}: from {v0} to {vN}"
    plan = _Plan(
        view="average", compact=compact,
        title=head if title else None,
        subtitle=(f"Mean contribution of each feature to the {es.output_label}, largest first, from {_reference(es)}; "
                  "contributions of opposite sign cancel in this average"),
        legend=legend, rows=rows_, marks=marks, labels=labels, draw=draw,
        axis=f"Mean {es.output_words.short}" + ("" if avg.label == "all rows" else f" over the {avg.label}"),
        pitch=pitch, centre=0.5, captions=[_set_text(es, rows, None)] + extra[:1])
    with S.rc(t.name):
        fig, fit, _ = _compose_single(plan, sub, ax=ax, theme=t, xlim=xlim, annotations=annotations, width=width)
    _emit(fig, sub, "average_waterfall", notes, truncated=fit.shortened, extra=extra,
          title=None if title else _notes.header_line(head, plan.subtitle))
    return S.finish(fig, show=show)


# ------------------------------------------------------------------ compare
def _compare_features(es: ExplanationSet, ids: Sequence[int], max_display: int) -> tuple[list[int], list[int]]:
    """Union of each row's top features, ranked by mean |value| over the rows (ties by position)."""
    V = np.abs(np.asarray(es.values, dtype=np.float64)[list(ids)])
    k = max(1, int(max_display))
    union: set[int] = set()
    for r in range(V.shape[0]):
        union |= {int(i) for i in np.argsort(-V[r], kind="stable")[:k]}
    score = V.mean(axis=0)
    ranked = [int(i) for i in np.argsort(-score, kind="stable")]
    shown = [i for i in ranked if i in union]
    rest = [i for i in ranked if i not in union]
    if len(rest) == 1:                     # one more row instead of a tail of one
        shown, rest = shown + rest, []
    return shown, rest


def _compare_row_data(es: ExplanationSet, r: int, shown, rest, has_split: bool) -> list[tuple[float, tuple | None]]:
    level = _LEVEL * _floor(es.roundoff_floor[r])
    groups = [[i] for i in shown] + ([list(rest)] if rest else [])
    out = []
    for k, g in enumerate(groups):
        net = _z(np.sum(es.values[r, g]), level)
        tail = k == len(shown)              # the tail row is a net bar only (its parts: _compare_tail_line)
        parts = (tuple(float(np.sum(np.asarray(f)[r, g])) for f in (es.alone, es.pairs_part, es.higher_part))
                 if has_split and not tail else None)
        out.append((net, parts))
    return out


def _compare_tail_line(es: ExplanationSet, ids: Sequence[int], rest: Sequence[int], has_split: bool) -> str:
    """The notes' line for the tail rows of compare: what they add and, with the parts, each panel's
    summed parts (the tail row is a net bar only)."""
    line = f"The last row of each panel adds {_plural(len(rest), 'other feature')}"
    if not has_split:
        return line + "."
    g = list(rest)
    sums = []
    for r in ids:
        level = _LEVEL * _floor(es.roundoff_floor[r])
        v = [_z(np.sum(np.asarray(f)[r, g]), level) for f in (es.alone, es.pairs_part, es.higher_part)]
        if any(v):              # parts all at the rounding level: nothing left out of this panel
            sums.append(f"row {es.index[r]} " + ", ".join(fmt_sig(x, 2, signed=True) for x in v))
    if not sums:
        return line + "."
    return (line + " and is a net bar only; its summed parts (on its own, + in pairs, + in groups of 3+): "
            + "; ".join(sums) + ".")


def _compare_decimals(es: ExplanationSet, ids: Sequence[int]) -> int | None:
    """One number of decimals for the titles of all compare panels (fmt_levels' rule over every panel's
    prediction, reference and difference), so that neighbouring panels do not print '−1.9977' next to
    '−1.69'; None when fmt_levels would fall back to significant figures."""
    from ._common import _LEVEL_MAX_DECIMALS, _LEVEL_PLAIN_BELOW, _level_decimals
    levels = [float(v) for r in ids for v in (es.prediction[r], es.baseline[r]) if math.isfinite(float(v))]
    diffs = [abs(float(es.prediction[r] - es.baseline[r])) for r in ids]
    diffs = [d for d in diffs if math.isfinite(d) and d > 0.0]
    if not levels:
        return None
    dec = _level_decimals(levels, min(diffs) if diffs else 0.0)
    if dec is None or dec > _LEVEL_MAX_DECIMALS or max(abs(x) for x in levels + diffs) >= _LEVEL_PLAIN_BELOW:
        return None
    return dec


def _signed_level(x: float, decimals: int, signed: bool) -> str:
    from ._common import _level_body
    body = _level_body(abs(float(x)), decimals)
    if float(body.replace(",", "")) == 0.0:
        return "0" if signed else body
    return ("−" if x < 0 else "+" if signed else "") + body


def _compare_head(es: ExplanationSet, r: int, width_in: float, decimals: int | None = None,
                  scale: S.Scale | None = None) -> str:
    """Panel title of compare, two deliberate lines: 'row {label}' (and ' · warned'), then the
    prediction as the local title prints it (fmt_levels with the row's reference) and the difference;
    the second line is broken at its ' · ' when wider than `width_in` (three lines). ``decimals`` (from
    _compare_decimals) gives every panel the same precision."""
    sc = scale or S.Scale()
    if decimals is not None and all(math.isfinite(float(v)) for v in (es.prediction[r], es.baseline[r])):
        vN = _signed_level(es.prediction[r], decimals, False)
        diff = _signed_level(es.prediction[r] - es.baseline[r], decimals, True)
    else:
        vN = fmt_levels([es.prediction[r], es.baseline[r]])[0]
        diff = _fmt_difference([es.prediction[r], es.baseline[r]], es.prediction[r] - es.baseline[r])
    first = f"row {es.index[r]}" + (" · warned" if bool(es.warned[r]) else "")
    second = f"{es.output_words.short} {vN} · difference {diff}"
    if S.text_width(second, sc.size("tick")) > width_in:
        second = f"{es.output_words.short} {vN}\ndifference {diff}"
    return f"{first}\n{second}"


def _compare_title(es: ExplanationSet, ids: Sequence[int], decimals: int | None = None) -> str:
    """The compare title; with ``decimals`` (_compare_decimals) its levels have the panel heads'
    precision, so that the title does not print −1.693 above a head's −1.6931."""
    vals = [*(float(es.prediction[r]) for r in ids), _mean(es.baseline[list(ids)])]
    lv = (fmt_levels(vals) if decimals is None or not all(math.isfinite(v) for v in vals)
          else [_signed_level(v, decimals, False) for v in vals])
    preds, base = lv[:-1], lv[-1]
    if len(ids) == 1:
        return f"Row {es.index[ids[0]]}: prediction {preds[0]}, against a reference average of {base}"
    listed = ", ".join(preds[:-1]) + f" and {preds[-1]}"
    return f"Predictions {listed} for {len(ids)} rows, against a reference average of {base}"


def _part_legend(es: ExplanationSet, has_split: bool, annotations: bool) -> list:
    g = es.guarantees
    sub = (lambda k: g.get(k)) if annotations else (lambda k: None)
    if not has_split:
        return [S.LegendEntry("net", "contribution", sub("values"))]
    return [S.LegendEntry("net", "net contribution", sub("values")),
            S.LegendEntry("alone", "on its own", sub("alone")),
            S.LegendEntry("pairs", "+ in pairs", sub("pairs_part")),
            S.LegendEntry("higher", "+ in groups of 3+", sub("higher_part"))]


def _panel_head(frame, x: float, y: float, head: str, view: str, key, *, draw: bool = True) -> float:
    """A compare panel's title: the row in semibold ink, the level line(s) in secondary ink."""
    sc = frame.scale
    lines = head.split("\n")
    if draw:
        frame.text(x, y, lines[0], "label", ink="ink", weight="semibold", view=view, gid_role="section", key=(key, 0))
    y += sc.line("label", 1.25)
    for j, ln in enumerate(lines[1:]):
        if draw:
            frame.text(x, y, ln, "tick", ink="ink2", view=view, gid_role="section", key=(key, j + 1))
        y += sc.line("tick", 1.3)
    return y


def compare(es: ExplanationSet, rows: Sequence[int], *, max_display: int = 10, ax=None,
            width: float | None = None, compact: bool = False, title: bool = True, theme: Theme = "auto",
            show: bool = False, annotations: bool = False, notes: bool = True):
    """Local bars of up to six rows in a grid with one shared x axis and one feature order:
    the union of the rows' top features, ranked by mean |value| over them. Bars in the
    direction colours with the three parts; each panel titled with its row, prediction and difference."""
    if isinstance(rows, (int, np.integer, slice)) or isinstance(rows, (bool, np.bool_)):
        raise TypeError("compare takes a sequence of row positions, e.g. es.plot.compare([0, 5, 9])")
    given = S.check_width(width, "compare", ax)
    compact = S._check_compact(compact, ax)
    sc_c = _scale_of(given, compact)
    draw_title = bool(title)
    ids = [int(r) for r in _red._row_ids(es, list(rows))]
    if len(ids) > _MAX_COMPARE:
        raise ValueError(f"compare draws at most {_MAX_COMPARE} rows, not {len(ids)}; es.plot.importance() "
                         "summarises many rows")
    t = S.tokens(theme)
    view = "compare"
    has_split = es.pairs_part is not None and es.higher_part is not None
    shown, rest = _compare_features(es, ids, max_display)
    k = len(ids)
    axes_in = None
    if ax is not None:
        axes_in = _axes_list(ax, k, "this comparison")
    data = {r: _compare_row_data(es, r, shown, rest, has_split) for r in ids}
    rows_ = [_Row(*_feature_label(es, i), key=int(i)) for i in shown]
    if rest:
        rows_.append(_Row(_plural(len(rest), "other feature"), key="tail", muted=True))
    n = len(rows_)
    pitch = sc_c.row("split") if has_split else sc_c.row("plain")
    geo = S.split_offsets(sc_c.mark("net"), compact=True) if compact else S.split_offsets()
    centre = (geo["above"] + 2.0) / pitch if has_split else 0.5
    marks = [0.0]
    labels: list[_Label] = []
    for r in ids:
        for net, parts in data[r]:
            marks.append(net)
            if parts is not None:
                marks += list(np.cumsum(S._chain_parts(net, list(parts))))
            labels.append(_Label(net, fmt_sig(net, 2, signed=True), 1.0 if net >= 0 else -1.0, "semibold"))
    nets = [0.0] + [net for r in ids for net, _ in data[r]]
    dec = _compare_decimals(es, ids)
    ncols = min(k, 3)
    nrows = math.ceil(k / ncols)
    head_text = _compare_title(es, ids, dec)
    title = head_text if draw_title else None
    subtitle = (f"Contribution of each feature to the {es.output_label} in each row, away from {_reference(es)}; "
                "one panel per row, features in one order")
    legend = _part_legend(es, has_split, annotations)
    undrawn: list[tuple[str, str]] = []
    style = {"parts": has_split, "thick": sc_c.mark("net")}

    def draw_panel(P: S.Panel, r: int):
        for y, (net, parts) in enumerate(data[r]):
            tail = bool(rest) and y == len(shown)
            key = (r, "tail") if tail else (r, int(shown[y]))
            ch = S.bar_row(P, y + centre, net, parts if style["parts"] else None, thick_px=style["thick"], tail=tail,
                           rounding=_LEVEL * _floor(es.roundoff_floor[r]), view=view, key=key)
            nm = rows_[y].name
            undrawn.extend((f"row {es.index[r]}: {nm}", kind) for kind in ch.small)

    with S.rc(t.name):
        if axes_in is None:
            if given is None:
                width = S.WIDTH if ncols == 1 else (9.0 if ncols == 2 else 10.0)
                cv = _canvas(width, t, compact)
                budget = (0.30 if ncols > 1 else 0.36) * width
            else:
                # width=: as many panels side by side as keep each at least _COMPARE_PANEL_MIN_IN wide
                width = given
                cv = _given_canvas(width, t, compact)
                for ncols in range(min(k, 3), 0, -1):
                    budget = _given_label_budget(width, 0.30 if ncols > 1 else 0.36, 0.0, cv.scale)
                    used = min(budget, max(S.label_width(cv.scale, r.name, r.value) for r in rows_))
                    pw_ = (cv.content_width - used - cv.scale.inch(S.MARK_PX["label_gap"])
                           - (ncols - 1) * cv.scale.inch(28)) / ncols
                    if pw_ >= _COMPARE_PANEL_MIN_IN:
                        break
                nrows = math.ceil(k / ncols)
            sc = cv.scale
            x0, cw = cv.margin, cv.content_width
            fit = S.fit_row_labels([(r.name, r.value) for r in rows_], budget, scale=sc)
            label_col = max(S.label_width(sc, nm, v) for nm, v in fit.labels)
            col_gap = sc.inch(28)
            left0 = x0 + label_col + sc.inch(S.MARK_PX["label_gap"])
            pw = (cv.width - cv.margin - left0 - (ncols - 1) * col_gap) / ncols
            heads = {r: _compare_head(es, r, pw, dec, sc) for r in ids}
            lim, nt = _limits(marks, pw, sc, labels, ends=nets)
            y = _header(cv, x0, cv.margin, cw, title, subtitle, legend, view)
            y += sc.space(S._SPACE_PX["after_legend"])
            h = sc.inch(n * pitch)
            panels = []
            for gr in range(nrows):
                cells = ids[gr * ncols:(gr + 1) * ncols]
                head_h = max(_panel_head(cv, 0, 0, heads[r], view, r, draw=False) for r in cells)
                for c, r in enumerate(cells):
                    _panel_head(cv, left0 + c * (pw + col_gap), y, heads[r], view, r)
                y += head_h + sc.space(6 + S._SPACE_PX["cue"])
                for c, r in enumerate(cells):
                    P = cv.panel(left0 + c * (pw + col_gap), y, pw, h, xlim=lim, ylim=(n, 0.0))
                    S.set_xticks(P, n=nt, view=view)
                    S.direction_cue(P, "lowers", "raises", room_left=(label_col if c == 0 else col_gap * 0.5),
                                    room_right=col_gap * 0.5, view=view)
                    draw_panel(P, r)
                    if c == 0:
                        for kk, (rw, (nm, v)) in enumerate(zip(rows_, fit.labels)):
                            S.row_label(P, kk + centre, nm, v, muted=rw.muted, view=view, key=(r, rw.key))
                    S.axis_title(P, f"Contribution ({es.output_words.short})", view=view)
                    panels.append(P)
                y += h + S.axis_space(sc) + (sc.space(S._SPACE_PX["section"]) if gr < nrows - 1 else 0.0)
            if annotations:
                y = _annotated(cv, x0, y, cw, [_set_text(es, ids, None)], es[np.asarray(ids)], view)
            fig = cv.close(y)
        else:
            fig = axes_in[0].figure
            sc = S.Scale.of(fig)
            centre = 0.5
            fit = S.fit_row_labels([(r.name, r.value) for r in rows_], 0.25 * fig.get_figwidth(), scale=sc)
            panels = []
            for c, (a, r) in enumerate(zip(axes_in, ids)):
                S.style_axes(a, t, sc)
                a.set_ylim(n, 0.0)
                P = S.Panel(a, t, sc)
                for kk, (rw, (nm, v)) in enumerate(zip(rows_, fit.labels)):
                    S.row_label(P, kk + centre, nm, v, muted=rw.muted, view=view, key=(r, rw.key))
                S.axis_title(P, f"Contribution ({es.output_words.short})", view=view)
                panels.append(P)
            fr0 = S.Frame.on_axes(panels[0].ax, t, sc)
            hdr = (_header(fr0, 0.0, 0.0, panels[0].size()[0], title, subtitle, legend, view, draw=False)
                   + sc.inch(80))
            row_px = _caller_row_px(panels[0], hdr, n)
            if row_px < 2 * S.split_offsets()["below"] + 6.0:     # rows too low for the lanes: net bars
                style["parts"] = False
            style["thick"] = float(min(S.MARK_PX["net"], max(3.0, 0.45 * row_px)))
            legend = _part_legend(es, style["parts"], annotations)
            _settle(fig)
            for c, (P, r) in enumerate(zip(panels, ids)):
                w = P.size()[0]
                fr = S.Frame.on_axes(P.ax, t, sc)
                head = _compare_head(es, r, w, dec, sc)
                hh = _panel_head(fr, 0, 0, head, view, r, draw=False) + sc.inch(6 + S._SPACE_PX["cue"])
                top = hh
                if c == 0 and (title is not None or legend):
                    top += _header(fr, 0.0, 0.0, w, title, subtitle, legend, view, draw=False) + sc.inch(14)
                    _header(fr, 0.0, -top, w, title, subtitle, legend, view)
                _panel_head(fr, 0.0, -hh, head, view, r)
            if annotations:
                P0 = panels[-1]
                _annotated(_bottom_frame(P0.ax, t, sc), 0.0, S.axis_space(sc) + sc.inch(4), P0.size()[0],
                           [_set_text(es, ids, None)], es[np.asarray(ids)], view)
            widths = None
            for _ in range(3):
                _settle(fig)
                ws = [P.size()[0] for P in panels]
                if widths is not None and max(abs(a - b) for a, b in zip(ws, widths)) < 1e-3:
                    break
                widths = ws
                lim, nt = _limits(marks, min(ws), sc, labels, ends=nets)
                for P in panels:
                    P.ax.set_xlim(*lim)
                    S.set_xticks(P, n=nt, view=view)
            for P, r in zip(panels, ids):
                S.direction_cue(P, "lowers", "raises", view=view)
                draw_panel(P, r)
    extra = [] if not rest else [_compare_tail_line(es, ids, rest, has_split)]
    _emit(fig, es[np.asarray(ids)], view, notes, truncated=fit.shortened, undrawn=undrawn, extra=extra,
          title=None if draw_title else _notes.header_line(head_text, subtitle))
    return S.finish(fig, show=show)


# ------------------------------------------------------------------ group difference
def group_difference(es: ExplanationSet, mask: np.ndarray, *, names: tuple[str, str] = ("group A", "group B"),
                     max_display: int = 20, ax=None, width: float | None = None, compact: bool = False,
                     title: bool = True, theme: Theme = "auto", show: bool = False, annotations: bool = False,
                     notes: bool = True):
    """Per feature, mean value in group A minus mean value in group B, with a bootstrap interval
    resampling rows within each group. Bars in the direction colours with the direction
    cued at zero ('higher for B | higher for A'); a value whose interval includes 0 is printed in muted
    ink. The difference carries the values' guarantee; the interval is over rows."""
    width = S.check_width(width, "group_difference", ax)
    compact = S._check_compact(compact, ax)
    sc_c = _scale_of(width, compact)
    t = S.tokens(theme)
    gd = _red.group_difference(es, mask, names=names)
    m = np.asarray(mask, dtype=bool)
    nA, nB = int(m.sum()), int((~m).sum())
    imp = _red.importance(es, ci=None)
    shown, rest = _importance_rows(es, imp, max_display, None)
    has_ci = bool(np.all(np.isfinite(gd["ci_low"])))
    level = _level(es)
    A, B = names
    view = "group_difference"
    d = {i: _z(gd["diff"][i], level) for i in range(len(es.feature_names))}
    # the shown features (importance order) are drawn largest |difference| first, so that the feature the
    # title names is the first row
    shown = sorted(shown, key=lambda i: -abs(d[i]))
    iv = {i: (float(gd["ci_low"][i]), float(gd["ci_high"][i])) for i in shown} if has_ci else {}
    rows_ = [_Row(*_feature_label(es, i), key=int(i)) for i in shown]
    big = max(rest, key=lambda i: abs(gd["diff"][i])) if rest else None
    if rest:
        rows_.append(_Row(_plural(len(rest), "other feature"), key="rest", muted=True))
    marks = [0.0] + [d[i] for i in shown] + [v for i in shown for v in iv.get(i, ())]
    labels = []
    for i in shown:
        lo, hi = iv.get(i, (d[i], d[i]))
        end = max(d[i], hi) if d[i] >= 0 else min(d[i], lo)
        labels.append(_Label(end, fmt_sig(d[i], 2, signed=True), 1.0 if d[i] >= 0 else -1.0, "semibold"))
    rest_text = (f"largest difference {fmt_sig(d[big], 2, signed=True)}" if big is not None else "")
    if rest and width is None:
        labels.append(_Label(0.0, rest_text, 1.0))

    def draw(P: S.Panel) -> list:
        for k, i in enumerate(shown):
            ci_ = iv.get(i)
            muted = ci_ is not None and ci_[0] <= 0.0 <= ci_[1]
            S.bar_row(P, k + 0.5, d[i], None, thick_px=P.scale.mark("group"), interval=ci_, signed=True,
                      value_ink="muted" if muted else None, view=view, key=int(i))
        if rest:            # width=: from the axes' left edge, so that a narrow plot keeps it inside
            P.annotate(rest_text, (0.0, len(shown) + 0.5), xycoords="data" if width is None else
                       ("axes fraction", "data"), offset=(S.MARK_PX["value_gap"], 0.0), role="small",
                       ink="muted", va="center", view=view, gid_role="tail", key="rest").set_in_layout(False)
        return []

    g = es.guarantees
    legend = []
    if annotations:
        legend.append(S.LegendEntry("net", "difference of mean contributions", g.get("values")))
    if has_ci:
        legend.append(S.LegendEntry("whisker", "95% interval over rows", G_ROWS if annotations else None))
        # the muted-ink rule is shown with a value of this figure that follows it (never an invented
        # number), and only when some value follows it
        muted_ = [i for i in shown if iv[i][0] <= 0.0 <= iv[i][1]]
        if muted_:
            legend.append(S.LegendEntry(("text", fmt_sig(d[muted_[0]], 2, signed=True), "muted"),
                                        "interval includes 0"))
    shown_d = [d[i] for i in shown]
    top = shown[int(np.argmax(np.abs(shown_d)))] if shown else None
    if top is None or d[top] == 0.0:
        head = f"{_upper(A)} minus {B}: no feature's mean contribution differs"
    else:
        # features whose difference prints the same magnitude are named together: the title must not
        # single out one of two equal printed values (adult: sex and marital-status both −0.64)
        tied = [i for i in shown if fmt_sig(abs(d[i]), 2) == fmt_sig(abs(d[top]), 2)]
        if len(tied) == 1:
            head = (f"{_upper(A)} minus {B}: {es.feature_names[top]} differs most "
                    f"({fmt_sig(d[top], 2, signed=True)})")
        elif len(tied) == 2:
            a, b = tied
            head = (f"{_upper(A)} minus {B}: {es.feature_names[a]} and {es.feature_names[b]} differ most "
                    f"({fmt_sig(d[a], 2, signed=True)}, {fmt_sig(d[b], 2, signed=True)})")
        else:
            head = (f"{_upper(A)} minus {B}: {len(tied)} features differ most "
                    f"(by {fmt_sig(abs(d[top]), 2)} each)")
    extra = [] if has_ci else [_upper(_red.NO_INTERVAL_FOOTER) + " in each group."]
    extra.append(f"Bars: mean contribution over the {nA:,} rows of {A} minus the mean over the {nB:,} rows of {B}.")
    plan = _Plan(
        view=view, title=head if title else None, compact=compact,
        subtitle=(f"Mean contribution of each feature to the {es.output_label}: {nA:,} rows of {A} minus "
                  f"{nB:,} rows of {B}" + (", with a 95% interval over rows" if has_ci else "")),
        legend=legend, rows=rows_, marks=marks, labels=labels, draw=draw,
        axis=f"Difference of mean contributions ({es.output_words.short}): {A} minus {B}",
        pitch=sc_c.row("plain"), cue=(f"higher for {B}", f"higher for {A}"),
        captions=[_set_text(es)] + extra[:1])
    with S.rc(t.name):
        fig, fit, _ = _compose_single(plan, es, ax=ax, theme=t, xlim=None, annotations=annotations, width=width)
    _emit(fig, es, view, notes, truncated=fit.shortened, extra=extra,
          title=None if title else _notes.header_line(head, plan.subtitle))
    return S.finish(fig, show=show)


# ------------------------------------------------------------------ composite
_SUMMARY_KW = ("max_display", "split", "ci", "rows", "features", "highlight", "xlim")


def summary(es: ExplanationSet, *, ax=None, width: float | None = None, title: bool = True, theme: Theme = "auto",
            show: bool = False, annotations: bool = False, notes: bool = True, **kw):
    """Importance (left) beside the beeswarm (right) on shared feature rows. ``kw``:
    max_display, split, ci, rows, features, highlight, xlim (of the beeswarm). ``ax``: a sequence of
    two Axes. The global text is printed in the notes, drawn under the figure with annotations=True."""
    if "text" in kw:
        raise TypeError("es.plot() takes no text=: the global text is printed in the "
                        "notes; pass annotations=True to draw it under the figure (notes=False prints nothing)")
    _check_kw(kw, _SUMMARY_KW)
    given = S.check_width(width, "summary", ax)
    max_display = int(kw.get("max_display", 20))
    rows, features, highlight = kw.get("rows"), kw.get("features"), kw.get("highlight")
    ci = kw.get("ci", 0.95)
    t = S.tokens(theme)
    hl = _highlight(es, highlight)
    sub, imp, has_split, shown, rest = _importance_data(es, rows=rows, ci=ci, split=kw.get("split", True),
                                                        max_display=max_display, features=features)
    I = _ImportanceMarks(es, sub, imp, shown, rest, has_split=has_split, hl=hl, annotations=annotations)
    pitch = I.pitch if has_split else max(I.pitch, _SWARM_PITCH)
    I.pitch = pitch
    I.centre = (S.split_offsets()["above"] + 2.0) / pitch if has_split else 0.5
    half = min(_SWARM_HALF + 3.0, 0.4 * pitch)
    Bm = _SwarmMarks(es, sub, shown, rest, t, hl=hl, pitch=pitch, centre=I.centre, half_px=half,
                     scale=S.Scale.fixed() if given is not None else None)
    top_pad = Bm.top_pad
    rows_ = I.rows()
    n = len(rows_)
    vN, v0 = fmt_levels([_mean(sub.prediction), _mean(sub.baseline)])
    draw_title = bool(title)
    head_text = f"Average {_what(es)} {vN} over {len(sub):,} rows, against a reference average of {v0}"
    title = head_text if draw_title else None
    subtitle = (f"How much each feature moves the {es.output_label} (left) and its contribution in each row "
                f"(right), away from {_reference(es)}")
    legend = I.legend(annotations) + [e for e in Bm.legend(annotations) if e.glyph != "ring"]
    imp_axis = f"Mean |contribution| ({es.output_words.short})"
    bee_axis = f"Contribution to the {es.output_words.short}, one dot per row"
    view_i, view_b = "importance", "beeswarm"
    with S.rc(t.name):
        if ax is None and given is not None:
            fig, fit, undrawn = _summary_given(given, es, sub, I, Bm, rows_, t, title, subtitle, legend, imp_axis,
                                               bee_axis, kw.get("xlim"), annotations,
                                               [_set_text(es, rows, highlight)] + I.note_lines(ci)[:1])
        elif ax is None:
            sc0 = S.Scale(_SUMMARY_MAX_WIDTH)
            nat_label = max(S.label_width(sc0, r.name, r.value) for r in rows_)
            label_cap = 0.21 * _SUMMARY_MAX_WIDTH
            key_cap = 0.22 * _SUMMARY_MAX_WIDTH
            key_w = Bm.key_width(sc0, key_cap)
            imp_w0 = 2.1 / 9.5 * _SUMMARY_MAX_WIDTH
            need = (2 * S.MARGIN + min(nat_label, label_cap) + sc0.inch(S.MARK_PX["label_gap"]) + imp_w0
                    + I.tie_width(sc0) + 0.4 + 3.2 + key_w)
            width = float(min(_SUMMARY_MAX_WIDTH, max(S.WIDTH, need)))
            cv = S.Canvas(width, t)
            sc = cv.scale
            x0, cw = cv.margin, cv.content_width
            fit = S.fit_row_labels([(r.name, r.value) for r in rows_], 0.21 * width, scale=sc)
            label_col = max(S.label_width(sc, nm, v, weight=r.weight) for (nm, v), r in zip(fit.labels, rows_))
            key_w = Bm.key_width(sc, 0.22 * width)
            tie_w = I.tie_width(sc)
            ax_left = x0 + label_col + sc.inch(S.MARK_PX["label_gap"])
            gap = sc.inch(36)
            avail = cv.width - cv.margin - ax_left - tie_w - gap - key_w
            imp_w = 0.42 * avail
            bee_w = avail - imp_w
            bee_left = ax_left + imp_w + tie_w + gap
            y = _header(cv, x0, cv.margin, cw, title, subtitle, legend, view_i)
            y += sc.inch(S._SPACE_PX["after_legend"])
            hy = S.title_block(cv, ax_left, y, imp_w + tie_w, "Mean |contribution|", view=view_i, title_role="section")
            S.title_block(cv, bee_left, y, bee_w, "Contribution in each row", view=view_b, title_role="section")
            y = hy + sc.inch(12)
            h = sc.inch((n + top_pad) * pitch)
            lim_i, n_i = _limits(I.marks(), imp_w, sc, I.labels(), ends=I.ends())
            Pi = cv.panel(ax_left, y, imp_w, h, xlim=lim_i, ylim=(n, -top_pad))
            S.set_xticks(Pi, n=n_i, view=view_i)
            lim_b, n_b = ((tuple(kw["xlim"]), None) if kw.get("xlim") is not None
                          else _limits(Bm.marks(), bee_w, sc, pad_px=6.0, ends=Bm.ends()))
            Pb = cv.panel(bee_left, y, bee_w, h, xlim=lim_b, ylim=(n, -top_pad))
            S.set_xticks(Pb, n=n_b, view=view_b)
            undrawn = I.draw(Pi)
            I.draw_ties(Pi)
            Bm.draw(Pb)
            Bm.draw_keys(Pb, key_w)
            for k, (r, (nm, v)) in enumerate(zip(rows_, fit.labels)):
                S.row_label(Pi, k + I.centre, nm, v, muted=r.muted, weight=r.weight, view=view_i, key=r.key)
            y += h + S.axis_space(sc)
            S.axis_title(Pi, imp_axis, view=view_i)
            S.axis_title(Pb, bee_axis, view=view_b)
            if annotations:
                y = _annotated(cv, x0, y, cw, [_set_text(es, rows, highlight)] + I.note_lines(ci)[:1], sub, view_i)
            fig = cv.close(y)
        else:
            ax_i, ax_b = _axes_list(ax, 2, "the summary")
            fig = ax_i.figure
            sc = S.Scale.of(fig)
            Pi, Pb = S.Panel(ax_i, t, sc), S.Panel(ax_b, t, sc)
            I.centre = Bm.centre = 0.5
            top_pad = Bm.top_pad
            for a in (ax_i, ax_b):
                S.style_axes(a, t, sc)
                a.set_ylim(n, -top_pad)
            fit = S.fit_row_labels([(r.name, r.value) for r in rows_], 0.18 * fig.get_figwidth(), scale=sc)
            for k, (r, (nm, v)) in enumerate(zip(rows_, fit.labels)):
                S.row_label(Pi, k + I.centre, nm, v, muted=r.muted, weight=r.weight, view=view_i, key=r.key)
            S.axis_title(Pi, imp_axis, view=view_i)
            S.axis_title(Pb, bee_axis, view=view_b)
            fr = S.Frame.on_axes(ax_i, t, sc)
            hdr = _header(fr, 0.0, 0.0, Pi.size()[0], title, subtitle, legend, view_i, draw=False)
            row_px = _caller_row_px(Pi, hdr + sc.inch(S._SPACE_PX["after_legend"]), n + top_pad)
            Bm.max_lines = _key_max_lines(row_px, sc)
            key_w = Bm.key_width(sc, 0.2 * fig.get_figwidth())
            I.compact(row_px)
            legend = I.legend(annotations) + [e for e in Bm.legend(annotations) if e.glyph != "ring"]
            Bm.draw_keys(Pb, key_w, _key_max_lines(row_px, sc))
            I.draw_ties(Pi)
            _settle(fig)
            w = Pi.size()[0]
            top = _header(fr, 0.0, 0.0, w, title, subtitle, legend, view_i, draw=False)
            top += sc.inch(S._SPACE_PX["after_legend"])
            _header(fr, 0.0, -top, w, title, subtitle, legend, view_i)
            if annotations:
                _annotated(_bottom_frame(ax_i, t, sc), 0.0, S.axis_space(sc) + sc.inch(4), w,
                           [_set_text(es, rows, highlight)], sub, view_i)
            _fit_caller(Pi, I.marks(), I.labels(), view=view_i, ends=I.ends())
            if kw.get("xlim") is not None:
                ax_b.set_xlim(*kw["xlim"])
                S.set_xticks(Pb, view=view_b)
            else:
                _fit_caller(Pb, Bm.marks(), [], view=view_b, pad_px=6.0, ends=Bm.ends())
            undrawn = I.draw(Pi)
            Bm.draw(Pb)
    _emit(fig, sub, "summary", notes, truncated=fit.shortened + Bm.cut, undrawn=_undrawn_named(undrawn, fit),
          extra=I.note_lines(ci), title=None if draw_title else _notes.header_line(head_text, subtitle))
    return S.finish(fig, show=show)


_SUMMARY_SIDE_MIN_IN = (2.0, 3.0)   # width=: least importance and beeswarm widths side by side, else stacked


def _summary_given(width: float, es, sub, I: "_ImportanceMarks", Bm: "_SwarmMarks", rows_: list, t: S.Tokens,
                   title: str, subtitle: str, legend: list, imp_axis: str, bee_axis: str, xlim, annotations: bool,
                   captions: list[str]):
    """The summary drawn at a given width (width=, the type of the default width): side by side when the
    importance and the beeswarm keep _SUMMARY_SIDE_MIN_IN, else stacked: the importance panel above the
    beeswarm, each with the row labels at its left. Returns (fig, fitted labels, undrawn parts)."""
    view_i, view_b = "importance", "beeswarm"
    cv = _given_canvas(width, t)
    sc = cv.scale
    x0, cw = cv.margin, cv.content_width
    lgap = sc.inch(S.MARK_PX["label_gap"])
    n = len(rows_)
    pitch, top_pad = I.pitch, Bm.top_pad
    tie_w = I.tie_width(sc)
    gap = sc.inch(36)
    key_side = Bm.key_width(sc, 0.22 * width)
    budget = _given_label_budget(width, 0.21, tie_w + gap + key_side + _SUMMARY_SIDE_MIN_IN[1], sc)
    fit = S.fit_row_labels([(r.name, r.value) for r in rows_], budget, scale=sc)
    label_col = max(S.label_width(sc, nm, v, weight=r.weight) for (nm, v), r in zip(fit.labels, rows_))
    avail = cw - label_col - lgap - tie_w - gap - key_side
    side = 0.42 * avail >= _SUMMARY_SIDE_MIN_IN[0] and 0.58 * avail >= _SUMMARY_SIDE_MIN_IN[1]
    if not side:            # stacked: the labels share the width with one panel (and the keys) only
        subtitle = subtitle.replace(" (left)", " (top)").replace(" (right)", " (below)")
        key_w = Bm.key_width(sc, 0.30 * width)
        fit = S.fit_row_labels([(r.name, r.value) for r in rows_], _given_label_budget(width, 0.30, key_w, sc),
                               scale=sc)
        label_col = max(S.label_width(sc, nm, v, weight=r.weight) for (nm, v), r in zip(fit.labels, rows_))
    y = _header(cv, x0, cv.margin, cw, title, subtitle, legend, view_i)
    y += sc.inch(S._SPACE_PX["after_legend"])
    h = sc.inch((n + top_pad) * pitch)

    def labels(P, view):
        for k, (r, (nm, v)) in enumerate(zip(rows_, fit.labels)):
            S.row_label(P, k + I.centre, nm, v, muted=r.muted, weight=r.weight, view=view, key=r.key)

    def beeswarm_panel(left, top, w, key_w):
        lim_b, n_b = ((tuple(xlim), None) if xlim is not None
                      else _limits(Bm.marks(), w, sc, pad_px=6.0, ends=Bm.ends()))
        Pb = cv.panel(left, top, w, h, xlim=lim_b, ylim=(n, -top_pad))
        S.set_xticks(Pb, n=n_b, view=view_b)
        Bm.draw(Pb)
        Bm.draw_keys(Pb, key_w)
        return Pb

    ax_left = x0 + label_col + lgap
    if side:
        imp_w = 0.42 * avail
        bee_w = avail - imp_w
        bee_left = ax_left + imp_w + tie_w + gap
        hy = S.title_block(cv, ax_left, y, imp_w + tie_w, "Mean |contribution|", view=view_i, title_role="section")
        S.title_block(cv, bee_left, y, bee_w, "Contribution in each row", view=view_b, title_role="section")
        y = hy + sc.inch(12)
        lim_i, n_i = _limits(I.marks(), imp_w, sc, I.labels(), ends=I.ends())
        Pi = cv.panel(ax_left, y, imp_w, h, xlim=lim_i, ylim=(n, -top_pad))
        S.set_xticks(Pi, n=n_i, view=view_i)
        undrawn = I.draw(Pi)
        I.draw_ties(Pi)
        Pb = beeswarm_panel(bee_left, y, bee_w, key_side)
        labels(Pi, view_i)
        y += h + S.axis_space(sc)
        S.axis_title(Pi, imp_axis, view=view_i)
        S.axis_title(Pb, bee_axis, view=view_b)
    else:
        # stacked: each panel the full width right of the labels (the beeswarm's keys a wider column)
        imp_w = cw - label_col - lgap - tie_w
        y = S.title_block(cv, x0, y, cw, "Mean |contribution|", view=view_i, title_role="section") + sc.inch(12)
        lim_i, n_i = _limits(I.marks(), imp_w, sc, I.labels(), ends=I.ends())
        Pi = cv.panel(ax_left, y, imp_w, h, xlim=lim_i, ylim=(n, -top_pad))
        S.set_xticks(Pi, n=n_i, view=view_i)
        undrawn = I.draw(Pi)
        I.draw_ties(Pi)
        labels(Pi, view_i)
        S.axis_title(Pi, imp_axis, view=view_i)
        y += h + S.axis_space(sc) + sc.inch(S._SPACE_PX["section"])
        y = S.title_block(cv, x0, y, cw, "Contribution in each row", view=view_b, title_role="section")
        y += sc.inch(12)
        Pb = beeswarm_panel(ax_left, y, cw - label_col - lgap - key_w, key_w)
        labels(Pb, view_b)
        S.axis_title(Pb, bee_axis, view=view_b)
        y += h + S.axis_space(sc)
    if annotations:
        y = _annotated(cv, x0, y, cw, captions, sub, view_i)
    return cv.close(y), fit, undrawn


# ------------------------------------------------------------------ accessor
class GlobalPlots:
    """The figures of a data set: ``es.plot()`` and ``es.plot.<view>()``.

    Calling the accessor draws the summary (reliance beside the beeswarm); each method draws one
    view. Every view returns a matplotlib Figure, needs matplotlib and costs no model call: views
    are reductions of the stored rows. The figure is clean; how it was computed, what is
    guaranteed and the verdict are printed as notes (``notes=False`` prints nothing, the text is
    also ``fig.notes``) and drawn into the figure with ``annotations=True``. Typing ``es.plot``
    lists the views. shap's names (``bar``, ``bars``, ``scatter``, ``heatmap``, ``force``) raise
    ``AttributeError`` naming the view to use instead.

    Common keywords: ``rows`` (an int, slice, list or boolean mask) restricts a view to some
    rows; ``highlight=i`` marks row ``i``; ``features`` picks features by name or position.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np, shapcub
    >>> X = np.random.default_rng(0).normal(size=(50, 4))
    >>> es = shapcub.explain(lambda Z: Z[:, 0] + Z[:, 1] * Z[:, 2], X[:20], X)
    >>> fig = es.plot(notes=False)
    >>> es.plot.bar
    Traceback (most recent call last):
    ...
    AttributeError: es.plot has no 'bar'; use es.plot.importance() (reliance, shap's global bar)
    """

    def __init__(self, es: ExplanationSet) -> None:
        self._es = es

    def __call__(self, **kw):
        """Draw the default figure: reliance with its parts beside the beeswarm.

        Left: :meth:`importance`; right: :meth:`beeswarm`, on the same feature rows. The global
        text (:meth:`ExplanationSet.text`) is printed in the notes, and drawn under the figure
        with ``annotations=True``.

        Parameters
        ----------
        max_display : int, default 20
            Features drawn.
        split : bool, default True
            Draw the split of reliance into alone, pairs and 3+ groups.
        ci : float or None, default 0.95
            Level of the intervals over rows; None draws none.
        rows : int, slice, list or bool array, or None, default None
            Only these rows.
        features : list of str or int, or None, default None
            Only these features.
        highlight : int or None, default None
            Mark this row in both panels.
        xlim : tuple of float or None, default None
            x-axis limits of the beeswarm.
        ax : sequence of two Axes or None, default None
            Draw into these Axes (importance, beeswarm).
        width : float or None, default None
            Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
            type keeps its size (no text below 7 pt) and the layout reflows. None: the
            default width. At least 4.5 in; ignored, with a warning, when ``ax`` is given.
        title : bool, default True
            Draw the title and subtitle; False leaves them out and gives their space back
            (the notes keep them), for a paper whose caption carries the title. For a
            figure in a paper: ``width=6.5, title=False``.
        theme : {"auto", "light", "dark"}, default "auto"
            Colour theme.
        show : bool, default False
            Also show the figure with ``plt.show()``.
        annotations : bool, default False
            Draw the guarantee labels, the text and the verdict into the figure.
        notes : bool, default True
            Print the notes of the figure once (also ``fig.notes``); False prints nothing.

        Returns
        -------
        matplotlib.figure.Figure
            Save it with ``fig.savefig(path)``.

        Raises
        ------
        TypeError
            An unknown keyword, or ``text=`` (replaced by ``annotations=``).
        ValueError
            ``ax`` with the wrong number of Axes, or an invalid ``rows`` or ``ci``.
            Also ``width`` below 4.5 in, the smallest this view supports.
        OptionalDependencyError
            matplotlib is not installed (an ``ImportError``).

        Notes
        -----
        No model call.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> type(es.plot(max_display=3, notes=False)).__name__
        'Figure'
        """
        return summary(self._es, **kw)

    def __repr__(self) -> str:
        return "\n".join([
            "Views of a data set (each returns a matplotlib Figure; zero model calls):",
            "  es.plot()                       reliance with its parts beside the beeswarm",
            "  es.plot.importance()            reliance (mean |value|) with intervals over rows",
            "  es.plot.beeswarm()              one dot per row and feature, coloured by the feature value",
            "  es.plot.dependence(feature)     value against the feature's value, with its 'on its own' line",
            "  es.plot.interactions()          mean |pair index| matrix and the top pairs",
            "  es.plot.waterfall()             average from the reference to the prediction (rows= for a cohort)",
            "  es.plot.compare(rows)           local bars of up to six rows, shared axis",
            "  es.plot.group_difference(mask)  mean value in one group minus the other",
            "  notes=False: print no notes; annotations=True: draw them into the figure",
        ])

    def __getattr__(self, name: str):
        if name in _SHAP_HINTS:
            raise AttributeError(f"es.plot has no {name!r}; use {_SHAP_HINTS[name]}")
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def importance(self, **kw):
        """Reliance per feature (mean absolute value over rows), with its parts and intervals.

        Each slate bar is a feature's reliance: the mean over rows of the absolute value, that is
        how much the output moves with the feature, not how much accuracy depends on it. It carries
        the values' guarantee. Beneath it, the same three parts as the local bars (on its own,
        + in pairs, + in groups of 3+), averaged after turning each row's value to point right:
        they add up to the reliance and can be negative. The whisker is a bootstrap interval over
        rows: how much another sample of rows would move the mean, not an estimation error.
        Features whose difference in reliance has an interval containing 0 cannot be ranked
        apart: they are listed in the notes and joined by a bracket marked ≈ with
        ``annotations=True``, as is the gap share line (reliance below it is not evidence that the
        model uses the feature).

        Parameters
        ----------
        max_display : int, default 20
            Features drawn; the rest are summed up in one row.
        split : bool, default True
            Draw the three parts.
        ci : float or None, default 0.95
            Interval level, in (0, 1); None draws no intervals and finds no ties.
        rows : int, slice, list or bool array, or None, default None
            Only these rows.
        features : list of str or int, or None, default None
            Only these features.
        highlight : int or None, default None
            Ring row ``highlight``'s absolute values on the bars.
        xlim : tuple of float or None, default None
            x-axis limits; None fits the data and the printed numbers.
        ax : matplotlib Axes or None, default None
            Draw into this Axes of your own figure; None creates a new figure.
        width : float or None, default None
            Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
            type keeps its size (no text below 7 pt) and the layout reflows. None: the
            default width. At least 3 in; ignored, with a warning, when ``ax`` is given.
        compact : bool, default False
            Draw the rows at the least height that keeps every text legible and apart,
            with thinner bars and lanes and tighter spaces (the type keeps its size), so
            that the figure takes less of a page. Ignored, with a warning, with ``ax``.
        title : bool, default True
            Draw the title and subtitle; False leaves them out and gives their space back
            (the notes keep them), for a paper whose caption carries the title. For a
            figure in a paper: ``width=6.5, compact=True, title=False``.
        theme : {"auto", "light", "dark"}, default "auto"
            Colour theme; "auto" follows matplotlib's current background.
        show : bool, default False
            Also show the figure with ``plt.show()`` (for scripts). In a notebook the returned
            Figure displays by itself.
        annotations : bool, default False
            Draw the guarantee labels, the tie brackets, the gap share line, the text and the
            verdict into the figure.
        notes : bool, default True
            Print the notes of the figure once (also ``fig.notes``); False prints nothing.

        Returns
        -------
        matplotlib.figure.Figure
            Save it with ``fig.savefig(path)``.

        Raises
        ------
        TypeError
            An unknown keyword.
        ValueError
            An invalid ``rows`` or a ``ci`` outside (0, 1).
            Also ``width`` below 3 in, the smallest this view supports.
        IndexError
            ``highlight`` out of range.
        FeatureNameError
            An unknown feature name (a ``KeyError``).

        Notes
        -----
        No model call. The table behind it: ``es.to_pandas("importance")``.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> type(es.plot.importance(ci=None, notes=False)).__name__
        'Figure'
        """
        return importance(self._es, **kw)

    def beeswarm(self, **kw):
        """One dot per row and feature at its value, coloured by the feature's value.

        Rows of the figure are features in importance order. Numeric features are coloured by
        rank within the feature on a teal ramp (missing values grey); categorical features show
        their five most frequent categories in their own colours (the rest and missing values
        grey), listed at the right of the row; groups are grey.

        What to read: the spread of values across rows and whether high feature values go with
        positive or negative values. What not to conclude: a colour trend is an association
        across rows, not a causal effect.

        Parameters
        ----------
        max_display : int, default 20
            Features drawn.
        rows : int, slice, list or bool array, or None, default None
            Only these rows.
        features : list of str or int, or None, default None
            Only these features.
        highlight : int or None, default None
            Ring row ``highlight``'s dots and join them by a line.
        xlim : tuple of float or None, default None
            x-axis limits; None fits the data.
        ax : matplotlib Axes or None, default None
            Draw into this Axes of your own figure; None creates a new figure.
        width : float or None, default None
            Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
            type keeps its size (no text below 7 pt) and the layout reflows. None: the
            default width. At least 4.5 in; ignored, with a warning, when ``ax`` is given.
        title : bool, default True
            Draw the title and subtitle; False leaves them out and gives their space back
            (the notes keep them), for a paper whose caption carries the title. For a
            figure in a paper: ``width=6.5, title=False``.
        theme : {"auto", "light", "dark"}, default "auto"
            Colour theme; "auto" follows matplotlib's current background.
        show : bool, default False
            Also show the figure with ``plt.show()`` (for scripts). In a notebook the returned
            Figure displays by itself.
        annotations : bool, default False
            Draw the guarantee label, the text and the verdict into the figure.
        notes : bool, default True
            Print the notes of the figure once (also ``fig.notes``); False prints nothing.

        Returns
        -------
        matplotlib.figure.Figure
            Save it with ``fig.savefig(path)``.

        Raises
        ------
        TypeError
            An unknown keyword.
        ValueError
            An invalid ``rows``.
            Also ``width`` below 4.5 in, the smallest this view supports.
        IndexError
            ``highlight`` out of range.
        FeatureNameError
            An unknown feature name (a ``KeyError``).

        Notes
        -----
        No model call.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> type(es.plot.beeswarm(notes=False)).__name__
        'Figure'
        """
        return beeswarm(self._es, **kw)

    def dependence(self, feature: int | str, **kw):
        """A feature's value per row against the feature's own value.

        One dot per row at (feature value, Shapley value), coloured by the value of the partner
        feature with the largest mean absolute pair index (chosen under the pair index's own
        guarantee label; teal ramp for a numeric partner, category colours otherwise). With
        ``show_alone`` the feature's effect on its own (exact for every model) is a thin ink line
        through the observed values, labelled "on its own" at its end. A categorical feature
        draws a compact swarm per category (equal values side by side) with one short level mark
        at the "on its own" value. The vertical gap from the line to a dot is the feature's
        interactions.

        What not to conclude: the curve is not a causal response; and with dependent features
        a feature's value reflects the model at combinations of values that may be rare in the
        data (features are replaced independently).

        Parameters
        ----------
        feature : str or int
            The feature, by name or position.
        color : str, int, "auto" or None, default "auto"
            Colour by this feature; "auto" picks the partner; None uses one colour.
        show_alone : bool, default True
            Draw the "on its own" values.
        show_pair : bool, default False
            Add a panel with the per-row pair index of the feature and its partner (needs the
            per-row pair tables of the set).
        rows : int, slice, list or bool array, or None, default None
            Only these rows.
        highlight : int or None, default None
            Ring row ``highlight``.
        xlim : tuple of float or None, default None
            x-axis limits; None fits the data and the printed numbers.
        ax : matplotlib Axes or None, default None
            One Axes (two with ``show_pair``) of your own figure; None creates a new figure.
        width : float or None, default None
            Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
            type keeps its size (no text below 7 pt) and the layout reflows. None: the
            default width. At least 3 in; ignored, with a warning, when ``ax`` is given.
        title : bool, default True
            Draw the title and subtitle; False leaves them out and gives their space back
            (the notes keep them), for a paper whose caption carries the title. For a
            figure in a paper: ``width=6.5, title=False``.
        theme : {"auto", "light", "dark"}, default "auto"
            Colour theme; "auto" follows matplotlib's current background.
        show : bool, default False
            Also show the figure with ``plt.show()`` (for scripts). In a notebook the returned
            Figure displays by itself.
        annotations : bool, default False
            Draw the guarantee labels, the text and the verdict into the figure.
        notes : bool, default True
            Print the notes of the figure once (also ``fig.notes``); False prints nothing.

        Returns
        -------
        matplotlib.figure.Figure
            Save it with ``fig.savefig(path)``.

        Raises
        ------
        FeatureNameError
            An unknown feature name (a ``KeyError``; the message lists the features).
        ValueError
            ``show_pair`` or ``rows`` when the set did not keep per-row pair tables (the
            message names the ``max_result_memory`` needed), or an invalid ``rows``.
            Also ``width`` below 3 in, the smallest this view supports.
        TypeError
            An unknown keyword.

        Notes
        -----
        No model call.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> type(es.plot.dependence("x1", notes=False)).__name__
        'Figure'
        """
        from . import _types
        return _types._owner("plots_pairs").dependence(self._es, feature, **kw)

    def interactions(self, **kw):
        """Matrix of mean absolute pair index, and the top pairs beside it.

        A lower-triangle matrix of the mean absolute pairwise interaction index over rows for
        the most important features, on the slate ramp, its colour key above it. The cells at or
        above 45% of the largest carry their number when every one of them fits at 10 px or
        more; else no cell does and the "Top pairs" list carries the numbers (every cell is
        numbered with ``annotations=True``). Beside the matrix (up to 20 features; below it
        beyond) the top pairs as slate bars of mean absolute index with that number printed,
        and the columns "mean index" (the signed mean) and "same sign" (the share of rows in
        which the index has the sign of that mean). ``kind="signed"`` draws the mean signed
        index in the direction colours; ``kind="both"`` draws both matrices side by side.

        What not to conclude: a mean absolute index hides sign changes across rows (see the
        same-sign share); the index carries its own guarantee label.

        Parameters
        ----------
        kind : {"abs", "signed", "both"}, default "abs"
            Mean absolute index, mean signed index, or both matrices.
        max_display : int, default 20
            Features in the matrix.
        top : int, default 10
            Pairs in the list.
        rows : int, slice, list or bool array, or None, default None
            Only these rows.
        highlight : int or None, default None
            Ring row ``highlight``'s three largest pair indices (needs per-row pair tables).
        ax : Axes or sequence of Axes, or None, default None
            One Axes per panel, or one Axes for the matrix alone (kind "abs" or "signed").
        width : float or None, default None
            Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
            type keeps its size (no text below 7 pt) and the layout reflows. None: the
            default width. At least 4.5 in; ignored, with a warning, when ``ax`` is given.
        compact : bool, default False
            Draw the Top pairs list in lower rows and tighten the spaces between
            blocks (the type keeps its size), so that the figure takes less of a page.
            Ignored, with a warning, when ``ax`` is given.
        title : bool, default True
            Draw the title and subtitle; False leaves them out and gives their space back
            (the notes keep them), for a paper whose caption carries the title. For a
            figure in a paper: ``width=6.5, compact=True, title=False``.
        theme : {"auto", "light", "dark"}, default "auto"
            Colour theme.
        show : bool, default False
            Also show the figure with ``plt.show()``.
        annotations : bool, default False
            Draw the guarantee labels, every cell's number, the text and the verdict into the
            figure.
        notes : bool, default True
            Print the notes of the figure once (also ``fig.notes``); False prints nothing.

        Returns
        -------
        matplotlib.figure.Figure
            Save it with ``fig.savefig(path)``.

        Raises
        ------
        ValueError
            The set has no pair index (method without one, or ``interactions=False``), an
            unknown ``kind``, or ``rows``/``highlight`` needing per-row tables not kept.
            Also ``width`` below 4.5 in, the smallest this view supports.
        TypeError
            An unknown keyword.

        Notes
        -----
        No model call. The table behind it: ``es.to_pandas("pairs")``.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> type(es.plot.interactions(top=3, notes=False)).__name__
        'Figure'
        """
        from . import _types
        return _types._owner("plots_pairs").interactions(self._es, **kw)

    def waterfall(self, **kw):
        """Waterfall of the average values, from the mean baseline to the mean prediction.

        One step per feature, ordered by the absolute mean value, in the direction colours. Use
        ``rows=`` for a cohort.

        What not to conclude: positive and negative contributions of different rows cancel in
        this average, so a short step does not mean a feature matters little; see
        :meth:`importance` for reliance.

        Parameters
        ----------
        rows : int, slice, list or bool array, or None, default None
            Only these rows.
        label : str or None, default None
            Name of the selection in the title.
        max_display : int, default 10
            Features drawn as steps; the rest are summed in one step.
        highlight : int or None, default None
            Mark row ``highlight``'s values, each from the start of its step.
        xlim : tuple of float or None, default None
            x-axis limits; None fits the data and the printed numbers.
        ax : matplotlib Axes or None, default None
            Draw into this Axes of your own figure; None creates a new figure.
        width : float or None, default None
            Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
            type keeps its size (no text below 7 pt) and the layout reflows. None: the
            default width. At least 3 in; ignored, with a warning, when ``ax`` is given.
        compact : bool, default False
            Draw the rows at the least height that keeps every text legible and apart,
            with thinner bars and lanes and tighter spaces (the type keeps its size), so
            that the figure takes less of a page. Ignored, with a warning, with ``ax``.
        title : bool, default True
            Draw the title and subtitle; False leaves them out and gives their space back
            (the notes keep them), for a paper whose caption carries the title. For a
            figure in a paper: ``width=6.5, compact=True, title=False``.
        theme : {"auto", "light", "dark"}, default "auto"
            Colour theme; "auto" follows matplotlib's current background.
        show : bool, default False
            Also show the figure with ``plt.show()`` (for scripts). In a notebook the returned
            Figure displays by itself.
        annotations : bool, default False
            Draw the guarantee label, the text and the verdict into the figure.
        notes : bool, default True
            Print the notes of the figure once (also ``fig.notes``); False prints nothing.

        Returns
        -------
        matplotlib.figure.Figure
            Save it with ``fig.savefig(path)``.

        Raises
        ------
        ValueError
            An invalid or empty ``rows``.
            Also ``width`` below 3 in, the smallest this view supports.
        TypeError
            An unknown keyword.

        Notes
        -----
        No model call.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> fig = es.plot.waterfall(rows=es.prediction > 0, label="positive", notes=False)
        >>> type(fig).__name__
        'Figure'
        """
        return waterfall_average(self._es, **kw)

    def compare(self, rows: Sequence[int], **kw):
        """Local bars of up to six rows side by side, with one x axis and one feature order.

        The features are the union of the rows' largest values, in one order for all panels,
        so that the rows can be compared bar by bar. Each panel is titled with its row, its
        prediction and the difference from the reference.

        Parameters
        ----------
        rows : sequence of int
            One to six row positions.
        max_display : int, default 10
            Features per panel, ranked by mean absolute value over the rows.
        ax : sequence of Axes or None, default None
            One Axes per row.
        width : float or None, default None
            Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
            type keeps its size (no text below 7 pt) and the layout reflows. None: the
            default width. At least 3 in; ignored, with a warning, when ``ax`` is given.
        compact : bool, default False
            Draw the rows at the least height that keeps every text legible and apart,
            with thinner bars and lanes and tighter spaces (the type keeps its size), so
            that the figure takes less of a page. Ignored, with a warning, with ``ax``.
        title : bool, default True
            Draw the title and subtitle; False leaves them out and gives their space back
            (the notes keep them), for a paper whose caption carries the title. For a
            figure in a paper: ``width=6.5, compact=True, title=False``.
        theme : {"auto", "light", "dark"}, default "auto"
            Colour theme.
        show : bool, default False
            Also show the figure with ``plt.show()``.
        annotations : bool, default False
            Draw the guarantee labels, the text and the verdict into the figure.
        notes : bool, default True
            Print the notes of the figure once (also ``fig.notes``); False prints nothing.

        Returns
        -------
        matplotlib.figure.Figure
            Save it with ``fig.savefig(path)``.

        Raises
        ------
        ValueError
            No rows, or more than six.
            Also ``width`` below 3 in, the smallest this view supports.
        IndexError
            A position out of range.
        TypeError
            An unknown keyword.

        Notes
        -----
        No model call.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> type(es.plot.compare([0, 1, 2], notes=False)).__name__
        'Figure'
        """
        return compare(self._es, rows, **kw)

    def group_difference(self, mask: np.ndarray, **kw):
        """Per feature, the mean value in one group of rows minus the mean in the other.

        Bars in the direction colours, the direction named at zero ("higher for B | higher for
        A"), with a bootstrap interval that resamples rows within each group; a value whose
        interval includes 0 is printed in muted ink. The difference carries the values'
        guarantee; the interval is over rows, not an estimation error.

        Parameters
        ----------
        mask : array of bool, length N
            True for group A, False for group B.
        names : tuple of two str, default ("group A", "group B")
            Names of the two groups.
        max_display : int, default 20
            Features drawn (the most important), largest |difference| first.
        ax : Axes or None, default None
            Draw into this Axes.
        width : float or None, default None
            Figure width in inches, e.g. 6.5 for a page or 3.3 for a column of a paper: the
            type keeps its size (no text below 7 pt) and the layout reflows. None: the
            default width. At least 3 in; ignored, with a warning, when ``ax`` is given.
        compact : bool, default False
            Draw the rows at the least height that keeps every text legible and apart,
            with thinner bars and lanes and tighter spaces (the type keeps its size), so
            that the figure takes less of a page. Ignored, with a warning, with ``ax``.
        title : bool, default True
            Draw the title and subtitle; False leaves them out and gives their space back
            (the notes keep them), for a paper whose caption carries the title. For a
            figure in a paper: ``width=6.5, compact=True, title=False``.
        theme : {"auto", "light", "dark"}, default "auto"
            Colour theme.
        show : bool, default False
            Also show the figure with ``plt.show()``.
        annotations : bool, default False
            Draw the guarantee labels, the text and the verdict into the figure.
        notes : bool, default True
            Print the notes of the figure once (also ``fig.notes``); False prints nothing.

        Returns
        -------
        matplotlib.figure.Figure
            Save it with ``fig.savefig(path)``.

        Raises
        ------
        ValueError
            A mask of the wrong length, or an empty group.
            Also ``width`` below 3 in, the smallest this view supports.
        TypeError
            An unknown keyword.

        Notes
        -----
        No model call.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> fig = es.plot.group_difference(X[:20, 3] > 0, names=("x3 > 0", "x3 <= 0"), notes=False)
        >>> type(fig).__name__
        'Figure'
        """
        return group_difference(self._es, mask, **kw)
