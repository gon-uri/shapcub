"""Pair views of a data set:
the dependence view and the interaction matrix with its top pairs.

Every view is a reduction of the per-row fields of an ExplanationSet (``shapcub.reductions``) and
makes no model call. matplotlib is imported lazily through ``shapcub.style``; figures are composed
with the layout engine of ``shapcub.style`` (a Canvas, outside pyplot) and returned. The default
figure is clean (title, subtitle, legend row, marks, value labels, axis titles); the method, the
guarantee labels, the colour partner and why it was chosen, the verdict and the view's remarks are
printed as notes (``fig.notes``) and drawn into the figure only with ``annotations=True``.

Colour has one job per figure: in the dependence view it is the value of the colour
partner (the teal feature-value ramp, or the categorical colours; grey for "other" and missing);
in the matrix it is the mean |pair index| (the slate ramp) or, for ``kind="signed"``, the sign of the
mean pair index (the direction pair with a neutral midpoint); the top pairs are slate bars.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Sequence

import numpy as np

from . import notes as _notes
from . import reductions as _R
from . import style as S
from ._common import RowSelector, Theme, feature_index, fmt_pct, fmt_sig, optional_import, rule_words

if TYPE_CHECKING:
    from ._types import ExplanationSet

__all__ = ["dependence", "interactions"]

VIEW_DEPENDENCE = "dependence"
VIEW_MATRIX = "interactions"
MAX_CATEGORIES_X = 20       # categories on the x axis of the dependence view
NUMBER_SHARE = 0.45         # matrix cells at or above this share of the largest are numbered
GAP_NOTE = "the gap from the line to a dot is the feature's interactions"
_LEVEL = 100.0              # a mean pair number below _LEVEL x the largest round-off floor counts as 0

# layout in display px (sizes for a figure shown 900 px wide)
_MAIN_PX = 380.0            # dependence: main panel height
_PAIR_PX = 180.0            # dependence: pair panel height
_PANEL_GAP_PX = 26.0        # dependence: between the main panel's bottom and the pair panel's heading
_HEAD_GAP_PX = 6.0          # dependence: the panel heading (its unit) one small gap above the plot
_CELL_MAX_PX = 44.0         # matrix cell, largest
_CELL_ROW_PX = 17.0         # two matrices side by side (kind="both") when the cells reach this
_CELL_MIN_PX = 13.0         # smallest cell: a label line in small type (more features are not shown)
_CELL_LABEL_PX = 17.0       # labels in the row-label size from this cell size, else in small type
_BLOCK_GAP_PX = 40.0        # between matrix and top-pairs blocks
_LABEL_BUDGET_PX = 200.0    # matrix and pair labels are cut in the middle beyond this
_CAT_BUDGET_PX = 150.0      # dependence: category tick labels and category keys


# ------------------------------------------------------------------ small helpers
def _mpl(name: str = "matplotlib"):
    return optional_import(name, "plot")


def _method_words(es: "ExplanationSet") -> str:
    m = es.plan.method
    return rule_words(m, es.plan.params, "short") if str(m).lower().startswith(("h(", "hermite")) else str(m)


def _has_index_method(es: "ExplanationSet") -> bool:
    """Whether the method computes a pair index (enumeration, hybrid, H(a>=2, b>=2))."""
    m = str(es.plan.method).lower()
    if m in ("enumeration", "hybrid"):
        return True
    if m.startswith(("h(", "hermite")):
        p = es.plan.params
        a, b = p.get("a"), p.get("b")
        if a is None or b is None:
            nums = re.findall(r"\d+", m)
            a, b = (int(nums[0]), int(nums[1])) if len(nums) >= 2 else (0, 0)
        return int(a) >= 2 and int(b) >= 2
    return False


def _no_index_note(es: "ExplanationSet") -> str:
    if _has_index_method(es):
        return "no pair index kept (interactions=False): no colour partner"
    return f"no pair index for method {_method_words(es)}: no colour partner"


def _pair_level(es: "ExplanationSet", ids: np.ndarray) -> float:
    """Rounding level of the mean pair numbers of these rows: _LEVEL x the largest of floor_G and
    floor_F over the rows (non-finite or non-positive floors count as 0), as the local views do."""
    f = np.concatenate([np.asarray(es.roundoff_floor, dtype=np.float64)[ids],
                        np.asarray(es.diagnostics["floor_F"], dtype=np.float64)[ids]])
    f = f[np.isfinite(f) & (f > 0)]
    return _LEVEL * float(f.max()) if f.size else 0.0


def _row_label(es: "ExplanationSet", r: int) -> str:
    return f"row {es.index[r]}"


def _highlight(es: "ExplanationSet", highlight: int | None, ids: np.ndarray) -> int | None:
    """Position of the highlighted row (an int position in the set, Python indexing); it must be one
    of the selected rows."""
    if highlight is None:
        return None
    if isinstance(highlight, (bool, np.bool_)) or not isinstance(highlight, (int, np.integer)):
        raise TypeError("highlight is the integer position of one row")
    N = len(es)
    if not -N <= int(highlight) < N:
        raise IndexError(f"row {int(highlight)} is out of range for {N:,} rows")
    h = int(highlight) % N
    if h not in set(ids.tolist()):
        raise ValueError(f"highlight={h} is not one of the selected rows")
    return h


def _axes_list(ax, k: int, what: str) -> list:
    """The caller's axes as a list of k axes (one Axes is a list of one)."""
    if hasattr(ax, "plot") and not isinstance(ax, (list, tuple, np.ndarray)):
        axes = [ax]
    else:
        axes = list(np.ravel(np.asarray(ax, dtype=object)))
    if len(axes) != k:
        raise ValueError(f"{what} draws {k} panel{'s' if k > 1 else ''}; pass ax= as "
                         + ("one Axes" if k == 1 else f"a sequence of {k} Axes"))
    return axes


def _settle(fig) -> None:
    """Run a caller's layout engine so that axes positions are final before px are measured."""
    if fig.get_layout_engine() is not None:
        fig.draw_without_rendering()


def _halo(t: S.Tokens, sc: S.Scale, px: float = 2.5) -> list:
    """Path effects that knock a text or line out of the dots behind it (a surface casing)."""
    pe = _mpl("matplotlib.patheffects")
    return [pe.withStroke(linewidth=sc.pt(px), foreground=t.surface)]


def _fit_names(names: Sequence[str], width: float, sc: S.Scale, role: str = "label", prefix: str = ""):
    """Names (no value part) fitted to `width` inches: (short names, shortened pairs)."""
    fit = S.fit_row_labels([(str(n), None) for n in names], width, scale=sc, role=role, prefix=prefix)
    return [n for n, _ in fit.labels], list(fit.shortened)


def _legend_part(frame, x: float, y: float, width: float, entries: Sequence, first: int, view: str) -> float:
    """S.legend_row for a part of a legend whose entries start at index `first` of the whole legend, so
    that the parts drawn in separate rows or frames keep one gid per entry ('legend', (first + i, ...)).
    Returns the y below."""
    host = frame.fig if frame.host is None else frame.host
    before = {id(a) for a in host.findobj()}
    y = S.legend_row(frame, x, y, width, entries, view=view)
    if first:
        head = f"shapcub/{view}/legend/"
        for a in host.findobj():
            g = a.get_gid()
            if id(a) not in before and isinstance(g, str) and g.startswith(head):
                i, _, rest = g[len(head):].partition(",")
                a.set_gid(f"{head}{int(i) + first}" + ("," + rest if rest else ""))
    return y


def _wrap_sentences(items: Sequence[str]) -> str:
    """Sentences 'a; b' as one note sentence ending with a full stop ('' for none)."""
    items = [s for s in items if s]
    return ("; ".join(items) + ".") if items else ""


# ------------------------------------------------------------------ dependence
@dataclass
class _Dep:
    """Everything the dependence view draws, computed once (Canvas or caller's axes)."""

    name: str
    i: int
    ids: np.ndarray
    x: np.ndarray                       # x of the drawn rows (values or category slots + jitter)
    phi: np.ndarray
    alone: np.ndarray
    rgba: np.ndarray                    # (N, 4) dot colours
    grey: np.ndarray                    # rows in grey (other / missing partner value)
    keep: np.ndarray                    # rows with an x value
    x_kind: str                         # 'numeric' or 'categorical'
    ticks: tuple[list[float], list[str]] | None
    slots: np.ndarray | None
    colour_kind: str                    # 'none', 'numeric', 'categorical'
    partner: int | None
    partner_name: str | None
    why: str | None                     # 'colour: ...' sentence for the notes
    key_entries: list = field(default_factory=list)   # [(colour, label)] of a categorical partner
    order: np.ndarray | None = None     # orders the dots of one value inside a category column (colour value)
    ring_px: np.ndarray | None = None   # per-dot surface ring of a categorical x (thinner in dense groups)
    grey_label: str | None = None
    pair_y: np.ndarray | None = None
    pj: int | None = None
    hl: int | None = None
    hl_pair: float | None = None
    remarks: list[str] = field(default_factory=list)
    shortened: list[tuple[str, str]] = field(default_factory=list)
    partner_name_short: str | None = None
    pj_short: str | None = None


def _partner(es: "ExplanationSet", i: int, color, rows, level: float
             ) -> tuple[int | None, float, str | None, list[str]]:
    """(partner, mean |pair index| with i, 'colour: ...' sentence, remarks). An automatic partner
    whose mean |pair index| is at the rounding level is no partner (its choice would be noise)."""
    name = es.feature_names[i]
    remarks: list[str] = []
    if color is None:
        return None, float("nan"), None, remarks
    if isinstance(color, str) and color == "auto":
        j, score, _source = _R.dependence_partner(es, i, rows=rows)
        if j is None:
            remarks.append(_no_index_note(es) if es.pairs.tier == "none" else "no single-valued feature to colour by")
            return None, float("nan"), None, remarks
        if not score >= level or score == 0.0:
            remarks.append(f"no pair index with {name} above rounding level (largest mean |index| "
                           f"{fmt_sig(score, 2)}): no colour partner")
            return None, float("nan"), None, remarks
        why = f"colour: {es.feature_names[j]} (largest mean |pair index| with {name}: {fmt_sig(score, 2)})"
        return j, score, why, remarks
    j = feature_index(color, es.feature_names)
    if j == i:
        raise ValueError(f"color={color!r} is the feature itself; pick another feature, 'auto' or None")
    if bool(es.is_group[j]):
        d = len((es.groups or {}).get(es.feature_names[j], ()))
        raise ValueError(f"colour needs one value per row; {es.feature_names[j]} is a group of {d} columns")
    score = float("nan")
    if es.pairs.tier != "none":
        ps, _ = _R._pairs_of(es, rows)
        score = float(ps.mean("abs_index")[i, j])
        score = 0.0 if abs(score) < level else score
    why = f"colour: {es.feature_names[j]}" + (
        f" (mean |pair index| with {name}: {fmt_sig(score, 2)})" if np.isfinite(score) else "")
    return j, score, why, remarks


def _partner_colours(es: "ExplanationSet", j: int | None, ids: np.ndarray, rows, t: S.Tokens, sc: S.Scale,
                     d: _Dep) -> np.ndarray:
    """Dot colours of the selected rows (fills d.rgba, d.grey, d.colour_kind, the key); returns the
    value that orders the points inside a category column (jitter)."""
    mpl = _mpl()
    N = len(ids)
    to = mpl.colors.to_rgba
    d.rgba = np.tile(to(t.slate), (N, 1))
    d.grey = np.zeros(N, dtype=bool)
    d.colour_kind = "none"
    order = np.zeros(N)
    if j is None:
        return order
    pname = es.feature_names[j]
    if not bool(es.categorical[j]):
        v = np.asarray(es.data, dtype=np.float64)[ids, j]
        ok = np.isfinite(v)
        lo, hi = (np.percentile(v[ok], [2.0, 98.0]) if ok.any() else (0.0, 1.0))
        if not hi > lo:
            lo, hi = lo - 0.5, hi + 0.5
        cmap = S.teal_cmap(t.name)
        d.rgba[ok] = cmap((np.clip(v[ok], lo, hi) - lo) / (hi - lo))
        d.rgba[~ok] = to(t.other)
        d.grey = ~ok
        d.colour_kind = "numeric"
        d.grey_label = f"{pname} missing" if (~ok).any() else None
        return np.where(ok, v, np.nan)
    fc = _R.feature_colours(es, j, rows=rows)
    codes = np.asarray(fc.codes)
    pal = list(t.categories)
    for c in range(len(fc.categories)):
        d.rgba[codes == c] = to(pal[c])
    d.grey = codes < 0
    d.rgba[d.grey] = to(t.other)
    names, short = _fit_names(fc.categories, sc.inch(_CAT_BUDGET_PX), sc, role="tick")
    d.shortened += short
    d.key_entries = [(pal[c], names[c]) for c in range(len(fc.categories))]
    words = []
    if (codes == -2).any():
        words.append(f"other ({fc.n_other})")
    if (codes == -1).any():
        words.append("missing")
    d.grey_label = " or ".join(words) if words else None
    d.colour_kind = "categorical"
    return np.where(codes == -1, np.nan, np.where(codes == -2, 99, codes)).astype(float)


def _x_positions(es: "ExplanationSet", i: int, ids: np.ndarray, rows, phi: np.ndarray, order: np.ndarray,
                 sc: S.Scale, d: _Dep) -> None:
    """x of each selected row: the value (numeric) or the category slot plus a deterministic jitter."""
    if not bool(es.categorical[i]):
        d.x = np.asarray(es.data, dtype=np.float64)[ids, i]
        d.x_kind, d.ticks, d.slots = "numeric", None, None
        return
    fc = _R.feature_colours(es, i, rows=rows, max_categories=MAX_CATEGORIES_X)
    codes = np.asarray(fc.codes)
    k = len(fc.categories)
    slots = np.where(codes >= 0, codes, np.where(codes == -2, k, k + 1)).astype(np.float64)
    labels, short = _fit_names(fc.categories, sc.inch(_CAT_BUDGET_PX), sc, role="tick")
    d.shortened += short
    ticks = [float(s) for s in range(k)]
    if (codes == -2).any():
        ticks.append(float(k))
        labels.append(f"other ({fc.n_other})")
    if (codes == -1).any():
        ticks.append(float(k + 1))
        labels.append("missing")
    # the swarm inside each column is laid out in px once the panel exists (_cat_swarm)
    d.x, d.x_kind, d.ticks, d.slots, d.order = slots.copy(), "categorical", (ticks, labels), slots, order


def _dependence_data(es, feature, color, show_pair, rows, highlight, t: S.Tokens, sc: S.Scale) -> _Dep:
    i = feature_index(feature, es.feature_names)
    name = es.feature_names[i]
    if bool(es.is_group[i]):
        dd = len((es.groups or {}).get(name, ()))
        raise ValueError(f"dependence needs one value per row; {name} is a group of {dd} columns")
    ids = _R._row_ids(es, rows)
    hl = _highlight(es, highlight, ids)
    level = _pair_level(es, ids)
    j, score, why, remarks = _partner(es, i, color, rows, level)
    d = _Dep(name=name, i=i, ids=ids, x=np.zeros(0), phi=np.asarray(es.values, dtype=np.float64)[ids, i],
             alone=np.asarray(es.alone, dtype=np.float64)[ids, i], rgba=np.zeros((0, 4)), grey=np.zeros(0, bool),
             keep=np.zeros(0, bool), x_kind="numeric", ticks=None, slots=None, colour_kind="none", partner=j,
             partner_name=None if j is None else es.feature_names[j], why=why, hl=hl, remarks=remarks)
    if show_pair:
        pj = j
        if pj is None and es.pairs.tier != "none":
            pj = _R.dependence_partner(es, i, rows=rows)[0]
        if pj is None:
            other = (i + 1) % len(es.feature_names)
            es.pairs.column(i, other, "index")      # raises the store's ValueError (tier 'none' or 'sums')
            raise ValueError(f"the pair panel needs a partner feature with one value per row for {name}")
        col = es.pairs.column(i, pj, "index")      # ValueError in tier 'sums'
        # a per-row index below the rounding level is drawn as 0: the axis would otherwise autoscale
        # round-off (1e-16) into what looks like a signal (e.g. the pair panel of an additive feature)
        col = np.where(np.abs(col) < level, 0.0, col)
        d.pair_y, d.pj = col[ids], pj
        d.hl_pair = None if hl is None else float(col[hl])
        if not np.any(d.pair_y != 0.0):
            d.remarks.append(f"pair index {name} × {es.feature_names[pj]} at the rounding level in every row: "
                             "drawn as 0")
    order = _partner_colours(es, j, ids, rows, t, sc, d)
    _x_positions(es, i, ids, rows, d.phi, order, sc, d)
    d.keep = np.isfinite(d.x)
    if (~d.keep).any():
        d.remarks.append(f"{int((~d.keep).sum()):,} rows without a value of {name} not drawn")
    return d


_Y_PAD_PX = 12.0            # value panels: room above the highest and below the lowest dot (a dot and a gap)


def _ylim(values: Sequence[np.ndarray], h_in: float | None = None, sc: S.Scale | None = None) -> tuple[float, float]:
    """y-limits of a value panel: the finite values and 0, padded by _Y_PAD_PX of the panel's height
    `h_in` (so that the axis title above the plot sits one small gap above the top dot), or by 7%
    when the height is not known."""
    v = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in values] + [np.zeros(1)])
    v = v[np.isfinite(v)]
    lo, hi = float(v.min()), float(v.max())
    span = hi - lo
    if not span > 0:
        span = max(abs(hi), 1.0)
        return lo - 0.5 * span, hi + 0.5 * span
    if h_in is not None and sc is not None:
        p = sc.inch(_Y_PAD_PX)
        frac = p / max(h_in - 2 * p, p)
    else:
        frac = 0.07
    return lo - frac * span, hi + frac * span


def _n_yticks(sc: S.Scale, h_in: float) -> int:
    """About one y tick per 60 display px, at least 3."""
    return int(min(7, max(3, h_in / sc.inch(60))))


def _alone_line(d: _Dep) -> tuple[np.ndarray, np.ndarray, float, float]:
    """The 'on its own' values: x and y of the line's vertices (numeric x) or of one level marker per
    category column (categorical x, markers only), and the end (x, y) where the label goes.
    Numeric x: the mean of a_ri over the rows at each observed value, in order of value. Categorical x:
    the mean over the rows of each column, at the column's centre."""
    keep = d.keep
    if d.x_kind == "numeric":
        x, a = d.x[keep], d.alone[keep]
        ok = np.isfinite(a)
        ux, inv = np.unique(x[ok], return_inverse=True)
        ua = np.bincount(inv, weights=a[ok], minlength=len(ux)) / np.maximum(np.bincount(inv, minlength=len(ux)), 1)
        if len(ux) == 0:
            return np.zeros(0), np.zeros(0), float("nan"), float("nan")
        return ux, ua, float(ux[-1]), float(ua[-1])
    xs, ys = [], []
    slots = d.slots[keep]
    a = d.alone[keep]
    end = (float("nan"), float("nan"))
    for s in np.unique(slots):
        m = (slots == s) & np.isfinite(a)
        if not m.any():
            continue
        lev = float(a[m].mean())
        xs.append(float(s))
        ys.append(lev)
        end = (float(s) + _CAT_HALF + 0.02, lev)   # the label starts right of the column's dots
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), end[0], end[1]


_ALONE_LABEL = "on its own"
_CAT_HALF = 0.38            # half width of a category column's jitter (x units of one slot)
# Categorical x: the 'on its own' level of a column is one short ink dash at its centre (a marker, not a
# line through the jittered dots, which read as a hatched bar), px wide and thick.
_LEVEL_MARK_PX = (22.0, 2.6)


def _dep_marks(P: S.Panel, d: _Dep, y: np.ndarray, *, show_alone: bool, which: str, es, t: S.Tokens) -> None:
    """Dots (grey ones underneath), the 'on its own' line with its direct label (main panel), and the
    highlighted row's ring, connecting line and label."""
    ax, sc = P.ax, P.scale
    keep = d.keep
    ds = S.dot_style(sc, int(keep.sum()), t, kind="dependence")
    dot_px = float(np.sqrt(ds["s"])) / sc.pt(1.0)
    if d.x_kind == "categorical" and which == "main":
        _cat_swarm(P, d, y, dot_px, float(ds["linewidths"]) / sc.pt(1.0))
    view, i = VIEW_DEPENDENCE, d.i
    role, key = ("point", i) if which == "main" else ("index", (i, d.pj))
    rings = None if d.ring_px is None else sc.pt(1.0) * d.ring_px
    for sel, z, k2 in ((keep & ~d.grey, 3, key), (keep & d.grey, 2.8, (*S._as_tuple(key), "other"))):
        if not sel.any():
            continue
        kw = dict(ds)
        if rings is not None:
            kw["linewidths"] = rings[sel]
        pc = ax.scatter(d.x[sel], y[sel], c=d.rgba[sel], zorder=z, **kw)
        pc.set_gid(S.gid(view, role, k2))
    if which == "main" and show_alone:
        lx, ly, ex, ey = _alone_line(d)
        if len(lx):
            lines = _mpl("matplotlib.lines")
            if d.x_kind == "numeric":
                ln = lines.Line2D(lx, ly, color=t.ink, linewidth=sc.pt(1.6), solid_joinstyle="round",
                                  solid_capstyle="round", zorder=5, path_effects=_halo(t, sc, 4.2))
                end_px = 0.0
            else:
                ln = lines.Line2D(lx, ly, linestyle="none", marker="_", markersize=sc.pt(_LEVEL_MARK_PX[0]),
                                  markeredgewidth=sc.pt(_LEVEL_MARK_PX[1]), color=t.ink, zorder=5,
                                  path_effects=_halo(t, sc, 4.2))
                end_px = 0.0
            ax.add_line(ln)
            ln.set_gid(S.gid(view, "alone_point", i))
            x0, x1 = sorted(ax.get_xlim())
            if d.x_kind == "numeric":
                # the line ends on the last value's dots: the label starts clear of them
                end_px = 0.5 * dot_px + _ring_px(d, ds, sc)
            else:
                ex, end_px = _cat_label_x(P, d, d.phi, ex, ey, dot_px)
            if np.isfinite(ex) and x0 <= ex <= x1:
                lab = P.annotate(_ALONE_LABEL, (ex, ey), offset=(S.MARK_PX["value_gap"] + end_px, 0.0), role="tick",
                                 ink="ink", ha="left", va="center", view=view, gid_role="alone_point",
                                 key=(i, "label"), zorder=6)
            else:                     # the end is outside the caller's xlim: label the last visible vertex
                vis = np.flatnonzero(np.isfinite(lx) & (lx >= x0) & (lx <= x1))
                if not len(vis):
                    lab = None
                else:
                    k = vis[-1]
                    lab = P.annotate(_ALONE_LABEL, (lx[k], ly[k]), offset=(-2.0, 9.0), role="tick", ink="ink",
                                     ha="right", va="bottom", view=view, gid_role="alone_point",
                                     key=(i, "label"), zorder=6)
            if lab is not None:
                lab.set_path_effects(_halo(t, sc, 3.0))
                lab.set_in_layout(False)
    if d.hl is not None:
        r = int(np.flatnonzero(d.ids == d.hl)[0])
        if keep[r]:
            lines = _mpl("matplotlib.lines")
            hy = float(y[r])
            if which == "main" and show_alone and np.isfinite(d.alone[r]):
                c = lines.Line2D([d.x[r], d.x[r]], [d.alone[r], hy], color=t.ink, linewidth=sc.pt(1.2), zorder=6.5)
                ax.add_line(c)
                c.set_gid(S.gid(view, "highlight", (d.hl, "line")))
            ring = lines.Line2D([d.x[r]], [hy], linestyle="none", marker="o",
                                markersize=sc.pt(S.MARK_PX["dot"] + 6), markerfacecolor="none",
                                markeredgecolor=t.ink, markeredgewidth=sc.pt(1.8), zorder=7)
            ax.add_line(ring)
            ring.set_gid(S.gid(view, "highlight", d.hl if which == "main" else (d.hl, "pair")))
            lab = P.annotate(_row_label(es, d.hl), (d.x[r], hy), offset=(9.0, 9.0), role="tick", ink="ink",
                             ha="left", va="bottom", view=view, gid_role="highlight",
                             key=(d.hl, "label") if which == "main" else (d.hl, "pair", "label"), zorder=8)
            lab.set_path_effects(_halo(t, sc, 3.0))
            lab.set_in_layout(False)


def _end_clear_px(d: _Dep, sc: S.Scale) -> float:
    """px from the end of the 'on its own' line (numeric x) to the label's gap: half a dot and its ring."""
    ds = S.dot_style(sc, int(d.keep.sum()), "light", kind="dependence")
    return 0.5 * float(np.sqrt(ds["s"])) / sc.pt(1.0) + float(ds["linewidths"]) / sc.pt(1.0)


def _ring_px(d: _Dep, ds: dict, sc: S.Scale) -> float:
    return float(np.max(d.ring_px)) if d.ring_px is not None and len(d.ring_px) else float(ds["linewidths"]) / sc.pt(1.0)


_RING_OFF = 0.5            # pitch / dot below which a dense group's dots lose their ring
_SWARM_DIRECT_MAX = 2000    # a category column with more dots than this keeps the binned offsets


def _cat_swarm(P: S.Panel, d: _Dep, y: np.ndarray, dot_px: float, ring_px: float) -> None:
    """Categorical x: a compact swarm in each column. Dots are placed in order of value
    (ties in order of the colour value), each at the offset nearest the column's centre where it does
    not cover a dot already placed (offsets on a pitch of one dot), so that equal values sit side by
    side and a few dots stay close to the centre; a column whose dots do not fit in its width
    (_CAT_HALF either side) is packed tighter, its pitch shrunk until they do, with rings thinned in
    proportion (dense groups). Sets d.x (slot + offset) and d.ring_px."""
    keep = d.keep
    xpx = P.dx(1.0)                   # data units of one px along x and y
    ypx = P.dy(1.0)
    half = _CAT_HALF / xpx            # px either side of the centre
    d.ring_px = np.full(len(d.x), ring_px)
    d.x = d.slots.astype(np.float64).copy()
    for s in np.unique(d.slots[keep]):
        idx = np.flatnonzero(keep & (d.slots == s))
        yy = np.asarray(y, dtype=np.float64)[idx]
        ok = np.isfinite(yy)
        idx, yy = idx[ok], yy[ok] / ypx
        if not len(idx):
            continue
        if len(idx) > _SWARM_DIRECT_MAX:
            d.x[idx] += S.beeswarm_offsets(yy, d.order[idx], half_height=_CAT_HALF)
            d.ring_px[idx] = 0.0
            continue
        o = np.lexsort((idx, np.nan_to_num(d.order[idx], nan=np.inf), yy))
        idx, yy = idx[o], yy[o]
        f = 1.0
        while True:
            off = _swarm_offsets(yy, f * dot_px, half)
            if off is not None or f <= 0.12:
                break
            f *= 0.8
        if off is None:              # very dense: the binned offsets, which always fit
            off = S.beeswarm_offsets(yy, d.order[idx], half_height=_CAT_HALF) / xpx
        d.x[idx] += off * xpx
        # rings thin with the overlap and vanish where dots overlap by more than half (their arcs would
        # read as a hatch; the group then reads as one band of dots of equal value)
        d.ring_px[idx] = ring_px * float(np.clip((f - _RING_OFF) / (1.0 - _RING_OFF), 0.0, 1.0))


def _swarm_offsets(yy: np.ndarray, pitch: float, half: float) -> np.ndarray | None:
    """Offsets (px) of dots at heights yy (px, sorted) on a grid of `pitch` px, each nearest 0 where no
    placed dot is closer than `pitch`; None when one would fall outside ±half."""
    n = len(yy)
    off = np.zeros(n)
    kmax = int(half // pitch) if pitch > 0 else 0
    cand = np.array([0] + [s * k for k in range(1, kmax + 1) for s in (1, -1)], dtype=np.float64) * pitch
    lo = 0
    p2 = pitch * pitch * 0.999
    for j in range(n):
        while lo < j and yy[j] - yy[lo] >= pitch:
            lo += 1
        dy2 = (yy[lo:j] - yy[j]) ** 2
        xs = off[lo:j]
        for c in cand:
            if not np.any((xs - c) ** 2 + dy2 < p2):
                off[j] = c
                break
        else:
            return None
    return off


def _cat_label_x(P: S.Panel, d: _Dep, y: np.ndarray, ex: float, ey: float, dot_px: float) -> tuple[float, float]:
    """(x, extra px) of the 'on its own' label of a categorical x: next to the last column's dash, past
    the dots of that column that sit at the label's height (not at the column's far edge)."""
    if not np.isfinite(ex):
        return ex, 0.0
    s = float(np.max(d.slots[d.keep & np.isfinite(d.alone)])) if (d.keep & np.isfinite(d.alone)).any() else ex
    dash = 0.5 * _LEVEL_MARK_PX[0] * P.dx(1.0)
    band = (0.5 * P.scale.line("tick", 1.0) / P.scale.inch(1.0) + 0.5 * dot_px + 1.0) * P.dy(1.0)
    m = d.keep & (d.slots == s) & np.isfinite(y) & (np.abs(np.asarray(y, dtype=np.float64) - ey) <= band)
    right = max(s + dash, float(d.x[m].max()) + 0.5 * dot_px * P.dx(1.0) if m.any() else s + dash)
    return right, 0.0


def _dep_legend(d: _Dep, es, t: S.Tokens, *, show_alone: bool, annotations: bool) -> list:
    """Legend entries: one dot = one row, the colour key (teal ramp or the categories, grey for other
    or missing), the 'on its own' line and the gap note (the groups of _dep_legend_groups, in order)."""
    a, b = _dep_legend_groups(d, es, t, show_alone=show_alone, annotations=annotations)
    return a + b


def _dep_legend_groups(d: _Dep, es, t: S.Tokens, *, show_alone: bool, annotations: bool) -> tuple[list, list]:
    """(the colour key: dots of the categories or the ramp, grey; the line: 'on its own', the gap
    note, the highlighted row): two legend rows when they do not share one."""
    g = es.guarantees
    sub = (lambda k: g.get(k)) if annotations else (lambda k: None)
    dot = {"none": t.slate, "numeric": t.teal[2], "categorical": t.slate}[d.colour_kind]
    # the subtitle says one dot per row; the annotated figure keeps an entry for the values' label
    out = [S.LegendEntry(("dot", dot), "one row", sub("values"))] if annotations else []
    if d.colour_kind == "numeric":
        out.append(S.LegendEntry("ramp", d.partner_name_short))
    elif d.colour_kind == "categorical":
        out += [S.LegendEntry(("dot", c), lab) for c, lab in d.key_entries]
    if d.grey_label:
        out.append(S.LegendEntry(("dot", t.other), d.grey_label))
    line = []
    if show_alone:
        line.append(S.LegendEntry("line", _ALONE_LABEL, sub("alone")))
        line.append(S.LegendEntry(("text", "↕", "ink2"), GAP_NOTE))
    if d.hl is not None:
        line.append(S.LegendEntry("open", _row_label(es, d.hl)))
    return out, line


def _dep_legend_rows(frame, x: float, y: float, width: float, groups: tuple[list, list], *,
                     draw: bool = True) -> float:
    """The legend in one row when it fits, else the colour key in one row and the line entries in the
    next (each wraps, balanced, only when it alone is wider than `width`): no orphan entry from one
    group under the other. Returns the y below."""
    a, b = groups
    entries = a + b
    if not entries:
        return y
    gap = frame.scale.inch(S._SPACE_PX["legend_gap"])
    total = sum(S._entry_width(frame, e) for e in entries) + gap * (len(entries) - 1)
    if total <= width or not a or not b:
        if not draw:
            return S.legend_row(frame, x, y, width, entries, draw=False)
        return _legend_part(frame, x, y, width, entries, 0, VIEW_DEPENDENCE)
    space = frame.scale.inch(S._SPACE_PX["legend_line"])
    if not draw:
        y = S.legend_row(frame, x, y, width, a, draw=False) + space
        return S.legend_row(frame, x, y, width, b, draw=False)
    y = _legend_part(frame, x, y, width, a, 0, VIEW_DEPENDENCE) + space
    return _legend_part(frame, x, y, width, b, len(a), VIEW_DEPENDENCE)


def _dep_texts(d: _Dep, es, short_name: str) -> dict[str, str]:
    unit = es.output_words.short
    n = int(d.keep.sum())
    title = (f"Contribution of {d.name}, by {d.name}" if d.x_kind == "numeric"
             else f"Contribution of {d.name}, by category")
    sub = f"{n:,} rows, one dot each, on the {unit} scale."
    if d.colour_kind != "none":
        sub += (f" Colour: {d.partner_name}, its strongest partner." if d.why and "largest" in d.why
                else f" Colour: {d.partner_name}.")
    x_title = d.name if d.x_kind == "numeric" else f"{d.name} (categories ordered by mean contribution)"
    return {"title": title, "subtitle": sub, "heading": f"Contribution of {short_name} to the {unit}",
            "pair_heading": None if d.pj is None else f"Pair index with {d.pj_short} ({unit})",
            "x_title": x_title}


def _dep_notes(d: _Dep, es, show_alone: bool, title: str | None = None) -> str:
    shows = (f"{d.name}'s contribution against its value, one dot per row"
             + ("; the line: on its own" if show_alone else "") + (f"; {d.why}" if d.why else "") + ".")
    extra = _wrap_sentences(d.remarks)
    if extra:
        shows += " " + extra[0].upper() + extra[1:]
    return _notes.global_notes(es, VIEW_DEPENDENCE, truncated=d.shortened, shows=shows[:-1] if shows.endswith(".")
                               else shows, title=title)


def _x_tick_layout(d: _Dep, sc: S.Scale, ax_w: float, xlim: tuple[float, float]) -> tuple[bool, float]:
    """Categorical x: (rotate the tick labels by 90°, room they take below the axes in inches)."""
    if d.ticks is None:
        return False, sc.inch(6) + sc.line("tick", 1.2)
    ticks, labels = d.ticks
    slot = ax_w / max(xlim[1] - xlim[0], 1e-9)
    widest = max(S.text_width(s, sc.size("tick")) for s in labels)
    if widest <= slot - sc.inch(8):
        return False, sc.inch(6) + sc.line("tick", 1.2)
    return True, sc.inch(6) + widest + sc.inch(2)


def _set_cat_ticks(P: S.Panel, d: _Dep, rotate: bool) -> None:
    ax, sc, t = P.ax, P.scale, P.tokens
    ticks, labels = d.ticks
    ax.set_xticks(ticks, labels)
    ax.tick_params(axis="x", length=0, labelcolor=t.ink2, labelsize=sc.size("tick"), pad=sc.pt(6),
                   labelfontfamily=S.font_family())
    if rotate:
        for lab in ax.get_xticklabels():
            lab.set_rotation(90)
            lab.set_horizontalalignment("center")
            lab.set_verticalalignment("top")
            lab.set_rotation_mode("default")


def _x_title(P: S.Panel, text: str, below_in: float):
    """Axis title below the tick labels (rotated category labels included), left-aligned with the plot."""
    text, dx_px = S.fit_axis_text(P, text)
    return P.annotate(text, (0.0, 0.0), xycoords="axes fraction", offset=(dx_px, -(below_in / P.scale.inch(1) + 7.0)),
                      role="axis", ink="ink2", ha="left", va="top", view=VIEW_DEPENDENCE, gid_role="axis_title", key=0)


def _dep_xlim(d: _Dep, sc: S.Scale, ax_w: float, show_alone: bool, xlim) -> tuple[float, float]:
    if xlim is not None:
        return tuple(float(v) for v in xlim)
    lab = [(e, S.text_width(_ALONE_LABEL, sc.size("tick"))) for e in [_alone_line(d)[2]]
           if show_alone and np.isfinite(e)]
    gap, pad = sc.inch(S.MARK_PX["value_gap"]), sc.inch(10)
    if d.x_kind == "numeric":
        gap += sc.inch(_end_clear_px(d, sc))
        pts = d.x[d.keep]
        return S.fit_xlim(pts, ax_w, right=lab, gap=gap, pad=pad)
    last = max(d.ticks[0]) if d.ticks and d.ticks[0] else 0.0
    return S.fit_xlim([-0.55, last + 0.55], ax_w, right=lab, gap=gap, pad=0.0)


def dependence(es: "ExplanationSet", feature: int | str, *, color: int | str | None = "auto",
               show_alone: bool = True, show_pair: bool = False, rows: RowSelector | None = None,
               highlight: int | None = None, ax=None, width: float | None = None, title: bool = True,
               xlim: tuple[float, float] | None = None, theme: Theme = "auto", annotations: bool = False,
               notes: bool = True, show: bool = False):
    """Contribution against feature value, the 'on its own' line, partner colour, pair panel.

    One dot per row at (feature value, contribution), coloured by the colour partner: the feature with
    the largest mean |pair index| with this one (``color="auto"``; a name forces it, None disables it),
    on the teal ramp (numeric, 2nd-98th percentile) or in the categorical colours (grey for other and
    missing). With ``show_alone`` the part the feature gives on its own is a thin ink line through the
    observed values, labelled at its end clear of the dots; the gap from the line to a dot is the
    feature's interactions. A categorical x draws a compact swarm per category (equal values side by
    side, thinner rings in dense groups) with one short ink dash at its level. ``show_pair`` adds a panel below with the per-row
    pair index of the feature and its partner (tiers 'full' and 'index'; otherwise the ValueError of
    the pair store). The partner, why it was chosen, the method and the guarantee labels are printed
    as notes (``fig.notes``; ``notes=False`` prints nothing) and drawn only with ``annotations=True``.
    ``ax`` is one Axes, or two (main, pair panel) with ``show_pair``. Zero model calls.
    """
    width = S.check_width(width, VIEW_DEPENDENCE, ax)
    t = S.tokens(theme)
    if ax is None:
        sc = S.Scale(S.WIDTH) if width is None else S.Scale.fixed()
    else:
        first = ax if hasattr(ax, "plot") and not isinstance(ax, (list, tuple, np.ndarray)) else np.ravel(
            np.asarray(ax, dtype=object))[0]
        sc = S.Scale.of(first.figure)
    d = _dependence_data(es, feature, color, show_pair, rows, highlight, t, sc)
    budget = sc.inch(_LABEL_BUDGET_PX)
    names = [d.name] + ([d.partner_name] if d.partner_name else []) + (
        [es.feature_names[d.pj]] if d.pj is not None else [])
    short, cut = _fit_names(names, budget, sc, role="axis")
    d.shortened = cut + d.shortened
    d.partner_name_short = short[1] if d.partner_name else None
    d.pj_short = short[-1] if d.pj is not None else None
    words = _dep_texts(d, es, short[0])
    with S.rc(t.name):
        if ax is None:
            fig = _dependence_canvas(d, es, t, words, show_alone=show_alone, xlim=xlim, annotations=annotations,
                                     width=width, draw_title=bool(title))
        else:
            axes = _axes_list(ax, 2 if show_pair else 1, "dependence" + (" with show_pair" if show_pair else ""))
            fig = _dependence_axes(d, es, t, sc, axes, words, show_alone=show_alone, xlim=xlim,
                                   annotations=annotations)
    _notes.emit(fig, _dep_notes(d, es, show_alone, None if title else _notes.header_line(words["title"],
                                                                                          words["subtitle"])), notes)
    return S.finish(fig, show=show)


def _dependence_canvas(d: _Dep, es, t: S.Tokens, words: dict, *, show_alone: bool, xlim, annotations: bool,
                       width: float | None = None, draw_title: bool = True):
    cv = S.Canvas(S.WIDTH, t) if width is None else S.Canvas(width, t, scale=S.Scale.fixed())
    sc = cv.scale
    x0, width = cv.margin, cv.content_width
    if sc.floor > 0:            # width=: the panel headings are cut in the middle to the width (notes: full)
        words = {**words, **{k: S._cut_middle(words[k], width, sc.size("axis"))
                             for k in ("heading", "pair_heading") if words.get(k)}}
    y = cv.margin
    if draw_title:          # title=False: no title and subtitle, the legend at the top margin
        y = S.title_block(cv, x0, y, width, words["title"], words["subtitle"], view=VIEW_DEPENDENCE)
        y += sc.inch(12)
    y = _dep_legend_rows(cv, x0, y, width, _dep_legend_groups(d, es, t, show_alone=show_alone,
                                                              annotations=annotations))
    y += sc.inch(S._SPACE_PX["after_legend"])
    keep = d.keep
    h_main = sc.inch(_MAIN_PX)
    main_lim = _ylim([d.phi[keep]] + ([d.alone[keep]] if show_alone else []), h_main, sc)
    ticks_main = S.nice_ticks(*main_lim, _n_yticks(sc, h_main))
    pair = d.pair_y is not None
    if pair:
        py = d.pair_y[keep]
        pair_lim = _ylim([py], sc.inch(_PAIR_PX), sc)
        if not np.any(py != 0.0):        # all at the rounding level: no 1e-17 autoscaled axis
            s_ = float(np.nanmax(np.abs(d.phi[keep]))) if keep.any() else 1.0
            s_ = 0.1 * s_ if np.isfinite(s_) and s_ > 0 else 1.0
            pair_lim = (-s_, s_)
        h_pair = sc.inch(_PAIR_PX)
        ticks_pair = S.nice_ticks(*pair_lim, _n_yticks(sc, h_pair))
    ytw = max(S.ytick_width(sc, ticks_main), S.ytick_width(sc, ticks_pair) if pair else 0.0)
    left = x0 + ytw
    ax_w = cv.width - cv.margin - left
    lim = _dep_xlim(d, sc, ax_w, show_alone, xlim)
    rotate, below = _x_tick_layout(d, sc, ax_w, lim)
    # main panel: heading (its unit), then the axes
    cv.text(x0, y, words["heading"], "axis", ink="ink2", view=VIEW_DEPENDENCE, gid_role="axis_title", key="y")
    y += sc.line("axis", 1.25) + sc.inch(_HEAD_GAP_PX)
    M = cv.panel(left, y, ax_w, h_main, xlim=lim, ylim=main_lim)
    y += h_main
    panels = [M]
    if pair:
        y += sc.inch(_PANEL_GAP_PX)
        cv.text(x0, y, words["pair_heading"], "axis", ink="ink2", view=VIEW_DEPENDENCE, gid_role="axis_title",
                key="pair")
        y += sc.line("axis", 1.25) + sc.inch(_HEAD_GAP_PX)
        Pp = cv.panel(left, y, ax_w, h_pair, xlim=lim, ylim=pair_lim, sharex=M.ax)
        y += h_pair
        panels.append(Pp)
    bottom = panels[-1]
    _dep_axes_ticks(d, panels, rotate)
    _x_title(bottom, words["x_title"], below)
    y += below + sc.inch(7) + sc.line("axis", 1.25)
    _dep_marks(M, d, d.phi, show_alone=show_alone, which="main", es=es, t=t)
    if pair:
        _dep_marks(panels[1], d, d.pair_y, show_alone=False, which="pair", es=es, t=t)
    if annotations:
        y += sc.inch(4)
        paras = ([f"Colour partner chosen by the pair index ({_R._pair_label(es)})."] if d.why and "largest" in d.why
                 else []) + [es.text()]
        y = S.caption_block(cv, x0, y, width, paras, view=VIEW_DEPENDENCE)
        y += sc.inch(12)
        y = S.verdict_card(cv, x0, y, width, es.verdict.headline, warning=es.verdict.n_warned > 0,
                           view=VIEW_DEPENDENCE)
    return cv.close(y)


def _dep_axes_ticks(d: _Dep, panels: list, rotate: bool) -> None:
    """x ticks on the bottom panel (numeric: round ticks, no vertical grid; categorical: the category
    names), y ticks with a horizontal grid and zero line on every panel."""
    bottom = panels[-1]
    if d.x_kind == "numeric":
        S.set_xticks(bottom, zero=False, view=VIEW_DEPENDENCE)
    else:
        _set_cat_ticks(bottom, d, rotate)
    for P in panels:
        P.ax.xaxis.grid(False)
        S.set_yticks(P, n=_n_yticks(P.scale, P.size()[1]), view=VIEW_DEPENDENCE)
    for P in panels[:-1]:
        P.ax.tick_params(axis="x", labelbottom=False)


def _dependence_axes(d: _Dep, es, t: S.Tokens, sc: S.Scale, axes: list, words: dict, *, show_alone: bool,
                     xlim, annotations: bool):
    """The view in the caller's axes: styled axes, y limits and ticks, category ticks, headings and the
    legend above the main axes (Frame.on_axes, never wider than the axes), axis title; then the layout
    is settled, the x-limits fitted, and the marks drawn."""
    fig = axes[0].figure
    pair = d.pair_y is not None
    if pair:
        axes[1].sharex(axes[0])
    panels = []
    keep = d.keep
    for a in axes:
        S.style_axes(a, t, sc)
        panels.append(S.Panel(a, t, sc))
    main_lim = _ylim([d.phi[keep]] + ([d.alone[keep]] if show_alone else []), panels[0].size()[1], sc)
    panels[0].ax.set_ylim(*main_lim)
    if pair:
        py = d.pair_y[keep]
        lim = _ylim([py], panels[1].size()[1], sc)
        if not np.any(py != 0.0):
            s_ = float(np.nanmax(np.abs(d.phi[keep]))) if keep.any() else 1.0
            s_ = 0.1 * s_ if np.isfinite(s_) and s_ > 0 else 1.0
            lim = (-s_, s_)
        panels[1].ax.set_ylim(*lim)
    bottom = panels[-1]
    rotate = False
    if d.x_kind == "categorical":
        lim = _dep_xlim(d, sc, bottom.size()[0], show_alone, xlim)
        for P in panels:
            P.ax.set_xlim(*lim)
        rotate, _ = _x_tick_layout(d, sc, bottom.size()[0], lim)
    elif xlim is not None:
        panels[0].ax.set_xlim(*xlim)
    _dep_axes_ticks(d, panels, rotate)
    if d.x_kind == "numeric":
        S.axis_title(bottom, words["x_title"], view=VIEW_DEPENDENCE)
    else:
        _x_title(bottom, words["x_title"], _x_tick_layout(d, sc, bottom.size()[0], bottom.ax.get_xlim())[1])
    _settle(fig)
    gap = sc.inch(8)
    for k, P in enumerate(panels):
        fr = S.Frame.on_axes(P.ax, t, sc)
        w = 0.95 * P.size()[0]
        head = words["heading"] if k == 0 else words["pair_heading"]
        hh = sc.line("axis", 1.25)
        fr.text(0.0, -(hh + sc.inch(_HEAD_GAP_PX)), head, "axis", ink="ink2", view=VIEW_DEPENDENCE, gid_role="axis_title",
                key="y" if k == 0 else "pair")
        if k == 0:
            groups = _dep_legend_groups(d, es, t, show_alone=show_alone, annotations=annotations)
            lh = _dep_legend_rows(fr, 0.0, 0.0, w, groups, draw=False)
            _dep_legend_rows(fr, 0.0, -(hh + gap + sc.inch(10) + lh), w, groups)
    if d.x_kind == "numeric" and xlim is None:
        labs = [(e, _ALONE_LABEL) for e in [_alone_line(d)[2]] if show_alone and np.isfinite(e)]
        panels[0].fit_xlim(d.x[keep], right=labs, role="tick", weight="normal", ticks=True, zero=False,
                           pad_px=10.0, view=VIEW_DEPENDENCE)
        if labs:                     # the label starts half a dot past the line's end: room for that too
            lo, hi = panels[0].ax.get_xlim()
            panels[0].ax.set_xlim(lo, hi + _end_clear_px(d, sc) * panels[0].dx(1.0))
        for P in panels:
            P.ax.xaxis.grid(False)
            S.set_yticks(P, n=_n_yticks(sc, P.size()[1]), view=VIEW_DEPENDENCE)
        for P in panels[:-1]:
            P.ax.tick_params(axis="x", labelbottom=False)
    _settle(fig)
    _dep_marks(panels[0], d, d.phi, show_alone=show_alone, which="main", es=es, t=t)
    if pair:
        _dep_marks(panels[1], d, d.pair_y, show_alone=False, which="pair", es=es, t=t)
    return fig


# ------------------------------------------------------------------ interaction matrix
def _cell_string(v: float, top: float, signed: bool = False) -> str:
    """A matrix cell's number: every cell of one matrix has the decimals that give the scale's top two
    significant figures, so 0.0041 reads "0.004" next to 0.091 and storage noise (1e-7) reads "0"."""
    if not np.isfinite(v):
        return ""
    if not (np.isfinite(top) and top > 0.0):
        return "0"
    dec = int(min(12, max(0, 1 - int(np.floor(np.log10(top))))))
    r = round(float(v), dec)
    if r == 0.0:
        return "0"
    body = f"{abs(r):.{dec}f}"
    if r < 0:
        return "−" + body
    return ("+" + body) if signed else body


_KIND_HEAD = {"abs": "Mean |pair index|", "signed": "Mean signed pair index"}
_TABLE_HEAD = ("mean index", "same sign")


@dataclass
class _Mat:
    """What the interaction view draws, computed once."""

    es: Any
    im: Any
    shown: np.ndarray
    panels: list[str]
    vals: dict[str, np.ndarray]          # 'abs' / 'signed': (k, k) over the shown features, 0 at rounding level
    vmax: float
    top_pairs: list[tuple[int, int]]
    ring: list[tuple[int, int]]          # (row position, column position) in the shown order, row > column
    hl: int | None
    remarks: list[str] = field(default_factory=list)
    shortened: list[tuple[str, str]] = field(default_factory=list)


def _ring_pairs(es: "ExplanationSet", h: int, shown: np.ndarray, level: float) -> list[tuple[int, int]]:
    """Positions (row > column, in the shown order) of the three largest |pair index| of row h among the
    shown features (ValueError of the pair store when per-row tables are not kept)."""
    T = np.abs(es.pairs.table(h, "index"))
    sub = T[np.ix_(shown, shown)]
    iu, ju = np.triu_indices(len(shown), 1)
    o = np.argsort(-sub[iu, ju], kind="stable")[:3]
    return [(int(ju[q]), int(iu[q])) for q in o if sub[iu[q], ju[q]] >= level and sub[iu[q], ju[q]] > 0]


def _matrix_data(es, kind, max_display, top, rows, highlight) -> _Mat:
    if kind not in ("abs", "signed", "both"):
        raise ValueError(f"kind must be 'abs', 'signed' or 'both', not {kind!r}")
    if int(max_display) < 1:
        raise ValueError("max_display must be at least 1")
    im = _R.interaction_matrix(es, rows=rows, top=top)      # tier errors pass through unchanged
    ids = _R._row_ids(es, rows)
    hl = _highlight(es, highlight, ids)
    imp = _R.importance(es, rows=rows, ci=None)
    shown = np.asarray(imp.order[:int(max_display)], dtype=np.int64)
    level = _pair_level(es, ids)
    ring = _ring_pairs(es, hl, shown, level) if hl is not None else []
    sub_abs = im.mean_abs[np.ix_(shown, shown)].copy()
    sub_signed = im.mean_signed[np.ix_(shown, shown)].copy()
    with np.errstate(invalid="ignore"):
        sub_abs[np.abs(sub_abs) < level] = 0.0
        sub_signed[np.abs(sub_signed) < level] = 0.0
    fin = sub_abs[np.isfinite(sub_abs)]
    vmax = float(fin.max()) if fin.size else 0.0
    top_pairs = [(a, b) for a, b in im.top_pairs if im.mean_abs[a, b] >= level and im.mean_abs[a, b] > 0]
    panels = ["abs"] if kind == "abs" else ["signed"] if kind == "signed" else ["abs", "signed"]
    m = _Mat(es=es, im=im, shown=shown, panels=panels, vals={"abs": sub_abs, "signed": sub_signed}, vmax=vmax,
             top_pairs=top_pairs, ring=ring, hl=hl)
    n = len(es.feature_names)
    if n > len(shown):
        m.remarks.append(f"{n - len(shown):,} features not shown; es.to_pandas(\"pairs\") has all")
    below = len(im.top_pairs) - len(top_pairs)
    if below and len(im.top_pairs):
        rest = [im.mean_abs[a, b] for a, b in im.top_pairs if (a, b) not in top_pairs]
        word = "no pair" if not top_pairs else "no other pair"
        m.remarks.append(f"{word} interaction above rounding level (largest mean |index| {fmt_sig(max(rest), 2)})")
    if im.d3_rows:
        m.remarks.append(f"pair check D3 fired in {im.d3_rows:,} rows")
    return m


def _tile_colour(m: _Mat, kind: str, v: float, t: S.Tokens) -> str:
    mpl = _mpl()
    top = m.vmax if m.vmax > 0 else 1.0
    if kind == "abs":
        return mpl.colors.to_hex(S.slate_cmap(t.name)(float(np.clip(v / top, 0.0, 1.0))))
    return mpl.colors.to_hex(S.signed_cmap(t.name)(float(np.clip(0.5 + 0.5 * v / top, 0.0, 1.0))))


def _matrix_legend(m: _Mat, t: S.Tokens, annotations: bool) -> list:
    plabel = m.im.guarantees.get("mean_abs", _R._pair_label(m.es)) if annotations else None
    top = m.vmax
    out = []
    if "abs" in m.panels:
        out.append(S.LegendEntry(("scale", tuple(t.slate_ramp), "0", fmt_sig(top, 2)), "mean |pair index|",
                                 plabel))
    if "signed" in m.panels:
        out.append(S.LegendEntry(("scale", (t.down, t.neutral, t.up), fmt_sig(-top, 2), fmt_sig(top, 2, signed=True)),
                                 "mean pair index", plabel if "abs" not in m.panels else None))
    if m.hl is not None and m.ring:
        out.append(S.LegendEntry("open", f"{_row_label(m.es, m.hl)}: its three largest |pair index|"))
    return out


# ---- cell numbers: all or none, at 10 px or more, 4.5:1 on their tile
_NUMBER_PX = (S.TYPE_PX["small"], 10.0)   # sizes tried for the cell numbers, display px
_NUMBER_PAD_PX = 3.0        # least room on each side of a cell number, inside the tile (gutter excluded)


def _number_cells(m: _Mat, kind: str, annotations: bool) -> dict[tuple[int, int], str]:
    """{(r, c): text} of the cells that carry a number: every cell with annotations=True, else those at or
    above NUMBER_SHARE of the largest (r, c are matrix positions: row r + 1 and column c of the shown)."""
    vals, top = m.vals[kind], m.vmax
    out: dict[tuple[int, int], str] = {}
    if not top > 0:
        return out
    S_ = len(m.shown) - 1
    for r in range(S_):
        for c in range(r + 1):
            v = float(vals[r + 1, c])
            if np.isfinite(v) and (annotations or abs(v) >= NUMBER_SHARE * top):
                out[(r, c)] = _cell_string(v, top, kind == "signed")
    return out


def _number_px(texts: Sequence[str], cell_in: float, sc: S.Scale) -> float | None:
    """The type size (display px) at which every one of `texts` fits its cell (the largest of _NUMBER_PX),
    or None: then no cell carries a number (the Top pairs list and the table have them)."""
    if not texts:
        return None
    room = cell_in - sc.inch(S.MARK_PX["gutter"] + 2 * _NUMBER_PAD_PX)
    for px in _NUMBER_PX:
        if max(S.text_width(s, sc.font(px)) for s in texts) <= room:
            return px
    return None


def _numbers_fit(m: _Mat, cell_in: float, sc: S.Scale, annotations: bool) -> bool:
    return all(_number_px(list(_number_cells(m, kind, annotations).values()), cell_in, sc) is not None
               for kind in m.panels if _number_cells(m, kind, annotations))


# ---- layout
_FIG_WIDTH = 9.75           # inches: the matrix and the Top pairs side by side
_SIDE_MAX = 20              # side by side up to this many features, stacked beyond
_ROW_BUDGET_PX = (150.0, 200.0)   # row and pair labels cut in the middle beyond this (side by side, other layouts)
_SIDE_BUDGETS_PX = (150.0, 100.0)  # side by side: label budgets tried in turn before the layout is given up
_COL_BUDGET_PX = (120.0, 150.0)   # vertical column labels: the same, shorter, so that the figure stays low
_LIST_PITCH_PX = 36.0       # Top pairs: row pitch of the two-line pair rows
_BARS_PX = (120.0, 260.0)   # Top pairs: least and most room for the bars and their value labels
_CELL_FILL_PX = 60.0        # side by side: cells grow up to this to fill the height of a taller list
_LABEL_NEED_PX = {"label": _CELL_LABEL_PX, "small": _CELL_MIN_PX}
_LIST_RESERVE_PX = 100.0    # caller's list axes: heading, column headers and axis title
_GAP_MAX_PX = 72.0          # side by side: spare width widens the gap between the blocks up to this


@dataclass
class _Plan:
    """Geometry of the interaction figure in inches."""

    mode: str                  # 'side' (matrices and list in one row), 'below' (list below), 'stacked'
    cell: float
    role: str                  # label role of the matrices
    names: list[str]           # fitted row names of the shown features
    cols: list[str]            # fitted column names (shorter budget)
    label_col: float           # matrix label column (with the gap)
    S_: int                    # matrix columns (shown features - 1)
    cell_room: float = 0.0     # side: the largest cell the width allows
    budget_px: float = _ROW_BUDGET_PX[1]     # row and pair labels are cut in the middle beyond this
    cut: list = field(default_factory=list)


def _list_parts(m: _Mat, sc: S.Scale, budget_px: float = _LABEL_BUDGET_PX):
    """Fitted pair labels, their column width, the number columns and their width."""
    es, im = m.es, m.im
    budget = sc.inch(budget_px)
    a_names, a_cut = _fit_names([es.feature_names[a] for a, _ in m.top_pairs], budget, sc)
    b_names, b_cut = _fit_names([es.feature_names[b] for _, b in m.top_pairs], budget, sc, prefix="× ")
    col = max([S.label_width(sc, n) for n in a_names] + [S.label_width(sc, n, prefix="× ") for n in b_names] + [0.0])
    cols = [(_TABLE_HEAD[0], [fmt_sig(im.mean_signed[a, b], 2, signed=True) for a, b in m.top_pairs]),
            (_TABLE_HEAD[1], [fmt_pct(im.same_sign[a, b]) if np.isfinite(im.same_sign[a, b]) else "–"
                              for a, b in m.top_pairs])]
    _, cols_w = S.columns_width(sc, cols)
    return a_names, b_names, col, cols, cols_w, a_cut + b_cut


def _names_for(m: _Mat, sc: S.Scale, role: str, budget_px: float):
    return _fit_names([m.es.feature_names[s] for s in m.shown], sc.inch(budget_px), sc, role=role)


def _plan(m: _Mat, sc: S.Scale, content: float, annotations: bool, given: bool = False) -> _Plan:
    """Side by side (matrices, then the Top pairs at their right) up to _SIDE_MAX features when the cells
    reach the label size; else the matrices in one row with the list below (kind='both'), else
    stacked. With annotations=True every cell carries a number, so a layout whose cells cannot hold
    them is passed over for a larger one."""
    nP = len(m.panels)
    with_list = bool(m.top_pairs)
    gap = sc.inch(_BLOCK_GAP_PX)
    lgap = sc.inch(S.MARK_PX["label_gap"])
    k = len(m.shown)
    S_ = max(k - 1, 1)
    side_ok = with_list and k <= _SIDE_MAX
    tries = [("side", b) for b in _SIDE_BUDGETS_PX] if side_ok else []
    tries += [("below", _ROW_BUDGET_PX[1])] if nP > 1 and k <= _SIDE_MAX else []
    tries += [("stacked", _ROW_BUDGET_PX[1])]
    for mode, budget in tries:
        if mode == "side":
            _, _, pcol, _, cols_w, _ = _list_parts(m, sc, budget)
            list_w = pcol + lgap + sc.inch(_BARS_PX[0]) + cols_w
        for role in ("label", "small"):
            if given and mode != "stacked" and role == "small":
                continue        # width=: blocks side by side only with the labels at their size; else stacked
            names, cut = _names_for(m, sc, role, budget)
            cols, cut2 = _names_for(m, sc, role, min(budget, _COL_BUDGET_PX[mode != "side"]))
            L = max([S.text_width(n, sc.size(role)) for n in names] + [0.0]) + lgap
            if mode == "side":
                room = (content - list_w - gap - nP * L - (nP - 1) * gap) / (nP * S_)
            elif mode == "below":
                room = (content - nP * L - (nP - 1) * gap) / (nP * S_)
            else:
                room = (content - L) / S_
            cell = min(room, sc.inch(_CELL_MAX_PX))
            if cell < sc.inch(max(_LABEL_NEED_PX[role], _CELL_ROW_PX if mode == "below" else 0.0)):
                continue
            if annotations and mode != "stacked" and not _numbers_fit(m, cell, sc, annotations):
                break
            return _Plan(mode, cell, role, names, cols, L, S_, room, budget, cut + cut2)
    names, cut = _names_for(m, sc, "small", _ROW_BUDGET_PX[1])
    cols, cut2 = _names_for(m, sc, "small", _COL_BUDGET_PX[1])
    L = max([S.text_width(n, sc.size("small")) for n in names] + [0.0]) + lgap
    room = (content - L) / S_
    return _Plan("stacked", min(room, sc.inch(_CELL_MAX_PX)), "small", names, cols, L, S_, room, _ROW_BUDGET_PX[1], cut + cut2)


def _clamp_shown(m: _Mat, sc: S.Scale, content: float) -> None:
    """Show at most the features whose cells reach _CELL_MIN_PX in the stacked layout (more cannot be
    labelled without overlap); the rest are reported in the notes."""
    lgap = sc.inch(S.MARK_PX["label_gap"])
    names, _ = _names_for(m, sc, "small", _ROW_BUDGET_PX[1])
    L = max([S.text_width(n, sc.size("small")) for n in names] + [0.0]) + lgap
    fit = int((content - L) // sc.inch(_CELL_MIN_PX)) + 1
    _keep_shown(m, fit, "the width")


def _keep_shown(m: _Mat, fit: int, room: str) -> None:
    """Keep the first `fit` shown features (when fewer than shown and at least 2); the notes say so."""
    k = len(m.shown)
    if k > fit >= 2:
        n = len(m.es.feature_names)
        m.shown = m.shown[:fit]
        for key in ("abs", "signed"):
            m.vals[key] = m.vals[key][:fit, :fit]
        fin = m.vals["abs"][np.isfinite(m.vals["abs"])]
        m.vmax = float(fin.max()) if fin.size else 0.0
        m.ring = [(r, c) for r, c in m.ring if r < fit and c < fit]
        m.remarks = [s for s in m.remarks if "features not shown" not in s]
        m.remarks.insert(0, f"{n - fit:,} features not shown (at most {fit} fit {room}); "
                            "es.to_pandas(\"pairs\") has all")


def _caller_role(k: int) -> str:
    return "small" if k > 12 else "label"


def _caller_fit(m: _Mat, axes: list, t: S.Tokens) -> int | None:
    """In a caller's axes: the number of features whose cells reach the label line (row labels would
    overlap below it), when fewer than shown; else None."""
    k = len(m.shown)
    if k < 3:
        return None
    sc = S.Scale.of(axes[0].figure)
    side = S.Panel(axes[0], t, sc).size()[0]
    if side / (k - 1) >= sc.inch(_LABEL_NEED_PX[_caller_role(k)]) - 1e-9:
        return None
    fit = int(side // sc.inch(_LABEL_NEED_PX["small"])) + 1
    if fit <= 12:
        fit = min(12, int(side // sc.inch(_LABEL_NEED_PX["label"])) + 1)
    return fit if 2 <= fit < k else None


def _draw_matrix(M: S.Panel, m: _Mat, kind: str, names: Sequence[str], cols: Sequence[str], role: str,
                 cell_in: float, annotations: bool, t: S.Tokens, *, labels: bool = True) -> int:
    """Lower-triangle tiles (rounded, 2 px gutters) with row labels at the left and vertical column
    labels below; numbers on the cells at or above NUMBER_SHARE of the largest (all with annotations)
    when every one of them fits at 10 px or more, else on none. Rings of the highlighted row. Returns
    the number of cell numbers left out for room (all of them, or 0)."""
    patches = _mpl("matplotlib.patches")
    sc = M.scale
    ax = M.ax
    ax.set_xticks([])
    ax.xaxis.grid(False)
    ax.yaxis.grid(False)
    shown = m.shown
    k = len(shown)
    S_ = k - 1
    vals = m.vals[kind]
    numbered = _number_cells(m, kind, annotations)
    px = _number_px(list(numbered.values()), cell_in, sc)
    for r in range(S_):
        a = int(shown[r + 1])
        for c in range(r + 1):
            b = int(shown[c])
            v = float(vals[r + 1, c])
            if not np.isfinite(v):
                continue
            text = numbered.get((r, c)) if px is not None else None
            arts = S.matrix_tile(M, r, c, _tile_colour(m, kind, v, t), text=text, view=VIEW_MATRIX, key=(a, b, kind))
            if text is not None and px != S.TYPE_PX["small"]:
                arts[-1].set_fontsize(sc.font(px))
    for rr, cc in m.ring:
        r, c = rr - 1, cc
        if not 0 <= r < S_ or not 0 <= c <= r:
            continue
        gx, gy = 0.5 * S.MARK_PX["gutter"] * M.dx(), 0.5 * S.MARK_PX["gutter"] * M.dy()
        rx = S.MARK_PX["tile_radius"] * M.dx()
        ry = S.MARK_PX["tile_radius"] * M.dy()
        p = patches.FancyBboxPatch((c - 0.5 + gx, r - 0.5 + gy), 1 - 2 * gx, 1 - 2 * gy,
                                   boxstyle=f"round,pad=0,rounding_size={rx}",
                                   mutation_aspect=ry / rx if rx > 0 else 1.0, facecolor="none", edgecolor=t.ink,
                                   linewidth=sc.pt(2.0), zorder=4)
        ax.add_patch(p)
        p.set_gid(S.gid(VIEW_MATRIX, "highlight", (int(shown[rr]), int(shown[cc]), kind)))
    if labels:
        _matrix_labels(M, m, kind, names, cols, role)
    return len(numbered) if px is None else 0


def _matrix_labels(M: S.Panel, m: _Mat, kind: str, names: Sequence[str], cols: Sequence[str], role: str) -> None:
    """Row labels right-aligned left of the matrix, vertical column labels below it (a 45° label's box
    would cover its neighbours', so the layout could not be checked)."""
    shown = m.shown
    S_ = len(shown) - 1
    gap = S.MARK_PX["label_gap"]
    for r in range(S_):
        M.annotate(names[r + 1], (0.0, r), xycoords=("axes fraction", "data"), offset=(-gap, 0.0), role=role,
                   ink="ink", ha="right", va="center", view=VIEW_MATRIX, gid_role="label",
                   key=(kind, "row", int(shown[r + 1])))
    for c in range(S_):
        M.annotate(cols[c], (c, S_ - 0.5), offset=(0.0, -6.0), role=role, ink="ink", ha="center", va="top",
                   rotation=90, view=VIEW_MATRIX, gid_role="label", key=(kind, "col", int(shown[c])))


def _col_label_room(cols: Sequence[str], role: str, sc: S.Scale) -> float:
    """Inches below a matrix taken by its vertical column labels."""
    return sc.inch(6) + max([S.text_width(n, sc.size(role)) for n in cols[:-1]] + [0.0]) + sc.inch(2)


def _draw_bars(L: S.Panel, m: _Mat, pitch: float = S.ROW_PX["pair"]) -> None:
    """Top pairs: slate bars of mean |pair index| from 0 with that value printed (the quantity on the
    axis), semibold, at a fixed gap past the bar end (thinner on a compact Scale)."""
    for k, (a, b) in enumerate(m.top_pairs):
        S.bar_row(L, (k + 0.5) * pitch, float(m.im.mean_abs[a, b]), thick_px=L.scale.mark("net"), palette="slate",
                  signed=False, view=VIEW_MATRIX, key=(a, b))


def _list_labels(L: S.Panel, m: _Mat, a_names, b_names, cols, unit: str, pitch: float = S.ROW_PX["pair"]) -> None:
    """Two-line pair labels, the right-aligned columns 'mean index' (signed) and 'same sign' right of the
    axes, and the axis title with the unit (none depends on the x-limits)."""
    ys = [(k + 0.5) * pitch for k in range(len(m.top_pairs))]
    for k, ((a, b), an, bn) in enumerate(zip(m.top_pairs, a_names, b_names)):
        S.pair_row_label(L, ys[k], (an, None), (bn, None), view=VIEW_MATRIX, key=(a, b))
    S.number_columns(L, ys, cols, inks=["ink2", "ink2"], view=VIEW_MATRIX)
    S.axis_title(L, f"Mean |pair index| ({unit})", view=VIEW_MATRIX)


def _list_fit(L: S.Panel, m: _Mat, sc: S.Scale, *, caller: bool) -> None:
    vals = [float(m.im.mean_abs[a, b]) for a, b in m.top_pairs]
    labs = [(v, fmt_sig(v, 2)) for v in vals]
    if caller:
        L.fit_xlim([0.0] + vals, right=labs, view=VIEW_MATRIX)
        return
    w = L.size()[0]
    lim = S.fit_xlim([0.0] + vals, w, right=[(v, S.text_width(s, sc.size("value"), "semibold")) for v, s in labs],
                     gap=sc.inch(S.MARK_PX["value_gap"]), pad=sc.inch(4))
    L.ax.set_xlim(*lim)
    S.set_xticks(L, view=VIEW_MATRIX)


def _matrix_texts(m: _Mat) -> dict[str, str]:
    es, im = m.es, m.im
    unit = es.output_words.short
    title = f"Which features work together, over {im.n_rows:,} rows"
    k = len(m.shown)
    what = {"abs": "Mean |pair index|", "signed": "Mean signed pair index"}
    sub = (" and ".join(what[p].lower() if i else what[p] for i, p in enumerate(m.panels))
           + f" of each pair of the {k} most important features, on the {unit} scale.")
    if "signed" in m.panels:
        sub += " Signed: warm where a pair adds more together than its two separate contributions, cool where less."
    return {"title": title, "subtitle": sub, "unit": unit}


def _matrix_notes(m: _Mat, missed: int, annotations: bool, title: str | None = None) -> str:
    k = len(m.shown)
    shows = (f"the mean absolute pair index of every pair of the {k} most important features (numbers on the "
             f"cells at or above {int(NUMBER_SHARE * 100)}% of the largest"
             + (", all cells with annotations=True" if not annotations else "") + ")")
    if "signed" in m.panels:
        shows += ", the mean signed pair index"
    if m.top_pairs:
        n = len(m.top_pairs)
        shows += ((f", and the top {n} pairs" if n > 1 else ", and the top pair")
                  + ": mean |pair index|, mean signed index and the share of rows with the same sign")
    if m.hl is not None:
        shows += f"; rings: the three largest |pair index| of {_row_label(m.es, m.hl)}"
    rem = list(m.remarks)
    if missed:
        where = "the Top pairs list and " if m.top_pairs else ""
        rem.append(f"no numbers on the cells, too small to hold them at this size ({where}es.to_pandas(\"pairs\") "
                   "have them)")
    extra = _wrap_sentences(rem)
    if extra:
        shows += ". " + extra[0].upper() + extra[1:-1]
    return _notes.global_notes(m.es, VIEW_MATRIX, truncated=m.shortened, shows=shows, title=title)


def interactions(es: "ExplanationSet", *, kind: Literal["abs", "signed", "both"] = "abs",
                 max_display: int = 20, top: int = 10, rows: RowSelector | None = None,
                 highlight: int | None = None, ax=None, width: float | None = None, compact: bool = False,
                 title: bool = True, theme: Theme = "auto", annotations: bool = False, notes: bool = True,
                 show: bool = False):
    """Interaction matrix of mean |pair index| and the top pairs.

    A lower-triangle matrix of the mean absolute pair index over rows for the ``max_display`` most
    important features (importance order), on the slate ramp, rounded tiles with 2 px gutters, its
    colour key above it; the cells at or above 45% of the largest carry their number when every one
    of them fits at 10 px or more (else no cell does, and the Top pairs list carries the numbers);
    ``annotations=True`` numbers every cell (in a larger layout when needed). ``kind="signed"`` draws
    the mean pair index instead, in the direction pair with a neutral midpoint and limits ± the
    largest mean |pair index| (never clipped, cancelling pairs pale), ``"both"`` draws both. Beside
    the matrix (up to 20 features; below it beyond) the ``top`` pairs by mean |pair index| as slate
    bars with that number printed, and right-aligned columns of the mean signed index and the share
    of rows with the same sign. Pairs at the rounding level are not listed. ``highlight=i`` rings row
    i's three largest |pair index| (per-row tables needed). Method, guarantee labels and remarks are
    printed as notes (``fig.notes``) and drawn only with ``annotations=True``. ``ax`` is a sequence of
    axes, one per panel (matrix panels then the list), or one Axes for the matrix alone (kind 'abs'
    or 'signed'). Zero model calls.
    """
    width = S.check_width(width, VIEW_MATRIX, ax)
    compact = S._check_compact(compact, ax)
    m = _matrix_data(es, kind, max_display, top, rows, highlight)
    t = S.tokens(theme)
    with S.rc(t.name):
        if ax is None:
            fig, missed = _interactions_canvas(m, t, annotations, width, compact=compact, draw_title=bool(title))
        else:
            single = hasattr(ax, "plot") and not isinstance(ax, (list, tuple, np.ndarray))
            given = 1 if single else len(np.ravel(np.asarray(ax, dtype=object)))
            want = len(m.panels) if given == len(m.panels) else len(m.panels) + 1
            axes = _axes_list(ax, want, f"interactions(kind={kind!r})")
            snap = (list(m.top_pairs), list(m.remarks), list(m.shortened))
            fig, missed = _interactions_axes(m, t, axes, annotations)
            for _ in range(3):      # cells below the label line: fewer features, then lay out again
                fit = _caller_fit(m, axes, t)
                if fit is None:
                    break
                for a in axes:
                    a.cla()
                    a._shapcub_zero = a._shapcub_yzero = None      # removed with the rest by cla()
                m.top_pairs, m.remarks, m.shortened = list(snap[0]), list(snap[1]), list(snap[2])
                _keep_shown(m, fit, "the axes")
                snap = (list(m.top_pairs), list(m.remarks), list(m.shortened))
                fig, missed = _interactions_axes(m, t, axes, annotations)
    words = _matrix_texts(m)
    _notes.emit(fig, _matrix_notes(m, missed, annotations, None if title else
                                   _notes.header_line(words["title"], words["subtitle"])), notes)
    return S.finish(fig, show=show)


def _interactions_canvas(m: _Mat, t: S.Tokens, annotations: bool, width: float | None = None, *,
                         compact: bool = False, draw_title: bool = True):
    """One composed figure: title, subtitle; then side by side (up to _SIDE_MAX features) the colour key
    above the matrix and the "Top pairs" heading above the list, the list's first row level with the
    matrix's first row; else the key across the top, the matrices, and the list below them sized to
    its content. compact=True: the Top pairs list in compact rows, the spaces between blocks tightened;
    draw_title=False: no title and subtitle."""
    given = width is not None
    if width is None:
        cv = S.Canvas(_FIG_WIDTH, t, scale=S.Scale(_FIG_WIDTH, compact=True) if compact else None)
    else:
        cv = S.Canvas(width, t, scale=dataclasses.replace(S.Scale.fixed(), compact=bool(compact)))
    sc = cv.scale
    x0, width = cv.margin, cv.content_width
    _clamp_shown(m, sc, width)
    words = _matrix_texts(m)
    y = cv.margin
    if draw_title:
        y = S.title_block(cv, x0, y, width, words["title"], words["subtitle"], view=VIEW_MATRIX)
        y += sc.space(12)
    k = len(m.shown)
    nP = len(m.panels)
    plan = _plan(m, sc, width, annotations, given) if k >= 2 else None
    if plan is not None:
        m.shortened += plan.cut
    side = plan is not None and plan.mode == "side"
    heads = nP > 1
    sec_h = S.title_block(cv, 0, 0, width, "Top pairs", title_role="section", draw=False) + sc.space(8)
    head_gap = sc.space(22)             # 'Top pairs' heading to the first row (the column headers sit there)
    entries = _matrix_legend(m, t, annotations)
    gap = sc.inch(_BLOCK_GAP_PX)
    lgap = sc.inch(S.MARK_PX["label_gap"])
    pitch = _LIST_PITCH_PX if side else sc.row("pair")
    n = len(m.top_pairs)
    list_h = sc.inch(n * pitch) + S.axis_space(sc)
    if m.top_pairs:
        budget = plan.budget_px if plan is not None else _ROW_BUDGET_PX[1]
        for b in ((budget,) if not given or side else (budget, 150.0, 120.0, 100.0, 80.0)):
            # width=: the list below keeps its bars by cutting its pair labels shorter
            a_names, b_names, pcol, cols, cols_w, cut = _list_parts(m, sc, min(b, budget))
            if width - pcol - lgap - cols_w >= sc.inch(_BARS_PX[0]):
                break
        m.shortened += cut
    cell = plan.cell if plan is not None else 0.0

    def mat_head(cell: float) -> float:
        """Height of the matrix headings (kind='both'): one line at the default width; width=: wrapped to
        the matrix block's width."""
        if not given or plan is None:
            return sec_h
        return max(S.title_block(cv, 0, 0, plan.label_col + plan.S_ * cell, _KIND_HEAD[kd], title_role="section",
                                 draw=False) for kd in m.panels) + sc.space(8)
    if side:
        # cells grow (as far as the width allows) to the height of a taller list: no dead area under the matrix
        room = _col_label_room(plan.cols, plan.role, sc)
        fill = (list_h - room) / plan.S_
        cell = max(cell, min(plan.cell_room, fill, sc.inch(_CELL_FILL_PX)))
        mat_w = nP * (plan.label_col + plan.S_ * cell) + (nP - 1) * gap
        fixed = mat_w + gap + pcol + lgap + cols_w
        spare = width - fixed - sc.inch(_BARS_PX[0])
        bars_w = sc.inch(_BARS_PX[0]) + min(max(spare, 0.0), sc.inch(_BARS_PX[1] - _BARS_PX[0]))
        spare = max(width - fixed - bars_w, 0.0)
        gap_lm = gap + min(spare, sc.inch(_GAP_MAX_PX - _BLOCK_GAP_PX))
        if given and entries and max(S._entry_width(cv, e) for e in entries) > mat_w:
            # width=: a key wider than the matrix block goes across the top, above both blocks
            key_bottom = S.legend_row(cv, x0, y, width, entries, view=VIEW_MATRIX)
            y = key_bottom + sc.space(S._SPACE_PX["after_legend"])
        else:
            key_bottom = S.legend_row(cv, x0, y, mat_w, entries, view=VIEW_MATRIX)
        tiles_top = max(key_bottom + sc.space(S._SPACE_PX["after_legend"]) + (mat_head(cell) if heads else 0.0),
                        y + sec_h + head_gap)
        list_x = x0 + mat_w + gap_lm
    else:
        y = S.legend_row(cv, x0, y, width, entries, view=VIEW_MATRIX)
        y += sc.space(S._SPACE_PX["after_legend"] + 6)
        tiles_top = y + (mat_head(cell) if heads else 0.0)
    missed = 0
    mat_bottom = tiles_top
    if plan is not None:
        side_w = plan.label_col + plan.S_ * cell
        room = _col_label_room(plan.cols, plan.role, sc)
        xs, row_top = x0, tiles_top
        for p_i, kind in enumerate(m.panels):
            if plan.mode == "stacked" and p_i > 0:
                row_top = mat_bottom + sc.space(_PANEL_GAP_PX) + (mat_head(cell) if heads else 0.0)
                xs = x0
            if heads:
                S.title_block(cv, xs, row_top - mat_head(cell), side_w, _KIND_HEAD[kind], title_role="section",
                              view=VIEW_MATRIX)
            side_in = plan.S_ * cell
            M = cv.panel(xs + plan.label_col, row_top, side_in, side_in, xlim=(-0.5, plan.S_ - 0.5),
                         ylim=(plan.S_ - 0.5, -0.5))
            missed += _draw_matrix(M, m, kind, plan.names, plan.cols, plan.role, cell, annotations, t)
            mat_bottom = max(mat_bottom, row_top + side_in + room)
            xs += side_w + gap
    bottom = mat_bottom
    if m.top_pairs:
        if side:
            # top-aligned with the matrix; a list much shorter than the matrix (few pairs above the
            # rounding level) is centred on the tiles instead, so that no dead corner is left under it
            spare_h = plan.S_ * cell - list_h
            lx, ly = list_x, tiles_top + (0.5 * spare_h if spare_h > 0.25 * plan.S_ * cell else 0.0)
            ax_w = bars_w
        else:
            lx = x0
            ly = mat_bottom + sc.space(S._SPACE_PX["section"]) + sec_h + head_gap
            ax_w = min(width - pcol - lgap - cols_w, sc.inch(_BARS_PX[1]))
        S.title_block(cv, lx, ly - head_gap - sec_h, width - (lx - x0), "Top pairs", title_role="section",
                      view=VIEW_MATRIX)
        ax_left = lx + pcol + lgap
        h = sc.inch(n * pitch)
        L = cv.panel(ax_left, ly, ax_w, h, xlim=(0.0, 1.0), ylim=(n * pitch, 0.0))
        _list_fit(L, m, sc, caller=False)
        _list_labels(L, m, a_names, b_names, cols, words["unit"], pitch)
        _draw_bars(L, m, pitch)
        bottom = max(bottom, ly + h + S.axis_space(sc))
    y = bottom
    if annotations:
        y += sc.space(4)
        y = S.caption_block(cv, x0, y, width, [m.es.text()], view=VIEW_MATRIX)
        y += sc.space(12)
        y = S.verdict_card(cv, x0, y, width, m.es.verdict.headline, warning=m.es.verdict.n_warned > 0,
                           view=VIEW_MATRIX)
    return cv.close(y), missed


def _interactions_axes(m: _Mat, t: S.Tokens, axes: list, annotations: bool):
    """The view in the caller's axes: matrices (equal aspect) with their labels and the scale key above
    the first one, the list with its labels, columns and heading; the layout is settled before the
    tiles (their gutters are in px) and the bars are drawn."""
    fig = axes[0].figure
    sc = S.Scale.of(fig)
    k = len(m.shown)
    role = _caller_role(k)
    names, cut = _names_for(m, sc, role, _LABEL_BUDGET_PX)
    cols, cut2 = _names_for(m, sc, role, _COL_BUDGET_PX[1])
    m.shortened += cut + cut2
    words = _matrix_texts(m)
    mats = []
    S_ = max(k - 1, 1)
    for kind, a in zip(m.panels, axes):
        S.style_axes(a, t, sc)
        a.set_xlim(-0.5, S_ - 0.5)
        a.set_ylim(S_ - 0.5, -0.5)
        a.set_aspect("equal", adjustable="box")
        a.set_xticks([])
        mats.append((kind, S.Panel(a, t, sc)))
    # labels first (the layout makes room for them), then settle and draw
    for kind, M in mats:
        if k >= 2:
            _matrix_labels(M, m, kind, names, cols, role)
    L = None
    if len(axes) > len(m.panels) and m.top_pairs:
        la = axes[len(m.panels)]
        S.style_axes(la, t, sc)
        _settle(fig)
        # two-line pair rows need _LIST_PITCH_PX each: in a short axes the list keeps the pairs that fit
        # (the heading, column headers and axis title still to come take about _LIST_RESERVE_PX)
        h_px = S.Panel(la, t, sc).size()[1] / sc.inch(1)
        n_fit = max(1, int((h_px - _LIST_RESERVE_PX) // _LIST_PITCH_PX))
        if n_fit < len(m.top_pairs):
            m.remarks.append(f"{len(m.top_pairs) - n_fit} of the top {len(m.top_pairs)} pairs not drawn: no room "
                             "in the axes (es.to_pandas(\"pairs\") has them)")
            m.top_pairs = m.top_pairs[:n_fit]
        a_names, b_names, pcol, lcols, cols_w, cut = _list_parts(m, sc)
        m.shortened += cut
        n = len(m.top_pairs)
        la.set_ylim(n * S.ROW_PX["pair"], 0.0)
        L = S.Panel(la, t, sc)
        _list_labels(L, m, a_names, b_names, lcols, words["unit"])
        fr = S.Frame.on_axes(la, t, sc)
        S.title_block(fr, 0.0, -(sc.line("section", 1.22) + sc.inch(30)), 3.0, "Top pairs", title_role="section",
                      view=VIEW_MATRIX)
    elif len(axes) > len(m.panels):
        axes[-1].set_axis_off()
    _settle(fig)
    fr = S.Frame.on_axes(mats[0][1].ax, t, sc)
    entries = _matrix_legend(m, t, annotations)
    w = 0.95 * mats[0][1].size()[0]
    lh = S.legend_row(fr, 0.0, 0.0, w, entries, draw=False)
    ax0 = mats[0][1].ax
    before = {id(a) for a in ax0.get_children()}
    S.legend_row(fr, 0.0, -(lh + sc.inch(12)), w, entries, view=VIEW_MATRIX)
    key = [a for a in ax0.get_children() if id(a) not in before]
    if len(axes) > 1 and fig.get_layout_engine() is not None:
        # a key wider than a narrow matrix (two scale entries, kind='both') would make the layout engine
        # shrink every axes of the row to make room for it, again at each pass (the matrices collapse):
        # it runs on over the gap to the next axes instead; a zero-width strut keeps its height
        patches = _mpl("matplotlib.patches")
        for a in key:
            a.set_in_layout(False)
        strut = patches.Rectangle((0.0, -(lh + sc.inch(12))), 0.0, lh + sc.inch(12), transform=fr.transform,
                                  fill=False, linewidth=0.0, edgecolor="none")
        fr._add(strut)
    if L is not None:
        _list_fit(L, m, sc, caller=True)
    _settle(fig)
    if key and not key[0].get_in_layout():
        r = fig.bbox.x1
        if any(a.get_window_extent().x1 > r + 0.5 for a in key if hasattr(a, "get_window_extent")):
            for a in key:           # it would leave the figure: the layout makes room after all
                a.set_in_layout(True)
            _settle(fig)
    missed = 0
    for kind, M in mats:
        if k >= 2:
            missed += _draw_matrix(M, m, kind, names, cols, role, M.size()[0] / S_, annotations, t, labels=False)
    if L is not None:
        _draw_bars(L, m)
    return fig, missed
