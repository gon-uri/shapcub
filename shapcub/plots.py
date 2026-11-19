"""Local views of one explanation:
bars with the three parts (default), waterfall, interaction ledger, context, and the composite.
matplotlib is imported lazily through ``shapcub.style`` (``pip install 'shapcub[plot]'``); figures are
built outside pyplot and returned.

Every view draws only quantities already in the Explanation (no model call). The default figure is clean:
a title that states the result, a subtitle that names the scale and the reference, a legend row, the
marks, value labels and axis titles. How it was computed (method, cost, guarantee labels, verdict, the
short text, shortened labels, parts too small to draw) is printed as notes (``notes=True``, also
``fig.notes``) and drawn into the figure only with ``annotations=True`` (guarantee words under the
legend entries, the text as caption, the verdict card).

Layout: a figure of ours is composed in inches by the layout engine of ``shapcub.style`` (Canvas,
Panel; text measured before it is placed). A view is a stack of sections (bars, pairs, context,
waterfall); sections share one x scale when their data extents are comparable (ratio 0.5 to 1.5,
SHARE_SCALE), otherwise each has its own; with ``ax=`` each section is drawn into one of the caller's axes.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from . import notes as _notes
from . import style as _style
from ._common import (G_ALL, Theme, _fmt_difference, fmt_levels, fmt_sig, optional_import, with_article,
                      unknown_keyword_error)
from ._types import Explanation
from .explanation import feature_order, pair_error, pair_rows

__all__ = ["bars", "waterfall", "ledger", "context", "plot", "LocalPlots"]

_COMPOSITE_KW = ("max_display", "split", "top", "share", "xlim")
_LEVEL = 100.0              # a number below _LEVEL x its round-off floor is printed as 0 and not drawn
_NO_PAIRS = "No pair interaction above rounding level (largest |index| {x})"
_TAIL_NOTE = ("The row \"{label}\" is larger than the smallest bar above it only because it adds {r} values; "
              "each of them alone is smaller.")
_NO_SE_NOTE = "No whiskers: with {k} sample pairs the sampling error cannot be estimated."
_ENDS_NOT_KEPT = "pair ends not kept for rows of this data set (max_result_memory)"
_NO_TABLES = "this method computes no pair tables, so the figure has no pair panel"
_TEXT_ARG = ("plot() does not take text=: the clean figure carries no text; use annotations=True to draw the "
             "text as a caption (and the guarantee words and the verdict), or read fig.notes")
_PX = {"after_title": 12.0, "section_legend": 8.0, "above_columns": 26.0, "above_plain": 8.0,
       "caption_gap": 12.0}


# ------------------------------------------------------------------ labels and rounding level
def _row_values(expl: Explanation) -> list[str | None]:
    """The printed value of each feature ('(3 columns)' for a group), or None without instance values."""
    groups = expl.groups or {}
    out: list[str | None] = []
    for i, name in enumerate(expl.feature_names):
        if name in groups:
            out.append(f"({len(groups[name])} columns)")
        elif expl.display_values is not None:
            out.append(str(expl.display_values[i]))
        else:
            out.append(None)
    return out


def _labels(expl: Explanation, width: int = _style.LABEL_WIDTH) -> list[str]:
    """Row labels 'name = value' in characters (style._fit_labels); the local text (text.py) names the
    features this way. The figures fit their labels by measured width (style.fit_row_labels)."""
    return _style._fit_labels(expl.feature_names, _row_values(expl), width)


def _floor(x: float) -> float:
    x = float(x)
    return x if math.isfinite(x) and x > 0 else 0.0


def _level(expl: Explanation) -> float:
    """Rounding level of the values and their parts: 100 x floor_G (roundoff_floor)."""
    return _LEVEL * _floor(expl.roundoff_floor)


def _pair_level(expl: Explanation) -> float:
    """Rounding level of the pair numbers: 100 x the larger of floor_F (where computed) and floor_G."""
    f = expl.diagnostics["floor_F"] if "floor_F" in (expl.diagnostics.dtype.names or ()) else float("nan")
    return _LEVEL * max(_floor(expl.roundoff_floor), _floor(f))


def _z(x: float, level: float) -> float:
    """x, or 0 when |x| is below the rounding level."""
    x = float(x)
    return 0.0 if abs(x) < level else x


def _pairs_negligible(expl: Explanation) -> tuple[bool, float]:
    """(every |pair index| below the pair rounding level, largest |pair index|)."""
    if expl.pair_index is None or len(expl.feature_names) < 2:
        return False, 0.0
    iu, ju = np.triu_indices(len(expl.feature_names), 1)
    a = np.abs(np.asarray(expl.pair_index, dtype=np.float64)[iu, ju])
    a = a[np.isfinite(a)]
    big = float(a.max()) if a.size else 0.0
    return big < _pair_level(expl), big


def _no_pairs_line(expl: Explanation) -> str:
    return _NO_PAIRS.format(x=fmt_sig(_pairs_negligible(expl)[1], 2))


def _check_kw(kw: dict[str, Any], accepted: Sequence[str]) -> None:
    if "text" in kw:
        raise TypeError(_TEXT_ARG)
    for key in kw:
        if key not in accepted:
            raise unknown_keyword_error(key, accepted)


# ------------------------------------------------------------------ words of the header
def _what(expl: Explanation) -> str:
    return {"probability": "Predicted probability", "log_odds": "Predicted log-odds"}.get(expl.output_kind,
                                                                                         "Prediction")


def _media(expl: Explanation) -> bool:
    return getattr(expl, "media", None) is not None


def _noun(expl: Explanation) -> str:
    """'feature', or for an image or text explanation the kind of its players ('segment', 'word', ...)."""
    return (expl.media.player_kind or "player") if _media(expl) else "feature"


def _reference(expl: Explanation) -> str:
    """'the average of 100 reference rows' (the subtitle names the reference size); for an image
    or text explanation 'the output with every segment absent' (expl.reference)."""
    if _media(expl):
        return f"the output with {expl.reference}"
    b = int(expl.background_rows)
    return "the reference row" if b == 1 else f"the average of {b:,} reference rows"


def _levels(expl: Explanation) -> tuple[str, str]:
    """(prediction, reference average) printed alike everywhere (fmt_levels)."""
    vn, v0 = fmt_levels([expl.prediction, expl.baseline])
    return vn, v0


def _headline(expl: Explanation) -> str:
    vn, v0 = _levels(expl)
    if _media(expl):
        return f"{_what(expl)} {vn}, against {v0} with {expl.reference}"
    if expl.background_rows == 1:
        return f"{_what(expl)} {vn}, against {v0} for the reference row"
    return f"{_what(expl)} {vn}, against an average of {v0}"


def _moves(expl: Explanation) -> str:
    diff = _fmt_difference([expl.prediction, expl.baseline], expl.difference)
    return f"How each {_noun(expl)} moves {with_article(expl.output_label)} away from {_reference(expl)} ({diff} in all)"


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _short(expl: Explanation) -> str:
    return expl.output_words.short


# ------------------------------------------------------------------ rows of the views
def _bar_rows(expl: Explanation, max_display: int) -> tuple[np.ndarray, np.ndarray]:
    order = feature_order(expl.values)
    if len(order) <= max_display + 1:
        return order, order[:0]
    return order[:max_display], order[max_display:]


def _tail_label(rest: np.ndarray, noun: str = "feature") -> str:
    """'4 other features': the row that sums the features not drawn ('4 other segments' for an
    image explanation: noun = _noun(expl))."""
    r = len(rest)
    return f"{r} other {noun}" if r == 1 else f"{r} other {noun}s"


def _tail_flagged(expl: Explanation, shown: np.ndarray, rest: np.ndarray) -> bool:
    """The tail's |sum| exceeds the smallest shown |value| beyond the rounding floor."""
    if not len(rest) or not len(shown):
        return False
    excess = abs(float(np.sum(expl.values[rest]))) - float(np.min(np.abs(expl.values[shown])))
    floor = float(expl.roundoff_floor) if math.isfinite(expl.roundoff_floor) else 0.0
    return excess > floor      # a difference at the rounding level is not "larger"


def _tail_note(label: str, r: int) -> str:
    return _TAIL_NOTE.format(label=label, r=r)


def _whisker_mult(expl: Explanation) -> float:
    """Half-width of the whiskers in standard errors (sampling._whisker_multiplier of the plan's
    pairs; 2 when the plan names no pair count); NaN when the error cannot be estimated."""
    k = (getattr(expl.plan, "params", None) or {}).get("n_pairs")
    if k is None:
        return 2.0
    from .sampling import _whisker_multiplier
    return float(_whisker_multiplier(int(k)))


def _half_width(expl: Explanation, i: int) -> float | None:
    """Whisker half-width of feature i, or None (no standard error, or not estimable: NaN)."""
    if expl.standard_error is None:
        return None
    h = _whisker_mult(expl) * abs(float(expl.standard_error[i]))
    return h if math.isfinite(h) else None


def _se_missing(expl: Explanation) -> bool:
    """A standard error is part of the explanation but none of it can be drawn (NaN)."""
    if expl.standard_error is None:
        return False
    return all(_half_width(expl, i) is None for i in range(len(expl.feature_names)))


def _has_split(expl: Explanation, split: bool) -> bool:
    return bool(split) and expl.pairs_part is not None and expl.higher_part is not None


def _chain_ends(net: float, parts: Sequence[float], level: float) -> list[float]:
    """Running ends of the drawn parts (parts at the rounding level skipped, the last drawn one ending
    at net), for the x-limits."""
    vals = [0.0 if abs(p) <= level else float(p) for p in parts]
    nz = [k for k, p in enumerate(vals) if p != 0.0]
    if nz:
        vals[nz[-1]] = float(net) - sum(vals[j] for j in nz[:-1])
    return list(np.cumsum(vals))


def _bar_items(expl: Explanation, max_display: int, split: bool) -> list[dict]:
    """One dict per bar row, shown rows then the tail: key, name, value, net (0 at the rounding level),
    parts (alone, pairs, 3+) or None, interval or None, tail. The tail row is a net bar only (parts
    None): the summed parts of many features cancel and would stretch the x scale (_tail_parts_line)."""
    shown, rest = _bar_rows(expl, max_display)
    vals = _row_values(expl)
    level = _level(expl)
    has_split = _has_split(expl, split)
    out = []
    groups = [(int(i), [int(i)]) for i in shown] + ([("tail", list(rest))] if len(rest) else [])
    for key, rows in groups:
        tail = key == "tail"
        net = _z(np.sum(expl.values[rows]), level)
        parts = None
        if has_split and not tail:
            parts = tuple(float(np.sum(f[rows])) for f in (expl.alone, expl.pairs_part, expl.higher_part))
        interval = None
        if not has_split and not tail and (h := _half_width(expl, key)) is not None:
            interval = (net - h, net + h)
        out.append(dict(key=key, name=_tail_label(rest, _noun(expl)) if tail else expl.feature_names[key],
                        value=None if tail else vals[key], net=net, parts=parts, interval=interval, tail=tail))
    return out


def _ledger_rows(expl: Explanation, top: int, share: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Pairs ordered by |index| and the number k shown: min(top, shortest prefix reaching share)."""
    iu, ju = pair_rows(expl)
    if len(iu) == 0:
        return iu, ju, 0
    idx = np.abs(np.asarray(expl.pair_index, dtype=np.float64)[iu, ju])
    total = float(idx.sum())
    k_share = int(np.searchsorted(np.cumsum(idx), share * total) + 1) if total > 0 else 1
    return iu, ju, max(1, min(int(top), k_share, len(iu)))


def _end(a: np.ndarray | None, i: int, j: int, level: float = 0.0) -> float | None:
    """A pair number as printed and drawn: 0 below the pair rounding level."""
    return None if a is None else _z(a[i, j], level)


def _pair_items(expl: Explanation, top: int, share: float) -> tuple[list[dict], dict | None]:
    """(rows, others): one dict per pair shown (i, j, a, b, absent, present, index), and the pairs not
    shown as {'r', 'sum', 'largest'} (None when every pair is shown)."""
    iu, ju, k = _ledger_rows(expl, top, share)
    level = _pair_level(expl)
    vals = _row_values(expl)
    names = expl.feature_names
    rows = [dict(i=int(i), j=int(j), a=(names[i], vals[i]), b=(names[j], vals[j]),
                 absent=_end(expl.pair_absent, i, j, level), present=_end(expl.pair_present, i, j, level),
                 index=_end(expl.pair_index, i, j, level)) for i, j in zip(iu[:k], ju[:k])]
    others = None
    if len(iu) > k:
        rest = np.asarray(expl.pair_index, dtype=np.float64)[iu[k:], ju[k:]]
        others = dict(r=len(rest), sum=_z(rest.sum(), level), largest=_z(rest[np.argmax(np.abs(rest))], level))
    return rows, others


def _others_line(others: dict) -> str:
    word = "pair" if others["r"] == 1 else "pairs"
    return (f"{others['r']:,} other {word}: sum {fmt_sig(others['sum'], 2, signed=True)} "
            f"(largest {fmt_sig(others['largest'], 2, signed=True)})")


def _context_rows(expl: Explanation, max_display: int) -> np.ndarray:
    score = np.abs(expl.interaction_total) + np.abs(np.asarray(expl.alone, dtype=np.float64))
    return np.argsort(-score, kind="stable")[: max(1, int(max_display))]


def _ledger_available(expl: Explanation) -> bool:
    return (expl.pair_index is not None and expl.pair_absent is not None and expl.pair_present is not None
            and len(expl.feature_names) >= 2)


def _ends_dropped(expl: Explanation) -> bool:
    """A row of a data set whose pair ends were not kept (tier index or sums)."""
    return (expl.row_label is not None and expl.pair_present is None
            and expl.plan.pair_storage in ("index", "sums"))


def _higher_sub(g) -> str:
    """Second legend line of the groups-of-3+ part: its own label; when it is not exact for every
    model it is the remainder that carries the values' error."""
    label = g.get("higher_part")
    return label if label == G_ALL else f"{label}; carries the error"


# ------------------------------------------------------------------ sections
@dataclass
class _Section:
    """One panel of a figure: rows of one kind, drawn on a shared x scale.

    kind: 'bars' (split or plain), 'pairs' (dumbbells + number columns), 'context' (dumbbells + number
    columns), 'waterfall'. `labels` are (name, value) pairs ('pair' kind: ((a), (b)) pairs); `columns`
    [(header, strings)] right of the panel; `points` the x values that must be inside; `values`
    (x, text, weight, side) value labels at a fixed gap from x; `draw(P, centres)` draws the marks and
    returns the undrawn parts as (label, kind, value)."""

    view: str
    kind: str
    n: int
    pitch: float
    labels: list
    muted: list
    legend: list
    axis: str
    points: list
    values: list = field(default_factory=list)
    columns: list = field(default_factory=list)
    col_weights: list = field(default_factory=list)
    col_inks: list = field(default_factory=list)
    col_roles: list = field(default_factory=list)
    col_keys: list = field(default_factory=list)
    heading: str | None = None
    cue: bool = True
    zero: bool = True
    split: bool = False
    pair_labels: bool = False
    extra_row: tuple | None = None          # (label, column index, text, gid key) of the 'other pairs' row
    bold: list = field(default_factory=list)
    draw: Callable | None = None
    fitted: list = field(default_factory=list)
    row_keys: list = field(default_factory=list)
    col_gap: float = _style.MARK_PX["column_gap"]    # px before each number column (narrower with width=)
    above: bool = False                     # width=: each row's label on its own line above its marks
    spill: float | None = None              # width=: the 'other pairs' label starts this many inches left of
                                            # the axes and may run into the empty plot of its row
    pitch_kind: str = ""                    # 'split', 'plain', 'pair', 'context', 'waterfall' (compact pitch)
    compact: bool = False                   # compact=True: compact pitch and marks (_compact_sections)

    @property
    def rows(self) -> int:
        return self.n + (1 if self.extra_row else 0)


def _centre(sec: _Section, k: int, unit: float, dy: float) -> float:
    """y of row k's mark centre: rows of `unit` data units; a split row centres its net bar and lanes."""
    if sec.above:
        return k * unit + _above_px(sec)["mark"] * dy
    c = (k + 0.5) * unit
    if sec.split:
        geo = (_style.split_offsets(_style.COMPACT_MARK_PX["net"], compact=True) if sec.compact
               else _style.split_offsets())
        c -= 0.5 * (geo["below"] - geo["above"]) * dy
    return c


def _pitch(sc, kind: str) -> float:
    """Row pitch in display px of a section kind on scale `sc` (compact: style.COMPACT_ROW_PX)."""
    if kind == "context":
        return _style.COMPACT_ROW_PX["context"] if sc.compact else _style.ROW_PX["pair"] - 6
    return sc.row(kind)


def _compact_sections(sections: Sequence[_Section], sc) -> None:
    """compact=True: each section takes the compact pitch of its kind (sc a compact Scale)."""
    if not sc.compact:
        return
    for sec in sections:
        sec.compact = True
        if sec.pitch_kind:
            sec.pitch = _pitch(sc, sec.pitch_kind)


def _sub(on: bool, g, key: str) -> str | None:
    return g.get(key) if on else None


def _bars_section(expl: Explanation, max_display: int, split: bool, annotations: bool) -> _Section:
    items = _bar_items(expl, max_display, split)
    g = expl.guarantees
    has_split = _has_split(expl, split)
    level = _level(expl)
    if has_split:
        legend = [_style.LegendEntry("net", "net contribution =", _sub(annotations, g, "values")),
                  _style.LegendEntry("alone", "on its own", _sub(annotations, g, "alone")),
                  _style.LegendEntry("pairs", "+ in pairs", _sub(annotations, g, "pairs_part")),
                  _style.LegendEntry("higher", "+ in groups of 3+", _higher_sub(g) if annotations else None)]
    else:
        legend = [_style.LegendEntry("net", "contribution", _sub(annotations, g, "values"))]
        if any(it["interval"] is not None for it in items):
            legend.append(_style.LegendEntry("whisker", f"±{_whisker_mult(expl):.3g} estimated standard errors",
                                             "heuristic" if annotations else None))
    points: list[float] = [0.0]
    values = []
    for it in items:
        points.append(it["net"])
        if it["parts"] is not None:
            points += _chain_ends(it["net"], it["parts"], level)
        end = it["net"]
        if it["interval"] is not None:
            points += list(it["interval"])
            lo, hi = sorted(it["interval"])
            end = max(it["net"], hi) if it["net"] >= 0 else min(it["net"], lo)
        values.append((end, fmt_sig(it["net"], 2, signed=True), "normal" if it["tail"] else "semibold",
                       1.0 if it["net"] >= 0 else -1.0))

    def draw(P, centres):
        undrawn = []
        for k, (it, y) in enumerate(zip(items, centres)):
            ch = _style.bar_row(P, y, it["net"], it["parts"] if sec.split else None, tail=it["tail"],
                                interval=it["interval"], thick_px=P.scale.mark("net"),
                                rounding=level, view="bars", key=it["key"])
            for kind in ch.small:
                v = it["parts"][("alone", "pairs", "higher").index(kind)]
                undrawn.append((_label_text(*sec.fitted[k]), kind, v))
        return undrawn

    sec = _Section(view="bars", kind="bars", n=len(items), pitch=_style.ROW_PX["split" if has_split else "plain"],
                   labels=[(it["name"], it["value"]) for it in items], muted=[it["tail"] for it in items],
                   legend=legend, axis=f"Change in {_short(expl)}", points=points, values=values,
                   split=has_split, draw=draw, row_keys=[it["key"] for it in items],
                   pitch_kind="split" if has_split else "plain")
    return sec


def _label_text(name: str, value: str | None) -> str:
    return name if value is None else f"{name} = {value}"


def _pairs_section(expl: Explanation, top: int, share: float, annotations: bool, view: str = "ledger") -> _Section:
    rows, others = _pair_items(expl, top, share)
    g = expl.guarantees
    legend = []
    if expl.pair_absent is not None:
        legend.append(_style.LegendEntry("open", "others absent", _sub(annotations, g, "pair_absent")))
    if expl.pair_present is not None:
        legend.append(_style.LegendEntry("filled", "others present", _sub(annotations, g, "pair_present")))
    legend.append(_style.LegendEntry("index", "pair index", _sub(annotations, g, "pair_index")))
    cols, weights, inks, roles = [], [], [], []
    for head, key, wt, ink in (("absent", "absent", "normal", "ink2"), ("present", "present", "normal", "ink2"),
                               ("index", "index", "semibold", "ink")):
        if all(r[key] is None for r in rows):
            continue
        cols.append((head, [fmt_sig(r[key], 2, signed=True) for r in rows]))
        weights.append(wt)
        inks.append(ink)
        roles.append(key)
    points = [0.0] + [r[k] for r in rows for k in ("absent", "present", "index") if r[k] is not None]
    extra = None
    if others is not None:
        word = "pair" if others["r"] == 1 else "pairs"
        extra = (f"{others['r']:,} other {word} (sum)", len(cols) - 1, fmt_sig(others["sum"], 2, signed=True),
                 "others")

    def draw(P, centres):
        for r, y in zip(rows, centres):
            _style.dumbbell(P, y, r["absent"], r["present"], r["index"], view=view, key=(r["i"], r["j"]))
        return []

    return _Section(view=view, kind="pairs", n=len(rows), pitch=_style.ROW_PX["pair"],
                    labels=[(r["a"], r["b"]) for r in rows], muted=[False] * len(rows), legend=legend,
                    axis=f"Pair effect on the {_short(expl)}", points=points, columns=cols, col_weights=weights,
                    col_inks=inks, col_roles=roles, col_keys=[(r["i"], r["j"]) for r in rows],
                    heading="Largest pair interactions", pair_labels=True, extra_row=extra, draw=draw,
                    row_keys=[(r["i"], r["j"]) for r in rows], pitch_kind="pair")


def _context_section(expl: Explanation, max_display: int, annotations: bool) -> _Section:
    rows = [int(i) for i in _context_rows(expl, max_display)]
    vals = _row_values(expl)
    g = expl.guarantees
    a = [float(expl.alone[i]) for i in rows]
    c = [float(expl.full_context[i]) for i in rows]
    legend = [_style.LegendEntry("open", "on its own (others absent)", _sub(annotations, g, "alone")),
              _style.LegendEntry("filled", "in full context (others present)", _sub(annotations, g, "full_context"))]
    cols = [("on its own", [fmt_sig(v, 2, signed=True) for v in a]),
            ("in context", [fmt_sig(v, 2, signed=True) for v in c])]

    def draw(P, centres):
        for i, y, x0, x1 in zip(rows, centres, a, c):
            arts = _style.dumbbell(P, y, x0, x1, view="context", key=i)
            for art in arts:                # the open circle on top: where both are equal, both stay visible
                if art.get_gid() == _style.gid("context", "absent", i):
                    art.set_zorder(6)
        return []

    return _Section(view="context", kind="context", n=len(rows), pitch=_style.ROW_PX["pair"] - 6,
                    labels=[(expl.feature_names[i], vals[i]) for i in rows], muted=[False] * len(rows),
                    legend=legend, axis=f"Effect on the {_short(expl)}", points=[0.0] + a + c, columns=cols,
                    col_weights=["normal", "semibold"], col_inks=["ink2", "ink"], col_roles=["absent", "present"],
                    col_keys=rows, draw=draw, row_keys=rows, pitch_kind="context")


def _waterfall_section(expl: Explanation, max_display: int, annotations: bool) -> _Section:
    shown, rest = _bar_rows(expl, max_display)
    vals = _row_values(expl)
    level = _level(expl)
    steps = [float(expl.values[i]) for i in shown]
    labels = [(expl.feature_names[i], vals[i]) for i in shown]
    muted = [False] * len(shown)
    keys: list = [int(i) for i in shown]
    flags = [""] * len(shown)
    if len(rest):
        steps.append(float(np.sum(expl.values[rest])))
        labels.append((_tail_label(rest, _noun(expl)), None))
        muted.append(True)
        keys.append("tail")
        flags.append("tail")
    gap = float(expl.prediction - expl.baseline - np.sum(expl.values))
    if not expl.provenance.get("adjust", True):
        steps.append(gap)
        labels.append(("unexplained gap (raw rule)", None))
        muted.append(True)
        keys.append("gap")
        flags.append("gap")
    start = float(expl.baseline)
    totals = start + np.concatenate(([0.0], np.cumsum(steps)))
    vn, v0 = _levels(expl)
    g = expl.guarantees
    legend = [_style.LegendEntry("up", "raises the prediction", _sub(annotations, g, "values")),
              _style.LegendEntry("down", "lowers the prediction")]
    values = [(totals[0], v0, "bold", 1.0), (totals[-1], vn, "bold", 1.0)]
    for k, s in enumerate(steps):
        z = abs(s) < level
        values.append((totals[k + 1], "0" if z else fmt_sig(s, 2, signed=True), "normal",
                       1.0 if (z or s >= 0) else -1.0))
    all_labels = [(expl.reference if _media(expl) else "reference average", None)] + labels + [("prediction", None)]

    def draw(P, centres):
        t = P.tokens
        _style.waterfall_endpoint(P, centres[0], totals[0], v0, view="waterfall", key="start")
        for k, s in enumerate(steps):
            colour = _style.mix(t.muted, t.surface, 0.55) if flags[k] == "gap" else None
            _style.waterfall_step(P, centres[k + 1], totals[k], s, next_y=centres[k + 2] if k + 2 < len(centres)
                                  else None, thick_px=P.scale.mark("waterfall"), colour=colour, zero=abs(s) < level,
                                  view="waterfall", key=k)
        _style.waterfall_endpoint(P, centres[-1], totals[-1], vn, view="waterfall", key="end")
        return []

    return _Section(view="waterfall", kind="waterfall", n=len(all_labels), pitch=_style.ROW_PX["waterfall"],
                    labels=all_labels, muted=[False] + muted + [False], legend=legend,
                    axis=_cap(expl.output_label), points=list(totals), values=values, cue=False, zero=False,
                    bold=[True] + [False] * len(steps) + [True], draw=draw,
                    row_keys=["start"] + keys + ["end"], pitch_kind="waterfall")


# ------------------------------------------------------------------ the legend glyphs of the waterfall
def _legend_entries(sec: _Section, t) -> list:
    """Waterfall direction swatches are given as 'up' / 'down': resolved to the theme's colours."""
    out = []
    for e in sec.legend:
        if e.glyph in ("up", "down"):
            out.append(_style.LegendEntry(("swatch", t.up if e.glyph == "up" else t.down), e.label, e.sub))
        else:
            out.append(e)
    return out


# ------------------------------------------------------------------ composing on a canvas (a figure of ours)
def _fit(sec: _Section, budget: float, sc) -> list:
    """Fit the section's labels to `budget` inches; returns the shortened (short, full) pairs."""
    if sec.pair_labels:
        fa = _style.fit_row_labels([a for a, _ in sec.labels], budget, scale=sc)
        fb = _style.fit_row_labels([b for _, b in sec.labels], budget, scale=sc, prefix="× ")
        sec.fitted = list(zip(fa.labels, fb.labels))
        return fa.shortened + fb.shortened
    fit = _style.fit_row_labels(sec.labels, budget, scale=sc)
    sec.fitted = fit.labels
    return fit.shortened


def _label_col(sec: _Section, sc, extra: bool = True) -> float:
    ws = [0.0]
    for k, lab in enumerate(sec.fitted):
        if sec.pair_labels:
            ws += [_style.label_width(sc, *lab[0]), _style.label_width(sc, *lab[1], prefix="× ")]
        else:
            ws.append(_style.label_width(sc, *lab, weight="bold" if sec.bold and sec.bold[k] else "normal"))
    if sec.extra_row and extra:
        ws.append(_style.label_width(sc, sec.extra_row[0]))
    return max(ws)


def _cols_width(sec: _Section, sc) -> float:
    if not sec.columns:
        return 0.0
    cols = [(h, list(v) + ([sec.extra_row[2]] if sec.extra_row and c == sec.extra_row[1] else []))
            for c, (h, v) in enumerate(sec.columns)]
    return _style.columns_width(sc, cols, weights=sec.col_weights, gap_px=sec.col_gap)[1]


SHARE_SCALE = (0.5, 1.5)    # sections share one x scale when the ratio of their data extents is in this range


def _data_extent(sec: _Section) -> float:
    """Extent of a section's data on its x axis: its points and value-label anchors, and 0 when the
    panel shows a zero line."""
    xs = [float(p) for p in sec.points if p is not None and np.isfinite(p)]
    xs += [float(x) for x, *_ in sec.values if np.isfinite(x)]
    if sec.zero:
        xs.append(0.0)
    return (max(xs) - min(xs)) if xs else 0.0


def _scale_groups(sections: Sequence[_Section]) -> list[int]:
    """The scale group of each section: a section shares the first section's x scale when the extent
    of its data is between SHARE_SCALE[0] and SHARE_SCALE[1] times the first section's extent; otherwise
    it gets its own scale and its own ticks (each panel already states its unit). Pair effects much
    smaller than the contributions would leave the pair panel mostly empty, much larger ones would
    compress the bars."""
    if not sections:
        return []
    ref = _data_extent(sections[0])
    out = [0]
    for s, sec in enumerate(sections[1:], start=1):
        e = _data_extent(sec)
        shared = ref > 0 and e > 0 and SHARE_SCALE[0] <= e / ref <= SHARE_SCALE[1]
        out.append(0 if shared else s)
    return out


def _shared_xlim(sections: Sequence[_Section], width: float, sc) -> tuple[float, float]:
    """x-limits for panels of `width` inches (each narrowed by its number columns) sharing one scale and
    zero: every point inside its own panel, every value label beside its x."""
    pts, right, left = [], [], []
    dot = sc.inch(0.5 * _style.MARK_PX["dot"] + 2)
    size = sc.size("value")
    for sec in sections:
        c = _cols_width(sec, sc)
        for p in sec.points:
            if p is None or not np.isfinite(p):
                continue
            if c > 0:
                right.append((p, c + dot))
                left.append((p, dot))
            else:
                pts.append(p)
        for x, text, wt, side in sec.values:
            w = _style.text_width(text, size, wt) + c
            (right if side > 0 else left).append((x, w))
    return _style.fit_xlim(pts, width, right=right, left=left, gap=sc.inch(_style.MARK_PX["value_gap"]),
                           pad=sc.inch(4))


def _panel_width(sec: _Section, lim: tuple[float, float], ax_w: float, sc, members: int) -> float:
    """Width of a section's panel: narrowed by its number columns, trimmed to its own marks when it
    shares the scale with other panels (_trimmed), else the full width."""
    cw = _cols_width(sec, sc)
    return ax_w - cw if cw > 0 or members == 1 else _trimmed(sec, lim, ax_w, sc)


def _trimmed(sec: _Section, lim: tuple[float, float], ax_w: float, sc) -> float:
    """Width of a panel without number columns in a stack: as wide as its own marks and value labels
    need on the shared scale (no empty grid where a lower panel set the scale), at most ax_w."""
    a, b = lim
    s = ax_w / (b - a)
    pad = sc.inch(4)
    need = [(p - a) * s + pad for p in sec.points if p is not None and np.isfinite(p)]
    for x, text, wt, side in sec.values:
        w = _style.text_width(text, sc.size("value"), wt) + sc.inch(_style.MARK_PX["value_gap"])
        need.append((x - a) * s + (w + pad if side > 0 else pad))
    return float(min(ax_w, max(need + [0.5 * ax_w])))


def _cue(P, room_left: float, view: str) -> None:
    """The direction cue at the zero line; 'lowers' / 'raises' when the full words do not fit in the axes
    and the label column, none when those do not fit either (a narrow caller's axes: the colours are
    then explained by the notes)."""
    sc = P.scale
    lim = P.ax.get_xlim()
    if not min(lim) <= 0.0 <= max(lim):
        return
    room = P.size()[0] + room_left
    for lower, higher in (("lowers the prediction", "raises the prediction"), ("lowers", "raises")):
        need = 2 * sc.inch(20) + P.measure(f"← {lower}", "tick") + P.measure(f"{higher} →", "tick")
        if need <= room:
            _style.direction_cue(P, lower, higher, room_left=room_left, view=view)
            return


def _ref_ticks(lim: tuple[float, float], width: float, sc,
               spans: Sequence[float] = ()) -> tuple[list[float], float]:
    """Ticks of a scale group on axes `width` inches wide; `spans` are the fractions of that width the
    group's panels show (a panel narrowed by its number columns shows less of the scale). The count
    is raised from style.tick_count until every panel at least 1.6 in wide shows TICKS_MIN ticks."""
    lo, hi = min(lim), max(lim)
    n0 = _style.tick_count(width, sc)
    first = None
    for n in range(n0, _style.TICKS_MAX + 3):
        ticks, step = _style.fitted_ticks(lo, hi, n, width, sc)
        first = first or (ticks, step)
        ok = True
        for f in spans:
            if f * width < 1.6:
                continue
            top = lo + (hi - lo) * f
            if sum(lo - 1e-12 <= v <= top + 1e-12 for v in ticks) < _style.TICKS_MIN:
                ok = False
        if ok:
            return ticks, step
    return first


def _apply_ticks(P, ref: list[float], step: float, zero: bool, view: str) -> None:
    """Ticks of the reference panel (the same step on every panel of a figure), the grid and zero line."""
    _style.set_xticks(P, zero=zero, view=view)
    lo, hi = sorted(P.ax.get_xlim())
    ticks = [v for v in ref if lo - 1e-12 * (hi - lo) <= v <= hi + 1e-12 * (hi - lo)]
    if len(ticks) >= 2:
        P.ax.set_xticks(ticks, [_style.tick_text(v, step) for v in ticks])
        P.ax.set_xlim(*sorted(P.ax.get_xlim()))


def _draw_labels(P, sec: _Section, centres: Sequence[float]) -> list[list]:
    """Row labels and number columns of a section; returns the artists of each row (to move them)."""
    rows: list[list] = []
    for k, (lab, y) in enumerate(zip(sec.fitted, centres)):
        key = sec.row_keys[k]
        if sec.above:
            arts = _above_labels(P, sec, k, y - (_above_px(sec)["mark"] - _above_px(sec)["label"]))
        elif sec.pair_labels:
            arts = _style.pair_row_label(P, y, lab[0], lab[1], view=sec.view, key=key, linked=True)
        else:
            arts = _style.row_label(P, y, lab[0], lab[1], muted=sec.muted[k],
                                    weight="bold" if sec.bold and sec.bold[k] else "normal", view=sec.view, key=key,
                                    linked=True)
        rows.append(arts)
    if sec.extra_row:
        y = centres[sec.n] if len(centres) > sec.n else centres[-1]
        if sec.spill is not None:       # width=: left-aligned with the label column, over its empty plot row
            room = sec.spill + P.size()[0] - P.scale.inch(_style.MARK_PX["value_gap"])
            if sec.columns:             # and over the number columns left of the one its value is in
                ws0 = _style.columns_width(P.scale, sec.columns, weights=sec.col_weights, gap_px=sec.col_gap)[0]
                room += sum(P.scale.inch(sec.col_gap) + w for w in ws0[:sec.extra_row[1]])
            ((text, _),) = _style.fit_row_labels([(sec.extra_row[0], None)], room, scale=P.scale).labels
            rows.append([P.annotate(text, (0.0, y), xycoords=("axes fraction", "data"),
                                    offset=(-sec.spill / P.scale.inch(1), 0.0), role="label", ink="ink2",
                                    ha="left", va="center", view=sec.view, gid_role="label",
                                    key=(sec.extra_row[3], "label"),
                                    path_effects=[optional_import("matplotlib.patheffects", "plot").withStroke(
                                        linewidth=P.scale.pt(3.0), foreground=P.tokens.surface)])])
        else:
            rows.append(_style.row_label(P, y, sec.extra_row[0], muted=True, view=sec.view,
                                         key=(sec.extra_row[3], "label")))
    if sec.columns:
        ws, _ = _style.columns_width(P.scale, [(h, list(v) + ([sec.extra_row[2]] if sec.extra_row and c == sec.extra_row[1]
                                                               else []))
                                                for c, (h, v) in enumerate(sec.columns)],
                                     weights=sec.col_weights, gap_px=sec.col_gap)
        arts = _style.number_columns(P, list(centres[:sec.n]), sec.columns, weights=sec.col_weights,
                                     inks=sec.col_inks, view=sec.view, widths=ws, gap_px=sec.col_gap)
        per = sec.n + 1
        for c in range(len(sec.columns)):
            block = arts[c * per:(c + 1) * per]
            block[0].set_gid(_style.gid(sec.view, "header", sec.col_roles[c]))
            for r, a in enumerate(block[1:]):
                a.set_gid(_style.gid(sec.view, sec.col_roles[c], (*_tuple(sec.col_keys[r]), "value")))
                rows[r].append(a)
        if sec.extra_row:
            right_px = sum(sec.col_gap + w / P.scale.inch(1) for w in ws[:sec.extra_row[1] + 1])
            y = centres[sec.n]
            t = P.annotate(sec.extra_row[2], (1.0, y), xycoords=("axes fraction", "data"), offset=(right_px, 0.0),
                           role="value", ink="muted", ha="right", va="center", view=sec.view, gid_role="index",
                           key=sec.extra_row[3])
            rows[-1].append(t)
    return rows


def _one_line_pairs(P, sec: _Section, rows: list[list]) -> list[list]:
    """A caller's axes too short for two-line pair labels: each pair label becomes one line 'a × b'
    (the names; the values are in the notes' full labels), right-aligned as the other labels."""
    out = []
    col = _label_col(sec, P.scale)
    one_line = [t for t, _ in _style.fit_row_labels([(f"{a} × {b}", None) for (a, _), (b, _) in sec.fitted[:sec.n]],
                                                     col, scale=P.scale).labels]
    for k, arts in enumerate(rows):
        if k >= sec.n:
            out.append(arts)
            continue
        keep = []
        for a in arts:
            if a.get_gid() and "/label/" in a.get_gid():
                a.remove()
            else:
                keep.append(a)
        text = one_line[k]
        keep += _style.row_label(P, 0.0, text, view=sec.view, key=(*_tuple(sec.row_keys[k]), 0))
        out.append(keep)
    return out


def _tuple(key) -> tuple:
    return key if isinstance(key, tuple) else (key,)


def _move(rows: list[list], centres: Sequence[float]) -> None:
    for arts, y in zip(rows, centres):
        for a in arts:
            if isinstance(a.xycoords, tuple):       # names linked to their value text follow it
                a.xy = (a.xy[0], y)


def _header_entries(sec: _Section, t) -> list:
    return _legend_entries(sec, t)


@dataclass
class _Built:
    fig: Any
    shortened: list
    undrawn: list
    extras: list = field(default_factory=list)


_PLOT_MIN_IN = 1.2          # width=: the plot keeps at least this many inches; labels are cut to make room
_LABEL_MIN_IN = 0.6         # width=: label budget never below this (MIN_WIDTH keeps it reachable)
_INLINE_MIN_IN = 1.0        # width=: a section with number columns whose labels would get less than this
                            # puts each row's label on its own line above the row (_Section.above)
_COL_GAP_MIN_PX = 8.0       # width=: number columns move closer, down to this gap, before labels are cut
_ABOVE_PX = {"pitch": 44.0, "label": 10.0, "mark": 30.0}   # width=: rows with the label above (centres)
_ABOVE_PX_COMPACT = {"pitch": 38.0, "label": 9.0, "mark": 26.0}   # compact=True (a label nearer its own marks)


def _above_px(sec: _Section) -> dict:
    return _ABOVE_PX_COMPACT if sec.compact else _ABOVE_PX
_X_SEP = "   × "            # width=: between the two features of a pair label on one line


def _given_budget(sections: list[_Section], width: float, sc) -> float:
    """Layout of a figure drawn at a given width. A section with number columns keeps them: their gaps
    shrink (down to _COL_GAP_MIN_PX) so that labels of _INLINE_MIN_IN and a plot of _PLOT_MIN_IN fit
    beside them; when they still do not, each row's label goes on its own line above the row (the plot
    then spans the label column too). Returns the label budget of the other sections: 36 % of the width
    (as label_budget) unless the number columns and a plot of _PLOT_MIN_IN need more of it."""
    cw = width - 2 * _style.MARGIN
    lgap = sc.inch(_style.MARK_PX["label_gap"])
    for sec in sections:
        if not sec.columns:
            continue
        ws = _style.columns_width(sc, sec.columns, weights=sec.col_weights)[0]

        def gap_for(room: float) -> float:
            spare = (room - sum(ws)) / len(ws) / sc.inch(1)
            return float(min(_style.MARK_PX["column_gap"], max(_COL_GAP_MIN_PX, spare)))
        sec.col_gap = gap_for(cw - lgap - _INLINE_MIN_IN - _PLOT_MIN_IN)
        if cw - lgap - _cols_width(sec, sc) - _PLOT_MIN_IN < _INLINE_MIN_IN:
            sec.above = True
            sec.pitch = _above_px(sec)["pitch"]
            sec.col_gap = gap_for(cw - _PLOT_MIN_IN)
    inline = [sec for sec in sections if not sec.above]
    if not inline:
        return cw
    extra = max(_cols_width(sec, sc) for sec in inline)
    return max(min(_style.label_budget(width), cw - lgap - extra - _PLOT_MIN_IN), _LABEL_MIN_IN)


def _fit_above(sec: _Section, width: float, sc) -> list:
    """Fit the labels of a section drawn with each label above its row to one line of `width` inches (a
    pair: 'a  value   × b  value', the room shared so that a short half leaves the rest to the other)."""
    if not sec.pair_labels:
        return _fit(sec, width, sc)
    sep = _style.text_width(_X_SEP, sc.size("label"))
    out: list = list(sec.labels)
    cut, ras, rbs = [], [], []
    for k, (a, b) in enumerate(sec.labels):
        wa, wb = _style.label_width(sc, *a), _style.label_width(sc, *b)
        if wa + sep + wb <= width:
            continue
        half = 0.5 * (width - sep)
        ra, rb = ((wa, width - sep - wa) if wa <= half else (width - sep - wb, wb) if wb <= half else (half, half))
        cut.append(k)
        ras.append(ra)
        rbs.append(rb)
    if not cut:
        sec.fitted = out
        return []
    # one call per side, so that two different names never show the same shortened text
    fa = _style._fit_labels_widths([sec.labels[k][0] for k in cut], ras, scale=sc)
    fb = _style._fit_labels_widths([sec.labels[k][1] for k in cut], rbs, scale=sc)
    for j, k in enumerate(cut):
        out[k] = (fa.labels[j], fb.labels[j])
    sec.fitted = out
    return fa.shortened + fb.shortened


def _above_labels(P, sec: _Section, k: int, y: float) -> list:
    """Row k's label on one line at y, left-aligned with the axes (a section with sec.above): the names
    in ink and the values in muted ink, each text anchored on the end of the one before; a halo of the
    surface keeps the grid lines from striking through it. gids as row_label / pair_row_label."""
    pe = optional_import("matplotlib.patheffects", "plot")
    halo = [pe.withStroke(linewidth=P.scale.pt(3.0), foreground=P.tokens.surface)]
    key = sec.row_keys[k]
    if sec.pair_labels:
        (a, va), (b, vb) = sec.fitted[k]
        kt = _tuple(key)
        pieces = [(a, "ink", (*kt, 0)), (va, "muted", (*kt, 0, "value")), (_X_SEP + b, "ink", (*kt, 1)),
                  (vb, "muted", (*kt, 1, "value"))]
    else:
        name, v = sec.fitted[k]
        pieces = [(name, "ink2" if sec.muted[k] else "ink", key), (v, "muted", (key, "value"))]
    out, prev = [], None
    for text, ink, gkey in pieces:
        if text is None:
            continue
        if ink == "muted":
            text = _style._SEP + text
        if prev is None:
            t = P.annotate(text, (0.0, y), xycoords=("axes fraction", "data"), role="label", ink=ink, ha="left",
                           va="center", view=sec.view, gid_role="label", key=gkey, path_effects=halo)
        else:
            t = P.annotate(text, (1.0, 0.5), xycoords=prev, role="label", ink=ink, ha="left", va="center",
                           view=sec.view, gid_role="label", key=gkey, path_effects=halo)
        out.append(t)
        prev = t
    return out


def _compose(sections: list[_Section], title: str | None, subtitle: str, expl: Explanation, theme: str,
             annotations: bool, xlim: tuple[float, float] | None, width: float | None = None,
             compact: bool = False) -> _Built:
    """A figure of ours: the header, then each section (heading, legend, panel, axis title), all on one
    x scale; with annotations the caption and the verdict card under the last panel. `width` (inches):
    that width with the type of the default width (Scale.fixed); None: widened as the labels need.
    `title` None: no title and subtitle (the legend row starts at the top margin). compact=True: the
    compact rows, marks and spaces of a compact Scale."""
    if width is None:
        sc0 = _style.Scale()
        # 1. width: the natural label column, widened up to MAX_WIDTH, then labels cut to the budget
        natural = 0.0
        for sec in sections:
            _fit(sec, 1e3, sc0)
            natural = max(natural, _label_col(sec, sc0))
        extra = max(_cols_width(sec, sc0) for sec in sections)
        # a long label widens the figure only up to 3.2 in of labels; beyond, labels are cut in the middle
        width = _style.figure_width(min(natural, 3.2), 4.2, extra)
        canvas = _style.Canvas(width, theme, scale=_style.Scale(width, compact=True) if compact else None)
        _compact_sections(sections, canvas.scale)
        budget = _style.label_budget(width)
        given = False
    else:
        canvas = _style.Canvas(width, theme, scale=dataclasses.replace(_style.Scale.fixed(), compact=bool(compact)))
        _compact_sections(sections, canvas.scale)
        budget = _given_budget(sections, width, canvas.scale)
        given = True
    sc, t = canvas.scale, canvas.tokens
    shortened: list = []
    label_col = 0.0
    for sec in sections:
        if sec.above:
            shortened += _fit_above(sec, canvas.content_width, sc)
            continue
        shortened += _fit(sec, budget, sc)
        # width=: an 'other pairs' label wider than the budget does not widen the label column (it runs
        # into its row's empty plot instead, _draw_labels)
        label_col = max(label_col, _label_col(sec, sc, extra=not given))
    if given:
        for sec in sections:
            if sec.extra_row and (sec.above or _style.label_width(sc, sec.extra_row[0]) > label_col):
                sec.spill = 0.0 if sec.above else label_col + sc.inch(_style.MARK_PX["label_gap"])
    x0 = canvas.margin
    ax_left = x0 + label_col + sc.inch(_style.MARK_PX["label_gap"])
    ax_w = canvas.width - canvas.margin - ax_left
    # 2. header (title=False: none, its space given back)
    y = canvas.margin
    if title is not None:
        y = _style.title_block(canvas, x0, y, canvas.content_width, title, subtitle, view="plot")
    # one x scale per scale group (_scale_groups); a given xlim is shared by every panel. Sections with
    # the labels above their rows (width=) span the label column too: a scale group of their own.
    groups = _scale_groups(sections) if xlim is None else [0] * len(sections)
    if any(sec.above for sec in sections):
        groups = [(g, sec.above) for g, sec in zip(groups, sections)]
    geo = {g: ((x0, canvas.content_width) if isinstance(g, tuple) and g[1] else (ax_left, ax_w))
           for g in groups}
    lims, refs = {}, {}
    for g in dict.fromkeys(groups):
        members = [sec for sec, gg in zip(sections, groups) if gg == g]
        gw = geo[g][1]
        lims[g] = xlim if xlim is not None else _shared_xlim(members, gw, sc)
        spans = [_panel_width(sec, lims[g], gw, sc, len(members)) / gw for sec in members]
        refs[g] = _ref_ticks(lims[g], gw, sc, spans)
    undrawn: list = []
    for s, sec in enumerate(sections):
        cw = _cols_width(sec, sc)
        if s == 0:
            if title is not None:
                y += sc.space(_PX["after_title"])
        else:
            y += sc.space(_style._SPACE_PX["section"])
            if sec.heading:
                y = _style.title_block(canvas, x0, y, canvas.content_width, sec.heading, view=sec.view,
                                       title_role="section")
                y += sc.space(_PX["section_legend"])
        y = _style.legend_row(canvas, x0, y, canvas.content_width, _header_entries(sec, t), view=sec.view)
        y += sc.space(_style._SPACE_PX["after_legend"])
        if sec.cue and s == 0:
            y += sc.space(_style._SPACE_PX["cue"])
        elif cw > 0:
            y += sc.space(_PX["above_columns"] - _style._SPACE_PX["after_legend"] + 6)
        lim = lims[groups[s]]
        ref, step = refs[groups[s]]
        left, gw = geo[groups[s]]
        w = _panel_width(sec, lim, gw, sc, groups.count(groups[s]))
        h_px = sec.rows * sec.pitch
        a, b = lim
        P = canvas.panel(left, y, w, sc.inch(h_px), xlim=(a, a + (b - a) * w / gw), ylim=(h_px, 0.0))
        _apply_ticks(P, ref, step, sec.zero, sec.view)
        if sec.cue and s == 0:
            _cue(P, 0.0 if sec.above else label_col, sec.view)
        centres = [_centre(sec, k, sec.pitch, 1.0) for k in range(sec.rows)]
        undrawn += sec.draw(P, centres[:sec.n])
        _draw_labels(P, sec, centres)
        _style.axis_title(P, sec.axis, view=sec.view)
        y += sc.inch(h_px) + _style.axis_space(sc)
    if annotations:
        y = _annotate(canvas, x0, y, canvas.content_width, expl)
    return _Built(canvas.close(y), shortened, undrawn)


def _annotate(frame, x: float, y: float, width: float, expl: Explanation) -> float:
    sc = frame.scale
    y = _style.caption_block(frame, x, y, width, [expl.text()], view="plot")
    y += sc.space(_PX["caption_gap"])
    v = expl.verdict
    warn = v.status != "no_warning"
    return _style.verdict_card(frame, x, y, width, v.headline, getattr(v, "remedy", None) if warn else None,
                               warning=warn, view="plot")


# ------------------------------------------------------------------ drawing into the caller's axes (ax=)
def _ax_header(frame, width: float, subtitle: str) -> tuple[str, str | None]:
    """(title role, subtitle or None) of a figure drawn into a caller's axes: a panel of someone else's
    figure gets a section-size title below 5.5 in, and the subtitle only when it fits in two lines (the
    axis title still names the unit)."""
    role = "title" if width >= 5.5 else "section"
    lines = _style.wrap_text(subtitle, width, frame.scale.size("subtitle"))
    return role, (subtitle if len(lines) <= 2 else None)


def _block_height(frame, width: float, sec: _Section, first: bool, title: str | None, subtitle: str, t) -> float:
    sc = frame.scale
    h = 0.0
    if first:
        if title is not None:
            role, sub = _ax_header(frame, width, subtitle)
            h = _style.title_block(frame, 0.0, 0.0, width, title, sub, draw=False, title_role=role)
            h += sc.inch(_PX["after_title"])
    elif sec.heading:
        h = _style.title_block(frame, 0.0, 0.0, width, sec.heading, title_role="section", draw=False)
        h += sc.inch(_PX["section_legend"])
    h = _style.legend_row(frame, 0.0, h, width, _header_entries(sec, t), draw=False)
    h += sc.inch(_style._SPACE_PX["after_legend"])
    if sec.cue and first:
        h += sc.inch(_style._SPACE_PX["cue"])
    elif sec.columns:
        h += sc.inch(_PX["above_columns"] - _style._SPACE_PX["after_legend"] + 6)
    return h


def _into_axes(axes: Sequence, sections: list[_Section], title: str | None, subtitle: str, expl: Explanation,
               theme: Theme, annotations: bool, xlim: tuple[float, float] | None) -> _Built:
    """Draw the sections into the caller's axes, one per axes. Pass 1: limits of y, row labels, number
    columns, axis titles and the blocks above each axes (they are in the caller's layout); pass 2:
    the x-limits (Panel.fit_xlim settles the layout), the cue and the marks; then the labels move to
    the rows' final centres (split rows are centred with the axes' final size)."""
    fig = axes[0].figure
    sc = _style.Scale.of(fig)
    t = _style.tokens(theme)
    panels, label_rows, shortened = [], [], []
    for ax, sec in zip(axes, sections):
        _style.style_axes(ax, t, sc)
        P = _style.Panel(ax, t, sc)
        ax.set_ylim(sec.rows, 0)
        ss = ax.get_subplotspec()
        cell = ss.get_position(fig).width if ss is not None else ax.get_position().width
        budget = max(1.0, 0.45 * cell * fig.get_figwidth())
        shortened += _fit(sec, budget, sc)
        label_rows.append(_draw_labels(P, sec, [k + 0.5 for k in range(sec.rows)]))
        _style.axis_title(P, sec.axis, view=sec.view)
        panels.append(P)
    if fig.get_layout_engine() is not None:
        fig.draw_without_rendering()
    extras = []
    for P, sec in zip(panels, sections):
        geo = _style.split_offsets()
        if sec.split and 1.0 / P.dy() < geo["below"] + geo["above"] + 6:
            # rows too short for the lanes in the caller's axes: plain net bars, said in the notes
            sec.split = False
            sec.legend = [e for e in sec.legend if e.glyph == "net"]
            sec.legend = [_style.LegendEntry("net", "contribution", sec.legend[0].sub if sec.legend else None)]
            extras.append("The parts are not drawn: the rows of the given axes are too short for them "
                          "(use a taller axes, or the figure without ax=)")
    cols = [_label_col(sec, sc) + sc.inch(_style.MARK_PX["label_gap"]) for sec in sections]
    for s, (P, sec) in enumerate(zip(panels, sections)):
        fr = _style.Frame.on_axes(P.ax, t, sc)

        def height(fr=fr, P=P, sec=sec, s=s) -> float:
            return _block_height(fr, P.size()[0] + cols[s], sec, s == 0, title, subtitle, t)

        def draw(top: float, fr=fr, P=P, sec=sec, s=s) -> None:
            x0 = -cols[s]                 # the header starts at the row labels' left edge, as in our figures
            w = P.size()[0] + cols[s]
            y = -top
            if s == 0:
                if title is not None:
                    role, sub = _ax_header(fr, w, subtitle)
                    y = _style.title_block(fr, x0, y, w, title, sub, view="plot", title_role=role)
                    y += sc.inch(_PX["after_title"])
            elif sec.heading:
                y = _style.title_block(fr, x0, y, w, sec.heading, view=sec.view, title_role="section")
                y += sc.inch(_PX["section_legend"])
            _style.legend_row(fr, x0, y, w, _header_entries(sec, t), view=sec.view)
        # redrawn at the settled width; views side by side in one row reserve one header height
        _style.caller_header(P.ax, height, draw)
    if xlim is not None:
        for P, sec in zip(panels, sections):
            P.ax.set_xlim(*xlim)
            _style.set_xticks(P, zero=sec.zero, view=sec.view)
    else:
        groups = _scale_groups(sections)
        for _ in range(2 if len(panels) > 1 else 1):
            for P, sec, g in zip(panels, sections, groups):
                members = [sc_ for sc_, gg in zip(sections, groups) if gg == g]
                pts = [p for m in members for p in m.points if p is not None and np.isfinite(p)]
                right = [(x, s_) for m in members for x, s_, _, side in m.values if side > 0]
                left = [(x, s_) for m in members for x, s_, _, side in m.values if side <= 0]
                P.fit_xlim(pts, right=right, left=left, zero=sec.zero, view=sec.view)
    undrawn = []
    for s, (P, sec, rows) in enumerate(zip(panels, sections, label_rows)):
        if sec.cue and s == 0:
            _cue(P, cols[s], sec.view)
        centres = [_centre(sec, k, 1.0, P.dy()) for k in range(sec.rows)]
        undrawn += sec.draw(P, centres[:sec.n])
        if sec.pair_labels and 1.0 / P.dy() < 2.7 * _style.TYPE_PX["label"]:
            rows = _one_line_pairs(P, sec, rows)
        _move(rows, centres)
    _style.refresh_caller_headers(fig)
    if annotations:
        ax = panels[-1].ax
        tr = optional_import("matplotlib.transforms", "plot")
        frame = _style.Frame(fig, tr.Affine2D().scale(1.0, -1.0) + fig.dpi_scale_trans
                             + tr.ScaledTranslation(0.0, 0.0, ax.transAxes), t, sc, host=ax)
        _annotate(frame, -cols[-1], _style.axis_space(sc), panels[-1].size()[0] + cols[-1], expl)
    return _Built(fig, shortened, undrawn, extras)


# ------------------------------------------------------------------ the common driver
def _render(expl: Explanation, view: str, sections: list[_Section], title: str, subtitle: str, *, ax,
            theme: Theme, annotations: bool, notes: bool, xlim, show: bool, extras: Sequence[str] = (),
            shows: str | None = None, width: float | None = None, compact: bool = False,
            draw_title: bool = True):
    t = _style.resolve_theme(theme)
    shown_title = title if draw_title else None
    with _style.rc(t):
        if ax is None:
            built = _compose(sections, shown_title, subtitle, expl, t, annotations, xlim, width, compact)
        else:
            axes = list(ax) if isinstance(ax, (list, tuple, np.ndarray)) else [ax]
            built = _into_axes(axes, sections, shown_title, subtitle, expl, t, annotations, xlim)
    words = shows if shows is not None else _notes.VIEW_WORDS[view]
    extras = [_cap(e.rstrip(".")) + "." for e in list(extras) + built.extras if e]
    text = _notes.local_notes(expl, view, truncated=built.shortened, undrawn=built.undrawn, shows=words,
                              extras=extras, title=None if draw_title else _notes.header_line(title, subtitle))
    _notes.emit(built.fig, text, notes)
    return _style.finish(built.fig, show=show)


def _tail_parts_line(label: str, sums: Sequence[float], *, after_flag: bool = False) -> str:
    """The notes' line for the parts of a tail row, which is drawn as a net bar only (after_flag: the
    sentence that follows the tail-flag sentence about the same row)."""
    a, p, h = (fmt_sig(v, 2, signed=True) for v in sums)
    head = "It" if after_flag else f"The row \"{label}\""
    return (f"{head} is a net bar only; its summed parts: on its own {a}, + in pairs {p}, "
            f"+ in groups of 3+ {h} (each feature's parts are in to_pandas())")


def _bar_extras(expl: Explanation, max_display: int, split: bool) -> list[str]:
    shown, rest = _bar_rows(expl, max_display)
    out = []
    flagged = _tail_flagged(expl, shown, rest)
    if flagged:
        out.append(_tail_note(_tail_label(rest, _noun(expl)), len(rest)))
    if len(rest) and _has_split(expl, split):
        rows = [int(i) for i in rest]
        level = _level(expl)
        sums = [_z(np.sum(np.asarray(f)[rows]), level) for f in (expl.alone, expl.pairs_part, expl.higher_part)]
        if any(sums):           # every part at the rounding level: nothing left out of the figure
            line = _tail_parts_line(_tail_label(rest, _noun(expl)), sums, after_flag=flagged)
            if flagged:         # one paragraph about the tail row: the notes' budget keeps the lines after it
                out[-1] = out[-1] + " " + line
            else:
                out.append(line)
    if not _has_split(expl, split) and _se_missing(expl):
        k = (expl.plan.params or {}).get("n_pairs", "too few")
        out.append(_NO_SE_NOTE.format(k=k))
    return out


# ------------------------------------------------------------------ the views
def bars(expl: Explanation, *, max_display: int = 10, split: bool = True, ax=None, width: float | None = None,
         compact: bool = False, title: bool = True, xlim: tuple[float, float] | None = None, theme: Theme = "auto",
         show: bool = False, annotations: bool = False, notes: bool = True):
    """Net contribution bars with the three parts beneath on thin lanes; returns the Figure.

    Bar lengths are ``values``; the lanes are on its own, + in pairs and + in groups of 3+ (the
    remainder, which carries all of the values' error), each in its own direction colour."""
    width = _style.check_width(width, "bars", ax)
    compact = _style._check_compact(compact, ax)
    sec = _bars_section(expl, max_display, split, annotations)
    return _render(expl, "bars", [sec], _headline(expl), _moves(expl), ax=ax, theme=theme, annotations=annotations,
                   notes=notes, xlim=xlim, show=show, extras=_bar_extras(expl, max_display, split),
                   shows=None if _has_split(expl, split) else "each feature's contribution", width=width,
                   compact=compact, draw_title=bool(title))


def waterfall(expl: Explanation, *, max_display: int = 10, ax=None, width: float | None = None,
              compact: bool = False, title: bool = True, xlim: tuple[float, float] | None = None,
              theme: Theme = "auto", show: bool = False, annotations: bool = False, notes: bool = True):
    """Top-down waterfall from the reference average to the prediction; the steps are the
    values in the order of the bars and sum to the difference (with adjust=False a grey final step
    is the raw rule's gap)."""
    width = _style.check_width(width, "waterfall", ax)
    compact = _style._check_compact(compact, ax)
    sec = _waterfall_section(expl, max_display, annotations)
    vn, v0 = _levels(expl)
    if _media(expl):
        start = f"{v0} with {expl.reference}"
    else:
        start = f"the reference row, {v0}," if expl.background_rows == 1 else f"the average {v0}"
    head = f"From {start} to this prediction, {vn}"
    subtitle = f"Each {_noun(expl)}'s step in {expl.output_label}, largest first"
    if expl.background_rows != 1:
        subtitle += f"; the average is over {expl.background_rows:,} reference rows"
    shown, rest = _bar_rows(expl, max_display)
    extras = [_tail_note(_tail_label(rest, _noun(expl)), len(rest))] if _tail_flagged(expl, shown, rest) else []
    return _render(expl, "waterfall", [sec], head, subtitle, ax=ax, theme=theme, annotations=annotations,
                   notes=notes, xlim=xlim, show=show, extras=extras, width=width, compact=compact,
                   draw_title=bool(title))


def _ledger_title(expl: Explanation) -> tuple[str, str]:
    """Title naming the strongest pair (names cut to 2.6 in, so that one long name cannot overflow)."""
    rows, _ = _pair_items(expl, 1, 1.0)
    r = rows[0]
    (a, _), (b, _) = _style.fit_row_labels([(r["a"][0], None), (r["b"][0], None)], 2.6).labels
    title = f"Strongest pair interaction: {a} × {b}, index {fmt_sig(r['index'], 2, signed=True)}"
    sub = (f"Each pair's effect on {with_article(expl.output_label)} with the other {_noun(expl)}s absent and present, and the "
           f"pair index; away from {_reference(expl)}")
    return title, sub


def ledger(expl: Explanation, *, top: int = 8, share: float = 0.9, ax=None, width: float | None = None,
           compact: bool = False, title: bool = True, xlim: tuple[float, float] | None = None,
           theme: Theme = "auto", show: bool = False, annotations: bool = False, notes: bool = True):
    """Interaction ledger: for the leading pairs, the pair effect with all other features
    absent and present and the pair index, as dumbbells with three number columns."""
    if expl.pair_index is None:
        raise pair_error(expl)
    width = _style.check_width(width, "ledger", ax)
    compact = _style._check_compact(compact, ax)
    if _pairs_negligible(expl)[0]:
        return _ledger_negligible(expl, ax=ax, theme=theme, annotations=annotations, notes=notes, show=show,
                                  width=width, compact=compact, draw_title=bool(title))
    sec = _pairs_section(expl, top, share, annotations)
    sec.heading = None
    rows, others = _pair_items(expl, top, share)
    head, sub = _ledger_title(expl)
    extras = ([_others_line(others)] if others else []) + ([_ENDS_NOT_KEPT] if _ends_dropped(expl) else [])
    return _render(expl, "ledger", [sec], head, sub, ax=ax, theme=theme, annotations=annotations, notes=notes,
                   xlim=xlim, show=show, extras=extras, width=width, compact=compact, draw_title=bool(title))


def _ledger_negligible(expl: Explanation, *, ax, theme: Theme, annotations: bool, notes: bool, show: bool,
                       width: float | None = None, compact: bool = False, draw_title: bool = True):
    """Every pair index below the rounding level: a small figure with the title and one line instead of
    the ledger (gid 'ledger/index/none')."""
    t = _style.resolve_theme(theme)
    line = _no_pairs_line(expl)
    head = "No pair interaction above the rounding level"
    sub = f"Pair effects on {with_article(expl.output_label)}, away from {_reference(expl)}"
    with _style.rc(t):
        if ax is None:
            if width is None:
                canvas = _style.Canvas(_style.WIDTH, t, scale=_style.Scale(_style.WIDTH, compact=True)
                                       if compact else None)
            else:
                canvas = _style.Canvas(width, t, scale=dataclasses.replace(_style.Scale.fixed(),
                                                                           compact=bool(compact)))
            sc = canvas.scale
            y = canvas.margin
            if draw_title:
                y = _style.title_block(canvas, canvas.margin, y, canvas.content_width, head, sub, view="plot")
                y += sc.space(_PX["after_title"])
            for i, ln in enumerate(_style.wrap_text(line, canvas.content_width, sc.size("label"), balance=False)
                                   if width is not None else [line]):
                canvas.text(canvas.margin, y, ln, "label", ink="ink2", view="ledger", gid_role="index",
                            key="none" if i == 0 else ("none", i))
                y += sc.line("label")
            if annotations:
                y = _annotate(canvas, canvas.margin, y + sc.space(8), canvas.content_width, expl)
            fig = canvas.close(y)
        else:
            fig = ax.figure
            sc = _style.Scale.of(fig)
            _style.style_axes(ax, t, sc)
            ax.set_xticks([])
            ax.grid(False)
            P = _style.Panel(ax, t, sc)
            P.annotate(line, (0.0, 0.5), xycoords="axes fraction", ink="ink2", view="ledger", gid_role="index",
                       key="none")
    text = _notes.local_notes(expl, "ledger", shows=_notes.VIEW_WORDS["ledger"] + "; " + line,
                              title=None if draw_title else _notes.header_line(head, sub))
    _notes.emit(fig, text, notes)
    return _style.finish(fig, show=show)


def context(expl: Explanation, *, max_display: int = 10, ax=None, width: float | None = None,
            compact: bool = False, title: bool = True, xlim: tuple[float, float] | None = None,
            theme: Theme = "auto", show: bool = False, annotations: bool = False, notes: bool = True):
    """Each feature's effect on its own (others absent) and in full context (others present), for the
    features with the largest |interaction total| + |alone|, as dumbbells in direction colours."""
    width = _style.check_width(width, "context", ax)
    compact = _style._check_compact(compact, ax)
    sec = _context_section(expl, max_display, annotations)
    u = _noun(expl)
    head = f"{_what(expl)} {_levels(expl)[0]}: each {u} on its own and in full context"
    sub = (f"Effect of each {u} on {with_article(expl.output_label)} with the other {u}s absent and present, "
           f"away from {_reference(expl)}")
    return _render(expl, "context", [sec], head, sub, ax=ax, theme=theme, annotations=annotations, notes=notes,
                   xlim=xlim, show=show, width=width, compact=compact, draw_title=bool(title))


def plot(expl: Explanation, *, ax=None, width: float | None = None, compact: bool = False, title: bool = True,
         theme: Theme = "auto", show: bool = False, annotations: bool = False, notes: bool = True, **kw):
    """Bars with their parts above the largest pair interactions, sharing one x scale when their extents are
    comparable; in fallback
    status the context view above the bars. ``kw``: max_display, split (bars), top, share
    (pairs), xlim. ``ax``: a sequence of the panel count."""
    _check_kw(kw, _COMPOSITE_KW)
    width = _style.check_width(width, "plot", ax)
    compact = _style._check_compact(compact, ax)
    draw_title = bool(title)
    max_display = int(kw.get("max_display", 10))
    split = bool(kw.get("split", True))
    top, share = int(kw.get("top", 8)), float(kw.get("share", 0.9))
    xlim = kw.get("xlim")
    fallback = expl.verdict.status == "fallback"
    negligible = not fallback and _pairs_negligible(expl)[0]
    with_ledger = not fallback and _ledger_available(expl) and not negligible
    bars_sec = _bars_section(expl, max_display, split, annotations)
    extras = _bar_extras(expl, max_display, split)
    shows = None
    if fallback:
        ctx = _context_section(expl, max_display, annotations)
        bars_sec.heading = "Contributions and their parts"
        bars_sec.cue = False
        sections = [ctx, bars_sec]
        u = _noun(expl)
        head = f"{_what(expl)} {_levels(expl)[0]}: each {u} on its own and in full context"
        subtitle = (f"Effect of each {u} on {with_article(expl.output_label)} with the other {u}s absent and present, "
                    f"then the contributions, away from {_reference(expl)}")
        shows = ("each feature on its own and in full context, then each feature's contribution and its parts "
                 "(the verdict below says how to read the contributions)")
    else:
        sections = [bars_sec]
        head, subtitle = _headline(expl), _moves(expl)
        if with_ledger:
            sections.append(_pairs_section(expl, top, share, annotations))
            others = _pair_items(expl, top, share)[1]
            if others:
                extras.append(_others_line(others))
        elif negligible:
            extras.append(_no_pairs_line(expl))
        elif expl.pair_index is None and not _ends_dropped(expl) and len(expl.feature_names) >= 2:
            extras.append(_NO_TABLES)
        if _ends_dropped(expl):
            extras.append(_ENDS_NOT_KEPT)
        if not with_ledger:
            shows = _notes.VIEW_WORDS["bars"] if _has_split(expl, split) else "each feature's contribution"
    if ax is not None:
        axes = list(ax) if isinstance(ax, (list, tuple, np.ndarray)) else [ax]
        if len(axes) != len(sections):
            n = len(sections)
            raise ValueError(f"this explanation's composite has {n} panel(s); pass ax= as a sequence of {n} Axes")
        ax = axes
    return _render(expl, "plot", sections, head, subtitle, ax=ax, theme=theme, annotations=annotations,
                   notes=notes, xlim=xlim, show=show, extras=extras, shows=shows, width=width, compact=compact,
                   draw_title=draw_title)


# ------------------------------------------------------------------ accessor
class LocalPlots:
    """The figures of one explanation: ``expl.plot()`` and ``expl.plot.<view>()``.

    Calling the accessor draws the composite (bars with their parts above the largest pair
    interactions); each method draws one view. Every view returns a matplotlib Figure, needs
    matplotlib and costs no model call. Typing ``expl.plot`` lists the views. The same
    functions exist as ``shapcub.plots.bars(expl, ...)`` and so on.

    Common to all views: the title states the result, the subtitle names the scale and the
    reference rows, each panel names its unit. The figure is clean; how it was computed and
    what is guaranteed is printed as notes (``fig.notes``) and drawn only with
    ``annotations=True``. Numbers below 100 times their rounding level print as 0 and are
    not drawn.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np, shapcub
    >>> X = np.random.default_rng(0).normal(size=(50, 4))
    >>> expl = shapcub.explain(lambda Z: Z[:, 0] + Z[:, 1] * Z[:, 2], X[0], X)
    >>> fig = expl.plot(notes=False)
    >>> fig.savefig("explanation.png")                  # doctest: +SKIP
    """

    def __init__(self, expl: Explanation) -> None:
        self._expl = expl

    def __call__(self, **kw):
        """Draw the default figure: contribution bars above the largest pair interactions.

        The bars show each feature's net contribution with its three parts beneath (see
        :meth:`bars`); the lower panel shows the leading pairs (see :meth:`ledger`). The two
        panels share one x scale when the extent of the pair panel's data is 0.5 to 1.5 times
        that of the bars; otherwise each has its own scale and ticks. When the pair indices are
        all at the rounding level, or the method computes no pair tables, the figure has the bars
        only and the notes say why.
        In "fallback" status (threshold-like output) the context view is drawn above the bars
        instead: the contributions should not be read then.

        Parameters
        ----------
        annotations : bool, default False
            Also draw the guarantee words under the legend entries, the explanation's
            :meth:`~Explanation.text` as a caption and the verdict (a card when it warns). The
            default figure is clean: no method, guarantee or warning words in it.
        notes : bool, default True
            Print the notes once: what the figure shows, the method and its cost, the guarantee
            labels, the verdict, the short text, shortened labels and parts too small to draw.
            The same text is ``fig.notes``; False prints nothing.
        max_display : int, default 10
            Features drawn as bars; the rest are summed in one row "r other features", a net
            bar only (its summed parts are in the notes).
        split : bool, default True
            Draw the three parts under each bar.
        top : int, default 8
            Most pairs in the lower panel.
        share : float, default 0.9
            The lower panel shows the fewest pairs whose absolute indices reach this share of
            the total (at most ``top``).
        xlim : tuple of float or None, default None
            Shared x-axis limits; None fits the data and the printed numbers.
        ax : sequence of Axes or None, default None
            One Axes per panel (two with the pair panel or in fallback status, else one).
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
            Also show the figure with ``plt.show()``.

        Returns
        -------
        matplotlib.figure.Figure
            Save it with ``fig.savefig(path)`` (200 dpi). ``fig.notes`` holds the notes.

        Raises
        ------
        TypeError
            An unknown keyword, or ``text=`` (removed: use ``annotations=True``).
        ValueError
            ``ax`` with the wrong number of Axes.
            Also ``width`` below 3 in, the smallest this view supports.
        OptionalDependencyError
            matplotlib is not installed (an ``ImportError``).

        Notes
        -----
        No model call. Read the bar lengths under the values' guarantee label (in the notes);
        "on its own" and "+ in pairs" are exact for every model, and any error of a rule sits
        in "+ in groups of 3+".

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> fig = expl.plot(max_display=3, notes=False)
        >>> len(fig.axes) >= 2
        True
        """
        return plot(self._expl, **kw)

    def __repr__(self) -> str:
        return "\n".join([
            "Local views of one explanation (each returns a matplotlib Figure; no model call):",
            "  expl.plot()             bars with their parts above the largest pair interactions",
            "  expl.plot.bars()        contributions with their parts: on its own, + in pairs, + in groups of 3+",
            "  expl.plot.waterfall()   from the reference average to the prediction, one step per feature",
            "  expl.plot.ledger()      leading pairs: others absent, others present, pair index",
            "  expl.plot.context()     each feature on its own and in full context",
            "  annotations=True draws the guarantee words, the text and the verdict; notes=False prints nothing",
        ])

    def bars(self, **kw):
        """Bars of the contributions, each with its three parts beneath.

        One row per feature, largest absolute contribution first. The thick bar is the net
        contribution. Beneath it three thin lanes chain its parts: the feature on its own
        (exact for every model), + its share of pair interactions (exact for every model),
        + the remainder from groups of 3 or more features, which ends exactly at the end of
        the bar. Each lane takes its own direction colour, since a part can push the other way.

        What to read: the sign and size of each contribution, and whether it comes from the
        feature on its own or from interactions. What not to conclude: a contribution is not a
        causal effect, and a small one from a rule outside its exactness class does not show
        that the model ignores the feature; the "+ in groups of 3+" lane carries all of the
        rule's error.

        Parameters
        ----------
        max_display : int, default 10
            Features drawn; the rest are summed in one row "r other features", a net bar only
            (its summed parts are in the notes).
        split : bool, default True
            Draw the three lanes; False draws the bars only (with standard-error whiskers for
            sampling methods).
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
        annotations : bool, default False
            Also draw the guarantee words, the text as a caption and the verdict.
        notes : bool, default True
            Print the notes once (also ``fig.notes``); False prints nothing.
        show : bool, default False
            Also show the figure with ``plt.show()`` (for scripts). In a notebook the returned
            Figure displays by itself.

        Returns
        -------
        matplotlib.figure.Figure
            Save it with ``fig.savefig(path)``.

        Raises
        ------
        ValueError
            ``width`` below 3 in, the smallest this view supports.
        TypeError
            An unknown keyword.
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
        >>> expl = shapcub.explain(f, X[0], X)
        >>> fig = expl.plot.bars(max_display=2, notes=False)
        >>> type(fig).__name__
        'Figure'
        """
        return bars(self._expl, **kw)

    def waterfall(self, **kw):
        """Waterfall from the reference average to the prediction, one step per feature.

        The first row is the reference average, each following row adds one feature's
        contribution (largest absolute value first), and the last row is the prediction; the
        steps add up to the difference. With ``adjust=False`` a grey final step shows the raw
        rule's gap.

        What not to conclude: the order of the steps is by size, not a sequence in which
        features act; another order gives the same values.

        Parameters
        ----------
        max_display : int, default 10
            Features drawn as steps; the rest are summed in one step.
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
        annotations : bool, default False
            Also draw the guarantee words, the text as a caption and the verdict.
        notes : bool, default True
            Print the notes once (also ``fig.notes``); False prints nothing.
        show : bool, default False
            Also show the figure with ``plt.show()`` (for scripts). In a notebook the returned
            Figure displays by itself.

        Returns
        -------
        matplotlib.figure.Figure
            Save it with ``fig.savefig(path)``.

        Raises
        ------
        ValueError
            ``width`` below 3 in, the smallest this view supports.
        TypeError
            An unknown keyword.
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
        >>> expl = shapcub.explain(f, X[0], X)
        >>> type(expl.plot.waterfall(notes=False)).__name__
        'Figure'
        """
        return waterfall(self._expl, **kw)

    def ledger(self, **kw):
        """The interaction ledger: the leading pairs, with and without the other features.

        One row per pair, largest absolute pair index first. A stem runs from the pair's
        interaction effect with all other features absent (open circle) to the effect with all
        present (filled circle), each in its direction colour; an ink tick marks the pairwise
        interaction index. The three numbers are printed in columns at the right.

        What to read: which pairs interact and how much the context changes that. What not to
        conclude: the index is one summary between the two ends, not a third measurement; a
        long stem means the pair's effect depends on the other features.

        Parameters
        ----------
        top : int, default 8
            Most pairs drawn.
        share : float, default 0.9
            Draw the fewest pairs whose absolute indices reach this share of the total (at most
            ``top``); the rest are summed in a last row.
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
        annotations : bool, default False
            Also draw the guarantee words, the text as a caption and the verdict.
        notes : bool, default True
            Print the notes once (also ``fig.notes``); False prints nothing.
        show : bool, default False
            Also show the figure with ``plt.show()`` (for scripts). In a notebook the returned
            Figure displays by itself.

        Returns
        -------
        matplotlib.figure.Figure
            Save it with ``fig.savefig(path)``.
            When every pair index is at the rounding level, a small figure with one line saying
            so.

        Raises
        ------
        ValueError
            No pair tables: the method does not evaluate the pair coalitions (H(a, 1),
            H(1, b), sampling), or ``interactions=False``, or a row of a large data set.
            Also ``width`` below 3 in, the smallest this view supports.
        TypeError
            An unknown keyword.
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
        >>> expl = shapcub.explain(f, X[0], X)
        >>> type(expl.plot.ledger(top=3, notes=False)).__name__
        'Figure'
        """
        return ledger(self._expl, **kw)

    def context(self, **kw):
        """Each feature's effect on its own and in full context, both exact for every model.

        For each feature: an open circle at its effect with all other features absent ("on
        its own") and a filled circle at its effect with all other features present ("in full
        context"), joined by a stem, in direction colours, with both numbers at the right.
        Features are ranked by the size of both. This view needs no assumption on the model
        and is the one to read when the verdict says the output behaves like a threshold.

        What not to conclude: neither end is the Shapley value; the value lies in between only
        in simple cases.

        Parameters
        ----------
        max_display : int, default 10
            Features drawn.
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
        annotations : bool, default False
            Also draw the guarantee words, the text as a caption and the verdict.
        notes : bool, default True
            Print the notes once (also ``fig.notes``); False prints nothing.
        show : bool, default False
            Also show the figure with ``plt.show()`` (for scripts). In a notebook the returned
            Figure displays by itself.

        Returns
        -------
        matplotlib.figure.Figure
            Save it with ``fig.savefig(path)``.

        Raises
        ------
        ValueError
            ``width`` below 3 in, the smallest this view supports.
        TypeError
            An unknown keyword.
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
        >>> expl = shapcub.explain(f, X[0], X)
        >>> type(expl.plot.context(notes=False)).__name__
        'Figure'
        """
        return context(self._expl, **kw)
