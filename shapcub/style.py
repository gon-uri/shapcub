"""Visual style shared by every figure of shapcub.

The style is built from five layers, each usable on its own:

1. **Tokens**: `TOKENS["light"|"dark"]`, a `Tokens` record of the surface, inks,
   grid, zero line, the direction pair, part tints (`part_colour`), slate, the slate and teal ramps
   (`slate_cmap`, `teal_cmap`, `signed_cmap`), five categorical colours with "other", and the warning
   colours. `cell_text_colour` gives matrix numbers at 4.5:1.
2. **Typography and theme**: `font_family()` (the stack, with the DejaVu Sans fallback;
   `use_font` forces one face), `Scale` (sizes designed in px for a figure shown 900 px wide,
   converted to points for a figure width), `rc()`, `resolve_theme()`, `tokens()`.
3. **Figures and resolution**: `new_figure` creates figures outside pyplot at
   `FIGURE_DPI` (200); under IPython the PNG formatter returns the image with width and height
   metadata (`display_png`), so a notebook shows it at its logical size (`LOGICAL_DPI`), sharp.
4. **Layout engine in inches**: `Frame` / `Canvas` (inches from the top-left corner,
   text measured with the renderer), `Panel` (a data axes whose marks are sized in display px),
   `fit_xlim`, `nice_ticks`, `set_xticks`, `wrap_text` (balanced, no orphan word), `title_block`,
   `legend_row` with `LegendEntry`, `direction_cue`, `fit_row_labels`, `row_label`,
   `pair_row_label`, `value_label`, `axis_title`, `caption_block`, `verdict_card`, `figure_width`.
5. **Marks**, each taking a Panel and returning its artists, tagged with `gid()`:
   `rounded_bar`, `parts_chain`, `bar_row`, `whisker`, `waterfall_step`, `waterfall_endpoint`,
   `dumbbell`, `dot_style`, `matrix_tile`, `number_columns`.

At the end: the row labels in characters that the texts and tables use (`name_value`,
`unique_labels`) and `common_xlim`, one x range for aligned panels on a caller's figure.

matplotlib is imported inside the functions that need it (`pip install 'shapcub[plot]'`); importing
this module imports numpy only. Global rcParams are never changed: `rc()` is a context manager.
"""
from __future__ import annotations

import io
import math
import os as _os
import struct
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, NamedTuple, Sequence

import numpy as np

from shapcub._common import Theme, fmt_sig, optional_import

if TYPE_CHECKING:
    from shapcub._types import Explanation, ExplanationSet

__all__ = [
    # tokens and colour
    "Tokens", "TOKENS", "tokens", "mix", "direction_colour", "part_colour", "relative_luminance",
    "contrast_ratio", "cell_text_colour", "slate_cmap", "teal_cmap", "signed_cmap", "category_colours",
    # typography, theme, figures
    "FONT_STACK", "FALLBACK_FONT", "use_font", "font_family", "DISPLAY_PX", "FIGURE_DPI", "LOGICAL_DPI",
    "WIDTH", "MAX_WIDTH", "MARGIN", "TYPE_PX", "MARK_PX", "ROW_PX", "Scale", "display_png", "MIN_PT", "MIN_WIDTH",
    "check_width", "COMPACT_ROW_PX", "COMPACT_MARK_PX", "COMPACT_SPACE",
    # layout engine
    "Frame", "Canvas", "Panel", "style_axes", "display_text", "text_width", "wrap_text", "fit_xlim", "TICKS_MIN", "TICKS_MAX", "tick_count", "nice_ticks", "tick_text", "fitted_ticks",
    "set_xticks", "set_yticks", "ytick_width", "title_block", "caller_header", "refresh_caller_headers", "LegendEntry", "legend_row", "direction_cue", "FittedLabels",
    "fit_row_labels", "row_label", "pair_row_label", "value_label", "axis_title", "axis_space",
    "caption_block", "verdict_card", "figure_width", "fit_axis_text", "label_width", "label_budget", "split_offsets",
    "columns_width", "HATCH",
    # marks
    "Chain", "rounded_bar", "parts_chain", "bar_row", "whisker", "waterfall_step", "waterfall_endpoint",
    "dumbbell", "dot_style", "matrix_tile", "number_columns", "beeswarm_offsets", "HIGHLIGHT_RING_PX",
    "highlight_marks",
    # shared by both versions
    "GID_ROLES", "resolve_theme", "rc", "new_figure", "finish", "gid",
    # helpers shared with the text and tables
    "name_value", "unique_labels", "common_xlim",
]

_MINUS = "−"


def _plt_module(name: str = "matplotlib"):
    return optional_import(name, "plot")


# ================================================================== 1. tokens
@dataclass(frozen=True)
class Tokens:
    """Colour tokens of one theme. Text is always ink (`ink`, `ink2`, `muted`), never a
    data colour. `tints` are the shares of the direction colour mixed into the surface for the three
    parts (on its own, + in pairs, + in groups of 3+; the last also gets a 45° hatch in the full
    colour). `slate_ramp` and `teal` run from light to dark in the light theme and from dark to light
    in the dark theme (low to high in both)."""

    name: Literal["light", "dark"]
    surface: str
    ink: str
    ink2: str
    muted: str
    grid: str
    zero: str
    up: str
    down: str
    tints: tuple[float, float, float]
    slate: str
    slate_ramp: tuple[str, ...]
    teal: tuple[str, ...]
    categories: tuple[str, ...]
    other: str
    neutral: str
    warning: str
    warning_card: str


TOKENS: Mapping[str, Tokens] = {
    "light": Tokens(
        name="light", surface="#FFFFFF", ink="#15171C", ink2="#4A505C", muted="#676D78",
        grid="#E4E6EA", zero="#BEC3CB", up="#EE5D3B", down="#4F5FD6", tints=(1.0, 0.52, 0.24),
        slate="#3A4150", slate_ramp=("#EEF0F3", "#C9CED8", "#8C95A6", "#4F596C", "#1E2533"),
        teal=("#72BFA8", "#47A98F", "#248A75", "#156A5A", "#0C4A40"),
        categories=("#7A3FB8", "#E08A1E", "#0A85B8", "#C2477F", "#2E7D1F"), other="#B4B9C2",
        neutral="#EEF0F3", warning="#E09A10", warning_card="#FBF0D9"),
    "dark": Tokens(
        name="dark", surface="#14161B", ink="#ECEEF2", ink2="#AEB3BD", muted="#8E949F",
        grid="#262A31", zero="#3C414B", up="#EC6446", down="#6F80EE", tints=(1.0, 0.70, 0.46),
        slate="#C3C9D3", slate_ramp=("#1E2229", "#2E3646", "#4F5C78", "#8A98B8", "#D3DAEA"),
        teal=("#245E53", "#2F7D6B", "#40A088", "#6CC8AE", "#A6E6D2"),
        categories=("#9855E1", "#AA6400", "#4299C7", "#C3698E", "#5BA74E"), other="#5C626D",
        neutral="#2A2E36", warning="#F0B43C", warning_card="#2A2416"),
}

_PART_KINDS = ("alone", "pairs", "higher")


def _rgb(colour: str) -> np.ndarray:
    c = colour.lstrip("#")
    if len(c) != 6:
        raise ValueError(f"expected a colour '#RRGGBB', not {colour!r}")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], dtype=float) / 255.0


def _hex(rgb: np.ndarray) -> str:
    return "#" + "".join(f"{int(round(float(v) * 255)):02X}" for v in np.clip(rgb, 0.0, 1.0))


def mix(colour: str, into: str, share: float) -> str:
    """`share` of `colour` mixed into `into` (sRGB components, as a tint over a surface): share 1 gives
    `colour`, share 0 gives `into`."""
    return _hex(share * _rgb(colour) + (1.0 - share) * _rgb(into))


def direction_colour(t: Tokens, value: float) -> str:
    """`t.up` for value > 0 (pushes the prediction up), `t.down` for value < 0, and muted ink for an
    exact 0 (or NaN): a value that pushes neither way gets no direction colour."""
    if value > 0:
        return t.up
    if value < 0:
        return t.down
    return t.muted


def part_colour(t: Tokens, value: float, kind: str) -> str:
    """Colour of a part of a contribution: the direction colour of `value` mixed into the surface with
    the share of `kind` ('alone' 100 %, 'pairs' 52 % (dark 70 %), 'higher' 24 % (dark 46 %), the
    hatch of 'higher' is drawn in the full direction colour); 'net' is the direction colour."""
    if kind == "net":
        return direction_colour(t, value)
    if kind not in _PART_KINDS:
        raise ValueError(f"kind must be 'net', 'alone', 'pairs' or 'higher', not {kind!r}")
    return mix(direction_colour(t, value), t.surface, t.tints[_PART_KINDS.index(kind)])


def _slate_part(t: Tokens, kind: str) -> str:
    return t.slate if kind == "net" else mix(t.slate, t.surface, t.tints[_PART_KINDS.index(kind)])


def relative_luminance(colour: str) -> float:
    """WCAG 2 relative luminance of an sRGB colour."""
    c = _rgb(colour)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def contrast_ratio(a: str, b: str) -> float:
    """WCAG 2 contrast ratio of two colours (1 to 21)."""
    la, lb = sorted((relative_luminance(a), relative_luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


_CELL_INKS = (TOKENS["light"].ink, TOKENS["dark"].ink)


def cell_text_colour(cell: str, minimum: float = 4.5) -> str:
    """Colour of a number printed on a filled cell: the ink (light theme's or dark theme's) with the
    higher contrast; when neither reaches `minimum` (mid-tones), pure black or white, whichever is
    higher (one of them always reaches 4.58:1)."""
    if not isinstance(cell, str):
        cell = _to_hex(cell)
    best = max(_CELL_INKS, key=lambda ink: contrast_ratio(ink, cell))
    if contrast_ratio(best, cell) >= minimum:
        return best
    return max(("#000000", "#FFFFFF"), key=lambda ink: contrast_ratio(ink, cell))


def _to_hex(colour) -> str:
    mpl = _plt_module()
    return mpl.colors.to_hex(colour, keep_alpha=False).upper()


def _ramp(name: str, colours: Sequence[str]):
    mpl = _plt_module()
    return mpl.colors.LinearSegmentedColormap.from_list(name, list(colours), N=256)


def slate_cmap(theme: Theme = "auto"):
    """Unsigned magnitude ramp (matrix of mean |pair index|): `tokens.slate_ramp`, low to high."""
    t = tokens(theme)
    return _ramp(f"shapcub_slate_{t.name}", t.slate_ramp)


def teal_cmap(theme: Theme = "auto"):
    """Feature-value ramp (beeswarm, dependence): `tokens.teal`, low to high."""
    t = tokens(theme)
    return _ramp(f"shapcub_teal_{t.name}", t.teal)


def signed_cmap(theme: Theme = "auto"):
    """Signed ramp (signed pair matrix): pushes down → neutral midpoint → pushes up. Use it with limits
    ±max |value| so that 0 sits on the neutral midpoint."""
    t = tokens(theme)
    return _ramp(f"shapcub_signed_{t.name}", (t.down, t.neutral, t.up))


def category_colours(theme: Theme, k: int) -> list[str]:
    """The first k categorical colours (at most 5; the rest of a feature's values take `tokens.other`)."""
    t = tokens(theme)
    if k > len(t.categories):
        raise ValueError(f"at most {len(t.categories)} categorical colours; fold the rest into 'other'")
    return list(t.categories[:k])


# ================================================================== 2. typography
FONT_STACK: tuple[str, ...] = ("Inter", "Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans")
FALLBACK_FONT = "DejaVu Sans"
DISPLAY_PX = 900            # sizes are designed for a figure shown this many px wide
FIGURE_DPI = 200            # figures are created at this resolution
WIDTH = 8.0                 # default figure width in inches
MAX_WIDTH = 11.0            # widening stops here (labels are truncated instead)
MARGIN = 0.22               # outer margin in inches
LOGICAL_DPI = DISPLAY_PX / WIDTH   # a notebook shows a WIDTH-inch figure DISPLAY_PX px wide (2x density at 200 dpi)
MIN_PT = 7.0                # width=: no text below this many points (Scale.fixed)
# width=: the smallest figure width in inches each view supports (found by rendering test cases
# with long names and 40 features, light and dark, clean and annotated); narrower raises ValueError
MIN_WIDTH: Mapping[str, float] = {
    "bars": 3.0, "waterfall": 3.0, "ledger": 3.0, "context": 3.0, "plot": 3.0,
    "importance": 3.0, "beeswarm": 4.5, "average_waterfall": 3.0, "compare": 3.0, "group_difference": 3.0,
    "summary": 4.5, "dependence": 3.0, "interactions": 4.5,
}

# type sizes in display px; nothing below 10 px
TYPE_PX: Mapping[str, float] = {"title": 20.0, "subtitle": 13.5, "section": 14.5, "label": 13.0, "value": 12.5,
                                "tick": 11.5, "axis": 11.5, "small": 10.5}
# mark sizes in display px
MARK_PX: Mapping[str, float] = {
    "net": 12.0, "waterfall": 14.0, "group": 13.0, "max_bar": 24.0, "radius": 3.0,
    "lane": 4.5, "lane_gap": 2.0, "lane_top": 3.5, "lane_radius": 1.6, "min_part": 3.0, "part_tick": 1.0,
    "grid": 1.0, "zero": 1.3, "joint": 0.8, "connector": 0.9, "rule": 1.0,
    "value_gap": 6.0, "label_gap": 12.0, "column_gap": 18.0,
    "stem": 1.6, "dot": 9.5, "dot_ring": 2.0, "open_ring": 1.9, "index": 14.0, "index_width": 2.2,
    "whisker": 1.2, "cap": 3.5, "knockout": 1.5, "endpoint": 16.0, "endpoint_width": 2.2,
    "gutter": 2.0, "tile_radius": 3.0,
}
# row pitch in display px: split rows (net bar + three lanes), plain bars, two-line pair rows, waterfall
ROW_PX: Mapping[str, float] = {"split": 44.0, "plain": 30.0, "pair": 40.0, "waterfall": 30.0}
_LEAD = 1.32                # line height / font size

# compact=True (figures for a paper, Scale.compact): the least row pitch that keeps every text legible and
# separate. Split rows are 70 % of ROW_PX with a net bar and lanes 70 % as thick (lanes not below 3 px,
# hatch kept); plain bars and waterfall steps keep a 17 px label line and 4-5 px between rows; pair rows
# fit their two-line labels (31 px of text) and keep the gap between two pairs clearly wider than the
# line gap inside one (36 px, the pitch of the Top pairs list beside a matrix; 34 px read as one list of
# lines); context rows a one-line label. Text keeps its size. Found by rendering test cases.
COMPACT_ROW_PX: Mapping[str, float] = {"split": 31.0, "plain": 22.0, "pair": 36.0, "waterfall": 22.0,
                                       "context": 24.0}
COMPACT_MARK_PX: Mapping[str, float] = {"net": 8.5, "waterfall": 10.0, "group": 9.0, "lane": 3.2, "lane_gap": 1.4,
                                        "lane_top": 2.5, "lane_radius": 1.2, "endpoint": 12.0}
COMPACT_SPACE = 0.7         # compact=True: spaces between blocks (title, legend, panels, axis titles) x this


_FONT_OVERRIDE: list[tuple[str, ...] | None] = [None]


def use_font(name: str | Sequence[str] | None) -> None:
    """Draw every shapcub figure with this font family (or list of families) instead of FONT_STACK;
    None restores the stack. Tests call use_font(FALLBACK_FONT) so that layouts are the same on every
    machine; a user can pass the face of their documents."""
    if name is None:
        _FONT_OVERRIDE[0] = None
    else:
        _FONT_OVERRIDE[0] = (name,) if isinstance(name, str) else tuple(name)
    _family_cache.cache_clear()
    _weights.cache_clear()


@lru_cache(maxsize=4)
def _family_cache(override: tuple[str, ...] | None) -> tuple[str, ...]:
    fm = _plt_module("matplotlib.font_manager")
    installed = {f.name for f in fm.fontManager.ttflist}
    wanted = override if override is not None else FONT_STACK
    fams = [f for f in wanted if f in installed]
    if FALLBACK_FONT not in fams:
        fams.append(FALLBACK_FONT)        # glyph fallback (arrows, ≤, −) and the last resort
    return tuple(fams)


@lru_cache(maxsize=16)
def _weights(family: tuple[str, ...]) -> frozenset:
    """Weights available in every family of the list (each family is searched for glyph fallback)."""
    fm = _plt_module("matplotlib.font_manager")
    common = None
    for name in family:
        have = {fm.weight_dict.get(f.weight, f.weight) if isinstance(f.weight, str) else int(f.weight)
                for f in fm.fontManager.ttflist if f.name == name}
        common = have if common is None else common & have
    return frozenset(common or ())


def _weight(weight: str) -> str | int:
    """'semibold' as the weight of 500-650 nearest 600 that every family of the stack has (a number, so
    that matplotlib finds it without a warning), else 'bold'."""
    if weight not in ("semibold", "demibold"):
        return weight
    have = [w for w in _weights(tuple(font_family())) if 500 <= w <= 650]
    return min(have, key=lambda w: abs(w - 600)) if have else "bold"


def font_family() -> list[str]:
    """The installed families of the stack (or of use_font) in order, ending with DejaVu Sans; a list,
    so that matplotlib falls back glyph by glyph. Missing families are dropped (no font warnings)."""
    return list(_family_cache(_FONT_OVERRIDE[0]))


@dataclass(frozen=True)
class Scale:
    """Display px → points and inches for a figure `width` inches wide shown DISPLAY_PX px wide.

    `floor` is the smallest font size in points (0: none). A figure drawn at a given width (the views'
    ``width=``) uses Scale.fixed(): the sizes of the default WIDTH whatever the canvas width, with no
    text below MIN_PT; the layout then reflows on the narrower (or wider) canvas. `compact` (the views'
    ``compact=True``): rows of COMPACT_ROW_PX with the thinner marks of COMPACT_MARK_PX, and the spaces
    between blocks times COMPACT_SPACE (`row`, `mark`, `space`); type sizes are unchanged."""

    width: float = WIDTH
    floor: float = 0.0
    compact: bool = False

    def pt(self, px: float) -> float:
        """Points for `px` display px."""
        return px * 72.0 * self.width / DISPLAY_PX

    def inch(self, px: float) -> float:
        """Inches for `px` display px."""
        return px * self.width / DISPLAY_PX

    def font(self, px: float) -> float:
        """Font size in points for a type size of `px` display px, at least `floor`."""
        return max(self.pt(px), self.floor)

    def size(self, role: str) -> float:
        """Font size in points of a TYPE_PX role (at least `floor`)."""
        return self.font(TYPE_PX[role])

    @classmethod
    def fixed(cls) -> "Scale":
        """The scale of a figure drawn at a given width (``width=``): type and marks keep the size they
        have at the default WIDTH, in points and inches, and no text is below MIN_PT points."""
        return cls(WIDTH, MIN_PT)

    def line(self, role: str, lead: float = _LEAD) -> float:
        """Line height in inches of a TYPE_PX role."""
        return self.size(role) * lead / 72.0

    def row(self, kind: str) -> float:
        """Row pitch in display px: ROW_PX[kind], or COMPACT_ROW_PX[kind] when compact."""
        return COMPACT_ROW_PX[kind] if self.compact else ROW_PX[kind]

    def mark(self, name: str) -> float:
        """A mark size in display px: MARK_PX[name], or COMPACT_MARK_PX[name] (where it has one) when
        compact."""
        if self.compact and name in COMPACT_MARK_PX:
            return COMPACT_MARK_PX[name]
        return MARK_PX[name]

    def space_px(self, px: float) -> float:
        """A space between blocks in display px: px, or COMPACT_SPACE x px when compact."""
        return px * COMPACT_SPACE if self.compact else px

    def space(self, px: float) -> float:
        """A space between blocks of `px` display px, in inches (space_px)."""
        return self.inch(self.space_px(px))

    @classmethod
    def of(cls, fig) -> "Scale":
        """Scale of an existing figure (a caller's): its width, at least 6.4 in, so that type in a
        small figure stays readable."""
        return cls(max(float(fig.get_figwidth()), 6.4))


# ================================================================== themes
def resolve_theme(theme: Theme = "auto") -> Literal["light", "dark"]:
    """'auto': dark if the luminance of rcParams['axes.facecolor'] is below 0.5.

    Luminance is the Rec. 709 weighting of the sRGB components (0.2126 R + 0.7152 G + 0.0722 B);
    a fully transparent face colour counts as light.
    """
    if theme in ("light", "dark"):
        return theme
    if theme != "auto":
        raise ValueError(f"theme must be 'auto', 'light' or 'dark', not {theme!r}")
    mpl = _plt_module()
    r, g, b, a = mpl.colors.to_rgba(mpl.rcParams["axes.facecolor"])
    if a == 0.0:
        return "light"
    return "dark" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else "light"


def tokens(theme: Theme | Tokens = "auto") -> Tokens:
    """The Tokens of a theme ('auto' resolved by resolve_theme); a Tokens passes through."""
    if isinstance(theme, Tokens):
        return theme
    return TOKENS[resolve_theme(theme)]


def rc(theme: Theme = "auto"):
    """matplotlib.rc_context for shapcub figures (global rcParams untouched): the font stack
    (font_family), the TYPE_PX sizes at the default width (Scale()) and, in dark mode, the dark
    tokens for text, ticks, edges and grid; when the current style has a light axes face
    (theme="dark" forced), also the dark surface for the figures and axes created inside the
    context. The views set every colour and size on their artists from Tokens and Scale; the
    context only supplies the fonts and the defaults of anything else drawn inside it."""
    mpl = _plt_module()
    resolved = resolve_theme(theme)
    sc = Scale()
    params: dict[str, object] = {
        "font.family": font_family(),
        "axes.unicode_minus": True,
        "axes.labelsize": sc.size("axis"),
        "xtick.labelsize": sc.size("tick"),
        "ytick.labelsize": sc.size("tick"),
        "axes.titlesize": sc.size("title"),
        "figure.titlesize": sc.size("title"),
        "legend.fontsize": sc.size("tick"),
    }
    if resolved == "dark":
        d = TOKENS["dark"]
        params.update({
            "text.color": d.ink, "axes.labelcolor": d.ink2, "axes.edgecolor": d.zero,
            "xtick.color": d.ink2, "ytick.color": d.ink2, "grid.color": d.grid,
            "legend.labelcolor": d.ink,
        })
        if resolve_theme("auto") == "light":
            # theme="dark" asked for on a light style: figures created in this context get a dark face,
            # else light marks and text would be drawn on white (a caller's figure keeps its face)
            params.update({"figure.facecolor": d.surface, "axes.facecolor": d.surface})
    return mpl.rc_context(params)


# ================================================================== 3. figures and resolution
def new_figure(size: tuple[float, float], nrows: int = 1, ncols: int = 1, *, sharex: bool = False,
               sharey: bool = False, height_ratios: Sequence[float] | None = None,
               width_ratios: Sequence[float] | None = None, dpi: float = FIGURE_DPI,
               layout: str | None = "constrained", theme: Theme | None = None):
    """(Figure, axes) built with matplotlib.figure.Figure, outside pyplot (displays once).

    `axes` is one Axes for a 1×1 grid, the numpy array of `Figure.subplots` for a larger grid, and
    None for nrows=0 (a figure composed by the layout engine, see Canvas). The figure is created at
    `dpi` (FIGURE_DPI = 200, so that savefig without arguments is sharp), uses the `layout` engine
    ('constrained' for the version-1 views, None for Canvas) and is never registered with pyplot.
    With `theme` its face is that theme's surface. Under IPython a PNG formatter is registered that
    shows it at its logical size (display_png).
    """
    figure_mod = _plt_module("matplotlib.figure")
    _ipython_png(figure_mod.Figure)
    kw: dict[str, Any] = {}
    if theme is not None:
        kw["facecolor"] = tokens(theme).surface
    fig = figure_mod.Figure(figsize=tuple(size), dpi=dpi, layout=layout, **kw)
    fig._shapcub = True
    if nrows == 0:
        return fig, None
    axes = fig.subplots(nrows, ncols, sharex=sharex, sharey=sharey, squeeze=True,
                        height_ratios=height_ratios, width_ratios=width_ratios)
    return fig, axes


def _png_size(data: bytes) -> tuple[int, int]:
    """(width, height) in pixels from a PNG's IHDR chunk."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    return struct.unpack(">II", data[16:24])


def display_png(fig, *, dpi: float | None = None) -> tuple[bytes, dict[str, int]]:
    """(PNG bytes, {'width', 'height'}) as the notebook formatter returns them.

    The PNG is rendered at the figure's dpi (FIGURE_DPI), optimised, with a tight bounding box for
    figures laid out by matplotlib and the figure's own margins for a Canvas; width and height are
    the logical size in px (pixels × LOGICAL_DPI / dpi), so that the notebook shows the figure at the
    size of a 112.5 dpi image with about twice the pixel density."""
    dpi = float(dpi or fig.dpi)
    buf = io.BytesIO()
    tight = getattr(fig, "_shapcub_tight", True)
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight" if tight else None,
                facecolor=fig.get_facecolor(), pil_kwargs={"optimize": True})
    data = buf.getvalue()
    w, h = _png_size(data)
    return data, {"width": int(round(w * LOGICAL_DPI / dpi)), "height": int(round(h * LOGICAL_DPI / dpi))}


_PREVIOUS_PNG: list[Callable | None] = [None]


def _shapcub_png(fig):
    """PNG formatter registered for matplotlib Figures: shapcub's figures (new_figure) as display_png,
    any other figure by the formatter that was registered before (matplotlib-inline's, or IPython's
    print_figure), so that a user's own figures display as before."""
    if getattr(fig, "_shapcub", False):
        return display_png(fig)
    prev = _PREVIOUS_PNG[0]
    if prev is not None:
        return prev(fig)
    from IPython.core.pylabtools import print_figure
    return print_figure(fig, "png", bbox_inches="tight")


def _ipython_png(figure_cls) -> None:
    """Under IPython, register _shapcub_png as the PNG formatter of Figure, so that a returned figure
    displays as an image (in a fresh kernel without pyplot too: without a formatter the cell shows
    ``<Figure size ...>``) at its logical size. A formatter registered by someone else (the inline
    backend, re-registered by ``%matplotlib inline``) is kept as the delegate for other figures and
    wrapped again at the next new_figure. Figures are never registered with pyplot, so the inline
    backend does not show them a second time."""
    ipython = sys.modules.get("IPython")
    if ipython is None:
        return
    try:
        shell = ipython.get_ipython()
        png = shell.display_formatter.formatters["image/png"] if shell is not None else None
    except Exception:  # an IPython without a display system: nothing to do
        return
    if png is None:
        return
    try:
        current = png.lookup_by_type(figure_cls)
    except KeyError:
        current = None
    if current is _shapcub_png:
        return
    _PREVIOUS_PNG[0] = current
    png.for_type(figure_cls, _shapcub_png)


def finish(fig, *, show: bool = False):
    """Return fig; with show=True attach it to pyplot and call plt.show() (the only show() call)."""
    if show:
        plt = _plt_module("matplotlib.pyplot")
        plt.figure(fig)
        plt.show()
    return fig


# ================================================================== artist ids
GID_ROLES: tuple[str, ...] = (
    # data marks
    "net", "alone", "pairs", "higher", "tail", "whisker", "tie", "highlight", "absent", "present", "index",
    "point", "alone_point", "gap_line", "step",
    # text, layout and the parts of marks
    "title", "subtitle", "section", "legend", "cue", "label", "value", "axis_title", "tick", "grid", "zero",
    "joint", "drop", "small", "stem", "dot", "tile", "column", "header", "caption", "verdict", "rule",
    "connector", "endpoint", "key",
)


def _key_text(key: str | int | tuple) -> str:
    if isinstance(key, tuple):
        return ",".join(_key_text(k) for k in key)
    if isinstance(key, (int, np.integer)):
        return str(int(key))
    return str(key)


def gid(view: str, role: str, key: str | int | tuple) -> str:
    """'shapcub/{view}/{role}/{key}' for Artist.set_gid; role in GID_ROLES.

    A tuple key is written with commas, e.g. (1, 2) -> '1,2'; sub-artists of a row (its printed
    value, the dotted tick) use the key (row key, 'value') / (row key, 'tick').
    """
    if role not in GID_ROLES:
        raise ValueError(f"role must be one of {GID_ROLES}, not {role!r}")
    return f"shapcub/{view}/{role}/{_key_text(key)}"


def _tag(artist, view: str | None, role: str, key) -> Any:
    if view is not None and artist is not None:
        artist.set_gid(gid(view, role, key))
    return artist


# ================================================================== 4. layout engine (inches)
@lru_cache(maxsize=1)
def _renderer():
    from matplotlib.backends.backend_agg import RendererAgg
    return RendererAgg(16, 16, FIGURE_DPI)


@lru_cache(maxsize=65536)
def _measure(s: str, size: float, weight: str, family: tuple[str, ...]) -> float:
    if not s:
        return 0.0
    fm = _plt_module("matplotlib.font_manager")
    prop = fm.FontProperties(family=list(family), size=size, weight=_weight(weight))
    w, _, _ = _renderer().get_text_width_height_descent(s, prop, ismath=False)
    return float(w) / FIGURE_DPI


_DISPLAY_SUBS = ((" <= ", " \u2264 "), (" >= ", " \u2265 "))


def display_text(s: str) -> str:
    """The string as drawn into a figure: the ASCII comparison of the guarantee words ('exact if
    interaction order <= 4') becomes the mathematical sign ('≤'). Display only: the library's strings,
    the notes, the echoes and the wording rule stay ASCII. Frame.text, Panel.annotate and text_width
    apply it, so what is measured is what is drawn."""
    s = str(s)
    for a, b in _DISPLAY_SUBS:
        s = s.replace(a, b)
    return s


def text_width(s: str, size: float, weight: str = "normal", family: Sequence[str] | None = None) -> float:
    """Width in inches of one line of text at `size` points, measured with the renderer and the font
    that will draw it (font_family() by default); no math parsing. Measures display_text(s)."""
    return _measure(display_text(s), round(float(size), 4), weight, tuple(family or font_family()))


def _greedy(words: list[str], width: float, size: float, weight: str, family) -> list[str]:
    lines: list[str] = []
    cur = ""
    for w in words:
        trial = f"{cur} {w}" if cur else w
        if not cur or text_width(trial, size, weight, family) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def wrap_text(s: str, width: float, size: float, weight: str = "normal", family: Sequence[str] | None = None,
              *, balance: bool = True, cut: bool = False) -> list[str]:
    """Lines of `s` at most `width` inches wide (measured). With balance=True the lines are balanced:
    the narrowest width that keeps the greedy line count, so that no line is much shorter than the
    others; in every case a last line of one word takes one more word from the line above when that
    fits (no orphan word). Newlines in `s` start paragraphs. A single word longer than `width` stays
    on its own line (cut it first with fit_row_labels when it must fit); cut=True cuts such a word in
    the middle (an ellipsis) to the width (the figures drawn at a given width: the notes have it whole)."""
    out: list[str] = []
    for para in str(s).split("\n"):
        words = para.split()
        if cut:
            words = [_cut_middle(w, width, size, weight) for w in words]
        if not words:
            out.append("")
            continue
        lines = _greedy(words, width, size, weight, family)
        if balance and len(lines) > 1:
            lo, hi = max(text_width(w, size, weight, family) for w in words), width
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                if len(_greedy(words, mid, size, weight, family)) <= len(lines):
                    hi = mid
                else:
                    lo = mid
            lines = _greedy(words, hi, size, weight, family)
        if len(lines) > 1 and len(lines[-1].split()) == 1:
            prev = lines[-2].split()
            if len(prev) > 1:
                moved = f"{prev[-1]} {lines[-1]}"
                if text_width(moved, size, weight, family) <= width:
                    lines[-2:] = [" ".join(prev[:-1]), moved]
        out.extend(lines)
    return out


_INKS = ("ink", "ink2", "muted")


class Frame:
    """Draws figure-level text and shapes in inches from an origin, y downwards.

    A Canvas is a Frame whose origin is the figure's top-left corner; `Frame.on_axes(ax)` gives a Frame
    whose origin is the top-left corner of a caller's axes (negative y is above it), so that the
    blocks (title_block, legend_row, caption_block, verdict_card) work in both. `ink` arguments take
    'ink', 'ink2', 'muted' (the theme's inks) or a colour."""

    def __init__(self, fig, transform, theme: Theme | Tokens = "auto", scale: Scale | None = None, *, host=None):
        self.fig = fig
        self.transform = transform
        self.tokens = tokens(theme)
        self.scale = scale or Scale.of(fig)
        self.host = host            # None: artists belong to the figure; an Axes: to that axes

    @classmethod
    def on_axes(cls, ax, theme: Theme | Tokens = "auto", scale: Scale | None = None) -> "Frame":
        """A Frame anchored at the top-left corner of `ax` (y < 0 is above it). Its artists belong to the
        axes and are not clipped, so a layout engine (constrained layout of the caller's figure) and
        bbox_inches='tight' make room for them, and they move with the axes."""
        tr = _plt_module("matplotlib.transforms")
        fig = ax.figure
        transform = tr.Affine2D().scale(1.0, -1.0) + fig.dpi_scale_trans + tr.ScaledTranslation(0.0, 1.0, ax.transAxes)
        return cls(fig, transform, theme, scale, host=ax)

    def _add(self, artist):
        artist.set_clip_on(False)
        if self.host is None:
            self.fig.add_artist(artist)
        else:
            self.host.add_artist(artist)
        return artist

    # ---- colours and sizes
    def colour(self, ink: str) -> str:
        """The theme's ink for 'ink', 'ink2', 'muted', else `ink` itself."""
        return getattr(self.tokens, ink) if ink in _INKS else ink

    def size(self, role: str) -> float:
        return self.scale.size(role)

    def measure(self, s: str, role: str = "label", weight: str = "normal") -> float:
        """Width in inches of `s` in a TYPE_PX role."""
        return text_width(s, self.scale.size(role), weight)

    def line(self, role: str, lead: float = _LEAD) -> float:
        """Line height in inches of a role."""
        return self.scale.line(role, lead)

    # ---- drawing
    def text(self, x: float, y: float, s: str, role: str = "label", *, ink: str = "ink", weight: str = "normal",
             ha: str = "left", va: str = "top", view: str | None = None, gid_role: str = "label", key=0, **kw):
        """One line of text at (x, y) inches; returns the Text."""
        host = self.fig if self.host is None else self.host
        t = host.text(x, y, display_text(s), transform=self.transform, fontsize=self.scale.size(role), color=self.colour(ink),
                      fontweight=_weight(weight), ha=ha, va=va, fontfamily=font_family(), parse_math=False,
                      clip_on=False, **kw)
        return _tag(t, view, gid_role, key)

    def rect(self, x: float, y: float, w: float, h: float, colour: str, *, radius: float = 0.0, hatch: str | None = None,
             hatch_colour: str | None = None, z: float = 2.0, view: str | None = None, gid_role: str = "key", key=0):
        """Filled rectangle (top-left x, y; w × h inches), optionally rounded or hatched."""
        patches = _plt_module("matplotlib.patches")
        kw: dict[str, Any] = dict(facecolor=self.colour(colour), edgecolor="none", linewidth=0.0, zorder=z,
                                  transform=self.transform)
        if hatch:
            kw.update(hatch=hatch, hatchcolor=self.colour(hatch_colour or colour))
        if radius > 0:
            p = patches.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={min(radius, w / 2, h / 2)}", **kw)
        else:
            p = patches.Rectangle((x, y), w, h, **kw)
        if hatch:
            p.set_hatch_linewidth(self.scale.pt(0.9))
        self._add(p)
        return _tag(p, view, gid_role, key)

    def hline(self, x0: float, x1: float, y: float, colour: str, width_px: float = 1.0, *, view: str | None = None,
              gid_role: str = "rule", key=0):
        lines = _plt_module("matplotlib.lines")
        ln = lines.Line2D([x0, x1], [y, y], color=self.colour(colour), linewidth=self.scale.pt(width_px),
                          solid_capstyle="butt", transform=self.transform)
        self._add(ln)
        return _tag(ln, view, gid_role, key)

    def polyline(self, xs, ys, colour: str, width_px: float = 1.0, *, view: str | None = None, gid_role: str = "key",
                 key=0, **kw):
        lines = _plt_module("matplotlib.lines")
        ln = lines.Line2D(list(xs), list(ys), color=self.colour(colour), linewidth=self.scale.pt(width_px),
                          transform=self.transform, **kw)
        self._add(ln)
        return _tag(ln, view, gid_role, key)

    def polygon(self, xy, colour: str, *, view: str | None = None, gid_role: str = "key", key=0):
        patches = _plt_module("matplotlib.patches")
        p = patches.Polygon(np.asarray(xy, dtype=float), closed=True, facecolor=self.colour(colour), edgecolor="none",
                            transform=self.transform, zorder=3)
        self._add(p)
        return _tag(p, view, gid_role, key)


class Canvas(Frame):
    """A figure composed in inches from its top-left corner (the version-2 views).

    Create it with the figure width, draw blocks top-down keeping the y of the next free line, place
    data axes at inch rectangles with `axes()`/`panel()`, then `close(bottom)` sets the figure height to
    `bottom + MARGIN` and moves every axes into place. Every text is measured with the renderer
    before it is placed, so nothing overlaps or is clipped at any font."""

    def __init__(self, width: float = WIDTH, theme: Theme | Tokens = "auto", *, height: float = 6.0,
                 scale: Scale | None = None):
        t = tokens(theme)
        tr = _plt_module("matplotlib.transforms")
        fig, _ = new_figure((width, height), nrows=0, layout=None, theme=t.name)
        fig._shapcub_tight = False          # the canvas keeps its own margins in the notebook too
        self._flip = tr.Affine2D()
        # scale: Scale(width) (type grows with the figure) unless given, e.g. Scale.fixed() for width=
        super().__init__(fig, self._flip + fig.dpi_scale_trans, t, scale or Scale(width))
        self.width = float(width)
        self.height = float(height)
        self.margin = MARGIN
        self._rects: list[tuple[Any, tuple[float, float, float, float]]] = []
        self._set_height(height)

    @property
    def content_width(self) -> float:
        """Width between the two outer margins, in inches."""
        return self.width - 2 * self.margin

    def _set_height(self, h: float) -> None:
        self.height = float(h)
        self._flip.clear().scale(1.0, -1.0).translate(0.0, self.height)
        for ax, (l, t, w, hh) in self._rects:
            ax.set_position([l / self.width, 1.0 - (t + hh) / self.height, w / self.width, hh / self.height])

    def axes(self, left: float, top: float, width: float, height: float, *, sharex=None, sharey=None):
        """A data axes at an inch rectangle (left, top, width, height), styled: no frame, no tick marks,
        muted tick labels, no y ticks, transparent face."""
        ax = self.fig.add_axes([left / self.width, 1.0 - (top + height) / self.height, width / self.width,
                                height / self.height], sharex=sharex, sharey=sharey)
        ax._shapcub_rect = (left, top, width, height)
        self._rects.append((ax, (left, top, width, height)))
        _style_axes(ax, self.tokens, self.scale)
        return ax

    def panel(self, left: float, top: float, width: float, height: float, *, xlim: tuple[float, float],
              ylim: tuple[float, float], sharex=None) -> "Panel":
        """axes() with limits set (ylim (rows, 0) gives top-down rows), wrapped as a Panel."""
        ax = self.axes(left, top, width, height, sharex=sharex)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        return Panel(ax, self.tokens, self.scale)

    def close(self, bottom: float) -> Any:
        """Set the figure height to bottom + margin and return the figure."""
        self._set_height(bottom + self.margin)
        self.fig.set_size_inches(self.width, self.height)
        return self.fig


# ---------------------------------------------------------------- headers above a caller's axes
@dataclass
class _CallerHeader:
    ax: Any
    height: Callable[[], float]
    draw: Callable[[float], Any]
    artists: list = field(default_factory=list)
    top: float | None = None
    width: float | None = None


def _same_row(a, b) -> bool:
    """Two axes of one figure in the same row: the same gridspec and first row, else tops within 2 %."""
    sa = a.get_subplotspec() if hasattr(a, "get_subplotspec") else None
    sb = b.get_subplotspec() if hasattr(b, "get_subplotspec") else None
    if sa is not None and sb is not None and sa.get_gridspec() is sb.get_gridspec():
        return sa.rowspan.start == sb.rowspan.start
    return abs(a.get_position().y1 - b.get_position().y1) < 0.02


def _axes_width(ax) -> float:
    fig = ax.figure
    return float(ax.get_position().width * fig.get_figwidth())


def caller_header(ax, height: Callable[[], float], draw: Callable[[float], Any]) -> None:
    """Register and draw the header block (title, subtitle, legend) of a view drawn into a caller's
    axes. `height()` is the block's height in inches at the axes' current width; `draw(top)` draws it
    with its top `top` inches above the axes, at the current width. The header is redrawn whenever the
    layout changes the axes width (so a legend stays inside its own panel), and sibling views in one row
    of the figure reserve the same header height, so that their titles are level
    (refresh_caller_headers)."""
    ax._shapcub_header = _CallerHeader(ax, height, draw)
    refresh_caller_headers(ax.figure)


def refresh_caller_headers(fig, rounds: int = 4) -> None:
    """Redraw the registered caller headers of `fig` until the layout is stable: each at its axes'
    current width, with the largest header height of the shapcub views in its row (titles level)."""
    recs = [a._shapcub_header for a in fig.axes if getattr(a, "_shapcub_header", None) is not None]
    for _ in range(rounds):
        if fig.get_layout_engine() is not None:
            fig.draw_without_rendering()
        heights = {id(r): float(r.height()) for r in recs}
        changed = False
        for r in recs:
            top = max(heights[id(o)] for o in recs if o is r or _same_row(o.ax, r.ax))
            w = _axes_width(r.ax)
            if r.top is not None and abs(top - r.top) < 1e-3 and abs(w - r.width) < 1e-3:
                continue
            for a in r.artists:
                try:
                    a.remove()
                except (ValueError, NotImplementedError):
                    pass
            before = {id(c) for c in r.ax.get_children()} | {id(c) for c in fig.get_children()}
            r.draw(top)
            r.artists = ([c for c in r.ax.get_children() if id(c) not in before]
                         + [c for c in fig.get_children() if id(c) not in before])
            r.top, r.width = top, w
            changed = True
        if not changed:
            break


def style_axes(ax, theme: Theme | Tokens = "auto", scale: Scale | None = None) -> None:
    """Style a data axes as the engine's: no frame, no tick marks, muted tick labels, no y ticks (row
    labels replace them), transparent face. Canvas.axes does it; call it on a caller's axes (ax=).

    The title, legend and row labels of a view drawn on a caller's axes sit outside the axes, so a
    caller's figure without a layout engine (``plt.subplots()`` as is) gets constrained layout, which
    makes room for them; a figure with a layout engine (or one that refuses it) is left as it is."""
    _ensure_layout(ax)
    _style_axes(ax, tokens(theme), scale or Scale.of(ax.figure))


def _ensure_layout(ax) -> None:
    fig = ax.figure
    while getattr(fig, "figure", fig) is not fig:      # a SubFigure: its root figure holds the layout
        fig = fig.figure
    try:
        if fig.get_layout_engine() is None:
            fig.set_layout_engine("constrained")
    except (RuntimeError, AttributeError, ValueError):
        pass


def _style_axes(ax, t: Tokens, scale: Scale) -> None:
    for s in ax.spines.values():
        s.set_visible(False)
    ax.patch.set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, colors=t.muted, labelcolor=t.muted, labelsize=scale.size("tick"),
                   pad=scale.pt(scale.space_px(6)), labelfontfamily=font_family())
    ax.set_yticks([])


class Panel:
    """A data axes whose marks are sized in display px: `dx(px)` and `dy(px)` convert px to
    data units with the axes' current size and limits. Works on a Canvas axes and on a caller's axes
    (ax=; its size is read at drawing time, so set the limits before drawing marks)."""

    def __init__(self, ax, theme: Theme | Tokens = "auto", scale: Scale | None = None):
        self.ax = ax
        self.fig = ax.figure
        self.tokens = tokens(theme)
        self.scale = scale or Scale.of(self.fig)

    def size(self) -> tuple[float, float]:
        """(width, height) of the axes in inches."""
        rect = getattr(self.ax, "_shapcub_rect", None)
        if rect is not None:
            return rect[2], rect[3]
        pos = self.ax.get_position()
        return pos.width * self.fig.get_figwidth(), pos.height * self.fig.get_figheight()

    def dx(self, px: float = 1.0) -> float:
        """Data units along x for `px` display px."""
        x0, x1 = self.ax.get_xlim()
        return abs(x1 - x0) / self.size()[0] * self.scale.inch(px)

    def dy(self, px: float = 1.0) -> float:
        """Data units along y for `px` display px."""
        y0, y1 = self.ax.get_ylim()
        return abs(y1 - y0) / self.size()[1] * self.scale.inch(px)

    @property
    def down(self) -> float:
        """+1 if larger y is drawn lower (top-down rows), else -1."""
        return 1.0 if self.ax.yaxis_inverted() else -1.0

    def colour(self, ink: str) -> str:
        return getattr(self.tokens, ink) if ink in _INKS else ink

    def annotate(self, s: str, xy, *, xycoords: Any = "data", offset=(0.0, 0.0), role: str = "label",
                 ink: str = "ink", weight: str = "normal", ha: str = "left", va: str = "center",
                 view: str | None = None, gid_role: str = "label", key=0, **kw):
        """Text at a data (or other) position with an offset in display px; returns the Text."""
        t = self.ax.annotate(display_text(s), xy, xycoords=xycoords, xytext=(self.scale.pt(offset[0]), self.scale.pt(offset[1])),
                             textcoords="offset points", ha=ha, va=va, fontsize=self.scale.size(role),
                             color=self.colour(ink), fontweight=_weight(weight), fontfamily=font_family(),
                             annotation_clip=False, parse_math=False, **kw)
        return _tag(t, view, gid_role, key)

    def measure(self, s: str, role: str = "label", weight: str = "normal") -> float:
        return text_width(s, self.scale.size(role), weight)

    def fit_xlim(self, points: Sequence[float], *, right: Sequence[tuple[float, str]] = (),
                 left: Sequence[tuple[float, str]] = (), role: str = "value", weight: str = "semibold",
                 pad_px: float = 4.0, ticks: bool = True, zero: bool = True, view: str | None = None) -> tuple[float, float]:
        """Set x-limits with fit_xlim from the points and the value labels to print, given as (x, text)
        pairs (right of x / left of x), measured in `role`, and (ticks=True) the ticks of set_xticks.
        On a caller's axes under a layout engine the layout is settled (draw_without_rendering) and the
        fit repeated until the axes width is stable (tick labels can move it), so call it after the row
        labels and title blocks exist and before the marks. Returns the limits."""
        settle = getattr(self.ax, "_shapcub_rect", None) is None and self.fig.get_layout_engine() is not None
        lim = self.ax.get_xlim()
        width = None
        for _ in range(4 if settle else 1):
            if settle:
                self.fig.draw_without_rendering()
            w = self.size()[0]
            if width is not None and abs(w - width) < 1e-3:
                break
            width = w
            lim = fit_xlim(points, w, right=[(x, self.measure(s, role, weight)) for x, s in right],
                           left=[(x, self.measure(s, role, weight)) for x, s in left],
                           gap=self.scale.inch(MARK_PX["value_gap"]), pad=self.scale.inch(pad_px))
            self.ax.set_xlim(*lim)
            if ticks:
                set_xticks(self, zero=zero, view=view)
        return lim


# ---------------------------------------------------------------- limits and ticks
def fit_xlim(points: Sequence[float], width: float, *, right: Sequence[tuple[float, float]] = (),
             left: Sequence[tuple[float, float]] = (), gap: float = 0.0, pad: float = 0.0) -> tuple[float, float]:
    """x-limits for an axes `width` inches wide such that every point lies inside (with `pad` inches
    from the edges) and every label fits: `right` = (x, label width in inches) for labels printed to
    the right of x (positive bars), `left` for labels to the left; `gap` is the space between x and its
    label (MARK_PX['value_gap']). The scale is the largest that satisfies all constraints (found by
    bisection), so the data use as much of the axes as the labels allow. Labels wider than the axes
    give the plain padded limits."""
    pts = [float(p) for p in points if np.isfinite(p)] + [x for x, _ in right] + [x for x, _ in left]
    if not pts:
        return -1.0, 1.0
    lo, hi = min(pts), max(pts)
    span = hi - lo
    if span <= 0:
        span = abs(lo) or 1.0
        lo, hi = lo - 0.5 * span, hi + 0.5 * span
        pts = pts + [lo, hi]
        span = hi - lo

    def bounds(s: float) -> tuple[float, float]:
        lower, upper = -np.inf, np.inf
        for p in pts:
            upper = min(upper, p - pad / s)
            lower = max(lower, p - (width - pad) / s)
        for x, w in right:
            lower = max(lower, x - (width - gap - w) / s)
        for x, w in left:
            upper = min(upper, x - (gap + w) / s)
        return lower, upper

    s_hi = width / span
    lower, upper = bounds(s_hi)
    if lower <= upper:
        a = 0.5 * (lower + upper)
        return a, a + width / s_hi
    s_lo = s_hi * 1e-6
    if bounds(s_lo)[0] > bounds(s_lo)[1]:
        extra = 0.1 * span
        return lo - extra, hi + extra
    for _ in range(60):
        mid = math.sqrt(s_lo * s_hi)
        lower, upper = bounds(mid)
        if lower <= upper:
            s_lo = mid
        else:
            s_hi = mid
    lower, upper = bounds(s_lo)
    a = 0.5 * (lower + upper)
    return a, a + width / s_lo


TICKS_MIN = 3     # never fewer ticks when the axis is wide enough
TICKS_MAX = 6     # an axis has about 4 to 6 round ticks


def tick_count(width: float, scale: "Scale") -> int:
    """The tick count to ask for on an axis `width` inches wide: about one per 100 display px, within
    [TICKS_MIN, TICKS_MAX] (fitted_ticks lowers it when the labels would collide)."""
    return int(min(TICKS_MAX, max(TICKS_MIN, width / scale.inch(100))))


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """Round tick values inside [lo, hi]: the step of 1, 2, 2.5 or 5 × 10^k whose number of ticks is
    nearest to n, never more than TICKS_MAX + 1 and (n >= 3) not fewer than TICKS_MIN when a round
    step gives that many (on a tie a step without the extra decimal of 2.5, then more ticks; at least
    two ticks when the range allows); 0 is exactly 0."""
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return [float(lo)]
    mag = 10.0 ** math.floor(math.log10((hi - lo) / max(n, 1)))

    def ticks_for(step: float) -> list[float]:
        start = math.ceil(lo / step - 1e-9)
        stop = math.floor(hi / step + 1e-9)
        return [0.0 if k == 0 else float(f"{k * step:.12g}") for k in range(start, stop + 1)]

    best, best_key = [], None
    for m in (0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 25.0, 50.0):
        t = ticks_for(m * mag)
        if len(t) < 2:
            continue
        key = (len(t) > max(n, TICKS_MAX) + 1, n >= TICKS_MIN and len(t) < TICKS_MIN,
               abs(len(t) - n), m in (0.25, 2.5, 25.0), -len(t))     # 2.5 steps need one more decimal
        if best_key is None or key < best_key:
            best, best_key = t, key
    return best or [float(lo), float(hi)]


def tick_text(v: float, step: float) -> str:
    """A tick label: as many decimals as the step needs (no needless decimals), U+2212 for negatives,
    thousands separators from 10,000, '0' for zero. Steps below 1e-4 or from 1e5 are written in
    compact scientific form ('1.5e−10', '2.5e6') so that labels stay short and do not collide."""
    if abs(v) < 1e-12 * max(1.0, abs(step)):
        return "0"
    if step > 0 and (step < 1e-4 or step >= 1e5):
        e_v = math.floor(math.log10(abs(v)) + 1e-9)
        e_s = math.floor(math.log10(step) + 1e-9)
        dec = max(0, e_v - e_s)
        if round(step / 10.0 ** e_s, 6) % 1:
            dec += 1
        mant, exp = f"{abs(v):.{dec}e}".split("e")
        if "." in mant:
            mant = mant.rstrip("0").rstrip(".")
        k = int(exp)
        return (_MINUS if v < 0 else "") + mant + "e" + (_MINUS if k < 0 else "") + str(abs(k))
    # as many decimals as the step has: 0.25 -> 2, 2.5 -> 1 (a 2.5 step printed with none labelled
    # -2.5, 2.5, 7.5 as '−2', '2', '8'), 5 -> 0
    s_txt = f"{step:.12g}" if step > 0 else "1"
    dec = len(s_txt.split(".")[1]) if "." in s_txt and "e" not in s_txt else 0
    body = f"{abs(v):,.{dec}f}" if abs(v) >= 10000 else f"{abs(v):.{dec}f}"
    return (_MINUS if v < 0 else "") + body


_TICK_GAP_PX = 10.0     # least free space between two neighbouring tick labels, display px


def fitted_ticks(lo: float, hi: float, n: int, width: float, scale: "Scale") -> tuple[list[float], float]:
    """nice_ticks(lo, hi, n) with their step, the count lowered (down to two ticks) until neighbouring
    labels, measured at the tick size, keep _TICK_GAP_PX between them on an axis `width` inches wide."""
    size = scale.size("tick")
    for k in range(max(int(n), 2), 1, -1):
        ticks = nice_ticks(lo, hi, k)
        step = ticks[1] - ticks[0] if len(ticks) > 1 else max(abs(ticks[0]), 1.0)
        if len(ticks) < 2 or hi <= lo:
            return ticks, step
        space = width * step / (hi - lo)
        widths = [text_width(tick_text(v, step), size) for v in ticks]
        need = max(0.5 * (a + b) for a, b in zip(widths, widths[1:])) + scale.inch(_TICK_GAP_PX)
        if need <= space:
            return ticks, step
    return ticks, step


def set_xticks(panel: Panel, *, n: int | None = None, zero: bool = True, labels: bool = True,
               view: str | None = None) -> list[float]:
    """Round ticks inside the current x-limits (tick_count of the axes width, 4 to 6, unless n is
    given; fewer only when the labels would collide), muted tick labels without tick marks, a vertical hairline grid at the ticks and, with
    zero=True and 0 inside the limits, a slightly stronger zero line (gid role 'zero'). Returns the ticks."""
    ax, t, sc = panel.ax, panel.tokens, panel.scale
    lo, hi = sorted(ax.get_xlim())
    if n is None:
        n = tick_count(panel.size()[0], sc)
    ticks, step = fitted_ticks(lo, hi, n, panel.size()[0], sc)
    ax.set_xticks(ticks, [tick_text(v, step) for v in ticks] if labels else [""] * len(ticks))
    ax.set_xlim(*ax.get_xlim())
    ax.tick_params(axis="x", length=0, labelcolor=t.muted, labelsize=sc.size("tick"), pad=sc.pt(sc.space_px(6)),
                   labelfontfamily=font_family())
    ax.xaxis.grid(True, color=t.grid, linewidth=sc.pt(MARK_PX["grid"]), linestyle="-")
    ax.yaxis.grid(False)
    old = getattr(ax, "_shapcub_zero", None)
    if old is not None:                 # set_xticks may run again after the limits change
        old.remove()
        ax._shapcub_zero = None
    if zero and lo <= 0 <= hi:
        ln = ax.axvline(0.0, color=t.zero, linewidth=sc.pt(MARK_PX["zero"]), zorder=1.5)
        ax._shapcub_zero = _tag(ln, view, "zero", 0)
    return ticks


def set_yticks(panel: Panel, *, n: int | None = None, zero: bool = True, labels: bool = True,
               view: str | None = None) -> list[float]:
    """The y counterpart of set_xticks for panels with a value axis (dependence): round ticks inside
    the current y-limits (about one per 70 display px of axes height unless n is given), muted tick
    labels left of the axes without tick marks, a horizontal hairline grid at the ticks and, with
    zero=True and 0 inside the limits, a slightly stronger horizontal zero line (gid role 'zero',
    key 'y'). Call it after set_xticks (which turns the y grid off). Returns the ticks."""
    ax, t, sc = panel.ax, panel.tokens, panel.scale
    lo, hi = sorted(ax.get_ylim())
    if n is None:
        n = int(min(TICKS_MAX, max(TICKS_MIN, panel.size()[1] / sc.inch(70))))
    ticks = nice_ticks(lo, hi, n)
    step = ticks[1] - ticks[0] if len(ticks) > 1 else max(abs(ticks[0]), 1.0)
    ax.set_yticks(ticks, [tick_text(v, step) for v in ticks] if labels else [""] * len(ticks))
    ax.set_ylim(*ax.get_ylim())
    ax.tick_params(axis="y", length=0, labelcolor=t.muted, labelsize=sc.size("tick"), pad=sc.pt(6),
                   labelfontfamily=font_family())
    ax.yaxis.grid(True, color=t.grid, linewidth=sc.pt(MARK_PX["grid"]), linestyle="-")
    old = getattr(ax, "_shapcub_yzero", None)
    if old is not None:
        old.remove()
        ax._shapcub_yzero = None
    if zero and lo <= 0 <= hi:
        ln = ax.axhline(0.0, color=t.zero, linewidth=sc.pt(MARK_PX["zero"]), zorder=1.5)
        ax._shapcub_yzero = _tag(ln, view, "zero", "y")
    return ticks


def ytick_width(scale: Scale, ticks: Sequence[float]) -> float:
    """Width in inches of the widest y tick label set_yticks prints for these ticks, plus its pad
    (the room a view reserves left of a panel with a value axis)."""
    if not len(ticks):
        return 0.0
    step = ticks[1] - ticks[0] if len(ticks) > 1 else max(abs(ticks[0]), 1.0)
    return max(text_width(tick_text(v, step), scale.size("tick")) for v in ticks) + scale.inch(6)


def axis_space(scale: Scale, *, title: bool = True) -> float:
    """Inches needed below an axes for its tick labels and (title=True) its axis title."""
    h = scale.space(6) + scale.line("tick", 1.2)
    if title:
        h += scale.space(7) + scale.line("axis", 1.25)
    return h


def fit_axis_text(panel: Panel, text: str, role: str = "axis") -> tuple[str, float]:
    """(text, x offset in display px) of a line left-aligned with a Canvas axes. In a figure drawn at a
    given width (Scale.fixed) a line wider than the room from the axes' left edge to the right margin
    moves left (under the row labels, as little as needed), else is cut in the middle; otherwise as is."""
    sc = panel.scale
    rect = getattr(panel.ax, "_shapcub_rect", None)
    if sc.floor <= 0 or rect is None:
        return text, 0.0
    room = float(panel.fig.get_figwidth()) - MARGIN - rect[0]
    w = panel.measure(text, role)
    if w <= room:
        return text, 0.0
    shift = min(w - room, max(rect[0] - MARGIN, 0.0))
    return _cut_middle(text, room + shift, sc.size(role)), -shift / sc.inch(1)


def axis_title(panel: Panel, text: str, *, view: str | None = None, ink: str = "ink2"):
    """The axis title below the tick labels, left-aligned with the plot (one placement)."""
    sc = panel.scale
    below_px = sc.space_px(6) + TYPE_PX["tick"] * 1.2 + sc.space_px(7)
    text, dx_px = fit_axis_text(panel, text)
    return panel.annotate(text, (0.0, 0.0), xycoords="axes fraction", offset=(dx_px, -below_px), role="axis",
                          ink=ink, ha="left", va="top", view=view, gid_role="axis_title", key=0)


# ---------------------------------------------------------------- blocks: title, legend, cue
_SPACE_PX: Mapping[str, float] = {"title_subtitle": 5.0, "after_header": 14.0, "legend_line": 6.0,
                                  "legend_gap": 20.0, "after_legend": 16.0, "cue": 24.0, "section": 30.0}


def title_block(frame: Frame, x: float, y: float, width: float, title: str, subtitle: str | None = None, *,
                view: str | None = None, draw: bool = True, title_role: str = "title") -> float:
    """Bold title (primary ink) and an optional subtitle (secondary ink), left-aligned at x, top at y,
    each wrapped to `width` inches with balanced lines (no orphan word). Returns the y below the block
    (no trailing space). gids: ('title', i) and ('subtitle', i) for line i. draw=False only measures."""
    sc = frame.scale
    tsize = sc.size(title_role)
    cut = sc.floor > 0          # a figure drawn at a given width (Scale.fixed): no word wider than the block
    for i, ln in enumerate(wrap_text(title, width, tsize, "bold", cut=cut)):
        if draw:
            frame.text(x, y, ln, title_role, ink="ink", weight="bold", view=view,
                       gid_role="title" if title_role == "title" else "section", key=i)
        y += sc.line(title_role, 1.22)
    if subtitle:
        y += sc.space(_SPACE_PX["title_subtitle"])
        for i, ln in enumerate(wrap_text(subtitle, width, sc.size("subtitle"), cut=cut)):
            if draw:
                frame.text(x, y, ln, "subtitle", ink="ink2", view=view, gid_role="subtitle", key=i)
            y += sc.line("subtitle", 1.3)
    return y


@dataclass(frozen=True)
class LegendEntry:
    """One legend entry: a glyph, a label and (annotations=True) a muted second line `sub` (the
    guarantee words of that element).

    glyph: 'net' (thick two-colour swatch: net contribution), 'alone', 'pairs', 'higher' (thin
    two-colour swatches of the three parts), 'slate', 'slate_alone', 'slate_pairs', 'slate_higher'
    (unsigned versions), 'open', 'filled', 'index' (dumbbell ends and pair index), 'whisker', 'line'
    (an ink line), 'ring' (the highlight ring), 'dotted' (a muted dotted line), 'dashed' (an ink dashed
    line), ('stroke', colour) (a thick coloured line), 'wedge' (a line thickening left to right: width
    encodes size),
    'ramp' (feature-value key: the label, then 'low ▬▬ high'), ('swatch', colour),
    ('dot', colour) or ('text', sample, ink) (a sample of printed text, e.g. a muted value), or
    ('scale', colours, low text, high text) (a stepped colour-scale key with its end values, e.g.
    the matrix ramp: the label, then '0 ▬▬ 0.086'; `sub` is drawn under it as for other entries),
    'caret' (the muted deletion mark of the text cards) or ('chip', number) (a numbered segment chip
    of the image figures: the key of a chip number to a player's name)."""

    glyph: str | tuple
    label: str
    sub: str | None = None


_GLYPH_PX = {"swatch_w": 10.0, "swatch_gap": 1.5, "net_h": 12.0, "part_h": 5.0, "dot": 9.0, "label_gap": 6.0,
             "ramp_w": 70.0, "ramp_h": 7.0}


def _glyph_width(frame: Frame, glyph) -> float:
    sc = frame.scale
    g = glyph if isinstance(glyph, str) else glyph[0]
    if g in ("net", "alone", "pairs", "higher"):
        return sc.inch(2 * _GLYPH_PX["swatch_w"] + _GLYPH_PX["swatch_gap"])
    if g in ("slate", "slate_alone", "slate_pairs", "slate_higher", "swatch"):
        return sc.inch(_GLYPH_PX["swatch_w"] + 4)
    if g in ("open", "filled", "dot", "ring"):
        return sc.inch(_GLYPH_PX["dot"] + 1)
    if g == "dotted":
        return sc.inch(18)
    if g == "index":
        return sc.inch(4)
    if g in ("whisker", "line", "stroke", "dashed"):
        return sc.inch(18)
    if g == "wedge":
        return sc.inch(26)
    if g == "ramp":
        return 0.0
    if g == "text":
        return frame.measure(glyph[1], "value")
    if g == "caret":
        return sc.inch(9)
    if g == "chip":
        return _chip_diameter(frame, glyph[1])
    raise ValueError(f"unknown legend glyph {glyph!r}")


def _chip_diameter(frame: Frame, number: str) -> float:
    """Diameter in inches of a legend chip ('chip', number): the number in small semibold type plus a
    margin, at least 15 px (the media figures' numbered segment chips, as a key)."""
    sc = frame.scale
    return max(sc.inch(15.0), text_width(str(number), sc.size("small"), "semibold") + sc.inch(6.0))


def _caret(frame: Frame, x: float, y: float, colour: str, *, view: str | None = None, gid_role: str = "key",
          key=0):
    """A small caret '^' with its tip at (x, y) inches, 5 px wide and 3 px high, 1 px line: the mark
    under a text where a deleted unit stood (media cards, and its legend glyph 'caret')."""
    sc = frame.scale
    return frame.polyline([x - sc.inch(2.5), x, x + sc.inch(2.5)], [y + sc.inch(3), y, y + sc.inch(3)], colour,
                          1.0, view=view, gid_role=gid_role, key=key)


def _draw_glyph(frame: Frame, glyph, x: float, yc: float, view, key) -> list:
    sc, t = frame.scale, frame.tokens
    g = glyph if isinstance(glyph, str) else glyph[0]
    out: list = []
    sw, gap = sc.inch(_GLYPH_PX["swatch_w"]), sc.inch(_GLYPH_PX["swatch_gap"])
    tag = dict(view=view, gid_role="legend", key=(key, "glyph"))
    if g in ("net", "alone", "pairs", "higher"):
        h = sc.inch(_GLYPH_PX["net_h"] if g == "net" else _GLYPH_PX["part_h"])
        for k, sign in enumerate((-1.0, 1.0)):            # cool then warm, as on the axis
            kind = "net" if g == "net" else g
            col = part_colour(t, sign, kind)
            hatch = "//////" if g == "higher" else None
            out.append(frame.rect(x + k * (sw + gap), yc - h / 2, sw, h, col, hatch=hatch,
                                  hatch_colour=direction_colour(t, sign), **tag))
    elif g.startswith("slate"):
        kind = "net" if g == "slate" else g.split("_", 1)[1]
        h = sc.inch(_GLYPH_PX["net_h"] if kind == "net" else _GLYPH_PX["part_h"])
        out.append(frame.rect(x, yc - h / 2, sc.inch(_GLYPH_PX["swatch_w"] + 4), h, _slate_part(t, kind),
                              hatch="//////" if kind == "higher" else None, hatch_colour=t.slate, **tag))
    elif g == "swatch":
        h = sc.inch(_GLYPH_PX["net_h"])
        out.append(frame.rect(x, yc - h / 2, sc.inch(_GLYPH_PX["swatch_w"] + 4), h, glyph[1], **tag))
    elif g in ("open", "filled", "dot"):
        d = sc.pt(_GLYPH_PX["dot"])
        face = t.surface if g == "open" else (glyph[1] if g == "dot" else t.ink2)
        edge = t.ink2 if g == "open" else face
        out.append(frame.polyline([x + sc.inch(_GLYPH_PX["dot"] / 2)], [yc], face, 0.0, marker="o", markersize=d,
                                  markerfacecolor=face, markeredgecolor=edge,
                                  markeredgewidth=sc.pt(MARK_PX["open_ring"]) if g == "open" else 0.0,
                                  linestyle="none", **tag))
    elif g == "index":
        hh = sc.inch(MARK_PX["index"] / 2)
        out.append(frame.polyline([x + sc.inch(2)] * 2, [yc - hh, yc + hh], t.ink, MARK_PX["index_width"],
                                  solid_capstyle="butt", **tag))
    elif g == "whisker":
        w, cap = sc.inch(18), sc.inch(MARK_PX["cap"])
        out.append(frame.polyline([x, x + w], [yc, yc], t.ink2, MARK_PX["whisker"], **tag))
        for xx in (x, x + w):
            out.append(frame.polyline([xx, xx], [yc - cap, yc + cap], t.ink2, MARK_PX["whisker"], **tag))
    elif g == "line":
        out.append(frame.polyline([x, x + sc.inch(18)], [yc, yc], t.ink, 1.6, solid_capstyle="round", **tag))
    elif g == "ring":                   # the highlight mark (highlight=i): an ink ring on the surface
        d = sc.pt(_GLYPH_PX["dot"])
        out.append(frame.polyline([x + sc.inch(_GLYPH_PX["dot"] / 2)], [yc], t.ink, 0.0, marker="o", markersize=d,
                                  markerfacecolor=t.surface, markeredgecolor=t.ink,
                                  markeredgewidth=sc.pt(HIGHLIGHT_RING_PX), linestyle="none", **tag))
    elif g == "stroke":                 # ('stroke', colour): a thick coloured line (links, arcs)
        out.append(frame.polyline([x + sc.inch(2), x + sc.inch(16)], [yc, yc], glyph[1], 4.0,
                                  solid_capstyle="round", **tag))
    elif g == "wedge":                  # width encodes size: a line thickening from thin to thick
        w = sc.inch(26)
        hs = [sc.inch(0.5), sc.inch(3.5)]
        out.append(frame.polygon([(x, yc - hs[0]), (x + w, yc - hs[1]), (x + w, yc + hs[1]), (x, yc + hs[0])],
                                 t.ink2, **tag))
    elif g == "dashed":                 # an ink dashed outline (e.g. an absent segment's outline)
        out.append(frame.polyline([x, x + sc.inch(18)], [yc, yc], t.ink, 1.6, linestyle=(0, (3.0, 2.2)), **tag))
    elif g == "dotted":                 # a muted dotted reference line (e.g. the gap share)
        out.append(frame.polyline([x, x + sc.inch(18)], [yc, yc], t.muted, MARK_PX["joint"] * 1.4,
                                  linestyle=(0, (1, 1.6)), **tag))
    elif g == "text":
        ink = glyph[2] if len(glyph) > 2 else "muted"
        out.append(frame.text(x, yc, glyph[1], "value", ink=ink, va="center", **tag))
    elif g == "caret":                  # the deletion mark of the text cards, muted, centred in its box
        out.append(_caret(frame, x + sc.inch(4.5), yc - sc.inch(1.5), t.muted, **tag))
    elif g == "chip":                   # ('chip', number): a numbered segment chip as drawn on the image
        d = _chip_diameter(frame, glyph[1])
        patches = _plt_module("matplotlib.patches")
        disc = patches.Circle((x + d / 2, yc), d / 2, facecolor=t.surface, edgecolor=t.ink2,
                              linewidth=sc.pt(0.7), transform=frame.transform, zorder=3)
        out.append(_tag(frame._add(disc), view, "legend", (key, "glyph")))
        out.append(frame.text(x + d / 2, yc, str(glyph[1]), "small", ink="ink", weight="semibold", ha="center",
                              va="center_baseline", **tag))
    return out


def _ramp_parts(frame: Frame) -> tuple[float, float, float]:
    """(width of 'low', ramp, width of 'high') of the feature-value key, inches."""
    return frame.measure("low", "small"), frame.scale.inch(_GLYPH_PX["ramp_w"]), frame.measure("high", "small")


def _entry_width(frame: Frame, e: LegendEntry) -> float:
    sc = frame.scale
    lab = frame.measure(e.label, "tick")
    if e.glyph == "ramp":
        lo, rw, hi = _ramp_parts(frame)
        return lab + sc.inch(8) + lo + sc.inch(5) + rw + sc.inch(5) + hi
    if _is_scale(e.glyph):
        lo, rw, hi = _scale_parts(frame, e.glyph)
        sub = frame.measure(e.sub, "small") if e.sub else 0.0
        return max(lab + sc.inch(8) + lo + sc.inch(5) + rw + sc.inch(5) + hi, sub)
    sub =frame.measure(e.sub, "small") if e.sub else 0.0
    return _glyph_width(frame, e.glyph) + sc.inch(_GLYPH_PX["label_gap"]) + max(lab, sub)


def _wrap_widths(widths: Sequence[float], gap: float, width: float) -> list[list[int]]:
    lines: list[list[int]] = []
    cur: list[int] = []
    used = 0.0
    for i, w in enumerate(widths):
        need = w if not cur else used + gap + w
        if cur and need > width:
            lines.append(cur)
            cur, used = [i], w
        else:
            cur.append(i)
            used = need
    if cur:
        lines.append(cur)
    return lines


def _balanced_items(widths: Sequence[float], gap: float, width: float) -> list[list[int]]:
    lines = _wrap_widths(widths, gap, width)
    if len(lines) > 1:
        lo, hi = max(widths), width
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if len(_wrap_widths(widths, gap, mid)) <= len(lines):
                hi = mid
            else:
                lo = mid
        lines = _wrap_widths(widths, gap, hi)
        if len(lines[-1]) == 1 and len(lines[-2]) > 2:      # no orphan entry
            moved = [lines[-2][-1], *lines[-1]]
            if sum(widths[i] for i in moved) + gap * (len(moved) - 1) <= width:
                lines[-2:] = [lines[-2][:-1], moved]
    return lines


def legend_row(frame: Frame, x: float, y: float, width: float, entries: Sequence[LegendEntry], *,
               view: str | None = None, draw: bool = True) -> float:
    """A legend as a row of entries under the subtitle (no box), wrapped to `width` inches with
    balanced lines and no orphan entry; entries with `sub` get a muted second line. Returns the y
    below. gids: ('legend', (i, 'label')), ('legend', (i, 'sub')), ('legend', (i, 'glyph'))."""
    if not entries:
        return y
    sc = frame.scale
    widths = [_entry_width(frame, e) for e in entries]
    subs: dict[int, list[str]] = {}
    labs: dict[int, list[str]] = {}
    if sc.floor > 0:
        # a figure drawn at a given width (Scale.fixed): an entry wider than the legend wraps its label
        # and its muted second line (the guarantee words) into more lines
        for i, e in enumerate(entries):
            if widths[i] <= width or e.glyph == "ramp" or _is_scale(e.glyph):
                continue
            gw = _glyph_width(frame, e.glyph) + sc.inch(_GLYPH_PX["label_gap"])
            labs[i] = wrap_text(e.label, width - gw, sc.size("tick"), cut=True)
            if e.sub:
                subs[i] = wrap_text(e.sub, width - gw, sc.size("small"), cut=True)
            widths[i] = gw + max([frame.measure(t, "tick") for t in labs[i]]
                                 + [frame.measure(t, "small") for t in subs.get(i, [])])
    gap = sc.inch(_SPACE_PX["legend_gap"])
    lines = _balanced_items(widths, gap, width)
    has_sub = any(e.sub for e in entries)
    lh = sc.line("tick", 1.25)
    row_h = lh + (sc.line("small", 1.2) if has_sub else 0.0)
    for ln in lines:
        cx = x
        yc = y + 0.5 * lh
        for i in ln:
            e = entries[i]
            if draw:
                if e.glyph == "ramp":
                    _draw_ramp_entry(frame, e, cx, yc, view, i)
                elif _is_scale(e.glyph):
                    _draw_scale_entry(frame, e, cx, yc, lh, view, i)
                else:
                    _draw_glyph(frame, e.glyph, cx, yc, view, i)
                    tx = cx + _glyph_width(frame, e.glyph) + sc.inch(_GLYPH_PX["label_gap"])
                    lab_lines = labs.get(i, [e.label])
                    for j, lab in enumerate(lab_lines):
                        frame.text(tx, yc + j * lh, lab, "tick", ink="ink2", va="center", view=view,
                                   gid_role="legend", key=(i, "label") if j == 0 else (i, "label", j))
                    ys = yc + (len(lab_lines) - 1) * lh
                    for j, sub in enumerate(subs.get(i, [e.sub] if e.sub else [])):
                        frame.text(tx, ys + 0.5 * lh + sc.inch(1) + j * sc.line("small", 1.2), sub, "small",
                                   ink="muted", va="top", view=view, gid_role="legend",
                                   key=(i, "sub") if j == 0 else (i, "sub", j))
            cx += widths[i] + gap
        extra = max([(len(subs[i]) - 1 if i in subs else 0) * sc.line("small", 1.2)
                     + (len(labs[i]) - 1) * lh for i in ln if i in labs] + [0.0])
        y += row_h + extra + sc.space(_SPACE_PX["legend_line"])
    return y - sc.space(_SPACE_PX["legend_line"])


def _draw_ramp_entry(frame: Frame, e: LegendEntry, x: float, yc: float, view, i) -> None:
    sc, t = frame.scale, frame.tokens
    frame.text(x, yc, e.label, "tick", ink="ink2", va="center", view=view, gid_role="legend", key=(i, "label"))
    cx = x + frame.measure(e.label, "tick") + sc.inch(8)
    lo, rw, hi = _ramp_parts(frame)
    frame.text(cx, yc, "low", "small", ink="muted", va="center", view=view, gid_role="legend", key=(i, "low"))
    cx += lo + sc.inch(5)
    h = sc.inch(_GLYPH_PX["ramp_h"])
    k = 32
    cmap = _ramp("key", t.teal)
    for j in range(k):                      # a stepped key: no gradient inside a mark
        frame.rect(cx + j * rw / k, yc - h / 2, rw / k + 1e-3, h, _to_hex(cmap((j + 0.5) / k)), view=view,
                   gid_role="legend", key=(i, "glyph"))
    cx += rw + sc.inch(5)
    frame.text(cx, yc, "high", "small", ink="muted", va="center", view=view, gid_role="legend", key=(i, "high"))


def _is_scale(glyph) -> bool:
    return isinstance(glyph, tuple) and len(glyph) == 4 and glyph[0] == "scale"


def _scale_parts(frame: Frame, glyph) -> tuple[float, float, float]:
    """(width of the low text, ramp, width of the high text) of a ('scale', ...) key, inches."""
    return (frame.measure(glyph[2], "small"), frame.scale.inch(_GLYPH_PX["ramp_w"] + 20),
            frame.measure(glyph[3], "small"))


def _draw_scale_entry(frame: Frame, e: LegendEntry, x: float, yc: float, lh: float, view, i) -> None:
    """A ('scale', colours, low, high) key: the label, the low text, a stepped ramp of the colours (no
    gradient inside a mark), the high text; `sub` under the label."""
    sc = frame.scale
    _, colours, lo_txt, hi_txt = e.glyph
    frame.text(x, yc, e.label, "tick", ink="ink2", va="center", view=view, gid_role="legend", key=(i, "label"))
    if e.sub:
        frame.text(x, yc + 0.5 * lh + sc.inch(1), e.sub, "small", ink="muted", va="top", view=view,
                   gid_role="legend", key=(i, "sub"))
    cx = x + frame.measure(e.label, "tick") + sc.inch(8)
    lo, rw, _ = _scale_parts(frame, e.glyph)
    frame.text(cx, yc, lo_txt, "small", ink="muted", va="center", view=view, gid_role="legend", key=(i, "low"))
    cx += lo + sc.inch(5)
    h = sc.inch(_GLYPH_PX["ramp_h"] + 3)
    k = 32
    cmap = _ramp("scale_key", list(colours))
    for j in range(k):
        frame.rect(cx + j * rw / k, yc - h / 2, rw / k + 1e-3, h, _to_hex(cmap((j + 0.5) / k)), view=view,
                   gid_role="legend", key=(i, "glyph"))
    cx += rw + sc.inch(5)
    frame.text(cx, yc, hi_txt, "small", ink="muted", va="center", view=view, gid_role="legend", key=(i, "high"))


def direction_cue(panel: Panel, lower: str = "lowers the prediction", higher: str = "raises the prediction", *,
                  room_left: float = 0.0, room_right: float = 0.0, view: str | None = None) -> list:
    """'← {lower} ■ | ■ {higher} →' above the axes, centred on the zero line, instead of a
    legend entry; the wording is passed in (e.g. 'higher for male'). The view reserves
    _SPACE_PX['cue'] px above the axes. When one side does not fit between the zero line and the axes
    edge plus `room_left` / `room_right` inches, the cue is shifted by the least amount that keeps it
    inside; a cue wider than all the room is centred and left to the layout engine (in_layout).
    gids: ('cue', 'lower'), ('cue', 'higher') and the swatches ('cue', ('lower', 'swatch')), ..."""
    ax, sc, t = panel.ax, panel.scale, panel.tokens
    tr = _plt_module("matplotlib.transforms")
    lines = _plt_module("matplotlib.lines")
    gap_px, sw_px, tg_px = 6.0, 9.0, 5.0
    lt, ht = f"← {lower}", f"{higher} →"
    wl = sc.inch(gap_px + sw_px + tg_px) + panel.measure(lt, "tick")
    wh = sc.inch(gap_px + sw_px + tg_px) + panel.measure(ht, "tick")
    x0, x1 = ax.get_xlim()
    w_in = panel.size()[0]
    f = min(max((0.0 - x0) / (x1 - x0), 0.0), 1.0) if x1 != x0 else 0.5
    left_room, right_room = f * w_in + room_left, (1 - f) * w_in + room_right
    fits = wl + wh <= left_room + right_room
    if fits:            # the smallest shift that keeps both sides inside
        shift = min(max(0.0, wl - left_room), right_room - wh)
    else:               # too wide for the room: centred, overflowing both sides equally (and in the layout)
        shift = 0.5 * (right_room - left_room) + 0.5 * (wl - wh)
    shift_px = shift / sc.inch(1)
    xform = tr.blended_transform_factory(ax.transData, ax.transAxes)
    zero_x = x0 + f * (x1 - x0)
    y_px = sc.space_px(_SPACE_PX["cue"]) * 0.5
    out = []
    for side, s, colour, sign in (("lower", lt, t.down, -1.0), ("higher", ht, t.up, 1.0)):
        sx_px = shift_px + sign * (gap_px + sw_px / 2)
        off = tr.ScaledTranslation(sc.inch(sx_px), sc.inch(y_px), panel.fig.dpi_scale_trans)
        m = lines.Line2D([zero_x], [1.0], transform=xform + off, marker="s", markersize=sc.pt(sw_px * 0.78),
                         markerfacecolor=colour, markeredgewidth=0, linestyle="none", clip_on=False)
        m.set_in_layout(not fits)
        ax.add_line(m)
        out.append(_tag(m, view, "cue", (side, "swatch")))
        tx_px = shift_px + sign * (gap_px + sw_px + tg_px)
        txt = panel.annotate(s, (zero_x, 1.0), xycoords=xform, offset=(tx_px, y_px), role="tick", ink="ink2",
                             ha="right" if sign < 0 else "left", va="center", view=view, gid_role="cue", key=side)
        txt.set_in_layout(not fits)     # inside the axes (+ room) by the shift above, else let the layout see it
        out.append(txt)
    return out


# ---------------------------------------------------------------- row labels and value labels
class FittedLabels(NamedTuple):
    """Row labels fitted to a width: `labels` as (name, value or None) pairs to draw, `shortened` as
    (short, full) texts 'name = value' for every label that was cut (they go into the notes)."""

    labels: list[tuple[str, str | None]]
    shortened: list[tuple[str, str]]


_SEP = "  "


def _cut_middle(s: str, width: float, size: float, weight: str = "normal", *, head_share: float = 0.5) -> str:
    if text_width(s, size, weight) <= width:
        return s
    lo, hi = 1, len(s) - 1
    best = s[0] + "…"
    while lo <= hi:
        k = (lo + hi) // 2
        head = max(1, int(math.ceil(k * head_share)))
        tail = k - head
        cand = s[:head] + "…" + (s[len(s) - tail:] if tail > 0 else "")
        if text_width(cand, size, weight) <= width:
            best, lo = cand, k + 1
        else:
            hi = k - 1
    return best


def _label_text(name: str, value: str | None, sep: str = _SEP) -> str:
    return name if value is None else f"{name}{sep}{value}"


def fit_row_labels(items: Sequence[tuple[str, str | None]], max_width: float, *, scale: Scale | None = None,
                   role: str = "label", prefix: str = "") -> FittedLabels:
    """Fit row labels 'name  value' (one line, two inks) to `max_width` inches, measured at the role's
    size. A label that fits is kept whole. Otherwise the value is cut in the middle (an ellipsis) to at
    most 45 % of the width (less when the name is short), then the name in the middle to what is
    left; names whose cut forms collide while their full forms differ keep more of their end, and if
    they still collide, their first characters and the text from where they differ (so that two
    different names never show the same text, whatever their values).
    `prefix` ('× ' for the second line of a pair label) counts in the width. Never fails: a long name
    cannot crash, clip or push other elements; the full labels are returned in `shortened`."""
    return _fit_labels_widths(items, [max_width] * len(items), scale=scale, role=role, prefix=prefix)


def _fit_labels_widths(items: Sequence[tuple[str, str | None]], max_widths: Sequence[float], *,
                       scale: Scale | None = None, role: str = "label", prefix: str = "") -> FittedLabels:
    """fit_row_labels with one width per label (inches); the names are kept distinct across all labels."""
    sc = scale or Scale()
    size = sc.size(role)
    pre = text_width(prefix, size) if prefix else 0.0
    rooms = [max(w - pre, sc.inch(20)) for w in max_widths]
    sep_w = text_width(_SEP, size)

    def fit(name: str, value: str | None, head_share: float, room: float) -> tuple[str, str | None]:
        if text_width(_label_text(name, value), size) <= room:
            return name, value
        v = value
        if value is not None:
            vmax = max(0.45 * room, room - sep_w - text_width(name, size))
            v = _cut_middle(value, vmax, size, head_share=head_share)
            nroom = room - sep_w - text_width(v, size)
        else:
            nroom = room
        return _cut_middle(name, max(nroom, sc.inch(12)), size, head_share=head_share), v

    names_full = [str(n) for n, _ in items]
    out = [fit(str(n), None if v is None else str(v), 0.5, r) for (n, v), r in zip(items, rooms)]
    full = [_label_text(str(n), None if v is None else str(v), " = ") for n, v in items]

    def clashes() -> set:
        """Indices of labels whose shown name is also shown for a different full name."""
        seen: dict[str, set[str]] = {}
        for o, nm in zip(out, names_full):
            seen.setdefault(o[0], set()).add(nm)
        return {i for i, o in enumerate(out) if len(seen[o[0]]) > 1}

    def label_clashes() -> set:
        """Indices of labels shown alike (name and value) while their full labels differ."""
        seen: dict[tuple, set[str]] = {}
        for o, f in zip(out, full):
            seen.setdefault(o, set()).add(f)
        return {i for i, o in enumerate(out) if len(seen[o]) > 1}

    # once two different names collide, every cut name is refitted the same way (not only the colliding
    # ones), so that no cut name keeps a form that hides where it differs from the others
    cut = {i for i, o in enumerate(out) if o[0] != names_full[i]}
    for share in (0.35, 0.2):
        clash = clashes()
        redo = (cut | clash) if clash else label_clashes()
        if not redo:
            break
        out = [fit(str(n), None if v is None else str(v), share, r) if i in redo else o
               for i, (o, (n, v), r) in enumerate(zip(out, items, rooms))]
    name_clash = clashes()
    if name_clash:      # one group: every cut name and every colliding one, from where they differ
        groups = [sorted(cut | name_clash)]
    else:               # (name, value) shown alike: each such group on its own
        by: dict[tuple, list[int]] = {}
        for i in sorted(label_clashes()):
            by.setdefault(out[i], []).append(i)
        groups = list(by.values())
    for idx in groups:  # names alike at both ends: keep the first characters and the text from where they differ
        names = [names_full[i] for i in idx]
        if name_clash:      # each name from where it differs from the most alike other name of the group
            ds = [max((len(_os.path.commonprefix([nm, o])) for o in names if o != nm), default=0) for nm in names]
        else:
            d = next((k for k in range(min(map(len, names))) if len({nm[k] for nm in names}) > 1),
                     min(map(len, names)))
            ds = [d] * len(names)
        for i, nm, d in zip(idx, names, ds):
            v = out[i][1]
            head = nm[:2] + "\u2026"
            nroom = rooms[i] - (sep_w + text_width(v, size) if v is not None else 0.0) - text_width(head, size)
            rest = nm[max(d - 1, 2):]
            out[i] = (head + _cut_middle(rest, max(nroom, sc.inch(12)), size, head_share=0.6), v)
    shortened = [(_label_text(o[0], o[1], " = "), f) for o, f in zip(out, full) if _label_text(o[0], o[1], " = ") != f]
    return FittedLabels(out, shortened)


def row_label(panel: Panel, y: float, name: str, value: str | None = None, *, muted: bool = False,
              weight: str = "normal", prefix: str = "", dy_px: float = 0.0, view: str | None = None, key=0,
              linked: bool = False) -> list:
    """Row label right-aligned left of the axes (MARK_PX['label_gap'] px), vertically centred on y:
    name in primary ink ('ink2' when muted, e.g. the tail row), then two spaces and the value in muted
    ink. Fit labels first with fit_row_labels. gids: ('label', key) for the name, ('label', (key,
    'value')) for the value.

    linked=True anchors the name on the drawn value text (its left edge, at drawing time) instead of
    an offset measured at FIGURE_DPI: the two texts then abut at any dpi (a caller's figure at 100 dpi
    renders hinted text up to ~5 % wider). Move such a label by moving the value text only."""
    gap = MARK_PX["label_gap"]
    out = []
    vw = 0.0
    if value is not None:
        out.append(panel.annotate(_SEP + value, (0.0, y), xycoords=("axes fraction", "data"), offset=(-gap, dy_px),
                                  role="label", ink="muted", weight="normal", ha="right", va="center", view=view,
                                  gid_role="label", key=(key, "value")))
        vw = panel.measure(_SEP + value, "label") / panel.scale.inch(1)
        if linked:
            out.insert(0, panel.annotate(prefix + name, (0.0, 0.5), xycoords=out[0], role="label",
                                         ink="ink2" if muted else "ink", weight=weight, ha="right", va="center",
                                         view=view, gid_role="label", key=key))
            return out
    out.insert(0, panel.annotate(prefix + name, (0.0, y), xycoords=("axes fraction", "data"),
                                 offset=(-gap - vw, dy_px), role="label", ink="ink2" if muted else "ink",
                                 weight=weight, ha="right", va="center", view=view, gid_role="label", key=key))
    return out


def label_width(scale: Scale, name: str, value: str | None = None, *, prefix: str = "", weight: str = "normal") -> float:
    """Width in inches of a row label as row_label draws it (without the gap)."""
    size = scale.size("label")
    return text_width(prefix + name, size, weight) + (text_width(_SEP + value, size) if value is not None else 0.0)


def pair_row_label(panel: Panel, y: float, a: tuple[str, str | None], b: tuple[str, str | None], *,
                   view: str | None = None, key=0, linked: bool = False) -> list:
    """Two-line pair label 'a  va' / '× b  vb' centred on y. gids: ('label', (key, 0|1)) and the values
    ('label', (key, 0|1, 'value')). linked: as row_label."""
    half = 0.5 * TYPE_PX["label"] * 1.2
    return (row_label(panel, y, a[0], a[1], dy_px=half, view=view, key=(*_as_tuple(key), 0), linked=linked)
            + row_label(panel, y, b[0], b[1], prefix="× ", dy_px=-half, view=view, key=(*_as_tuple(key), 1),
                        linked=linked))


def _as_tuple(key) -> tuple:
    return key if isinstance(key, tuple) else (key,)


def value_label(panel: Panel, x: float, y: float, text: str, *, side: float | None = None, weight: str = "normal",
                ink: str = "ink", role: str = "value", view: str | None = None, gid_role: str = "value", key=0):
    """A value printed at a fixed gap (MARK_PX['value_gap'] px) from x (a bar end or whisker end):
    to the right when side >= 0 (default: the sign of x), else to the left."""
    if side is None:
        side = 1.0 if x >= 0 else -1.0
    gap = MARK_PX["value_gap"]
    t = panel.annotate(text, (x, y), offset=(gap if side >= 0 else -gap, 0.0), role=role, ink=ink, weight=weight,
                       ha="left" if side >= 0 else "right", va="center", view=view, gid_role=gid_role, key=key)
    t.set_in_layout(False)      # placed inside the axes by fit_xlim; a layout engine must not move the axes for it
    return t


def figure_width(label: float, plot: float, extra: float = 0.0) -> float:
    """Figure width in inches for a label column, a plot of at least `plot` inches and `extra` inches
    of number columns or keys: WIDTH (8 in) unless more is needed, widened up to MAX_WIDTH (11 in);
    beyond that labels are truncated (fit_row_labels) instead."""
    need = 2 * MARGIN + label + Scale().inch(MARK_PX["label_gap"]) + plot + extra
    return float(min(max(WIDTH, need), MAX_WIDTH))


PAGE_HEIGHT_IN = 9.0     # a page's text block, about: a figure drawn with width= taller than this warns
_GIVEN_WIDTH: list = [None]     # the width= of the view being drawn, read once by notes.emit (height check)


def given_width() -> float | None:
    """The width= of the last view whose width was checked (None for a default figure or ax=); it is
    cleared when read, so that notes.emit checks a figure's height only once."""
    w, _GIVEN_WIDTH[0] = _GIVEN_WIDTH[0], None
    return w


def check_width(width: float | None, view: str, ax=None) -> float | None:
    """The `width=` of a view, checked: None for the default figure; with `ax` given the caller's
    figure sets the size, so a width is ignored with a UserWarning; else a positive number of inches,
    at least MIN_WIDTH[view] (ValueError naming that smallest supported width). width= sets only the
    width: when the figure comes out taller than PAGE_HEIGHT_IN, notes.emit warns (UserWarning) and
    names the arguments that shorten it."""
    _GIVEN_WIDTH[0] = None
    if width is None:
        return None
    if isinstance(width, (bool, np.bool_)) or not isinstance(width, (int, float, np.integer, np.floating)):
        raise TypeError(f"width is the figure width in inches (a number), not {type(width).__name__}")
    w = float(width)
    if not math.isfinite(w) or w <= 0.0:
        raise ValueError(f"width must be a positive number of inches, not {width!r}")
    if ax is not None:
        import warnings
        warnings.warn(f"width={w:g} is ignored: the view is drawn into the given axes, whose figure sets the "
                      "size (pass width= without ax= for a figure of that width)", UserWarning, stacklevel=3)
        return None
    least = MIN_WIDTH[view]
    if w < least - 1e-9:
        raise ValueError(f"width={w:g} in is too narrow for the {view.replace('_', ' ')} view: the smallest "
                         f"supported width is {least:g} in (text stays at {MIN_PT:g} pt or more); pass "
                         f"width>={least:g}, or draw it into your own axes with ax=")
    _GIVEN_WIDTH[0] = w
    return w


def _check_compact(compact: bool, ax=None) -> bool:
    """The `compact=` of a view: with `ax` given the caller's axes set the row heights, so compact=True is
    ignored with a UserWarning (as width= is)."""
    if compact and ax is not None:
        import warnings
        warnings.warn("compact=True is ignored: the view is drawn into the given axes, whose size sets the row "
                      "heights (pass compact=True without ax= for the compact figure)", UserWarning, stacklevel=3)
        return False
    return bool(compact)


def label_budget(width: float) -> float:
    """Largest label column of a figure `width` inches wide (36 % of it): longer labels are cut."""
    return 0.36 * width


# ---------------------------------------------------------------- annotated-state blocks (annotations=True)
def caption_block(frame: Frame, x: float, y: float, width: float, paragraphs: Sequence[str], *,
                  view: str | None = None, draw: bool = True) -> float:
    """Caption under the plot: a hairline rule, then the paragraphs in secondary ink (small), wrapped
    to `width` inches without orphan words. Returns the y below. gids: ('rule', 'caption'),
    ('caption', (p, i))."""
    sc = frame.scale
    y += sc.space(10)
    if draw:
        frame.hline(x, x + width, y, frame.tokens.grid, MARK_PX["rule"], view=view, gid_role="rule", key="caption")
    y += sc.space(10)
    for p, para in enumerate(paragraphs):
        for i, ln in enumerate(wrap_text(para, width, sc.size("small"), balance=False, cut=sc.floor > 0)):
            if draw:
                frame.text(x, y, ln, "small", ink="ink2", view=view, gid_role="caption", key=(p, i))
            y += sc.line("small", 1.42)
        y += sc.space(4)
    return y - sc.space(4)


def verdict_card(frame: Frame, x: float, y: float, width: float, headline: str, detail: str | None = None, *,
                 warning: bool, view: str | None = None, draw: bool = True) -> float:
    """The verdict drawn into an annotated figure. warning=True: an amber card (tokens.warning_card)
    with a warning icon (tokens.warning) and the words in ink; warning=False: the words in secondary
    ink, no card, no icon. Returns the y below. gids: ('verdict', i) per line, ('verdict', 'card'),
    ('verdict', 'icon')."""
    sc, t = frame.scale, frame.tokens
    pad = sc.inch(10) if warning else 0.0
    icon = sc.inch(22) if warning else 0.0
    text_w = width - 2 * pad - icon
    lines = [(ln, "ink" if warning else "ink2", "semibold" if warning else "normal")
             for ln in wrap_text(headline, text_w, sc.size("small"), "semibold" if warning else "normal",
                                 balance=False, cut=sc.floor > 0)]
    if detail:
        lines += [(ln, "ink" if warning else "ink2", "normal")
                  for ln in wrap_text(detail, text_w, sc.size("small"), balance=False, cut=sc.floor > 0)]
    lh = sc.line("small", 1.42)
    h = 2 * pad + len(lines) * lh
    if draw:
        if warning:
            frame.rect(x, y, width, h, t.warning_card, radius=sc.inch(6), z=1.0, view=view, gid_role="verdict",
                       key="card")
            s = sc.inch(13)
            ix, iy = x + pad, y + pad + 0.5 * lh - 0.5 * s
            frame.polygon([(ix, iy + s), (ix + s / 2, iy), (ix + s, iy + s)], t.warning, view=view,
                          gid_role="verdict", key="icon")
            frame.text(ix + s / 2, iy + 0.62 * s, "!", "small", ink=TOKENS["light"].ink, weight="bold", ha="center",
                       va="center", view=view, gid_role="verdict", key="mark")
        for i, (ln, ink, wt) in enumerate(lines):
            frame.text(x + pad + icon, y + pad + i * lh, ln, "small", ink=ink, weight=wt, view=view,
                       gid_role="verdict", key=i)
    return y + h


# ================================================================== 5. marks
HATCH = "//////"            # 45° hatch of 'groups of 3+', in the full colour


def split_offsets(thick_px: float = MARK_PX["net"], *, compact: bool = False) -> dict[str, Any]:
    """Geometry of a split row in display px, measured from the net bar's centre towards the bottom of
    the row: 'lanes' (the three lane centres), 'above' (half the net bar) and 'below' (the chain's far
    edge). A row of pitch ROW_PX['split'] puts the net bar's centre `above` + 2 px under its top.
    compact=True: the lanes of COMPACT_MARK_PX (pass its 'net' as thick_px)."""
    m = Scale(compact=compact).mark
    first = thick_px / 2 + m("lane_top") + m("lane") / 2
    step = m("lane") + m("lane_gap")
    lanes = tuple(first + k * step for k in range(3))
    return {"lanes": lanes, "above": thick_px / 2, "below": lanes[-1] + m("lane") / 2}


def _bar_path(x0: float, x1: float, y: float, hy: float, rx: float, ry: float):
    """Bar from x0 (square, the baseline) to x1 (rounded corners, the data end), centred on y with half
    height hy; corner radii rx, ry in data units. Every vertex lies within [x0, x1]: the rounding
    never extends the bar."""
    mpath = _plt_module("matplotlib.path")
    P = mpath.Path
    s = 1.0 if x1 >= x0 else -1.0
    rx = min(abs(rx), abs(x1 - x0))
    ry = min(abs(ry), hy)
    top, bot = y - hy, y + hy
    if rx <= 0 or ry <= 0:
        return P([(x0, top), (x1, top), (x1, bot), (x0, bot), (x0, top)],
                 [P.MOVETO, P.LINETO, P.LINETO, P.LINETO, P.CLOSEPOLY])
    k = 0.5523
    xe = x1 - s * rx
    verts = [(x0, top), (xe, top), (xe + s * rx * k, top), (x1, top + ry * (1 - k)), (x1, top + ry),
             (x1, bot - ry), (x1, bot - ry * (1 - k)), (xe + s * rx * k, bot), (xe, bot), (x0, bot), (x0, top)]
    codes = [P.MOVETO, P.LINETO, P.CURVE4, P.CURVE4, P.CURVE4, P.LINETO, P.CURVE4, P.CURVE4, P.CURVE4, P.LINETO,
             P.CLOSEPOLY]
    return P(verts, codes)


def rounded_bar(panel: Panel, x0: float, x1: float, y: float, thick_px: float, colour: str, *,
                radius_px: float = MARK_PX["radius"], hatch: str | None = None, hatch_colour: str | None = None,
                z: float = 3.0, view: str | None = None, role: str = "net", key=0):
    """A horizontal bar from x0 (square baseline) to x1 (rounded data end, r = radius_px), `thick_px`
    display px thick (capped at MARK_PX['max_bar']), centred on y; the path never leaves [x0, x1].
    Returns the PathPatch, or None for a zero-length bar."""
    if x1 == x0:
        return None
    patches = _plt_module("matplotlib.patches")
    thick_px = min(thick_px, MARK_PX["max_bar"])
    path = _bar_path(x0, x1, y, 0.5 * thick_px * panel.dy(), radius_px * panel.dx(), radius_px * panel.dy())
    kw: dict[str, Any] = dict(facecolor=panel.colour(colour), edgecolor="none", linewidth=0.0, zorder=z)
    if hatch:
        kw.update(hatch=hatch, hatchcolor=panel.colour(hatch_colour or colour))
    p = patches.PathPatch(path, **kw)
    if hatch:
        p.set_hatch_linewidth(panel.scale.pt(0.9))
    panel.ax.add_patch(p)
    return _tag(p, view, role, key)


class Chain(NamedTuple):
    """What parts_chain / bar_row drew: `artists`; `small` = kinds drawn as a 1 px tick because they
    were narrower than MARK_PX['min_part'] px (their values belong in the notes); `skipped` = kinds at
    the rounding level, not drawn."""

    artists: list
    small: tuple[str, ...]
    skipped: tuple[str, ...]


def _palette_colour(t: Tokens, palette: str, value: float, kind: str) -> str:
    if palette == "slate":
        return _slate_part(t, kind)
    return part_colour(t, value, kind)


def _full_colour(t: Tokens, palette: str, value: float) -> str:
    return t.slate if palette == "slate" else direction_colour(t, value)


def parts_chain(panel: Panel, y: float, net: float, parts: Sequence[float], *, thick_px: float = MARK_PX["net"],
                palette: str = "direction", rounding: float = 0.0, view: str | None = None, key=0) -> Chain:
    """The three-lane chain under a net bar centred on y: lanes of MARK_PX['lane'] px
    (COMPACT_MARK_PX on a compact Scale, panel.scale.mark),
    in the order on its own, + in pairs, + in groups of 3+; each runs from where the previous drawn
    part ended to where this one ends, in its own direction colour and tint ('higher' hatched in the
    full colour), with a rounded end. Parts with |part| <= `rounding` are not drawn (`skipped`); the
    last drawn part takes the rounding difference so that the chain ends exactly at net. A part
    narrower than MARK_PX['min_part'] px is a 1 px tick in the full colour (`small`). Hairline joints
    link consecutive lanes; a drop line runs from the tip of the net bar to the end of the chain.
    palette 'slate' draws the unsigned version (importance). gids under roles 'alone', 'pairs',
    'higher' (key), 'small' ((key, kind)), 'joint' ((key, k)), 'drop' (key)."""
    t, sc = panel.tokens, panel.scale
    ax = panel.ax
    lines = _plt_module("matplotlib.lines")
    down, dy, dx = panel.down, panel.dy(), panel.dx()
    vals = [float(p) for p in parts]
    if len(vals) != 3:
        raise ValueError("parts must be (alone, pairs, higher)")
    skipped = tuple(k for k, v in zip(_PART_KINDS, vals) if v != 0.0 and abs(v) <= rounding)
    vals = [0.0 if abs(v) <= rounding else v for v in vals]
    drawn = _chain_parts(net, vals)
    geo = split_offsets(thick_px, compact=sc.compact)
    lane_px, lane_r = sc.mark("lane"), sc.mark("lane_radius")
    out: list = []
    small: list[str] = []
    start = 0.0
    prev: tuple[float, float] | None = None       # (x, near edge y) of the previous drawn lane's end
    last_far = None
    half = 0.5 * lane_px * dy
    for k, (kind, w) in enumerate(zip(_PART_KINDS, drawn)):
        if w == 0.0:
            continue
        yc = y + down * geo["lanes"][k] * dy
        end = start + w
        if abs(w) / dx < MARK_PX["min_part"]:
            ln = lines.Line2D([end, end], [yc - half, yc + half], color=_full_colour(t, palette, w),
                              linewidth=sc.pt(MARK_PX["part_tick"]), solid_capstyle="butt", zorder=3)
            ax.add_line(ln)
            out.append(_tag(ln, view, "small", (key, kind)))
            small.append(kind)
        else:
            out.append(rounded_bar(panel, start, end, yc, lane_px, _palette_colour(t, palette, w, kind),
                                   radius_px=lane_r, hatch=HATCH if kind == "higher" else None,
                                   hatch_colour=_full_colour(t, palette, w), view=view, role=kind, key=key))
        if prev is not None:
            j = lines.Line2D([start, start], [prev[1], yc + down * half], color=t.muted,
                             linewidth=sc.pt(MARK_PX["joint"]), solid_capstyle="butt", zorder=2)
            ax.add_line(j)
            out.append(_tag(j, view, "joint", (key, k)))
        prev = (end, yc - down * half)
        last_far = yc + down * half
        start = end
    if last_far is not None:
        d = lines.Line2D([net, net], [y + down * 0.5 * thick_px * dy, last_far], color=t.muted,
                         linewidth=sc.pt(MARK_PX["joint"]), solid_capstyle="butt", zorder=2)
        ax.add_line(d)
        out.append(_tag(d, view, "drop", key))
    return Chain(out, tuple(small), skipped)


def whisker(panel: Panel, y: float, lo: float, hi: float, *, bar: tuple[float, float] | None = None,
            view: str | None = None, key=0) -> list:
    """An interval whisker: an ink hairline from lo to hi with caps; where it crosses its bar (`bar` =
    (x0, x1)) it is knocked out of the bar by a surface-coloured halo. gid role
    'whisker' (key); caps (key, 'cap'), knock-out (key, 'knockout')."""
    t, sc, ax = panel.tokens, panel.scale, panel.ax
    lines = _plt_module("matplotlib.lines")
    lo, hi = sorted((float(lo), float(hi)))
    out = []
    if bar is not None:
        b0, b1 = sorted(bar)
        k0, k1 = max(lo, b0), min(hi, b1)
        if k1 > k0:
            ko = lines.Line2D([k0, k1], [y, y], color=t.surface,
                              linewidth=sc.pt(MARK_PX["whisker"] + 2 * MARK_PX["knockout"]), solid_capstyle="butt",
                              zorder=4.5)
            ax.add_line(ko)
            out.append(_tag(ko, view, "whisker", (key, "knockout")))
    ln = lines.Line2D([lo, hi], [y, y], color=t.ink2, linewidth=sc.pt(MARK_PX["whisker"]), solid_capstyle="butt",
                      zorder=5)
    ax.add_line(ln)
    out.insert(0, _tag(ln, view, "whisker", key))
    cap = MARK_PX["cap"] * panel.dy()
    for x in (lo, hi):
        c = lines.Line2D([x, x], [y - cap, y + cap], color=t.ink2, linewidth=sc.pt(MARK_PX["whisker"]), zorder=5)
        ax.add_line(c)
        out.append(_tag(c, view, "whisker", (key, "cap")))
    return out


def bar_row(panel: Panel, y: float, net: float, parts: Sequence[float] | None = None, *,
            thick_px: float = MARK_PX["net"], palette: str = "direction", tail: bool = False,
            interval: tuple[float, float] | None = None, label: bool = True, signed: bool = True,
            value_ink: str | None = None, rounding: float = 0.0, view: str | None = None, key=0) -> Chain:
    """One bar row: the rounded net bar (direction colour, or slate) from 0 to net, the parts chain
    under it when `parts` = (alone, pairs, higher) is given, a whisker for `interval`, and the value
    fmt_sig(net, 2, signed) at a fixed gap past the bar (or whisker) end, net values semibold. A tail
    row ('4 other features') is a normal bar with role 'tail' and its value in secondary ink (its
    label is drawn muted with row_label(muted=True)). Returns the Chain (artists of the row)."""
    t = panel.tokens
    role = "tail" if tail else "net"
    out: list = []
    colour = t.slate if palette == "slate" else direction_colour(t, net)
    bar = rounded_bar(panel, 0.0, net, y, thick_px, colour, view=view, role=role, key=key)
    if bar is not None:
        out.append(bar)
    chain = Chain([], (), ())
    if parts is not None:
        chain = parts_chain(panel, y, net, parts, thick_px=thick_px, palette=palette, rounding=rounding, view=view,
                            key=key)
        out += chain.artists
    end = net
    if interval is not None:
        out += whisker(panel, y, *interval, bar=(0.0, net), view=view, key=key)
        lo, hi = sorted(interval)
        end = max(net, hi) if net >= 0 else min(net, lo)
    if label:
        ink = value_ink or ("ink2" if tail else "ink")
        out.append(value_label(panel, end, y, fmt_sig(net, 2, signed=signed), side=1.0 if net >= 0 else -1.0,
                               weight="normal" if tail else "semibold", ink=ink, view=view, gid_role=role,
                               key=(key, "value")))
    return Chain(out, chain.small, chain.skipped)


def waterfall_step(panel: Panel, y: float, start: float, step: float, *, next_y: float | None = None,
                   thick_px: float = MARK_PX["waterfall"], colour: str | None = None, label: bool = True,
                   zero: bool = False, view: str | None = None, key=0) -> list:
    """One waterfall step: a bar from the running total `start` to start + step, rounded at the arrival
    end (the shape shows the direction of travel), in the direction colour (or `colour`); a hairline
    connector from its arrival end down to the next row at `next_y`; the signed value (fmt_sig) at a
    fixed gap on the arrival side ('0' with zero=True, for a step at the rounding level). gids: role
    'step' (key), (key, 'connector'), (key, 'value')."""
    t, sc, ax = panel.tokens, panel.scale, panel.ax
    lines = _plt_module("matplotlib.lines")
    col = colour or direction_colour(t, step)
    out = []
    bar = rounded_bar(panel, start, start + step, y, thick_px, col, view=view, role="step", key=key)
    if bar is not None:
        out.append(bar)
    end = start + step
    if next_y is not None:
        h = 0.5 * thick_px * panel.dy()
        c = lines.Line2D([end, end], [y + panel.down * h, next_y - panel.down * h], color=t.muted,
                         linewidth=sc.pt(MARK_PX["connector"]), solid_capstyle="butt", zorder=2)
        ax.add_line(c)
        out.append(_tag(c, view, "step", (key, "connector")))
    if label:
        text = "0" if zero else fmt_sig(step, 2, signed=True)
        out.append(value_label(panel, end, y, text, side=1.0 if (zero or step >= 0) else -1.0, view=view,
                               gid_role="step", key=(key, "value")))
    return out


def waterfall_endpoint(panel: Panel, y: float, x: float, text: str, *, view: str | None = None, key="start") -> list:
    """First or last waterfall row ('reference average', 'prediction'): an ink tick at the level x and
    the level printed bold beside it (right). gids: role 'endpoint' (key) and (key, 'value')."""
    t, sc, ax = panel.tokens, panel.scale, panel.ax
    lines = _plt_module("matplotlib.lines")
    h = 0.5 * sc.mark("endpoint") * panel.dy()
    tick = lines.Line2D([x, x], [y - h, y + h], color=t.ink, linewidth=sc.pt(MARK_PX["endpoint_width"]),
                        solid_capstyle="butt", zorder=5)
    ax.add_line(tick)
    return [_tag(tick, view, "endpoint", key),
            value_label(panel, x, y, text, side=1.0, weight="bold", view=view, gid_role="endpoint", key=(key, "value"))]


def dumbbell(panel: Panel, y: float, a: float | None, b: float | None, index: float | None = None, *,
             view: str | None = None, key=0) -> list:
    """A dumbbell: a grey stem from a to b, an open circle at a (others absent; on its own
    in the context view) and a filled circle at b (others present; in full context), each in the
    direction colour of its value with a surface ring, and an ink tick at `index` (pair index). Ends
    that are None are not drawn. gids: 'stem', 'absent', 'present', 'index' (key)."""
    t, sc, ax = panel.tokens, panel.scale, panel.ax
    lines = _plt_module("matplotlib.lines")
    out = []
    d = sc.pt(MARK_PX["dot"])
    if a is not None and b is not None:
        s = lines.Line2D([a, b], [y, y], color=t.zero, linewidth=sc.pt(MARK_PX["stem"]), solid_capstyle="round",
                         zorder=2)
        ax.add_line(s)
        out.append(_tag(s, view, "stem", key))
    if a is not None:
        m = lines.Line2D([a], [y], linestyle="none", marker="o", markersize=d - sc.pt(MARK_PX["open_ring"]),
                         markerfacecolor=t.surface, markeredgecolor=direction_colour(t, a),
                         markeredgewidth=sc.pt(MARK_PX["open_ring"]), zorder=4)
        ax.add_line(m)
        out.append(_tag(m, view, "absent", key))
    if b is not None:
        m = lines.Line2D([b], [y], linestyle="none", marker="o", markersize=d, markerfacecolor=direction_colour(t, b),
                         markeredgecolor=t.surface, markeredgewidth=sc.pt(MARK_PX["dot_ring"]), zorder=5)
        ax.add_line(m)
        out.append(_tag(m, view, "present", key))
    if index is not None:
        h = 0.5 * MARK_PX["index"] * panel.dy()
        m = lines.Line2D([index, index], [y - h, y + h], color=t.ink, linewidth=sc.pt(MARK_PX["index_width"]),
                         solid_capstyle="butt", zorder=6)
        ax.add_line(m)
        out.append(_tag(m, view, "index", key))
    return out


_SWARM_DOT_PX = 4.5     # beeswarm dot diameter at 300 rows and fewer; larger dots merge
                        # a 300-row swarm into a solid band


def dot_style(scale: Scale, n_points: int, theme: Theme | Tokens = "auto", *, kind: str = "swarm") -> dict[str, Any]:
    """Keyword arguments for Axes.scatter of a beeswarm ('swarm') or dependence ('dependence') plot:
    marker area s (pt²) shrinking with the number of points, and a surface ring (edgecolors,
    linewidths) that is thinner in dense swarms."""
    n = max(int(n_points), 1)
    t = tokens(theme)
    if kind == "swarm":
        d = float(np.clip(_SWARM_DOT_PX * math.sqrt(300.0 / n), 2.5, _SWARM_DOT_PX))
        ring = 0.4 if n <= 500 else 0.25
    elif kind == "dependence":
        d = float(np.clip(9.0 * math.sqrt(500.0 / n), 4.0, 9.0))
        ring = 1.4 if n <= 1000 else 0.6
    else:
        raise ValueError(f"kind must be 'swarm' or 'dependence', not {kind!r}")
    return {"s": scale.pt(d) ** 2, "linewidths": scale.pt(ring), "edgecolors": t.surface}


_SAME_RTOL = 1e-9


def beeswarm_offsets(x: np.ndarray, colour_value: np.ndarray, *, bins: int = 100,
                     half_height: float = 0.4) -> np.ndarray:
    """Deterministic density-scaled vertical offsets of a beeswarm row in [-half_height, half_height]
    (data units of the row).

    `bins` equal bins over the finite range of x; inside a bin the points are ranked by colour value
    (NaN last, ties by position); the k-th point (k = 0, 1, …) gets (-1)^k · half_height · k / max
    bin count. Non-finite x get offset 0 and are not counted. A range of x below 1e-9 of its
    magnitude (values that differ only by rounding) counts as a single bin."""
    x = np.asarray(x, dtype=float)
    colour = np.asarray(colour_value, dtype=float)
    if x.shape != colour.shape or x.ndim != 1:
        raise ValueError("x and colour_value must be 1-D arrays of the same length")
    out = np.zeros(x.shape[0])
    ok = np.flatnonzero(np.isfinite(x))
    if ok.size == 0:
        return out
    xs = x[ok]
    lo, hi = xs.min(), xs.max()
    if hi - lo > _SAME_RTOL * max(abs(lo), abs(hi)):
        b = np.minimum(((xs - lo) / (hi - lo) * bins).astype(np.int64), bins - 1)
    else:
        b = np.zeros(xs.shape[0], dtype=np.int64)
    order = np.lexsort((ok, colour[ok], b))
    b_sorted = b[order]
    counts = np.bincount(b_sorted, minlength=bins)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    k = np.arange(order.size) - starts[b_sorted]
    sign = np.where(k % 2 == 1, -1.0, 1.0)
    out[ok[order]] = sign * half_height * k / counts.max()
    return out


HIGHLIGHT_RING_PX = 1.8     # edge of the highlight ring (highlight=i), display px
_HIGHLIGHT_DOT_PX = 10.0    # its diameter
_HIGHLIGHT_HALO_PX = 2.2    # surface halo on each side of the ring


def highlight_marks(panel: Panel, xs: Sequence[float], ys: Sequence[float], *, line: bool = True,
                    view: str | None = None, key="points") -> list:
    """The highlighted row (highlight=i): an ink ring at each (x, y) over a surface halo,
    so that it reads over teal dots and filled bars, and with line=True a thin ink line joining the
    points in order (the row's profile across the features). gids: 'highlight' key for the rings,
    (key, 'halo') and (key, 'line')."""
    t, sc, ax = panel.tokens, panel.scale, panel.ax
    lines = _plt_module("matplotlib.lines")
    xs, ys = [float(v) for v in xs], [float(v) for v in ys]
    out = []
    if line and len(xs) > 1:
        ln = lines.Line2D(xs, ys, color=t.ink, linewidth=sc.pt(0.9), solid_joinstyle="round", zorder=6.4)
        ax.add_line(ln)
        out.append(_tag(ln, view, "highlight", (*_as_tuple(key), "line")))
    d = sc.pt(_HIGHLIGHT_DOT_PX)
    halo = lines.Line2D(xs, ys, linestyle="none", marker="o", markersize=d, markerfacecolor="none",
                        markeredgecolor=t.surface, markeredgewidth=sc.pt(HIGHLIGHT_RING_PX + 2 * _HIGHLIGHT_HALO_PX),
                        zorder=6.5)
    ring = lines.Line2D(xs, ys, linestyle="none", marker="o", markersize=d, markerfacecolor="none",
                        markeredgecolor=t.ink, markeredgewidth=sc.pt(HIGHLIGHT_RING_PX), zorder=6.6)
    for m, k in ((halo, (*_as_tuple(key), "halo")), (ring, key)):
        m.set_clip_on(False)
        ax.add_line(m)
        out.append(_tag(m, view, "highlight", k))
    return out


def matrix_tile(panel: Panel, row: float, col: float, colour: str, *, text: str | None = None,
                gutter_px: float = MARK_PX["gutter"], radius_px: float = MARK_PX["tile_radius"],
                view: str | None = None, key=0) -> list:
    """A matrix cell centred on (x=col, y=row), one data unit wide, with a surface gutter of gutter_px
    (2 px between touching tiles) and rounded corners; `text` is printed on it in the colour that
    reaches 4.5:1 (cell_text_colour). gids: 'tile' (key) and (key, 'value')."""
    patches = _plt_module("matplotlib.patches")
    gx, gy = 0.5 * gutter_px * panel.dx(), 0.5 * gutter_px * panel.dy()
    w, h = 1.0 - 2 * gx, 1.0 - 2 * gy
    rx = min(radius_px * panel.dx(), w / 2)
    ry = min(radius_px * panel.dy(), h / 2)
    p = patches.FancyBboxPatch((col - 0.5 + gx, row - 0.5 + gy), w, h,
                               boxstyle=f"round,pad=0,rounding_size={rx}", mutation_aspect=ry / rx if rx > 0 else 1.0,
                               facecolor=colour, edgecolor="none", linewidth=0.0, zorder=2)
    panel.ax.add_patch(p)
    out = [_tag(p, view, "tile", key)]
    if text is not None:
        out.append(panel.annotate(text, (col, row), role="small", ink=cell_text_colour(_to_hex(colour)), ha="center",
                                  va="center", view=view, gid_role="tile", key=(*_as_tuple(key), "value")))
    return out


def columns_width(scale: Scale, columns: Sequence[tuple[str, Sequence[str]]], *, gap_px: float = MARK_PX["column_gap"],
                  weights: Sequence[str] | None = None) -> tuple[list[float], float]:
    """(width of each column, total width with the gaps) in inches of number_columns, for layout."""
    weights = list(weights or ["normal"] * len(columns))
    ws = [max([text_width(h, scale.size("small"))] + [text_width(v, scale.size("value"), wt) for v in vals])
          for (h, vals), wt in zip(columns, weights)]
    return ws, sum(ws) + gap_px * scale.inch(1) * len(ws)


def number_columns(panel: Panel, ys: Sequence[float], columns: Sequence[tuple[str, Sequence[str]]], *,
                   weights: Sequence[str] | None = None, inks: Sequence[str] | None = None,
                   gap_px: float = MARK_PX["column_gap"], view: str | None = None,
                   widths: Sequence[float] | None = None) -> list:
    """Right-aligned number columns to the right of the axes, one value per row y (absent,
    present, index in semibold): columns = [(header, values)], the header in muted small type above
    the axes. Reserve columns_width(...)[1] inches right of the axes. `widths` (inches) overrides the
    measured column widths, so that a value placed later under a column (an 'other pairs' sum) shares
    its right edge. gids: ('column', (c, r)) and ('header', c)."""
    sc = panel.scale
    weights = list(weights or ["normal"] * len(columns))
    inks = list(inks or ["ink2"] * len(columns))
    ws = list(widths) if widths is not None else columns_width(sc, columns, gap_px=gap_px, weights=weights)[0]
    out = []
    right_px = 0.0
    for c, ((head, vals), wt, ink, w) in enumerate(zip(columns, weights, inks, ws)):
        right_px += gap_px + w / sc.inch(1)
        out.append(panel.annotate(head, (1.0, 1.0), xycoords="axes fraction", offset=(right_px, sc.space_px(8.0)),
                                  role="small",
                                  ink="muted", ha="right", va="bottom", view=view, gid_role="header", key=c))
        for r, (y, v) in enumerate(zip(ys, vals)):
            out.append(panel.annotate(v, (1.0, y), xycoords=("axes fraction", "data"), offset=(right_px, 0.0),
                                      role="value", ink=ink, weight=wt, ha="right", va="center", view=view,
                                      gid_role="column", key=(c, r)))
    return out


# ================================================================== helpers shared with the text and tables
def _chain_parts(net: float, parts: Sequence[float]) -> list[float]:
    """The parts as drawn: parts that are exactly 0 stay 0 (their lane is left empty) and the last
    non-zero part takes the rounding difference net - sum(parts), so that the chain ends exactly at
    the net value. All parts 0: returned unchanged."""
    out = [float(p) for p in parts]
    nz = [k for k, p in enumerate(out) if p != 0.0]
    if nz:
        k = nz[-1]
        out[k] = float(net) - sum(out[j] for j in nz[:-1])
    return out


# ---- row labels in characters: the local and global texts and the tables name features
# this way; the figures fit their labels by measured width (fit_row_labels).
def _middle_ellipsis(s: str, width: int) -> str:
    if len(s) <= width:
        return s
    if width < 1:
        return ""
    head = width // 2
    tail = width - 1 - head
    return s[:head] + "…" + (s[len(s) - tail:] if tail else "")


def _end_ellipsis(s: str, width: int) -> str:
    if len(s) <= width:
        return s
    return s[: max(width - 1, 0)] + "…"


def name_value(name: str, value: str | None, *, name_width: int = 20, value_width: int = 12) -> str:
    """'name = value' with a middle ellipsis on the name and an end ellipsis on the value.

    The widths count the ellipsis character; with value None the shortened name alone is returned.
    """
    short = _middle_ellipsis(str(name), name_width)
    if value is None:
        return short
    return f"{short} = {_end_ellipsis(str(value), value_width)}"


def unique_labels(labels: Sequence[str], width: int = 20) -> list[str]:
    """Shorten labels, widening until no two collide.

    Each label is cut to `width` characters by a middle ellipsis; labels whose shortened forms
    collide while their full forms differ are widened one character at a time until they differ.
    Identical inputs stay identical.
    """
    full = [str(s) for s in labels]
    widths = [width] * len(full)
    while True:
        short = [_middle_ellipsis(s, w) for s, w in zip(full, widths)]
        owners: dict[str, set[str]] = {}
        for s, f in zip(short, full):
            owners.setdefault(s, set()).add(f)
        clash = {s for s, fs in owners.items() if len(fs) > 1}
        if not clash:
            return short
        for i, s in enumerate(short):
            if s in clash:
                widths[i] += 1


LABEL_WIDTH = 30   # characters of a row label of a local view (each line of a pair label)


def _fit_labels(names: Sequence[str], values: Sequence[str | None], width: int = LABEL_WIDTH) -> list[str]:
    """Row labels 'name = value' of at most `width` characters where the minimum widths allow:
    a label that fits is kept whole; else the value is cut (end ellipsis) to max(12, width - 3 -
    len(name)) and the name (middle ellipsis) to max(20, width - 3 - len(shortened value)); a name
    alone is cut to `width`. Labels whose shortened forms collide while their full forms differ get
    one more name character at a time (as unique_labels)."""
    names = [str(s) for s in names]
    full = [n if v is None else f"{n} = {v}" for n, v in zip(names, values)]
    vshort = [None if v is None else _end_ellipsis(str(v), max(12, width - 3 - len(n)))
              for n, v in zip(names, values)]
    nwidth = [width if v is None else max(20, width - 3 - len(v)) for v in vshort]
    while True:
        out = [_middle_ellipsis(n, w) if v is None else f"{_middle_ellipsis(n, w)} = {v}"
               for n, v, w in zip(names, vshort, nwidth)]
        owners: dict[str, set[str]] = {}
        for s, f in zip(out, full):
            owners.setdefault(s, set()).add(f)
        clash = {s for s, fs in owners.items() if len(fs) > 1}
        if not clash:
            return out
        grew = False
        for i, s in enumerate(out):
            if s in clash and nwidth[i] < len(names[i]):
                nwidth[i] += 1
                grew = True
        if not grew:          # names whole: the values differ beyond the cut; show them whole
            for i, s in enumerate(out):
                if s in clash and values[i] is not None:
                    vshort[i] = str(values[i])
            return [_middle_ellipsis(n, w) if v is None else f"{_middle_ellipsis(n, w)} = {v}"
                    for n, v, w in zip(names, vshort, nwidth)]


# ---- one x range for several explanations: for aligned panels on a caller's figure
def _xlim_points(obj, kind: str) -> list[np.ndarray]:
    values = np.asarray(obj.values, dtype=float)
    pts = [np.zeros(1)]
    if kind == "values":
        pts.append(values.ravel())
        if obj.pairs_part is not None and obj.higher_part is not None:
            alone = np.asarray(obj.alone, dtype=float)
            pts += [alone.ravel(), (alone + np.asarray(obj.pairs_part, dtype=float)).ravel()]
        if obj.standard_error is not None:
            se = np.asarray(obj.standard_error, dtype=float) * _whisker_mult(obj)
            pts += [(values - se).ravel(), (values + se).ravel()]      # NaN (not estimable) dropped below
    elif kind == "context":
        pts += [np.asarray(obj.alone, dtype=float).ravel(), np.asarray(obj.full_context, dtype=float).ravel()]
    elif kind == "waterfall":
        mean_values = values if values.ndim == 1 else values.mean(axis=0)
        start = float(np.mean(obj.baseline))
        order = np.argsort(-np.abs(mean_values), kind="stable")
        pts = [np.concatenate(([start], start + np.cumsum(mean_values[order]), [float(np.mean(obj.prediction))]))]
    elif kind == "ledger":
        if values.ndim == 1:
            iu = np.triu_indices(values.shape[0], 1)
            arrays = (obj.pair_absent, obj.pair_present, obj.pair_index)
            pts += [np.asarray(a, dtype=float)[iu] for a in arrays if a is not None]
        else:
            arrays = (obj.pairs.absent, obj.pairs.present, obj.pairs.index)
            pts += [np.asarray(a, dtype=float).ravel() for a in arrays if a is not None]
    else:
        raise ValueError(f"kind must be 'values', 'context', 'waterfall' or 'ledger', not {kind!r}")
    return pts


def _whisker_mult(obj) -> float:
    """Whisker half-width in standard errors: sampling._whisker_multiplier of the plan's pairs (2
    without a pair count)."""
    plan = getattr(obj, "plan", None)
    k = (getattr(plan, "params", None) or {}).get("n_pairs")
    if k is None:
        return 2.0
    from shapcub.sampling import _whisker_multiplier
    return float(_whisker_multiplier(int(k)))


def common_xlim(objs: Sequence[Explanation | ExplanationSet], kind: str = "values") -> tuple[float, float]:
    """Limits covering several explanations, for aligned figures.

    kind 'values': 0, the values, the chain points of the split and the ±t·se whiskers; 'context': alone and
    full context; 'waterfall': the running totals (order |value| desc; a set uses its row means);
    'ledger': pair ends and pair index. Padded on each side as the views pad their own limits, so
    that the values printed at the bar ends fit: 14 % of the span for 'values' and 'waterfall', 6 %
    for 'context' and 'ledger'. On narrow axes with long printed values the owned views pad more;
    widen the limits further if a value label reaches the row labels.
    """
    if not objs:
        raise ValueError("common_xlim needs at least one explanation")
    pts = np.concatenate([p for obj in objs for p in _xlim_points(obj, kind)])
    pts = pts[np.isfinite(pts)]
    lo, hi = float(pts.min()), float(pts.max())
    span = hi - lo
    share = 0.14 if kind in ("values", "waterfall") else 0.06
    pad = share * span if span > 0 else (0.05 * abs(lo) or 1.0)
    return lo - pad, hi + pad
