"""Figures of image and text explanations.

``expl.plot`` of an explanation with ``expl.media`` set is a :class:`MediaPlots` accessor: calling it
draws the composite of the explanation's modality, and ``expl.plot.overlay()``, ``.links()``,
``.arcs()``, ``.pair(i, j)``, ``.triple(i, j, k)`` draw one view each; the tabular views ``bars``,
``waterfall``, ``ledger`` and ``context`` keep working with segment or unit names. Every view draws
only quantities already in the explanation and inputs rendered by ``media.render`` (no model call).

The module has three sections: the shared part (this accessor and its dispatch), the image views
and the text views. The accessor finds a view of modality ``m`` named ``v`` as the module function
``{m}_{v}`` (``image_plot``, ``image_pair``, ``text_arcs``, ...), so each section adds views
without touching the shared part. matplotlib, and anything else optional, is imported lazily.
"""
from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, Sequence

import numpy as np

from . import notes as _notes
from . import plots as _plots
from . import style as _style
from ._common import Theme, _fmt_difference, feature_index, fmt_levels, fmt_sig, optional_import, with_article
from .plots import LocalPlots

__all__ = ["MediaPlots"]


# ====================================================================== SHARED (accessor and dispatch)
_VIEW_LIST = {
    "image": [("expl.plot()", "the image beside its value overlay, then the largest pair interactions"),
              ("expl.plot.overlay()", "the value overlay: each segment filled by its value, numbered"),
              ("expl.plot.links()", "the largest pair interactions as links between segments"),
              ("expl.plot.pair(i, j)", "the pair card: the 8 inputs behind a pair, as the model saw them"),
              ("expl.plot.triple(i, j, k)", "the triple card: the 16 inputs behind a triple")],
    "text": [("expl.plot()", "the text with each unit highlighted by its value, then the largest pairs"),
             ("expl.plot.arcs()", "the largest pair interactions as arcs over the text"),
             ("expl.plot.pair(i, j)", "the pair card: the 8 texts behind a pair, as the model saw them"),
             ("expl.plot.triple(i, j, k)", "the triple card: the 16 texts behind a triple")],
}


def _view(expl, name: str):
    """The function drawing view `name` for the explanation's modality (module function
    '{modality}_{name}'); a clear AttributeError when this modality has no such view."""
    modality = expl.media.modality
    fn = globals().get(f"{modality}_{name}")
    if fn is None:
        have = sorted(k.split("_", 1)[1] for k in globals() if k.startswith(modality + "_")
                      and callable(globals()[k]) and not k.startswith("_"))
        raise AttributeError(f"an explanation of {'an image' if modality == 'image' else 'a text'} has no "
                             f"view {name!r}; its views are: " + ", ".join(have))
    return fn


class MediaPlots(LocalPlots):
    """The figures of an image or text explanation: ``expl.plot()`` and ``expl.plot.<view>()``.

    Calling the accessor draws the composite of the modality (images: the original beside the
    value overlay, then the largest pair interactions with a thumbnail per pair; text: the
    highlighted text, then the pair ledger). The views of the modality are methods; the tabular
    views ``bars``, ``waterfall``, ``ledger`` and ``context`` are inherited and name the segments
    or units. Every view returns a matplotlib Figure, needs matplotlib and costs no model call.
    Typing ``expl.plot`` lists the views.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np, shapcub
    >>> img = np.random.default_rng(0).random((24, 32, 3))
    >>> P = shapcub.image.players(img, method="grid", k=(2, 2))
    >>> def model(batch):                       # how bright the right half is
    ...     return batch[:, :, 16:].mean(axis=(1, 2, 3))
    >>> expl = shapcub.explain_image(model, img, P, removal="grey")
    >>> type(expl.plot).__name__
    'MediaPlots'
    >>> fig = expl.plot.pair(0, 1, notes=False)
    """

    def __call__(self, **kw):
        """Draw the composite of the modality (see the module functions ``image_plot`` and
        ``text_plot`` for the keywords)."""
        return _view(self._expl, "plot")(self._expl, **kw)

    def __repr__(self) -> str:
        rows = _VIEW_LIST.get(self._expl.media.modality, [])
        rows = rows + [("expl.plot.bars()", "contributions with their parts"),
                       ("expl.plot.waterfall()", "from every player absent to the prediction"),
                       ("expl.plot.ledger()", "leading pairs: others absent, others present, pair index"),
                       ("expl.plot.context()", "each player on its own and in full context")]
        w = max(len(a) for a, _ in rows) + 2
        head = ("Views of an image explanation" if self._expl.media.modality == "image"
                else "Views of a text explanation") + " (each returns a matplotlib Figure; no model call):"
        return "\n".join([head] + [f"  {a:<{w}}{b}" for a, b in rows]
                         + ["  annotations=True draws the guarantee words and the verdict; notes=False prints "
                            "nothing"])

    def overlay(self, **kw):
        """The value overlay (images): each segment filled by its value over the greyed image."""
        return _view(self._expl, "overlay")(self._expl, **kw)

    def links(self, **kw):
        """The largest pair interactions as links between segment chips (images)."""
        return _view(self._expl, "links")(self._expl, **kw)

    def arcs(self, **kw):
        """The largest pair interactions as arcs over the text (text)."""
        return _view(self._expl, "arcs")(self._expl, **kw)

    def pair(self, i, j, **kw):
        """The pair card of players i and j: the 8 inputs behind the pair, as the model saw them."""
        return _view(self._expl, "pair")(self._expl, i, j, **kw)

    def triple(self, i, j, k, **kw):
        """The triple card of players i, j and k: the 16 inputs behind the triple."""
        return _view(self._expl, "triple")(self._expl, i, j, k, **kw)


# ---------------------------------------------------------------------- shared by the image and text views
class _MediaCanvas(_style.Canvas):
    """A style.Canvas whose inch frame is tied to the figure box (``fig.transFigure``) instead of the
    figure's dpi scale. ``savefig(bbox_inches="tight")`` shifts the figure box (transFigure) to the
    tight box but leaves ``dpi_scale_trans`` alone, so text and marks placed in inches from the dpi
    scale stayed where they were while the axes moved: the right-hand number column and the top legend
    were cropped. Through transFigure every artist moves with the box. Drawn without bbox_inches the
    result is the same as a style.Canvas."""

    def __init__(self, width: float, theme: Theme = "auto", *, scale=None):
        tr = optional_import("matplotlib.transforms", "plot")
        self._frac = tr.Affine2D()
        super().__init__(width, theme, scale=scale)
        self.transform = self._flip + self._frac + self.fig.transFigure

    def _set_height(self, h: float) -> None:
        super()._set_height(h)
        self._frac.clear().scale(1.0 / self.width, 1.0 / self.height)


def _canvas(width: float | None, t: str, compact: bool) -> _MediaCanvas:
    """The canvas of a media view: the default width with its own scale, or `width` at the fixed scale."""
    if width is None:
        return _MediaCanvas(_style.WIDTH, t, scale=_style.Scale(_style.WIDTH, compact=True) if compact else None)
    return _MediaCanvas(width, t, scale=dataclasses.replace(_style.Scale.fixed(), compact=bool(compact)))


def _keeps_layout(fn):
    """Decorator of the public media views: a view drawn into the caller's axes (ax=) never changes the
    layout engine of the caller's figure. style.style_axes gives a figure without one constrained layout
    (made for plt.subplots()), which on Axes placed with fig.add_axes makes savefig warn "There are no
    gridspecs with layoutgrids" and moves the caller's axes; the media views leave the figure as it is."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kw):
        saved = _style._ensure_layout
        _style._ensure_layout = _no_layout_change
        try:
            return fn(*args, **kw)
        finally:
            _style._ensure_layout = saved
    return wrapper


def _no_layout_change(ax) -> None:
    return None


def _user_named(expl) -> list[bool]:
    """Which players carry a name the user gave: ``media.player_params["named"]`` (units(..., names=)),
    or a name the library would not give (set with dataclasses.replace, as in files saved before the
    marker existed): for images any name but "segment N" and "rest"; for text a set of names that differs
    from the default names of the units (the rule language._align uses)."""
    media = expl.media
    names = [str(s) for s in expl.feature_names]
    params = media.player_params or {}
    if params.get("named"):
        return [True] * len(names)
    if media.modality == "image":
        return [not (re.fullmatch(r"segment \d+", s) or s == "rest") for s in names]
    unit = params.get("unit") or media.player_kind or "word"
    try:
        from .language import _names as _default_names
        default = list(_default_names(tuple(str(s) for s in media.player_labels),
                                      unit if unit in ("word", "sentence", "span") else "word"))
    except Exception:                   # pragma: no cover - labels the splitter cannot name: not named
        return [False] * len(names)
    named = default != names
    return [named] * len(names)


def _card_decimals(outputs: Sequence[float]) -> int | None:
    """The common decimals fmt_levels gives the cell outputs of a card, or None when it prints them by
    significant figures instead (mixed scales, or more than six decimals)."""
    from ._common import _LEVEL_MAX_DECIMALS, _LEVEL_PLAIN_BELOW, _level_decimals
    fin = [float(v) for v in outputs if math.isfinite(float(v))]
    if not fin:
        return None
    d = _level_decimals(fin, abs(max(fin) - min(fin)) if len(fin) > 1 else 0.0)
    if d is None or d > _LEVEL_MAX_DECIMALS or max(abs(x) for x in fin) >= _LEVEL_PLAIN_BELOW:
        return None
    return d


def _card_num(x: float, decimals: int | None) -> str:
    """An interaction or an index of a card, printed with the decimals of the card's cell outputs (from
    which it is computed) so that one figure prints one quantity alike, kept between 2 and 3 significant
    digits: fewer decimals when the cells' would give more than 3 significant digits (+15.6, not
    +15.62), more when they would give fewer than 2 (fmt_sig's rule). Signed; 0 prints '0'; when the
    cells are printed by significant figures (decimals None), fmt_sig with 3 digits."""
    from ._common import _ZERO_BELOW, _level_body
    x = float(x)
    if not math.isfinite(x) or abs(x) < _ZERO_BELOW:
        return fmt_sig(x, 2, signed=True)
    if decimals is None:
        return fmt_sig(x, 3, signed=True)
    r = float(f"{x:.2e}")                       # x at 3 significant digits gives its magnitude
    mag = math.floor(math.log10(abs(r)))
    dec = min(max(int(decimals), 1 - mag), 2 - mag)
    body = _level_body(abs(x), dec)
    if float(body.replace(",", "")) == 0.0:
        return "0"
    return ("−" if x < 0 else "+") + body


# ====================================================================== IMAGE VIEWS (image engineer)
# Views of an image explanation: image_plot (the composite), image_overlay, image_links,
# image_pair (the pair card), image_triple (the triple card). Private names of this section start with
# _img_ / _IMG_ (the text section has its own).
#
# The photo is content and is not themed: in both themes it is drawn with the light theme's direction
# colours, chips and outlines (the dark tokens are never laid over a bright photo), inside a hairline
# frame. Under the fills the photo is greyed and its lightness compressed into a light band, so that the
# fills read on dark and light photos alike and warm photo colours do not hide "pushes up". Pixel
# coordinates: x = column, y = row; pixel (r, c) is centred at (c, r).

_IMG_ALPHA_MAX = 0.6            # fill opacity of the largest |value|; linear in |value| (no square root)
_IMG_BASE_KEEP = 0.3            # share of the photo's colour kept in the base under the fills
_IMG_BASE_BAND = (0.52, 0.94)   # the base's grey levels are mapped into this band
_IMG_LINK_SHARE = 0.10          # links only for |index| of at least 10 % of the largest (and above rounding)
_IMG_LINKS_MAX = 8
_IMG_LINK_PX = (1.0, 7.0)       # link width for the smallest and largest drawn |index|, display px
_IMG_HALO_PX = 2.0              # surface halo on each side of links and outlines
_IMG_CHIP_MIN_PX = 17.0         # chip diameter at least, display px
_IMG_THUMB_PX = 46.0            # thumbnail height of a pair row, display px (compact: 34)
_IMG_THUMB_COMPACT_PX = 34.0
_IMG_THUMB_GAP_PX = 10.0
_IMG_GAP_PX = 18.0              # between image panels and between card cells
_IMG_PANEL_MAX_IN = 3.6         # tallest image panel of the composite
_IMG_SINGLE_MAX_IN = 5.0        # tallest panel of the overlay and links views
_IMG_CELL_MAX_IN = 2.4          # tallest cell of a card
_IMG_STACK_BELOW_IN = 2.2       # panels side by side narrower than this are stacked instead
_IMG_CELL_MIN_IN = 0.62         # card cells narrower than this wrap a row of cells onto two lines
_IMG_MIN_WIDTH = {"plot": 3.0, "overlay": 3.0, "links": 3.0, "pair": 3.0, "triple": 3.0}
_IMG_CONTOUR_MAX = 900          # outlines are traced on a label map of at most this many pixels a side
_IMG_UPSAMPLE_TO = 240          # and a smaller map is enlarged to about this many pixels a side first
_IMG_PHOTO = _style.TOKENS["light"]     # the tokens used on the photo, in both themes
_IMG_WHITE = "#FFFFFF"


# ---------------------------------------------------------------------- data of an image explanation
def _img_media(expl):
    m = getattr(expl, "media", None)
    if m is None or m.modality != "image":
        raise ValueError("this view needs an image explanation (expl.media.modality == 'image')")
    return m


def _img_rgb(media) -> np.ndarray:
    """The original image as float (H, W, 3) in [0, 1] (a grey image as three equal channels)."""
    a = np.asarray(media.input, dtype=np.float32)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    elif a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    return np.clip(a[:, :, :3], 0.0, 1.0)


def _img_base(rgb: np.ndarray) -> np.ndarray:
    """The photo under the fills: greyed (keeps _IMG_BASE_KEEP of its colour) and its levels mapped into
    _IMG_BASE_BAND, so that dark and light photos give the fills the same light ground."""
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    grey = _IMG_BASE_KEEP * rgb + (1.0 - _IMG_BASE_KEEP) * lum[:, :, None]
    lo, hi = _IMG_BASE_BAND
    return (lo + (hi - lo) * grey).astype(np.float32)


def _img_alphas(expl) -> tuple[np.ndarray, np.ndarray, float]:
    """(values as drawn: 0 below the rounding level, fill opacity per segment, largest |value| drawn)."""
    v = np.asarray(expl.values, dtype=np.float64)
    level = _plots._level(expl)
    shown = np.where(np.abs(v) < level, 0.0, v)
    vmax = float(np.max(np.abs(shown))) if shown.size else 0.0
    alpha = _IMG_ALPHA_MAX * np.abs(shown) / vmax if vmax > 0 else np.zeros_like(shown)
    return shown, alpha, vmax


def _img_fill(labels: np.ndarray, shown: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """RGBA (H, W, 4) float32: each segment in the direction colour of its value, at its opacity."""
    up, down = _style._rgb(_IMG_PHOTO.up), _style._rgb(_IMG_PHOTO.down)
    colours = np.array([up if s > 0 else down for s in shown], dtype=np.float32).reshape(-1, 3)
    rgba = np.empty(labels.shape + (4,), dtype=np.float32)
    rgba[:, :, :3] = colours[labels]
    rgba[:, :, 3] = np.asarray(alpha, dtype=np.float32)[labels]
    return rgba


def _img_chip_texts(expl) -> list[str]:
    """The number on each chip: N of a name 'segment N', "R" for the leftover player "rest" (named so in
    the table and the pair labels; a number there matched no name), else the position + 1."""
    out = []
    for i, nm in enumerate(expl.feature_names):
        m = re.fullmatch(r"segment (\d+)", str(nm))
        out.append(m.group(1) if m else ("R" if str(nm) == "rest" else str(i + 1)))
    return out


def _img_pair_label(expl, i: int, j: int) -> str:
    return f"{expl.feature_names[i]} × {expl.feature_names[j]}"


# ---------------------------------------------------------------------- outlines and drawing helpers
def _img_stride(shape: tuple[int, int], limit: int = _IMG_CONTOUR_MAX) -> int:
    return max(1, int(math.ceil(max(shape) / float(limit))))


def _img_contours(mask: np.ndarray, stride: int = 1) -> list[np.ndarray]:
    """Closed outlines of a boolean mask as (k, 2) arrays of (x, y) pixel coordinates (the 0.5 level of
    the mask, traced by contourpy on the mask sampled every `stride` pixels), kept inside the image."""
    contourpy = optional_import("contourpy", "plot")
    H, W = mask.shape
    m = np.asarray(mask, dtype=bool)[::stride, ::stride]
    if not m.any():
        return []
    # a small image is enlarged (each pixel u x u) first, so that the traced line follows the pixel edges
    # (the 0.5 level runs through pixel centres: half a pixel off, and cut corners, without it)
    u = max(1, int(math.ceil(_IMG_UPSAMPLE_TO / max(H, W)))) if stride == 1 else 1
    if u > 1:
        m = np.kron(m, np.ones((u, u), dtype=bool))
    z = np.pad(m.astype(np.float64), 1)
    lines = contourpy.contour_generator(z=z, line_type="Separate").lines(0.5)
    inset = 0.5 / u if u > 1 else 0.5           # lines on the image border stay just inside it
    out = []
    for ln in lines:
        xy = np.asarray(ln, dtype=np.float64) - 1.0
        xy = (xy + 0.5) / u - 0.5 if u > 1 else xy * stride
        xy[:, 0] = np.clip(xy[:, 0], -0.5 + inset, W - 0.5 - inset)
        xy[:, 1] = np.clip(xy[:, 1], -0.5 + inset, H - 0.5 - inset)
        out.append(xy)
    return out


def _img_panel(canvas, left: float, top: float, w: float, h: float, shape: tuple[int, int], *, view: str,
               key) -> Any:
    """An axes for an image of `shape` at an inch rectangle: pixel limits, no ticks, no grid, and a
    hairline frame in the theme's zero-line colour (the photo is not themed)."""
    patches = optional_import("matplotlib.patches", "plot")
    ax = canvas.axes(left, top, w, h)
    H, W = shape
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    fr = patches.Rectangle((0.0, 0.0), 1.0, 1.0, transform=ax.transAxes, fill=False,
                           edgecolor=canvas.tokens.zero, linewidth=canvas.scale.pt(1.0), zorder=10, clip_on=False)
    ax.add_patch(fr)
    _style._tag(fr, view, "rule", (*_style._as_tuple(key), "frame"))
    return ax


def _img_show(ax, arr: np.ndarray, *, w_in: float, view: str, role: str, key, z: float = 1.0,
              rgba: bool = False):
    """imshow of an image array with its pixel extent: nearest when the image is enlarged (crisp pixels),
    antialiased when it is reduced; the array is kept as given (tests read it back)."""
    H, W = arr.shape[:2]
    up = w_in * ax.figure.dpi / W >= 1.0
    kw = dict(extent=(-0.5, W - 0.5, H - 0.5, -0.5), aspect="auto", zorder=z,
              interpolation="nearest" if up else "antialiased")
    if rgba and not up:
        kw["interpolation_stage"] = "rgba"
    im = ax.imshow(arr, **kw)
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    return _style._tag(im, view, role, key)


def _img_lines(ax, paths: Sequence[np.ndarray], colour: str, width_px: float, sc, *, view: str, key,
               style: str = "solid", halo: bool = False, z: float = 5.0) -> list:
    """Outlines as one LineCollection (role 'rule'); with halo a surface stroke under them."""
    if not paths:
        return []
    mc = optional_import("matplotlib.collections", "plot")
    out = []
    if halo:
        h = mc.LineCollection(paths, colors=_IMG_WHITE, linewidths=sc.pt(width_px + 2 * _IMG_HALO_PX * 0.6),
                              zorder=z - 0.1, capstyle="round", joinstyle="round")
        ax.add_collection(h)
        out.append(_style._tag(h, view, "rule", (*_style._as_tuple(key), "halo")))
    kw = dict(colors=colour, linewidths=sc.pt(width_px), zorder=z, joinstyle="round")
    if style == "dashed":
        kw["linestyles"] = [(0, (3.0, 2.2))]
    lc = mc.LineCollection(paths, **kw)
    ax.add_collection(lc)
    out.append(_style._tag(lc, view, "rule", key))
    return out


def _img_boundaries(ax, labels: np.ndarray, sc, *, view: str) -> list:
    """Hairline boundaries of every segment in the surface colour of the photo."""
    stride = _img_stride(labels.shape)
    paths = [p for i in range(int(labels.max()) + 1) for p in _img_contours(labels == i, stride)]
    return _img_lines(ax, paths, _IMG_WHITE, 0.8, sc, view=view, key="boundaries", z=3.0)


# ---------------------------------------------------------------------- chips
def _img_chip_diameter(texts: Sequence[str], sc) -> float:
    """Chip diameter in inches: the widest number plus a margin, at least _IMG_CHIP_MIN_PX."""
    widest = max((_style.text_width(s, sc.size("small"), "semibold") for s in texts), default=0.0)
    return max(sc.inch(_IMG_CHIP_MIN_PX), widest + sc.inch(7.0))


def _img_chip_centres(labels: np.ndarray, anchors: np.ndarray | None, r: float,
                      order: Sequence[int]) -> np.ndarray:
    """(n, 2) chip centres (row, col): for each segment (in `order`, the largest |value| first) the pixel
    of the segment farthest from its border whose chip of radius `r` (pixels) lies inside the image and
    clears the chips placed before it; when none clears them, the one farthest from them. Without scipy
    the stored anchors are used."""
    H, W = labels.shape
    n = int(labels.max()) + 1
    try:
        import scipy.ndimage as ndi
    except ImportError:                               # pragma: no cover - scipy comes with scikit-image
        ndi = None
    boxes = ndi.find_objects(labels + 1, max_label=n) if ndi is not None else [None] * n
    out = np.zeros((n, 2), dtype=np.float64)
    placed: list[tuple[float, float]] = []
    lo_r, hi_r = r - 0.5, H - 0.5 - r
    lo_c, hi_c = r - 0.5, W - 0.5 - r
    for i in order:
        box = boxes[i]
        if box is not None:
            sub = np.pad(labels[box] == i, 1)
            dist = ndi.distance_transform_edt(sub)[1:-1, 1:-1]
            rr, cc = np.nonzero(dist > 0)
            d = dist[rr, cc]
            keep = np.argsort(-d, kind="stable")[:4000]
            cands = np.stack([rr[keep] + box[0].start, cc[keep] + box[1].start], axis=1).astype(np.float64)
        elif anchors is not None:
            cands = np.asarray(anchors[i:i + 1], dtype=np.float64)
        else:
            rr, cc = np.nonzero(labels == i)
            cands = np.array([[rr.mean(), cc.mean()]])
        inside = ((cands[:, 0] >= lo_r) & (cands[:, 0] <= hi_r) & (cands[:, 1] >= lo_c) & (cands[:, 1] <= hi_c))
        pool = cands[inside] if inside.any() else cands
        if placed:
            Pp = np.asarray(placed)
            sep = np.min(np.hypot(pool[:, :1] - Pp[None, :, 0], pool[:, 1:] - Pp[None, :, 1]), axis=1)
            ok = sep >= 2.0 * r * 1.08
            pick = pool[int(np.argmax(ok))] if ok.any() else pool[int(np.argmax(sep))]
        else:
            pick = pool[0]
        out[i] = pick
        placed.append((float(pick[0]), float(pick[1])))
    return out


def _img_draw_chips(ax, centres: np.ndarray, texts: Sequence[str], r: float, sc, *, view: str) -> list:
    """A surface disc with the number in ink per segment (the photo's light tokens); gids 'dot' (i) and
    'label' (i, 'chip')."""
    patches = optional_import("matplotlib.patches", "plot")
    out = []
    for i, ((row, col), s) in enumerate(zip(centres, texts)):
        disc = patches.Circle((col, row), r, facecolor=_IMG_PHOTO.surface, edgecolor=_IMG_PHOTO.ink2,
                              linewidth=sc.pt(0.7), zorder=7)
        ax.add_patch(disc)
        out.append(_style._tag(disc, view, "dot", i))
        t = ax.text(col, row, s, ha="center", va="center_baseline", fontsize=sc.size("small"),
                    fontweight=_style._weight("semibold"), color=_IMG_PHOTO.ink, fontfamily=_style.font_family(),
                    zorder=8, parse_math=False, clip_on=False)
        out.append(_style._tag(t, view, "label", (i, "chip")))
    return out


def _img_order(expl) -> list[int]:
    return [int(i) for i in np.argsort(-np.abs(np.asarray(expl.values, dtype=np.float64)), kind="stable")]


def _img_overlay_into(ax, expl, media, rgb: np.ndarray, w_in: float, sc, *, view: str = "overlay",
                      chips: bool = True) -> dict:
    """Draw the value overlay into an image axes `w_in` inches wide: the greyed base, the fills, the
    boundaries and the chips. Returns {'centres', 'radius', 'alpha', 'shown', 'vmax'}."""
    labels = np.asarray(media.players)
    H, W = labels.shape
    _img_show(ax, _img_base(rgb), w_in=w_in, view=view, role="key", key="base", z=1.0)
    shown, alpha, vmax = _img_alphas(expl)
    _img_show(ax, _img_fill(labels, shown, alpha), w_in=w_in, view=view, role="tile", key="fill", z=2.0, rgba=True)
    _img_boundaries(ax, labels, sc, view=view)
    out = {"alpha": alpha, "shown": shown, "vmax": vmax, "centres": None, "radius": 0.0}
    if chips:
        texts = _img_chip_texts(expl)
        r = 0.5 * _img_chip_diameter(texts, sc) * W / w_in
        anchors = media.arrays.get("anchors")
        centres = _img_chip_centres(labels, anchors, r, _img_order(expl))
        _img_draw_chips(ax, centres, texts, r, sc, view=view)
        out.update(centres=centres, radius=r)
    return out


def _img_key_entry(vmax: float, annotations: bool, g) -> _style.LegendEntry:
    """The overlay's colour key for the legend row: 'segment fill  lowers −v ▬▬▬ +v raises' (the colours
    at full opacity over the mid grey of the base)."""
    lo, hi = _IMG_BASE_BAND
    mid = _style._hex(np.full(3, lo + 0.5 * (hi - lo)))
    down = _style.mix(_IMG_PHOTO.down, mid, _IMG_ALPHA_MAX)
    up = _style.mix(_IMG_PHOTO.up, mid, _IMG_ALPHA_MAX)
    txt = fmt_sig(vmax, 2)
    return _style.LegendEntry(("scale", (down, mid, up), f"lowers  −{txt}", f"+{txt}  raises"), "segment fill",
                              g.get("values") if annotations else None)


_IMG_CHIP_KEY_MAX = 8            # at most this many named players in the chip key of the legend row


def _img_chip_key(expl, players: Sequence[int] | None = None) -> tuple[list, list[str]]:
    """The legend entries that key the chip numbers of the named players a figure discusses ('5 left
    cat', '8 right cat'; players None: every segment), in reading order, at most _IMG_CHIP_KEY_MAX; and
    the names of the named players left out (the notes list them)."""
    named = _user_named(expl)
    chips = _img_chip_texts(expl)
    names = expl.feature_names
    who = sorted({int(p) for p in (range(len(names)) if players is None else players) if named[int(p)]})
    entries = [_style.LegendEntry(("chip", chips[p]), str(names[p])) for p in who[:_IMG_CHIP_KEY_MAX]]
    return entries, [f"{chips[p]} = {names[p]}" for p in who[_IMG_CHIP_KEY_MAX:]]


def _img_link_label(expl, i: int, j: int, chips: Sequence[str]) -> str:
    """A link's label in the list: each player by its user-given name, else by its chip number."""
    return " × ".join(_img_player_words(expl, chips, [i, j]))


def _img_player_words(expl, chips: Sequence[str], players: Sequence[int]) -> list[str]:
    """How the image figures name players in small places (card cells, link list): the user's name of a
    named player, else its chip number."""
    named = _user_named(expl)
    return [str(expl.feature_names[p]) if named[p] else chips[p] for p in players]


# ---------------------------------------------------------------------- shared view plumbing
def _img_check(width, view: str, ax, compact) -> tuple[float | None, bool]:
    if width is not None and ax is None:
        if isinstance(width, (bool, np.bool_)) or not isinstance(width, (int, float, np.integer, np.floating)):
            raise TypeError(f"width is the figure width in inches (a number), not {type(width).__name__}")
        least = _IMG_MIN_WIDTH[view]
        if math.isfinite(float(width)) and 0 < float(width) < least - 1e-9:
            raise ValueError(f"width={float(width):g} in is too narrow for the image {view} view: the smallest "
                             f"supported width is {least:g} in; pass width>={least:g}")
    width = _style.check_width(width, "plot", ax)
    return width, _style._check_compact(compact, ax)


def _img_canvas(width: float | None, t: str, compact: bool):
    return _canvas(width, t, compact)


def _img_header(canvas, title: str | None, subtitle: str, entries: list, view: str) -> float:
    sc = canvas.scale
    x0, cw = canvas.margin, canvas.content_width
    y = canvas.margin
    if title is not None:
        y = _style.title_block(canvas, x0, y, cw, title, subtitle, view=view)
        y += sc.space(_plots._PX["after_title"])
    if entries:
        y = _style.legend_row(canvas, x0, y, cw, entries, view=view)
        y += sc.space(_style._SPACE_PX["after_legend"])
    return y


def _img_finish(expl, fig, view: str, title: str, subtitle: str, *, draw_title: bool, notes: bool, show: bool,
                shows: str | None = None, extras: Sequence[str] = (), truncated: Sequence = ()):
    extras = [_plots._cap(e.rstrip(".")) + "." for e in extras if e]
    text = _notes.local_notes(expl, view, truncated=list(truncated), shows=shows, extras=extras,
                              title=None if draw_title else _notes.header_line(title, subtitle))
    _notes.emit(fig, text, notes)
    return _style.finish(fig, show=show)


def _img_headline(expl, media) -> tuple[str, str]:
    vn, v0 = _plots._levels(expl)
    kind = media.player_kind or "segment"
    title = f"{_plots._cap(media.output)} {vn}, against {v0} with every {kind} absent"
    diff = _fmt_difference([expl.prediction, expl.baseline], expl.difference)
    sub = (f"How each {kind} moves {with_article(media.output)} away from every {kind} absent ({diff} in all); "
           f"{media.removal_text()}")
    return title, sub


def _img_value_words(expl, k: int = 6) -> str:
    shown, _, _ = _img_alphas(expl)
    order = _img_order(expl)
    names = expl.feature_names
    top = [f"{names[i]} {fmt_sig(shown[i], 2, signed=True)}" for i in order[:k]]
    rest = order[k:]
    tail = ""
    if rest:
        tail = f"; {len(rest)} other {'segment' if len(rest) == 1 else 'segments'} sum " \
               f"{fmt_sig(_plots._z(float(np.sum(np.asarray(expl.values)[rest])), _plots._level(expl)), 2, signed=True)}"
    return "Largest contributions: " + ", ".join(top) + tail


def _img_pairs_words(expl, top: int = 3) -> str | None:
    if not _plots._ledger_available(expl) or _plots._pairs_negligible(expl)[0]:
        return None
    rows, _ = _plots._pair_items(expl, top, 1.0)
    parts = [f"{_img_pair_label(expl, r['i'], r['j'])}: absent {fmt_sig(r['absent'], 2, signed=True)}, present "
             f"{fmt_sig(r['present'], 2, signed=True)}, index {fmt_sig(r['index'], 2, signed=True)}" for r in rows]
    return "Largest pairs: " + "; ".join(parts)


def _img_layout_two(cw: float, shape: tuple[int, int], sc, max_h: float) -> tuple[float, float, bool]:
    """(panel width, panel height, stacked) of two image panels in `cw` inches."""
    H, W = shape
    gap = sc.inch(_IMG_GAP_PX)
    pw = 0.5 * (cw - gap)
    # stacked when the panels side by side get too narrow; a tall image stays side by side (stacking two
    # tall panels would make a figure taller than a page, and they are narrow anyway)
    stacked = pw < _IMG_STACK_BELOW_IN and H <= 1.2 * W
    if stacked:
        pw = cw
    ph = pw * H / W
    if ph > max_h:
        ph = max_h
        pw = ph * W / H
    return pw, ph, stacked


def _img_single(cw: float, shape: tuple[int, int], max_h: float) -> tuple[float, float]:
    H, W = shape
    pw = cw
    ph = pw * H / W
    if ph > max_h:
        ph = max_h
        pw = ph * W / H
    return pw, ph


# ---------------------------------------------------------------------- rows with thumbnails (pairs, triples)
def _img_thumb(canvas, left: float, top: float, w: float, h: float, rgb: np.ndarray, base: np.ndarray,
               labels: np.ndarray, members: Sequence[int], contours: dict, sc, *, view: str, key) -> Any:
    """A thumbnail: the greyed photo with the members in their own colours, each outlined in ink over a
    surface halo (a heavier line for a small segment)."""
    ax = _img_panel(canvas, left, top, w, h, labels.shape, view=view, key=key)
    on = np.isin(labels, list(members))
    _img_show(ax, np.where(on[:, :, None], rgb, base), w_in=w, view=view, role="tile", key=key)
    for p in members:
        frac = float(np.mean(labels == p))
        _img_lines(ax, contours[p], _IMG_PHOTO.ink, 1.6 if frac < 0.01 else 1.1, sc, view=view,
                   key=(*_style._as_tuple(key), p), halo=True)
    return ax


def _img_thumb_size(sc, shape: tuple[int, int], th_px: float | None = None) -> tuple[float, float, float]:
    """(thumbnail width, height in inches, row pitch in px) of the rows with thumbnails."""
    H, W = shape
    if th_px is None:
        th_px = _IMG_THUMB_COMPACT_PX if sc.compact else _IMG_THUMB_PX
    th = sc.inch(th_px)
    tw = th * W / H
    if tw > 2.2 * th:
        tw = 2.2 * th
        th = tw * H / W
    return max(tw, sc.inch(12)), th, max(sc.row("pair"), th_px + (6 if sc.compact else 8))


_IMG_NARROW_THUMB_PX = 30.0     # a figure too narrow for a thumbnail beside its label: the label goes under it


def _img_rows_blocks(canvas, y: float, blocks: list, media, rgb) -> tuple[float, list]:
    """Draw sections of dumbbell rows (plots._Section of kind 'pairs'; `blocks` = [(sec, members, short
    labels)]) whose rows each start with a thumbnail of the photo with the row's segments outlined. All
    sections share the label column (so their plots are aligned) and one x scale when their extents are
    comparable (plots._scale_groups); each has its heading, legend row, number columns and axis title.
    Labels that do not fit next to a thumbnail become the chip numbers. Returns (y below, shortened)."""
    sc, t = canvas.scale, canvas.tokens
    x0, cw = canvas.margin, canvas.content_width
    labels = np.asarray(media.players)
    tw, th, pitch = _img_thumb_size(sc, labels.shape)
    lgap = sc.inch(_style.MARK_PX["label_gap"])
    tgap = sc.inch(_IMG_THUMB_GAP_PX)
    secs = [b[0] for b in blocks]

    def room(sec) -> float:
        return cw - tw - tgap - lgap - _plots._cols_width(sec, sc) - _plots._PLOT_MIN_IN
    for sec in secs:
        sec.pitch = pitch
        if room(sec) < _plots._INLINE_MIN_IN:
            sec.col_gap = _plots._COL_GAP_MIN_PX
    if len(secs) > 1:
        _img_equal_columns(secs, sc)
    budget = min([room(s) for s in secs] + [_style.label_budget(canvas.width) - tw - tgap])
    narrow = False
    if budget < _plots._INLINE_MIN_IN:          # too narrow for the names: the chip numbers
        for sec, _, short in blocks:
            sec.labels = short
        need = max(_plots._label_col(dataclasses.replace(s, fitted=list(s.labels)), sc) for s in secs)
        if min(room(s) for s in secs) < need:
            # not even the numbers beside a thumbnail: a smaller thumbnail with 'a × b' on one line under it
            narrow = True
            tw, th, _ = _img_thumb_size(sc, labels.shape, _IMG_NARROW_THUMB_PX)
            pitch = _IMG_NARROW_THUMB_PX + 3.0 + 1.25 * _style.TYPE_PX["label"] + 7.0
            for sec, _, short in blocks:
                sec.labels = [(f"{a[0]} × {b[0]}", None) for a, b in short]
                sec.pair_labels = False
                sec.pitch = pitch
                sec.col_gap = _plots._COL_GAP_MIN_PX
        if len(secs) > 1:
            _img_equal_columns(secs, sc)
        budget = max(min(room(s) for s in secs), sc.inch(30))
        if narrow:                  # the one-line numbers are short: keep them whole when they fit under a thumbnail
            budget = max(budget, tw, *(_style.label_width(sc, lab[0]) for s in secs for lab in s.labels))
    shortened: list = []
    for sec in secs:
        shortened += _plots._fit(sec, budget, sc)
    label_w = max(_plots._label_col(sec, sc, extra=False) for sec in secs)
    label_col = max(tw, label_w) if narrow else tw + tgap + label_w
    for sec in secs:            # an 'other pairs' label wider than the column starts at the margin instead
        if sec.extra_row and _style.label_width(sc, sec.extra_row[0]) > label_col:
            sec.spill = label_col + lgap
    ax_left = x0 + label_col + lgap
    ax_w = canvas.width - canvas.margin - ax_left
    # the pair and triple blocks draw the same marks (others absent, present, index), so they share one
    # x scale whatever their extents: same limits, same ticks, panels of one width (equal number columns)
    groups = [0] * len(secs)
    lims, refs = {}, {}
    for g in dict.fromkeys(groups):
        members_ = [s for s, gg in zip(secs, groups) if gg == g]
        lims[g] = _plots._shared_xlim(members_, ax_w, sc)
        spans = [_plots._panel_width(s, lims[g], ax_w, sc, len(members_)) / ax_w for s in members_]
        refs[g] = _plots._ref_ticks(lims[g], ax_w, sc, spans)
    base = _img_base(rgb)
    stride = _img_stride(labels.shape, 240)
    every = {q for _, mem, _ in blocks for m in mem for q in m}
    contours = {p: _img_contours(labels == p, stride) for p in every}
    for s, (sec, members, _) in enumerate(blocks):
        if s:
            y += sc.space(_style._SPACE_PX["section"])
        y = _style.title_block(canvas, x0, y, cw, sec.heading, view=sec.view, title_role="section")
        y += sc.space(_plots._PX["section_legend"])
        y = _style.legend_row(canvas, x0, y, cw, _plots._header_entries(sec, t), view=sec.view)
        y += sc.space(_plots._PX["above_columns"] + 6)
        lim = lims[groups[s]]
        ref, step = refs[groups[s]]
        w = _plots._panel_width(sec, lim, ax_w, sc, groups.count(groups[s]))
        h_px = sec.rows * sec.pitch
        a, b = lim
        P = canvas.panel(ax_left, y, w, sc.inch(h_px), xlim=(a, a + (b - a) * w / ax_w), ylim=(h_px, 0.0))
        _plots._apply_ticks(P, ref, step, sec.zero, sec.view)
        centres = [(k + 0.5) * sec.pitch for k in range(sec.rows)]
        sec.draw(P, centres[:sec.n])
        rows = _plots._draw_labels(P, sec, centres)
        th_px = th / sc.inch(1)
        for k, mem in enumerate(members):
            yc = y + sc.inch(centres[k])
            if narrow:                  # thumbnail above, label under it, both right-aligned at the label edge
                top_px = centres[k] - 0.5 * sec.pitch + 3.5
                for a in rows[k]:
                    if (a.get_gid() or "").find("/label/") >= 0:
                        a.xy = (a.xy[0], top_px + th_px + 3.0 + 0.625 * _style.TYPE_PX["label"])
                _img_thumb(canvas, ax_left - lgap - tw, y + sc.inch(top_px), tw, th, rgb, base, labels, mem,
                           contours, sc, view=sec.view, key=(*mem, "thumb"))
            else:
                _img_thumb(canvas, x0, yc - 0.5 * th, tw, th, rgb, base, labels, mem, contours, sc,
                           view=sec.view, key=(*mem, "thumb"))
        _style.axis_title(P, sec.axis, view=sec.view)
        y += sc.inch(h_px) + _style.axis_space(sc)
    return y, shortened


def _img_equal_columns(secs, sc) -> None:
    """Give the number columns of every section the same total width (the narrower ones get a wider
    gap between their columns), so that panels sharing one scale are equally wide and their columns end
    at one right edge."""
    tot = [_plots._cols_width(s, sc) for s in secs]
    target = max(tot)
    for s, w in zip(secs, tot):
        if s.columns and w < target - 1e-9:
            s.col_gap += (target - w) / sc.inch(1.0) / len(s.columns)


def _img_pairs_section(expl, top: int, share: float, annotations: bool):
    sec = _plots._pairs_section(expl, top, share, annotations, view="plot")
    rows, _ = _plots._pair_items(expl, top, share)
    chips = _img_chip_texts(expl)
    members = [(r["i"], r["j"]) for r in rows]
    short = [((chips[i], None), (chips[j], None)) for i, j in members]
    return sec, members, short


def _img_triple_rows(expl, top: int) -> tuple[list[dict], dict, str, int]:
    """The largest triples (higher.interactions(order=3)): rows with players, absent, present, index;
    their guarantee labels, how they were chosen, the evaluations added."""
    from . import higher
    before = 0 if expl._extra_coalitions is None else len(expl._extra_coalitions)
    res = higher.interactions(expl, order=3, top=top)
    after = 0 if expl._extra_coalitions is None else len(expl._extra_coalitions)
    if isinstance(res, list):
        rows = [dict(players=tuple(r["players"]), absent=r["absent"], present=r["present"], index=r["index"])
                for r in res]
        labels = dict(res[0]["guarantees"]) if res else {}
        how = ""
    else:
        rows = [dict(players=tuple(int(p) for p in pl), absent=float(a), present=float(pr),
                     index=None if not np.isfinite(ix) else float(ix))
                for pl, a, pr, ix in zip(res["players"], res["absent"], res["present"], res["index"])]
        labels = dict(res.attrs.get("guarantees", {}))
        how = str(res.attrs.get("groups", ""))
    return rows, labels, how, after - before


def _img_triples_section(expl, top: int, annotations: bool):
    rows, labels, how, extra = _img_triple_rows(expl, top)
    level = _plots._pair_level(expl)
    names = expl.feature_names
    chips = _img_chip_texts(expl)
    for r in rows:
        for k in ("absent", "present", "index"):
            if r[k] is not None:
                r[k] = _plots._z(r[k], level)
    # a triple whose numbers are all at the rounding level is not drawn (the notes say how many)
    rows = [r for r in rows if any(r[k] for k in ("absent", "present", "index") if r[k] is not None)]
    legend = [_style.LegendEntry("open", "others absent", labels.get("absent") if annotations else None),
              _style.LegendEntry("filled", "others present", labels.get("present") if annotations else None)]
    has_index = any(r["index"] is not None for r in rows)
    if has_index:
        legend.append(_style.LegendEntry("index", "triple index", labels.get("index") if annotations else None))
    cols, weights, inks, roles = [], [], [], []
    for head, key, wt, ink in (("absent", "absent", "normal", "ink2"), ("present", "present", "normal", "ink2"),
                               ("index", "index", "semibold", "ink")):
        if all(r[key] is None for r in rows):
            continue
        cols.append((head, [fmt_sig(r[key], 2, signed=True) for r in rows]))
        weights.append(wt)
        inks.append(ink)
        roles.append(key)
    keys = [r["players"] for r in rows]
    points = [0.0] + [r[k] for r in rows for k in ("absent", "present", "index") if r[k] is not None]

    def draw(P, centres):
        for r, yc in zip(rows, centres):
            _style.dumbbell(P, yc, r["absent"], r["present"], r["index"], view="triples", key=r["players"])
        return []

    labs = [((names[a], None), (f"{names[b]} × {names[c]}", None)) for a, b, c in keys]
    short = [((chips[a], None), (f"{chips[b]} × {chips[c]}", None)) for a, b, c in keys]
    sec = _plots._Section(view="triples", kind="pairs", n=len(rows), pitch=_style.ROW_PX["pair"], labels=labs,
                          muted=[False] * len(rows), legend=legend,
                          axis=f"Three-way effect on {with_article(_plots._short(expl))}", points=points, columns=cols,
                          col_weights=weights, col_inks=inks, col_roles=roles, col_keys=keys,
                          heading="Largest three-way interactions", pair_labels=True, draw=draw, row_keys=keys,
                          pitch_kind="pair")
    return sec, keys, short, rows, how, extra


# ---------------------------------------------------------------------- the composite
@_keeps_layout
def image_plot(expl, *, top: int = 8, share: float = 0.9, triples: bool = False, top_triples: int = 5, ax=None,
               width: float | None = None, compact: bool = False, title: bool = True, theme: Theme = "auto",
               show: bool = False, annotations: bool = False, notes: bool = True):
    """The default figure of an image explanation (``expl.plot()``).

    The image beside its value overlay, then "Largest pair interactions": one dumbbell row per pair
    (others absent, others present, pair index) that starts with a thumbnail of the image with the
    two segments outlined, and the three numbers in columns. In the overlay the image is greyed and
    lightened; each segment is filled in the direction colour of its contribution (warm raises the
    output, cool lowers it) with an opacity proportional to its size (0.6 for the largest), and a
    numbered chip names it. ``triples=True`` adds the largest three-way interactions.

    Parameters
    ----------
    expl : Explanation
        An image explanation (``expl.media.modality == "image"``).
    top : int, default 8
        Most pair rows.
    share : float, default 0.9
        The fewest pairs whose absolute indices reach this share of the total (at most ``top``).
    triples : bool, default False
        Also draw the largest three-way interactions (``expl.interactions(order=3)``). Without all
        coalitions this evaluates the missing coalitions of the candidate triples with the game kept
        for the session (said in the notes), or raises ValueError when no game is kept.
    top_triples : int, default 5
        Most triple rows.
    ax : sequence of two Axes or None, default None
        Draw the image and the overlay into these Axes of your figure (the pair rows are then not
        drawn; the notes say so); None composes a figure.
    width : float or None, default None
        Figure width in inches (6.5 for a page, 3.3 for a column; at least 3); type keeps its size.
    compact : bool, default False
        Lower rows and smaller thumbnails, for a paper.
    title : bool, default True
        Draw the title and subtitle (False: the notes keep them).
    theme : {"auto", "light", "dark"}, default "auto"
        Colour theme of the figure; the photo itself is not themed.
    show : bool, default False
        Also show the figure with ``plt.show()``.
    annotations : bool, default False
        Also draw the guarantee words, the short text and the verdict.
    notes : bool, default True
        Print the notes once (also ``fig.notes``); False prints nothing.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        Not an image explanation; ``width`` below 3 in; ``ax`` not two Axes; ``triples=True``
        without all coalitions and without the game.
    OptionalDependencyError
        matplotlib is not installed (an ``ImportError``).

    Notes
    -----
    No model call, except with ``triples=True`` and a rule that did not evaluate the coalitions the
    triples need (two per triple, in one call of the kept game, counted in the notes and the echo).

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np, shapcub
    >>> img = np.random.default_rng(0).random((24, 32, 3))
    >>> P = shapcub.image.players(img, method="grid", k=(2, 2))
    >>> def model(batch):                     # how bright the left half is
    ...     return batch[:, :, :16].mean(axis=(1, 2, 3))
    >>> expl = shapcub.explain_image(model, img, P, removal="grey")
    >>> fig = expl.plot(notes=False)
    >>> type(fig).__name__
    'Figure'
    """
    media = _img_media(expl)
    width, compact = _img_check(width, "plot", ax, compact)
    draw_title = bool(title)
    rgb = _img_rgb(media)
    labels = np.asarray(media.players)
    head, sub = _img_headline(expl, media)
    t = _style.resolve_theme(theme)
    extras: list[str] = [_img_value_words(expl)]
    shortened: list = []
    with_pairs = _plots._ledger_available(expl) and not _plots._pairs_negligible(expl)[0]
    tri = None
    if triples:
        tri = _img_triples_section(expl, int(top_triples), annotations)
    with _style.rc(t):
        if ax is not None:
            axes = list(ax) if isinstance(ax, (list, tuple, np.ndarray)) else [ax]
            if len(axes) != 2:
                raise ValueError("with ax=, pass a sequence of two Axes: the image and the overlay")
            fig = _img_into_axes(axes, expl, media, rgb, head if draw_title else None, t)
            extras.append("The pair rows are not drawn into given axes; draw the figure without ax= for them, "
                          "or expl.plot.ledger(ax=...)")
        else:
            canvas = _img_canvas(width, t, compact)
            sc = canvas.scale
            shown, alpha, vmax = _img_alphas(expl)
            entries = [_img_key_entry(vmax, annotations, expl.guarantees)] if vmax > 0 else []
            keyed, left_out = _img_chip_key(expl)
            entries += keyed
            if left_out:
                extras.append("Chip numbers of the other named segments: " + ", ".join(left_out))
            y = _img_header(canvas, head if draw_title else None, sub, entries, "plot")
            x0, cw = canvas.margin, canvas.content_width
            tall = labels.shape[0] > 1.5 * labels.shape[1]       # a tall image may use more height
            pw, ph, stacked = _img_layout_two(cw, labels.shape, sc, _IMG_SINGLE_MAX_IN if tall else _IMG_PANEL_MAX_IN)
            gap = sc.inch(_IMG_GAP_PX)
            spots = [(x0, y), (x0, y + ph + canvas.line("tick") + gap)] if stacked else \
                [(x0, y), (x0 + pw + gap, y)]
            for (px, py), heading, key in zip(spots, ("Image", "Each segment's contribution"), ("original", "overlay")):
                canvas.text(px, py, heading, "tick", ink="ink2", view="plot", gid_role="label", key=(key, "heading"))
                axp = _img_panel(canvas, px, py + canvas.line("tick"), pw, ph, labels.shape, view="plot", key=key)
                if key == "original":
                    _img_show(axp, rgb, w_in=pw, view="plot", role="key", key="original")
                else:
                    _img_overlay_into(axp, expl, media, rgb, pw, sc)
            y = spots[-1][1] + canvas.line("tick") + ph
            blocks = []
            if with_pairs:
                blocks.append(_img_pairs_section(expl, top, share, annotations))
            if tri is not None and tri[0].n:
                blocks.append(tri[:3])
            if blocks:
                y += sc.space(_style._SPACE_PX["section"])
                y, shortened = _img_rows_blocks(canvas, y, blocks, media, rgb)
            if annotations:
                y = _plots._annotate(canvas, x0, y, cw, expl)
            fig = canvas.close(y)
    if with_pairs:
        words = _img_pairs_words(expl)
        if words:
            extras.append(words)
        others = _plots._pair_items(expl, top, share)[1]
        if others and ax is None:
            extras.append(_plots._others_line(others))
    elif _plots._ledger_available(expl):
        extras.append(_plots._no_pairs_line(expl))
    if tri is not None:
        sec, keys, short, rows, how, extra = tri
        if rows:
            extras.append("Largest three-way interactions (others absent, present, index): " + "; ".join(
                f"{' × '.join(expl.feature_names[p] for p in r['players'])} {fmt_sig(r['absent'], 2, signed=True)}, "
                f"{fmt_sig(r['present'], 2, signed=True)}, "
                + ("no index" if r["index"] is None else fmt_sig(r["index"], 2, signed=True)) for r in rows[:3])
                + (f" ({how})" if how else ""))
        else:
            extras.append("No three-way interaction above the rounding level" + (f" ({how})" if how else ""))
        if extra:
            extras.append(f"{extra} more coalitions were evaluated for the triples (counted in the echo)")
    shows = ("the image beside each segment's contribution drawn on it (direction colour, opacity by size, "
             "numbered chips)" + (", then the largest pair interactions with a thumbnail per pair"
                                  if with_pairs and ax is None else "")
             + (" and the largest three-way interactions" if tri is not None and ax is None else ""))
    return _img_finish(expl, fig, "plot", head, sub, draw_title=draw_title, notes=notes, show=show, shows=shows,
                       extras=extras, truncated=shortened)


def _img_into_axes(axes, expl, media, rgb, title: str | None, t: str):
    """The image and the overlay drawn into two Axes of the caller's figure (a section-size title over
    the overlay's axes when given)."""
    fig = axes[0].figure
    sc = _style.Scale.of(fig)
    labels = np.asarray(media.players)
    H, W = labels.shape
    for k, a in enumerate(axes):
        _style.style_axes(a, t, sc)
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        a.set_aspect("equal")
        a.set_xlim(-0.5, W - 0.5)
        a.set_ylim(H - 0.5, -0.5)
    if fig.get_layout_engine() is not None:
        fig.draw_without_rendering()
    w0 = axes[0].get_position().width * fig.get_figwidth()
    _img_show(axes[0], rgb, w_in=w0, view="plot", role="key", key="original")
    w1 = axes[1].get_position().width * fig.get_figwidth()
    _img_overlay_into(axes[1], expl, media, rgb, w1, sc)
    if title is not None:
        P = _style.Panel(axes[0], t, sc)
        P.annotate(title, (0.0, 1.0), xycoords="axes fraction", offset=(0.0, 8.0), role="section", ink="ink",
                   weight="bold", ha="left", va="bottom", view="plot", gid_role="title", key=0)
    return fig


# ---------------------------------------------------------------------- overlay
@_keeps_layout
def image_overlay(expl, *, ax=None, width: float | None = None, compact: bool = False, title: bool = True,
                  theme: Theme = "auto", show: bool = False, annotations: bool = False, notes: bool = True):
    """The value overlay of an image explanation (``expl.plot.overlay()``).

    The image, greyed and lightened, with each segment filled in the direction colour of its
    contribution (warm raises the output, cool lowers it) at an opacity proportional to its size
    (0.6 for the largest; none below the rounding level), hairline boundaries and a numbered chip
    per segment placed where the segment is widest. The legend row keys the colours with the range.

    Parameters
    ----------
    expl : Explanation
        An image explanation (``expl.media.modality == "image"``).
    ax : Axes or None, default None
        Draw into this Axes of your figure; None composes a figure.
    width, compact, title, theme, show, annotations, notes
        As for :func:`image_plot`.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        Not an image explanation, or ``width`` below 3 in.

    Notes
    -----
    No model call.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np, shapcub
    >>> img = np.random.default_rng(0).random((24, 32, 3))
    >>> P = shapcub.image.players(img, method="grid", k=(2, 2))
    >>> def model(batch):
    ...     return batch[:, :, :16].mean(axis=(1, 2, 3))
    >>> expl = shapcub.explain_image(model, img, P, removal="grey")
    >>> type(expl.plot.overlay(notes=False)).__name__
    'Figure'
    """
    media = _img_media(expl)
    width, compact = _img_check(width, "overlay", ax, compact)
    draw_title = bool(title)
    rgb = _img_rgb(media)
    labels = np.asarray(media.players)
    t = _style.resolve_theme(theme)
    shown, alpha, vmax = _img_alphas(expl)
    order = _img_order(expl)
    big = expl.feature_names[order[0]]
    head = (f"Largest contribution: {big}, {fmt_sig(shown[order[0]], 2, signed=True)}" if vmax > 0
            else "No segment's contribution is above the rounding level")
    sub = (f"Each segment's contribution to {with_article(media.output)}, away from every segment absent; "
           f"{media.removal_text()}")
    left_out: list[str] = []
    with _style.rc(t):
        if ax is not None:
            sc = _style.Scale.of(ax.figure)
            _style.style_axes(ax, t, sc)
            H, W = labels.shape
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_aspect("equal")
            ax.set_xlim(-0.5, W - 0.5)
            ax.set_ylim(H - 0.5, -0.5)
            if ax.figure.get_layout_engine() is not None:
                ax.figure.draw_without_rendering()
            _img_overlay_into(ax, expl, media, rgb, ax.get_position().width * ax.figure.get_figwidth(), sc)
            fig = ax.figure
        else:
            canvas = _img_canvas(width, t, compact)
            sc = canvas.scale
            entries = [_img_key_entry(vmax, annotations, expl.guarantees)] if vmax > 0 else []
            keyed, left_out = _img_chip_key(expl)
            entries += keyed
            y = _img_header(canvas, head if draw_title else None, sub, entries, "overlay")
            pw, ph = _img_single(canvas.content_width, labels.shape, _IMG_SINGLE_MAX_IN)
            axp = _img_panel(canvas, canvas.margin, y, pw, ph, labels.shape, view="overlay", key="panel")
            _img_overlay_into(axp, expl, media, rgb, pw, sc)
            y += ph
            if annotations:
                y = _plots._annotate(canvas, canvas.margin, y, canvas.content_width, expl)
            fig = canvas.close(y)
    extras = [_img_value_words(expl)]
    if ax is None and left_out:
        extras.append("Chip numbers of the other named segments: " + ", ".join(left_out))
    return _img_finish(expl, fig, "overlay", head, sub, draw_title=draw_title, notes=notes, show=show,
                       extras=extras)


# ---------------------------------------------------------------------- links
def _img_link_rows(expl) -> list[tuple[int, int, float]]:
    """(i, j, index) of the pairs drawn as links: |index| above the pair rounding level and at least
    _IMG_LINK_SHARE of the largest, largest first, at most _IMG_LINKS_MAX."""
    if expl.pair_index is None or len(expl.feature_names) < 2:
        return []
    n = len(expl.feature_names)
    iu, ju = np.triu_indices(n, 1)
    idx = np.asarray(expl.pair_index, dtype=np.float64)[iu, ju]
    level = _plots._pair_level(expl)
    big = float(np.max(np.abs(idx))) if idx.size else 0.0
    keep = (np.abs(idx) >= level) & (np.abs(idx) >= _IMG_LINK_SHARE * big) & (big > 0)
    order = [k for k in np.argsort(-np.abs(idx), kind="stable") if keep[k]][:_IMG_LINKS_MAX]
    return [(int(iu[k]), int(ju[k]), float(idx[k])) for k in order]


def _img_dist_to_path(pts: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Distance of each point (m, 2) to a polyline (k, 2)."""
    a, b = path[:-1], path[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(axis=1), 1e-12)
    ap = pts[:, None, :] - a[None]
    s = np.clip((ap * ab[None]).sum(axis=2) / L2[None], 0.0, 1.0)
    proj = a[None] + s[:, :, None] * ab[None]
    return np.sqrt(((pts[:, None, :] - proj) ** 2).sum(axis=2)).min(axis=1)


def _img_route(p: np.ndarray, q: np.ndarray, others: np.ndarray, clear: float,
               bounds: tuple[float, float, float, float]) -> np.ndarray:
    """A link from p to q (x, y) that keeps `clear` away from the other chips: straight when it can, else
    the gentlest quadratic curve (bending either way) that does; when none does, the one that passes
    farthest from them. The curve stays inside `bounds` (x0, x1, y0, y1)."""
    straight = np.stack([p, q])
    if not len(others) or _img_dist_to_path(others, straight).min() >= clear:
        return straight
    d = q - p
    L = float(np.hypot(*d)) or 1.0
    nrm = np.array([-d[1], d[0]]) / L
    s = np.linspace(0.0, 1.0, 48)[:, None]
    best, best_d = straight, _img_dist_to_path(others, straight).min()
    for tt in (0.15, -0.15, 0.28, -0.28, 0.42, -0.42, 0.6, -0.6):
        c = 0.5 * (p + q) + nrm * tt * L
        curve = (1 - s) ** 2 * p + 2 * (1 - s) * s * c + s ** 2 * q
        x0, x1, y0, y1 = bounds
        if (curve[:, 0].min() < x0 or curve[:, 0].max() > x1 or curve[:, 1].min() < y0 or curve[:, 1].max() > y1):
            continue
        dmin = _img_dist_to_path(others, curve).min()
        if dmin >= clear:
            return curve
        if dmin > best_d:
            best, best_d = curve, dmin
    return best


@_keeps_layout
def image_links(expl, *, ax=None, width: float | None = None, compact: bool = False, title: bool = True,
                theme: Theme = "auto", show: bool = False, annotations: bool = False, notes: bool = True):
    """The largest pair interactions as links between the segments (``expl.plot.links()``).

    Over the greyed image with the segment chips, each pair whose index is above the rounding level
    and at least 10 % of the largest (at most 8 pairs) is a link between the two chips: its width
    grows with |pair index| (1 to 7 px), its colour is the direction (warm: the pair raises the
    output together). A link that would pass over a chip it does not join bends around it. The
    list beside the image gives each link's pair index.

    Parameters
    ----------
    expl : Explanation
        An image explanation (``expl.media.modality == "image"``).
    ax : Axes or None, default None
        Draw into this Axes of your figure (the list is then only in the notes).
    width, compact, title, theme, show, annotations, notes
        As for :func:`image_plot`.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        Not an image explanation, no pair tables, or ``width`` below 3 in.

    Notes
    -----
    No model call. A link cannot show the pair's effect with the others absent and present; the
    composite's rows and :meth:`MediaPlots.pair` do.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np, shapcub
    >>> img = np.random.default_rng(0).random((24, 32, 3))
    >>> P = shapcub.image.players(img, method="grid", k=(2, 2))
    >>> def model(batch):                     # segments 1 and 4 matter together
    ...     return batch[:, :12, :16].mean(axis=(1, 2, 3)) * batch[:, 12:, 16:].mean(axis=(1, 2, 3))
    >>> expl = shapcub.explain_image(model, img, P, removal="grey")
    >>> type(expl.plot.links(notes=False)).__name__
    'Figure'
    """
    media = _img_media(expl)
    if expl.pair_index is None:
        from .explanation import pair_error
        raise pair_error(expl)
    width, compact = _img_check(width, "links", ax, compact)
    draw_title = bool(title)
    rgb = _img_rgb(media)
    labels = np.asarray(media.players)
    H, W = labels.shape
    t = _style.resolve_theme(theme)
    links = _img_link_rows(expl)
    chips = _img_chip_texts(expl)
    if links:
        i0, j0, v0 = links[0]
        head = f"Strongest pair interaction: {_img_pair_label(expl, i0, j0)}, index {fmt_sig(v0, 2, signed=True)}"
    else:
        head = "No pair interaction above the rounding level"
    sub = (f"Pair index on {with_article(media.output)}: links for the pairs above 10 % of the largest, width by size; "
           f"{media.removal_text()}")
    # the glyphs are what the figure draws: coloured strokes, and a wedge for "width by size"
    entries = [_style.LegendEntry(("stroke", _IMG_PHOTO.up), "raises together",
                                  expl.guarantees.get("pair_index") if annotations else None),
               _style.LegendEntry(("stroke", _IMG_PHOTO.down), "lowers together"),
               _style.LegendEntry("wedge", "width by |pair index|")]
    list_rows = [(_img_link_label(expl, i, j, chips), fmt_sig(_plots._z(v, _plots._pair_level(expl)), 2, signed=True),
                  v) for i, j, v in links]
    keyed, left_out = _img_chip_key(expl, [p for i, j, _ in links for p in (i, j)])
    entries += keyed
    with _style.rc(t):
        if ax is not None:
            sc = _style.Scale.of(ax.figure)
            _style.style_axes(ax, t, sc)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_aspect("equal")
            ax.set_xlim(-0.5, W - 0.5)
            ax.set_ylim(H - 0.5, -0.5)
            if ax.figure.get_layout_engine() is not None:
                ax.figure.draw_without_rendering()
            _img_links_into(ax, expl, media, rgb, ax.get_position().width * ax.figure.get_figwidth(), sc, links)
            fig = ax.figure
        else:
            canvas = _img_canvas(width, t, compact)
            sc = canvas.scale
            y = _img_header(canvas, head if draw_title else None, sub, entries, "links")
            x0, cw = canvas.margin, canvas.content_width
            lw = _img_list_width(canvas, list_rows) if list_rows else 0.0
            gap = sc.inch(_IMG_GAP_PX)
            side = list_rows and cw - lw - gap >= _IMG_STACK_BELOW_IN
            pw, ph = _img_single(cw - (lw + gap if side else 0.0), labels.shape, _IMG_SINGLE_MAX_IN)
            axp = _img_panel(canvas, x0, y, pw, ph, labels.shape, view="links", key="panel")
            _img_links_into(axp, expl, media, rgb, pw, sc, links)
            if list_rows:
                ly = _img_draw_list(canvas, x0 + pw + gap if side else x0, y if side else y + ph + gap, list_rows,
                                    links)
                y = max(y + ph, ly) if side else ly
            else:
                y += ph + sc.space(8)
                canvas.text(x0, y, _plots._no_pairs_line(expl) if _plots._pairs_negligible(expl)[0] else
                            "No pair above 10 % of the largest", "label", ink="ink2", view="links", gid_role="value",
                            key="none")
                y += canvas.line("label")
            if annotations:
                y = _plots._annotate(canvas, x0, y, cw, expl)
            fig = canvas.close(y)
    extras = []
    if links:
        extras.append("Links: " + "; ".join(f"{_img_pair_label(expl, i, j)} {fmt_sig(v, 2, signed=True)}"
                                            for i, j, v in links))
    if left_out and ax is None:
        extras.append("Chip numbers of the other named segments: " + ", ".join(left_out))
    rest = (len(expl.feature_names) * (len(expl.feature_names) - 1)) // 2 - len(links)
    if rest > 0:
        extras.append(f"{rest:,} other pairs are not drawn (below 10 % of the largest |index|, below the rounding "
                      f"level, or beyond the {_IMG_LINKS_MAX} largest)")
    return _img_finish(expl, fig, "links", head, sub, draw_title=draw_title, notes=notes, show=show, extras=extras)


def _img_links_into(ax, expl, media, rgb, w_in: float, sc, links) -> dict:
    """Base, boundaries, links (halo, then the coloured line) and chips into an image axes."""
    labels = np.asarray(media.players)
    H, W = labels.shape
    _img_show(ax, _img_base(rgb), w_in=w_in, view="links", role="key", key="base", z=1.0)
    _img_boundaries(ax, labels, sc, view="links")
    texts = _img_chip_texts(expl)
    r = 0.5 * _img_chip_diameter(texts, sc) * W / w_in
    centres = _img_chip_centres(labels, media.arrays.get("anchors"), r, _img_order(expl))
    lines = optional_import("matplotlib.lines", "plot")
    big = max((abs(v) for _, _, v in links), default=0.0)
    xy = centres[:, ::-1]                       # (x, y)
    drawn = {}
    for i, j, v in links:
        w_px = _IMG_LINK_PX[0] + (_IMG_LINK_PX[1] - _IMG_LINK_PX[0]) * (abs(v) / big if big > 0 else 0.0)
        others = np.delete(xy, [i, j], axis=0)
        # clear of another chip by the link's half width, its halo and 3 px of air
        clear = r + sc.inch(0.5 * w_px + _IMG_HALO_PX + 3.0) * W / w_in
        path = _img_route(xy[i], xy[j], others, clear, (-0.5, W - 0.5, -0.5, H - 0.5))
        halo = lines.Line2D(path[:, 0], path[:, 1], color=_IMG_WHITE, linewidth=sc.pt(w_px + 2 * _IMG_HALO_PX),
                            solid_capstyle="round", zorder=4.0)
        ln = lines.Line2D(path[:, 0], path[:, 1], color=_style.direction_colour(_IMG_PHOTO, v),
                          linewidth=sc.pt(w_px), solid_capstyle="round", zorder=4.5)
        ax.add_line(halo)
        ax.add_line(ln)
        _style._tag(halo, "links", "connector", (i, j, "halo"))
        _style._tag(ln, "links", "connector", (i, j))
        drawn[(i, j)] = (path, w_px)
    _img_draw_chips(ax, centres, texts, r, sc, view="links")
    return {"centres": centres, "radius": r, "paths": drawn}


def _img_list_width(canvas, rows) -> float:
    sc = canvas.scale
    lab = max(canvas.measure(a, "label") for a, _, _ in rows)
    val = max(canvas.measure(b, "value", "semibold") for _, b, _ in rows + [("", "pair index", 0)])
    return sc.inch(22) + lab + sc.inch(14) + val


def _img_draw_list(canvas, x: float, y: float, rows, links) -> float:
    """The links' list: a line sample in the link's colour and width, the pair, its index (semibold);
    a muted header 'pair index'. Returns the y below."""
    sc = canvas.scale
    lab = max(canvas.measure(a, "label") for a, _, _ in rows)
    val = max(canvas.measure(b, "value", "semibold") for _, b, _ in rows + [("", "pair index", 0)])
    right = x + sc.inch(22) + lab + sc.inch(14) + val
    canvas.text(right, y, "pair index", "small", ink="muted", ha="right", view="links", gid_role="header", key=0)
    y += canvas.line("small") + sc.space(4)
    big = max(abs(v) for *_, v in rows)
    lh = canvas.line("label") * 1.15
    for k, ((a, b, v), (i, j, _)) in enumerate(zip(rows, links)):
        yc = y + 0.5 * lh
        w_px = _IMG_LINK_PX[0] + (_IMG_LINK_PX[1] - _IMG_LINK_PX[0]) * abs(v) / big
        canvas.polyline([x, x + sc.inch(16)], [yc, yc], _style.direction_colour(_IMG_PHOTO, v), w_px,
                        view="links", gid_role="legend", key=((i, j), "glyph"), solid_capstyle="round")
        canvas.text(x + sc.inch(22), yc, a, "label", ink="ink", va="center", view="links", gid_role="label",
                    key=(i, j))
        canvas.text(right, yc, b, "value", ink="ink", weight="semibold", ha="right", va="center", view="links",
                    gid_role="value", key=(i, j))
        y += lh
    return y


# ---------------------------------------------------------------------- the pair and triple cards
_IMG_PAIR_TITLES = ("neither", "only {a}", "only {b}", "both")


def _img_cell_titles(chips: Sequence[str]) -> list[str]:
    from . import higher
    k = len(chips)
    out = []
    for s in higher.subsets(k):
        if k == 2:
            out.append(_IMG_PAIR_TITLES[[(), (0,), (1,), (0, 1)].index(s)].format(a=chips[0], b=chips[1]))
        elif not s:
            out.append("none")
        elif len(s) == 1:
            out.append(f"only {chips[s[0]]}")
        elif len(s) == k:
            out.append("all three" if k == 3 else "all")
        else:
            out.append(" and ".join(chips[p] for p in s))
    return out


def _img_card_data(expl, group: list[int]) -> dict:
    """The coalitions of a card (2 * 2**k: others absent, then present), their stored outputs, the row
    interactions, the index, its labels and the evaluations added."""
    from . import higher
    n = len(expl.feature_names)
    if len(group) == 2:
        C, signs = higher.group_coalitions(n, group)
        extra = higher._evaluate(expl, C, 2)
        out = higher._values(expl, C)
        i, j = group
        absent = (float(expl.pair_absent[i, j]) if expl.pair_absent is not None
                  else higher._diff(out[:4], signs))
        present = (float(expl.pair_present[i, j]) if expl.pair_present is not None
                   else higher._diff(out[4:], signs))
        index = float(expl.pair_index[i, j]) if expl.pair_index is not None else None
        labels = {"absent": expl.guarantees.get("pair_absent"), "present": expl.guarantees.get("pair_present"),
                  "index": expl.guarantees.get("pair_index")}
        return dict(group=list(group), coalitions=C, outputs=out, absent=absent, present=present, index=index,
                    labels=labels, extra=extra, triple=None)
    tr = expl.triple(*group)
    return dict(group=list(tr.players), coalitions=np.asarray(tr.coalitions), outputs=np.asarray(tr.outputs),
                absent=tr.absent, present=tr.present, index=tr.index, labels=dict(tr.guarantees),
                extra=tr.extra_evaluations, triple=tr)


def _img_card_spec(expl, players: Sequence, view: str) -> dict:
    """What a pair or triple card of an image explanation draws: the group, its coalitions and stored
    outputs (printed by fmt_levels), the row interactions and the index printed with the cells'
    decimals (_card_num), the cell titles (a player's user-given name, else its chip number) and the
    row formula."""
    media = _img_media(expl)
    names = list(expl.feature_names)
    group = [feature_index(p, names) for p in players]
    if len(set(group)) != len(group):
        raise ValueError(f"a {view} needs {len(group)} different players, got "
                         + ", ".join(names[p] for p in group))
    if media.render is None:
        raise ValueError("this card draws each coalition's input as the model saw it, which needs the render "
                         "function: it is rebuilt on load only for the built-in removals ('blur', 'mean', "
                         "'grey', 'black', 'baseline'); a callable fill is not saved")
    d = _img_card_data(expl, group)
    group = d["group"]
    k = len(group)
    out = d["outputs"]
    chips_all = _img_chip_texts(expl)
    words = _img_player_words(expl, chips_all, group)
    level = _plots._pair_level(expl)
    dec = _card_decimals(out)
    formula = (f"= both − only {words[0]} − only {words[1]} + neither" if k == 2 else
               "= the sum over the 8 cells, signed by the parity of what is missing")
    return dict(media=media, names=names, group=group, k=k, d=d, C=d["coalitions"], out=out,
                chips=[chips_all[p] for p in group], words=words, titles=_img_cell_titles(words),
                printed=fmt_levels(list(out)), num=(lambda x: _card_num(_plots._z(x, level), dec)),
                formula=formula, inter="interaction" if k == 2 else "three-way interaction")


def _img_card_rows(canvas, y: float, spec: dict, view: str, *, rows: Sequence[int] = (0, 1),
                   row_words: Sequence[str] = ("Others absent", "Others present"), kp: tuple = ()) -> float:
    """The rows of a card on a canvas from y: per row its heading (row, interaction, formula), then the
    cells, each captioned with its coalition and its output, drawn as the model saw it. `kp` prefixes
    the gid keys (several cards in one figure). Returns the y below."""
    sc = canvas.scale
    x0, cw = canvas.margin, canvas.content_width
    media, group, k = spec["media"], spec["group"], spec["k"]
    C, titles, printed = spec["C"], spec["titles"], spec["printed"]
    m = 2 ** k
    labels = np.asarray(media.players)
    H, W = labels.shape
    gap = sc.inch(_IMG_GAP_PX if k == 2 else 10.0)
    per_line = m
    cell_w = (cw - (per_line - 1) * gap) / per_line
    widest = max(canvas.measure(tt, "tick") for tt in titles)
    # fewer cells per line when they get too narrow, or too narrow for their titles (players' names)
    while (cell_w < _IMG_CELL_MIN_IN or widest > cell_w) and per_line > 2:
        per_line //= 2
        cell_w = (cw - (per_line - 1) * gap) / per_line
    img_w, img_h = _img_single(cell_w, (H, W), _IMG_CELL_MAX_IN)
    stride = _img_stride(labels.shape, 400)
    contours = {p: _img_contours(labels == p, stride) for p in group}
    # every caption of the card on one line, or every one on two (the output under the coalition)
    lines_used = max(_img_cell_caption(canvas, 0.0, 0.0, img_w, titles[c % m], printed[c], view, None, dry=True)
                     for c in range(2 * m))
    vals = (spec["d"]["absent"], spec["d"]["present"])
    for q, r in enumerate(rows):
        if q:
            y += sc.space(_style._SPACE_PX["section"] * 0.8)
        y = _img_card_row_heading(canvas, x0, y, cw, row_words[r], spec["inter"], spec["num"](vals[r]),
                                  spec["formula"] if k == 2 else "", view, (*kp, r))
        y += sc.space(8)
        for line in range(m // per_line):
            if line:
                y += sc.space(10)
            y_cells = y
            for qq in range(per_line):
                c = line * per_line + qq
                cx = x0 + qq * (cell_w + gap)
                _img_cell_caption(canvas, cx, y_cells, img_w, titles[c], printed[r * m + c], view, (*kp, r, c),
                                  lines=lines_used)
                top = y_cells + lines_used * canvas.line("tick") + sc.space(3)
                axc = _img_panel(canvas, cx, top, img_w, img_h, (H, W), view=view, key=(*kp, r, c))
                _img_cell_draw(axc, media, C[r * m + c], group, contours, img_w, sc, view, (*kp, r, c))
            y = y_cells + lines_used * canvas.line("tick") + sc.space(3) + img_h
    return y


def _img_card_entries(spec: dict, annotations: bool) -> list:
    return [_style.LegendEntry("line", "segment present (outlined)",
                               spec["d"]["labels"].get("absent") if annotations else None),
            _style.LegendEntry("dashed", "segment absent (dashed)")]


def _img_card(expl, players: Sequence, *, ax, width, compact, title, theme, show, annotations, notes):
    view = "pair" if len(players) == 2 else "triple"
    spec = _img_card_spec(expl, players, view)
    media, names, group, k, d = spec["media"], spec["names"], spec["group"], spec["k"], spec["d"]
    width, compact = _img_check(width, view, ax, compact)
    draw_title = bool(title)
    C, out, titles, printed, num = spec["C"], spec["out"], spec["titles"], spec["printed"], spec["num"]
    chips = spec["chips"]
    who = " and ".join([", ".join(names[p] for p in group[:-1]), names[group[-1]]]) if k > 2 else \
        f"{names[group[0]]} and {names[group[1]]}"
    noun = "pair" if k == 2 else "triple"
    inter = spec["inter"]
    if d["index"] is not None:
        head = f"{_plots._cap(who)}: {noun} index {num(d['index'])}"
    else:
        head = f"{_plots._cap(who)}: {inter} {num(d['absent'])} with the others absent, {num(d['present'])} present"
    sub = (f"{with_article(media.output, 'The')} of each coalition, drawn as the model saw it; {media.removal_text()}")
    entries = _img_card_entries(spec, annotations)
    t = _style.resolve_theme(theme)
    m = 2 ** k
    with _style.rc(t):
        if ax is not None:
            axes = list(np.ravel(ax)) if isinstance(ax, (list, tuple, np.ndarray)) else [ax]
            if len(axes) != 2 * m:
                raise ValueError(f"with ax=, pass {2 * m} Axes: the {m} cells with the others absent, then the {m} "
                                 "with the others present")
            fig = axes[0].figure
            sc = _style.Scale.of(fig)
            for c, a in enumerate(axes):
                _img_card_cell_axes(a, t, sc, media, C[c], group, titles[c % m], printed[c], view, (c // m, c % m))
        else:
            canvas = _img_canvas(width, t, compact)
            x0, cw = canvas.margin, canvas.content_width
            y = _img_header(canvas, head if draw_title else None, sub, entries, view)
            y = _img_card_rows(canvas, y, spec, view)
            if annotations:
                y = _plots._annotate(canvas, x0, y, cw, expl)
            fig = canvas.close(y)
    fig._shapcub_card = {"group": tuple(group), "coalitions": C, "outputs": out}
    extras = []
    cells = "; ".join(f"{t_} {p}" for t_, p in zip(titles, printed[:m]))
    cells2 = "; ".join(f"{t_} {p}" for t_, p in zip(titles, printed[m:]))
    extras.append(f"Others absent: {cells} (interaction {num(d['absent'])}). Others present: {cells2} "
                  f"(interaction {num(d['present'])})")
    if d["extra"]:
        extras.append(f"{d['extra']} more coalitions were evaluated for this card (counted in the echo)")
    if k == 3:
        from . import notes as _n
        extras.insert(0, _n.triple_guarantee(expl, d["triple"]))
    shows = (_notes.VIEW_WORDS[view] + f" ({', '.join(f'{c} = {names[p]}' for c, p in zip(chips, group))})")
    return _img_finish(expl, fig, view, head, sub, draw_title=draw_title, notes=notes, show=show, shows=shows,
                       extras=extras)


def _img_card_row_heading(canvas, x: float, y: float, width: float, row: str, inter: str, value: str,
                          formula: str, view: str, r: int) -> float:
    """'Others absent   interaction +1.2   = both − only 3 − only 7 + neither' on one line: the row in
    semibold ink, the interaction in ink, the formula in muted ink (dropped when it does not fit)."""
    sc = canvas.scale
    a = canvas.measure(row, "label", "semibold")
    sep = sc.inch(14)
    mid = f"{inter} {value}"
    b = canvas.measure(mid, "label")
    canvas.text(x, y, row, "label", ink="ink", weight="semibold", view=view, gid_role="label", key=(r, "row"))
    if a + sep + b <= width:
        canvas.text(x + a + sep, y, mid, "label", ink="ink", view=view, gid_role="value", key=(r, "interaction"))
        if formula and a + 2 * sep + b + canvas.measure(formula, "label") <= width:
            canvas.text(x + a + 2 * sep + b, y, formula, "label", ink="muted", view=view, gid_role="label",
                        key=(r, "formula"))
        return y + canvas.line("label")
    y += canvas.line("label")
    canvas.text(x, y, mid, "label", ink="ink", view=view, gid_role="value", key=(r, "interaction"))
    return y + canvas.line("label")


def _img_cell_caption(canvas, x: float, y: float, w: float, title: str, value: str, view: str, key,
                      dry: bool = False, lines: int | None = None) -> int:
    """A cell's caption: its coalition in secondary ink and its output in ink (semibold), on one line
    when they fit in the cell's width (or `lines` == 1), else on two. Returns the number of lines."""
    sc = canvas.scale
    a = canvas.measure(title, "tick")
    b = canvas.measure(value, "tick", "semibold")
    one = a + sc.inch(8) + b <= w if lines is None else lines == 1
    if dry:
        return 1 if one else 2
    canvas.text(x, y, _style._cut_middle(title, w, sc.size("tick")), "tick", ink="ink2", view=view,
                gid_role="label", key=key)
    if one:
        canvas.text(x + w, y, value, "tick", ink="ink", weight="semibold", ha="right", view=view, gid_role="value",
                    key=key)
        return 1
    canvas.text(x, y + canvas.line("tick"), value, "tick", ink="ink", weight="semibold", view=view,
                gid_role="value", key=key)
    return 2


def _img_cell_draw(ax, media, coalition: np.ndarray, group: Sequence[int], contours: dict, w_in: float, sc,
                   view: str, key) -> None:
    """One cell: media.render(coalition) as it is (no greying), and the group's segments outlined: solid
    ink when present, dashed muted when absent, both over a surface halo."""
    _img_show(ax, media.render(np.asarray(coalition, dtype=bool)), w_in=w_in, view=view, role="tile", key=key)
    for p in group:
        on = bool(coalition[p])
        _img_lines(ax, contours[p], _IMG_PHOTO.ink if on else _IMG_PHOTO.muted, 1.3 if on else 1.1, sc,
                   view=view, key=(*_style._as_tuple(key), p), style="solid" if on else "dashed", halo=True)


def _img_card_cell_axes(a, t, sc, media, coalition, group, title: str, value: str, view: str, key) -> None:
    labels = np.asarray(media.players)
    H, W = labels.shape
    _style.style_axes(a, t, sc)
    a.set_xticks([])
    a.set_yticks([])
    a.grid(False)
    a.set_aspect("equal")
    fig = a.figure
    w_in = a.get_position().width * fig.get_figwidth()
    contours = {p: _img_contours(labels == p, _img_stride(labels.shape, 400)) for p in group}
    _img_cell_draw(a, media, coalition, group, contours, w_in, sc, view, key)
    P = _style.Panel(a, t, sc)
    P.annotate(f"{title}  {value}", (0.0, 1.0), xycoords="axes fraction", offset=(0.0, 4.0), role="tick",
               ink="ink2", ha="left", va="bottom", view=view, gid_role="label", key=key)


@_keeps_layout
def image_pair(expl, i, j, *, ax=None, width: float | None = None, compact: bool = False, title: bool = True,
               theme: Theme = "auto", show: bool = False, annotations: bool = False, notes: bool = True):
    """The pair card of segments i and j (``expl.plot.pair(i, j)``).

    Two rows, the other segments absent and present, of four cells each: neither of the two, only
    i, only j, both. Each cell is the input as the model saw it (``media.render`` of that
    coalition; nothing greyed or recoloured), with the output the explanation stored for it; the two
    segments are outlined, solid when present and dashed when absent. Each row states its
    interaction, both − only i − only j + neither (``expl.pair_absent`` and ``expl.pair_present``),
    and the title the pair index. All eight coalitions are part of every plan, so the card makes no
    model call.

    Parameters
    ----------
    expl : Explanation
        An image explanation (``expl.media.modality == "image"``).
    i, j : int or str
        The two segments, by position or name ("segment 3").
    ax : sequence of 8 Axes or None, default None
        Draw the cells into these Axes (others absent first); None composes a figure.
    width, compact, title, theme, show, annotations, notes
        As for :func:`image_plot`.

    Returns
    -------
    matplotlib.figure.Figure
        ``fig.notes`` lists every cell's output.

    Raises
    ------
    ValueError
        Not an image explanation; the same segment twice; no render function (a loaded explanation
        whose removal was a callable); ``width`` below 3 in.

    Notes
    -----
    No model call: the eight coalitions are part of every plan and their outputs are stored. The
    row interactions are exact for every model.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np, shapcub
    >>> img = np.random.default_rng(0).random((24, 32, 3))
    >>> P = shapcub.image.players(img, method="grid", k=(2, 2))
    >>> def model(batch):
    ...     return batch[:, :12].mean(axis=(1, 2, 3))
    >>> expl = shapcub.explain_image(model, img, P, removal="grey")
    >>> fig = expl.plot.pair(0, 1, notes=False)
    >>> type(fig).__name__
    'Figure'
    """
    return _img_card(expl, (i, j), ax=ax, width=width, compact=compact, title=title, theme=theme, show=show,
                     annotations=annotations, notes=notes)


@_keeps_layout
def image_triple(expl, i, j, k, *, ax=None, width: float | None = None, compact: bool = False, title: bool = True,
                 theme: Theme = "auto", show: bool = False, annotations: bool = False, notes: bool = True):
    """The triple card of segments i, j and k (``expl.plot.triple(i, j, k)``).

    As the pair card, with eight cells per row (every subset of the three, the others absent, then
    present), each drawn as the model saw it with its stored output, and each row's three-way
    interaction (``expl.triple(i, j, k).absent`` and ``.present``); the title gives the triple index
    when all coalitions were evaluated. Under a rule the two coalitions a triple needs beyond the
    plan are evaluated with the game kept for the session (said in the notes).

    Parameters
    ----------
    expl : Explanation
        An image explanation (``expl.media.modality == "image"``).
    i, j, k : int or str
        The three segments, by position or name; drawn in the order of their positions.
    ax : sequence of 16 Axes or None, default None
        Draw the cells into these Axes; None composes a figure.
    width, compact, title, theme, show, annotations, notes
        As for :func:`image_plot`.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        As :func:`image_pair`; also a rule without the kept game (see ``Explanation.triple``).

    Notes
    -----
    No model call with all coalitions; under a rule, at most two model evaluations (one call of the
    kept game) for the coalitions of sizes 3 and n - 3, said in the notes and counted in the echo.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np, shapcub
    >>> img = np.random.default_rng(0).random((24, 32, 3))
    >>> P = shapcub.image.players(img, method="grid", k=(2, 2))
    >>> expl = shapcub.explain_image(lambda b: b.min(axis=(1, 2, 3)), img, P, removal="grey")
    >>> type(expl.plot.triple(0, 1, 2, notes=False)).__name__
    'Figure'
    """
    return _img_card(expl, (i, j, k), ax=ax, width=width, compact=compact, title=title, theme=theme, show=show,
                     annotations=annotations, notes=notes)


__all__ += ["image_plot", "image_overlay", "image_links", "image_pair", "image_triple"]


# ====================================================================== END IMAGE VIEWS


# ====================================================================== TEXT VIEWS (text engineer)
import contextlib as _contextlib_t
import re
import unicodedata
import warnings
from dataclasses import dataclass, field
from typing import Sequence

from . import notes as _notes
from . import plots as _plots
from . import style as _style
from ._common import Theme, fmt_levels, fmt_sig, optional_import, with_article

contextlib = _contextlib_t

# Text views ("Text"): the composite (highlighted text, then the pair ledger with an excerpt
# per row, and with triples=True the largest three-way interactions), arcs, the pair card and the triple
# card. Everything is laid out in inches on a style.Canvas (or a Frame on a caller's axes) from text
# measured with the renderer that draws it.
#
# Text layout (_TextLayout): the text is split at white space into typographic words; a line breaks only
# at white space (or at a newline of the text), so punctuation stays attached to its word. Inside a word
# each run of characters of one class (a unit, or text outside every unit) is drawn as its own Text at the
# measured width of the characters before it. A word wider than the line is cut between characters
# (never inside a combining sequence) over several lines. Units: ink; text outside every unit
# (punctuation, unplayed text): muted ink. A unit's highlight is one box per line it spans, so a sentence
# that wraps is highlighted on each of its lines; the bar of a unit is drawn under its first line, from
# its left edge, and the layout keeps the next unit's start behind the end of that bar.
# Right-to-left scripts are out of scope: the characters are drawn left to right in the stored order
# (the notes say so). Characters that no font of the stack can draw (most emoji: matplotlib cannot draw
# colour-emoji fonts) are drawn as the font's empty box; the notes list them. Nothing crashes.
#
# Arcs between lines: when the two units of a pair are on different lines, the arc is drawn as two halves
# of one colour and width: one rises from the first unit and runs to the right edge of the text, the
# other comes in from the left edge and descends on the second unit; each half carries the label (value
# and the partner's name).

_T_PX: dict[str, float] = {
    "text": 15.0, "card": 12.5, "fill_x": 1.6, "fill_gap": 2.0, "bar_max": 40.0, "bar_min": 24.0, "bar": 3.0,
    "bar_gap": 3.0,
    "zero": 0.8, "bar_next": 4.0, "line_gap": 3.0, "para_gap": 9.0, "line_gap_plain": 4.0,
    "arc_min": 14.0, "arc_max": 62.0, "arc_label_gap": 3.0, "arc_band_gap": 4.0,
    "tag_gap": 1.5,
}
_FILL_CAP = 0.6                 # highest share of the direction colour in a highlight (ink stays >= 5.6:1)
_TEXT_MIN_WIDTH = {"plot": 3.0, "arcs": 3.0, "pair": 3.3, "triple": 3.3}
_TEXT_PLOT_KW = ("top", "share", "triples", "top_triples", "bars")
_ARCS_KW = ("top", "min_share")
_CARD_KW = ("context",)
_LEDGER_PX = {"pitch": 44.0, "pitch_compact": 38.0, "above_pitch": 62.0, "above_pitch_compact": 56.0,
              "names": 10.0, "excerpt": 27.0, "mark": 46.0,
              # rows labelled by the user's names alone (one line): beside the row, or above it
              "names_pitch": 32.0, "names_pitch_compact": 28.0, "names_above": 46.0, "names_above_compact": 42.0,
              "names_mark": 30.0}
_ABOVE_BELOW_IN = 1.55          # a ledger whose label column would get less than this puts labels above rows
_CARD_AUTO_CONTEXT = 40         # a text of more units than this is shown in the cards around the players
_RTL = ("R", "AL")


def _t_cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _sentences(lines: Sequence[str]) -> list[str]:
    """The view's own lines of the notes as sentences: a capital first letter and one final period."""
    return [_t_cap(str(e).rstrip(".")) + "." for e in lines if e]


def _t_check_text(expl) -> Any:
    m = getattr(expl, "media", None)
    if m is None or m.modality != "text":
        raise ValueError("this view needs a text explanation (expl.media.modality == 'text')")
    return m


def _t_width(width, view: str, ax):
    if width is not None and ax is None and not isinstance(width, bool) and isinstance(width, (int, float)):
        least = _TEXT_MIN_WIDTH[view]
        if float(width) < least - 1e-9:
            raise ValueError(f"width={float(width):g} in is too narrow for the text {view} view: the smallest "
                             f"supported width is {least:g} in (text stays at 7 pt or more); pass "
                             f"width>={least:g}, or draw it into your own axes with ax=")
    return _style.check_width(width, "plot", ax)


def _t_canvas(width, compact: bool, t):
    return _canvas(width, t, compact)


def _t_values(expl) -> np.ndarray:
    """The contributions as drawn: 0 below the rounding level."""
    level = _plots._level(expl)
    return np.array([_plots._z(v, level) for v in np.asarray(expl.values, dtype=np.float64)])


# ------------------------------------------------------------------ glyphs and scripts
def _font_files() -> list:
    fm = optional_import("matplotlib.font_manager", "plot")
    files = []
    for fam in _style.font_family():
        try:
            path = fm.findfont(fm.FontProperties(family=fam), fallback_to_default=False)
        except ValueError:
            continue
        if path not in files:
            files.append(path)
    return files


_CHARMAPS: dict = {}


def _missing_glyphs(text: str) -> list[str]:
    """The distinct printable characters of `text` that no font of the stack can draw (matplotlib then
    draws the font's empty box and warns)."""
    ft2font = optional_import("matplotlib.ft2font", "plot")
    files = _font_files()
    maps = []
    for p in files:
        if p not in _CHARMAPS:
            try:
                _CHARMAPS[p] = set(ft2font.FT2Font(p).get_charmap())
            except Exception:          # an unreadable font file: it draws nothing for us
                _CHARMAPS[p] = set()
        maps.append(_CHARMAPS[p])
    out = []
    for ch in dict.fromkeys(text):
        if ch.isspace() or unicodedata.category(ch) in ("Mn", "Me", "Cf", "Cc"):
            continue
        if not any(ord(ch) in m for m in maps):
            out.append(ch)
    return out


def _script_notes(text: str) -> list[str]:
    out = []
    if any(unicodedata.bidirectional(ch) in _RTL for ch in text):
        out.append("The text contains right-to-left script, which these figures do not support: its "
                   "characters are drawn left to right in the order they are stored")
    miss = _missing_glyphs(text)
    if miss:
        shown = " ".join(f"U+{ord(c):04X}" for c in miss[:8]) + (f" and {len(miss) - 8} more" if len(miss) > 8 else "")
        out.append(f"{len(miss)} character(s) have no glyph in the figure's fonts and are drawn as empty boxes "
                   f"({shown}); the explanation itself is not affected")
    return out


@contextlib.contextmanager
def _quiet_glyphs():
    """matplotlib warns once per missing glyph when it draws; the notes say it once instead."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Glyph .* missing from")
        warnings.filterwarnings("ignore", message=r".*Matplotlib currently does not support")
        yield


# ------------------------------------------------------------------ text layout
@dataclass
class _Frag:
    """One run of characters of one class inside one typographic word, on one line (inches from the
    block's left edge)."""
    a: int
    b: int
    cls: int
    line: int
    x: float
    w: float


@dataclass
class _TextLayout:
    text: str
    frags: list
    lines: int
    para: list            # para[l]: True when line l starts a new paragraph (a blank line before it)
    size: float           # font size in points
    lh: float             # line height of the text, inches
    space: float          # width of a space, inches
    bar_carrier: dict     # unit -> index into frags of the fragment its bar starts at
    breaks: int = 0       # words cut between characters because they were wider than the line

    def unit_boxes(self, unit: int) -> list[tuple[int, float, float]]:
        """(line, x0, x1) of the unit on each line it spans (one box per line)."""
        out: dict[int, list[float]] = {}
        for f in self.frags:
            if f.cls == unit:
                lo, hi = out.get(f.line, [f.x, f.x + f.w])
                out[f.line] = [min(lo, f.x), max(hi, f.x + f.w)]
        return [(ln, v[0], v[1]) for ln, v in sorted(out.items())]


def _clusters(s: str) -> list[str]:
    """Characters grouped so that a cut never separates a combining mark, a variation selector, a ZWJ
    sequence or a skin-tone modifier from the character before it."""
    out: list[str] = []
    join = False
    for ch in s:
        attach = (unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Me")
                  or ch in "‍︎️" or 0x1F3FB <= ord(ch) <= 0x1F3FF or join)
        if out and attach:
            out[-1] += ch
        else:
            out.append(ch)
        join = ch == "‍"
    return out


def _measure(s: str, size: float, weight: str = "normal") -> float:
    return _style.text_width(s, size, weight)


def _layout_text(text: str, cls: np.ndarray, width: float, size: float, *, bars: dict | None = None,
                 gap_next: float = 0.0, weights: dict | None = None) -> _TextLayout:
    """Lay out `text` in lines at most `width` inches wide at `size` points. `cls` (len(text),) gives each
    character's class (a unit index, or a negative style code); runs of one class inside a word become
    fragments, measured in their class's weight (`weights`, default normal). `bars` maps a unit to the
    signed length in inches of the bar drawn under its first fragment (positive above the zero line,
    negative below): the line must hold the bar, and the next unit starts at least `gap_next` inches
    after its end, so that a bar never runs under another unit."""
    bars = bars or {}
    weights = weights or {}
    space = max(_measure("x x", size) - _measure("xx", size), 1e-3)
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    longest = max([abs(v) for v in bars.values()] + [0.0])
    room = max(width - longest, 0.3 * width)
    pieces: list[tuple[int, int, bool]] = []      # (start, stop, glued to the previous piece)
    breaks = 0
    for a, b in words:
        if _measure(text[a:b], size) <= room:
            pieces.append((a, b, False))
            continue
        breaks += 1
        start, pos, first = a, a, True
        for c in _clusters(text[a:b]):
            if pos > start and _measure(text[start:pos + len(c)], size) > room:
                pieces.append((start, pos, not first))
                start, first = pos, False
            pos += len(c)
        pieces.append((start, b, not first))
    frags: list[_Frag] = []
    carrier: dict[int, int] = {}
    line, x = 0, 0.0
    last = {1.0: -np.inf, -1.0: -np.inf}
    para = [False]
    prev_end = 0
    for a, b, glued in pieces:
        nl = text[prev_end:a].count("\n") if frags else 0
        prev_end = b
        if nl or glued:
            line += 1
            para.append(nl >= 2)
            x, last = 0.0, {1.0: -np.inf, -1.0: -np.inf}
        runs = []
        s0 = a
        for p in range(a + 1, b + 1):
            if p == b or cls[p] != cls[s0]:
                runs.append((s0, p, int(cls[s0])))
                s0 = p
        ws = [_measure(text[r0:r1], size, weights.get(c, "normal")) for r0, r1, c in runs]
        offs = list(np.concatenate([[0.0], np.cumsum(ws)[:-1]])) if ws else []
        wword = float(sum(ws))
        for attempt in range(2):
            start = x + (space if x > 0 else 0.0)
            for (r0, r1, c), off in zip(runs, offs):
                if c >= 0 and c in bars and c not in carrier:     # no unit starts over another's bar
                    start = max(start, max(last.values()) + gap_next - off)
            ends = [start + wword] + [start + off + abs(bars[c]) for (r0, r1, c), off in zip(runs, offs)
                                      if c >= 0 and c in bars and c not in carrier]
            if max(ends) > width + 1e-9 and x > 0 and attempt == 0:
                line += 1
                para.append(False)
                x, last = 0.0, {1.0: -np.inf, -1.0: -np.inf}
                continue
            break
        for k, ((r0, r1, c), off) in enumerate(zip(runs, offs)):
            frags.append(_Frag(r0, r1, c, line, start + off, ws[k]))
            if c >= 0 and c in bars and c not in carrier:
                carrier[c] = len(frags) - 1
                if bars[c] != 0:
                    sd = 1.0 if bars[c] > 0 else -1.0
                    last[sd] = max(last[sd], start + off + abs(bars[c]))
        x = start + wword
    lh = size * 1.32 / 72.0
    return _TextLayout(text, frags, line + 1 if frags else 0, para, size, lh, space, carrier, breaks)


@dataclass
class _LineGeo:
    top: list             # y of each line's text top, inches from the block's top
    height: float         # the block's height, inches


def _line_geometry(L: _TextLayout, sc, *, bars: bool, bands: Sequence[float] | None = None) -> _LineGeo:
    """y of each line: the text line, then (bars) the bar zone, a gap; `bands` adds room above each line
    (arcs); a blank line in the text adds a paragraph gap."""
    zone = sc.inch(_T_PX["bar_gap"] + 2 * _T_PX["bar"] + _T_PX["zero"]) if bars else 0.0
    gap = sc.space(_T_PX["line_gap"] if bars else _T_PX["line_gap_plain"])
    tops, y = [], 0.0
    for ln in range(L.lines):
        if ln > 0:
            y += gap + (sc.space(_T_PX["para_gap"]) if L.para[ln] else 0.0)
        y += bands[ln] if bands is not None else 0.0
        tops.append(y)
        y += L.lh + zone
    return _LineGeo(tops, y)


def _unit_classes(text: str, spans: np.ndarray) -> np.ndarray:
    cls = np.full(len(text), -1, dtype=np.int64)
    for i in np.argsort(np.asarray(spans)[:, 0], kind="stable"):
        a, b = int(spans[i, 0]), int(spans[i, 1])
        cls[a:b] = i
    return cls


def _sized_text(frame, x: float, y: float, s: str, size: float, *, ink: str, weight: str, view: str, key):
    """One fragment of laid-out text at an explicit size (points), vertically centred on y. The string
    is drawn as is (no display substitution: it is the user's text)."""
    host = frame.fig if frame.host is None else frame.host
    txt = host.text(x, y, s, transform=frame.transform, fontsize=size, color=frame.colour(ink),
                    fontweight=_style._weight(weight), ha="left", va="center", fontfamily=_style.font_family(),
                    parse_math=False, clip_on=False, zorder=3)
    return _style._tag(txt, view, "label", key)


def _draw_text_block(frame, x0: float, y0: float, L: _TextLayout, geo: _LineGeo, *, values: np.ndarray | None,
                     vmax: float, bar_len: dict | None, view: str, inks: dict | None = None,
                     weights: dict | None = None) -> dict:
    """Draw the laid-out text at (x0, y0): highlights (values), the text, and (bar_len) the zero line and
    bar under each unit. Returns {'fills': {unit: [patch]}, 'texts': [(frag, Text)], 'bars': {...}}."""
    t, sc = frame.tokens, frame.scale
    inks = inks or {}
    weights = weights or {}
    out: dict = {"fills": {}, "texts": [], "bars": {}, "zero": {}}
    pad = sc.inch(_T_PX["fill_x"])
    gap = sc.inch(_T_PX["fill_gap"])
    if values is not None and vmax > 0:
        units = sorted({f.cls for f in L.frags if f.cls >= 0})
        boxes = {u: L.unit_boxes(u) for u in units}
        by_line: dict[int, list] = {}
        for u in units:
            if values[u] == 0.0:
                continue
            for b in boxes[u]:
                by_line.setdefault(b[0], []).append([b[1] - pad, b[2] + pad, u])
        for ln, items in by_line.items():
            items.sort()
            for k in range(1, len(items)):          # 2 px of surface between touching fills
                if items[k][0] < items[k - 1][1] + gap:
                    mid = 0.5 * (items[k][0] + items[k - 1][1])
                    items[k - 1][1], items[k][0] = mid - gap / 2, mid + gap / 2
            for xa, xb, u in items:
                share = _FILL_CAP * min(abs(values[u]) / vmax, 1.0)
                col = _style.mix(_style.direction_colour(t, values[u]), t.surface, share)
                k = len(out["fills"].setdefault(u, []))
                p = frame.rect(x0 + xa, y0 + geo.top[ln], xb - xa, L.lh, col, radius=sc.inch(2.0), z=1.0,
                               view=view, gid_role="tile", key=("unit", u, k))
                out["fills"][u].append(p)
    count: dict[int, int] = {}
    for f in L.frags:
        s = L.text[f.a:f.b]
        if f.cls >= 0:
            k = count.get(f.cls, 0)
            count[f.cls] = k + 1
            key = ("unit", f.cls, k)
        else:
            key = ("text", f.a)
        ink = inks.get(f.cls, "ink" if f.cls >= 0 else "muted")
        tx = _sized_text(frame, x0 + f.x, y0 + geo.top[f.line] + 0.5 * L.lh, s, L.size, ink=ink,
                         weight=weights.get(f.cls, "normal"), view=view, key=key)
        out["texts"].append((f, tx))
    if bar_len is not None:
        zero_y = sc.inch(_T_PX["bar_gap"] + _T_PX["bar"])
        thick = sc.inch(_T_PX["bar"])
        for u, fi in L.bar_carrier.items():
            # the zero line only under a unit that carries a bar: under every word it rules the text like
            # a form (a 60-word text with ten non-zero units drew sixty grey dashes)
            if values is None or values[u] == 0.0 or abs(bar_len.get(u, 0.0)) <= 0:
                continue
            for ln, xa, xb in L.unit_boxes(u):
                yz = y0 + geo.top[ln] + L.lh + zero_y
                out["zero"].setdefault(u, []).append(
                    frame.hline(x0 + xa, x0 + xb, yz, t.zero, _T_PX["zero"], view=view, gid_role="zero",
                                key=("unit", u, ln)))
            ln_len = abs(bar_len.get(u, 0.0))
            if ln_len <= 0 or values is None or values[u] == 0.0:
                continue
            f = L.frags[fi]
            yz = y0 + geo.top[f.line] + L.lh + zero_y
            yb = yz - thick - sc.inch(_T_PX["zero"] / 2) if values[u] > 0 else yz + sc.inch(_T_PX["zero"] / 2)
            out["bars"][u] = frame.rect(x0 + f.x, yb, ln_len, thick, _style.direction_colour(t, values[u]),
                                        z=2.0, view=view, gid_role="net", key=("unit", u))
    return out


# ------------------------------------------------------------------ the key of the highlight and the bars
def _key_width(frame, vmax: float, ref: float | None, label_hi: str, label_lo: str,
               full: float | None = None) -> tuple[float, float]:
    sc = frame.scale
    full = sc.inch(_T_PX["bar_max"]) if full is None else full
    ramp = sc.inch(9 * 11.0)
    w1 = (frame.measure("highlight", "tick") + sc.inch(8) + frame.measure(label_lo, "small") + sc.inch(5) + ramp
          + sc.inch(5) + frame.measure(label_hi, "small"))
    w2 = 0.0
    if ref:
        w2 = (frame.measure("bar under each unit", "tick") + sc.inch(8) + full * ref / vmax
              + sc.inch(5) + frame.measure(fmt_sig(ref, 2), "small"))
    return w1, w2


def _draw_key(frame, x: float, y: float, width: float, vmax: float, kind: str, *, bars: bool, view: str,
              sub: str | None = None, full: float | None = None) -> float:
    """The legend row of the text figures: 'highlight  −v ▮▮▮▮▮▯▮▮▮▮▮ +v' (the fill shares of the colours,
    stepped) and 'bar under each word ▬ r' (a bar of a round length r on the bars' scale). Returns y below."""
    sc, t = frame.scale, frame.tokens
    lo, hi = fmt_sig(-vmax, 2, signed=True), fmt_sig(vmax, 2, signed=True)
    ref = None
    if bars:
        ticks = [v for v in _style.nice_ticks(0.0, vmax, 4) if 0 < v <= vmax * (1 + 1e-9)]
        ref = max(ticks) if ticks else vmax
    full = sc.inch(_T_PX["bar_max"]) if full is None else full
    w1, w2 = _key_width(frame, vmax, ref, hi, lo, full)
    w2 = w2 + 0.0
    lh = sc.line("tick", 1.25)
    gapw = sc.inch(_style._SPACE_PX["legend_gap"])
    two_lines = bars and w1 + gapw + w2 > width
    yc = y + 0.5 * lh
    cx = x
    frame.text(cx, yc, "highlight", "tick", ink="ink2", va="center", view=view, gid_role="legend", key=(0, "label"))
    cx += frame.measure("highlight", "tick") + sc.inch(8)
    frame.text(cx, yc, lo, "small", ink="muted", va="center", view=view, gid_role="legend", key=(0, "low"))
    cx += frame.measure(lo, "small") + sc.inch(5)
    step = sc.inch(11.0)
    h = sc.inch(12.0)
    for k, share in enumerate([1.0, 0.75, 0.5, 0.25, 0.0, 0.25, 0.5, 0.75, 1.0]):
        sign = -1.0 if k < 4 else 1.0
        col = _style.mix(_style.direction_colour(t, sign), t.surface, _FILL_CAP * share)
        frame.rect(cx + k * step + sc.inch(0.5), yc - h / 2, step - sc.inch(1.0), h, col, radius=sc.inch(1.5),
                   view=view, gid_role="legend", key=(0, "glyph", k))
        if share == 0.0:
            frame.rect(cx + k * step + sc.inch(0.5), yc - h / 2, step - sc.inch(1.0), h, "none", view=view,
                       gid_role="legend", key=(0, "glyph", "none"))
            box = frame.rect(cx + k * step + sc.inch(0.5), yc - h / 2, step - sc.inch(1.0), h, t.surface,
                             radius=sc.inch(1.5), view=view, gid_role="legend", key=(0, "glyph", "zero"))
            box.set_edgecolor(t.zero)
            box.set_linewidth(sc.pt(0.8))
    cx += 9 * step + sc.inch(5)
    frame.text(cx, yc, hi, "small", ink="muted", va="center", view=view, gid_role="legend", key=(0, "high"))
    if sub:
        frame.text(x, yc + 0.5 * lh + sc.inch(1), sub, "small", ink="muted", va="top", view=view,
                   gid_role="legend", key=(0, "sub"))
    if bars and ref:
        if two_lines:
            y += lh + (sc.line("small", 1.2) if sub else 0.0) + sc.space(_style._SPACE_PX["legend_line"])
            yc = y + 0.5 * lh
            cx = x
        else:
            cx = x + w1 + gapw
        words = f"bar under each {kind}"
        frame.text(cx, yc, words, "tick", ink="ink2", va="center", view=view, gid_role="legend", key=(1, "label"))
        cx += frame.measure(words, "tick") + sc.inch(8)
        blen = full * ref / vmax
        frame.rect(cx, yc - sc.inch(_T_PX["bar"]) / 2, blen, sc.inch(_T_PX["bar"]), t.ink2, view=view,
                   gid_role="legend", key=(1, "glyph"))
        frame.hline(cx, cx + blen, yc + sc.inch(_T_PX["bar"]) / 2 + sc.inch(0.4), t.zero, _T_PX["zero"], view=view,
                    gid_role="legend", key=(1, "zero"))
        cx += blen + sc.inch(5)
        frame.text(cx, yc, fmt_sig(ref, 2), "small", ink="muted", va="center", view=view, gid_role="legend",
                   key=(1, "value"))
    return y + lh + (sc.line("small", 1.2) if sub else 0.0)


# ------------------------------------------------------------------ excerpts (the ledger rows)
def _words_of(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _excerpt(text: str, spans: np.ndarray, marked: Sequence[int], room: float, size: float) -> list[tuple[str, str]]:
    """An excerpt of the text around the marked units, at most `room` inches wide: pieces (s, kind) with
    kind 'mark' (a marked unit: ink, semibold), 'text' (muted), 'gap' (an ellipsis where text is left
    out), 'space'. Context words are dropped first, then long units are cut in the middle."""
    words = _words_of(text)
    if not words:
        return []
    starts = np.array([a for a, _ in words])
    ends = np.array([b for _, b in words])
    mk = sorted(set(int(u) for u in marked), key=lambda u: int(spans[u, 0]))
    wr = []
    for u in mk:
        a, b = int(spans[u, 0]), int(spans[u, 1])
        wa = int(np.searchsorted(ends, a, side="right"))
        wb = int(np.searchsorted(starts, max(b - 1, a), side="right")) - 1
        wr.append((min(wa, len(words) - 1), max(wb, min(wa, len(words) - 1))))

    def pieces(c: int, cut: int | None) -> list[tuple[str, str]]:
        wins = []
        for wa, wb in wr:
            lo, hi = max(0, wa - c), min(len(words) - 1, wb + c)
            if wins and lo <= wins[-1][1] + 2:
                wins[-1][1] = max(wins[-1][1], hi)
            else:
                wins.append([lo, hi])
        out: list[tuple[str, str]] = []
        for k, (lo, hi) in enumerate(wins):
            if k == 0 and lo > 0:
                out += [("…", "gap")]
            elif k > 0:
                out += [("space", "space"), ("…", "gap"), ("space", "space")]
            for w in range(lo, hi + 1):
                if w > lo:
                    out.append(("space", "space"))
                a, b = words[w]
                pos = a
                for u in mk:
                    ua, ub = int(spans[u, 0]), int(spans[u, 1])
                    if ub <= a or ua >= b:
                        continue
                    if max(ua, a) > pos:
                        out.append((text[pos:max(ua, a)], "text"))
                    seg = text[max(ua, a):min(ub, b)]
                    out.append((seg, "mark"))
                    pos = min(ub, b)
                if pos < b:
                    out.append((text[pos:b], "text"))
            if k == len(wins) - 1 and hi < len(words) - 1:
                out += [("…", "gap")]
        if cut is not None:                       # long marked units: the first `cut` words of each
            out = []
            prev_w = None
            for u, (wa, wb) in zip(mk, wr):
                if prev_w is None:
                    if wa > 0:
                        out.append(("…", "gap"))
                elif wa > prev_w + 1 and out[-1][1] != "gap":
                    out += [("space", "space"), ("…", "gap"), ("space", "space")]
                else:
                    out.append(("space", "space"))
                uw = text[int(spans[u, 0]):int(spans[u, 1])].split()
                for q, w in enumerate(uw[:cut]):
                    if q:
                        out.append(("space", "space"))
                    out.append((w, "mark"))
                if len(uw) > cut:
                    out.append(("…", "gap"))
                prev_w = wb
            if prev_w is not None and prev_w < len(words) - 1 and out and out[-1][1] != "gap":
                out.append(("…", "gap"))
        # merge text pieces glued to marks are kept separate (different inks)
        return [p for p in out if p[0]]

    space = max(_measure("x x", size) - _measure("xx", size), 1e-3)

    def width(ps) -> float:
        return sum(space if k == "space" else _measure(s, size, "semibold" if k == "mark" else "normal")
                   for s, k in ps)
    for c in (6, 5, 4, 3, 2, 1, 0):
        ps = pieces(c, None)
        if width(ps) <= room:
            return ps
    for cut in (8, 6, 4, 3, 2, 1):
        ps = pieces(0, cut)
        if width(ps) <= room:
            return ps
    ps = pieces(0, 1)
    return _shrink(ps, room, size, space)


def _shrink(ps, room, size, space):
    """Last resort: cut every piece longer than 12 characters in the middle until the excerpt fits."""
    for limit in (12, 8, 5, 3):
        out = [(_cut_mid(s, limit) if k in ("mark", "text") else s, k) for s, k in ps]
        if sum(space if k == "space" else _measure(s, size, "semibold" if k == "mark" else "normal")
               for s, k in out) <= room:
            return out
    return out


def _cut_mid(s: str, limit: int) -> str:
    cl = _clusters(s)
    if len(cl) <= limit:
        return s
    h = max(1, (limit + 1) // 2)
    return "".join(cl[:h]) + "…" + "".join(cl[len(cl) - (limit - h):]) if limit - h > 0 else "".join(cl[:h]) + "…"


def _draw_pieces(frame, x: float, y: float, pieces, role: str, *, view: str, key, halo: bool = False) -> list:
    """Draw excerpt pieces left to right from x (va center at y). Marks: ink semibold; text and gaps:
    muted. gids ('label', (*key, 'excerpt', q))."""
    sc = frame.scale
    size = sc.size(role)
    space = max(_measure("x x", size) - _measure("xx", size), 1e-3)
    out = []
    kw = {}
    if halo:
        pe = optional_import("matplotlib.patheffects", "plot")
        kw["path_effects"] = [pe.withStroke(linewidth=sc.pt(3.0), foreground=frame.tokens.surface)]
    q = 0
    for s, k in pieces:
        if k == "space":
            x += space
            continue
        wt = "semibold" if k == "mark" else "normal"
        out.append(frame.text(x, y, s, role, ink="ink" if k == "mark" else "muted", weight=wt, va="center",
                              view=view, gid_role="label", key=(*key, "excerpt", q, k), **kw))
        q += 1
        x += _measure(s, size, wt)
    return out


# ------------------------------------------------------------------ the ledger of groups (pairs, triples)
def _group_rows_pairs(expl, top: int, share: float):
    rows, others = _plots._pair_items(expl, top, share)
    out = [dict(units=(r["i"], r["j"]), absent=r["absent"], present=r["present"], index=r["index"]) for r in rows]
    return out, others


def _group_rows_triples(expl, top: int):
    """The largest triples (higher.interactions(order=3)), as drawn: 0 below the pair rounding level."""
    from . import higher as _higher
    before = 0 if expl._extra_raw is None else len(expl._extra_raw)
    tab = _higher.interactions(expl, order=3, top=top)
    recs = tab.to_dict("records") if hasattr(tab, "to_dict") else tab
    if hasattr(tab, "to_dict"):
        groups = list(tab.index)
        for r, g in zip(recs, groups):
            r["group"] = g
    level = _plots._pair_level(expl)
    out = []
    for r in recs:
        idx = r.get("index")
        idx = None if idx is None or (isinstance(idx, float) and not np.isfinite(idx)) else _plots._z(idx, level)
        row = dict(units=tuple(int(p) for p in r["players"]), absent=_plots._z(r["absent"], level),
                   present=_plots._z(r["present"], level), index=idx)
        if row["absent"] or row["present"] or row["index"]:
            out.append(row)
    after = 0 if expl._extra_raw is None else len(expl._extra_raw)
    how = tab.attrs.get("groups", "") if hasattr(tab, "attrs") else ""
    return out, after - before, how


@dataclass
class _Ledger:
    """A block of dumbbell rows, one per group of units (pairs or triples), with an excerpt per row."""
    kind: str             # 'pair' or 'triple'
    view: str
    rows: list
    others: dict | None
    legend: list
    heading: str
    axis: str
    columns: list = field(default_factory=list)
    col_roles: list = field(default_factory=list)


def _make_ledger(expl, kind: str, rows: list, others: dict | None, annotations: bool, view: str,
                 tri_labels: dict | None = None) -> _Ledger:
    g = expl.guarantees if kind == "pair" else (tri_labels or {})
    sub = (lambda key: g.get(key) if annotations else None)
    if kind == "pair":
        legend = [_style.LegendEntry("open", "others absent", sub("pair_absent")),
                  _style.LegendEntry("filled", "others present", sub("pair_present")),
                  _style.LegendEntry("index", "pair index", sub("pair_index"))]
        heading = "Largest pair interactions"
        axis = f"Pair effect on {with_article(_plots._short(expl))}"
    else:
        legend = [_style.LegendEntry("open", "others absent", sub("absent")),
                  _style.LegendEntry("filled", "others present", sub("present"))]
        if any(r["index"] is not None for r in rows):
            legend.append(_style.LegendEntry("index", "triple index", sub("index")))
        heading = "Largest three-way interactions"
        axis = f"Three-way effect on {with_article(_plots._short(expl))}"
    cols, roles = [], []
    for head, key in (("absent", "absent"), ("present", "present"), ("index", "index")):
        if all(r[key] is None for r in rows):
            continue
        cols.append((head, [fmt_sig(r[key], 2, signed=True) if r[key] is not None else "" for r in rows]))
        roles.append(key)
    return _Ledger(kind, view, rows, others, legend, heading, axis, cols, roles)


def _ledger_names(expl, units) -> str:
    return " × ".join(expl.feature_names[u] for u in units)


def _ledger_cols(led: _Ledger) -> tuple:
    """(the 'other pairs' row or None, the columns with its sum under the last one, weights, inks)."""
    extra_txt = None
    if led.others:
        word = "pair" if led.others["r"] == 1 else "pairs"
        extra_txt = (f"{led.others['r']:,} other {word} (sum)", fmt_sig(led.others["sum"], 2, signed=True))
    cols = [(h, list(v) + ([extra_txt[1]] if extra_txt and c == len(led.columns) - 1 else []))
            for c, (h, v) in enumerate(led.columns)]
    weights = ["semibold" if r == "index" else "normal" for r in led.col_roles]
    inks = ["ink" if r == "index" else "ink2" for r in led.col_roles]
    return extra_txt, cols, weights, inks


def _ledger_geom(canvas, led: _Ledger, expl, names_only: bool) -> dict:
    """The horizontal layout of a ledger block: label column width (names and excerpt, or names only),
    labels above the rows when the column would be too narrow, number column widths and gap, the plot's
    left edge and width, and its x limits."""
    sc = canvas.scale
    x0, cw = canvas.margin, canvas.content_width
    media = expl.media
    extra_txt, cols, weights, inks = _ledger_cols(led)
    gap_px = _style.MARK_PX["column_gap"]
    ws, cols_w = _style.columns_width(sc, cols, weights=weights, gap_px=gap_px)
    if sc.floor > 0 and cw - cols_w - 1.2 < 1.0:
        gap_px = 8.0
        ws, cols_w = _style.columns_width(sc, cols, weights=weights, gap_px=gap_px)
    lgap = sc.inch(_style.MARK_PX["label_gap"])
    size_n, size_e = sc.size("label"), sc.size("value")
    natural = max([_measure(_ledger_names(expl, r["units"]), size_n) for r in led.rows] + [0.0])
    budget = min(_style.label_budget(canvas.width), 3.4, cw - lgap - cols_w - 1.2)
    above = budget < _ABOVE_BELOW_IN
    if above:
        label_w = cw
    elif names_only:
        label_w = min(budget, natural)
    else:
        exc_need = max([_measure(" ".join(media.input.split()), size_e)] + [natural])
        label_w = min(budget, max(natural, min(exc_need, budget)))
    pts = [0.0] + [r[k] for r in led.rows for k in ("absent", "present", "index") if r[k] is not None]
    g = dict(ws=ws, gap_px=gap_px, cols_w=cols_w, above=above, label_w=label_w, budget=budget, pts=pts,
             names_only=names_only)
    _ledger_place(g, x0, cw, lgap, sc)
    return g


def _ledger_place(g: dict, x0: float, cw: float, lgap: float, sc) -> None:
    if g["above"]:
        g["plot_left"], g["plot_w"] = x0, cw - g["cols_w"]
    else:
        g["plot_left"] = x0 + g["label_w"] + lgap
        g["plot_w"] = cw - g["label_w"] - lgap - g["cols_w"]
    dot = sc.inch(0.5 * _style.MARK_PX["dot"] + 2)
    g["lim"] = _style.fit_xlim(g["pts"], g["plot_w"], pad=dot)


def _share_ledger_geoms(canvas, geoms: list[dict]) -> None:
    """One x scale for ledger blocks drawn one under the other (pairs, then triples: the same marks):
    one label column, number columns of one total width (a wider gap in the narrower block), so the
    plots have the same left edge and width, and limits fitted to every block's points."""
    if len(geoms) < 2:
        return
    sc = canvas.scale
    x0, cw = canvas.margin, canvas.content_width
    lgap = sc.inch(_style.MARK_PX["label_gap"])
    above = any(g["above"] for g in geoms)
    label_w = cw if above else min(max(g["label_w"] for g in geoms), min(g["budget"] for g in geoms))
    target = max(g["cols_w"] for g in geoms)
    pts = [p for g in geoms for p in g["pts"]]
    for g in geoms:
        if g["ws"] and g["cols_w"] < target - 1e-9:
            g["gap_px"] += (target - g["cols_w"]) / sc.inch(1.0) / len(g["ws"])
        g["cols_w"] = target
        g["above"], g["label_w"], g["pts"] = above, label_w, pts
        _ledger_place(g, x0, cw, lgap, sc)


def _draw_ledger(canvas, y: float, led: _Ledger, expl, *, first: bool, heading: bool = True,
                 geom: dict | None = None, names_only: bool = False) -> tuple[float, list]:
    """Draw a ledger block at y on the canvas: heading, legend row, rows (names and excerpt left of the
    marks, or above them when the label column would be narrower than _ABOVE_BELOW_IN; names only when
    `names_only`, the user's names of the units), the dumbbells, the number columns, an 'other pairs'
    row, the ticks and the axis title. `geom` (_ledger_geom, shared by _share_ledger_geoms) fixes the
    horizontal layout. Returns (y below, shortened)."""
    sc, t = canvas.scale, canvas.tokens
    x0, cw = canvas.margin, canvas.content_width
    media = expl.media
    view = led.view
    shortened: list = []
    g = geom if geom is not None else _ledger_geom(canvas, led, expl, names_only)
    names_only = g["names_only"]
    if not first:
        y += sc.space(_style._SPACE_PX["section"])
    if heading:
        y = _style.title_block(canvas, x0, y, cw, led.heading, view=view, title_role="section")
        y += sc.space(8.0)
    y = _style.legend_row(canvas, x0, y, cw, led.legend, view=view)
    y += sc.space(_style._SPACE_PX["after_legend"])
    extra_txt, cols, weights, inks = _ledger_cols(led)
    ws, gap_px, above, label_w = g["ws"], g["gap_px"], g["above"], g["label_w"]
    plot_left, plot_w, lim = g["plot_left"], g["plot_w"], g["lim"]
    size_n, size_e = sc.size("label"), sc.size("value")
    compact = sc.compact
    if above:
        pitch = _LEDGER_PX["above_pitch_compact" if compact else "above_pitch"]
        if names_only:
            pitch = _LEDGER_PX["names_above_compact" if compact else "names_above"]
    else:
        pitch = _LEDGER_PX["pitch_compact" if compact else "pitch"]
        if names_only:
            pitch = _LEDGER_PX["names_pitch_compact" if compact else "names_pitch"]
    n_rows = len(led.rows) + (1 if extra_txt else 0)
    extra_px = (_LEDGER_PX["pitch_compact" if compact else "pitch"] * 0.75) if above else pitch
    h_px = len(led.rows) * pitch + (extra_px if extra_txt else 0.0)
    y += sc.space(_plots._PX["above_columns"] - _style._SPACE_PX["after_legend"] + 6)
    P = canvas.panel(plot_left, y, plot_w, sc.inch(h_px), xlim=lim, ylim=(h_px, 0.0))
    _style.set_xticks(P, zero=True, view=view)
    ref = _LEDGER_PX["above_pitch"]
    mark = _LEDGER_PX["mark"] if not names_only else _LEDGER_PX["names_mark"]
    if above:
        centres = [k * pitch + mark * (pitch / (ref if not names_only else _LEDGER_PX["names_above"]))
                   for k in range(len(led.rows))]
        if extra_txt:
            centres.append(len(led.rows) * pitch + 0.5 * extra_px)
    else:
        centres = [(k + 0.5) * pitch for k in range(n_rows)]
    for r, c in zip(led.rows, centres):
        arts = _style.dumbbell(P, c, r["absent"], r["present"], r["index"], view=view, key=tuple(r["units"]))
        for art in arts:                 # the open circle on top: where both ends are equal, both stay visible
            if art.get_gid() == _style.gid(view, "absent", tuple(r["units"])):
                art.set_zorder(6)
    # labels: names (ink) and an excerpt (muted, units marked); the user's names alone when they name the units
    names = [_ledger_names(expl, r["units"]) for r in led.rows]
    fitted = _style.fit_row_labels([(nm, None) for nm in names], label_w, scale=sc)
    shortened += fitted.shortened
    lh_n = sc.inch(_style.TYPE_PX["label"] * 1.2)
    for k, (r, (nm, _)) in enumerate(zip(led.rows, fitted.labels)):
        key = tuple(r["units"])
        if names_only:
            yn = (y + sc.inch(centres[k] - mark * (pitch / _LEDGER_PX["names_above"]) + _LEDGER_PX["names"]
                              * (pitch / _LEDGER_PX["names_above"])) if above else y + sc.inch(centres[k]))
            ye = yn
        elif above:
            yn = y + sc.inch(centres[k] - _LEDGER_PX["mark"] * (pitch / ref)
                             + _LEDGER_PX["names"] * (pitch / ref))
            ye = y + sc.inch(centres[k] - _LEDGER_PX["mark"] * (pitch / ref)
                             + _LEDGER_PX["excerpt"] * (pitch / ref))
        else:
            yc = y + sc.inch(centres[k])
            yn, ye = yc - 0.5 * lh_n, yc + 0.5 * lh_n
        canvas.text(x0, yn, nm, "label", ink="ink", va="center", view=view, gid_role="label", key=(*key, "names"),
                    **({"path_effects": _halo(canvas)} if above else {}))
        widths = [_measure(nm, size_n)]
        if not names_only:
            ps = _excerpt(media.input, media.players, r["units"], label_w, size_e)
            _draw_pieces(canvas, x0, ye, ps, "value", view=view, key=key, halo=above)
            widths.append(_pieces_width(ps, size_e))
        if above:                        # the label lines knock out the grid and zero lines they cross
            _knockout(canvas, x0, yn, ye, widths, view, (*key, "knockout"), top=y if k == 0 else None)
    if extra_txt:
        yc = y + sc.inch(centres[-1])
        canvas.text(x0, yc, extra_txt[0], "label", ink="ink2", va="center", view=view, gid_role="label",
                    key=("others", "label"), **({"path_effects": _halo(canvas)} if above else {}))
        if above:
            _knockout(canvas, x0, yc, yc, [_measure(extra_txt[0], size_n)], view, ("others", "knockout"))
    # number columns at the right of the panel
    arts = _style.number_columns(P, centres[:len(led.rows)], led.columns, weights=weights, inks=inks, view=view,
                                 widths=ws, gap_px=gap_px)
    per = len(led.rows) + 1
    for c in range(len(led.columns)):
        block = arts[c * per:(c + 1) * per]
        block[0].set_gid(_style.gid(view, "header", led.col_roles[c]))
        for rr, a in enumerate(block[1:]):
            a.set_gid(_style.gid(view, led.col_roles[c], (*led.rows[rr]["units"], "value")))
    if extra_txt:
        right_px = sum(gap_px + w / sc.inch(1) for w in ws)
        P.annotate(extra_txt[1], (1.0, centres[-1]), xycoords=("axes fraction", "data"), offset=(right_px, 0.0),
                   role="value", ink="muted", ha="right", va="center", view=view, gid_role="index", key="others")
    _style.axis_title(P, led.axis, view=view)
    return y + sc.inch(h_px) + _style.axis_space(sc), shortened


def _pieces_width(ps, size: float) -> float:
    space = max(_measure("x x", size) - _measure("xx", size), 1e-3)
    return sum(space if k == "space" else _measure(s, size, "semibold" if k == "mark" else "normal") for s, k in ps)


def _knockout(canvas, x0: float, y_first: float, y_last: float, widths: Sequence[float], view: str, key, *,
              top: float | None = None) -> None:
    """A surface-coloured band behind label lines centred at y_first..y_last (a ledger with labels above
    its rows): the vertical grid and zero lines stop at the label instead of running between its letters
    (a halo alone masks only the glyphs)."""
    sc = canvas.scale
    pad = sc.inch(3.0)
    half = 0.5 * sc.inch(_style.TYPE_PX["label"] * 1.25)
    y0 = y_first - half if top is None else min(top, y_first - half)       # the first row: from the panel's top
    canvas.rect(x0 - pad, y0, max(widths) + 2 * pad, (y_last + half) - y0, canvas.tokens.surface,
                z=2.5, view=view, gid_role="rule", key=key)


def _halo(frame):
    pe = optional_import("matplotlib.patheffects", "plot")
    return [pe.withStroke(linewidth=frame.scale.pt(3.0), foreground=frame.tokens.surface)]


# ------------------------------------------------------------------ words for titles and notes
def _t_levels(expl) -> tuple[str, str]:
    return _plots._levels(expl)


def _t_head(expl, kind: str) -> tuple[str, str]:
    vn, v0 = _t_levels(expl)
    out = expl.media.output or expl.output_label
    title = f"{_t_cap(out)}: {vn} for this text, against {v0} with every {kind} absent"
    diff = _plots._fmt_difference([expl.prediction, expl.baseline], expl.difference)
    sub = (f"Each {kind} highlighted by how much it moves {with_article(_plots._short(expl))} (warm raises it, cool lowers "
           f"it; {diff} in all); the bar under each {kind} is its contribution, all on one scale")
    return title, sub


def _top_words(expl, values: np.ndarray, k: int = 6) -> str:
    order = [int(i) for i in np.argsort(-np.abs(values), kind="stable") if values[i] != 0.0][:k]
    if not order:
        return "No contribution above the rounding level"
    items = [f"{expl.feature_names[i]} {fmt_sig(values[i], 2, signed=True)}" for i in order]
    return "Largest contributions: " + (", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else items[0])


def _top_pairs_words(rows: list, expl, kind: str = "pair", k: int = 3) -> str:
    items = []
    for r in rows[:k]:
        nm = _ledger_names(expl, r["units"])
        bits = []
        if r["index"] is not None:
            bits.append(f"index {fmt_sig(r['index'], 2, signed=True)}")
        bits.append(f"others absent {fmt_sig(r['absent'], 2, signed=True)}")
        bits.append(f"present {fmt_sig(r['present'], 2, signed=True)}")
        items.append(f"{nm} ({', '.join(bits)})")
    head = "Largest pairs: " if kind == "pair" else "Largest triples: "
    return head + "; ".join(items) if items else ""


def _kind(media) -> str:
    return media.player_kind or "unit"


# ------------------------------------------------------------------ the composite
@_keeps_layout
def text_plot(expl, *, top: int = 8, share: float = 0.9, triples: bool = False, top_triples: int = 4,
              bars: bool = True, ax=None, width: float | None = None, compact: bool = False, title: bool = True,
              theme: Theme = "auto", show: bool = False, annotations: bool = False, notes: bool = True):
    """The composite of a text explanation: the highlighted text, then the pair ledger.

    The text is wrapped to the figure width; each unit (word, sentence or span) is highlighted in
    the direction colour (warm raises the output, cool lowers it) with a fill whose share of the
    colour is proportional to the unit's \\|value\\| (at most 0.6, so the text stays readable), and
    a small bar under it whose length is the value on one scale for all units (bars counter the
    bias of long words; a positive bar sits above the hairline zero, a negative one below it).
    Punctuation and text outside every unit are drawn in muted ink. Below, "Largest pair
    interactions": one dumbbell row per pair (others absent, others present, pair index) with the
    three numbers, each labelled with the two units' names and an excerpt of the text in which they
    are marked. ``triples=True`` adds the largest three-way interactions.

    Parameters
    ----------
    expl : Explanation
        A text explanation (``expl.media.modality == "text"``).
    top : int, default 8
        Most pairs in the ledger.
    share : float, default 0.9
        The ledger shows the fewest pairs whose \\|index\\| reach this share of the total.
    triples : bool, default False
        Also draw the largest three-way interactions (``expl.interactions(order=3)``). With a
        rule that did not evaluate every coalition this evaluates two coalitions per candidate
        triple with the kept game (the notes say how many).
    top_triples : int, default 4
        Most triples drawn.
    bars : bool, default True
        Draw the bar under each unit.
    ax : Axes or sequence of Axes, optional
        Draw into the caller's axes: the text into the first, the pair ledger into the second.
    width : float, optional
        Figure width in inches (6.5 a page, 3.3 a column); the type keeps its size, the text wraps.
    compact : bool, default False
        Tighter lines and rows (for a paper).
    title : bool, default True
        Draw the title and subtitle (the notes keep them when False).
    theme : {"auto", "light", "dark"}, default "auto"
    show : bool, default False
    annotations : bool, default False
        Draw the guarantee words, the short text and the verdict into the figure.
    notes : bool, default True
        Print the notes (also ``fig.notes``): what is drawn, the game (players, removal,
        output), the method, the guarantees, the verdict, and the largest units and pairs in words.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        Not a text explanation; ``width`` below 3 in; ``ax`` with the wrong number of Axes.
    TypeError
        An unknown keyword.
    OptionalDependencyError
        matplotlib is not installed (an ``ImportError``).

    Notes
    -----
    No model call, except ``triples=True`` under a rule (two coalitions per candidate triple, with
    the kept game). Read the highlights and bars under the values' guarantee label, which holds
    for the game defined by these players, this removal and this output. Right-to-left scripts
    are not supported (drawn left to right in stored order); characters without a glyph in the
    fonts (most emoji) are drawn as empty boxes; the notes say both.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np, shapcub
    >>> def score(texts):
    ...     w = [set(t.split()) for t in texts]
    ...     return np.array([1.0 * ("good" in s) - 2.0 * ({"not", "good"} <= s) for s in w])
    >>> expl = shapcub.explain_text(score, "the plot was not good at all", removal="delete")
    >>> fig = expl.plot(notes=False)
    >>> "Largest pairs: not × good (index −2.0" in " ".join(fig.notes.split())
    True
    """
    media = _t_check_text(expl)
    width = _t_width(width, "plot", ax)
    compact = _style._check_compact(compact, ax)
    kind = _kind(media)
    t = _style.resolve_theme(theme)
    values = _t_values(expl)
    vmax = float(np.max(np.abs(values))) if values.size else 0.0
    head, sub = _t_head(expl, kind)
    if not bars:
        sub = sub.split(";")[0].replace(" (warm", "; warm").replace(" in all)", " in all")
        sub = (f"Each {kind} highlighted by how much it moves {with_article(_plots._short(expl))}: warm raises it, cool "
               f"lowers it ({_plots._fmt_difference([expl.prediction, expl.baseline], expl.difference)} in all)")
    extras = [_top_words(expl, values)]
    named = bool(_user_named(expl)[0])        # the user named the units: rows by name, names tagged in the text
    with_ledger = _plots._ledger_available(expl) and not _plots._pairs_negligible(expl)[0]
    pair_rows, others = (_group_rows_pairs(expl, top, share) if with_ledger else ([], None))
    if pair_rows:
        extras.append(_top_pairs_words(pair_rows, expl))
        if others:
            extras.append(_plots._others_line(others))
    elif expl.pair_index is not None and _plots._pairs_negligible(expl)[0]:
        extras.append(_plots._no_pairs_line(expl))
    tri_rows, tri_extra, tri_how, tri_labels = [], 0, "", {}
    if triples:
        if len(expl.feature_names) < 3:
            extras.append("No triples: the text has fewer than 3 units")
        else:
            from . import higher as _higher
            tri_rows, tri_extra, tri_how = _group_rows_triples(expl, int(top_triples))
            tri_labels = _higher._labels(expl, _higher.has_all_coalitions(expl))
            if tri_rows:
                extras.append(_top_pairs_words(tri_rows, expl, "triple"))
            if tri_how:
                extras.append(f"Triples: {tri_how}")
            if tri_extra:
                extras.append(f"The triples needed {tri_extra} more model evaluations (of the kept game), now "
                              "stored with the explanation")
            if tri_labels:
                extras.append(_notes.triple_guarantee(expl, _TripleLabels(tri_labels)))
    first = [e for e in extras if "more model evaluations" in e or e.startswith("Guaranteed")]
    extras = first + _script_notes(media.input) + [e for e in extras if e not in first]
    shortened: list = []
    with _style.rc(t), _quiet_glyphs():
        if ax is not None:
            fig, more = _text_plot_into_axes(expl, ax, values, vmax, head if title else None, sub, pair_rows,
                                             others, t, bars, annotations, top, share, kind)
            shortened += more
        else:
            canvas = _t_canvas(width, compact, t)
            sc = canvas.scale
            x0, cw = canvas.margin, canvas.content_width
            y = canvas.margin
            if title:
                y = _style.title_block(canvas, x0, y, cw, head, sub, view="plot")
                y += sc.space(_plots._PX["after_title"])
            if vmax > 0:
                y = _draw_key(canvas, x0, y, cw, vmax, kind, bars=bars, view="text",
                              sub=expl.guarantees.get("values") if annotations else None,
                              full=_bar_full(media, values, vmax, sc))
                y += sc.space(_style._SPACE_PX["after_legend"])
            y = _text_block(canvas, x0, y, cw, expl, values, vmax, bars=bars, view="text", tags=named)
            leds = []
            if pair_rows:
                leds.append(_make_ledger(expl, "pair", pair_rows, others, annotations, "ledger"))
            if tri_rows:
                leds.append(_make_ledger(expl, "triple", tri_rows, None, annotations, "triples", tri_labels))
            geoms = [_ledger_geom(canvas, led, expl, named) for led in leds]
            _share_ledger_geoms(canvas, geoms)          # pairs and triples on one x scale
            for led, g in zip(leds, geoms):
                y, more = _draw_ledger(canvas, y, led, expl, first=False, geom=g)
                shortened += more
            if annotations:
                y = _plots._annotate(canvas, x0, y, cw, expl)
            fig = canvas.close(y)
    shows = (f"the text with each {kind} highlighted by its contribution"
             + (" and a bar of its value under it" if bars and vmax > 0 else "")
             + (", then the largest pair interactions" if pair_rows else "")
             + (", then the largest three-way interactions" if tri_rows else ""))
    text = _notes.local_notes(expl, "plot", truncated=shortened, shows=shows, extras=_sentences(extras),
                              title=None if title else _notes.header_line(head, sub))
    _notes.emit(fig, text, notes)
    return _style.finish(fig, show=show)


@dataclass
class _TripleLabels:
    guarantees: dict


def _bar_full(media, values: np.ndarray, vmax: float, sc) -> float:
    """Length in inches of the bar of the largest |value| (one scale for every bar). A bar longer than its
    unit pushes the next unit to the right (a bar never runs under another unit), which opens uneven
    gaps between words; so the scale is the largest at which every bar fits under its unit plus the
    space after it, between _T_PX['bar_min'] and _T_PX['bar_max'] px (a short word with the largest
    value, e.g. 'not', sets it)."""
    lo, hi = sc.inch(_T_PX["bar_min"]), sc.inch(_T_PX["bar_max"])
    if vmax <= 0:
        return hi
    size = sc.font(_T_PX["text"])
    space = max(_measure("x x", size) - _measure("xx", size), 1e-3)
    room = space - sc.inch(_T_PX["bar_next"])
    full = hi
    text = media.input
    for u, (a, b) in enumerate(np.asarray(media.players)):
        v = abs(float(values[u])) / vmax
        if v <= 0:
            continue
        unit = text[int(a):int(b)].split("\n")[0]
        full = min(full, (_measure(unit, size) + room) / v)
    return float(min(max(full, lo), hi))


def _text_block(canvas, x0: float, y: float, cw: float, expl, values: np.ndarray, vmax: float, *, bars: bool,
                view: str, tags: bool = False) -> float:
    """The highlighted text with its bars at y on a Frame; returns the y below it. `tags`: each unit's
    name (the user's names) in small muted type just above the start of the unit (_unit_tags)."""
    sc = canvas.scale
    media = expl.media
    size = sc.font(_T_PX["text"])
    cls = _unit_classes(media.input, media.players)
    blen = {}
    if bars and vmax > 0:
        full = _bar_full(media, values, vmax, sc)
        blen = {u: full * values[u] / vmax for u in range(len(values))}
    elif bars:
        blen = {u: 0.0 for u in range(len(values))}
    L = _layout_text(media.input, cls, cw, size, bars=blen if bars else None, gap_next=sc.inch(_T_PX["bar_next"]))
    placed, bands = _unit_tags(L, [str(s) for s in expl.feature_names], cw, sc) if tags else ([], None)
    geo = _line_geometry(L, sc, bars=bars, bands=bands)
    _draw_text_block(canvas, x0, y, L, geo, values=values, vmax=vmax, bar_len=blen if bars else None, view=view)
    for u, ln, xt, s in placed:
        canvas.text(x0 + xt, y + geo.top[ln] - sc.inch(_T_PX["tag_gap"]), s, "small", ink="muted", va="bottom",
                    view=view, gid_role="label", key=("tag", u))
    canvas.fig._shapcub_text_layout = L
    return y + geo.height


def _unit_tags(L: _TextLayout, names: Sequence[str], width: float, sc) -> tuple[list, list[float]]:
    """Name tags of the units of a laid-out text: (unit, line, x, text) with x at the start of the unit's
    first fragment, kept inside the line and apart from the tag before it on the same line (moved left
    when it would run past the next tag or the edge, cut in the middle as a last resort), and the room
    each line needs above it (a band of small type on the lines where a unit starts). The horizontal
    layout of the text is not touched."""
    size = sc.size("small")
    gap = sc.inch(8.0)
    first: dict[int, _Frag] = {}
    for f in L.frags:
        if f.cls >= 0 and f.cls not in first:
            first[f.cls] = f
    by_line: dict[int, list] = {}
    for u, f in first.items():
        if u < len(names):
            by_line.setdefault(f.line, []).append((f.x, u))
    placed = []
    for ln, items in by_line.items():
        items.sort()
        prev_right = -np.inf
        for q, (x, u) in enumerate(items):
            right = items[q + 1][0] - gap if q + 1 < len(items) else width
            s = names[u]
            w = _measure(s, size)
            left = max(x, prev_right + gap, 0.0)
            if left + w > right:
                left = max(right - w, prev_right + gap, 0.0)
            room = right - left
            if w > room:
                s = _style._cut_middle(s, max(room, 0.0), size)
                w = _measure(s, size)
                if not s.strip("…") or w > room + 1e-9:
                    continue
            placed.append((u, ln, float(left), s))
            prev_right = left + w
    bands = [0.0] * L.lines
    for u, ln, _, _ in placed:
        bands[ln] = sc.line("small", 1.05) + sc.inch(_T_PX["tag_gap"])
    return placed, bands


def _text_plot_into_axes(expl, ax, values, vmax, head, sub, pair_rows, others, t, bars, annotations, top, share,
                         kind):
    """ax=: the text (with its title and key) into the first axes, the pair ledger into the second
    (the tabular ledger section, names as labels)."""
    axes = list(ax) if isinstance(ax, (list, tuple, np.ndarray)) else [ax]
    need = 2 if pair_rows else 1
    if len(axes) != need:
        raise ValueError(f"this explanation's composite has {need} panel(s); pass ax= as a sequence of {need} Axes")
    a0 = axes[0]
    fig = a0.figure
    sc = _style.Scale.of(fig)
    _style.style_axes(a0, t, sc)
    a0.set_xticks([])
    a0.grid(False)
    if fig.get_layout_engine() is not None:
        fig.draw_without_rendering()
    frame = _style.Frame.on_axes(a0, t, sc)
    w = a0.get_position().width * fig.get_figwidth()
    y = 0.0
    if head is not None:
        y = _style.title_block(frame, 0.0, y, w, head, sub, view="plot", title_role="section" if w < 5.5 else "title")
        y += sc.space(_plots._PX["after_title"])
    if vmax > 0:
        y = _draw_key(frame, 0.0, y, w, vmax, kind, bars=bars, view="text",
                      full=_bar_full(expl.media, values, vmax, sc))
        y += sc.space(_style._SPACE_PX["after_legend"])
    _text_block(frame, 0.0, y, w, expl, values, vmax, bars=bars, view="text", tags=bool(_user_named(expl)[0]))
    shortened: list = []
    if pair_rows:
        sec = _plots._pairs_section(expl, top, share, annotations)
        built = _plots._into_axes([axes[1]], [sec], None, "", expl, t, annotations, None)
        shortened += built.shortened
    return fig, shortened


# ------------------------------------------------------------------ arcs
def _arc_points(xa: float, xb: float, base: float, h: float, k: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """A half ellipse from (xa, base) to (xb, base) rising h inches (y downwards)."""
    th = np.linspace(np.pi, 0.0, k)
    cx, rx = 0.5 * (xa + xb), 0.5 * (xb - xa)
    return cx + rx * np.cos(th), base - h * np.sin(th)


def _half_arc(x: float, edge: float, base: float, h: float, corner: float = 0.08,
              k: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Half of an arc between lines: a stem from (x, base) up to height h, a rounded corner of radius
    `corner` inches (at most h / 2) and a straight run at that height to x = edge (y downwards)."""
    s = 1.0 if edge >= x else -1.0
    r = max(min(corner, 0.5 * h, abs(edge - x)), 1e-4)
    th = np.linspace(0.0, np.pi / 2, k)
    xs = x + s * r * (1 - np.cos(th))
    ys = base - (h - r) - r * np.sin(th)
    return np.concatenate([[x], xs, [edge]]), np.concatenate([[base], ys, [base - h]])


@_keeps_layout
def text_arcs(expl, *, top: int = 6, min_share: float = 0.1, ax=None, width: float | None = None,
              compact: bool = False, title: bool = True, theme: Theme = "auto", show: bool = False,
              annotations: bool = False, notes: bool = True):
    """The largest pair interactions as arcs over the text.

    Each arc joins two units; its width is proportional to the pair index's absolute value and
    its colour is the index's direction (warm: the pair together adds to the output beyond the two
    units' separate effects; cool: it takes away). The value is printed at the top of the arc.
    Only pairs above the rounding level and at least ``min_share`` of the largest are drawn, at
    most ``top``. On a wrapped text, two units on different lines are joined by two halves of one
    arc: one leaves the first unit towards the right edge of the text, the other comes in from the
    left edge to the second; each half carries the value and the partner's name.

    Parameters
    ----------
    expl : Explanation
        A text explanation with pair indices.
    top : int, default 6
        Most arcs.
    min_share : float, default 0.1
        Smallest \\|index\\| drawn, as a share of the largest.
    ax, width, compact, title, theme, show, annotations, notes
        As in :func:`text_plot`.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        Not a text explanation, or one without pair indices; ``width`` below 3 in.
    OptionalDependencyError
        matplotlib is not installed (an ``ImportError``).

    Notes
    -----
    No model call. The pair index's guarantee label (in the notes) holds for the game defined by
    these players, this removal and this output; ``expl.plot()`` gives each pair's two contexts.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np, shapcub
    >>> def score(texts):
    ...     w = [set(t.split()) for t in texts]
    ...     return np.array([1.0 * ("good" in s) - 2.0 * ({"not", "good"} <= s) for s in w])
    >>> expl = shapcub.explain_text(score, "the plot was not good at all", removal="delete")
    >>> fig = expl.plot.arcs(notes=False)
    >>> "not × good" in fig.notes
    True
    """
    media = _t_check_text(expl)
    if expl.pair_index is None:
        raise _plots.pair_error(expl)
    width = _t_width(width, "arcs", ax)
    compact = _style._check_compact(compact, ax)
    t = _style.resolve_theme(theme)
    n = len(expl.feature_names)
    level = _plots._pair_level(expl)
    P_ = np.asarray(expl.pair_index, dtype=np.float64)
    iu, ju = np.triu_indices(n, 1)
    vals = P_[iu, ju]
    order = np.argsort(-np.abs(vals), kind="stable")
    big = float(np.abs(vals).max()) if vals.size else 0.0
    pairs = [(int(iu[o]), int(ju[o]), float(vals[o])) for o in order
             if abs(vals[o]) >= level and abs(vals[o]) >= min_share * big and big > 0][:int(top)]
    kind = _kind(media)
    if pairs:
        a, b, v = pairs[0]
        head = f"Strongest pair: {expl.feature_names[a]} × {expl.feature_names[b]}, index {fmt_sig(v, 2, signed=True)}"
    else:
        head = "No pair interaction above the rounding level"
    sub = (f"Pair indices on {with_article(_plots._short(expl))} as arcs between {kind}s: width by size, warm when the pair "
           f"adds to it, cool when it takes away")
    extras = []
    if pairs:
        extras.append("Arcs: " + "; ".join(f"{expl.feature_names[a]} × {expl.feature_names[b]} "
                                           f"{fmt_sig(v, 2, signed=True)}" for a, b, v in pairs))
        rest = len([1 for o in order if abs(vals[o]) >= level]) - len(pairs)
        if rest > 0:
            extras.append(f"{rest} smaller pair(s) above the rounding level are not drawn (top={top}, "
                          f"min_share={min_share:g}); expl.plot() lists them")
    else:
        extras.append(_plots._no_pairs_line(expl))
    extras += _script_notes(media.input)
    with _style.rc(t), _quiet_glyphs():
        frame, canvas, w = _frame_for(ax, width, compact, t)
        sc = frame.scale
        x0 = canvas.margin if canvas is not None else 0.0
        y = canvas.margin if canvas is not None else 0.0
        if title:
            y = _style.title_block(frame, x0, y, w, head, sub, view="plot",
                                   title_role="title" if canvas is not None or w >= 5.5 else "section")
            y += sc.space(_plots._PX["after_title"])
        if pairs:
            y = _arc_key(frame, x0, y, w, big, view="arcs")
            y += sc.space(_style._SPACE_PX["after_legend"])
        y, crossing = _draw_arcs(frame, x0, y, w, expl, pairs, big)
        if crossing:
            extras.insert(1, f"{crossing} arc(s) join {kind}s on different lines: each is drawn as two halves of "
                             "one colour and width, from the first unit to the right edge and from the left edge "
                             "to the second")
        if annotations and canvas is not None:
            y = _plots._annotate(canvas, x0, y, w, expl)
        fig = canvas.close(y) if canvas is not None else frame.fig
    text = _notes.local_notes(expl, "arcs", extras=_sentences(extras), title=None if title else _notes.header_line(head, sub))
    _notes.emit(fig, text, notes)
    return _style.finish(fig, show=show)


def _frame_for(ax, width, compact, t):
    """(frame, canvas or None, content width): a Canvas of ours, or a Frame on the caller's axes (its
    axis hidden; the view starts at the axes' top-left corner)."""
    if ax is None:
        canvas = _t_canvas(width, compact, t)
        return canvas, canvas, canvas.content_width
    a = ax[0] if isinstance(ax, (list, tuple, np.ndarray)) else ax
    fig = a.figure
    sc = _style.Scale.of(fig)
    _style.style_axes(a, t, sc)
    a.set_xticks([])
    a.grid(False)
    if fig.get_layout_engine() is not None:
        fig.draw_without_rendering()
    frame = _style.Frame.on_axes(a, t, sc)
    return frame, None, a.get_position().width * fig.get_figwidth()


def _arc_key(frame, x: float, y: float, width: float, big: float, *, view: str) -> float:
    """Legend row of the arcs: a warm and a cool arc sample and the width scale."""
    t = frame.tokens
    w_big = 1.0 + 3.0
    entries = [
        ("pair adds to the output", t.up, w_big),
        ("pair takes away", t.down, w_big),
    ]
    sc = frame.scale
    lh = sc.line("tick", 1.25)
    gapw = sc.inch(_style._SPACE_PX["legend_gap"])
    sw = sc.inch(22)
    widths = [sw + sc.inch(6) + frame.measure(lab, "tick") for lab, _, _ in entries]
    lines = _style._balanced_items(widths, gapw, width)
    for ln in lines:
        cx = x
        yc = y + 0.5 * lh
        for i in ln:
            lab, col, lw = entries[i]
            if i < 2:
                xs, ys = _arc_points(cx, cx + sw, yc + sc.inch(4), sc.inch(8))
                frame.polyline(xs, ys, col, lw, view=view, gid_role="legend", key=(i, "glyph"),
                               solid_capstyle="round")
            else:
                for k, ww in enumerate((1.0, 2.5, 4.0)):
                    frame.hline(cx + k * sw / 3, cx + (k + 0.8) * sw / 3, yc, t.ink2, ww, view=view,
                                gid_role="legend", key=(i, "glyph", k))
            frame.text(cx + sw + sc.inch(6), yc, lab, "tick", ink="ink2", va="center", view=view, gid_role="legend",
                       key=(i, "label"))
            cx += widths[i] + gapw
        y += lh + sc.space(_style._SPACE_PX["legend_line"])
    return y - sc.space(_style._SPACE_PX["legend_line"])


def _draw_arcs(frame, x0: float, y: float, cw: float, expl, pairs, big: float) -> tuple[float, int]:
    """Lay out the text, place the arcs above their lines (labels kept apart), draw; returns (y below,
    number of arcs between lines)."""
    sc, t = frame.scale, frame.tokens
    media = expl.media
    size = sc.font(_T_PX["text"])
    cls = _unit_classes(media.input, media.players)
    L = _layout_text(media.input, cls, cw, size)
    first = {}
    for k, f in enumerate(L.frags):
        if f.cls >= 0 and f.cls not in first:
            first[f.cls] = k
    # endpoints: spread over the middle of a unit when several arcs end on it
    ends: dict[int, list] = {}
    for p, (a, b, v) in enumerate(pairs):
        for u, other in ((a, b), (b, a)):
            ends.setdefault(u, []).append((p, other))
    end_x: dict[tuple[int, int], float] = {}
    for u, lst in ends.items():
        f = L.frags[first[u]]
        here = (f.line, f.x)

        def place(po, here=here):
            o = L.frags[first[po[1]]]
            d = (o.line - here[0]) * 1e3 + (o.x - here[1])
            return (0, abs(d)) if d < 0 else (1, -abs(d))
        lst.sort(key=place)
        m = len(lst)
        for q, (p, o) in enumerate(lst):
            frac = 0.5 if m == 1 else 0.2 + 0.6 * q / (m - 1)
            end_x[(p, u)] = f.x + frac * f.w
    label_h = sc.line("value", 1.15)
    hmin, hmax = sc.inch(_T_PX["arc_min"]), sc.inch(_T_PX["arc_max"])
    step = label_h * 0.5 + sc.inch(2)
    placed: dict[int, list] = {}           # line -> label boxes (x0, x1, top, bottom), heights above the line
    paths: dict[int, list] = {}            # line -> sampled arcs (xs, heights) already placed
    arcs = []
    crossing = 0

    def path_of(part, s0, s1, hh):
        if part == "both":
            xs, ys = _arc_points(s0, s1, 0.0, hh)
        elif part == "out":
            xs, ys = _half_arc(s0, s1, 0.0, hh)
        else:
            xs, ys = _half_arc(s1, s0, 0.0, hh)
        return np.asarray(xs), -np.asarray(ys)

    def hits(box, xs, hs, pad):
        inside = (xs >= box[0] - pad) & (xs <= box[1] + pad) & (hs >= box[3] - pad) & (hs <= box[2] + pad)
        return bool(np.any(inside))

    def overlap(b1, b2):
        return b1[0] < b2[1] and b2[0] < b1[1] and b1[3] < b2[2] and b2[3] < b1[2]

    # the segments to place: arcs within a line (inner first), then the halves of arcs between lines,
    # leaving halves with the rightmost stem lowest, arriving halves with the leftmost stem lowest, so
    # that no stem has to cross the run or the label of a lower half
    segs = []
    for p, (a, b, v) in enumerate(pairs):
        la, lb = L.frags[first[a]].line, L.frags[first[b]].line
        xa, xb = end_x[(p, a)], end_x[(p, b)]
        if la > lb or (la == lb and xa > xb):
            a, b, la, lb, xa, xb = b, a, lb, la, xb, xa
        val = fmt_sig(v, 2, signed=True)
        if la == lb:
            segs.append(((0, la, xb - xa), p, la, "both", xa, xb, val, v, a, b))
        else:
            crossing += 1
            segs.append(((1, la, -xa), p, la, "out", xa, cw, val, v, a, b))
            segs.append(((2, lb, xb), p, lb, "in", 0.0, xb, f"{val} with {expl.feature_names[a]}", v, a, b))
    segs.sort(key=lambda q: q[0])
    pad = sc.inch(1.5)
    for _, p, ln, part, s0, s1, lab, v, a, b in segs:
        if part == "both":
            h0 = hmin + (hmax - hmin) * min(abs(s1 - s0) / max(cw, 1e-9), 1.0)
            for q in arcs:                  # an arc stays above every arc it encloses on its line
                if q[1] == ln and q[2] == "both" and q[3] >= s0 - 1e-9 and q[4] <= s1 + 1e-9:
                    h0 = max(h0, q[5] + sc.inch(8))
        else:
            h0 = hmin + 0.35 * (hmax - hmin)
        if True:
            lw = frame.measure(lab, "value") + sc.inch(4)
            narrow = part == "both" and (s1 - s0) < lw + sc.inch(10)
            lift = (0.5 * label_h + sc.inch(2)) if narrow else 0.0
            if part == "both":
                cands = [0.5 * (s0 + s1)] + [0.5 * (s0 + s1) + f * lw for f in (-0.6, 0.6, -1.0, 1.0)]
            elif part == "out":            # the value ends the run at the right edge
                cands = [cw - lw / 2]
            else:                          # value and partner start the run at the left edge
                cands = [lw / 2]
            cands = [min(max(c, lw / 2), cw - lw / 2) for c in cands]
            hh = h0
            others_p = paths.get(ln, [])
            others_b = placed.get(ln, [])
            for _ in range(40):
                xs, hs = path_of(part, s0, s1, hh)
                if part != "both":           # a run to the margin keeps above every arc it passes
                    lo, hi = (s0, s1) if part == "out" else (0.0, s1)
                    top = max([float(np.max(q[1][(q[0] >= lo) & (q[0] <= hi)], initial=0.0)) for q in others_p]
                              + [0.0])
                    if top > 0 and hh < top + sc.inch(5):
                        hh = top + sc.inch(5)
                        continue
                top_part = hs >= (0.6 * hh if part == "both" else hh - 1e-9)
                if any(hits(bx, xs[top_part], hs[top_part], pad) for bx in others_b):
                    hh += step
                    continue
                found = None
                for cx in cands:
                    box = (cx - lw / 2, cx + lw / 2, hh + lift + 0.5 * label_h, hh + lift - 0.5 * label_h)
                    if any(overlap(box, q) for q in others_b):
                        continue
                    if any(hits(box, q[0], q[1], 0.0) for q in others_p):
                        continue
                    found = (cx, box)
                    break
                if found is None:
                    hh += step
                    continue
                break
            else:                               # crowded: keep the last height, label at the first place
                found = (cands[0], (cands[0] - lw / 2, cands[0] + lw / 2, hh + lift + 0.5 * label_h,
                                    hh + lift - 0.5 * label_h))
            cx, box = found
            placed.setdefault(ln, []).append(box)
            paths.setdefault(ln, []).append(path_of(part, s0, s1, hh))
            arcs.append((p, ln, part, s0, s1, hh, cx, lab, v, a, b, lift))
    arcs.sort(key=lambda q: q[0])
    bands = [0.0] * L.lines
    for ln, boxes in placed.items():
        bands[ln] = max(q[2] for q in boxes) + sc.inch(_T_PX["arc_band_gap"])
    geo = _line_geometry(L, sc, bars=False, bands=bands)
    _draw_text_block(frame, x0, y, L, geo, values=None, vmax=0.0, bar_len=None, view="arcs")
    for p, ln, part, s0, s1, hh, cx, lab, v, a, b, lift in arcs:
        base = y + geo.top[ln] - sc.inch(1.0)
        col = _style.direction_colour(t, v)
        lwp = 1.0 + 3.0 * abs(v) / big if big > 0 else 1.0
        if part == "both":
            xs, ys = _arc_points(x0 + s0, x0 + s1, base, hh)
            key = (a, b)
        elif part == "out":
            xs, ys = _half_arc(x0 + s0, x0 + s1, base, hh)
            key = (a, b, "out")
        else:
            xs, ys = _half_arc(x0 + s1, x0 + s0, base, hh)
            xs, ys = xs[::-1], ys[::-1]
            key = (a, b, "in")
        frame.polyline(xs, ys, col, lwp, view="arcs", gid_role="connector", key=key,
                       solid_capstyle="round" if part == "both" else "butt", zorder=4)
        frame.text(x0 + cx, base - hh - lift, lab, "value", ink="ink", ha="center", va="center", view="arcs",
                   gid_role="value", key=key, zorder=5,
                   bbox=dict(boxstyle=f"round,pad={0.18}", facecolor=t.surface, edgecolor="none", linewidth=0))
    frame.fig._shapcub_text_layout = L
    return y + geo.height, crossing


# ------------------------------------------------------------------ the cards (pair and triple)
@dataclass
class _Trace:
    """A rendered input traced back to the text: per character of `shown` its class (0 kept text, 1 a
    kept unit of the group, 2 text the removal put in, 4 what the removal made of a unit of the group),
    its position in the original text (-1 for text the removal put in), and the places where the
    removal deleted text: (position in `shown`, True when a unit of the group was deleted there)."""
    cls: np.ndarray
    orig: np.ndarray
    deleted: list


def _aligned_trace(original: str, shown: str, spans: np.ndarray, marked: Sequence[int]) -> _Trace:
    """_Trace by aligning `shown` with the original text (difflib): the fallback for a removal that
    cannot be traced exactly."""
    import difflib
    orig_cls = np.zeros(len(original), dtype=np.int64)
    for u in marked:
        orig_cls[int(spans[u, 0]):int(spans[u, 1])] = 1
    cls = np.full(len(shown), 2, dtype=np.int64)
    orig = np.full(len(shown), -1, dtype=np.int64)
    deleted = []
    sm = difflib.SequenceMatcher(None, shown, original, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            cls[i1:i2] = orig_cls[j1:j2]
            orig[i1:i2] = np.arange(j1, j2)
        elif op == "delete":
            cls[i1:i2] = 2
        elif op == "insert":
            if original[j1:j2].strip():
                deleted.append((i1, bool(np.any(orig_cls[j1:j2] == 1))))
        else:
            cls[i1:i2] = 2
            if original[j1:j2].strip() and not shown[i1:i2].strip():
                deleted.append((i1, bool(np.any(orig_cls[j1:j2] == 1))))
    return _Trace(cls, orig, _merge_deleted(deleted))


def _merge_deleted(deleted: list) -> list:
    out: dict[int, bool] = {}
    for d, g in deleted:
        out[d] = out.get(d, False) or bool(g)
    return sorted(out.items())


_PUA = 0xF0000                  # private-use plane: one code point per character of the text (tracing)


def _render_trace(media, coalition: np.ndarray, shown: str, marked: Sequence[int]) -> _Trace:
    """_Trace of `shown` (= media.render(coalition)), traced exactly: the built-in render is run again
    on a copy of the text in which every non-space character of a unit is replaced by its own
    private-use code point, so that each character of the result is known to come from a given place
    of the text, or from the removal. Falls back to aligning the strings (difflib) when the removal is
    not built in or the copy does not render alike."""
    import dataclasses as _dc
    import difflib
    from . import language as _language
    text, spans = media.input, np.asarray(media.players)
    mk = set(int(m) for m in marked)
    if len(text) < 0xFFFE:
        t2 = list(text)
        owner = {}
        for u in range(len(spans)):
            for q in range(int(spans[u, 0]), int(spans[u, 1])):
                if not text[q].isspace():
                    t2[q] = chr(_PUA + q)
                    owner[t2[q]] = (q, 1 if u in mk else 0)
        t2s = "".join(t2)
        try:
            rend = _language.renderer(_dc.replace(media, input=t2s, render=None, game=None))
            r2 = rend(np.asarray(coalition, dtype=bool)) if rend is not None else None
        except Exception:                 # not a removal we can trace: align instead
            r2 = None
        if r2 is not None and "".join(text[owner[ch][0]] if ch in owner else ch for ch in r2) == shown:
            cls = np.full(len(r2), 2, dtype=np.int64)
            orig = np.full(len(r2), -1, dtype=np.int64)
            deleted = []
            sm = difflib.SequenceMatcher(None, r2, t2s, autojunk=False)
            for op, i1, i2, j1, j2 in sm.get_opcodes():
                if op == "equal":
                    cls[i1:i2] = [owner[ch][1] if ch in owner else 0 for ch in r2[i1:i2]]
                    orig[i1:i2] = np.arange(j1, j2)
                elif op in ("insert", "replace") and any(ch in owner for ch in t2s[j1:j2]):
                    grp = any(owner[ch][1] == 1 for ch in t2s[j1:j2] if ch in owner)
                    if op == "insert" or not r2[i1:i2].strip():
                        deleted.append((i1, grp))
                    elif grp:
                        cls[i1:i2] = 4             # what the removal made of a marked unit (muted)
            return _Trace(cls, orig, _merge_deleted(deleted))
    return _aligned_trace(text, shown, spans, marked)


def _render_classes(media, coalition: np.ndarray, shown: str, marked: Sequence[int]) -> tuple[np.ndarray, list]:
    """(classes, every deletion position) of a rendered input (see _render_trace)."""
    tr = _render_trace(media, coalition, shown, marked)
    return tr.cls, [d for d, _ in tr.deleted]


def _subset_label(names: Sequence[str], s: tuple) -> str:
    if not s:
        return "neither" if len(names) == 2 else "none"
    if len(s) == len(names):
        return "both" if len(names) == 2 else "all three"
    return "only " + " and ".join(names[q] for q in s) if len(s) == 1 else " and ".join(names[q] for q in s)


def _card_data(expl, units: Sequence[int]):
    """(coalitions (2 * 2**k, n), outputs, subsets) of a pair or triple from the stored outputs."""
    from . import higher as _higher
    k = len(units)
    if k == 3:
        tr = expl.triple(*units)
        return np.asarray(tr.coalitions), np.asarray(tr.outputs, dtype=np.float64), _higher.subsets(3), tr
    C, _ = _higher.group_coalitions(len(expl.feature_names), list(units))
    out = _higher._values(expl, C)
    return C, out, _higher.subsets(2), None


_ELLIPSIS = "[…]"


def _atoms(shown: str, tr: _Trace, unit_of: np.ndarray, by_units: bool) -> list[tuple[int, int, str]]:
    """The pieces the elision keeps or leaves out, in order: (start, stop, kind). Words: each run of
    non-space characters is a 'unit' piece. Units (sentences, spans): each run of characters of one unit
    (spaces inside it included) and each run of text the removal put in is a 'unit' piece (they are what
    context= counts); a run of other non-space text (punctuation or text outside every unit) is an
    'other' piece, shown only beside a piece that is shown."""
    if not by_units:
        return [(m.start(), m.end(), "unit") for m in re.finditer(r"\S+", shown)]
    lab = np.full(len(shown), -3, dtype=np.int64)            # -3 space between pieces
    for c, ch in enumerate(shown):
        o = int(tr.orig[c])
        if o >= 0 and unit_of[o] >= 0:
            lab[c] = unit_of[o]
        elif o < 0 and not ch.isspace():
            lab[c] = -2                                       # put in by the removal
        elif not ch.isspace():
            lab[c] = -1                                       # other text
    out = []
    c = 0
    while c < len(shown):
        if lab[c] == -3:
            c += 1
            continue
        e = c + 1
        while e < len(shown) and (lab[e] == lab[c] or (lab[e] == -3 and _same_unit_ahead(lab, e, lab[c]))):
            e += 1
        out.append((c, e, "other" if lab[c] == -1 else "unit"))
        c = e
    return out


def _same_unit_ahead(lab: np.ndarray, e: int, u: int) -> bool:
    """A space at e lies inside the piece of label u (a unit, a run made by the removal, or other text)
    when the next non-space character has the same label."""
    k = e
    while k < len(lab) and lab[k] == -3:
        k += 1
    return k < len(lab) and lab[k] == u


def _elide(shown: str, tr: _Trace, context: int, *, by_units: bool, unit_of: np.ndarray
           ) -> tuple[str, np.ndarray, list, bool]:
    """Shorten a rendered input around the group: keep the pieces that hold a unit of the group (or what
    the removal made of one) and `context` pieces on each side of them and of each place where a unit of
    the group was deleted (pieces = words for word units, units for sentences and spans; _atoms). Each
    stretch left out becomes one '[…]' (class 3: ours); a stretch of white space only is kept as it is,
    so there is no ellipsis where nothing was left out. A row without any of the group's units keeps only
    what the context rule gives (with context=0, nothing: '[…]' alone). Returns (string, classes, group
    deletions mapped into it, elided?)."""
    cls = tr.cls
    atoms = _atoms(shown, tr, unit_of, by_units)
    group_del = [d for d, g in tr.deleted if g]
    counted = [q for q, a in enumerate(atoms) if a[2] == "unit"]
    hot = set()
    for q, (a, b, _) in enumerate(atoms):
        if np.any((cls[a:b] == 1) | (cls[a:b] == 4)):
            hot.add(q)
    keep: set[int] = set(hot)
    pos = {q: k for k, q in enumerate(counted)}
    for q in hot:
        k = pos.get(q)
        if k is not None:
            keep.update(counted[max(0, k - context):k + context + 1])
    for d in group_del:                       # a deletion of the group's unit: context on both sides of it
        before = [q for q in counted if atoms[q][1] <= d]
        after = [q for q in counted if atoms[q][0] >= d]
        keep.update(before[len(before) - context:] if context else [])
        keep.update(after[:context])
    for q, (a, b, kind) in enumerate(atoms):  # other text: shown when every piece beside it is shown
        if kind == "other":
            side = [p for p in (q - 1, q + 1) if 0 <= p < len(atoms)]
            if side and all(p in keep for p in side):
                keep.add(q)
    if len(keep) == len(atoms):
        return shown, cls, group_del, False
    out: list[str] = []
    ocls: list[np.ndarray] = []
    pos_out = np.zeros(len(shown) + 1, dtype=np.int64)
    cursor = 0

    def put(s: str, c: np.ndarray, start: int | None = None) -> None:
        nonlocal cursor
        if start is not None:                 # characters of `shown` written as they are
            pos_out[start:start + len(s)] = cursor + np.arange(len(s))
        out.append(s)
        ocls.append(c)
        cursor += len(s)

    prev_end = 0                              # `shown` is written up to here
    q = 0
    while q < len(atoms):
        if q in keep:
            a, b, _ = atoms[q]
            put(shown[prev_end:a], np.zeros(a - prev_end, dtype=np.int64), prev_end)   # white space before it
            put(shown[a:b], np.asarray(cls[a:b]), a)
            prev_end = b
            q += 1
            continue
        r = q
        while r < len(atoms) and r not in keep:
            r += 1
        stop = atoms[r][0] if r < len(atoms) else len(shown)
        lead = " " if out else ""
        mark = lead + _ELLIPSIS + (" " if r < len(atoms) else "")
        pos_out[prev_end:stop] = cursor + len(lead) + 1          # inside the stretch: at the "…"
        put(mark, np.full(len(mark), 3, dtype=np.int64))
        prev_end = stop
        q = r
    put(shown[prev_end:], np.zeros(len(shown) - prev_end, dtype=np.int64), prev_end)
    pos_out[len(shown)] = cursor
    s = "".join(out)
    c = np.concatenate(ocls) if ocls else np.zeros(0, dtype=np.int64)
    dels = sorted({int(min(pos_out[d], max(len(s) - 1, 0))) for d in group_del})
    return s, c, dels, True


def _card_spec(expl, units: Sequence[int], view: str, context) -> dict:
    """What a text card draws: the group, its coalitions, the inputs exactly as the model received them
    (fig.card), each row's display string (shortened with context=) with its classes and the places a
    unit of the group was deleted, the outputs (fmt_levels), the interactions and the triple index
    printed with the cells' decimals (_card_num), and the notes."""
    media = _t_check_text(expl)
    if media.render is None:
        raise ValueError("this explanation cannot render its inputs again (a user-supplied removal that was not "
                         "saved); the card needs media.render")
    names = list(expl.feature_names)
    from ._common import feature_index
    idx = [feature_index(u, names) for u in units]
    if len(set(idx)) != len(idx):
        raise ValueError(f"a {view} needs {len(idx)} different units, got {', '.join(names[p] for p in idx)}")
    idx = sorted(idx)
    kind = _kind(media)
    by_units = kind != "word"
    if context is None:
        context = (1 if by_units else 8) if len(names) > _CARD_AUTO_CONTEXT else "full"
    if context != "full" and not (isinstance(context, (int, np.integer)) and not isinstance(context, bool)
                                  and int(context) >= 0):
        raise ValueError(f"context must be 'full', None or a number (>= 0) of {'units' if by_units else 'words'} "
                         f"around the group: {kind}s for these {kind} units, got {context!r}")
    before = 0 if expl._extra_raw is None else len(expl._extra_raw)
    C, outs, subs, tr = _card_data(expl, idx)
    extra_evals = (0 if expl._extra_raw is None else len(expl._extra_raw)) - before
    k = len(idx)
    h = len(subs)
    signs = np.array([(-1.0) ** (k - len(s)) for s in subs])
    from .higher import _diff
    inter = [_diff(outs[:h], signs), _diff(outs[h:], signs)]
    level = _plots._pair_level(expl)
    inter_z = [_plots._z(v, level) for v in inter]
    dec = _card_decimals(outs)
    num = (lambda x: _card_num(_plots._z(x, level), dec))
    nm = [names[p] for p in idx]
    strings = [media.render(C[r]) for r in range(2 * h)]
    out_txt = fmt_levels(list(outs))
    unit_of = _unit_classes(media.input, media.players)
    rows = []
    elided_any = False
    for r in range(2 * h):
        trc = _render_trace(media, C[r], strings[r], idx)
        s, cls, dele = strings[r], trc.cls, [d for d, g in trc.deleted if g]
        if context != "full":
            s, cls, dele, el = _elide(s, trc, int(context), by_units=by_units, unit_of=unit_of)
            elided_any = elided_any or el
        rows.append((s, cls, dele))
    return dict(media=media, names=names, idx=idx, kind=kind, context=context, C=C, outs=outs, subs=subs, tr=tr,
                extra_evals=extra_evals, k=k, h=h, inter=inter, inter_z=inter_z, num=num, nm=nm, strings=strings,
                out_txt=out_txt, rows=rows, elided_any=elided_any, by_units=by_units,
                carets=media.removal == "delete" and any(r[2] for r in rows))


def _card(expl, units: Sequence[int], view: str, *, context, ax, width, compact, title, theme, show, annotations,
          notes):
    spec = _card_spec(expl, units, view, context)
    media, idx, k, h, nm, num = spec["media"], spec["idx"], spec["k"], spec["h"], spec["nm"], spec["num"]
    subs, out_txt, kind, context = spec["subs"], spec["out_txt"], spec["kind"], spec["context"]
    tr, strings, C, outs, inter, inter_z = (spec["tr"], spec["strings"], spec["C"], spec["outs"], spec["inter"],
                                            spec["inter_z"])
    width = _t_width(width, view, ax)
    compact = _style._check_compact(compact, ax)
    t = _style.resolve_theme(theme)
    word = "pair" if k == 2 else "three-way"
    joined = " × ".join(nm)
    head = (f"{joined}: {word} interaction {num(inter_z[0])} with the others absent, "
            f"{num(inter_z[1])} with them present")
    templated = isinstance((media.output_params or {}).get("template"), str)
    what = (f"The {2 * h} texts behind this {'pair' if k == 2 else 'triple'} exactly as inserted into the prompt"
            if templated else
            f"The {2 * h} inputs behind this {'pair' if k == 2 else 'triple'} exactly as the model received them")
    sub = f"{what} ({_removal_short(media)}), each with {with_article(media.output or expl.output_label, 'its')}"
    extras = [f"{_t_cap('others absent')}: " + "; ".join(f"{_subset_label(nm, subs[q])} {out_txt[q]}"
                                                         for q in range(h)) + ".",
              "Others present: " + "; ".join(f"{_subset_label(nm, subs[q])} {out_txt[h + q]}" for q in range(h)) + "."]
    if spec["elided_any"]:
        unit_words = f"{kind}s" if spec["by_units"] else "words"
        extras.append(f"The texts are shortened to {int(context)} {unit_words} around the {word} units (each "
                      "stretch left out marked […]); the full strings are fig.card['inputs'] (context='full' "
                      "draws them whole)")
    if media.removal == "delete":
        extras.append(f"Removal by deletion: with the others absent every other {kind} is deleted; a small mark "
                      f"under the text shows where a {kind} of the {'pair' if k == 2 else 'triple'} was deleted (the "
                      + ("string itself is exactly what was inserted into the prompt)" if templated else
                         "string itself is exactly what the model received)"))
    if templated:
        extras.append("The model received each text inside the prompt template, followed by the answer; "
                      "language.model_input(expl, coalition) gives the full prompt")
    if spec["extra_evals"]:
        extras.append(f"This card needed {spec['extra_evals']} more model evaluation(s) of the kept game, now "
                      "stored with the explanation")
    if tr is not None:
        extras.append(_notes.triple_guarantee(expl, tr))
    lists, extras = extras[:2], extras[2:]
    extras = extras[::-1] + _script_notes(media.input + "".join(strings)) + lists
    with _style.rc(t), _quiet_glyphs():
        frame, canvas, w = _frame_for(ax, width, compact, t)
        sc = frame.scale
        x0 = canvas.margin if canvas is not None else 0.0
        y = canvas.margin if canvas is not None else 0.0
        if title:
            y = _style.title_block(frame, x0, y, w, head, sub, view="plot",
                                   title_role="title" if canvas is not None or w >= 5.5 else "section")
            y += sc.space(_plots._PX["after_title"])
        entries = _card_entries(spec)
        if entries:
            y = _style.legend_row(frame, x0, y, w, entries, view=view)
            y += sc.space(_style._SPACE_PX["after_legend"])
        y = _draw_card(frame, x0, y, w, expl, spec, view, annotations=annotations)
        if annotations and canvas is not None:
            y = _plots._annotate(canvas, x0, y, w, expl)
        fig = canvas.close(y) if canvas is not None else frame.fig
    fig.card = {"units": tuple(nm), "coalitions": C.copy(), "inputs": strings, "outputs": outs.copy(),
                "absent": inter[0], "present": inter[1]}
    fig._shapcub_card = fig.card            # the name the image cards use
    text = _notes.local_notes(expl, view, extras=_sentences(extras), title=None if title else _notes.header_line(head, sub))
    _notes.emit(fig, text, notes)
    return _style.finish(fig, show=show)


def _card_entries(spec: dict) -> list:
    """The legend row of a text card: the deletion mark's key when the card draws one."""
    if spec["carets"]:
        return [_style.LegendEntry("caret", f"{spec['kind']} deleted here")]
    return []


def _removal_short(media) -> str:
    if media.removal == "mask":
        return f"absent {_kind(media)}s masked with {media.removal_params.get('token', 'the mask token')}"
    if media.removal == "placeholder":
        return f"absent {_kind(media)}s replaced by '{media.removal_params.get('placeholder', '…')}'"
    if media.removal == "delete":
        return f"absent {_kind(media)}s deleted"
    return media.removal_text() if hasattr(media, "removal_text") else media.removal


def _draw_card(frame, x0: float, y: float, w: float, expl, spec: dict, view: str, *, annotations: bool,
               blocks: Sequence[int] = (0, 1), block_words: Sequence[str] = ("Others absent", "Others present"),
               kp: tuple = ()) -> float:
    """The blocks of a text card (others absent, others present): a row per subset with its label, the
    input as the model received it (wrapped; shortened by context=) and its output; then the block's
    interaction. With deletion, the others-absent block says once that every other unit is deleted and
    marks only where a unit of the group was deleted. `kp` prefixes the gid keys (several cards in one
    figure)."""
    sc, t = frame.scale, frame.tokens
    media, idx, nm, subs, rows = spec["media"], spec["idx"], spec["nm"], spec["subs"], spec["rows"]
    out_txt, inter, tr, num, kind = spec["out_txt"], spec["inter_z"], spec["tr"], spec["num"], spec["kind"]
    h = len(subs)
    size = sc.font(_T_PX["card"])
    lab_size = sc.size("small")
    labels = [_subset_label(nm, s) for s in subs]
    lab_room = min(max(_measure(lb, lab_size) for lb in labels), 0.26 * w)
    fitted = _style.fit_row_labels([(lb, None) for lb in labels], lab_room, scale=sc, role="small")
    # A label too wide for its column goes on two lines at its word breaks ("sister and" / "employers")
    # rather than being cut in the middle ("sister a…ployers"); cut only when two lines are not enough.
    lab_lines: list[list[str]] = []
    for lb, f in zip(labels, fitted.labels):
        wrapped = _style.wrap_text(lb, lab_room, lab_size, balance=False) if f[0] != lb else [lb]
        if len(wrapped) > 2 or any(_measure(s, lab_size) > lab_room + 1e-9 for s in wrapped):
            wrapped = [f[0]]
        lab_lines.append(wrapped)
    lab_w = max(_measure(s, lab_size) for ls in lab_lines for s in ls)
    out_w = max([_measure(s, sc.size("value"), "normal") for s in out_txt] + [_measure("output", lab_size)])
    gap = sc.inch(12)
    tx0 = x0 + lab_w + gap
    tw = w - lab_w - out_w - 2 * gap
    if tw < 0.9:                           # narrow: the label above the text
        tx0, tw = x0, w - out_w - gap
        above = True
    else:
        above = False
    g = expl.guarantees
    label_words = (tr.guarantees if tr is not None else
                   {"absent": g.get("pair_absent"), "present": g.get("pair_present")})
    every_other = (media.removal == "delete" and len(expl.feature_names) > len(idx)
                   and not block_words[0].startswith("Every other"))     # a heading that says it already
    for q_blk, blk in enumerate(blocks):
        name = block_words[blk]
        if q_blk:
            y += sc.space(16)
        frame.text(x0, y, name, "label", ink="ink", weight="semibold", view=view, gid_role="section",
                   key=(*kp, "block", blk))
        frame.text(x0 + w, y, "output", "small", ink="muted", ha="right", view=view, gid_role="header",
                   key=(*kp, "output", blk))
        y += sc.line("label", 1.3)
        if blk == 0 and every_other:       # said once instead of a mark on every row
            frame.text(x0, y, f"every other {kind} deleted", "small", ink="muted", view=view, gid_role="label",
                       key=(*kp, "block", blk, "deleted"))
            y += sc.line("small", 1.25)
        y += sc.space(4)
        for q in range(h):
            r = blk * h + q
            s, cls, dele = rows[r]
            cls = np.asarray(cls)
            L = _layout_text(s, cls, tw, size, weights={1: "semibold"})
            geo = _line_geometry(L, sc, bars=False)
            lab_extra = 0.0                # the label's second line, below the text's first line
            if above:
                frame.text(x0, y, " ".join(lab_lines[q]), "small", ink="muted", va="top", view=view,
                           gid_role="label", key=(*kp, "row", r, "name"))
                y += sc.line("small", 1.3)
            else:
                frame.text(x0, y + 0.5 * L.lh, lab_lines[q][0], "small", ink="muted", va="center", view=view,
                           gid_role="label", key=(*kp, "row", r, "name"))
                for li, part in enumerate(lab_lines[q][1:], start=1):
                    lab_extra = li * sc.line("small", 1.2)
                    frame.text(x0, y + 0.5 * L.lh + lab_extra, part, "small", ink="muted", va="center",
                               view=view, gid_role="label", key=(*kp, "row", r, "name", li))
            inks = {0: "ink", 1: "ink", 2: "muted", 3: "muted", 4: "muted"}
            weights = {1: "semibold"}
            res = _draw_text_block(frame, tx0, y, L, geo, values=None, vmax=0.0, bar_len=None, view=view,
                                   inks=inks, weights=weights)
            for f, txt in res["texts"]:
                txt.set_gid(_style.gid(view, "label", (*kp, "row", r, f.a)))
            marks: list = []
            for d in (dele if media.removal == "delete" else []):   # where a unit of the group was deleted
                xd = _pos_x(L, d)
                if xd is not None and 0 <= d < len(s) and s[d] == "…" and cls[d] == 3:
                    xd = (xd[0], xd[1] + 0.5 * _measure("…", L.size))    # inside a […]: under its middle
                if xd is None or any(m[0] == xd[0] and abs(m[1] - xd[1]) < sc.inch(7) for m in marks):
                    continue
                marks.append(xd)
                ln, xx = xd
                yb = y + geo.top[ln] + L.lh - sc.inch(1)
                _style._caret(frame, tx0 + xx, yb, t.muted, view=view, gid_role="key", key=(*kp, "deleted", r, d))
            if not L.frags:                # the empty string
                frame.text(tx0, y + 0.5 * L.lh, "(empty text)", "small", ink="muted", va="center", view=view,
                           gid_role="label", key=(*kp, "row", r, "empty"))
            frame.text(x0 + w, y + 0.5 * L.lh, out_txt[r], "value", ink="ink", ha="right", va="center", view=view,
                       gid_role="column", key=(*kp, "output", r))
            y += max(geo.height, L.lh, 0.5 * L.lh + lab_extra + 0.5 * sc.line("small", 1.2)) + sc.space(5)
        # the block's interaction
        v = inter[blk]
        what = "pair" if len(idx) == 2 else "three-way"
        s1 = (f"{_t_cap(what)} interaction with the others {'absent' if blk == 0 else 'present'}"
              + (" (both − only one − only the other + neither)" if len(idx) == 2 else
                 " (inclusion and exclusion over the eight rows)"))
        out_w2 = max(out_w, _measure(num(v), sc.size("value"), "semibold"))
        lines = _style.wrap_text(s1, w - out_w2 - gap, sc.size("small"), balance=False, cut=sc.floor > 0)
        y += sc.space(2)
        frame.hline(x0, x0 + w, y, t.grid, 1.0, view=view, gid_role="rule", key=(*kp, "block", blk))
        y += sc.space(5)
        for li, ln in enumerate(lines):
            frame.text(x0, y + li * sc.line("small", 1.3), ln, "small", ink="ink2", va="top", view=view,
                       gid_role="label", key=(*kp, "interaction", blk, li))
        frame.text(x0 + w, y, num(v), "value", ink="ink", weight="semibold", ha="right",
                   va="top", view=view, gid_role="index", key=(*kp, "interaction", blk))
        if annotations:
            lab = label_words.get("absent" if blk == 0 else "present")
            if lab:
                y += len(lines) * sc.line("small", 1.3)
                frame.text(x0, y, lab, "small", ink="muted", va="top", view=view, gid_role="legend",
                           key=(*kp, "guarantee", blk))
                y += sc.line("small", 1.3)
                continue
        y += max(len(lines) * sc.line("small", 1.3), sc.line("value", 1.3))
    index = None if tr is None else tr.index
    if index is not None and kp == ():
        y += sc.space(10)
        frame.text(x0, y, "Triple index (all coalitions)", "small", ink="ink2", va="top", view=view,
                   gid_role="label", key=("index", "label"))
        frame.text(x0 + w, y, num(index), "value", ink="ink", weight="semibold", ha="right", va="top", view=view,
                   gid_role="index", key="triple")
        y += sc.line("value", 1.3)
    return y


def _pos_x(L: _TextLayout, d: int):
    """(line, x) in a laid-out string of character position d (the gap before it)."""
    best = None
    for f in L.frags:
        if f.a <= d <= f.b:
            x = f.x + (_measure(L.text[f.a:d], L.size) if d > f.a else 0.0)
            return f.line, x
        if f.a > d:
            if best is None:
                return f.line, max(f.x - 0.5 * L.space, 0.0)
            return best[0], best[1] + 0.5 * L.space
        best = (f.line, f.x + f.w)
    return best


@_keeps_layout
def text_pair(expl, i, j, *, context=None, ax=None, width: float | None = None, compact: bool = False,
              title: bool = True, theme: Theme = "auto", show: bool = False, annotations: bool = False,
              notes: bool = True):
    """The text pair card of units i and j: the eight inputs behind the pair, with their outputs.

    Two blocks, others absent and others present, with one row per coalition of the pair (neither,
    only i, only j, both): the text exactly as the model received it (``media.render`` of that
    coalition: absent units as the mask token or the placeholder, or deleted, with a small mark
    under the gap), the two units in semibold ink, text made by the removal in muted ink, and the
    stored output. Under each block the pair's interaction in that context (both − only i −
    only j + neither). All eight are evaluations the plan already made. With deletion, the block
    with the others absent says once that every other unit is deleted, and the marks (keyed in
    the legend row) show only where one of the pair's units was deleted.

    Parameters
    ----------
    expl : Explanation
        A text explanation.
    i, j : int or str
        The two units (positions or names, e.g. ``"good (10)"``).
    context : None, "full" or int, default None
        "full": the whole strings; an int: that much context around the pair's units (and around
        the places where one of them was deleted), counted in words for word units and in units
        (neighbouring sentences or spans) for sentence and span units; each stretch left out is
        one […] and the full strings are in ``fig.card``. A row with neither unit keeps only that
        context (with 0, just […]). None: "full" up to 40 units, else 8 words or 1 unit.
    ax, width, compact, title, theme, show, annotations, notes
        As in :func:`text_plot`.

    Returns
    -------
    matplotlib.figure.Figure
        ``fig.card`` holds the coalitions, the input strings, the outputs and the two interactions.

    Raises
    ------
    ValueError
        Not a text explanation; the same unit twice; ``context`` not "full", None or a count;
        no ``media.render`` (a user-supplied removal of a loaded explanation); ``width`` below
        3.3 in.
    FeatureNameError
        A unit name that does not exist (with suggestions).

    Notes
    -----
    No model call: the eight outputs are stored. The interactions with others absent and present
    are exact for every model, for the game defined by these players, this removal and this output.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np, shapcub
    >>> def score(texts):
    ...     w = [set(t.split()) for t in texts]
    ...     return np.array([1.0 * ("good" in s) - 2.0 * ({"not", "good"} <= s) for s in w])
    >>> expl = shapcub.explain_text(score, "the plot was not good at all", removal="delete")
    >>> fig = expl.plot.pair("not", "good", notes=False)
    >>> fig.card["inputs"][3], float(fig.card["absent"])
    ('not good', -2.0)
    """
    _t_check_text(expl)
    return _card(expl, (i, j), "pair", context=context, ax=ax, width=width, compact=compact, title=title,
                 theme=theme, show=show, annotations=annotations, notes=notes)


@_keeps_layout
def text_triple(expl, i, j, k, *, context=None, ax=None, width: float | None = None, compact: bool = False,
                title: bool = True, theme: Theme = "auto", show: bool = False, annotations: bool = False,
                notes: bool = True):
    """The text triple card of units i, j and k: the sixteen inputs behind the triple, with outputs.

    As :func:`text_pair` with eight rows per block (every subset of the three units, others absent
    and others present) and under each block the three-way interaction in that context (inclusion
    and exclusion over the eight outputs); with all coalitions evaluated, also the triple's
    Shapley interaction index. The values are those of ``expl.triple(i, j, k)``; with a rule the
    two missing coalitions are evaluated with the kept game (the notes say so).

    Parameters
    ----------
    expl : Explanation
        A text explanation.
    i, j, k : int or str
        The three units (positions or names).
    context, ax, width, compact, title, theme, show, annotations, notes
        As in :func:`text_pair`.

    Returns
    -------
    matplotlib.figure.Figure
        ``fig.card`` holds the coalitions, the input strings, the outputs and the two interactions.

    Raises
    ------
    ValueError
        Not a text explanation; a unit twice; fewer than 3 units; no ``media.render``; the two
        missing coalitions are needed and no game is kept (explain again with all coalitions).
    FeatureNameError
        A unit name that does not exist (with suggestions).

    Notes
    -----
    No model call with all coalitions evaluated; under a rule, the two coalitions of size 3 and
    n - 3 the plan did not make are evaluated with the kept game (the notes say so). The
    three-way interactions are exact for every model, for the game defined by these players, this
    removal and this output.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np, shapcub
    >>> def score(texts):
    ...     w = [set(t.split()) for t in texts]
    ...     return np.array([1.5 * ({"not", "bad", "all"} <= s) - 1.0 * ("bad" in s) for s in w])
    >>> expl = shapcub.explain_text(score, "not bad at all", removal="delete")
    >>> fig = expl.plot.triple("not", "bad", "all", notes=False)
    >>> float(fig.card["absent"])
    1.5
    """
    _t_check_text(expl)
    return _card(expl, (i, j, k), "triple", context=context, ax=ax, width=width, compact=compact, title=title,
                 theme=theme, show=show, annotations=annotations, notes=notes)


# ====================================================================== END TEXT VIEWS


# ====================================================================== COMPARE VIEW (figures engineer)
# One group of players under two or more outputs of the same game otherwise (same input, same players,
# same removal): the pair or triple cards one under the other, with a heading per explanation and one
# shared key. A module function (shapcub.compare_cards), not a method: it takes several explanations,
# as shapcub.load and shapcub.explain are module functions; Explanation.plot draws one explanation and
# ExplanationSet holds rows of one model and one output, so neither is the right home.
_COMPARE_ROWS = {"both": (0, 1), "absent": (0,), "present": (1,)}


def _same_params(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if not (isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and x.shape == y.shape
                    and np.array_equal(x, y)):
                return False
        elif x != y:
            return False
    return True


def _compare_check(explanations) -> list:
    """The explanations as a list, after checking that they explain one game up to its output: image or
    text explanations of the same modality, the same input, the same players (names and segments or
    spans) and the same removal. A clear ValueError names the first difference."""
    if isinstance(explanations, (str, bytes)) or not hasattr(explanations, "__iter__"):
        raise TypeError("compare_cards takes a sequence of explanations, e.g. [expl_yes, expl_count]")
    ex = list(explanations)
    if len(ex) < 2:
        raise ValueError(f"compare_cards needs two or more explanations, got {len(ex)}; for one explanation "
                         "draw expl.plot.pair(i, j) or expl.plot.triple(i, j, k)")
    for q, e in enumerate(ex, start=1):
        if getattr(e, "media", None) is None:
            raise ValueError(f"explanation {q} is not an image or text explanation (expl.media is None); "
                             "compare_cards draws the inputs as the model saw them")
    m0, e0 = ex[0].media, ex[0]
    for q, e in enumerate(ex[1:], start=2):
        m = e.media
        if m.modality != m0.modality:
            raise ValueError(f"explanation {q} explains {'an image' if m.modality == 'image' else 'a text'} and "
                             f"explanation 1 {'an image' if m0.modality == 'image' else 'a text'}: compare_cards "
                             "compares one input under several outputs")
        same_input = (np.array_equal(np.asarray(m.input), np.asarray(m0.input)) if m0.modality == "image"
                      else m.input == m0.input)
        if not same_input:
            raise ValueError(f"explanation {q} explains another {'image' if m0.modality == 'image' else 'text'} "
                             "than explanation 1: compare_cards needs the same input (one input, several outputs)")
        if (list(e.feature_names) != list(e0.feature_names) or np.shape(m.players) != np.shape(m0.players)
                or not np.array_equal(np.asarray(m.players), np.asarray(m0.players))):
            raise ValueError(f"explanation {q} has other players than explanation 1 (names, segments or spans "
                             "differ): compare_cards needs the same players, so that the cells are the same "
                             "coalitions")
        if m.removal != m0.removal or not _same_params(dict(m.removal_params or {}), dict(m0.removal_params or {})):
            raise ValueError(f"explanation {q} removes absent players otherwise than explanation 1 "
                             f"({m.removal_text()} against {m0.removal_text()}): compare_cards needs the same "
                             "removal, so that the cells are the same inputs")
    return ex


def _compare_labels(labels, ex) -> list[str | None]:
    if labels is None:
        return [None] * len(ex)
    if isinstance(labels, str) or not hasattr(labels, "__iter__"):
        raise TypeError("labels must be a sequence of str, one per explanation (e.g. ['Q1', 'Q2']), or None")
    out = list(labels)
    if len(out) != len(ex) or not all(isinstance(s, str) and s.strip() for s in out):
        raise ValueError(f"labels must give one non-empty str per explanation ({len(ex)}), got {labels!r}")
    return [" ".join(s.split()) for s in out]


def _compare_heading(frame, x0: float, y: float, w: float, label: str | None, output: str, right: str,
                     view: str, e: int) -> float:
    """'Q1  log-odds of class 'yes'  ...  pair index −5.30': the label in bold (or the output words when
    no label is given), the output words in secondary ink after it when they fit, the index right-
    aligned in semibold. Returns the y below."""
    sc = frame.scale
    rw = frame.measure(right, "label", "semibold") if right else 0.0
    room = w - rw - (sc.inch(14) if right else 0.0)
    main = label if label is not None else _plots._cap(output)
    main_s = _style._cut_middle(main, room, sc.size("section"), "bold")
    frame.text(x0, y, main_s, "section", ink="ink", weight="bold", view=view, gid_role="title", key=(e, "heading"))
    used = frame.measure(main_s, "section", "bold")
    if label is not None:
        rest = room - used - sc.inch(10)
        out = _style._cut_middle(output, rest, sc.size("label")) if rest > sc.inch(40) else ""
        if out:
            frame.text(x0 + used + sc.inch(10), y + 0.5 * (sc.line("section") - sc.line("label")), out, "label",
                       ink="ink2", view=view, gid_role="label", key=(e, "output"))
    if right:
        frame.text(x0 + w, y + 0.5 * (sc.line("section") - sc.line("label")), right, "label", ink="ink",
                   weight="semibold", ha="right", view=view, gid_role="index", key=(e, "index"))
    return y + sc.line("section", 1.3)


@_keeps_layout
def compare_cards(explanations, group, *, labels=None, rows: str = "both", context=None, width: float | None = None,
                  compact: bool = False, title: bool = True, theme: Theme = "auto", show: bool = False,
                  annotations: bool = False, notes: bool = True):
    """One pair's (or triple's) cards under two or more outputs of one input, one under the other.

    The same group of players explained for several outputs of the same model input (two questions
    about one photo, two answers to one prompt): each explanation gets a heading with its output's
    name (or its label) and its pair or triple index, then the rows "every other player absent"
    and "every other player present", each with its interaction and formula and the cells
    (images) or texts (text) exactly as the model saw them, with their stored outputs. One key
    serves every card.
    The explanations must share the input, the players and the removal (only the output differs);
    otherwise a ValueError says what differs. Numbers follow the cards' rule: interactions and
    indices with the decimals of the cell outputs, 2 to 3 significant digits.

    Parameters
    ----------
    explanations : sequence of Explanation
        Two or more image or text explanations of the same input, players and removal.
    group : sequence of 2 or 3 int or str
        The pair or triple, by position or name (e.g. ``("left cat", "right cat")``).
    labels : sequence of str or None, default None
        A heading per explanation (e.g. ``["Q1 'Is there a cat?'", "Q2 'How many cats?'"]``); the
        output's name follows it when it fits. None: the output's name alone.
    rows : {"both", "absent", "present"}, default "both"
        Draw both rows of each card, or only the one with the other players absent or present.
    context : None, "full" or int, default None
        Text only, as in :func:`text_pair`: how much of each text is shown around the group.
    width : float or None, default None
        Figure width in inches (6.5 for a page; at least 3.3); type keeps its size.
    compact, title, theme, show, annotations, notes
        As for :func:`image_pair` and :func:`text_pair`.

    Returns
    -------
    matplotlib.figure.Figure
        ``fig.cards`` holds, per explanation, its coalitions, outputs, interactions and index.

    Raises
    ------
    ValueError
        Fewer than two explanations; not image or text explanations; a different input, other
        players or another removal; the same player twice; ``rows`` or ``labels`` not accepted;
        ``width`` too narrow.
    TypeError
        ``explanations`` or ``labels`` not a sequence.

    Notes
    -----
    No model call when every explanation evaluated all coalitions (or the pair's eight, which every
    plan has); a triple under a rule evaluates its two missing coalitions with each kept game, as
    ``expl.triple`` does. The interactions are exact for every model, for the game defined by these
    players, this removal and each output.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import numpy as np, shapcub
    >>> img = np.random.default_rng(0).random((24, 32, 3))
    >>> P = shapcub.image.players(img, method="grid", k=(2, 2))
    >>> def left(b):                          # how bright the left half is
    ...     return b[:, :, :16].mean(axis=(1, 2, 3))
    >>> a = shapcub.explain_image(left, img, P, removal="grey")
    >>> b = shapcub.explain_image(lambda b: b.min(axis=(1, 2, 3)), img, P, removal="grey")
    >>> fig = shapcub.compare_cards([a, b], (0, 1), labels=["left half", "darkest"], notes=False)
    >>> len(fig.cards)
    2
    """
    ex = _compare_check(explanations)
    labs = _compare_labels(labels, ex)
    if rows not in _COMPARE_ROWS:
        raise ValueError(f"rows must be 'both', 'absent' or 'present', got {rows!r}")
    sel = _COMPARE_ROWS[rows]
    if isinstance(group, (str, bytes)) or not hasattr(group, "__iter__") or len(list(group)) not in (2, 3):
        raise ValueError("group must be a pair or a triple of players, e.g. ('left cat', 'right cat')")
    group = list(group)
    view = "pair" if len(group) == 2 else "triple"
    modality = ex[0].media.modality
    if modality == "image":
        width, compact = _img_check(width, view, None, compact)
        if context is not None:
            raise ValueError("context= is for text explanations; image cards always show the whole image")
    else:
        width = _t_width(width, view, None)
        compact = _style._check_compact(compact, None)
    t = _style.resolve_theme(theme)
    specs = ([_img_card_spec(e, group, view) for e in ex] if modality == "image" else
             [_card_spec(e, group, view, context) for e in ex])
    names = list(ex[0].feature_names)
    grp = specs[0]["group"] if modality == "image" else specs[0]["idx"]
    k = len(grp)
    noun = "pair" if k == 2 else "triple"
    kind = ex[0].media.player_kind or ("segment" if modality == "image" else "unit")
    outputs = [e.media.output or e.output_label for e in ex]
    data = []
    for e, sp in zip(ex, specs):
        if modality == "image":
            d = sp["d"]
            data.append(dict(absent=d["absent"], present=d["present"], index=d["index"], num=sp["num"],
                             outputs=sp["out"], printed=sp["printed"], coalitions=sp["C"]))
        else:
            index = None if sp["tr"] is None else sp["tr"].index
            if index is None and k == 2 and e.pair_index is not None:
                i, j = sp["idx"]
                index = float(e.pair_index[i, j])
            data.append(dict(absent=sp["inter"][0], present=sp["inter"][1], index=index, num=sp["num"],
                             outputs=sp["outs"], printed=sp["out_txt"], coalitions=sp["C"]))
    who = (" and ".join([", ".join(names[p] for p in grp[:-1]), names[grp[-1]]]) if k > 2 else
           f"{names[grp[0]]} and {names[grp[1]]}")
    count = {2: "two", 3: "three", 4: "four", 5: "five"}.get(len(ex), str(len(ex)))
    if all(dd["index"] is not None for dd in data):
        vals = [dd["num"](dd["index"]) for dd in data]
        head = f"{_plots._cap(who)}: {noun} index {_and(vals)} under {count} outputs"
    else:
        r0 = sel[0]
        vals = [dd["num"](dd["absent" if r0 == 0 else "present"]) for dd in data]
        head = (f"{_plots._cap(who)}: {'interaction' if k == 2 else 'three-way interaction'} {_and(vals)} with "
                f"the others {'absent' if r0 == 0 else 'present'}, under {count} outputs")
    m0 = ex[0].media
    seen = "drawn as the model saw them" if modality == "image" else "exactly as the model received them"
    sub = f"The same {2 ** k * len(sel)} coalitions under each output, {seen}; {m0.removal_text()}"
    row_words = (f"Every other {kind} absent", f"Every other {kind} present")
    with _style.rc(t), _quiet_glyphs():
        canvas = _canvas(width, t, compact)
        sc = canvas.scale
        x0, cw = canvas.margin, canvas.content_width
        y = canvas.margin
        if title:
            y = _style.title_block(canvas, x0, y, cw, head, sub, view="compare")
            y += sc.space(_plots._PX["after_title"])
        if modality == "image":
            entries = _img_card_entries(specs[0], annotations)
        else:
            entries = [_style.LegendEntry("caret", f"{kind} deleted here")] if any(sp["carets"] for sp in specs) else []
        if entries:
            y = _style.legend_row(canvas, x0, y, cw, entries, view="compare")
        if modality == "image":
            canvas.text(x0, y + sc.space(2), "Outlines are drawn for the reader; the model saw none", "small",
                        ink="muted", view="compare", gid_role="legend", key="outlines")
            y += sc.space(2) + sc.line("small", 1.2)
        if entries or modality == "image":
            y += sc.space(_style._SPACE_PX["after_legend"])
        for e, (expl, sp, dd) in enumerate(zip(ex, specs, data)):
            if e:
                y += sc.space(_style._SPACE_PX["section"] * 1.4)
            right = f"{noun} index {dd['num'](dd['index'])}" if dd["index"] is not None else ""
            y = _compare_heading(canvas, x0, y, cw, labs[e], outputs[e], right, "compare", e)
            y += sc.space(6)
            if modality == "image":
                y = _img_card_rows(canvas, y, sp, "compare", rows=sel, row_words=row_words, kp=(e,))
            else:
                y = _draw_card(canvas, x0, y, cw, expl, sp, "compare", annotations=annotations, blocks=sel,
                               block_words=row_words, kp=(e,))
        if annotations:
            y = _plots._annotate(canvas, x0, y, cw, ex[0])
        fig = canvas.close(y)
    fig.cards = [{"output": outputs[e], "label": labs[e], "units": tuple(names[p] for p in grp),
                  "coalitions": dd["coalitions"], "outputs": np.asarray(dd["outputs"]).copy(),
                  "absent": dd["absent"], "present": dd["present"], "index": dd["index"]}
                 for e, dd in enumerate(data)]
    m = 2 ** k
    titles = ([_img_cell_titles(sp["words"]) for sp in specs] if modality == "image" else
              [[_subset_label(sp["nm"], s) for s in sp["subs"]] for sp in specs])
    extras = []
    for e, (dd, tl) in enumerate(zip(data, titles)):
        bits = []
        for r in sel:
            cells = "; ".join(f"{tt} {p}" for tt, p in zip(tl, dd["printed"][r * m:(r + 1) * m]))
            bits.append(f"Others {'absent' if r == 0 else 'present'}: {cells} (interaction "
                        f"{dd['num'](dd['absent' if r == 0 else 'present'])})")
        ix = f"; {noun} index {dd['num'](dd['index'])}" if dd["index"] is not None else ""
        extras.append(f"{labs[e] or _plots._cap(outputs[e])}: " + ". ".join(bits) + ix)
    facts = [] if title else [_notes.header_line(head, sub)]
    facts.append(f"Players: {m0.players_text()}. Removal: {m0.removal_text()}. Outputs: "
                 + "; ".join(outputs) + ". Every guarantee holds for the game defined by these players, this "
                 "removal and each output.")
    for e, expl in enumerate(ex):
        g = _notes._guaranteed(expl.guarantees, view, media=True)
        if g and (e == 0 or g != _notes._guaranteed(ex[0].guarantees, view, media=True)):
            facts.append(g)
    shows = (f"one {noun} ({who}) under {count} outputs: for each output its {2 ** k} coalitions with the other "
             f"{kind}s absent and present, each as the model saw it, with its output and the {noun}'s interaction")
    text = _notes._compose(f"shapcub · compare_cards: {shows}", facts, "", _sentences(extras), (), ())
    _notes.emit(fig, text, notes)
    return _style.finish(fig, show=show)


def _and(items: Sequence[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


__all__ += ["compare_cards"]
