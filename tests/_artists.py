"""Select matplotlib artists by the ids set with shapcub.style.gid, and check the layout of
figures: texts that overlap, texts outside the figure, the data extent of a path patch."""
from __future__ import annotations

import numpy as np

from shapcub.style import gid


def _key_text(key) -> str:
    return gid("x", "net", key).split("/", 3)[3]


def artists(fig, view: str, role: str | None = None, key=None) -> list:
    """Artists of `fig` whose gid is 'shapcub/{view}/{role}/{key}', in drawing order.

    role None matches every role, key None every key; each artist appears once.
    """
    want_key = None if key is None else _key_text(key)
    found, seen = [], set()
    for a in fig.findobj():
        g = a.get_gid()
        if not isinstance(g, str) or id(a) in seen:
            continue
        parts = g.split("/", 3)
        if len(parts) != 4 or parts[0] != "shapcub" or parts[1] != view:
            continue
        if role is not None and parts[2] != role:
            continue
        if want_key is not None and parts[3] != want_key:
            continue
        seen.add(id(a))
        found.append(a)
    return found


# ------------------------------------------------------------------ layout checks
def visible_texts(fig) -> list:
    """Every visible, non-empty Text that is drawn (figure texts, axes texts and annotations, axis labels
    and titles, and the tick labels of the ticks inside the view limits), each once."""
    from matplotlib.text import Text
    tick_labels, drawn = set(), []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                tick_labels.update((id(tick.label1), id(tick.label2)))
            for tick in axis._update_ticks():
                drawn += [lab for lab in (tick.label1, tick.label2) if lab.get_visible()]
    out, seen = [], set()
    for a in list(fig.findobj(Text)) + drawn:
        if id(a) in seen or not a.get_visible() or not a.get_text().strip():
            continue
        if id(a) in tick_labels and a not in drawn:
            continue
        seen.add(id(a))
        out.append(a)
    return out


def text_boxes(fig) -> list[tuple]:
    """(Text, window extent) of every visible text, after drawing the figure."""
    fig.draw_without_rendering()
    r = fig._get_renderer()
    return [(t, t.get_window_extent(r)) for t in visible_texts(fig)]


def overlapping_texts(fig, tol_px: float = 0.5) -> list[tuple[str, str]]:
    """Pairs of texts whose boxes overlap by more than tol_px in both directions (pixels at the
    figure's dpi)."""
    boxes = text_boxes(fig)
    bad = []
    for i, (a, ba) in enumerate(boxes):
        for b, bb in boxes[i + 1:]:
            dx = min(ba.x1, bb.x1) - max(ba.x0, bb.x0)
            dy = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
            if dx > tol_px and dy > tol_px:
                bad.append((a.get_text(), b.get_text()))
    return bad


def texts_outside(fig, tol_px: float = 0.5) -> list[str]:
    """Texts that reach outside the figure (they would be clipped in a saved file)."""
    w, h = fig.bbox.width, fig.bbox.height
    return [t.get_text() for t, b in text_boxes(fig)
            if b.x0 < -tol_px or b.y0 < -tol_px or b.x1 > w + tol_px or b.y1 > h + tol_px]


def path_extent(patch) -> tuple[float, float, float, float]:
    """(xmin, xmax, ymin, ymax) of a patch's path in data coordinates (all its vertices)."""
    v = patch.get_patch_transform().transform(patch.get_path().vertices)
    return float(v[:, 0].min()), float(v[:, 0].max()), float(v[:, 1].min()), float(v[:, 1].max())


def hex_colour(c) -> str:
    """'#rrggbb' of a matplotlib colour (alpha dropped)."""
    from matplotlib.colors import to_hex
    return to_hex(np.asarray(c, dtype=float) if not isinstance(c, str) else c, keep_alpha=False)
