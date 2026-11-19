"""Figures as Jupyter shows them: the inline display saves with bbox_inches="tight", which crops every
artist that is out of layout. Every title, line, legend and footer of an owned figure must lie inside
the tight bounding box, so that no figure loses its title, legend or footer in Jupyter."""
from __future__ import annotations

import io

import numpy as np
import pytest

pytest.importorskip("matplotlib")
import matplotlib  # noqa: E402

matplotlib.use("Agg")

import shapcub  # noqa: E402


@pytest.fixture(scope="module")
def es():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 6))
    f = lambda Z: 2 * Z[:, 0] + Z[:, 1] * Z[:, 2] + 0.5 * Z[:, 3] * Z[:, 4] * Z[:, 5]  # noqa: E731
    return shapcub.Explainer(f, X[:60])(X[60:100])


VIEWS = {
    "local": lambda es: es[0].plot(), "ledger": lambda es: es[0].plot.ledger(),
    "bars": lambda es: es[0].plot.bars(), "waterfall": lambda es: es[0].plot.waterfall(),
    "summary": lambda es: es.plot(), "importance": lambda es: es.plot.importance(),
    "beeswarm": lambda es: es.plot.beeswarm(), "dependence": lambda es: es.plot.dependence("x1"),
    "interactions": lambda es: es.plot.interactions(), "compare": lambda es: es.plot.compare([0, 1]),
    "average_waterfall": lambda es: es.plot.waterfall(),
}


def _texts(fig):
    arts = list(fig.texts) + list(fig.legends)
    for ax in fig.axes:
        arts += list(ax.texts) + [ax.title, ax._left_title, ax._right_title]
        if ax.get_legend() is not None:
            arts.append(ax.get_legend())
    return [a for a in arts if a.get_visible() and (not hasattr(a, "get_text") or a.get_text())]


@pytest.mark.parametrize("view", sorted(VIEWS))
def test_tight_bbox_keeps_every_text_and_legend(es, view):
    fig = VIEWS[view](es)
    fig.draw_without_rendering()
    r = fig._get_renderer()
    tight = fig.get_tightbbox(r)
    inv = fig.dpi_scale_trans.inverted()
    out = []
    for a in _texts(fig):
        bb = a.get_window_extent(r).transformed(inv)
        if bb.x0 < tight.x0 - 0.02 or bb.y0 < tight.y0 - 0.02 or bb.x1 > tight.x1 + 0.02 or bb.y1 > tight.y1 + 0.02:
            out.append(a.get_text()[:50] if hasattr(a, "get_text") else "legend")
    assert not out, f"{view}: cropped by bbox_inches='tight': {out}"
    fig.savefig(io.BytesIO(), format="png", dpi=40, bbox_inches="tight")
