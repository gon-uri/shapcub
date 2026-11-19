"""Regression tests of the accessibility and robustness of the figure style:
tick labels of extreme magnitudes, the 'other pairs' sum under the index column, and views drawn
on a caller's figure created without a layout engine."""
from __future__ import annotations

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import numpy as np  # noqa: E402

import shapcub
from shapcub import style

import _artists

pytestmark = pytest.mark.filterwarnings("ignore")


def _model(Z):
    Z = np.asarray(Z, dtype=float)
    return Z @ np.linspace(1.0, 0.1, Z.shape[1]) + 0.5 * Z[:, 0] * Z[:, 1] - 0.3 * Z[:, 0] * Z[:, 1] * Z[:, 2]


@pytest.fixture(scope="module")
def X():
    return np.random.default_rng(0).normal(size=(50, 6))


def test_tick_text_compact_for_extreme_steps():
    assert [style.tick_text(v, 5e-11) for v in (-1e-10, 0.0, 5e-11, 1.5e-10)] == ["−1e−10", "0", "5e−11", "1.5e−10"]
    assert [style.tick_text(v, 2.5e5) for v in (2.5e5, 1e6, 1.25e6)] == ["2.5e5", "1e6", "1.25e6"]
    assert style.tick_text(20000, 10000) == "20,000" and style.tick_text(0.05, 0.025) == "0.050"   # unchanged


def test_fitted_ticks_leave_a_gap_between_labels():
    sc = style.Scale(8.0)
    ticks, step = style.fitted_ticks(0.0, 1.5e6, 7, 1.2, sc)       # a narrow panel, long labels
    room = 1.2 * step / 1.5e6
    widest = max(style.text_width(style.tick_text(v, step), sc.size("tick")) for v in ticks)
    assert len(ticks) >= 2 and widest + sc.inch(style._TICK_GAP_PX) <= room + 1e-9


@pytest.mark.parametrize("scale", [1e-9, 1e6])
def test_extreme_magnitudes_do_not_overlap_or_clip(X, scale):
    es = shapcub.explain(lambda Z: _model(Z) * scale, X[:30], X)
    for fig in (es[0].plot(notes=False), es[0].plot.bars(notes=False), es.plot(notes=False),
                es.plot.waterfall(notes=False), es.plot.compare([0, 1, 2], notes=False),
                es.plot.group_difference(np.arange(30) < 15, notes=False)):
        fig.draw_without_rendering()
        assert _artists.overlapping_texts(fig) == [] and _artists.texts_outside(fig) == []


def test_other_pairs_sum_shares_the_index_column(X):
    expl = shapcub.explain(_model, X[0], X)
    fig = expl.plot(notes=False)
    fig.draw_without_rendering()
    r = fig._get_renderer()
    col = _artists.artists(fig, "ledger", "index")
    rights = {round(a.get_window_extent(r).x1, 1) for a in col if hasattr(a, "get_text")}
    assert len(col) >= 3 and len(rights) == 1


def test_caller_figure_without_layout_gets_room_for_headers(X):
    import matplotlib.pyplot as plt
    es = shapcub.explain(_model, X[:30], X)
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    try:
        es[0].plot.bars(ax=axs[0, 0], notes=False)
        es.plot.importance(ax=axs[0, 1], notes=False)
        es.plot.dependence(0, ax=axs[1, 0], notes=False)
        es.plot.beeswarm(ax=axs[1, 1], notes=False)
        assert fig.get_layout_engine() is not None
        fig.draw_without_rendering()
        assert _artists.overlapping_texts(fig) == [] and _artists.texts_outside(fig) == []
    finally:
        plt.close(fig)


def test_caller_layout_engine_is_kept(X):
    from matplotlib.figure import Figure
    es = shapcub.explain(_model, X[:30], X)
    fig = Figure(figsize=(8, 5), layout="tight")
    ax = fig.subplots()
    es.plot.importance(ax=ax, notes=False)
    assert type(fig.get_layout_engine()).__name__ == "TightLayoutEngine"
