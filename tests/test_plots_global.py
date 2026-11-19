"""Tests of shapcub.plots_global: global views read by artist ids and the data
handed to matplotlib, never by pixels. Sets from _set_factory.
Layout checks (no overlapping or clipped text) run with the DejaVu Sans fallback (conftest)."""
from __future__ import annotations

import dataclasses
import inspect
import itertools
import time

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.collections import PathCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import _set_factory as SF  # noqa: E402
from _artists import artists, hex_colour, overlapping_texts, path_extent, texts_outside  # noqa: E402
from shapcub import plots_global as PG  # noqa: E402
from shapcub import reductions as R  # noqa: E402
from shapcub import style  # noqa: E402
from shapcub._common import G_ALL, G_ROWS, fmt_levels, fmt_sig, wording_violations  # noqa: E402
from shapcub._types import CHECK_BITS  # noqa: E402

TOL = 1e-12
LONG = ["age", "capital gain", "capital loss", "hours per week", "sampling weight", "education (years)",
        "native country of the person", "relationship"]
LIGHT, DARK = style.TOKENS["light"], style.TOKENS["dark"]


# ------------------------------------------------------------------ fixtures and helpers
@pytest.fixture(scope="module")
def es():
    return SF.make_set("random", 120)


@pytest.fixture(scope="module")
def canon():
    return SF.make_set("canonical", 60)


@pytest.fixture(scope="module")
def long_names(es):
    """The random set with long, Adult-like names (the categorical player keeps its categories)."""
    cats = {LONG[7]: es.categories["colour"]}
    return dataclasses.replace(es, feature_names=list(LONG), categories=cats)


@pytest.fixture(autouse=True)
def _no_pyplot_figures():
    plt.close("all")
    yield
    assert plt.get_fignums() == []   # show=False never registers a figure with pyplot


def laid_out(fig):
    FigureCanvasAgg(fig)
    fig.canvas.draw()
    return fig.canvas.get_renderer()


def texts(fig) -> list[Text]:
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def all_strings(fig) -> str:
    return " ".join(" ".join(t.get_text().split()) for t in texts(fig))


def text_collisions(fig) -> list:
    """Pairs of visible texts whose boxes overlap by more than 1 px, and texts outside the figure."""
    renderer = laid_out(fig)
    hidden = set()
    for ax in fig.axes:                 # tick labels beyond the view limits are not drawn
        for labels, (lo, hi), k in ((ax.get_xticklabels(), sorted(ax.get_xlim()), 0),
                                    (ax.get_yticklabels(), sorted(ax.get_ylim()), 1)):
            span = 1e-9 * (hi - lo)
            hidden |= {id(t) for t in labels if not lo - span <= t.get_position()[k] <= hi + span}
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts(fig) if id(t) not in hidden]
    W, H = fig.bbox.width, fig.bbox.height
    bad = [(s, "outside") for s, b in boxes if not (b.x0 >= -1 and b.y0 >= -1 and b.x1 <= W + 1 and b.y1 <= H + 1)]
    for (s1, b1), (s2, b2) in itertools.combinations(boxes, 2):
        if min(b1.x1, b2.x1) - max(b1.x0, b2.x0) > 1 and min(b1.y1, b2.y1) - max(b1.y0, b2.y0) > 1:
            bad.append((s1, s2))
    return bad


def layout_ok(fig) -> list:
    """Overlapping texts and texts outside the figure (layout checks of _artists)."""
    return overlapping_texts(fig) + [(s, "outside") for s in texts_outside(fig)]


def extent(fig, view, role, key) -> tuple[float, float]:
    """(xmin, xmax) of the one path patch with that id (a rounded bar never leaves [0, value])."""
    (p,) = [a for a in artists(fig, view, role, key) if hasattr(a, "get_path") and hasattr(a, "get_facecolor")]
    x0, x1, _, _ = path_extent(p)
    return x0, x1


def gid_key(a) -> str:
    return a.get_gid().split("/", 3)[3]


def row_labels(fig, view) -> list[tuple[str, str]]:
    """(gid key, text) of the row names of a view, top to bottom."""
    out = [a for a in artists(fig, view, "label") if "," not in gid_key(a)]
    return [(gid_key(a), a.get_text()) for a in sorted(out, key=lambda a: a.xy[1])]


def warned_set(N: int = 40, k: int = 5):
    """A factory set in which the first k rows carry a fired D1 bit."""
    s = SF.make_set("random", N)
    rec = s.diagnostics.copy()
    rec["fired"][:k] = CHECK_BITS["D1"]
    return dataclasses.replace(s, diagnostics=rec, verdict=SF.set_verdict(rec, s.plan.method, s.plan.params))


def wide_set(n: int, N: int = 30, seed: int = 0):
    """A set of n players built by hand from a factory set (as test_plots_pairs.wide_set)."""
    base = SF.make_set("canonical", N, categorical=False)
    rng = np.random.default_rng(seed)
    a, p, h = rng.normal(size=(N, n)), rng.normal(size=(N, n)), 0.3 * rng.normal(size=(N, n))
    P = n * (n - 1) // 2
    idx, ab, pr = rng.normal(size=(N, P)), rng.normal(size=(N, P)), rng.normal(size=(N, P))
    iu, ju = np.triu_indices(n, 1)
    tot = np.zeros((N, n))
    np.add.at(tot.T, iu, idx.T)
    np.add.at(tot.T, ju, idx.T)
    v = a + p + h
    names = [f"feature_{i:03d}_with_a_long_name" for i in range(n)]
    plan = dataclasses.replace(base.plan, n=n)
    return dataclasses.replace(
        base, feature_names=names, is_group=np.zeros(n, dtype=bool), plan=plan, data=rng.normal(size=(N, n)),
        codes=np.full((N, n), -1, dtype=np.int32), categorical=np.zeros(n, dtype=bool), categories={},
        values=v, raw_values=v, alone=a, pairs_part=p, higher_part=h, full_context=a + tot,
        pairs=SF.pair_store(idx, ab, pr, "full", base.pairs.rule),
        verdict_context=dataclasses.replace(base.verdict_context, feature_names=tuple(names), plan=plan))


ALL_VIEWS = {
    "importance": lambda s, **kw: PG.importance(s, notes=False, **kw),
    "beeswarm": lambda s, **kw: PG.beeswarm(s, notes=False, **kw),
    "average": lambda s, **kw: PG.waterfall_average(s, notes=False, **kw),
    "compare": lambda s, **kw: PG.compare(s, [0, 3, 7], notes=False, **kw),
    "group_difference": lambda s, **kw: PG.group_difference(s, np.arange(len(s)) % 3 == 0, names=("A", "B"),
                                                            notes=False, **kw),
    "summary": lambda s, **kw: PG.summary(s, notes=False, **kw),
}
GID_VIEW = {"summary": "importance"}


# ------------------------------------------------------------------ common contract
@pytest.mark.parametrize("view", sorted(ALL_VIEWS))
def test_every_view_returns_a_figure_with_ids_title_and_notes(es, view):
    fig = ALL_VIEWS[view](es)
    assert isinstance(fig, Figure)
    v = GID_VIEW.get(view, view)
    assert artists(fig, v)
    assert artists(fig, v, "title")                                       # a title that states the result
    first = es.verdict.headline.split(". ")[0]
    assert first.rstrip(".") in " ".join(fig.notes.split())                # the verdict goes to the notes
    assert first.rstrip(".") not in all_strings(fig)                       # not into the clean figure
    assert len(fig.notes.splitlines()) <= PG._NOTES_LIMIT
    assert fig.dpi == style.FIGURE_DPI


@pytest.mark.parametrize("view", sorted(ALL_VIEWS))
def test_signatures_take_annotations_and_notes(view):
    fn = PG.waterfall_average if view == "average" else getattr(PG, view)
    params = inspect.signature(fn).parameters
    assert params["annotations"].default is False and params["notes"].default is True


@pytest.mark.parametrize("view", sorted(ALL_VIEWS))
def test_notes_print_once_and_only_with_notes_true(es, view, capsys):
    fn = PG.waterfall_average if view == "average" else getattr(PG, view)
    args = {"compare": ([0, 1],), "group_difference": (np.arange(len(es)) < 50,)}.get(view, ())
    fig = fn(es, *args)
    out = capsys.readouterr().out
    assert out.strip() == fig.notes.strip() and out.startswith("shapcub · ")
    fn(es, *args, notes=False)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("view", sorted(ALL_VIEWS))
def test_clean_figure_has_no_guarantee_words_and_annotated_figure_has_them(es, view):
    clean = all_strings(ALL_VIEWS[view](es))
    labels = {v for v in es.guarantees.values()} | {G_ROWS, G_ALL}
    assert not any(lab in clean for lab in labels), clean
    assert "exact" not in clean and "This does not prove" not in clean
    annotated = all_strings(ALL_VIEWS[view](es, annotations=True))
    assert style.display_text(es.guarantees["values"]) in annotated     # drawn with '≤' (display only)
    assert "<=" not in annotated and "<=" in es.guarantees["values"]
    assert style.display_text(es.verdict.headline.split(". ")[0]) in annotated     # the verdict as a card
    assert artists(ALL_VIEWS[view](es, annotations=True), GID_VIEW.get(view, view), "caption")


@pytest.mark.parametrize("view", sorted(ALL_VIEWS))
@pytest.mark.parametrize("tier", ["full", "none"])
def test_views_need_no_pair_tables(view, tier):
    s = SF.make_set("canonical", 30, tier=tier)
    ALL_VIEWS[view](s)


@pytest.mark.parametrize("view", sorted(ALL_VIEWS))
def test_no_clipped_or_overlapping_text(long_names, view):
    assert text_collisions(ALL_VIEWS[view](long_names)) == []
    assert layout_ok(ALL_VIEWS[view](long_names)) == []


@pytest.mark.parametrize("view", sorted(ALL_VIEWS))
def test_no_clipped_or_overlapping_text_with_highlight_and_few_features(es, view):
    kw = {} if view in ("compare", "group_difference") else {"highlight": 5}
    if view in ("importance", "beeswarm", "summary"):
        kw["max_display"] = 3
    assert layout_ok(ALL_VIEWS[view](es, **kw)) == []


@pytest.mark.parametrize("view", sorted(ALL_VIEWS))
def test_no_clipped_or_overlapping_text_annotated_dark_and_warned(view):
    s = warned_set()
    assert layout_ok(ALL_VIEWS[view](s, annotations=True, theme="dark")) == []


@pytest.mark.parametrize("view", ["importance", "beeswarm", "summary", "average", "group_difference"])
@pytest.mark.parametrize("n", [40, 60])
def test_many_long_features_lay_out(view, n):
    s = wide_set(n)
    fig = ALL_VIEWS[view](s, max_display=n)
    assert layout_ok(fig) == []


@pytest.mark.parametrize("view", sorted(ALL_VIEWS))
def test_wording_rule_on_every_figure_string_and_the_notes(view):
    for s in (SF.make_set("random", 40), warned_set(), SF.make_set("canonical", 8)):
        for ann in (False, True):
            fig = ALL_VIEWS[view](s, annotations=ann) if view != "compare" else PG.compare(
                s, [0, 1], notes=False, annotations=ann)
            for t in texts(fig):                  # each text, and the wrapped blocks read as one
                assert wording_violations(t.get_text()) == [] or t.get_gid().split("/")[2] in (
                    "caption", "verdict"), t.get_text()
            assert wording_violations(all_strings(fig)) == []
            assert wording_violations(fig.notes) == [], fig.notes


@pytest.mark.parametrize("view", ["importance", "beeswarm", "average", "group_difference"])
@pytest.mark.parametrize("annotations", [False, True])
def test_caller_axes(es, view, annotations):
    fig = Figure(figsize=(9, 8), layout="constrained")
    ax = fig.subplots()
    out = ALL_VIEWS[view](es, ax=ax, annotations=annotations)
    assert out is fig
    laid_out(fig)
    r = fig.canvas.get_renderer()
    titles = artists(fig, view, "title")
    assert titles
    box = ax.get_window_extent(r)
    for t in titles:                                       # above the axes and not wider than it
        b = t.get_window_extent(r)
        assert b.y0 >= box.y1 - 1 and b.x1 <= box.x1 + 1
    assert layout_ok(fig) == []


def test_dark_theme_tokens(es):
    fig = PG.importance(es, theme="dark", notes=False)
    assert hex_colour(fig.get_facecolor()) == DARK.surface.lower()
    for p in artists(fig, "importance", "net"):
        if hasattr(p, "get_path") and hasattr(p, "get_facecolor"):
            assert hex_colour(p.get_facecolor()) == DARK.slate.lower()
    (t,) = artists(fig, "importance", "title", 0)
    assert hex_colour(t.get_color()) == DARK.ink.lower()


def test_unknown_highlight_and_type_errors(es):
    with pytest.raises(IndexError):
        PG.importance(es, highlight=len(es))
    with pytest.raises(TypeError):
        PG.beeswarm(es, highlight=True)


def _ticks_beyond(ax, lo: float, hi: float) -> bool:
    t = [v for v in ax.get_xticks() if min(ax.get_xlim()) - 1e-12 <= v <= max(ax.get_xlim()) + 1e-12]
    return max(t) >= hi - 1e-12 and min(t) <= lo + 1e-12


# ------------------------------------------------------------------ importance
def test_importance_bars_are_reliance_in_slate_and_chain_ends_at_net(es):
    imp = R.importance(es)
    fig = PG.importance(es, notes=False)
    for i in range(len(es.feature_names)):
        R_i = float(np.mean(np.abs(es.values[:, i])))
        assert extent(fig, "importance", "net", i) == pytest.approx((0.0, R_i), abs=TOL)
        (drop,) = artists(fig, "importance", "drop", i)
        assert drop.get_xdata()[0] == pytest.approx(R_i, abs=TOL)            # the chain lands on the net value
        alone = [a for a in artists(fig, "importance", "alone", i) if hasattr(a, "get_path")]
        if alone:
            assert sorted(path_extent(alone[0])[:2]) == pytest.approx(sorted((0.0, imp.alone[i])), abs=TOL)
        (val,) = artists(fig, "importance", "net", (i, "value"))
        assert val.get_text() == fmt_sig(R_i, 2)                                # no sign
        (p,) = [a for a in artists(fig, "importance", "net", i) if hasattr(a, "get_path")]
        assert hex_colour(p.get_facecolor()) == LIGHT.slate.lower()
    assert [k for k, _ in row_labels(fig, "importance")] == [str(int(i)) for i in imp.order]  # importance order
    ax = fig.axes[0]
    assert _ticks_beyond(ax, 0.0, float(np.max(imp.ci_high)))


def test_importance_parts_are_slate_tints_never_direction(es):
    fig = PG.importance(es, notes=False)
    allowed = {style._slate_part(LIGHT, k).lower() for k in ("alone", "pairs", "higher")}
    for role in ("alone", "pairs", "higher"):
        for p in artists(fig, "importance", role):
            if hasattr(p, "get_path"):
                assert hex_colour(p.get_facecolor()) in allowed
    for c in (LIGHT.up, LIGHT.down):
        assert c.lower() not in {hex_colour(p.get_facecolor()) for p in fig.axes[0].patches}


def test_importance_whiskers_are_bootstrap_intervals_knocked_out_over_the_bar(es):
    imp = R.importance(es)
    fig = PG.importance(es, notes=False)
    for i in range(len(es.feature_names)):
        (wh,) = artists(fig, "importance", "whisker", i)
        x = wh.get_xdata()
        assert min(x) == pytest.approx(imp.ci_low[i], abs=TOL) and max(x) == pytest.approx(imp.ci_high[i], abs=TOL)
        (ko,) = artists(fig, "importance", "whisker", (i, "knockout"))
        assert hex_colour(ko.get_color()) == LIGHT.surface.lower()
    assert "95% interval over rows" in all_strings(fig)


def test_importance_ties_in_notes_always_drawn_only_with_annotations(es):
    imp = R.importance(es)
    o = [int(i) for i in imp.order]
    want = {(a, b) for a, b in zip(o, o[1:]) if imp.tied_with_next[a]}
    assert want, "the random set has ties (x1, x2 and x3, x4 are close)"
    clean = PG.importance(es, notes=False)
    assert artists(clean, "importance", "tie") == []
    assert "Tied (" in clean.notes and " ≈ " in clean.notes
    fig = PG.importance(es, notes=False, annotations=True)
    drawn = {tuple(int(v) for v in gid_key(a).split(",")) for a in artists(fig, "importance", "tie")
             if gid_key(a).count(",") == 1}
    assert drawn == want
    assert "difference includes 0 (interval over rows)" in all_strings(fig)
    assert layout_ok(fig) == []


def test_importance_no_intervals_below_10_rows(es):
    fig = PG.importance(es, rows=slice(0, 8), notes=False)
    assert artists(fig, "importance", "whisker") == []
    assert artists(fig, "importance", "tie") == []
    assert "Intervals need at least 10 rows." in fig.notes


def test_importance_rows_features_and_rest_row(es):
    fig = PG.importance(es, rows=slice(10, 70), features=["x0", "x3", "x5", "x6"], max_display=3, notes=False)
    V = es.values[10:70]
    R_ = np.abs(V).mean(axis=0)
    order = sorted([0, 3, 5, 6], key=lambda i: -R_[i])
    names = [t for k, t in row_labels(fig, "importance") if k != "rest"]
    assert names == [es.feature_names[i] for i in order[:3]]
    (rest,) = artists(fig, "importance", "tail", "rest")
    assert rest.get_text() == f"largest {fmt_sig(R_[order[3]], 2)}, all below {fmt_sig(R_[order[2]], 2)}"
    (lab,) = artists(fig, "importance", "label", "rest")
    assert lab.get_text() == "1 other feature"
    for i in order[:3]:
        assert extent(fig, "importance", "net", i)[1] == pytest.approx(R_[i], abs=TOL)
    assert "Over 60 rows" in all_strings(fig)


def test_importance_without_split_and_warned_notes():
    s = warned_set(40, 5)
    fig = PG.importance(s, split=False, notes=False)
    assert artists(fig, "importance", "alone") == []
    assert "5 warned rows included" in fig.notes
    assert "Parts:" not in fig.notes
    assert "+ in pairs" not in all_strings(fig)


def test_importance_highlight_rings_abs_value_on_the_bar_and_values_stay_clear(es):
    fig = PG.importance(es, highlight=-1, notes=False)
    imp = R.importance(es)
    (ring,) = artists(fig, "importance", "highlight", "points")
    assert np.allclose(ring.get_xdata(), np.abs(es.values[-1, imp.order]), atol=TOL)
    assert hex_colour(ring.get_markeredgecolor()) == LIGHT.ink.lower()
    assert artists(fig, "importance", "highlight", ("points", "line"))
    assert f"row {es.index[-1]}" in all_strings(fig)
    assert layout_ok(fig) == []


def test_importance_gap_line_only_with_annotations_when_a_gap_exceeds_its_floor(es):
    assert artists(PG.importance(es, annotations=True, notes=False), "importance", "gap_line") == []
    s = dataclasses.replace(es, efficiency_gap=np.full(len(es), 0.4))
    assert artists(PG.importance(s, notes=False), "importance", "gap_line") == []
    fig = PG.importance(s, annotations=True, notes=False)
    (line,) = artists(fig, "importance", "gap_line")
    assert line.get_xdata()[0] == pytest.approx(0.4 / len(es.feature_names), abs=TOL)
    assert "gap share" in all_strings(fig)


# ------------------------------------------------------------------ beeswarm
def _points(fig, i: int) -> tuple[np.ndarray, np.ndarray]:
    (c,) = [a for a in artists(fig, "beeswarm", "point", i) if isinstance(a, PathCollection)]
    xy = c.get_offsets()
    return np.asarray(xy[:, 0]), np.asarray(xy[:, 1])


def test_beeswarm_points_are_values_with_bounded_offsets(es):
    imp = R.importance(es)
    fig = PG.beeswarm(es, notes=False)
    half = None
    for y, i in enumerate(imp.order):
        x, yy = _points(fig, int(i))
        assert np.allclose(np.sort(x), np.sort(es.values[:, i]), atol=TOL)
        assert np.all(np.abs(yy - (y + 0.5)) <= 0.45)
        assert np.ptp(yy) > 0                         # density shows as width
    assert artists(fig, "beeswarm", "cue") == []     # no direction cue over dots coloured by value


@pytest.mark.parametrize("view", ["beeswarm", "summary"])
def test_swarm_axis_reaches_past_the_far_side_only(es, view):
    """A lopsided swarm (−2.6…7.3): a tick reaches past the dot farthest from 0, and the near side
    only fits its dots (not −5…10, as round ticks reaching past both ends would give)."""
    V = np.where(es.values > 0, es.values / np.nanmax(es.values) * 7.3,
                 es.values / -np.nanmin(es.values) * 2.6)                      # lopsided: −2.6 … 7.3
    lop = dataclasses.replace(es, values=V)
    fig = PG.beeswarm(lop, notes=False) if view == "beeswarm" else PG.summary(lop, notes=False)
    ax = max(fig.axes, key=lambda a: sum(len(c.get_offsets()) for c in a.collections
                                         if isinstance(c, PathCollection)))      # the axes with the dots
    lo, hi = float(np.nanmin(V)), float(np.nanmax(V))
    far = max((lo, hi), key=abs)
    assert _ticks_beyond(ax, min(0.0, far), max(0.0, far))
    x0, x1 = sorted(ax.get_xlim())
    assert x0 <= lo and hi <= x1
    assert (x1 - x0) <= 1.15 * (hi - lo)                    # the swarm uses most of the axes (was 1.23)


def test_beeswarm_numeric_colours_are_rank_on_the_teal_ramp(canon):
    fig = PG.beeswarm(canon, notes=False)
    fc = R.feature_colours(canon, 0)
    (sc,) = artists(fig, "beeswarm", "point", 0)
    got = sc.get_facecolors()[:, :3]
    want = style.teal_cmap("light")(fc.rank)[:, :3]
    assert {tuple(np.round(c, 6)) for c in got} == {tuple(np.round(c, 6)) for c in want}
    assert "feature value" in all_strings(fig) and "low" in all_strings(fig) and "high" in all_strings(fig)


def test_beeswarm_categories_listed_in_the_key(es):
    fig = PG.beeswarm(es, notes=False)
    fc = R.feature_colours(es, 7)
    words = [t.get_text() for t in texts(fig)]
    for c in fc.categories:
        assert c in words
    (sc,) = artists(fig, "beeswarm", "point", 7)
    cols = {hex_colour(c) for c in sc.get_facecolors()}
    assert cols <= {c.lower() for c in (*LIGHT.categories, LIGHT.other)}
    assert artists(fig, "beeswarm", "key", (7, 0))


def test_beeswarm_other_and_missing_categories_in_the_other_grey():
    s = SF.make_set("random", 80)
    codes = s.codes.copy()
    codes[:5, 7] = -1                                         # missing
    cats = {"colour": s.categories["colour"] + ["c4", "c5", "c6"]}
    codes[5:20, 7] = 4 + (np.arange(15) % 3)                  # 7 categories: 2 go to 'other'
    s = dataclasses.replace(s, codes=codes, categories=cats)
    fig = PG.beeswarm(s, notes=False)
    fc = R.feature_colours(s, 7)
    words = [t.get_text() for t in texts(fig)]
    assert f"other ({fc.n_other}) or missing" in words
    (sc,) = artists(fig, "beeswarm", "point", 7)
    x = sc.get_offsets()[:, 0]
    cols = [hex_colour(c) for c in sc.get_facecolors()]
    grey = {j for j, c in enumerate(cols) if c == LIGHT.other.lower()}
    for r in range(5):                                         # the missing rows are grey
        assert any(np.isclose(x[j], s.values[r, 7]) for j in grey)


def test_beeswarm_keys_keep_full_names_and_no_orphan_line():
    s = SF.make_set("random", 80)
    cats = {"colour": ["a long category", "another long one", "short", "mid length"]}
    s = dataclasses.replace(s, categories=cats)
    fig = PG.beeswarm(s, notes=False)
    keys = [a for a in artists(fig, "beeswarm", "key") if isinstance(a, Text)]
    assert {a.get_text() for a in keys} >= set(cats["colour"][:2])
    lines: dict = {}
    for a in keys:
        lines.setdefault(round(a.xyann[1], 3), []).append(a)
    if len(lines) > 1:
        assert len(lines[min(lines)]) > 1                     # the last line is never one entry alone
    assert layout_ok(fig) == []


def test_beeswarm_numeric_player_named_categorical_uses_its_values():
    s = SF.make_set("canonical", 40, categorical=False)
    cat = s.categorical.copy()
    cat[7] = True                                             # numeric x7 named in categorical=
    s = dataclasses.replace(s, categorical=cat)
    fig = PG.beeswarm(s, notes=False)
    assert artists(fig, "beeswarm", "key", (7, 0))


def test_beeswarm_highlight_rings_the_row_centres_with_a_line(es):
    fig = PG.beeswarm(es, highlight=4, notes=False)
    imp = R.importance(es, ci=None)
    (pts,) = artists(fig, "beeswarm", "highlight", "points")
    (line,) = artists(fig, "beeswarm", "highlight", ("points", "line"))
    (halo,) = artists(fig, "beeswarm", "highlight", ("points", "halo"))
    assert np.allclose(pts.get_xdata(), es.values[4, imp.order], atol=TOL)
    assert np.allclose(line.get_ydata(), pts.get_ydata())
    assert np.allclose(pts.get_ydata(), np.arange(len(imp.order)) + 0.5)
    assert hex_colour(pts.get_markeredgecolor()) == LIGHT.ink.lower()
    assert hex_colour(halo.get_markeredgecolor()) == LIGHT.surface.lower()
    assert pts.get_zorder() > max(c.get_zorder() for c in artists(fig, "beeswarm", "point"))


def test_beeswarm_rest_row(es):
    fig = PG.beeswarm(es, max_display=5, notes=False)
    (t,) = artists(fig, "beeswarm", "tail", "rest")
    assert t.get_text() == "not shown"
    (lab,) = artists(fig, "beeswarm", "label", "rest")
    assert lab.get_text() == "3 other features"


def test_beeswarm_5000_rows_under_two_seconds():
    rng = np.random.default_rng(0)
    base = SF.make_set("canonical", 50)
    N = 5000
    take = rng.integers(0, 50, N)
    big = dataclasses.replace(
        base, index=list(range(N)), data=base.data[take], codes=base.codes[take], prediction=base.prediction[take],
        baseline=base.baseline[take], efficiency_gap=base.efficiency_gap[take],
        roundoff_floor=base.roundoff_floor[take], values=base.values[take] + 0.01 * rng.normal(size=(N, 8)),
        raw_values=base.raw_values[take], alone=base.alone[take], full_context=base.full_context[take],
        pairs_part=base.pairs_part[take], higher_part=base.higher_part[take], diagnostics=base.diagnostics[take])
    t0 = time.perf_counter()
    fig = PG.beeswarm(big, notes=False)
    laid_out(fig)
    assert time.perf_counter() - t0 < 2.0
    (sc,) = artists(fig, "beeswarm", "point", 0)
    assert sc.get_sizes()[0] == pytest.approx(style.dot_style(style.Scale(fig.get_figwidth()), N)["s"])


# ------------------------------------------------------------------ average waterfall
def _steps(fig) -> list:
    return [a for a in artists(fig, "average", "step") if hasattr(a, "get_path")]


@pytest.mark.parametrize("rows", [None, slice(0, 30), [3, 9, 27, 40], np.arange(120) % 2 == 0])
def test_average_steps_sum_to_mean_difference(es, rows):
    fig = PG.waterfall_average(es, rows=rows, max_display=4, notes=False)
    ids = R._row_ids(es, rows)
    avg = R.average(es, rows)
    total = avg.baseline
    keys = [int(i) for i in avg.order[:4]] + ["tail"]
    for k in keys:
        (p,) = [a for a in artists(fig, "average", "step", k) if hasattr(a, "get_path")]
        step = float(np.sum(avg.values[avg.order[4:]])) if k == "tail" else float(avg.values[k])
        x0, x1, _, _ = path_extent(p)
        assert (x0, x1) == pytest.approx(tuple(sorted((total, total + step))), abs=1e-12)
        assert hex_colour(p.get_facecolor()) == (LIGHT.up if step >= 0 else LIGHT.down).lower()
        total += step
    want = es.prediction[ids].mean()
    assert total == pytest.approx(want, abs=1e-12)
    (end,) = artists(fig, "average", "endpoint", "end")
    assert end.get_xdata()[0] == pytest.approx(want, abs=1e-12)
    v0, vN = fmt_levels([avg.baseline, avg.prediction])
    assert any(f"On average over {len(ids):,} rows" in t.get_text() for t in artists(fig, "average", "title"))
    assert "contributions of opposite sign cancel in this average" in all_strings(fig)


def test_average_order_is_abs_mean_value_not_reliance(es):
    fig = PG.waterfall_average(es, max_display=20, notes=False)
    avg = R.average(es)
    labs = row_labels(fig, "average")
    assert [t for _, t in labs[1:-1]] == [es.feature_names[i] for i in avg.order]
    assert labs[0][1] == "reference average" and labs[-1][1] == "average prediction"


def test_average_tail_and_custom_label(es):
    fig = PG.waterfall_average(es, rows=slice(0, 50), label="first fifty", max_display=3, notes=False)
    labs = row_labels(fig, "average")
    assert labs[4] == ("tail", "5 other features")
    assert "(first fifty)" in all_strings(fig)


def test_average_highlight_starts_where_the_step_starts(es):
    fig = PG.waterfall_average(es, highlight=2, max_display=20, notes=False)
    avg = R.average(es)
    totals = avg.baseline + np.concatenate(([0.0], np.cumsum(avg.values[avg.order])))
    for s, i in enumerate(avg.order):
        (m,) = artists(fig, "average", "highlight", int(i))
        assert m.get_xdata()[0] == pytest.approx(totals[s] + es.values[2, i], abs=TOL)
        (seg,) = artists(fig, "average", "highlight", (int(i), "segment"))
        assert seg.get_xdata()[0] == pytest.approx(totals[s], abs=TOL)
    assert f"row {es.index[2]}" in all_strings(fig)
    assert layout_ok(fig) == []


# ------------------------------------------------------------------ compare
def test_compare_shares_x_and_feature_order(es):
    rows = [0, 5, 9, 11]
    fig = PG.compare(es, rows, max_display=3, notes=False)
    axes = [a for a in fig.axes if a.axison]
    assert len(axes) == 4
    assert len({a.get_xlim() for a in axes}) == 1
    V = np.abs(es.values[rows])
    union = set()
    for r in range(4):
        union |= set(np.argsort(-V[r], kind="stable")[:3].tolist())
    ranked = [int(i) for i in np.argsort(-V.mean(axis=0), kind="stable") if i in union]
    for r in rows:
        for i in ranked:
            assert extent(fig, "compare", "net", (r, i)) == pytest.approx(tuple(sorted((0.0, es.values[r, i]))),
                                                                       abs=TOL)
            (drop,) = artists(fig, "compare", "drop", (r, i))
            assert drop.get_xdata()[0] == pytest.approx(es.values[r, i], abs=TOL)
    first = sorted([a for a in artists(fig, "compare", "label") if gid_key(a).count(",") == 1
                    and gid_key(a).startswith(f"{rows[0]},")], key=lambda a: a.xy[1])
    assert [a.get_text() for a in first][:len(ranked)] == [es.feature_names[i] for i in ranked]
    assert _ticks_beyond(axes[0], float(np.min(es.values[rows])), float(np.max(es.values[rows])))


def test_compare_limits(es):
    with pytest.raises(ValueError, match="at most 6"):
        PG.compare(es, list(range(7)))
    with pytest.raises(TypeError):
        PG.compare(es, 3)
    fig = Figure(figsize=(10, 6), layout="constrained")
    with pytest.raises(ValueError):
        PG.compare(es, [0, 1], ax=[fig.add_subplot(111)])


def test_compare_titles_two_lines_with_levels(es):
    """The row on its own line in semibold, the prediction as the local title prints it (fmt_levels
    against the row's reference) on the next, in secondary ink."""
    fig = PG.compare(es, [0, 1, 2], notes=False)
    for r in (0, 1, 2):
        (a,) = artists(fig, "compare", "section", (r, 0))
        (b,) = artists(fig, "compare", "section", (r, 1))
        vN = fmt_levels([es.prediction[r], es.baseline[r]])[0]
        assert a.get_text().startswith(f"row {es.index[r]}")
        assert b.get_text().startswith(f"{es.output_words.short} {vN}")
        assert hex_colour(b.get_color()) == LIGHT.ink2.lower()
    assert layout_ok(fig) == []


def test_compare_caller_axes(es):
    fig = Figure(figsize=(12, 7), layout="constrained")
    axes = fig.subplots(1, 2)
    assert PG.compare(es, [0, 1], ax=axes, notes=False) is fig
    assert axes[0].get_xlim() == axes[1].get_xlim()
    assert layout_ok(fig) == []


# ------------------------------------------------------------------ group difference
def test_group_difference_bars_interval_colours_and_cue(es):
    mask = es.data[:, 0] > 0
    gd = R.group_difference(es, mask, names=("high x0", "low x0"))
    fig = PG.group_difference(es, mask, names=("high x0", "low x0"), notes=False)
    for i in range(len(es.feature_names)):
        d = gd["diff"][i]
        assert extent(fig, "group_difference", "net", i) == pytest.approx(tuple(sorted((0.0, d))), abs=TOL)
        (wh,) = artists(fig, "group_difference", "whisker", i)
        assert min(wh.get_xdata()) == pytest.approx(gd["ci_low"][i], abs=TOL)
        (bar,) = [a for a in artists(fig, "group_difference", "net", i) if hasattr(a, "get_path")]
        assert hex_colour(bar.get_facecolor()) == (LIGHT.up if d >= 0 else LIGHT.down).lower()
        (val,) = artists(fig, "group_difference", "net", (i, "value"))
        includes_zero = gd["ci_low"][i] <= 0 <= gd["ci_high"][i]
        assert hex_colour(val.get_color()) == (LIGHT.muted if includes_zero else LIGHT.ink).lower()
    assert np.any(gd["diff"] > 0) and np.any(gd["diff"] < 0)
    (lo,) = artists(fig, "group_difference", "cue", "lower")
    (hi,) = artists(fig, "group_difference", "cue", "higher")
    assert lo.get_text() == "← higher for low x0" and hi.get_text() == "higher for high x0 →"
    assert "interval includes 0" in all_strings(fig)
    (ax_title,) = artists(fig, "group_difference", "axis_title")
    assert ax_title.get_text() == "Difference of mean contributions (prediction): high x0 minus low x0"


def test_group_difference_rows_largest_difference_first(es):
    """The rows are drawn largest |difference| first, so the feature the title
    says 'differs most' is the first row (they were in importance order, the named one far down)."""
    mask = es.data[:, 0] > 0
    gd = R.group_difference(es, mask)
    fig = PG.group_difference(es, mask, notes=False)
    ys = {}
    for i in range(len(es.feature_names)):
        (bar,) = [a for a in artists(fig, "group_difference", "net", i) if hasattr(a, "get_path")]
        _, _, y0, y1 = path_extent(bar)
        ys[i] = 0.5 * (y0 + y1)
    order = sorted(ys, key=ys.get)                                 # top row first (y grows downwards)
    mags = [abs(gd["diff"][i]) for i in order]
    assert mags == sorted(mags, reverse=True)
    assert f"{es.feature_names[order[0]]} differs most" in all_strings(fig)


def test_group_difference_title_names_ties_together(es, monkeypatch):
    """Two features with the same printed difference (adult: sex and
    marital-status, both −0.64) are named together; the title does not single one out."""
    mask = es.data[:, 0] > 0
    gd = dict(R.group_difference(es, mask))
    diff = np.zeros_like(np.asarray(gd["diff"], dtype=float))
    diff[1], diff[2] = -0.641, -0.637
    gd["diff"] = diff
    monkeypatch.setattr(PG._red, "group_difference", lambda *a, **k: gd)
    title = all_strings(PG.group_difference(es, mask, notes=False))
    n1, n2 = es.feature_names[1], es.feature_names[2]
    assert f"{n1} and {n2} differ most (−0.64, −0.64)" in title
    assert "differs most" not in title


def test_group_difference_small_group_has_no_interval(es):
    mask = np.zeros(len(es), dtype=bool)
    mask[:5] = True
    fig = PG.group_difference(es, mask, notes=False)
    assert artists(fig, "group_difference", "whisker") == []
    assert "Intervals need at least 10 rows in each group." in fig.notes


# ------------------------------------------------------------------ composite and accessor
def test_summary_shares_rows_and_stays_narrow(es):
    fig = PG.summary(es, notes=False)
    a_i, a_b = fig.axes[:2]
    assert a_i.get_ylim() == a_b.get_ylim()
    imp = R.importance(es)
    assert [k for k, _ in row_labels(fig, "importance")] == [str(int(i)) for i in imp.order]
    assert artists(fig, "importance", "net") and artists(fig, "beeswarm", "point")
    assert fig.get_figwidth() <= PG._SUMMARY_MAX_WIDTH + 1e-9
    s = all_strings(fig)
    assert "Mean |contribution|" in s and "Contribution in each row" in s
    # shared rows: the swarm of a feature is centred on its label and net bar
    for i in imp.order:
        (lab,) = artists(fig, "importance", "label", int(i))
        (pts,) = artists(fig, "beeswarm", "point", int(i))
        yy = pts.get_offsets()[:, 1]
        assert 0.5 * (yy.min() + yy.max()) == pytest.approx(lab.xy[1], abs=0.05)
    assert layout_ok(fig) == []


def test_summary_text_argument_is_replaced_by_annotations(es):
    with pytest.raises(TypeError, match="annotations="):
        PG.summary(es, text=False)
    with pytest.raises(TypeError, match="annotations="):
        es.plot(text=True)


def test_summary_caller_axes_and_keywords(es):
    fig = Figure(figsize=(14, 7), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    assert PG.summary(es, ax=axes, max_display=5, highlight=1, notes=False) is fig
    assert layout_ok(fig) == []
    with pytest.raises(ValueError):
        PG.summary(es, ax=[axes[0]], notes=False)
    with pytest.raises(TypeError):
        PG.summary(es, colour="red", notes=False)


def test_accessor_repr_hints_and_delegates(es):
    acc = es.plot
    assert isinstance(acc, PG.GlobalPlots)
    r = repr(acc)
    for name in ("importance", "beeswarm", "dependence", "interactions", "waterfall", "compare", "group_difference"):
        assert f"es.plot.{name}" in r
    hints = {"bar": "es.plot.importance() (reliance, shap's global bar)",
             "bars": "one row: es[i].plot.bars(); several rows: es.plot.compare(rows)",
             "scatter": "dependence", "heatmap": "interactions", "force": "no force plot; es.to_shap() for shap's"}
    for name, hint in hints.items():
        with pytest.raises(AttributeError) as err:
            getattr(acc, name)
        assert hint in str(err.value)
    with pytest.raises(AttributeError):
        acc.no_such_view
    assert isinstance(acc(notes=False), Figure)
    assert isinstance(acc.waterfall(rows=slice(0, 20), notes=False), Figure)
    assert isinstance(acc.importance(split=False, notes=False, annotations=True), Figure)
    assert isinstance(acc.compare([1, 2], notes=False), Figure)
    assert isinstance(acc.group_difference(np.arange(len(es)) < 60, notes=False), Figure)
    assert callable(acc.dependence) and callable(acc.interactions)


def test_views_make_no_model_call_and_leave_the_set_unchanged(es):
    before = (es.n_model_calls, es.n_predictions, es.values.copy())
    for view in ALL_VIEWS.values():
        view(es)
    assert (es.n_model_calls, es.n_predictions) == before[:2]
    np.testing.assert_array_equal(es.values, before[2])


def test_savefig_runs_at_the_figure_dpi(es, tmp_path):
    PG.summary(es, highlight=0, notes=False).savefig(tmp_path / "summary.png")
    assert (tmp_path / "summary.png").stat().st_size > 0


def test_module_imports_no_matplotlib():
    import subprocess
    import sys
    code = ("import sys, shapcub.plots_global; "
            "assert not {'matplotlib', 'pandas', 'shap', 'shapiq'} & set(sys.modules), sorted(sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_summary_annotated_caption_is_the_global_text(es):
    pytest.importorskip("shapcub.text_global")
    fig = PG.summary(es, highlight=3, max_display=5, annotations=True, notes=False)
    want = " ".join(es.text(highlight=3).split())
    assert want in all_strings(fig)
    assert wording_violations(want, text=True) == []
    assert layout_ok(fig) == []
    clean = PG.summary(es, highlight=3, max_display=5, notes=False)
    assert want not in all_strings(clean)
    assert " ".join(es.text().split()) in " ".join(clean.notes.split())


def test_global_levels_agree_between_title_and_notes(es):
    vN, v0 = fmt_levels([float(np.mean(es.prediction)), float(np.mean(es.baseline))])
    fig = PG.beeswarm(es, notes=False)
    title = " ".join(t.get_text() for t in artists(fig, "beeswarm", "title"))
    assert f"{vN} over {len(es)} rows, against a reference average of {v0}" in title


def test_group_difference_muted_rule_is_shown_with_a_value_of_the_figure(es):
    """The legend shows the muted-ink rule with a value the figure prints in muted ink, never an
    invented number that a reader would take for data, and no entry when no value's interval
    includes 0."""
    mask = es.data[:, 0] > 0
    gd = R.group_difference(es, mask, names=("high x0", "low x0"))
    fig = PG.group_difference(es, mask, names=("high x0", "low x0"), notes=False)
    legend = [t.get_text() for t in artists(fig, "group_difference", "legend") if hasattr(t, "get_text")]
    muted = {fmt_sig(gd["diff"][i], 2, signed=True) for i in range(len(es.feature_names))
             if gd["ci_low"][i] <= 0 <= gd["ci_high"][i]}
    assert muted and "interval includes 0" in legend
    samples = [s for s in legend if s not in ("interval includes 0", "95% interval over rows")
               and any(ch.isdigit() for ch in s)]
    assert samples and set(samples) <= muted
