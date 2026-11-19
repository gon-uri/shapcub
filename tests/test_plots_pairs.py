"""Tests of shapcub.plots_pairs: dependence and
interaction views of a data set, read from the artists handed to matplotlib (by gid), never from pixels
."""
from __future__ import annotations

import dataclasses
import io
import subprocess
import sys

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PathCollection  # noqa: E402
from matplotlib.colors import to_hex, to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, PathPatch  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import _set_factory as SF  # noqa: E402
from _artists import artists, hex_colour, overlapping_texts, path_extent, texts_outside, visible_texts  # noqa: E402
from shapcub import plots_pairs as PP  # noqa: E402
from shapcub import reductions as R  # noqa: E402
from shapcub import style  # noqa: E402
from shapcub._common import fmt_pct, fmt_sig, wording_violations  # noqa: E402

LONG = ["age", "capital gain", "capital loss", "hours per week", "sampling weight", "work class",
        "native country of the person interviewed in the survey", "marital status"]
LIGHT, DARK = style.TOKENS["light"], style.TOKENS["dark"]


# ------------------------------------------------------------------ fixtures and helpers
@pytest.fixture(scope="module")
def canon():
    return SF.make_set("canonical", 200)


@pytest.fixture(scope="module")
def rand():
    return SF.make_set("random", 120)


@pytest.fixture(scope="module")
def tiers():
    return {t: SF.make_set("canonical", 60, tier=t) for t in ("full", "index", "sums", "none")}


@pytest.fixture(autouse=True)
def _no_pyplot_figures():
    plt.close("all")
    yield
    assert plt.get_fignums() == []      # show=False never registers a figure with pyplot


def dep(es, feature, **kw):
    kw.setdefault("notes", False)
    return PP.dependence(es, feature, **kw)


def mat(es, **kw):
    kw.setdefault("notes", False)
    return PP.interactions(es, **kw)


def strings(fig) -> list[str]:
    return [" ".join(t.get_text().split()) for t in visible_texts(fig)]


def joined(fig) -> str:
    return " | ".join(strings(fig))


def notes_of(fig) -> str:
    """The notes on one line, lower case (remarks start sentences)."""
    return " ".join(fig.notes.split()).lower()


def offsets(coll) -> np.ndarray:
    return np.asarray(coll.get_offsets(), dtype=float)


def layout_problems(fig) -> list:
    return overlapping_texts(fig) + [("outside", s) for s in texts_outside(fig)]


def wide_set(n: int, N: int = 30, seed: int = 0):
    """A set of n players built by hand from a factory set (fields consistent: parts add up, pair
    tables symmetric with the row-sum identity); for sizes brute force cannot reach."""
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


def with_group(es):
    """The set with player 3 turned into a group of two columns."""
    names = list(es.feature_names)
    names[3] = "x3 group"
    g = np.zeros(len(names), dtype=bool)
    g[3] = True
    return dataclasses.replace(es, feature_names=names, is_group=g, groups={"x3 group": ["x3a", "x3b"]})


def facecolours_hex(coll) -> list[str]:
    return [to_hex(c, keep_alpha=False) for c in coll.get_facecolors()]


# ------------------------------------------------------------------ common contract
def test_module_import_is_light():
    code = ("import sys, shapcub.plots_pairs; "
            "assert not {'pandas', 'matplotlib', 'shap', 'shapiq'} & set(sys.modules), sorted(sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("view", ["dependence", "interactions"])
def test_every_view_returns_a_canvas_figure_outside_pyplot(canon, view):
    fig = dep(canon, "x1") if view == "dependence" else mat(canon)
    assert isinstance(fig, Figure) and fig.get_dpi() == style.FIGURE_DPI
    assert fig.get_figwidth() == (style.WIDTH if view == "dependence" else PP._FIG_WIDTH)
    fig.savefig(io.BytesIO(), format="png")


@pytest.mark.parametrize("view", ["dependence", "interactions"])
def test_notes_printed_once_and_kept_on_the_figure(canon, capsys, view):
    fig = PP.dependence(canon, "x1") if view == "dependence" else PP.interactions(canon)
    out = capsys.readouterr().out
    assert out.strip() == fig.notes.strip() and out.startswith(f"shapcub · {view}: ")
    assert len(fig.notes.splitlines()) <= 16 and all(len(ln) <= 100 for ln in fig.notes.splitlines())
    fig = PP.dependence(canon, "x1", notes=False) if view == "dependence" else PP.interactions(canon, notes=False)
    assert capsys.readouterr().out == "" and fig.notes.startswith("shapcub")


def test_dependence_on_caller_axes(canon):
    fig = Figure(figsize=(7, 5), layout="constrained")
    ax = fig.subplots()
    assert dep(canon, "x1", ax=ax) is fig
    assert artists(fig, "dependence", "point", 1) and artists(fig, "dependence", "alone_point", 1)
    fig2 = Figure(figsize=(7, 7), layout="constrained")
    a, b = fig2.subplots(2, 1)
    dep(canon, "x1", show_pair=True, ax=[a, b])
    assert a.get_shared_x_axes().joined(a, b)
    assert layout_problems(fig) == [] and layout_problems(fig2) == []
    with pytest.raises(ValueError, match="2 Axes"):
        dep(canon, "x1", show_pair=True, ax=a)


def test_interactions_on_caller_axes(canon):
    fig = Figure(figsize=(12, 6), layout="constrained")
    m, lst = fig.subplots(1, 2)
    mat(canon, ax=[m, lst])
    im = R.interaction_matrix(canon)
    a, b = im.top_pairs[0]
    assert artists(fig, "interactions", "tile") and artists(fig, "interactions", "net", (a, b))
    assert layout_problems(fig) == []
    fig1 = Figure(figsize=(6, 6), layout="constrained")
    mat(canon, ax=fig1.subplots())          # one Axes: the matrix alone
    assert artists(fig1, "interactions", "tile") and not artists(fig1, "interactions", "net")
    with pytest.raises(ValueError, match="Axes"):
        mat(canon, kind="both", ax=Figure().subplots())


def test_show_true_hands_the_figure_to_pyplot(canon, monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(1))
    dep(canon, "x1", show=True)
    assert shown == [1]
    plt.close("all")


# ------------------------------------------------------------------ dependence
def test_dependence_points_are_the_fields_and_the_line_is_on_its_own(canon):
    fig = dep(canon, "x1")
    (pts,) = artists(fig, "dependence", "point", 1)
    np.testing.assert_array_equal(offsets(pts)[:, 0], canon.data[:, 1])
    np.testing.assert_array_equal(offsets(pts)[:, 1], canon.values[:, 1])
    (line,) = artists(fig, "dependence", "alone_point", 1)
    assert isinstance(line, Line2D)
    ux = np.unique(canon.data[:, 1])
    ua = np.array([canon.alone[canon.data[:, 1] == v, 1].mean() for v in ux])
    np.testing.assert_allclose(line.get_xdata(), ux)              # through the observed values, in order
    np.testing.assert_allclose(line.get_ydata(), ua)
    assert hex_colour(line.get_color()) == LIGHT.ink.lower() and line.get_zorder() > pts.get_zorder()
    assert line.get_marker() in ("None", "", None)                 # numeric x: a line, no markers
    (lab,) = artists(fig, "dependence", "alone_point", (1, "label"))
    assert lab.get_text() == "on its own" and lab.xy == (pytest.approx(ux[-1]), pytest.approx(ua[-1]))
    assert lab.get_ha() == "left"                                   # labelled directly at its end
    assert not [a for a in artists(fig, "dependence") if isinstance(a, PathCollection)
                and len(a.get_facecolors()) == 0]                   # no hollow ring per dot
    assert PP.GAP_NOTE in joined(fig)
    fig = dep(canon, "x1", show_alone=False)
    assert not artists(fig, "dependence", "alone_point") and PP.GAP_NOTE not in joined(fig)


def test_dependence_partner_in_notes_and_subtitle(canon):
    fig = dep(canon, "x1")
    j, score, _ = R.dependence_partner(canon, 1)
    assert j == 2
    assert f"colour: x2 (largest mean |pair index| with x1: {fmt_sig(score, 2)})" in notes_of(fig)
    sub = " ".join(t.get_text() for t in artists(fig, "dependence", "subtitle"))
    assert "Colour: x2, its strongest partner." in sub and "pair index" not in sub
    assert "Contribution of x1 to the prediction" in strings(fig)    # the panel states its unit


def test_dependence_partner_colours_are_the_teal_ramp_of_clipped_values(canon):
    fig = dep(canon, "x1")
    (pts,) = artists(fig, "dependence", "point", 1)
    v = canon.data[:, 2]
    lo, hi = np.percentile(v, [2, 98])
    want = style.teal_cmap("light")((np.clip(v, lo, hi) - lo) / (hi - lo))
    np.testing.assert_allclose(pts.get_facecolors()[:, :3], want[:, :3], atol=1e-6)
    ds = style.dot_style(style.Scale(), len(canon), "light", kind="dependence")
    assert pts.get_sizes()[0] == pytest.approx(ds["s"])
    assert {hex_colour(c) for c in pts.get_edgecolors()} == {LIGHT.surface.lower()}    # surface ring
    keys = [a for a in artists(fig, "dependence", "legend") if isinstance(a, Text) and a.get_text() in ("low", "high")]
    assert len(keys) == 2                                            # the ramp key in the legend row


def test_dependence_colour_is_independent_of_sign(canon):
    flipped = dataclasses.replace(canon, values=-canon.values)
    a = artists(dep(canon, "x1"), "dependence", "point", 1)[0].get_facecolors()
    b = artists(dep(flipped, "x1"), "dependence", "point", 1)[0].get_facecolors()
    np.testing.assert_array_equal(a, b)


def test_dependence_color_none_forced_and_errors(canon):
    fig = dep(canon, "x1", color=None)
    (pts,) = artists(fig, "dependence", "point", 1)
    assert set(facecolours_hex(pts)) == {LIGHT.slate.lower()}
    assert "colour:" not in notes_of(fig) and "Colour" not in joined(fig)
    fig = dep(canon, "x1", color="x5")
    assert "colour: x5 (mean |pair index| with x1:" in notes_of(fig)
    with pytest.raises(ValueError, match="the feature itself"):
        dep(canon, "x1", color="x1")
    with pytest.raises(ValueError, match="x3 group is a group of 2 columns"):
        dep(with_group(canon), "x1", color="x3 group")


def test_dependence_group_feature_raises(canon):
    with pytest.raises(ValueError, match=r"dependence needs one value per row; x3 group is a group of 2 columns"):
        dep(with_group(canon), "x3 group")


def test_dependence_partner_skips_groups(canon):
    assert "colour: x3 group" not in notes_of(dep(with_group(canon), "x1"))


def test_no_partner_at_rounding_level(canon):
    # x0 interacts with nothing: its largest mean |pair index| is round-off, which picks no partner
    fig = dep(canon, "x0")
    assert "no colour partner" in notes_of(fig) and "colour: " not in notes_of(fig)
    (pts,) = artists(fig, "dependence", "point", 0)
    assert set(facecolours_hex(pts)) == {LIGHT.slate.lower()}


def test_pair_panel_shares_x_and_shows_the_index(canon):
    fig = dep(canon, "x1", show_pair=True)
    main, pair = fig.axes[:2]
    assert main.get_shared_x_axes().joined(main, pair)
    (pts,) = artists(fig, "dependence", "index", (1, 2))
    np.testing.assert_allclose(offsets(pts)[:, 1], canon.pairs.column(1, 2, "index"))
    np.testing.assert_array_equal(offsets(pts)[:, 0], canon.data[:, 1])
    assert "Pair index with x2 (prediction)" in strings(fig)        # short heading with the unit
    assert canon.guarantees["pair_index"] not in joined(fig)          # guarantee words only in the notes
    assert canon.pairs.rule not in joined(fig)


def test_pair_panel_and_partner_by_tier(tiers):
    for t in ("full", "index"):
        dep(tiers[t], "x1", show_pair=True)
        dep(tiers[t], "x1", rows=slice(0, 30))
    s = tiers["sums"]
    assert "colour: x2" in notes_of(dep(s, "x1"))          # partner from the sums: any tier
    with pytest.raises(ValueError) as e:
        dep(s, "x1", show_pair=True)
    with pytest.raises(ValueError) as e2:
        s.pairs.column(1, 2, "index")
    assert str(e.value) == str(e2.value) and "max_result_memory" in str(e.value)
    with pytest.raises(ValueError) as e:            # rows= on a pair view needs full/index
        dep(s, "x1", rows=slice(0, 30))
    with pytest.raises(ValueError) as e2:
        R.dependence_partner(s, 1, rows=slice(0, 30))
    assert str(e.value) == str(e2.value)
    n = tiers["none"]
    fig = dep(n, "x1")                               # no pair index: said in the notes, drawn without colour
    assert "no pair index kept" in notes_of(fig)
    assert set(facecolours_hex(artists(fig, "dependence", "point", 1)[0])) == {LIGHT.slate.lower()}
    perm = dataclasses.replace(n, plan=dataclasses.replace(n.plan, method="permutation", params={}))
    assert "no pair index for method permutation: no colour partner" in notes_of(dep(perm, "x1"))
    with pytest.raises(ValueError, match="no pair quantities"):
        dep(n, "x1", show_pair=True)


def test_dependence_highlight(canon):
    fig = dep(canon, "x1", show_pair=True, highlight=7)
    (ring,) = artists(fig, "dependence", "highlight", 7)
    assert ring.get_xdata()[0] == canon.data[7, 1] and ring.get_ydata()[0] == canon.values[7, 1]
    assert ring.get_markerfacecolor() == "none" and hex_colour(ring.get_markeredgecolor()) == LIGHT.ink.lower()
    (line,) = artists(fig, "dependence", "highlight", (7, "line"))     # the row's gap to the line
    assert list(line.get_ydata()) == [canon.alone[7, 1], canon.values[7, 1]]
    (pring,) = artists(fig, "dependence", "highlight", (7, "pair"))
    assert pring.get_ydata()[0] == pytest.approx(canon.pairs.column(1, 2)[7])
    assert strings(fig).count("row 7") >= 2
    with pytest.raises(ValueError, match="not one of the selected rows"):
        dep(canon, "x1", rows=slice(0, 5), highlight=7)


def test_categorical_x_ordered_by_mean_value_with_level_markers(canon):
    fig = dep(canon, "colour", color=None)
    ax = fig.axes[0]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    fc = R.feature_colours(canon, 7, max_categories=20)
    assert labels == fc.categories
    means = [canon.values[canon.codes[:, 7] == SF.CATEGORIES.index(c), 7].mean() for c in labels]
    assert means == sorted(means)
    (pts,) = artists(fig, "dependence", "point", 7)
    x = offsets(pts)[:, 0]
    slot = np.rint(x)
    assert np.all(np.abs(x - slot) <= 0.4)                          # jitter inside the category
    np.testing.assert_array_equal(slot, np.asarray(fc.codes, dtype=float))
    again = artists(dep(canon, "colour", color=None), "dependence", "point", 7)[0]
    np.testing.assert_array_equal(offsets(again), offsets(pts))     # deterministic
    (line,) = artists(fig, "dependence", "alone_point", 7)          # categorical x: one level per column
    xs, ys = np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)
    # markers only: one dash per column at its centre, no line through the dots
    assert line.get_linestyle() in ("None", "none", "") and line.get_marker() == "_"
    np.testing.assert_array_equal(xs, np.arange(len(labels), dtype=float))
    for c in range(len(labels)):
        assert ys[c] == pytest.approx(canon.alone[np.asarray(fc.codes) == c, 7].mean())


def test_categorical_alone_label_clear_of_the_dots():
    """With markers only, the 'on its own' label starts right of the last column's jittered dots,
    not on them."""
    canon = SF.make_set("canonical", 120)
    fig = dep(canon, "colour", color=None)
    (pts,) = artists(fig, "dependence", "point", 7)
    (lab,) = artists(fig, "dependence", "alone_point", (7, "label"))
    assert lab.xy[0] > offsets(pts)[:, 0].max()


def test_numeric_player_named_categorical_uses_its_values():
    es = SF.make_set("canonical", 120, categorical=False)
    cat = es.categorical.copy()
    cat[7] = True
    es = dataclasses.replace(es, categorical=cat)          # no codes, no category list
    fig = dep(es, "x7", color=None)
    labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert len(labels) == PP.MAX_CATEGORIES_X + 1 and labels[-1].startswith("other (")
    fig = dep(es, "x1", color="x7")                        # as a partner: the categorical key
    leg = [a.get_text() for a in artists(fig, "dependence", "legend") if isinstance(a, Text)]
    assert sum(1 for s in leg if s.startswith("other")) == 1
    assert layout_problems(fig) == []


def test_categorical_partner_key(canon):
    fig = dep(canon, "x1", color="colour")
    fc = R.feature_colours(canon, 7)
    leg = [a.get_text() for a in artists(fig, "dependence", "legend") if isinstance(a, Text)]
    assert leg[:len(fc.categories)] == fc.categories
    (pts,) = artists(fig, "dependence", "point", 1)
    codes = np.asarray(fc.codes)
    want = [LIGHT.categories[c].lower() for c in codes[codes >= 0]]
    assert facecolours_hex(pts) == want


# ------------------------------------------------------------------ interaction matrix
def tiles(fig, kind="abs") -> dict:
    out = {}
    for a in artists(fig, "interactions", "tile"):
        parts = a.get_gid().split("/")[3].split(",")
        if isinstance(a, FancyBboxPatch) and parts[2] == kind:
            out[(int(parts[0]), int(parts[1]))] = a
    return out


def numbers(fig, kind="abs") -> dict:
    out = {}
    for a in artists(fig, "interactions", "tile"):
        parts = a.get_gid().split("/")[3].split(",")
        if isinstance(a, Text) and parts[2] == kind:
            out[(int(parts[0]), int(parts[1]))] = a
    return out


def test_matrix_lower_triangle_on_the_slate_ramp_in_importance_order(canon):
    fig = mat(canon)
    imp = R.importance(canon, ci=None)
    im = R.interaction_matrix(canon)
    shown = [int(i) for i in imp.order]
    T = tiles(fig)
    want = {(shown[r], shown[c]) for r in range(1, len(shown)) for c in range(r)}
    assert set(T) == want                                   # lower triangle, no diagonal
    top = np.nanmax(np.where(im.mean_abs >= 1e-9, im.mean_abs, 0.0))
    cmap = style.slate_cmap("light")
    for (a, b), p in T.items():
        v = im.mean_abs[a, b] if im.mean_abs[a, b] >= 1e-9 else 0.0   # round-off cells drawn as 0
        assert hex_colour(p.get_facecolor()) == to_hex(cmap(v / top))
    rows = [a.get_text() for a in artists(fig, "interactions", "label") if ",row," in a.get_gid()]
    cols = [a for a in artists(fig, "interactions", "label") if ",col," in a.get_gid()]
    assert rows == [canon.feature_names[k] for k in shown[1:]]
    assert [a.get_text() for a in cols] == [canon.feature_names[k] for k in shown[:-1]]
    assert all(a.get_rotation() == 90 for a in cols)               # vertical column labels
    keys = [a.get_text() for a in artists(fig, "interactions", "legend") if isinstance(a, Text)]
    assert keys[:3] == ["mean |pair index|", "0", fmt_sig(top, 2)]


def test_matrix_tiles_have_gutters_and_rounded_corners(canon):
    fig = mat(canon)
    p = next(iter(tiles(fig).values()))
    b = p.get_bbox()
    M = p.axes
    px = style.Scale(M.figure.get_figwidth()).inch(1) * M.figure.dpi   # display px of one design px
    w_px = M.transData.transform((b.x1, 0))[0] - M.transData.transform((b.x0, 0))[0]
    cell_px = M.transData.transform((1, 0))[0] - M.transData.transform((0, 0))[0]
    assert cell_px - w_px == pytest.approx(style.MARK_PX["gutter"] * px, rel=1e-6)
    assert "round" in str(p.get_boxstyle()).lower()


def test_cell_numbers_on_the_large_cells_with_contrast_and_size(rand):
    im = R.interaction_matrix(rand)
    off = ~np.eye(im.mean_abs.shape[0], dtype=bool)
    top = float(np.nanmax(im.mean_abs[off]))
    fig = mat(rand)
    T, Nm = tiles(fig), numbers(fig)
    big = {k for k in T if im.mean_abs[k] >= PP.NUMBER_SHARE * top}
    assert set(Nm) == big and big
    min_pt = style.Scale().pt(10)
    for k, t in Nm.items():
        assert t.get_text() == PP._cell_string(im.mean_abs[k], top)
        assert style.contrast_ratio(hex_colour(t.get_color()), hex_colour(T[k].get_facecolor())) >= 4.5
        assert t.get_fontsize() >= min_pt                             # at least 10 px at 900 px
    every = numbers(mat(rand, annotations=True))
    assert set(every) == set(T)                                       # annotations: every cell numbered


def test_signed_matrix_direction_pair_with_neutral_midpoint(rand):
    fig = mat(rand, kind="both")
    im = R.interaction_matrix(rand)
    m = np.nanmax(im.mean_abs)
    cmap = style.signed_cmap("light")
    S_ = tiles(fig, "signed")
    assert S_ and set(S_) == set(tiles(fig, "abs"))
    for (a, b), p in S_.items():
        v = im.mean_signed[a, b]
        assert hex_colour(p.get_facecolor()) == to_hex(cmap(0.5 + 0.5 * v / m))   # limits ± max mean |index|
    mid = np.asarray(cmap(0.5)[:3]) * 255
    assert np.abs(mid - np.asarray(to_rgba(LIGHT.neutral)[:3]) * 255).max() <= 2     # neutral at 0
    heads = [a.get_text() for a in artists(fig, "interactions", "section")]
    assert "Mean |pair index|" in heads and "Mean signed pair index" in heads
    fig = mat(rand, kind="signed")
    assert not tiles(fig, "abs") and tiles(fig, "signed")


def test_top_pairs_slate_bars_with_their_number_and_columns(rand):
    fig = mat(rand, top=5)
    im = R.interaction_matrix(rand, top=5)
    assert len(im.top_pairs) == 5
    for r, (a, b) in enumerate(im.top_pairs):
        (bar,) = [x for x in artists(fig, "interactions", "net", (a, b)) if isinstance(x, PathPatch)]
        x0, x1, _, _ = path_extent(bar)
        assert x0 == pytest.approx(0.0) and x1 == pytest.approx(im.mean_abs[a, b])   # from 0 to its value
        assert hex_colour(bar.get_facecolor()) == LIGHT.slate.lower()
        (val,) = artists(fig, "interactions", "net", (a, b, "value"))
        assert val.get_text() == fmt_sig(im.mean_abs[a, b], 2)        # the quantity on the axis
        cols = [artists(fig, "interactions", "column", (c, r))[0].get_text() for c in range(2)]
        assert cols == [fmt_sig(im.mean_signed[a, b], 2, signed=True), fmt_pct(im.same_sign[a, b])]
        names = [artists(fig, "interactions", "label", (a, b, s))[0].get_text() for s in (0, 1)]
        assert names == [rand.feature_names[a], "× " + rand.feature_names[b]]
    heads = [artists(fig, "interactions", "header", c)[0].get_text() for c in range(2)]
    assert heads == ["mean index", "same sign"]
    assert "Mean |pair index| (prediction)" in strings(fig)
    assert layout_problems(fig) == []


def test_matrix_tiers(tiers):
    for t in ("full", "index", "sums"):
        mat(tiers[t])                       # any tier for all rows
    fig = mat(tiers["index"], rows=slice(0, 30))
    im = R.interaction_matrix(tiers["index"], rows=slice(0, 30))
    assert artists(fig, "interactions", "net", im.top_pairs[0])
    with pytest.raises(ValueError) as e:
        mat(tiers["sums"], rows=slice(0, 30))
    with pytest.raises(ValueError) as e2:
        R.interaction_matrix(tiers["sums"], rows=slice(0, 30))
    assert str(e.value) == str(e2.value)
    with pytest.raises(ValueError, match="no pair quantities"):
        mat(tiers["none"])
    with pytest.raises(ValueError, match="max_result_memory"):
        mat(tiers["sums"], highlight=0)     # rings need the row's table


def test_pairs_at_rounding_level_are_not_listed(canon):
    fig = mat(canon, top=28)
    listed = {tuple(map(int, a.get_gid().split("/")[3].split(",")[:2])) for a in artists(fig, "interactions", "net")}
    assert listed and not any(0 in p for p in listed)          # x0 interacts with nothing
    assert "no other pair interaction above rounding level" in notes_of(fig)


def test_matrix_highlight_rings_the_rows_three_largest(rand):
    h = 5
    fig = mat(rand, highlight=h)
    T = np.abs(rand.pairs.table(h))
    iu, ju = np.triu_indices(8, 1)
    best = {tuple(sorted((int(iu[q]), int(ju[q])))) for q in np.argsort(-T[iu, ju], kind="stable")[:3]}
    rings = artists(fig, "interactions", "highlight")
    assert len(rings) == 3
    assert {tuple(sorted(map(int, r.get_gid().split("/")[3].split(",")[:2]))) for r in rings} == best
    assert any(f"row {rand.index[h]}" in s for s in strings(fig))


def test_features_not_shown_note_and_n101():
    es = wide_set(101)
    fig = mat(es)
    assert len(tiles(fig)) == 20 * 19 // 2
    assert '81 features not shown; es.to_pandas("pairs") has all' in notes_of(fig)
    assert layout_problems(fig) == []
    assert layout_problems(dep(es, 4, show_pair=True)) == []


def test_matrix_never_shows_more_features_than_fit():
    fig = mat(wide_set(70), max_display=70)
    k = len({a.get_gid() for a in artists(fig, "interactions", "label") if ",row," in a.get_gid()}) + 1
    assert 30 < k < 70 and f"{70 - k} features not shown (at most {k} fit the width)" in notes_of(fig)
    assert layout_problems(fig) == []


@pytest.mark.parametrize("N", [1, 2])
def test_tiny_sets(N):
    es = SF.make_set("canonical", N)
    dep(es, "x1", show_pair=True, highlight=0)
    dep(es, "colour")
    mat(es, kind="both", highlight=0)
    mat(es, max_display=1)


def test_large_set_draws_quickly():
    import time
    es = wide_set(12, N=1000)
    t = time.perf_counter()
    dep(es, 3, show_pair=True)
    mat(es, kind="both")
    assert time.perf_counter() - t < 5.0


def test_feature_order_identical_across_views(rand):
    imp = R.importance(rand, ci=None)
    fig = mat(rand, kind="both")
    for key in ("abs", "signed"):
        rows = [a.get_text() for a in artists(fig, "interactions", "label") if f"/{key},row," in a.get_gid()]
        assert rows == [rand.feature_names[k] for k in imp.order[1:]]


def test_dark_theme(canon):
    fig = dep(canon, "x1", theme="dark", show_pair=True)
    (line,) = artists(fig, "dependence", "alone_point", 1)
    assert hex_colour(line.get_color()) == DARK.ink.lower()
    assert hex_colour(fig.get_facecolor()) == DARK.surface.lower()
    fig = mat(canon, theme="dark")
    im = R.interaction_matrix(canon)
    a, b = im.top_pairs[0]
    (bar,) = [x for x in artists(fig, "interactions", "net", (a, b)) if isinstance(x, PathPatch)]
    assert hex_colour(bar.get_facecolor()) == DARK.slate.lower()
    T = tiles(fig)
    p = T.get((a, b)) or T[(b, a)]
    assert hex_colour(p.get_facecolor()) == DARK.slate_ramp[-1].lower()       # the largest cell


# ------------------------------------------------------------------ clean figure, notes, wording, layout
def _figures(canon, rand):
    long_names = dataclasses.replace(rand, feature_names=LONG)
    return [dep(canon, "x1"), dep(canon, "x1", show_pair=True, highlight=3),
            dep(canon, "colour", color="x2"), dep(canon, "x2", color="colour"),
            dep(long_names, LONG[6], show_pair=True), dep(canon, "x0"),
            dep(canon, "x1", annotations=True, theme="dark"),
            mat(canon, highlight=3), mat(rand, kind="both", highlight=1),
            mat(long_names), mat(long_names, kind="signed", top=3), mat(rand, annotations=True),
            dep(canon, "x1", theme="dark"), mat(rand, theme="dark"),
            mat(wide_set(3)), mat(wide_set(14)), mat(wide_set(40), max_display=40),
            mat(wide_set(60), max_display=60)]


def test_wording_rule_on_every_string_and_notes(canon, rand):
    for fig in _figures(canon, rand):
        blocks = {k: [a for a in visible_texts(fig) if f"/{k}/" in (a.get_gid() or "")] for k in ("caption", "verdict")}
        wrapped = [a for b in blocks.values() for a in b]
        rest = [" ".join(a.get_text().split()) for a in visible_texts(fig) if a not in wrapped]
        # a caption or verdict is a paragraph wrapped over lines: the rule applies to the paragraph
        for s in rest + [" ".join(a.get_text() for a in b) for b in blocks.values()] + [fig.notes]:
            assert wording_violations(s) == [], s


def test_clean_figure_has_no_guarantee_words(canon, rand):
    labels = set(canon.guarantees.values()) | set(rand.guarantees.values())
    for fig in (dep(canon, "x1", show_pair=True), mat(rand), mat(rand, kind="both")):
        text = joined(fig)
        assert "exact" not in text and not [g for g in labels if g in text]
    fig = dep(canon, "x1", annotations=True)
    assert canon.guarantees["alone"] in joined(fig) and artists(fig, "dependence", "caption")
    assert artists(fig, "dependence", "verdict")
    fig = mat(rand, annotations=True)
    shown = getattr(style, "display_text", lambda s: s)             # the label as the figure prints it
    assert shown(rand.guarantees["pair_index"]) in joined(fig) and artists(fig, "interactions", "verdict")


def test_no_clipped_or_overlapping_text(canon, rand):
    for fig in _figures(canon, rand):
        assert layout_problems(fig) == [], fig.notes.splitlines()[0]


def test_no_overlap_on_caller_axes(canon, rand):
    fig = Figure(figsize=(8, 8), layout="constrained")
    a, b = fig.subplots(2, 1)
    dep(canon, "x1", show_pair=True, ax=[a, b])
    assert layout_problems(fig) == []
    fig = Figure(figsize=(7, 4.5), layout="constrained")
    dep(canon, "colour", ax=fig.subplots())
    assert layout_problems(fig) == []
    fig = Figure(figsize=(13, 6), layout="constrained")
    mat(rand, kind="both", ax=fig.subplots(1, 3))
    assert layout_problems(fig) == []


def test_cell_numbers_share_decimals_and_hide_storage_noise():
    # every cell of one matrix has the decimals of the scale's top (two significant figures of it);
    # float32 storage noise and exact zeros both read "0", never "6.7e-7" or a blank cell
    assert PP._cell_string(0.091, 0.091) == "0.091"
    assert PP._cell_string(0.0041, 0.091) == "0.004"
    assert PP._cell_string(6.7e-7, 0.091) == "0"
    assert PP._cell_string(0.0, 0.091) == "0"
    assert PP._cell_string(-0.0123, 0.091, True) == "−0.012"
    assert PP._cell_string(0.0123, 0.091, True) == "+0.012"
    assert PP._cell_string(2.04, 2.3) == "2.0"
    assert PP._cell_string(float("nan"), 0.091) == ""
    assert PP._cell_string(0.5, 0.0) == "0"


# ------------------------------------------------------------------ matrix and dependence layout
def _box(fig, a):
    fig.draw_without_rendering()
    return a.get_window_extent(fig._get_renderer())


def _design_px(fig) -> float:
    """Figure pixels of one design px (a figure shown 900 px wide)."""
    return fig.dpi * fig.get_figwidth() / style.DISPLAY_PX


def _matrix_axes(fig):
    (tile,) = list(tiles(fig).values())[:1]
    return tile.axes


def _list_axes(fig):
    bars = [x for x in artists(fig, "interactions", "net") if isinstance(x, PathPatch)]
    return bars[0].axes


@pytest.mark.parametrize("n", [6, 10, 14, 20])
def test_interactions_side_by_side_compact_up_to_20_features(n):
    """One composed figure, the matrix at the left and Top pairs at the right, about 9.75 in
    wide and at most about 6.5 in high (Adult census, 14 features, was 2,390 px tall), the key above the
    matrix, the list's first row level with the matrix's first row, its bars inside its panel."""
    fig = mat(wide_set(n), max_display=n)
    assert fig.get_figwidth() == PP._FIG_WIDTH and fig.get_figheight() <= 6.6
    M, L = _matrix_axes(fig), _list_axes(fig)
    mb, lb = M.get_window_extent(), L.get_window_extent()
    assert lb.x0 > mb.x1                                             # side by side
    assert abs(lb.y1 - mb.y1) < 1.0                                  # top-aligned
    key = [a for a in artists(fig, "interactions", "legend") if isinstance(a, Text)]
    assert key and all(_box(fig, a).y0 > mb.y1 for a in key)         # the colour key above the matrix
    assert all(_box(fig, a).x1 < lb.x0 for a in key)                 # ... and over the matrix block only
    heads = [_box(fig, artists(fig, "interactions", "header", c)[0]) for c in range(2)]
    assert heads[1].x1 <= fig.bbox.width                             # the number columns inside the figure
    assert layout_problems(fig) == []


def test_interactions_adult_like_numbers_live_in_the_list_when_cells_are_small():
    """Numbers only when every one of them fits at 10 px or more; otherwise the tiles carry
    none (not some) and the notes say the list has them; annotations=True numbers every cell (a larger
    layout)."""
    es = wide_set(14)
    fig = mat(es)
    cell = _matrix_axes(fig).get_window_extent().width / 13 / _design_px(fig)
    nums = numbers(fig)
    if cell < 30:
        assert nums == {} and "no numbers on the cells" in notes_of(fig)
    every = mat(es, annotations=True)
    assert set(numbers(every)) == set(tiles(every))
    min_pt = style.Scale(PP._FIG_WIDTH).pt(10)
    assert all(t.get_fontsize() >= min_pt - 1e-9 for t in numbers(every).values())
    assert layout_problems(every) == []


@pytest.mark.parametrize("n", [30, 40])
def test_interactions_stacked_beyond_20_with_the_list_sized_to_its_content(n):
    fig = mat(wide_set(n), max_display=n)
    M, L = _matrix_axes(fig), _list_axes(fig)
    assert L.get_window_extent().y1 < M.get_window_extent().y0      # list below the matrix
    w_px = L.get_window_extent().width / _design_px(fig)
    assert w_px <= PP._BARS_PX[1] + 1.0                               # not stretched across the figure
    assert layout_problems(fig) == []


def test_interactions_number_columns_right_aligned():
    fig = mat(wide_set(14))
    for c in range(2):
        col = artists(fig, "interactions", "column")
        col = [a for a in col if a.get_gid().endswith(f"/{c},0") or f"/{c}," in a.get_gid()]
        rights = {round(_box(fig, a).x1, 1) for a in col}
        assert len(rights) == 1 and all(a.get_horizontalalignment() == "right" for a in col)


@pytest.mark.parametrize("kind", ["signed", "both"])
def test_interactions_kinds_and_long_names_hold_their_layout(rand, kind):
    long_names = dataclasses.replace(rand, feature_names=LONG)
    for fig in (mat(long_names, kind=kind), mat(wide_set(20), kind=kind), mat(rand, kind=kind, theme="dark")):
        assert layout_problems(fig) == []


def test_interactions_in_a_caller_figure_keep_only_the_pairs_that_fit(rand):
    """In a caller's short list axes the two-line pair rows would overlap: the list keeps the pairs that
    fit and says so in the notes."""
    fig = Figure(figsize=(12, 4.5), layout="constrained")
    out = PP.interactions(rand, ax=fig.subplots(1, 2), notes=False)
    drawn = {a.get_gid() for a in artists(out, "interactions", "net") if isinstance(a, PathPatch)}
    assert 1 <= len(drawn) <= 10 and layout_problems(fig) == []
    if len(drawn) < 10:
        assert f"{10 - len(drawn)} of the top 10 pairs not drawn" in notes_of(out)


def test_no_space_before_percent_in_pair_views(canon, rand):
    import re
    for fig in (mat(canon), mat(rand, annotations=True), dep(canon, "x1"), dep(canon, "colour")):
        for s in strings(fig) + [fig.notes]:
            assert not re.search(r"\d %", s), s


# ---- dependence
def _dots_px(fig, coll):
    """(centres in figure px, diameter in figure px) of a scatter."""
    xy = coll.get_offset_transform().transform(coll.get_offsets())
    d = float(np.sqrt(coll.get_sizes()[0])) * fig.dpi / 72.0
    return xy, d


def _label_clear_of_dots(fig, lab, colls) -> bool:
    b = _box(fig, lab)
    for coll in colls:
        xy, d = _dots_px(fig, coll)
        r = 0.5 * d
        near_x = (xy[:, 0] + r > b.x0) & (xy[:, 0] - r < b.x1)
        near_y = (xy[:, 1] + r > b.y0) & (xy[:, 1] - r < b.y1)
        if np.any(near_x & near_y):
            return False
    return True


def test_dependence_axis_title_directly_above_the_plot(canon):
    """No empty band between the y-axis title and the plot: one small gap above the axes,
    whose top is a dot and a gap above the highest value."""
    fig = dep(canon, "x1")
    (head,) = [a for a in artists(fig, "dependence", "axis_title", "y")]
    (pts,) = artists(fig, "dependence", "point", 1)
    ax = pts.axes
    px = _design_px(fig)
    gap = _box(fig, head).y0 - ax.get_window_extent().y1
    assert 0 <= gap <= 10 * px
    xy, d = _dots_px(fig, pts)
    assert ax.get_window_extent().y1 - xy[:, 1].max() <= (PP._Y_PAD_PX + 2) * px


def test_dependence_on_its_own_label_never_on_a_dot(canon):
    """The direct label at the end of the line sits clear of every dot (it touched the
    last dot, which lies on the line's end)."""
    for fig in (dep(canon, "x1"), dep(canon, "x2", color=None), dep(canon, "x1", theme="dark")):
        (lab,) = artists(fig, "dependence", "alone_point", (int(fig.axes[0].collections[0].get_gid().split("/")[3]
                                                                  .split(",")[0]), "label"))
        colls = [c for c in fig.axes[0].collections if isinstance(c, PathCollection)]
        assert _label_clear_of_dots(fig, lab, colls)
        assert layout_problems(fig) == []
    fig = Figure(figsize=(7, 5), layout="constrained")
    dep(canon, "x1", ax=fig.subplots())
    assert layout_problems(fig) == []


def test_dependence_x_title_below_and_left_aligned(canon):
    for fig in (dep(canon, "x1"), dep(canon, "colour")):
        (pts,) = artists(fig, "dependence", "point", artists(fig, "dependence", "point")[0].get_gid().split("/")[3]
                         .split(",")[0] and int(artists(fig, "dependence", "point")[0].get_gid().split("/")[3]
                                                .split(",")[0]))
        ax = pts.axes
        (title,) = [a for a in artists(fig, "dependence", "axis_title", 0)]
        b = _box(fig, title)
        ticks = [_box(fig, t) for t in ax.get_xticklabels() if t.get_text()]
        assert abs(b.x0 - ax.get_window_extent().x0) < 1.0           # left-aligned with the plot
        assert b.y1 <= min(t.y0 for t in ticks)                      # below the tick labels


def test_dependence_legend_one_or_two_rows_without_orphan(canon):
    """The colour key in one row, the line entries in the next (or all in one row): never
    a single entry of one group wrapped under the other."""
    for fig in (dep(canon, "x1", color="colour"), dep(canon, "x1"), dep(canon, "colour", color=None),
                dep(canon, "x1", color="colour", highlight=3)):
        labels = [a for a in artists(fig, "dependence", "legend") if isinstance(a, Text)
                  and a.get_gid().endswith(",label")]
        rows: dict[float, int] = {}
        for a in labels:
            y = round(_box(fig, a).y0, 0)
            rows[y] = rows.get(y, 0) + 1
        assert len(rows) <= 2
        if len(rows) == 2:
            assert min(rows.values()) >= 2
        gids = [a.get_gid() for a in labels]
        assert len(gids) == len(set(gids))                           # one gid per entry


def _equal_value_set(n_per: int | None = None):
    """canon with the contribution of 'colour' (player 7) equal inside each category (an additive
    categorical feature: many equal values), optionally only n_per rows per category."""
    es = SF.make_set("canonical", 200)
    codes = np.asarray(es.codes[:, 7])
    v = np.asarray(es.values, dtype=float).copy()
    a = np.asarray(es.alone, dtype=float).copy()
    for c in np.unique(codes):
        v[codes == c, 7] = a[codes == c, 7] = float(c) - 1.5
    es = dataclasses.replace(es, values=v, alone=a)
    if n_per is not None:
        keep = np.concatenate([np.flatnonzero(codes == c)[:n_per] for c in np.unique(codes)])
        return es, np.sort(keep)
    return es, None


def test_categorical_x_compact_swarm_side_by_side():
    """Equal values of a category sit side by side at the pitch of one dot (a compact
    swarm, not spread over the column's width); every offset stays inside the column."""
    es, rows = _equal_value_set(4)
    fig = dep(es, "colour", color=None, rows=rows)
    (pts,) = artists(fig, "dependence", "point", 7)
    xy, d = _dots_px(fig, pts)
    x = offsets(pts)[:, 0]
    assert np.all(np.abs(x - np.rint(x)) <= PP._CAT_HALF + 1e-9)
    for s in np.unique(np.rint(x)):
        cx = np.sort(xy[np.rint(x) == s, 0])
        steps = np.diff(cx)
        assert np.all(steps >= 0.98 * d) and np.all(steps <= 1.02 * d)   # touching, not spread
    (lab,) = artists(fig, "dependence", "alone_point", (7, "label"))
    assert _label_clear_of_dots(fig, lab, [pts])
    (line,) = artists(fig, "dependence", "alone_point", 7)
    assert line.get_marker() == "_"                                   # the short ink dash is kept
    last = float(np.max(line.get_xdata()))
    dash_end = line.get_transform().transform((last, 0))[0] + 0.5 * PP._LEVEL_MARK_PX[0] * _design_px(fig)
    gap = _box(fig, lab).x0 - dash_end
    assert 0 <= gap <= (style.MARK_PX["value_gap"] + 0.5 * d + 2) * _design_px(fig) + 0.5 * d  # next to it
    assert layout_problems(fig) == []


def test_categorical_x_dense_groups_have_thinner_rings():
    es, _ = _equal_value_set()
    fig = dep(es, "colour", color=None)
    (pts,) = artists(fig, "dependence", "point", 7)
    lw = np.asarray(pts.get_linewidths(), dtype=float)
    sparse, _ = _equal_value_set(3)
    fig2 = dep(sparse[0] if isinstance(sparse, tuple) else sparse, "colour", color=None, rows=_equal_value_set(3)[1])
    (pts2,) = artists(fig2, "dependence", "point", 7)
    assert lw.max() < np.asarray(pts2.get_linewidths(), dtype=float).min()
    x = offsets(pts)[:, 0]
    assert np.all(np.abs(x - np.rint(x)) <= PP._CAT_HALF + 1e-9)
    (lab,) = artists(fig, "dependence", "alone_point", (7, "label"))
    assert _label_clear_of_dots(fig, lab, [pts]) and layout_problems(fig) == []


def test_both_matrices_in_three_equal_caller_axes_stay_legible():
    """kind='both' with 14 features in fig.subplots(1, 3): the two-entry key must not shrink the row
    through the layout engine, and a matrix whose cells fall below the label line shows fewer features
    (said in the notes) instead of overlapping row labels."""
    es = wide_set(14, 40, 1)
    names = [f"feature {i}" for i in range(14)]     # adult-like name lengths
    kw = {"feature_names": names}
    if getattr(es, "verdict_context", None) is not None:
        kw["verdict_context"] = dataclasses.replace(es.verdict_context, feature_names=tuple(names))
    es = dataclasses.replace(es, **kw)
    fig = Figure(figsize=(13, 6), layout="constrained")
    axes = fig.subplots(1, 3)
    out = PP.interactions(es, kind="both", ax=axes, notes=False)
    fig.draw_without_rendering()
    assert overlapping_texts(fig) == [] and texts_outside(fig) == []
    side = axes[0].get_position().width * fig.get_figwidth()
    assert side > 0.14 * 13                         # before: about 0.108 of the width
    assert "features not shown" in out.notes and "fit the axes" in out.notes
