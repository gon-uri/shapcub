"""Figures of image explanations: shapcub.media_plots, the image section.

Every drawn quantity is read back from the artists and checked against the explanation and against the
definitions: which segment has which fill and opacity, where the chips are, that every card cell is
``media.render`` of the coalition it states pixel for pixel, that the printed outputs are the stored
coalition values (which equal the closed-form scorer on the rendered inputs), that row interactions are
``expl.pair_absent`` / ``pair_present`` (and the inclusion-exclusion of the scorer's values). Layout tests
look for clipped or overlapping text at k = 6, 12, 16 and 30, on wide, tall and tiny images, at widths
6.5 and 3.3, light and dark, annotated. No download, no network.
"""
from __future__ import annotations

import math
import re
import warnings

import numpy as np
import pytest

import _artists as A
import _media_models as mm
import shapcub
from shapcub import higher, image, media_plots, style
from shapcub._common import fmt_levels, fmt_sig, wording_violations

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
pytest.importorskip("skimage")
pytest.importorskip("scipy.ndimage")


def quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def build(k, H=48, W=64, seed=0, removal="blur", pair=(0, 2), triple=(1, 3, 4), method="grid", img=None):
    """A planted-interaction scorer on a noise image (or `img`) with grid segments; returns (expl, f, P)."""
    img = mm.random_image(H, W, seed) if img is None else img
    P = image.players(img, method=method, k=k)
    f = mm.planted_scorer(np.asarray(img) / 255.0, P.labels, seed=seed, pair=pair, triple=triple)
    expl = quiet(shapcub.explain_image, f, img, P, target=0, removal=removal)
    return expl, f, P


@pytest.fixture(scope="module")
def k12():
    return build((3, 4), pair=(1, 6), triple=(2, 5, 9))


@pytest.fixture(scope="module")
def k16():
    return build((4, 4), H=40, W=40, pair=(1, 6), triple=(2, 5, 9))


@pytest.fixture(scope="module")
def slic():
    import skimage.data
    import skimage.transform
    img = (skimage.transform.rescale(skimage.data.chelsea(), 0.3, channel_axis=2) * 255).astype(np.uint8)
    return build(12, img=img, method="slic", pair=(2, 5), triple=(1, 6, 9))


def close(fig):
    import matplotlib.pyplot as plt
    plt.close(fig)


def one(fig, view, role, key):
    arts = A.artists(fig, view, role, key)
    assert len(arts) == 1, (view, role, key, len(arts))
    return arts[0]


def texts(fig) -> list[str]:
    return [t.get_text() for t in A.visible_texts(fig)]


def truth_value(f, coalition) -> float:
    return float(f.value(np.asarray(coalition, dtype=bool)[None])[0])


# ------------------------------------------------------------------ the accessor
def test_accessor_is_media_plots_and_lists_the_views(k12):
    expl, _, _ = k12
    assert isinstance(expl.plot, media_plots.MediaPlots)
    r = repr(expl.plot)
    for v in ("overlay()", "links()", "pair(i, j)", "triple(i, j, k)", "bars()", "waterfall()"):
        assert v in r
    with pytest.raises(AttributeError, match="no view 'arcs'"):
        expl.plot.arcs()
    tab = shapcub.explain(lambda Z: Z[:, 0] * Z[:, 1], np.ones(3), np.zeros((4, 3)))
    assert type(tab.plot).__name__ == "LocalPlots"


def test_tabular_views_name_the_segments(k12):
    expl, _, _ = k12
    for view in ("bars", "waterfall", "ledger", "context"):
        fig = getattr(expl.plot, view)(notes=False)
        assert any(t.startswith("segment ") for t in texts(fig)), view
        close(fig)


# ------------------------------------------------------------------ overlay: fills, opacity, chips
def _check_overlay(fig, expl):
    media = expl.media
    labels = np.asarray(media.players)
    fill = np.asarray(one(fig, "overlay", "tile", "fill").get_array())
    base = np.asarray(one(fig, "overlay", "key", "base").get_array())
    rgb = np.asarray(media.input, dtype=np.float32)
    v = np.asarray(expl.values)
    level = 100 * float(expl.roundoff_floor)
    shown = np.where(np.abs(v) < level, 0.0, v)
    vmax = np.abs(shown).max()
    up, down = style._rgb(style.TOKENS["light"].up), style._rgb(style.TOKENS["light"].down)
    for i in range(len(v)):
        px = fill[labels == i]
        assert np.allclose(px[:, 3], 0.6 * abs(shown[i]) / vmax, atol=1e-6), i
        if shown[i] != 0:
            assert np.allclose(px[:, :3], up if shown[i] > 0 else down, atol=1e-6), i
    assert np.isclose(fill[..., 3].max(), 0.6)
    # the base is the photo greyed and lifted into the light band (keeps 30 % of the colour)
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    grey = 0.3 * rgb + 0.7 * lum[..., None]
    np.testing.assert_allclose(base, 0.52 + 0.42 * grey, atol=1e-5)
    assert base.min() >= 0.52 - 1e-6 and base.max() <= 0.94 + 1e-6


def test_overlay_fill_and_opacity_per_segment(k12, slic):
    for expl, _, _ in (k12, slic):
        fig = expl.plot.overlay(notes=False)
        _check_overlay(fig, expl)
        close(fig)
        fig = expl.plot(notes=False)            # the composite's overlay is the same
        _check_overlay(fig, expl)
        orig = one(fig, "plot", "key", "original").get_array()
        np.testing.assert_array_equal(np.asarray(orig), np.asarray(expl.media.input, dtype=np.float32))
        close(fig)


def _chips(fig, view, n):
    out = []
    for i in range(n):
        disc = one(fig, view, "dot", i)
        text = one(fig, view, "label", (i, "chip"))
        out.append((disc.center, disc.radius, text.get_text(), text.get_position()))
    return out


@pytest.mark.parametrize("case", ["k12", "k16", "slic"])
def test_chips_inside_their_segments_and_the_image(case, request):
    expl, _, _ = request.getfixturevalue(case)
    labels = np.asarray(expl.media.players)
    H, W = labels.shape
    n = len(expl.feature_names)
    for view, fig in (("overlay", expl.plot.overlay(notes=False)), ("links", expl.plot.links(notes=False)),
                      ("overlay", expl.plot(width=3.3, notes=False))):
        chips = _chips(fig, view, n)
        for i, ((x, y), r, s, pos) in enumerate(chips):
            assert labels[int(round(y)), int(round(x))] == i, (view, i)
            assert -0.5 <= x - r and x + r <= W - 0.5 and -0.5 <= y - r and y + r <= H - 0.5, (view, i)
            assert s == expl.feature_names[i].split()[-1]
            assert pos == (x, y)
        centres = np.array([c[0] for c in chips])
        d = np.hypot(*(centres[:, None, :] - centres[None]).transpose(2, 0, 1))
        np.fill_diagonal(d, np.inf)
        assert d.min() >= 2 * chips[0][1], view       # chips never overlap
        close(fig)


def test_zero_values_get_no_fill():
    img = mm.random_image(24, 32, 3)
    P = image.players(img, method="grid", k=(2, 2))

    def f(batch):                               # only the left half matters
        return np.asarray(batch)[:, :, :16].mean(axis=(1, 2, 3))
    expl = quiet(shapcub.explain_image, f, img, P, removal="grey")
    fig = expl.plot.overlay(notes=False)
    fill = np.asarray(one(fig, "overlay", "tile", "fill").get_array())
    labels = np.asarray(P.labels)
    assert np.all(fill[labels == 1][:, 3] == 0) and np.all(fill[labels == 3][:, 3] == 0)
    assert np.all(fill[labels == 0][:, 3] > 0)
    assert not any(re.search(r"[−-]0(\.0+)?\b(?![.\d])", t) for t in texts(fig))
    close(fig)


# ------------------------------------------------------------------ pair card: cells, outputs, interactions
@pytest.mark.parametrize("case", ["k12", "k16", "slic"])
def test_pair_card_cells_are_the_rendered_inputs(case, request):
    expl, f, _ = request.getfixturevalue(case)
    n = len(expl.feature_names)
    i, j = list(f.pairs)[0][::-1]               # the planted pair, in the reverse of its order
    fig = expl.plot.pair(i, j, notes=False)
    C, signs = higher.group_coalitions(n, [i, j])
    out = higher._values(expl, C)
    printed = fmt_levels(list(out))
    for r in range(2):
        for c in range(4):
            q = r * 4 + c
            arr = np.asarray(one(fig, "pair", "tile", (r, c)).get_array())
            ren = expl.media.render(C[q])
            assert arr.dtype == ren.dtype and np.array_equal(arr, ren), (r, c)
            # the stored output is the scorer on the rendered input, and the card prints it
            assert out[q] == pytest.approx(float(f.value(f.intact(ren[None]))[0]), abs=1e-12)
            assert out[q] == pytest.approx(truth_value(f, C[q]), abs=1e-12)
            val = one(fig, "pair", "value", (r, c)).get_text()
            assert val == printed[q]
            dec = len(val.split(".")[1]) if "." in val else 0
            assert abs(float(val.replace("−", "-")) - out[q]) <= 0.5 * 10 ** -dec + 1e-12
    titles = [one(fig, "pair", "label", (0, c)).get_text() for c in range(4)]
    a, b = expl.feature_names[i].split()[-1], expl.feature_names[j].split()[-1]
    assert titles == ["neither", f"only {a}", f"only {b}", "both"]
    # the rows' interactions: expl.pair_absent / pair_present, = the inclusion-exclusion of the scorer
    tv = [truth_value(f, c) for c in C]
    absent = tv[3] - tv[1] - tv[2] + tv[0]
    present = tv[7] - tv[5] - tv[6] + tv[4]
    assert expl.pair_absent[i, j] == pytest.approx(absent, abs=1e-9)
    assert expl.pair_present[i, j] == pytest.approx(present, abs=1e-9)
    assert absent == pytest.approx(1.5) and present == pytest.approx(1.5)
    dec = media_plots._card_decimals(out)         # interactions and index with the cells' decimals (2-3 sig.)
    for r, x in ((0, expl.pair_absent[i, j]), (1, expl.pair_present[i, j])):
        assert one(fig, "pair", "value", (r, "interaction")).get_text().endswith(media_plots._card_num(x, dec))
    assert (f"pair index {media_plots._card_num(expl.pair_index[i, j], dec)}"
            in one(fig, "pair", "title", 0).get_text())
    # outlines: the two segments in every cell, solid when present, dashed when absent
    for r in range(2):
        for c in range(4):
            for p in (i, j):
                lc = one(fig, "pair", "rule", (r, c, p))
                on = bool(C[r * 4 + c][p])
                assert (lc.get_linestyle()[0][1] is None) == on
    close(fig)


def test_triple_card_cells_and_three_way_interactions(k12, k16):
    for (expl, f, _), extra in ((k12, 0), (k16, 2)):
        before = 0 if expl._extra_coalitions is None else len(expl._extra_coalitions)
        fig = expl.plot.triple(9, 2, 5, notes=False)
        after = 0 if expl._extra_coalitions is None else len(expl._extra_coalitions)
        assert after - before == extra            # the rule's two missing coalitions, once
        t = expl.triple(2, 5, 9)
        assert t.players == (2, 5, 9)
        C = np.asarray(t.coalitions)
        for r in range(2):
            for c in range(8):
                q = r * 8 + c
                arr = np.asarray(one(fig, "triple", "tile", (r, c)).get_array())
                assert np.array_equal(arr, expl.media.render(C[q]))
                assert t.outputs[q] == pytest.approx(truth_value(f, C[q]), abs=1e-12)
                assert one(fig, "triple", "value", (r, c)).get_text() == fmt_levels(list(t.outputs))[q]
        signs = np.array([(-1.0) ** (3 - len(s)) for s in higher.subsets(3)])
        tv = np.array([truth_value(f, c) for c in C])
        assert t.absent == pytest.approx(float(signs @ tv[:8]), abs=1e-9) == pytest.approx(-2.0)
        assert t.present == pytest.approx(float(signs @ tv[8:]), abs=1e-9)
        dec = media_plots._card_decimals(t.outputs)
        assert one(fig, "triple", "value", (0, "interaction")).get_text().endswith(media_plots._card_num(t.absent, dec))
        assert one(fig, "triple", "value", (1, "interaction")).get_text().endswith(media_plots._card_num(t.present, dec))
        close(fig)


def test_cards_from_a_loaded_explanation(k12, tmp_path):
    expl, f, P = k12
    back = shapcub.load(expl.save(tmp_path / "e"))
    fig = back.plot.pair(1, 6, notes=False)
    C, _ = higher.group_coalitions(len(P.names), [1, 6])
    assert np.array_equal(np.asarray(one(fig, "pair", "tile", (1, 2)).get_array()), expl.media.render(C[6]))
    close(fig)
    close(back.plot(notes=False))
    e3 = quiet(shapcub.explain_image, f, mm.random_image(48, 64, 0), P, target=0, removal=lambda im, a: 1 - im)
    b3 = shapcub.load(e3.save(tmp_path / "c"))
    close(b3.plot.overlay(notes=False))         # values and input only: works
    with pytest.raises(ValueError, match="render"):
        b3.plot.pair(0, 1)


# ------------------------------------------------------------------ composite: rows and thumbnails
def test_composite_pair_rows_and_thumbnails(k12):
    expl, _, P = k12
    fig = expl.plot(notes=False)
    from shapcub import plots
    rows, _ = plots._pair_items(expl, 8, 0.9)
    level = plots._pair_level(expl)
    rgb = np.asarray(expl.media.input, dtype=np.float32)
    base = media_plots._img_base(rgb)
    labels = np.asarray(P.labels)
    assert rows and (rows[0]["i"], rows[0]["j"]) == (1, 6)
    for k, r in enumerate(rows):
        i, j = r["i"], r["j"]
        for role, arr in (("absent", expl.pair_absent), ("present", expl.pair_present), ("index", expl.pair_index)):
            t = one(fig, "plot", role, (i, j, "value")).get_text()
            assert t == fmt_sig(plots._z(arr[i, j], level), 2, signed=True)
        assert one(fig, "plot", "absent", (i, j)).get_xdata()[0] == pytest.approx(plots._z(expl.pair_absent[i, j],
                                                                                            level))
        thumb = np.asarray(one(fig, "plot", "tile", (i, j, "thumb")).get_array())
        on = np.isin(labels, [i, j])
        np.testing.assert_array_equal(thumb[on], rgb[on])
        np.testing.assert_array_equal(thumb[~on], base[~on])
        assert A.artists(fig, "plot", "rule", (i, j, "thumb", i)) and A.artists(fig, "plot", "rule", (i, j, "thumb", j))
    close(fig)


def test_composite_triples_block(k12, k16):
    for expl, _, _ in (k12, k16):
        fig = expl.plot(triples=True, notes=False)
        rows = A.artists(fig, "triples", "index", (2, 5, 9, "value"))
        t = expl.triple(2, 5, 9)
        if t.index is None:                         # a rule: no triple index, no index column
            assert rows == [] and not A.artists(fig, "triples", "header", "index")
        else:
            assert len(rows) == 1 and rows[0].get_text() == fmt_sig(t.index, 2, signed=True)
        absent = one(fig, "triples", "absent", (2, 5, 9, "value")).get_text()
        assert absent == fmt_sig(expl.triple(2, 5, 9).absent, 2, signed=True)
        # triples whose three numbers are at the rounding level are not drawn
        for a in A.artists(fig, "triples", "absent"):
            if a.get_gid().endswith(",value"):
                key = a.get_gid().rsplit("/", 1)[1].split(",")[:3]
                row = [b.get_text() for role in ("absent", "present", "index")
                       for b in A.artists(fig, "triples", role, (*map(int, key), "value"))]
                assert any(v != "0" for v in row)
        close(fig)


# ------------------------------------------------------------------ links
def test_links_threshold_width_colour_and_routing(k12):
    expl, _, _ = k12
    fig = expl.plot.links(notes=False)
    n = len(expl.feature_names)
    iu, ju = np.triu_indices(n, 1)
    idx = expl.pair_index[iu, ju]
    big = np.abs(idx).max()
    level = 100 * float(expl.roundoff_floor)
    want = {(int(a), int(b)) for a, b, v in zip(iu, ju, idx) if abs(v) >= max(level, 0.1 * big)}
    got = {}
    for ln in A.artists(fig, "links", "connector"):
        key = ln.get_gid().rsplit("/", 1)[1].split(",")
        if key[-1] != "halo":
            got[(int(key[0]), int(key[1]))] = ln
    assert set(got) == want or (len(got) == 8 and set(got) <= want)
    chips = _chips(fig, "links", n)
    centres = np.array([c[0] for c in chips])
    r = chips[0][1]
    widths = {}
    for (a, b), ln in got.items():
        v = expl.pair_index[a, b]
        assert A.hex_colour(ln.get_color()) == (style.TOKENS["light"].up if v > 0 else style.TOKENS["light"].down).lower()
        xs, ys = ln.get_xdata(), ln.get_ydata()
        assert np.allclose((xs[0], ys[0]), centres[a]) and np.allclose((xs[-1], ys[-1]), centres[b])
        others = np.delete(centres, [a, b], axis=0)
        path = np.stack([xs, ys], axis=1)
        assert media_plots._img_dist_to_path(others, path).min() >= r     # never over a chip it does not join
        widths[(a, b)] = ln.get_linewidth()
    vals = {k: abs(expl.pair_index[k]) for k in widths}
    order = sorted(widths, key=lambda k: vals[k])
    assert all(widths[x] <= widths[y] + 1e-9 for x, y in zip(order, order[1:]))
    # the list beside the image prints each link's index
    for (a, b) in got:
        assert one(fig, "links", "value", (a, b)).get_text() == fmt_sig(expl.pair_index[a, b], 2, signed=True)
    close(fig)


def test_route_goes_around_a_chip():
    p, q = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    straight = media_plots._img_route(p, q, np.array([[5.0, 5.0]]), 1.0, (-1, 11, -10, 10))
    assert straight.shape == (2, 2)
    curve = media_plots._img_route(p, q, np.array([[5.0, 0.0]]), 1.0, (-1, 11, -10, 10))
    assert len(curve) > 2 and media_plots._img_dist_to_path(np.array([[5.0, 0.0]]), curve).min() >= 1.0
    assert np.allclose(curve[0], p) and np.allclose(curve[-1], q)


# ------------------------------------------------------------------ layout: nothing clipped, nothing overlaps
_SHAPES = {"wide": (24, 96), "tall": (96, 24), "square": (48, 48)}


@pytest.fixture(scope="module")
def layout_cases():
    out = {}
    for k, grid in ((6, (2, 3)), (12, (3, 4)), (16, (4, 4)), (30, (5, 6))):
        for shape in ("wide", "tall", "square"):
            H, W = _SHAPES[shape]
            if shape == "tall":
                grid = grid[::-1]
            out[(k, shape)] = build(grid, H=H, W=W, pair=(0, 2), triple=(1, 3, 4))[0]
    out[(4, "tiny")] = build((2, 2), H=8, W=8, pair=(0, 3), triple=(0, 1, 2))[0]
    return out


def _layout_ok(fig):
    bad = A.overlapping_texts(fig)
    assert not bad, bad[:4]
    out = A.texts_outside(fig)
    assert not out, out[:4]


@pytest.mark.parametrize("k,shape", [(6, "wide"), (12, "tall"), (16, "square"), (30, "wide"), (30, "tall"),
                                     (4, "tiny"), (12, "wide"), (30, "square")])
@pytest.mark.parametrize("width", [None, 6.5, 3.3])
def test_layout_composite(layout_cases, k, shape, width):
    expl = layout_cases[(k, shape)]
    for kw in ({}, {"theme": "dark", "annotations": True, "compact": True}, {"title": False, "triples": True}):
        fig = expl.plot(width=width, notes=False, **kw)
        if width is not None:
            assert fig.get_figwidth() == pytest.approx(width)
        _layout_ok(fig)
        close(fig)


@pytest.mark.parametrize("k,shape", [(6, "wide"), (12, "tall"), (30, "square"), (4, "tiny"), (16, "wide")])
@pytest.mark.parametrize("width", [None, 3.3])
def test_layout_other_views(layout_cases, k, shape, width):
    expl = layout_cases[(k, shape)]
    n = len(expl.feature_names)
    for theme, ann in (("light", False), ("dark", True)):
        for fig in (expl.plot.overlay(width=width, theme=theme, annotations=ann, notes=False),
                    expl.plot.links(width=width, theme=theme, annotations=ann, notes=False),
                    expl.plot.pair(0, 2, width=width, theme=theme, annotations=ann, notes=False),
                    expl.plot.triple(0, 1, n - 1, width=width, theme=theme, annotations=ann, notes=False)):
            _layout_ok(fig)
            close(fig)


def test_layout_width_6_5_compact_no_title(layout_cases):
    for key in ((12, "square"), (30, "wide")):
        expl = layout_cases[key]
        for fig in (expl.plot(width=6.5, compact=True, title=False, notes=False),
                    expl.plot.pair(0, 2, width=6.5, compact=True, title=False, notes=False),
                    expl.plot.links(width=6.5, compact=True, title=False, notes=False)):
            assert fig.get_figwidth() == pytest.approx(6.5)
            assert not A.artists(fig, "plot", "title") and not A.artists(fig, "pair", "title")
            _layout_ok(fig)
            close(fig)


def test_dark_theme_keeps_the_photo_light(k12):
    expl, _, _ = k12
    fig = expl.plot(theme="dark", notes=False)
    assert A.hex_colour(fig.get_facecolor()) == style.TOKENS["dark"].surface.lower()
    disc = one(fig, "overlay", "dot", 0)
    assert A.hex_colour(disc.get_facecolor()) == "#ffffff"
    assert A.hex_colour(one(fig, "overlay", "label", (0, "chip")).get_color()) == style.TOKENS["light"].ink.lower()
    _check_overlay(fig, expl)
    frame = one(fig, "plot", "rule", ("overlay", "frame"))
    assert A.hex_colour(frame.get_edgecolor()) == style.TOKENS["dark"].zero.lower()
    close(fig)


def test_no_minus_zero_anywhere(layout_cases, k12):
    for expl in (layout_cases[(30, "wide")], k12[0]):
        for fig in (expl.plot(triples=True, notes=False), expl.plot.links(notes=False), expl.plot.pair(0, 1, notes=False)):
            for t in texts(fig):
                assert not re.search(r"−0(\.0+)?(?![.\d])", t), t
            assert "−0.00" not in fig.notes
            close(fig)


# ------------------------------------------------------------------ colour on photographs
def test_fills_stay_apart_under_colour_vision_deficiencies():
    """Up and down fills at full opacity over every grey of the base keep OKLab ΔE >= 15 under protanopia
    and deuteranopia (and normal vision >= 18); the photo under them is greyed (no warm photo colour)."""
    from test_style import de_ok
    lo, hi = media_plots._IMG_BASE_BAND
    for g in np.linspace(lo, hi, 5):
        base = style._hex(np.full(3, g))
        up = style.mix(style.TOKENS["light"].up, base, 0.6)
        dn = style.mix(style.TOKENS["light"].down, base, 0.6)
        assert de_ok(up, dn) >= 18
        assert min(de_ok(up, dn, "protanopia"), de_ok(up, dn, "deuteranopia")) >= 15
    # a saturated orange photo pixel becomes a near grey in the base
    orange = np.array([[[0.93, 0.36, 0.23]]], dtype=np.float32)
    b = media_plots._img_base(orange)[0, 0]
    assert np.ptp(b) < 0.35 * np.ptp(orange)


# ------------------------------------------------------------------ notes
def test_notes_of_the_composite(k12, capsys):
    expl, _, _ = k12
    fig = expl.plot()
    printed = capsys.readouterr().out
    n = fig.notes
    assert printed.strip() == n.strip()
    assert "shapcub · plot:" in n.splitlines()[0]
    for words in ("Players: 12 grid segments", "Removal: absent segments blurred", "Output: log-odds of class",
                  "for the game defined by these players, this removal and this output", "Largest contributions:"):
        assert words in " ".join(n.split()), words
    order = np.argsort(-np.abs(expl.values))
    assert f"{expl.feature_names[order[0]]} {fmt_sig(expl.values[order[0]], 2, signed=True)}" in " ".join(n.split())
    assert wording_violations(n) == []
    assert all(len(ln) <= 100 for ln in n.splitlines())
    close(fig)
    fig = expl.plot(title=False, notes=False)
    assert "Title (not drawn): Log-odds of class" in fig.notes
    close(fig)


def test_notes_of_the_views(k12, k16):
    expl, _, _ = k12
    fig = expl.plot.pair(1, 6, notes=False)
    flat = " ".join(fig.notes.split())
    assert "shapcub · pair:" in flat and "Others absent: neither" in flat and "(interaction +1.50)" in flat
    assert "2 = segment 2, 7 = segment 7" in flat and "Removal:" in flat
    assert wording_violations(fig.notes) == []
    close(fig)
    fig = expl.plot.links(notes=False)
    assert "Links: segment 2 × segment 7 +1.5" in " ".join(fig.notes.split())
    close(fig)
    expl16 = k16[0]
    fig = expl16.plot.triple(2, 5, 9, notes=False)
    flat = " ".join(fig.notes.split())
    assert "Guaranteed for the game defined by these players" in flat and "three-way interaction" in flat
    assert wording_violations(fig.notes) == []
    close(fig)
    fig = expl.plot.overlay(notes=False)
    assert "shapcub · overlay:" in fig.notes and "Largest contributions" in " ".join(fig.notes.split())
    close(fig)


# ------------------------------------------------------------------ arguments and errors
def test_errors(k12):
    expl, _, _ = k12
    with pytest.raises(ValueError, match="smallest supported width is 3"):
        expl.plot(width=2.5)
    with pytest.raises(ValueError, match="smallest supported width"):
        expl.plot.pair(0, 1, width=2.0)
    with pytest.raises(ValueError, match="different players"):
        expl.plot.pair(1, "segment 2")
    with pytest.raises(ValueError, match="different players"):
        expl.plot.triple(0, 0, 1)
    with pytest.raises(TypeError):
        expl.plot(unknown=1)
    with pytest.raises(ValueError, match="image explanation"):
        media_plots.image_overlay(shapcub.explain(lambda Z: Z[:, 0], np.ones(2), np.zeros((3, 2))))


def test_names_and_positions_are_the_same_players(k12):
    expl, _, _ = k12
    a = expl.plot.pair("segment 2", "segment 7", notes=False)
    b = expl.plot.pair(1, 6, notes=False)
    assert a._shapcub_card["group"] == b._shapcub_card["group"] == (1, 6)
    close(a)
    close(b)


def test_into_given_axes(k12):
    expl, _, _ = k12
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8, 4))
    axes = fig.subplots(2, 4)
    out = expl.plot.pair(1, 6, ax=axes, notes=False)
    assert out is fig
    C, _ = higher.group_coalitions(12, [1, 6])
    for q in range(8):
        arr = np.asarray(one(fig, "pair", "tile", (q // 4, q % 4)).get_array())
        assert np.array_equal(arr, expl.media.render(C[q]))
    fig2 = Figure(figsize=(8, 3))
    ax2 = fig2.subplots(1, 2)
    expl.plot(ax=ax2, notes=False)
    _check_overlay(fig2, expl)
    fig3 = Figure(figsize=(4, 3))
    expl.plot.overlay(ax=fig3.subplots(), notes=False)
    _check_overlay(fig3, expl)
    with pytest.raises(ValueError, match="two Axes"):
        expl.plot(ax=fig3.axes[0])


def test_tiny_torch_cnn_composite_is_truthful():
    torch = pytest.importorskip("torch")
    img = mm.random_image(32, 32, 5)
    P = image.players(img, method="grid", k=(2, 3))
    net = mm.tiny_cnn()
    model = image.from_torchvision(net, device="cpu", batch_size=16)
    expl = quiet(shapcub.explain_image, model, img, P, removal="mean")
    fig = expl.plot.pair(0, 4, notes=False)
    C, _ = higher.group_coalitions(6, [0, 4])
    t = expl.media.output_params["target"]
    with torch.inference_mode():
        x = torch.from_numpy(np.stack([expl.media.render(c) for c in C])).permute(0, 3, 1, 2)
        z = net(x).double().numpy()
    others = np.delete(z, t, axis=1)
    want = z[:, t] - (others.max(1) + np.log(np.exp(others - others.max(1, keepdims=True)).sum(1)))
    out = higher._values(expl, C)
    np.testing.assert_allclose(out, want, atol=2e-5)
    for q in range(8):
        assert one(fig, "pair", "value", (q // 4, q % 4)).get_text() == fmt_levels(list(out))[q]
    close(fig)


# ------------------------------------------------------------------ legend glyphs match the marks
def test_legend_glyphs_are_the_marks_the_figure_draws(k12):
    """Each glyph of the links' key and of the card's key has the form of its mark: coloured strokes
    (not colour squares), a wedge that thickens for 'width by size', an ink dashed line for the outlines
    drawn dashed in ink."""
    mlines, mpatches = pytest.importorskip("matplotlib.lines"), pytest.importorskip("matplotlib.patches")
    expl, _, _ = k12
    fig = expl.plot.links(notes=False)
    glyphs = [a for a in A.artists(fig, "links", "legend") if "glyph" in str(a.get_gid())]
    strokes = [g for g in glyphs if isinstance(g, mlines.Line2D)]
    assert {A.hex_colour(g.get_color()) for g in strokes} == {media_plots._IMG_PHOTO.up.lower(), media_plots._IMG_PHOTO.down.lower()}
    assert any(isinstance(g, mpatches.Polygon) for g in glyphs)        # the wedge
    assert not any(isinstance(g, mpatches.Rectangle) or isinstance(g, mpatches.FancyBboxPatch) for g in glyphs)
    close(fig)
    fig = expl.plot.pair(0, 2, notes=False)
    lines = [a for a in A.artists(fig, "pair", "legend") if isinstance(a, mlines.Line2D)]
    styles = [ln.get_linestyle() for ln in lines]
    assert "-" in styles and "--" in styles, styles
    close(fig)
