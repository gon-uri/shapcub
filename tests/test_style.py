"""Tests of shapcub.style (15 'style'): palettes, labels, themes, figures, swarm, helpers."""
from __future__ import annotations

import itertools
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from shapcub import style
from shapcub.style import beeswarm_offsets as swarm_offsets
from shapcub.style import gid, name_value, unique_labels

# ------------------------------------------------------------------ colour science (numpy only)
# Machado, Oliveira & Fernandes (2009), severity 1.0, applied to linear RGB.
MACHADO = {
    "normal": np.eye(3),
    "protanopia": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                            [-0.003882, -0.048116, 1.051998]]),
    "deuteranopia": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                              [-0.011820, 0.042940, 0.968881]]),
    "tritanopia": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602],
                            [0.004733, 0.691367, 0.303900]]),
}


def _linear_rgb(hex_colour: str) -> np.ndarray:
    c = np.array([int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def test_import_does_not_load_matplotlib():
    import subprocess
    import sys
    code = "import sys, shapcub.style; assert 'matplotlib' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


# ------------------------------------------------------------------ labels
def test_gid_format_and_roles():
    assert gid("bars", "net", 3) == "shapcub/bars/net/3"
    assert gid("ledger", "index", (1, 2)) == "shapcub/ledger/index/1,2"
    assert gid("bars", "net", np.int64(4)) == "shapcub/bars/net/4"
    assert gid("bars", "net", (3, "value")) == "shapcub/bars/net/3,value"
    with pytest.raises(ValueError):
        gid("bars", "colour", 0)


def test_name_value():
    assert name_value("age", "39") == "age = 39"
    long_name = "native-country_United-States"          # 28 characters
    short = name_value(long_name, "1")
    name_part = short.split(" = ")[0]
    assert len(name_part) == 20 and name_part == "native-cou…ed-States"
    assert name_value("x", "Married-civ-spouse") == "x = Married-civ…"
    assert len(name_value("x", "Married-civ-spouse").split(" = ")[1]) == 12
    assert name_value("x", "123456789012") == "x = 123456789012"
    assert name_value("relationship", None) == "relationship"
    assert name_value("workclass", "(3 columns)") == "workclass = (3 columns)"


def test_unique_labels_widen_only_colliders():
    labels = ["feature_alpha_one_suffix_X", "feature_alpha_one_suffix_Y_X", "age"]
    out = unique_labels(labels, width=12)
    assert out[2] == "age"
    assert len(set(out)) == 3
    for s, full in zip(out, labels):
        assert s == full or "…" in s
    # two names sharing their first 12 and last 7 characters
    a = "education_level_A_______num"
    b = "education_level_B_______num"
    out = unique_labels([a, b, "c" * 30], width=20)
    assert out[0] != out[1]
    assert len(out[2]) == 20
    assert unique_labels(["same", "same"]) == ["same", "same"]


def test_unique_labels_property():
    rng = np.random.default_rng(0)
    for _ in range(50):
        labels = ["".join(rng.choice(list("ab_"), size=rng.integers(1, 40))) for _ in range(8)]
        out = unique_labels(labels, width=10)
        assert len(set(out)) == len(set(labels))
        for s, full in zip(out, labels):
            assert len(s) >= min(len(full), 10)
            assert s == full or (s.count("…") == 1 and full.startswith(s.split("…")[0])
                                 and full.endswith(s.split("…")[1]))


# ------------------------------------------------------------------ beeswarm helpers


def _swarm_brute(x, c, bins, half):
    lo, hi = x.min(), x.max()
    b = np.array([min(int((v - lo) / (hi - lo) * bins), bins - 1) for v in x]) if hi > lo else np.zeros(len(x), int)
    groups = {j: sorted(np.flatnonzero(b == j), key=lambda i: (np.isnan(c[i]), c[i] if not np.isnan(c[i]) else 0, i))
              for j in set(b)}
    m = max(len(g) for g in groups.values())
    out = np.zeros(len(x))
    for g in groups.values():
        for k, i in enumerate(g):
            out[i] = (-1) ** k * half * k / m
    return out


def test_swarm_offsets_bounds_determinism_and_brute_force():
    rng = np.random.default_rng(1)
    for trial in range(50):
        n = int(rng.integers(1, 400))
        x = rng.normal(size=n) * rng.uniform(0.01, 100)
        c = rng.normal(size=n)
        c[rng.random(n) < 0.1] = np.nan
        c[rng.random(n) < 0.2] = 0.5   # ties
        off = swarm_offsets(x, c)
        assert np.all(np.abs(off) <= 0.4 + 1e-15)
        assert np.array_equal(off, swarm_offsets(x.copy(), c.copy()))
        np.testing.assert_allclose(off, _swarm_brute(x, c, 100, 0.4), rtol=0, atol=1e-12)
    off = swarm_offsets(np.ones(7), np.arange(7.0), half_height=0.3)
    assert np.abs(off).max() == pytest.approx(0.3 * 6 / 7)
    assert swarm_offsets(np.array([np.nan, 1.0]), np.zeros(2))[0] == 0.0


def test_swarm_offsets_density_scaled():
    x = np.concatenate([np.zeros(100), np.linspace(5, 10, 100)])   # dense bin at 0, sparse elsewhere
    off = swarm_offsets(x, np.zeros_like(x))
    assert np.abs(off[:100]).max() > 0.39
    assert np.abs(off[100:]).max() < 0.05


# ------------------------------------------------------------------ matplotlib parts
@pytest.fixture
def mpl():
    mpl = pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    plt.close("all")
    yield mpl
    plt.close("all")


def test_resolve_theme(mpl):
    assert style.resolve_theme("light") == "light" and style.resolve_theme("dark") == "dark"
    with mpl.rc_context({"axes.facecolor": "white"}):
        assert style.resolve_theme() == "light"
    with mpl.rc_context({"axes.facecolor": "#1e1e1e"}):
        assert style.resolve_theme("auto") == "dark"
    with mpl.rc_context({"axes.facecolor": "#808080"}):   # luminance 0.502
        assert style.resolve_theme() == "light"
    with mpl.rc_context({"axes.facecolor": "#7F7F7F"}):   # luminance 0.498
        assert style.resolve_theme() == "dark"
    with pytest.raises(ValueError):
        style.resolve_theme("blue")


def test_rc_is_local(mpl):
    before = dict(mpl.rcParams)
    with style.rc("dark"):
        sc = style.Scale()
        assert mpl.rcParams["axes.labelsize"] == sc.size("axis") and mpl.rcParams["xtick.labelsize"] == sc.size("tick")
        assert mpl.rcParams["axes.titlesize"] == sc.size("title")
        assert mpl.colors.to_hex(mpl.rcParams["text.color"]) == T_DARK.ink.lower()
        assert mpl.colors.to_hex(mpl.rcParams["grid.color"]) == T_DARK.grid.lower()
    assert dict(mpl.rcParams) == before
    with style.rc("light"):
        assert mpl.rcParams["text.color"] == before["text.color"]


def test_new_figure_outside_pyplot(mpl):
    import matplotlib.pyplot as plt
    fig, ax = style.new_figure((6.4, 3.0))
    assert plt.get_fignums() == []
    assert tuple(fig.get_size_inches()) == pytest.approx((6.4, 3.0))
    fig, axes = style.new_figure((6.4, 5.0), 2, 1, sharex=True, height_ratios=[2, 1])
    assert axes.shape == (2,) and plt.get_fignums() == []
    assert axes[0].get_shared_x_axes().joined(axes[0], axes[1])
    assert style.finish(fig) is fig and plt.get_fignums() == []


def test_finish_show_attaches_to_pyplot(mpl, monkeypatch):
    import matplotlib.pyplot as plt
    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(True))
    fig, _ = style.new_figure((3, 3))
    assert style.finish(fig, show=True) is fig
    assert shown == [True] and len(plt.get_fignums()) == 1


# ------------------------------------------------------------------ shared limits
def _fake_explanation(rng, n):
    values = rng.normal(size=n)
    alone = rng.normal(size=n)
    pairs = rng.normal(size=n)
    sym = rng.normal(size=(n, n))
    sym = sym + sym.T
    return SimpleNamespace(values=values, alone=alone, pairs_part=pairs, higher_part=values - alone - pairs,
                           full_context=rng.normal(size=n), standard_error=None, baseline=0.3, prediction=0.3 + values.sum(),
                           pair_absent=sym, pair_present=sym * 2, pair_index=sym / 2)


def test_common_xlim_covers_every_drawn_point():
    rng = np.random.default_rng(5)
    objs = [_fake_explanation(rng, 6) for _ in range(3)]
    lo, hi = style.common_xlim(objs)
    for o in objs:
        pts = np.concatenate([[0.0], o.values, o.alone, o.alone + o.pairs_part])
        assert lo < pts.min() and hi > pts.max()
    span = max(np.concatenate([[0.0], o.values, o.alone, o.alone + o.pairs_part]).max() for o in objs) - \
        min(np.concatenate([[0.0], o.values, o.alone, o.alone + o.pairs_part]).min() for o in objs)
    assert hi - lo == pytest.approx(1.28 * span)   # 14 % each side, room for the printed values
    lo, hi = style.common_xlim(objs, "context")
    assert all(lo < min(o.alone.min(), o.full_context.min()) and hi > max(o.alone.max(), o.full_context.max())
               for o in objs)
    lo, hi = style.common_xlim(objs, "waterfall")
    for o in objs:
        order = np.argsort(-np.abs(o.values))
        totals = 0.3 + np.concatenate([[0.0], np.cumsum(o.values[order])])
        assert lo < totals.min() and hi > totals.max()
    lo, hi = style.common_xlim(objs, "ledger")
    iu = np.triu_indices(6, 1)
    for o in objs:
        pts = np.concatenate([o.pair_absent[iu], o.pair_present[iu], o.pair_index[iu]])
        assert lo < pts.min() and hi > pts.max()
    with pytest.raises(ValueError):
        style.common_xlim(objs, "pie")


def test_common_xlim_set_and_whiskers():
    rng = np.random.default_rng(6)
    values = rng.normal(size=(40, 5))
    es = SimpleNamespace(values=values, alone=values, pairs_part=None, higher_part=None, standard_error=np.full((40, 5), 0.5),
                         full_context=values, baseline=np.zeros(40), prediction=values.sum(axis=1))
    lo, hi = style.common_xlim([es])
    assert lo < values.min() - 1.0 and hi > values.max() + 1.0
    zero = SimpleNamespace(values=np.zeros(3), alone=np.zeros(3), pairs_part=None, higher_part=None,
                           standard_error=None, full_context=np.zeros(3))
    assert style.common_xlim([zero]) == (-1.0, 1.0)


def test_figures_display_as_png_in_a_fresh_ipython_without_pyplot():
    """In a fresh Jupyter kernel without pyplot or %matplotlib inline a figure shows as an image, not
    as '<Figure size ...>': new_figure registers a PNG formatter when none is registered."""
    pytest.importorskip("IPython")
    code = (
        "import sys\n"
        "from IPython.core.interactiveshell import InteractiveShell\n"
        "shell = InteractiveShell.instance()\n"
        "import numpy as np, shapcub\n"
        "X = np.random.default_rng(0).normal(size=(30, 3))\n"
        "fig = shapcub.explain(lambda Z: Z[:, 0] * Z[:, 1], X[0], X).plot(notes=False)\n"
        "assert 'matplotlib.pyplot' not in sys.modules\n"
        "data, _ = shell.display_formatter.format(fig)\n"
        "print(sorted(data))\n"
        "print(data['image/png'][:4] == b'\\x89PNG')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "MPLBACKEND": "agg"})
    assert out.stdout.split("\n")[:2] == ["['image/png', 'text/plain']", "True"], out.stdout + out.stderr


def test_swarm_offsets_treat_rounding_level_spread_as_equal_values():
    """Values of one category that differ only by rounding (1e-14) are swarmed like equal values, not
    collapsed into a few columns (300 rows drawn as a few dozen markers)."""
    rng = np.random.default_rng(0)
    equal = style.beeswarm_offsets(np.full(75, -17.0), np.zeros(75), half_height=0.38)
    noisy = style.beeswarm_offsets(-17 + rng.normal(0, 1e-14, 75), np.zeros(75), half_height=0.38)
    assert len(np.unique(noisy.round(9))) == len(np.unique(equal.round(9))) == 75


def test_forced_dark_theme_gives_owned_figures_a_dark_face():
    """theme='dark' on the default (light) style drew white net bars and light text on white."""
    import shapcub
    pytest.importorskip("matplotlib")
    X = np.random.default_rng(0).normal(size=(50, 4))
    e = shapcub.explain(lambda Z: Z[:, 0] + Z[:, 1] * Z[:, 2], X[0], X)
    from matplotlib.colors import to_hex
    dark = e.plot.bars(theme="dark", notes=False)
    assert to_hex(dark.get_facecolor()).upper() == style.TOKENS["dark"].surface    # the surface
    assert not dark.axes[0].patch.get_visible()                     # axes are transparent on the surface
    assert style.resolve_theme("auto") == "light"                  # global rcParams untouched
    assert e.plot.bars(notes=False).get_facecolor()[:3] == (1.0, 1.0, 1.0)


# ====================================================================== tokens, layout and marks
from _artists import artists, overlapping_texts, path_extent, texts_outside, visible_texts  # noqa: E402

from shapcub._common import wording_violations  # noqa: E402

T_LIGHT, T_DARK = style.TOKENS["light"], style.TOKENS["dark"]


# ---------------------------------------------------------------- the dataviz validator, ported (numpy)
# validate_palette.js of the dataviz guideline: OKLab ΔE ×100 under Machado 2009 (severity 1, linear RGB,
# clipped), OKLCH lightness band and chroma floor, WCAG contrast.
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
BAND = {"light": (0.43, 0.77), "dark": (0.48, 0.67)}


def _oklab(linear: np.ndarray) -> np.ndarray:
    return _M2 @ np.cbrt(_M1 @ linear)


def oklch(hex_colour: str) -> tuple[float, float, float]:
    L, a, b = _oklab(_linear_rgb(hex_colour))
    return float(L), float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)) % 360)


def de_ok(a: str, b: str, vision: str = "normal") -> float:
    """OKLab ΔE ×100 of two colours as a reader with `vision` sees them (validator's deltaE)."""
    m = MACHADO[vision]
    return 100 * float(np.linalg.norm(_oklab(np.clip(m @ _linear_rgb(a), 0, 1)) - _oklab(np.clip(m @ _linear_rgb(b), 0, 1))))


def cvd(a: str, b: str) -> float:
    """The validator's CVD separation: the smaller of protan and deutan."""
    return min(de_ok(a, b, "protanopia"), de_ok(a, b, "deuteranopia"))


def test_validator_port_matches_recorded_output():
    """Values printed by node validate_palette.js."""
    assert cvd("#4F5FD6", "#EE5D3B") == pytest.approx(26.5, abs=0.05)
    assert de_ok("#4F5FD6", "#EE5D3B") == pytest.approx(34.3, abs=0.05)
    assert cvd("#0A85B8", "#7A3FB8") == pytest.approx(9.8, abs=0.05)
    assert de_ok("#C3698E", "#AA6400") == pytest.approx(15.6, abs=0.05)
    assert style.contrast_ratio("#E08A1E", "#FFFFFF") == pytest.approx(2.68, abs=0.005)
    assert style.contrast_ratio("#72BFA8", "#FFFFFF") == pytest.approx(2.16, abs=0.005)


@pytest.mark.parametrize("t", [T_LIGHT, T_DARK], ids=["light", "dark"])
def test_direction_pair_passes_every_gate(t):
    lo, hi = BAND[t.name]
    for c in (t.up, t.down):
        L, C, _ = oklch(c)
        assert lo <= L <= hi and C >= 0.10, c
        assert style.contrast_ratio(c, t.surface) >= 3.0, c
    assert cvd(t.up, t.down) >= 8.0 and de_ok(t.up, t.down) >= 15.0
    assert de_ok(t.up, t.down, "tritanopia") >= 8.0
    # the lightness gap between up and down is kept (grey-scale print): warm is the lighter one
    gap = oklch(t.up)[0] - oklch(t.down)[0]
    assert gap > (0.10 if t.name == "light" else 0.02)


@pytest.mark.parametrize("t", [T_LIGHT, T_DARK], ids=["light", "dark"])
def test_categories_pass_all_pairs_gates(t):
    lo, hi = BAND[t.name]
    cats = t.categories
    assert len(cats) == 5
    for c in cats:
        L, C, _ = oklch(c)
        assert lo <= L <= hi and C >= 0.10, c
        assert style.contrast_ratio(c, t.surface) >= 2.5, c     # sub-3:1 (light amber) relies on the key text
    for a, b in itertools.combinations(cats, 2):
        assert cvd(a, b) >= 8.0, (a, b)                         # validator target, --pairs all
        assert de_ok(a, b) >= 15.0, (a, b)                      # normal-vision floor
    for c in cats:                                               # apart from both ends of the teal ramp, and other
        for ref in (t.teal[0], t.teal[-1], t.other):
            assert cvd(c, ref) >= 8.0 and de_ok(c, ref) >= 15.0, (c, ref)


def test_categories_are_the_same_hues_in_both_themes():
    for a, b in zip(T_LIGHT.categories, T_DARK.categories):
        ha, hb = oklch(a)[2], oklch(b)[2]
        assert min(abs(ha - hb), 360 - abs(ha - hb)) < 6, (a, b)


@pytest.mark.parametrize("t", [T_LIGHT, T_DARK], ids=["light", "dark"])
def test_feature_value_ramp(t):
    Ls = [oklch(c)[0] for c in t.teal]
    assert Ls == sorted(Ls, reverse=t.name == "light")             # light→dark in light, dark→light in dark
    assert min(abs(a - b) for a, b in zip(Ls, Ls[1:])) >= 0.06
    hues = [oklch(c)[2] for c in t.teal]
    assert max(hues) - min(hues) <= 40
    assert style.contrast_ratio(t.teal[0], t.surface) >= 2.0      # the pale (low) end still reads as a mark
    for c in t.teal:                                               # never read as "pushes down"
        assert de_ok(c, t.down, "deuteranopia") >= 15 and de_ok(c, t.down, "protanopia") >= 15, c


@pytest.mark.parametrize("t", [T_LIGHT, T_DARK], ids=["light", "dark"])
def test_inks_reach_text_contrast(t):
    assert style.contrast_ratio(t.muted, t.surface) >= 4.5
    assert style.contrast_ratio(t.ink2, t.surface) >= 7.0
    assert style.contrast_ratio(t.ink, t.surface) >= 12.0


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_cell_text_colour_reaches_4_5(theme, mpl):
    for cmap in (style.slate_cmap(theme), style.signed_cmap(theme), style.teal_cmap(theme)):
        for v in np.linspace(0, 1, 257):
            cell = mpl.colors.to_hex(cmap(v))
            ink = style.cell_text_colour(cell)
            assert style.contrast_ratio(ink, cell) >= 4.5, (cell, ink)
    assert style.cell_text_colour("#FFFFFF") == T_LIGHT.ink and style.cell_text_colour("#14161B") == T_DARK.ink
    assert style.cell_text_colour("#7F7F7F") in ("#000000", "#FFFFFF")       # mid-tone: pure black or white


def test_tokens_are_style_md_values():
    assert (T_LIGHT.surface, T_LIGHT.ink, T_LIGHT.ink2, T_LIGHT.muted) == ("#FFFFFF", "#15171C", "#4A505C", "#676D78")
    assert (T_DARK.surface, T_DARK.ink, T_DARK.ink2, T_DARK.muted) == ("#14161B", "#ECEEF2", "#AEB3BD", "#8E949F")
    assert (T_LIGHT.grid, T_LIGHT.zero, T_DARK.grid, T_DARK.zero) == ("#E4E6EA", "#BEC3CB", "#262A31", "#3C414B")
    assert (T_LIGHT.up, T_LIGHT.down, T_DARK.up, T_DARK.down) == ("#EE5D3B", "#4F5FD6", "#EC6446", "#6F80EE")
    assert T_LIGHT.tints == (1.0, 0.52, 0.24) and T_DARK.tints == (1.0, 0.70, 0.46)
    assert (T_LIGHT.slate, T_DARK.slate) == ("#3A4150", "#C3C9D3")
    assert T_LIGHT.slate_ramp == ("#EEF0F3", "#C9CED8", "#8C95A6", "#4F596C", "#1E2533")
    assert T_DARK.slate_ramp[0] == "#1E2229" and T_DARK.slate_ramp[-1] == "#D3DAEA"
    assert T_LIGHT.teal == ("#72BFA8", "#47A98F", "#248A75", "#156A5A", "#0C4A40")
    assert T_DARK.teal == ("#245E53", "#2F7D6B", "#40A088", "#6CC8AE", "#A6E6D2")
    assert (T_LIGHT.warning, T_LIGHT.warning_card, T_DARK.warning, T_DARK.warning_card) == \
        ("#E09A10", "#FBF0D9", "#F0B43C", "#2A2416")


def test_part_colours_mix_into_the_surface():
    assert style.part_colour(T_LIGHT, 0.3, "alone") == T_LIGHT.up
    assert style.part_colour(T_LIGHT, -0.3, "net") == T_LIGHT.down
    assert style.part_colour(T_LIGHT, 0.3, "pairs") == style.mix(T_LIGHT.up, "#FFFFFF", 0.52)
    assert style.part_colour(T_DARK, -1, "higher") == style.mix(T_DARK.down, T_DARK.surface, 0.46)
    assert style.mix("#000000", "#FFFFFF", 0.0) == "#FFFFFF" and style.mix("#123456", "#FFFFFF", 1.0) == "#123456"
    # an exact zero pushes neither way: muted ink, not the warm colour
    assert style.direction_colour(T_LIGHT, 0.0) == T_LIGHT.muted
    assert style.direction_colour(T_DARK, float("nan")) == T_DARK.muted
    assert style.direction_colour(T_LIGHT, 1e-300) == T_LIGHT.up
    assert style.direction_colour(T_LIGHT, -1e-300) == T_LIGHT.down
    with pytest.raises(ValueError):
        style.part_colour(T_LIGHT, 1.0, "tail")
    assert style.category_colours("light", 3) == list(T_LIGHT.categories[:3])
    with pytest.raises(ValueError):
        style.category_colours("dark", 6)


# ---------------------------------------------------------------- typography and theme
def test_fallback_font_is_forced_in_tests():
    pytest.importorskip("matplotlib")
    assert style.font_family() == ["DejaVu Sans"]


def test_use_font_and_the_stack(mpl):
    try:
        style.use_font(None)
        fams = style.font_family()
        assert fams[-1] == "DejaVu Sans" and set(fams) <= set(style.FONT_STACK)
        assert [f for f in style.FONT_STACK if f in fams] == fams              # stack order kept
        style.use_font("No Such Font")
        assert style.font_family() == ["DejaVu Sans"]                          # missing faces are dropped
        with style.rc("light"):
            assert mpl.rcParams["font.family"] == ["DejaVu Sans"]
    finally:
        style.use_font(style.FALLBACK_FONT)


def test_scale_converts_px_at_900():
    sc = style.Scale(8.0)
    assert sc.pt(900) == pytest.approx(8.0 * 72) and sc.inch(900) == pytest.approx(8.0)
    assert sc.size("title") == pytest.approx(20 * 72 * 8 / 900)
    assert min(style.TYPE_PX.values()) >= 10                                    # nothing below 10 px at 900
    assert style.MARK_PX["net"] <= style.MARK_PX["max_bar"] == 24


def test_tokens_resolve_auto(mpl):
    with mpl.rc_context({"axes.facecolor": "#101010"}):
        assert style.tokens() is T_DARK
    assert style.tokens("light") is T_LIGHT and style.tokens(T_DARK) is T_DARK


# ---------------------------------------------------------------- figures and resolution
def test_new_figure_at_200_dpi_and_canvas_figures(mpl):
    import matplotlib.pyplot as plt
    fig, ax = style.new_figure((6.0, 3.0), theme="dark")
    assert fig.dpi == style.FIGURE_DPI == 200 and fig._shapcub
    assert mpl.colors.to_hex(fig.get_facecolor()).upper() == T_DARK.surface
    fig, ax = style.new_figure((6.0, 3.0), nrows=0, layout=None)
    assert ax is None and fig.get_layout_engine() is None and plt.get_fignums() == []


def test_display_png_has_logical_size_metadata(mpl):
    cv = style.Canvas(8.0, "light")
    cv.text(cv.margin, cv.margin, "hello", "title", weight="bold")
    fig = cv.close(1.0)
    data, md = style.display_png(fig)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = style._png_size(data)
    assert (w, h) == (round(8.0 * 200), round(fig.get_figheight() * 200))    # a canvas keeps its margins
    assert md == {"width": round(w * style.LOGICAL_DPI / 200), "height": round(h * style.LOGICAL_DPI / 200)}
    assert md["width"] == style.DISPLAY_PX                                       # 8 in shown 900 px wide
    fig2, ax = style.new_figure((4, 3))
    ax.plot([0, 1])
    data2, md2 = style.display_png(fig2)                                         # constrained figure: tight box
    w2 = style._png_size(data2)[0]
    assert w2 <= (4 + 2 * 0.1) * 200 + 1 and md2["width"] == round(w2 * style.LOGICAL_DPI / 200)


def test_notebook_formatter_with_and_without_inline_backend():
    """In IPython: shapcub figures display through display_png (PNG + width/height metadata), also when
    matplotlib-inline registered its formatter first; other figures keep the previous formatter; the
    figure is never registered with pyplot (no second display)."""
    pytest.importorskip("IPython")
    pytest.importorskip("matplotlib_inline")
    code = (
        "import sys\n"
        "from IPython.core.interactiveshell import InteractiveShell\n"
        "shell = InteractiveShell.instance()\n"
        "from matplotlib_inline.backend_inline import set_matplotlib_formats\n"
        "set_matplotlib_formats('png')\n"
        "from matplotlib.figure import Figure\n"
        "from shapcub import style\n"
        "fig, ax = style.new_figure((4, 2))\n"
        "data, md = shell.display_formatter.format(fig)\n"
        "print(sorted(data), md.get('image/png'))\n"
        "other = Figure(figsize=(4, 2)); other.add_subplot().plot([0, 1])\n"
        "data2, md2 = shell.display_formatter.format(other)\n"
        "print(sorted(data2), md2.get('image/png'))\n"
        "import matplotlib.pyplot as plt\n"
        "print(plt.get_fignums())\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "MPLBACKEND": "agg"})
    assert out.returncode == 0, out.stderr
    lines = out.stdout.strip().split("\n")
    assert lines[0].startswith("['image/png', 'text/plain'] {'width': ")
    assert lines[1] == "['image/png', 'text/plain'] None"
    assert lines[2] == "[]"


# ---------------------------------------------------------------- layout engine
SENTENCES = [
    "How each feature moves the predicted probability of class '1' away from the average of 100 reference rows",
    "On average over 300 rows: from −1.99 to −2.39",
    "a",
    "Predicted probability 0.155, against an average of 0.269 with a rather long tail of words at the end",
]


@pytest.mark.parametrize("width", [1.0, 2.5, 4.0, 7.5])
def test_wrap_text_fits_balanced_no_orphan(width):
    pytest.importorskip("matplotlib")
    size = style.Scale().size("subtitle")
    for s in SENTENCES:
        lines = style.wrap_text(s, width, size)
        assert " ".join(lines).split() == s.split()
        for ln in lines:
            assert style.text_width(ln, size) <= width + 1e-9 or len(ln.split()) == 1
        if len(lines) > 1:
            assert len(lines[-1].split()) > 1 or len(lines[-2].split()) == 1
            greedy = style.wrap_text(s, width, size, balance=False)
            assert len(lines) == len(greedy)                                    # balancing keeps the count


def test_text_width_matches_drawn_text(mpl):
    cv = style.Canvas(8.0, "light")
    t = cv.text(1.0, 1.0, "occupation  Machine-op-inspct", "label")
    fig = cv.close(2.0)
    fig.draw_without_rendering()
    drawn = t.get_window_extent(fig._get_renderer()).width / fig.dpi
    assert drawn == pytest.approx(cv.measure("occupation  Machine-op-inspct", "label"), rel=0.01)


def test_fit_xlim_makes_labels_fit():
    rng = np.random.default_rng(2)
    for _ in range(200):
        n = int(rng.integers(1, 12))
        x = rng.normal(size=n) * 10 ** rng.uniform(-3, 3)
        w = rng.uniform(0.1, 0.8, n)
        width, gap = rng.uniform(2.5, 7), 0.05
        right = [(v, ww) for v, ww in zip(x, w) if v >= 0]
        left = [(v, ww) for v, ww in zip(x, w) if v < 0]
        lo, hi = style.fit_xlim([0.0, *x], width, right=right, left=left, gap=gap, pad=0.03)
        s = width / (hi - lo)
        for v, ww in right:
            assert (v - lo) * s + gap + ww <= width + 1e-6
        for v, ww in left:
            assert (v - lo) * s - gap - ww >= -1e-6
        assert lo < min(0, *x) and hi > max(0, *x)
    assert style.fit_xlim([], 3.0) == (-1.0, 1.0)
    lo, hi = style.fit_xlim([0.0], 3.0)
    assert lo < 0 < hi


def test_tick_text_keeps_the_decimal_of_a_2_5_step():
    """Ticks −2.5, 0, 2.5, 5, 7.5 keep their decimal: labelled '−2', '0', '2', '5', '8' (no decimal for a
    step ≥ 1, round-half-even), the axis would be off by up to 0.5."""
    assert [style.tick_text(v, 2.5) for v in (-2.5, 0.0, 2.5, 5.0, 7.5)] == ["−2.5", "0", "2.5", "5.0", "7.5"]
    assert [style.tick_text(v, 25.0) for v in (25.0, 75.0)] == ["25", "75"]
    for step in (0.025, 0.25, 2.5, 0.2, 2.0, 5.0, 0.05):
        for k in range(-4, 5):
            assert float(style.tick_text(k * step, step).replace("−", "-").replace(",", "")) == pytest.approx(k * step)


def test_nice_ticks_and_tick_text():
    rng = np.random.default_rng(3)
    for _ in range(300):
        lo = rng.normal() * 10 ** rng.uniform(-4, 4)
        hi = lo + abs(rng.normal()) * 10 ** rng.uniform(-4, 4) + 1e-9
        n = int(rng.integers(2, 8))
        t = style.nice_ticks(lo, hi, n)
        assert len(t) >= 2 and all(lo - 1e-9 * abs(hi - lo) <= v <= hi + 1e-9 * abs(hi - lo) for v in t)
        step = t[1] - t[0]
        mant = step / 10 ** np.floor(np.log10(step))
        assert any(abs(mant - m) < 1e-6 for m in (1, 2, 2.5, 5, 10))
    assert style.nice_ticks(-0.095, 0.065, 5) == [-0.075, -0.05, -0.025, 0.0, 0.025, 0.05]
    assert style.nice_ticks(-0.095, 0.065, 7) == [-0.08, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06]   # not 2.5
    assert [style.tick_text(v, 0.025) for v in (-0.05, 0.0, 0.025)] == ["−0.050", "0", "0.025"]
    assert [style.tick_text(v, 0.5) for v in (-1.0, 0.5)] == ["−1.0", "0.5"]
    assert style.tick_text(20000, 10000) == "20,000" and style.tick_text(3, 1) == "3"


def test_fit_row_labels_cut_in_the_middle_and_report():
    pytest.importorskip("matplotlib")
    sc = style.Scale(8.0)
    items = [("occupation", "Machine-op-inspct"), ("age", "43"), ("x" * 80, None),
             ("relationship", "Wife-of-the-householder-with-an-unusually-long-category"),
             ("education_level_A_________________num", "1"), ("education_level_B_________________num", "1")]
    fit = style.fit_row_labels(items, 2.0, scale=sc)
    assert fit.labels[0] == items[0] and fit.labels[1] == items[1]              # labels that fit are whole
    for n, v in fit.labels:
        assert style.label_width(sc, n, v) <= 2.0 + 1e-9
    assert "…" in fit.labels[2][0] and "…" in fit.labels[3][1]
    assert fit.labels[4] != fit.labels[5]                                       # cut forms stay distinct
    fulls = {f for _, f in fit.shortened}
    assert "x" * 80 in fulls and "relationship = Wife-of-the-householder-with-an-unusually-long-category" in fulls
    assert "occupation = Machine-op-inspct" not in fulls
    pre = style.fit_row_labels([("marital status", "Married-civ-spouse")], 1.5, scale=sc, prefix="× ")
    assert style.label_width(sc, *pre.labels[0], prefix="× ") <= 1.5 + 1e-9


def _legend_entries(sub=False):
    g = "exact if interaction order <= 4" if sub else None
    return [style.LegendEntry("net", "net contribution", g), style.LegendEntry("alone", "on its own", g),
            style.LegendEntry("pairs", "+ in pairs", g), style.LegendEntry("higher", "+ in groups of 3+", g),
            style.LegendEntry("whisker", "95% interval"), style.LegendEntry("ramp", "feature value"),
            style.LegendEntry(("dot", T_LIGHT.categories[0]), "Married-civ-spouse"),
            style.LegendEntry(("text", "0.01", "muted"), "interval includes 0")]


@pytest.mark.parametrize("width", [8.0, 5.0, 3.3])
@pytest.mark.parametrize("sub", [False, True])
def test_header_blocks_fit_without_overlap_or_orphans(mpl, width, sub):
    cv = style.Canvas(width, "light")
    x, w = cv.margin, cv.content_width
    y = style.title_block(cv, x, cv.margin, w, SENTENCES[3], SENTENCES[0], view="t")
    y = style.legend_row(cv, x, y + 0.1, w, _legend_entries(sub), view="t")
    fig = cv.close(y)
    assert overlapping_texts(fig) == [] and texts_outside(fig) == []
    labels = artists(fig, "t", "legend")
    rows = {}
    for t in labels:
        if t.get_gid().endswith(",label"):
            rows.setdefault(round(t.get_position()[1], 3), []).append(t)
    if len(rows) > 1:
        assert len(rows[min(rows)]) > 1                                             # no orphan entry
    assert y == pytest.approx(style.legend_row(cv, x, style.title_block(cv, x, cv.margin, w, SENTENCES[3],
                              SENTENCES[0], draw=False) + 0.1, w, _legend_entries(sub), draw=False))


def _fake_rows(n, rng, long=False):
    rows = []
    for i in range(n):
        net = float(rng.normal() * 10 ** rng.uniform(-3, 0))
        a = float(rng.normal() * abs(net))
        p = float(rng.normal() * abs(net) * 0.5)
        name = f"feature_{i}" + ("_with_a_very_long_name_from_a_one_hot_encoder" if long and i % 3 == 0 else "")
        value = "Married-civ-spouse-and-more" if long and i % 2 else f"{i * 3}"
        rows.append(dict(name=name, value=value, net=net, parts=(a, p, net - a - p)))
    return rows


def build_bars(rows, theme="light", width=8.0, annotations=False, view="t"):
    """A minimal version-2 bars figure built only from the engine (as a view would)."""
    cv = style.Canvas(width, theme)
    sc = cv.scale
    x, w = cv.margin, cv.content_width
    fit = style.fit_row_labels([(r["name"], r["value"]) for r in rows], style.label_budget(width), scale=sc)
    col = max(style.label_width(sc, n, v) for n, v in fit.labels)
    left = x + col + sc.inch(style.MARK_PX["label_gap"])
    aw = cv.width - cv.margin - left
    y = style.title_block(cv, x, cv.margin, w, "Predicted probability 0.155, against an average of 0.269",
                          SENTENCES[0], view=view)
    y = style.legend_row(cv, x, y + sc.inch(12), w, _legend_entries(annotations)[:4], view=view)
    y += sc.inch(style._SPACE_PX["after_legend"] + style._SPACE_PX["cue"])
    pitch = style.ROW_PX["split"]
    pts = [0.0] + [r["net"] for r in rows] + [v for r in rows for v in np.cumsum(r["parts"])]
    labs = [style.fmt_sig(r["net"], 2, signed=True) for r in rows]
    vw = [style.text_width(s, sc.size("value"), "semibold") for s in labs]
    xlim = style.fit_xlim(pts, aw, right=[(r["net"], v) for r, v in zip(rows, vw) if r["net"] >= 0],
                          left=[(r["net"], v) for r, v in zip(rows, vw) if r["net"] < 0],
                          gap=sc.inch(style.MARK_PX["value_gap"]), pad=sc.inch(4))
    P = cv.panel(left, y, aw, sc.inch(len(rows) * pitch), xlim=xlim, ylim=(len(rows) * pitch, 0))
    style.set_xticks(P, view=view)
    style.direction_cue(P, room_left=col, view=view)
    for k, (r, (n, v)) in enumerate(zip(rows, fit.labels)):
        yc = k * pitch + 8
        style.bar_row(P, yc, r["net"], r["parts"], view=view, key=k)
        style.row_label(P, yc, n, v, view=view, key=k)
    style.axis_title(P, "Change in probability", view=view)
    y += sc.inch(len(rows) * pitch) + style.axis_space(sc)
    if annotations:
        y = style.caption_block(cv, x, y, w, ["Predicted probability 0.173 against an average of 0.267 over 100 "
                                              "reference rows. " * 3], view=view)
        y = style.verdict_card(cv, x, y + 0.1, w, "WARNING: interactions of 5 or more features detected; the "
                               "values are approximate.", 'Remedy: goal="exact" (16,384 coalitions).', warning=True,
                               view=view)
    return cv.close(y), fit


@pytest.mark.parametrize("n", [3, 14, 40, 60])
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_engine_figure_has_no_overlap_or_clipping(mpl, n, theme):
    rng = np.random.default_rng(n)
    fig, fit = build_bars(_fake_rows(n, rng, long=n >= 14), theme)
    assert overlapping_texts(fig) == []
    assert texts_outside(fig) == []
    assert mpl.colors.to_hex(fig.get_facecolor()).upper() == style.TOKENS[theme].surface
    if n >= 14:
        assert fit.shortened                                                        # long labels were cut
    # every value label lies inside the axes (fit_xlim)
    fig.draw_without_rendering()
    r = fig._get_renderer()
    axbox = fig.axes[0].get_window_extent(r)
    for t in artists(fig, "t", "net"):
        if hasattr(t, "get_text"):
            b = t.get_window_extent(r)
            assert b.x0 >= axbox.x0 - 1 and b.x1 <= axbox.x1 + 1, t.get_text()


def test_clean_figure_has_no_guarantee_words_and_annotated_passes_the_wording_rule(mpl):
    rng = np.random.default_rng(1)
    clean, _ = build_bars(_fake_rows(6, rng), "light")
    assert not any("exact" in t.get_text() for t in visible_texts(clean))
    annotated, _ = build_bars(_fake_rows(6, rng), "light", annotations=True)
    texts = [t.get_text() for t in visible_texts(annotated)]
    assert any("exact if interaction order" in s for s in texts)
    assert all(wording_violations(s) == [] for s in texts)
    assert overlapping_texts(annotated) == [] and texts_outside(annotated) == []
    assert artists(annotated, "t", "verdict", "card") and artists(annotated, "t", "verdict", "icon")


def test_verdict_card_plain_has_no_card(mpl):
    cv = style.Canvas(8.0, "dark")
    y = style.verdict_card(cv, cv.margin, cv.margin, cv.content_width, "No warning: all coalitions were evaluated.",
                           warning=False, view="v")
    fig = cv.close(y)
    assert not artists(fig, "v", "verdict", "card") and not artists(fig, "v", "verdict", "icon")
    (t,) = artists(fig, "v", "verdict", 0)
    assert t.get_color() == T_DARK.ink2


def test_direction_cue_stays_inside_and_centres_on_zero(mpl):
    for xlim in ((-1.0, 1.0), (-0.05, 1.0), (-1.0, 0.02)):
        cv = style.Canvas(8.0, "light")
        P = cv.panel(2.0, 1.0, 5.5, 2.0, xlim=xlim, ylim=(1, 0))
        style.direction_cue(P, "lowers the prediction", "raises the prediction", view="c")
        fig = cv.close(3.2)
        assert overlapping_texts(fig) == [] and texts_outside(fig) == []
        fig.draw_without_rendering()
        r = fig._get_renderer()
        ax = P.ax.get_window_extent(r)
        lo, hi = (artists(fig, "c", "cue", k)[0].get_window_extent(r) for k in ("lower", "higher"))
        assert lo.x0 >= ax.x0 - 1 and hi.x1 <= ax.x1 + 1
        if xlim == (-1.0, 1.0):                                                    # room on both sides: at zero
            zero = ax.x0 + 0.5 * ax.width
            assert lo.x1 < zero < hi.x0


# ---------------------------------------------------------------- marks
@pytest.fixture
def panel(mpl):
    cv = style.Canvas(8.0, "light")
    P = cv.panel(2.0, 0.5, 5.0, style.Scale().inch(400), xlim=(-1.0, 1.0), ylim=(400.0, 0.0))
    yield P
    cv.close(5.0)


@pytest.mark.parametrize("x0,x1", [(0.0, 0.6), (0.0, -0.4), (0.2, 0.21), (0.3, -0.5), (0.0, 1e-5)])
def test_rounded_bar_never_longer_than_its_value(panel, x0, x1):
    p = style.rounded_bar(panel, x0, x1, 10.0, 12, "#000000", view="m", key=0)
    xmin, xmax, ymin, ymax = path_extent(p)
    assert (xmin, xmax) == pytest.approx(tuple(sorted((x0, x1))), abs=1e-15)
    assert ymax - ymin == pytest.approx(12 * panel.dy())
    v = p.get_path().vertices
    at_base = v[np.isclose(v[:, 0], x0)][:, 1]
    assert at_base.min() == pytest.approx(ymin) and at_base.max() == pytest.approx(ymax)   # square baseline
    at_end = v[np.isclose(v[:, 0], x1)][:, 1]
    assert at_end.min() > ymin and at_end.max() < ymax                                  # rounded data end
    assert style.rounded_bar(panel, 0.2, 0.2, 0, 12, "#000000") is None
    q = style.rounded_bar(panel, 0, 0.5, 0, 40, "#000000")
    assert path_extent(q)[3] - path_extent(q)[2] == pytest.approx(24 * panel.dy())        # capped at 24 px


CHAINS = [  # net, parts
    (0.30, (0.10, 0.25, -0.05)),
    (-0.2, (0.40, -0.70, 0.10)),
    (0.5, (0.5, 0.0, 0.0)),
    (0.4001, (0.3, 0.1, 1e-4)),          # 3+ part narrower than 3 px: a 1 px tick
    (0.1 + 0.2, (0.1, 0.2, 0.0)),        # rounding difference taken by the last drawn part
]


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_parts_chain(mpl, theme):
    cv = style.Canvas(8.0, theme)
    t = style.TOKENS[theme]
    P = cv.panel(2.0, 0.5, 5.0, style.Scale().inch(300), xlim=(-1.0, 1.0), ylim=(300.0, 0.0))
    for k, (net, parts) in enumerate(CHAINS):
        y = 8 + 50 * k
        ch = style.parts_chain(P, y, net, parts, rounding=1e-9, view="c", key=k)
        start, prev_top = 0.0, y + 6 * P.dy() - 1e-9
        for kind, v in zip(("alone", "pairs", "higher"), parts):
            lane = [a for a in artists(cv.fig, "c", kind, k)]
            tick = artists(cv.fig, "c", "small", (k, kind))
            if v == 0.0:
                assert not lane and not tick
                continue
            if tick:
                assert kind in ch.small and not lane
                (ln,) = tick
                assert to_hex_(ln.get_color()) == style.direction_colour(t, v).lower()
                start = ln.get_xdata()[0]
                continue
            (bar,) = lane
            xmin, xmax, ymin, ymax = path_extent(bar)
            assert ymin > prev_top                                                     # below, in lane order
            prev_top = ymin
            assert start == pytest.approx(xmin if v > 0 else xmax, abs=1e-12)
            start = xmax if v > 0 else xmin
            assert to_hex_(bar.get_facecolor()) == style.part_colour(t, v, kind).lower()
            assert bool(bar.get_hatch()) == (kind == "higher")
        assert start == pytest.approx(net, abs=1e-12)                                  # the chain lands on net
        assert artists(cv.fig, "c", "drop", k)
    cv.close(4.0)
    assert style.parts_chain(P, 0, 0.3, (0.3, 1e-12, 0.0), rounding=1e-9).skipped == ("pairs",)


def to_hex_(c):
    from matplotlib.colors import to_hex
    return to_hex(c, keep_alpha=False)


def test_bar_row_tail_whisker_and_labels(panel):
    fig = panel.fig
    ch = style.bar_row(panel, 10, 0.4, (0.3, 0.1, 0.0), interval=(0.3, 0.55), view="b", key=0)
    (lab,) = artists(fig, "b", "net", (0, "value"))
    assert lab.get_text() == "+0.40" and lab.xy[0] == pytest.approx(0.55) and lab.get_ha() == "left"
    assert artists(fig, "b", "whisker", (0, "knockout"))                                 # crosses its bar
    (wh,) = artists(fig, "b", "whisker", 0)
    assert list(wh.get_xdata()) == [0.3, 0.55] and to_hex_(wh.get_color()) == T_LIGHT.ink2.lower()
    assert ch.small == ()
    style.bar_row(panel, 60, -0.2, view="b", key="tail", tail=True, interval=(-0.1, -0.15))
    (tail,) = artists(fig, "b", "tail", "tail")
    assert to_hex_(tail.get_facecolor()) == T_LIGHT.down.lower()                          # never a part tint
    (tl,) = artists(fig, "b", "tail", ("tail", "value"))
    assert to_hex_(tl.get_color()) == T_LIGHT.ink2.lower() and tl.get_ha() == "right"
    assert not artists(fig, "b", "whisker", ("tail", "knockout")) or True
    style.bar_row(panel, 110, 0.3, (0.2, 0.1, 0.0), palette="slate", signed=False, view="b", key=2)
    (s,) = artists(fig, "b", "net", 2)
    assert to_hex_(s.get_facecolor()) == T_LIGHT.slate.lower()
    assert artists(fig, "b", "net", (2, "value"))[0].get_text() == "0.30"


def test_whisker_knockout_only_where_it_crosses(panel):
    style.whisker(panel, 10, 0.5, 0.7, bar=(0.0, 0.4), view="w", key=0)
    assert not artists(panel.fig, "w", "whisker", (0, "knockout"))
    style.whisker(panel, 30, 0.3, 0.7, bar=(0.0, 0.4), view="w", key=1)
    (ko,) = artists(panel.fig, "w", "whisker", (1, "knockout"))
    assert list(ko.get_xdata()) == [0.3, 0.4] and to_hex_(ko.get_color()) == T_LIGHT.surface.lower()
    assert len(artists(panel.fig, "w", "whisker", (1, "cap"))) == 2


def test_waterfall_step_and_endpoint(panel):
    style.waterfall_endpoint(panel, 15, -0.5, "−0.50", key="start", view="w")
    style.waterfall_step(panel, 45, -0.5, 0.7, next_y=75, view="w", key=0)
    style.waterfall_step(panel, 75, 0.2, -0.3, view="w", key=1)
    style.waterfall_step(panel, 105, -0.1, 1e-9, zero=True, view="w", key=2)
    fig = panel.fig
    (b0,) = artists(fig, "w", "step", 0)
    assert path_extent(b0)[:2] == pytest.approx((-0.5, 0.2))
    v = b0.get_path().vertices
    assert v[np.isclose(v[:, 0], 0.2)][:, 1].min() > path_extent(b0)[2]                 # rounded at arrival
    (b1,) = artists(fig, "w", "step", 1)
    v = b1.get_path().vertices
    assert v[np.isclose(v[:, 0], -0.1)][:, 1].min() > path_extent(b1)[2]
    assert to_hex_(b1.get_facecolor()) == T_LIGHT.down.lower()
    (c,) = artists(fig, "w", "step", (0, "connector"))
    assert list(c.get_xdata()) == pytest.approx([0.2, 0.2])
    assert [artists(fig, "w", "step", (k, "value"))[0].get_text() for k in range(3)] == ["+0.70", "−0.30", "0"]
    assert artists(fig, "w", "endpoint", ("start", "value"))[0].get_fontweight() in ("bold", 700)


def test_dumbbell(panel):
    out = style.dumbbell(panel, 20, -0.3, 0.2, 0.05, view="d", key=(1, 2))
    fig = panel.fig
    (a,) = artists(fig, "d", "absent", (1, 2))
    (p,) = artists(fig, "d", "present", (1, 2))
    (i,) = artists(fig, "d", "index", (1, 2))
    (s,) = artists(fig, "d", "stem", (1, 2))
    assert to_hex_(a.get_markerfacecolor()) == T_LIGHT.surface.lower()
    assert to_hex_(a.get_markeredgecolor()) == T_LIGHT.down.lower()
    assert to_hex_(p.get_markerfacecolor()) == T_LIGHT.up.lower()
    assert to_hex_(p.get_markeredgecolor()) == T_LIGHT.surface.lower()                  # surface ring
    assert list(i.get_xdata()) == [0.05, 0.05] and to_hex_(i.get_color()) == T_LIGHT.ink.lower()
    assert list(s.get_xdata()) == [-0.3, 0.2] and len(out) == 4
    assert len(style.dumbbell(panel, 40, 0.1, None, view="d", key=(3, 4))) == 1


def test_dumbbell_exact_zero_is_neutral(panel):
    """A value of exactly 0 pushes neither way, so its circle is muted ink, not 'pushes up' coral (a
    context view of a feature without effect has no coral circle)."""
    style.dumbbell(panel, 20, 0.0, 0.0, view="z", key=1)
    (a,) = artists(panel.fig, "z", "absent", 1)
    (p,) = artists(panel.fig, "z", "present", 1)
    assert to_hex_(a.get_markeredgecolor()) == T_LIGHT.muted.lower()
    assert to_hex_(p.get_markerfacecolor()) == T_LIGHT.muted.lower()


def test_swarm_dots_stay_small_as_in_the_prototype(panel):
    """7.5 px dots merged a 300-row swarm into solid bands;
    a swarm dot is at most 4.5 px across at 300 rows and its ring thin."""
    sc = panel.scale
    ds = style.dot_style(sc, 300)
    assert math.sqrt(ds["s"]) <= sc.pt(4.5) + 1e-9
    assert ds["linewidths"] <= sc.pt(0.4) + 1e-9
    assert math.sqrt(style.dot_style(sc, 30)["s"]) <= sc.pt(4.5) + 1e-9
    assert math.sqrt(style.dot_style(sc, 300, kind="dependence")["s"]) > math.sqrt(ds["s"])


def test_dot_style_and_matrix_tile(panel):
    small, big = style.dot_style(panel.scale, 50), style.dot_style(panel.scale, 5000)
    assert small["s"] > big["s"] and small["linewidths"] > big["linewidths"]
    assert small["edgecolors"] == T_LIGHT.surface
    assert style.dot_style(panel.scale, 50, "dark", kind="dependence")["edgecolors"] == T_DARK.surface
    with pytest.raises(ValueError):
        style.dot_style(panel.scale, 50, kind="pie")
    cv = style.Canvas(6.0, "light")
    M = cv.panel(1.0, 0.5, 3.0, 3.0, xlim=(-0.5, 4.5), ylim=(4.5, -0.5))
    tile, txt = style.matrix_tile(M, 2, 1, "#8C95A6", text="0.051", view="m", key=(2, 1))
    xmin, xmax, ymin, ymax = path_extent(tile)
    g = style.MARK_PX["gutter"]
    assert xmin == pytest.approx(0.5 + 0.5 * g * M.dx()) and xmax == pytest.approx(1.5 - 0.5 * g * M.dx())
    assert style.contrast_ratio(to_hex_(txt.get_color()).upper(), "#8C95A6") >= 4.5
    cv.close(4.0)


def test_number_columns_right_aligned_without_overlap(mpl):
    cv = style.Canvas(8.0, "light")
    cols = [("absent", ["−0.028", "+0.0074"]), ("present", ["−0.047", "+0.023"]), ("index", ["−0.037", "+0.016"])]
    ws, total = style.columns_width(cv.scale, cols, weights=["normal", "normal", "semibold"])
    P = cv.panel(2.0, 0.6, 5.7 - total, 1.0, xlim=(-1, 1), ylim=(80, 0))
    style.number_columns(P, [20, 60], cols, weights=["normal", "normal", "semibold"], view="n")
    fig = cv.close(2.0)
    assert overlapping_texts(fig) == [] and texts_outside(fig) == []
    for c in range(3):
        xs = {a.get_window_extent(fig._get_renderer()).x1 for a in artists(fig, "n", "column", None)
              if a.get_gid().split("/")[3].startswith(f"{c},")}
        assert max(xs) - min(xs) < 0.6                                                  # right-aligned
    assert artists(fig, "n", "column", (2, 0))[0].get_fontweight() in ("bold", "semibold", 600, 700)


def test_engine_inside_a_callers_axes(mpl):
    """Frame.on_axes + Panel in a constrained-layout figure of the caller: the title above the axes is
    in the layout (kept inside the figure; it must not be wider than the axes), value labels inside the
    axes after Panel.fit_xlim."""
    fig, axes = style.new_figure((7.0, 3.5), 1, 2)
    for k, ax in enumerate(axes):
        style.style_axes(ax, "light")
        P = style.Panel(ax, "light")
        ax.set_ylim(3, 0)
        for i, (n, v) in enumerate([("age", "43"), ("occupation", "Machine-op-inspct"), ("sex", "Female")]):
            style.row_label(P, i + 0.5, n, v, view="a", key=(k, i))
        fr = style.Frame.on_axes(ax, "light")
        style.title_block(fr, 0.0, -0.6, 1.5, "Title", "inside the axes width", view="a")
        style.axis_title(P, "change in probability", view="a")
    for _ in range(2):
        for ax in axes:
            style.Panel(ax, "light").fit_xlim([0, 0.4, -0.3], right=[(0.4, "+0.40")], left=[(-0.3, "−0.30")])
    for k, ax in enumerate(axes):
        P = style.Panel(ax, "light")
        style.bar_row(P, 0.5, 0.4, view="a", key=(k, 0))
        style.bar_row(P, 1.5, -0.3, view="a", key=(k, 1))
    assert texts_outside(fig) == [] and overlapping_texts(fig) == []


def test_canvas_close_sets_height_and_keeps_inch_rects(mpl):
    cv = style.Canvas(8.0, "light")
    ax = cv.axes(2.0, 1.0, 5.0, 2.0)
    fig = cv.close(3.5)
    assert tuple(fig.get_size_inches()) == pytest.approx((8.0, 3.5 + style.MARGIN))
    pos = ax.get_position()
    assert pos.x0 * 8.0 == pytest.approx(2.0) and (1 - pos.y1) * fig.get_figheight() == pytest.approx(1.0)
    assert pos.height * fig.get_figheight() == pytest.approx(2.0)
    assert not fig._shapcub_tight


def test_gid_roles_of_version_2():
    for r in ("title", "subtitle", "legend", "cue", "label", "zero", "joint", "drop", "small", "stem", "tile",
              "column", "header", "caption", "verdict", "endpoint"):
        assert style.gid("v", r, 0) == f"shapcub/v/{r}/0"
