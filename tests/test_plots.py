"""Tests of shapcub.plots: local views read by artist ids, never by pixels
; layout checked on text extents (no clipped, no overlapping text)."""
from __future__ import annotations

import dataclasses
import io
from pathlib import Path

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import _factory as F  # noqa: E402
from _artists import artists, hex_colour, overlapping_texts, path_extent, text_boxes, texts_outside  # noqa: E402
from shapcub import games, notes as N, plots, style  # noqa: E402
from shapcub._common import fmt_levels, fmt_sig, wording_violations  # noqa: E402
from shapcub._types import Explanation  # noqa: E402

DATA = Path(__file__).parent / "data"
NAMES = ["age", "capital gain", "capital loss", "hours per week", "sampling weight", "work class", "education",
         "marital status", "occupation", "relationship", "race", "sex", "native country", "education (years)"]
DISPLAY = ["39", "0", "0", "40", "77516", "State-gov", "Bachelors", "Never-married", "Adm-clerical",
           "Not-in-family", "White", "Female", "United-States", "13"]
SESSION3_KW = dict(seed=0, names=NAMES, output_kind="probability", background_rows=20,
                   output_name="predict_proba[:, 1] (class '>50K')")
TOL = 1e-12
VIEWS = {"bars": plots.bars, "waterfall": plots.waterfall, "ledger": plots.ledger, "context": plots.context}
ALL = {**VIEWS, "plot": plots.plot}
LIGHT, DARK = style.TOKENS["light"], style.TOKENS["dark"]


@pytest.fixture(scope="module")
def worked() -> Explanation:
    t = np.load(DATA / "worked_example_table.npy")
    return F.make_explanation(games.TableGame(t), 14, "hybrid", **SESSION3_KW)


@pytest.fixture(scope="module")
def worked_display(worked) -> Explanation:
    return dataclasses.replace(worked, display_values=DISPLAY)


@pytest.fixture(autouse=True)
def _no_pyplot_figures():
    plt.close("all")
    yield
    assert plt.get_fignums() == []   # show=False never registers a figure with pyplot


def kadd(n: int, order: int, seed: int) -> games.DividendGame:
    return games.random_k_additive(n, order, n_terms=30, seed=seed)


def texts(fig) -> list[Text]:
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def strings(fig) -> list[str]:
    return [t.get_text() for t in texts(fig)]


def joined(fig) -> str:
    return " ".join(" ".join(strings(fig)).split())


def notes_of(fig) -> str:
    return " ".join(fig.notes.split())


def clean(fig) -> list:
    """Overlapping texts and texts outside the figure (both must be empty)."""
    return overlapping_texts(fig) + [(s, "outside") for s in texts_outside(fig)]


def wide(n: int, seed: int = 0) -> Explanation:
    """An n-feature explanation by hand (brute force is out of reach for large n): parts satisfy the
    split identity, pair tables symmetric with zero diagonal and the row-sum identity."""
    base = F.make_explanation(kadd(8, 3, 1), 8, "hybrid")
    rng = np.random.default_rng(seed)
    a, p, h = rng.normal(size=n), rng.normal(size=n), 0.3 * rng.normal(size=n)
    sym = lambda m: (m + m.T) * (1 - np.eye(n)) / 2  # noqa: E731
    I = sym(rng.normal(size=(n, n)))
    names = [f"feature_{i:03d}_with_a_long_name" for i in range(n)]
    v = a + p + h
    return dataclasses.replace(
        base, feature_names=names, feature_values=np.full(n, None, dtype=object), values=v, raw_values=v,
        alone=a, pairs_part=p, higher_part=h, full_context=a + I.sum(axis=1), pair_absent=sym(rng.normal(size=(n, n))),
        pair_present=sym(rng.normal(size=(n, n))), pair_index=I, pair_index_raw={}, levels={},
        prediction=float(base.baseline + v.sum()), plan=dataclasses.replace(base.plan, n=n))


def additive(n: int = 8, zero: int | None = None) -> Explanation:
    """A purely additive game: pairs and 3+ parts and every pair number are at the rounding level."""
    coef = list(np.linspace(-1.0, 1.3, n))
    if zero is not None:
        coef[zero] = 0.0
    g = games.DividendGame(n, [(i,) for i in range(n)], coef)
    return F.make_explanation(g, n, "hybrid", names=NAMES[:n], background_rows=100)


def with_pairs(e: Explanation, k: int) -> Explanation:
    """The explanation as a sampling plan of k pairs would report it (the factory's se is kept)."""
    return dataclasses.replace(e, plan=dataclasses.replace(e.plan, params={**e.plan.params, "n_pairs": k}))


def panels(fig) -> list:
    return [a for a in fig.axes if a.get_xticks().size]


def label_names(fig, view: str) -> list[str]:
    """Row label names of a view, top-down (the value texts excluded)."""
    out = []
    for a in artists(fig, view, "label"):
        key = a.get_gid().split("/", 3)[3]
        if key.endswith(",value"):
            continue
        out.append((a.xy[1] if isinstance(a.xycoords, tuple) else a.xycoords.xy[1], a.get_text()))
    return [s for _, s in sorted(out)]


# ------------------------------------------------------------------ common contract
@pytest.mark.parametrize("view", sorted(ALL))
def test_every_view_returns_a_clean_figure_outside_pyplot(worked, view, capsys):
    fig = ALL[view](worked)
    assert isinstance(fig, Figure) and fig.dpi == style.FIGURE_DPI
    assert artists(fig, "ledger" if view == "ledger" else ("bars" if view == "plot" else view))
    words = joined(fig)
    vn, v0 = fmt_levels([worked.prediction, worked.baseline])
    assert view == "ledger" or vn in words                         # the title states the result
    assert view in ("ledger", "context") or v0 in words
    assert "20 reference rows" in words                            # the subtitle names the reference size
    # clean by default: no guarantee words, no verdict, no caption in the figure ...
    assert "exact" not in words and worked.verdict.headline not in words and worked.text() not in words
    # ... they are in the notes, printed once
    out = capsys.readouterr().out
    assert out.strip() == fig.notes.strip()
    assert worked.verdict.headline in notes_of(fig) and "Guaranteed:" in fig.notes
    assert len(fig.notes.splitlines()) <= N.NOTES_MAX_LINES + 2
    assert clean(fig) == []


@pytest.mark.parametrize("view", sorted(ALL))
def test_notes_false_prints_nothing_and_notes_are_kept(worked, view, capsys):
    fig = ALL[view](worked, notes=False)
    assert capsys.readouterr().out == ""
    assert fig.notes.startswith(f"shapcub · {view}:")


@pytest.mark.parametrize("view", sorted(VIEWS))
def test_ax_and_xlim(worked, view):
    fig = Figure()
    ax = fig.subplots()
    out = VIEWS[view](worked, ax=ax, xlim=(-0.5, 0.75), notes=False)
    assert out is fig and ax.get_xlim() == (-0.5, 0.75)
    assert artists(fig, view)
    assert fig.notes


def test_text_argument_is_removed(worked):
    with pytest.raises(TypeError, match="annotations="):
        plots.plot(worked, text=False)
    with pytest.raises(TypeError, match="annotations="):
        worked.plot(text=True)


def test_every_panel_states_its_unit_and_the_scale_is_in_the_header(worked):
    fig = plots.plot(worked, notes=False)
    axis = [a.get_text() for a in artists(fig, "bars", "axis_title") + artists(fig, "ledger", "axis_title")]
    assert axis == ["Change in probability", "Pair effect on the probability"]
    sub = " ".join(a.get_text() for a in artists(fig, "plot", "subtitle"))
    assert worked.output_label in sub and "away from the average of 20 reference rows" in sub
    one = dataclasses.replace(worked, background_rows=1)
    words = joined(plots.bars(one, notes=False))
    assert "away from the reference row" in words and "for the reference row" in words
    wf = plots.waterfall(worked, notes=False)
    (ax_title,) = artists(wf, "waterfall", "axis_title")
    assert ax_title.get_text() == "Predicted probability of class '>50K'"


# ------------------------------------------------------------------ bars
def test_bars_net_and_chain_equal_the_fields(worked):
    fig = plots.bars(worked, max_display=10, notes=False)
    order = np.argsort(-np.abs(worked.values), kind="stable")
    level = 100 * worked.roundoff_floor
    for i in order[:10]:
        i = int(i)
        (net,) = artists(fig, "bars", "net", i)
        x0, x1, _, _ = path_extent(net)
        v = worked.values[i]
        assert abs(min(x0, x1) - min(0.0, v)) <= TOL and abs(max(x0, x1) - max(0.0, v)) <= TOL   # 0 to the value
        start = 0.0
        parts = [worked.alone[i], worked.pairs_part[i], worked.higher_part[i]]
        drawn = [k for k, p in enumerate(parts) if abs(p) > level]
        for k, (role, p) in enumerate(zip(("alone", "pairs", "higher"), parts)):
            if k not in drawn:
                continue
            end = v if k == drawn[-1] else start + p
            lane = artists(fig, "bars", role, i) or artists(fig, "bars", "small", (i, role))
            assert len(lane) == 1
            if lane[0] in artists(fig, "bars", role, i):
                a0, a1, _, _ = path_extent(lane[0])
                assert abs(min(a0, a1) - min(start, end)) <= 1e-9 and abs(max(a0, a1) - max(start, end)) <= 1e-9
            start = end
        assert abs(start - v) <= 1e-9                                       # chain end = net end
        (value,) = artists(fig, "bars", "net", (i, "value"))
        assert value.get_text() == fmt_sig(v, 2, signed=True)
    rest = order[10:]
    (tail,) = artists(fig, "bars", "tail", "tail")
    x0, x1, _, _ = path_extent(tail)
    assert abs((x1 if abs(x1) > abs(x0) else x0) - worked.values[rest].sum()) <= TOL
    assert label_names(fig, "bars")[:10] == [NAMES[i] for i in order[:10]]
    assert label_names(fig, "bars")[-1] == "4 other features"


def test_lanes_are_beneath_the_net_bar_and_coloured_by_their_own_direction(worked):
    fig = plots.bars(worked, notes=False)
    order = np.argsort(-np.abs(worked.values), kind="stable")[:10]
    seen_opposite = False
    for i in (int(k) for k in order):
        (net,) = artists(fig, "bars", "net", i)
        assert hex_colour(net.get_facecolor()).upper() == style.direction_colour(LIGHT, worked.values[i])
        ny = path_extent(net)[2:]
        prev = max(ny)
        for role, p, share in zip(("alone", "pairs", "higher"),
                                  (worked.alone[i], worked.pairs_part[i], worked.higher_part[i]), LIGHT.tints):
            for lane in artists(fig, "bars", role, i):
                y0, y1 = path_extent(lane)[2:]
                assert min(y0, y1) > prev - 1e-9                   # beneath the previous lane (y downwards)
                prev = max(y0, y1)
                want = style.part_colour(LIGHT, p if role != "higher" else
                                         worked.values[i] - worked.alone[i] - worked.pairs_part[i], role)
                assert hex_colour(lane.get_facecolor()).upper() == want
                seen_opposite |= (p > 0) != (worked.values[i] > 0)
                if role == "higher":
                    assert lane.get_hatch() == style.HATCH
    assert seen_opposite                                           # the worked example has a part pushing back


def test_tail_row_is_a_net_bar_with_a_muted_label(worked):
    fig = plots.bars(worked, notes=False)
    (tail,) = artists(fig, "bars", "tail", "tail")
    assert hex_colour(tail.get_facecolor()).upper() == style.direction_colour(LIGHT, worked.values[
        np.argsort(-np.abs(worked.values), kind="stable")[10:]].sum())
    assert not tail.get_hatch()
    (lab,) = artists(fig, "bars", "label", "tail")
    assert lab.get_text() == "4 other features" and hex_colour(lab.get_color()).upper() == LIGHT.ink2


def test_parts_too_small_are_ticks_and_listed_in_the_notes(worked):
    e = dataclasses.replace(worked)
    hp = np.array(worked.higher_part, dtype=float)
    al = np.array(worked.alone, dtype=float)
    i = int(np.argsort(-np.abs(worked.values), kind="stable")[0])
    hp[i] = 1e-4 * abs(worked.values[i])            # far below 3 px, above the rounding level
    al[i] = worked.values[i] - worked.pairs_part[i] - hp[i]
    e = dataclasses.replace(worked, alone=al, higher_part=hp)
    fig = plots.bars(e, notes=False)
    (tick,) = artists(fig, "bars", "small", (i, "higher"))
    assert isinstance(tick, Line2D) and np.allclose(tick.get_xdata(), worked.values[i])
    assert hex_colour(tick.get_color()).upper() == style.direction_colour(LIGHT, hp[i])
    assert not artists(fig, "bars", "higher", i)
    assert "Too small to draw" in fig.notes and NAMES[i] in fig.notes and fmt_sig(hp[i], 2, signed=True) in fig.notes


def test_bars_tail_flag_goes_to_the_notes():
    e = wide(30, 3)
    order = np.argsort(-np.abs(e.values), kind="stable")
    v = e.values.copy()
    v[order[10:]] = 0.9 * abs(v[order[9]])          # each below the smallest shown, their sum above it
    big = dataclasses.replace(e, values=v, prediction=float(e.baseline + v.sum()))
    for fig in (plots.bars(big, notes=False), plots.waterfall(big, notes=False), plots.plot(big, notes=False)):
        assert "each of them alone is smaller" in notes_of(fig)
        assert "each of them alone is smaller" not in joined(fig)
    fig = plots.bars(F.make_explanation(kadd(14, 2, 2), 14, "hybrid"), max_display=13, notes=False)
    assert not artists(fig, "bars", "tail") and len(label_names(fig, "bars")) == 14


@pytest.mark.parametrize("pairs, mult", [(30, 2.0), (12, 2.201)])
def test_bars_without_split_and_whiskers(pairs, mult):
    """Whiskers are ±t·se with t of sampling._whisker_multiplier, not a fixed 2."""
    g = kadd(8, 2, 1)
    perm = with_pairs(F.make_explanation(g, 8, "permutation"), pairs)
    perm = dataclasses.replace(perm, standard_error=0.1 * np.abs(perm.values) + 0.05)
    fig = plots.bars(perm, notes=False)
    assert not artists(fig, "bars", "alone")
    for i in range(8):
        (w,) = artists(fig, "bars", "whisker", i)
        lo, hi = sorted(w.get_xdata())
        assert abs(lo - (perm.values[i] - mult * perm.standard_error[i])) <= TOL
        assert abs(hi - (perm.values[i] + mult * perm.standard_error[i])) <= TOL
        assert artists(fig, "bars", "whisker", (i, "knockout"))      # knocked out of its bar
    assert f"±{mult:.3g} estimated standard errors" in strings(fig)
    assert clean(fig) == []
    hyb = F.make_explanation(g, 8, "hybrid")
    fig = plots.bars(hyb, split=False, notes=False)
    assert not artists(fig, "bars", "alone") and len(artists(fig, "bars", "net")) == 8 + 8   # bars and values
    assert not artists(plots.bars(F.make_explanation(g, 8, "hermite(1,1)"), notes=False), "bars", "pairs")


def test_bars_with_a_standard_error_that_cannot_be_estimated():
    g = kadd(8, 2, 1)
    base = F.make_explanation(g, 8, "permutation")
    nan = dataclasses.replace(with_pairs(base, 6), standard_error=np.full(8, np.nan))
    for fig in (plots.bars(nan, notes=False), plots.plot(nan, notes=False)):
        assert artists(fig, "bars", "whisker") == []
        assert all("standard errors" not in s for s in strings(fig))
        assert "with 6 sample pairs the sampling error cannot be estimated" in notes_of(fig)
        lo, hi = panels(fig)[0].get_xlim()
        assert np.isfinite(lo) and np.isfinite(hi)
        assert clean(fig) == []
    se = np.abs(base.values) * 0.1 + 0.01
    se[3] = np.nan
    fig = plots.bars(dataclasses.replace(with_pairs(base, 30), standard_error=se), notes=False)
    assert artists(fig, "bars", "whisker", 3) == [] and len(artists(fig, "bars", "whisker", None)) > 7
    assert "cannot be estimated" not in fig.notes


def test_labels_name_value_in_two_inks_and_groups(worked_display):
    fig = plots.bars(worked_display, notes=False)
    (name,) = artists(fig, "bars", "label", 11)
    (value,) = artists(fig, "bars", "label", (11, "value"))
    assert name.get_text() == "sex" and value.get_text().strip() == "Female"
    assert hex_colour(name.get_color()).upper() == LIGHT.ink and hex_colour(value.get_color()).upper() == LIGHT.muted
    grp = dataclasses.replace(worked_display, groups={"relationship": ["a", "b", "c"]})
    fig = plots.bars(grp, notes=False)
    assert "(3 columns)" in [a.get_text().strip() for a in artists(fig, "bars", "label", (9, "value"))]


def test_long_labels_are_cut_in_the_middle_and_given_whole_in_the_notes(worked_display):
    longn = list(NAMES)
    longn[8] = "occupation_of_the_person_as_recorded_in_the_census_long_name"
    disp = list(DISPLAY)
    disp[9] = "Wife-of-the-householder-with-an-unusually-long-category"
    e = dataclasses.replace(worked_display, feature_names=longn, display_values=disp)
    for fn in (plots.bars, plots.plot, plots.context, plots.waterfall, plots.ledger):
        fig = fn(e, notes=False)
        assert clean(fig) == []
        assert any("…" in s for s in strings(fig))
        flat = fig.notes.replace("\n  ", " ").replace("\n", " ")
        assert "Shortened labels" in flat
        # full labels in the notes, unless notes.py folded the list to its line budget ('and k more')
        assert ("Wife-of-the-householder-with-an-unusually-long-category" in flat
                or "occupation_of_the_person_as_recorded_in_the_census_long_name" in flat)
        assert fig.get_figwidth() <= style.MAX_WIDTH


# ------------------------------------------------------------------ rounding level
def test_rounding_level_values_print_zero_and_are_not_drawn():
    e = additive(8, zero=3)
    level = 100 * e.roundoff_floor
    assert np.all(np.abs(e.pairs_part) < level) and np.all(np.abs(e.higher_part) < level)
    fig = plots.bars(e, notes=False)
    assert not artists(fig, "bars", "pairs") and not artists(fig, "bars", "higher")
    assert not artists(fig, "bars", "small")
    assert len(artists(fig, "bars", "alone")) == 7                    # the zero-valued feature has no lane
    (txt,) = artists(fig, "bars", "net", (3, "value"))
    assert txt.get_text() == "0"
    assert all("e-1" not in s for s in strings(fig))
    wf = plots.waterfall(e, notes=False)
    k = label_names(wf, "waterfall").index(NAMES[3]) - 1
    assert artists(wf, "waterfall", "step", (k, "value"))[0].get_text() == "0"
    v = e.values.copy()
    v[3] = 50 * e.roundoff_floor
    assert artists(plots.bars(dataclasses.replace(e, values=v), notes=False), "bars", "net",
                   (3, "value"))[0].get_text() == "0"
    v[3] = 1e4 * e.roundoff_floor
    assert artists(plots.bars(dataclasses.replace(e, values=v), notes=False), "bars", "net",
                   (3, "value"))[0].get_text() != "0"


def test_pairs_at_rounding_level_drop_the_pair_panel_and_say_so_in_the_notes():
    e = additive(8)
    big = float(np.abs(e.pair_index).max())
    line = f"No pair interaction above rounding level (largest |index| {fmt_sig(big, 2)})"
    fig = plots.plot(e, notes=False)
    assert len(panels(fig)) == 1 and not artists(fig, "ledger")
    assert line in fig.notes.replace("\n  ", " ") and line not in joined(fig)
    full = plots.plot(F.make_explanation(kadd(8, 3, 2), 8, "hybrid"), notes=False)
    assert fig.get_size_inches()[1] < full.get_size_inches()[1]
    led = plots.ledger(e, notes=False)
    (msg,) = artists(led, "ledger", "index", "none")
    assert msg.get_text() == line and not artists(led, "ledger", "present")
    w = F.make_explanation(kadd(8, 2, 3), 8, "hybrid")
    pa = w.pair_absent.copy()
    i, j = np.unravel_index(np.argmax(np.abs(w.pair_index)), w.pair_index.shape)
    pa[i, j] = pa[j, i] = 3e-16
    fig = plots.ledger(dataclasses.replace(w, pair_absent=pa), notes=False)
    assert artists(fig, "ledger", "absent", (min(i, j), max(i, j), "value"))[0].get_text() == "0"


def test_methods_without_pair_tables_say_so_in_the_notes():
    e = F.make_explanation(kadd(8, 3, 2), 8, "hermite(1,1)", names=NAMES[:8])
    fig = plots.plot(e, notes=False)
    assert len(panels(fig)) == 1 and "no pair tables" in notes_of(fig) and "pair" not in joined(fig).lower()


# ------------------------------------------------------------------ waterfall
def test_waterfall_is_top_down_and_sums_to_the_difference(worked):
    fig = plots.waterfall(worked, max_display=10, notes=False)
    order = np.argsort(-np.abs(worked.values), kind="stable")
    steps = [artists(fig, "waterfall", "step", k)[0] for k in range(11)]
    total = float(worked.baseline)
    ys = []
    for k, s in enumerate(steps):
        x0, x1, y0, y1 = path_extent(s)
        step = worked.values[order[k]] if k < 10 else worked.values[order[10:]].sum()
        assert abs(min(x0, x1) - min(total, total + step)) <= 1e-9
        assert abs(max(x0, x1) - max(total, total + step)) <= 1e-9
        total += step
        ys.append(y0)
    assert ys == sorted(ys)                                            # top-down
    assert abs(total - worked.prediction) <= 1e-9
    names = label_names(fig, "waterfall")
    assert names[0] == "reference average" and names[-1] == "prediction" and names[-2] == "4 other features"
    vn, v0 = fmt_levels([worked.prediction, worked.baseline])
    assert artists(fig, "waterfall", "endpoint", ("start", "value"))[0].get_text() == v0
    assert artists(fig, "waterfall", "endpoint", ("end", "value"))[0].get_text() == vn
    for key in ("start", "end"):
        lab = artists(fig, "waterfall", "label", key)[0]
        assert lab.get_fontweight() in ("bold", 700)
    raw = dataclasses.replace(worked, values=worked.raw_values, provenance={**worked.provenance, "adjust": False})
    fig = plots.waterfall(raw, max_display=10, notes=False)
    gap = artists(fig, "waterfall", "step", 11)[0]
    assert label_names(fig, "waterfall")[-2] == "unexplained gap (raw rule)"
    x0, x1, _, _ = path_extent(gap)
    assert abs(abs(x1 - x0) - abs(worked.efficiency_gap)) <= 1e-12


def test_waterfall_steps_are_rounded_at_the_arrival_end(worked):
    fig = plots.waterfall(worked, notes=False)
    for k in range(10):
        (s,) = artists(fig, "waterfall", "step", k)
        v = s.get_path().vertices
        codes = s.get_path().codes
        x0, x1, _, _ = path_extent(s)
        start = v[0, 0]                                  # the path starts at the square departure end
        curve_x = v[codes == 4][:, 0]
        arrival = x1 if abs(start - x0) < abs(start - x1) else x0
        assert len(curve_x) and np.all(np.abs(curve_x - arrival) < np.abs(curve_x - start))


# ------------------------------------------------------------------ ledger
def test_ledger_numbers_and_order(worked):
    fig = plots.ledger(worked, top=8, share=0.9, notes=False)
    iu, ju = np.triu_indices(14, 1)
    idx = worked.pair_index[iu, ju]
    order = np.argsort(-np.abs(idx), kind="stable")
    cum = np.cumsum(np.abs(idx[order]))
    k = min(8, int(np.searchsorted(cum, 0.9 * cum[-1]) + 1))
    shown = [(int(iu[o]), int(ju[o])) for o in order[:k]]
    keys = [tuple(int(x) for x in a.get_gid().split("/")[3].split(",")) for a in artists(fig, "ledger", "index")
            if a.get_gid().count(",") == 1]
    assert keys == shown
    rights = {}
    for i, j in shown:
        for role, table in (("absent", worked.pair_absent), ("present", worked.pair_present),
                            ("index", worked.pair_index)):
            (txt,) = artists(fig, "ledger", role, (i, j, "value"))
            assert txt.get_text() == fmt_sig(table[i, j], 2, signed=True) and txt.get_ha() == "right"
            fig.draw_without_rendering()
            rights.setdefault(role, set()).add(round(txt.get_window_extent(fig._get_renderer()).x1, 3))
            (end,) = artists(fig, "ledger", role, (i, j)) if role != "index" else [None]
            if end is not None:
                assert end.get_xdata()[0] == table[i, j]
                col = end.get_markeredgecolor() if role == "absent" else end.get_markerfacecolor()
                assert hex_colour(col).upper() == style.direction_colour(LIGHT, table[i, j])
        assert artists(fig, "ledger", "index", (i, j, "value"))[0].get_fontweight() not in ("normal", 400)
    assert all(len(v) == 1 for v in rights.values())                    # right-aligned columns
    assert [a.get_text() for a in artists(fig, "ledger", "header")] == ["absent", "present", "index"]
    names = [a.get_text() for a in artists(fig, "ledger", "label", (*shown[0], 0)) +
             artists(fig, "ledger", "label", (*shown[0], 1))]
    assert names == ["relationship", "× sex"]
    rest = idx[order[k:]]
    (others,) = artists(fig, "ledger", "index", "others")
    assert others.get_text() == fmt_sig(rest.sum(), 2, signed=True)
    assert f"{len(rest)} other pairs: sum {fmt_sig(rest.sum(), 2, signed=True)}" in notes_of(fig)
    assert "Strongest pair interaction: relationship × sex" in joined(fig)


def test_ledger_needs_pairs_and_share_rule():
    g = kadd(7, 2, 4)
    with pytest.raises(ValueError, match="coalitions of size n-2"):
        plots.ledger(F.make_explanation(g, 7, "hermite(1,1)"))
    e = F.make_explanation(g, 7, "enumeration")
    fig = plots.ledger(e, top=50, share=0.5, notes=False)
    idx = np.abs(e.pair_index[np.triu_indices(7, 1)])
    s = np.sort(idx)[::-1]
    k = int(np.searchsorted(np.cumsum(s), 0.5 * s.sum()) + 1)
    assert len(artists(fig, "ledger", "index")) - len(artists(fig, "ledger", "index", "others")) == 2 * k


# ------------------------------------------------------------------ context and fallback
def test_context_points_in_direction_colours(worked):
    fig = plots.context(worked, max_display=5, notes=False)
    score = np.abs(worked.interaction_total) + np.abs(worked.alone)
    rows = np.argsort(-score, kind="stable")[:5]
    for i in rows:
        (o,) = artists(fig, "context", "absent", int(i))
        (f,) = artists(fig, "context", "present", int(i))
        assert o.get_xdata()[0] == worked.alone[i] and f.get_xdata()[0] == worked.full_context[i]
        assert hex_colour(o.get_markeredgecolor()).upper() == style.direction_colour(LIGHT, worked.alone[i])
        assert hex_colour(f.get_markerfacecolor()).upper() == style.direction_colour(LIGHT, worked.full_context[i])
        assert o.get_zorder() > f.get_zorder()                     # both visible where they coincide
    assert label_names(fig, "context") == [NAMES[i] for i in rows]
    heads = [a.get_text() for a in artists(fig, "context", "header")]
    assert heads == ["on its own", "in context"]


def test_fallback_composite_draws_context_then_bars():
    e = dataclasses.replace(F.make_explanation(games.threshold_game(14, 10), 14, "hybrid", names=NAMES),
                            display_values=DISPLAY)
    assert e.verdict.status == "fallback"
    fig = plots.plot(e, notes=False)
    top, bottom = panels(fig)
    assert all(a.axes is top for a in artists(fig, "context") if getattr(a, "axes", None) in (top, bottom))
    assert all(a.axes is bottom for a in artists(fig, "bars", "net"))
    assert top.get_position().y0 > bottom.get_position().y0
    assert e.verdict.headline in notes_of(fig) and e.verdict.headline not in joined(fig)
    ann = plots.plot(e, notes=False, annotations=True)
    assert e.verdict.headline in joined(ann) and artists(ann, "plot", "verdict", "icon")
    for f in (fig, ann, plots.bars(e, notes=False), plots.context(e, notes=False)):
        assert clean(f) == []


# ------------------------------------------------------------------ composite
def _px(ax, x):
    return ax.transData.transform((x, 0))[0]


def _same_scale(a, b) -> bool:
    return (abs(_px(a, 0) - _px(b, 0)) < 0.01
            and abs((_px(a, 0.1) - _px(a, 0)) - (_px(b, 0.1) - _px(b, 0))) < 0.01)


def _pair_game(pair: float) -> games.DividendGame:
    """Contributions of about 10, 6, -4, 2 and one pair dividend of size `pair` (pair panel extent)."""
    return dividend(5, {(0,): 10.0, (1,): 6.0, (2,): -4.0, (3,): 2.0, (4,): 1.0, (0, 1): pair})


def dividend(n, terms):
    return games.DividendGame(n, list(terms), list(terms.values()))


def _sections_of(e) -> list:
    """The two sections of plots.plot's default composite (bars, then the largest pairs)."""
    return [plots._bars_section(e, 10, True, False), plots._pairs_section(e, 8, 0.9, False)]


def test_composite_panels_share_the_x_scale_only_for_comparable_extents(worked_display):
    """The bars and the pair panel share one x scale only when the pair panel's
    data extent is 0.5 to 1.5 times the bars'; otherwise each panel gets its own scale and ticks."""
    fig = plots.plot(worked_display, notes=False)
    a, b = panels(fig)
    fig.canvas.draw()
    shared = plots._scale_groups(_sections_of(worked_display)) == [0, 0]
    assert _same_scale(a, b) == shared
    assert all(x.axes is b for x in artists(fig, "ledger", "present"))
    assert clean(fig) == []
    for pair, want in ((14.0, True), (0.6, False), (600.0, False)):
        e = F.make_explanation(_pair_game(pair), 5, "hybrid")
        groups = plots._scale_groups(_sections_of(e))
        ext = [plots._data_extent(s) for s in _sections_of(e)]
        assert (groups == [0, 0]) == want == (0.5 <= ext[1] / ext[0] <= 1.5), (pair, ext)
        fig = plots.plot(e, notes=False)
        a, b = panels(fig)
        fig.canvas.draw()
        assert _same_scale(a, b) == want, pair
        for ax in (a, b):                       # each panel its own round ticks, at least 3 of them
            lo, hi = sorted(ax.get_xlim())
            assert len([t for t in ax.get_xticks() if lo <= t <= hi]) >= 3
        if not want:                           # the smaller panel's data fill a good part of its axes
            for ax, sec in zip((a, b), _sections_of(e)):
                lo, hi = sorted(ax.get_xlim())
                assert plots._data_extent(sec) / (hi - lo) > 0.3
        assert clean(fig) == []
        fig = Figure(figsize=(8, 9), layout="constrained")
        a, b = fig.subplots(2, 1)
        plots.plot(e, ax=[a, b], notes=False)
        fig.canvas.draw()
        assert _same_scale(a, b) == want and clean(fig) == []


def test_composite_reads_top_down_and_annotations_add_the_text_and_verdict(worked):
    fig = plots.plot(worked, annotations=True, notes=False)
    r = fig.canvas.get_renderer() if hasattr(fig.canvas, "get_renderer") else None
    boxes = dict((t.get_gid(), b) for t, b in text_boxes(fig) if t.get_gid())
    title = boxes["shapcub/plot/title/0"].y0
    legend = boxes["shapcub/bars/legend/0,label"].y0
    sub = boxes["shapcub/bars/legend/0,sub"].y0
    heading = boxes["shapcub/ledger/section/0"].y0
    caption = boxes["shapcub/plot/caption/0,0"].y0
    verdict = boxes["shapcub/plot/verdict/0"].y0
    assert title > legend > sub > heading > caption > verdict
    assert worked.text() in " ".join(" ".join(a.get_text() for a in artists(fig, "plot", "caption")).split())
    subs = [a.get_text() for a in artists(fig, "bars", "legend") if a.get_gid().endswith(",sub")]
    # drawn with the mathematical sign (display only); the library's labels stay ASCII
    assert subs[:3] == [style.display_text(worked.guarantees[k]) for k in ("values", "alone", "pairs_part")]
    assert any("≤" in s for s in subs) and not any("<=" in s for s in strings(fig))
    assert "<=" in worked.guarantees["values"] and "≤" not in repr(worked) + str(worked.guarantees)
    assert r is None or clean(fig) == []
    assert clean(fig) == []


def test_clean_legend_reads_net_equals_the_parts(worked):
    fig = plots.bars(worked, notes=False)
    labels = [a.get_text() for a in artists(fig, "bars", "legend") if a.get_gid().endswith(",label")]
    assert labels == ["net contribution =", "on its own", "+ in pairs", "+ in groups of 3+"]
    glyphs = artists(fig, "bars", "legend", (0, "glyph")) + artists(fig, "bars", "legend", (1, "glyph"))
    heights = [g.get_height() for g in glyphs]
    assert heights[0] > 2 * heights[-1]                               # the thick swatch is the net bar
    assert not [a for a in artists(fig, "bars", "legend") if a.get_gid().endswith(",sub")]


def test_composite_ax_sequence_and_keywords(worked):
    fig = Figure(figsize=(9, 11), layout="constrained")
    axes = fig.subplots(2, 1)
    assert plots.plot(worked, ax=axes, notes=False) is fig
    shared = plots._scale_groups(_sections_of(worked)) == [0, 0]
    assert (axes[0].get_xlim() == axes[1].get_xlim()) == shared
    with pytest.raises(ValueError, match="2 panel"):
        plots.plot(worked, notes=False, ax=[axes[0]])
    with pytest.raises(TypeError, match="max_display"):
        plots.plot(worked, notes=False, max_displays=5)
    with pytest.raises(TypeError, match="accepted"):
        plots.plot(worked, notes=False, colour="x")
    fig = plots.plot(worked, notes=False, max_display=5, top=3, xlim=(-1, 1))
    a, b = panels(fig)
    ends = [x for x in artists(fig, "ledger", "present") if not x.get_gid().endswith(",value")]
    assert a.get_xlim()[0] == -1 and len(ends) == 3


@pytest.mark.parametrize("n", [1, 2, 3, 101])
def test_sizes_n(n):
    if n == 101:
        e = wide(101)
    elif n == 1:
        e = F.make_explanation(lambda c: 2.0 * np.asarray(c, float)[:, 0], 1, "trivial")
    else:
        e = F.make_explanation(kadd(n, n, 2), n, "hybrid")
    fig = plots.plot(e, notes=False)
    rows = len(artists(fig, "bars", "net")) // 2 + len(artists(fig, "bars", "tail")) // 2
    assert rows == (11 if n == 101 else n)
    assert clean(fig) == []
    for view in ("bars", "waterfall", "context"):
        f = VIEWS[view](e, notes=False)
        assert isinstance(f, Figure) and clean(f) == []
    if n >= 2:
        assert clean(plots.ledger(e, notes=False)) == []
    else:
        with pytest.raises(ValueError):
            plots.ledger(e)


# ------------------------------------------------------------------ layout: no clipped or overlapping text
@pytest.mark.parametrize("method", ["hybrid", "permutation", "hermite(1,1)", "enumeration"])
def test_every_view_keeps_its_text_inside_and_apart(method):
    n = 14 if method != "enumeration" else 10
    e = F.make_explanation(kadd(n, 4, 2), n, method, names=NAMES[:n], background_rows=100)
    e = dataclasses.replace(e, display_values=DISPLAY[:n])
    for ann in (False, True):
        figs = [plots.bars(e, notes=False, annotations=ann), plots.waterfall(e, notes=False, annotations=ann),
                plots.context(e, notes=False, annotations=ann), plots.plot(e, notes=False, annotations=ann)]
        if e.pair_index is not None:
            figs.append(plots.ledger(e, notes=False, annotations=ann))
        for fig in figs:
            assert clean(fig) == []


@pytest.mark.parametrize("n", [40, 60])
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_no_text_collides_at_many_features(n, theme):
    e = wide(n, 4)
    for ann in (False, True):
        for fn in ALL.values():
            assert clean(fn(e, notes=False, theme=theme, annotations=ann)) == []


@pytest.mark.parametrize("view", sorted(VIEWS))
@pytest.mark.parametrize("dpi", [100, 200])
def test_caller_axes_keep_text_inside_and_apart(worked_display, view, dpi):
    fig = Figure(figsize=(8, 6), layout="constrained", dpi=dpi)
    ax = fig.subplots()
    VIEWS[view](worked_display, ax=ax, notes=False)
    assert clean(fig) == []
    title = artists(fig, "plot", "title")
    assert title and all(t.axes is ax for t in title)


def test_caller_axes_composite_with_annotations(worked_display):
    fig = Figure(figsize=(9, 12), layout="constrained")
    axs = fig.subplots(2, 1, height_ratios=[3, 2])
    plots.plot(worked_display, ax=axs, notes=False, annotations=True)
    assert artists(fig, "plot", "caption") and artists(fig, "plot", "verdict")
    assert clean(fig) == []


def test_dark_theme_uses_the_dark_tokens(worked):
    fig = plots.plot(worked, theme="dark", notes=False)
    assert hex_colour(fig.get_facecolor()).upper() == DARK.surface
    (title,) = artists(fig, "plot", "title", 0)
    assert hex_colour(title.get_color()).upper() == DARK.ink
    (net,) = artists(fig, "bars", "net", 11)
    assert hex_colour(net.get_facecolor()).upper() == style.direction_colour(DARK, worked.values[11])
    (h,) = artists(fig, "bars", "higher", 11)
    assert hex_colour(h.get_hatchcolor()).upper() == style.direction_colour(
        DARK, worked.values[11] - worked.alone[11] - worked.pairs_part[11])


# ------------------------------------------------------------------ accessor, wording, guarantees
def test_accessor(worked):
    acc = worked.plot
    assert isinstance(acc, plots.LocalPlots)
    r = repr(acc)
    for name in ("expl.plot()", ".bars()", ".waterfall()", ".ledger()", ".context()", "annotations=True"):
        assert name in r
    for view in VIEWS:
        assert isinstance(getattr(acc, view)(notes=False, annotations=True), Figure)
    assert isinstance(acc(notes=False), Figure)


@pytest.mark.parametrize("method", ["hybrid", "hermite(2,2)", "hermite(1,1)", "enumeration", "permutation"])
def test_wording_rule_on_every_figure_string_and_note(method):
    for g in (kadd(8, 3, 2), kadd(8, 7, 3)):
        e = F.make_explanation(g, 8, method)
        for ann in (False, True):
            figs = [plots.plot(e, notes=False, annotations=ann), plots.bars(e, notes=False, annotations=ann),
                    plots.waterfall(e, notes=False, annotations=ann), plots.context(e, notes=False, annotations=ann)]
            if e.pair_index is not None:
                figs.append(plots.ledger(e, notes=False, annotations=ann))
            for fig in figs:
                for s in [joined(fig), fig.notes]:            # wrapped lines are joined first
                    assert wording_violations(s) == [], s
                if not ann:
                    assert "exact" not in joined(fig)
        assert wording_violations(repr(e.plot)) == []


def test_legends_take_their_guarantee_words_from_the_explanation(worked):
    """Demoted labels (output not repeatable): the annotated legends follow; nothing says 'exact'."""
    g = {k: "not repeatable: no guarantee" for k in worked.guarantees}
    e = dataclasses.replace(worked, guarantees=g)
    for fn in (plots.bars, plots.context, plots.ledger, plots.plot):
        fig = fn(e, notes=False, annotations=True)
        subs = [a.get_text() for v in ("bars", "context", "ledger") for a in artists(fig, v, "legend")
                if a.get_gid().endswith(",sub")]
        assert subs and all(s.startswith("not repeatable") for s in subs)
        drawn = [a.get_text() for a in texts(fig) if not any(r in (a.get_gid() or "") for r in ("/caption/", "/verdict/"))]
        assert all("exact" not in s for s in drawn), drawn
        assert clean(fig) == []


def test_lambda_model_titles_read_model_output():
    """A lambda model's titles read 'model output', never '<lambda> −5 · …'."""
    import warnings
    import shapcub
    rng = np.random.default_rng(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = shapcub.explain(lambda Z: Z[:, 0] * Z[:, 1] + Z[:, 2], rng.normal(size=3), rng.normal(size=(20, 3)))
    for fig in (e.plot(notes=False), e.plot.bars(notes=False), e.plot.waterfall(notes=False),
                e.plot.ledger(notes=False), e.plot.context(notes=False)):
        words = [t.get_text() for t in fig.findobj(Text)]
        assert not any("lambda" in w for w in words), [w for w in words if "lambda" in w]
        assert any("model output" in w for w in words)


def test_savefig_runs_at_200_dpi(worked):
    buf = io.BytesIO()
    fig = plots.plot(worked, notes=False)
    fig.savefig(buf, format="png")
    data = buf.getvalue()
    assert data[:4] == b"\x89PNG"
    w = int.from_bytes(data[16:20], "big")
    assert abs(w - fig.get_figwidth() * style.FIGURE_DPI) <= 2


def test_titles_and_endpoints_print_the_levels_alike(worked):
    vn, v0 = fmt_levels([worked.prediction, worked.baseline])
    for name, fn in ALL.items():
        assert name == "ledger" or vn in joined(fn(worked, notes=False))
    fig = plots.waterfall(worked, notes=False)
    assert f"From the average {v0} to this prediction, {vn}" in joined(fig)


def test_caller_axes_too_short_for_the_lanes_draw_plain_bars_and_say_so(worked_display):
    fig = Figure(figsize=(8, 3.2), layout="constrained")
    ax = fig.subplots()
    plots.bars(worked_display, ax=ax, notes=False)
    assert not artists(fig, "bars", "alone") and artists(fig, "bars", "net")
    assert "parts are not drawn" in notes_of(fig)
    assert clean(fig) == []
    tall = Figure(figsize=(8, 9), layout="constrained")
    plots.bars(worked_display, ax=tall.subplots(), notes=False)
    assert artists(tall, "bars", "alone")
