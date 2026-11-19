"""Regression tests of the global views and text (plots_global, plots_pairs,
text_global), on sets built through the public API: y = x1·x2 + x3 + 0.3·x4 (+ categoricals), exact
by enumeration, so that the truth is known (x1 and x2 act only in their pair, x3 only on its own)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
pd = pytest.importorskip("pandas")
from matplotlib.figure import Figure  # noqa: E402

import shapcub  # noqa: E402
from shapcub import reductions as R  # noqa: E402
from shapcub import style  # noqa: E402
from _artists import artists, overlapping_texts, texts_outside  # noqa: E402
from test_plots_global import laid_out, text_collisions, texts  # noqa: E402

CATS = {"c1": ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta"],
        "c2": ["north", "south", "east", "west", "centre", "far-away-region"]}


def _frame(rng, N):
    X = pd.DataFrame({f"x{k}": rng.normal(size=N) for k in range(1, 5)})
    for c, levels in CATS.items():
        X[c] = pd.Categorical(rng.choice(levels, size=N), categories=levels)
    return X


def _model(df):
    a = df[["x1", "x2", "x3", "x4"]].to_numpy(np.float64)
    c1 = df["c1"].cat.codes.to_numpy(np.float64)
    c2 = df["c2"].cat.codes.to_numpy(np.float64)
    return a[:, 0] * a[:, 1] + a[:, 2] + 0.3 * a[:, 3] + 0.2 * c1 - 0.1 * c2


@pytest.fixture(scope="module")
def es():
    rng = np.random.default_rng(7)
    X = _frame(rng, 140)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return shapcub.Explainer(_model, X.iloc[:20])(X.iloc[20:], progress=False)


def test_ground_truth_reads_from_the_reductions(es):
    """The constructed truth: x1, x2 in pairs only, x3 on its own only; the matrix singles out (x1, x2)."""
    imp = R.importance(es)
    i1, i2, i3 = (es.feature_names.index(f) for f in ("x1", "x2", "x3"))
    for i in (i1, i2):
        assert imp.pairs[i] > 0.5 * imp.reliance[i] and imp.pairs[i] > 1.5 * abs(imp.alone[i])
    assert abs(imp.alone[i3] - imp.reliance[i3]) < 1e-9 and abs(imp.pairs[i3]) < 1e-9
    im = R.interaction_matrix(es, top=1)
    assert set(im.top_pairs[0]) == {i1, i2}
    assert R.dependence_partner(es, i1)[0] == i2


def test_pair_panel_draws_round_off_as_zero(es):
    """x3 interacts with nothing: its pair column is round-off (1e-16). Every point is drawn at 0, not
    autoscaled into what would look like a signal, and the notes say so (remarks are printed as notes,
    not drawn)."""
    fig = es.plot.dependence("x3", show_pair=True, notes=False)
    pts = [a for a in artists(fig, "dependence", "index") if hasattr(a, "get_offsets")]
    assert pts and all(np.all(p.get_offsets()[:, 1] == 0.0) for p in pts)
    lo, hi = fig.axes[1].get_ylim()
    assert lo < 0 < hi and hi - lo > 1e-3            # not an axis autoscaled to round-off
    assert "at the rounding level in every row: drawn as 0" in " ".join(fig.notes.split())
    # a real pair keeps its values
    fig = es.plot.dependence("x1", show_pair=True, notes=False)
    (sc,) = [a for a in artists(fig, "dependence", "index") if hasattr(a, "get_offsets") and "other" not in a.get_gid()]
    assert np.abs(sc.get_offsets()[:, 1]).max() > 0.1


@pytest.mark.parametrize("feature", [0, 4])
def test_dependence_ylabels_stay_in_their_panels(es, feature):
    """The main y-label (3 lines at 3.4 in) stays clear of the pair panel's label and of the top
    strip, and a 60-character name does not run out of the figure (names are cut to 30)."""
    import dataclasses
    long = ["household income of the person last year", "number_of_dependents_in_the_household_at_survey_time",
            "x3", "x4", "occupation group of the main earner", "c2"]
    es2 = dataclasses.replace(es, feature_names=long,
                              categories={long[4]: es.categories["c1"], "c2": es.categories["c2"]})
    for show_pair in (False, True):
        fig = es2.plot.dependence(feature, show_pair=show_pair, highlight=0, notes=False)
        assert overlapping_texts(fig) == [] and texts_outside(fig) == []


def test_matrix_labels_and_keys_do_not_touch(es):
    """kind='both' with few features: the scale keys share the legend row and each matrix has its
    own heading and labels, so the signed panel's key does not run into the magnitude key."""
    for kind in ("both", "abs", "signed"):
        fig = es.plot.interactions(kind=kind, notes=False)
        assert overlapping_texts(fig) == [] and texts_outside(fig) == []


def test_summary_top_swarm_is_inside_the_axes(es):
    """With the split rows the top limit cut the first swarm: the panel keeps room above the first row."""
    fig = es.plot(notes=False)
    ax_b = fig.axes[1]
    top = min(ax_b.get_ylim())
    for sc in artists(fig, "beeswarm", "point"):
        if hasattr(sc, "get_offsets") and len(sc.get_offsets()):
            assert sc.get_offsets()[:, 1].min() >= top


def test_caller_axes_fonts_and_keys(es):
    """On a caller's axes the tick labels take the style's sizes and the category keys of neighbouring rows
    do not overlap (at 0.2 in per row, two-line keys included)."""
    from _artists import overlapping_texts, texts_outside
    fig = Figure(figsize=(12, 4.5), layout="constrained")
    axs = fig.subplots(1, 2)
    es.plot(ax=axs, notes=False)
    laid_out(fig)
    sc = style.Scale.of(fig)
    for a in axs:
        assert all(t.get_fontsize() == pytest.approx(sc.size("tick")) for t in a.get_xticklabels())
    keys = [a for a in artists(fig, "beeswarm", "key") if hasattr(a, "get_text")]
    assert keys
    assert overlapping_texts(fig) == [] and texts_outside(fig) == []


def test_rest_row_numbers_never_print_equal(es):
    """'largest 0.17, all below 0.17' read as a contradiction: more digits when they print alike."""
    import dataclasses
    imp = R.importance(es)
    i1, i4 = es.feature_names.index("x1"), es.feature_names.index("x4")
    V = np.asarray(es.values, dtype=np.float64).copy()
    V[:, i4] *= 0.999 * imp.reliance[i1] / imp.reliance[i4]          # x4 just below x1: both print 0.31
    es2 = dataclasses.replace(es, values=V)
    order = [int(i) for i in R.importance(es2).order]
    k = order.index(i1) + 1
    assert order[k] == i4
    fig = es2.plot.importance(max_display=k, split=False)
    (t,) = artists(fig, "importance", "tail", "rest")
    nums = t.get_text().split("largest ")[1].split(", all below ")
    assert nums[0] != nums[1] and float(nums[0]) < float(nums[1])


def test_global_text_mentions_the_tie_cut_by_the_list(es):
    """The list of G2 stops at x3 and c1, and c1 is tied with x2 (the next feature): the tie sentence
    names the pair that the cut-off splits, instead of only ties inside the list."""
    imp = R.importance(es)
    order = [int(i) for i in imp.order]
    names = [es.feature_names[i] for i in order]
    t = es.text(max_words=200)
    listed = t.split("(reliance): ")[1].split(", together")[0]
    assert f"{names[1]} " in listed and f"(tied with {names[2]})" in listed
    assert bool(imp.tied_with_next[order[1]]) and not bool(imp.tied_with_next[order[0]])
    assert "Tied features cannot be ranked apart" in t
