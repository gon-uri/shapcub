"""Tests of shapcub.notes: the printed notes of a figure, composed from the echo, the guarantee
labels, the verdict and the short texts; about 18 lines of at most 100 columns; the wording rule."""
from __future__ import annotations

import subprocess
import sys
import warnings

import numpy as np
import pytest

import shapcub
from shapcub import notes
from shapcub._common import wording_violations

LOCAL_VIEWS = ["plot", "bars", "waterfall", "ledger", "context"]
GLOBAL_VIEWS = ["summary", "importance", "beeswarm", "average_waterfall", "compare", "group_difference",
                "interactions", "dependence"]
MAX_LINES = notes.NOTES_MAX_LINES + 2          # "about 18"


def _f_high(Z):                                  # an interaction of 6 features: the hybrid rule warns
    return Z[:, 0] * Z[:, 1] * Z[:, 2] * Z[:, 3] * Z[:, 4] * Z[:, 5] + Z[:, 6]


def _f_low(Z):
    return 2 * Z[:, 0] + Z[:, 1] * Z[:, 2]


@pytest.fixture(scope="module")
def cases():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 24))
    Y = rng.normal(size=(60, 5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warned = shapcub.explain(_f_high, X[0], X[1:21])
        quiet = shapcub.explain(_f_low, Y[0], Y[1:41])
        set_warned = shapcub.Explainer(_f_high, X[1:21], verbose=False)(X[41:46])
        set_quiet = shapcub.Explainer(_f_low, Y[1:41], verbose=False)(Y[41:60])
    assert warned.verdict.status != "no_warning" and quiet.verdict.status == "no_warning"
    return {"warned": warned, "quiet": quiet, "set_warned": set_warned, "set_quiet": set_quiet}


def _check(text: str) -> None:
    lines = text.split("\n")
    assert len(lines) <= MAX_LINES, text
    assert max(len(ln) for ln in lines) <= notes.NOTES_WIDTH, text
    assert wording_violations(text) == [], wording_violations(text)


@pytest.mark.parametrize("which", ["warned", "quiet"])
@pytest.mark.parametrize("view", LOCAL_VIEWS)
def test_local_notes_content_and_limits(cases, which, view):
    e = cases[which]
    text = notes.local_notes(e, view)
    _check(text)
    flat = " ".join(text.split())
    assert flat.startswith(f"shapcub · {view}: ")
    assert " ".join(e.text().split()) in flat                          # the 60-word text
    assert " ".join(e.verdict.headline.split()) in flat
    assert ("Remedy" in flat) == (which == "warned")                   # the remedy only when it warns
    assert "Guaranteed: " in flat and "Reference: " in flat and "Computed: " in flat
    for label in {e.guarantees[k] for k in notes._VIEW_FIELDS[view] if k in e.guarantees}:
        assert label in flat


@pytest.mark.parametrize("which", ["set_warned", "set_quiet"])
@pytest.mark.parametrize("view", GLOBAL_VIEWS)
def test_global_notes_content_and_limits(cases, which, view):
    es = cases[which]
    text = notes.global_notes(es, view)
    _check(text)
    flat = " ".join(text.split())
    assert " ".join(es.text().split()) in flat                         # the 80-word text
    assert " ".join(es.verdict.headline.split()) in flat
    assert "explained: " in flat


def test_truncated_labels_and_undrawn_parts_are_listed_and_folded(cases):
    e = cases["warned"]
    short = [("occupation_o…ong_name = Mach…", "occupation_of_the_person_long_name = Machine-op-inspct")]
    text = notes.local_notes(e, "bars", truncated=short, undrawn=[("age", "higher", 1e-4), ("sex", "pairs")])
    _check(text)
    flat = " ".join(text.split())
    assert "Shortened labels, in full: occupation_of_the_person_long_name = Machine-op-inspct" in flat
    assert "Too small to draw" in flat and "age + in groups of 3+ +0.00010" in flat and "sex + in pairs" in flat
    many = [(f"f{i}…x = 1", f"f{i}_a_long_feature_name_number_{i} = 1") for i in range(40)]
    text = notes.local_notes(e, "plot", truncated=many, undrawn=[(f"x{i}", "alone") for i in range(30)])
    flat = " ".join(text.split())
    # the full form of every shortened label stays (never "; and k more"), even past the line budget;
    # the undrawn parts are folded with the count of the rest
    assert all(full in flat for _, full in many)
    assert "and 2" in flat.split("Too small to draw")[1] and max(map(len, text.split("\n"))) <= notes.NOTES_WIDTH
    assert wording_violations(text) == []


def test_notes_budget_drops_general_sentences_first_and_keeps_labels(cases):
    """The budget is about 18 lines; when something must go, the closing hint and
    the later view sentences go first, the full labels never."""
    e = cases["warned"]
    assert notes.NOTES_MAX_LINES == 18
    short = [(f"f{i}…", f"feature_{i}_with_a_long_name_that_the_figure_had_to_shorten = level {i}") for i in range(6)]
    extras = [f"View sentence number {k} about this figure." for k in range(8)]
    text = notes.local_notes(e, "plot", truncated=short, extras=extras)
    flat = " ".join(text.split())
    assert all(full in flat for _, full in short)
    assert "View sentence number 0" in flat and "View sentence number 1" in flat     # the first two stay
    assert "View sentence number 7" not in flat and "Draw these notes" not in flat
    assert " ".join(e.verdict.headline.split()) in flat and "Guaranteed: " in flat
    # without the lists the general sentences fit: the view's sentences and the text all stay
    text = notes.local_notes(cases["quiet"], "bars", extras=extras[:2])
    flat = " ".join(text.split())
    assert "View sentence number 1" in flat and " ".join(cases["quiet"].text().split()) in flat
    _check(text)
    a_very_long_label = "x" * 150 + " = 1"
    text = notes.local_notes(e, "bars", truncated=[("x…", a_very_long_label)])
    assert max(map(len, text.split("\n"))) <= notes.NOTES_WIDTH and text.count("x") >= 150


def test_shows_override_and_unknown_view(cases):
    text = notes.local_notes(cases["quiet"], "my_view", shows="a custom picture")
    assert text.startswith("shapcub · my_view: a custom picture.")
    with pytest.raises(ValueError, match="shows="):
        notes.local_notes(cases["quiet"], "my_view")
    with pytest.raises(ValueError):
        notes.global_notes(cases["set_quiet"], "pie")


def test_no_causal_words_in_the_composed_parts(cases):
    for view, words in notes.VIEW_WORDS.items():
        assert wording_violations(words, text=True) == [], view
    text = notes.local_notes(cases["quiet"], "bars")
    first = text.split("\n")[0]
    assert wording_violations(first, text=True) == []


def test_emit_attaches_and_prints_once(capsys):
    class Fig:            # any object that takes attributes (a matplotlib Figure in the views)
        pass

    fig = Fig()
    assert notes.emit(fig, "line one\nline two", notes=True) is fig
    assert fig.notes == "line one\nline two"
    notes.emit(fig, "line one\nline two", notes=True)
    assert capsys.readouterr().out == "line one\nline two\n"            # printed once
    other = Fig()
    notes.emit(other, "quiet", notes=False)
    assert other.notes == "quiet" and capsys.readouterr().out == ""


def test_emit_on_a_matplotlib_figure(capsys):
    pytest.importorskip("matplotlib")
    from shapcub import style
    fig, _ = style.new_figure((3, 2))
    notes.emit(fig, "notes text", notes=True)
    assert fig.notes == "notes text" and capsys.readouterr().out == "notes text\n"


def test_import_is_lazy():
    code = "import sys, shapcub.notes; print(sorted(k for k in ('matplotlib', 'pandas') if k in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_a_label_shortened_in_several_rows_is_named_once_and_never_hides_another(cases):
    """A feature shortened in its bar row and again in pair rows was listed
    once per row, so the fold hid the other shortened label behind 'and 7 more'."""
    e = cases["warned"]
    a = "relationship = Wife-of-the-householder-with-an-unusually-long-category"
    b = "occupation_of_the_person_as_recorded_in_the_census_long_name = Adm-clerical"
    short = [("relationship = Wife…category", a), ("occupation_of…name = Adm-clerical", b)] + \
            [("relationship = Wife-of…", a)] * 6 + [("occupation…", b)] * 3
    text = notes.local_notes(e, "plot", truncated=short)
    flat = " ".join(text.split())
    assert flat.count(a) == 1 and flat.count(b) == 1 and " more." not in flat
