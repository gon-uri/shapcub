"""Regression tests of media explanations: the plan of an image or text explanation counts the
separate repeat call and uses player wording; the tabular views reused for media name the reference as
'every <player> absent' (never 'the reference row'); model calls made later with the kept game (triples,
pair cards) are added to expl.n_model_calls. Toy game only: no download, no network."""
from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

from shapcub import api, evaluation, planning
from shapcub._types import MediaInfo

TEXT = "the film was not bad at all"
SPANS = np.array([m.span() for m in re.finditer(r"\w+", TEXT)])
LABELS = tuple(TEXT[a:b] for a, b in SPANS)


def _render(c):
    return " ".join(TEXT[a:b] for (a, b), on in zip(SPANS, c) if on)


def _model(texts):
    out = []
    for t in texts:
        w = t.split()
        out.append(-1.0 * ("bad" in w) + 2.0 * ("not" in w and "bad" in w)
                   + 1.5 * ("not" in w and "bad" in w and "all" in w))
    return np.array(out)


def _explain(**kw):
    media = MediaInfo(modality="text", input=TEXT, players=SPANS, player_labels=LABELS, player_kind="word",
                      player_params={"unit": "word"}, removal="delete", removal_params={},
                      output="score of a toy model", output_params={"kind": "game"}, render=_render)
    game = evaluation.RenderedGame(_render, _model, batch_size=16)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return api._explain_media_game(game, len(LABELS), names=[f"{w} ({i + 1})" for i, w in enumerate(LABELS)],
                                       media=media, model_name="toy", feature_values=LABELS, **kw)


def test_plan_of_media_counts_the_separate_repeat_call():
    e = _explain()
    assert planning._repeat_predictions(e.plan) == 1
    text = " ".join(str(e.plan).split())
    assert "128 predictions, +1 prediction for the repeatability check in a separate call" in text
    # the echo counts it once, with the same words as the plan
    first = " ".join(repr(e).split("\n")[1].split()) if repr(e).startswith("Explanation") else ""
    echo = " ".join(str(e).split())
    assert echo.count("+1 prediction for the repeatability check (in a separate call)") == 1, first


def test_plan_of_media_uses_player_wording():
    text = str(_explain().plan)
    assert text.startswith("shapcub plan · 7 players · one input")
    assert "background values" not in text and "feature" not in text


def test_tabular_plan_wording_unchanged():
    text = str(planning.choose(7, background_rows=1, max_predictions=20_000))
    assert "7 features · background of 1 row" in text and "replaced by background values" in text


@pytest.mark.parametrize("view", ["bars", "waterfall", "ledger", "context"])
def test_reused_views_name_the_media_reference(view):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    e = _explain()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = getattr(e.plot, view)(notes=False)
    words = " ".join(t.get_text() for t in fig.findobj(mpl.text.Text))
    plt.close(fig)
    assert "reference row" not in words and "reference average" not in words
    assert "feature" not in words
    assert "every word absent" in words


def test_kept_game_calls_are_counted():
    e = _explain(method="hybrid")
    calls = e.n_model_calls
    t = e.triple("not (4)", "bad (5)", "all (7)")
    assert (t.absent, t.present) == (1.5, 1.5)
    assert e.n_model_calls == calls + 1                 # one RenderedGame batch of the missing coalition(s)
    assert f"in {calls + 1} model calls" in " ".join(str(e).split())
    e.triple("not (4)", "bad (5)", "all (7)")            # stored now: no new call
    assert e.n_model_calls == calls + 1


@pytest.mark.parametrize("view", ["bars", "waterfall", "ledger", "context"])
def test_notes_of_reused_views_use_player_words(view, capsys):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    e = _explain()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = getattr(e.plot, view)(max_display=3) if view in ("bars", "waterfall") else getattr(e.plot, view)()
    words = " ".join(t.get_text() for t in fig.findobj(mpl.text.Text))
    plt.close(fig)
    out = capsys.readouterr().out
    first = out.splitlines()[0]
    assert "feature" not in first and "reference average" not in first, first
    if view in ("bars", "waterfall"):
        assert "4 other words" in words and "other features" not in words


def test_logit_output_is_called_logit():
    img = np.random.default_rng(0).random((24, 32, 3))
    from shapcub import image
    P = image.players(img, method="grid", k=(2, 2))

    def model(b):
        m = b[:, :, 16:].mean(axis=(1, 2, 3))
        return np.stack([m, -m, 0 * m], 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = image.explain(model, img, P, removal="grey", output="logit")
    echo = str(e)
    assert "logit of class '0'" in echo and "margin" not in echo and "raw score" not in e.text()
