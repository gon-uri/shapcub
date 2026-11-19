"""Regression tests of images and text against known truth.

* a model whose score depends on the other images of its batch (batch statistics, as a network left in
  training mode with batch normalisation) is caught by the repeatability check of explain_image;
* the remedy of an image or text explanation names options that explain_image / explain_text accept;
* triples evaluated after a hybrid run equal the values read from all coalitions.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest

import shapcub
from shapcub import image


def _img(H=8, W=8, seed=0):
    return np.random.default_rng(seed).random((H, W, 3)).astype(np.float32)


def test_batch_statistics_model_is_not_repeatable():
    """Scores centred on the batch mean (batch normalisation in training mode): the full image's score
    depends on its companions. The probe scores it beside the empty coalition, the repeat in a batch of
    copies, so the check fires (with both batches made of copies it would pass as exact)."""
    img = _img()
    P = image.players(img, method="grid", k=(2, 2))

    def batch_norm_model(batch):
        s = batch[..., 0].reshape(len(batch), -1).mean(axis=1) * 5.0
        z = s - s.mean()                       # depends on the whole batch
        return np.stack([z, -z], axis=1)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expl = shapcub.explain_image(batch_norm_model, img, P, removal="grey", batch_size=4)
    assert expl.guarantees["values"] == "not repeatable: no guarantee"
    assert expl.verdict.status == "warning"


def test_batch_independent_model_stays_exact_and_counts_unchanged():
    img = _img()
    P = image.players(img, method="grid", k=(2, 2))

    def model(batch):
        s = batch[..., 0].reshape(len(batch), -1).mean(axis=1)
        return np.stack([3 * s, -s], axis=1)

    for bs in (1, 3, 16):
        expl = shapcub.explain_image(model, img, P, removal="grey", batch_size=bs)
        assert expl.guarantees["values"] == "exact for every model"
        probe = 1 if bs == 1 else 2
        assert expl.n_model_calls == 1 + -(-(16 - probe) // bs) + 1
        assert expl.n_predictions == 16


def _high_order_image_model(img, P):
    lab = np.asarray(P.labels)
    n = P.n

    def model(batch):
        f = np.stack([batch[:, lab == i, 0].mean(axis=1) - 0.5 for i in range(n)], axis=1)
        z = 50.0 * np.prod(f[:, :6], axis=1) + f.sum(axis=1)
        return np.stack([z, np.zeros(len(batch))], axis=1)
    return model


def test_media_remedy_names_accepted_options():
    img = _img(8, 8, seed=3)
    P = image.players(img, method="grid", k=(4, 4))
    model = _high_order_image_model(img, P)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expl = shapcub.explain_image(model, img, P, removal="grey", output="logit")
    assert expl.method == "hybrid" and expl.verdict.status == "warning"
    text = str(expl.verdict)
    assert 'goal="exact"' not in text
    assert 'method="enumeration", max_predictions=65_536' in expl.verdict.remedy
    with pytest.raises(TypeError):                         # the option the generic remedy names is not accepted
        shapcub.explain_image(model, img, P, removal="grey", goal="exact")


def test_hybrid_triples_equal_all_coalitions():
    img = _img(8, 8, seed=4)
    P = image.players(img, method="grid", k=(4, 4))
    model = _high_order_image_model(img, P)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hyb = shapcub.explain_image(model, img, P, removal="grey", output="logit")
        full = shapcub.explain_image(model, img, P, removal="grey", output="logit", method="enumeration",
                                     max_predictions=1 << 16)
    assert hyb.method == "hybrid" and full.method == "enumeration"
    for tr in [(0, 1, 2), (3, 4, 5), (2, 9, 15)]:
        a, b = hyb.triple(*tr), full.triple(*tr)
        assert a.extra_evaluations == 2 and a.index is None
        assert a.absent == b.absent and a.present == b.present          # same model outputs, same order
    # the hybrid's pair quantities with the others absent / present equal the full table's
    np.testing.assert_array_equal(hyb.pair_absent, full.pair_absent)
    np.testing.assert_array_equal(hyb.pair_present, full.pair_present)
    # a triple index from the full table equals the definition (Grabisch-Roubens) computed here
    n = P.n
    v = {}
    C = full._coalitions
    for row, val in zip(C, full._raw_table):
        v[int(np.dot(row, 1 << np.arange(n)))] = float(val)
    tr = (0, 1, 2)
    others = [p for p in range(n) if p not in tr]
    from math import factorial
    tot = 0.0
    for r in range(len(others) + 1):
        w = factorial(r) * factorial(n - r - 3) / factorial(n - 2)
        for S in itertools.combinations(others, r):
            s = sum(1 << p for p in S)
            for k in range(4):
                for sub in itertools.combinations(tr, k):
                    tot += w * (-1) ** (3 - k) * v[s | sum(1 << p for p in sub)]
    assert abs(full.triple(*tr).index - tot) < 1e-9 * max(1.0, abs(tot))


def test_text_float32_model_sets_the_rounding_level():
    """A text model returning float32 scores: the checks use the float32 rounding level (note I4), as
    for images (read before the first batch, the dtype would be lost: float64 level)."""
    def f32(texts):
        v = np.array([float(len(t)) for t in texts], dtype=np.float32)
        return np.stack([v * np.float32(0.1), -v], axis=1).astype(np.float32)

    e = shapcub.explain_text(f32, "the film was not bad", removal="delete")
    assert e.roundoff_floor > 1e-8
    assert any(c.id == "I4" for c in e.verdict.checks)

    def f64(texts):
        v = np.array([float(len(t)) for t in texts])
        return np.stack([v * 0.1, -v], axis=1)

    e64 = shapcub.explain_text(f64, "the film was not bad", removal="delete")
    assert e64.roundoff_floor < 1e-10
    assert not any(c.id == "I4" for c in e64.verdict.checks)


def test_text_classifier_adapter_float32_rounding_level():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from shapcub import language
    from _media_models import tiny_bert, word_tokenizer
    tok = word_tokenizer()
    clf = language.from_transformers(tiny_bert(tok), tok)
    text = "the film was not good"
    a = shapcub.explain_text(clf, text, batch_size=3)
    b = shapcub.explain_text(clf, text, batch_size=32)
    assert any(c.id == "I4" for c in a.verdict.checks)
    # values across batch sizes differ at most by the rounding level the checks assume
    assert np.max(np.abs(a.values - b.values)) <= a.roundoff_floor


def test_text_card_with_a_prompt_template_does_not_claim_the_model_input():
    """With a causal LM the model receives the prompt template filled with the text: the card shows the
    inserted text and says so (it is not the model's whole input)."""
    import io
    import contextlib
    pytest.importorskip("matplotlib")
    from shapcub import language
    from shapcub._types import MediaInfo
    text = "not bad at all"
    spans = np.array([[0, 3], [4, 7], [8, 10], [11, 14]])
    media = MediaInfo(modality="text", input=text, players=spans, player_labels=("not", "bad", "at", "all"),
                      player_kind="word", player_params={"unit": "word"}, removal="delete", removal_params={},
                      output="log-probability of the answer 'yes'",
                      output_params={"kind": "answer_logprob", "template": "Review: {text}\nAnswer:"})
    media = MediaInfo(**{**media.__dict__, "render": language.renderer(media)})
    from shapcub import api

    def game(S):
        return 2.0 * (S[:, 0] & S[:, 1]) - 1.0 * S[:, 1]
    expl = api._explain_media_game(game, 4, names=["not", "bad", "at", "all"], media=media)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fig = expl.plot.pair("not", "bad")
    texts = " ".join(t.get_text() for t in fig.findobj(lambda a: hasattr(a, "get_text")))
    assert "exactly as the model received" not in texts
    assert "inserted into the prompt" in texts
    assert "model_input" in buf.getvalue()
    assert language.model_input(expl, [0, 1]).startswith("Review: not bad")
