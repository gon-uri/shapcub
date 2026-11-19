"""Robustness of the image and text front ends for a new user.

Each test pins one fix: a plausible mistake gets a message that says what is wrong and what to do, a
large image does not need several copies of a batch in memory, a long run says how long it will take,
and a saved image explanation is small and loads back exactly. No network, no downloaded weights.
"""
from __future__ import annotations

import io
import tracemalloc
import warnings

import numpy as np
import pytest

import shapcub
from shapcub import evaluation, image, language
from shapcub._common import BudgetError, ShapcubNote

pytest.importorskip("scipy.ndimage", reason="the image players need scipy (pip install 'shapcub[image]')")


def _img(S=32, seed=0):
    return (np.random.default_rng(seed).random((S, S, 3)) * 255).astype(np.uint8)


def _two(b):
    m = np.asarray(b, dtype=np.float64).mean(axis=(1, 2, 3))
    return np.stack([3 * m, -3 * m], axis=1)


def _grid(img, k=4):
    return image.players(img, method="grid", k=k)


# ------------------------------------------------------------------ image input mistakes
def test_channels_first_image_says_transpose():
    img = _img()
    with pytest.raises(ValueError, match=r"channels first.*transpose\(1, 2, 0\)"):
        shapcub.explain_image(_two, img.transpose(2, 0, 1))


def test_batch_of_one_image_says_index_it():
    with pytest.raises(ValueError, match=r"batch of one image: pass image\[0\]"):
        shapcub.explain_image(_two, _img()[None])


def test_normalised_image_says_pass_it_before_normalisation():
    x = _img() / 255.0 * 2 - 1
    with pytest.raises(ValueError, match="already normalised.*before normalisation"):
        shapcub.explain_image(_two, x)


# ------------------------------------------------------------------ what the model returns
@pytest.mark.parametrize("wrap, pattern", [
    (lambda s: {"logits": s}, r"returned a dict \(keys 'logits'\).*out\['logits'\]"),
    (lambda s: (s, None), r"returned a tuple of 2 items.*out\[0\]"),
    (lambda s: [{"a": 1}] * len(s), "not numbers"),
])
def test_model_returning_a_container_says_what_to_return(wrap, pattern):
    img = _img()
    with pytest.raises(TypeError, match=pattern):
        shapcub.explain_image(lambda b: wrap(_two(b)), img, _grid(img), batch_size=8)


def test_model_returning_a_torch_tensor_with_grad_is_accepted():
    torch = pytest.importorskip("torch")
    img = _img()
    lin = torch.nn.Linear(32 * 32 * 3, 2)                    # requires grad; numpy() alone would fail
    e = shapcub.explain_image(lambda b: lin(torch.from_numpy(b).reshape(len(b), -1)), img, _grid(img),
                              batch_size=8)
    assert e.n_evaluations == 16 and np.isfinite(e.values).all()


def test_scores_that_look_like_probabilities_get_a_note():
    img = _img()

    def probs(b):
        z = _two(b)
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    with pytest.warns(ShapcubNote, match="look like probabilities.*scores='probability'"):
        shapcub.explain_image(probs, img, _grid(img), batch_size=8)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ShapcubNote)
        shapcub.explain_image(probs, img, _grid(img), batch_size=8, scores="probability")
        shapcub.explain_image(_two, img, _grid(img), batch_size=8)       # logits: no note


def test_text_model_scores_that_look_like_probabilities_get_a_note():
    def probs(texts):
        return np.array([[0.25, 0.75] if "good" in t else [0.6, 0.4] for t in texts])
    with pytest.warns(ShapcubNote, match="look like probabilities"):
        shapcub.explain_text(probs, "not good at all", removal="delete")


# ------------------------------------------------------------------ adapters
def _net(torch):
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                               torch.nn.Linear(4, 5))


def test_half_adapter_converts_in_place_and_a_later_float_adapter_says_so():
    torch = pytest.importorskip("torch")
    net = _net(torch)
    img = _img()
    f16 = image.from_torchvision(net, device="cpu", half=True, batch_size=8)
    e = shapcub.explain_image(f16, img, _grid(img), batch_size=8)
    assert f16(np.zeros((2, 32, 32, 3), np.float32)).dtype == np.float16
    assert any("16-bit" in c.sentence for c in e.verdict.checks)      # the 16-bit rounding level is used
    # before: torch's "Input type (float) and bias type (c10::Half) should be the same"
    with pytest.raises(ValueError, match="weights are float16.*half=True.*model.float"):
        image.from_torchvision(net, device="cpu")


def test_adapter_batch_size_different_from_explain_gets_a_note():
    torch = pytest.importorskip("torch")
    img = _img()
    f = image.from_torchvision(_net(torch), device="cpu", batch_size=32)
    with pytest.warns(ShapcubNote, match=r"batch_size=32 .* batch_size=8.*Pass batch_size=32"):
        shapcub.explain_image(f, img, _grid(img), batch_size=8)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ShapcubNote)
        shapcub.explain_image(f, img, _grid(img), batch_size=32)


# ------------------------------------------------------------------ large images
def test_large_image_gets_a_memory_note(monkeypatch):
    monkeypatch.setattr(image, "_BATCH_NOTE_BYTES", 8 * 32 * 32 * 3 * 4 - 1)
    img = _img()
    with pytest.warns(ShapcubNote, match="rendered at this size.*resize the image"):
        shapcub.explain_image(_two, img, _grid(img), batch_size=8)


def test_batch_is_rendered_without_an_extra_copy():
    S, bs = 384, 16
    img = _img(S)
    P = image.players(img, method="grid", k=(2, 3))

    def model(b):
        return np.stack([b[:, 0, 0, 0], b[:, 1, 1, 1]], axis=1)

    tracemalloc.start()
    try:
        shapcub.explain_image(model, img, P, batch_size=bs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # one batch and one image at a time (a list of rendered images plus a stacked copy would need 2.2 batches)
    assert peak / (bs * S * S * 3 * 4) < 1.6


# ------------------------------------------------------------------ progress and estimate
def test_media_progress_prints_an_estimate_only_for_long_runs():
    out = io.StringIO()
    p = evaluation.MediaProgress("images", 32, stream=out)
    p(1, 100, 3170, 0.5)                                      # 100 calls of 0.5 s: about 50 s
    assert "3,170 images planned in 100 model calls of 32; about 50 s" in out.getvalue()
    out2 = io.StringIO()
    q = evaluation.MediaProgress("texts", 32, stream=out2)
    q(1, 4, 100, 0.5)                                         # 2 s: nothing printed
    q(4, 4, 100, 0.5)
    assert out2.getvalue() == ""


def test_explain_image_prints_the_estimate(monkeypatch, capsys):
    init = evaluation.MediaProgress.__init__

    def eager(self, noun, batch_size, **kw):
        init(self, noun, batch_size, min_seconds=0.0)
    monkeypatch.setattr(evaluation.MediaProgress, "__init__", eager)
    img = _img()
    shapcub.explain_image(_two, img, _grid(img), batch_size=4)          # 16 coalitions: several calls
    assert "images planned in" in capsys.readouterr().err


# ------------------------------------------------------------------ players from masks and labels
def test_mask_of_segment_maps_players_back_to_the_masks_given():
    img = np.zeros((30, 30, 3))
    ms = [np.zeros((30, 30), bool) for _ in range(3)]
    ms[0][:, 20:] = True
    ms[1][:10, :] = True
    ms[2][:, :5] = True
    P = image.players(img, masks=ms, leftover="rest")
    origin = P.params["mask_of_segment"]
    assert origin[-1] is None and P.names[-1] == "rest"
    lab = np.asarray(P.labels)
    for i, j in enumerate(origin[:-1]):
        assert (lab == i).any() and ms[j][lab == i].mean() > 0.5
    lab_in = np.full((30, 30), 7)
    lab_in[:, :10] = 3
    assert image.players(img, labels=lab_in).params["label_of_segment"] == [3, 7]


# ------------------------------------------------------------------ save and load
def test_saved_image_explanation_is_small_and_loads_exactly(tmp_path):
    img = _img(256)
    P = _grid(img, 9)
    e = shapcub.explain_image(_two, img, P, batch_size=16)
    path = tmp_path / "e.npz"
    e.save(path)
    # the uint8 image and a uint8 label map: about 256*256*(3+1) bytes; was 256*256*(12+8)
    assert path.stat().st_size < 256 * 256 * 6
    back = shapcub.load(path)
    assert back.media.input.dtype == np.float32
    np.testing.assert_array_equal(back.media.input, e.media.input)
    np.testing.assert_array_equal(back.media.players, e.media.players)
    assert back.media.players.dtype == np.asarray(e.media.players).dtype
    c = np.arange(P.n) % 2 == 0
    np.testing.assert_array_equal(back.media.render(c), e.media.render(c))


def test_saved_float_image_keeps_its_values(tmp_path):
    img = np.random.default_rng(1).random((24, 24, 3))           # not 8-bit: stored as float32
    e = shapcub.explain_image(_two, img, _grid(img), batch_size=16)
    e.save(tmp_path / "f.npz")
    np.testing.assert_array_equal(shapcub.load(tmp_path / "f.npz").media.input, e.media.input)


# ------------------------------------------------------------------ text messages
def _score(texts):
    return np.array([[float(t.count("good")), 0.0] for t in texts])


def test_sentence_budget_error_does_not_suggest_sentences():
    text = " ".join(f"Sentence {i} is good." for i in range(200))
    with pytest.raises(BudgetError) as err:
        shapcub.explain_text(_score, text, unit="sentence")
    msg = str(err.value)
    assert "unit='sentence'" not in msg and "nothing was evaluated" in msg and "spans" in msg
    with pytest.raises(BudgetError, match="unit='sentence'"):
        shapcub.explain_text(_score, " ".join(["good"] * 2000))


def test_too_long_text_does_not_suggest_spans_or_sentences():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from _media_models import tiny_bert, word_tokenizer
    tok = word_tokenizer(max_length=8)
    clf = language.from_transformers(tiny_bert(tok, max_positions=64), tok)
    with pytest.raises(ValueError, match="at most 8 tokens") as err:
        shapcub.explain_text(clf, "the film was not good but the acting was great")
    assert "do not shorten it" in str(err.value)


def test_tokenizer_passed_as_model_says_wrap_it():
    pytest.importorskip("transformers")
    from _media_models import word_tokenizer
    with pytest.raises(TypeError, match="tokenizer's output.*from_transformers"):
        shapcub.explain_text(word_tokenizer(), "not good")


def test_rest_player_chip_says_R_not_a_number():
    pytest.importorskip("matplotlib")
    from shapcub import media_plots
    img = np.zeros((30, 30, 3), np.uint8)
    m = np.zeros((30, 30), bool)
    m[:15] = True
    P = image.players(img, masks=[m], leftover="rest")
    e = shapcub.explain_image(_two, img, P, batch_size=4)
    assert e.feature_names[-1] == "rest"
    assert media_plots._img_chip_texts(e) == ["1", "R"]          # was "2", a number no name carried
