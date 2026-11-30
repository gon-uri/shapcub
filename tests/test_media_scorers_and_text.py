"""Regression tests of the language-model scorers and the text options.

1. CausalLMScorer on Apple MPS (no float64 there): scores moved to the CPU before float64.
2. Only the scored positions are turned into vocabulary scores (logits_to_keep), same scores as the full pass.
3. from_causal_lm(..., rival=): log p(answer) - log p(rival), worded as a log-odds everywhere.
4. output_name= of explain_text / explain_image, and with_article for the output words.
5. units(..., names=): the user's names for the units.
6. The sentence splitter: abbreviations that are ordinary words ("The cat sat. The dog ran.").
Also: explanations saved by version 0.1 still load and plot.
"""
from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path

import numpy as np
import pytest

import shapcub
from shapcub import language as L
from shapcub import notes
from shapcub._common import check_output_name, with_article

import _media_models as M
import _truth as T

ROOT = Path(__file__).resolve().parents[1]
OLD = Path(__file__).resolve().parent / "data" / "old_media"

torch_needed = pytest.mark.skipif(
    not all(__import__("importlib").util.find_spec(m) for m in ("torch", "transformers", "tokenizers")),
    reason="torch, transformers and tokenizers are needed")


def quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def fig_text(fig) -> str:
    """Every string drawn on a figure (figure texts, axes titles, labels, tick labels, axes texts)."""
    out = [t.get_text() for t in fig.texts]
    for ax in fig.axes:
        out += [ax.get_title(loc=k) for k in ("left", "center", "right")]
        out += [ax.get_xlabel(), ax.get_ylabel()]
        out += [t.get_text() for t in ax.texts]
        out += [t.get_text() for t in ax.get_xticklabels() + ax.get_yticklabels()]
    return "\n".join(out)


@pytest.fixture(scope="module")
def gpt():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    tok = M.gpt_tokenizer()
    return tok, M.tiny_gpt(tok)


def direct_logprob(model, prompt_ids, answer_ids):
    """sum_t log p(a_t | prompt, a_<t): one unpadded forward pass per answer token, on the CPU."""
    import torch
    total = 0.0
    ids = list(prompt_ids)
    for a in answer_ids:
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([ids])).logits[0, -1].double()
        total += float(torch.log_softmax(logits, -1)[a])
        ids.append(int(a))
    return total


# ================================================================== 1. MPS
@torch_needed
def test_causal_lm_scores_on_mps_equal_the_cpu_scores(gpt):
    import torch
    if not torch.backends.mps.is_available():
        pytest.skip("Apple MPS is not available")
    tok, cpu_model = gpt
    mps_model = M.tiny_gpt(tok).to("mps")             # same seed: same weights
    texts = ["the film was good", "bad", "the acting was not great at all"]
    cpu = L.from_causal_lm(cpu_model, tok, answer=" very good")(texts)
    mps = L.from_causal_lm(mps_model, tok, answer=" very good")(texts)      # raised "MPS ... float64" before
    np.testing.assert_allclose(mps, cpu, atol=1e-4)
    expl = quiet(L.explain, L.from_causal_lm(mps_model, tok, answer=" positive"), "the film was not good")
    assert np.isfinite(expl.values).all()


# ================================================================== 2. only the scored positions
class _Recorder:
    """Wraps a causal LM and records the shape of the scores it returns (and what it was asked)."""

    def __init__(self, model):
        self.model, self.shapes, self.kept = model, [], []
        self.config = model.config
        self.forward = model.forward

    def parameters(self):
        return self.model.parameters()

    def eval(self):
        return self

    def __call__(self, **kw):
        self.kept.append(kw.get("logits_to_keep"))
        out = self.model(**kw)
        self.shapes.append(tuple(out.logits.shape))
        return out


@torch_needed
@pytest.mark.parametrize("answer", [" good", " very good", " the film was very good"])
def test_only_the_scored_positions_are_computed_and_equal_the_full_pass(gpt, answer):
    tok, model = gpt
    rec = _Recorder(model)
    lm = L.from_causal_lm(rec, tok, answer=answer, template="Review : {text} Sentiment :")
    A = len(lm.answer_ids)
    assert lm._keep_arg == "logits_to_keep"
    full = L.from_causal_lm(model, tok, answer=answer, template="Review : {text} Sentiment :")
    full._keep_arg = None                               # the fallback: every position
    texts = ["good", "the film was not good at all", "", "the plot , the acting and the film were great"]
    for pad in (None, 40):                             # left padding: rows of different lengths
        got = lm.with_padding(pad)(texts)
        ref = full.with_padding(pad)(texts)
        assert got.dtype == ref.dtype == np.float32
        np.testing.assert_allclose(got, ref, atol=1e-5, rtol=0)
    assert all(k == A + 1 for k in rec.kept) and all(s[1] == A + 1 for s in rec.shapes)
    for t, g in zip(texts, lm(texts)):                 # and the token-by-token computation
        p = [tok.bos_token_id] + tok(lm.prompt(t))["input_ids"]
        assert g == pytest.approx(direct_logprob(model, p, lm.answer_ids), abs=2e-5)


@torch_needed
def test_a_model_without_logits_to_keep_falls_back_to_every_position(gpt):
    tok, model = gpt

    class Plain(_Recorder):
        def forward(self, input_ids=None, attention_mask=None, position_ids=None):   # no logits_to_keep
            return self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)

    rec = Plain(model)
    rec.forward = Plain.forward.__get__(rec)
    lm = L.from_causal_lm(rec, tok, answer=" very good")
    assert lm._keep_arg is None
    got = lm(["the film was good", "bad"])
    assert rec.shapes[0][1] > len(lm.answer_ids) + 1
    ref = L.from_causal_lm(model, tok, answer=" very good")(["the film was good", "bad"])
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=0)


# ================================================================== 3. rival
@torch_needed
def test_rival_is_the_difference_of_two_teacher_forced_log_probabilities(gpt):
    tok, model = gpt
    lm = L.from_causal_lm(model, tok, answer=" the film was good", rival=" the film was bad",
                          template="Review : {text} Sentiment :")
    texts = ["the acting was great", "bad", "", "not good at all"]
    got = lm(texts)
    for t, g in zip(texts, got):
        p = [tok.bos_token_id] + tok(lm.prompt(t))["input_ids"]
        want = direct_logprob(model, p, lm.answer_ids) - direct_logprob(model, p, lm.rival_ids)
        assert g == pytest.approx(want, abs=3e-5)
    # the shared opening " the film was" cancels: the same as comparing the last token after it
    opening = tok(" the film was", add_special_tokens=False)["input_ids"]
    for t, g in zip(texts, got):
        p = [tok.bos_token_id] + tok(lm.prompt(t))["input_ids"] + opening
        want = direct_logprob(model, p, tok(" good")["input_ids"]) - direct_logprob(model, p, tok(" bad")["input_ids"])
        assert g == pytest.approx(want, abs=3e-5)


@torch_needed
def test_rival_explanation_against_brute_force_and_its_words(gpt):
    tok, model = gpt
    lm = L.from_causal_lm(model, tok, answer=" positive", rival=" very bad", template="Review : {text} Sentiment :")
    text = "The film was not good. The acting was great! It was bad. I love it."
    expl = quiet(L.explain, lm, text, unit="sentence", batch_size=5)
    u = L.units(text, unit="sentence")
    C = T.coalition_matrix(u.n).copy()
    table = []
    for c in C:
        p = [tok.bos_token_id] + tok("Review : " + L._render_delete(text, u.spans, c) + " Sentiment :")["input_ids"]
        table.append(direct_logprob(model, p, lm.answer_ids) - direct_logprob(model, p, lm.rival_ids))
    table = np.array(table)
    np.testing.assert_allclose(expl.values, T.shapley(table), atol=1e-4)
    words = "log-odds of the answer 'positive' against 'very bad'"
    assert expl.media.output.startswith(words) and expl.output_label.startswith(words)
    assert words in repr(expl) and words in notes.game_line(expl)
    assert expl.media.output_params["kind"] == "answer_logodds"
    assert expl.media.output_params["rival"] == " very bad" and expl.units == "nats"
    got = L.model_input(expl, C[3])
    prompt = "Review : " + expl.media.render(C[3]) + " Sentiment :"
    assert got == {"answer": prompt + " positive", "rival": prompt + " very bad"}


@torch_needed
def test_rival_errors(gpt):
    tok, model = gpt
    with pytest.raises(ValueError, match="rival"):
        L.from_causal_lm(model, tok, answer=" yes", rival="")
    with pytest.raises(ValueError, match="same tokens"):
        L.from_causal_lm(model, tok, answer=" good", rival="good")
    with pytest.raises(ValueError, match="reduce='sum'"):
        L.from_causal_lm(model, tok, answer=" good", rival=" bad", reduce="mean")
    assert "against ' bad'" in repr(L.from_causal_lm(model, tok, answer=" good", rival=" bad"))


# ================================================================== 4. output_name and the article
def _score(texts):
    return np.array([1.0 * ("good" in t) - 2.0 * ("not" in t and "good" in t) + 0.25 * len(t.split())
                     for t in texts])


def test_with_article_puts_one_article_before_the_output_words():
    assert with_article("the model's score", "its") == "the model's score"
    assert with_article("the model's score") == "the model's score"
    assert with_article("the model's score", "The") == "The model's score"
    assert with_article("log-odds of class 'cat'") == "the log-odds of class 'cat'"
    assert with_article("log-odds of class 'cat'", "its") == "its log-odds of class 'cat'"
    assert with_article("model output", "The") == "The model output"
    # two output phrases: no doubled article
    assert f"each with {with_article('the model' + chr(39) + 's score', 'its')}" == "each with the model's score"
    assert f"contribution to {with_article('the model' + chr(39) + 's score')}" == "contribution to the model's score"


def test_output_name_replaces_the_generic_words_everywhere(tmp_path):
    pytest.importorskip("matplotlib")
    name = 'log-odds of the answer "2"'
    generic = quiet(shapcub.explain_text, _score, "not good at all", removal="delete")
    assert generic.media.output == "the model's score"            # default unchanged
    assert "output_name_given" not in generic.media.output_params
    expl = quiet(shapcub.explain_text, _score, "not good at all", removal="delete", output_name=name)
    assert expl.media.output == name and expl.output_label == name and expl.output_name == name
    assert expl.media.output_params["output_name_given"] is True
    np.testing.assert_allclose(expl.values, generic.values)
    assert name in repr(expl) and "the model's score" not in repr(expl)
    assert name in str(expl) and name in notes.game_line(expl)
    fig = expl.plot()
    drawn = (fig_text(fig) + "\n" + str(getattr(fig, "notes", "") or "")).lower()
    assert name.lower() in drawn and "the model's score" not in drawn
    back = shapcub.load(expl.save(tmp_path / "named.shapcub.npz"))
    assert back.media.output == name and back.output_label == name
    assert back.media.output_params["output_name_given"] is True and name in repr(back)


def test_output_name_on_an_image_and_with_classes():
    img = np.random.default_rng(0).random((16, 16, 3))
    P = shapcub.image.players(img, method="grid", k=4)

    def one(batch):
        return 3.0 * batch[:, :8].mean(axis=(1, 2, 3))

    def two(batch):
        top = batch[:, :8].mean(axis=(1, 2, 3))
        return np.stack([4 * top, np.zeros(len(batch))], axis=1)

    plain = quiet(shapcub.explain_image, one, img, P, removal="grey", batch_size=8)
    assert plain.media.output == "the model's score"
    e = quiet(shapcub.explain_image, one, img, P, removal="grey", batch_size=8, output_name="brightness of the top")
    assert e.media.output == e.output_label == "brightness of the top" and "brightness of the top" in repr(e)
    np.testing.assert_allclose(e.values, plain.values)
    c = quiet(shapcub.explain_image, two, img, P, removal="grey", batch_size=8, output_name="log-odds of 'top'")
    assert c.output_label == "log-odds of 'top'" and c.output_kind == "log_odds"


def test_output_name_is_validated():
    assert check_output_name(None) is None
    assert check_output_name("  two   cats ") == "two cats"
    with pytest.raises(TypeError, match="output_name"):
        shapcub.explain_text(_score, "not good", output_name=3)
    with pytest.raises(ValueError, match="empty"):
        shapcub.explain_text(_score, "not good", output_name="  ")
    with pytest.raises(ValueError, match="at most 80"):
        shapcub.explain_text(_score, "not good", output_name="x" * 81)


def test_a_named_function_keeps_the_generic_words():
    def log_odds_of_yes(texts):
        return _score(texts)
    log_odds_of_yes.output_name = "log-odds of yes"
    e = quiet(shapcub.explain_text, log_odds_of_yes, "not good at all", removal="delete")
    assert e.media.output == "the model's score"


# ================================================================== 5. unit names
TEXT = "The weather was grey. My sister called. The library was closed."


def test_units_names_are_the_player_names_and_the_texts_stay():
    u = L.units(TEXT, unit="sentence", names=("weather", "sister", "library"))
    assert u.names == ("weather", "sister", "library")
    assert u.labels == ("The weather was grey.", "My sister called.", "The library was closed.")
    assert u.params["named"] is True
    assert "named" not in L.units(TEXT, unit="sentence").params      # default unchanged
    expl = quiet(shapcub.explain_text, _score, TEXT, u)
    assert expl.feature_names == ["weather", "sister", "library"]
    assert expl.media.player_labels == u.labels and expl.media.player_params["named"] is True
    assert expl.triple("weather", "sister", "library").names == ("weather", "sister", "library")
    w = L.units("not good at all", names=("neg", "good", "at", "all"))
    assert quiet(shapcub.explain_text, _score, "not good at all", w, removal="delete").feature_names[0] == "neg"


def test_units_names_are_validated():
    with pytest.raises(ValueError, match="2 names for 3 sentences"):
        L.units(TEXT, unit="sentence", names=("a", "b"))
    with pytest.raises(ValueError, match="distinct"):
        L.units(TEXT, unit="sentence", names=("a", "b", "a"))
    with pytest.raises(ValueError, match="empty"):
        L.units(TEXT, unit="sentence", names=("a", " ", "c"))
    with pytest.raises(TypeError, match="sequence of str"):
        L.units(TEXT, unit="sentence", names="abc")
    with pytest.raises(TypeError, match="must be a str"):
        L.units(TEXT, unit="sentence", names=("a", 2, "c"))


def test_replace_still_works_and_names_survive_save_and_load(tmp_path):
    u = dataclasses.replace(L.units(TEXT, unit="sentence"), names=("w", "s", "l"))
    e = quiet(shapcub.explain_text, _score, TEXT, u)
    assert e.feature_names == ["w", "s", "l"]
    n = quiet(shapcub.explain_text, _score, TEXT, L.units(TEXT, unit="sentence", names=("w", "s", "l")))
    back = shapcub.load(n.save(tmp_path / "n.shapcub.npz"))
    assert back.feature_names == ["w", "s", "l"] and back.media.player_params["named"] is True
    assert back.media.player_labels[1] == "My sister called."


@torch_needed
def test_names_follow_the_alignment_to_a_tokenizer():
    tok = M.word_tokenizer()
    u = L.units("the film was good", names=("a", "b", "c", "d"), tokenizer=tok)
    assert u.names == ("a", "b", "c", "d") and u.params["named"] is True and u.token_ids is not None
    clf = L.from_transformers(M.tiny_bert(tok), tok)
    e = quiet(L.explain, clf, "the film was good", L.units("the film was good", names=("a", "b", "c", "d")))
    assert e.feature_names == ["a", "b", "c", "d"] and e.media.removal == "mask"


# ================================================================== 6. sentences
TWO_SENTENCES = [
    "The cat sat. The dog ran.",
    "We lay in the sun. It was hot.",
    "We saw the Sun. It was bright.",
    "Nothing could mar. Our joy was complete.",
    "She said no. We left early.",
    "She said No. Then she left.",
    "He ate a ripe fig. It was sweet.",
    "My aunt is called Jan. She lives in Rome.",
    "We met Ed. He was late.",
    "This phone is last gen. The new one is better.",
    "We camped below the col. The path was steep.",
    "She loves modern art. Her house is full of it.",
    "Turn up the vol. The music is too quiet.",
    "Wait a sec. I am coming.",
    "Do one more rep. Then rest.",
    "Give the engine a rev. It roared.",
    "They will wed. It is in June.",
    "I met Al. He waved.",
    "We walked down the main st. The shops were closed.",
    "The firm is a small co. Its staff is tiny.",
    "He hid the ms. The editor never saw it.",
    "Pass the salt, Mar. Thanks a lot.",
]


@pytest.mark.parametrize("text", TWO_SENTENCES)
def test_ordinary_words_that_look_like_abbreviations_end_a_sentence(text):
    assert L.units(text, unit="sentence").n == 2, L.units(text, unit="sentence").labels


@pytest.mark.parametrize("text", [
    "Dr. Smith came.", "Mr. Brown and Mrs. Green came.", "We met on Jan. 5 in Rome.", "See Fig. 3 for it.",
    "See fig. 3 for it.", "It is No. 5 on the list.", "Read Vol. 2 now.", "Smith et al. Found it.",
    "We flew to St. Louis today.", "Gen. Grant won.", "Use Eq. (2) here.", "The shop, est. 1990, is old.",
    "It was Sat. 3 May.", "Acme Inc. Was founded.", "See the 2nd ed. For details.", "Mt. Everest is high.",
    "Col. Mustard did it.", "Art. 12 applies.", "Prof. Lee spoke.", "Apples, e.g. Gala, are sweet.",
])
def test_abbreviations_in_their_own_form_do_not_end_a_sentence(text):
    assert L.units(text, unit="sentence").n == 1, L.units(text, unit="sentence").labels


# ================================================================== old files still load and plot
@pytest.mark.parametrize("path", [OLD / "old_text_v1.shapcub.npz", OLD / "old_image_v1.shapcub.npz"],
                         ids=lambda p: p.name)
def test_explanations_saved_before_the_fixes_load_and_plot(path):
    pytest.importorskip("matplotlib")
    if not path.exists():
        pytest.skip(f"{path.name} is not here")
    e = shapcub.load(path)
    assert e.media is not None and "output_name_given" not in e.media.output_params
    repr(e), str(e)
    fig = quiet(e.plot)
    assert fig is not None
    if e.media.modality == "text" and path.parent == OLD:
        assert e.feature_names == ["plot", "acting"] and L.model_input(e, [0]) == "The film was not good."
    import matplotlib.pyplot as plt
    plt.close("all")
