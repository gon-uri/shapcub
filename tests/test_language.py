"""The text front end: units, removal, adapters, explain.

Ground truth by brute force from the definitions: every coalition's value recomputed independently
(the planted scorer's formula, or the tiny model run on independently built inputs one at a time), then
Shapley values, parts, pair ends, pair index and the triple from tests/_truth.py. No network, no
downloaded weights: the tokenizers and models are built locally (tests/_media_models.py).
"""
from __future__ import annotations

import itertools
import math
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import shapcub
from shapcub import language as L
from shapcub import notes
from shapcub._common import BudgetError, OptionalDependencyError, wording_violations

import _media_models as M
import _truth as T

ROOT = Path(__file__).resolve().parents[1]
CLAUSE = "for the game defined by these players, this removal and this output"


def quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def all_coalitions(n):
    return T.coalition_matrix(n).copy()


def triple_truth(table, idx):
    """absent, present and index of a triple from the full table (definitions of higher.py)."""
    n = T.n_players(table)
    i, j, k = idx
    rest = [p for p in range(n) if p not in idx]
    full_rest = sum(1 << p for p in rest)
    absent = present = 0.0
    for r in range(4):
        for S in itertools.combinations(idx, r):
            sign = (-1) ** (3 - r)
            mask = sum(1 << p for p in S)
            absent += sign * table[mask]
            present += sign * table[mask | full_rest]
    m = T.moebius(table)
    sz = T.sizes(n)
    tmask = (1 << i) | (1 << j) | (1 << k)
    sel = (np.arange(len(m)) & tmask) == tmask
    index = float(np.sum(m[sel] / (sz[sel] - 2)))
    return absent, present, index


def check_against_table(expl, table, tol=1e-9, triple=None):
    tr = T.end_parts(table)
    np.testing.assert_allclose(expl.values, T.shapley(table), atol=tol)
    np.testing.assert_allclose(expl.alone, tr["a"], atol=tol)
    np.testing.assert_allclose(expl.full_context, tr["c"], atol=tol)
    np.testing.assert_allclose(expl.pair_absent, tr["pair_absent"], atol=tol)
    np.testing.assert_allclose(expl.pair_present, tr["pair_present"], atol=tol)
    np.testing.assert_allclose(expl.pair_index, T.interaction_index(table), atol=tol)
    np.testing.assert_allclose(expl.pairs_part, 0.5 * tr["pair_absent"].sum(axis=1), atol=tol)
    np.testing.assert_allclose(expl.alone + expl.pairs_part + expl.higher_part, expl.values, atol=tol)
    if triple is not None:
        t = expl.triple(*triple)
        a, p, i = triple_truth(table, sorted(triple))
        assert t.absent == pytest.approx(a, abs=tol) and t.present == pytest.approx(p, abs=tol)
        assert t.index == pytest.approx(i, abs=tol)


# ================================================================== units
def test_words_spans_labels_and_punctuation():
    text = "The film was not good, but the acting was great!"
    u = L.units(text)
    assert u.labels == ("The", "film", "was", "not", "good", "but", "the", "acting", "was", "great")
    assert all(text[a:b] == s for (a, b), s in zip(u.spans, u.labels))
    assert u.names[2] == "was (3)" and u.names[8] == "was (9)" and u.names[0] == "The" and u.names[6] == "the"
    assert len(set(u.names)) == u.n and u.unit == "word" and u.params["punctuation"] is False
    up = L.units(text, punctuation=True)
    assert up.labels == ("The", "film", "was", "not", "good", ",", "but", "the", "acting", "was", "great", "!")
    assert L.units("Wait... what?!", punctuation=True).labels == ("Wait", "...", "what", "?!")


def test_repeated_words_are_separate_players_named_by_position():
    u = L.units("a b a b a")
    assert u.labels == ("a", "b", "a", "b", "a")
    assert u.names == ("a (1)", "b (2)", "a (3)", "b (4)", "a (5)")
    u = L.units("the (2) the the", spans=[(0, 7), (8, 11), (12, 15)])     # a text that looks like a name
    assert len(set(u.names)) == 3


def test_unicode_words_emoji_and_numbers():
    text = "café (café) naïve हिन्दी don't well-known 3.14 1,000 😀👍🏽 👨‍👩‍👧 🇫🇷🇩🇪 ❤️ ok"
    u = L.units(text)
    assert u.labels == ("café", "café", "naïve", "हिन्दी", "don't", "well-known", "3.14", "1,000", "😀", "👍🏽",
                        "👨‍👩‍👧", "🇫🇷", "🇩🇪", "❤️", "ok")
    assert all(text[a:b] == s for (a, b), s in zip(u.spans, u.labels))


def test_empty_blank_punctuation_only_and_one_word():
    with pytest.raises(ValueError, match="empty"):
        L.units("")
    with pytest.raises(ValueError, match="empty"):
        L.units("   \n ")
    with pytest.raises(ValueError, match="punctuation=True"):
        L.units("?! ... ,")
    assert L.units("?! ...", punctuation=True).labels == ("?!", "...")
    assert L.units("  hello  ").labels == ("hello",)
    with pytest.raises(TypeError):
        L.units(b"bytes")
    with pytest.raises(ValueError, match="unit="):
        L.units("a b", unit="phrase")
    with pytest.raises(ValueError, match="spans="):
        L.units("a b", unit="span")


def test_sentences_built_in_splitter():
    text = ('He said "Stop." Then he left. Mr. Brown, e.g. a man, came in 2020. Pi is 3.14 today. '
            "3 dogs ran… and ran. J. R. R. Tolkien wrote it! Did he? Yes.\n\nNew paragraph without end\n"
            "still the same 你好。再见！")
    got = L.units(text, unit="sentence").labels
    assert got == ('He said "Stop."', "Then he left.", "Mr. Brown, e.g. a man, came in 2020.", "Pi is 3.14 today.",
                   "3 dogs ran… and ran.", "J. R. R. Tolkien wrote it!", "Did he?", "Yes.",
                   "New paragraph without end\nstill the same 你好。", "再见！")
    u = L.units(text, unit="sentence")
    assert u.names[:2] == ("sentence 1", "sentence 2")
    assert L.units("esp. Five", unit="sentence").n == 2           # documented limit: unknown abbreviation
    assert L.units("one sentence", unit="sentence").labels == ("one sentence",)


def test_user_spans_and_their_errors():
    text = "not bad at all, really"
    u = L.units(text, spans=[(8, 14), (0, 7)])
    assert u.labels == ("at all", "not bad") and u.unit == "span"
    for bad, msg in [([(0, 3), (2, 5)], "overlap"), ([(0, 0)], "start < stop"), ([(5, 99)], "len"),
                     ([], "empty")]:
        with pytest.raises(ValueError, match=msg):
            L.units(text, spans=bad)
    with pytest.raises(TypeError):
        L.units(text, spans=[("a", 3)])
    with pytest.raises(ValueError, match="cannot be combined"):
        L.units(text, unit="sentence", spans=[(0, 3)])


# ================================================================== tokenizer alignment
torch_needed = pytest.mark.skipif(
    not all(__import__("importlib").util.find_spec(m) for m in ("torch", "transformers", "tokenizers")),
    reason="torch, transformers and tokenizers are needed for the adapter tests")


@torch_needed
def test_alignment_merges_word_pieces_and_keeps_special_and_punctuation_tokens():
    tok = M.word_tokenizer()
    text = "The film was unbelievable, not good!"
    u = L.units(text, tokenizer=tok)
    pieces = tok.convert_ids_to_tokens(u.token_ids.tolist())
    assert pieces == ["[CLS]", "the", "film", "was", "un", "##believ", "##able", ",", "not", "good", "!", "[SEP]"]
    assert u.labels == ("The", "film", "was", "unbelievable", "not", "good")
    assert u.token_unit.tolist() == [-1, 0, 1, 2, 3, 3, 3, -1, 4, 5, -1, -1]
    assert u.params["merged"] == 0 and u.params["tokenizer"]
    # units that share a token are merged: the token cannot be removed in part
    v = L.units("unbelievable film", spans=[(0, 4), (4, 12), (13, 17)], tokenizer=tok)
    assert v.labels == ("unbelievable", "film") and v.params["merged"] == 1
    assert v.token_unit.tolist() == [-1, 0, 0, 0, 1, -1]


def test_slow_tokenizer_is_refused():
    class Slow:
        def __call__(self, text, **kw):
            raise NotImplementedError("return_offset_mapping is not available")
    with pytest.raises(TypeError, match="fast"):
        L.units("a b", tokenizer=Slow())


# ================================================================== string removal
def test_delete_tidies_white_space_and_full_coalition_is_the_text():
    rng = np.random.default_rng(0)
    texts = ["The film was not good, but the acting was great!", "  leading and trailing  \n",
             "a (very) good day.\nNext line, ok?", "😀 love it 👍🏽!!", "x"]
    for text in texts:
        u = L.units(text)
        full = L._render_delete(text, u.spans, np.ones(u.n, bool))
        assert full == text
        for _ in range(20):
            keep = rng.random(u.n) < 0.5
            s = L._render_delete(text, u.spans, keep)
            assert "  " not in s.strip(" ") or "  " in text                  # no doubled spaces made
            kept = [w for w, k in zip(u.labels, keep) if k]
            assert L.units(s).labels == tuple(kept) if kept else not s.strip(" ,.!?\n")
    u = L.units("not bad, really")
    r = lambda keep: L._render_delete(u.text, u.spans, np.array(keep, bool))     # noqa: E731
    assert r([1, 0, 1]) == "not, really" and r([0, 1, 1]) == "bad, really" and r([1, 1, 0]) == "not bad,"
    assert r([0, 0, 0]) == ","


def test_placeholder_keeps_spacing():
    u = L.units("not bad, really")
    s = L._render_placeholder(u.text, u.spans, np.array([1, 0, 0], bool), "…")
    assert s == "not …, …"


# ================================================================== planted scorer: brute force
def planted_table(u):
    """v(S) for every coalition, from the planted game's definition (independent of any rendering)."""
    words = [w.lower() for w in u.labels]
    C = all_coalitions(u.n)
    return np.array([M.bag_value([w for w, k in zip(words, c) if k]) for c in C])


PLANTED = ["the film was not bad at all",                                     # 7 units
           "Not good, the film. Not bad at all, the acting was great!",       # 12 units
           "the plot was not good but the acting was great",                  # 10 units
           "very good film , not bad acting"]                                 # 6 units


@pytest.mark.parametrize("text", PLANTED)
@pytest.mark.parametrize("removal", ["delete", "placeholder"])
def test_planted_scorer_values_parts_pairs_and_triple_against_brute_force(text, removal):
    u = L.units(text)
    assert 6 <= u.n <= 12
    table = planted_table(u)
    expl = quiet(L.explain, M.bag_scorer, text, removal=removal)
    words = [w.lower() for w in u.labels]
    trip = None
    if all(w in words for w in M.TRIPLE[0]):
        trip = tuple(words.index(w) for w in M.TRIPLE[0])
    check_against_table(expl, table, triple=trip)
    # the stored outputs are the scorer's on exactly the rendered strings
    C, raw = expl.coalition_table()
    texts = [expl.media.render(c) for c in C]
    np.testing.assert_array_equal(np.asarray(raw).reshape(-1), M.bag_scorer(texts))
    if words.count("not") == 1 and words.count("good") == 1:
        i, j = words.index("not"), words.index("good")
        assert expl.pair_absent[i, j] == pytest.approx(-2.0) and expl.pair_present[i, j] == pytest.approx(-2.0)
    if trip and all(words.count(w) == 1 for w in M.TRIPLE[0]):         # a repeated 'not' changes 'present'
        t = expl.triple(*trip)
        assert t.absent == pytest.approx(1.5) and t.present == pytest.approx(1.5) and t.index == pytest.approx(1.5)


def test_planted_classifier_log_odds_and_the_hybrid_with_a_triple():
    text = "the film was not bad at all , the plot was good but the acting was great"
    u = L.units(text)
    assert u.n == 16
    expl = quiet(L.explain, M.bag_classifier, text, removal="delete", target=1)
    assert expl.plan.method == "hybrid" and expl.media.output == "log-odds of class '1'"
    words = [w.lower() for w in u.labels]
    a, b, c = words.index("not"), words.index("bad"), words.index("all")
    t = expl.triple(a, b, c)
    assert t.absent == pytest.approx(1.5, abs=1e-12) and t.present == pytest.approx(1.5, abs=1e-12)
    assert t.index is None and t.extra_evaluations == 2
    # alone, full context and pair ends are exact for every model: compare with direct evaluation
    full = np.ones(u.n, bool)

    def v(keep):
        return M.bag_value([w for w, k in zip(words, keep) if k])
    for i in range(u.n):
        e = np.zeros(u.n, bool)
        e[i] = True
        f = full.copy()
        f[i] = False
        assert expl.alone[i] == pytest.approx(v(e) - v(np.zeros(u.n, bool)), abs=1e-12)
        assert expl.full_context[i] == pytest.approx(v(full) - v(f), abs=1e-12)


def test_one_word_and_unicode_texts():
    expl = quiet(L.explain, M.bag_scorer, "good")
    assert expl.values.tolist() == [1.0] and expl.media.n_players == 1
    text = "😀 not good 👍🏽 café"
    expl = quiet(L.explain, M.bag_scorer, text, removal="delete")
    check_against_table(expl, planted_table(L.units(text)))
    assert list(expl.feature_names) == ["😀", "not", "good", "👍🏽", "café"]


def test_output_scales_against_direct_computation():
    text = "the film was not good"

    def model(texts):                                      # 3 classes, logits
        v = M.bag_scorer(texts)
        return np.stack([0.3 * v, -v, np.full_like(v, 0.25)], axis=1)
    u = L.units(text)
    C = all_coalitions(u.n)
    S = model([L._render_delete(text, u.spans, c) for c in C])
    for output, f in [("logit", lambda z: z[:, 1]),
                      ("log_odds", lambda z: z[:, 1] - np.log(np.exp(z[:, 0]) + np.exp(z[:, 2]))),
                      ("probability", lambda z: np.exp(z[:, 1]) / np.exp(z).sum(axis=1))]:
        expl = quiet(L.explain, model, text, removal="delete", output=output, target=1,
                     class_names=["neg", "pos", "neu"])
        assert expl.media.output_params["target_label"] == "pos"
        check_against_table(expl, f(S)[T.bitmask(C).argsort()], tol=1e-12)
    # probabilities given by the model
    P = np.exp(S) / np.exp(S).sum(axis=1, keepdims=True)
    expl = quiet(L.explain, lambda t: (lambda z: np.exp(z) / np.exp(z).sum(1, keepdims=True))(model(t)), text,
                 removal="delete", target="pos", class_names=["neg", "pos", "neu"], scores="probability")
    lo = np.log(P[:, 1]) - np.log(P[:, 0] + P[:, 2])
    check_against_table(expl, lo, tol=1e-9)
    # the target is fixed once, on the full text: argmax there
    expl = quiet(L.explain, model, text, removal="delete")
    z_full = model([text])[0]
    assert expl.media.output_params["target"] == int(np.argmax(z_full))


# ================================================================== tiny BERT classifier, token-id masking
@pytest.fixture(scope="module")
def bert():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    tok = M.word_tokenizer()
    return tok, M.tiny_bert(tok)


def independent_masked_ids(tok, text, keep, mask_id):
    """Token ids of the text with the tokens inside absent words replaced, built without shapcub.language:
    words by a plain regex, tokens by the tokenizer, membership by character containment."""
    enc = tok(text, return_offsets_mapping=True)
    words = [m.span() for m in re.finditer(r"\w+", text)]
    ids = list(enc["input_ids"])
    for t, (a, b) in enumerate(enc["offset_mapping"]):
        if b <= a:
            continue
        for w, (s, e) in enumerate(words):
            if s <= a and b <= e and not keep[w]:
                ids[t] = mask_id
    return np.array(ids)


def run_one(model, ids):
    import torch
    with torch.inference_mode():
        out = model(input_ids=torch.as_tensor(ids)[None], attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                    token_type_ids=torch.zeros(1, len(ids), dtype=torch.long))
    return out.logits[0].double().numpy()


def log_odds(z, c):
    o = np.delete(z, c)
    return z[c] - (o.max() + np.log(np.exp(o - o.max()).sum()))


@torch_needed
def test_token_masking_equals_an_independent_construction(bert):
    tok, model = bert
    clf = L.from_transformers(model, tok)
    text = "the film was unbelievable , not good at all"
    expl = quiet(L.explain, clf, text, batch_size=5)
    n = expl.media.n_players
    assert n == 8 and expl.media.removal == "mask"
    for c in all_coalitions(n):
        got = L.model_input(expl, c)
        want = independent_masked_ids(tok, text, c, tok.mask_token_id)
        np.testing.assert_array_equal(got, want)
    shown = expl.media.render(np.array([1, 1, 1, 0, 1, 1, 1, 0], bool))
    assert shown == "the film was [MASK][MASK][MASK] , not good at [MASK]"


@torch_needed
def test_tiny_bert_values_pairs_and_triple_against_brute_force(bert):
    tok, model = bert
    clf = L.from_transformers(model, tok)
    text = "the film was not good but great"
    expl = quiet(L.explain, clf, text, batch_size=7)
    n = expl.media.n_players
    C = all_coalitions(n)
    c_t = expl.media.output_params["target"]
    full = run_one(model, independent_masked_ids(tok, text, np.ones(n, bool), tok.mask_token_id))
    assert c_t == int(np.argmax(full))
    table = np.array([log_odds(run_one(model, independent_masked_ids(tok, text, c, tok.mask_token_id)), c_t)
                      for c in C])
    check_against_table(expl, table, tol=2e-5, triple=(3, 4, 6))
    assert expl.n_model_calls == math.ceil(2 ** n / 7) + 1


@torch_needed
def test_mask_falls_back_to_the_unknown_token(bert):
    _, model = bert
    tok = M.word_tokenizer(mask=False)
    clf = L.from_transformers(model, tok)
    assert clf.mask_token == "[UNK]" and clf.mask_token_id == tok.unk_token_id
    expl = quiet(L.explain, clf, "not good at all")
    assert "unknown token" in expl.media.removal_words
    ids = L.model_input(expl, np.array([0, 1, 1, 1], bool))
    assert ids.tolist()[1] == tok.unk_token_id and ids.tolist()[0] == tok.cls_token_id


@torch_needed
def test_special_tokens_are_never_removed(bert):
    tok, model = bert
    expl = quiet(L.explain, L.from_transformers(model, tok), "good film")
    ids = L.model_input(expl, np.zeros(2, bool))
    assert ids.tolist() == [tok.cls_token_id, tok.mask_token_id, tok.mask_token_id, tok.sep_token_id]


@torch_needed
def test_padding_and_batch_size_do_not_change_classifier_scores(bert):
    import torch
    tok, model = bert
    clf = L.from_transformers(model, tok)
    texts = ["good", "the film was not good", "a very very very bad plot but great acting and it was so good",
             "not", "great !", "the acting"] * 6
    alone = np.stack([clf([t])[0] for t in texts])               # each scored alone, no padding
    for bs in (1, 5, 32):
        fb = shapcub.evaluation.FixedBatches(clf.with_padding(24), bs)
        np.testing.assert_allclose(fb(texts), alone, atol=1e-5, rtol=0)
    # the test has teeth: without the attention mask the padding would change the scores
    ids = tok(texts[0])["input_ids"] + [tok.pad_token_id] * 10
    with torch.inference_mode():
        no_mask = model(input_ids=torch.tensor([ids])).logits[0].numpy()
    assert np.abs(no_mask - alone[0]).max() > 1e-3


@torch_needed
@pytest.mark.parametrize("removal", ["mask", "delete"])
def test_explanation_does_not_depend_on_batch_size(bert, removal):
    tok, model = bert
    clf = L.from_transformers(model, tok)
    text = "the plot was not good but the acting was great"
    vals = [quiet(L.explain, clf, text, removal=removal, batch_size=bs).values for bs in (1, 5, 32)]
    np.testing.assert_allclose(vals[1], vals[0], atol=1e-5)
    np.testing.assert_allclose(vals[2], vals[0], atol=1e-5)


@torch_needed
def test_classifier_with_string_removal_scores_the_rendered_strings(bert):
    tok, model = bert
    clf = L.from_transformers(model, tok)
    text = "not good, the film"
    expl = quiet(L.explain, clf, text, removal="placeholder", placeholder="[MASK]", target="positive")
    C, raw = expl.coalition_table()
    direct = [log_odds(run_one(model, np.array(tok(expl.media.render(c))["input_ids"])), 2) for c in C]
    np.testing.assert_allclose(np.asarray(raw).reshape(-1), direct, atol=2e-5)
    assert expl.media.output == "log-odds of class 'positive'"


@torch_needed
def test_truncation_is_an_error_not_silent(bert):
    tok, model = bert
    clf = L.from_transformers(model, tok)
    long = " ".join(["good film"] * 40)                           # 80 words, 82 tokens > 64
    with pytest.raises(ValueError, match="truncated"):
        L.explain(clf, long)
    with pytest.raises(ValueError, match="truncated"):
        L.explain(clf, long, units=L.units(long, spans=[(0, 4)]), removal="delete")
    with pytest.raises(ValueError, match="truncated"):
        clf([long])


# ================================================================== tiny GPT: teacher-forced log-probability
@pytest.fixture(scope="module")
def gpt():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    tok = M.gpt_tokenizer()
    return tok, M.tiny_gpt(tok)


def direct_logprob(model, prompt_ids, answer_ids):
    """sum_t log p(a_t | prompt, a_<t): one unpadded forward pass per answer token."""
    import torch
    total = 0.0
    ids = list(prompt_ids)
    for a in answer_ids:
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([ids])).logits[0, -1].double()
        total += float(torch.log_softmax(logits, -1)[a])
        ids.append(int(a))
    return total


@torch_needed
def test_teacher_forced_logprob_equals_a_token_by_token_computation(gpt):
    tok, model = gpt
    lm = L.from_causal_lm(model, tok, answer=" very good", template="Review : {text} Sentiment :")
    assert len(lm.answer_ids) == 2
    texts = ["the film was not good", "great", "", "the acting was bad but the plot was great and it was so good"]
    got = lm(texts)
    for t, g in zip(texts, got):
        p = [tok.bos_token_id] + tok(lm.prompt(t))["input_ids"]
        assert g == pytest.approx(direct_logprob(model, p, lm.answer_ids), abs=2e-5)
    mean = L.from_causal_lm(model, tok, answer=" very good", template="Review : {text} Sentiment :", reduce="mean")
    np.testing.assert_allclose(mean(texts), got / 2, atol=1e-6)


@torch_needed
def test_left_padding_and_batch_size_do_not_change_lm_scores(gpt):
    tok, model = gpt
    lm = L.from_causal_lm(model, tok, answer=" positive")
    texts = ["good", "the film was not good at all", "bad", "the plot , the acting and the film were great"] * 9
    alone = np.array([lm([t])[0] for t in texts])
    for bs in (1, 5, 32):
        fb = shapcub.evaluation.FixedBatches(lm.with_padding(32), bs)
        np.testing.assert_allclose(fb(texts), alone, atol=1e-5, rtol=0)


@torch_needed
def test_causal_lm_explanation_against_brute_force(gpt):
    tok, model = gpt
    lm = L.from_causal_lm(model, tok, answer=" positive", template="Review : {text} Sentiment :")
    text = "The film was not good. The acting was great! It was bad. I love it. Yes."
    expl = quiet(L.explain, lm, text, unit="sentence", batch_size=6)
    assert expl.media.removal == "delete" and expl.media.player_kind == "sentence" and expl.media.n_players == 5
    u = L.units(text, unit="sentence")
    C = all_coalitions(u.n)
    table = []
    for c in C:
        prompt = "Review : " + L._render_delete(text, u.spans, c) + " Sentiment :"
        table.append(direct_logprob(model, [tok.bos_token_id] + tok(prompt)["input_ids"], lm.answer_ids))
    check_against_table(expl, np.array(table), tol=5e-5, triple=(0, 1, 2))
    assert L.model_input(expl, C[5]) == "Review : " + expl.media.render(C[5]) + " Sentiment :"
    assert "log-probability of the answer 'positive'" in expl.media.output


@torch_needed
def test_causal_lm_errors(gpt):
    tok, model = gpt
    with pytest.raises(ValueError, match="non-empty"):
        L.from_causal_lm(model, tok, answer="")
    with pytest.raises(ValueError, match="{text}"):
        L.from_causal_lm(model, tok, answer=" yes", template="no slot")
    with pytest.raises(ValueError, match="reduce"):
        L.from_causal_lm(model, tok, answer=" yes", reduce="max")
    lm = L.from_causal_lm(model, tok, answer=" yes")
    with pytest.raises(ValueError, match="causal language model"):
        L.explain(lm, "not good", removal="mask")
    nobos = L.from_causal_lm(model, M.gpt_tokenizer(bos=False), answer=" yes")
    with pytest.raises(ValueError, match="template"):
        nobos([""])
    with pytest.raises(ValueError, match="truncated"):
        lm([" ".join(["good"] * 70)])


# ================================================================== long texts, errors, words and notes
def test_very_long_text_is_refused_with_a_suggestion():
    text = " ".join(f"good{i}" for i in range(100))
    with pytest.raises(BudgetError, match="unit='sentence'"):
        L.explain(M.bag_scorer, text)
    sentences = ". ".join(f"Sentence {i} is good" for i in range(8)) + "."
    expl = quiet(L.explain, M.bag_scorer, sentences, unit="sentence")
    assert expl.media.n_players == 8 and expl.media.removal == "delete"


def test_clear_errors():
    s = M.bag_scorer
    cases = [
        (lambda: L.explain(s, 3), TypeError, "str"),
        (lambda: L.explain("model", "a b"), TypeError, "callable"),
        (lambda: L.explain(s, "a b", removal="mask"), ValueError, "classifier adapter"),
        (lambda: L.explain(s, "a b", removal="blur"), ValueError, "removal"),
        (lambda: L.explain(s, "a b", removal="delete", placeholder="x"), ValueError, "placeholder"),
        (lambda: L.explain(s, "a b", units=L.units("c d")), ValueError, "another text"),
        (lambda: L.explain(s, "a b", unit="phrase"), ValueError, "unit"),
        (lambda: L.explain(s, "a b", output="odds"), ValueError, "output"),
        (lambda: L.explain(s, "a b", target=1), ValueError, "one number per text"),
        (lambda: L.explain(M.bag_classifier, "a b", target=5), ValueError, "out of range"),
        (lambda: L.explain(M.bag_classifier, "a b", target="pos"), ValueError, "class name"),
        (lambda: L.explain(M.bag_classifier, "a b", class_names=["x"]), ValueError, "class_names"),
        (lambda: L.explain(M.bag_classifier, "a b", output="logit", scores="probability"), ValueError, "logits"),
        (lambda: L.explain(s, "a b", batch_size=0), ValueError, "batch_size"),
        (lambda: L.explain(s, ""), ValueError, "empty"),
        (lambda: L.explain(s, "?!"), ValueError, "punctuation"),
    ]
    for call, exc, msg in cases:
        with pytest.raises(exc, match=msg):
            call()


def test_echo_notes_and_wording_name_the_game():
    expl = quiet(L.explain, M.bag_classifier, "the film was not good", target=1)
    echo = " ".join(repr(expl).split())
    for part in ("players 5 words, punctuation kept as is", "removal absent words replaced by '…'",
                 "output log-odds of class '1'", CLAUSE):
        assert part in echo
    assert wording_violations(repr(expl)) == [] and wording_violations(str(expl)) == []
    for view in ("plot", "bars", "arcs", "pair", "triple", "triples"):
        text = " ".join(notes.local_notes(expl, view).split())
        assert "Players: 5 words" in text and "Removal: absent words replaced by '…'" in text and CLAUSE in text
        assert wording_violations(text) == [], view


@pytest.mark.parametrize("removal", ["delete", "placeholder"])
def test_save_and_load_rebuild_the_same_render(tmp_path, removal):
    text = "the film was not bad at all"
    expl = quiet(L.explain, M.bag_scorer, text, removal=removal)
    path = tmp_path / "e.npz"
    expl.save(path)
    back = shapcub.load(path)
    assert back.media.removal == removal and back.media.input == text
    np.testing.assert_array_equal(back.media.players, expl.media.players)
    for c in all_coalitions(7)[::7]:
        assert back.media.render(c) == expl.media.render(c)
    np.testing.assert_array_equal(back.values, expl.values)


@torch_needed
def test_save_and_load_of_a_masked_explanation(tmp_path, bert):
    tok, model = bert
    expl = quiet(L.explain, L.from_transformers(model, tok), "the film was unbelievable")
    path = tmp_path / "m.npz"
    expl.save(path)
    back = shapcub.load(path)
    for c in all_coalitions(4):
        assert back.media.render(c) == expl.media.render(c)
        np.testing.assert_array_equal(L.model_input(back, c), L.model_input(expl, c))


def test_renderer_is_none_for_other_media_and_unknown_removals():
    from shapcub._types import MediaInfo
    m = MediaInfo(modality="text", input="a b", players=np.array([[0, 1], [2, 3]]), player_labels=("a", "b"),
                  player_kind="word", player_params={}, removal="callable", removal_params={}, output="o",
                  output_params={})
    assert L.renderer(m) is None and L.renderer(object()) is None


def test_explain_text_alias_and_lazy_imports():
    assert shapcub.explain_text is L.explain
    code = ("import sys, shapcub.language, shapcub\n"
            "print(sorted(k for k in ('torch', 'transformers', 'tokenizers', 'matplotlib') if k in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert out.stdout.strip() == "[]"


def test_missing_torch_gives_the_optional_dependency_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(OptionalDependencyError, match="torch"):
        L._torch()


# ================================================================== a real checkpoint (slow; only when cached)
SST2 = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"   # Apache-2.0, 268 MB; tests never download


@pytest.mark.slow
def test_real_sst2_classifier_against_brute_force_when_cached():
    pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    try:
        tok = tr.AutoTokenizer.from_pretrained(SST2, local_files_only=True)
        model = tr.AutoModelForSequenceClassification.from_pretrained(SST2, local_files_only=True)
    except Exception:                                        # noqa: BLE001
        pytest.skip(f"{SST2} is not in the local Hugging Face cache (tests never download weights)")
    clf = L.from_transformers(model, tok)
    text = "The film was not good at all."
    expl = quiet(L.explain, clf, text, target="POSITIVE", batch_size=16)
    n = expl.media.n_players
    C = all_coalitions(n)
    import torch
    table = []
    for c in C:
        ids = L.model_input(expl, c)
        with torch.inference_mode():
            z = model(input_ids=torch.as_tensor(ids)[None]).logits[0].double().numpy()
        table.append(z[1] - z[0])
    check_against_table(expl, np.array(table), tol=1e-4)
