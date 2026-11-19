"""Regression tests of the media figures.

Items: 1 user names in the figures, 2 elision of the text cards, 3 deletion marks, 4 one x scale for the
pair and triple blocks of the composites, 5 rows by name and name tags in the text, 6 tight saving, 7 the
caller's layout engine, 8 compare_cards, 9 one number rule in a card, 10 one article before the output
words.
"""
from __future__ import annotations

import io
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import shapcub  # noqa: E402
from shapcub import language as L  # noqa: E402
from shapcub import media_plots as MP  # noqa: E402
from shapcub._common import fmt_levels  # noqa: E402

import _artists  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

ROOT = Path(__file__).resolve().parents[1]
TRIPLE = ("sister", "employers", "cities")
CATS = ("left cat", "right cat")


def draw(fn, *a, **kw):
    kw.setdefault("notes", False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def close(fig):
    import matplotlib.pyplot as plt
    plt.close(fig)


def texts_of(fig) -> list[str]:
    return [t.get_text() for t in _artists.visible_texts(fig)]


# ------------------------------------------------------------------ small planted texts
SENTS = ["Alpha came first.", "Bravo came next.", "Charlie came third.", "Delta came fourth.", "Echo came fifth.",
         "Foxtrot came sixth.", "Golf came seventh.", "Hotel came eighth.", "India came ninth.", "Juliet came last."]


def sentence_expl(n: int = 10, names: bool = False, removal: str = "delete", score=None):
    text = " ".join(SENTS[:n])
    nm = tuple(s.split()[0].lower() for s in SENTS[:n]) if names else None
    U = L.units(text, unit="sentence", names=nm)

    def f(texts):
        return np.array([1.0 * ("Charlie" in t) + 2.0 * ("Charlie" in t and "Hotel" in t) - 0.5 * ("Bravo" in t)
                         for t in texts])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return shapcub.explain_text(score or f, text, U, removal=removal)


WORDS40 = " ".join(f"w{k:02d}" for k in range(1, 41))


@pytest.fixture(scope="module")
def words40():
    def f(texts):
        return np.array([1.0 * ("w10" in t.split()) * ("w30" in t.split()) + 0.3 * ("w10" in t.split())
                         for t in texts])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return shapcub.explain_text(f, WORDS40, removal="delete")


# ================================================================== 1. names
def test_default_names_add_no_chip_key():
    pytest.importorskip("skimage")
    img = np.random.default_rng(0).random((24, 32, 3))
    P = shapcub.image.players(img, method="grid", k=(2, 2))
    expl = quiet(shapcub.explain_image, lambda b: b[:, :, :16].mean(axis=(1, 2, 3)), img, P, removal="grey")
    fig = draw(expl.plot.overlay)
    assert [a for a in _artists.artists(fig, "overlay", "legend") if getattr(a, "get_text", lambda: "")() == "1"] == []
    close(fig)
    fig = draw(expl.plot.pair, 0, 1)
    assert _artists.artists(fig, "pair", "label", (0, 1))[0].get_text() == "only 1"
    close(fig)


# ================================================================== 2. elision
def _parts(s: str) -> list[str]:
    return [p.strip() for p in s.split("[…]") if p.strip()]


def test_context_counts_words_for_word_units(words40):
    spec = MP._card_spec(words40, ("w10", "w30"), "pair", 2)
    rows = [r[0] for r in spec["rows"]]
    assert rows[7] == "[…] w08 w09 w10 w11 w12 […] w28 w29 w30 w31 w32 […]"     # both, others present
    assert rows[4] == "[…] w08 w09 w11 w12 […] w28 w29 w31 w32 […]"             # neither: around the deletions
    assert rows[1] == "w10" and rows[0] == ""                                   # others absent: nothing to shorten
    assert MP._card_spec(words40, ("w10", "w30"), "pair", 0)["rows"][4][0] == "[…]"
    edge = MP._card_spec(words40, ("w02", "w39"), "pair", 2)["rows"][7][0]
    assert edge == "w01 w02 w03 w04 […] w37 w38 w39 w40"                        # no ellipsis where nothing is out
    assert all(s == spec["strings"][r] for r, s in enumerate(spec["strings"]))     # the inputs stay exact


def test_context_counts_units_for_sentence_units():
    expl = sentence_expl(10)
    spec = MP._card_spec(expl, ("sentence 3", "sentence 8"), "pair", 1)
    rows = [r[0] for r in spec["rows"]]
    S = SENTS
    assert rows[7] == f"[…] {S[1]} {S[2]} {S[3]} […] {S[6]} {S[7]} {S[8]} […]"
    assert rows[4] == f"[…] {S[1]} {S[3]} […] {S[6]} {S[8]} […]"
    assert rows[5] == f"[…] {S[1]} {S[2]} {S[3]} […] {S[6]} {S[8]} […]"
    assert spec["strings"][7] == " ".join(S)
    with pytest.raises(ValueError, match="units"):
        MP._card_spec(expl, ("sentence 3", "sentence 8"), "pair", -1)


# ================================================================== 3. deletion marks
def test_deletion_marks_only_where_a_unit_of_the_group_was_deleted():
    expl = sentence_expl(4, names=True)
    fig = draw(expl.plot.pair, "bravo", "delta", width=6.5)
    carets = _artists.artists(fig, "pair", "key")
    per_row = {r: sum(1 for a in carets if a.get_gid().startswith(f"shapcub/pair/key/deleted,{r},")) for r in range(8)}
    assert per_row == {0: 0, 1: 1, 2: 1, 3: 0, 4: 2, 5: 1, 6: 1, 7: 0}
    said = [a.get_text() for a in _artists.artists(fig, "pair", "label") if a.get_gid().endswith("deleted")]
    assert said == ["every other sentence deleted"]
    legend = _artists.artists(fig, "pair", "legend")
    assert "sentence deleted here" in [a.get_text() for a in legend if hasattr(a, "get_text")]
    assert any(a.get_gid().endswith(",glyph") for a in legend)
    assert all(s == expl.media.render(c) for s, c in zip(fig.card["inputs"], fig.card["coalitions"]))
    close(fig)
    # no deletion: no key, no marks
    fig = draw(sentence_expl(4, names=True, removal="placeholder").plot.pair, "bravo", "delta")
    assert _artists.artists(fig, "pair", "key") == [] and _artists.artists(fig, "pair", "legend") == []
    close(fig)


# ================================================================== 4. one x scale for pairs and triples
def _panel(fig, view):
    return _artists.artists(fig, view, "absent")[0].axes


def test_image_composite_pairs_and_triples_share_one_scale():
    if True:
        img = np.random.default_rng(1).random((32, 32, 3))
        P = shapcub.image.players(img, method="grid", k=(2, 3))

        def f(b):                                      # a strong pair and a weaker triple of segments
            m = [b[:, r * 16:(r + 1) * 16, c * 11:(c + 1) * 11].mean(axis=(1, 2, 3)) for r in range(2) for c in range(3)]
            return 40 * m[0] * m[5] + 6 * m[1] * m[3] * m[4] + m[2]
        expl = quiet(shapcub.explain_image, f, img, P, removal="black")
    fig = draw(expl.plot, triples=True, width=6.5)
    a, b = _panel(fig, "plot"), _panel(fig, "triples")
    assert a.get_xlim() == pytest.approx(b.get_xlim())
    assert list(a.get_xticks()) == pytest.approx(list(b.get_xticks()))
    assert a.get_position().width == pytest.approx(b.get_position().width)
    close(fig)


# ================================================================== 5. rows by name, names tagged in the text
def test_named_units_label_rows_by_name_and_tag_the_text():
    named, plain = sentence_expl(10, names=True), sentence_expl(10)
    fig = draw(named.plot, width=6.5)
    assert not [a for a in _artists.artists(fig, "ledger", "label") if ",excerpt," in a.get_gid()]
    tags = {a.get_gid(): a.get_text() for a in _artists.artists(fig, "text", "label") if "/tag," in a.get_gid()}
    assert sorted(tags.values()) == sorted(named.feature_names)
    L1 = fig._shapcub_text_layout
    close(fig)
    fig = draw(plain.plot, width=6.5)
    assert [a for a in _artists.artists(fig, "ledger", "label") if ",excerpt," in a.get_gid()]
    assert not [a for a in _artists.artists(fig, "text", "label") if "/tag," in a.get_gid()]
    L2 = fig._shapcub_text_layout
    close(fig)
    # the tags take room above the lines only: the words keep their places
    assert [(f.a, f.b, f.line, round(f.x, 9)) for f in L1.frags] == [(f.a, f.b, f.line, round(f.x, 9)) for f in L2.frags]


# ================================================================== 6. tight saving keeps everything
def _ink(fig, **kw):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=60, facecolor="white", **kw)
    buf.seek(0)
    import matplotlib.pyplot as plt
    a = plt.imread(buf)[:, :, :3]
    ink = np.abs(a - 1.0).sum(axis=2) > 0.12
    rows, cols = np.where(ink.any(axis=1))[0], np.where(ink.any(axis=0))[0]
    return rows[0], rows[-1], cols[0], cols[-1], ink.shape


# ================================================================== 7. the caller's figure keeps its layout
# ================================================================== 8. compare_cards
def test_compare_cards_of_two_text_explanations():
    def pos(texts):
        return np.array([2.0 * ("Charlie" in t) - 1.0 * ("Bravo" in t) + 0.5 * ("Bravo" in t and "Charlie" in t)
                         for t in texts])

    def neg(texts):
        return np.array([1.0 * ("Bravo" in t) * ("Charlie" in t) - 0.25 * ("Alpha" in t) for t in texts])
    a = sentence_expl(4, names=True, score=pos)
    b = sentence_expl(4, names=True, score=neg)
    fig = draw(shapcub.compare_cards, [a, b], ("bravo", "charlie"), width=6.5)
    assert [c["absent"] for c in fig.cards] == pytest.approx([0.5, 1.0])
    for e, expl in enumerate((a, b)):
        for r, c in enumerate(fig.cards[e]["coalitions"]):
            assert expl.media.render(c) == MP._card_spec(expl, ("bravo", "charlie"), "pair", None)["strings"][r]
    flat = " ".join(texts_of(fig))
    assert "Every other sentence absent" in flat and "sentence deleted here" in flat
    assert _artists.overlapping_texts(fig) == [] and _artists.texts_outside(fig) == []
    close(fig)


# ================================================================== 9. one number rule in a card
def test_card_numbers_follow_the_decimals_of_the_cells():
    assert MP._card_num(15.623, 2) == "+15.6"          # at most 3 significant digits
    assert MP._card_num(-4.7043, 3) == "−4.70"
    assert MP._card_num(10.71, 2) == "+10.7"
    assert MP._card_num(0.5, 2) == "+0.50"             # the cells' decimals
    assert MP._card_num(0.00123, 3) == "+0.0012"       # at least 2 significant digits (fmt_sig's rule)
    assert MP._card_num(1e-20, 3) == "0" and MP._card_num(0.0, 2) == "0"
    assert MP._card_num(-1234.5, 0) == "−1230"
    assert MP._card_num(2.5, None) == "+2.50"           # cells by significant figures: 3 of them
    assert MP._card_decimals([2.54, 4.67, -2.25, 10.71]) == 2


# ================================================================== 10. one article before the output words
