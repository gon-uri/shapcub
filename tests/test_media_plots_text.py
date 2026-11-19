"""The text figures ("Text"): the composite (highlighted text, pair ledger, triples), arcs,
the pair card and the triple card (shapcub/media_plots.py, text section).

Everything is read back from the drawn artists (by their gids) and compared with numbers recomputed from
the definitions: fills and bars against the values, arcs against the units they join, the cards against
media.render of the stated coalitions and the planted scorer run on those strings. Layout: no text
overlaps another or leaves the figure, at 6, 14, 30 and 60 units, at the default width, 6.5 and 3.3 in,
light and dark, clean and annotated. No network, no downloaded weights (tests/_media_models.py).
"""
from __future__ import annotations

import itertools
import re
import warnings

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import shapcub  # noqa: E402
from shapcub import language as L  # noqa: E402
from shapcub import media_plots as MP  # noqa: E402
from shapcub import style as S  # noqa: E402
from shapcub._common import fmt_levels, fmt_sig, wording_violations  # noqa: E402

import _artists  # noqa: E402
import _media_models as M  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

CLAUSE = "for the game defined by these players, this removal and this output"
LONG = ("The acting was good and the music was great, but the plot was not good at all and the film felt "
        "very long. I wanted to like it, because the cast is strong and the photography is beautiful in every "
        "single scene. Still, the story never decides what it wants to be, the dialogue is flat, and the end "
        "is not bad at all for a film this long.")
TEXTS = {
    6: "not good at all, really bad",
    14: "The acting was good, but the plot was not good at all and slow.",
    30: " ".join(LONG.split()[:30]),
    60: " ".join(LONG.split()[:60]),
}


def explain(text, removal="placeholder", **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return shapcub.explain_text(M.bag_classifier, text, removal=removal, target=1,
                                    max_predictions=kw.pop("max_predictions", 60_000), **kw)


@pytest.fixture(scope="module")
def ex():
    out = {n: explain(t) for n, t in TEXTS.items()}
    for n in out:
        assert len(out[n].feature_names) == n, (n, out[n].feature_names)
    return out


@pytest.fixture(scope="module")
def e14d():
    return explain(TEXTS[14], removal="delete")


def draw(fn, *a, **kw):
    kw.setdefault("notes", False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def boxes(fig, arts):
    fig.draw_without_rendering()
    r = fig._get_renderer()
    return [a.get_window_extent(r) for a in arts]


def reading_order(fig, arts):
    """The strings of `arts` in reading order (lines top-down by their centre, then left to right), joined
    with one space where two neighbours do not touch, and the line count."""
    bb = boxes(fig, arts)
    items = sorted(zip(bb, arts), key=lambda p: (-round((p[0].y0 + p[0].y1) / 2, 0), p[0].x0))
    lines: list[list] = []
    for b, a in items:
        yc = (b.y0 + b.y1) / 2
        if lines and abs(yc - lines[-1][0]) < 0.3 * b.height:
            lines[-1][1].append((b, a))
        else:
            lines.append([yc, [(b, a)]])
    words = []
    for _, row in lines:
        row.sort(key=lambda p: p[0].x0)
        cur = ""
        for k, (b, a) in enumerate(row):
            if k and b.x0 - row[k - 1][0].x1 > 0.5:
                words.append(cur)
                cur = ""
            cur += a.get_text()
        words.append(cur)
    return " ".join(w for w in words if w), len(lines)


def layout_ok(fig):
    assert _artists.overlapping_texts(fig) == []
    assert _artists.texts_outside(fig) == []


def text_arts(fig, view="text"):
    return _artists.artists(fig, view, "label")


def unit_box(fig, i, view="text"):
    """Display box of unit i's first drawn fragment."""
    arts = _artists.artists(fig, view, "label", ("unit", i, 0))
    assert len(arts) == 1
    return boxes(fig, arts)[0]


# ------------------------------------------------------------------ the composite: text, fills, bars
@pytest.mark.parametrize("n", [6, 14, 30, 60])
def test_every_word_drawn_once_and_in_order(ex, n):
    fig = draw(ex[n].plot)
    s, _ = reading_order(fig, text_arts(fig))
    assert s == " ".join(TEXTS[n].split())
    units = [a for a in text_arts(fig) if "/unit," in a.get_gid()]
    keys = {a.get_gid() for a in units}
    assert len(keys) == len(units)                      # no fragment twice
    drawn = sorted({int(g.split("/")[3].split(",")[1]) for g in keys})
    assert drawn == list(range(n))                       # every unit drawn
    for a in text_arts(fig):                             # units in ink, the rest (punctuation) muted
        want = S.TOKENS["light"].ink if "/unit," in a.get_gid() else S.TOKENS["light"].muted
        assert _artists.hex_colour(a.get_color()) == want.lower()


@pytest.mark.parametrize("n", [14, 60])
def test_lines_do_not_overlap_and_fit_the_width(ex, n):
    for width in (None, 3.3):
        fig = draw(ex[n].plot, width=width)
        bb = boxes(fig, text_arts(fig))
        ys = sorted({round((b.y0 + b.y1) / 2, 1) for b in bb})
        assert len(ys) >= (3 if n == 60 else 2 if width else 1)
        for b1, b2 in itertools.combinations(bb, 2):     # different lines never overlap in y
            if abs((b1.y0 + b1.y1) - (b2.y0 + b2.y1)) / 2 > 0.3 * b1.height:
                assert min(b1.y1, b2.y1) - max(b1.y0, b2.y0) <= 0.5
        W = fig.bbox.width
        margin = S.MARGIN * fig.dpi
        assert all(margin - 1 <= b.x0 and b.x1 <= W - margin + 1 for b in bb)


def test_fills_and_bars_encode_the_values_on_one_scale(ex):
    expl = ex[14]
    fig = draw(expl.plot)
    t = S.TOKENS["light"]
    v = np.array([0.0 if abs(x) < 1e-9 else x for x in expl.values])
    vmax = np.abs(v).max()
    lengths = {}
    for i in range(len(v)):
        fills = _artists.artists(fig, "text", "tile", ("unit", i, 0))
        bars = _artists.artists(fig, "text", "net", ("unit", i))
        if v[i] == 0:
            assert not fills and not bars
            continue
        want = S.mix(S.direction_colour(t, v[i]), t.surface, 0.6 * abs(v[i]) / vmax)
        assert len(fills) == 1 and _artists.hex_colour(fills[0].get_facecolor()) == want.lower()
        fb, ub = boxes(fig, fills + [_artists.artists(fig, "text", "label", ("unit", i, 0))[0]])
        assert fb.x0 <= ub.x0 + 0.5 and ub.x1 <= fb.x1 + 0.5          # the fill holds its unit
        assert len(bars) == 1
        assert _artists.hex_colour(bars[0].get_facecolor()) == S.direction_colour(t, v[i]).lower()
        bb = boxes(fig, bars)[0]
        lengths[i] = bb.width
        assert abs(bb.x0 - ub.x0) < 1.0                                  # starts at the unit's left edge
        zero = boxes(fig, _artists.artists(fig, "text", "zero", ("unit", i, 0)))[0]
        if v[i] > 0:
            assert bb.y0 >= zero.y0 - 0.5                                # above the zero line
        else:
            assert bb.y1 <= zero.y1 + 0.5                                # below it
    ratio = [lengths[i] / abs(v[i]) for i in lengths]
    assert max(ratio) / min(ratio) < 1.01                                # one scale for every unit
    big = max(lengths, key=lambda i: abs(v[i]))
    full = MP._bar_full(expl.media, v, vmax, S.Scale())                # the adaptive scale, within its bounds
    assert S.Scale().inch(MP._T_PX["bar_min"]) - 1e-9 <= full <= S.Scale().inch(MP._T_PX["bar_max"]) + 1e-9
    assert abs(lengths[big] - full * fig.dpi) < 1.0
    # a bar never runs under another unit's bar (bars of one line: their centres within 12 px)
    bb = [boxes(fig, _artists.artists(fig, "text", "net", ("unit", i)))[0] for i in lengths]
    for b1, b2 in itertools.combinations(bb, 2):
        if abs((b1.y0 + b1.y1) - (b2.y0 + b2.y1)) / 2 < 12:
            assert min(b1.x1, b2.x1) - max(b1.x0, b2.x0) <= 0.5


def test_a_sentence_is_highlighted_on_every_line_it_spans():
    expl = explain(LONG, unit="sentence")
    fig = draw(expl.plot, width=3.3)
    v = expl.values
    i = int(np.argmax(np.abs(v)))
    L_ = fig._shapcub_text_layout
    lines = {ln for ln, _, _ in L_.unit_boxes(i)}
    assert len(lines) >= 2
    fills = [a for a in _artists.artists(fig, "text", "tile") if a.get_gid().split("/")[3].startswith(f"unit,{i},")]
    assert len(fills) == len(lines)


def test_key_states_the_scale(ex):
    expl = ex[14]
    fig = draw(expl.plot)
    vmax = float(np.abs(expl.values).max())
    texts = [a.get_text() for a in _artists.artists(fig, "text", "legend") if hasattr(a, "get_text")]
    assert fmt_sig(vmax, 2, signed=True) in texts and fmt_sig(-vmax, 2, signed=True) in texts
    ref = [a for a in _artists.artists(fig, "text", "legend", (1, "value"))][0]
    key_bar = _artists.artists(fig, "text", "legend", (1, "glyph"))[0]
    big = max(range(len(expl.values)), key=lambda i: abs(expl.values[i]))
    bar = _artists.artists(fig, "text", "net", ("unit", big))[0]
    w_key, w_big = boxes(fig, [key_bar, bar])
    assert abs(w_key.width / w_big.width - float(ref.get_text()) / vmax) < 0.01


# ------------------------------------------------------------------ the pair ledger
def test_ledger_rows_numbers_and_excerpts(ex):
    expl = ex[14]
    fig = draw(expl.plot, top=4)
    from shapcub import plots
    rows, _ = plots._pair_items(expl, 4, 0.9)
    assert rows
    for r in rows:
        key = (r["i"], r["j"])
        for role in ("absent", "present", "index"):
            got = _artists.artists(fig, "ledger", role, (*key, "value"))[0].get_text()
            assert got == fmt_sig(r[role], 2, signed=True)
        names = _artists.artists(fig, "ledger", "label", (*key, "names"))[0].get_text()
        assert names == f"{expl.feature_names[r['i']]} × {expl.feature_names[r['j']]}"
        marks = [a.get_text() for a in _artists.artists(fig, "ledger", "label")
                 if a.get_gid().startswith(f"shapcub/ledger/label/{r['i']},{r['j']},excerpt") and a.get_gid().endswith("mark")]
        want = [expl.media.input[slice(*expl.media.players[u])] for u in key]
        assert marks == want                              # the two units marked, in text order
        absent = _artists.artists(fig, "ledger", "absent", key)[0]
        assert np.isclose(absent.get_xdata()[0], r["absent"])
        tick = _artists.artists(fig, "ledger", "index", key)[0]
        assert np.isclose(tick.get_xdata()[0], r["index"])


def test_excerpt_fits_and_marks_repeated_words_at_their_place():
    text = "good acting, good music, and a good plot, but not good at all"
    spans = L.units(text).spans
    for room in (0.8, 1.5, 3.0):
        size = S.Scale().size("value")
        ps = MP._excerpt(text, spans, (9, 10), room, size)
        w = sum(S.text_width(s, size, "semibold" if k == "mark" else "normal") for s, k in ps if k != "space")
        assert w <= room + 1e-6
        assert [s for s, k in ps if k == "mark"] == ["not", "good"]
    ps = MP._excerpt(text, spans, (9, 10), 3.0, S.Scale().size("value"))
    flat = "".join(" " if k == "space" else s for s, k in ps)
    assert "but not good at all" in flat


def test_triples_block(ex):
    pytest.importorskip("pandas", reason="the check reads expl.interactions() as a pandas DataFrame")
    expl = ex[6]
    fig = draw(expl.plot, triples=True, top_triples=2)
    tab = expl.interactions(order=3, top=2)
    groups = [tuple(p) for p in tab["players"]]
    for g, (_, r) in zip(groups, tab.iterrows()):
        if max(abs(r["absent"]), abs(r["present"])) < 1e-9:
            continue
        got = _artists.artists(fig, "triples", "absent", (*g, "value"))[0].get_text()
        assert got == fmt_sig(r["absent"], 2, signed=True)
        assert _artists.artists(fig, "triples", "index", (*g, "value"))[0].get_text() == \
            fmt_sig(r["index"], 2, signed=True)
    assert "three-way interaction with others absent" in " ".join(fig.notes.split())


# ------------------------------------------------------------------ arcs
def _arc_ends(fig, key):
    line = _artists.artists(fig, "arcs", "connector", key)[0]
    xy = line.get_transform().transform(np.column_stack([line.get_xdata(), line.get_ydata()]))
    return xy[0], xy[-1]


@pytest.mark.parametrize("width", [None, 3.3])
def test_arcs_end_on_their_units(ex, width):
    expl = ex[30]
    fig = draw(expl.plot.arcs, width=width, top=6)
    keys = [a.get_gid().split("/")[3] for a in _artists.artists(fig, "arcs", "connector")]
    assert keys
    P = np.asarray(expl.pair_index)
    for k in keys:
        parts = k.split(",")
        a, b = int(parts[0]), int(parts[1])
        ends = _arc_ends(fig, tuple([a, b] + parts[2:]))
        if len(parts) == 2:
            on = [(ends[0], a), (ends[1], b)]
        else:
            on = [(ends[0], a)] if parts[2] == "out" else [(ends[1], b)]
        for (x, y), u in on:
            ub = unit_box(fig, u, "arcs")
            assert ub.x0 - 0.5 <= x <= ub.x1 + 0.5
            assert ub.y1 - 2 <= y <= ub.y1 + 12          # just above the unit's text
        lab = _artists.artists(fig, "arcs", "value", tuple([a, b] + parts[2:]))[0].get_text()
        assert lab.startswith(fmt_sig(P[a, b], 2, signed=True))
        colour = _artists.artists(fig, "arcs", "connector", tuple([a, b] + parts[2:]))[0].get_color()
        assert _artists.hex_colour(colour) == S.direction_colour(S.TOKENS["light"], P[a, b]).lower()
    layout_ok(fig)


def test_arc_width_is_proportional_to_the_index(ex):
    expl = ex[14]
    fig = draw(expl.plot.arcs)
    P = np.asarray(expl.pair_index)
    lines = _artists.artists(fig, "arcs", "connector")
    big = np.abs(P).max()
    for ln in lines:
        a, b = (int(x) for x in ln.get_gid().split("/")[3].split(",")[:2])
        assert np.isclose(ln.get_linewidth(), S.Scale().pt(1.0 + 3.0 * abs(P[a, b]) / big))


def test_arcs_between_lines_are_two_halves(ex):
    expl = ex[60]
    fig = draw(expl.plot.arcs, width=3.3)
    keys = [a.get_gid().split("/")[3] for a in _artists.artists(fig, "arcs", "connector")]
    outs = {k.rsplit(",", 1)[0] for k in keys if k.endswith(",out")}
    ins = {k.rsplit(",", 1)[0] for k in keys if k.endswith(",in")}
    assert outs and outs == ins
    assert "two halves" in fig.notes


# ------------------------------------------------------------------ cards
def scorer_output(s: str) -> float:
    return float(M.bag_classifier([s])[0, 1] - M.bag_classifier([s])[0, 0])


@pytest.mark.parametrize("removal", ["placeholder", "delete"])
def test_pair_card_shows_the_rendered_inputs_and_their_outputs(removal):
    expl = explain(TEXTS[14], removal=removal)
    i, j = expl.feature_names.index("not"), expl.feature_names.index("good (10)")
    fig = draw(expl.plot.pair, "not", "good (10)")
    from shapcub import higher
    C, _ = higher.group_coalitions(len(expl.feature_names), [i, j])
    card = fig.card
    np.testing.assert_array_equal(card["coalitions"], C)
    outs = []
    for r in range(8):
        s = expl.media.render(C[r])
        assert card["inputs"][r] == s
        drawn = [a for a in _artists.artists(fig, "pair", "label") if a.get_gid().startswith(f"shapcub/pair/label/row,{r},")
                 and not a.get_gid().endswith(("name", "empty"))]
        got, _ = reading_order(fig, drawn)
        assert got == " ".join(s.split())
        outs.append(scorer_output(s))                     # the model on the string, recomputed
        assert outs[-1] == card["outputs"][r]
    printed = [_artists.artists(fig, "pair", "column", ("output", r))[0].get_text() for r in range(8)]
    assert printed == fmt_levels(outs)
    absent = outs[3] - outs[1] - outs[2] + outs[0]
    present = outs[7] - outs[5] - outs[6] + outs[4]
    assert np.isclose(absent, expl.pair_absent[i, j]) and np.isclose(present, expl.pair_present[i, j])
    dec = MP._card_decimals(outs)                         # printed with the cells' decimals (2-3 significant)
    assert _artists.artists(fig, "pair", "index", ("interaction", 0))[0].get_text() == MP._card_num(absent, dec)
    assert _artists.artists(fig, "pair", "index", ("interaction", 1))[0].get_text() == MP._card_num(present, dec)
    if removal == "delete":                               # a deletion mark where units were deleted
        assert _artists.artists(fig, "pair", "key")
    layout_ok(fig)


def test_pair_card_marks_the_pair_and_mutes_what_the_removal_made():
    expl = explain(TEXTS[14])
    fig = draw(expl.plot.pair, "not", "good (10)")
    both = [a for a in _artists.artists(fig, "pair", "label") if a.get_gid().startswith("shapcub/pair/label/row,3,")]
    t = S.TOKENS["light"]
    bold = [a.get_text() for a in both if a.get_fontweight() not in ("normal", 400)]
    assert bold == ["not", "good"]
    for a in both:
        if a.get_text().startswith("…"):
            assert _artists.hex_colour(a.get_color()) == t.muted.lower()


def test_masked_card_shows_the_mask_token_as_the_model_received_it():
    for mod in ("torch", "transformers", "tokenizers"):
        pytest.importorskip(mod, reason="torch, transformers and tokenizers are needed for the adapter tests")
    tok = M.word_tokenizer()
    model = M.tiny_bert(tok)
    clf = L.from_transformers(model, tok)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expl = shapcub.explain_text(clf, "the film was not good at all", target=0)
    fig = draw(expl.plot.pair, "not", "good")
    for r, c in enumerate(fig.card["coalitions"]):
        assert fig.card["inputs"][r] == expl.media.render(c)
    assert "[MASK]" in fig.card["inputs"][0]
    assert "masked with [MASK]" in fig.notes.replace("\n", " ") or "[MASK]" in fig.notes


def test_triple_card_against_the_triple_record(e14d):
    expl = e14d
    tr = expl.triple("not", "good (10)", "plot")
    fig = draw(expl.plot.triple, "not", "good (10)", "plot")
    np.testing.assert_array_equal(fig.card["coalitions"], tr.coalitions)
    np.testing.assert_array_equal(fig.card["outputs"], tr.outputs)
    for r in range(16):
        assert fig.card["inputs"][r] == expl.media.render(tr.coalitions[r])
        assert scorer_output(fig.card["inputs"][r]) == tr.outputs[r]
    assert fig.card["absent"] == tr.absent and fig.card["present"] == tr.present
    signs = [(-1) ** (3 - len(s)) for s in itertools.chain.from_iterable(
        itertools.combinations(range(3), k) for k in range(4))]
    assert np.isclose(sum(sg * o for sg, o in zip(signs, tr.outputs[:8])), tr.absent)
    if tr.index is not None:
        assert (_artists.artists(fig, "triple", "index", "triple")[0].get_text()
                == MP._card_num(tr.index, MP._card_decimals(tr.outputs)))
    assert "three-way interaction with others absent" in " ".join(fig.notes.split())
    layout_ok(fig)


def test_card_of_a_long_text_is_shortened_around_the_pair(ex):
    expl = ex[60]
    fig = draw(expl.plot.pair, "not", "good (15)")
    assert "fig.card['inputs']" in fig.notes.replace("\n", " ")
    assert all(s == expl.media.render(c) for s, c in zip(fig.card["inputs"], fig.card["coalitions"]))
    texts = [a.get_text() for a in _artists.artists(fig, "pair", "label")]
    assert "[…]" in texts
    full = draw(expl.plot.pair, "not", "good (15)", context="full")
    assert "[…]" not in [a.get_text() for a in _artists.artists(full, "pair", "label")]


# ------------------------------------------------------------------ layout matrix
CASES = [(n, w, th, ann) for n in (6, 14, 30, 60) for w, th, ann in ((None, "light", False), (6.5, "dark", True),
                                                                       (3.3, "light", True), (3.3, "dark", False))]


@pytest.mark.parametrize("n,width,theme,annotations", CASES)
def test_composite_layout(ex, n, width, theme, annotations):
    fig = draw(ex[n].plot, width=width, theme=theme, annotations=annotations, compact=width == 6.5,
               triples=n == 14)
    layout_ok(fig)
    if width:
        assert abs(fig.get_figwidth() - width) < 1e-9
    if theme == "dark":
        assert _artists.hex_colour(fig.get_facecolor()) == S.TOKENS["dark"].surface.lower()
        ink = {_artists.hex_colour(a.get_color()) for a in _artists.artists(fig, "text", "label")
               if "/unit," in a.get_gid()}
        assert ink == {S.TOKENS["dark"].ink.lower()}


@pytest.mark.parametrize("n,width,theme", [(6, None, "light"), (14, 3.3, "dark"), (30, 6.5, "light"),
                                           (60, 3.3, "light"), (60, None, "dark")])
def test_arcs_and_cards_layout(ex, n, width, theme):
    expl = ex[n]
    layout_ok(draw(expl.plot.arcs, width=width, theme=theme))
    i, j = (int(x) for x in np.unravel_index(np.argmax(np.abs(np.triu(expl.pair_index, 1))), expl.pair_index.shape))
    layout_ok(draw(expl.plot.pair, i, j, width=width, theme=theme, annotations=True))
    k = next(u for u in range(n) if u not in (i, j))
    layout_ok(draw(expl.plot.triple, i, j, k, width=width, theme=theme))


def test_contrast_of_ink_on_the_strongest_fill():
    for th in ("light", "dark"):
        t = S.TOKENS[th]
        for c in (t.up, t.down):
            assert S.contrast_ratio(t.ink, S.mix(c, t.surface, MP._FILL_CAP)) >= 4.5


# ------------------------------------------------------------------ notes and words
def test_notes_name_the_game_and_list_the_figure_in_words(ex):
    expl = ex[14]
    for fig in (draw(expl.plot), draw(expl.plot.arcs), draw(expl.plot.pair, "not", "good (10)"),
                draw(expl.plot.triple, "not", "good (10)", "plot")):
        n = fig.notes
        flat = " ".join(n.split())
        assert "Players:" in flat and "Removal:" in flat and "Output:" in flat and CLAUSE in flat
        assert wording_violations(n) == []
        assert all(len(ln) <= 100 for ln in n.splitlines())
    flat = " ".join(draw(expl.plot).notes.split())
    top = expl.feature_names[int(np.argmax(np.abs(expl.values)))]
    assert f"Largest contributions: {top}" in flat
    assert "Largest pairs:" in flat
    flat = " ".join(draw(expl.plot.arcs).notes.split())
    assert "Arcs: " in flat and "×" in flat


def test_title_false_moves_the_title_to_the_notes(ex):
    fig = draw(ex[14].plot, title=False)
    assert not _artists.artists(fig, "plot", "title")
    assert fig.notes.splitlines()[1].startswith("Title (not drawn)") or "Title (not drawn)" in fig.notes


def test_notes_print_once(ex, capsys):
    ex[6].plot()
    out = capsys.readouterr().out
    assert out.count("shapcub · plot") == 1


# ------------------------------------------------------------------ scripts, long words, odd texts
def test_emoji_and_scripts_without_glyphs_do_not_crash():
    text = "great film 😀👍🏽 très bon 好 film"
    expl = explain(text)
    for fn in (expl.plot, expl.plot.arcs):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)      # no glyph warning reaches the user
            fig = fn(notes=False)
        fig.canvas.draw()
    s, _ = reading_order(fig, text_arts(fig, "arcs"))
    assert s == " ".join(text.split())
    if MP._missing_glyphs(text):
        assert "empty boxes" in " ".join(fig.notes.split())


def test_right_to_left_text_is_said_to_be_out_of_scope():
    expl = explain("שלום film good")
    fig = draw(expl.plot)
    assert "right-to-left" in " ".join(fig.notes.split())


def test_a_word_longer_than_the_line_is_cut_between_characters():
    text = "good " + "x" * 120 + " bad"
    expl = explain(text)
    fig = draw(expl.plot, width=3.3)
    layout_ok(fig)
    s, lines = reading_order(fig, text_arts(fig))
    assert lines >= 3 and s.replace(" ", "") == text.replace(" ", "")


def test_paragraphs_start_new_lines():
    text = "good film.\n\nnot bad at all."
    expl = explain(text)
    fig = draw(expl.plot)
    _, lines = reading_order(fig, text_arts(fig))
    assert lines == 2


def test_one_unit_and_no_pairs():
    expl = explain("good")
    fig = draw(expl.plot)
    assert "good" in [a.get_text() for a in text_arts(fig)]
    assert not _artists.artists(fig, "ledger")
    with pytest.raises(ValueError):
        expl.plot.triple(0, 0, 0)


# ------------------------------------------------------------------ options, errors, other views
def test_arguments_and_errors(ex):
    expl = ex[14]
    with pytest.raises(ValueError, match="smallest supported width"):
        expl.plot(width=2.5)
    with pytest.raises(ValueError, match="3.3"):
        expl.plot.pair("not", "good (10)", width=3.0)
    with pytest.raises(TypeError):
        expl.plot(max_display=3)
    with pytest.raises(ValueError, match="context"):
        expl.plot.pair("not", "good (10)", context=-1)
    with pytest.raises(ValueError, match="different"):
        expl.plot.pair("not", "not")
    X = np.random.default_rng(0).normal(size=(30, 3))
    tab = shapcub.explain(lambda Z: Z[:, 0] * Z[:, 1], X[0], X)
    with pytest.raises(ValueError, match="text explanation"):
        MP.text_plot(tab)
    with pytest.raises(AttributeError, match="no view 'overlay'"):
        expl.plot.overlay()
    fig = draw(expl.plot, bars=False)
    assert not _artists.artists(fig, "text", "net")


def test_tabular_views_name_the_units(ex):
    expl = ex[14]
    for name in ("bars", "waterfall", "ledger", "context"):
        fig = draw(getattr(expl.plot, name))
        labels = [a.get_text() for a in _artists.artists(fig, name if name != "ledger" else "ledger", "label")]
        assert any(nm in labels for nm in ("not", "good (10)")), name


def test_into_the_callers_axes(ex):
    import matplotlib.pyplot as plt
    expl = ex[14]
    fig, axes = plt.subplots(2, 1, figsize=(8, 9))
    out = draw(expl.plot, ax=axes)
    assert out is fig
    assert _artists.artists(fig, "text", "label")
    fig2, ax2 = plt.subplots(figsize=(8, 3))
    assert draw(expl.plot.arcs, ax=ax2) is fig2 and _artists.artists(fig2, "arcs", "connector")
    with pytest.raises(ValueError, match="sequence of 2"):
        draw(expl.plot, ax=axes[0])
    plt.close("all")


def test_a_loaded_explanation_draws_the_same_cards(tmp_path, e14d):
    path = tmp_path / "e.npz"
    e14d.save(path)
    back = shapcub.load(path)
    a = draw(e14d.plot.pair, "not", "good (10)")
    b = draw(back.plot.pair, "not", "good (10)")
    assert a.card["inputs"] == b.card["inputs"]
    np.testing.assert_array_equal(a.card["outputs"], b.card["outputs"])
    assert draw(back.plot).notes == draw(e14d.plot).notes


def test_hybrid_rule_and_triples_through_the_kept_game():
    text = "the acting was good but the plot was not bad at all and very slow too"
    expl = explain(text, max_predictions=20_000)
    assert len(expl.feature_names) == 16 and expl.method != "enumeration"
    before = 0 if expl._extra_raw is None else len(expl._extra_raw)
    fig = draw(expl.plot, triples=True)
    after = 0 if expl._extra_raw is None else len(expl._extra_raw)
    assert after > before and "more model evaluations" in " ".join(fig.notes.split())
    tri = draw(expl.plot.triple, "not", "bad", "all")
    assert np.isclose(tri.card["absent"], 1.5)
    assert all(s == expl.media.render(c) for s, c in zip(tri.card["inputs"], tri.card["coalitions"]))


# ------------------------------------------------------------------ even word spacing, quiet rules
def _gaps_on_lines(L):
    """Gaps (inches) between consecutive typographic words on one line of a layout (fragments that touch
    belong to one word)."""
    out = []
    frags = sorted(L.frags, key=lambda f: (f.line, f.x))
    for f1, f2 in zip(frags, frags[1:]):
        if f1.line == f2.line and f2.x - (f1.x + f1.w) > 1e-9:
            out.append(f2.x - (f1.x + f1.w))
    return out


@pytest.mark.parametrize("n", [6, 14, 30])
def test_bars_do_not_open_uneven_gaps_between_words(ex, n):
    """A bar longer than its word does not push the next word right ('not    good'): the bar scale
    fits every bar under its unit plus the space after it, so all gaps are one space (planted texts,
    whose largest unit 'not' or 'great' is wider than the bar floor)."""
    expl = ex[n]
    fig = draw(expl.plot)
    L = fig._shapcub_text_layout
    gaps = _gaps_on_lines(L)
    assert gaps and max(gaps) - min(gaps) < 1e-6, (min(gaps), max(gaps))
    assert abs(min(gaps) - L.space) < 1e-6


def test_zero_line_only_under_units_with_a_bar(ex):
    """No grey rule under words whose bar is zero (a 60-word text drew sixty dashes)."""
    expl = ex[30]
    fig = draw(expl.plot)
    for i, x in enumerate(expl.values):
        zero = _artists.artists(fig, "text", "zero", ("unit", i, 0))
        assert bool(zero) == (abs(x) > 1e-9), (i, x)


def test_ledger_labels_above_rows_knock_out_the_grid(ex):
    """At 3.3 in the ledger puts names and excerpt above each row, across the vertical grid and zero
    lines: a surface band behind them stops the lines at the label."""
    expl = ex[30]
    fig = draw(expl.plot, width=3.3)
    bands = [a for a in _artists.artists(fig, "ledger", "rule") if "knockout" in str(a.get_gid())]
    assert len(bands) >= 2
    t = S.TOKENS["light"]
    for b in bands:
        assert _artists.hex_colour(b.get_facecolor()) == t.surface.lower()
        assert b.get_zorder() < 3                     # under the label text, over the axes' lines
    labels = [a for a in fig.texts if str(a.get_gid()).endswith(",names")]
    bb_bands = boxes(fig, bands)
    for lab in boxes(fig, labels):
        assert any(b.x0 <= lab.x0 + 0.5 and lab.x1 <= b.x1 + 0.5 and b.y0 <= lab.y0 + 0.5 and lab.y1 <= b.y1 + 0.5
                   for b in bb_bands)
