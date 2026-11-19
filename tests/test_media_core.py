"""The shared core of the image and text front ends: MediaInfo, api._explain_media_game
(cost policy, repeatability check in a separate call, kept game), echo and notes that name the game,
persistence of media, deterministic batching (evaluation.FixedBatches, RenderedGame), the lazy exports
explain_image / explain_text and the extras. Toy games and toy "models" only: no download, no network."""
from __future__ import annotations

import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

import shapcub
from shapcub import api, evaluation, notes
from shapcub._common import G_ALL, wording_violations
from shapcub._types import MediaInfo

ROOT = Path(__file__).resolve().parents[1]
CLAUSE = "for the game defined by these players, this removal and this output"
NOISY = "not repeatable: no guarantee"


def quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


# ------------------------------------------------------------------ toy image and text
def toy_image(n_side: int = 2, px: int = 6):
    """An image of n_side x n_side square segments, a label map and a blur-free 'removal' (grey fill)."""
    H = W = n_side * px
    rng = np.random.default_rng(0)
    img = rng.random((H, W, 3)).astype(np.float32)
    labels = (np.arange(H)[:, None] // px) * n_side + (np.arange(W)[None, :] // px)
    return img, labels


def image_media(n_side: int = 2, **kw) -> MediaInfo:
    img, labels = toy_image(n_side)
    n = n_side * n_side
    base = dict(modality="image", input=img, players=labels, player_labels=tuple(f"segment {i + 1}" for i in range(n)),
                player_kind="segment", player_params={"method": "grid", "k": [n_side, n_side], "leftover_fraction": 0.0},
                removal="grey", removal_params={"value": 0.5}, output="log-odds of class 'toy'",
                output_params={"kind": "log_odds", "target": 1}, removal_words="absent segments filled grey")
    base.update(kw)
    return MediaInfo(**base)


def grey_render(media: MediaInfo):
    img, labels = media.input, media.players

    def render(c):
        out = img.copy()
        out[~np.asarray(c, bool)[labels]] = 0.5
        return out
    return render


def image_model(batch: np.ndarray) -> np.ndarray:
    """(m, H, W, 3) -> (m, 2) logits; a three-way product of the mean brightness of segments 0, 1, 3."""
    b = np.asarray(batch, dtype=np.float64)
    h = b.shape[1] // 2
    q = [b[:, :h, :h].mean(axis=(1, 2, 3)), b[:, :h, h:].mean(axis=(1, 2, 3)), b[:, h:, :h].mean(axis=(1, 2, 3)),
         b[:, h:, h:].mean(axis=(1, 2, 3))]
    z = 3.0 * q[0] + 20.0 * (q[0] - 0.5) * (q[1] - 0.5) * (q[3] - 0.5) - q[2]
    return np.stack([-z, z], axis=1).astype(np.float32)


def log_odds(scores: np.ndarray, target: int = 1) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    others = np.delete(s, target, axis=1)
    m = others.max(axis=1, keepdims=True)
    return s[:, target] - (m[:, 0] + np.log(np.exp(others - m).sum(axis=1)))


TEXT = "the film was not bad at all"


def text_media(**kw) -> MediaInfo:
    import re
    spans = np.array([m.span() for m in re.finditer(r"\w+", TEXT)])
    base = dict(modality="text", input=TEXT, players=spans, player_labels=tuple(TEXT[a:b] for a, b in spans),
                player_kind="word", player_params={"unit": "word"}, removal="delete", removal_params={},
                output="score of a toy sentiment model", output_params={"kind": "game"})
    base.update(kw)
    return MediaInfo(**base)


def delete_render(media: MediaInfo):
    def render(c):
        keep = [media.input[a:b] for (a, b), on in zip(media.players, np.asarray(c, bool)) if on]
        return " ".join(keep)
    return render


def text_model(texts) -> np.ndarray:
    out = []
    for t in texts:
        w = t.split()
        s = 1.0 * ("bad" in w) * -1.0 + 2.0 * ("not" in w and "bad" in w) + 0.5 * ("film" in w) \
            + 1.5 * ("not" in w and "bad" in w and "all" in w)
        out.append(s)
    return np.array(out)


# ------------------------------------------------------------------ MediaInfo
def test_media_info_validates_and_words():
    m = image_media()
    assert m.n_players == 4 and m.players.dtype == np.int64 and not m.players.flags.writeable
    assert m.players_text() == "4 grid segments" and m.removal_text() == "absent segments filled grey"
    assert m.game_words().startswith("the game defined by these players (4 grid segments)")
    t = text_media()
    assert t.players_text() == "7 words" and t.removal_text() == "'delete'"
    with pytest.raises(ValueError, match="modality"):
        image_media(modality="video")
    with pytest.raises(ValueError, match="label map must hold values 0..2"):
        image_media(player_labels=("a", "b", "c"))
    with pytest.raises(TypeError, match="JSON"):
        image_media(removal_params={"baseline": np.zeros(3)})
    with pytest.raises(ValueError, match="spans"):
        text_media(players=np.array([[0, 3]]))
    with pytest.raises(ValueError, match="0 <= start <= stop"):
        text_media(players=np.array([[0, 3]] * 6 + [[5, 99]]))
    with pytest.raises(TypeError, match="Python objects"):
        image_media(arrays={"x": np.array([object()])})


# ------------------------------------------------------------------ the entry of the front ends
def explain_toy_image(n_side=2, batch_size=3, **kw):
    media = image_media(n_side)
    game = evaluation.RenderedGame(grey_render(media), image_model, batch_size, output=log_odds)
    names = list(media.player_labels)
    return quiet(api._explain_media_game, game, media.n_players, names=names, media=media, model_name="toy cnn",
                 output_kind="log_odds", target_label="toy", **kw), game, media


def brute_values(game_fn, n):
    """Exact Shapley values by the permutation-free formula over all coalitions."""
    import itertools
    import math
    v = {}
    for r in range(n + 1):
        for S in itertools.combinations(range(n), r):
            c = np.zeros(n, bool)
            c[list(S)] = True
            v[S] = float(game_fn(c[None])[0])
    phi = np.zeros(n)
    for i in range(n):
        for S, val in v.items():
            if i in S:
                continue
            Si = tuple(sorted(S + (i,)))
            w = math.factorial(len(S)) * math.factorial(n - len(S) - 1) / math.factorial(n)
            phi[i] += w * (v[Si] - val)
    return phi


def test_media_game_values_are_the_models_outputs_on_the_rendered_inputs():
    expl, game, media = explain_toy_image()
    render = grey_render(media)
    # every stored output is the model's output on the input exactly as rendered
    C, raw = expl.coalition_table()
    direct = log_odds(image_model(np.stack([render(c) for c in C])))
    np.testing.assert_allclose(raw, direct, rtol=0, atol=1e-6)        # float32 model, batches of 3 vs all
    assert expl.method == "enumeration" and expl.guarantees["values"] == G_ALL
    np.testing.assert_allclose(expl.values, brute_values(lambda S: log_odds(image_model(
        np.stack([render(c) for c in S]))), 4), atol=1e-5)
    # the media record, the kept game and the counters
    assert expl.media.modality == "image" and expl.media.game is game and expl._game is game
    assert expl.media.render is None                                   # the front end sets render
    assert expl.n_evaluations == 16 and expl.n_predictions == 16
    assert expl.n_model_calls == game.n_model_calls == 6 + 1            # ceil(16 / 3) + the repeat call
    assert game.n_predictions == 17 and game.batches.n_padding == 2 + 2
    assert expl.provenance["media"] == "image" and expl.model_name == "toy cnn"


def test_repeat_check_is_a_separate_call():
    calls: list[int] = []

    def game(S):
        calls.append(len(S))
        return S.sum(axis=1).astype(float)
    media = text_media()
    expl = quiet(api._explain_media_game, game, 7, names=[f"{w} ({i})" for i, w in enumerate(media.player_labels)],
                 media=media)
    assert calls == [128, 1] and expl.n_model_calls == 2
    assert evaluation.REPEAT_NOTE_SEPARATE in expl.plan.notes
    assert "+1 prediction for the repeatability check (in a separate call)" in repr(expl)
    assert expl.verdict.status == "no_warning"


def test_batch_dependent_model_is_caught_by_the_separate_call():
    """A model whose output depends on the other inputs of its batch (batch statistics): the full input,
    scored again in a batch of copies of itself, differs, so D0 fires and every label is demoted."""
    media = text_media()

    def mixing(texts):
        base = text_model(texts)
        return base + 1e-3 * np.mean([len(t) for t in texts])
    game = evaluation.RenderedGame(delete_render(media), mixing, 8)
    expl = quiet(api._explain_media_game, game, 7, names=[f"w{i}" for i in range(7)], media=media)
    assert expl.verdict.status != "no_warning"
    assert set(expl.guarantees.values()) == {NOISY}


def test_cost_policy_all_coalitions_up_to_14_then_hybrid():
    for n, method in [(14, "enumeration"), (15, "hybrid")]:
        spans = np.array([[i, i + 1] for i in range(n)])
        media = MediaInfo(modality="text", input="x" * n, players=spans, player_labels=tuple("x" * n),
                          player_kind="character", player_params={}, removal="delete", removal_params={},
                          output="toy", output_params={})
        expl = quiet(api._explain_media_game, lambda S: S.sum(axis=1) + 1.0 * (S[:, 0] & S[:, 1] & S[:, 2]), n,
                     names=[f"c{i}" for i in range(n)], media=media)
        assert expl.method == method
        assert shapcub.plan(n, max_predictions=api.MEDIA_MAX_PREDICTIONS).method == method
        t = expl.triple(0, 1, 2)                       # the kept game evaluates what the hybrid lacks
        assert (t.absent, t.present) == (1.0, 1.0)
        assert t.extra_evaluations == (0 if method == "enumeration" else 2)


def test_media_game_argument_errors():
    media = text_media()
    names = [f"w{i}" for i in range(7)]
    with pytest.raises(TypeError, match="MediaInfo"):
        api._explain_media_game(lambda S: S.sum(1), 7, names=names, media={"modality": "text"})
    with pytest.raises(ValueError, match="media has 7 players, n is 6"):
        api._explain_media_game(lambda S: S.sum(1), 6, names=names[:6], media=media)
    with pytest.raises(ValueError, match="distinct names"):
        api._explain_media_game(lambda S: S.sum(1), 7, names=["w"] * 7, media=media)
    with pytest.raises(ValueError, match="one value per coalition"):
        quiet(api._explain_media_game, lambda S: np.c_[S.sum(1), S.sum(1)], 7, names=names, media=media)


# ------------------------------------------------------------------ echo and notes name the game
def test_echo_table_and_every_note_name_players_removal_output():
    pytest.importorskip("matplotlib")
    expl, _, media = explain_toy_image()
    echo = repr(expl)
    for part in ("players     4 grid segments", "removal     absent segments filled grey",
                 "output      log-odds of class 'toy'", CLAUSE):
        assert part in " ".join(echo.split()) or part in echo
    assert all(len(line) <= 100 for line in echo.splitlines())
    assert wording_violations(echo) == []
    table = str(expl)
    assert CLAUSE in table and "4 grid segments" in table and wording_violations(table) == []
    for view in ("plot", "bars", "waterfall", "ledger", "context", "overlay", "links", "pair", "triple", "triples"):
        text = " ".join(notes.local_notes(expl, view).split())
        assert "Players: 4 grid segments" in text and "Removal: absent segments filled grey" in text
        assert "Output: log-odds of class 'toy'" in text and CLAUSE in text
        assert wording_violations(text) == [], view
    t = expl.triple(0, 1, 3)
    line = notes.triple_guarantee(expl, t)
    assert line.startswith(f"Guaranteed {CLAUSE}") and G_ALL in line and wording_violations(line) == []
    assert notes.game_line(quiet(shapcub.explain_game, lambda S: S.sum(1), 3)) is None


def test_figure_notes_carry_the_game():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    expl, _, _ = explain_toy_image()
    fig = expl.plot.bars(notes=False)
    assert CLAUSE in " ".join(fig.notes.split()) and "4 grid segments" in fig.notes
    plt.close("all")


def test_triple_on_a_toy_image_is_the_models_third_difference():
    expl, game, media = explain_toy_image()
    t = expl.triple(0, 1, 3)
    render = grey_render(media)
    vals = log_odds(image_model(np.stack([render(c) for c in t.coalitions])))
    np.testing.assert_allclose(t.outputs, vals, atol=1e-6)
    signs = np.array([-1, 1, 1, 1, -1, -1, -1, 1], float)
    assert t.absent == pytest.approx(float(signs @ t.outputs[:8]), abs=1e-12)
    assert t.present == pytest.approx(float(signs @ t.outputs[8:]), abs=1e-12)
    assert abs(t.absent) > 1e-3                         # the planted three-way product is seen


# ------------------------------------------------------------------ persistence of media
@pytest.fixture
def language_stub(monkeypatch):
    """A stand-in shapcub.language with renderer(media) (the contract of the front ends)."""
    mod = types.ModuleType("shapcub.language")
    mod.renderer = lambda media: delete_render(media) if media.removal == "delete" else None
    mod.explain = lambda *a, **k: "stub explain_text"
    monkeypatch.setitem(sys.modules, "shapcub.language", mod)
    return mod


def explain_toy_text(**kw):
    media = text_media(**kw)
    game = evaluation.RenderedGame(delete_render(media), text_model, 16)
    names = [f"{w} ({i + 1})" for i, w in enumerate(media.player_labels)]
    expl = quiet(api._explain_media_game, game, 7, names=names, media=media, feature_values=media.player_labels)
    return expl, game, media


def test_save_and_load_keep_media_but_not_callables(tmp_path, language_stub):
    expl, game, media = explain_toy_text(arrays={"token_ids": np.arange(9)})
    expl.triple(1, 3, 6)
    back = shapcub.load(expl.save(tmp_path / "t"))
    m = back.media
    assert m.game is None and back._game is None
    for f in ("modality", "input", "player_labels", "player_kind", "player_params", "removal", "removal_params",
              "output", "output_params", "players_words", "removal_words"):
        assert getattr(m, f) == getattr(media, f), f
    assert np.array_equal(m.players, media.players) and np.array_equal(m.arrays["token_ids"], np.arange(9))
    # render rebuilt from the built-in removal string: identical to the live renderer on every coalition
    C, _ = expl.coalition_table()
    live = delete_render(media)
    assert all(m.render(c) == live(c) for c in C)
    assert repr(back) == repr(expl)
    assert back.triple(1, 3, 6).absent == expl.triple(1, 3, 6).absent


def test_load_without_a_front_end_has_no_render(tmp_path, monkeypatch):
    expl, _, _ = explain_toy_text()
    path = expl.save(tmp_path / "t")
    monkeypatch.setitem(sys.modules, "shapcub.language", None)          # import raises ModuleNotFoundError
    back = shapcub.load(path)
    assert back.media is not None and back.media.render is None


def test_image_media_round_trip(tmp_path):
    expl, _, media = explain_toy_image()
    back = shapcub.load(expl.save(tmp_path / "i"))
    assert np.array_equal(back.media.input, media.input) and back.media.input.dtype == np.float32
    assert np.array_equal(back.media.players, media.players)
    assert back.media.output_params == media.output_params
    assert expl.to_dict()["media"]["input_shape"] == [12, 12, 3]
    assert shapcub.load(quiet(shapcub.explain_game, lambda S: S.sum(1), 3).save(tmp_path / "g")).media is None


# ------------------------------------------------------------------ deterministic batching
def shape_dependent(batch):
    """A deliberately batch-dependent toy: the score of an input depends on the batch size."""
    b = np.asarray(batch, dtype=np.float64)
    return b.sum(axis=1) + 1e-3 * len(b)


def test_fixed_batches_make_scores_independent_of_the_number_scored():
    X = np.random.default_rng(0).normal(size=(70, 3))
    raw_alone = shape_dependent(X[5:6])[0]
    raw_in_70 = shape_dependent(X)[5]
    assert raw_alone != raw_in_70                                # without padding: depends on the batch
    fb = evaluation.FixedBatches(shape_dependent, 32)
    one = fb(X[5:6])[0]
    for m in (6, 32, 33, 70):
        assert fb(X[:m])[5] == one
    fb = evaluation.FixedBatches(shape_dependent, 32)
    out = fb(X)
    assert out.shape == (70,) and fb.n_model_calls == 3 == fb.n_calls(70)
    assert fb.n_inputs == 70 and fb.n_padding == 26
    np.testing.assert_array_equal(out, X.sum(axis=1) + 1e-3 * 32)
    assert fb(np.zeros((0, 3))).shape == (0,) and fb.n_model_calls == 3


def test_fixed_batches_lists_prepare_and_errors():
    seen = []

    def score(batch):
        seen.append(list(batch))
        return np.array([[len(t), -len(t)] for t in batch], dtype=np.float32)
    fb = evaluation.FixedBatches(score, 4, prepare=lambda items: [s.upper() for s in items])
    out = fb(["a", "bb", "ccc", "dddd", "eeeee"])
    assert out.shape == (5, 2) and out.dtype == np.float32 and fb.output_dtype == np.float32
    assert seen[1] == ["EEEEE", "A", "A", "A"]                   # padded with the first input
    assert out[:, 0].tolist() == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError, match="for a batch of 4 inputs"):
        evaluation.FixedBatches(lambda b: np.zeros(len(b) - 1), 4)(["x"])
    with pytest.raises(TypeError):
        evaluation.FixedBatches(score, 2.0)
    with pytest.raises(ValueError):
        evaluation.FixedBatches(score, 0)


def test_rendered_game_renders_one_batch_at_a_time():
    media = image_media()
    sizes = []

    def model(b):
        sizes.append(len(b))
        return image_model(b)
    game = evaluation.RenderedGame(grey_render(media), model, 5, output=log_odds)
    S = np.random.default_rng(0).random((12, 4)) > 0.5
    v = game(S)
    assert sizes == [5, 5, 5] and v.shape == (12,)
    assert game.n_model_calls == 3 and game.n_predictions == 12
    np.testing.assert_allclose(v, log_odds(image_model(np.stack([grey_render(media)(c) for c in S]))), atol=1e-6)
    with pytest.raises(ValueError, match="pass output="):
        evaluation.RenderedGame(grey_render(media), image_model, 5)(S)


# ------------------------------------------------------------------ explain_game(keep_game=)
def test_explain_game_keeps_the_game_only_on_request():
    g = lambda S: S.sum(axis=1).astype(float)                    # noqa: E731
    assert quiet(shapcub.explain_game, g, 4)._game is None
    assert quiet(shapcub.explain_game, g, 4, keep_game=True)._game is g
    with pytest.raises(TypeError, match="keep_game"):
        shapcub.explain_game(g, 4, keep_game=1)


# ------------------------------------------------------------------ lazy exports and extras
def test_lazy_exports_with_stubs(monkeypatch, language_stub):
    image = types.ModuleType("shapcub.image")
    image.explain = lambda *a, **k: "stub explain_image"
    monkeypatch.setitem(sys.modules, "shapcub.image", image)
    assert shapcub.explain_image is image.explain and shapcub.explain_image() == "stub explain_image"
    assert shapcub.explain_text is language_stub.explain
    assert "explain_image" in dir(shapcub) and "explain_text" in dir(shapcub)
    monkeypatch.setitem(sys.modules, "shapcub.image", None)
    with pytest.raises(AttributeError, match="shapcub.explain_image is not available"):
        shapcub.explain_image
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        shapcub.nothing


def test_import_shapcub_loads_no_front_end_and_no_optional_package():
    code = ("import sys, shapcub\n"
            "e = shapcub.explain_game(lambda S: S.sum(1), 3)\n"
            "e.triple(0, 1, 2)\n"
            "mods = ('shapcub.image', 'shapcub.language', 'shapcub.media_plots', 'skimage', 'PIL', 'matplotlib',\n"
            "        'torch', 'torchvision', 'transformers', 'pandas', 'shap', 'shapiq')\n"
            "print(sorted(m for m in mods if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert out.stdout.strip() == "[]"


def test_extras_in_pyproject():
    import tomllib
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    names = lambda reqs: {r.split(";")[0].split(">")[0].split("=")[0].split("<")[0].strip() for r in reqs}  # noqa: E731
    assert names(extras["image"]) == {"scikit-image", "pillow", "matplotlib"}
    assert names(extras["language"]) == {"matplotlib"}
    assert names(extras["image"]) | names(extras["language"]) <= names(extras["all"])
