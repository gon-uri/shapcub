"""Regression tests of the image options.

1. image.players(..., names=): the user's names for the players, kept on their own masks or labels.
2. image.players(masks=..., grow=g): masks dilated by g px before painting (the "rest" ring pitfall).
3. docs/images.md, vision-language recipe: the log-odds helper shown there, on random logits.
4. docs/images.md, the probability scale from a stored explanation: the snippet shown there.
Also: explanations saved by version 0.1 still load and plot, and their players are not "named".
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import shapcub
from shapcub import image
from shapcub._common import ShapcubNote

pytest.importorskip("scipy")

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "images.md"
OLD = Path(__file__).resolve().parent / "data" / "old_media"
def quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def doc_block(marker: str) -> str:
    """The one ```python block of docs/images.md that contains `marker`."""
    blocks = re.findall(r"```python\n(.*?)```", DOC.read_text(encoding="utf-8"), flags=re.S)
    hits = [b for b in blocks if marker in b]
    assert len(hits) == 1, f"{len(hits)} python blocks of docs/images.md contain {marker!r}"
    return hits[0]


def three_masks(H: int = 40, W: int = 60):
    """Masks given in an order other than reading order: bottom right, top left, top right."""
    ms = [np.zeros((H, W), bool) for _ in range(3)]
    ms[0][25:, 35:] = True
    ms[1][:12, :15] = True
    ms[2][:12, 40:] = True
    return ms


# ------------------------------------------------------------------ 1. names=
def test_names_stay_on_their_masks_although_players_are_renumbered():
    img = np.zeros((40, 60, 3))
    ms = three_masks()
    P = image.players(img, masks=ms, leftover="rest", names=("bottom right", "top left", "top right"))
    assert P.names == ("top left", "bottom right", "top right", "rest")    # reading order, one band
    for i, name in enumerate(P.names[:-1]):
        mask = ms[("bottom right", "top left", "top right").index(name)]
        assert np.array_equal(P.mask(i), mask)
    assert P.params["named"] is True
    # the rest player can be named by one extra name, last
    P2 = image.players(img, masks=ms, leftover="rest", names=("a", "b", "c", "floor"))
    assert P2.names[-1] == "floor" and P2.params["mask_of_segment"][-1] is None
    assert "one 'rest' player" in P2.words()                 # still recognised as the rest player
    # unnamed players carry no marker
    assert "named" not in image.players(img, masks=ms, leftover="rest").params


def test_names_with_labels_and_with_a_builtin_method():
    img = np.zeros((40, 60, 3))
    lab = np.full((40, 60), -1)
    lab[25:, 35:] = 7
    lab[:12, :15] = 3
    P = image.players(img, labels=lab, leftover="rest", names=("three", "seven"))   # increasing label values
    assert P.names == ("three", "seven", "rest")
    assert np.array_equal(P.mask(0), lab == 3) and np.array_equal(P.mask(1), lab == 7)
    G = image.players(img, method="grid", k=(1, 3), names=["left", "middle", "right"])
    assert G.names == ("left", "middle", "right") and G.params["named"] is True
    assert G.mask(0)[:, 0].all() and G.mask(2)[:, -1].all()


def test_names_are_validated():
    img = np.zeros((40, 60, 3))
    ms = three_masks()
    with pytest.raises(ValueError, match="2 names for 3 masks"):
        image.players(img, masks=ms, names=("a", "b"))
    with pytest.raises(ValueError, match="no 'rest' player"):
        image.players(img, masks=ms, names=("a", "b", "c", "d"))          # leftover="nearest": no rest
    with pytest.raises(ValueError, match="distinct"):
        image.players(img, masks=ms, names=("a", "b", "a"))
    with pytest.raises(ValueError, match="distinct"):
        image.players(img, masks=ms, leftover="rest", names=("a", "b", "rest"))
    with pytest.raises(ValueError, match="empty"):
        image.players(img, masks=ms, names=("a", "  ", "c"))
    with pytest.raises(TypeError):
        image.players(img, masks=ms, names="abc")
    with pytest.raises(TypeError):
        image.players(img, masks=ms, names=("a", 2, "c"))
    with pytest.raises(ValueError, match="look at P.anchors"):
        image.players(img, method="grid", k=4, names=("a", "b", "c"))


def test_a_mask_that_gives_no_player_drops_its_name_with_a_note():
    img = np.zeros((40, 60, 3))
    ms = three_masks()
    dot = np.zeros((40, 60), bool)
    dot[0, 0] = True                                       # under 0.1 % of the pixels: dropped
    with pytest.warns(ShapcubNote, match="'dot'"):
        P = image.players(img, masks=ms + [dot], leftover="rest", names=("a", "b", "c", "dot"))
    assert P.names == ("b", "a", "c", "rest")


def test_names_flow_into_the_explanation_and_survive_save_and_load(tmp_path):
    img = np.random.default_rng(0).random((40, 60, 3))
    P = image.players(img, masks=three_masks(), leftover="rest", names=("bottom right", "top left", "top right"))

    def model(b):
        return np.asarray(b, np.float64)[:, :20, :30].mean(axis=(1, 2, 3))

    e = quiet(shapcub.explain_image, model, img, P, batch_size=8)
    assert list(e.feature_names) == list(P.names)
    assert e.media.player_params.get("named") is True
    e.save(tmp_path / "named.shapcub.npz")
    e2 = shapcub.load(tmp_path / "named.shapcub.npz")
    assert list(e2.feature_names) == list(P.names) and e2.media.player_params.get("named") is True
    assert np.array_equal(e2.media.players, e.media.players)


# ------------------------------------------------------------------ 2. grow=
def _disc_with_gap(H: int = 48, W: int = 48, r: float = 8.0, gap: float = 2.0):
    """A disc mask and a background mask that stops `gap` px short of it (like SAM's masks)."""
    yy, xx = np.indices((H, W))
    d = np.hypot(yy - H / 2, xx - W / 2)
    return d <= r, d > r + gap


def test_grow_closes_the_leftover_ring_around_an_object():
    disc, back = _disc_with_gap()
    img = np.zeros(disc.shape + (3,))
    P0 = image.players(img, masks=[disc, back], leftover="rest")
    assert P0.n == 3 and P0.leftover_fraction > 0         # the 2-px ring is the "rest" player
    P3 = image.players(img, masks=[disc, back], leftover="rest", grow=3)
    assert P3.n == 2 and P3.leftover_fraction == 0.0       # no ring left
    obj = P3.mask(P3.params["mask_of_segment"].index(0))
    assert obj.sum() > disc.sum() and (obj & disc).sum() == disc.sum()   # the disc grew, the smaller mask won
    assert P3.params["grow"] == 3 and "grown by 3 px" in P3.words()
    assert "grow" not in P0.params                          # the default leaves the params unchanged


def test_grow_with_one_mask_dilates_by_a_disc_inside_the_image():
    disc, _ = _disc_with_gap()
    img = np.zeros(disc.shape + (3,))
    P = image.players(img, masks=[disc], leftover="rest", grow=3)
    yy, xx = np.indices(disc.shape)
    d = np.hypot(yy - 24, xx - 24)
    obj = P.mask(0)
    assert obj[d <= 10.5].all() and not obj[d > 12.0].any()
    corner = np.zeros(disc.shape, bool)
    corner[:4, :4] = True                                  # touches the border: nothing outside the image
    Q = image.players(img, masks=[corner], leftover="rest", grow=2)
    assert Q.labels.shape == disc.shape and Q.mask(0)[:6, :4].all() and Q.mask(0)[:4, :6].all() and not Q.mask(0)[7:, :].any()


def test_grow_is_validated():
    img = np.zeros((20, 20, 3))
    m = np.zeros((20, 20), bool)
    m[5:10, 5:10] = True
    with pytest.raises(ValueError, match="masks="):
        image.players(img, method="grid", k=4, grow=2)
    with pytest.raises(ValueError, match="0 or more"):
        image.players(img, masks=[m], grow=-1)
    with pytest.raises(TypeError):
        image.players(img, masks=[m], grow=1.5)
    assert np.array_equal(image.players(img, masks=[m], grow=0).labels, image.players(img, masks=[m]).labels)


# ------------------------------------------------------------------ 3. the VLM recipe's arithmetic
def test_the_recipe_log_odds_helper_on_random_logits():
    ns: dict = {}
    exec(doc_block("def answer_log_odds"), ns)
    f = ns["answer_log_odds"]
    rng = np.random.default_rng(1)
    z = rng.normal(scale=4.0, size=(5, 300))
    for t in (0, 17, 299):
        logp = z - (z.max(1, keepdims=True) + np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)))
        p = np.exp(logp[:, t])
        assert np.allclose(f(z, t), np.log(p) - np.log1p(-p), atol=1e-10)
        assert np.allclose(f(z[2], t), f(z, t)[2])          # one row as well as many
    big = z * 50.0                                          # no overflow on large logits
    assert np.all(np.isfinite(f(big, 3)))
    # the same number as the library's own log-odds reducer
    red = image._reducer("log_odds", "logits", z.shape[1], 17)
    assert np.allclose(red(z), f(z, 17), atol=1e-10)


# ------------------------------------------------------------------ 4. the probability scale from a stored explanation
def test_the_probability_snippet_gives_the_probability_explanation_without_a_model_call():
    rng = np.random.default_rng(0)
    img = rng.random((24, 24, 3))
    W = rng.normal(size=(3, 24 * 24 * 3))
    calls = []

    def model(b):
        calls.append(len(b))
        return np.asarray(b, np.float64).reshape(len(b), -1) @ W.T / 40

    P = image.players(img, method="grid", k=(2, 3))
    expl = quiet(shapcub.explain_image, model, img, P, output="log_odds", batch_size=8)
    ref = quiet(shapcub.explain_image, model, img, P, output="probability", batch_size=8)
    assert expl.method == "enumeration"
    n_calls = len(calls)
    ns = {"np": np, "shapcub": shapcub, "expl": expl}
    quiet(exec, doc_block("expl.coalition_table()"), ns)
    prob = ns["prob"]
    assert len(calls) == n_calls                            # no model call
    assert np.allclose(prob.values, ref.values, atol=1e-12)
    assert np.allclose(prob.pair_absent, ref.pair_absent, atol=1e-12)
    assert prob.media is None and list(prob.feature_names) == list(expl.feature_names)


# ------------------------------------------------------------------ old files
@pytest.mark.parametrize("path", [OLD / "old_image_v1.shapcub.npz"], ids=lambda p: p.name)
def test_image_explanations_saved_before_the_fixes_load_and_plot(path):
    pytest.importorskip("matplotlib")
    if not path.exists():
        pytest.skip(f"{path.name} is not here")
    e = shapcub.load(path)
    assert e.media is not None and e.media.modality == "image"
    assert e.media.player_params.get("named", False) is False   # names set by replace() carry no marker
    repr(e), str(e)
    assert quiet(e.plot) is not None
    import matplotlib.pyplot as plt
    plt.close("all")
