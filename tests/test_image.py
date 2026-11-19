"""The image front end: shapcub.image.players, removal, outputs, adapters, explain.

Every number is checked against the model's outputs on the rendered inputs and against brute force from
the definitions (all 2**n coalitions of a closed-form scorer). No download, no network: tiny models are
built locally with random weights (tests/_media_models.py). sam_masks needs downloaded weights and is slow.
"""
from __future__ import annotations

import math
import subprocess
import sys
import warnings

import numpy as np
import pytest

import _media_models as mm
import _truth as T
import shapcub
from shapcub import image
from shapcub._common import G_ALL, OptionalDependencyError, ShapcubNote

skimage = pytest.importorskip("skimage")
ndi = pytest.importorskip("scipy.ndimage")


def quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def grid_case(k: tuple[int, int], H: int = 24, W: int = 32, seed: int = 0, classes=2, **kw):
    img = mm.random_image(H, W, seed)
    P = image.players(img, method="grid", k=k)
    f = mm.planted_scorer(img / 255.0, P.labels, seed=seed, classes=classes, **kw)
    return img, P, f


def ex(f, img, P, **kw):
    """explain_image of a SegmentScorer; with logits (v, 0) the target is class 0, whose log-odds is v."""
    if getattr(f, "classes", None):
        kw.setdefault("target", 0)
    return quiet(shapcub.explain_image, f, img, P, **kw)


def bit_rows(coalitions: np.ndarray) -> np.ndarray:
    return T.bitmask(np.asarray(coalitions, dtype=bool))


def triple_truth(table: np.ndarray, t) -> tuple[float, float, float]:
    """absent = m(T), present = sum of m(U) over U containing T, index = sum m(U) / (|U| - 2)."""
    m = T.moebius(table)
    n = T.n_players(table)
    bits = sum(1 << i for i in t)
    idx = np.arange(1 << n)
    sup = (idx & bits) == bits
    size = T.sizes(n)
    return float(m[bits]), float(m[sup].sum()), float((m[sup] / (size[sup] - 2)).sum())


# ------------------------------------------------------------------ values against brute force
@pytest.mark.parametrize("k", [(2, 3), (3, 3), (3, 4)], ids=["k6", "k9", "k12"])
def test_all_coalitions_match_brute_force(k):
    img, P, f = grid_case(k)
    n = P.n
    expl = ex(f, img, P, removal="grey", batch_size=16)
    table = f.table()
    assert expl.method == "enumeration" and expl.n_evaluations == 2 ** n
    assert all(v == G_ALL for v in expl.guarantees.values())
    np.testing.assert_allclose(expl.values, T.shapley(table), atol=1e-12)
    e = T.end_parts(table)
    np.testing.assert_allclose(expl.alone, e["a"], atol=1e-12)
    np.testing.assert_allclose(expl.full_context, e["c"], atol=1e-12)
    np.testing.assert_allclose(expl.pairs_part, 0.5 * e["d0"], atol=1e-12)
    np.testing.assert_allclose(expl.pair_absent, e["pair_absent"], atol=1e-12)
    np.testing.assert_allclose(expl.pair_present, e["pair_present"], atol=1e-12)
    np.testing.assert_allclose(expl.pair_index, T.interaction_index(table), atol=1e-12)
    assert expl.prediction == pytest.approx(table[-1]) and expl.baseline == pytest.approx(table[0])
    # the stored outputs are the model's on exactly the rendered inputs (log-odds of (v, 0) is v)
    stored = expl._raw_table.reshape(-1)
    np.testing.assert_array_equal(stored, table[bit_rows(expl._coalitions)])
    # planted pair and triple, and every other triple (exact for every model with all coalitions)
    assert expl.pair_absent[0, 2] == pytest.approx(1.5 + 0.0) and expl.pair_index[0, 2] == pytest.approx(1.5)
    for t in [(1, 3, 4), (0, 1, 2), (n - 3, n - 2, n - 1)]:
        tr = expl.triple(*t)
        a, p, i = triple_truth(table, t)
        assert (tr.absent, tr.present, tr.index) == pytest.approx((a, p, i), abs=1e-12)
        assert tr.extra_evaluations == 0
    assert expl.triple(1, 3, 4).absent == pytest.approx(-2.0)


def test_rendered_inputs_are_what_the_model_received():
    img, P, f = grid_case((2, 3))
    expl = ex(f, img, P, removal="blur", batch_size=7)
    render = expl.media.render
    seen = np.concatenate(f.calls)
    # every coalition's input, rendered again, is among what the model received, and its output matches
    for c, v in zip(expl._coalitions, expl._raw_table.reshape(-1)):
        x = render(c)
        hit = np.flatnonzero(np.all(seen == x[None], axis=(1, 2, 3)))
        assert len(hit) >= 1
        assert f.value(f.intact(x[None]))[0] == v


def test_hybrid_rule_guarantees_k16():
    img, P, f = grid_case((4, 4), H=32, W=32, pair=(0, 5), triple=(2, 7, 11))
    expl = ex(f, img, P, removal="mean", batch_size=32)
    table = f.table()                                     # 65,536 closed-form values, no rendering
    assert expl.method == "hybrid" and expl.n_evaluations < 2 ** 16
    e = T.end_parts(table)
    truth = {"values": T.shapley(table), "alone": e["a"], "full_context": e["c"], "pairs_part": 0.5 * e["d0"],
             "pair_absent": e["pair_absent"], "pair_present": e["pair_present"],
             "pair_index": T.interaction_index(table)}
    order = T.order(table)
    assert order == 3
    checked = []
    for field, want in truth.items():
        label = expl.guarantees[field]
        exact = label == G_ALL or (label.startswith("exact if interaction order <=")
                                   and order <= int(label.rsplit(" ", 1)[1]))
        if exact:
            np.testing.assert_allclose(getattr(expl, field), want, atol=1e-9, err_msg=field)
            checked.append(field)
    assert {"values", "alone", "full_context", "pair_absent", "pair_present"} <= set(checked)
    # the planted triple: two missing coalitions evaluated with the kept game (one model call)
    calls = len(f.calls)
    tr = expl.triple(2, 7, 11)
    a, p, _ = triple_truth(table, (2, 7, 11))
    assert (tr.absent, tr.present) == pytest.approx((a, p), abs=1e-12) and tr.index is None
    assert tr.extra_evaluations == 2 and len(f.calls) == calls + 1


# ------------------------------------------------------------------ removal: rendered input == independent construction
def _random_coalitions(n, m=6, seed=1):
    rng = np.random.default_rng(seed)
    c = rng.random((m, n)) < 0.5
    c[0] = False
    c[1] = True
    return c


@pytest.mark.parametrize("removal", ["blur", "mean", "grey", "black", "baseline", "callable"])
def test_every_removal_pixel_for_pixel(removal):
    img = mm.random_image(20, 28, seed=3)
    x = img.astype(np.float32) / np.float32(255)
    P = image.players(img, method="grid", k=(2, 2))
    base = mm.random_image(20, 28, seed=9)
    if removal == "blur":
        sigma = 0.05 * 20
        fill = ndi.gaussian_filter(x.astype(np.float64), sigma=(sigma, sigma, 0), mode="reflect", truncate=4.0)
    elif removal == "mean":
        fill = np.broadcast_to(x.astype(np.float64).mean(axis=(0, 1)), x.shape)
    elif removal == "grey":
        fill = np.full(x.shape, 0.5)
    elif removal == "black":
        fill = np.zeros(x.shape)
    elif removal == "baseline":
        fill = base.astype(np.float32) / np.float32(255)
    else:
        fill = 1.0 - x
    kw = {"baseline": base} if removal == "baseline" else {}
    rm = (lambda im, absent: 1.0 - im) if removal == "callable" else removal
    f = mm.planted_scorer(x, P.labels, classes=None, triple=(1, 2, 3))
    expl = ex(f, img, P, removal=rm, **kw)
    assert expl.media.removal == ("callable" if removal == "callable" else removal)
    for c in _random_coalitions(4):
        want = np.where(c[P.labels][:, :, None], x, fill).astype(np.float32)
        got = expl.media.render(c)
        assert got.dtype == np.float32 and got.shape == x.shape
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-7 if removal == "blur" else 0)
    # the empty and the full coalition the model received
    seen = np.concatenate(f.calls)
    assert np.any(np.all(seen == x[None], axis=(1, 2, 3)))
    if removal == "black":
        assert "outline" in expl.media.removal_words


def test_black_and_rgba_give_notes():
    img = np.concatenate([mm.random_image(12, 12), np.full((12, 12, 1), 200, np.uint8)], axis=2)
    P = image.players(img, method="grid", k=4)
    f = mm.planted_scorer(img[:, :, :3] / 255.0, P.labels, classes=None, triple=(1, 2, 3))
    with pytest.warns(ShapcubNote) as rec:
        expl = shapcub.explain_image(f, img, P, removal="black")
    msgs = " ".join(str(r.message) for r in rec)
    assert "alpha" in msgs and "outline" in msgs
    assert expl.media.player_params["image"]["alpha_dropped"] is True


def test_blur_sigma_and_words():
    img = mm.random_image(40, 100)
    P = image.players(img, method="grid", k=4)
    expl = ex(mm.planted_scorer(img / 255.0, P.labels, triple=(1, 2, 3)), img, P)
    assert expl.media.removal_params["sigma"] == pytest.approx(2.0)
    assert "sigma 2 px" in expl.media.removal_words
    text = repr(expl)
    assert "4 grid segments" in text and "blurred" in text and "log-odds of class '0'" in text


def test_nondeterministic_fill_needs_noisy():
    img = mm.random_image(12, 12)
    P = image.players(img, method="grid", k=4)
    rng = np.random.default_rng(0)

    def noisy_fill(im, absent):
        return rng.random(im.shape)
    f = mm.planted_scorer(img / 255.0, P.labels, classes=None, triple=(1, 2, 3))
    with pytest.raises(ValueError, match="noisy=True"):
        shapcub.explain_image(f, img, P, removal=noisy_fill)
    expl = ex(f, img, P, removal=noisy_fill, noisy=True)
    assert expl.media.removal == "callable"


# ------------------------------------------------------------------ outputs
class Logits:
    """Fixed random linear logits of the image's per-channel means: (m, 4)."""

    def __init__(self, K=4, seed=0):
        self.W = np.random.default_rng(seed).normal(size=(3, K)) * 6

    def __call__(self, batch):
        return np.asarray(batch, np.float64).mean(axis=(1, 2)) @ self.W


@pytest.mark.parametrize("output", ["log_odds", "logit", "probability"])
def test_output_scales(output):
    img = mm.random_image(16, 16, seed=2)
    P = image.players(img, method="grid", k=4)
    model = Logits()
    expl = quiet(shapcub.explain_image, model, img, P, output=output, removal="grey")
    x = img.astype(np.float32) / np.float32(255)
    z_full = model(x[None])[0]
    t = int(np.argmax(z_full))
    assert expl.media.output_params["target"] == t
    for c, v in zip(expl._coalitions, expl._raw_table.reshape(-1)):
        z = model(expl.media.render(c)[None])[0]
        lse_others = np.log(np.exp(np.delete(z, t)).sum())
        want = {"log_odds": z[t] - lse_others, "logit": z[t],
                "probability": np.exp(z[t]) / np.exp(z).sum()}[output]
        assert v == pytest.approx(want, rel=1e-12, abs=1e-12)
    assert expl.output_kind == {"log_odds": "log_odds", "logit": "margin", "probability": "probability"}[output]


def test_target_fixed_on_full_image_and_by_name():
    img = mm.random_image(16, 16, seed=2)
    P = image.players(img, method="grid", k=4)
    model = Logits()
    names = ["cat", "dog", "fox", "owl"]
    expl = quiet(shapcub.explain_image, model, img, P, target="fox", class_names=names, removal="grey")
    assert expl.media.output_params["target"] == 2 and "fox" in expl.media.output
    # argmax per coalition varies, the target does not
    am = {int(np.argmax(model(expl.media.render(c)[None])[0])) for c in expl._coalitions}
    expl2 = quiet(shapcub.explain_image, model, img, P, removal="grey")
    assert len(am) >= 1 and expl2.media.output_params["target_rule"] == "argmax on the full image"
    with pytest.raises(ValueError, match="out of range"):
        shapcub.explain_image(model, img, P, target=7)
    with pytest.raises(ValueError, match="class name"):
        shapcub.explain_image(model, img, P, target="emu", class_names=names)


def test_probability_scores():
    img = mm.random_image(16, 16, seed=2)
    P = image.players(img, method="grid", k=4)
    base = Logits()

    def probs(batch):
        z = base(batch)
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
    a = quiet(shapcub.explain_image, probs, img, P, scores="probability", removal="grey")
    b = quiet(shapcub.explain_image, base, img, P, removal="grey")
    np.testing.assert_allclose(a.values, b.values, atol=1e-9)
    with pytest.raises(ValueError, match="logits"):
        shapcub.explain_image(probs, img, P, scores="probability", output="logit")


def test_one_dimensional_scores():
    img, P, f = grid_case((2, 2), classes=None, triple=(1, 2, 3))
    expl = ex(f, img, P, removal="grey")
    assert expl.output_kind == "game" and expl.media.output == "the model's score"
    np.testing.assert_allclose(expl.values, T.shapley(f.table()), atol=1e-12)
    with pytest.raises(ValueError, match="one score per image"):
        shapcub.explain_image(f, img, P, target=0)


# ------------------------------------------------------------------ cost: one evaluation per coalition, + the repeat
@pytest.mark.parametrize("bs", [1, 7, 32])
def test_one_evaluation_per_coalition_plus_repeat(bs):
    img, P, f = grid_case((2, 3))
    expl = ex(f, img, P, removal="grey", batch_size=bs)
    m = expl.n_evaluations
    assert all(len(b) == bs for b in f.calls)                       # fixed-size batches
    probe = 1 if bs == 1 else 2                                     # the full image (and the empty coalition)
    assert expl.n_model_calls == len(f.calls) == 1 + math.ceil((m - probe) / bs) + 1
    seen = np.concatenate(f.calls)
    real = []                                                       # drop the padding of each call
    rest = m - probe
    real.append(f.calls[0][:probe])
    for b in f.calls[1:-1]:
        take = min(bs, rest)
        real.append(b[:take])
        rest -= take
    real.append(f.calls[-1][:1])
    real = np.concatenate(real)
    assert len(real) == m + 1 and len(seen) == len(f.calls) * bs
    keys = {}
    for x in real:
        keys[x.tobytes()] = keys.get(x.tobytes(), 0) + 1
    full = expl.media.render(np.ones(P.n, bool)).tobytes()
    assert len(keys) == m and keys[full] == 2 and all(v == 1 for k, v in keys.items() if k != full)


@pytest.mark.parametrize("bs", [1, 7, 32])
def test_batch_independence(bs):
    img, P, f = grid_case((2, 3))
    ref = ex(f, img, P, removal="blur", batch_size=32)
    expl = ex(f, img, P, removal="blur", batch_size=bs)
    np.testing.assert_array_equal(expl._raw_table, ref._raw_table)
    np.testing.assert_array_equal(expl.values, ref.values)


def test_batch_independence_torch_cnn():
    torch = pytest.importorskip("torch")
    img = mm.random_image(16, 16, seed=4)
    P = image.players(img, method="grid", k=(2, 3))
    out = {}
    for bs in (1, 7, 32):
        f = image.from_torchvision(mm.tiny_cnn(), device="cpu", batch_size=bs)
        out[bs] = ex(f, img, P, removal="grey", batch_size=bs)
    for bs in (1, 7):
        np.testing.assert_allclose(out[bs]._raw_table, out[32]._raw_table, rtol=0, atol=1e-5)
    assert torch is not None


# ------------------------------------------------------------------ players: exact k, connectivity, numbering
def _connected(region: np.ndarray) -> bool:
    return ndi.label(region, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])[1] == 1


def _check_exact_k(P, k):
    assert P.n == k and set(np.unique(P.labels).tolist()) == set(range(k))
    for i in range(k):
        assert _connected(P.labels == i), f"segment {i + 1} of {k} is not connected"


def _samples(step: int):
    from skimage import data
    noise = mm.random_image(512 // step, 512 // step, seed=7)
    return {"astronaut": data.astronaut()[::step, ::step], "coffee": data.coffee()[::step, ::step],
            "chelsea": data.chelsea()[::step, ::step], "noise": noise}


@pytest.mark.parametrize("name", ["astronaut", "coffee", "chelsea", "noise"])
def test_slic_exact_k_2_to_40(name):
    img = _samples(4)[name]
    for k in range(2, 41):
        _check_exact_k(image.players(img, "slic", k=k), k)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["astronaut", "coffee", "chelsea", "noise"])
def test_slic_exact_k_2_to_40_full_size(name):
    img = _samples(1)[name]
    for k in range(2, 41):
        _check_exact_k(image.players(img, "slic", k=k), k)


@pytest.mark.parametrize("method", ["felzenszwalb", "quickshift", "watershed"])
def test_other_segmenters_exact_k(method):
    for name, img in _samples(4).items():
        for k in (2, 5, 12, 23, 40):
            P = image.players(img, method, k=k)
            _check_exact_k(P, k)
            assert P.method == method and P.params["regions_before_merge"] >= k


def test_exact_k_when_the_segmenter_gives_too_few_regions():
    img = np.zeros((30, 40, 3), np.uint8)                   # constant image
    for method in ("slic", "felzenszwalb", "watershed"):
        for k in (3, 17, 40):
            _check_exact_k(image.players(img, method, k=k), k)
    tiny = mm.random_image(8, 8)
    for k in (1, 2, 16, 64):
        _check_exact_k(image.players(tiny, "slic", k=k), k)
    with pytest.raises(ValueError, match="larger than the 64 pixels"):
        image.players(tiny, "slic", k=65)


def test_numbering_reading_order():
    P = image.players(np.zeros((30, 40)), method="grid", k=(3, 4))
    assert P.labels[0, 0] == 0 and P.labels[0, 39] == 3 and P.labels[29, 0] == 8 and P.labels[29, 39] == 11
    lab = np.zeros((20, 20), int)
    lab[:10, 10:] = 5                                        # top right
    lab[10:, :10] = 2                                        # bottom left
    lab[10:, 10:] = 9                                        # bottom right
    Q = image.players(np.zeros((20, 20)), labels=lab)
    assert Q.labels[0, 0] == 0 and Q.labels[0, 19] == 1 and Q.labels[19, 0] == 2 and Q.labels[19, 19] == 3
    # anchors lie inside their segment, centroids are the mean pixel
    S = image.players(mm.random_image(64, 48), "slic", k=9)
    for i, (r, c) in enumerate(S.anchors):
        assert S.labels[r, c] == i
        rr, cc = np.nonzero(S.labels == i)
        assert S.centroids[i] == pytest.approx([rr.mean(), cc.mean()])
    # reading order: bands of the image, left to right within a band
    bands = max(1, round(math.sqrt(9 * 64 / 48)))
    band = np.minimum((S.centroids[:, 0] / 64 * bands).astype(int), bands - 1)
    key = list(zip(band, S.centroids[:, 1]))
    assert key == sorted(key)


def test_imageplayers_repr_and_fields():
    P = image.players(mm.random_image(50, 60), "slic", k=7)
    r = repr(P)
    assert r.startswith("ImagePlayers(7 SLIC segments") and "50 x 60 px" in r and len(r) < 100
    assert P.names == tuple(f"segment {i}" for i in range(1, 8)) and len(P) == 7 and P.sizes.sum() == 3000
    assert not P.labels.flags.writeable and P.params["k"] == 7 and P.leftover_fraction == 0.0
    assert P.mask(0).sum() == P.sizes[0]


# ------------------------------------------------------------------ masks, labels, leftover, patch
def _masks():
    H, W = 30, 40
    m1 = np.zeros((H, W), bool)
    m1[0:20, 0:25] = True                                   # big
    m2 = np.zeros((H, W), bool)
    m2[10:25, 15:35] = True                                 # overlaps m1
    m3 = np.zeros((H, W), bool)
    m3[2:6, 2:6] = True                                     # small, inside m1
    tiny = np.zeros((H, W), bool)
    tiny[29, 39] = True                                     # 1 pixel < 0.1 % of 1200: dropped
    return H, W, [m2, m1, tiny, m3]


@pytest.mark.parametrize("leftover", ["nearest", "rest"])
def test_masks_overlaps_gaps(leftover):
    H, W, ms = _masks()
    P = image.players(np.zeros((H, W, 3)), masks=ms, leftover=leftover)
    # independent painting: largest first, smaller wins
    areas = [m.sum() for m in ms]
    paint = np.full((H, W), -1)
    for i in sorted(range(4), key=lambda j: -areas[j]):
        if areas[i] >= 2:
            paint[ms[i]] = i
    left = paint < 0
    assert P.leftover_fraction == pytest.approx(left.mean())
    assert P.params["n_masks"] == 4 and P.params["masks_dropped"] == 1
    covered = ~left
    # the partition restricted to covered pixels equals the painting, up to renaming
    pairs = set(zip(paint[covered].tolist(), P.labels[covered].tolist()))
    assert len(pairs) == 3 and len({a for a, _ in pairs}) == 3 and len({b for _, b in pairs}) == 3
    if leftover == "rest":
        assert P.names[-1] == "rest" and P.n == 4
        assert np.all(P.labels[left] == 3)
        assert "one 'rest' player" in P.words()
    else:
        assert P.n == 3 and "rest" not in P.names
        rr, cc = np.nonzero(covered)
        for r, c in zip(*np.nonzero(left)):                  # brute-force nearest covered pixel
            d = (rr - r) ** 2 + (cc - c) ** 2
            best = d == d.min()
            assert P.labels[r, c] in set(P.labels[rr[best], cc[best]].tolist())
        assert "nearest segment" in P.words()


def test_masks_errors():
    with pytest.raises(ValueError, match="image's shape"):
        image.players(np.zeros((10, 10)), masks=[np.ones((9, 10), bool)])
    with pytest.raises(ValueError, match="no mask covers"):
        image.players(np.zeros((40, 40)), masks=[np.zeros((40, 40), bool)])
    with pytest.raises(ValueError, match="empty"):
        image.players(np.zeros((10, 10)), masks=[])
    with pytest.raises(ValueError, match="not both"):
        image.players(np.zeros((10, 10)), labels=np.zeros((10, 10), int), masks=[np.ones((10, 10), bool)])


def test_labels_relabelled_with_unassigned():
    lab = np.full((10, 12), 40)
    lab[:, 6:] = 7
    lab[0:3, 0:3] = -1
    P = image.players(np.zeros((10, 12)), labels=lab, leftover="rest")
    assert P.n == 3 and P.names[-1] == "rest" and P.leftover_fraction == pytest.approx(9 / 120)
    Q = image.players(np.zeros((10, 12)), labels=lab)
    assert Q.n == 2 and np.all(Q.labels[:, :6] == 0) and np.all(Q.labels[:, 6:] == 1)
    with pytest.raises(ValueError, match="image's shape"):
        image.players(np.zeros((10, 12)), labels=np.zeros((10, 11), int))
    with pytest.raises(TypeError, match="integer"):
        image.players(np.zeros((10, 12)), labels=np.zeros((10, 12)))


def test_patch_snapping():
    rng = np.random.default_rng(0)
    H, W, p = 37, 50, 8
    lab = (rng.random((H, W)) * 3).astype(int)
    lab[:, 30:] = 3                                          # one big region
    P = image.players(np.zeros((H, W)), labels=lab, patch=p)
    # independent majority vote per p x p cell (ties: smallest label)
    want = np.empty((H, W), int)
    for r0 in range(0, H, p):
        for c0 in range(0, W, p):
            cell = lab[r0:r0 + p, c0:c0 + p]
            want[r0:r0 + p, c0:c0 + p] = np.bincount(cell.ravel(), minlength=4).argmax()
    pairs = set(zip(want.ravel().tolist(), P.labels.ravel().tolist()))
    assert len(pairs) == P.n == len(np.unique(want))
    assert P.params["patch_reassigned"] == pytest.approx((want != lab).mean())
    for r0 in range(0, H, p):                                # constant on every cell
        for c0 in range(0, W, p):
            assert len(np.unique(P.labels[r0:r0 + p, c0:c0 + p])) == 1
    S = image.players(mm.random_image(64, 64), "slic", k=12, patch=16)
    assert S.n <= 12 and "snapped to 16-px patches" in repr(S)
    with pytest.raises(ValueError, match="at least 1"):
        image.players(np.zeros((8, 8)), method="grid", k=4, patch=0)


# ------------------------------------------------------------------ inputs
def test_input_kinds():
    u8 = mm.random_image(12, 20)
    fl = u8 / 255.0
    from PIL import Image
    cases = {"uint8": u8, "float64": fl, "float32": fl.astype(np.float32), "grey": u8[:, :, 0],
             "grey1": u8[:, :, :1], "rgba": np.concatenate([u8, np.zeros((12, 20, 1), np.uint8)], axis=2),
             "pil": Image.fromarray(u8), "pil_L": Image.fromarray(u8[:, :, 0]),
             "pil_rgba": Image.fromarray(np.concatenate([u8, np.full((12, 20, 1), 255, np.uint8)], axis=2))}
    want = (u8.astype(np.float32) / np.float32(255))
    for name, x in cases.items():
        P = image.players(x, method="grid", k=(2, 2))
        f = mm.planted_scorer(np.zeros((12, 20, 3)), P.labels, classes=None, triple=(1, 2, 3))
        expl = ex(f, x, P, removal="grey")
        got = expl.media.input
        assert got.dtype == np.float32 and got.shape == (12, 20, 3), name
        if name.startswith("grey") or name == "pil_L":
            np.testing.assert_allclose(got, np.repeat(want[:, :, :1], 3, axis=2), atol=1e-7)
        else:
            np.testing.assert_allclose(got, want, atol=1e-7)
        np.testing.assert_array_equal(f.calls[0][0], got)                   # the full image as the model sees it


def test_input_errors():
    f = Logits()
    for bad, msg in [(np.zeros((4, 4, 5)), "shape"), (np.zeros(10), "shape"), (np.full((4, 4), 2.0), r"\[0, 1\]"),
                     (np.full((4, 4), np.nan), "NaN"), ("cat.png", "array")]:
        with pytest.raises((ValueError, TypeError), match=msg):
            shapcub.explain_image(f, bad, k=4, segmenter="grid")
    with pytest.raises(ValueError, match="square number"):
        image.players(np.zeros((8, 8)), method="grid", k=6)
    with pytest.raises(ValueError, match="needs at least"):
        image.players(np.zeros((8, 8)), method="grid", k=(9, 2))
    with pytest.raises(ValueError, match="method="):
        image.players(np.zeros((8, 8)), method="sam")
    with pytest.raises(ValueError, match="leftover="):
        image.players(np.zeros((8, 8)), method="grid", k=4, leftover="drop")


def test_tiny_nonsquare_and_large_images():
    tiny = mm.random_image(8, 8)
    expl = quiet(shapcub.explain_image, Logits(), tiny, k=4)              # SLIC on 8 x 8
    assert expl.media.n_players == 4 and expl.method == "enumeration"
    wide = mm.random_image(30, 90)
    expl = quiet(shapcub.explain_image, Logits(), wide, k=6)
    assert expl.media.players.shape == (30, 90) and expl.media.n_players == 6
    big = mm.random_image(2000, 1500, seed=1)
    P = image.players(big, "slic", k=12)
    _check_exact_k(P, 12)
    expl = quiet(shapcub.explain_image, Logits(), big, image.players(big, "grid", k=4), batch_size=4)
    assert expl.n_evaluations == 16 and expl.media.input.shape == (2000, 1500, 3)
    v = Logits()(expl.media.render(np.ones(4, bool))[None])[0]
    assert expl.prediction == pytest.approx(v[expl.media.output_params["target"]] -
                                            np.log(np.exp(np.delete(v, expl.media.output_params["target"])).sum()))


# ------------------------------------------------------------------ models: errors
def test_model_errors():
    img = mm.random_image(12, 12)
    P = image.players(img, method="grid", k=4)
    with pytest.raises(ValueError, match="the model returned shape"):
        shapcub.explain_image(lambda b: np.zeros(len(b) - 1), img, P)
    with pytest.raises(ValueError, match="the model returned shape"):
        shapcub.explain_image(lambda b: np.zeros((len(b), 2, 2)), img, P)
    with pytest.raises(ValueError, match="NaN"):
        shapcub.explain_image(lambda b: np.full(len(b), np.nan), img, P)
    with pytest.raises(TypeError, match="callable"):
        shapcub.explain_image("resnet", img, P)
    with pytest.raises(ValueError, match="removal="):
        shapcub.explain_image(Logits(), img, P, removal="inpaint")
    with pytest.raises(ValueError, match="needs baseline"):
        shapcub.explain_image(Logits(), img, P, removal="baseline")
    with pytest.raises(ValueError, match="baseline has shape"):
        shapcub.explain_image(Logits(), img, P, baseline=np.zeros((10, 12, 3)))
    with pytest.raises(ValueError, match="output="):
        shapcub.explain_image(Logits(), img, P, output="margin")
    with pytest.raises(ValueError, match="players were made"):
        shapcub.explain_image(Logits(), mm.random_image(12, 14), P)
    with pytest.raises(ValueError, match="batch_size"):
        shapcub.explain_image(Logits(), img, P, batch_size=0)


def test_missing_optional_packages(monkeypatch):
    for mod in ("skimage", "skimage.segmentation", "skimage.measure", "skimage.color"):
        monkeypatch.setitem(sys.modules, mod, None)
    with pytest.raises(OptionalDependencyError, match=r"shapcub\[image\]"):
        image.players(mm.random_image(10, 10), "slic", k=4)
    assert image.players(mm.random_image(10, 10), "grid", k=4).n == 4      # grid needs nothing
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(OptionalDependencyError, match="torch"):
        image.from_torchvision(object())
    with pytest.raises(OptionalDependencyError, match="torch"):
        image.from_transformers(object())
    with pytest.raises(OptionalDependencyError, match="torch"):
        image.sam_masks(np.zeros((8, 8, 3)))


def test_import_is_lazy():
    code = ("import sys, shapcub.image\n"
            "print(sorted(k for k in ('skimage', 'PIL', 'matplotlib', 'torch', 'torchvision', 'transformers', "
            "'scipy', 'pandas') if k in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# ------------------------------------------------------------------ adapters (tiny local torch models)
def test_from_torchvision_equals_the_network():
    torch = pytest.importorskip("torch")
    net = mm.tiny_cnn()
    seen = []
    net.register_forward_hook(lambda mod, inp, out: seen.append(inp[0].shape[0]))
    f = image.from_torchvision(net, device="cpu", batch_size=4)
    x = mm.random_image(16, 16)[None].repeat(6, axis=0).astype(np.float32) / 255
    x[1:] *= np.linspace(0.2, 1, 5, dtype=np.float32)[:, None, None, None]
    out = f(x)
    with torch.no_grad():
        want = net(torch.from_numpy(x.transpose(0, 3, 1, 2))).numpy()
    np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-6)
    assert out.dtype == np.float32 and seen[:2] == [4, 4] and not net.training
    assert f.model_name == "Sequential" and str(f.device) == "cpu" and f.class_names is None
    # transform applied on the batched tensor
    g = image.from_torchvision(net, transform=lambda t: t * 0.5, device="cpu", batch_size=4)
    with torch.no_grad():
        want = net(torch.from_numpy(x.transpose(0, 3, 1, 2)) * 0.5).numpy()
    np.testing.assert_allclose(g(x), want, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="device"):
        image.from_torchvision(net, device="tpu-9")
    with pytest.raises(TypeError, match="nn.Module"):
        image.from_torchvision(lambda b: b)


def test_device_choice(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert str(image._pick_device(torch, None)) == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert str(image._pick_device(torch, None)) == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert str(image._pick_device(torch, None)) == "cuda"
    assert str(image._pick_device(torch, "cpu")) == "cpu"


def test_explain_with_tiny_cnn_is_truthful():
    pytest.importorskip("torch")
    img = mm.random_image(24, 24, seed=5)
    P = image.players(img, "slic", k=6)
    net = mm.tiny_cnn()
    f = image.from_torchvision(net, device="cpu", batch_size=16)
    expl = ex(f, img, P, batch_size=16, class_names=list("abcde"))
    assert expl.n_model_calls == 1 + math.ceil(63 / 16) + 1
    t = expl.media.output_params["target"]
    renders = np.stack([expl.media.render(c) for c in expl._coalitions])
    z = f(renders).astype(np.float64)
    want = z[:, t] - np.log(np.exp(np.delete(z, t, axis=1)).sum(axis=1))
    np.testing.assert_allclose(expl._raw_table.reshape(-1), want, rtol=0, atol=1e-5)
    table = np.empty(64)
    table[bit_rows(expl._coalitions)] = expl._raw_table.reshape(-1)
    np.testing.assert_allclose(expl.values, T.shapley(table), atol=1e-9)
    np.testing.assert_allclose(expl.pair_index, T.interaction_index(table), atol=1e-9)
    assert expl.media.output_params["target_label"] == "abcde"[t]


def test_from_transformers_tiny_vit():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    model, processor = mm.tiny_vit(image_size=32)
    f = image.from_transformers(model, processor, device="cpu", batch_size=5)
    x = np.stack([mm.random_image(40, 48, seed=s) for s in range(3)]).astype(np.float32) / 255
    out = f(x)
    pv = processor(images=list(x), return_tensors="pt", do_rescale=False)["pixel_values"]
    with torch.no_grad():
        want = model(pixel_values=pv).logits.numpy()
    np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-6)
    assert f.class_names == ["thing 0", "thing 1", "thing 2"] and out.shape == (3, 3)
    img = mm.random_image(40, 48, seed=1)
    expl = quiet(shapcub.explain_image, f, img, k=(2, 2), segmenter="grid", batch_size=5)
    assert expl.media.output.startswith("log-odds of class 'thing ")


# ------------------------------------------------------------------ media record, save and load
def test_media_record_and_round_trip(tmp_path):
    img, P, f = grid_case((2, 3))
    expl = ex(f, img, P, batch_size=16)
    m = expl.media
    assert m.modality == "image" and m.player_kind == "segment" and m.player_labels == P.names
    assert np.array_equal(m.players, P.labels) and m.removal == "blur"
    assert m.arrays["anchors"].shape == (6, 2) and m.arrays["centroids"].shape == (6, 2)
    assert m.game is not None and m.output_params["kind"] == "log_odds"
    back = shapcub.load(expl.save(tmp_path / "img"))
    assert back.media.render is not None and back.media.game is None
    for c in _random_coalitions(6, m=10):
        np.testing.assert_array_equal(back.media.render(c), m.render(c))
    np.testing.assert_array_equal(back.values, expl.values)
    # baseline survives a save; a callable fill does not render after load
    base = mm.random_image(24, 32, seed=8)
    e2 = ex(f, img, P, baseline=base)
    b2 = shapcub.load(e2.save(tmp_path / "b"))
    c = _random_coalitions(6)[3]
    np.testing.assert_array_equal(b2.media.render(c), e2.media.render(c))
    e3 = ex(f, img, P, removal=lambda im, a: 1 - im)
    assert shapcub.load(e3.save(tmp_path / "c")).media.render is None


def test_renderer_contract():
    img, P, f = grid_case((2, 2), triple=(1, 2, 3))
    expl = ex(f, img, P, removal="grey")
    r = image.renderer(expl.media)
    np.testing.assert_array_equal(r(np.zeros(4, bool)), np.full((24, 32, 3), 0.5, np.float32))
    with pytest.raises(ValueError, match="coalition of 3"):
        r(np.zeros(3, bool))
    with pytest.raises(ValueError, match="image"):
        image.renderer(type("M", (), {"modality": "text"})())


def test_notes_and_wording_name_the_game():
    from shapcub._common import wording_violations
    img, P, f = grid_case((2, 3))
    expl = ex(f, img, P, removal="grey")
    text = repr(expl)
    assert "6 grid segments (2 x 3 cells)" in text and "filled grey" in text
    assert "for the game defined by these players" in text
    assert not wording_violations(text)


# ------------------------------------------------------------------ SAM (downloaded weights: slow, skipped when absent)
@pytest.mark.slow
def test_sam_masks_make_players():
    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    from huggingface_hub import try_to_load_from_cache
    cached = try_to_load_from_cache(image.SAM_DEFAULT, "config.json")
    if not isinstance(cached, str):
        pytest.skip(f"weights of {image.SAM_DEFAULT} are not cached (Apache-2.0, about 375 MB): run "
                    f"shapcub.image.sam_masks once with network access")
    from skimage import data
    img = data.astronaut()[::4, ::4]
    masks = image.sam_masks(img, points_per_batch=64, device="cpu")
    assert masks and all(m.shape == img.shape[:2] and m.dtype == bool for m in masks)
    assert [m.sum() for m in masks] == sorted((m.sum() for m in masks), reverse=True)
    P = image.players(img, masks=masks)
    assert P.n >= 2 and P.method == "masks"
