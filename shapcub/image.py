"""Images: players, removal, output and the explanation of one image.

An image explanation explains a *game*: the players (segments of the image), the removal (what an
absent segment looks like) and the output (which number of the model). Every guarantee holds for the
game defined by these players, this removal and this output, and the echo and every note name them.

* :func:`players` makes the players: SLIC (and Felzenszwalb, quickshift, watershed) over-segmentation
  merged to **exactly k** connected regions, a grid, a user label map or user masks (painted largest
  first, leftover pixels to the nearest segment or to one "rest" player), optionally snapped to a
  patch grid. Players are numbered in reading order of their centroids.
* :func:`explain` (``shapcub.explain_image``) renders every planned coalition, scores it with the
  model in fixed-size batches, reduces the scores to one output (log-odds of a class fixed on the
  full image by default) and returns an :class:`~shapcub.Explanation` with ``media`` set.
* :func:`from_torchvision` and :func:`from_transformers` turn a PyTorch or Hugging Face classifier
  into the callable :func:`explain` takes; :func:`sam_masks` makes ``masks=`` with SAM.
* :func:`renderer` rebuilds the render function of a stored explanation (used on load).

numpy only at import. scikit-image (the segmenters), scipy (anchors, leftover pixels), PIL, torch,
torchvision and transformers are imported inside the functions that need them.
"""
from __future__ import annotations

import dataclasses
import heapq
import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ._common import OptionalDependencyError, ShapcubNote, optional_import

__all__ = ["ImagePlayers", "players", "explain", "renderer", "from_torchvision", "from_transformers",
           "sam_masks", "METHODS", "REMOVALS", "OUTPUTS", "SAM_DEFAULT"]

METHODS = ("slic", "grid", "felzenszwalb", "quickshift", "watershed")
REMOVALS = ("blur", "mean", "grey", "black", "baseline")
OUTPUTS = ("log_odds", "logit", "probability")
_SCORES = ("logits", "probability")
_LEFTOVERS = ("nearest", "rest")
_SEGMENT_MAX_SIDE = 512          # segmenters run at most at this size; labels are scaled back (nearest)
_BLUR_FRACTION = 0.05            # blur sigma = 5 % of the shorter side
_GREY = 0.5
_TINY_MASK = 0.001               # masks covering under 0.1 % of the pixels are dropped
_PROB_FLOOR = 1e-15              # probabilities are clipped here to take log-odds (with a note)
_METHOD_WORDS = {"slic": "SLIC", "grid": "grid", "felzenszwalb": "Felzenszwalb", "quickshift": "quickshift",
                 "watershed": "watershed", "labels": "user label map", "masks": "user masks"}


# ------------------------------------------------------------------ input images
def _is_pil(image: Any) -> bool:
    return hasattr(image, "mode") and hasattr(image, "convert") and hasattr(image, "size")


def _as_image(image: Any, what: str = "image") -> tuple[np.ndarray, dict[str, Any]]:
    """float32 (H, W, 3) in [0, 1] and a description of the source; alpha dropped with a note."""
    alpha = False
    if _is_pil(image):
        mode = str(image.mode)
        if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in getattr(image, "info", {})):
            alpha = True
        if mode in ("1", "L", "LA", "I", "I;16", "F"):
            arr = np.asarray(image.convert("F" if mode in ("I", "I;16", "F") else "L"))
            if mode in ("I", "I;16"):
                arr = arr / (65535.0 if mode == "I;16" else max(float(arr.max()), 1.0))
            source = f"PIL {mode} (grey)"
        else:
            arr = np.asarray(image.convert("RGB"))
            source = f"PIL {mode}"
    elif isinstance(image, np.ndarray) or hasattr(image, "__array__"):
        arr = np.asarray(image)
        source = None
    else:
        raise TypeError(f"{what} must be an array (H, W, 3), (H, W) or (H, W, 4), or a PIL image, "
                        f"not {type(image).__name__}")
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr, alpha = arr[:, :, :3], True
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] != 3):
        hint = ""
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] > 4:
            hint = (f"; this looks like channels first (C, H, W): pass {what}.transpose(1, 2, 0) (a torch tensor: "
                    f"{what}.permute(1, 2, 0).numpy())")
        elif arr.ndim == 4 and arr.shape[0] == 1:
            hint = f"; this looks like a batch of one image: pass {what}[0] (one image, not a batch)"
        elif arr.ndim == 4:
            hint = "; explain one image at a time (a batch of images is not accepted)"
        raise ValueError(f"{what} must have shape (H, W, 3), (H, W), (H, W, 1) or (H, W, 4), got {arr.shape}{hint}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{what} is empty: shape {arr.shape}")
    kind = arr.dtype.kind
    if kind == "b":
        out = arr.astype(np.float32)
    elif arr.dtype == np.uint8:
        out = arr.astype(np.float32) / np.float32(255)
    elif arr.dtype == np.uint16:
        out = arr.astype(np.float32) / np.float32(65535)
    elif kind == "f":
        out = arr.astype(np.float32)
        if not np.all(np.isfinite(out)):
            raise ValueError(f"{what} holds NaN or infinite values")
        lo, hi = float(out.min()), float(out.max())
        if lo < -1e-6 or hi > 1 + 1e-6:
            if lo < -1e-6:
                fix = ("negative values suggest an image already normalised for a network (mean and standard "
                       "deviation subtracted): pass the image before normalisation, and normalise inside the "
                       "model (the adapters' transform or processor do it)")
            else:
                fix = "for values 0..255 pass a uint8 array or divide by 255"
            raise ValueError(f"a float {what} must be in [0, 1], got values in [{lo:.3g}, {hi:.3g}]; {fix}")
        out = np.clip(out, 0.0, 1.0)
    elif kind in "iu":
        lo, hi = int(arr.min()), int(arr.max())
        if lo < 0 or hi > 255:
            raise ValueError(f"an integer {what} must hold values 0..255, got {lo}..{hi}")
        out = arr.astype(np.float32) / np.float32(255)
    else:
        raise TypeError(f"{what} has dtype {arr.dtype}; use uint8 (0..255) or float (0..1)")
    grey = out.ndim == 2
    if grey:
        out = np.repeat(out[:, :, None], 3, axis=2)
    if source is None:
        source = f"{arr.dtype} {'grey' if grey else 'RGB'}"
    info = {"height": int(out.shape[0]), "width": int(out.shape[1]), "source": source, "grey": bool(grey),
            "alpha_dropped": bool(alpha)}
    return np.ascontiguousarray(out, dtype=np.float32), info


# ------------------------------------------------------------------ players
@dataclass(frozen=True, eq=False, repr=False)
class ImagePlayers:
    """The players of an image: an integer label map with values 0..n-1 and how it was made.

    Returned by :func:`players`; :func:`explain` takes it as ``players=``. Player ``i`` is the set
    of pixels labelled ``i``; players are numbered in reading order of their centroids (top-left to
    bottom-right, by horizontal bands) and named "segment 1" .. "segment n". A "rest" player (the
    pixels no mask covers, ``leftover="rest"``) is always last.

    Attributes
    ----------
    labels : ndarray of int64, shape (H, W)
        The label map, read-only.
    names : tuple of str
        One name per player.
    method : str
        "slic", "grid", "felzenszwalb", "quickshift", "watershed", "labels" or "masks".
    params : dict
        How the players were made (JSON-ready): the method's options, the number of regions
        before the merge, the patch size and the share of pixels the snapping reassigned.
    leftover_fraction : float
        Share of the pixels that no user label or mask covered (0 for the built-in methods).
    centroids : ndarray of float, shape (n, 2)
        Centroid (row, column) of each player; may lie outside a non-convex segment.
    anchors : ndarray of int64, shape (n, 2)
        A pixel (row, column) inside each player, as far as possible from its border: where figures
        place the player's number.

    Examples
    --------
    >>> import numpy as np
    >>> from shapcub import image
    >>> P = image.players(np.zeros((40, 60, 3)), method="grid", k=(2, 3))
    >>> P
    ImagePlayers(6 grid segments (2 x 3 cells); 40 x 60 px)
    >>> P.n, P.names[:2], P.labels[0, 25], P.labels[39, 59]
    (6, ('segment 1', 'segment 2'), np.int64(1), np.int64(5))
    """

    labels: np.ndarray
    names: tuple[str, ...]
    method: str
    params: dict[str, Any]
    leftover_fraction: float
    centroids: np.ndarray
    anchors: np.ndarray

    @property
    def n(self) -> int:
        """Number of players (int)."""
        return len(self.names)

    @property
    def shape(self) -> tuple[int, int]:
        """(H, W) of the label map."""
        return (int(self.labels.shape[0]), int(self.labels.shape[1]))

    @property
    def sizes(self) -> np.ndarray:
        """Pixels per player, ndarray (n,)."""
        return np.bincount(self.labels.ravel(), minlength=self.n)

    def __len__(self) -> int:
        return self.n

    def mask(self, i: int) -> np.ndarray:
        """Boolean mask (H, W) of player ``i`` (0-based position)."""
        return self.labels == int(i)

    def words(self) -> str:
        """The players in words, as the echo and the notes print them."""
        n, p = self.n, self.params
        origin = p.get("mask_of_segment", p.get("label_of_segment"))
        if origin:                                    # the user may have named the rest player
            has_rest = origin[-1] is None
        else:
            has_rest = bool(self.names) and self.names[-1] == "rest"
        noun = "segment" if n == 1 else "segments"
        if self.method == "grid":
            r, c = p.get("k", [0, 0])
            text = f"{n} grid {noun} ({r} x {c} cells)"
        elif self.method in ("labels", "masks"):
            src = _METHOD_WORDS[self.method]
            text = f"{n} {noun} from {src}"
            if p.get("grow"):
                text += f" grown by {p['grow']} px"
            if self.leftover_fraction > 0:
                where = "one 'rest' player" if has_rest else "the nearest segment"
                text += f" ({_pct(self.leftover_fraction)} of pixels uncovered, given to {where})"
        else:
            before = p.get("regions_before_merge")
            text = f"{n} {_METHOD_WORDS[self.method]} {noun}"
            if before is not None and before != n:
                text += f" (merged to exactly {n} from {before})"
        if p.get("patch"):
            text += (f", snapped to {p['patch']}-px patches ({_pct(p.get('patch_reassigned', 0.0))} of pixels "
                     "reassigned)")
        return text

    def __repr__(self) -> str:
        H, W = self.shape
        return f"ImagePlayers({self.words()}; {H} x {W} px)"


def _pct(x: float) -> str:
    x = 100.0 * float(x)
    if x == 0:
        return "0 %"
    return f"{x:.0f} %" if x >= 9.5 else f"{x:.1f} %" if x >= 0.05 else "< 0.1 %"


def _check_k(k: Any) -> int:
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k={k!r} is not accepted: k is an int (the number of segments)")
    if k < 1:
        raise ValueError(f"k={k} is not accepted: k must be at least 1")
    return int(k)


def _grid_shape(k: Any, H: int, W: int) -> tuple[int, int]:
    if isinstance(k, (tuple, list)) and len(k) == 2:
        r, c = (_check_k(v) for v in k)
    else:
        kk = _check_k(k)
        r = math.isqrt(kk)
        if r * r != kk:
            raise ValueError(f"k={kk} is not a square number: for a grid pass k=(rows, columns), for example "
                             f"k=({r}, {-(-kk // r)})")
        c = r
    if r > H or c > W:
        raise ValueError(f"a {r} x {c} grid needs at least {r} x {c} pixels; the image is {H} x {W}")
    return r, c


def _grid(H: int, W: int, r: int, c: int) -> np.ndarray:
    rows = (np.arange(H) * r) // H
    cols = (np.arange(W) * c) // W
    return (rows[:, None] * c + cols[None, :]).astype(np.int64)


def _compress(lab: np.ndarray) -> np.ndarray:
    """Relabel the non-negative values to 0..m-1 in increasing order (negative values kept)."""
    out = lab.astype(np.int64, copy=True)
    pos = out >= 0
    if pos.any():
        _, inv = np.unique(out[pos], return_inverse=True)
        out[pos] = inv.reshape(-1)
    return out


def _resize_labels(lab: np.ndarray, H: int, W: int) -> np.ndarray:
    """Nearest-neighbour upscaling (keeps every region 4-connected)."""
    h, w = lab.shape
    rows = np.minimum(((np.arange(H) + 0.5) * h / H).astype(np.int64), h - 1)
    cols = np.minimum(((np.arange(W) + 0.5) * w / W).astype(np.int64), w - 1)
    return lab[rows[:, None], cols[None, :]]


def _components(lab: np.ndarray) -> np.ndarray:
    """Connected components (4-connectivity) of equal labels, numbered 0..m-1."""
    measure = optional_import("skimage.measure", "image")
    return measure.label(lab + 1, background=0, connectivity=1).astype(np.int64) - 1


def _ward_merge(lab: np.ndarray, features: np.ndarray, k: int) -> np.ndarray:
    """Merge adjacent regions (4-connectivity) to exactly k by Ward's criterion on mean colour.

    The pair merged next is the adjacent pair with the smallest n_a n_b / (n_a + n_b) |mu_a - mu_b|^2:
    the most similar colours, with small regions merged first. Deterministic (ties by region id).
    """
    R = int(lab.max()) + 1
    if R <= k:
        return lab
    flat = lab.ravel()
    cnt = np.bincount(flat, minlength=R).astype(np.float64)
    sums = np.stack([np.bincount(flat, weights=features[..., d].ravel(), minlength=R)
                     for d in range(features.shape[-1])], axis=1)
    a = np.concatenate([lab[:, :-1].ravel(), lab[:-1, :].ravel()])
    b = np.concatenate([lab[:, 1:].ravel(), lab[1:, :].ravel()])
    diff = a != b
    lo, hi = np.minimum(a[diff], b[diff]), np.maximum(a[diff], b[diff])
    pairs = np.unique(lo * R + hi)
    nbrs: list[set[int]] = [set() for _ in range(R)]
    for p in pairs.tolist():
        x, y = divmod(p, R)
        nbrs[x].add(y)
        nbrs[y].add(x)
    version = [0] * R
    alive = [True] * R
    parent = list(range(R))

    def cost(x: int, y: int) -> float:
        d = sums[x] / cnt[x] - sums[y] / cnt[y]
        return float(cnt[x] * cnt[y] / (cnt[x] + cnt[y]) * (d @ d))

    heap = []
    for p in pairs.tolist():
        x, y = divmod(p, R)
        heap.append((cost(x, y), x, y, 0, 0))
    heapq.heapify(heap)
    regions = R
    while regions > k:
        if not heap:                                  # cannot happen on a connected image
            raise RuntimeError("the region graph is not connected; cannot merge to exactly k")
        _, x, y, vx, vy = heapq.heappop(heap)
        if not (alive[x] and alive[y]) or version[x] != vx or version[y] != vy:
            continue
        keep, gone = (x, y) if cnt[x] >= cnt[y] else (y, x)
        cnt[keep] += cnt[gone]
        sums[keep] += sums[gone]
        alive[gone] = False
        parent[gone] = keep
        version[keep] += 1
        for z in nbrs[gone]:
            if z != keep:
                nbrs[z].discard(gone)
                nbrs[z].add(keep)
                nbrs[keep].add(z)
        nbrs[keep].discard(gone)
        nbrs[gone] = set()
        for z in sorted(nbrs[keep]):
            u, v = (keep, z) if keep < z else (z, keep)
            heapq.heappush(heap, (cost(u, v), u, v, version[u], version[v]))
        regions -= 1
    root = np.arange(R)
    for r in range(R):
        q = r
        while parent[q] != q:
            q = parent[q]
        root[r] = q
    return _compress(root[lab])


def _oversegment(img: np.ndarray, method: str, n_target: int, compactness: float, seed: int) -> np.ndarray:
    seg = optional_import("skimage.segmentation", "image")
    if method == "slic":
        return seg.slic(img, n_segments=n_target, compactness=compactness, slic_zero=True, start_label=0,
                        channel_axis=-1, enforce_connectivity=True)
    if method == "felzenszwalb":
        h, w = img.shape[:2]
        return seg.felzenszwalb(img, scale=100.0, sigma=0.5, min_size=max(2, (h * w) // (8 * n_target)),
                                channel_axis=-1)
    if method == "quickshift":
        return seg.quickshift(img.astype(np.float64), ratio=0.5, kernel_size=3, max_dist=6, rng=seed,
                              channel_axis=-1)
    color = optional_import("skimage.color", "image")
    filters = optional_import("skimage.filters", "image")
    gradient = filters.sobel(color.rgb2gray(img))
    return seg.watershed(gradient, markers=n_target, compactness=0.001)


def _segment(img: np.ndarray, method: str, k: int, compactness: float, seed: int) -> tuple[np.ndarray, int]:
    """Over-segment, split into connected components, refine by a grid if short, merge to exactly k."""
    H, W = img.shape[:2]
    if k > H * W:
        raise ValueError(f"k={k} is larger than the {H * W} pixels of the {H} x {W} image allow")
    n_target = max(4 * k, 48)
    scale = min(1.0, _SEGMENT_MAX_SIDE / max(H, W))
    h, w = max(1, round(H * scale)), max(1, round(W * scale))
    if h * w < min(4 * k, H * W) or (h, w) == (H, W):
        small, h, w = img, H, W
    else:
        transform = optional_import("skimage.transform", "image")
        small = transform.resize(img, (h, w), order=1, anti_aliasing=True, preserve_range=True).astype(np.float32)
    n_target = min(n_target, h * w)
    lab = _components(np.asarray(_oversegment(small, method, n_target, compactness, seed), dtype=np.int64))
    if int(lab.max()) + 1 < k:                         # too few regions: split them along a grid
        r = max(1, min(h, math.isqrt(k)))
        c = max(1, min(w, -(-k // r)))
        while r * c < k:
            r, c = min(h, r + 1), min(w, c + (r >= h))
        lab = _components(lab * (r * c) + _grid(h, w, r, c))
    before = int(lab.max()) + 1
    color = optional_import("skimage.color", "image")
    lab = _ward_merge(lab, color.rgb2lab(small), k)
    if (h, w) != (H, W):
        lab = _resize_labels(lab, H, W)
    return lab, before


def _from_labels(labels: Any, H: int, W: int) -> np.ndarray:
    lab = np.asarray(labels)
    if lab.shape != (H, W):
        raise ValueError(f"labels must have the image's shape ({H}, {W}), got {lab.shape}")
    if lab.dtype.kind not in "iub":
        raise TypeError(f"labels must be an integer array (negative = not covered), not dtype {lab.dtype}")
    lab = _compress(lab.astype(np.int64))
    if not (lab >= 0).any():
        raise ValueError("labels has no non-negative value: no player")
    return lab


def _grow_mask(m: np.ndarray, grow: int) -> np.ndarray:
    """The mask dilated by a disc of radius ``grow`` px (Euclidean), inside the image."""
    if grow <= 0 or not m.any() or m.all():
        return m
    ndi = optional_import("scipy.ndimage", "image")
    return m | (ndi.distance_transform_edt(~m) <= grow)


def _from_masks(masks: Any, H: int, W: int, grow: int = 0) -> tuple[np.ndarray, int, int, list[int]]:
    """Paint masks largest first (smaller masks win); -1 where no mask is left. Returns the map, the
    number of masks given, the number dropped as tiny or hidden, and the index in ``masks`` of each
    label of the map. With ``grow`` > 0 each mask is dilated by that many pixels before painting
    (sizes and the painting order are those of the masks as given)."""
    if isinstance(masks, np.ndarray) and masks.ndim == 3:
        ms = list(masks)
    elif isinstance(masks, np.ndarray) and masks.ndim == 2:
        ms = [masks]
    else:
        ms = list(masks)
    if not ms:
        raise ValueError("masks is empty: pass a list of boolean masks (H, W)")
    arrs = []
    for i, m in enumerate(ms):
        m = np.asarray(m)
        if m.shape != (H, W):
            raise ValueError(f"masks[{i}] has shape {m.shape}; every mask must have the image's shape ({H}, {W})")
        arrs.append(m.astype(bool))
    areas = np.array([int(m.sum()) for m in arrs])
    tiny = max(1, math.ceil(_TINY_MASK * H * W))
    keep = [i for i in np.argsort(-areas, kind="stable").tolist() if areas[i] >= tiny]
    lab = np.full((H, W), -1, dtype=np.int64)
    for pos, i in enumerate(keep):
        lab[_grow_mask(arrs[i], grow)] = pos
    if not (lab >= 0).any():
        raise ValueError(f"no mask covers at least {tiny} pixels (0.1 % of the image): no player")
    ids = [keep[int(v)] for v in np.unique(lab[lab >= 0])]     # label after _compress -> index in masks
    lab = _compress(lab)
    return lab, len(arrs), len(arrs) - int(lab.max()) - 1, ids


def _fill_leftover(lab: np.ndarray, leftover: str) -> tuple[np.ndarray, float, bool]:
    left = lab < 0
    frac = float(left.mean())
    if not left.any():
        return lab, 0.0, False
    if leftover == "rest":
        out = lab.copy()
        out[left] = int(lab.max()) + 1
        return out, frac, True
    ndi = optional_import("scipy.ndimage", "image")
    idx = ndi.distance_transform_edt(left, return_distances=False, return_indices=True)
    return lab[idx[0], idx[1]], frac, False


def _snap(lab: np.ndarray, p: int) -> tuple[np.ndarray, float]:
    """Majority label of each p x p cell (ties: the smaller label); share of pixels changed."""
    H, W = lab.shape
    cw = -(-W // p)
    cell = (np.arange(H)[:, None] // p) * cw + (np.arange(W)[None, :] // p)
    n = int(lab.max()) + 1
    counts = np.bincount((cell * n + lab).ravel(), minlength=cell.max() * n + n).reshape(-1, n)
    winner = counts.argmax(axis=1)
    out = winner[cell]
    return out.astype(np.int64), float((out != lab).mean())


def _number(lab: np.ndarray, keep_order: bool, rest: bool) -> tuple[np.ndarray, np.ndarray]:
    """Renumber players in reading order of centroids (the rest player last); return map, centroids."""
    lab = _compress(lab)
    n = int(lab.max()) + 1
    H, W = lab.shape
    cnt = np.bincount(lab.ravel(), minlength=n).astype(np.float64)
    rr, cc = np.indices((H, W))
    cy = np.bincount(lab.ravel(), weights=rr.ravel(), minlength=n) / cnt
    cx = np.bincount(lab.ravel(), weights=cc.ravel(), minlength=n) / cnt
    m = n - 1 if rest else n
    if keep_order:
        order = np.arange(n)
    else:
        bands = max(1, round(math.sqrt(m * H / W)))
        band = np.minimum((cy[:m] / H * bands).astype(np.int64), bands - 1)
        order = np.lexsort((cy[:m], cx[:m], band))
        if rest:
            order = np.append(order, n - 1)
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    return rank[lab], np.stack([cy[order], cx[order]], axis=1)


def _anchors(lab: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Per player, the pixel farthest from its border (scipy), else the pixel nearest its centroid."""
    n = len(centroids)
    out = np.zeros((n, 2), dtype=np.int64)
    try:
        import scipy.ndimage as ndi
    except ImportError:                               # pragma: no cover - scipy comes with scikit-image
        ndi = None
    if ndi is not None:
        boxes = ndi.find_objects(lab + 1, max_label=n)
        for i, box in enumerate(boxes):
            sub = np.pad(lab[box] == i, 1)
            dist = ndi.distance_transform_edt(sub)
            r, c = np.unravel_index(int(np.argmax(dist)), dist.shape)
            out[i] = (box[0].start + r - 1, box[1].start + c - 1)
        return out
    rr, cc = np.indices(lab.shape)
    for i in range(n):
        m = lab == i
        d = (rr[m] - centroids[i, 0]) ** 2 + (cc[m] - centroids[i, 1]) ** 2
        j = int(np.argmin(d))
        out[i] = (rr[m][j], cc[m][j])
    return out


def _check_player_names(names: Any) -> tuple[str, ...]:
    """User-given player names: distinct, non-empty one-line strs (white space collapsed)."""
    if isinstance(names, str) or not isinstance(names, (list, tuple, np.ndarray)):
        raise TypeError("names must be a sequence of str, e.g. ('left cat', 'right cat', 'door')")
    out = []
    for k, s in enumerate(list(names)):
        if not isinstance(s, str):
            raise TypeError(f"names[{k}] is {type(s).__name__}; every name must be a str")
        t = " ".join(s.split())
        if not t:
            raise ValueError(f"names[{k}] is empty: every name must have a character other than white space")
        out.append(t)
    seen: dict[str, int] = {}
    for k, t in enumerate(out):
        if t in seen:
            raise ValueError(f"names[{seen[t]}] and names[{k}] are both {t!r}: the names must be distinct")
        seen[t] = k
    return tuple(out)


def _apply_names(given: tuple[str, ...], used: str, n: int, rest: bool, params: Mapping[str, Any],
                 ids: Sequence[int]) -> tuple[str, ...]:
    """The players' names from the user's names: in player order for the built-in methods, else in
    the order of the masks (or of the increasing label values), each kept on its own mask; the
    "rest" player is named by one extra name, else "rest"."""
    if used not in ("labels", "masks"):
        if len(given) != n:
            raise ValueError(f"names has {len(given)} names for {n} segments; give one name per segment, in "
                             "player order (segment 1 first; draw P.labels or look at P.anchors to see which "
                             "segment is which before naming them)")
        return given
    if used == "masks":
        q, what = int(params["n_masks"]), "mask"
        position = {i: i for i in range(q)}
    else:
        q, what = len(ids), "label value"
        position = {v: j for j, v in enumerate(ids)}
    if len(given) not in ((q, q + 1) if rest else (q,)):
        extra = " (or one more, last, for the 'rest' player)" if rest else ""
        raise ValueError(f"names has {len(given)} names for {q} {what}s; give one name per {what}{extra}, in the "
                         f"order of the {what}s" + ("" if rest else "; there is no 'rest' player here"))
    origin = params["mask_of_segment" if used == "masks" else "label_of_segment"]
    out = [given[position[o]] if o is not None else (given[q] if len(given) == q + 1 else "rest")
           for o in origin]
    seen: dict[str, int] = {}
    for k, t in enumerate(out):
        if t in seen:
            raise ValueError(f"two players would both be named {t!r}: the names must be distinct (the 'rest' "
                             "player is named 'rest' unless you give it a name)")
        seen[t] = k
    lost = [given[position[v]] for v in position if v not in set(origin)]
    if lost:
        why = ("under 0.1 % of the pixels, hidden by smaller masks or lost to patch snapping" if used == "masks"
               else "lost to patch snapping")
        warnings.warn(f"{_plural_names(lost)} given no player ({why}): "
                      + ", ".join(repr(s) for s in lost), ShapcubNote, stacklevel=3)
    return tuple(out)


def _plural_names(lost: Sequence[str]) -> str:
    return "1 name is" if len(lost) == 1 else f"{len(lost)} names are"


def players(image: Any, method: str = "slic", k: int | tuple[int, int] = 12, *, compactness: float = 10.0,
            labels: Any = None, masks: Any = None, leftover: str = "nearest", patch: int | None = None,
            seed: int = 0, grow: int = 0, names: Sequence[str] | None = None) -> ImagePlayers:
    """Split an image into players: segments numbered top-left to bottom-right.

    The built-in segmenters over-segment the image (SLIC with ``slic_zero=True``, Felzenszwalb,
    quickshift or compact watershed, at most 512 px on the longer side, labels scaled back by
    nearest neighbour), split it into 4-connected regions and merge adjacent regions by colour
    similarity (Ward's criterion on the mean CIELAB colour, so small regions go first) until
    **exactly k** connected regions remain. ``"grid"`` cuts r x c cells. ``labels=`` and
    ``masks=`` take the user's own players (for example from a learned segmenter, see
    :func:`sam_masks`); ``patch=`` snaps any result to a pixel grid.

    Parameters
    ----------
    image : ndarray or PIL image
        (H, W, 3), (H, W) or (H, W, 4) (alpha dropped), uint8 or float in [0, 1].
    method : {"slic", "grid", "felzenszwalb", "quickshift", "watershed"}, default "slic"
        Ignored when ``labels`` or ``masks`` is given.
    k : int or (int, int), default 12
        Number of segments (exact for every method); for ``"grid"`` a square number or
        ``(rows, columns)``.
    compactness : float, default 10.0
        SLIC's compactness (starting value; ``slic_zero`` adapts it per region).
    labels : ndarray of int (H, W) or None, default None
        A user label map; its distinct non-negative values become the players (relabelled);
        negative values mark pixels no player covers (see ``leftover``).
    masks : sequence of boolean arrays (H, W), or an array (m, H, W), or None, default None
        User masks, possibly overlapping or incomplete: painted largest first so that smaller
        masks win; masks under 0.1 % of the pixels are dropped.
    leftover : {"nearest", "rest"}, default "nearest"
        Pixels no label or mask covers go to the nearest segment, or form one extra player
        named "rest" (always last). The share of such pixels is stored and printed.
    patch : int or None, default None
        Snap the label map to a ``patch`` x ``patch`` pixel grid by majority vote (for models
        that see the image in patches); players that vanish are dropped and n is re-reported.
    seed : int, default 0
        Seed of the stochastic segmenters (quickshift).
    grow : int, default 0
        With ``masks=`` only: dilate each mask by this many pixels (a disc, never outside the
        image) before painting; smaller masks still win where they overlap. Learned masks often
        stop 1-2 px inside an object's outline; growing them gives the outline to the object
        instead of to the leftover pixels. The sizes that order the painting and drop tiny masks
        are those of the masks as given; the leftover share is measured after growing.
    names : sequence of str or None, default None
        Distinct, non-empty names for the players, used instead of "segment 1".."segment n". With
        ``masks=`` give them in the order of the masks, with ``labels=`` in the order of the
        increasing label values: each name stays on its own mask or label although the players are
        renumbered by position (a mask that gives no player drops its name, with a note). The
        "rest" player is named "rest", or by one extra name given last. With a built-in method
        give them in player order (segment 1 first): look at the segmentation first (for example
        draw ``P.labels``). Recorded as ``params["named"] = True``.

    Returns
    -------
    ImagePlayers
        The label map (values 0..n-1), names ("segment 1".."segment n" unless ``names`` is given),
        centroids, anchors, the method, its parameters and the leftover share.

    Raises
    ------
    ValueError
        For a wrong image shape, an unknown method or leftover, k larger than the pixels allow,
        a grid larger than the image, labels or masks of the wrong shape, no player left, a
        negative grow or a grow without masks, or names of the wrong number, empty or repeated.
    TypeError
        For a k, labels, patch, grow or names of the wrong type.
    OptionalDependencyError
        When scikit-image (the segmenters) or scipy (``leftover="nearest"``) is missing:
        ``pip install 'shapcub[image]'``.

    Notes
    -----
    No model call; cost is the segmentation (about 0.1 s for SLIC at 224 x 224, see the build
    notes for measured times). The players define the explained game: every guarantee of
    :func:`explain` holds for these players.

    Examples
    --------
    >>> import numpy as np
    >>> from shapcub import image
    >>> img = np.zeros((30, 30, 3)); img[:, 15:] = 1.0
    >>> image.players(img, method="grid", k=4)
    ImagePlayers(4 grid segments (2 x 2 cells); 30 x 30 px)
    >>> masks = [np.zeros((30, 30), bool), np.zeros((30, 30), bool)]
    >>> masks[0][:20, :20] = True; masks[1][10:30, 10:30] = True
    >>> P = image.players(img, masks=masks, leftover="rest")
    >>> P.names, round(P.leftover_fraction, 3)
    (('segment 1', 'segment 2', 'rest'), 0.222)
    >>> image.players(img, masks=masks, leftover="rest", names=("upper left", "lower right")).names
    ('upper left', 'lower right', 'rest')
    """
    img, info = _as_image(image)
    H, W = img.shape[:2]
    if leftover not in _LEFTOVERS:
        raise ValueError(f"leftover={leftover!r} is not accepted: use 'nearest' or 'rest'")
    if patch is not None:
        if isinstance(patch, (bool, np.bool_)) or not isinstance(patch, (int, np.integer)):
            raise TypeError(f"patch={patch!r} is not accepted: patch is an int (pixels per patch side) or None")
        if patch < 1:
            raise ValueError(f"patch={patch} is not accepted: patch must be at least 1")
        patch = int(patch)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed={seed!r} is not accepted: seed is an int")
    if labels is not None and masks is not None:
        raise ValueError("pass labels= or masks=, not both")
    if isinstance(grow, (bool, np.bool_)) or not isinstance(grow, (int, np.integer)):
        raise TypeError(f"grow={grow!r} is not accepted: grow is an int (pixels)")
    if grow < 0:
        raise ValueError(f"grow={grow} is not accepted: grow must be 0 or more pixels")
    grow = int(grow)
    if grow and masks is None:
        raise ValueError("grow= dilates the masks given by masks=; pass masks= or leave grow=0")
    given_names = None if names is None else _check_player_names(names)
    ids: list[int] = []
    rest = False
    frac = 0.0
    params: dict[str, Any] = {}
    if labels is not None or masks is not None:
        if labels is not None:
            used, lab = "labels", _from_labels(labels, H, W)
            params["n_labels"] = int(lab.max()) + 1
            given_lab = np.asarray(labels).astype(np.int64)
            ids = [int(v) for v in np.unique(given_lab[given_lab >= 0])]
        else:
            used = "masks"
            lab, given, dropped, ids = _from_masks(masks, H, W, grow)
            params.update(n_masks=given, masks_dropped=dropped)
            if grow:
                params["grow"] = grow
        source = lab
        lab, frac, rest = _fill_leftover(lab, leftover)
        params["leftover"] = leftover
    else:
        if method not in METHODS:
            raise ValueError(f"method={method!r} is not accepted: one of {', '.join(map(repr, METHODS))}, "
                             "or pass labels= or masks=")
        used = method
        if method == "grid":
            r, c = _grid_shape(k, H, W)
            lab = _grid(H, W, r, c)
            params["k"] = [r, c]
        else:
            kk = _check_k(k)
            lab, before = _segment(img, method, kk, float(compactness), int(seed))
            params.update(k=kk, regions_before_merge=before, merge="ward_lab")
            if method == "slic":
                params["compactness"] = float(compactness)
            if method == "quickshift":
                params["seed"] = int(seed)
    if patch is not None:
        rest_label = int(lab.max())
        lab, changed = _snap(lab, patch)
        params.update(patch=patch, patch_reassigned=changed)
        rest = rest and bool((lab == rest_label).any())
    lab, centroids = _number(lab, keep_order=(used == "grid"), rest=rest)
    n = int(lab.max()) + 1
    if used in ("labels", "masks"):
        # which mask (index in masks=) or label value (in labels=) each player comes from: the one under
        # most of its pixels; None for the "rest" player
        ok = source.ravel() >= 0
        q = len(ids)
        counts = np.bincount(lab.ravel()[ok] * q + source.ravel()[ok], minlength=n * q).reshape(n, q)
        origin = [int(ids[int(counts[i].argmax())]) if counts[i].any() else None for i in range(n)]
        if rest:
            origin[-1] = None
        params["mask_of_segment" if used == "masks" else "label_of_segment"] = origin
    names = tuple(f"segment {i + 1}" for i in range(n - 1 if rest else n)) + (("rest",) if rest else ())
    if given_names is not None:
        names = _apply_names(given_names, used, n, rest, params, ids)
        params["named"] = True
    lab.flags.writeable = False
    anchors = _anchors(lab, centroids)
    params["image"] = info
    return ImagePlayers(labels=lab, names=names, method=used, params=params, leftover_fraction=frac,
                        centroids=centroids, anchors=anchors)


# ------------------------------------------------------------------ removal (what an absent segment looks like)
def _gaussian_kernel(sigma: float) -> np.ndarray:
    radius = int(4.0 * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    w = np.exp(-0.5 * (x / sigma) ** 2)
    return w / w.sum()


def _blur_axis(x: np.ndarray, w: np.ndarray, axis: int) -> np.ndarray:
    r = (len(w) - 1) // 2
    if r == 0:
        return x
    n = x.shape[axis]
    pad = [(0, 0)] * x.ndim
    pad[axis] = (r, r)
    xp = np.pad(x, pad, mode="symmetric")
    L = xp.shape[axis]
    nfft = L + len(w) - 1
    X = np.fft.rfft(xp, n=nfft, axis=axis)
    K = np.fft.rfft(w, n=nfft)
    shape = [1] * x.ndim
    shape[axis] = len(K)
    y = np.fft.irfft(X * K.reshape(shape), n=nfft, axis=axis)
    return np.take(y, np.arange(2 * r, 2 * r + n), axis=axis)


def _gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of an image (H, W[, C]) along its two first axes, float32.

    The kernel is truncated at 4 sigma and the borders are mirrored, as scipy.ndimage.gaussian_filter
    with ``mode="reflect"``; computed with numpy's FFT in float64.
    """
    x = np.asarray(img, dtype=np.float64)
    if sigma <= 0:
        return x.astype(np.float32)
    w = _gaussian_kernel(float(sigma))
    return _blur_axis(_blur_axis(x, w, 0), w, 1).astype(np.float32)


def _removal_params(img: np.ndarray, removal: str) -> tuple[dict[str, Any], str]:
    """removal_params and removal_words of a built-in removal."""
    if removal == "blur":
        sigma = round(_BLUR_FRACTION * min(img.shape[:2]), 6)
        return {"sigma": sigma}, f"absent segments blurred (Gaussian, sigma {sigma:.3g} px, 5 % of the shorter side)"
    if removal == "mean":
        colour = [float(v) for v in img.reshape(-1, img.shape[-1]).astype(np.float64).mean(axis=0)]
        shown = ", ".join(f"{v:.2f}" for v in colour)
        return {"colour": colour}, f"absent segments filled with the image's mean colour ({shown})"
    if removal == "grey":
        return {"value": _GREY}, f"absent segments filled grey ({_GREY})"
    if removal == "black":
        return {"value": 0.0}, ("absent segments filled black (a black fill draws each absent segment's "
                                "outline, which the model can read)")
    return {}, "absent segments taken from the baseline image"


def _fill_image(media_input: np.ndarray, removal: str, params: Mapping[str, Any],
                arrays: Mapping[str, np.ndarray]) -> np.ndarray | None:
    img = np.asarray(media_input, dtype=np.float32)
    if removal == "blur":
        return _gaussian_blur(img, float(params["sigma"]))
    if removal == "mean":
        colour = np.asarray(params.get("colour", img.reshape(-1, img.shape[-1]).mean(axis=0)), dtype=np.float32) \
            if img.ndim == 3 else np.float32(np.mean(img))
        return np.broadcast_to(colour, img.shape).astype(np.float32)
    if removal in ("grey", "black"):
        return np.full(img.shape, params.get("value", _GREY if removal == "grey" else 0.0), dtype=np.float32)
    if removal == "baseline" and "baseline" in arrays:
        return np.asarray(arrays["baseline"], dtype=np.float32)
    return None


def _paste(img: np.ndarray, fill: np.ndarray, labels: np.ndarray, coalition: np.ndarray) -> np.ndarray:
    c = np.asarray(coalition, dtype=bool).reshape(-1)
    if len(c) != int(labels.max()) + 1:
        raise ValueError(f"a coalition of {len(c)} players for {int(labels.max()) + 1} segments")
    present = c[labels]
    if img.ndim == 3:
        present = present[:, :, None]
    return np.where(present, img, fill).astype(np.float32, copy=False)


def renderer(media: Any) -> Callable[[np.ndarray], np.ndarray] | None:
    """The render function of an image explanation, rebuilt from its stored fields.

    ``render(coalition)`` (a bool array (n,)) returns the image exactly as the model saw it: the
    original pixels of present segments, the removal's fill in absent ones. Defined for the
    built-in removals "blur", "mean", "grey", "black" and "baseline" (the baseline image is stored
    in ``media.arrays``); None for a user callable, which is not saved. :func:`explain` uses the
    same function, so live and loaded renders are identical. Cheap: the fill image is computed on
    the first call.

    Parameters
    ----------
    media : MediaInfo
        ``Explanation.media`` of an image explanation.

    Returns
    -------
    callable or None
        ``render(coalition) -> ndarray float32 (H, W, 3)``.

    Raises
    ------
    ValueError
        When ``media`` is not an image's (on the call: a coalition of the wrong length).

    Notes
    -----
    No model call; one Gaussian blur of the image on the first call for "blur".

    Examples
    --------
    >>> import numpy as np, shapcub
    >>> from shapcub import image
    >>> img = np.random.default_rng(0).random((8, 8, 3))
    >>> def model(batch):
    ...     return batch[:, :4].mean(axis=(1, 2, 3))
    >>> expl = image.explain(model, img, image.players(img, method="grid", k=4), removal="grey")
    >>> render = image.renderer(expl.media)
    >>> bool((render(np.array([True, False, False, False]))[4:, :] == 0.5).all())
    True
    """
    if getattr(media, "modality", None) != "image":
        raise ValueError("renderer(media) needs the media of an image explanation")
    removal = media.removal
    if removal not in REMOVALS or (removal == "baseline" and "baseline" not in media.arrays):
        return None
    img = np.asarray(media.input, dtype=np.float32)
    labels = np.asarray(media.players)
    params = dict(media.removal_params)
    arrays = dict(media.arrays)
    cache: dict[str, np.ndarray] = {}

    def render(coalition: np.ndarray) -> np.ndarray:
        fill = cache.get("fill")
        if fill is None:
            fill = cache["fill"] = _fill_image(img, removal, params, arrays)
        return _paste(img, fill, labels, coalition)

    return render


def _callable_render(img: np.ndarray, labels: np.ndarray, fill: Callable) -> Callable[[np.ndarray], np.ndarray]:
    def render(coalition: np.ndarray) -> np.ndarray:
        c = np.asarray(coalition, dtype=bool).reshape(-1)
        absent = ~c[labels]
        out = np.asarray(fill(img.copy(), absent.copy()))
        if out.shape != img.shape:
            raise ValueError(f"the fill returned shape {out.shape}; it must return the image's shape {img.shape}")
        out = out.astype(np.float32)
        return np.where(absent[:, :, None], out, img).astype(np.float32, copy=False)
    return render


# ------------------------------------------------------------------ the game: render -> model -> output
class _ImageGame:
    """coalitions -> rendered images -> model scores in fixed-size batches -> one output per coalition.

    ``probe()`` scores the full image once (to read the number of classes and fix the target), in one
    batch with the empty coalition (every segment absent) when ``batch_size`` >= 2; these scores are
    used for the full and the empty coalition the first time the plan asks for them, so that every
    distinct coalition is scored exactly once. Later requests of the full coalition (the repeatability
    check) call the model again, in a batch of copies of the full image only: a model whose score
    depends on the other images of its batch (batch statistics, a network left in training mode) then
    gives another score and the check fires.
    """

    def __init__(self, render: Callable[[np.ndarray], np.ndarray], score: Callable, batch_size: int, n: int):
        from .evaluation import FixedBatches, MediaProgress
        self.render = render
        self.n = n
        self.batches = FixedBatches(score, batch_size, prepare=self._prepare)
        self.batches.progress = MediaProgress("images", batch_size)    # estimate + progress when > 10 s
        self.reduce: Callable[[np.ndarray], np.ndarray] | None = None
        self.width: int | None = None                  # 0 for (m,) scores, else K
        self._pending: dict[bytes, np.ndarray] = {}    # coalition (packed) -> probe score, used once
        self.probe_calls = 0

    def _prepare(self, coalitions: Sequence[np.ndarray]) -> np.ndarray:
        # rendered straight into one preallocated batch: one batch and one image in memory, not a list of
        # images plus their stacked copy (which doubled the peak for large images)
        first = np.asarray(self.render(np.asarray(coalitions[0], dtype=bool)), dtype=np.float32)
        out = np.empty((len(coalitions),) + first.shape, dtype=np.float32)
        out[0] = first
        del first
        for i in range(1, len(coalitions)):
            out[i] = self.render(np.asarray(coalitions[i], dtype=bool))
        return out

    @property
    def n_model_calls(self) -> int:
        return self.batches.n_model_calls

    @property
    def n_predictions(self) -> int:
        return self.batches.n_inputs

    @property
    def output_dtype(self) -> np.dtype | None:
        return self.batches.output_dtype

    def raw(self, coalitions: np.ndarray) -> np.ndarray:
        try:
            out = np.asarray(self.batches(coalitions))
        except ValueError as err:
            if "score returned shape" in str(err):
                raise ValueError(f"the model {str(err)[len('score '):]}: a model takes a float32 batch (m, H, W, 3) "
                                 "in [0, 1] and returns scores (m,) or (m, classes)") from None
            raise
        if out.dtype.kind not in "fiu":
            raise TypeError(f"the model returned scores of dtype {out.dtype}; it must return numbers")
        width = 0 if out.ndim == 1 else int(out.shape[1])
        if self.width is not None and width != self.width:
            raise ValueError(f"the model returned {width or 'one'} score(s) per image, earlier "
                             f"{self.width or 'one'}")
        if not np.all(np.isfinite(out)):
            raise ValueError("the model returned NaN or infinite scores")
        return out

    def probe(self) -> np.ndarray:
        calls = self.n_model_calls
        C = np.ones((1, self.n), dtype=bool)
        if self.batches.batch_size >= 2:               # the full image beside the empty coalition (see class doc)
            C = np.concatenate([C, np.zeros((1, self.n), dtype=bool)])
        out = self.raw(C)
        self.width = 0 if out.ndim == 1 else int(out.shape[1])
        self.probe_calls = self.n_model_calls - calls
        self._pending = {bytes(np.packbits(c)): out[r].copy() for r, c in enumerate(C)}
        return out[0]

    def __call__(self, coalitions: np.ndarray) -> np.ndarray:
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        if c.shape[1] != self.n:
            raise ValueError(f"coalitions must have shape (m, {self.n}), got {c.shape}")
        reuse: dict[int, np.ndarray] = {}
        if self._pending:
            for r, row in enumerate(c):
                key = bytes(np.packbits(row))
                if key in self._pending:
                    reuse[r] = self._pending.pop(key)
        if reuse:
            first = next(iter(reuse.values()))
            others = np.array([r for r in range(len(c)) if r not in reuse], dtype=np.intp)
            rest = self.raw(c[others]) if len(others) else None
            shape = (len(c),) if first.ndim == 0 else (len(c), len(first))
            dtype = first.dtype if rest is None else np.result_type(rest.dtype, first.dtype)
            raw = np.empty(shape, dtype=dtype)
            for r, score in reuse.items():
                raw[r] = score
            if rest is not None:
                raw[others] = rest
        else:
            raw = self.raw(c)
        return self.reduce(raw) if self.reduce is not None else np.asarray(raw, dtype=np.float64)


def _logsumexp(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=1, keepdims=True)))[:, 0]


def _reducer(output: str, scores: str, width: int, target: int | None) -> Callable[[np.ndarray], np.ndarray]:
    """(m,) or (m, K) scores -> (m,) explained outputs (float64)."""
    if width == 0:
        return lambda raw: np.asarray(raw, dtype=np.float64).reshape(-1)
    t = int(target)

    def reduce(raw: np.ndarray) -> np.ndarray:
        z = np.asarray(raw, dtype=np.float64)
        if scores == "logits":
            if output == "logit":
                return z[:, t].copy()
            if output == "probability":
                return np.exp(z[:, t] - _logsumexp(z))
            if width == 1:
                return z[:, t].copy()
            return z[:, t] - _logsumexp(np.delete(z, t, axis=1))
        p = z[:, t]
        if output == "probability":
            return p.copy()
        rest = np.delete(z, t, axis=1).sum(axis=1) if width > 1 else 1.0 - p
        if np.any(p < _PROB_FLOOR) or np.any(rest < _PROB_FLOOR):
            warnings.warn(f"probabilities below {_PROB_FLOOR:g} were clipped to take log-odds", ShapcubNote,
                          stacklevel=3)
        return np.log(np.maximum(p, _PROB_FLOOR)) - np.log(np.maximum(rest, _PROB_FLOOR))
    return reduce


def _class_names(class_names: Any, model: Any, width: int) -> list[str] | None:
    names = class_names if class_names is not None else getattr(model, "class_names", None)
    if names is None:
        return None
    if isinstance(names, Mapping):
        names = [names.get(i, names.get(str(i), str(i))) for i in range(width)]
    names = [str(s) for s in names]
    if width and len(names) != width:
        raise ValueError(f"class_names has {len(names)} names, the model returned {width} scores per image")
    return names


def _model_name(model: Any) -> str:
    name = getattr(model, "model_name", None)
    if isinstance(name, str) and name:
        return name
    name = getattr(model, "__name__", None)
    if isinstance(name, str) and name and not name.startswith("<"):
        return name
    name = type(model).__name__
    return "model" if name in ("function", "method", "partial", "builtin_function_or_method") else name


def _resolve_players(players_: Any, img: np.ndarray, k: Any, segmenter: str, seed: int) -> ImagePlayers:
    H, W = img.shape[:2]
    if players_ is None:
        return players(img, method=segmenter, k=k, seed=seed)
    if isinstance(players_, ImagePlayers):
        if players_.shape != (H, W):
            raise ValueError(f"players were made for a {players_.shape[0]} x {players_.shape[1]} image; "
                             f"the image is {H} x {W}")
        return players_
    if isinstance(players_, np.ndarray) and players_.ndim == 2 and players_.dtype.kind in "iu":
        return players(img, labels=players_)
    if isinstance(players_, (list, tuple)) or (isinstance(players_, np.ndarray) and players_.ndim == 3):
        return players(img, masks=players_)
    raise TypeError("players must be an ImagePlayers (shapcub.image.players), an integer label map (H, W) or "
                    f"a list of boolean masks, not {type(players_).__name__}")


_BATCH_NOTE_BYTES = 2 ** 30      # a note when one batch of rendered images takes more than 1 GiB


def _check_size_and_batches(img: np.ndarray, model: Any, batch_size: int) -> None:
    """Notes before any model call: a batch of rendered images above 1 GiB (a large photograph at full
    size), and an adapter whose own batch size differs from explain's (each call would be padded)."""
    H, W = img.shape[:2]
    nbytes = batch_size * H * W * 3 * 4
    if nbytes > _BATCH_NOTE_BYTES:
        warnings.warn(f"the image is {H} x {W} px: every coalition is rendered at this size, {nbytes / 2 ** 30:.1f} GB "
                      f"of float32 per batch of {batch_size} images. A classifier usually shrinks its input to "
                      "about 224 px anyway: resize the image to the model's input size first (and segment that), "
                      "or lower batch_size", ShapcubNote, stacklevel=3)
    own = getattr(model, "batch_size", None)
    if isinstance(own, (int, np.integer)) and not isinstance(own, bool) and batch_size % int(own):
        passes = -(-batch_size // int(own))
        waste = 1 - batch_size / (passes * int(own))
        warnings.warn(f"the model's adapter has batch_size={int(own)} and explain has batch_size={batch_size}: "
                      f"each call of {batch_size} images is padded to {passes * int(own)} in the adapter "
                      f"({waste:.0%} of the forward passes wasted). Pass batch_size={int(own)} to explain",
                      ShapcubNote, stacklevel=3)


def _looks_like_probabilities(raw: np.ndarray) -> bool:
    """(m, K >= 2) scores all in [0, 1] whose rows sum to 1: probabilities, not logits."""
    z = np.asarray(raw, dtype=np.float64)
    return (z.ndim == 2 and z.shape[1] >= 2 and bool(np.all((z >= 0) & (z <= 1)))
            and bool(np.allclose(z.sum(axis=1), 1.0, atol=1e-3)))


def explain(model: Callable[[np.ndarray], Any], image: Any, players: Any = None, *, k: int = 12,
            segmenter: str = "slic", removal: str | Callable = "blur", baseline: Any = None,
            output: str = "log_odds", target: int | str | None = None, class_names: Sequence[str] | None = None,
            batch_size: int = 32, budget: int | None = None, method: str = "auto", max_predictions: int = 20_000,
            noisy: bool = False, seed: int | None = None, scores: str = "logits", output_name: str | None = None):
    """Explain a model's output on one image with segments as players.

    Each planned coalition of segments is rendered (absent segments replaced by the removal's
    fill), scored by the model in batches of exactly ``batch_size`` images, and reduced to one
    number: by default the log-odds of the class the model predicts on the full image (fixed once,
    never re-chosen per coalition). With up to 14 segments every coalition is evaluated (4,096 at
    k = 12) and every number is exact for every model; with more, the hybrid rule is used, with
    its label and checks. Everything holds for the game defined by these players, this removal
    and this output, and the echo and every note name them.

    Parameters
    ----------
    model : callable
        ``model(batch) -> scores`` with ``batch`` a float32 array (m, H, W, 3) in [0, 1] and
        ``scores`` of shape (m,) or (m, classes); or an adapter from :func:`from_torchvision`
        or :func:`from_transformers`. Called with exactly ``batch_size`` images each time.
    image : ndarray or PIL image
        (H, W, 3), (H, W) (grey, given to the model as three equal channels) or (H, W, 4)
        (alpha dropped, with a note), uint8 or float in [0, 1].
    players : ImagePlayers, ndarray of int (H, W), list of boolean masks, or None, default None
        The players; None segments the image with ``segmenter`` into exactly ``k`` segments
        (see :func:`players`).
    k : int, default 12
        Number of segments when ``players`` is None (a square number or (r, c) for "grid").
    segmenter : str, default "slic"
        The method of :func:`players` when ``players`` is None.
    removal : {"blur", "mean", "grey", "black", "baseline"} or callable, default "blur"
        What an absent segment looks like: a Gaussian blur of the whole image (sigma 5 % of the
        shorter side) pasted into absent segments; the image's mean colour; grey 0.5; black (with
        a note: the fill draws the segment's outline); the ``baseline`` image; or a callable
        ``fill(image, absent_mask) -> image`` (only its absent pixels are used).
    baseline : ndarray or PIL image or None, default None
        An image of the same size whose pixels replace absent segments; implies
        ``removal="baseline"``.
    output : {"log_odds", "logit", "probability"}, default "log_odds"
        For (m, classes) scores: z_c minus the log-sum-exp of the other logits, the logit z_c,
        or the probability of class c (the probability scale has a note). Ignored for (m,)
        scores, which are explained as they are.
    target : int, str or None, default None
        The class c (position, or name in ``class_names``); None takes the model's top class
        on the full image.
    class_names : sequence of str or None, default None
        Names of the classes (None reads ``model.class_names`` when the adapter sets it).
    batch_size : int, default 32
        Images per model call; the last batch is padded so that every call has this size.
    budget, method, noisy, seed : see shapcub.Explainer
        As in :func:`shapcub.explain_game`; ``seed`` also seeds stochastic segmenters (default 0).
        A callable fill that is not deterministic needs ``noisy=True``.
    max_predictions : int, default 20_000
        All coalitions when ``2**n`` fits, else the planner's rule (the hybrid).
    scores : {"logits", "probability"}, default "logits"
        What the model returns.
    output_name : str or None, default None
        A short noun phrase naming the explained output, such as ``'log-odds of "two cats"'`` (at
        most 80 characters). It replaces the generic words ("the model's score", or the class
        words) in the echo, the table, the notes, the figure titles and the axis labels, and is
        saved with the explanation. None keeps the generic words; a function's ``__name__`` is
        never used to guess them.

    Returns
    -------
    Explanation
        With ``media`` set: the image as the model sees it (float32 (H, W, 3)), the label map,
        player labels, removal and output, ``arrays`` with the segments' anchors and centroids,
        and ``render``. ``expl.media.render(coalition)`` returns any coalition's input.

    Raises
    ------
    ValueError
        Wrong image or baseline shape, unknown removal or output, a target out of range, a
        model returning the wrong shape or non-finite scores, ``output="logit"`` with
        probabilities, a non-deterministic fill without ``noisy=True``.
    TypeError
        A model that is not callable, or options of the wrong type.
    OptionalDependencyError
        When scikit-image is needed for the segmenter and missing.

    Notes
    -----
    Cost: one model call with the full image and the empty coalition (fixes the number of classes
    and the target; both scores are used for these two coalitions; the full image alone when
    ``batch_size`` is 1), the other ``m - 2`` coalitions of the plan in
    ``ceil((m - 2) / batch_size)`` calls, and the full image again in one separate call, in a
    batch of copies of it (the repeatability check, which also catches scores that depend on the
    other images of the batch).
    Each distinct coalition is scored once. Memory: one batch of
    ``batch_size`` x H x W x 3 float32 images at a time (a note when it exceeds 1 GiB: resize a
    large photograph to about the model's input size first). When the first model call predicts a
    run longer than 10 s, an estimate and then progress lines are printed on stderr.

    Examples
    --------
    >>> import numpy as np, shapcub
    >>> img = np.random.default_rng(0).random((16, 16, 3))
    >>> def model(batch):                       # two logits: brightness of the top half, constant
    ...     top = batch[:, :8].mean(axis=(1, 2, 3))
    ...     return np.stack([4 * top, np.zeros(len(batch))], axis=1)
    >>> P = shapcub.image.players(img, method="grid", k=4)
    >>> expl = shapcub.explain_image(model, img, P, removal="grey", batch_size=8)
    >>> expl.method, expl.n_evaluations, expl.media.removal
    ('enumeration', 16, 'grey')
    >>> bool(np.isclose(expl.values.sum(), expl.prediction - expl.baseline))
    True
    """
    from . import _types, api
    from ._common import check_output_name
    output_name = check_output_name(output_name)
    if not callable(model):
        raise TypeError(f"model must be a callable on a float32 batch (m, H, W, 3), not {type(model).__name__}")
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError(f"batch_size={batch_size!r} is not accepted: batch_size is an int, at least 1")
    if output not in OUTPUTS:
        raise ValueError(f"output={output!r} is not accepted: one of {', '.join(map(repr, OUTPUTS))}")
    if scores not in _SCORES:
        raise ValueError(f"scores={scores!r} is not accepted: 'logits' or 'probability'")
    if output == "logit" and scores == "probability":
        raise ValueError("output='logit' needs a model that returns logits; with probabilities use "
                         "output='log_odds' or 'probability'")
    img, info = _as_image(image)
    if info["alpha_dropped"]:
        warnings.warn("the image's alpha channel was dropped: the model sees the RGB channels", ShapcubNote,
                      stacklevel=2)
    _check_size_and_batches(img, model, int(batch_size))
    seg_seed = 0 if seed is None else seed
    P = _resolve_players(players, img, k, segmenter, seg_seed)
    n = P.n
    labels = np.asarray(P.labels)
    arrays: dict[str, np.ndarray] = {"anchors": np.asarray(P.anchors), "centroids": np.asarray(P.centroids)}
    if baseline is not None:
        if removal not in ("blur", "baseline"):
            raise ValueError(f"baseline= is given with removal={removal!r}: pass one of them")
        base, _ = _as_image(baseline, "baseline")
        if base.shape != img.shape:
            raise ValueError(f"baseline has shape {base.shape[:2]}; it must have the image's shape {img.shape[:2]}")
        removal = "baseline"
        arrays["baseline"] = base
    elif removal == "baseline":
        raise ValueError("removal='baseline' needs baseline= (an image of the same size)")
    if callable(removal):
        fill = removal
        removal_name = "callable"
        fname = getattr(fill, "__name__", type(fill).__name__)
        removal_params = {"fill": str(fname)}
        removal_words = f"absent segments filled by the user's function {fname}"
        render = _callable_render(img, labels, fill)
        if not noisy and n >= 1:
            probe = np.arange(n) % 2 == 0
            if not np.array_equal(render(probe), render(probe)):
                raise ValueError("the fill returned different images for the same coalition: seed it, or pass "
                                 "noisy=True (the checks then treat the outputs as noisy)")
    elif isinstance(removal, str) and removal in REMOVALS:
        removal_name = removal
        removal_params, removal_words = _removal_params(img, removal)
        render = None
    else:
        raise ValueError(f"removal={removal!r} is not accepted: one of {', '.join(map(repr, REMOVALS))} or a "
                         "callable fill(image, absent_mask)")
    if removal_name == "black":
        warnings.warn("removal='black' draws each absent segment's outline in black, which the model can read; "
                      "'blur' adds the fewest new edges", ShapcubNote, stacklevel=2)
    player_params = {"method": P.method, **P.params, "leftover_fraction": float(P.leftover_fraction)}
    base_media = dict(modality="image", input=img, players=labels, player_labels=P.names, player_kind="segment",
                      player_params=player_params, removal=removal_name, removal_params=removal_params,
                      players_words=P.words(), removal_words=removal_words, arrays=arrays)
    if render is None:
        render = renderer(_types.MediaInfo(output="", output_params={}, **base_media))
    game = _ImageGame(render, model, int(batch_size), n)
    full = game.probe()
    width = game.width
    if scores == "logits" and _looks_like_probabilities(np.asarray(full)[None]):
        warnings.warn("the model's scores on the full image are all in [0, 1] and add up to 1: they look like "
                      "probabilities, but scores='logits' (the default) treats them as logits. If the model "
                      "returns probabilities, pass scores='probability'", ShapcubNote, stacklevel=2)
    names = _class_names(class_names, model, width)
    if width == 0:
        if target is not None:
            raise ValueError("target= is given but the model returns one score per image; drop target=")
        t, label = None, None
        kind = "probability" if scores == "probability" else "game"
        words = "the model's probability" if scores == "probability" else "the model's score"
        out_name = "probability" if scores == "probability" else "model score"
        params = {"kind": kind, "scores": scores}
    else:
        if target is None:
            t = int(np.argmax(full))
        elif isinstance(target, str):
            if names is None or target not in names:
                raise ValueError(f"target={target!r} is not a class name; pass class_names= or an int")
            t = names.index(target)
        elif isinstance(target, (int, np.integer)) and not isinstance(target, (bool, np.bool_)):
            t = int(target)
            if not 0 <= t < width:
                raise ValueError(f"target={t} is out of range for {width} classes")
        else:
            raise TypeError(f"target={target!r} is not accepted: an int, a class name or None")
        label = names[t] if names is not None else str(t)
        kind = {"log_odds": "log_odds", "logit": "margin", "probability": "probability"}[output]
        words = {"log_odds": "log-odds", "logit": "logit", "probability": "probability"}[output] + \
            f" of class '{label}'"
        out_name = words
        params = {"kind": output, "target": t, "target_label": label, "scores": scores, "n_classes": width,
                  "target_rule": "argmax on the full image" if target is None else "given"}
    if output == "log_odds" and width == 1 and scores == "logits":
        words, kind = f"logit of class '{label}'", "margin"
        out_name = words
        params["kind"] = "logit"
    game.reduce = _reducer(output, scores, width, t)
    if output_name is not None:                     # the user's words for the output, everywhere
        words = out_name = output_name
        params = dict(params, output_name_given=True)
    media = _types.MediaInfo(output=words, output_params=params, render=render, **base_media)
    expl = api._explain_media_game(
        game, n, names=list(P.names), media=media, model_name=_model_name(model), output_name=out_name,
        output_kind=kind, target_label=label, output_dtype=game.output_dtype, budget=budget, method=method,
        noisy=noisy, seed=seed, max_predictions=max_predictions)
    if expl.n_model_calls is not None:
        expl.n_model_calls = int(expl.n_model_calls) + game.probe_calls
    return expl


# ------------------------------------------------------------------ adapters (torch, torchvision, transformers)
def _torch(what: str):
    try:
        import torch
    except ImportError as exc:
        raise OptionalDependencyError(f"torch is needed for {what}; pip install torch") from exc
    return torch


def _pick_device(torch: Any, device: Any) -> Any:
    if device is None:
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    try:
        return torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"device={device!r} is not accepted: 'cpu', 'mps', 'cuda', 'cuda:0' or None") from exc


class _TorchClassifier:
    """The callable an adapter returns: float32 (m, H, W, 3) in [0, 1] -> float32 logits (m, K).

    Every call of the network gets exactly ``batch_size`` images (``evaluation.FixedBatches``), in
    eval mode under ``torch.inference_mode()``, on ``device``.
    """

    def __init__(self, forward: Callable[[np.ndarray], np.ndarray], batch_size: int, device: Any,
                 model_name: str, class_names: list[str] | None, half: bool) -> None:
        from .evaluation import FixedBatches
        self._forward = forward
        self.batch_size = int(batch_size)
        self.device = device
        self.model_name = model_name
        self.class_names = class_names
        self.half = bool(half)
        self.batches = FixedBatches(forward, self.batch_size)

    @property
    def n_model_calls(self) -> int:
        """Forward passes of the network so far (int)."""
        return self.batches.n_model_calls

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        x = np.asarray(batch, dtype=np.float32)
        if x.ndim != 4 or x.shape[-1] != 3:
            raise ValueError(f"the batch must have shape (m, H, W, 3), got {x.shape}")
        return self.batches(x)

    def __repr__(self) -> str:
        return f"<{self.model_name} on {self.device}, batches of {self.batch_size}{', half' if self.half else ''}>"


def _check_batch_size(batch_size: Any) -> int:
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError(f"batch_size={batch_size!r} is not accepted: batch_size is an int, at least 1")
    return int(batch_size)


def _prepare_net(model: Any, dev: Any, half: bool) -> Any:
    """Move to ``dev`` and set eval mode (in place); half=True converts the weights to float16 (in place).

    Weights already in 16 bits with ``half=False`` raise: the input would be float32 and torch's own
    error ("Input type (float) and bias type (c10::Half) should be the same") does not say why."""
    low = sorted({str(p.dtype).replace("torch.", "") for p in model.parameters()} & {"float16", "bfloat16"})
    if low and not half:
        raise ValueError(f"the model's weights are {' and '.join(low)} (model.half(), a checkpoint loaded in 16 "
                         "bits, or an earlier adapter with half=True, which converts the model in place): pass "
                         "half=True, or call model.float() first")
    model = model.to(dev).eval()
    if half:
        model = model.half()
    return model


def _to_numpy(t: Any) -> np.ndarray:
    """Logits as numpy: float16 kept (the checks then use the 16-bit rounding level), else float32."""
    t = t.detach()
    if str(t.dtype) == "torch.float16":
        return t.cpu().numpy()
    return t.float().cpu().numpy()


def _logits_of(out: Any) -> Any:
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def from_torchvision(model: Any, transform: Callable | None = None, *, device: Any = None, batch_size: int = 32,
                     half: bool = False) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a PyTorch image classifier (for example a torchvision model) as a model for explain.

    The returned callable takes a float32 batch (m, H, W, 3) in [0, 1], turns it into a tensor
    (m, 3, H, W) on ``device``, applies ``transform`` (for example ``weights.transforms()``, which
    resizes, crops and normalises a batched tensor) and returns the network's logits as a float32
    array (m, K). The network runs in eval mode under ``torch.inference_mode()``, and every forward
    pass gets exactly ``batch_size`` images (the last batch padded), so an image's score does not
    depend on how many images were scored with it.

    Parameters
    ----------
    model : torch.nn.Module
        The classifier; it is moved to ``device`` and put in eval mode (both in place).
    transform : callable or None, default None
        ``transform(x)`` on a float tensor (m, 3, H, W) in [0, 1]; None passes it unchanged.
    device : str, torch.device or None, default None
        None picks "cuda" when available, else "mps" (Apple GPUs), else "cpu".
    batch_size : int, default 32
        Images per forward pass. Pass the same ``batch_size`` to :func:`explain`.
    half : bool, default False
        Run in float16 (faster on GPUs, rounding of about 1e-3 relative in the outputs).
        Converts the model's weights to float16 in place (``model.half()``); the logits are
        returned as float16, so the checks use the 16-bit rounding level. Weights already in
        16 bits need ``half=True``.

    Returns
    -------
    callable
        ``f(batch) -> logits`` with attributes ``model_name``, ``device``, ``batch_size`` and
        ``class_names`` (None; pass ``class_names=`` to :func:`explain`).

    Raises
    ------
    OptionalDependencyError
        When torch is not installed.
    ValueError
        For an unknown device or a batch_size below 1.

    Notes
    -----
    Cost: one forward pass per ``batch_size`` images. Licences: torchvision code is BSD-3; check
    the licence of the weights you load.

    Examples
    --------
    >>> import numpy as np, torch
    >>> from shapcub import image
    >>> torch.manual_seed(0)  # doctest: +ELLIPSIS
    <torch._C.Generator object at ...>
    >>> net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1),
    ...                           torch.nn.Flatten(), torch.nn.Linear(4, 5))
    >>> f = image.from_torchvision(net, device="cpu", batch_size=4)
    >>> f(np.zeros((6, 16, 16, 3), np.float32)).shape
    (6, 5)
    """
    torch = _torch("from_torchvision")
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"model must be a torch.nn.Module, not {type(model).__name__}")
    if transform is not None and not callable(transform):
        raise TypeError("transform must be a callable on a tensor (m, 3, H, W), or None")
    bs = _check_batch_size(batch_size)
    dev = _pick_device(torch, device)
    model = _prepare_net(model, dev, half)

    def forward(batch: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(np.asarray(batch, np.float32).transpose(0, 3, 1, 2))).to(dev)
            if transform is not None:
                x = transform(x)
            if half:
                x = x.half()
            out = _logits_of(model(x))
            return _to_numpy(out)

    return _TorchClassifier(forward, bs, dev, type(model).__name__, None, half)


def from_transformers(model: Any, processor: Any = None, *, device: Any = None, batch_size: int = 32,
                      half: bool = False) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a Hugging Face image classifier and its image processor as a model for explain.

    The returned callable takes a float32 batch (m, H, W, 3) in [0, 1], prepares it with
    ``processor(images=..., do_rescale=False)`` (resizing and normalising as the model was
    trained; pixel values are already in [0, 1]), and returns ``model(pixel_values).logits`` as a
    float32 array (m, K). Eval mode, ``torch.inference_mode()``, fixed-size batches as in
    :func:`from_torchvision`. The class names are read from ``model.config.id2label``.

    Parameters
    ----------
    model : transformers PreTrainedModel
        An image classification model (for example ``AutoModelForImageClassification``); moved
        to ``device`` and put in eval mode (in place).
    processor : image processor or None, default None
        The model's image processor; None feeds the tensor (m, 3, H, W) unchanged.
    device : str, torch.device or None, default None
        None picks "cuda", else "mps", else "cpu".
    batch_size : int, default 32
        Images per forward pass. Pass the same ``batch_size`` to :func:`explain`.
    half : bool, default False
        Run in float16; as in :func:`from_torchvision` (weights converted in place, float16 logits).

    Returns
    -------
    callable
        ``f(batch) -> logits`` with attributes ``model_name``, ``device``, ``batch_size`` and
        ``class_names``.

    Raises
    ------
    OptionalDependencyError
        When torch is not installed.
    ValueError
        For an unknown device or a batch_size below 1.

    Notes
    -----
    Cost: one forward pass per ``batch_size`` images. Licences: transformers is Apache-2.0;
    check the licence of the checkpoint you load (its model card).

    Examples
    --------
    >>> import numpy as np, torch, transformers
    >>> from shapcub import image
    >>> cfg = transformers.ViTConfig(image_size=16, patch_size=8, hidden_size=8,
    ...     num_hidden_layers=1, num_attention_heads=2, intermediate_size=8, num_labels=3)
    >>> torch.manual_seed(0)  # doctest: +ELLIPSIS
    <torch._C.Generator object at ...>
    >>> net = transformers.ViTForImageClassification(cfg)
    >>> f = image.from_transformers(net, device="cpu", batch_size=4)
    >>> f(np.zeros((2, 16, 16, 3), np.float32)).shape
    (2, 3)
    """
    torch = _torch("from_transformers")
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"model must be a transformers model (a torch.nn.Module), not {type(model).__name__}")
    if processor is not None and not callable(processor):
        raise TypeError("processor must be the model's image processor (callable), or None")
    bs = _check_batch_size(batch_size)
    dev = _pick_device(torch, device)
    model = _prepare_net(model, dev, half)
    id2label = getattr(getattr(model, "config", None), "id2label", None) or {}
    names = [str(id2label[i]) for i in sorted(id2label)] if id2label else None
    if names is not None and all(s == f"LABEL_{i}" for i, s in enumerate(names)):
        names = None

    def forward(batch: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            b = np.asarray(batch, np.float32)
            if processor is not None:
                inputs = processor(images=list(b), return_tensors="pt", do_rescale=False)
                pv = inputs["pixel_values"].to(dev)
            else:
                pv = torch.from_numpy(np.ascontiguousarray(b.transpose(0, 3, 1, 2))).to(dev)
            if half:
                pv = pv.half()
            return _to_numpy(_logits_of(model(pixel_values=pv)))

    return _TorchClassifier(forward, bs, dev, type(model).__name__, names, half)


SAM_DEFAULT = "facebook/sam-vit-base"


def sam_masks(image: Any, model_id: str = SAM_DEFAULT, *, points_per_batch: int = 64, device: Any = None,
              **pipeline_kw: Any) -> list[np.ndarray]:
    """Masks of the objects and parts of an image from Segment Anything, for ``players(masks=)``.

    Runs the ``transformers`` mask-generation pipeline (automatic mask generation on a grid of
    point prompts) and returns its masks, largest first. The masks overlap and leave pixels
    uncovered; :func:`players` turns them into players (smaller masks win, leftover pixels to the
    nearest segment or to a "rest" player).

    Default checkpoint: ``facebook/sam-vit-base`` (SAM ViT-B, Meta; licence Apache-2.0, weights
    about 375 MB, downloaded once by Hugging Face). Smaller Apache-2.0 alternatives with the same
    interface: ``Zigeng/SlimSAM-uniform-77`` (about 39 MB). Only permissively licensed checkpoints
    should be used; SAM 3 (custom licence) and FastSAM or Ultralytics models (AGPL) are not
    supported here.

    Parameters
    ----------
    image : ndarray or PIL image
        As for :func:`players`.
    model_id : str, default "facebook/sam-vit-base"
        A SAM checkpoint on the Hugging Face hub (or a local directory).
    points_per_batch : int, default 64
        Point prompts per forward pass (memory against speed).
    device : str or None, default None
        None picks "cuda", else "mps", else "cpu".
    **pipeline_kw
        Passed to the pipeline call, for example ``pred_iou_thresh=0.9``.

    Returns
    -------
    list of ndarray of bool
        Masks (H, W), largest first.

    Raises
    ------
    OptionalDependencyError
        When torch, transformers or pillow is not installed.

    Notes
    -----
    No call of the explained model; cost is SAM's automatic mask generation (seconds per image
    on a laptop). The masks depend on the checkpoint and its version; the guarantee of an
    explanation built on them is conditional on the stored segmentation (it is stored with the
    explanation).

    Examples
    --------
    >>> import numpy as np
    >>> from shapcub import image
    >>> img = np.zeros((64, 64, 3), np.uint8)
    >>> masks = image.sam_masks(img)       # doctest: +SKIP
    >>> P = image.players(img, masks=masks)  # doctest: +SKIP
    """
    torch = _torch("sam_masks")
    try:
        import transformers
    except ImportError as exc:
        raise OptionalDependencyError("transformers is needed for sam_masks; pip install transformers") from exc
    try:
        from PIL import Image
    except ImportError as exc:
        raise OptionalDependencyError("pillow is needed for sam_masks; pip install 'shapcub[image]'") from exc
    img, _ = _as_image(image)
    H, W = img.shape[:2]
    dev = _pick_device(torch, device)
    gen = transformers.pipeline("mask-generation", model=model_id, device=dev)
    pil = Image.fromarray(np.round(img * 255).astype(np.uint8))
    out = gen(pil, points_per_batch=int(points_per_batch), **pipeline_kw)
    masks = [np.asarray(m, dtype=bool) for m in out["masks"]]
    masks = [m if m.shape == (H, W) else _resize_labels(m.astype(np.int64), H, W).astype(bool) for m in masks]
    return sorted(masks, key=lambda m: -int(m.sum()))
