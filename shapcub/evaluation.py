"""Evaluation: every distinct coalition evaluated once per explained row.

``CoalitionStore`` keeps the evaluated coalitions packed with their raw output vectors and
serves the centred game w(S) = v(S) - v(empty) to the rules; a coalition that was not evaluated
raises ``MissingCoalitionError`` (no extra model call is ever made after evaluation).
``evaluate_rows`` fills each model call with whole coalition blocks of consecutive rows.
The one exception to "once": when nothing repeats an input (one background row, or a game), the
full coalition is evaluated a second time in the same call for the repeatability check D0
(``Masker`` with B = 1; ``_RepeatCheck`` around a game).
``roundoff_floors`` gives the heuristic round-off thresholds; M is the largest
|value| or, for log-odds from predict_proba, the largest 1 / min(p, 1 - p) behind a value when larger.
"""
from __future__ import annotations

import functools
import math
import time
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from . import designs, theory
from ._common import MissingCoalitionError, Progress, parse_method
from ._types import Floors
from .masking import Masker

if TYPE_CHECKING:
    from ._types import Plan

_U64 = 2.0 ** -53
_UNIT_ROUNDOFF = {np.dtype("float32"): 2.0 ** -24, np.dtype("float16"): 2.0 ** -11}


# ------------------------------------------------------------------ packed lookup
def _as_coalitions(coalitions: np.ndarray, n: int | None = None) -> np.ndarray:
    c = np.asarray(coalitions)
    if c.ndim == 1:
        c = c[None, :]
    if c.ndim != 2 or (n is not None and c.shape[1] != n):
        raise ValueError(f"coalitions must have shape (m, {'n' if n is None else n}), got {c.shape}")
    return np.ascontiguousarray(c, dtype=bool)


class _Lookup:
    """Sorted keys of packed coalitions: uint64 for n <= 64, a void view of the packed bytes
    otherwise; shared by the stores of all rows of one design."""

    def __init__(self, packed: np.ndarray, n: int) -> None:
        self.n = n
        keys = self.keys(packed)
        self.order = np.argsort(keys, kind="stable")
        self.sorted = keys[self.order]
        if len(keys) > 1 and np.any(self.sorted[1:] == self.sorted[:-1]):
            raise ValueError("the coalitions of a store must be distinct")

    def keys(self, packed: np.ndarray) -> np.ndarray:
        nb = packed.shape[1]
        if self.n <= 64:
            wide = np.zeros((len(packed), 8), dtype=np.uint8)
            wide[:, :nb] = packed
            return wide.view("<u8").reshape(-1)
        return np.ascontiguousarray(packed).view(np.dtype((np.void, nb))).reshape(-1)

    def find(self, packed: np.ndarray) -> np.ndarray:
        """Row ids of packed coalitions; MissingCoalitionError if any is absent."""
        k = self.keys(packed)
        if len(self.sorted) == 0:
            pos = np.zeros(len(k), dtype=np.intp)
            hit = np.zeros(len(k), dtype=bool)
        else:
            pos = np.minimum(np.searchsorted(self.sorted, k), len(self.sorted) - 1)
            hit = self.sorted[pos] == k
        if not hit.all():
            missing = int((~hit).sum())
            raise MissingCoalitionError(f"{missing:,} requested coalition(s) were not evaluated; "
                                        "no model call is made after evaluation")
        return self.order[pos]


def _with_ends(unique: np.ndarray, n: int) -> np.ndarray:
    """Distinct coalitions with the empty and the full coalition appended when missing."""
    ends = [np.zeros(n, bool), np.ones(n, bool)]
    have = [bool(np.any(~unique.any(axis=1))), bool(np.any(unique.all(axis=1)))] if len(unique) else [False, False]
    extra = [e for e, h in zip(ends, have) if not h]
    return np.concatenate([unique, np.array(extra, dtype=bool).reshape(-1, n)]) if extra else unique


def _design(design: np.ndarray) -> np.ndarray:
    c = _as_coalitions(design)
    return _with_ends(designs.unique_coalitions(c)[0], c.shape[1])


# ------------------------------------------------------------------ store
class CoalitionStore:
    """Every distinct coalition evaluated once (per row), kept packed, with its raw K-vector.

    ``raw`` holds model outputs (background means) as returned; ``centred`` and
    ``replay`` serve w(S) = v(S) - v(empty) in float64."""

    n: int
    n_outputs: int
    packed: np.ndarray
    raw: np.ndarray
    v_empty: np.ndarray
    v_grand: np.ndarray
    output_dtype: np.dtype
    max_abs_raw: np.ndarray
    grand_spread: np.ndarray | None
    n_model_calls: int
    n_predictions: int

    def __init__(self, packed: np.ndarray, raw: np.ndarray, lookup: _Lookup, *, output_dtype: np.dtype,
                 grand_spread: np.ndarray | None, n_model_calls: int, n_predictions: int,
                 roundoff_scale: np.ndarray | None = None) -> None:
        """Internal; use ``evaluate``, ``from_table`` or ``evaluate_rows``. ``roundoff_scale`` (K,):
        largest rounding scale of a prediction behind any stored value (log-odds from predict_proba,
        Masker._select); the round-off floors use max(max_abs_raw, roundoff_scale)."""
        self.n = lookup.n
        self.packed = packed
        self.raw = raw
        self.n_outputs = raw.shape[1]
        self._lookup = lookup
        ends = np.packbits(np.array([np.zeros(self.n, bool), np.ones(self.n, bool)]), axis=1)
        i0, i1 = lookup.find(ends)
        self.v_empty = raw[i0].copy()
        self.v_grand = raw[i1].copy()
        self.output_dtype = np.dtype(output_dtype)
        self.max_abs_raw = np.abs(raw).max(axis=0)
        self._roundoff_scale = None if roundoff_scale is None else np.asarray(roundoff_scale, dtype=np.float64)
        self.grand_spread = grand_spread
        self.n_model_calls = int(n_model_calls)
        self.n_predictions = int(n_predictions)

    @classmethod
    def evaluate(cls, value_fn: Callable[[np.ndarray], np.ndarray], design: np.ndarray, *,
                 output_dtype: np.dtype | None = None,
                 progress: Callable[[Progress], None] | None = None) -> "CoalitionStore":
        """Deduplicate the design (adding empty and full coalitions) and evaluate it once.

        A ``Masker`` is evaluated for its first explained row in memory-capped calls (progress
        after each); any other callable is called once on all distinct coalitions."""
        coal = _design(design)
        if isinstance(value_fn, Masker):
            for _, store in _evaluate_masker(value_fn, coal, [0], progress):
                if output_dtype is not None:
                    store.output_dtype = np.dtype(output_dtype)
                return store
        n = coal.shape[1]
        calls0 = getattr(value_fn, "n_model_calls", None)
        preds0 = getattr(value_fn, "n_predictions", None)
        out = np.asarray(value_fn(coal))
        if out.ndim == 1:
            out = out[:, None]
        if out.ndim != 2 or out.shape[0] != len(coal):
            raise ValueError(f"the value function returned shape {out.shape} for {len(coal)} coalitions")
        dtype = next((d for d in (output_dtype, getattr(value_fn, "output_dtype", None)) if d is not None), out.dtype)
        raw = np.ascontiguousarray(out, dtype=np.float64)
        calls = 1 if calls0 is None else value_fn.n_model_calls - calls0
        preds = len(coal) if preds0 is None else value_fn.n_predictions - preds0
        packed = np.packbits(coal, axis=1)
        store = cls(packed, raw, _Lookup(packed, n), output_dtype=dtype,
                    grand_spread=getattr(value_fn, "grand_spread", None), n_model_calls=calls, n_predictions=preds,
                    roundoff_scale=getattr(value_fn, "_max_scale", None))
        if progress is not None:
            progress(Progress(1, 1, preds, preds, 1, 1, 0.0))
        return store

    @classmethod
    def from_table(cls, coalitions: np.ndarray, raw: np.ndarray, *, n_model_calls: int = 0,
                   n_predictions: int = 0, output_dtype: np.dtype = np.dtype("float64")) -> "CoalitionStore":
        """Store from given rows (rows of a data set, tests, factories); no evaluation. Repeated
        coalitions must carry identical values; the empty and the full coalition must be present."""
        c = _as_coalitions(coalitions)
        r = np.asarray(raw, dtype=np.float64)
        r = r[:, None] if r.ndim == 1 else r
        if r.ndim != 2 or len(r) != len(c):
            raise ValueError(f"raw must have one row per coalition ({len(c)}), got shape {np.shape(raw)}")
        uniq, inv = designs.unique_coalitions(c)
        if len(uniq) < len(c):
            first = np.unique(inv, return_index=True)[1]
            if not np.array_equal(r[first[inv]], r, equal_nan=True):
                raise ValueError("a coalition is given twice with different values")
            r = r[first]
        if not (np.any(~uniq.any(axis=1)) and np.any(uniq.all(axis=1))):
            raise ValueError("the table must contain the empty and the full coalition")
        packed = np.packbits(uniq, axis=1)
        return cls(packed, np.ascontiguousarray(r), _Lookup(packed, uniq.shape[1]), output_dtype=output_dtype,
                   grand_spread=None, n_model_calls=n_model_calls, n_predictions=n_predictions)

    def coalitions(self) -> np.ndarray:
        """(m, n) bool copy of the evaluated coalitions, in evaluation order."""
        return np.unpackbits(self.packed, axis=1, count=self.n).astype(bool)

    def index(self, coalitions: np.ndarray) -> np.ndarray:
        """Row ids of coalitions (vectorised); MissingCoalitionError if any is absent."""
        return self._lookup.find(np.packbits(_as_coalitions(coalitions, self.n), axis=1))

    def centred(self, coalitions: np.ndarray, column: int = 0) -> np.ndarray:
        """w(S) = v(S) - v(empty) for each row given, repeated rows included (float64)."""
        return self.raw[self.index(coalitions), column] - self.v_empty[column]

    def replay(self, column: int = 0) -> Callable[[np.ndarray], np.ndarray]:
        """Centred game served from the store; raises MissingCoalitionError on unknown rows."""
        if not 0 <= column < self.n_outputs:
            raise IndexError(f"output column {column} out of range for {self.n_outputs} columns")
        return functools.partial(self.centred, column=column)


# ------------------------------------------------------------------ rows
def _evaluate_masker(masker: Masker, coal: np.ndarray, rows: Sequence[int],
                     progress: Callable[[Progress], None] | None) -> Iterator[tuple[int, CoalitionStore]]:
    """Stores of rows from shared model calls; ``coal`` holds distinct coalitions incl. both ends."""
    n, m, R, B = coal.shape[1], len(coal), len(rows), masker.background_rows
    packed = np.packbits(coal, axis=1)
    lookup = _Lookup(packed, n)
    full = int(np.flatnonzero(coal.all(axis=1))[0])
    calls_total = math.ceil(R * m / masker._per_call)
    buffers: dict[int, np.ndarray] = {}
    spreads: dict[int, np.ndarray] = {}
    scales: dict[int, np.ndarray] = {}
    calls: dict[int, int] = {}
    done = calls_done = 0
    t0 = time.perf_counter()
    for start, stop, vals, spread, scale in masker._batches(coal, rows):
        calls_done += 1
        finished = []
        for p in range(start // m, (stop - 1) // m + 1):
            lo, hi = max(start, p * m), min(stop, (p + 1) * m)
            if p not in buffers:
                buffers[p] = np.empty((m, vals.shape[1]), dtype=np.float64)
                calls[p] = 0
            buffers[p][lo - p * m:hi - p * m] = vals[lo - start:hi - start]
            if scale is not None:
                top = scale[lo - start:hi - start].max(axis=0)
                scales[p] = top if p not in scales else np.maximum(scales[p], top)
            calls[p] += 1
            if lo <= p * m + full < hi:
                spreads[p] = spread[p * m + full - start]
            if hi == (p + 1) * m:
                finished.append(p)
        done += len(finished)
        if progress is not None:
            elapsed = time.perf_counter() - t0
            progress(Progress(calls_done, calls_total, stop * B, R * m * B, done, R,
                              elapsed / calls_done * (calls_total - calls_done)))
        for p in finished:
            store = CoalitionStore(packed, buffers.pop(p), lookup, output_dtype=masker.output_dtype,
                                   grand_spread=spreads.pop(p), n_model_calls=calls.pop(p),
                                   n_predictions=m * B + int(masker._repeat_check),
                                   roundoff_scale=scales.pop(p, None))
            yield int(rows[p]), store


def evaluate_rows(masker: Masker, design: np.ndarray, rows: Sequence[int], *,
                  progress: Callable[[Progress], None] | None = None) -> Iterator[tuple[int, CoalitionStore]]:
    """Stores of several explained rows, in row order, from model calls batched across rows.
    A model exception becomes ModelError. The design (with empty and full coalitions)
    is deduplicated once and shared; a store's ``n_model_calls`` counts the calls that carried
    any of its coalitions."""
    coal = _design(design)
    if coal.shape[1] != masker.n:
        raise ValueError(f"the design has {coal.shape[1]} players, the masker {masker.n}")
    return _evaluate_masker(masker, coal, list(rows), progress)


class _RepeatCheck:
    """A value function evaluated with its full coalition twice, in the same call (check D0).

    A game has no repeated input to compare (a model's B >= 2 background rows give the full
    coalition B identical inputs). Wrapped, each call that contains the full coalition appends one
    copy of it; ``grand_spread`` (K,) is |first - second| of its values, and the call returns the
    values of the coalitions passed, the copy left out. ``n_model_calls`` and ``n_predictions`` count
    the calls and the coalitions evaluated, the copy included. Read by ``CoalitionStore.evaluate``."""

    def __init__(self, value_fn: Callable[[np.ndarray], np.ndarray]) -> None:
        self.value_fn = value_fn
        self.grand_spread: np.ndarray | None = None
        self.n_model_calls = 0
        self.n_predictions = 0
        dtype = getattr(value_fn, "output_dtype", None)
        if dtype is not None:
            self.output_dtype = dtype

    def __call__(self, coalitions: np.ndarray) -> np.ndarray:
        c = _as_coalitions(coalitions)
        full = np.flatnonzero(c.all(axis=1))
        ext = np.concatenate([c, c[full[:1]]]) if len(full) else c
        out = np.asarray(self.value_fn(ext))
        self.n_model_calls += 1
        self.n_predictions += len(ext)
        if out.ndim not in (1, 2) or out.shape[0] != len(ext):
            raise ValueError(f"the value function returned shape {out.shape} for {len(ext)} coalitions")
        if len(full):
            two = np.asarray(out[[full[0], -1]], dtype=np.float64).reshape(2, -1)
            spread = np.abs(two[1] - two[0])
            self.grand_spread = spread if self.grand_spread is None else np.maximum(self.grand_spread, spread)
            out = out[:-1]
        return out


# the plan note of the image and text front ends: the full input again, in its own call;
# explanation.repeat_clause counts its prediction like the notes of planning._with_repeat_check
REPEAT_NOTE_SEPARATE = ("the full input is evaluated a second time in a separate model call to check that "
                        "the output is repeatable and does not depend on the other inputs of its batch")


class _SeparateRepeatCheck:
    """A value function whose full coalition is evaluated again in a separate call (D0).

    Each call that contains the full coalition is followed by a second call of ``value_fn`` with the
    full coalition alone; ``grand_spread`` (K,) is |first - second|. A model batched by
    ``FixedBatches`` sees the full input in a different batch (other companions, the same batch shape),
    so the check also catches outputs that depend on the batch. ``n_model_calls`` and ``n_predictions``
    are the deltas of ``value_fn``'s own counters when it has them (a ``RenderedGame``: model calls and
    inputs scored), else the calls of ``value_fn`` and the coalitions passed to it."""

    def __init__(self, value_fn: Callable[[np.ndarray], np.ndarray]) -> None:
        self.value_fn = value_fn
        self.grand_spread: np.ndarray | None = None
        self._own = hasattr(value_fn, "n_model_calls") and hasattr(value_fn, "n_predictions")
        self._calls0 = int(value_fn.n_model_calls) if self._own else 0
        self._preds0 = int(value_fn.n_predictions) if self._own else 0
        self._calls = self._preds = 0

    @property
    def output_dtype(self) -> np.dtype | None:
        """The precision of the model's scores, read from ``value_fn`` when it is asked (after the
        evaluation): a ``RenderedGame`` knows it only once it has scored a batch, so reading it at
        construction would lose float32 and with it the rounding level of the checks."""
        dtype = getattr(self.value_fn, "output_dtype", None)
        return None if dtype is None else np.dtype(dtype)

    @property
    def n_model_calls(self) -> int:
        return int(self.value_fn.n_model_calls) - self._calls0 if self._own else self._calls

    @property
    def n_predictions(self) -> int:
        return int(self.value_fn.n_predictions) - self._preds0 if self._own else self._preds

    def _one(self, c: np.ndarray) -> np.ndarray:
        out = np.asarray(self.value_fn(c))
        self._calls += 1
        self._preds += len(c)
        if out.ndim not in (1, 2) or out.shape[0] != len(c):
            raise ValueError(f"the value function returned shape {out.shape} for {len(c)} coalitions")
        return out

    def __call__(self, coalitions: np.ndarray) -> np.ndarray:
        c = _as_coalitions(coalitions)
        out = self._one(c)
        full = np.flatnonzero(c.all(axis=1))
        if len(full):
            again = self._one(c[full[:1]].copy())
            two = np.stack([np.asarray(out[full[0]], dtype=np.float64).reshape(-1),
                            np.asarray(again[0], dtype=np.float64).reshape(-1)])
            spread = np.abs(two[1] - two[0])
            self.grand_spread = spread if self.grand_spread is None else np.maximum(self.grand_spread, spread)
        return out


def as_scores(out: Any, batch_size: int) -> np.ndarray:
    """A model's return value as a numpy array of scores, or a TypeError that says what to return.

    Accepts arrays, lists and tensors (torch: detached and moved to the CPU; bfloat16, which numpy
    lacks, as float32). A dict (for example a Hugging Face output with ``logits``), a tuple of several
    outputs, or ragged or non-numeric values raise with the fix.
    """
    if isinstance(out, Mapping):
        keys = ", ".join(repr(k) for k in list(out)[:6])
        if "input_ids" in out:
            raise TypeError(f"the model returned a {type(out).__name__} (keys {keys}): that is a tokenizer's "
                            "output, not scores. Pass a model that returns scores, for example "
                            "shapcub.language.from_transformers(model, tokenizer)")
        raise TypeError(f"the model returned a {type(out).__name__} (keys {keys}), not an array of scores: "
                        f"return the scores themselves, shape ({batch_size},) or ({batch_size}, classes), for "
                        "example out['logits']")
    if isinstance(out, tuple) and len(out) != batch_size:
        raise TypeError(f"the model returned a tuple of {len(out)} items for a batch of {batch_size} inputs, not "
                        f"an array of scores: return the scores themselves, shape ({batch_size},) or "
                        f"({batch_size}, classes), for example out[0]")
    if hasattr(out, "detach") and hasattr(out, "cpu") and hasattr(out, "numpy"):      # a torch tensor
        out = out.detach().cpu()
        if "bfloat16" in str(getattr(out, "dtype", "")):
            out = out.float()
        out = out.numpy()
    try:
        arr = np.asarray(out)
    except (ValueError, TypeError) as exc:
        raise TypeError(f"the model returned {type(out).__name__} values that are not one array of numbers "
                        f"({exc}); return an array of scores, shape ({batch_size},) or ({batch_size}, classes)"
                        ) from None
    if arr.dtype.hasobject or arr.dtype.kind not in "biuf":
        raise TypeError(f"the model returned values of dtype {arr.dtype}, not numbers; return an array of "
                        f"scores, shape ({batch_size},) or ({batch_size}, classes)")
    return arr


class FixedBatches:
    """Score any number of inputs in batches of exactly ``batch_size`` inputs.

    Each model call receives ``batch_size`` inputs: the last batch is padded with copies of the first
    input of the call, and the scores of the padding are dropped. An input's score then never depends
    on the shape of the batch it was scored in (on GPUs a different batch size can change outputs by
    about 1e-5 relative); it can still depend on the other inputs of its batch when the model mixes
    them (batch statistics), which the repeatability check (the full input again, in a separate call)
    detects. Counters: ``n_model_calls`` (calls of ``score``), ``n_inputs`` (inputs scored, padding
    excluded), ``n_padding`` (padding inputs).

    Parameters
    ----------
    score : callable
        ``score(batch) -> scores`` with ``scores`` of shape (batch_size,) or (batch_size, K).
    batch_size : int
        Inputs per call, at least 1.
    prepare : callable or None, default None
        ``prepare(items) -> batch`` turns the ``batch_size`` items of one call (a slice of the
        array, or a list) into what ``score`` takes, for example rendering coalitions into images
        one batch at a time. None passes the items unchanged.

    Scores go through :func:`as_scores` (torch tensors accepted; a dict or a tuple of outputs raises
    with the fix). The attribute ``progress`` (None by default) may be set to a callable
    ``progress(calls_done, calls_total, inputs_total, seconds_of_the_call)``, called after each model
    call, for example a :class:`MediaProgress`.
    """

    def __init__(self, score: Callable[[Any], Any], batch_size: int, *,
                 prepare: Callable[[Any], Any] | None = None) -> None:
        if not callable(score):
            raise TypeError("score must be a callable that scores one batch of inputs")
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)):
            raise TypeError(f"batch_size={batch_size!r} is not accepted: batch_size is an int")
        if batch_size < 1:
            raise ValueError(f"batch_size={batch_size} is not accepted: batch_size must be at least 1")
        if prepare is not None and not callable(prepare):
            raise TypeError("prepare must be None or a callable")
        self.score = score
        self.batch_size = int(batch_size)
        self.prepare = prepare
        self.n_model_calls = 0
        self.n_inputs = 0
        self.n_padding = 0
        self.output_dtype: np.dtype | None = None
        # progress(calls_done, calls_total, inputs_total, seconds_of_this_call) after each call, or None
        self.progress: Callable[[int, int, int, float], None] | None = None

    def n_calls(self, m: int) -> int:
        """Model calls needed for ``m`` inputs: ceil(m / batch_size)."""
        return -(-int(m) // self.batch_size)

    def __call__(self, inputs: Any) -> np.ndarray:
        """Scores of ``inputs`` (an array (m, ...) or a sequence of m items), shape (m,) or (m, K)."""
        is_array = isinstance(inputs, np.ndarray)
        m = len(inputs)
        if m == 0:
            return np.zeros(0, dtype=np.float64)
        bs = self.batch_size
        parts: list[np.ndarray] = []
        for s in range(0, m, bs):
            e = min(s + bs, m)
            pad = bs - (e - s)
            if is_array:
                chunk = inputs[s:e]
                if pad:
                    chunk = np.concatenate([chunk, np.repeat(inputs[:1], pad, axis=0)])
            else:
                chunk = list(inputs[s:e]) + [inputs[0]] * pad
            batch = self.prepare(chunk) if self.prepare is not None else chunk
            del chunk
            t0 = time.monotonic()
            out = as_scores(self.score(batch), bs)
            del batch
            self.n_model_calls += 1
            if self.progress is not None:
                self.progress(s // bs + 1, -(-m // bs), m, time.monotonic() - t0)
            if out.ndim not in (1, 2) or out.shape[0] != bs:
                raise ValueError(f"score returned shape {out.shape} for a batch of {bs} inputs; it must return "
                                 f"({bs},) or ({bs}, K)")
            self.n_inputs += e - s
            self.n_padding += pad
            parts.append(out[:e - s])
        out = np.concatenate(parts)
        self.output_dtype = out.dtype
        return out


class MediaProgress:
    """Estimate and progress lines on stderr for image and text explanations (``FixedBatches.progress``).

    After the first model call of a run of several calls, the time of that call gives an estimate of
    the whole run; when it is above ``min_seconds`` (10 s) one line says what is planned and how long
    it should take, then "about {t} left" lines follow (on a terminal one line rewritten at most every
    2 s, otherwise one line per 30 s), as for tabular explanations. Shorter runs print nothing.
    Interrupting (Ctrl-C) stops the run and leaves nothing behind: nothing is written to disk.
    """

    def __init__(self, noun: str, batch_size: int, *, min_seconds: float = 10.0, stream: Any = None) -> None:
        import sys
        self.noun, self.batch_size, self.min_seconds = noun, int(batch_size), float(min_seconds)
        self.stream = stream if stream is not None else sys.stderr
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.active = False
        self.start = self.last = 0.0
        self.dirty = False

    @staticmethod
    def words(seconds: float) -> str:
        if seconds < 90:
            return f"{int(round(seconds))} s"
        if seconds < 5400:
            return f"{int(round(seconds / 60))} min"
        return f"{seconds / 3600:.1f} h"

    def _write(self, line: str, rewrite: bool) -> None:
        if rewrite and self.tty:
            self.stream.write("\r" + line)
            self.dirty = True
        else:
            if self.dirty:
                self.stream.write("\n")
                self.dirty = False
            self.stream.write(line + "\n")
        self.stream.flush()

    def __call__(self, done: int, total: int, inputs: int, seconds: float) -> None:
        now = time.monotonic()
        if done == 1:
            self.start, self.last = now - seconds, now
            estimate = seconds * total
            self.active = total > 1 and estimate > self.min_seconds
            if self.active:
                self._write(f"shapcub: {inputs:,} {self.noun} planned in {total:,} model calls of "
                            f"{self.batch_size}; about {self.words(estimate)} (timed on the first call; Ctrl-C "
                            "stops it)", rewrite=False)
            return
        if not self.active:
            return
        if done >= total:
            if self.dirty:
                self.stream.write("\n")
                self.stream.flush()
                self.dirty = False
            self.active = False
            return
        if now - self.last < (2.0 if self.tty else 30.0):
            return
        self.last = now
        left = (now - self.start) / done * (total - done)
        self._write(f"shapcub: {done:,}/{total:,} model calls · about {self.words(left)} left", rewrite=True)


class RenderedGame:
    """A game from a render function and a batched model: coalition -> input -> model -> output.

    ``game(S)`` renders every coalition (a bool row of ``S``, shape (m, n)) with ``render``, scores
    the inputs in fixed-size batches (``FixedBatches``: rendering happens one batch at a time, so
    memory stays at one batch) and maps the scores to one number per input with ``output``. Its
    counters are those of the model: ``n_model_calls`` and ``n_predictions`` (inputs scored, padding
    excluded), which the explanation reports.

    Parameters
    ----------
    render : callable
        ``render(coalition) -> input`` for a bool array (n,): the input as the model sees it.
    score : callable
        ``score(batch) -> scores`` of shape (batch_size,) or (batch_size, K).
    batch_size : int
        Inputs per model call.
    stack : callable or None, default None
        ``stack(list of inputs) -> batch``; None uses ``np.stack`` for arrays and a list otherwise.
    output : callable or None, default None
        ``output(scores) -> values`` (m,), for example the log-odds of a fixed target class from
        (m, K) logits; None keeps the scores, which must then be (m,).
    """

    def __init__(self, render: Callable[[np.ndarray], Any], score: Callable[[Any], Any], batch_size: int, *,
                 stack: Callable[[list], Any] | None = None,
                 output: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
        if not callable(render):
            raise TypeError("render must be a callable from a coalition (bool array) to an input")
        self.render = render
        self.output = output
        self._stack = stack
        self.batches = FixedBatches(score, batch_size, prepare=self._prepare)

    def _prepare(self, coalitions: np.ndarray) -> Any:
        items = [self.render(np.asarray(c, dtype=bool)) for c in coalitions]
        if self._stack is not None:
            return self._stack(items)
        return np.stack(items) if isinstance(items[0], np.ndarray) else items

    @property
    def n_model_calls(self) -> int:
        return self.batches.n_model_calls

    @property
    def n_predictions(self) -> int:
        return self.batches.n_inputs

    @property
    def output_dtype(self) -> np.dtype | None:
        return self.batches.output_dtype

    def __call__(self, coalitions: np.ndarray) -> np.ndarray:
        c = _as_coalitions(coalitions)
        scores = self.batches(c)
        out = np.asarray(self.output(scores) if self.output is not None else scores)
        if out.ndim == 2 and out.shape[1] == 1:
            out = out[:, 0]
        if out.shape != (len(c),):
            raise ValueError(f"the game's output has shape {out.shape} for {len(c)} coalitions; pass output= "
                             "to map the model's scores to one number per input")
        return out


def probe_design(rule: Callable[[Callable[[np.ndarray], np.ndarray]], object], n: int) -> np.ndarray:
    """Distinct coalitions a rule requests, recorded on a zero game (first-request order)."""
    seen: list[np.ndarray] = []

    def zero(coalitions: np.ndarray) -> np.ndarray:
        c = _as_coalitions(coalitions, n)
        seen.append(c.copy())
        return np.zeros(len(c))

    rule(zero)
    return designs.unique_coalitions(np.concatenate(seen))[0] if seen else np.zeros((0, n), dtype=bool)


# ------------------------------------------------------------------ round-off floors
@functools.lru_cache(maxsize=256)
def _weight_norm(rule: str, n: int, a: int | None, b: int | None, seed: int | None) -> float:
    """||w||, memoised by (rule, n, a, b, seed)."""
    if rule == "hybrid":
        return theory.weight_norm("hybrid", n, player=0, seed=seed)
    return theory.weight_norm("hermite", n, player=0, a=a, b=b)


@functools.lru_cache(maxsize=64)
def _array_rows(n: int, seed: int | None) -> int:
    """N_A: rows of the hybrid's array (designs.assign_columns(n, None, seed), a multiset)."""
    return len(designs.assign_columns(n, None, seed))


def roundoff_floors(store: CoalitionStore, plan: Plan, column: int = 0) -> Floors:
    """Per-statistic round-off floors (heuristic thresholds of D1-D3; NaN for a
    statistic the method does not compute)."""
    method, params = plan.method, dict(plan.params)
    if method not in ("enumeration", "trivial", "hybrid", "permutation"):
        method, ab = parse_method(method)
        params.update(ab)
    dt = np.dtype(store.output_dtype)
    u = _UNIT_ROUNDOFF.get(dt, _U64)
    kappa = 8.0 if dt in _UNIT_ROUNDOFF else 1.0
    n, B = plan.n, plan.background_rows
    M = float(store.max_abs_raw[column])
    scale = getattr(store, "_roundoff_scale", None)
    if scale is not None:                     # log-odds from predict_proba: error u / min(p, 1 - p) per prediction
        M = max(M, float(np.asarray(scale).reshape(-1)[column]))
    sigma = max(kappa * u * M / math.sqrt(3 * B), 4 * _U64 * M)
    L = math.sqrt(2 * math.log(2 * n))
    L2 = math.sqrt(2 * math.log(n * n)) if n > 1 else 0.0
    seed = params.get("seed")
    if method == "hybrid":
        norm = _weight_norm("hybrid", n, None, None, seed)
    elif method == "permutation":
        norm = math.sqrt(2.0 / params["n_pairs"])
    elif method.startswith("hermite("):
        norm = _weight_norm("hermite", n, int(params["a"]), int(params["b"]), None)
    else:
        norm = 1.0
    G = 6 * sigma * (math.sqrt(n) * norm + 2) * (1 + n / 256)
    R = C = F = float("nan")
    if method == "hybrid":
        R = 6 * sigma * (norm + _weight_norm("hermite", n, 2, 2, None)) * L
        F = 6 * sigma * math.sqrt(2 + 16 / _array_rows(n, seed)) * L2
    if method == "hybrid" or (method.startswith("hermite(") and int(params["a"]) >= 2 and int(params["b"]) >= 2):
        C = 6 * sigma * math.sqrt((n - 1) + (n - 3) ** 2) * L
    return Floors(G=G, R=R, C=C, F=F, sigma=sigma)
