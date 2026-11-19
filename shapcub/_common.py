"""Shared vocabulary of the practitioner layer: guarantee labels, errors, warnings,
number formatting, the wording rule, method words, output words, feature lookup, JSON helpers and
the result-memory model. numpy only; optional libraries via ``optional_import``."""
from __future__ import annotations

import difflib
import importlib
import math
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence

import numpy as np

Method = str  # "trivial" | "enumeration" | "hybrid" | "hermite(a,b)" | "permutation"
Goal = Literal["default", "rough", "exact"]
OutputKind = Literal["probability", "log_odds", "margin", "prediction", "game"]
Status = Literal["no_warning", "warning", "fallback"]
Theme = Literal["auto", "light", "dark"]
Tier = Literal["full", "index", "sums", "none"]
RowSelector = Any  # int | slice | Sequence[int] | np.ndarray of bool
ProgressArg = Any  # "auto" | bool | Callable[[Progress], None]

# ------------------------------------------------------------------ guarantee labels
G_ALL = "exact for every model"
G_RANDOM = "random estimate; exact if interaction order <= 2"
G_EST = "estimate, no guarantee"
G_ROWS = "interval over rows (sampling of the data set, not estimation error)"
OUTPUT_KINDS: tuple[str, ...] = ("probability", "log_odds", "margin", "prediction", "game")

DEFAULTS: Mapping[str, Any] = MappingProxyType({  # one constant per default
    "ENUMERATE_MAX_PREDICTIONS": 1_000_000,
    "ENUMERATE_MAX_N": 20,
    "CLASSIFIER_OUTPUT": "probability",
    "SEED": None,
    "THRESHOLD_POLICY": "flag",
    "PAIR_INDEX": "simpson+projection",
    "WASTEFUL_N": "hybrid",
    "MAX_BACKGROUND": 100,
    "MAX_RESULT_MEMORY": "512MB",
    "N_BOOT": 1000,
    "CI_SEED": 0,
    "CHECKPOINT_ROWS": 100,
    "MAX_CATEGORIES": 5,
})

# "(reverses with context)": the smaller end of a pair must be at least this share of the larger one, so
# that an end that is negligible against the other (absent +4, present −0.046) is not called a reversal
_REVERSE_MIN_SHARE = 0.1

# Wording rule: every occurrence of r"(?i)\bexact\w*" in any emitted string must lie inside a match
# of EXACT_ALLOWED (case-insensitive). CAUSAL is forbidden in the two texts (not in axis labels).
EXACT_ALLOWED = (r"exact for every model|exact if interaction order <= \d+|exact if no group of \d+ or more"
                 r"|exact when|exact up to rounding|exactness class|does not prove the values exact"
                 r"|goal=\"exact\"")
CAUSAL = r"\b(cause[sd]?|causing|because of|drives?|driven|driving|leads? to|due to|makes?|changes the)\b"

# Foreign keyword -> targeted TypeError message. Frozen.
FOREIGN_KEYWORDS: Mapping[str, str] = MappingProxyType({
    "max_order": "max_order is shapiq's order of computed interactions; here pairs are always computed when the method allows. To state the model's interaction order use assume_order=.",
    "max_evals": "max_evals is shap's evaluation budget; here it is budget= (coalitions per explained row).",
    "nsamples": "nsamples is shap's evaluation budget; here it is budget= (coalitions per explained row).",
    "random_state": "use seed= (None or a non-negative int).",
    "class_index": "use target= (a class label as in classes_, a column index, or 'all').",
    "link": "use output='log_odds' or output='proba' (the probability).",
    "model_output": "use output= ('auto', 'proba', 'predict', 'decision_function', 'margin', 'log_odds').",
    "feature_perturbation": "the replaced features take the values of one background row, independently of the kept ones (marginal imputation); there is no other choice.",
    "index": "shapcub computes one documented pair index; for shapiq's indices use expl.to_shapiq().",
    "approximator": "shapcub chooses the method from budget=, goal= and assume_order=; see shapcub.plan().",
    "show": "plots take show= (False by default); explain() does not.",
})

_EXACT_RE = re.compile(r"\bexact\w*", re.IGNORECASE)
_ALLOWED_RE = re.compile(EXACT_ALLOWED, re.IGNORECASE)
_CAUSAL_RE = re.compile(CAUSAL, re.IGNORECASE)
_MINUS = "−"


def G_ORDER(k: int) -> str:
    """Guarantee label for class k."""
    return f"exact if interaction order <= {k}"


@dataclass(frozen=True)
class Guarantee:
    """Guarantee of one quantity: kind, class order, label and full sentence."""

    kind: Literal["all", "order", "random", "estimate", "rows"]
    order: int | None
    label: str
    words: str


# ------------------------------------------------------------------ errors and warnings
class ShapcubError(Exception):
    """Base class of the errors shapcub raises itself.

    Each subclass also derives from the matching built-in error (``ValueError``, ``KeyError``,
    ``ImportError``, ``RuntimeError``), so ``except ValueError`` catches a ``BudgetError``.
    """


class BudgetError(ShapcubError, ValueError):
    """The budget is below the cost of the requested or the cheapest method.

    Raised by :func:`explain`, :class:`Explainer` and :func:`plan` before any model call; the
    message gives the smallest budget accepted. A ``ValueError``.
    """


class MissingCoalitionError(ShapcubError, KeyError):
    """A coalition value was requested that was not evaluated.

    Raised when a method asks the stored coalitions for one outside the evaluated design; no
    model call is ever made after evaluation. Seen only when combining a stored table with
    another rule. A ``KeyError`` whose message is printed without quotes.
    """

    def __str__(self) -> str:  # KeyError would quote the message
        return str(self.args[0]) if self.args else ""


class OptionalDependencyError(ShapcubError, ImportError):
    """An optional dependency (pandas, matplotlib, shap, shapiq) is missing.

    Raised by the method that needs it (``to_pandas``, ``plot``, ``to_shap``, ``to_shapiq``); the
    message names the package and the extra to install. An ``ImportError``.
    """


class FeatureNameError(ShapcubError, KeyError):
    """A feature name that does not exist; the message lists or suggests the names.

    Raised by views and tables that take a feature by name (``es.plot.dependence("age")``).
    A ``KeyError`` whose message is printed without quotes.
    """

    def __str__(self) -> str:  # KeyError would quote the message
        return str(self.args[0]) if self.args else ""


class ModelError(ShapcubError, RuntimeError):
    """The model is not fitted, or raised an exception on the masked rows.

    The message says how many rows were sent and how to reproduce the call; the model's own
    exception is chained (``raise ... from``), so the traceback shows it too. A ``RuntimeError``.
    """


class ShapcubWarning(UserWarning):
    """Warning that a check fired: the values may be outside the method's exactness class.

    Emitted once per call of :func:`explain` or an :class:`Explainer` (once per data set, not
    per row) with the verdict headline, when any check fired. The full story is in
    ``expl.verdict`` (``es.verdict`` for a set). Also emitted by the shap and shapiq
    conversions when the values were not adjusted or the status is "fallback". The absence of
    this warning does not prove the values exact.

    A subclass of ``UserWarning``: filter it with the ``warnings`` module.

    Examples
    --------
    >>> import warnings
    >>> import numpy as np, shapcub
    >>> X = np.random.default_rng(0).normal(size=(60, 8))
    >>> def f(Z):
    ...     return np.prod(Z[:, :6], axis=1)
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     expl = shapcub.explain(f, X[0], X, method="hybrid")
    >>> [str(w.message) for w in caught if w.category is shapcub.ShapcubWarning]
    ['WARNING: interactions of 5 or more features detected; the values are approximate.']
    """


class ShapcubNote(UserWarning):
    """Information that does not question the values, such as a subsampled background.

    Emitted when the background has more than ``max_background`` rows and is subsampled, when
    the background is taken from the explained rows, or when a probability is clipped to
    compute log-odds. A subclass of ``UserWarning``, separate from :class:`ShapcubWarning` so
    that it can be silenced on its own.

    Examples
    --------
    >>> import warnings
    >>> import numpy as np, shapcub
    >>> X = np.random.default_rng(0).normal(size=(500, 3))
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     ex = shapcub.Explainer(lambda Z: Z.sum(axis=1), X)
    >>> print(caught[0].message)
    background: 100 rows sampled from 500 (max_background); to choose the reference rows
    yourself, pass at most 100 rows or a larger max_background=

    To silence notes only: ``warnings.simplefilter("ignore", shapcub.ShapcubNote)``.
    """


@dataclass(frozen=True)
class Progress:
    """Progress of a run, counted in model calls."""

    calls_done: int
    calls_total: int
    predictions_done: int
    predictions_total: int
    rows_done: int
    rows_total: int
    seconds_left: float | None


@dataclass(frozen=True)
class OutputWords:
    """Words for the explained output. label: axes and echo; short: 'probability';
    text: noun phrase for sentences, class name cut to 3 words and output_name to 4 ('predicted
    probability of >50K'); units: echo."""

    label: str
    short: str
    text: str
    units: str


def optional_import(name: str, extra: str):
    """Import a module or raise OptionalDependencyError naming the pip extra."""
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        top = name.split(".")[0]
        raise OptionalDependencyError(f"{top} is needed for this; pip install 'shapcub[{extra}]'") from exc


# ------------------------------------------------------------------ formatting
# fmt_sig prints "0" below this magnitude: float64 unit round-off (2**-53).
_ZERO_BELOW = 2.0 ** -53


def _nonfinite(x: float, signed: bool) -> str:
    if math.isnan(x):
        return "nan"
    if x > 0:
        return "+inf" if signed else "inf"
    return _MINUS + "inf"


def _fmt_digits(x: float, digits: int, signed: bool, integer_plain: bool) -> str:
    """fmt_sig and fmt_value: `integer_plain` prints a value that rounds to an integer without decimals."""
    x = float(x)
    if not math.isfinite(x):
        return _nonfinite(x, signed)
    digits = max(1, int(digits))
    if abs(x) < _ZERO_BELOW:
        return "0"
    r = float(f"{x:.{digits - 1}e}")
    a = abs(r)
    sign = _MINUS if r < 0 else ("+" if signed else "")
    if 1e-4 <= a < 1e5:
        if integer_plain and a == int(a):
            body = f"{int(a)}"
        else:
            decimals = max(0, digits - 1 - math.floor(math.log10(a)))
            body = f"{a:.{decimals}f}"
            if integer_plain and "." in body:       # a data value carries no padding zeros: 0.8, 5.2
                body = body.rstrip("0").rstrip(".")
    else:
        mant, exp = f"{a:.{digits - 1}e}".split("e")
        if integer_plain and "." in mant:
            mant = mant.rstrip("0").rstrip(".")
        body = f"{mant}e{int(exp)}"
    return sign + body


def fmt_sig(x: float, digits: int = 2, signed: bool = False) -> str:
    """Computed quantities (contributions, levels, indices, errors, shares) with `digits` significant
    digits kept, trailing zeros included: -0.997 -> '−1.0', 2.0 signed -> '+2.0', 20 -> '20',
    100 -> '100'; exact zero (|x| < 2**-53) prints '0', never '+0' or '-0'."""
    return _fmt_digits(x, digits, signed, integer_plain=False)


def fmt_value(x: float, digits: int = 3, signed: bool = False) -> str:
    """Values taken from the data (feature values, category labels of numbers) with `digits`
    significant digits at most; a value that rounds to an integer prints without decimals and no
    value carries padding zeros: 9.0 -> '9', 43 -> '43', 143000 -> '1.43e5', 0.8 -> '0.8',
    5.2 -> '5.2', 2.25 -> '2.25'."""
    return _fmt_digits(x, digits, signed, integer_plain=True)


def fmt_fixed(x: float, decimals: int = 4, signed: bool = True) -> str:
    """Fixed-decimal table formatting; values rounding to zero print as +0.0000."""
    x = float(x)
    if not math.isfinite(x):
        return _nonfinite(x, signed)
    body = f"{abs(x):.{decimals}f}"
    if float(body) == 0.0:
        return ("+" if signed else "") + body
    return (_MINUS if x < 0 else ("+" if signed else "")) + body


_LEVEL_MAX_DECIMALS = 6      # beyond this, fmt_levels prints each level by fmt_sig (mixed scales)
_LEVEL_PLAIN_BELOW = 1e15    # and from this magnitude on


def _level_body(a: float, decimals: int) -> str:
    """|x| rounded to `decimals` (negative: to tens, hundreds, ...); thousands separators from 10,000."""
    if decimals <= 0:
        r = int(round(a, decimals))
        return f"{r:,}" if r > 9999 else f"{r}"
    body = f"{a:.{decimals}f}"
    return f"{a:,.{decimals}f}" if float(body) > 9999 else body


def _level_decimals(levels: Sequence[float], diff: float) -> int | None:
    """Common decimals of fmt_levels (negative: tens, hundreds, ...); None when every level is zero and
    diff is zero. A level needs 2 - floor(log10|x|) (3 significant figures); the difference needs
    1 - floor(log10 diff), one more when diff is within 10% of the boundary, so that the difference of
    the printed levels is at least 10 units of the last digit (2 significant figures) after rounding."""
    need = [2 - math.floor(math.log10(abs(x))) for x in levels if abs(x) >= _ZERO_BELOW]
    if math.isfinite(diff) and diff >= _ZERO_BELOW:
        d = 1 - math.floor(math.log10(diff))
        need.append(d + 1 if diff * 10.0 ** d < 11.0 else d)
    return max(need) if need else None


def fmt_levels(values: Sequence[float], difference: float | None = None) -> list[str]:
    """Levels printed together (prediction, reference average, baseline, running totals) with one
    common number of decimals: the smallest that gives every non-zero level at least 3 significant
    figures and `difference` at least 2 (default: the largest minus the smallest finite level).
    Negative decimal counts round to tens, hundreds, ...; thousands separators from 10,000; U+2212 for
    negatives; never "−0". When the common decimals would exceed 6, or a level reaches 1e15, each level
    is printed by fmt_sig with max(3, enough digits for the difference) significant figures instead.
    Contributions are not levels: they keep fmt_sig(., 2).
    Examples: ([11401.3, 11222.0], 179.3) -> ["11,400", "11,220"]; ([0.0161, 0.2320]) -> ["0.0161",
    "0.2320"]; ([-1.6, -1.99]) -> ["−1.60", "−1.99"]; ([-1.99]) -> ["−1.99"]; ([3.2, 0.0]) -> ["3.20", "0.00"]."""
    xs = [float(v) for v in values]
    fin = [x for x in xs if math.isfinite(x)]
    if difference is None:
        difference = (max(fin) - min(fin)) if len(fin) > 1 else 0.0
    diff = abs(float(difference))
    decimals = _level_decimals(fin, diff)
    if decimals is None:
        return [_nonfinite(x, False) if not math.isfinite(x) else "0" for x in xs]
    big = max(abs(x) for x in fin)
    out = []
    for x in xs:
        if not math.isfinite(x):
            out.append(_nonfinite(x, False))
        elif decimals > _LEVEL_MAX_DECIMALS or big >= _LEVEL_PLAIN_BELOW:
            digits = 3
            d_diff = _level_decimals([], diff)
            if abs(x) >= _ZERO_BELOW and d_diff is not None:
                digits = max(3, math.floor(math.log10(abs(x))) + 1 + d_diff)
            out.append(fmt_sig(x, min(digits, 17)))
        else:
            body = _level_body(abs(x), decimals)
            zero = float(body.replace(",", "")) == 0.0
            out.append(body if zero or x > 0 else _MINUS + body)
    return out


def _fmt_difference(levels: Sequence[float], difference: float) -> str:
    """The signed difference of two levels with the decimals fmt_levels gives the levels, so that the
    printed prediction minus the printed reference is the printed difference up to the last digit
    (2 significant digits could print +100 next to 245 and 142). When fmt_levels falls back to
    significant figures (more than 6 decimals, or levels from 1e15), fmt_sig with 3 digits."""
    d = float(difference)
    if not math.isfinite(d):
        return _nonfinite(d, True)
    fin = [float(v) for v in levels if math.isfinite(float(v))]
    decimals = _level_decimals(fin, abs(d))
    if decimals is None:
        return "0"
    if decimals > _LEVEL_MAX_DECIMALS or max(abs(x) for x in fin + [d]) >= _LEVEL_PLAIN_BELOW:
        return fmt_sig(d, 3, signed=True)
    body = _level_body(abs(d), decimals)
    if float(body.replace(",", "")) == 0.0:
        return "0"
    return (_MINUS if d < 0 else "+") + body


def fmt_pct(p: float) -> str:
    """Fraction p as a percentage with two significant digits, e.g. 0.0116 -> '1.2%'."""
    return fmt_sig(100.0 * float(p), 2) + "%"


def fmt_int(m: int) -> str:
    """Integer with thousands separators, e.g. 16384 -> '16,384'."""
    m = int(m)
    return (_MINUS if m < 0 else "") + f"{abs(m):,}"


_BYTE_UNITS = (("TB", 10 ** 12), ("GB", 10 ** 9), ("MB", 10 ** 6), ("KB", 10 ** 3))


def fmt_bytes(b: int) -> str:
    """Bytes with MB = 10**6 and two significant digits, e.g. 2_100_000 -> '2.1 MB'."""
    b = int(b)
    for unit, size in _BYTE_UNITS:
        if abs(b) >= size:
            return f"{fmt_sig(b / size, 2)} {unit}"
    return f"{fmt_int(b)} bytes"


_BYTES_RE = re.compile(r"^\s*(\d+(?:\.\d*)?|\.\d+)\s*([kmgt]i?b|b)?\s*$", re.IGNORECASE)
_BYTE_FACTOR = {"b": 1, "kb": 10 ** 3, "mb": 10 ** 6, "gb": 10 ** 9, "tb": 10 ** 12,
                "kib": 2 ** 10, "mib": 2 ** 20, "gib": 2 ** 30, "tib": 2 ** 40}


def parse_bytes(s: int | str) -> int:
    """'256MB' = 256_000_000, '1GB', '512KB'; 'MiB'/'GiB' are powers of 2**10; ints pass through."""
    if isinstance(s, (bool, np.bool_)):
        raise TypeError("a memory size is an int (bytes) or a string such as '256MB'")
    if isinstance(s, (int, np.integer)):
        if s < 0:
            raise ValueError(f"a memory size cannot be negative: {s}")
        return int(s)
    if not isinstance(s, str):
        raise TypeError("a memory size is an int (bytes) or a string such as '256MB'")
    m = _BYTES_RE.match(s)
    if m is None:
        raise ValueError(f"cannot read the memory size {s!r}; use bytes or a string such as '256MB' or '1GiB'")
    unit = (m.group(2) or "b").lower()
    return int(round(float(m.group(1)) * _BYTE_FACTOR[unit]))


def word_count(s: str) -> int:
    """Number of whitespace-separated tokens."""
    return len(s.split())


def truncate_words(s: str, k: int) -> str:
    """First k words of s, with '…' appended when cut (names and class labels in texts)."""
    words = s.split()
    if len(words) <= k:
        return s
    return " ".join(words[:k]) + "…"


def wording_violations(s: str, *, text: bool = False) -> list[str]:
    """Occurrences of 'exact…' outside EXACT_ALLOWED, plus CAUSAL matches when text=True; whitespace
    (line wrapping) is collapsed to single spaces first. Each item is the offending passage. A string
    as drawn into a figure (style.display_text: '≤', '≥') is read as its ASCII form, so the rule and
    EXACT_ALLOWED stay ASCII."""
    flat = " ".join(s.split()).replace(" \u2264 ", " <= ").replace(" \u2265 ", " >= ")
    allowed = [m.span() for m in _ALLOWED_RE.finditer(flat)]
    out: list[str] = []
    for m in _EXACT_RE.finditer(flat):
        a, b = m.span()
        if not any(lo <= a and b <= hi for lo, hi in allowed):
            out.append(flat[max(0, a - 30):b + 30])
    if text:
        out.extend(flat[max(0, m.start() - 30):m.end() + 30] for m in _CAUSAL_RE.finditer(flat))
    return out


# ------------------------------------------------------------------ statistics
def _average_ranks(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="stable")
    sorted_a = a[order]
    starts = np.flatnonzero(np.r_[True, sorted_a[1:] != sorted_a[:-1]])
    ends = np.r_[starts[1:], len(a)]
    mean_rank = (starts + ends - 1) / 2.0 + 1.0
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = np.repeat(mean_rank, ends - starts)
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation with average ranks for ties; NaN rows dropped; NaN if constant."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError("spearman needs two arrays of the same length")
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    if len(x) < 2:
        return float("nan")
    rx, ry = _average_ranks(x), _average_ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt(float(rx @ rx) * float(ry @ ry))
    if den == 0.0:
        return float("nan")
    return float(np.clip((rx @ ry) / den, -1.0, 1.0))


# ------------------------------------------------------------------ JSON helpers
_NONFINITE_TEXT = {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}


def _float_text(v: float) -> float | str:
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return v


def to_jsonable(obj: Any) -> Any:
    """JSON-ready copy: tuples to lists, numpy scalars to Python, non-finite floats to 'nan'/'inf'/'-inf'."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _float_text(float(obj))
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, Mapping):
        return {k if isinstance(k, str) else str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    raise TypeError(f"cannot convert {type(obj).__name__} to JSON")


def from_jsonable(obj: Any) -> Any:
    """Inverse of to_jsonable for floats ('nan', 'inf', '-inf' back to float)."""
    if isinstance(obj, str):
        return _NONFINITE_TEXT.get(obj, obj)
    if isinstance(obj, Mapping):
        return {k: from_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [from_jsonable(v) for v in obj]
    return obj


# ------------------------------------------------------------------ method vocabulary
_HERMITE_RE = re.compile(r"^(?:hermite|h)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)$", re.IGNORECASE)
_NAMED_METHODS = ("hybrid", "enumeration", "permutation")


def parse_method(s: str) -> tuple[Method, dict]:
    """Normalise a method string ('H(2,1)' -> ('hermite(2,1)', {'a': 2, 'b': 1})); ValueError otherwise."""
    if not isinstance(s, str):
        raise TypeError(f"method is a string such as 'hybrid' or 'H(2,1)', not {type(s).__name__}")
    t = s.strip()
    if t.lower() in _NAMED_METHODS:
        return t.lower(), {}
    m = _HERMITE_RE.match(t)
    if m is not None:
        a, b = int(m.group(1)), int(m.group(2))
        if a >= 1 and b >= 1:
            return f"hermite({a},{b})", {"a": a, "b": b}
    near = difflib.get_close_matches(t.lower(), _NAMED_METHODS, n=1, cutoff=0.6)
    hint = f" (did you mean {near[0]!r}?)" if near else ""
    raise ValueError(f"unknown method {s!r}{hint}; use 'hybrid', 'enumeration', 'permutation' "
                     f"or 'H(a,b)' with a, b >= 1")


def _hermite_ab(method: Method, params: Mapping[str, Any]) -> tuple[int, int]:
    if "a" in params and "b" in params:
        return int(params["a"]), int(params["b"])
    _, p = parse_method(method)
    return p["a"], p["b"]


def _kind(method: Method) -> str:
    if method in ("trivial", "enumeration", "hybrid", "permutation"):
        return method
    if method.startswith("hermite("):
        return "hermite"
    raise ValueError(f"unknown method {method!r}")


def rule_words(method: Method, params: Mapping[str, Any], form: Literal["plan", "short", "sentence"]) -> str:
    """Display words of a method ('end-layer rule H(2,1)', 'H(2,1)', 'the hybrid rule')."""
    if form not in ("plan", "short", "sentence"):
        raise ValueError(f"form must be 'plan', 'short' or 'sentence', not {form!r}")
    kind = _kind(method)
    if kind == "hermite":
        a, b = _hermite_ab(method, params)
        short = f"H({a},{b})"
        return {"plan": f"end-layer rule {short}", "short": short, "sentence": f"the end-layer rule {short}"}[form]
    words = {
        "hybrid": ("hybrid rule", "hybrid", "the hybrid rule"),
        "enumeration": ("all coalitions", "all coalitions", "the evaluation of all coalitions"),
        "permutation": ("antithetic permutation sampling", "sampling", "antithetic permutation sampling"),
        "trivial": ("one feature", "one feature", "the one-feature case"),
    }[kind]
    return words[("plan", "short", "sentence").index(form)]


def class_order(method: Method, params: Mapping[str, Any]) -> int | None:
    """Exactness class order k of a method (None for enumeration and trivial)."""
    kind = _kind(method)
    if kind == "hybrid":
        return 4
    if kind == "hermite":
        a, b = _hermite_ab(method, params)
        return a + b
    if kind == "permutation":
        return 2
    return None


def exact_when(k: int) -> str:
    """Plain condition 'no group of {k+1} or more features interacts'."""
    return f"no group of {int(k) + 1} or more features interacts"


def guarantee_for(method: Method, params: Mapping[str, Any]) -> Guarantee:
    """Guarantee of the Shapley values returned by a method."""
    kind = _kind(method)
    if kind in ("enumeration", "trivial"):
        return Guarantee("all", None, G_ALL, "exact for every model, up to floating-point rounding")
    if kind == "permutation":
        return Guarantee("random", 2, G_RANDOM,
                         "a random estimate with an estimated standard error and no error bound; "
                         "each run is exact if no group of 3 or more features interacts, whatever the seed")
    k = class_order(method, params)
    return Guarantee("order", k, G_ORDER(k),
                     f"{G_ORDER(k)}, that is, when {exact_when(k)}; otherwise approximate, with no error bound")


# ------------------------------------------------------------------ output words
_CLASS_IN_NAME = re.compile(r"class '(.+)'")


def output_words(kind: str, name: str, target_label: str | None = None, units: str | None = None) -> OutputWords:
    """Label, short form, sentence form and units of the explained output.
    Without target_label the class is read from a "class '…'" part of name, if any. For kind "game"
    the units are `units` when given (a plain-function model: the caller passes the user's units=, else
    "units of the output"), else "game units" (explain_game)."""
    if kind not in OUTPUT_KINDS:
        raise ValueError(f"unknown output kind {kind!r}; one of {', '.join(OUTPUT_KINDS)}")
    c: str | None = None if target_label is None else str(target_label)
    if c is None and kind in ("probability", "log_odds", "margin"):
        m = _CLASS_IN_NAME.search(name)
        c = m.group(1) if m else None
    c3 = None if c is None else truncate_words(c, 3)
    if kind == "probability":
        if c is None:
            return OutputWords("predicted probability", "probability", "predicted probability", "probability, 0 to 1")
        return OutputWords(f"predicted probability of class '{c}'", "probability",
                           f"predicted probability of {c3}", "probability, 0 to 1")
    if kind == "log_odds":
        if c is None:
            return OutputWords("log-odds", "log-odds", "log-odds", "log-odds, natural log")
        return OutputWords(f"log-odds of class '{c}'", "log-odds", f"log-odds of {c3}", "log-odds, natural log")
    if kind == "margin" and str(name).startswith("logit"):    # output='logit' of the image and text front ends
        if c is None:
            return OutputWords("logit", "logit", "logit", "logit")
        return OutputWords(f"logit of class '{c}'", "logit", f"logit of {c3}", "logit")
    if kind == "margin":
        if c is None:
            return OutputWords("raw score (margin)", "raw score", "raw score", "model's raw score")
        return OutputWords(f"raw score (margin) of class '{c}'", "raw score", f"raw score of {c3}",
                           "model's raw score")
    if kind == "prediction":
        return OutputWords("prediction", "prediction", "prediction", units if units else "units of the target")
    name = _game_name(name)
    return OutputWords(name, "output", truncate_words(name, 4), units if units else "game units")


_DETERMINERS = frozenset({"the", "a", "an", "its", "this", "that", "these", "those", "their", "his", "her", "our",
                          "your", "my", "each", "every"})
OUTPUT_NAME_MAX = 80                  # characters of a user-given output_name=


def with_article(phrase: str, article: str = "the") -> str:
    """The output words with an article in front, unless they already start with a determiner.

    Every sentence that puts an article (or "its") before the explained output's words calls
    this instead of writing ``f"the {words}"``: the words may be "log-odds of class 'cat'" (no
    article) or "the model's score" (one already), so the phrase builder decides.

    Parameters
    ----------
    phrase : str
        The output words, e.g. ``expl.media.output`` or ``expl.output_label``.
    article : str, default "the"
        The word to put in front ("the", "its", "The", ...). When ``phrase`` already starts with a
        determiner it is returned as is (with its first letter raised when ``article`` is
        capitalised).

    Returns
    -------
    str

    Examples
    --------
    >>> with_article("log-odds of class 'cat'")
    "the log-odds of class 'cat'"
    >>> with_article("the model's score", "its")
    "the model's score"
    >>> with_article("the model's score", "The")
    "The model's score"
    """
    p = " ".join(str(phrase).split())
    if not p:
        return str(article)
    if p.split(" ", 1)[0].lower() in _DETERMINERS:
        return p[0].upper() + p[1:] if article[:1].isupper() else p
    return f"{article} {p}"


def check_output_name(output_name: Any) -> str | None:
    """Validate a user-given ``output_name=`` (None, or a short one-line noun phrase); returns it tidied.

    Parameters
    ----------
    output_name : str or None
        The name, e.g. ``'log-odds of the answer "2"'``.

    Returns
    -------
    str or None
        White space collapsed, or None.

    Raises
    ------
    TypeError
        Not a str or None.
    ValueError
        Empty, or longer than ``OUTPUT_NAME_MAX`` characters.

    Examples
    --------
    >>> check_output_name("  log-odds of the answer '2' ")
    "log-odds of the answer '2'"
    """
    if output_name is None:
        return None
    if not isinstance(output_name, str):
        raise TypeError(f"output_name must be a str (a short noun phrase such as 'log-odds of the answer \"2\"') "
                        f"or None, not {type(output_name).__name__}")
    s = " ".join(output_name.split())
    if not s:
        raise ValueError("output_name is empty: give a short noun phrase, e.g. 'log-odds of the answer \"2\"'")
    if len(s) > OUTPUT_NAME_MAX:
        raise ValueError(f"output_name has {len(s)} characters; at most {OUTPUT_NAME_MAX} (it is printed in titles "
                         "and axis labels): give a short noun phrase")
    return s


def named_output_words(words: OutputWords, name: str) -> OutputWords:
    """The output words with a user-given name in place of the label and the sentence form (units kept).

    Parameters
    ----------
    words : OutputWords
        The words built from the output's kind.
    name : str
        The user's ``output_name=``.

    Returns
    -------
    OutputWords

    Examples
    --------
    >>> named_output_words(output_words("game", "model score"), "log-odds of yes").label
    'log-odds of yes'
    """
    return OutputWords(name, words.short, name, words.units)


_COLUMN_SUFFIX = re.compile(r"^(.*?)(\[:, \d+\].*)?$", re.DOTALL)
_ANONYMOUS = frozenset({"lambda", "partial", "functools.partial", "function", "func", "fn", "model"})


def _game_name(name: str) -> str:
    """The output name of a plain callable, or "model output" when it carries no meaning: empty,
    anonymous ("<lambda>", "lambda", a functools.partial repr), a single character ("f") or a generic
    word ("fn", "func", "model"). A column suffix "[:, j] ..." is kept."""
    base, suffix = _COLUMN_SUFFIX.match(str(name)).groups()
    b = base.strip()
    if (not b or b.startswith("<") or b.lower() in _ANONYMOUS or b.startswith("functools.partial")
            or len(b) == 1):
        return "model output" + (suffix or "")
    return str(name)


# ------------------------------------------------------------------ names and keywords
def feature_index(key: int | str, names: Sequence[str]) -> int:
    """Index of a player by int or name; FeatureNameError with 'did you mean' suggestions.
    Ints follow Python indexing (negative from the end); IndexError when out of range."""
    names = list(names)
    n = len(names)
    if isinstance(key, (bool, np.bool_)):
        raise TypeError("a feature is given by its name or its integer position, not a bool")
    if isinstance(key, (int, np.integer)):
        k = int(key)
        if not -n <= k < n:
            raise IndexError(f"feature position {k} is out of range for {n} features")
        return k % n
    if not isinstance(key, str):
        raise TypeError(f"a feature is given by its name or its integer position, not {type(key).__name__}")
    if key in names:
        return names.index(key)
    low = key.lower()
    for i, nm in enumerate(names):
        if str(nm).lower() == low:
            return i
    close = difflib.get_close_matches(key, [str(nm) for nm in names], n=3, cutoff=0.6)
    clause = ""
    if close:
        quoted = [repr(c) for c in close]
        alts = quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " or " + quoted[-1]
        clause = f"; did you mean {alts}?"
    listing = ", ".join(str(nm) for nm in names[:8]) + (", …" if n > 8 else "")
    raise FeatureNameError(f"no feature named {key!r}{clause} ({n} features: {listing})")


def unknown_keyword_error(key: str, accepted: Sequence[str]) -> TypeError:
    """TypeError from FOREIGN_KEYWORDS, else naming the nearest accepted name (difflib)."""
    if key in FOREIGN_KEYWORDS:
        text = FOREIGN_KEYWORDS[key]
        return TypeError(text if text.startswith(f"{key} ") else f"{key}: {text}")
    near = difflib.get_close_matches(key, list(accepted), n=1, cutoff=0.6)
    if near:
        return TypeError(f"unexpected keyword argument {key!r}; did you mean {near[0]!r}?")
    return TypeError(f"unexpected keyword argument {key!r}; accepted: {', '.join(sorted(accepted))}")


# ------------------------------------------------------------------ result memory
_ROW_BYTES = 146 + 4 * 8   # diagnostics record (_types.DIAGNOSTICS_DTYPE.itemsize) + four float64 scalars


def _n_pairs(n: int) -> int:
    return n * (n - 1) // 2


def pair_tier(n: int, n_rows: int, max_result_memory: int | str, has_pairs: bool) -> Tier:
    """Pair storage tier: full if 12*N*P <= limit, index if 4*N*P <= limit, else sums."""
    p = _n_pairs(int(n))
    if not has_pairs or p == 0:
        return "none"
    limit = parse_bytes(max_result_memory)
    if 12 * n_rows * p <= limit:
        return "full"
    if 4 * n_rows * p <= limit:
        return "index"
    return "sums"


def result_bytes(n: int, n_rows: int, tier: Tier, *, has_split: bool, has_se: bool) -> int:
    """Bytes of the result arrays of a data set (formula): per cell 8 bytes for each of
    values, raw, alone, full context (+ pairs and higher parts with the split), data and 4 for codes;
    178 per row (the diagnostics record and four scalars); {12, 4, 0} per row and pair; 56 per pair for the
    sums (none without pairs)."""
    if tier not in ("full", "index", "sums", "none"):
        raise ValueError(f"unknown pair storage tier {tier!r}")
    p = _n_pairs(int(n))
    per_cell = 8 * (6 if has_split else 4) + 8 + 4 + (8 if has_se else 0)
    total = n_rows * (per_cell * n + _ROW_BYTES)
    if tier != "none":
        total += {"full": 12, "index": 4, "sums": 0}[tier] * n_rows * p + 56 * p
    return int(total)


__all__ = [
    "Method", "Goal", "OutputKind", "Status", "Theme", "Tier", "RowSelector", "ProgressArg",
    "G_ALL", "G_RANDOM", "G_EST", "G_ROWS", "G_ORDER", "OUTPUT_KINDS", "DEFAULTS", "EXACT_ALLOWED",
    "CAUSAL", "FOREIGN_KEYWORDS", "Guarantee", "ShapcubError", "BudgetError", "MissingCoalitionError",
    "OptionalDependencyError", "FeatureNameError", "ModelError", "ShapcubWarning", "ShapcubNote",
    "Progress", "OutputWords", "optional_import", "fmt_sig", "fmt_value", "fmt_fixed", "fmt_pct", "fmt_int",
    "fmt_levels", "fmt_bytes", "parse_bytes", "word_count", "truncate_words", "wording_violations", "spearman",
    "to_jsonable", "from_jsonable", "parse_method", "rule_words", "class_order", "guarantee_for",
    "exact_when", "output_words", "with_article", "check_output_name", "named_output_words", "feature_index", "unknown_keyword_error", "pair_tier", "result_bytes",
]
