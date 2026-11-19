"""Global text: a short, deterministic description of a data set of explained rows.

Template text only, built from ``reductions.importance``, ``reductions.interaction_matrix``,
``reductions.feature_colours`` and the per-row check records; zero model calls. Every number is
``fmt_sig(., 2)`` (or ``fmt_pct`` / ``fmt_int``) of a reduction, the two averages of G1 ``fmt_levels`` of
the pair; labels follow the figures' rule (``style._fit_labels`` at ``style.LABEL_WIDTH`` characters;
category values and row labels cut to the same width); verbs are outcome-framed and
non-causal ("went with", "contribution"); the closing sentence states the guarantee in the allowed
wording (``_common.EXACT_ALLOWED``) and never certifies a result outside its exactness class.

Sentences, in order (each optional one only when it applies):

* G1 the mean prediction against the mean reference;
* G2 the K features with the largest reliance (mean |value|); a listed feature tied with the next
  one in importance order (bootstrap over rows) carries "(tied with {next})", so that neither the order
  of the list nor its cut-off ranks one of two tied features above the other, even after the cap;
* G3 how the top feature's value goes with its contribution (numeric: rank correlation; categorical:
  highest and lowest category mean);
* G4 the strongest pair interaction (mean |pair index|), when it is large next to the reliance;
* G5 what "tied" means, when G2 marks a tie;
* H  (``highlight=i``) where row i's largest contribution sits among the other rows;
* G6 the guarantee, or the warning when rows were flagged.

Cap: over ``max_words`` drop G5, then G4, then G3, then H, then shorten K (to 1). (The highlight
is asked for explicitly, so it is kept longer than H.) The shortest text
(G1 + G2 with K = 1 and the shorter tie mark, "(tied with {next})" or "(tied with the next)", + G6) is
at most 63 + L words,
L the most words of a feature label: at most 78 for labels of 30 characters (L <= 15) and any counts;
below it a ValueError.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np

from . import style as _style
from ._common import RowSelector, ShapcubNote, class_order, fmt_int, fmt_levels, fmt_pct, fmt_sig, word_count
from ._types import CHECK_BITS

if TYPE_CHECKING:
    from ._types import ExplanationSet

__all__ = ["global_text"]

MIN_CATEGORY_ROWS = 10  # G3: a category needs at least max(10, 1% of N) rows

_D3_CLOSING = "Warning: in "     # start of the closing sentence for rows where only the pair checks fired
_VALUE_BITS = CHECK_BITS["D1"] | CHECK_BITS["D2"] | CHECK_BITS["D4"] | CHECK_BITS["D6"]


# ------------------------------------------------------------------ small helpers
def _names(es: "ExplanationSet") -> list[str]:
    """Feature labels of the global figures without the group suffix: style._fit_labels, 30 characters."""
    return _style._fit_labels(es.feature_names, [None] * len(es.feature_names))


def _category(s: object) -> str:
    """A category (a value): end ellipsis at style.LABEL_WIDTH characters."""
    return _style._end_ellipsis(str(s), _style.LABEL_WIDTH)


def _row_label(s: object) -> str:
    """A row label: middle ellipsis at style.LABEL_WIDTH characters."""
    return _style._middle_ellipsis(str(s), _style.LABEL_WIDTH)


def _listing(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _rows_word(m: int) -> str:
    return f"{fmt_int(m)} row" if m == 1 else f"{fmt_int(m)} rows"


def _value_text(s: str) -> str:
    """A row's displayed value (cut with its name by style._fit_labels); 'missing' for NaN."""
    return "missing" if s == "nan" else s


# ------------------------------------------------------------------ sentences
def _g1(es: "ExplanationSet", ids: np.ndarray) -> str:
    mN = float(np.mean(np.asarray(es.prediction, dtype=np.float64)[ids]))
    m0 = float(np.mean(np.asarray(es.baseline, dtype=np.float64)[ids]))
    vN, v0 = fmt_levels([mN, m0])
    B = int(es.plan.background_rows)
    bg = "1 background row" if B == 1 else f"{fmt_int(B)} background rows"
    return (f"Over {_rows_word(len(ids))}, the {es.output_words.text} averaged {vN} against a reference "
            f"average of {v0} ({bg}).")


def _ties(imp) -> dict[int, int]:
    """{feature: the next feature in importance order} for every feature tied with the next one."""
    if imp.tied_with_next is None:
        return {}
    order = [int(i) for i in imp.order]
    return {order[r]: order[r + 1] for r in range(len(order) - 1) if bool(imp.tied_with_next[order[r]])}


def _g2(names: list[str], R: np.ndarray, K: list[int], ties: dict[int, int] | None = None,
        compact: bool = False) -> str:
    """The K largest reliances; a listed feature tied with the next one in importance order (listed or
    not) carries "(tied with {next})", so that the list never ranks one of two tied features above the
    other without saying so (the mark is part of G2 and survives the cap). ``compact``: "(tied with the
    next)", the last step of the cap, so that the shortest text stays within 80 words for any labels."""
    ties = ties or {}

    def mark(i: int) -> str:
        if i not in ties:
            return ""
        return " (tied with the next)" if compact else f" (tied with {names[ties[i]]})"

    total = float(R.sum())
    cov = fmt_pct(float(R[K].sum()) / total)
    listed = _listing([f"{names[i]} {fmt_sig(R[i])}{mark(i)}" for i in K])
    if len(K) == 1:
        return f"Largest mean absolute contribution (reliance): {listed}, {cov} of the total reliance."
    return f"Largest mean absolute contributions (reliance): {listed}, together {cov} of the total reliance."


def _g3(es: "ExplanationSet", ids: np.ndarray, i: int, rho_min: float, names: list[str]) -> str | None:
    """How the top feature's value goes with its contribution, or None when nothing applies."""
    from . import reductions
    from ._common import spearman

    if bool(es.is_group[i]):
        return None
    name = names[i]
    phi = np.asarray(es.values, dtype=np.float64)[ids, i]
    if not bool(es.categorical[i]):
        rho = spearman(np.asarray(es.data, dtype=np.float64)[ids, i], phi)
        if not np.isfinite(rho) or abs(rho) < rho_min:
            return None
        way = "higher" if rho > 0 else "lower"
        sign = " all of them positive" if (phi > 0).all() else (" all of them negative" if (phi < 0).all() else "")
        tail = f",{sign}" if sign else ""
        return (f"Higher values of {name} went with {way} contributions{tail} "
                f"(rank correlation {fmt_sig(rho, 2, signed=True)}).")
    # categorical (also a numeric player named in categorical=: its displayed values are its categories)
    fc = reductions.feature_colours(es, i, rows=ids, max_categories=len(ids))
    codes = np.asarray(fc.codes)
    present = codes >= 0
    k = len(fc.categories)
    counts = np.bincount(codes[present], minlength=k)
    sums = np.bincount(codes[present], weights=phi[present], minlength=k)
    need = max(MIN_CATEGORY_ROWS, int(np.ceil(0.01 * len(ids))))
    ok = np.flatnonzero(counts >= need)
    if len(ok) < 2:
        return None
    means = sums[ok] / counts[ok]
    hi, lo = int(ok[int(np.argmax(means))]), int(ok[int(np.argmin(means))])
    if hi == lo:
        return None
    m_hi, m_lo = float(sums[hi] / counts[hi]), float(sums[lo] / counts[lo])
    # say so when a rarer category was left out, so that a plot showing it lower or higher does not
    # contradict the sentence
    among = f" (categories with at least {fmt_int(need)} rows)" if np.count_nonzero(counts) > len(ok) else ""
    return (f"For {name}{among}, {_category(fc.categories[hi])} had the highest average contribution "
            f"({fmt_sig(m_hi, 2, signed=True)}) and {_category(fc.categories[lo])} the lowest "
            f"({fmt_sig(m_lo, 2, signed=True)}).")


def _g4(es: "ExplanationSet", rows: RowSelector | None, names: list[str], R: np.ndarray,
        pair_share: float, d3_said: bool = False) -> str | None:
    """Strongest pair (mean |pair index|) when it reaches pair_share x the reliance of its more important
    member. The estimate suffix is left out when the closing sentence already says that the pair checks
    fired (``d3_said``). Tier errors (a row subset without per-row tables) pass through
    unchanged."""
    from . import reductions

    if es.pairs.tier == "none" or len(names) < 2:
        return None
    mat = reductions.interaction_matrix(es, rows=rows, top=1)
    if not mat.top_pairs:
        return None
    a, b = mat.top_pairs[0]
    s = float(mat.mean_abs[a, b])
    if not s > 0.0 or s < pair_share * max(float(R[a]), float(R[b])):
        return None
    a, b = min(a, b), max(a, b)          # index order, as the pair table and the matrix name the pair
    ps, ids = reductions._pairs_of(es, rows)
    if ps.n_positive is not None and ps.n_negative is not None:
        k = _packed(len(names), min(a, b), max(a, b))
        pos, neg = int(ps.n_positive[k]), int(ps.n_negative[k])
    else:                                # every tier keeps the counts; derived from the table otherwise
        t = np.asarray(ps.index)[:, _packed(len(names), min(a, b), max(a, b))]
        pos, neg = int(np.count_nonzero(t > 0)), int(np.count_nonzero(t < 0))
    sign, share = ("positive", pos) if pos >= neg else ("negative", neg)
    est = ""
    if mat.d3_rows > 0 and not d3_said:
        est = f"; an estimate: pair checks fired in {_rows_word(mat.d3_rows)}"
    return (f"Strongest pair interaction: {names[a]} × {names[b]} (mean absolute pair index {fmt_sig(s)}; "
            f"{sign} in {fmt_pct(share / len(ids))} of rows{est}).")


def _packed(n: int, i: int, j: int) -> int:
    """Position of the pair i < j in np.triu_indices(n, 1) order."""
    return int(i * n - i * (i + 1) // 2 + (j - i - 1))


def _g5(ties: dict[int, int], K: list[int]) -> str | None:
    """What the "(tied with ...)" mark of G2 means, when G2 carries one (ties among the K listed
    features and between the last listed one and the first not listed; paired bootstrap over rows).
    The mark is in G2 so that it names every tie
    of the list and survives the cap, which drops this sentence first."""
    if not any(i in ties for i in K):
        return None
    return "Tied features cannot be ranked apart: over resamples of the rows, the difference in their reliance includes zero."


def _highlight(es: "ExplanationSet", ids: np.ndarray, i: int, names: list[str]) -> str:
    """Where row i's largest contribution sits among the other selected rows."""
    from .explanation_set import _display

    V = np.asarray(es.values, dtype=np.float64)
    label = _row_label(es.index[i])
    absrow = np.abs(V[i])
    if not absrow.max() > 0.0:
        return f"Row {label}: no feature has a non-zero contribution."
    f = int(np.argmax(absrow))          # ties by index
    name = names[f]
    if not bool(es.is_group[f]):
        value = _value_text(str(_display(es, np.array([i]), np.array([f]))[0, 0]))
        name = _style._fit_labels([es.feature_names[f]], [value])[0]
    phi = fmt_sig(float(V[i, f]), 2, signed=True)
    others = ids[ids != i]
    if len(others) == 0:
        return f"Row {label}: largest contribution {name} ({phi})."
    pct = fmt_pct(np.count_nonzero(np.abs(V[others, f]) < absrow[f]) / len(others))
    return (f"Row {label}: largest contribution {name} ({phi}), larger in absolute size than in {pct} of "
            "the other rows.")


def _g6(es: "ExplanationSet", ids: np.ndarray) -> str:
    """Closing sentence: the guarantee, or the warning for flagged rows (one sentence)."""
    fired = np.asarray(es.diagnostics["fired"], dtype=np.int64)[ids]
    N, n = len(ids), len(es.feature_names)
    method = es.plan.method
    k = class_order(method, es.plan.params)
    d0 = int(np.count_nonzero(fired & CHECK_BITS["D0"]))
    if d0:
        w = int(np.count_nonzero(fired))
        if method == "permutation" and es.plan.noisy:      # noisy=True: the noise is in the standard errors
            return (f"Warning: {fmt_int(w)} of {_rows_word(N)} were flagged, {fmt_int(d0)} with model output that "
                    "was not repeatable; with noisy=True their values are sampling estimates whose standard "
                    "errors include most of this noise, with no error bound.")
        return (f"Warning: {fmt_int(w)} of {_rows_word(N)} were flagged, {fmt_int(d0)} with model output that "
                "was not repeatable; their values, and the averages above, are unreliable.")
    if method in ("enumeration", "trivial"):
        return f"Computed from all {fmt_int(2 ** n)} coalitions for every row, so exact up to rounding."
    if method == "permutation":
        d5 = int(np.count_nonzero(fired & CHECK_BITS["D5"]))
        if d5:
            se_max = np.asarray(es.diagnostics["se_max"], dtype=np.float64)[ids]
            nan5 = int(np.count_nonzero((fired & CHECK_BITS["D5"]).astype(bool) & np.isnan(se_max)))
            if nan5 == d5:   # fewer than 10 pairs of orders: no standard error at all
                return ("Sampling estimates with no error bound; too few samples to estimate the standard "
                        "error; pass a larger budget.")
            return (f"Sampling estimates with no error bound; in {fmt_int(d5)} of {_rows_word(N)} the standard "
                    "error exceeds 10% of the row's largest value or cannot be estimated."
                    if nan5 else
                    f"Sampling estimates with no error bound; in {fmt_int(d5)} of {_rows_word(N)} the standard "
                    "error exceeds 10% of the row's largest value.")
        return "Sampling estimates; no error bound."
    w1 = int(np.count_nonzero(fired & _VALUE_BITS))
    if w1:
        return (f"Warning: {fmt_int(w1)} of {_rows_word(N)} were flagged (interactions of {k + 1} or more "
                "features); their values, and the averages above, are approximate.")
    w3 = int(np.count_nonzero(fired & CHECK_BITS["D3"]))
    if w3:
        return (f"Warning: in {fmt_int(w3)} of {_rows_word(N)} interactions of 4 or more features were detected; "
                f"pair indices approximate, values exact if no group of {k + 1} or more interacts.")
    return (f"No check flagged a problem in any row; values exact if no group of {k + 1} or more "
            "features interacts.")


# ------------------------------------------------------------------ assembly
def _join(parts: list[str | None]) -> str:
    return " ".join(p for p in parts if p)


def global_text(es: "ExplanationSet", *, max_words: int = 80, coverage: float = 0.5, k_max: int = 3,
                rho_min: float = 0.5, pair_share: float = 0.25, highlight: int | None = None,
                rows: RowSelector | None = None) -> str:
    """Deterministic global text of at most max_words words from the reductions.

    It describes the values of the selected rows and states their guarantee in the verdict's terms;
    it never certifies them. ``highlight=i`` (a row position) adds where row i's largest contribution
    sits among the other selected rows. Over ``max_words`` the sentences are dropped in the order
    tie, pair, top-feature pattern, then the list of features is shortened to one; the highlight goes
    last (with a ShapcubNote saying so).
    ValueError when max_words is below the shortest text, when coverage is outside (0, 1], k_max < 1
    or rho_min outside [0, 1]; the tier errors for a row subset pass through.
    """
    from . import reductions

    if not 0.0 < coverage <= 1.0:
        raise ValueError(f"coverage must lie in (0, 1], not {coverage}")
    if k_max < 1:
        raise ValueError(f"k_max must be >= 1, not {k_max}")
    if not 0.0 <= rho_min <= 1.0:
        raise ValueError(f"rho_min must lie in [0, 1], not {rho_min}")
    if pair_share < 0.0:
        raise ValueError(f"pair_share must be >= 0, not {pair_share}")
    ids = reductions._row_ids(es, rows)
    if highlight is not None:
        Nall = len(es)
        if isinstance(highlight, (bool, np.bool_)) or not isinstance(highlight, (int, np.integer)):
            raise TypeError("highlight is a row position (an int)")
        if not -Nall <= int(highlight) < Nall:
            raise IndexError(f"row {int(highlight)} is out of range for {Nall:,} rows")
        highlight = int(highlight) % Nall

    imp = reductions.importance(es, rows=rows)
    names = _names(es)
    R = np.asarray(imp.reliance, dtype=np.float64)
    g1, g6 = _g1(es, ids), _g6(es, ids)
    if not float(R.sum()) > 0.0:
        hl = _highlight(es, ids, highlight, names) if highlight is not None else None
        text = _join([g1, "No feature has a non-zero contribution in any row.", g6])
        _check(text, max_words)
        with_hl = _join([g1, "No feature has a non-zero contribution in any row.", hl, g6])
        return with_hl if word_count(with_hl) <= max_words else text

    order = [int(i) for i in imp.order]
    cum = np.cumsum(R[order])
    k_cov = int(np.argmax(cum >= coverage * cum[-1])) + 1
    K = order[:max(1, min(k_cov, k_max, len(order)))]

    ties = _ties(imp)
    shortest = min((_join([g1, _g2(names, R, K[:1], ties, compact=c), g6]) for c in (False, True)),
                   key=word_count)               # the compact tie mark only where it is shorter
    _check(shortest, max_words)

    optional = {
        "g3": _g3(es, ids, order[0], rho_min, names),
        "g4": _g4(es, rows, names, R, pair_share, d3_said=g6.startswith(_D3_CLOSING)),
        "g5": _g5(ties, K),
        "hl": _highlight(es, ids, highlight, names) if highlight is not None else None,
    }

    def assemble(k: int, keep: dict[str, str | None]) -> str:
        return _join([g1, _g2(names, R, K[:k], ties), keep["g3"], keep["g4"], keep["g5"], keep["hl"], g6])

    keep = dict(optional)
    text = assemble(len(K), keep)
    for drop in ("g5", "g4", "g3"):          # the highlight, asked for by name, outlives G3
        if word_count(text) <= max_words:
            return text
        keep[drop] = None
        text = assemble(len(K), keep)
    if keep["hl"] is not None:               # and the list of features is shortened before it is dropped
        for k in range(len(K), 0, -1):
            for compact in (False, True):
                text = _join([g1, _g2(names, R, K[:k], ties, compact=compact), keep["hl"], g6])
                if word_count(text) <= max_words:
                    return text
        keep["hl"] = None
        warnings.warn(f"highlight={highlight}: the row sentence does not fit in max_words={max_words} and was left "
                      "out; pass a larger max_words to include it", ShapcubNote, stacklevel=3)
    for k in range(len(K), 0, -1):
        text = assemble(k, keep)
        if word_count(text) <= max_words:
            return text
    return shortest  # K = 1, no optional sentence, compact tie mark: checked above


def _check(shortest: str, max_words: int) -> None:
    if word_count(shortest) > max_words:
        raise ValueError(f"max_words={max_words} is below the shortest text ({word_count(shortest)} words)")
