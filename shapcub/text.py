"""Local text: a short, deterministic description of one explained row.

Template text only. Every number is ``fmt_sig`` (or ``fmt_pct``) of a field of the explanation, the
prediction and the reference average ``fmt_levels`` of the pair (one way of printing levels, as the
figures); labels follow the figures' rule (``style._fit_labels`` at ``style.LABEL_WIDTH`` characters);
verbs are outcome-framed and non-causal; the closing sentence states the guarantee in the allowed
wording (``_common.EXACT_ALLOWED``) and never certifies a result outside its exactness class.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import style as _style
from ._common import DEFAULTS, _fmt_difference, class_order, fmt_int, fmt_levels, fmt_pct, fmt_sig, word_count
from ._types import CHECK_BITS
from .diagnostics import D4_FIRST

if TYPE_CHECKING:
    from ._types import Explanation

__all__ = ["short_text"]

LABELS = {"probability": "Predicted probability", "log_odds": "Predicted log-odds", "margin": "Raw score",
          "prediction": "Prediction", "game": "Output"}


def _names(expl: "Explanation") -> list[str]:
    """Row labels of the local figures (plots._labels): 'name = value' when instance values exist (a
    group 'name = (d columns)'), else the name; style._fit_labels at style.LABEL_WIDTH characters."""
    groups = getattr(expl, "groups", None) or {}
    values: list[str | None] = []
    for i, name in enumerate(expl.feature_names):
        if name in groups:
            values.append(f"({len(groups[name])} columns)")
        elif expl.display_values is not None:
            values.append(str(expl.display_values[i]))
        else:
            values.append(None)
    return _style._fit_labels(expl.feature_names, values)


def _bare_names(expl: "Explanation") -> list[str]:
    """Feature names without instance values, by the same rule (the pair sentence)."""
    return _style._fit_labels(expl.feature_names, [None] * len(expl.feature_names))


def _t1(expl: "Explanation") -> str:
    label = LABELS.get(expl.output_kind, "Output")
    vN, v0 = fmt_levels([expl.prediction, expl.baseline])
    d = _fmt_difference([expl.prediction, expl.baseline], expl.prediction - expl.baseline)
    if getattr(expl, "media", None) is not None:        # image / text: the reference is every player absent
        return f"{label} {vN} against {v0} with {expl.reference} ({d})."
    if expl.background_rows == 1:
        return f"{label} {vN} against the reference row's {v0} ({d})."
    return f"{label} {vN} against an average of {v0} over {fmt_int(expl.background_rows)} reference rows ({d})."


def _t2(names: list[str], phi: np.ndarray, K: list[int], S: float) -> str:
    items = [f"{names[i]} {fmt_sig(phi[i], 2, signed=True)}" for i in K]
    listed = items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
    head = "Largest contribution" if len(K) == 1 else "Largest contributions"
    cov = fmt_pct(float(np.abs(phi[K]).sum()) / S)
    return f"{head}: {listed} ({cov} of all absolute contributions)."


def _clause(expl: "Explanation", names: list[str], order: np.ndarray, K: list[int], S: float, *,
            floor: float, pair_share: float,
            high_share: float, values_warned: bool) -> tuple[str, str, int | None] | None:
    """(kind, sentence, position in K of the feature the sentence names, or None) of the first matching
    clause: flip, masked, pair, high. Trimming keeps K long enough to list that feature."""
    phi, a = expl.values, expl.alone
    short = expl.output_words.short
    big = float(np.abs(phi).max())
    min_k = float(np.abs(phi[K]).min())
    for r, i in enumerate(K):
        if (abs(a[i]) >= floor * big and abs(phi[i]) >= floor * big and np.sign(a[i]) != np.sign(phi[i])):
            verb = "raise" if a[i] > 0 else "lower"
            return "flip", (f"On its own, {names[i]} would {verb} the {short} ({fmt_sig(a[i], 2, signed=True)}); "
                            "its interactions reverse this."), r
    inK = set(K)
    for i in order:
        i = int(i)
        if i not in inK and abs(a[i]) >= min_k and abs(phi[i]) <= 0.5 * abs(a[i]):
            # a feature name keeps its case: it never opens the sentence ('x2 and x3 interact', not 'X2 ...')
            return "masked", (f"On its own {names[i]} would give {fmt_sig(a[i], 2, signed=True)}, but it gets only "
                              f"{fmt_sig(phi[i], 2, signed=True)}; its interactions offset this."), None
    if expl.pair_index is not None and expl.pair_index.shape[0] >= 2:
        iu, ju = np.triu_indices(expl.pair_index.shape[0], 1)
        vals = expl.pair_index[iu, ju]
        k = int(np.argmax(np.abs(vals)))
        I = float(vals[k])
        if abs(I) >= pair_share * S or abs(I) >= min_k:
            # names without instance values keep the pair sentence short
            bare = _bare_names(expl)
            na, nb = bare[int(iu[k])], bare[int(ju[k])]
            return "pair", (f"On average, {na} and {nb} interact to add {fmt_sig(I, 2, signed=True)} to the {short} "
                            "beyond their separate contributions."), None
    if expl.higher_part is not None and expl.pairs_part is not None and not values_warned:
        h, p = expl.higher_part, expl.pairs_part
        for r, i in enumerate(K):
            total = abs(a[i]) + abs(p[i]) + abs(h[i])
            if abs(h[i]) >= high_share * total and abs(h[i]) >= floor * big:
                return "high", (f"For {names[i]}, groups of three or more features account for "
                                f"{fmt_pct(abs(h[i]) / total)} of the absolute size of its three parts."), r
    return None


def _t4(expl: "Explanation", fired: int, pair_clause: bool, compact: bool = False) -> str:
    """Closing sentence (T4); ``compact`` is the shorter form used before a clause is dropped."""
    n, method = len(expl.values), expl.method
    k = class_order(method, expl.plan.params)
    if fired & CHECK_BITS["D0"] and method == "permutation" and expl.plan.noisy:
        se_arr = np.asarray(expl.standard_error, dtype=np.float64)
        se = (f"standard error up to {fmt_sig(float(np.max(se_arr)))}"
              if se_arr.size and np.isfinite(se_arr).all() else "too few samples for a standard error")
        if compact:
            return f"Warning: output not repeatable (noisy=True); {se}."
        return (f"Warning: the model's output is not repeatable; with noisy=True these are sampling estimates, "
                f"{se}, no error bound.")
    if fired & CHECK_BITS["D0"]:
        if compact:
            return "Warning: the model's output is not repeatable; values unreliable."
        return "Warning: the model's output is not repeatable, so these values are unreliable."
    if method in ("enumeration", "trivial"):
        return f"Computed from all {fmt_int(2 ** n)} coalitions, so exact up to rounding."
    if method == "permutation":
        se_arr = np.asarray(expl.standard_error, dtype=np.float64)
        if se_arr.size == 0 or not np.isfinite(se_arr).all():
            if compact:
                return "Sampling estimate; too few samples for a standard error; no error bound."
            return (f"Sampling estimate from {fmt_int(expl.n_evaluations)} coalitions; too few samples to "
                    "estimate the standard error; no error bound.")
        se = fmt_sig(float(np.max(se_arr)))
        if compact:
            return f"Sampling estimate, standard error up to {se}; no error bound."
        return (f"Sampling estimate from {fmt_int(expl.n_evaluations)} coalitions, estimated standard error up "
                f"to {se}; no error bound.")
    if fired & (CHECK_BITS["D1"] | CHECK_BITS["D2"] | CHECK_BITS["D6"]):
        if compact:
            return f"Warning: interactions of {k + 1} or more features detected; values approximate."
        return f"Warning: the checks detected interactions of {k + 1} or more features, so the values are approximate."
    if fired & CHECK_BITS["D3"]:
        what = "pair effect" if pair_clause else "pair indices"
        if compact:
            return f"Warning: interactions of 4 or more features detected; {what} approximate."
        verb = "is" if pair_clause else "are"
        return f"Warning: interactions of 4 or more features were detected, so the {what} {verb} approximate."
    if compact:
        s = f"No check fired; values exact if no group of {k + 1} or more features interacts"
        return s + (" (pair effect: 4 or more)." if pair_clause else ".")
    s = f"No check flagged a problem; values exact if no group of {k + 1} or more features interacts"
    if pair_clause:
        s += "; the pair effect exact if no group of 4 or more features interacts"
    return s + "."


def _checked(text: str, max_words: int) -> str:
    """The shortest possible text, or the ValueError when it exceeds max_words."""
    if word_count(text) > max_words:
        raise ValueError(f"max_words={max_words} is below the shortest text ({word_count(text)} words)")
    return text


def short_text(expl: "Explanation", *, max_words: int = 60, coverage: float = 0.80, k_max: int = 3,
               floor: float = 0.05, pair_share: float = 0.10, high_share: float = 0.33) -> str:
    """Deterministic local text of at most max_words words. It describes the values and
    states their guarantee in the verdict's terms; it never certifies them.
    ValueError when max_words is below the shortest text, coverage is outside (0, 1] or k_max < 1."""
    if not 0.0 < coverage <= 1.0:
        raise ValueError(f"coverage must lie in (0, 1], not {coverage}")
    if k_max < 1:
        raise ValueError(f"k_max must be >= 1, not {k_max}")
    phi = np.asarray(expl.values, dtype=np.float64)
    fired = int(expl.diagnostics["fired"])
    t1 = _t1(expl)
    if expl.verdict.status == "fallback":
        return _checked(" ".join([t1, D4_FIRST.format(p=fmt_pct(expl.diagnostics["s_end"])),
                                  "Use goal=\"exact\"." if len(phi) <= DEFAULTS["ENUMERATE_MAX_N"] else
                                  "Use method=\"permutation\"."]), max_words)

    names = _names(expl)
    order = np.argsort(-np.abs(phi), kind="stable")
    S = float(np.abs(phi).sum())
    if S <= expl.roundoff_floor:
        return _checked(" ".join([t1, "No feature receives a non-zero value.", _t4(expl, fired, False)]), max_words)

    cum = np.cumsum(np.abs(phi[order]))
    k_cov = int(np.argmax(cum >= coverage * cum[-1])) + 1
    K = [int(i) for i in order[:max(1, min(k_cov, k_max, len(phi)))]]
    values_warned = bool(fired & (CHECK_BITS["D1"] | CHECK_BITS["D2"] | CHECK_BITS["D6"]))
    clause = _clause(expl, names, order, K, S, floor=floor, pair_share=pair_share, high_share=high_share,
                     values_warned=values_warned)
    pair = clause is not None and clause[0] == "pair"

    shortest = _checked(" ".join([t1, _t2(names, phi, K[:1], S), _t4(expl, fired, False)]), max_words)
    if clause is not None:
        # over the cap: reduce K (never below the clause's own feature), then the compact ending,
        # and only then drop the clause
        k_min = clause[2] + 1 if clause[2] is not None else 1
        for compact in (False, True):
            for k in range(len(K), k_min - 1, -1):
                text = " ".join([t1, _t2(names, phi, K[:k], S), clause[1], _t4(expl, fired, pair, compact)])
                if word_count(text) <= max_words:
                    return text
    for k in range(len(K), 0, -1):  # without a clause: shorten the list of contributions
        text = " ".join([t1, _t2(names, phi, K[:k], S), _t4(expl, fired, False)])
        if word_count(text) <= max_words:
            return text
    return shortest
