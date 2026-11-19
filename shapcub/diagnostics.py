"""Diagnostic statistics, checks, records and verdict texts.

Every check here is a necessary condition only: it can warn that a guarantee fails, never confirm
that one holds (app:rem-necessary). The per-row ``Verdict`` is always rebuilt from the row's
``DIAGNOSTICS_DTYPE`` record and the row-independent ``VerdictContext``, so a row explained on its
own and the same row read back from a data set carry identical verdicts. Pure numpy; O(n^2) per row.
"""
from __future__ import annotations

import math
import textwrap
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ._common import DEFAULTS, G_ORDER, class_order, fmt_int, fmt_pct, fmt_sig, parse_method, rule_words
from ._types import (CHECK_BITS, DIAGNOSTICS_DTYPE, Check, Floors, Quantities, SetVerdict, Verdict,
                     VerdictContext)

if TYPE_CHECKING:
    from ._types import Plan
    from .rules import CubatureResult

__all__ = ["statistics", "dependence_note", "run", "verdict_from_record", "summarize", "verdict_text",
           "set_verdict_text"]

WIDTH = 95  # verdict text width
D_IDS = ("D0", "D1", "D2", "D3", "D4", "D5", "D6")
_U64 = 2.0 ** -53
_UNIT_ROUNDOFF = {"float32": 2.0 ** -24, "float16": 2.0 ** -11}
D0_FACTOR = 64                 # D0 fires when the spread exceeds 64 u |v(N)| (heuristic)
D4_S_END = 0.05                # D4 threshold on s_end (heuristic)
D5_RATIO = 0.10                # D5 threshold on max se / max |values| (heuristic)
D6_RATIO = 0.5                 # D6 threshold on |G| / max(|delta|, S_raw) (heuristic)
I5_RHO = 0.9                   # I5 threshold on max |Spearman rho| (heuristic)
I5_MIN_ROWS = 10
I6_MAX_ROWS = 10

CLASSIFIER_SENTENCE = ("Probabilities add interactions of every order through the link function; "
                       "output=\"log_odds\" is often within the class.")
D4_FIRST = ("The explained output behaves like a threshold: the coalitions with few features present or "
            "absent account for almost none of the change from the baseline ({p}).")
I2_SENTENCE = ("\"alone\", \"pairs\" and the pair values with all other features absent or present are exact "
               "for every model; the approximation is entirely in \"3+ groups\", the values and the indices.")
# I2 for a split without the size n-2 coalitions (H(a >= 2, 1)): no present end, no pair index
I2_ABSENT_ONLY = ("\"alone\", \"pairs\" and the pair values with all other features absent are exact for every "
                  "model; the approximation is entirely in \"3+ groups\" and the values.")
# I2 without pair tables (interactions=False, or a set that keeps none): only the order split is named
I2_SPLIT_ONLY = ("\"alone\" and \"pairs\" are exact for every model; the approximation is entirely in \"3+ groups\" "
                 "and the values.")
I3_SENTENCE = ("In the authors' benchmark (tabular models with 12 to 101 features) the hybrid rule had lower "
               "median error at its own budget than the best of 13 sampling and regression estimators in "
               "all 32 settings outside its exactness class; this describes those models, it is not a bound "
               "for this one.")


# ------------------------------------------------------------------ method helpers
def _is_rule(method: str) -> bool:
    return method == "hybrid" or method.startswith("hermite(")


def _has_split(method: str, params: Mapping[str, Any]) -> bool:
    """The order split needs dg0: enumeration, hybrid, H(a >= 2, b)."""
    if method in ("enumeration", "hybrid"):
        return True
    if method.startswith("hermite("):
        return int(params["a"] if "a" in params else parse_method(method)[1]["a"]) >= 2
    return False


def _pair_ends(method: str, params: Mapping[str, Any]) -> tuple[bool, bool]:
    """(absent end, present end) of the pair values: the coalitions of size 2 and n-2.
    Both ends give the pair index (enumeration, hybrid, H(a >= 2, b >= 2))."""
    if method in ("enumeration", "hybrid"):
        return True, True
    if method.startswith("hermite("):
        a, b = (int(params[k]) if k in params else parse_method(method)[1][k] for k in ("a", "b"))
        return a >= 2, b >= 2
    return False, False


def _n_pairs(plan: "Plan") -> str:
    """Pairs of orders of a permutation plan, as text ('?' when the plan does not say)."""
    k = (plan.params or {}).get("n_pairs")
    return fmt_int(int(k)) if k is not None else "?"


def unit_roundoff(output_dtype: str) -> float:
    """Unit round-off of the model's output dtype: 2^-24 float32, 2^-11 float16, else 2^-53."""
    return _UNIT_ROUNDOFF.get(str(output_dtype), _U64)


def _argmax_abs(x: np.ndarray) -> tuple[float, int]:
    i = int(np.argmax(np.abs(x)))
    return float(abs(x[i])), i


def _ratio(num: float, den: float) -> float:
    """num / den with inf for a non-zero numerator over zero and NaN for 0 / 0."""
    if den == 0.0:
        return math.inf if num != 0.0 else math.nan
    return num / den


# ------------------------------------------------------------------ statistics
def statistics(q: Quantities, result: "CubatureResult", plan: "Plan") -> dict[str, Any]:
    """Statistics from the rule's raw values (keys gap, gap_h22, R, C, F, A, B, E, s_end,
    se); a statistic the method's coalitions do not give is None. Each vanishes on its class
    (heuristic evidence only outside it: necessary conditions)."""
    raw = np.asarray(result.values, dtype=np.float64)
    a, c = np.asarray(q.alone, dtype=np.float64), np.asarray(q.full_context, dtype=np.float64)
    d0, d1 = q.dg0, q.dg1
    out: dict[str, Any] = dict.fromkeys(("gap_h22", "R", "C", "F", "A", "B", "E", "se"))
    out["gap"] = float(raw.sum() - q.delta)
    if d0 is not None:
        out["A"] = c - a - d0
    if d0 is not None and d1 is not None:
        h22 = 0.5 * (a + c) + (d0 - d1) / 12.0
        out["gap_h22"] = float(h22.sum() - q.delta)
        out["B"] = d1 - d0
        out["C"] = 0.5 * (d0 + d1) - (c - a)
        mid = (getattr(result, "nodes", None) or {}).get("mid")
        if plan.method == "hybrid" and mid is not None:
            out["R"] = np.asarray(mid, dtype=np.float64) - 0.5 * (a + c) - 0.125 * (d0 - d1)
    if q.pair_absent is not None and q.pair_present is not None:
        out["E"] = q.pair_present - q.pair_absent
        if q.pair_mid is not None:
            F = q.pair_mid - 0.5 * (q.pair_absent + q.pair_present)
            np.fill_diagonal(F, 0.0)
            out["F"] = F
    out["s_end"] = _ratio(float(np.sum(np.abs(a) + np.abs(c))), 2.0 * abs(float(q.delta)))
    se = (getattr(result, "params", None) or {}).get("standard_error")
    if se is not None:
        out["se"] = np.asarray(se, dtype=np.float64)
    return out


# ------------------------------------------------------------------ I5 (once per Explainer)
def _column_ranks(X: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) of each column over its non-NaN entries (ties share their mean rank);
    0 where the entry is NaN. Vectorised over columns."""
    m, d = X.shape
    order = np.argsort(X, axis=0, kind="stable")                 # NaN sorts last
    xs = np.take_along_axis(X, order, axis=0)
    pos = np.arange(m, dtype=np.float64)[:, None]
    first = np.ones((m, d), dtype=bool)
    first[1:] = xs[1:] != xs[:-1]                                # NaN != NaN: a NaN never joins a group
    last = np.ones((m, d), dtype=bool)
    last[:-1] = first[1:]
    start = np.maximum.accumulate(np.where(first, pos, 0.0), axis=0)
    end = np.minimum.accumulate(np.where(last, pos, m - 1.0)[::-1], axis=0)[::-1]
    ranks = np.empty((m, d))
    np.put_along_axis(ranks, order, (start + end) / 2.0 + 1.0, axis=0)
    ranks[np.isnan(X)] = 0.0
    return ranks


def _rank_corr(x: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Spearman rho of x (m,) with each column of Y (m, d), each over the rows where both are present
    (the pairwise-complete rows, as _common.spearman); NaN when a side is constant there."""
    ok = ~(np.isnan(x)[:, None] | np.isnan(Y))
    count = np.maximum(ok.sum(axis=0), 1)
    rx = _column_ranks(np.where(ok, x[:, None], np.nan))
    ry = _column_ranks(np.where(ok, Y, np.nan))
    rx = np.where(ok, rx - rx.sum(axis=0) / count, 0.0)
    ry = np.where(ok, ry - ry.sum(axis=0) / count, 0.0)
    den = np.sqrt(np.einsum("ij,ij->j", rx, rx) * np.einsum("ij,ij->j", ry, ry))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.einsum("ij,ij->j", rx, ry) / den
    return np.where(den > 0, np.clip(rho, -1.0, 1.0), np.nan)


def dependence_note(background_numeric: np.ndarray | None, names: Sequence[str]) -> Check | None:
    """I5, once per Explainer: the largest |Spearman rho| over pairs of numeric background
    columns (heuristic threshold 0.9); None without two numeric columns or with fewer than 10 rows."""
    if background_numeric is None:
        return None
    X = np.asarray(background_numeric, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < I5_MIN_ROWS or X.shape[1] < 2:
        return None
    if len(names) != X.shape[1]:
        raise ValueError(f"{len(names)} names for {X.shape[1]} numeric background columns")
    d = X.shape[1]
    has_nan = np.isnan(X).any(axis=0)
    rho = np.full((d, d), np.nan)
    clean = np.flatnonzero(~has_nan)
    if len(clean) >= 2:
        R = _column_ranks(X[:, clean])
        R -= R.mean(axis=0)
        norm = np.sqrt(np.einsum("ij,ij->j", R, R))
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = (R.T @ R) / np.outer(norm, norm)
        rho[np.ix_(clean, clean)] = np.clip(corr, -1.0, 1.0)
    for j in np.flatnonzero(has_nan):                           # pairwise-complete rows differ per pair
        others = np.r_[clean, np.flatnonzero(has_nan)[np.flatnonzero(has_nan) > j]]
        rho[j, others] = rho[others, j] = _rank_corr(X[:, j], X[:, others])
    iu, ju = np.triu_indices(d, 1)
    vals = np.abs(rho[iu, ju])
    if np.all(np.isnan(vals)):
        return None
    k = int(np.nanargmax(vals))
    i, j = int(iu[k]), int(ju[k])
    r = float(rho[i, j])
    sentence = (f"Some features are strongly dependent in the background ({names[i]} and {names[j]}, rank "
                f"correlation {fmt_sig(r, 2, signed=True)}). The replaced features take the values of one "
                "background row, independently of the kept ones, so some coalitions combine values that rarely occur together; the values describe the model on "
                "such combinations too.")
    return Check(id="I5", fired=abs(r) >= I5_RHO, statistic=abs(r), threshold=I5_RHO, sentence=sentence,
                 source="heuristic")


# ------------------------------------------------------------------ record and verdict
def _empty_record() -> np.void:
    rec = np.zeros(1, dtype=DIAGNOSTICS_DTYPE)[0]
    for name in DIAGNOSTICS_DTYPE.names:
        kind = DIAGNOSTICS_DTYPE[name].kind
        rec[name] = -1 if kind == "i" else (0 if kind == "u" else np.nan)
    return rec


def run(q: Quantities, result: "CubatureResult", stats: Mapping[str, Any], *, floors: Floors,
        grand_spread: np.ndarray | None, max_abs_raw: float, context: VerdictContext) -> tuple[Verdict, np.void]:
    """Checks and notes: (Verdict, DIAGNOSTICS_DTYPE record). The verdict is
    verdict_from_record(record, context); it can warn and never certifies."""
    plan = context.plan
    method = plan.method
    rule = _is_rule(method)
    raw = np.asarray(result.values, dtype=np.float64)
    rec = _empty_record()
    gap = float(stats["gap"])
    s_raw = float(np.abs(raw).sum())
    max_abs = float(np.abs(raw).max()) if raw.size else 0.0
    delta = float(q.delta)
    rec["gap"], rec["s_raw"], rec["max_abs_value"], rec["delta"] = gap, s_raw, max_abs, delta
    rec["floor_G"] = floors.G
    if rule and stats.get("C") is not None:
        rec["gap_h22"] = float(stats["gap_h22"])
        rec["C"], rec["C_arg"] = _argmax_abs(stats["C"])
        rec["floor_C"] = floors.C
    if method == "hybrid":
        rec["floor_R"], rec["floor_F"] = floors.R, floors.F
        if stats.get("R") is not None:
            rec["R"], rec["R_arg"] = _argmax_abs(stats["R"])
        F = stats.get("F")
        if F is not None and F.shape[0] >= 2:
            iu, ju = np.triu_indices(F.shape[0], 1)
            f = F[iu, ju]
            k = int(np.argmax(np.abs(f)))
            rec["F"], rec["F_a"], rec["F_b"] = float(abs(f[k])), int(iu[k]), int(ju[k])
    if rule:
        rec["s_end"] = float(stats["s_end"])
    if stats.get("se") is not None:
        se_arr = np.asarray(stats["se"], dtype=np.float64)
        rec["se_max"] = math.nan if (se_arr.size == 0 or np.isnan(se_arr).any()) else float(np.max(se_arr))
    # the spread of identical inputs: the B copies of the instance (B >= 2), or the full coalition
    # evaluated twice (one background row, or a game); None when nothing was evaluated twice
    on_model = grand_spread is not None and np.size(grand_spread) > 0
    if on_model:
        rec["spread"] = float(np.max(grand_spread))
        rec["floor_spread"] = D0_FACTOR * unit_roundoff(context.output_dtype) * float(max_abs_raw)

    fired = 0
    if on_model and rec["spread"] > rec["floor_spread"]:
        fired |= CHECK_BITS["D0"]
    d1 = rule and abs(gap) > floors.G
    d2 = method == "hybrid" and 8.0 / 15.0 * float(rec["R"]) > floors.R
    if d1:
        fired |= CHECK_BITS["D1"]
    if d2:
        fired |= CHECK_BITS["D2"]
    if rule and q.pair_index is not None and (rec["C"] > rec["floor_C"] or rec["F"] > rec["floor_F"]):
        fired |= CHECK_BITS["D3"]
    if (d1 or d2) and abs(delta) > floors.G and rec["s_end"] <= D4_S_END:
        fired |= CHECK_BITS["D4"]
    if method == "permutation" and stats.get("se") is not None:
        if math.isnan(float(rec["se_max"])):        # too few pairs to estimate the sampling error
            fired |= CHECK_BITS["D5"]
        elif _ratio(float(rec["se_max"]), max_abs) > D5_RATIO:
            fired |= CHECK_BITS["D5"]
    if d1 and abs(gap) / max(abs(delta), s_raw) >= D6_RATIO:
        fired |= CHECK_BITS["D6"]
    rec["fired"] = fired
    return verdict_from_record(rec, context), rec


_ENUMERATE_MAX_N = DEFAULTS["ENUMERATE_MAX_N"]


def _switch_to(n: int) -> str:
    """The method a rule's warning points to, as the remedy does: all coalitions (goal="exact") when they
    can be enumerated (n <= 20), else sampling. At n <= 20 sampling at the rule's budget was not better
    than the rule on threshold-like models, so it is named only with a large budget."""
    if n <= _ENUMERATE_MAX_N:
        return (f"goal=\"exact\" ({fmt_int(2 ** n)} coalitions, exact for every model), or method=\"permutation\" "
                "with a large budget")
    return "method=\"permutation\""


def _noise_sampled(ctx: VerdictContext) -> bool:
    """noisy=True and sampling: the user declared the noise, and the estimate has a standard error that
    includes most of it. D0 still fires (no label may claim a guarantee for a noisy output), but its
    sentence, the headline and the remedy say so instead of asking for noisy=True."""
    return bool(ctx.plan.noisy) and ctx.plan.method == "permutation"


def _d0_first(ctx: VerdictContext, spread: str) -> str:
    """D0's first sentence: what was evaluated twice or more and how far its outputs spread."""
    if ctx.is_game:
        return (f"The game returned different values for the same coalition (the full coalition, evaluated "
                f"twice, gave values {spread} apart).")
    if ctx.background_rows < 2:
        return (f"The model returned different outputs for the same input (the instance, predicted twice, gave "
                f"outputs {spread} apart).")
    return (f"The model returned different outputs for the same input ({ctx.background_rows} copies of the "
            f"instance spread by {spread}).")


def _fired_ids(fired: int) -> set[str]:
    return {cid for cid, bit in CHECK_BITS.items() if fired & bit}


def _status(has: set[str]) -> str:
    if "D0" in has:
        return "warning"
    if "D4" in has:
        return "fallback"
    return "warning" if has & {"D1", "D2", "D3", "D5", "D6"} else "no_warning"


def _d_checks(rec: np.void, ctx: VerdictContext, has: set[str]) -> list[Check]:
    """Fired D-checks with their sentences (statistic, threshold from the record)."""
    plan, names = ctx.plan, ctx.feature_names
    k = class_order(plan.method, plan.params)
    rule = rule_words(plan.method, plan.params, "sentence")
    G, s_raw, mx = float(rec["gap"]), float(rec["s_raw"]), float(rec["max_abs_value"])
    small = mx <= float(rec["floor_G"])
    out: list[Check] = []
    if "D0" in has:
        tail = ("With noisy=True this noise enters the sampling standard error, except the noise of the "
                "prediction and the baseline, which every sample shares." if _noise_sampled(ctx) else
                "The rules and their checks assume a deterministic output and cannot tell noise from "
                "interactions; use noisy=True.")
        out.append(Check("D0", True, float(rec["spread"]), float(rec["floor_spread"]),
                         f"{_d0_first(ctx, fmt_sig(rec['spread']))} {tail}", "heuristic"))
    if "D1" in has:
        part = f"gap {fmt_sig(G, 2, signed=True)}"
        if s_raw > 0:
            part += f", {fmt_pct(abs(G) / s_raw)} of the sum of their absolute values"
        s = ("The values did not add up to the prediction minus the baseline before adjustment "
             f"({part}). A gap above the rounding level assumed for this model ({fmt_sig(rec['floor_G'])}) "
             f"means that groups of {k + 1} or more features interact in the explained output (this model, "
             f"output scale and background), outside the exactness class of {rule}, or that the model "
             "output is not deterministic. The size of the gap is not an error bound.")
        if ctx.assume_order is not None:
            s += f" This contradicts assume_order={ctx.assume_order}."
        if ctx.output_kind == "probability":
            s += " " + CLASSIFIER_SENTENCE
        out.append(Check("D1", True, abs(G), float(rec["floor_G"]), s, "thm:beyond(iv)"))
    if "D2" in has:
        d = 8.0 / 15.0 * float(rec["R"])
        pct = "" if small else f", {fmt_pct(d / mx)} of the largest value"
        s = ("Two rules computed from the same model calls disagree: the hybrid rule and H(2,2) differ by "
             f"up to {fmt_sig(d)} ({names[int(rec['R_arg'])]}){pct}. Above the rounding level this means "
             "groups of 5 or more interacting features.")
        out.append(Check("D2", True, d, float(rec["floor_R"]), s, "app:diag(b,c)"))
    if "D3" in has:
        c_fired = float(rec["C"]) > float(rec["floor_C"])
        f_fired = float(rec["F"]) > float(rec["floor_F"])
        parts = []
        if c_fired:
            parts.append(f"largest row-sum defect {fmt_sig(rec['C'])}, {names[int(rec['C_arg'])]}")
        if f_fired:
            parts.append(f"largest midpoint defect {fmt_sig(rec['F'])}, "
                         f"{names[int(rec['F_a'])]} × {names[int(rec['F_b'])]}")
        s = (f"The pair checks exceed the rounding level ({'; '.join(parts)}): groups of 4 or more features "
             "interact and the pairwise interaction indices are estimates without guarantee.")
        stat, thr = ((float(rec["C"]), float(rec["floor_C"])) if c_fired
                     else (float(rec["F"]), float(rec["floor_F"])))
        out.append(Check("D3", True, stat, thr, s, "app:diag(b,c)"))
    if "D4" in has:
        s = (D4_FIRST.format(p=fmt_pct(rec["s_end"])) + " Rules of this kind can return near-zero values for "
             f"every feature in such models; see expl.plot.context() and use {_switch_to(plan.n)}.")
        out.append(Check("D4", True, float(rec["s_end"]), D4_S_END, s, "thm:beyond(v)"))
    if "D5" in has and math.isnan(float(rec["se_max"])):
        s = (f"Too few samples ({_n_pairs(plan)} pairs of orders) to estimate the sampling error; pass a larger "
             "budget.")
        out.append(Check("D5", True, math.nan, D5_RATIO, s, "heuristic"))
    elif "D5" in has:
        se = float(rec["se_max"])
        size = fmt_sig(se) if small else f"{fmt_pct(se / mx)} of the largest value"
        s = f"The sampling error is large: the standard error reaches {size}. Increase the budget."
        out.append(Check("D5", True, _ratio(se, mx), D5_RATIO, s, "heuristic"))
    if "D6" in has:
        r = abs(G) / max(abs(float(rec["delta"])), s_raw)
        of = ("of their total absolute size" if s_raw >= abs(float(rec["delta"]))
              else "of the prediction minus the baseline")
        s = (f"Before adjustment the values missed the prediction minus the baseline by {fmt_pct(r)} {of}. "
             f"{rule[0].upper() + rule[1:]} is far outside its exactness class on this "
             "model; treat the values as unreliable and use "
             + ("goal=\"exact\" (exact for every model)." if plan.n <= _ENUMERATE_MAX_N else
                "a larger budget (hybrid rule) or method=\"permutation\"."))
        out.append(Check("D6", True, r, D6_RATIO, s, "heuristic"))
    return out


def _notes(rec: np.void, ctx: VerdictContext, has: set[str], status: str) -> list[Check]:
    """Notes I1..I6 that apply to the row; I3 is kept for Verdict.long()."""
    plan = ctx.plan
    method, n = plan.method, plan.n
    nan = math.nan
    out: list[Check] = []
    absent, present = _pair_ends(method, plan.params)
    tables = bool(getattr(ctx, "has_pairs", True))      # pair tables kept (interactions=True)
    absent, present = absent and tables, present and tables
    has_index = absent and present and n >= 2
    if _is_rule(method) and has & {"D1", "D2", "D3"} and "D0" not in has:   # D0: no "for every model" claim
        share = fmt_sig(-float(rec["gap"]) / n, 2, signed=True)
        # a gap at the rounding level (|G| <= floor_G) is not shared out: no "share 0" or "share −5.0e-16"
        adj = (f"the adjustment gives every feature the share {share} of the gap"
               if abs(float(rec["gap"])) > float(rec["floor_G"]) else "")
        head = "A feature the model ignores need not get zero here"
        if has_index:
            leak = ("the array midpoint and the row-sum correction of the pair indices" if method == "hybrid" else
                    "the row-sum correction of the pair indices")
            verb = "leak" if method == "hybrid" else "leaks"
            mid = (f"{head}: {adj}, and outside the exactness class {leak} also {verb}" if adj else
                   f"{head}: outside the exactness class {leak} {verb}")
            s = (f"{mid}. Small values and small pair indices are not evidence that a feature "
                 "matters; \"alone\", \"pairs\" and pair_index_raw[\"trapezoid\"] give zero to such a feature for "
                 "every model.")
        else:  # no pair index (H(2,1), H(1,2), H(1,1)): no pair words the method does not have
            exact = "\"alone\" and \"pairs\"" if _has_split(method, plan.params) else "\"alone\" and \"full context\""
            s = (f"{head}{': ' + adj if adj else ''}. Small values are not evidence that a feature matters; {exact} "
                 "give zero to such a feature for every model.")
        out.append(Check("I1", True, -float(rec["gap"]) / n, nan, s, "app:rem-eff(3), app:rem-pairs"))
    if status == "warning" and "D0" not in has and _has_split(method, plan.params):
        i2 = I2_SENTENCE if present else (I2_ABSENT_ONLY if absent else I2_SPLIT_ONLY)
        out.append(Check("I2", True, nan, nan, i2, "app:split"))
    if method == "hybrid":
        out.append(Check("I3", True, nan, nan, I3_SENTENCE, "benchmark"))
    if str(ctx.output_dtype) in _UNIT_ROUNDOFF:
        bits = 32 if str(ctx.output_dtype) == "float32" else 16
        s = (f"The model returns {bits}-bit numbers; differences below {fmt_sig(rec['floor_G'])} are treated "
             "as rounding.")
        out.append(Check("I4", True, float(rec["floor_G"]), nan, s, "heuristic"))
    if ctx.dependence is not None and ctx.dependence.fired:
        out.append(ctx.dependence)
    B = int(ctx.background_rows)
    if not ctx.is_game and 2 <= B < I6_MAX_ROWS:      # a model (estimator or plain function), not explain_game
        s = (f"The reference is only {B} background rows; the baseline and the values depend on this choice, "
             "and another reference can change the ranking.")
        out.append(Check("I6", True, float(B), float(I6_MAX_ROWS), s, "heuristic"))
    return out


def _headline(rec: np.void, ctx: VerdictContext, has: set[str], status: str) -> str:
    plan = ctx.plan
    method, n = plan.method, plan.n
    k = class_order(method, plan.params)
    if "D0" in has and _noise_sampled(ctx):
        se = float(rec["se_max"])
        se_words = (f"estimated standard error up to {fmt_sig(se)}" if math.isfinite(se)
                    else "too few samples to estimate the standard error")
        return (f"WARNING: the model's output is not repeatable; with noisy=True, a sampling estimate with no "
                f"error bound, {se_words} (from {plan.params['n_pairs']} pairs of orders).")
    if "D0" in has:
        return "WARNING: the model's output is not repeatable; these values are unreliable."
    if status == "fallback":
        return "WARNING: the explained output behaves like a threshold; the values are unreliable."
    if has & {"D1", "D2", "D6"}:
        return f"WARNING: interactions of {k + 1} or more features detected; the values are approximate."
    if "D3" in has:
        return ("WARNING: interactions of 4 or more features detected; the pair indices are approximate. "
                f"No check concerns the values ({G_ORDER(k)}; this is not confirmed).")
    if "D5" in has and math.isnan(float(rec["se_max"])):
        return "WARNING: too few samples to estimate the sampling error; increase the budget."
    if "D5" in has:
        return "WARNING: large sampling error; increase the budget."
    if method in ("enumeration", "trivial"):
        return f"No warning: all {fmt_int(2 ** n)} coalitions were evaluated, so the values are exact up to rounding."
    if method == "permutation":
        return (f"Sampling estimate: no error bound; estimated standard error up to {fmt_sig(rec['se_max'])} "
                f"(from {plan.params['n_pairs']} pairs of orders).")
    return (f"No warning: no check detected interactions outside the exactness class of "
            f"{rule_words(method, plan.params, 'sentence')} ({G_ORDER(k)}). This does not prove the values exact.")


def _remedy(ctx: VerdictContext, has: set[str]) -> str:
    plan = ctx.plan
    if "D0" in has and _noise_sampled(ctx):
        return ""     # noisy=True was passed and sampling used: nothing left to ask for
    if "D0" in has:   # a not-repeatable output: no method is exact, so no remedy names one (D0 precedence)
        if plan.noisy:  # noisy=True was passed, but a budget >= 2^n chose all coalitions (R4): no standard error
            return (f"Remedy: make the model's output repeatable (fix its random seed), or, with noisy=True, pass a "
                    f"budget below {fmt_int(2 ** plan.n)} for a sampling estimate with a standard error.")
        return "Remedy: make the model's output repeatable (fix its random seed), or pass noisy=True."
    if not (_is_rule(plan.method) and has & {"D1", "D2", "D4", "D6"}):
        return ""
    n = plan.n
    if n <= 20:
        return (f"Remedy: goal=\"exact\" ({fmt_int(2 ** n)} coalitions, {fmt_int(2 ** n * ctx.background_rows)} "
                "predictions; exact for every model).")
    return "Remedy: cross-check with method=\"permutation\"."


def verdict_from_record(record: np.void, context: VerdictContext) -> Verdict:
    """Rebuild a row's Verdict from its record and the context: status, headline, remedy,
    the fired D-checks and the notes, in the order D0..D6, I1..I6."""
    has = _fired_ids(int(record["fired"]))
    status = _status(has)
    checks = tuple(_d_checks(record, context, has) + _notes(record, context, has, status))
    return Verdict(status=status, headline=_headline(record, context, has, status),
                   remedy=_remedy(context, has), checks=checks)


# ------------------------------------------------------------------ set verdict
def summarize(records: np.ndarray, context: VerdictContext, row_labels: Sequence[Any]) -> SetVerdict:
    """Set verdict from the (N,) records ('Set verdict'): counts per check and status, the
    headline, the 5 rows with the largest |gap| / S_raw and the notes that fired in any row."""
    records = np.asarray(records, dtype=DIAGNOSTICS_DTYPE).reshape(-1)
    N = len(records)
    if len(row_labels) != N:
        raise ValueError(f"{len(row_labels)} row labels for {N} records")
    fired = records["fired"].astype(np.int64)
    bits = {cid: (fired & bit) != 0 for cid, bit in CHECK_BITS.items()}
    counts = {cid: int(bits[cid].sum()) for cid in D_IDS if bits[cid].any()}
    other = bits["D1"] | bits["D2"] | bits["D3"] | bits["D5"] | bits["D6"]
    fallback = bits["D4"] & ~bits["D0"]
    warning = bits["D0"] | (~bits["D4"] & other)
    status_counts = {"no_warning": int(N - fallback.sum() - warning.sum()), "warning": int(warning.sum()),
                     "fallback": int(fallback.sum())}
    warned = fired != 0
    n_warned = int(warned.sum())
    plan = context.plan
    if n_warned:
        listed = ", ".join(f"{cid}: {fmt_int(c)}" for cid, c in counts.items())
        others = ("" if n_warned == N else
                  " The other rows passed the checks, which does not prove the values exact.")
        n_d0 = counts.get("D0", 0)      # D0: output not repeatable, the single-row headline says 'unreliable'
        quality = ("approximate" if not n_d0 else "unreliable" if n_d0 == n_warned else
                   "approximate, or unreliable in the rows where the model's output was not repeatable (D0)")
        headline = (f"WARNING: {fmt_int(n_warned)} of {fmt_int(N)} rows warned ({listed}); their values are "
                    f"{quality}, and so are the averages that include them.{others} See es.verdict.")
    elif plan.method in ("enumeration", "trivial"):
        headline = (f"All {fmt_int(2 ** plan.n)} coalitions were evaluated for every row, so the values are "
                    "exact up to rounding.")
    elif plan.method == "permutation":
        se_all = np.asarray(records["se_max"], dtype=np.float64)
        se = float(np.nanmax(se_all)) if N and not np.isnan(se_all).all() else math.nan
        headline = (f"No row was warned: sampling estimates with no error bound; estimated standard error up to "
                    f"{fmt_sig(se)} (from {plan.params['n_pairs']} pairs of orders).")
    else:
        k = class_order(plan.method, plan.params)
        headline = (f"No row was warned: no check detected interactions outside the exactness class of "
                    f"{rule_words(plan.method, plan.params, 'sentence')} ({G_ORDER(k)}). This does not prove "
                    "the values exact.")
    gap, s_raw = np.abs(records["gap"]), records["s_raw"]
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(s_raw > 0, gap / np.where(s_raw > 0, s_raw, 1.0), np.where(gap > 0, np.inf, 0.0))
    rel = np.nan_to_num(rel, nan=-1.0)
    worst = tuple(int(i) for i in np.argsort(-rel, kind="stable")[:5])
    # notes: I1 and I2 from the first row in which they fire, the row-independent ones from row 0
    first = [0] + [int(np.argmax(m)) for m in (bits["D1"] | bits["D2"] | bits["D3"], warning & ~bits["D0"])
                   if m.any()]
    notes: dict[str, str] = {}
    for i in (sorted(set(first)) if N else []):
        has = _fired_ids(int(fired[i]))
        for chk in _notes(records[i], context, has, _status(has)):
            if chk.id != "I3":
                notes.setdefault(chk.id, chk.sentence)
    return SetVerdict(n_rows=N, n_warned=n_warned, counts=counts, status_counts=status_counts,
                      headline=headline, worst_rows=worst,
                      notes=tuple(notes[cid] for cid in sorted(notes)),
                      worst_labels=tuple(str(row_labels[i]) for i in worst))


# ------------------------------------------------------------------ texts
def _fill(s: str, first: str = "", rest: str = "") -> str:
    return textwrap.fill(s, width=WIDTH, initial_indent=first, subsequent_indent=rest,
                         break_long_words=False, break_on_hyphens=False)


def verdict_text(v: Verdict, long: bool = False) -> str:
    """Headline, remedy, '  ! ' lines for fired D-checks, '  i ' lines for notes (I3 only when long),
    wrapped at WIDTH (95) columns with a 4-space continuation."""
    lines = [_fill(v.headline)]
    if v.remedy:
        lines.append(_fill(v.remedy))
    for c in v.checks:
        if c.fired and c.id.startswith("D"):
            lines.append(_fill(c.sentence, "  ! ", "    "))
    for c in v.checks:
        if c.fired and c.id.startswith("I") and (long or c.id != "I3"):
            lines.append(_fill(c.sentence, "  i ", "    "))
    return "\n".join(lines)


def set_verdict_text(sv: SetVerdict) -> str:
    """Set headline, counts per status, the 5 rows with the largest |gap| / S_raw (their labels when the
    set verdict has them, else their positions) and the notes that fired in any row, wrapped at WIDTH."""
    sc = sv.status_counts
    status = ", ".join(f"{fmt_int(sc.get(key, 0))} {words}" for key, words in
                       (("no_warning", "without warning"), ("warning", "warning"), ("fallback", "fallback")))
    lines = [_fill(sv.headline), _fill(f"rows by status: {status}", "  ", "    ")]
    if sv.worst_rows:
        if sv.worst_labels is not None and len(sv.worst_labels) == len(sv.worst_rows):
            where = "rows " + ", ".join(sv.worst_labels)        # labels of the explained frame
        else:
            where = "rows at positions " + ", ".join(str(i) for i in sv.worst_rows)
        lines.append(_fill(f"largest gap relative to the sum of absolute values: {where}", "  ", "    "))
    lines.extend(_fill(s, "  i ", "    ") for s in sv.notes)
    return "\n".join(lines)
