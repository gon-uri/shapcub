"""Automatic choice of the method, its cost and the plan preview.

Everything here runs before any model call. ``choose`` applies the decision table and,
for a data set, the cost model; ``plan_text`` and ``plan_details`` render a ``Plan`` in
plain language. Costs are numbers of distinct coalitions per explained row (``v(empty)`` and
``v(N)`` included); they are exact counts, not estimates, except the sampling entry of the option
table, which is the k = 2 upper bound 6n - 10 (the cheapest sampling run).
"""
from __future__ import annotations

import dataclasses
import functools
import importlib
import math
import textwrap
from typing import Any, Sequence

from . import designs as _designs
from . import theory as _theory
from ._common import (DEFAULTS, G_ALL, BudgetError, Goal, Method, Tier, class_order, exact_when, fmt_bytes,
                      guarantee_for, pair_tier, parse_bytes, parse_method, result_bytes, rule_words)
from ._types import Plan, PlanOption

__all__ = ["choose", "cost", "data_set_cost", "plan_text", "plan_details", "Plan", "PlanOption"]

_GOALS = ("default", "rough", "exact")
_MAX_ARRAY_N = 512                      # largest n with a shipped strength-5 array (R9)
_BENCHMARK_N = frozenset({30, 79, 101})  # benchmark sizes beyond n = 16 (R9)
_WASTEFUL_N = frozenset(range(19, 25)) | frozenset(range(65, 71))
_R6_DATA_SET_FACTOR = 10                 # data-set note when all coalitions cost >= 10 x the hybrid
_WIDTH = 92
_INDENT = " " * 16

_TREE_NOTE = ("This looks like a tree ensemble: tree-specific algorithms (for example shap.TreeExplainer "
              "with feature_perturbation=\"interventional\") are the better choice.")
_CLASSIFIER_NOTE = ("Probabilities add interactions of every order through the link function; "
                    "output=\"log_odds\" is often within the class.")
_N_LARGE_NOTE = "No strength-5 array ships for n > 512; H(2,2) is used."
# the repeatability check (D0) when nothing repeats an input: a plan carrying one of these notes
# evaluates the full coalition a second time, in the same call, per explained row
_REPEAT_NOTE = ("one background row gives no two predictions of the same input to compare, so the full "
                "coalition is predicted a second time in the same model call to check that the output is "
                "repeatable")
_REPEAT_NOTE_GAME = ("a game gives no two values of the same coalition to compare, so the full coalition is "
                     "evaluated a second time in the same call to check that the game is repeatable")
_TIER_WORDS = {
    "full": "pair tables of every row kept as float32",
    "index": "pair indices of every row kept as float32; pair ends as sums over rows",
    "sums": "pair sums over rows only (max_result_memory)",
    "none": "no pair tables (method)",
}


# ------------------------------------------------------------------ costs
@functools.lru_cache(maxsize=512)
def cost(method: Method, n: int, a: int | None = None, b: int | None = None, seed: int | None = None) -> int:
    """Number of distinct coalitions per row of a method (exact count, ∅ and N included).

    ``"hermite"`` takes ``a`` and ``b`` (or ``"hermite(a,b)"``); ``"hybrid"`` depends on ``seed``
    through the column assignment; ``"permutation"`` returns 6n - 10, the size bound of the
    cheapest sampling run (k = 2 pairs of orders), i.e. the smallest budget sampling accepts.
    The only caller of ``theory.n_evaluations`` and ``theory.hermite_count``.
    """
    n = int(n)
    if n < 1:
        raise ValueError(f"n must be at least 1, not {n}")
    if method == "trivial":
        return 2
    if method == "enumeration":
        return 2 ** n
    if method == "hybrid":
        if n > _MAX_ARRAY_N:
            raise ValueError(_N_LARGE_NOTE)
        return int(_theory.n_evaluations("hybrid", n, seed=seed))
    if method == "permutation":
        return 6 * n - 10
    if method == "hermite" or method.startswith("hermite("):
        if a is None or b is None:
            _, p = parse_method(method)
            a, b = p["a"], p["b"]
        return int(_theory.hermite_count(n, int(a), int(b)))
    raise ValueError(f"unknown method {method!r}")


def data_set_cost(n_evaluations: int, n: int, background_rows: int, n_rows: int,
                  bytes_per_row: int | None, max_memory: int | str, max_result_memory: int | str,
                  has_pairs: bool, has_split: bool = True, has_se: bool = False
                  ) -> tuple[int | None, int | None, int, Tier]:
    """(n_model_calls, coalitions_per_call, result_bytes, pair_storage) of a data set.

    k = max(1, floor(max_memory / (B * bytes_per_row))) coalitions per call and ceil(N * m / k) calls;
    both are None without ``bytes_per_row``. Result bytes follow ``_common.result_bytes``.
    """
    tier = pair_tier(n, n_rows, max_result_memory, has_pairs)
    nbytes = result_bytes(n, n_rows, tier, has_split=has_split, has_se=has_se)
    if bytes_per_row is None:
        return None, None, nbytes, tier
    if bytes_per_row < 1 or background_rows < 1:
        raise ValueError("bytes_per_row and background_rows must be positive")
    k = max(1, parse_bytes(max_memory) // (int(background_rows) * int(bytes_per_row)))
    calls = -(-int(n_rows) * int(n_evaluations) // k)
    return int(calls), int(k), int(nbytes), tier


# ------------------------------------------------------------------ availability
def _ab(method: Method, params: dict) -> tuple[int, int] | None:
    if not method.startswith("hermite("):
        return None
    if "a" in params and "b" in params:
        return int(params["a"]), int(params["b"])
    _, p = parse_method(method)
    return p["a"], p["b"]


def _has_ends(method: Method, params: dict) -> tuple[bool, bool]:
    """(pair values with all others absent, with all others present) available for the method."""
    if method in ("enumeration", "hybrid"):
        return True, True
    ab = _ab(method, params)
    if ab is None:
        return False, False
    return ab[0] >= 2, ab[1] >= 2


def _method_pairs(method: Method, params: dict) -> bool:
    """Whether the method yields a pairwise interaction index."""
    absent, present = _has_ends(method, params)
    return absent and present


# ------------------------------------------------------------------ the decision table
def _sampling(n: int, budget: int, seed: int | None) -> tuple[dict, int, list[str]]:
    """Plan params, distinct coalitions and notes of antithetic permutation sampling within ``budget``.

    One sort of the order sequence gives both the number of pairs and the design size (fast at
    any budget); fewer than 10 pairs give no standard error, which the note says with the budget
    that gives 10.
    """
    sampling = importlib.import_module(f"{__package__}.sampling")
    k, m = sampling._search(n, int(budget), seed)
    if k < 2:
        sampling.n_pairs_for_budget(n, int(budget), seed)    # raises the BudgetError
    notes = []
    if k < sampling._MIN_SE_PAIRS:
        b = sampling._budget_for_se(n, seed)
        tail = (f"a budget of at least {b:,} gives {sampling._MIN_SE_PAIRS} pairs" if b is not None
                else f"no budget gives {sampling._MIN_SE_PAIRS} pairs for n = {n}")
        notes.append(f"only {k} sample pairs: the sampling error cannot be estimated; {tail}")
    return {"n_pairs": k, "seed": seed}, m, notes


def _default_sampling_budget(n: int, base: int, seed: int | None) -> int:
    """Default budget of noisy=True and method="permutation": ``base`` (the cost of H(2,2)), raised so
    that the pair search reaches sampling._DEFAULT_PAIRS pairs, where the reported standard error
    is calibrated (fewer pairs gave up to twice the nominal share of errors beyond t standard errors)."""
    sampling = importlib.import_module(f"{__package__}.sampling")
    b = sampling._budget_for_pairs(n, sampling._DEFAULT_PAIRS, seed)
    if b is None:     # small n: the search stalls (all coalitions drawn) before 30 pairs
        b = sampling._budget_for_se(n, seed)
    return int(base) if b is None else max(int(base), int(b))


class _Choice:
    """Method, params, cost, decision row, reason and the notes the row adds."""

    def __init__(self, method: Method, params: dict, m: int, row: str, reason: str,
                 notes: Sequence[str] = ()):
        self.method, self.params, self.m, self.row, self.reason = method, params, m, row, reason
        self.notes = list(notes)


def _hermite(n: int, a: int, b: int) -> tuple[Method, dict, int]:
    return f"hermite({a},{b})", {"a": a, "b": b}, cost("hermite", n, a, b)


def _rest(n: int, budget: int | None, goal: str, assume_order: int | None, seed: int | None,
          c: dict[str, int | float]) -> _Choice:
    """Rows R7 to R13. The R7 note goes after the wasteful-n and n > 512 notes and
    before the benchmark note."""
    notes: list[str] = []  # the R7 note, if any
    skip_to_r10 = False
    if assume_order is not None:
        k = int(assume_order)
        if k >= n and n <= DEFAULTS["ENUMERATE_MAX_N"] and (budget is None or budget >= c["all"]):
            return _Choice("enumeration", {}, int(c["all"]), "R7",
                           f"assume_order={k}: with {n} features this is every interaction, so all "
                           f"2^{n} = {int(c['all']):,} coalitions are evaluated; {G_ALL}")
        a, b = -(-k // 2), max(k // 2, 1)
        method, params, ch = _hermite(n, a, b)
        fits = budget is None or budget >= ch
        if k <= 4:
            if fits:
                return _Choice(method, params, ch, "R7",
                               f"assume_order={k}: H({a},{b}) is the cheapest shipped rule that is "
                               f"exact for every model of interaction order <= {k}")
            notes.append(f"assume_order={k}: H({a},{b}) needs {ch:,} coalitions, more than the budget "
                         f"{budget:,}; the method was chosen from the budget instead.")
            skip_to_r10 = True
        else:
            if fits and ch < min(c["hybrid"], c["all"]):
                return _Choice(method, params, ch, "R7",
                               f"assume_order={k}: H({a},{b}) is the cheapest shipped rule that is "
                               f"exact for every model of interaction order <= {k}")
            why = (f"more than the budget {budget:,}" if not fits
                   else "not fewer than the hybrid rule or all coalitions")
            notes.append(f"assume_order={k}: H({a},{b}) needs {ch:,} coalitions, {why}; the method was "
                         f"chosen as without assume_order.")
    if not skip_to_r10:
        if goal == "rough":
            b_eff = int(c["21"]) if budget is None else budget
            params, m, s_notes = _sampling(n, b_eff, seed)
            return _Choice("permutation", params, m, "R8",
                           "goal=\"rough\": sampling with a standard error; for about 10% accuracy sampling "
                           "and regression estimators needed as few or fewer evaluations in 54 of the "
                           "authors' 58 benchmark settings (most often antithetic permutation sampling, the sampler used here). Not a guarantee of 10%.",
                           notes + s_notes)
        if n <= _MAX_ARRAY_N and (budget is None or budget >= c["hybrid"]):
            chy = int(c["hybrid"])
            prefix = "no budget given" if budget is None else f"budget {budget:,} covers it"
            r9_notes: list[str] = []
            if n in _WASTEFUL_N:
                n_a = _designs.oa_strength5_rows(n)
                r9_notes.append(f"At n = {n} the library's strength-5 array has {n_a:,} rows, so the hybrid "
                             f"costs {chy:,} coalitions, {chy / c['lb4']:.1f} times the lower bound for "
                             f"order 4. H(2,2) ({int(c['22']):,}) has the same exactness class.")
            r9_notes.extend(notes)
            if not (n <= 16 or n in _BENCHMARK_N):
                r9_notes.append("no benchmark at this number of features")
            return _Choice("hybrid", {"seed": seed}, chy, "R9",
                           f"{prefix}: the hybrid is exact if no group of 5 or more features interacts; in "
                           f"the authors' benchmark (tabular models with 12 to 101 features) its median error at "
                           f"its own budget was lower than that of the best of 13 sampling and regression "
                           f"estimators in all 32 settings outside that class; this is not a bound for this "
                           f"model", r9_notes)
    if (budget is not None and budget >= c["22"]) or (n > _MAX_ARRAY_N and budget is None):
        method, params, m = _hermite(n, 2, 2)
        if n > _MAX_ARRAY_N:
            notes.insert(0, _N_LARGE_NOTE)
            prefix = "no budget given" if budget is None else f"budget {budget:,} covers it"
            reason = (f"{prefix}: no strength-5 array ships for n > 512, so the hybrid rule is not "
                      f"available; H(2,2) ({m:,}) is exact if interaction order <= 4")
        else:
            reason = (f"budget {budget:,} is below the hybrid's {int(c['hybrid']):,} but covers H(2,2) "
                      f"({m:,}), exact if interaction order <= 4")
        return _Choice(method, params, m, "R10", reason, notes)
    assert budget is not None  # budget None is decided at R9 or R10
    if budget >= c["21"]:
        method, params, m = _hermite(n, 2, 1)
        return _Choice(method, params, m, "R11",
                       f"budget {budget:,} is below {int(c['22']):,} (H(2,2)) but covers H(2,1) ({m:,}), "
                       f"exact if interaction order <= 3", notes)
    if budget >= c["perm"]:
        params, m, s_notes = _sampling(n, budget, seed)
        return _Choice("permutation", params, m, "R12",
                       f"budget {budget:,} is below {int(c['21']):,}, the cost of the cheapest rule beyond "
                       f"order 2; antithetic permutation sampling had lower median error than H(1,1) in 11 "
                       f"of 12 black-box benchmark settings", notes + s_notes)
    method, params, m = _hermite(n, 1, 1)
    return _Choice(method, params, m, "R13",
                   f"budget {budget:,} allows only H(1,1) ({m:,}), exact if interaction order <= 2", notes)


def _decide(n: int, B: int, budget: int | None, goal: str, assume_order: int | None, method: str,
            noisy: bool, seed: int | None, max_predictions: int) -> _Choice:
    """Rows R1 to R13 (first match decides)."""
    max_n = DEFAULTS["ENUMERATE_MAX_N"]
    c_all = 2 ** n
    if n == 1:
        return _Choice("trivial", {}, 2, "R1", "one feature: its value is the whole difference")
    if method != "auto":
        name, params = parse_method(method)
        if name == "enumeration" and n > max_n:
            raise ValueError(f"method=\"enumeration\" evaluates all 2^n coalitions and needs n <= {max_n}; "
                             f"here n = {n}")
        if name == "hybrid" and n > _MAX_ARRAY_N:
            raise ValueError("No strength-5 array ships for n > 512, so the hybrid rule is not available; "
                             "use method=\"H(2,2)\"")
        if name == "permutation":
            b_eff = _default_sampling_budget(n, cost("hermite", n, 2, 2), seed) if budget is None else budget
            params, m, s_notes = _sampling(n, b_eff, seed)
        else:
            s_notes = []
            if name == "hybrid":
                params = {"seed": seed}
            m = cost(name, n, params.get("a"), params.get("b"), seed if name == "hybrid" else None)
            if budget is not None and budget < m:
                raise BudgetError(f"budget {budget:,} is too small: {rule_words(name, params, 'short')} needs "
                                  f"{m:,} coalitions for {n} features; pass budget >= {m:,}, or omit "
                                  f"budget to let shapcub choose")
        return _Choice(name, params, m, "R2", f"method={name!r} was requested", s_notes)
    if goal == "exact":
        if n > max_n:
            raise ValueError(f"goal=\"exact\" evaluates all 2^n coalitions and needs n <= {max_n}; here n = {n}")
        if budget is not None and budget < c_all:
            raise BudgetError(f"budget {budget:,} is too small: goal=\"exact\" evaluates all 2^{n} = {c_all:,} "
                              f"coalitions; pass budget >= {c_all:,}, or omit budget")
        return _Choice("enumeration", {}, c_all, "R3",
                       f"goal=\"exact\": all 2^{n} = {c_all:,} coalitions; {G_ALL}")
    if noisy:
        if n <= max_n and budget is not None and budget >= c_all:
            return _Choice("enumeration", {}, c_all, "R4",
                           f"noisy=True: budget {budget:,} covers all 2^{n} = {c_all:,} coalitions, so no "
                           f"rule and no rule check is needed")
        b_eff = _default_sampling_budget(n, cost("hermite", n, 2, 2), seed) if budget is None else budget
        params, m, s_notes = _sampling(n, b_eff, seed)
        return _Choice("permutation", params, m, "R4",
                       "noisy=True: the checks of the rules assume a deterministic output and cannot tell "
                       "noise from interactions; a sampling estimator with a standard error is used", s_notes)
    c: dict[str, int | float] = {
        "11": cost("hermite", n, 1, 1), "21": cost("hermite", n, 2, 1), "22": cost("hermite", n, 2, 2),
        "all": c_all, "perm": cost("permutation", n), "lb4": _theory.lower_bound(n, 4),
        "hybrid": cost("hybrid", n, seed=seed) if n <= _MAX_ARRAY_N else math.inf,
    }
    if budget is not None and budget < c["11"]:
        raise BudgetError(f"budget {budget:,} is too small: every method needs at least {int(c['11']):,} "
                          f"coalitions for {n} features; pass budget >= {int(c['11']):,}, or omit budget "
                          f"to let shapcub choose")
    if n <= max_n:
        unused = _unused_by_r6(n, goal, assume_order, budget)
        if budget is not None and budget >= c_all:
            return _Choice("enumeration", {}, c_all, "R6",
                           f"budget {budget:,} covers all 2^{n} = {c_all:,} coalitions: {G_ALL}", unused)
        if budget is None:
            if c_all * B <= max_predictions:
                return _Choice("enumeration", {}, c_all, "R6",
                               f"all 2^{n} = {c_all:,} coalitions cost {c_all * B:,} predictions, within "
                               f"max_predictions={max_predictions:,}: {G_ALL}", unused)
            alt = _rest(n, budget, goal, assume_order, seed, c)
            if c_all <= alt.m and alt.method != "enumeration":
                return _Choice("enumeration", {}, c_all, "R6",
                               f"all 2^{n} = {c_all:,} coalitions cost no more than "
                               f"{rule_words(alt.method, alt.params, 'plan')} ({alt.m:,}): {G_ALL}", unused)
            return alt
    return _rest(n, budget, goal, assume_order, seed, c)


def _unused_by_r6(n: int, goal: str, assume_order: int | None, budget: int | None) -> list[str]:
    """Notes for the options that R6 overrides: all coalitions are affordable, so goal="rough" and
    assume_order=k (rows R7, R8) are not reached; the note says how to use them anyway."""
    c_all = 2 ** n
    how = (f"pass budget= below {c_all:,} to use it" if budget is None
           else f"pass a budget below {c_all:,} to use it")
    out = []
    if assume_order is not None and assume_order < n:
        out.append(f"assume_order={assume_order} not used: all 2^{n} = {c_all:,} coalitions are affordable and "
                   f"exact for every model; {how}")
    if goal == "rough":
        out.append(f"goal=\"rough\" not used: all 2^{n} = {c_all:,} coalitions are affordable and exact for every "
                   f"model; {how}")
    return out


def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) and not hasattr(value, "__index__"):
        raise TypeError(f"{name} is an int, not {type(value).__name__}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, not {value}")
    return value


def _options(n: int, seed: int | None) -> tuple[PlanOption, ...]:
    """The option table: H(1,1), H(2,1), H(2,2), hybrid, sampling, all coalitions."""
    out = []
    for a, b in ((1, 1), (2, 1), (2, 2)):
        out.append(PlanOption(f"hermite({a},{b})", cost("hermite", n, a, b),
                              f"exact when no group of {a + b + 1} or more interacts"))
    out.append(PlanOption("hybrid", cost("hybrid", n, seed=seed) if n <= _MAX_ARRAY_N else None,
                          "exact when no group of 5 or more interacts"))
    out.append(PlanOption("permutation", cost("permutation", n) if n >= 4 else None,
                          "random estimate with a standard error"))
    out.append(PlanOption("enumeration", 2 ** n if n <= DEFAULTS["ENUMERATE_MAX_N"] else None, G_ALL))
    return tuple(out)


def choose(n: int, *, background_rows: int = 1, budget: int | None = None, goal: Goal = "default",
           assume_order: int | None = None, method: str = "auto", noisy: bool = False,
           seed: int | None = None, model=None, max_predictions: int = 1_000_000,
           output_kind: str = "game", n_columns: int | None = None, n_rows: int | None = None,
           bytes_per_row: int | None = None, max_memory: int | str = "256MB",
           max_result_memory: int | str = "512MB", has_pairs: bool = True,
           notes: Sequence[str] = ()) -> Plan:
    """Decision table, plus the data-set cost when n_rows is given; notes are prepended.

    The returned plan's ``n_evaluations`` is the exact number of distinct coalitions the method
    evaluates per row; its ``guarantee`` is the values' guarantee (``_common.guarantee_for``).
    """
    n = _check_int("n", n, 1)
    B = _check_int("background_rows", background_rows, 1)
    if budget is not None:
        budget = _check_int("budget", budget, 0)
    if goal not in _GOALS:
        raise ValueError(f"goal must be one of 'default', 'rough', 'exact', not {goal!r}")
    if assume_order is not None:
        assume_order = _check_int("assume_order", assume_order, 1)
    if not isinstance(method, str):
        raise TypeError(f"method is a string such as 'auto', 'hybrid' or 'H(2,1)', not {type(method).__name__}")
    method = "auto" if method.strip().lower() == "auto" else method
    if method != "auto":
        parse_method(method)  # unknown names fail before any other row is tried
    choice = _decide(n, B, budget, goal, assume_order, method, bool(noisy), seed, int(max_predictions))

    params = dict(choice.params)
    all_notes = list(notes)
    fields: dict[str, Any] = {}
    if n_rows is not None:
        n_rows = _check_int("n_rows", n_rows, 1)
        absent, _ = _has_ends(choice.method, params)
        pairs = bool(has_pairs) and _method_pairs(choice.method, params)
        calls, k, nbytes, tier = data_set_cost(choice.m, n, B, n_rows, bytes_per_row, max_memory,
                                               max_result_memory, pairs, has_split=absent,
                                               has_se=choice.method == "permutation")
        if k is not None:
            params["max_memory"] = str(max_memory)
        fields = dict(n_model_calls=calls, coalitions_per_call=k, result_bytes=nbytes, pair_storage=tier)
        total = n_rows * choice.m * B
        if choice.row == "R6" and budget is None and n_rows >= 2 and n <= _MAX_ARRAY_N:
            # R6 compares one row's cost with max_predictions; for a data set the cliff (a smaller
            # background switching to all coalitions) can multiply the cost of the run: say so
            chy = cost("hybrid", n, seed=seed)
            if choice.m >= _R6_DATA_SET_FACTOR * chy:
                all_notes.append(f"all coalitions cost {choice.m / chy:.0f} times the hybrid rule here ({total:,} "
                                 f"against {n_rows * chy * B:,} predictions for {n_rows:,} rows); the hybrid is "
                                 f"exact if interaction order <= 4: pass method=\"hybrid\" to use it")
        if total > 10 ** 8:
            all_notes.append(f"explaining {n_rows:,} rows costs {total:,} predictions; cost is proportional "
                             f"to the background rows (max_background) and to the coalitions (budget=)")
    all_notes.extend(choice.notes)
    if model is not None:
        masking = importlib.import_module(f"{__package__}.masking")
        if masking.is_tree_model(model):
            all_notes.append(_TREE_NOTE)
    if output_kind == "probability" and (choice.method == "hybrid" or choice.method.startswith("hermite(")):
        all_notes.append(_CLASSIFIER_NOTE)
    if B == 1:
        all_notes.append(_REPEAT_NOTE)

    return Plan(n=n, background_rows=B, method=choice.method, params=params, n_evaluations=int(choice.m),
                n_predictions=int(choice.m) * B, guarantee=guarantee_for(choice.method, params),
                row=choice.row, reason=choice.reason, notes=tuple(all_notes), options=_options(n, seed),
                lower_bound_order4=_theory.lower_bound(n, 4), budget=budget, goal=goal,
                assume_order=assume_order, noisy=bool(noisy), output_kind=output_kind,
                n_columns=n_columns, n_rows=n_rows, **fields)


def _with_repeat_check(plan: Plan, game: bool | None) -> Plan:
    """The plan with the repeatability-check note of a game (``game=True``), of one background row
    (``False``), or without one (``None``: nothing is evaluated twice, e.g. a table game)."""
    notes = [s for s in plan.notes if s not in (_REPEAT_NOTE, _REPEAT_NOTE_GAME)]
    if game is not None:
        notes.append(_REPEAT_NOTE_GAME if game else _REPEAT_NOTE)
    return dataclasses.replace(plan, notes=tuple(notes))


def _repeat_predictions(plan: Plan) -> int:
    """Predictions per explained row spent on the repeatability check: one more evaluation of the
    full coalition (B predictions) when the plan carries a repeatability note (one background row, a
    game, or the separate call of the image and text front ends), else 0."""
    from .evaluation import REPEAT_NOTE_SEPARATE
    notes = (_REPEAT_NOTE, _REPEAT_NOTE_GAME, REPEAT_NOTE_SEPARATE)
    return int(plan.background_rows) if any(s in notes for s in plan.notes) else 0


def _repeat_words(k: int) -> str:
    """'+{k} prediction(s) for the repeatability check' (cost lines of the plan and the echoes)."""
    return f"+{k:,} prediction{'' if k == 1 else 's'} for the repeatability check"


# ------------------------------------------------------------------ plan text
def _field(label: str, items: str | Sequence[str]) -> str:
    """One labelled field; each item starts a new line, wrapped at 92 columns with a 16-column indent."""
    items = [items] if isinstance(items, str) else list(items)
    lines = []
    for j, item in enumerate(items):
        first = f"  {label:<14}" if j == 0 else _INDENT
        lines.append(textwrap.fill(item, width=_WIDTH, initial_indent=first, subsequent_indent=_INDENT,
                                   break_long_words=False))
    return "\n".join(lines)


def _rows(B: int) -> str:
    return f"{B:,} background row" + ("" if B == 1 else "s")


def _has_se(plan: Plan) -> bool:
    """Whether a sampling plan has enough pairs for a standard error (10 or more)."""
    sampling = importlib.import_module(f"{__package__}.sampling")
    return int(plan.params.get("n_pairs", 0)) >= sampling._MIN_SE_PAIRS


def _exact_when_text(plan: Plan) -> str:
    if plan.method in ("enumeration", "trivial"):
        return "always (up to rounding)"
    if plan.method == "permutation":
        tail = ("with an estimated standard error" if _has_se(plan)
                else "too few pairs to estimate its standard error")
        return ("a random estimate, exact if no group of 3 or more features interacts (whatever the seed); "
                f"otherwise no error bound; {tail}")
    k = class_order(plan.method, plan.params)
    return (f"{exact_when(k)} (for example tree models of depth <= {k} on their raw output or margin); "
            f"otherwise approximate, with no error bound")


def _also_gives(plan: Plan) -> str:
    if plan.method == "trivial":
        return "nothing more: with one feature there are no pairs"
    absent, present = _has_ends(plan.method, plan.params)
    if plan.pair_storage == "none":
        absent = present = False
    base = "each feature's effect alone and in full context"
    ends = {(True, True): "absent and present", (True, False): "absent", (False, True): "present"}.get(
        (absent, present))
    exact_part = base if ends is None else f"{base}, the pair values with all other features {ends}"
    if plan.method == "enumeration":
        tail = ", and the pairwise interaction indices" if absent and present else ""
        return f"{exact_part}{tail} ({G_ALL})"
    parts = [f"{exact_part} ({G_ALL})"]
    if absent and present:
        parts.append("pairwise interaction indices (exact if interaction order <= 3)")
    if plan.method == "permutation" and _has_se(plan):
        parts.append("an estimated standard error")
    parts.append("checks that can only warn")
    return "; ".join(parts)


def _option_words(opt: PlanOption) -> str:
    if opt.name == "permutation":
        return "sampling"
    params = parse_method(opt.name)[1] if opt.name.startswith("hermite(") else {}
    return rule_words(opt.name, params, "plan")


def _alternatives(plan: Plan) -> list[str]:
    opts = {o.name: o for o in plan.options}
    chosen = plan.method
    picks: list[PlanOption] = []
    enum = opts.get("enumeration")
    if enum is not None and enum.n_evaluations is not None and chosen != "enumeration":
        picks.append(enum)
    hyb = opts.get("hybrid")
    if hyb is not None and hyb.n_evaluations is not None and chosen != "hybrid":
        picks.append(hyb)
    else:
        cheaper = [o for o in plan.options if o.name.startswith("hermite(") and o.name != chosen
                   and o.n_evaluations is not None and o.n_evaluations < plan.n_evaluations]
        if cheaper:
            picks.append(min(cheaper, key=lambda o: o.n_evaluations))
    perm = opts.get("permutation")
    if perm is not None and perm.n_evaluations is not None and chosen != "permutation":
        picks.append(perm)
    if chosen == "trivial":
        return []
    out = []
    for o in picks:
        m = int(o.n_evaluations)
        amount = f"from {m:,}" if o.name == "permutation" else f"{m:,}"
        out.append(f"{_option_words(o)}: {amount} ({m * plan.background_rows:,} predictions); "
                   f"{o.guarantee_short}")
    return out


def plan_text(plan: Plan) -> str:
    """Plain-language plan (no model call has been made when it is shown)."""
    B = plan.background_rows
    from .evaluation import REPEAT_NOTE_SEPARATE
    r = _repeat_predictions(plan)
    rep = (f", {_repeat_words(r)}" + (" in a separate call" if REPEAT_NOTE_SEPARATE in plan.notes else "")
           if r else "")
    media = REPEAT_NOTE_SEPARATE in plan.notes          # the plan of an image or text explanation
    players = (f"{plan.n} players ({plan.n_columns} columns)"
               if plan.n_columns is not None and plan.n_columns != plan.n
               else f"{plan.n} {'player' if media else 'feature'}" + ("" if plan.n == 1 else "s"))
    also = _also_gives(plan)
    if media:
        also = also.replace("features", "players").replace("feature", "player")
    lines = [f"shapcub plan · {players} · " + ("one input" if media and B == 1 else
                                               f"background of {B:,} row" + ("" if B == 1 else "s")),
             _field("method", rule_words(plan.method, plan.params, "plan")),
             _field("why", plan.reason),
             _field("cost", f"{plan.n_evaluations:,} coalitions × {_rows(B)} = {plan.n_predictions:,} "
                            f"predictions{rep} (no model call yet)"),
             _field("exact when", _exact_when_text(plan)),
             _field("also gives", also)]
    alts = _alternatives(plan)
    if alts:
        lines.append(_field("alternatives", alts))
    if plan.n_rows is not None:
        total = plan.n_rows * plan.n_evaluations * B
        line = (f"{plan.n_rows:,} rows × {plan.n_evaluations:,} coalitions × {_rows(B)} = {total:,} "
                f"predictions")
        if r:
            line += f", {_repeat_words(plan.n_rows * r)}" + ("," if plan.n_model_calls is not None else "")
        if plan.n_model_calls is not None:
            mm = plan.params.get("max_memory")
            within = "" if mm is None else f" within max_memory={mm}"
            line += (f" in {plan.n_model_calls:,} model call" + ("" if plan.n_model_calls == 1 else "s")
                     + f" ({plan.coalitions_per_call:,} coalitions per call{within})")
        lines.append(_field("data set", line))
        if plan.result_bytes is not None and plan.pair_storage is not None:
            lines.append(_field("results", f"{fmt_bytes(plan.result_bytes)} ({_TIER_WORDS[plan.pair_storage]})"))
    if plan.notes:
        lines.append(_field("notes", list(plan.notes)))
    lines.append(_field("terms", ("coalition = the input with some players removed by the explanation's removal"
                                  if media else "coalition = the instance with some features replaced by "
                                  "background values") + "; details and the full option table: plan.details()"))
    return "\n".join(lines)


def plan_details(plan: Plan) -> str:
    """plan_text plus the option table, the lower bound for order 4 and the benchmark scope of R9."""
    B = plan.background_rows
    n = plan.n
    head = f"  {'option':<10}{'coalitions':>12}{'predictions':>14}   guarantee"
    rows = [f"option table (coalitions per row; predictions with {_rows(B)}; * = chosen)", head]
    for o in plan.options:
        if o.name == "enumeration":
            label, name = G_ALL, f"all 2^{n}"
        elif o.name == "permutation":
            label, name = guarantee_for("permutation", {}).label, "sampling"
        else:
            params = {} if o.name == "hybrid" else parse_method(o.name)[1]
            label, name = guarantee_for(o.name, params).label, rule_words(o.name, params, "short")
        if o.n_evaluations is None:
            why = "not offered for n > 20" if o.name == "enumeration" else (
                "no strength-5 array ships for n > 512" if o.name == "hybrid" else "needs n >= 4")
            m_txt, p_txt, label = "–", "–", why
        else:
            pre = ">= " if o.name == "permutation" else ""
            m_txt = f"{pre}{o.n_evaluations:,}"
            p_txt = f"{pre}{o.n_evaluations * B:,}"
        mark = "*" if o.name == plan.method else " "
        rows.append(f"{mark} {name:<10}{m_txt:>12}{p_txt:>14}   {label}")
    lb = (f"lower bound {plan.lower_bound_order4:,} coalitions: no method that sees the model only through "
          f"coalition values is exact for every model of order <= 4 with fewer; the bound is not known to "
          f"be attained")
    scope = ("benchmark scope of the hybrid rule: tabular models with 12 to 101 features, features replaced "
             "independently (marginal imputation) only; in all 32 settings outside its exactness class its "
             "median error at its own budget was lower than that of the best of 13 sampling and regression "
             "estimators; this describes those models and is not a bound for this one")
    wrap = dict(width=_WIDTH, subsequent_indent="  ", break_long_words=False)
    return "\n".join([plan_text(plan), "", *rows, "", textwrap.fill(lb, **wrap), textwrap.fill(scope, **wrap)])
