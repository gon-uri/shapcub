"""Factories of single-row results for the tests (test helper).

``make_quantities`` builds ``_types.Quantities`` and ``make_explanation`` builds
``_types.Explanation`` directly, without the library's higher modules: the values (and the
hybrid's nested levels) come from the existing ``rules.*`` run on the game, the array from
``designs.assign_columns``, every other field by brute force from the 2^n table (``tests/_truth``).
Enumeration and permutation have no function in ``rules``: enumeration values are the exact
values of the evaluated table, permutation values come from the antithetic estimator
written out here. The plan is a literal ``Plan``; the store is the duck-typed ``FactoryStore``.

The diagnostics record follows the library (statistics from raw values, round-off floors,
fired bits). With ``verdict=None`` the verdict is a stand-in built from the record: status,
headline and remedy and one ``Check`` per fired D-check with its sentence; notes
(I1..I6) are not built. Tests of the verdict itself use ``diagnostics``.
"""
from __future__ import annotations

import dataclasses
from math import log, sqrt
from typing import Any, Callable, Sequence

import numpy as np

import shapcub
from shapcub import designs, rules, theory
from shapcub._common import (G_ALL, G_ORDER, MissingCoalitionError, OutputWords, class_order, fmt_int,
                             fmt_pct, fmt_sig, guarantee_for, output_words, parse_method, rule_words)
from shapcub._types import (CHECK_BITS, DIAGNOSTICS_DTYPE, Check, Explanation, Floors, Plan, Quantities,
                            Verdict, to_dict)

import _truth

PERMUTATION_PAIRS = 10  # pairs of orders (pi, reversed pi) of the factory's permutation estimator
U64 = 2.0 ** -53       # unit round-off of float64

Game = Callable[[np.ndarray], np.ndarray]


# ------------------------------------------------------------------ methods
def normalise_method(method: str) -> tuple[str, dict[str, Any]]:
    """('hybrid', {}), ('hermite(2,1)', {'a': 2, 'b': 1}), ...; 'trivial' accepted (n = 1)."""
    if method == "trivial":
        return "trivial", {}
    return parse_method(method)


def method_params(method: str, seed: int | None) -> dict[str, Any]:
    """Plan params of a normalised method (seed of the array or of the permutations)."""
    _, params = normalise_method(method)
    if method == "hybrid":
        return {"seed": seed}
    if method == "permutation":
        return {"n_pairs": PERMUTATION_PAIRS, "seed": seed}
    return dict(params)


def array_for(n: int, seed: int | None) -> np.ndarray:
    """The hybrid's array: designs.assign_columns(n, None, seed) (a multiset)."""
    return designs.assign_columns(n, None, seed)


def _ab(method: str) -> tuple[int, int] | None:
    if method.startswith("hermite("):
        _, p = parse_method(method)
        return int(p["a"]), int(p["b"])
    return None


def _has_dg0(method: str) -> bool:
    ab = _ab(method)
    return method in ("enumeration", "hybrid") or (ab is not None and ab[0] >= 2)


def _has_dg1(method: str) -> bool:
    ab = _ab(method)
    return method in ("enumeration", "hybrid") or (ab is not None and ab[1] >= 2)


def _is_rule(method: str) -> bool:
    return method == "hybrid" or method.startswith("hermite(")


# ------------------------------------------------------------------ store
class FactoryStore:
    """Duck-typed CoalitionStore: the distinct coalitions a method evaluated (empty and full
    included), raw values (m, 1), v_empty, v_grand, call counts; lookups raise
    MissingCoalitionError for coalitions that were not evaluated."""

    def __init__(self, coalitions: np.ndarray, raw: np.ndarray, *, background_rows: int = 1,
                 output_dtype: np.dtype = np.dtype("float64")) -> None:
        self.n = int(coalitions.shape[1])
        self.n_outputs = 1
        self._coalitions = np.asarray(coalitions, dtype=bool)
        self.raw = np.asarray(raw, dtype=np.float64).reshape(-1, 1)
        keys = _truth.bitmask(self._coalitions)
        self._order = np.argsort(keys, kind="stable")
        self._keys = keys[self._order]
        self.v_empty = self.raw[self.index(np.zeros((1, self.n), bool))[0]].copy()
        self.v_grand = self.raw[self.index(np.ones((1, self.n), bool))[0]].copy()
        self.output_dtype = np.dtype(output_dtype)
        self.max_abs_raw = np.abs(self.raw).max(axis=0)
        self.grand_spread = None
        self.n_model_calls = 1
        self.n_predictions = len(self.raw) * int(background_rows)

    def coalitions(self) -> np.ndarray:
        """(m, n) bool copy of the evaluated coalitions."""
        return self._coalitions.copy()

    def index(self, coalitions: np.ndarray) -> np.ndarray:
        """Row ids of coalitions; MissingCoalitionError if one was not evaluated."""
        k = _truth.bitmask(coalitions)
        pos = np.minimum(np.searchsorted(self._keys, k), len(self._keys) - 1)
        if not np.all(self._keys[pos] == k):
            raise MissingCoalitionError("a coalition was requested that was not evaluated")
        return self._order[pos]

    def centred(self, coalitions: np.ndarray, column: int = 0) -> np.ndarray:
        """w(S) = v(S) - v(empty) for each row given."""
        return self.raw[self.index(coalitions), column] - self.v_empty[column]

    def replay(self, column: int = 0) -> Game:
        """Centred game served from the store."""
        return lambda c: self.centred(np.atleast_2d(np.asarray(c, dtype=bool)), column)


class _Recorder:
    """Game wrapper keeping each distinct coalition (first occurrence) and the value returned."""

    def __init__(self, game: Game, n: int) -> None:
        self.game, self.n = game, n
        self.rows: list[np.ndarray] = []
        self.vals: list[np.ndarray] = []
        self.seen: set[int] = set()

    def __call__(self, coalitions: np.ndarray) -> np.ndarray:
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        v = np.asarray(self.game(c), dtype=np.float64).reshape(-1)
        keys = _truth.bitmask(c)
        _, first = np.unique(keys, return_index=True)
        new = [i for i in np.sort(first) if int(keys[i]) not in self.seen]
        self.seen.update(int(keys[i]) for i in new)
        if new:
            self.rows.append(c[new])
            self.vals.append(v[new])
        return v

    def store(self, background_rows: int) -> FactoryStore:
        ends = np.array([np.zeros(self.n, bool), np.ones(self.n, bool)])
        self(ends)  # empty and full coalitions are always in the store
        return FactoryStore(np.concatenate(self.rows), np.concatenate(self.vals), background_rows=background_rows)


def _permutation(rec: _Recorder, n: int, n_pairs: int, seed: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Antithetic permutation estimate and its heuristic standard error."""
    rng = np.random.default_rng(0 if seed is None else seed)
    perms = []
    for _ in range(n_pairs):
        p = rng.permutation(n)
        perms += [p, p[::-1]]
    perms = np.array(perms)                                         # (2k, n)
    bits = np.int64(1) << perms.astype(np.int64)
    prefix = np.concatenate([np.zeros((len(perms), 1), np.int64), np.cumsum(bits, axis=1)], axis=1)
    eye = np.eye(n, dtype=bool)
    d11 = np.concatenate([np.zeros((1, n), bool), eye, ~eye, np.ones((1, n), bool)])
    design_keys = np.unique(np.concatenate([_truth.bitmask(d11), prefix.ravel()]))
    design = ((design_keys[:, None] >> np.arange(n)) & 1).astype(bool)
    v = rec(design)
    lookup = dict(zip(design_keys.tolist(), v.tolist()))
    vals = np.vectorize(lookup.__getitem__, otypes=[float])(prefix)  # (2k, n+1)
    marg = np.zeros((len(perms), n))
    np.put_along_axis(marg, perms, np.diff(vals, axis=1), axis=1)
    per_pair = marg.reshape(n_pairs, 2, n).mean(axis=1)
    return marg.mean(axis=0), per_pair.std(axis=0, ddof=1) / sqrt(n_pairs)


def run_method(game: Game, n: int, method: str, *, seed: int | None = 0, background_rows: int = 1
               ) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray | None, FactoryStore]:
    """(raw values, levels, standard error, store) of a method run once on the game."""
    method, _ = normalise_method(method)
    rec = _Recorder(game, n)
    levels: dict[str, np.ndarray] = {}
    se = None
    if method == "hybrid":
        res = rules.hybrid(rec, n, array=array_for(n, seed), seed=None, levels=True, check_array=False)
        raw = res.values
        levels = {lev.rule: lev.values for lev in res.levels}
    elif method.startswith("hermite("):
        a, b = _ab(method)
        raw = rules.hermite(rec, n, a, b).values
    elif method == "enumeration":
        raw = _truth.shapley(rec(_truth.coalition_matrix(n)))
    elif method == "permutation":
        raw, se = _permutation(rec, n, PERMUTATION_PAIRS, seed)
    elif method == "trivial":
        if n != 1:
            raise ValueError("the trivial method has n = 1")
        v = rec(np.array([[False], [True]]))
        raw = np.array([v[1] - v[0]])
    else:
        raise ValueError(f"unknown method {method!r}")
    return np.asarray(raw, dtype=np.float64), levels, se, rec.store(background_rows)


# ------------------------------------------------------------------ quantities
def quantities_from_table(table: np.ndarray, method: str, *, seed: int | None = 0,
                          interactions: bool = True) -> Quantities:
    """Quantities available for a method, by brute force from the table."""
    method, _ = normalise_method(method)
    n = _truth.n_players(table)
    e = _truth.end_parts(table)
    if method == "trivial":
        d = np.array([e["delta"]])
        return Quantities(n=1, delta=e["delta"], alone=d, full_context=d.copy())
    q = Quantities(n=n, delta=e["delta"], alone=e["a"], full_context=e["c"])
    if _has_dg0(method):
        q.dg0 = e["d0"]
        q.pair_absent = e["pair_absent"] if interactions else None
    if _has_dg1(method):
        q.dg1 = e["d1"]
        q.pair_present = e["pair_present"] if interactions else None
    if method == "enumeration":
        q.exact_values = _truth.shapley(table)
        q.exact_pairs = _truth.interaction_index(table)
        if interactions:
            q.pair_index, q.pair_index_rule = q.exact_pairs.copy(), "exact"
        return q
    if not (_has_dg0(method) and _has_dg1(method)) or not interactions:
        return q
    target = e["interaction_total"]
    q.pair_trapezoid = _truth.trapezoid_pairs(table)
    if method == "hybrid" and n <= 256:
        A = array_for(n, seed)
        q.pair_mid = _truth.array_pair_midpoint(table, A)
        q.banzhaf_mid = _truth.array_midpoint(table, A)
        q.pair_simpson = _truth.simpson_pairs(table, A)
        base, rule = q.pair_simpson, "simpson+projection"
    else:
        base, rule = q.pair_trapezoid, "trapezoid+projection"
    if n == 2:  # row-sum identity: the one pair index is c - a
        q.pair_index = np.array([[0.0, target[0]], [target[0], 0.0]])
        q.pair_index_rule = "row-sum"
    else:
        q.pair_index, q.pair_index_rule = _truth.project_rowsums(base, target), rule
    return q


def make_quantities(game: Game, n: int, method: str, *, seed: int | None = 0) -> Quantities:
    """Quantities for a game and method, brute force from the 2^n table (_truth)."""
    return quantities_from_table(_truth.table_of(game, n), method, seed=seed)


# ------------------------------------------------------------------ plan, floors, record, verdict
def make_plan(n: int, method: str, *, seed: int | None = 0, background_rows: int = 1, n_evaluations: int,
              output_kind: str = "game", **fields: Any) -> Plan:
    """A literal Plan for a method requested explicitly (decision row R2)."""
    method, _ = normalise_method(method)
    params = method_params(method, seed)
    plan = Plan(n=n, background_rows=background_rows, method=method, params=params,
                n_evaluations=int(n_evaluations), n_predictions=int(n_evaluations) * background_rows,
                guarantee=guarantee_for(method, params), row="R2",
                reason=f"method={method!r} was requested", notes=(), options=(),
                lower_bound_order4=theory.lower_bound(n, 4), budget=None, goal="default",
                assume_order=None, noisy=False, output_kind=output_kind)
    return dataclasses.replace(plan, **fields) if fields else plan


def rule_norm(n: int, method: str, seed: int | None) -> float:
    """||w||: theory.weight_norm of the rule, sqrt(2/k) for permutation, 1 otherwise."""
    if method == "hybrid":
        return theory.weight_norm("hybrid", n, seed=seed)
    ab = _ab(method)
    if ab is not None:
        return theory.weight_norm("hermite", n, a=ab[0], b=ab[1])
    if method == "permutation":
        return sqrt(2.0 / PERMUTATION_PAIRS)
    return 1.0


def make_floors(n: int, method: str, *, seed: int | None, max_abs_raw: float, background_rows: int,
                unit_roundoff: float = U64, kappa: float = 1.0) -> Floors:
    """Round-off floors (NaN for a statistic the method does not compute)."""
    method, _ = normalise_method(method)
    M, B = float(max_abs_raw), int(background_rows)
    sigma = max(kappa * unit_roundoff * M / sqrt(3 * B), 4 * U64 * M)
    L = sqrt(2 * log(2 * n))
    L2 = sqrt(2 * log(n * n)) if n > 1 else 0.0
    G = 6 * sigma * (sqrt(n) * rule_norm(n, method, seed) + 2) * (1 + n / 256)
    R = C = F = float("nan")
    if method == "hybrid":
        R = 6 * sigma * (rule_norm(n, "hybrid", seed) + theory.weight_norm("hermite", n, a=2, b=2)) * L
        F = 6 * sigma * sqrt(2 + 16 / len(array_for(n, seed))) * L2
    if _is_rule(method) and _has_dg0(method) and _has_dg1(method):
        C = 6 * sigma * sqrt((n - 1) + (n - 3) ** 2) * L
    return Floors(G=G, R=R, C=C, F=F, sigma=sigma)


def _argmax_abs(x: np.ndarray) -> tuple[float, int]:
    i = int(np.argmax(np.abs(x)))
    return float(abs(x[i])), i


def make_record(table: np.ndarray, method: str, raw: np.ndarray, floors: Floors, *, seed: int | None = 0,
                standard_error: np.ndarray | None = None) -> np.void:
    """DIAGNOSTICS_DTYPE record: statistics from the raw values and the table,
    the floors, and the fired bits (D0 is never set: the factory explains games)."""
    method, _ = normalise_method(method)
    n = _truth.n_players(table)
    e = _truth.end_parts(table)
    rec = np.zeros(1, dtype=DIAGNOSTICS_DTYPE)[0]
    for name in DIAGNOSTICS_DTYPE.names:
        rec[name] = -1 if DIAGNOSTICS_DTYPE[name].kind == "i" else (0 if name == "fired" else np.nan)
    delta = e["delta"]
    gap = float(raw.sum() - delta)
    s_raw = float(np.abs(raw).sum())
    max_abs = float(np.abs(raw).max())
    rec["gap"], rec["s_raw"], rec["max_abs_value"], rec["delta"] = gap, s_raw, max_abs, delta
    rec["floor_G"], rec["floor_R"], rec["floor_C"], rec["floor_F"] = floors.G, floors.R, floors.C, floors.F
    rule = _is_rule(method)
    if rule and _has_dg0(method) and _has_dg1(method):
        h22 = 0.5 * (e["a"] + e["c"]) + (e["d0"] - e["d1"]) / 12.0
        rec["gap_h22"] = float(h22.sum() - delta)
        C = 0.5 * (e["d0"] + e["d1"]) - (e["c"] - e["a"])
        rec["C"], rec["C_arg"] = _argmax_abs(C)
    if method == "hybrid":
        st = _truth.statistics_with_array(table, array_for(n, seed))
        rec["R"], rec["R_arg"] = _argmax_abs(st["R"])
        iu, ju = np.triu_indices(n, 1)
        f = st["F"][iu, ju]
        if len(f):
            k = int(np.argmax(np.abs(f)))
            rec["F"], rec["F_a"], rec["F_b"] = float(abs(f[k])), int(iu[k]), int(ju[k])
    if rule:
        rec["s_end"] = _truth.s_end(table)
    if standard_error is not None:
        rec["se_max"] = float(np.max(standard_error))
    fired = 0
    d1 = rule and abs(gap) > floors.G
    d2 = method == "hybrid" and 8.0 / 15.0 * rec["R"] > floors.R
    if d1:
        fired |= CHECK_BITS["D1"]
    if d2:
        fired |= CHECK_BITS["D2"]
    if rule and (rec["C"] > floors.C or rec["F"] > floors.F):
        fired |= CHECK_BITS["D3"]
    if (d1 or d2) and abs(delta) > floors.G and rec["s_end"] <= 0.05:
        fired |= CHECK_BITS["D4"]
    if method == "permutation" and max_abs > 0 and rec["se_max"] / max_abs > 0.10:
        fired |= CHECK_BITS["D5"]
    if d1 and abs(gap) / max(abs(delta), s_raw) >= 0.5:
        fired |= CHECK_BITS["D6"]
    rec["fired"] = fired
    return rec


_CLASSIFIER = ("Probabilities add interactions of every order through the link function; "
               "output=\"log_odds\" is often within the class.")


def _sentences(rec: np.void, method: str, params: dict, names: Sequence[str], output_kind: str,
               assume_order: int | None) -> dict[str, tuple[float, float, str, str]]:
    """(statistic, threshold, sentence, source) of each fired D-check, sentences."""
    fired = int(rec["fired"])
    k = class_order(method, params)
    rule = rule_words(method, params, "sentence")
    G, s_raw, mx = float(rec["gap"]), float(rec["s_raw"]), float(rec["max_abs_value"])
    small = mx <= float(rec["floor_G"])
    out: dict[str, tuple[float, float, str, str]] = {}
    if fired & CHECK_BITS["D1"]:
        part = f"gap {fmt_sig(G, 2, signed=True)}" + (f", {fmt_pct(abs(G) / s_raw)} of the sum of their absolute values"
                                                      if s_raw > 0 else "")
        s = ("The values did not add up to the prediction minus the baseline before adjustment "
             f"({part}). A gap above the rounding level assumed for this model ({fmt_sig(rec['floor_G'])}) "
             f"means that groups of {k + 1} or more features interact in the explained output (this model, "
             f"output scale and background), outside the exactness class of {rule}, or that the model "
             "output is not deterministic. The size of the gap is not an error bound.")
        if assume_order is not None:
            s += f" This contradicts assume_order={assume_order}."
        if output_kind == "probability":
            s += " " + _CLASSIFIER
        out["D1"] = (abs(G), float(rec["floor_G"]), s, "thm:beyond(iv)")
    if fired & CHECK_BITS["D2"]:
        d = 8.0 / 15.0 * float(rec["R"])
        pct = "" if small else f", {fmt_pct(d / mx)} of the largest value"
        s = ("Two rules computed from the same model calls disagree: the hybrid rule and H(2,2) differ by "
             f"up to {fmt_sig(d)} ({names[int(rec['R_arg'])]}){pct}. Above the rounding level this means "
             "groups of 5 or more interacting features.")
        out["D2"] = (d, float(rec["floor_R"]), s, "app:diag(b,c)")
    if fired & CHECK_BITS["D3"]:
        parts = []
        c_fired = float(rec["C"]) > float(rec["floor_C"])
        f_fired = float(rec["F"]) > float(rec["floor_F"])
        if c_fired:
            parts.append(f"largest row-sum defect {fmt_sig(rec['C'])}, {names[int(rec['C_arg'])]}")
        if f_fired:
            parts.append(f"largest midpoint defect {fmt_sig(rec['F'])}, "
                         f"{names[int(rec['F_a'])]} × {names[int(rec['F_b'])]}")
        s = (f"The pair checks exceed the rounding level ({'; '.join(parts)}): groups of 4 or more features "
             "interact and the pairwise interaction indices are estimates without guarantee.")
        stat, thr = ((float(rec["C"]), float(rec["floor_C"])) if c_fired
                     else (float(rec["F"]), float(rec["floor_F"])))
        out["D3"] = (stat, thr, s, "app:diag(b,c)")
    if fired & CHECK_BITS["D4"]:
        s = ("The explained output behaves like a threshold: the coalitions with few features present or "
             "absent account for almost none of the change from the baseline "
             f"({fmt_pct(rec['s_end'])}). Rules of this kind can return near-zero values for every feature "
             "in such models; see expl.plot.context() and use "
             + (f"goal=\"exact\" ({2 ** len(names):,} coalitions, exact for every model), or "
                "method=\"permutation\" with a large budget." if len(names) <= 20 else "method=\"permutation\"."))
        out["D4"] = (float(rec["s_end"]), 0.05, s, "thm:beyond(v)")
    if fired & CHECK_BITS["D5"]:
        r = float(rec["se_max"]) / mx
        s = (f"The sampling error is large: the standard error reaches {fmt_pct(r)} of the largest value. "
             "Increase the budget.")
        out["D5"] = (r, 0.10, s, "heuristic")
    if fired & CHECK_BITS["D6"]:
        r = abs(G) / max(abs(float(rec["delta"])), s_raw)
        of = ("of their total absolute size" if s_raw >= abs(float(rec["delta"]))
              else "of the prediction minus the baseline")
        s = (f"Before adjustment the values missed the prediction minus the baseline by {fmt_pct(r)} {of}. "
             f"{rule[0].upper() + rule[1:]} is far outside its exactness class on this "
             "model; treat the values as unreliable and use "
             + ("goal=\"exact\" (exact for every model)." if len(names) <= 20 else
                "a larger budget (hybrid rule) or method=\"permutation\"."))
        out["D6"] = (r, 0.5, s, "heuristic")
    return out


def make_verdict(rec: np.void, method: str, params: dict, names: Sequence[str], *, n: int,
                 background_rows: int, output_kind: str = "game", assume_order: int | None = None) -> Verdict:
    """Stand-in Verdict from a record: status, headline and remedy, fired D-checks only."""
    fired = int(rec["fired"])
    has = {cid: bool(fired & bit) for cid, bit in CHECK_BITS.items()}
    k = class_order(method, params)
    status = "warning" if has["D0"] else "fallback" if has["D4"] else (
        "warning" if any(has[c] for c in ("D1", "D2", "D3", "D5", "D6")) else "no_warning")
    if status == "fallback":
        headline = "WARNING: the explained output behaves like a threshold; the values are unreliable."
    elif has["D1"] or has["D2"] or has["D6"]:
        headline = f"WARNING: interactions of {k + 1} or more features detected; the values are approximate."
    elif has["D3"]:
        headline = ("WARNING: interactions of 4 or more features detected; the pair indices are approximate. "
                    f"No check concerns the values ({G_ORDER(k)}; this is not confirmed).")
    elif has["D5"]:
        headline = "WARNING: large sampling error; increase the budget."
    elif method in ("enumeration", "trivial"):
        headline = (f"No warning: all {fmt_int(2 ** n)} coalitions were evaluated, so the values are exact "
                    "up to rounding.")
    elif method == "permutation":
        headline = (f"Sampling estimate: no error bound; estimated standard error up to {fmt_sig(rec['se_max'])} "
                    f"(from {params['n_pairs']} pairs of orders).")
    else:
        headline = (f"No warning: no check detected interactions outside the exactness class of "
                    f"{rule_words(method, params, 'sentence')} ({G_ORDER(k)}). This does not prove the values exact.")
    remedy = ""
    if _is_rule(method) and (has["D1"] or has["D2"] or has["D4"] or has["D6"]):
        remedy = (f"Remedy: goal=\"exact\" ({fmt_int(2 ** n)} coalitions, {fmt_int(2 ** n * background_rows)} "
                  "predictions; exact for every model)." if n <= 20
                  else "Remedy: cross-check with method=\"permutation\".")
    checks = tuple(Check(id=cid, fired=True, statistic=st, threshold=th, sentence=s, source=src)
                   for cid, (st, th, s, src) in
                   _sentences(rec, method, params, names, output_kind, assume_order).items())
    return Verdict(status=status, headline=headline, remedy=remedy, checks=checks)


# ------------------------------------------------------------------ explanation
def guarantees_of(method: str, params: dict, q: Quantities, *, has_raw_pairs: bool) -> dict[str, str]:
    """Field -> guarantee label for the fields that are present."""
    val = guarantee_for(method, params).label
    pair = G_ALL if method == "enumeration" else G_ORDER(3)
    g = {"prediction": G_ALL, "baseline": G_ALL, "efficiency_gap": G_ALL, "values": val, "raw_values": val,
         "alone": G_ALL, "full_context": G_ALL}
    if q.dg0 is not None:
        g.update(pairs_part=G_ALL, higher_part=val)
    if q.pair_absent is not None:
        g["pair_absent"] = G_ALL
    if q.pair_present is not None:
        g["pair_present"] = G_ALL
    if q.pair_index is not None:
        g["pair_index"] = G_ALL if q.pair_index_rule == "row-sum" else pair
    if has_raw_pairs:
        g["pair_index_raw"] = G_ORDER(3)
    return g


def _feature_names(n: int, names: Sequence[str] | None) -> list[str]:
    if names is None:
        return [f"x{i}" for i in range(n)]
    if len(names) != n:
        raise ValueError(f"{len(names)} names for {n} players")
    return [str(s) for s in names]


def make_explanation(game: Game, n: int, method: str, *, seed: int | None = 0, names: Sequence[str] | None = None,
                     values: np.ndarray | None = None, output_kind: str = "game", verdict: Verdict | None = None,
                     **fields: Any) -> Explanation:
    """Explanation built directly: raw values and levels from rules.* on the game (or
    ``values`` given as the raw rule output), the adjustment, the order split, every other field by brute force from the table. ``fields`` replace Explanation
    fields; ``output_name`` and ``background_rows`` among them also enter the derived fields."""
    method, _ = normalise_method(method)
    params = method_params(method, seed)
    names = _feature_names(n, names)
    background_rows = int(fields.pop("background_rows", 1))
    output_name = str(fields.pop("output_name", "game"))
    table = _truth.table_of(game, n)
    raw, levels, se, store = run_method(game, n, method, seed=seed, background_rows=background_rows)
    if values is not None:
        raw = np.asarray(values, dtype=np.float64).reshape(n)
    q = quantities_from_table(table, method, seed=seed)
    gap = float(raw.sum() - q.delta)
    adjusted = raw - gap / n
    pairs_part = None if q.dg0 is None else 0.5 * q.dg0
    higher = None if pairs_part is None else adjusted - q.alone - pairs_part
    floors = make_floors(n, method, seed=seed, max_abs_raw=float(store.max_abs_raw[0]),
                         background_rows=background_rows)
    record = make_record(table, method, raw, floors, seed=seed, standard_error=se)
    if verdict is None:
        verdict = make_verdict(record, method, params, names, n=n, background_rows=background_rows,
                               output_kind=output_kind)
    m = len(store.raw)
    words: OutputWords = output_words(output_kind, output_name)
    plan = make_plan(n, method, seed=seed, background_rows=background_rows, n_evaluations=m,
                     output_kind=output_kind)
    raw_pairs = {}
    if q.pair_trapezoid is not None:
        raw_pairs["trapezoid"] = q.pair_trapezoid
    if q.pair_simpson is not None:
        raw_pairs["simpson"] = q.pair_simpson
    expl = Explanation(
        feature_names=names, feature_values=np.full(n, None, dtype=object), display_values=None, groups=None,
        output_name=output_name, output_kind=output_kind, output_words=words, model_name="game",
        reference=f"average over {background_rows} background rows", method=method, plan=plan,
        n_evaluations=m, n_predictions=m * background_rows, n_model_calls=store.n_model_calls,
        background_rows=background_rows, prediction=float(store.v_grand[0]), baseline=float(store.v_empty[0]),
        values=adjusted, raw_values=raw, efficiency_gap=gap, roundoff_floor=floors.G, alone=q.alone,
        full_context=q.full_context, pairs_part=pairs_part, higher_part=higher, pair_absent=q.pair_absent,
        pair_present=q.pair_present, pair_index=q.pair_index, pair_index_rule=q.pair_index_rule,
        pair_index_raw=raw_pairs, levels=levels, standard_error=se, diagnostics=record, verdict=verdict,
        guarantees=guarantees_of(method, params, q, has_raw_pairs=bool(raw_pairs)),
        provenance={"shapcub": shapcub.__version__, "numpy": np.__version__, "method": method,
                    "params": params, "n_evaluations": m, "background_rows": background_rows,
                    "background_sha1": None, "output_words": to_dict(words), "adjust": True, "model": "game"},
        _coalitions=store.coalitions(), _raw_table=store.raw[:, 0].copy())
    return dataclasses.replace(expl, **fields) if fields else expl


def make_store(game: Game, n: int, method: str, *, seed: int | None = 0, background_rows: int = 1) -> FactoryStore:
    """The duck-typed store of the coalitions a method evaluates on the game."""
    return run_method(game, n, method, seed=seed, background_rows=background_rows)[3]
