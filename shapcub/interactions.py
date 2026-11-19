"""Rule dispatch and the quantities read from the coalitions a rule evaluated.

Every quantity is a store lookup; nothing here calls the model. Notation: w(S) = v(S) -
v(empty), a_i = w({i}), c_i = w(N) - w(N minus i), g_ij(0) and g_ij(1) the pair values with all
other players absent or present, A the hybrid's array as a multiset of rows (repeats included).

Guarantees of what is returned: ``alone``, ``full_context``, ``dg0``, ``dg1``,
``pair_absent``, ``pair_present`` and ``delta`` are exact for every model (app:split); the
trapezoid, Simpson and projected pair indices are exact if interaction order <= 3 (prop:pairs,
app:pairoa, app:eff(d)); the projection makes every row sum equal c_i - a_i for every model;
``exact_values`` and ``exact_pairs`` (enumeration) are exact for every model.
"""
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Callable

import numpy as np

from . import designs, rules
from . import sampling as _sampling
from ._common import DEFAULTS, parse_method
from ._types import Quantities

if TYPE_CHECKING:
    from ._types import Plan
    from .evaluation import CoalitionStore
    from .rules import CubatureResult

__all__ = ["array_for", "run_rule", "compute", "end_quantities", "add_array_quantities", "project_rowsums",
           "enumeration", "moebius", "exact_from_table"]

Game = Callable[[np.ndarray], np.ndarray]

PAIR_MID_MAX_N = 256      # array pair midpoints (n^2 per array row) only up to this n
_CHUNK_CELLS = 1 << 21    # rows per chunk = _CHUNK_CELLS // n: fixed, so sums never depend on max_memory


# ------------------------------------------------------------------ array and rules
@lru_cache(maxsize=4)
def array_for(n: int, seed: int | None) -> np.ndarray:
    """LRU-cached designs.assign_columns(n, None, seed): the only source of the hybrid's array (multiset).

    Read-only (N_A, n) bool; repeated rows are kept and every array quantity uses them.
    """
    A = designs.assign_columns(n, None, seed)
    A.flags.writeable = False
    return A


def _trivial(game: Game) -> CubatureResult:
    v = np.asarray(game(np.array([[False], [True]])), dtype=np.float64).reshape(-1)
    if v.shape != (2,):
        raise ValueError(f"the game returned {v.size} values for 2 coalitions")
    phi = np.array([v[1] - v[0]])
    return rules.CubatureResult(values=phi, n_evaluations=2, efficiency_gap=float(phi.sum() - (v[1] - v[0])),
                                rule="trivial", exact_order=1, empty_value=float(v[0]), grand_value=float(v[1]))


def run_rule(plan: Plan, game: Game) -> CubatureResult:
    """Dispatch: hybrid = rules.hybrid(game, n, array=array_for(n, seed), seed=None,
    levels=True, check_array=False); hermite(a,b) = rules.hermite(game, n, a, b, levels=True);
    permutation = sampling.permutation; enumeration = enumeration; trivial (n = 1).

    The values carry the plan's guarantee (G_ORDER(k), G_RANDOM or G_ALL). For the hybrid the
    array seed is recorded in ``params["seed"]`` of the result and of its Simpson level.
    """
    method, n, params = plan.method, plan.n, plan.params
    if method == "trivial":
        if n != 1:
            raise ValueError(f"the trivial method explains one player, not {n}")
        return _trivial(game)
    if method == "hybrid":
        seed = params.get("seed")
        res = rules.hybrid(game, n, array=array_for(n, seed), seed=None, levels=True, check_array=False)
        for r in [res, *(lev for lev in res.levels if lev.rule == "simpson_oa")]:
            r.params["seed"] = seed
        return res
    if method == "enumeration":
        return enumeration(game, n)
    if method == "permutation":
        if "n_pairs" in params:
            return _sampling._estimate(game, n, int(params["n_pairs"]), params.get("seed"))
        return _sampling.permutation(game, n, budget=plan.n_evaluations, seed=params.get("seed"))
    kind, ab = parse_method(method)
    if not kind.startswith("hermite("):
        raise ValueError(f"run_rule cannot run method {method!r}")
    return rules.hermite(game, n, ab["a"], ab["b"], levels=True)


# ------------------------------------------------------------------ store reads
def _pair_rows(n: int, start: int, stop: int, iu: np.ndarray, ju: np.ndarray, complement: bool) -> np.ndarray:
    rows = np.zeros((stop - start, n), dtype=bool)
    k = np.arange(stop - start)
    rows[k, iu[start:stop]] = True
    rows[k, ju[start:stop]] = True
    return ~rows if complement else rows


def _pair_table(store: CoalitionStore, n: int, column: int, complement: bool) -> np.ndarray:
    """(n, n) symmetric, zero diagonal: w({i,j}), or w(N minus {i,j}) with ``complement``; chunked."""
    iu, ju = np.triu_indices(n, 1)
    vals = np.empty(len(iu))
    step = max(1, _CHUNK_CELLS // max(n, 1))
    for s in range(0, len(iu), step):
        e = min(s + step, len(iu))
        vals[s:e] = store.centred(_pair_rows(n, s, e, iu, ju, complement), column)
    out = np.zeros((n, n))
    out[iu, ju] = vals
    out[ju, iu] = vals
    return out


def end_quantities(store: CoalitionStore, n: int, column: int, bottom: int, top: int) -> Quantities:
    """Quantities read from layers <= bottom and >= n - top (exact for every model).

    Always ``delta``, ``alone`` (a) and ``full_context`` (c); with ``bottom >= 2`` also
    ``pair_absent`` and ``dg0``, with ``top >= 2`` also ``pair_present`` and ``dg1``. Layers
    beyond 2 are not read (no quantity needs them).
    """
    if bottom < 1 or top < 1:
        raise ValueError("bottom and top must be >= 1")
    eye = np.eye(n, dtype=bool)
    delta = float(store.centred(np.ones((1, n), dtype=bool), column)[0])
    a = np.asarray(store.centred(eye, column), dtype=np.float64)
    w_minus = np.asarray(store.centred(~eye, column), dtype=np.float64)
    q = Quantities(n=n, delta=delta, alone=a, full_context=delta - w_minus)
    if bottom >= 2:
        # a_i + a_j and w_i + w_j are bracketed: float addition commutes, so g0 and g1 are exactly symmetric
        g0 = _pair_table(store, n, column, complement=False) - (a[:, None] + a[None, :])
        np.fill_diagonal(g0, 0.0)
        q.pair_absent, q.dg0 = g0, g0.sum(axis=1)
    if top >= 2:
        g1 = (_pair_table(store, n, column, complement=True) + delta) - (w_minus[:, None] + w_minus[None, :])
        np.fill_diagonal(g1, 0.0)
        q.pair_present, q.dg1 = g1, g1.sum(axis=1)
    return q


def add_array_quantities(q: Quantities, store: CoalitionStore, A: np.ndarray, column: int) -> None:
    """Add the array midpoints from the multiset of rows A (chunked product).

    ``banzhaf_mid`` m-hat_i = (2/N_A) sum_S chi_i(S) w(S) and ``pair_mid`` g-hat_ij =
    (4/N_A) sum_S chi_i(S) chi_j(S) w(S) over the N_A rows of A, repeats included;
    chunk boundaries depend only on n. No guarantee by themselves (pair_mid = g_ij(1/2) when the
    interaction order is <= 3 and A has strength 5).
    """
    A = np.asarray(A, dtype=bool)
    if A.ndim != 2 or A.shape[1] != q.n:
        raise ValueError(f"the array must have {q.n} columns, got shape {A.shape}")
    N_A, n = A.shape
    w = np.asarray(store.centred(A, column), dtype=np.float64)
    mid = np.zeros(n)
    G = np.zeros((n, n))
    step = max(1, _CHUNK_CELLS // n)
    for s in range(0, N_A, step):
        chi = 2.0 * A[s:s + step] - 1.0
        ws = w[s:s + step]
        mid += chi.T @ ws
        G += chi.T @ (chi * ws[:, None])
    G = (2.0 / N_A) * (G + G.T)  # = (4/N_A) chi^T diag(w) chi, made exactly symmetric
    np.fill_diagonal(G, 0.0)
    q.banzhaf_mid = (2.0 / N_A) * mid
    q.pair_mid = G


def project_rowsums(I_hat: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Least-squares correction to exact row sums (app:eff(d)); requires n >= 3.

    I~_ij = I^_ij + delta_i + delta_j with r_i = target_i - sum_{j != i} I^_ij, r = sum r_i and
    delta_i = (r_i - r / (2(n - 1))) / (n - 2): the smallest change of the pairs that makes every row
    sum equal ``target``; symmetric, zero diagonal; unchanged when the row sums already match.
    """
    I_hat = np.array(I_hat, dtype=np.float64)
    n = I_hat.shape[0]
    if I_hat.shape != (n, n):
        raise ValueError(f"I_hat must be square, got shape {I_hat.shape}")
    if n < 3:
        raise ValueError(f"the row-sum projection needs n >= 3 (n = {n}); for n = 2 the index is c - a")
    np.fill_diagonal(I_hat, 0.0)
    r = np.asarray(target, dtype=np.float64).reshape(n) - I_hat.sum(axis=1)
    d = (r - r.sum() / (2.0 * (n - 1))) / (n - 2)
    out = I_hat + (d[:, None] + d[None, :])  # bracketed: d_i + d_j is commutative, so out stays symmetric
    np.fill_diagonal(out, 0.0)
    return out


def _rule_layers(method: str) -> tuple[int, int]:
    if method in ("hybrid", "enumeration"):
        return 2, 2
    if method == "permutation":
        return 1, 1
    kind, ab = parse_method(method)
    if not kind.startswith("hermite("):
        raise ValueError(f"no quantities for method {method!r}")
    return min(ab["a"], 2), min(ab["b"], 2)


def compute(store: CoalitionStore, plan: Plan, result: CubatureResult, column: int = 0, *,
            interactions: bool = True) -> Quantities:
    """All quantities available for the plan's method, from store lookups only.

    ``pair_index``: enumeration the exact index (exact for every model); n = 2 the row-sum value
    c - a (exact for every model); otherwise the projected Simpson index (hybrid, n <= 256) or the
    projected trapezoid (exact if interaction order <= 3, row sums exact for every model). With
    ``interactions=False`` the pair tables and indices are None; dg0/dg1 are kept for the split.
    Raises MissingCoalitionError if the store lacks a coalition the method needs.
    """
    method, n = plan.method, plan.n
    if result.n_players != n:
        raise ValueError(f"the result has {result.n_players} players, the plan {n}")
    if method == "trivial":
        d = float(store.centred(np.ones((1, 1), dtype=bool), column)[0])
        return Quantities(n=1, delta=d, alone=np.array([d]), full_context=np.array([d]))
    q = end_quantities(store, n, column, *_rule_layers(method))
    if method == "enumeration":
        q.exact_values, q.exact_pairs = exact_from_table(store.centred(_all_coalitions(n), column))
        if interactions:
            q.pair_index, q.pair_index_rule = q.exact_pairs.copy(), "exact"
        else:
            q.pair_absent = q.pair_present = None
        return q
    if not interactions:
        q.pair_absent = q.pair_present = None
        return q
    if q.pair_absent is None or q.pair_present is None or n < 2:
        return q
    q.pair_trapezoid = 0.5 * (q.pair_absent + q.pair_present)
    if method == "hybrid" and n <= PAIR_MID_MAX_N:
        add_array_quantities(q, store, array_for(n, plan.params.get("seed")), column)
        q.pair_simpson = (q.pair_absent + 4.0 * q.pair_mid + q.pair_present) / 6.0
        base, rule = q.pair_simpson, "simpson+projection"
    else:
        base, rule = q.pair_trapezoid, "trapezoid+projection"
    target = q.full_context - q.alone
    if n == 2:  # one pair: its index is c - a for every model (row-sum identity)
        q.pair_index = np.array([[0.0, target[0]], [target[0], 0.0]])
        q.pair_index_rule = "row-sum"
    else:
        q.pair_index, q.pair_index_rule = project_rowsums(base, target), rule
    return q


# ------------------------------------------------------------------ enumeration and exact values
def _all_coalitions(n: int) -> np.ndarray:
    """(2^n, n) bool; row k is the coalition with bitmask k (bit i <-> player i)."""
    idx = np.arange(1 << n, dtype=np.uint32)
    out = np.empty((1 << n, n), dtype=bool)
    for i in range(n):
        out[:, i] = (idx >> np.uint32(i)) & np.uint32(1)
    return out


def _n_from_table(table: np.ndarray) -> int:
    n = int(len(table)).bit_length() - 1
    if len(table) != 1 << n or n < 1:
        raise ValueError(f"a table has 2^n entries with n >= 1, got {len(table)}")
    return n


def _sizes(n: int) -> np.ndarray:
    idx = np.arange(1 << n, dtype=np.uint32)
    s = np.zeros(1 << n, dtype=np.int64)
    for i in range(n):
        s += (idx >> np.uint32(i)) & np.uint32(1)
    return s


def _superset_sums(u: np.ndarray, n: int) -> np.ndarray:
    """Z(S) = sum over T containing S of u(T), by bitmask (in place on a copy; O(n 2^n))."""
    z = np.array(u, dtype=np.float64)
    for i in range(n):
        v = z.reshape(-1, 2, 1 << i)
        v[:, 0, :] += v[:, 1, :]
    return z


def moebius(table: np.ndarray) -> np.ndarray:
    """Fast Moebius transform of a table indexed by coalition bitmask.

    Returns the Harsanyi dividends m(T) by bitmask (m(empty) = v(empty)); O(n 2^n).
    """
    m = np.array(table, dtype=np.float64).reshape(-1)
    n = _n_from_table(m)
    for i in range(n):
        v = m.reshape(-1, 2, 1 << i)
        v[:, 1, :] -= v[:, 0, :]
    return m


def exact_from_table(table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Shapley values and pairwise interaction indices from a full table.

    phi_i = sum_{T containing i} m(T)/|T| and I_ij = sum_{T containing i, j} m(T)/(|T| - 1)
    (exact for every model, up to rounding); I is (n, n) symmetric with zero diagonal. The table
    is centred at v(empty) first.
    """
    t = np.asarray(table, dtype=np.float64).reshape(-1)
    n = _n_from_table(t)
    m = moebius(t - t[0])
    size = _sizes(n)
    z1 = _superset_sums(np.where(size > 0, m / np.maximum(size, 1), 0.0), n)
    z2 = _superset_sums(np.where(size >= 2, m / np.maximum(size - 1, 1), 0.0), n)
    bits = 1 << np.arange(n)
    phi = z1[bits]
    pairs = z2[bits[:, None] | bits[None, :]]
    np.fill_diagonal(pairs, 0.0)
    return phi, pairs


def enumeration(game: Game, n: int) -> CubatureResult:
    """Exact values from all 2^n coalitions (n <= 20).

    One game call on the 2^n coalitions in bitmask order; values exact for every model (up to
    rounding); ``exact_order = n``.
    """
    max_n = int(DEFAULTS["ENUMERATE_MAX_N"])
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    if n > max_n:
        raise ValueError(f"enumeration evaluates all 2^n coalitions and needs n <= {max_n} (n = {n})")
    n = int(n)
    v = np.asarray(game(_all_coalitions(n)), dtype=np.float64).reshape(-1)
    if v.shape != (1 << n,):
        raise ValueError(f"the game returned {v.size} values for {1 << n} coalitions")
    phi, _ = exact_from_table(v)
    v0, vN = float(v[0]), float(v[-1])
    return rules.CubatureResult(values=phi, n_evaluations=1 << n, efficiency_gap=float(phi.sum() - (vN - v0)),
                                rule="enumeration", exact_order=n, empty_value=v0, grand_value=vN)
