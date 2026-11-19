"""Antithetic permutation sampling.

Permutations are drawn one after the other from ``default_rng(0 if seed is None else seed)``; pair
p is (pi_p, reversed pi_p), so the design of k pairs is contained in the design of k + 1 pairs. The
design is D(1,1) (empty, singletons, complements of singletons, grand coalition) plus every prefix
of every order: at most 2n + 2 + k(2n - 6) distinct coalitions. The estimate is the mean marginal
contribution over the 2k orders: a random estimate, efficient, and equal to the Shapley values when
no group of 3 or more players interacts (each antithetic pair is then exact). Its standard error
(spread of the k per-pair means over sqrt(k)) is a heuristic, not an error bound, and it is reported
only from 10 pairs on (NaN below): with 1 degree of freedom err/se is Cauchy-distributed, and a
player that sits at an end of every order has the same pair mean in every pair (se = 0 exactly,
whatever the error).
"""
from __future__ import annotations

import operator
from math import sqrt
from typing import TYPE_CHECKING, Callable, Iterator

import numpy as np

from ._common import BudgetError

if TYPE_CHECKING:
    from .rules import CubatureResult

__all__ = ["antithetic_design", "n_pairs_for_budget", "permutation"]

Game = Callable[[np.ndarray], np.ndarray]

_CHUNK_CELLS = 1 << 24  # boolean cells per block of prefixes before packing
_MIN_SE_PAIRS = 10      # fewest pairs with a reported standard error (NaN below)
_MIN_PAIRS = 2          # fewest pairs sampling runs with

# Student t 0.975 quantiles for 9..28 degrees of freedom (m = 10..29 pairs); 2.0 from m = 30 on
_T975 = (2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074,
         2.069, 2.064, 2.060, 2.056, 2.052, 2.048)


def _whisker_multiplier(n_pairs: int) -> float:
    """Half-width of a +-interval in standard errors for an estimate from ``n_pairs`` pairs.

    The Student t 0.975 quantile with m - 1 degrees of freedom for m < 30, 2.0 from 30 pairs on,
    NaN below 10 pairs (no standard error is reported there).
    """
    m = int(n_pairs)
    if m < _MIN_SE_PAIRS:
        return float("nan")
    return _T975[m - _MIN_SE_PAIRS] if m < 30 else 2.0


def _as_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None


def _check_n(n: int) -> int:
    n = _as_int(n, "n")
    if n < 1:
        raise ValueError("n must be a positive integer")
    return n


def _orders(n: int, seed: int | None) -> Iterator[np.ndarray]:
    """pi_1, reversed pi_1, pi_2, reversed pi_2, ... (the sequence every function here shares)."""
    rng = np.random.default_rng(0 if seed is None else seed)
    while True:
        p = rng.permutation(n)
        yield p
        yield p[::-1].copy()


def _d11(n: int) -> np.ndarray:
    eye = np.eye(n, dtype=bool)
    return np.concatenate([np.zeros((1, n), bool), eye, ~eye, np.ones((1, n), bool)])


def _packed_prefixes(perms: np.ndarray) -> np.ndarray:
    """Packed prefix coalitions, (len(perms) * (n + 1), ceil(n/8)) uint8, order by order, sizes 0..n."""
    m, n = perms.shape
    rank = np.empty_like(perms)
    np.put_along_axis(rank, perms, np.arange(n)[None, :], axis=1)
    step = max(1, _CHUNK_CELLS // ((n + 1) * n))
    sizes = np.arange(n + 1)[None, :, None]
    blocks = [np.packbits(rank[s:s + step, None, :] < sizes, axis=2).reshape(-1, (n + 7) // 8)
              for s in range(0, m, step)]
    return np.concatenate(blocks) if blocks else np.zeros((0, (n + 7) // 8), np.uint8)


def _unique_rows(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(row ids of the distinct rows in order of first occurrence, inverse into that list)."""
    packed = np.ascontiguousarray(packed)
    keys = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(order), dtype=np.intp)
    rank[order] = np.arange(len(order))
    return first[order], rank[np.asarray(inverse).ravel()]


def _design(n: int, n_pairs: int, seed: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(distinct coalitions, (2k, n) orders, row of each prefix in the design (2k * (n + 1),))."""
    gen = _orders(n, seed)
    perms = np.array([next(gen) for _ in range(2 * n_pairs)], dtype=np.intp).reshape(2 * n_pairs, n)
    head = np.packbits(_d11(n), axis=1)
    packed = np.concatenate([head, _packed_prefixes(perms)])
    first, inverse = _unique_rows(packed)
    design = np.unpackbits(packed[first], axis=1, count=n).astype(bool)
    return design, perms, inverse[len(head):]


def antithetic_design(n: int, n_pairs: int, seed: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Distinct coalitions of D(1,1) plus all prefixes, and the (2k, n) permutations.

    Rows in order of first occurrence (D(1,1) first, then the prefixes order by order); the design
    of k pairs is a leading block of the design of k + 1 pairs.
    """
    n = _check_n(n)
    n_pairs = _as_int(n_pairs, "n_pairs")
    if n_pairs < 1:
        raise ValueError("n_pairs must be a positive integer")
    design, perms, _ = _design(n, n_pairs, seed)
    return design, perms


def _sizes(n: int, n_pairs: int, seed: int | None) -> np.ndarray:
    """Distinct coalitions of the design of k pairs for k = 0..n_pairs (one sort, no Python sets).

    Each coalition is a key; the design of k pairs holds the keys whose first occurrence (D(1,1)
    as pair 0, then pair 1, 2, ...) is at a pair <= k. When n bits of key and the bits of the pair
    number fit in 64, key and pair are one integer and a plain sort finds every first occurrence.
    """
    gen = _orders(n, seed)
    perms = np.array([next(gen) for _ in range(2 * n_pairs)], dtype=np.intp).reshape(2 * n_pairs, n)
    shift = max(1, int(n_pairs).bit_length())
    if n + shift <= 64:
        one = np.uint64(1)
        full = (one << np.uint64(n)) - one if n < 64 else np.uint64(np.iinfo(np.uint64).max)
        single = one << np.arange(n, dtype=np.uint64)
        head = np.concatenate([[np.uint64(0)], single, full ^ single, [full]])
        prefix = np.cumsum(single[perms], axis=1, dtype=np.uint64)          # sizes 1..n of each order
        pair = np.repeat(np.arange(1, n_pairs + 1, dtype=np.uint64), 2 * n)
        sh = np.uint64(shift)
        combined = np.sort(np.concatenate([head << sh, (prefix.ravel() << sh) | pair]))
        key = combined >> sh
        start = np.concatenate([[True], key[1:] != key[:-1]])
        owner = (combined[start] & ((one << sh) - one)).astype(np.intp)
        return np.cumsum(np.bincount(owner, minlength=n_pairs + 1))
    head = np.packbits(_d11(n), axis=1)
    packed = np.ascontiguousarray(np.concatenate([head, _packed_prefixes(perms)]))
    keys = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
    order = np.argsort(keys)                    # any sort: the first occurrence is the group minimum
    sk = keys[order]
    starts = np.flatnonzero(np.concatenate([[True], sk[1:] != sk[:-1]]))
    first = np.sort(np.minimum.reduceat(order, starts))
    ends = len(head) + 2 * (n + 1) * np.arange(n_pairs + 1)
    return np.searchsorted(first, ends, side="left")


def _expected_pairs(n: int, budget: int) -> int:
    """Pairs whose design is expected to reach ``budget`` (orders drawn independently; a guess for
    the size of the block ``_search`` sorts, never a result)."""
    from math import comb, log1p, expm1
    cs = [comb(n, s) for s in range(2, n - 1)]

    def size(k: int) -> float:
        return 2 * n + 2 + sum(-c * expm1(2 * k * log1p(-1.0 / c)) if c > 1 else 1.0 for c in cs)

    lo, hi = 0, 1
    while size(hi) < budget and hi < budget and size(2 * hi) - size(hi) >= 1.0:   # stop once saturated
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if size(mid) < budget else (lo, mid)
    return hi


def _search(n: int, budget: int, seed: int | None) -> tuple[int, int]:
    """(k, size of design k) of the pair search; k = 0 or 1 when even 2 pairs do not fit.

    Pairs are added one at a time (designs are nested); the search stops when the design exceeds
    the budget, when it has not grown for max(n, 10) consecutive pairs, or at k = budget // 2. The
    sizes of every prefix of the order sequence come from one sort of a candidate block of pairs,
    enlarged until the search stops inside it.
    """
    stall = max(n, _MIN_SE_PAIRS)
    cap = max(_MIN_PAIRS, budget // 2) + 1
    K = min(cap, max(_MIN_PAIRS + 1, _expected_pairs(n, budget + 1) * 41 // 40 + stall + 2))
    while True:
        sizes = _sizes(n, K, seed)
        still = 0
        for k1 in range(1, K + 1):
            if sizes[k1] > budget:
                return k1 - 1, int(sizes[k1 - 1])
            still = still + 1 if sizes[k1] == sizes[k1 - 1] else 0
            if k1 >= _MIN_PAIRS and (k1 >= budget // 2 or still >= stall):
                return k1, int(sizes[k1])
        K = 2 * K


def n_pairs_for_budget(n: int, budget: int, seed: int | None) -> int:
    """Largest k >= 2 whose design fits the budget (terminating search); BudgetError otherwise.

    Pairs are added one at a time (designs are nested); the search stops when the design exceeds
    the budget, when it has not grown for max(n, 10) consecutive pairs (extra pairs then cost no
    coalition), or at k = budget // 2.
    """
    n = _check_n(n)
    budget = _as_int(budget, "budget")
    k, _ = _search(n, budget, seed) if budget >= 1 else (0, 0)
    if k < _MIN_PAIRS:
        size2 = len(antithetic_design(n, _MIN_PAIRS, seed)[0])
        raise BudgetError(
            f"budget {budget:,} is below {size2:,}, the smallest number of coalitions sampling can use "
            f"for n = {n} (2 pairs of orders); pass budget >= {size2:,}, or omit budget to let shapcub choose")
    return k


def _budget_for_pairs(n: int, n_pairs: int, seed: int | None) -> int | None:
    """Smallest budget whose pair search gives at least ``n_pairs`` pairs; None if none does."""
    b = max(int(_sizes(n, n_pairs, seed)[-1]), 2 * n_pairs)
    return b if _search(n, b, seed)[0] >= n_pairs else None


def _budget_for_se(n: int, seed: int | None) -> int | None:
    """Smallest budget whose pair search gives 10 pairs (a reported standard error); None if none does."""
    return _budget_for_pairs(n, _MIN_SE_PAIRS, seed)


# pairs that the default budget of noisy=True and method="permutation" reaches at least: over 300 seeds
# (n = 10; logistic, depth-4 trees, products of 3 and 4 features) |error| > t*se occurred for 5.3-11% of
# the features at 10 pairs, 5.6-9.3% at 15, 5.2-7.8% at 20 and 5.0-6.2% from 30
_DEFAULT_PAIRS = 30


def _estimate(game: Game, n: int, n_pairs: int, seed: int | None) -> CubatureResult:
    """The estimator with a given number of pairs (one game call on the distinct design)."""
    from .rules import CubatureResult

    design, perms, where = _design(n, n_pairs, seed)
    v = np.asarray(game(design), dtype=np.float64).reshape(-1)
    if v.shape != (len(design),):
        raise ValueError(f"the game returned {v.size} values for {len(design)} coalitions")
    prefix_values = v[where].reshape(len(perms), n + 1)
    marginal = np.empty((len(perms), n))
    np.put_along_axis(marginal, perms, np.diff(prefix_values, axis=1), axis=1)
    values = marginal.mean(axis=0)
    if n_pairs >= _MIN_SE_PAIRS:   # spread over the k independent pairs (axis 0), over sqrt(k)
        per_pair = marginal.reshape(n_pairs, 2, n).mean(axis=1)
        standard_error = per_pair.std(axis=0, ddof=1) / sqrt(n_pairs)
    else:                          # 1 to 8 degrees of freedom: not estimated
        standard_error = np.full(n, np.nan)
    v0, vN = float(v[where[0]]), float(v[where[n]])
    return CubatureResult(
        values=values,
        n_evaluations=len(design),
        efficiency_gap=float(values.sum() - (vN - v0)),
        rule="permutation",
        exact_order=2,
        empty_value=v0,
        grand_value=vN,
        params={"n_pairs": n_pairs, "seed": seed, "standard_error": standard_error},
    )


def permutation(game: Game, n: int, *, budget: int, seed: int | None = None) -> CubatureResult:
    """Antithetic permutation sampling with a heuristic standard error.

    Returns a random estimate (``G_RANDOM``): efficient, equal to the Shapley values when the
    interaction order is <= 2, otherwise no error bound; ``params["standard_error"]`` is the
    spread of the per-pair means over sqrt(k), a heuristic, and NaN with fewer than 10 pairs.
    Uses ``n_pairs_for_budget`` pairs.
    """
    n = _check_n(n)
    k = n_pairs_for_budget(n, budget, seed)
    return _estimate(game, n, k, seed)
