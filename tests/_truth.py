"""Brute-force ground truth from the table of all 2^n coalition values (test helper).

Tables are indexed by bitmask (bit i <-> player i), as ``games.game_table`` returns them. Every
quantity here is computed from the definitions (Harsanyi dividends by the fast Moebius transform,
or a direct sum over coalitions), independently of ``shapcub.rules`` and of the library modules.
Notation: m(T) dividends, w(S) = v(S) - v(empty), g_i(p) = sum_{T containing i} m(T)
p^(|T|-1) (Owen profile), g_ij(p) = sum_{T containing i, j} m(T) p^(|T|-2), a = g(0), c = g(1),
d0 = g'(0), d1 = g'(1). Exact up to float64 rounding; meant for n <= 20.
"""
from __future__ import annotations

from functools import lru_cache
from math import factorial
from typing import Callable

import numpy as np

from shapcub import games, theory


# ------------------------------------------------------------------ tables and dividends
@lru_cache(maxsize=32)
def _coalitions(n: int) -> np.ndarray:
    c = ((np.arange(1 << n, dtype=np.int64)[:, None] >> np.arange(n)) & 1).astype(bool)
    c.setflags(write=False)
    return c


def coalition_matrix(n: int) -> np.ndarray:
    """(2^n, n) bool: row k is the coalition with bitmask k (read-only, cached)."""
    return _coalitions(n)


def n_players(table: np.ndarray) -> int:
    """n from a table of length 2^n."""
    n = int(len(table)).bit_length() - 1
    if len(table) != 1 << n:
        raise ValueError("table length must be a power of two")
    return n


def sizes(n: int) -> np.ndarray:
    """(2^n,) coalition sizes |T| by bitmask."""
    return coalition_matrix(n).sum(axis=1)


def bitmask(coalitions: np.ndarray) -> np.ndarray:
    """(m,) int64 bitmasks of (m, n) bool coalitions."""
    c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
    return c.astype(np.int64) @ (np.int64(1) << np.arange(c.shape[1], dtype=np.int64))


def table_of(game: Callable[[np.ndarray], np.ndarray], n: int) -> np.ndarray:
    """All 2^n values of a game (float64)."""
    return np.asarray(games.game_table(game, n), dtype=np.float64)


def moebius(table: np.ndarray) -> np.ndarray:
    """Harsanyi dividends m(T) by bitmask (fast Moebius transform; m(empty) = v(empty))."""
    m = np.array(table, dtype=np.float64)
    n = n_players(m)
    for i in range(n):
        v = m.reshape(-1, 2, 1 << i)
        v[:, 1, :] -= v[:, 0, :]
    return m


def layer_sums(table: np.ndarray) -> np.ndarray:
    """S[k-1, i] = sum of the dividends of size k containing i, shape (n, n)."""
    m = moebius(table)
    n = n_players(m)
    C = coalition_matrix(n).astype(np.float64)
    s = sizes(n)
    S = np.zeros((n, n))
    for k in range(1, n + 1):
        sel = s == k
        S[k - 1] = m[sel] @ C[sel]
    return S


def order(table: np.ndarray, tol: float = 1e-12) -> int:
    """Interaction order: largest |T| with |m(T)| > tol * max|m| (0 for a constant game)."""
    m = moebius(table)
    s = sizes(n_players(m))
    m[0] = 0.0
    scale = np.abs(m).max()
    nz = np.abs(m) > tol * scale if scale > 0 else np.zeros_like(m, dtype=bool)
    return int(s[nz].max()) if nz.any() else 0


# ------------------------------------------------------------------ exact values and indices
def shapley(table: np.ndarray) -> np.ndarray:
    """Exact Shapley values phi_i = sum_{T containing i} m(T)/|T| [ALL]."""
    m = moebius(table)
    n = n_players(m)
    s = sizes(n)
    w = np.where(s > 0, m / np.maximum(s, 1), 0.0)
    return coalition_matrix(n).astype(np.float64).T @ w


def interaction_index(table: np.ndarray) -> np.ndarray:
    """Exact pairwise Shapley interaction index I_ij = sum_{T containing i, j} m(T)/(|T|-1);
    (n, n) symmetric, zero diagonal [ALL]."""
    m = moebius(table)
    n = n_players(m)
    s = sizes(n)
    w = np.where(s >= 2, m / np.maximum(s - 1, 1), 0.0)
    C = coalition_matrix(n).astype(np.float64)
    out = C.T @ (C * w[:, None])
    np.fill_diagonal(out, 0.0)
    return out


def g_curve(table: np.ndarray, p: float, derivative: int = 0) -> np.ndarray:
    """(n,) k-th derivative of the Owen profile g_i at p, from the dividend layer sums."""
    S = layer_sums(table)
    n = S.shape[0]
    out = np.zeros(n)
    for s in range(1, n + 1):  # g_i(p) = sum_s S_s p^(s-1)
        e = s - 1 - derivative
        if e < 0:
            continue
        coef = factorial(s - 1) / factorial(e)
        out += coef * S[s - 1] * (p ** e if e > 0 else 1.0)
    return out


def pair_curve(table: np.ndarray, p: float) -> np.ndarray:
    """(n, n) g_ij(p) = sum_{T containing i, j} m(T) p^(|T|-2); zero diagonal."""
    m = moebius(table)
    n = n_players(m)
    s = sizes(n)
    w = np.where(s >= 2, m * np.power(float(p), np.maximum(s - 2, 0)), 0.0)
    C = coalition_matrix(n).astype(np.float64)
    out = C.T @ (C * w[:, None])
    np.fill_diagonal(out, 0.0)
    return out


def end_parts(table: np.ndarray) -> dict[str, np.ndarray | float]:
    """Quantities from dividends: a, c, d0, d1 (n,), pair_absent g_ij(0) and
    pair_present g_ij(1) (n, n), delta, interaction_total = c - a [ALL for every game]."""
    g0 = pair_curve(table, 0.0)
    g1 = pair_curve(table, 1.0)
    a = g_curve(table, 0.0)
    c = g_curve(table, 1.0)
    return {"a": a, "c": c, "d0": g0.sum(axis=1), "d1": g1.sum(axis=1), "pair_absent": g0,
            "pair_present": g1, "delta": float(table[-1] - table[0]), "interaction_total": c - a}


# ------------------------------------------------------------------ array midpoints (direct sums)
def array_midpoint(table: np.ndarray, A: np.ndarray) -> np.ndarray:
    """m-hat_i = (2/N_A) sum over the rows S of the multiset A of chi_i(S) w(S)."""
    A = np.asarray(A, dtype=bool)
    w = table[bitmask(A)] - table[0]
    chi = 2.0 * A - 1.0
    return 2.0 / len(A) * (chi.T @ w)


def array_pair_midpoint(table: np.ndarray, A: np.ndarray) -> np.ndarray:
    """g-hat_ij = (4/N_A) sum_S chi_i(S) chi_j(S) w(S) over the multiset A; zero diagonal."""
    A = np.asarray(A, dtype=bool)
    w = table[bitmask(A)] - table[0]
    chi = 2.0 * A - 1.0
    out = 4.0 / len(A) * (chi.T @ (chi * w[:, None]))
    np.fill_diagonal(out, 0.0)
    return out


# ------------------------------------------------------------------ rules from their formulas
def hermite_values(table: np.ndarray, a: int, b: int) -> np.ndarray:
    """H(a, b) from the derivatives of g at 0 and 1 and theory.hermite_weights."""
    alpha, beta = theory.hermite_weights(a, b)
    out = sum(float(alpha[k]) * g_curve(table, 0.0, k) for k in range(a))
    return out + sum(float(beta[k]) * g_curve(table, 1.0, k) for k in range(b))


def simpson_values(table: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Array Simpson rule (a + c)/6 + 2/3 m-hat."""
    e = end_parts(table)
    return (e["a"] + e["c"]) / 6.0 + 2.0 / 3.0 * array_midpoint(table, A)


def hybrid_values(table: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Hybrid rule 7/30 (a + c) + (d0 - d1)/60 + 8/15 m-hat."""
    e = end_parts(table)
    return 7.0 / 30.0 * (e["a"] + e["c"]) + (e["d0"] - e["d1"]) / 60.0 + 8.0 / 15.0 * array_midpoint(table, A)


# ------------------------------------------------------------------ pair index estimates
def trapezoid_pairs(table: np.ndarray) -> np.ndarray:
    """I-hat^T = (g_ij(0) + g_ij(1))/2."""
    return 0.5 * (pair_curve(table, 0.0) + pair_curve(table, 1.0))


def simpson_pairs(table: np.ndarray, A: np.ndarray) -> np.ndarray:
    """I-hat^S = (g_ij(0) + 4 g-hat_ij + g_ij(1))/6."""
    return (pair_curve(table, 0.0) + 4.0 * array_pair_midpoint(table, A) + pair_curve(table, 1.0)) / 6.0


def project_rowsums(I_hat: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Least change of the upper-triangle entries (minimum norm, numpy lstsq) that makes every
    row sum equal target; symmetric, zero diagonal. Brute-force counterpart of the closed form (n >= 3)."""
    n = I_hat.shape[0]
    iu, ju = np.triu_indices(n, 1)
    M = np.zeros((n, len(iu)))
    M[iu, np.arange(len(iu))] = 1.0
    M[ju, np.arange(len(iu))] = 1.0
    r = np.asarray(target, dtype=np.float64) - I_hat.sum(axis=1)
    x = np.linalg.lstsq(M, r, rcond=None)[0]
    out = np.array(I_hat, dtype=np.float64)
    out[iu, ju] += x
    out[ju, iu] += x
    np.fill_diagonal(out, 0.0)
    return out


def projection_closed_form(I_hat: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The closed form: r_i = target_i - sum_j I_ij, delta_i = (r_i - r/(2(n-1)))/(n-2)."""
    n = I_hat.shape[0]
    r = np.asarray(target, dtype=np.float64) - I_hat.sum(axis=1)
    d = (r - r.sum() / (2.0 * (n - 1))) / (n - 2)
    out = I_hat + d[:, None] + d[None, :]
    np.fill_diagonal(out, 0.0)
    return out


# ------------------------------------------------------------------ diagnostic statistics
def statistics_from_dividends(table: np.ndarray) -> dict[str, np.ndarray]:
    """Statistics with the midpoints replaced by their targets g_i(1/2), g_ij(1/2):
    R, C (n,), F (n, n), A, B (n,), each a sum of dividends times a size-dependent constant."""
    e = end_parts(table)
    a, c, d0, d1 = e["a"], e["c"], e["d0"], e["d1"]
    g0, g1 = e["pair_absent"], e["pair_present"]
    return {"R": g_curve(table, 0.5) - 0.5 * (a + c) - 0.125 * (d0 - d1),
            "C": 0.5 * (d0 + d1) - (c - a),
            "F": pair_curve(table, 0.5) - 0.5 * (g0 + g1),
            "A": c - a - d0, "B": d1 - d0}


def statistics_with_array(table: np.ndarray, A: np.ndarray) -> dict[str, np.ndarray]:
    """R and F with the array midpoints m-hat and g-hat of the multiset A."""
    e = end_parts(table)
    R = array_midpoint(table, A) - 0.5 * (e["a"] + e["c"]) - 0.125 * (e["d0"] - e["d1"])
    F = array_pair_midpoint(table, A) - 0.5 * (e["pair_absent"] + e["pair_present"])
    np.fill_diagonal(F, 0.0)
    return {"R": R, "F": F}


def s_end(table: np.ndarray) -> float:
    """sum_i (|a_i| + |c_i|) / (2 |delta|); inf when delta = 0 and the sum is not."""
    e = end_parts(table)
    num = float(np.sum(np.abs(e["a"]) + np.abs(e["c"])))
    den = 2.0 * abs(e["delta"])
    if den == 0.0:
        return float("inf") if num > 0 else float("nan")
    return num / den
