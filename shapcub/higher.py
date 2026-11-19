"""Triples and higher orders, for every explanation, tabular included.

Definitions (v the explained output on a coalition, T a group of k players, N all players):

* third (k-th) difference with the others absent: ``absent(T) = sum over S in T of (-1)**(k-|S|) v(S)``,
  which equals the Harsanyi dividend m(T);
* the same with the others present: ``present(T) = sum over S in T of (-1)**(k-|S|) v(S + N - T)``,
  which equals the sum of m(U) over every U containing T;
* the Shapley interaction index (Grabisch and Roubens 1999):
  ``I(T) = sum over S in N - T of |S|! (n-|S|-k)! / (n-k+1)! * Delta_T v(S)``
  ``= sum over U containing T of m(U) / (|U| - k + 1)``.

``absent`` and ``present`` need the 2**k coalitions of T and their complements and are exact for every
model; they are computed here by inclusion and exclusion over the stored outputs (math.fsum, in the
fixed order of ``subsets``). ``index`` needs every coalition; it is read from the fast Moebius and
superset-sum transforms of ``interactions.py`` on the full table (exact for every model, up to rounding).

A rule that does not evaluate the coalitions of size 3 and n - 3 (every rule but all coalitions) leaves
two values per triple missing. They are evaluated here when the game is still attached (``Explanation._game``
or ``media.game``) and appended to ``Explanation._extra_coalitions`` / ``_extra_raw``, so that they are
counted in the echo and the notes and saved with the explanation; otherwise a ValueError says what to
do. Nothing else here calls the game. numpy only (pandas for the table when installed).
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Sequence

import numpy as np

from ._common import G_ALL, feature_index
from ._types import Explanation, Triple

__all__ = ["subsets", "triple", "interactions", "group_coalitions", "attached_game", "has_all_coalitions",
           "exact_group_tables"]

_NOISY = "not repeatable: no guarantee"          # explanation._G_NOISY (the demoted label)
_TABLE_MAX_N = 20                                 # DEFAULTS["ENUMERATE_MAX_N"]
_CANDIDATES_PER_ROW = 4                           # at most 4 * top candidate triples with a rule


# ------------------------------------------------------------------ coalitions of a group
def subsets(k: int) -> list[tuple[int, ...]]:
    """The subsets of range(k) by size, then lexicographically: (), (0,), (1,), ..., (0, 1, ..., k-1)."""
    return [s for r in range(k + 1) for s in itertools.combinations(range(k), r)]


def group_coalitions(n: int, group: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """(coalitions (2 * 2**k, n) bool, signs (2**k,)) of a group: its 2**k subsets with the others absent,
    then the same with the others present; ``signs`` are (-1)**(k - |S|) in the order of ``subsets``."""
    group = list(group)
    k = len(group)
    subs = subsets(k)
    C = np.zeros((2 * len(subs), n), dtype=bool)
    outside = np.ones(n, dtype=bool)
    outside[group] = False
    for r, s in enumerate(subs):
        C[r, [group[t] for t in s]] = True
        C[len(subs) + r] = outside
        C[len(subs) + r, [group[t] for t in s]] = True
    signs = np.array([(-1.0) ** (k - len(s)) for s in subs])
    return C, signs


def _diff(values: np.ndarray, signs: np.ndarray) -> float:
    """sum of signs * values, correctly rounded (math.fsum) in a fixed order."""
    return float(math.fsum(float(s) * float(v) for s, v in zip(signs, values)))


# ------------------------------------------------------------------ the stored table
def attached_game(expl: Explanation) -> Callable[[np.ndarray], np.ndarray] | None:
    """The game kept with the explanation (explain_game(keep_game=True), or media.game), else None."""
    game = getattr(expl, "_game", None)
    if game is None and getattr(expl, "media", None) is not None:
        game = expl.media.game
    return game


def _table(expl: Explanation) -> tuple[np.ndarray, np.ndarray]:
    if expl._coalitions is None or expl._raw_table is None:
        raise ValueError("triples and higher orders need the coalition table, which is not kept for rows of a "
                         "data set; explain the row on its own")
    C, v = np.asarray(expl._coalitions, dtype=bool), np.asarray(expl._raw_table, dtype=np.float64)
    if expl._extra_coalitions is not None and len(expl._extra_coalitions):
        C = np.concatenate([C, np.asarray(expl._extra_coalitions, dtype=bool)])
        v = np.concatenate([v, np.asarray(expl._extra_raw, dtype=np.float64)])
    return C, v


def _keys(C: np.ndarray) -> list[bytes]:
    return [bytes(r) for r in np.packbits(np.asarray(C, dtype=bool), axis=1)]


def _lookup(expl: Explanation) -> dict[bytes, float]:
    """Coalition (packed bytes) -> stored output; cached on the explanation by the table's length."""
    C, v = _table(expl)
    cache = expl.__dict__.get("_higher_lookup")
    if cache is not None and cache[0] == len(v):
        return cache[1]
    d = dict(zip(_keys(C), v.tolist()))
    expl.__dict__["_higher_lookup"] = (len(v), d)
    return d


def has_all_coalitions(expl: Explanation) -> bool:
    """True when all 2**n coalitions were evaluated (n <= 20), so the interaction indices exist."""
    n = len(expl.feature_names)
    if expl._coalitions is None or n > _TABLE_MAX_N:
        return False
    return len(_lookup(expl)) == 1 << n


def exact_group_tables(expl: Explanation, order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """From the full table: (dividends m, superset sums of m, superset sums of m / (|U| - order + 1)),
    each (2**n,) by bitmask (bit i <-> player i), so that for a group with bitmask t: absent = m[t],
    present = sums[t], index = z[t]. Cached per order. ValueError without all coalitions."""
    from .interactions import _sizes, _superset_sums, moebius
    cache = expl.__dict__.setdefault("_higher_exact", {})
    key = (len(_table(expl)[1]), int(order))
    if key in cache:
        return cache[key]
    if not has_all_coalitions(expl):
        raise ValueError("the interaction index needs all coalitions")
    n = len(expl.feature_names)
    C, v = _table(expl)
    masks = np.asarray(C, dtype=np.int64) @ (np.int64(1) << np.arange(n, dtype=np.int64))
    table = np.empty(1 << n, dtype=np.float64)
    table[masks] = v                    # repeated coalitions (extras) carry the same coalition's value
    m = moebius(table - table[0])
    size = _sizes(n)
    sums = _superset_sums(m, n)
    z = _superset_sums(np.where(size >= order, m / np.maximum(size - order + 1, 1), 0.0), n)
    cache[key] = (m, sums, z)
    return m, sums, z


def _labels(expl: Explanation, with_index: bool) -> dict[str, str]:
    label = _NOISY if expl.guarantees.get("values") == _NOISY else G_ALL
    out = {"absent": label, "present": label}
    if with_index:
        out["index"] = label
    return out


def _missing_error(expl: Explanation, k: int) -> ValueError:
    n = len(expl.feature_names)
    return ValueError(
        f"method {expl.method} did not evaluate the coalitions of size {k} and n-{k} = {n - k} that this "
        f"group of {k} needs, and no game is attached to evaluate them now; explain again with all "
        "coalitions (method='enumeration', or a max_predictions of at least 2**n), or keep the game "
        "(explain_game(..., keep_game=True); image and text explanations keep it for the session)")


def _evaluate(expl: Explanation, coalitions: np.ndarray, k: int) -> int:
    """Evaluate the distinct coalitions that are not stored yet with the attached game, in one call, and
    append them to the explanation; returns how many were evaluated."""
    have = _lookup(expl)
    C = np.asarray(coalitions, dtype=bool)
    keys = _keys(C)
    seen: set[bytes] = set()
    rows = []
    for r, key in enumerate(keys):
        if key not in have and key not in seen:
            seen.add(key)
            rows.append(r)
    if not rows:
        return 0
    game = attached_game(expl)
    if game is None:
        raise _missing_error(expl, k)
    new = C[rows]
    before = getattr(game, "n_model_calls", None)
    out = np.asarray(game(new.copy()), dtype=np.float64)
    after = getattr(game, "n_model_calls", None)
    # the model calls made now are part of the explanation's cost (a RenderedGame or an image game counts
    # its model's calls; any other game is one call)
    calls = after - before if isinstance(before, int) and isinstance(after, int) else 1
    if getattr(expl, "n_model_calls", None) is not None:
        expl.n_model_calls = int(expl.n_model_calls) + int(calls)
    if out.ndim == 2 and out.shape[1] == 1:
        out = out[:, 0]
    if out.shape != (len(new),):
        raise ValueError(f"the attached game returned shape {np.shape(out)} for {len(new)} coalitions; "
                         "it must return one value per coalition")
    if not np.all(np.isfinite(out)):
        raise ValueError("the attached game returned NaN or infinite values")
    if expl._extra_coalitions is None:
        expl._extra_coalitions, expl._extra_raw = new.copy(), out.copy()
    else:
        expl._extra_coalitions = np.concatenate([expl._extra_coalitions, new])
        expl._extra_raw = np.concatenate([expl._extra_raw, out])
    return len(rows)


def _values(expl: Explanation, coalitions: np.ndarray) -> np.ndarray:
    d = _lookup(expl)
    return np.array([d[key] for key in _keys(coalitions)], dtype=np.float64)


# ------------------------------------------------------------------ one triple
def triple(expl: Explanation, i: int | str, j: int | str, k: int | str) -> Triple:
    """Explanation.triple: absent and present by inclusion and exclusion over the 16 coalitions (missing
    ones evaluated with the attached game), index from the full table when it exists."""
    names = list(expl.feature_names)
    n = len(names)
    if n < 3:
        raise ValueError(f"a triple needs at least 3 players; this explanation has {n}")
    idx = [feature_index(p, names) for p in (i, j, k)]
    if len(set(idx)) != 3:
        raise ValueError(f"a triple needs three different players, got {', '.join(names[p] for p in idx)}")
    idx.sort()
    C, signs = group_coalitions(n, idx)
    extra = _evaluate(expl, C, 3)
    out = _values(expl, C)
    absent, present = _diff(out[:8], signs), _diff(out[8:], signs)
    index = None
    if has_all_coalitions(expl):
        _, _, z = exact_group_tables(expl, 3)
        index = float(z[sum(1 << p for p in idx)])
    C.flags.writeable = False
    out.flags.writeable = False
    return Triple(players=(idx[0], idx[1], idx[2]), names=(names[idx[0]], names[idx[1]], names[idx[2]]),
                  absent=absent, present=present, index=index, guarantees=_labels(expl, index is not None),
                  coalitions=C, outputs=out, extra_evaluations=int(extra))


# ------------------------------------------------------------------ the table of the largest groups
def _check_int(name: str, value: Any, minimum: int) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name}={value!r} is not accepted: {name} is an int")
    if value < minimum:
        raise ValueError(f"{name}={value} is not accepted: {name} must be at least {minimum}")
    return int(value)


def _pair_strength(expl: Explanation) -> np.ndarray:
    """(n, n) |pair index|, or the larger of |absent| and |present| when no index is kept."""
    if expl.pair_index is not None:
        return np.abs(np.asarray(expl.pair_index, dtype=np.float64))
    if expl.pair_absent is None or expl.pair_present is None:
        from .explanation import pair_error
        raise pair_error(expl)
    return np.maximum(np.abs(np.asarray(expl.pair_absent, dtype=np.float64)),
                      np.abs(np.asarray(expl.pair_present, dtype=np.float64)))


def _candidates(expl: Explanation, top: int) -> list[tuple[int, int, int]]:
    """Triples formed from the largest pairs: every triple inside the players of the p largest pairs that
    contains one of these pairs, ranked by the summed strength of its three pairs (ties in lexicographic
    order), at most _CANDIDATES_PER_ROW * top. p starts at ``top`` and grows until there are ``top``
    candidates (or every pair is used); with fewer than 3 players the strongest partners are added."""
    n = len(expl.feature_names)
    P = _pair_strength(expl)
    iu, ju = np.triu_indices(n, 1)
    order = np.argsort(-P[iu, ju], kind="stable")
    all_pairs = [(int(iu[o]), int(ju[o])) for o in order]
    cands: list[tuple[int, int, int]] = []
    for p in range(min(top, len(all_pairs)), len(all_pairs) + 1):
        tops = all_pairs[:p]
        players = sorted({q for pair in tops for q in pair})
        if len(players) < 3:
            a, b = tops[0]
            for q in np.argsort(-(P[a] + P[b]), kind="stable"):
                if int(q) not in players:
                    players.append(int(q))
                if len(players) >= 3:
                    break
            players.sort()
        top_set = set(tops)
        cands = [t for t in itertools.combinations(players, 3)
                 if {(t[0], t[1]), (t[0], t[2]), (t[1], t[2])} & top_set]
        if len(cands) >= top:
            break
    score = {t: P[t[0], t[1]] + P[t[0], t[2]] + P[t[1], t[2]] for t in cands}
    cands.sort(key=lambda t: -score[t])                  # stable: ties stay lexicographic
    return cands[:_CANDIDATES_PER_ROW * top]


def _frame(rows: list[dict[str, Any]], labels: dict[str, str], how: str, extra: int):
    try:
        import pandas as pd
    except ImportError:
        for r in rows:
            r["guarantees"] = dict(labels)
        return rows
    df = pd.DataFrame({"players": [r["players"] for r in rows], "absent": [r["absent"] for r in rows],
                       "present": [r["present"] for r in rows],
                       "index": [np.nan if r["index"] is None else r["index"] for r in rows]},
                      index=pd.Index([r["group"] for r in rows]))
    df.attrs["guarantees"] = dict(labels)
    df.attrs["groups"] = how
    df.attrs["extra_evaluations"] = int(extra)
    return df


def interactions(expl: Explanation, order: int = 3, top: int = 10):
    """Explanation.interactions: the ``top`` largest groups of ``order`` players (see its docstring)."""
    order = _check_int("order", order, 2)
    top = _check_int("top", top, 1)
    names = list(expl.feature_names)
    n = len(names)
    if order > n:
        raise ValueError(f"order={order} is not accepted: this explanation has {n} players")
    if expl._coalitions is None:
        _table(expl)                                     # the error for rows of a data set
    full = has_all_coalitions(expl)
    rows: list[dict[str, Any]] = []
    extra = 0
    if full:
        _, _, z = exact_group_tables(expl, order)
        groups = np.array(list(itertools.combinations(range(n), order)), dtype=np.int64).reshape(-1, order)
        masks = (np.int64(1) << groups).sum(axis=1)
        idx = z[masks]
        chosen = np.argsort(-np.abs(idx), kind="stable")[:top]
        for g, val in zip(groups[chosen], idx[chosen]):
            C, signs = group_coalitions(n, g)
            out = _values(expl, C)
            h = len(signs)
            rows.append({"group": " × ".join(names[p] for p in g), "players": tuple(int(p) for p in g),
                         "absent": _diff(out[:h], signs), "present": _diff(out[h:], signs), "index": float(val)})
        how = f"all {math.comb(n, order):,} groups of {order}, ranked by |index|"
        return _frame(rows, _labels(expl, True), how, 0)
    if order == 2:
        if expl.pair_absent is None or expl.pair_present is None:
            from .explanation import pair_error
            raise pair_error(expl)
        P = _pair_strength(expl)
        iu, ju = np.triu_indices(n, 1)
        for o in np.argsort(-P[iu, ju], kind="stable")[:top]:
            a, b = int(iu[o]), int(ju[o])
            rows.append({"group": f"{names[a]} × {names[b]}", "players": (a, b),
                         "absent": float(expl.pair_absent[a, b]), "present": float(expl.pair_present[a, b]),
                         "index": None})
        labels = {"absent": expl.guarantees.get("pair_absent", G_ALL),
                  "present": expl.guarantees.get("pair_present", G_ALL)}
        if expl.pair_index is not None:
            for r in rows:
                r["index"] = float(expl.pair_index[r["players"][0], r["players"][1]])
            labels["index"] = expl.guarantees.get("pair_index", "")
        return _frame(rows, labels, "pairs ranked by |pair index|", 0)
    if order != 3:
        raise ValueError(f"order={order} needs all coalitions (method {expl.method} evaluated "
                         f"{expl.n_evaluations:,} of {2 ** n:,}); with a rule only order 2 and 3 are available")
    cands = _candidates(expl, top)
    allC = np.concatenate([group_coalitions(n, t)[0] for t in cands])
    extra = _evaluate(expl, allC, 3)
    for t in cands:
        C, signs = group_coalitions(n, t)
        out = _values(expl, C)
        rows.append({"group": " × ".join(names[p] for p in t), "players": t,
                     "absent": _diff(out[:8], signs), "present": _diff(out[8:], signs), "index": None})
    rows.sort(key=lambda r: -max(abs(r["absent"]), abs(r["present"])))
    rows = rows[:top]
    how = (f"{len(cands)} candidate triples formed from the {top} largest pairs, ranked by the larger of "
           "|absent| and |present|")
    return _frame(rows, _labels(expl, False), how, extra)
