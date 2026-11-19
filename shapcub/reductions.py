"""Global reductions of an ExplanationSet: zero model calls, numpy only.

Every function here reads the per-row fields of a set and returns means over its rows
(or over ``rows=``, any selector). The guarantee of a reduction is the guarantee of the
fields it reads: means of ``values`` carry the values' label, means of ``alone``, ``pairs_part`` and
of the pair ends carry G_ALL, means of the pair index carry the index's label, and the row sums of
the mean signed pair index equal the mean ``interaction_total`` for every model (G_ALL).

Intervals are percentile bootstrap intervals over rows (G_ROWS): they describe how a summary would
change with another sample of rows from the same population. They are not estimation error of the
values; inside the exactness class there is none, outside it the error is not bounded and is not
included. Intervals are omitted for fewer than 10 rows.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterator

import numpy as np

from ._common import (_REVERSE_MIN_SHARE, DEFAULTS, G_ALL, G_ORDER, G_ROWS, RowSelector, feature_index, fmt_value,
                      optional_import)
from ._types import CHECK_BITS, Average, FeatureColours, Importance, InteractionMatrix

if TYPE_CHECKING:
    from ._types import ExplanationSet, PairStore

MIN_ROWS_FOR_INTERVALS = 10
NO_INTERVAL_FOOTER = "intervals need at least 10 rows"
NUMERIC_KEY = "feature value (low → high within each feature)"
CATEGORICAL_KEY = "feature value (categories)"
GROUP_KEY = "group (no single value)"
_CHUNK = int(DEFAULTS["CHECKPOINT_ROWS"])


# ------------------------------------------------------------------ helpers
def _row_ids(es: "ExplanationSet", rows: RowSelector | None) -> np.ndarray:
    """Positions of the selected rows (row selectors); ValueError when none is selected."""
    N = len(es)
    if rows is None:
        ids = np.arange(N)
    elif isinstance(rows, (bool, np.bool_)) or isinstance(rows, tuple):
        raise TypeError("rows are selected by an int, a slice, a list of ints or a boolean mask")
    elif isinstance(rows, (int, np.integer)):
        if not -N <= int(rows) < N:
            raise IndexError(f"row {int(rows)} is out of range for {N:,} rows")
        ids = np.array([int(rows) % N])
    elif isinstance(rows, slice):
        ids = np.arange(N)[rows]
    else:
        sel = np.asarray(rows)
        if sel.dtype == bool:
            if sel.shape != (N,):
                raise ValueError(f"a boolean row mask needs {N:,} entries, not {sel.size:,}")
            ids = np.flatnonzero(sel)
        elif sel.size == 0:
            ids = np.zeros(0, dtype=np.int64)
        elif np.issubdtype(sel.dtype, np.integer):
            flat = sel.ravel()
            bad = flat[(flat < -N) | (flat >= N)]
            if bad.size:                 # the message of es[i], not numpy's "index 99 is out of bounds"
                raise IndexError(f"row {int(bad[0])} is out of range for {N:,} rows")
            ids = np.arange(N)[flat]
        else:
            raise TypeError("rows are selected by an int, a slice, a list of ints or a boolean mask")
    if len(ids) == 0:
        raise ValueError("no rows selected")
    return ids


def _pairs_of(es: "ExplanationSet", rows: RowSelector | None) -> tuple["PairStore", np.ndarray]:
    """The pair store of the selected rows (its own sums for all rows) and the row positions."""
    ids = _row_ids(es, rows)
    return (es.pairs if rows is None else es.pairs.select(ids)), ids


def _values_label(es: "ExplanationSet") -> str:
    return es.guarantees.get("values", es.plan.guarantee.label)


def _label(es: "ExplanationSet", key: str) -> str:
    """The set's label of ``key`` (G_ALL when the set does not list it), demoted with the set: when any
    label of the set says the output is not repeatable, every derived label says so too."""
    g = es.guarantees
    noisy = next((v for v in g.values() if v.startswith("not repeatable")), None)
    if noisy is not None:
        return noisy
    return g.get(key, G_ALL)


def _pair_label(es: "ExplanationSet") -> str:
    if "pair_index" in es.guarantees:
        return es.guarantees["pair_index"]
    noisy = _label(es, "pair_index")
    if noisy != G_ALL:
        return noisy
    exact = es.plan.method == "enumeration" or es.pairs.rule in ("exact", "row-sum")
    return G_ALL if exact else G_ORDER(3)


def _check_ci(ci: float) -> None:
    if not 0.0 < float(ci) < 1.0:
        raise ValueError(f"ci must lie strictly between 0 and 1, not {ci}")


def bootstrap_counts(n_rows: int, n_boot: int = 1000, ci_seed: int = 0, chunk: int = 100) -> Iterator[np.ndarray]:
    """Chunks of the (n_boot, N) multinomial count matrix; bit-identical to one draw for any chunk.

    Resample b draws N row positions uniformly with replacement from ``default_rng(ci_seed)``; the
    stream is consumed in resample order with one double per position, so the matrix does not depend
    on ``chunk``. Each yielded block is (rows of this chunk, N) int64; every row sums to N.
    """
    if n_rows < 1 or n_boot < 1 or chunk < 1:
        raise ValueError("bootstrap_counts needs n_rows, n_boot and chunk >= 1")
    rng = np.random.default_rng(ci_seed)
    for start in range(0, n_boot, chunk):
        c = min(chunk, n_boot - start)
        pos = np.minimum((rng.random((c, n_rows)) * n_rows).astype(np.int64), n_rows - 1)
        pos += np.arange(c, dtype=np.int64)[:, None] * n_rows
        yield np.bincount(pos.ravel(), minlength=c * n_rows).reshape(c, n_rows)


def _bootstrap_means(x: np.ndarray, n_boot: int, ci_seed: int) -> np.ndarray:
    """(n_boot, k) resampled means of the columns of x (N, k), centred for accuracy (zero spread on
    identical rows)."""
    N = x.shape[0]
    centre = x.mean(axis=0)
    dev = x - centre
    parts = [counts.astype(np.float64) @ dev for counts in bootstrap_counts(N, n_boot, ci_seed, _CHUNK)]
    return centre + np.concatenate(parts, axis=0) / N


def _percentiles(boot: np.ndarray, ci: float) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.quantile(boot, [(1.0 - ci) / 2.0, (1.0 + ci) / 2.0], axis=0)
    return lo, hi


def _order_desc(score: np.ndarray) -> np.ndarray:
    """Positions by score descending, ties by position (stable)."""
    return np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")


# ------------------------------------------------------------------ importance
def importance(es: "ExplanationSet", *, rows: RowSelector | None = None, ci: float | None = 0.95,
               n_boot: int = 1000, ci_seed: int = 0) -> Importance:
    """Reliance R = mean|phi|, mirrored parts A + P + H = R, absolute parts, interval, ties, gap share.

    The parts are signed averages after turning each row's bar so that its value points right; they
    add up to the total, can be negative, and can cancel across rows. The absolute sizes are in
    to_pandas('importance'). Neither describes whether the guarantee holds. Reliance carries the
    values' label; mean_abs_alone and mean_abs_pairs carry G_ALL; ci_low, ci_high and tied_with_next
    are intervals over rows (G_ROWS), present only for at least 10 rows and ci not None. Ties: a
    feature is tied with the next one in importance order when the bootstrap interval of the paired
    difference of their reliance (same resamples) contains 0; overlapping intervals are not the
    criterion. gap_share = mean_r |G_r| / n (G_ALL).
    """
    ids = _row_ids(es, rows)
    V = np.asarray(es.values, dtype=np.float64)[ids]
    N, n = V.shape
    absV = np.abs(V)
    reliance = absV.mean(axis=0)
    order = _order_desc(reliance)
    sgn = np.sign(V)
    alone = np.asarray(es.alone, dtype=np.float64)[ids]
    mean_abs_alone = np.abs(alone).mean(axis=0)
    A = P = H = mean_abs_pairs = mean_abs_higher = share = None
    if es.pairs_part is not None and es.higher_part is not None:
        p = np.asarray(es.pairs_part, dtype=np.float64)[ids]
        h = np.asarray(es.higher_part, dtype=np.float64)[ids]
        A, P, H = (sgn * alone).mean(axis=0), (sgn * p).mean(axis=0), (sgn * h).mean(axis=0)
        mean_abs_pairs, mean_abs_higher = np.abs(p).mean(axis=0), np.abs(h).mean(axis=0)
        total = mean_abs_alone + mean_abs_pairs + mean_abs_higher
        # NaN when every part is at the rounding level (100 x the largest floor_G of the rows, as the
        # views print 0): a ratio of rounding noise (1.0 for a feature the model ignores) says nothing
        fg = np.asarray(es.roundoff_floor, dtype=np.float64)[ids]
        fg = fg[np.isfinite(fg) & (fg > 0)]
        level = 100.0 * (float(fg.max()) if fg.size else 0.0)
        share = np.divide(mean_abs_higher, total, out=np.full(n, np.nan), where=total > max(level, 0.0))
    ci_low = ci_high = tied = None
    if ci is not None:
        _check_ci(ci)
    if ci is not None and N >= MIN_ROWS_FOR_INTERVALS:
        boot = _bootstrap_means(absV, n_boot, ci_seed)
        ci_low, ci_high = _percentiles(boot, ci)
        tied = np.zeros(n, dtype=bool)
        if n > 1:
            diff = boot[:, order[:-1]] - boot[:, order[1:]]
            d_lo, d_hi = _percentiles(diff, ci)
            tied[order[:-1]] = (d_lo <= 0.0) & (d_hi >= 0.0)
    gap = np.asarray(es.efficiency_gap, dtype=np.float64)[ids]
    vl = _values_label(es)
    labels = {"reliance": vl, "alone": vl, "pairs": vl, "larger_groups": vl, "mean_abs_alone": _label(es, "alone"),
              "mean_abs_pairs": _label(es, "pairs_part"), "mean_abs_larger_groups": vl,
              "abs_share_larger_groups": vl, "ci_low": G_ROWS, "ci_high": G_ROWS, "tied_with_next": G_ROWS,
              "gap_share": _label(es, "efficiency_gap")}
    fields = {"alone": A, "pairs": P, "larger_groups": H, "mean_abs_pairs": mean_abs_pairs,
              "mean_abs_larger_groups": mean_abs_higher, "abs_share_larger_groups": share,
              "ci_low": ci_low, "ci_high": ci_high, "tied_with_next": tied}
    guarantees = {k: v for k, v in labels.items() if k not in fields or fields[k] is not None}
    return Importance(
        feature_names=list(es.feature_names), order=order, reliance=reliance, alone=A, pairs=P,
        larger_groups=H, mean_abs_alone=mean_abs_alone, mean_abs_pairs=mean_abs_pairs,
        mean_abs_larger_groups=mean_abs_higher, abs_share_larger_groups=share, ci_low=ci_low,
        ci_high=ci_high, tied_with_next=tied, gap_share=float(np.abs(gap).mean() / n), n_rows=int(N),
        n_warned=int(np.count_nonzero(es.warned[ids])), guarantees=guarantees)


# ------------------------------------------------------------------ colours
def _rank_percentile(x: np.ndarray) -> np.ndarray:
    """Average-rank percentile in [0, 1] of the finite entries (0.5 for a single one); NaN otherwise."""
    out = np.full(x.shape, np.nan)
    ok = np.isfinite(x)
    m = int(np.count_nonzero(ok))
    if m == 0:
        return out
    v = x[ok]
    srt = np.argsort(v, kind="stable")
    sv = v[srt]
    starts = np.flatnonzero(np.r_[True, sv[1:] != sv[:-1]])
    ends = np.r_[starts[1:], m]
    ranks = np.empty(m)
    ranks[srt] = np.repeat((starts + ends - 1) / 2.0, ends - starts)
    out[ok] = ranks / (m - 1) if m > 1 else 0.5
    return out


def _codes_from_numbers(x: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """(codes, labels) of the distinct values of x in ascending order (labels fmt_value(., 3), values with
    the same label share a code); NaN gets -1."""
    codes = np.full(len(x), -1, dtype=np.int64)
    present = ~np.isnan(x)
    values, inverse = np.unique(x[present], return_inverse=True)
    labels: dict[str, int] = {}
    of_value = np.array([labels.setdefault(fmt_value(v, 3), len(labels)) for v in values], dtype=np.int64)
    codes[present] = of_value[inverse]
    return codes, list(labels)


def feature_colours(es: "ExplanationSet", i: int, *, rows: RowSelector | None = None,
                    max_categories: int = 5) -> FeatureColours:
    """Average-rank percentiles for numeric players; categories ordered by mean phi for categorical.

    Numeric: rank in [0, 1] within the selected rows, NaN for missing. Categorical: the
    ``max_categories`` most frequent categories (ties by code) get codes 0.. in ascending order of
    their mean value; the others -2 (drawn in Tokens.other), missing -1. A numeric player named in
    ``categorical=`` has no stored codes; its distinct values (as displayed) are its categories.
    Group players: kind 'none'. Data only; no guarantee.
    """
    i = feature_index(i, es.feature_names)
    ids = _row_ids(es, rows)
    if bool(es.is_group[i]):
        return FeatureColours(kind="none", rank=None, codes=None, categories=[], n_other=0, key=GROUP_KEY)
    if not bool(es.categorical[i]):
        rank = _rank_percentile(np.asarray(es.data, dtype=np.float64)[ids, i])
        return FeatureColours(kind="numeric", rank=rank, codes=None, categories=[], n_other=0, key=NUMERIC_KEY)
    if max_categories < 0:
        raise ValueError(f"max_categories must be >= 0, not {max_categories}")
    raw = np.asarray(es.codes)[ids, i].astype(np.int64)
    names = es.categories.get(es.feature_names[i])
    if names is None:  # a numeric player named in categorical=: no codes, its values are the categories
        raw, names = _codes_from_numbers(np.asarray(es.data, dtype=np.float64)[ids, i])
    phi = np.asarray(es.values, dtype=np.float64)[ids, i]
    present = raw >= 0
    counts = np.bincount(raw[present], minlength=len(names))
    seen = np.flatnonzero(counts)
    top = seen[np.argsort(-counts[seen], kind="stable")][:max_categories]
    sums = np.bincount(raw[present], weights=phi[present], minlength=len(names))
    means = sums[top] / counts[top]
    coloured = top[np.argsort(means, kind="stable")]
    lookup = np.full(max(len(counts), 1), -2, dtype=np.int64)
    lookup[coloured] = np.arange(len(coloured))
    codes = np.where(present, lookup[np.where(present, raw, 0)], -1)
    return FeatureColours(kind="categorical", rank=None, codes=codes,
                          categories=[str(names[c]) for c in coloured],
                          n_other=int(len(seen) - len(coloured)), key=CATEGORICAL_KEY)


# ------------------------------------------------------------------ pairs
def dependence_partner(es: "ExplanationSet", i: int, *, rows: RowSelector | None = None) -> tuple[int | None, float, str | None]:
    """Colour partner: argmax mean|pair index|, else None.

    With pair indices kept: j = argmax over non-group players j != i of mean_r |I_rij| (ties by
    index), returned with that mean and source 'pair index'. The choice uses the pair index (its
    label, G_ORDER(3) or G_ALL with enumeration). Without a pair index: (None, nan, None);
    there is no pair-ends fallback. A row subset needs per-row
    index tables (ValueError otherwise).
    """
    i = feature_index(i, es.feature_names)
    if es.pairs.tier == "none":
        return None, float("nan"), None
    ps, _ = _pairs_of(es, rows)
    score = ps.mean("abs_index")[i].copy()
    allowed = ~np.asarray(es.is_group, dtype=bool)
    allowed[i] = False
    if not allowed.any():
        return None, float("nan"), None
    score[~allowed] = -np.inf
    j = int(np.argmax(score))
    return j, float(score[j]), "pair index"


def _square(packed: np.ndarray, n: int) -> np.ndarray:
    """(P,) upper-triangle values -> (n, n) float64 symmetric matrix with NaN diagonal."""
    iu, ju = np.triu_indices(n, 1)
    out = np.full((n, n), np.nan)
    out[iu, ju] = packed
    out[ju, iu] = packed
    return out


def interaction_matrix(es: "ExplanationSet", *, rows: RowSelector | None = None, top: int = 10) -> InteractionMatrix:
    """Mean pair quantities over rows; (n, n) symmetric, NaN diagonal.

    mean_abs = mean_r |I_rij| and mean_signed = mean_r I_rij carry the pair index's label; the row
    sums of mean_signed equal mean_r interaction_total_ri for every model (G_ALL). mean_absent and
    mean_present (G_ALL) are None when the ends are not kept for these rows. same_sign = max(#>0,
    #<0) / N. reverses: mean ends differ in sign, both exceed the largest floor_F over rows (the
    largest floor_G when no row has floor_F), and the smaller is at least 10% of the larger. top_pairs: the ``top`` pairs i < j by mean_abs, ties
    in np.triu_indices order. d3_rows: rows in which D3 fired. Any tier for all rows; a row subset
    needs per-row tables (ValueError).
    """
    ps, ids = _pairs_of(es, rows)
    n = len(es.feature_names)
    mean_abs = ps.mean("abs_index")
    mean_signed = ps.mean("index")
    np.fill_diagonal(mean_abs, np.nan)
    np.fill_diagonal(mean_signed, np.nan)
    ends: dict[str, np.ndarray | None] = {}
    for kind in ("absent", "present"):
        try:
            ends[kind] = ps.mean(kind)
        except ValueError:
            ends[kind] = None
        else:
            np.fill_diagonal(ends[kind], np.nan)
    if ps.n_positive is not None and ps.n_negative is not None:
        same_sign = _square(np.maximum(ps.n_positive, ps.n_negative) / len(ids), n)
    elif ps.index is not None:
        t = ps.index
        same_sign = _square(np.maximum(np.count_nonzero(t > 0, axis=0), np.count_nonzero(t < 0, axis=0))
                            / len(ids), n)
    else:
        same_sign = np.full((n, n), np.nan)
    rec = es.diagnostics[ids]
    reverses = None
    g0, g1 = ends["absent"], ends["present"]
    if g0 is not None and g1 is not None:
        floor_F = np.asarray(rec["floor_F"], dtype=np.float64)
        floors = floor_F if np.isfinite(floor_F).any() else np.asarray(rec["floor_G"], dtype=np.float64)
        floor = float(np.nanmax(floors)) if np.isfinite(floors).any() else 0.0
        with np.errstate(invalid="ignore"):
            small, large = np.minimum(np.abs(g0), np.abs(g1)), np.maximum(np.abs(g0), np.abs(g1))
            reverses = (g0 * g1 < 0) & (small > floor) & (small >= _REVERSE_MIN_SHARE * large)
        np.fill_diagonal(reverses, False)
    iu, ju = np.triu_indices(n, 1)
    best = _order_desc(mean_abs[iu, ju])[:max(0, int(top))]
    plabel = _pair_label(es)
    guarantees = {"mean_abs": plabel, "mean_signed": plabel, "mean_signed_row_sums": _label(es, "full_context")}
    if g0 is not None:
        guarantees.update(mean_absent=_label(es, "pair_absent"), mean_present=_label(es, "pair_present"))
    return InteractionMatrix(
        feature_names=list(es.feature_names), mean_abs=mean_abs, mean_signed=mean_signed, mean_absent=g0,
        mean_present=g1, same_sign=same_sign, reverses=reverses,
        top_pairs=[(int(iu[k]), int(ju[k])) for k in best], n_rows=int(len(ids)),
        d3_rows=int(np.count_nonzero(rec["fired"] & CHECK_BITS["D3"])), guarantees=guarantees)


# ------------------------------------------------------------------ averages and groups
def average(es: "ExplanationSet", rows: RowSelector | None = None, label: str | None = None) -> Average:
    """Mean values, baseline and prediction over the selected rows.

    values carry the values' label; baseline and prediction G_ALL. With adjusted values the mean
    values sum to mean prediction - mean baseline. order: |mean value| descending, ties by index.
    label defaults to 'all rows' (rows=None) or 'selected rows'.
    """
    ids = _row_ids(es, rows)
    values = np.asarray(es.values, dtype=np.float64)[ids].mean(axis=0)
    if label is None:
        label = "all rows" if rows is None else "selected rows"
    return Average(values=values, baseline=float(np.asarray(es.baseline, dtype=np.float64)[ids].mean()),
                   prediction=float(np.asarray(es.prediction, dtype=np.float64)[ids].mean()),
                   order=_order_desc(np.abs(values)), n_rows=int(len(ids)), label=str(label))


def group_difference(es: "ExplanationSet", mask: np.ndarray, *, names: tuple[str, str] = ("group A", "group B"),
                     ci: float = 0.95, n_boot: int = 1000, ci_seed: int = 0) -> dict[str, np.ndarray]:
    """mean phi(A) - mean phi(B) per player, with a within-group bootstrap interval (keys diff, ci_low, ci_high).

    A = rows where mask is True, B = the others. diff carries the values' label. The interval (G_ROWS)
    resamples each group within itself (A from ci_seed, B from ci_seed + 1); it is NaN when either
    group has fewer than 10 rows.
    """
    m = np.asarray(mask)
    if m.dtype != bool or m.shape != (len(es),):
        raise ValueError(f"mask must be a boolean array with one entry per row ({len(es):,})")
    if len(names) != 2:
        raise ValueError("names must give the two groups, for example ('group A', 'group B')")
    _check_ci(ci)
    V = np.asarray(es.values, dtype=np.float64)
    a, b = V[m], V[~m]
    if len(a) == 0 or len(b) == 0:
        empty = names[0] if len(a) == 0 else names[1]
        raise ValueError(f"{empty} has no rows")
    diff = a.mean(axis=0) - b.mean(axis=0)
    n = V.shape[1]
    lo = hi = np.full(n, np.nan)
    if min(len(a), len(b)) >= MIN_ROWS_FOR_INTERVALS:
        boot = _bootstrap_means(a, n_boot, ci_seed) - _bootstrap_means(b, n_boot, ci_seed + 1)
        lo, hi = _percentiles(boot, ci)
    return {"diff": diff, "ci_low": lo, "ci_high": hi}


# ------------------------------------------------------------------ frames
_IMPORTANCE_COLUMNS = ("reliance", "alone", "pairs", "larger_groups", "mean_abs_alone", "mean_abs_pairs",
                       "mean_abs_larger_groups", "abs_share_larger_groups", "ci_low", "ci_high", "tied_with_next")


def importance_frame(es: "ExplanationSet", **kw):
    """to_pandas('importance').

    One row per feature in importance order; columns (NaN / <NA> where the method or the
    number of rows gives none); attrs['guarantees'] maps each column to its label, attrs['gap_share']
    holds the gap share. Keywords go to importance().
    """
    pd = optional_import("pandas", "pandas")
    imp = importance(es, **kw)
    o = imp.order
    cols: dict[str, Any] = {}
    for c in _IMPORTANCE_COLUMNS:
        v = getattr(imp, c)
        if c == "tied_with_next":
            cols[c] = pd.array([None] * len(o) if v is None else v[o].tolist(), dtype="boolean")
        else:
            cols[c] = np.full(len(o), np.nan) if v is None else np.asarray(v, dtype=np.float64)[o]
    df = pd.DataFrame(cols, index=pd.Index([imp.feature_names[k] for k in o], name="feature"))
    df.attrs["guarantees"] = {c: imp.guarantees[c] for c in _IMPORTANCE_COLUMNS if c in imp.guarantees}
    df.attrs["gap_share"] = imp.gap_share
    return df


def pairs_frame(es: "ExplanationSet", **kw):
    """to_pandas('pairs').

    One row per pair i < j, index 'a × b', ordered by mean_abs_index descending (ties in
    np.triu_indices order); columns mean_abs_index, mean_index (the index's label), mean_absent,
    mean_present (G_ALL), same_sign. Keywords go to interaction_matrix(). A row subset whose pair
    ends are not kept (tier 'index') raises the ValueError.
    """
    pd = optional_import("pandas", "pandas")
    mat = interaction_matrix(es, **kw)
    if mat.mean_absent is None or mat.mean_present is None:  # the store raises: these rows' ends are not kept
        _pairs_of(es, kw.get("rows"))[0].mean("absent" if mat.mean_absent is None else "present")
    n = len(mat.feature_names)
    iu, ju = np.triu_indices(n, 1)
    o = _order_desc(mat.mean_abs[iu, ju])
    iu, ju = iu[o], ju[o]
    names = mat.feature_names
    df = pd.DataFrame({"mean_abs_index": mat.mean_abs[iu, ju], "mean_index": mat.mean_signed[iu, ju],
                       "mean_absent": mat.mean_absent[iu, ju], "mean_present": mat.mean_present[iu, ju],
                       "same_sign": mat.same_sign[iu, ju]},
                      index=pd.Index([f"{names[a]} × {names[b]}" for a, b in zip(iu, ju)], name="pair"))
    df.attrs["guarantees"] = {"mean_abs_index": mat.guarantees["mean_abs"], "mean_index": mat.guarantees["mean_signed"],
                              "mean_absent": mat.guarantees.get("mean_absent", G_ALL),
                              "mean_present": mat.guarantees.get("mean_present", G_ALL)}
    return df


__all__ = ["bootstrap_counts", "importance", "feature_colours", "dependence_partner", "interaction_matrix",
           "average", "group_difference", "importance_frame", "pairs_frame", "NO_INTERVAL_FOOTER"]
