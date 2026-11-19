"""Tests of shapcub.reductions (15 'reductions').

Sets come from tests/_set_factory.py (canonical and random kinds, every tier) and, for methods other
than the hybrid, from per-row tests/_factory.py explanations copied into a factory set. Every
reduction is compared with a brute-force computation written out here from the per-row fields.
"""
from __future__ import annotations

import dataclasses
import subprocess
import sys

import numpy as np
import pytest

from shapcub import games, reductions as R
from shapcub._common import G_ALL, G_ORDER, G_ROWS, FeatureNameError, wording_violations
from shapcub._types import CHECK_BITS, DIAGNOSTICS_DTYPE, ExplanationSet

import _factory as F
import _set_factory as SF
import _truth as T

N_PLAYERS = SF.N_PLAYERS


def close(a, b, tol=1e-12):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    s = max(float(np.nanmax(np.abs(b), initial=0.0)), 1.0)
    return a.shape == b.shape and bool(np.all((np.abs(a - b) <= tol * s) | (np.isnan(a) & np.isnan(b))))


@pytest.fixture(scope="module")
def canonical() -> tuple[SF.SetRows, ExplanationSet]:
    return SF.set_rows("canonical", 200), SF.make_set("canonical", 200)


@pytest.fixture(scope="module")
def random_set() -> ExplanationSet:
    return SF.make_set("random", 120, tier="full")


@pytest.fixture(scope="module")
def tiers() -> dict[str, ExplanationSet]:
    return {t: SF.make_set("canonical", 40, tier=t, seed=3) for t in ("full", "index", "sums", "none")}


def method_set(method: str, N: int = 24, seed: int = 0) -> ExplanationSet:
    """A factory set whose per-row fields are make_explanation(method) of order-5 games (outside the
    class of every rule, so the larger-groups part is not zero)."""
    base = SF.make_set("canonical", N, tier="none", categorical=False)
    expls = [F.make_explanation(games.random_k_additive(N_PLAYERS, 5, seed=seed + r, n_terms=40), N_PLAYERS,
                                method, seed=0) for r in range(N)]
    stack = lambda f: (None if getattr(expls[0], f) is None  # noqa: E731
                       else np.stack([getattr(e, f) for e in expls]).astype(np.float64))
    scal = lambda f: np.array([getattr(e, f) for e in expls], dtype=np.float64)  # noqa: E731
    return dataclasses.replace(
        base, values=stack("values"), raw_values=stack("raw_values"), alone=stack("alone"),
        full_context=stack("full_context"), pairs_part=stack("pairs_part"), higher_part=stack("higher_part"),
        standard_error=stack("standard_error"), prediction=scal("prediction"), baseline=scal("baseline"),
        efficiency_gap=scal("efficiency_gap"), roundoff_floor=scal("roundoff_floor"),
        diagnostics=np.array([e.diagnostics for e in expls], dtype=DIAGNOSTICS_DTYPE),
        guarantees=dict(expls[0].guarantees), plan=expls[0].plan)


def with_values(es: ExplanationSet, V: np.ndarray, **fields) -> ExplanationSet:
    """es with values V; alone = V, pairs and larger groups 0 unless given."""
    kw = dict(values=V, raw_values=V, alone=V, pairs_part=np.zeros_like(V), higher_part=np.zeros_like(V))
    kw.update(fields)
    return dataclasses.replace(es, **kw)


def brute_interval(x: np.ndarray, n_boot: int, seed: int, ci: float) -> tuple[np.ndarray, np.ndarray]:
    """Percentile interval of column means from one draw of the count matrix, uncentred."""
    C = next(R.bootstrap_counts(len(x), n_boot, seed, chunk=n_boot)).astype(float)
    boot = C @ x / len(x)
    return np.quantile(boot, (1 - ci) / 2, axis=0), np.quantile(boot, (1 + ci) / 2, axis=0)


# ============================================================================ bootstrap_counts
@pytest.mark.parametrize("chunk", [1, 7, 100, 333, 1000, 5000])
def test_bootstrap_counts_chunk_invariant(chunk):
    one = next(R.bootstrap_counts(57, 1000, 3, chunk=1000))
    parts = list(R.bootstrap_counts(57, 1000, 3, chunk=chunk))
    assert all(p.shape[0] <= chunk and p.shape[1] == 57 for p in parts)
    assert np.array_equal(np.concatenate(parts), one)


def test_bootstrap_counts_are_resamples():
    C = np.concatenate(list(R.bootstrap_counts(40, 2000, 0)))
    assert C.shape == (2000, 40) and C.dtype == np.int64
    assert (C.sum(axis=1) == 40).all() and (C >= 0).all()
    assert abs(C.mean() - 1.0) < 1e-12                                     # each row sums to N
    assert abs(C.var() - (1 - 1 / 40)) < 0.05                              # multinomial(N, 1/N) variance
    assert np.array_equal(C, np.concatenate(list(R.bootstrap_counts(40, 2000, 0))))
    assert not np.array_equal(C, np.concatenate(list(R.bootstrap_counts(40, 2000, 1))))
    with pytest.raises(ValueError):
        next(R.bootstrap_counts(0, 10))


# ============================================================================ importance
def test_importance_brute_force(canonical):
    _, es = canonical
    imp = R.importance(es)
    V, a, p, h = es.values, es.alone, es.pairs_part, es.higher_part
    s = np.sign(V)
    assert close(imp.reliance, np.abs(V).mean(0))
    assert close(imp.alone, (s * a).mean(0)) and close(imp.pairs, (s * p).mean(0))
    assert close(imp.larger_groups, (s * h).mean(0))
    assert close(imp.mean_abs_alone, np.abs(a).mean(0)) and close(imp.mean_abs_pairs, np.abs(p).mean(0))
    assert close(imp.mean_abs_larger_groups, np.abs(h).mean(0))
    tot = np.abs(a).mean(0) + np.abs(p).mean(0) + np.abs(h).mean(0)
    assert close(imp.abs_share_larger_groups, np.abs(h).mean(0) / tot)
    assert np.array_equal(imp.order, np.argsort(-np.abs(V).mean(0), kind="stable"))
    assert imp.order[0] == 0                                              # largest beta leads
    assert imp.gap_share == pytest.approx(np.abs(es.efficiency_gap).mean() / N_PLAYERS, abs=1e-15)
    assert imp.n_rows == 200 and imp.n_warned == 0 and imp.feature_names == es.feature_names


def test_importance_canonical_expected(canonical):
    rows, es = canonical
    imp = R.importance(es)
    phi = closed_phi(rows)
    assert close(imp.reliance, np.abs(phi).mean(0), 1e-10)
    additive = [0, 3, 4, 5, 6, 7]                                          # alone = value, no pair part
    assert close(imp.alone[additive], imp.reliance[additive], 1e-10)
    assert close(imp.pairs[additive], 0 * imp.reliance[additive], 1e-10)
    assert np.abs(imp.larger_groups).max() < 1e-10                        # order 2: nothing above pairs
    assert np.abs(imp.mean_abs_pairs[[1, 2]] - 0.5 * np.abs(closed_I12(rows)).mean()).max() < 1e-10


def closed_phi(rows):
    x, z = rows.x, rows.background
    zbar, e12 = z.mean(0), np.mean(z[:, 1] * z[:, 2])
    phi = np.zeros_like(x)
    phi[:, :7] = SF.BETA * (x[:, :7] - zbar[:7])
    x1, x2 = x[:, 1], x[:, 2]
    phi[:, 1] += 0.5 * SF.GAMMA * (x1 * zbar[2] - e12 + x1 * x2 - zbar[1] * x2)
    phi[:, 2] += 0.5 * SF.GAMMA * (zbar[1] * x2 - e12 + x1 * x2 - x1 * zbar[2])
    eff = SF.CATEGORY_EFFECT
    phi[:, 7] = eff[x[:, 7].astype(int)] - eff[z[:, 7].astype(int)].mean()
    return phi


def closed_I12(rows):
    x, z = rows.x, rows.background
    zbar, e12 = z.mean(0), np.mean(z[:, 1] * z[:, 2])
    return SF.GAMMA * (x[:, 1] * x[:, 2] - x[:, 1] * zbar[2] - zbar[1] * x[:, 2] + e12)


@pytest.mark.parametrize("method", ["hybrid", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "enumeration"])
def test_mirrored_parts_add_to_reliance(method):
    es = method_set(method)
    imp = R.importance(es)
    assert np.abs(imp.alone + imp.pairs + imp.larger_groups - imp.reliance).max() <= 1e-12 * max(
        1.0, imp.reliance.max())
    if method != "enumeration":
        assert np.abs(imp.larger_groups).max() > 1e-6                     # outside the class: H is not 0
    assert imp.guarantees["reliance"] == es.guarantees["values"]
    assert imp.guarantees["mean_abs_alone"] == G_ALL == imp.guarantees["mean_abs_pairs"]
    assert imp.guarantees["ci_low"] == G_ROWS == imp.guarantees["tied_with_next"]


@pytest.mark.parametrize("method", ["hermite(1,1)", "hermite(1,2)", "permutation"])
def test_importance_without_split(method):
    es = method_set(method, N=12)
    assert es.pairs_part is None
    imp = R.importance(es)
    assert imp.alone is None and imp.pairs is None and imp.larger_groups is None
    assert imp.mean_abs_pairs is None and imp.abs_share_larger_groups is None
    assert close(imp.reliance, np.abs(es.values).mean(0)) and close(imp.mean_abs_alone, np.abs(es.alone).mean(0))
    assert "alone" not in imp.guarantees and "reliance" in imp.guarantees


def test_parts_equal_absolute_parts_when_signs_agree(canonical):
    _, es = canonical
    rng = np.random.default_rng(5)
    V = rng.standard_normal((200, N_PLAYERS))
    w = rng.dirichlet([1, 1, 1], size=(200, N_PLAYERS))
    es2 = with_values(es, V, alone=V * w[..., 0], pairs_part=V * w[..., 1], higher_part=V * w[..., 2])
    imp = R.importance(es2, ci=None)
    assert close(imp.alone, imp.mean_abs_alone) and close(imp.pairs, imp.mean_abs_pairs)
    assert close(imp.larger_groups, imp.mean_abs_larger_groups)


def test_planted_negative_larger_groups(random_set):
    imp = R.importance(random_set)
    assert imp.larger_groups[0] / imp.reliance[0] < 0 < imp.mean_abs_larger_groups[0]
    assert imp.abs_share_larger_groups[0] > 0
    assert abs(imp.alone[0] + imp.pairs[0] + imp.larger_groups[0] - imp.reliance[0]) < 1e-12


def test_interval_matches_brute_force_and_is_deterministic(canonical):
    _, es = canonical
    imp = R.importance(es, n_boot=500, ci_seed=7, ci=0.9)
    lo, hi = brute_interval(np.abs(es.values), 500, 7, 0.9)
    assert close(imp.ci_low, lo) and close(imp.ci_high, hi)
    assert (imp.ci_low <= imp.reliance).all() and (imp.reliance <= imp.ci_high).all()
    again = R.importance(es, n_boot=500, ci_seed=7, ci=0.9)
    for f in ("ci_low", "ci_high", "tied_with_next", "reliance", "alone"):
        assert np.array_equal(getattr(imp, f), getattr(again, f))
    other = R.importance(es, n_boot=500, ci_seed=8, ci=0.9)
    assert not np.array_equal(imp.ci_low, other.ci_low)


def test_interval_zero_width_on_identical_rows(canonical):
    _, es = canonical
    row = np.array([0.1, 0.7, -0.3, 1 / 3, 0.2, 0.9, -2.2, 1e-3])
    imp = R.importance(with_values(es, np.tile(row, (200, 1))))
    assert np.array_equal(imp.ci_low, imp.ci_high) and close(imp.ci_low, np.abs(row), 1e-15)


def test_no_interval_below_ten_rows_or_without_ci(canonical):
    _, es = canonical
    small = R.importance(es, rows=slice(0, 9))
    assert small.ci_low is None and small.ci_high is None and small.tied_with_next is None
    assert "ci_low" not in small.guarantees and R.NO_INTERVAL_FOOTER == "intervals need at least 10 rows"
    assert R.importance(es, rows=slice(0, 10)).ci_low is not None
    off = R.importance(es, ci=None)
    assert off.ci_low is None and off.tied_with_next is None
    with pytest.raises(ValueError):
        R.importance(es, ci=1.5)


def test_ties_are_paired_differences_not_overlap(canonical):
    _, es = canonical
    rng = np.random.default_rng(11)
    base = np.exp(rng.standard_normal(200) * 1.5)                           # heterogeneous rows
    V = np.zeros((200, N_PLAYERS))
    V[:, 0] = base + 0.02                                                   # always a bit larger
    V[:, 1] = base
    V[:, 2] = base * rng.uniform(0.5, 1.5, 200)                             # same scale, unpaired noise
    V[:, 3:] = 1e-3 * rng.standard_normal((200, 5))
    imp = R.importance(with_values(es, V))
    assert list(imp.order[:2]) == [0, 1]
    overlap = imp.ci_low[0] <= imp.ci_high[1]
    assert overlap and not imp.tied_with_next[0]                            # whiskers overlap, not tied
    # brute force: paired difference of the same resamples
    C = next(R.bootstrap_counts(200, 1000, 0, chunk=1000)).astype(float)
    boot = C @ np.abs(V) / 200
    for k in range(N_PLAYERS - 1):
        i, j = imp.order[k], imp.order[k + 1]
        d = boot[:, i] - boot[:, j]
        lo, hi = np.quantile(d, [0.025, 0.975])
        assert imp.tied_with_next[i] == (lo <= 0 <= hi)
    assert not imp.tied_with_next[imp.order[-1]]


def test_identical_features_are_tied(canonical):
    _, es = canonical
    V = np.random.default_rng(2).standard_normal((200, N_PLAYERS))
    V[:, 4] = V[:, 3]
    V[:, 5] = -V[:, 3]
    imp = R.importance(with_values(es, V))
    pos = {int(p): k for k, p in enumerate(imp.order)}
    chain = sorted((3, 4, 5), key=pos.get)
    assert [pos[c] for c in chain] == list(range(pos[chain[0]], pos[chain[0]] + 3))
    assert imp.tied_with_next[chain[0]] and imp.tied_with_next[chain[1]]


def test_importance_rows_selectors(canonical):
    _, es = canonical
    mask = es.values[:, 0] > 0
    ids = np.flatnonzero(mask)
    for sel in (mask, ids, list(ids)):
        imp = R.importance(es, rows=sel, ci=None)
        assert close(imp.reliance, np.abs(es.values[ids]).mean(0)) and imp.n_rows == len(ids)
    assert R.importance(es, rows=slice(10, 30), ci=None).n_rows == 20
    assert R.importance(es, rows=-1, ci=None).n_rows == 1
    for bad, err in ((True, TypeError), ((0, 1), TypeError), (np.zeros(3, bool), ValueError),
                     ([], ValueError), (np.zeros(200, bool), ValueError), (500, IndexError), (["a"], TypeError)):
        with pytest.raises(err):
            R.importance(es, rows=bad)


def test_importance_counts_warned_rows(canonical):
    _, es = canonical
    rec = es.diagnostics.copy()
    rec["fired"][[3, 8, 9]] = CHECK_BITS["D1"]
    rec["gap"][[3, 8, 9]] = 0.5
    es2 = dataclasses.replace(es, diagnostics=rec, efficiency_gap=np.where(np.isin(np.arange(200), [3, 8, 9]),
                                                                           0.5, es.efficiency_gap))
    imp = R.importance(es2)
    assert imp.n_warned == 3 and R.importance(es2, rows=~es2.warned).n_warned == 0
    assert imp.gap_share == pytest.approx(np.abs(es2.efficiency_gap).mean() / N_PLAYERS, rel=1e-14)


# ============================================================================ feature_colours
def test_numeric_colours_are_average_rank_percentiles(canonical):
    _, es = canonical
    data = es.data.copy()
    data[:5, 0] = np.nan
    data[5:15, 0] = 0.25                                                    # ties
    es2 = dataclasses.replace(es, data=data)
    fc = R.feature_colours(es2, "x0")
    assert fc.kind == "numeric" and fc.codes is None and fc.key == R.NUMERIC_KEY
    x = data[:, 0]
    ok = ~np.isnan(x)
    less = (x[ok][:, None] > x[ok][None, :]).sum(1)
    equal = (x[ok][:, None] == x[ok][None, :]).sum(1)
    expect = (less + (equal - 1) / 2) / (ok.sum() - 1)
    assert np.isnan(fc.rank[:5]).all() and close(fc.rank[ok], expect)
    assert fc.rank[ok].min() >= 0 and fc.rank[ok].max() <= 1
    sub = R.feature_colours(es2, 0, rows=slice(50, 60))
    assert sub.rank.shape == (10,) and sub.rank.min() == 0 and sub.rank.max() == 1


def test_categorical_colours(canonical):
    _, es = canonical
    rng = np.random.default_rng(4)
    cats = [f"category {k}" for k in range(8)]
    codes = es.codes.copy()
    codes[:, 7] = rng.choice(8, size=200, p=[.25, .2, .15, .12, .1, .08, .06, .04]).astype(np.int32)
    codes[:7, 7] = -1                                                      # missing
    V = es.values.copy()
    V[:, 7] = codes[:, 7] * 0.3 - 1 + 0.01 * rng.standard_normal(200)
    es2 = dataclasses.replace(es, codes=codes, values=V, categories={"colour": cats})
    fc = R.feature_colours(es2, "colour")
    assert fc.kind == "categorical" and fc.rank is None
    present = codes[:, 7][codes[:, 7] >= 0]
    freq = np.bincount(present, minlength=8)
    top = sorted(np.flatnonzero(freq), key=lambda c: (-freq[c], c))[:5]
    means = {c: V[codes[:, 7] == c, 7].mean() for c in top}
    expected = sorted(top, key=lambda c: means[c])
    assert fc.categories == [cats[c] for c in expected]
    assert fc.n_other == len(np.flatnonzero(freq)) - 5
    for r in range(200):
        c = codes[r, 7]
        want = -1 if c < 0 else (expected.index(c) if c in expected else -2)
        assert fc.codes[r] == want
    two = R.feature_colours(es2, 7, max_categories=2)
    assert len(two.categories) == 2 and set(two.categories) == {cats[c] for c in top[:2]}
    assert (two.codes == -2).sum() == ((codes[:, 7] >= 0) & ~np.isin(codes[:, 7], top[:2])).sum()


def test_group_colours_and_bad_feature(canonical):
    _, es = canonical
    es2 = dataclasses.replace(es, is_group=np.array([False] * 7 + [True]), categorical=np.zeros(8, bool))
    fc = R.feature_colours(es2, 7)
    assert fc.kind == "none" and fc.key == "group (no single value)" and fc.rank is None and fc.codes is None
    with pytest.raises(FeatureNameError):
        R.feature_colours(es, "x00")


# ============================================================================ dependence_partner
def test_partner_is_argmax_mean_abs_index(canonical):
    _, es = canonical
    assert R.dependence_partner(es, 1)[0] == 2 and R.dependence_partner(es, "x2")[0] == 1
    M = es.pairs.mean("abs_index")
    for i in range(N_PLAYERS):
        j, score, source = R.dependence_partner(es, i)
        row = M[i].copy()
        row[i] = -np.inf
        assert j == int(np.argmax(row)) and score == pytest.approx(row[j], abs=1e-15) and source == "pair index"


def test_partner_skips_groups_and_handles_tiers(canonical, tiers):
    _, es = canonical
    es2 = dataclasses.replace(es, is_group=np.array([False, False, True] + [False] * 5))
    j, _, _ = R.dependence_partner(es2, 1)
    assert j not in (1, 2)
    assert R.dependence_partner(tiers["none"], 1) == (None, pytest.approx(float("nan"), nan_ok=True), None)
    assert R.dependence_partner(tiers["sums"], 1)[0] == 2                  # all rows: any tier
    assert R.dependence_partner(tiers["index"], 1, rows=slice(0, 20))[0] == 2
    with pytest.raises(ValueError, match="pair quantities of a row subset need per-row pair tables"):
        R.dependence_partner(tiers["sums"], 1, rows=slice(0, 20))


# ============================================================================ interaction_matrix
def test_matrix_brute_force_full_tier(random_set):
    es = random_set
    m = R.interaction_matrix(es)
    iu = np.triu_indices(N_PLAYERS, 1)
    I = np.stack([es.pairs.table(r) for r in range(len(es))])              # float32-rounded tables
    for M in (m.mean_abs, m.mean_signed, m.same_sign, m.mean_absent, m.mean_present):
        assert np.isnan(np.diag(M)).all() and np.allclose(M, M.T, equal_nan=True)
    off = ~np.eye(N_PLAYERS, dtype=bool)
    assert close(m.mean_abs[off], np.abs(I).mean(0)[off], 1e-6) and close(m.mean_signed[off], I.mean(0)[off], 1e-6)
    assert (m.mean_abs[off] >= np.abs(m.mean_signed[off]) - 1e-12).all()
    pos, neg = (I > 0).sum(0), (I < 0).sum(0)
    assert close(m.same_sign[off], (np.maximum(pos, neg) / len(es))[off])
    assert m.n_rows == 120 and m.d3_rows == 0
    assert m.guarantees["mean_abs"] == G_ORDER(3) and m.guarantees["mean_absent"] == G_ALL
    assert m.guarantees["mean_signed_row_sums"] == G_ALL
    # top pairs: largest mean_abs over i < j, ties in triu order
    vals = m.mean_abs[iu]
    expect = sorted(range(len(vals)), key=lambda k: (-vals[k], k))[:10]
    assert m.top_pairs == [(int(iu[0][k]), int(iu[1][k])) for k in expect]
    assert m.top_pairs[0] == SF.PAIR and len(R.interaction_matrix(es, top=3).top_pairs) == 3


def test_matrix_row_sum_identity(tiers, random_set):
    for es in (*[tiers[t] for t in ("full", "index", "sums")], random_set):
        m = R.interaction_matrix(es)
        target = es.interaction_total.mean(0)
        assert np.abs(np.nansum(m.mean_signed, axis=1) - target).max() < 1e-12
        sub = R.interaction_matrix(es, rows=slice(0, 25)) if es.pairs.tier != "sums" else None
        if sub is not None:                                                 # float32 tables
            maxI = np.abs(es.pairs.index[:25]).max()
            bound = 4 * 2.0 ** -24 * maxI * (N_PLAYERS - 1)
            assert np.abs(np.nansum(sub.mean_signed, 1) - es.interaction_total[:25].mean(0)).max() <= bound


def test_matrix_tiers(tiers):
    full = R.interaction_matrix(tiers["full"])
    idx = R.interaction_matrix(tiers["index"])
    sums = R.interaction_matrix(tiers["sums"])
    for m in (idx, sums):                                                   # all rows: sums of the ends kept
        assert np.array_equal(m.mean_absent, full.mean_absent, equal_nan=True)
        assert np.array_equal(m.reverses, full.reverses)
    for m in (idx, sums):
        assert np.array_equal(m.mean_abs, full.mean_abs, equal_nan=True)
        assert np.array_equal(m.same_sign, full.same_sign, equal_nan=True)
    sub = R.interaction_matrix(tiers["index"], rows=np.arange(10, 30))
    assert sub.mean_absent is None and sub.mean_present is None and sub.reverses is None and sub.n_rows == 20
    I = tiers["index"].pairs.index[10:30].astype(float)
    iu = np.triu_indices(N_PLAYERS, 1)
    assert close(sub.mean_signed[iu], I.mean(0))
    with pytest.raises(ValueError, match="pair quantities of a row subset need per-row pair tables"):
        R.interaction_matrix(tiers["sums"], rows=slice(0, 5))
    with pytest.raises(ValueError, match="no pair quantities were computed"):
        R.interaction_matrix(tiers["none"])
    full_sub = R.interaction_matrix(tiers["full"], rows=slice(0, 5))
    assert full_sub.mean_absent is not None and full_sub.reverses is not None


def test_reverses_uses_the_floor(canonical):
    _, es = canonical
    P = N_PLAYERS * (N_PLAYERS - 1) // 2
    N = len(es)
    absent = np.zeros((N, P))
    present = np.zeros((N, P))
    absent[:, 0], present[:, 0] = -0.5, 0.7                                  # pair (0, 1): reverses
    absent[:, 1], present[:, 1] = -1e-9, 0.7                                 # pair (0, 2): one end tiny
    absent[:, 2], present[:, 2] = 0.3, 0.7                                   # pair (0, 3): same sign
    index = 0.5 * (absent + present)
    rec = es.diagnostics.copy()
    rec["floor_F"] = 1e-6
    rec["floor_F"][17] = 1e-3                                                # the largest floor counts
    es2 = dataclasses.replace(es, pairs=SF.pair_store(index, absent, present, "full", "simpson+projection"),
                              diagnostics=rec)
    m = R.interaction_matrix(es2)
    assert m.reverses[0, 1] and m.reverses[1, 0]
    assert not m.reverses[0, 2] and not m.reverses[0, 3] and not np.diag(m.reverses).any()
    absent[:, 0] = -5e-4                                                     # below the largest floor
    es3 = dataclasses.replace(es2, pairs=SF.pair_store(0.5 * (absent + present), absent, present, "full", "x"))
    assert not R.interaction_matrix(es3).reverses[0, 1]


def test_d3_rows_counted(canonical):
    _, es = canonical
    rec = es.diagnostics.copy()
    rec["fired"][[1, 2, 50]] = CHECK_BITS["D3"]
    rec["fired"][4] = CHECK_BITS["D1"]
    m = R.interaction_matrix(dataclasses.replace(es, diagnostics=rec))
    assert m.d3_rows == 3
    assert R.interaction_matrix(dataclasses.replace(es, diagnostics=rec), rows=slice(0, 10)).d3_rows == 2


def test_enumeration_pair_label():
    es = method_set("enumeration", N=6)
    iu = np.triu_indices(N_PLAYERS, 1)
    expls = [F.make_explanation(games.random_k_additive(N_PLAYERS, 5, seed=r, n_terms=40), N_PLAYERS,
                                "enumeration", seed=0) for r in range(6)]
    packed = lambda f: np.stack([getattr(e, f)[iu] for e in expls])  # noqa: E731
    es = dataclasses.replace(es, pairs=SF.pair_store(packed("pair_index"), packed("pair_absent"),
                                                     packed("pair_present"), "full", "exact"))
    m = R.interaction_matrix(es)
    assert m.guarantees["mean_abs"] == G_ALL
    exact = np.stack([T.interaction_index(T.table_of(games.random_k_additive(N_PLAYERS, 5, seed=r, n_terms=40),
                                                     N_PLAYERS)) for r in range(6)])
    off = ~np.eye(N_PLAYERS, dtype=bool)
    assert close(m.mean_signed[off], exact.mean(0)[off], 1e-6)


# ============================================================================ average
def test_average_sums_to_mean_difference(random_set, canonical):
    _, can = canonical
    rng = np.random.default_rng(0)
    for es in (random_set, can):
        for sel in (None, slice(3, 40), rng.random(len(es)) < 0.3, [5], list(rng.choice(len(es), 17))):
            av = R.average(es, sel)
            ids = np.arange(len(es)) if sel is None else np.atleast_1d(np.arange(len(es))[sel])
            assert close(av.values, es.values[ids].mean(0)) and av.n_rows == len(ids)
            assert av.prediction == pytest.approx(es.prediction[ids].mean(), abs=1e-14)
            assert abs(av.values.sum() - (av.prediction - av.baseline)) < 1e-12 * max(1, np.abs(av.values).sum())
            assert np.array_equal(av.order, np.argsort(-np.abs(av.values), kind="stable"))
            assert av.label == ("all rows" if sel is None else "selected rows")
    assert R.average(can, label="cohort 1").label == "cohort 1"


def test_average_order_differs_from_reliance(random_set):
    av = R.average(random_set)
    imp = R.importance(random_set, ci=None)
    assert av.order.tolist() == sorted(range(N_PLAYERS), key=lambda i: (-abs(av.values[i]), i))
    assert imp.order.tolist() == sorted(range(N_PLAYERS), key=lambda i: (-imp.reliance[i], i))


# ============================================================================ group_difference
def test_group_difference(canonical):
    _, es = canonical
    mask = es.codes[:, 7] == 0
    out = R.group_difference(es, mask, names=("red", "other"), n_boot=400, ci_seed=2)
    assert set(out) == {"diff", "ci_low", "ci_high"}
    assert close(out["diff"], es.values[mask].mean(0) - es.values[~mask].mean(0))
    a, b = es.values[mask], es.values[~mask]
    Ca = next(R.bootstrap_counts(len(a), 400, 2, chunk=400)).astype(float)
    Cb = next(R.bootstrap_counts(len(b), 400, 3, chunk=400)).astype(float)
    boot = Ca @ a / len(a) - Cb @ b / len(b)
    assert close(out["ci_low"], np.quantile(boot, 0.025, axis=0)) and close(out["ci_high"], np.quantile(boot, 0.975, axis=0))
    assert (out["ci_low"] <= out["diff"]).all() and (out["diff"] <= out["ci_high"]).all()
    again = R.group_difference(es, mask, names=("red", "other"), n_boot=400, ci_seed=2)
    assert all(np.array_equal(out[k], again[k]) for k in out)


def test_group_difference_small_and_bad_groups(canonical):
    _, es = canonical
    mask = np.zeros(len(es), bool)
    mask[:5] = True
    out = R.group_difference(es, mask)
    assert np.isnan(out["ci_low"]).all() and np.isnan(out["ci_high"]).all() and np.isfinite(out["diff"]).all()
    with pytest.raises(ValueError, match="group B has no rows"):
        R.group_difference(es, np.ones(len(es), bool))
    with pytest.raises(ValueError):
        R.group_difference(es, np.ones(3, bool))
    with pytest.raises(ValueError):
        R.group_difference(es, np.arange(len(es)) % 2)


# ============================================================================ frames
def test_importance_frame(canonical):
    pytest.importorskip("pandas")
    _, es = canonical
    df = R.importance_frame(es, n_boot=200)
    imp = R.importance(es, n_boot=200)
    assert list(df.columns) == ["reliance", "alone", "pairs", "larger_groups", "mean_abs_alone",
                                "mean_abs_pairs", "mean_abs_larger_groups", "abs_share_larger_groups",
                                "ci_low", "ci_high", "tied_with_next"]
    assert list(df.index) == [es.feature_names[i] for i in imp.order]
    assert np.array_equal(df["reliance"].to_numpy(), imp.reliance[imp.order])
    assert df["tied_with_next"].tolist() == imp.tied_with_next[imp.order].tolist()
    assert df.attrs["gap_share"] == imp.gap_share
    assert df.attrs["guarantees"]["mean_abs_alone"] == G_ALL and df.attrs["guarantees"]["ci_low"] == G_ROWS
    small = R.importance_frame(es, rows=slice(0, 5))
    assert small["ci_low"].isna().all() and small["tied_with_next"].isna().all()
    assert "ci_low" not in small.attrs["guarantees"]


def test_pairs_frame(random_set, tiers):
    pytest.importorskip("pandas")
    df = R.pairs_frame(random_set)
    m = R.interaction_matrix(random_set)
    assert list(df.columns) == ["mean_abs_index", "mean_index", "mean_absent", "mean_present", "same_sign"]
    assert len(df) == 28 and df.index[0] == "x1 × x2"
    assert (np.diff(df["mean_abs_index"].to_numpy()) <= 0).all()
    a, b = 0, 3
    row = df.loc[f"x{a} × x{b}"]
    assert row["mean_index"] == m.mean_signed[a, b] and row["same_sign"] == m.same_sign[a, b]
    assert df.attrs["guarantees"] == {"mean_abs_index": G_ORDER(3), "mean_index": G_ORDER(3),
                                      "mean_absent": G_ALL, "mean_present": G_ALL}
    for tier in ("index", "sums"):                                           # all rows: the sums of the ends are kept
        whole = R.pairs_frame(tiers[tier])
        assert not whole.isna().any().any() and whole.attrs["guarantees"]["mean_present"] == G_ALL
    # on a row subset whose ends are not kept the frame raises (no NaN columns)
    with pytest.raises(ValueError, match="pair quantities of a row subset need per-row pair tables"):
        R.pairs_frame(tiers["index"], rows=slice(0, 12))
    sub = R.pairs_frame(tiers["full"], rows=slice(0, 12))
    assert not sub.isna().any().any() and len(sub) == 28


# ============================================================================ regression tests
def test_numeric_player_named_categorical_gets_its_values_as_categories(canonical):
    """A numeric player named in categorical= has no codes (-1 for numeric players); its
    distinct values, as displayed, are its categories (no row is 'missing')."""
    _, es = canonical
    rng = np.random.default_rng(8)
    data = es.data.copy()
    data[:, 3] = rng.choice([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 12.5], size=200, p=[.05, .3, .25, .15, .1, .1, .05])
    data[:4, 3] = np.nan
    V = es.values.copy()
    V[:, 3] = -np.nan_to_num(data[:, 3]) + 0.01 * rng.standard_normal(200)   # mean phi falls with the value
    cat = es.categorical.copy()
    cat[3] = True
    es2 = dataclasses.replace(es, data=data, values=V, categorical=cat)
    assert (es2.codes[:, 3] == -1).all() and "x3" not in es2.categories
    fc = R.feature_colours(es2, 3)
    assert fc.kind == "categorical" and fc.key == "feature value (categories)"
    x = data[:, 3]
    uniq, counts = np.unique(x[~np.isnan(x)], return_counts=True)
    top = sorted(range(len(uniq)), key=lambda k: (-counts[k], k))[:5]
    expected = sorted(top, key=lambda k: V[x == uniq[k], 3].mean())
    label = {0.0: "0", 1.0: "1", 2.0: "2", 3.0: "3", 4.0: "4", 5.0: "5", 12.5: "12.5"}
    assert fc.categories == [label[uniq[k]] for k in expected] and fc.n_other == len(uniq) - 5
    for r in range(200):
        if np.isnan(x[r]):
            assert fc.codes[r] == -1
        else:
            k = int(np.flatnonzero(uniq == x[r])[0])
            assert fc.codes[r] == (expected.index(k) if k in expected else -2)
    sub = R.feature_colours(es2, 3, rows=np.flatnonzero(x == 2.0))
    assert sub.categories == ["2"] and (sub.codes == 0).all() and sub.n_other == 0


def test_coloured_categories_are_the_most_frequent_not_the_first(canonical):
    _, es = canonical
    codes = es.codes.copy()
    codes[:, 7] = np.repeat(np.arange(6), [5, 10, 20, 40, 60, 65]).astype(np.int32)   # rare categories first
    es2 = dataclasses.replace(es, codes=codes, categories={"colour": [f"c{k}" for k in range(6)]})
    fc = R.feature_colours(es2, 7, max_categories=2)
    assert set(fc.categories) == {"c4", "c5"} and fc.n_other == 4
    assert (fc.codes == -2).sum() == 75 and (fc.codes >= 0).sum() == 125


def test_partner_is_never_the_feature_itself(canonical):
    """With every pair index 0 the scores tie; the partner is the first other non-group player."""
    _, es = canonical
    P = N_PLAYERS * (N_PLAYERS - 1) // 2
    zero = np.zeros((len(es), P))
    es0 = dataclasses.replace(es, pairs=SF.pair_store(zero, zero, zero, "full", "simpson+projection"))
    assert [R.dependence_partner(es0, i)[0] for i in range(3)] == [1, 0, 0]
    assert R.dependence_partner(es0, 0)[1] == 0.0
    grouped = dataclasses.replace(es0, is_group=np.array([False, True] + [False] * 6))
    assert R.dependence_partner(grouped, 0)[0] == 2
    alone = dataclasses.replace(es0, is_group=np.array([False] + [True] * 7))
    assert R.dependence_partner(alone, 0)[0] is None


def test_ci_is_checked_also_below_ten_rows(canonical):
    _, es = canonical
    for bad in (0.0, 1.0, 5):
        with pytest.raises(ValueError, match="ci must lie strictly between 0 and 1"):
            R.importance(es, rows=slice(0, 3), ci=bad)
    assert R.importance(es, rows=slice(0, 3), ci=0.9).ci_low is None


def test_reductions_on_one_row_and_on_five_thousand_rows(canonical):
    """N = 1: every mean is the row itself, no interval. N = 5,000 (the canonical rows repeated with
    noise): brute-force means, a deterministic interval, and well under a second per reduction."""
    import time
    _, es = canonical
    one = R.importance(es, rows=17)
    assert one.n_rows == 1 and one.ci_low is None and close(one.reliance, np.abs(es.values[17]))
    assert close(one.alone + one.pairs + one.larger_groups, one.reliance)
    m1 = R.interaction_matrix(es, rows=[17])
    iu = np.triu_indices(N_PLAYERS, 1)
    assert close(m1.mean_signed[iu], es.pairs.index[17].astype(float)) and m1.n_rows == 1
    assert set(np.unique(m1.same_sign[iu])) <= {0.0, 1.0}
    av = R.average(es, 17)
    assert close(av.values, es.values[17]) and abs(av.values.sum() - (av.prediction - av.baseline)) < 1e-10
    reps, rng = 25, np.random.default_rng(2)
    N = reps * len(es)
    tile = lambda a: np.concatenate([a] * reps)  # noqa: E731
    scale = 1.0 + 0.2 * rng.standard_normal((N, 1))
    pairs = SF.pair_store(*(tile(getattr(es.pairs, k)).astype(float) * scale for k in ("index", "absent", "present")),
                          "full", es.pairs.rule)
    big = dataclasses.replace(
        es, index=list(range(N)), data=tile(es.data), codes=tile(es.codes), prediction=tile(es.prediction),
        baseline=tile(es.baseline), efficiency_gap=tile(es.efficiency_gap), roundoff_floor=tile(es.roundoff_floor),
        values=tile(es.values) * scale, raw_values=tile(es.raw_values) * scale, alone=tile(es.alone) * scale,
        full_context=tile(es.full_context) * scale, pairs_part=tile(es.pairs_part) * scale,
        higher_part=tile(es.higher_part) * scale, pairs=pairs, diagnostics=tile(es.diagnostics))
    start = time.perf_counter()
    imp, mat = R.importance(big), R.interaction_matrix(big)
    colours = [R.feature_colours(big, i) for i in range(N_PLAYERS)]
    half = R.interaction_matrix(big, rows=slice(0, N, 2))
    assert time.perf_counter() - start < 2.0
    assert imp.n_rows == N == 5000 and close(imp.reliance, np.abs(big.values).mean(0))
    assert close(imp.alone + imp.pairs + imp.larger_groups, imp.reliance)
    lo, hi = brute_interval(np.abs(big.values), 1000, 0, 0.95)
    assert close(imp.ci_low, lo, 1e-10) and close(imp.ci_high, hi, 1e-10)
    assert np.array_equal(R.importance(big).ci_low, imp.ci_low)
    I = big.pairs.index.astype(float)
    assert close(mat.mean_signed[iu], I.mean(0), 1e-6) and close(half.mean_signed[iu], I[::2].mean(0), 1e-6)
    bound = 4 * 2.0 ** -24 * np.abs(I).max() * (N_PLAYERS - 1)             # the tiled tables were float32
    assert np.abs(np.nansum(mat.mean_signed, axis=1) - big.interaction_total.mean(0)).max() <= bound
    assert all(c.rank is None or c.rank.shape == (N,) for c in colours)


# ============================================================================ general
def test_canonical_set_expected_values(canonical):
    rows, es = canonical
    imp = R.importance(es)
    assert imp.order[0] == 0 and R.dependence_partner(es, 1)[0] == 2
    m = R.interaction_matrix(es)
    assert m.top_pairs[0] == (1, 2)
    I12 = closed_I12(rows)
    assert abs(m.mean_signed[1, 2] - I12.mean()) < 1e-10 * max(1, np.abs(I12).max())
    assert abs(m.mean_abs[1, 2] - np.abs(I12).mean()) < 1e-6 * max(1, np.abs(I12).max())   # float32 sums
    assert m.same_sign[1, 2] == max((I12 > 0).sum(), (I12 < 0).sum()) / 200
    other = m.mean_abs.copy()
    other[1, 2] = other[2, 1] = np.nan
    assert np.nanmax(other) < 1e-10                                          # the only interaction
    av = R.average(es)
    assert close(av.values, closed_phi(rows).mean(0), 1e-10)


def test_set_is_not_modified_and_results_deterministic(random_set):
    before = {f: getattr(random_set, f).copy() for f in ("values", "alone", "pairs_part", "higher_part")}
    sums = {k: v.copy() for k, v in random_set.pairs.sums.items()}
    a = (R.importance(random_set), R.interaction_matrix(random_set, rows=slice(0, 50)), R.average(random_set))
    b = (R.importance(random_set), R.interaction_matrix(random_set, rows=slice(0, 50)), R.average(random_set))
    for x, y in zip(a, b):
        for f in dataclasses.fields(x):
            u, v = getattr(x, f.name), getattr(y, f.name)
            assert (np.array_equal(u, v, equal_nan=True) if isinstance(u, np.ndarray) else u == v), f.name
    assert all(np.array_equal(getattr(random_set, f), v) for f, v in before.items())
    assert all(np.array_equal(random_set.pairs.sums[k], v) for k, v in sums.items())


def test_emitted_strings_follow_the_wording_rule():
    strings = [R.NUMERIC_KEY, R.CATEGORICAL_KEY, R.GROUP_KEY, R.NO_INTERVAL_FOOTER, G_ROWS]
    assert all(wording_violations(s) == [] for s in strings)


def test_import_is_numpy_only():
    code = ("import sys, shapcub.reductions; "
            "assert not {'pandas', 'matplotlib', 'shap', 'shapiq'} & set(sys.modules), sorted(sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_abs_share_is_nan_for_a_feature_at_the_rounding_level():
    """abs_share_larger_groups is NaN, not 1.00, for a feature the model ignores."""
    import shapcub
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 14))
    f = lambda Z: 2 * Z[:, 0] + Z[:, 1] * Z[:, 2]  # noqa: E731
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = shapcub.Explainer(f, X[:100])(X[100:200])
    imp = R.importance(es)
    assert np.isnan(imp.abs_share_larger_groups[3])
    assert np.isfinite(imp.abs_share_larger_groups[1]) and imp.abs_share_larger_groups[1] < 0.5
