import hashlib
import warnings
from math import comb

import numpy as np
import pytest

from shapcub import designs


def _digest(A):
    return hashlib.blake2b(np.packbits(A).tobytes(), digest_size=16).hexdigest()


def test_layer():
    for n, k in [(5, 0), (5, 2), (5, 5), (9, 7), (12, 3)]:
        L = designs.layer(n, k)
        assert L.dtype == bool and L.shape == (comb(n, k), n)
        assert (L.sum(1) == k).all()
        assert len(np.unique(L, axis=0)) == len(L)
    assert designs.layer(4, 5).shape == (0, 4)
    assert designs.combinations_array(6, 3).shape == (20, 3)


@pytest.mark.parametrize("n,a,b", [(8, 1, 1), (8, 2, 1), (9, 2, 2), (10, 3, 2), (5, 2, 2), (4, 2, 2),
                                    (4, 3, 3), (3, 1, 2), (6, 5, 1)])
def test_end_layers_no_duplicates(n, a, b):
    E = designs.end_layers(n, a, b)
    sizes = E.sum(1)
    assert len(np.unique(E, axis=0)) == len(E)
    assert ((sizes <= a) | (sizes >= n - b)).all()
    expected = sum(comb(n, k) for k in range(n + 1) if k <= a or k >= n - b)
    assert len(E) == expected


def test_unique_coalitions_keeps_first_occurrence_order():
    rng = np.random.default_rng(0)
    C = rng.random((300, 11)) < 0.5
    C = np.vstack([C, C[::3], C[:5]])
    U, inv = designs.unique_coalitions(C)
    assert (U[inv] == C).all()
    assert len(U) == len(np.unique(C, axis=0))
    first = [int(np.flatnonzero((C == u).all(1))[0]) for u in U]
    assert first == sorted(first)


@pytest.mark.parametrize("n", [8, 16, 17, 32])
def test_oa_strength5(n):
    A = designs.oa_strength5(n)
    assert A.dtype == bool and A.shape == (designs.oa_strength5_rows(n), n)
    assert designs.array_strength(A, 5) == 5


@pytest.mark.parametrize("n", [9, 16, 17, 18, 32])
def test_strength_six_fails_where_expected(n):
    # these arrays come from codes of dual distance exactly 6
    assert designs.array_strength(designs.oa_strength5(n), 6) == 5


def test_even_weight_arrays_have_higher_strength():
    assert designs.array_strength(designs.oa_strength5(8), 8) == 7
    assert designs.array_strength(designs.oa_strength5(6), 6) == 5


def test_row_counts():
    expected = {4: 16, 5: 32, 6: 32, 8: 128, 9: 128, 10: 256, 16: 256, 17: 512, 18: 512,
                19: 2048, 30: 2048, 32: 2048, 33: 4096, 64: 4096, 65: 32768, 101: 32768,
                128: 32768, 129: 65536, 256: 65536, 257: 524288}
    for n, rows in expected.items():
        assert designs.oa_strength5_rows(n) == rows
    for n in (4, 9, 12, 17, 30, 40):
        assert len(designs.oa_strength5(n)) == designs.oa_strength5_rows(n)
    # dual extended BCH: 2^(2m+1) rows for n <= 2^m
    for n, m in [(8, 3), (16, 4), (30, 5), (64, 6), (101, 7)]:
        assert designs.oa_strength5_rows(n, "bch") == 2 ** (2 * m + 1)
    with pytest.raises(ValueError):
        designs.oa_strength5(513)


@pytest.mark.parametrize("n,construction", [(16, "bch"), (16, "kerdock"), (30, "bch"), (40, None),
                                            (64, None), (64, "bch")])
def test_other_constructions_have_strength_exactly_5(n, construction):
    A = designs.oa_strength5(n, construction)
    assert designs.array_strength(A, 6, method="distance") == 5


def test_large_array_n101_has_strength_exactly_5():
    A = designs.oa_strength5(101)               # 32768 x 101, dual extended BCH (m = 7)
    assert A.shape == (32768, 101)
    assert designs.array_strength(A, 6, method="distance") == 5


# --------------------------------------------------------------------------- arrays above 128 columns
@pytest.mark.parametrize("m", [3, 4, 5, 6, 7, 8, 9])
def test_bch_generator_carries_its_own_proof(m):
    # building the generator runs the check "any 5 columns are linearly independent", which for
    # a linear array IS strength 5; this covers the 256- and 512-column BCH arrays cheaply
    G = designs._bch_generator(m)
    assert G.shape == (2 * m + 1, 2**m) and G[0].all()
    # the same check, done here independently on the generator: all columns distinct and all
    # pairwise sums distinct (no 2 or 4 columns sum to zero; odd sets cannot, by the ones row)
    cols = (G.astype(np.int64) << np.arange(2 * m + 1)[:, None]).sum(0)
    iu = np.triu_indices(2**m, 1)
    pairs = cols[iu[0]] ^ cols[iu[1]]
    assert len(np.unique(cols)) == 2**m and len(np.unique(pairs)) == len(pairs)
    # ... and it has teeth: replacing a cubic row by a linear one is caught
    bad = G.copy()
    bad[-1] = bad[1]
    cols = (bad.astype(np.int64) << np.arange(2 * m + 1)[:, None]).sum(0)
    pairs = cols[iu[0]] ^ cols[iu[1]]
    assert len(np.unique(pairs)) < len(pairs)


def test_gf2_span_is_the_row_space_in_binary_counting_order():
    rng = np.random.default_rng(0)
    G = rng.integers(0, 2, (7, 23))
    coef = (np.arange(128)[:, None] >> np.arange(7)) & 1
    S = designs._gf2_span(G)
    assert S.dtype == bool and (S == ((coef @ G) % 2).astype(bool)).all()
    A = designs._gf2_span(designs._bch_generator(5))
    assert (A == designs.oa_strength5(32)).all()


@pytest.mark.parametrize("n,m", [(64, 6), (200, 8)])
def test_forced_bch_arrays_are_the_span_of_their_checked_generator(n, m):
    # construction="bch" above 128 columns (m = 8) is used by no default; check that the array
    # really is the row space of the generator whose columns were proved 5-wise independent
    A = designs.oa_strength5(1 << m, "bch")
    G = designs._bch_generator(m).astype(bool)
    assert A.shape == (2 ** (2 * m + 1), 2**m) == (designs.oa_strength5_rows(n, "bch"), 2**m)
    assert not A[0].any() and all((A[1 << j] == G[j]).all() for j in range(2 * m + 1))
    rng = np.random.default_rng(m)
    i, j = rng.integers(0, len(A), 2000), rng.integers(0, len(A), 2000)
    assert (A[i] ^ A[j] == A[i ^ j]).all()                 # closed under XOR, in counting order
    assert len(np.unique(np.packbits(A, axis=1), axis=0)) == len(A)   # generator has full rank
    assert (designs.oa_strength5(n, "bch") == A[:, :n]).all()


def test_kerdock_256_array():
    A = designs.oa_strength5_mother(200)                  # Kerdock code of length 256
    assert A.shape == (65536, 256) and not A.flags.writeable
    assert (designs.oa_strength5(256) == A).all()
    # distance-invariant code: strength 5 <=> the transform of the weight enumerator vanishes
    # for k = 1..5.  Known weights: 0, 120, 128, 136, 256 with 1, 32512, 510, 32512, 1 words.
    W = np.bincount(A.sum(1), minlength=257)
    assert {int(d): int(w) for d, w in enumerate(W) if w} == {0: 1, 120: 32512, 128: 510, 136: 32512, 256: 1}
    designs._assert_weight_enumerator_strength(A, 5, "Kerdock-256")
    with pytest.raises(AssertionError):                   # dual distance is exactly 6
        designs._assert_weight_enumerator_strength(A, 6, "Kerdock-256")
    # the self-check has teeth: one duplicated column is caught
    bad = A.copy()
    bad[:, 200] = bad[:, 3]
    with pytest.raises(AssertionError):
        designs._assert_weight_enumerator_strength(bad, 5, "corrupted")
    # unconditional spot check (no distance invariance assumed): exact strength of 9 columns
    # spread over the whole array, including the last ones
    assert designs.array_strength(A[:, [0, 3, 77, 128, 199, 200, 201, 254, 255]], 5, method="bruteforce") == 5


@pytest.mark.slow
def test_kerdock_256_strength_exactly_5_by_distance_distribution():
    assert designs.array_strength(designs.oa_strength5(256), 6, method="distance") == 5


def test_mother_array_checksums():
    # the BCH arrays are bit-identical to an independent implementation; a change of
    # primitive polynomial or of row/column order would change every n = 19..32 / 65..128 result
    expected = {
        16: ((256, 16), "626aff7563510c4e9ee0e3d0d9a7a39a"),
        18: ((512, 18), "ed91d911bf819215f40a63a7eb334aac"),
        32: ((2048, 32), "34c3510cfd00d64d365ba5c8e04fed19"),
        64: ((4096, 64), "f29243e59fc89fb0e499f4e6146cf573"),
        128: ((32768, 128), "12c7537be8a8043578753dd47a08199c"),
        256: ((65536, 256), "9c3ce9ca49928be2f15027fa4c30b45a"),
    }
    for n, (shape, digest) in expected.items():
        A = designs.oa_strength5(n)
        assert A.shape == shape and _digest(A) == digest, n


# --------------------------------------------------------------------------- column assignment
def test_assign_columns():
    for n in (9, 12, 16, 30, 101):
        M = designs.oa_strength5_mother(n)
        assert M.shape[1] >= n and len(M) == designs.oa_strength5_rows(n)
        assert (designs.assign_columns(n) == designs.oa_strength5(n)).all()      # seed=None
        assert (designs.assign_columns(n) == M[:, :n]).all()
        cols = np.random.default_rng(7).permutation(M.shape[1])[:n]              # whole mother array
        assert (designs.assign_columns(n, seed=7) == M[:, cols]).all()
        assert (designs.assign_columns(n, seed=np.random.default_rng(7)) == M[:, cols]).all()
    assert designs.oa_strength5_mother(30).shape == (2048, 32)
    assert designs.oa_strength5_mother(101).shape == (32768, 128)
    # a seeded draw at n = 30 uses 30 of the 32 columns, not a permutation of the first 30
    drawn = np.random.default_rng(0).permutation(32)[:30]
    assert set(drawn.tolist()) != set(range(30))
    # user arrays: first n columns, or n columns of the whole array
    wide = designs.oa_strength5(16)
    assert (designs.assign_columns(12, wide) == wide[:, :12]).all()
    assert (designs.assign_columns(12, wide, seed=3) == wide[:, np.random.default_rng(3).permutation(16)[:12]]).all()
    with pytest.raises(ValueError):
        designs.assign_columns(12, designs.oa_strength5(8))


def test_as_binary_array_rejects_plus_minus_one_coding():
    A = designs.oa_strength5(12)
    for good in (A, A.astype(int), A.astype(float), A.astype(np.uint8), A.tolist()):
        out = designs.as_binary_array(good)
        assert out.dtype == bool and (out == A).all()
    for bad in (2 * A.astype(int) - 1, A.astype(int) + 1, A.astype(float) * 0.5, A[0], np.zeros((0, 4))):
        with pytest.raises(ValueError):
            designs.as_binary_array(bad)


def test_check_strength5():
    assert designs.check_strength5(designs.oa_strength5(16)) is True
    assert designs.check_strength5(designs.oa_strength5(32)) is True     # distance method, cached
    assert designs.check_strength5(designs.oa_strength5(3)) is True      # fewer than 5 columns
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="strength 0"):
        designs.check_strength5(rng.random((64, 12)) < 0.5)
    full = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(bool)
    res4 = np.hstack([full, full.sum(1, keepdims=True) % 2 == 1,
                      (full[:, :2].sum(1, keepdims=True) % 2 == 1)])      # 16 x 6, strength 1
    with pytest.raises(ValueError, match="strength"):
        designs.check_strength5(res4)
    # too large to verify cheaply: a warning says the strength is assumed
    big = designs.oa_strength5(128)
    with pytest.warns(UserWarning, match="strength 5 is ASSUMED"):
        assert designs.check_strength5(big) is False


def test_truncated_array_keeps_strength():
    A = designs.oa_strength5(12)  # first 12 columns of the Nordstrom-Robinson code
    assert A.shape == (256, 12)
    assert designs.array_strength(A, 5) == 5
    assert designs.array_strength(designs.oa_strength5(32)[:, 5:24], 5) == 5


def test_array_strength_methods_agree():
    rng = np.random.default_rng(1)
    cases = [designs.oa_strength5(n) for n in (5, 7, 9, 12, 16, 17)]
    cases.append(rng.random((64, 8)) < 0.5)                 # not an orthogonal array
    full = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(bool)
    half = full[full.sum(1) % 2 == 0]                       # half fraction, strength 5
    cases += [full, half, np.vstack([full, full]), full[:32]]
    for A in cases:
        s1 = designs.array_strength(A, 6, method="bruteforce")
        s2 = designs.array_strength(A, 6, method="distance")
        assert s1 == s2 == designs.array_strength(A, 6)
    assert designs.array_strength(full, 6) == 6
    assert designs.array_strength(half, 6) == 5
    assert designs.array_strength(np.vstack([full, full]), 6) == 6
    assert designs.array_strength(full[:32], 6) == 0        # one constant column
    assert designs.array_strength(rng.random((64, 8)) < 0.5, 3) == 0
    onefactor = np.array([[0, 0], [1, 1]], dtype=bool)      # balanced columns, perfectly aliased
    assert designs.array_strength(onefactor, 2) == 1


def test_strength_definition_by_counting_patterns():
    A = designs.oa_strength5(10)
    rng = np.random.default_rng(0)
    for _ in range(20):
        cols = rng.choice(10, 5, replace=False)
        codes = A[:, cols].astype(int) @ (1 << np.arange(5))
        assert (np.bincount(codes, minlength=32) == len(A) // 32).all()


@pytest.mark.parametrize("n", [2, 3, 5, 9, 12, 17, 20])
def test_ffd_recursive_design_structure(n):
    d = designs.ffd_recursive_design(n, np.random.default_rng(0))
    h = d.h
    assert 2**h + 1 >= n and (h == 0 or 2 ** (h - 1) + 1 < n)
    assert d.base.shape == (2 ** (h + 2), n)
    q = 2**h
    # equation (5): focal column (1, 1, -1, -1) (x) 1, other columns [H; -H; -H; H]
    assert d.base[: 2 * q, 0].all() and not d.base[2 * q :, 0].any()
    Hp = d.base[:q, 1:]
    assert (d.base[q : 2 * q, 1:] == ~Hp).all()
    assert (d.base[2 * q : 3 * q, 1:] == ~Hp).all()
    assert (d.base[3 * q :, 1:] == Hp).all()
    assert Hp[0].all()                               # first Hadamard row is all ones
    # Theorem 3: l = (1, 1, -1, -1)' (x) (2^(h-1) + 1, 1, ..., 1)' / (3 2^h)
    lh = np.r_[2.0 ** (h - 1) + 1, np.ones(q - 1)] / (3 * q)
    assert np.allclose(d.weights, np.r_[lh, lh, -lh, -lh])
    assert np.isclose(d.weights[: 2 * q].sum(), 1.0)
    # focal column moved to position i, the others keep their order
    S = d.stacked()
    for i in range(n):
        Ri = d.for_player(i)
        assert (Ri == S[i]).all()
        assert (Ri[:, i] == d.base[:, 0]).all()
        assert (np.delete(Ri, i, axis=1) == d.base[:, 1:]).all()
    # one permutation of the Hadamard columns, truncated -- in the drawn order, not sorted
    assert len(set(d.permutation.tolist())) == n - 1 and d.permutation.max() < q
    assert (d.permutation == np.random.default_rng(0).permutation(q)[: n - 1]).all()
    assert (designs.ffd_recursive_design(n, seed=0).base == d.base).all()   # int seed, by keyword
    H = designs._sylvester(h)
    assert (Hp == (H[:, d.permutation] > 0)).all()
    assert (designs.ffd_recursive_design(n).permutation == np.arange(n - 1)).all()   # seed=None


def test_ffd_design_counts_match_the_paper():
    # Zhou et al. (2025), Section 3.2: r(C) = 2n^2 - 18 for n = 2^h + 1 (unpermuted design)
    for n in (5, 9, 17, 33, 65):
        assert len(designs.ffd_recursive_design(n).coalitions()) == 2 * n * n - 18
    # Theorem 4: r(C) <= 4n^2 - 4, and <= 2n^2 - 2 for n = 2^h + 1, for any permutation
    for n in range(2, 36):
        for seed in (None, 0, 1):
            r = len(designs.ffd_recursive_design(n, seed).coalitions())
            assert r <= 4 * n * n - 4
            if n >= 3 and (n - 1) & (n - 2) == 0:
                assert r <= 2 * n * n - 2
    a = designs.ffd_recursive_design(12, 5)
    b = designs.ffd_recursive_design(12, 5)
    assert (a.base == b.base).all()


def test_ffd_counts_per_seed_are_the_reference_counts():
    # reference counts: 542 or 544 at n = 16 (seeds 0, 1 -> 542; seed 2 -> 544),
    # 1984 at n = 30, 26112 at n = 101; the unpermuted design (seed=None) has fewer coalitions
    count = lambda n, seed: len(designs.ffd_recursive_design(n, seed).coalitions())  # noqa: E731
    assert [count(16, s) for s in (0, 1, 2)] == [542, 542, 544]
    assert [count(30, s) for s in (0, 1)] == [1984, 1984]
    assert count(101, 0) == 26112
    assert (count(16, None), count(17, None), count(30, None), count(101, None)) == (528, 560, 1968, 26096)
    # over many seeds the count at n = 16 ranges over 538..544 and at n = 17 over 570..576
    c16 = {count(16, s) for s in range(60)}
    assert c16 <= {538, 540, 542, 544} and {542, 544} <= c16
    assert {count(17, s) for s in range(60)} <= {570, 572, 574, 576}


def test_sylvester_matches_scipy():
    scipy_linalg = pytest.importorskip("scipy.linalg")
    for h in range(8):
        H = designs._sylvester(h)
        assert H.dtype == np.int8 and (H == scipy_linalg.hadamard(1 << h)).all()
        assert (H.astype(int) @ H.T.astype(int) == (1 << h) * np.eye(1 << h, dtype=int)).all()
