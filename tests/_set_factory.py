"""Factory of data-set results (test helper).

``make_set`` builds ``_types.ExplanationSet`` directly (not through ``SetBuilder``). Every row is
``_factory.make_explanation`` of that row's game (hybrid rule, ``seed=None``; every field other
than the values by brute force from the exact 2^8 table), copied into columns; pair tables are
stored as float32 in the tier asked for, pair sums in float64 from the float64 per-row values
(per CHECKPOINT_ROWS chunk in row order, chunks combined in order).

Kinds (n = 8):

* ``"canonical"``: f(x) = sum_i beta_i x_i + gamma x_1 x_2 (+ an additive effect of the
  categorical player 7) on independent standard-normal features, marginal imputation over a fixed
  background of 50 rows. Its only interaction is the pair (1, 2) (players numbered from 0), so the
  partner of player 1 is player 2, the top pair is (1, 2), player 0 (largest beta) leads the
  reliance ranking and Spearman(x_0, phi_0) = +1, all known before computing.
* ``"random"``: per row a random game of order 3 with a planted pair (1, 2) (dividend about +2) and
  a planted triple (0, 3, 4) (dividend -2.4) against a positive singleton of player 0, so that the
  mirrored larger-groups part H_0 is negative while the reliance R_0 is positive (H/R < 0).

Every row lies in the hybrid's exactness class, so no check fires.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from math import ceil

import numpy as np

from shapcub import games
from shapcub._common import DEFAULTS, G_ORDER, Tier, class_order, output_words, result_bytes, rule_words
from shapcub._types import CHECK_BITS, DIAGNOSTICS_DTYPE, ExplanationSet, PairStore, SetVerdict, VerdictContext

import _factory
import _truth

N_PLAYERS = 8
BACKGROUND_ROWS = 50
METHOD = "hybrid"
METHOD_SEED = None                      # the library default
BETA = np.array([3.0, 1.0, 0.8, 2.0, 1.5, 0.5, 0.25])   # numeric players 0..6
BETA_7 = 0.6                            # player 7 when it is numeric (categorical=False)
GAMMA = 1.5                             # coefficient of x_1 x_2
PAIR = (1, 2)
CATEGORIES = ["red", "green", "blue", "grey"]
CATEGORY_P = np.array([0.4, 0.3, 0.2, 0.1])
CATEGORY_EFFECT = np.array([0.0, 1.0, -1.5, 0.5])
PLANTED_TRIPLE = (0, 3, 4)
MAX_MEMORY = 256_000_000                # default max_memory, bytes


@dataclass
class SetRows:
    """Inputs of a factory set: one game per row plus the data the set shows."""

    kind: str
    names: list[str]
    games: list[games.TableGame]
    x: np.ndarray                       # (N, n) float64 model input (category codes as floats)
    background: np.ndarray              # (B, n) float64 background (canonical kind)
    data: np.ndarray                    # (N, n) float64, NaN for the categorical player
    codes: np.ndarray                   # (N, n) int32, -1 for numeric players
    categorical: np.ndarray             # (n,) bool
    categories: dict[str, list[str]]


def canonical_model(X: np.ndarray, categorical: bool) -> np.ndarray:
    """f of the canonical kind on (..., 8) inputs (column 7: category code or numeric value)."""
    out = X[..., :7] @ BETA + GAMMA * X[..., 1] * X[..., 2]
    if categorical:
        return out + CATEGORY_EFFECT[X[..., 7].astype(np.int64)]
    return out + BETA_7 * X[..., 7]


def imputation_table(model, x: np.ndarray, background: np.ndarray) -> np.ndarray:
    """All 2^n values v(S) = mean_b model(x_S, z_b) (marginal imputation)."""
    C = _truth.coalition_matrix(len(x))
    Z = np.where(C[:, None, :], x[None, None, :], background[None, :, :])
    return model(Z).mean(axis=1)


def _features(rng: np.random.Generator, rows: int, categorical: bool) -> np.ndarray:
    X = rng.standard_normal((rows, N_PLAYERS))
    if categorical:
        X[:, 7] = rng.choice(len(CATEGORIES), size=rows, p=CATEGORY_P)
    return X


def _random_game(rng: np.random.Generator) -> games.DividendGame:
    terms: list[tuple[int, ...]] = []
    coef: list[float] = []
    for _ in range(12):
        k = int(rng.integers(1, 4))
        terms.append(tuple(int(i) for i in rng.choice(N_PLAYERS, size=k, replace=False)))
        coef.append(0.1 * float(rng.standard_normal()))
    terms += [(0,), PAIR, PLANTED_TRIPLE]
    coef += [1.0 + 0.1 * float(rng.standard_normal()), 2.0 + 0.3 * float(rng.standard_normal()), -2.4]
    return games.DividendGame(N_PLAYERS, terms, coef, constant=0.5)


def set_rows(kind: str = "canonical", N: int = 200, *, categorical: bool = True, seed: int = 0) -> SetRows:
    """Games and data of the rows of a factory set (deterministic in seed)."""
    rng = np.random.default_rng(seed)
    names = [f"x{i}" for i in range(7)] + (["colour"] if categorical else ["x7"])
    background = _features(rng, BACKGROUND_ROWS, categorical)
    x = _features(rng, N, categorical)
    if kind == "canonical":
        model = lambda Z: canonical_model(Z, categorical)  # noqa: E731
        tables = [imputation_table(model, x[r], background) for r in range(N)]
    elif kind == "random":
        tables = [_truth.table_of(_random_game(rng), N_PLAYERS) for _ in range(N)]
    else:
        raise ValueError(f"kind must be 'canonical' or 'random', not {kind!r}")
    data = x.copy()
    codes = np.full((N, N_PLAYERS), -1, dtype=np.int32)
    cat = np.zeros(N_PLAYERS, dtype=bool)
    categories: dict[str, list[str]] = {}
    if categorical:
        data[:, 7] = np.nan
        codes[:, 7] = x[:, 7].astype(np.int32)
        cat[7] = True
        categories["colour"] = list(CATEGORIES)
    return SetRows(kind=kind, names=names, games=[games.TableGame(t) for t in tables], x=x,
                   background=background, data=data, codes=codes, categorical=cat, categories=categories)


def row_explanation(rows: SetRows, r: int):
    """The Explanation of row r that make_set copies into its columns."""
    return _factory.make_explanation(rows.games[r], N_PLAYERS, METHOD, seed=METHOD_SEED, names=rows.names,
                                     output_kind="prediction", background_rows=BACKGROUND_ROWS,
                                     output_name="prediction")


def chunked_sum(a: np.ndarray, absolute: bool = False) -> np.ndarray:
    """float64 column sums per CHECKPOINT_ROWS chunk in row order, combined in chunk order."""
    step = int(DEFAULTS["CHECKPOINT_ROWS"])
    parts = [(np.abs(a[s:s + step]) if absolute else a[s:s + step]).sum(axis=0) for s in range(0, len(a), step)]
    return np.sum(np.stack(parts), axis=0) if parts else np.zeros(a.shape[1])


def pair_store(index: np.ndarray, absent: np.ndarray, present: np.ndarray, tier: Tier, rule: str | None
               ) -> PairStore:
    """PairStore of a tier from float64 (N, P) packed tables."""
    n_rows, P = index.shape
    n = int(round((1 + np.sqrt(1 + 8 * P)) / 2))
    if tier == "none":
        return PairStore(n=n, n_rows=n_rows, tier="none", rule=None)
    sums = {}
    for key, t in (("index", index), ("absent", absent), ("present", present)):
        sums[key] = chunked_sum(t)
        sums["abs_" + key] = chunked_sum(t, absolute=True)
    return PairStore(
        n=n, n_rows=n_rows, tier=tier, rule=rule,
        index=index.astype(np.float32) if tier in ("full", "index") else None,
        absent=absent.astype(np.float32) if tier == "full" else None,
        present=present.astype(np.float32) if tier == "full" else None,
        sums=sums, n_positive=np.count_nonzero(index > 0, axis=0).astype(np.int64),
        n_negative=np.count_nonzero(index < 0, axis=0).astype(np.int64))


def _status(fired: int) -> str:
    if fired & CHECK_BITS["D0"]:
        return "warning"
    if fired & CHECK_BITS["D4"]:
        return "fallback"
    return "warning" if fired else "no_warning"


def set_verdict(records: np.ndarray, method: str, params: dict) -> SetVerdict:
    """SetVerdict from the records (notes are not built)."""
    fired = records["fired"].astype(np.int64)
    N = len(records)
    warned = int(np.count_nonzero(fired))
    counts = {cid: int(np.count_nonzero(fired & bit)) for cid, bit in CHECK_BITS.items()
              if np.any(fired & bit)}
    statuses = [_status(int(f)) for f in fired]
    status_counts = {s: statuses.count(s) for s in ("no_warning", "warning", "fallback")}
    k = class_order(method, params)
    if warned:
        listed = ", ".join(f"{cid}: {c}" for cid, c in counts.items())
        others = "" if warned == N else " The other rows passed the checks, which does not prove the values exact."
        headline = (f"WARNING: {warned:,} of {N:,} rows warned ({listed}); their values are approximate, and so "
                    f"are the averages that include them.{others} See es.verdict.")  # diagnostics.summarize
    else:
        headline = (f"No row was warned: no check detected interactions outside the exactness class of "
                    f"{rule_words(method, params, 'sentence')} ({G_ORDER(k)}). This does not prove the values exact.")
    s_raw = records["s_raw"]
    ratio = np.divide(np.abs(records["gap"]), s_raw, out=np.zeros(N), where=s_raw > 0)
    worst = tuple(int(i) for i in np.argsort(-ratio, kind="stable")[:5])
    return SetVerdict(n_rows=N, n_warned=warned, counts=counts, status_counts=status_counts,
                      headline=headline, worst_rows=worst, notes=())


def make_set(kind: str = "canonical", N: int = 200, *, tier: Tier = "full", categorical: bool = True,
             seed: int = 0) -> ExplanationSet:
    """ExplanationSet of N rows of the given kind (n = 8) with pair storage tier ``tier``."""
    if tier not in ("full", "index", "sums", "none"):
        raise ValueError(f"tier must be 'full', 'index', 'sums' or 'none', not {tier!r}")
    rows = set_rows(kind, N, categorical=categorical, seed=seed)
    expls = [row_explanation(rows, r) for r in range(N)]
    e0 = expls[0]
    n, B, m = N_PLAYERS, BACKGROUND_ROWS, e0.n_evaluations
    iu, ju = np.triu_indices(n, 1)
    stack = lambda f: np.stack([getattr(e, f) for e in expls]).astype(np.float64)  # noqa: E731
    packed = lambda f: np.stack([getattr(e, f)[iu, ju] for e in expls]).astype(np.float64)  # noqa: E731
    pairs = pair_store(packed("pair_index"), packed("pair_absent"), packed("pair_present"), tier,
                       e0.pair_index_rule)
    per_call = max(1, MAX_MEMORY // (B * 8 * n))
    calls = ceil(N * m / per_call)
    plan = dataclasses.replace(
        e0.plan, n_columns=n, n_rows=N, n_model_calls=calls, coalitions_per_call=per_call, pair_storage=tier,
        result_bytes=result_bytes(n, N, tier, has_split=True, has_se=False))
    records = np.array([e.diagnostics for e in expls], dtype=DIAGNOSTICS_DTYPE)
    guarantees = dict(e0.guarantees)
    guarantees.pop("pair_index_raw", None)
    if tier != "full":
        guarantees.pop("pair_absent", None)
        guarantees.pop("pair_present", None)
    if tier in ("sums", "none"):
        guarantees.pop("pair_index", None)
    words = output_words("prediction", "prediction")
    return ExplanationSet(
        feature_names=list(rows.names), groups=None, is_group=np.zeros(n, dtype=bool), plan=plan,
        output_name="prediction", output_kind="prediction", output_words=words,
        model_name="canonical model" if kind == "canonical" else "random games",
        reference=f"average over {B} background rows", index=list(range(N)), data=rows.data, codes=rows.codes,
        categorical=rows.categorical, categories=rows.categories,
        prediction=np.array([e.prediction for e in expls]), baseline=np.array([e.baseline for e in expls]),
        efficiency_gap=np.array([e.efficiency_gap for e in expls]),
        roundoff_floor=np.array([e.roundoff_floor for e in expls]),
        values=stack("values"), raw_values=stack("raw_values"), alone=stack("alone"),
        full_context=stack("full_context"), pairs_part=stack("pairs_part"), higher_part=stack("higher_part"),
        standard_error=None, pairs=pairs, diagnostics=records,
        verdict_context=VerdictContext(plan=plan, feature_names=tuple(rows.names), output_kind="prediction",
                                       output_dtype="float64", background_rows=B, assume_order=None,
                                       dependence=None),
        verdict=set_verdict(records, plan.method, plan.params), guarantees=guarantees, n_model_calls=calls,
        n_predictions=N * m * B, provenance=dict(e0.provenance, n_rows=N, kind=kind, data_seed=seed))
