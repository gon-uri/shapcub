"""Behaviour of ``ExplanationSet``: the ``SetBuilder`` that copies explained
rows into columns, row rebuild, row selection, echo, display strings, frames, shap export and cohorts.

Pure numpy except ``to_pandas`` and ``to_shap`` (optional imports). Nothing here calls a model: every
function reads the columns of a set. Sibling modules (``diagnostics``,
``reductions``) are imported inside the functions that need them.
"""
from __future__ import annotations

import dataclasses
import difflib
from typing import Any, Mapping, Sequence

import numpy as np

from ._common import (G_ALL, G_ORDER, RowSelector, Tier, feature_index, fmt_int, fmt_levels, fmt_value,
                      optional_import,
                      pair_tier, parse_method, rule_words)
from . import explanation as _X
from ._types import (CHECK_BITS, DIAGNOSTICS_DTYPE, Explanation, ExplanationSet, OutputWords, PairStore, Plan,
                     VerdictContext, _owner)

__all__ = ["ExplanationSet", "SetBuilder", "row", "select", "echo", "display", "to_pandas", "to_shap", "shap_data",
           "cohort"]

_PAIR_KINDS = ("index", "absent", "present")
_SUM_KEYS = tuple(f"sum_{p}{k}" for k in _PAIR_KINDS for p in ("", "abs_")) + ("n_positive", "n_negative")
_FRAME_KINDS = ("wide", "long", "rows", "importance", "pairs")
_INDENT = " " * 14  # echo continuation lines align with the value column


# ------------------------------------------------------------------ what a method provides
def _hermite_ab(plan: Plan) -> tuple[int, int] | None:
    if not plan.method.startswith("hermite("):
        return None
    p = plan.params if "a" in plan.params and "b" in plan.params else parse_method(plan.method)[1]
    return int(p["a"]), int(p["b"])


def _has_split(plan: Plan) -> bool:
    """dg0 (hence pairs_part and higher_part) is available: enumeration, hybrid, H(a >= 2, b)."""
    ab = _hermite_ab(plan)
    return plan.method in ("enumeration", "hybrid") or (ab is not None and ab[0] >= 2)


def _has_pairs(plan: Plan) -> bool:
    """A pair index is computed: enumeration, hybrid, H(a >= 2, b >= 2), unless the plan says none."""
    if plan.pair_storage == "none" or plan.n < 2:
        return False
    ab = _hermite_ab(plan)
    return plan.method in ("enumeration", "hybrid") or (ab is not None and min(ab) >= 2)


def _pair_rule(plan: Plan) -> str:
    """pair_index_rule for the plan's method."""
    if plan.method == "enumeration":
        return "exact"
    if plan.n == 2:
        return "row-sum"
    if plan.method == "hybrid" and plan.n <= 256:
        return "simpson+projection"
    return "trapezoid+projection"


def _noisy_rows(records: np.ndarray) -> np.ndarray:
    """bool (N,): rows in which check D0 fired (the model's output was not repeatable)."""
    return (np.asarray(records["fired"]).astype(np.int64) & CHECK_BITS["D0"]) != 0


def _set_guarantees(plan: Plan, tier: Tier, rule: str | None, has_split: bool,
                    records: np.ndarray | None = None) -> dict[str, str]:
    """Field -> guarantee label for the fields a set of this plan and tier keeps; with ``records``,
    every label is replaced by the not-repeatable label when check D0 fired in any row (a set-level
    label says exact only if no row was demoted; each row keeps its own label, see row())."""
    g = _plain_guarantees(plan, tier, rule, has_split)
    if records is not None and len(records) and _noisy_rows(records).any():
        return {k: _X._G_NOISY for k in g}
    return g


def _base_guarantees(es: ExplanationSet) -> dict[str, str]:
    """The set's labels before any demotion (those of a row in which D0 did not fire)."""
    if _X._G_NOISY not in es.guarantees.values():
        return dict(es.guarantees)
    g = _plain_guarantees(es.plan, es.pairs.tier, es.pairs.rule, es.pairs_part is not None)
    return {k: v for k, v in g.items() if k in es.guarantees}


def _plain_guarantees(plan: Plan, tier: Tier, rule: str | None, has_split: bool) -> dict[str, str]:
    val = plan.guarantee.label
    g = {"prediction": G_ALL, "baseline": G_ALL, "efficiency_gap": G_ALL, "values": val, "raw_values": val,
         "alone": G_ALL, "full_context": G_ALL}
    if has_split:
        g.update(pairs_part=G_ALL, higher_part=val)
    if tier == "full":
        g.update(pair_absent=G_ALL, pair_present=G_ALL)
    if tier in ("full", "index"):
        g["pair_index"] = G_ALL if rule in ("exact", "row-sum") else G_ORDER(3)
    return g


# ------------------------------------------------------------------ builder
_ROW_FIELDS = ("values", "raw_values", "alone", "full_context")   # (N, n) float64, always
_SCALARS = ("prediction", "baseline", "efficiency_gap", "roundoff_floor")


class SetBuilder:
    """Only production path of ExplanationSet: rows added in order (or as loaded chunks), then finished.

    Per-feature fields are copied in float64 (bit-identical to the rows). Pair tables are kept as
    float32 in the tier ``pair_tier`` chooses; pair sums are float64 from the float64 row values, per
    chunk of ``chunk_rows`` rows in row order, combined in chunk order at ``finish``."""

    def __init__(self, plan: Plan, n_rows: int, *, names: Sequence[str], groups, is_group: np.ndarray,
                 categorical: np.ndarray, categories: Mapping[str, Sequence[str]], index: Sequence[Any],
                 output_name: str, output_kind: str, output_words: OutputWords, model_name: str,
                 reference: str, verdict_context: VerdictContext, provenance: Mapping[str, Any],
                 max_result_memory: int | str = "512MB", chunk_rows: int = 100) -> None:
        """Allocate the columns and the PairStore of the tier pair_tier(...)."""
        n, N = len(names), int(n_rows)
        if n != plan.n:
            raise ValueError(f"{n} names for a plan of {plan.n} players")
        if N < 1:
            raise ValueError("a data set needs at least one row to explain")
        if len(index) != N:
            raise ValueError(f"{len(index)} row labels for {N} rows")
        if int(chunk_rows) < 1:
            raise ValueError("chunk_rows must be at least 1")
        self.plan, self.n, self.n_rows, self.chunk_rows = plan, n, N, int(chunk_rows)
        self._desc = dict(feature_names=[str(s) for s in names],
                          groups=None if groups is None else {k: list(v) for k, v in groups.items()},
                          is_group=np.asarray(is_group, dtype=bool).copy(), plan=plan, output_name=output_name,
                          output_kind=output_kind, output_words=output_words, model_name=model_name,
                          reference=reference, index=list(index),
                          categorical=np.asarray(categorical, dtype=bool).copy(),
                          categories={k: list(v) for k, v in categories.items()},
                          verdict_context=verdict_context, provenance=dict(provenance))
        self.has_split = _has_split(plan)
        self.has_se = plan.method == "permutation"
        self.tier: Tier = pair_tier(n, N, max_result_memory, _has_pairs(plan))
        self.rule = None if self.tier == "none" else _pair_rule(plan)
        self.P = n * (n - 1) // 2
        cols = list(_ROW_FIELDS) + (["pairs_part", "higher_part"] if self.has_split else []) + (
            ["standard_error"] if self.has_se else [])
        self._cols: dict[str, np.ndarray] = {c: np.full((N, n), np.nan) for c in cols}
        self._cols.update({c: np.full(N, np.nan) for c in _SCALARS})
        self._cols["data"] = np.full((N, n), np.nan)
        self._cols["codes"] = np.full((N, n), -1, dtype=np.int32)
        self._cols["diagnostics"] = np.zeros(N, dtype=DIAGNOSTICS_DTYPE)
        kept = {"full": _PAIR_KINDS, "index": ("index",)}.get(self.tier, ())
        self._tables = {k: np.zeros((N, self.P), dtype=np.float32) for k in kept}
        self._filled = np.zeros(N, dtype=bool)
        self._chunk_sums: dict[int, dict[str, np.ndarray]] = {}
        self._open: int | None = None                      # start of a chunk whose rows are being added
        self._acc: dict[str, np.ndarray] = {}              # its running pair sums and counts
        self._iu, self._ju = np.triu_indices(n, 1)

    # -- chunk geometry
    def _chunk_of(self, row: int) -> tuple[int, int]:
        start = row - row % self.chunk_rows
        return start, min(start + self.chunk_rows, self.n_rows)

    def _check_chunk(self, start: int, stop: int) -> None:
        if not (0 <= start < self.n_rows and start % self.chunk_rows == 0
                and stop == min(start + self.chunk_rows, self.n_rows)):
            raise ValueError(f"rows [{start}, {stop}) are not a chunk of {self.chunk_rows} rows of {self.n_rows}")

    def _chunk_keys(self) -> list[str]:
        keys = list(self._cols) + [f"pair_{k}" for k in self._tables]
        if self.tier != "none":
            keys += list(_SUM_KEYS)
        return keys

    def add(self, row: int, expl: Explanation, *, data: np.ndarray, codes: np.ndarray) -> None:
        """Copy one row (rows arrive in increasing order); pair tables to float32; chunk sums in float64."""
        r = int(row)
        if not 0 <= r < self.n_rows:
            raise IndexError(f"row {r} is out of range for {self.n_rows} rows")
        if self._filled[r]:
            raise ValueError(f"row {r} was already added")
        start, stop = self._chunk_of(r)
        if r > start and not self._filled[r - 1]:
            raise ValueError(f"row {r} arrived before row {r - 1}; rows are added in increasing order")
        if self._open is not None and self._open != start:
            raise ValueError(f"row {r} arrived before the rows of the chunk starting at row {self._open} were all added")
        if len(expl.values) != self.n:
            raise ValueError(f"the explanation has {len(expl.values)} players, the set {self.n}")
        if self.has_split and expl.pairs_part is None:
            raise ValueError(f"row {r} has no order split, but method {self.plan.method} provides one")
        if self.tier != "none":
            if expl.pair_index is None or expl.pair_absent is None or expl.pair_present is None:
                raise ValueError(f"row {r} has no pair tables, but pair storage tier '{self.tier}' needs them")
            if expl.pair_index_rule != self.rule:
                raise ValueError(f"row {r} has pair index rule {expl.pair_index_rule!r}, the plan {self.rule!r}")
        for c in self._cols:
            if c not in ("data", "codes", "diagnostics"):
                self._cols[c][r] = getattr(expl, c)
        self._cols["data"][r] = np.asarray(data, dtype=np.float64)
        self._cols["codes"][r] = np.asarray(codes, dtype=np.int32)
        self._cols["diagnostics"][r] = expl.diagnostics
        if self.tier != "none":
            packed = {k: np.asarray(getattr(expl, "pair_" + k), dtype=np.float64)[self._iu, self._ju]
                      for k in _PAIR_KINDS}
            self._accumulate(r == start, packed)
            for k, t in self._tables.items():
                t[r] = packed[k].astype(np.float32)
            if r == stop - 1:
                self._chunk_sums[start] = self._acc
        self._filled[r] = True
        self._open = None if r == stop - 1 else start

    def _accumulate(self, first: bool, packed: dict[str, np.ndarray]) -> None:
        """Add one row's float64 pair values to the open chunk's sums, in row order."""
        row = {}
        for kind, v in packed.items():
            row[f"sum_{kind}"], row[f"sum_abs_{kind}"] = v, np.abs(v)
        row["n_positive"] = (packed["index"] > 0).astype(np.int64)
        row["n_negative"] = (packed["index"] < 0).astype(np.int64)
        if first:
            self._acc = {k: v.copy() for k, v in row.items()}
        else:
            for k, v in row.items():
                self._acc[k] += v

    def export_chunk(self, start: int, stop: int) -> dict[str, np.ndarray]:
        """Columns of rows [start, stop) plus that chunk's pair sums, for the checkpoint."""
        self._check_chunk(start, stop)
        if not self._filled[start:stop].all():
            raise ValueError(f"rows [{start}, {stop}) are not all added yet")
        out = {c: a[start:stop].copy() for c, a in self._cols.items()}
        out.update({f"pair_{k}": t[start:stop].copy() for k, t in self._tables.items()})
        if self.tier != "none":
            out.update({k: v.copy() for k, v in self._chunk_sums[start].items()})
        return out

    def load_chunk(self, start: int, stop: int, columns: Mapping[str, np.ndarray]) -> None:
        """Insert a chunk read from a checkpoint (exact inverse of export_chunk)."""
        self._check_chunk(start, stop)
        expected = self._chunk_keys()
        missing, extra = set(expected) - set(columns), set(columns) - set(expected)
        if missing or extra:
            raise ValueError(f"checkpoint chunk [{start}, {stop}) does not match this run: missing "
                             f"{sorted(missing) or 'none'}, unexpected {sorted(extra) or 'none'}")
        if self._filled[start:stop].any():
            raise ValueError(f"rows [{start}, {stop}) were already added")
        k = stop - start
        want = {c: ((k,) + a.shape[1:], a.dtype) for c, a in self._cols.items()}
        want.update({f"pair_{kind}": ((k, self.P), np.dtype(np.float32)) for kind in self._tables})
        if self.tier != "none":
            want.update({key: ((self.P,), np.dtype(np.int64 if key.startswith("n_") else np.float64))
                         for key in _SUM_KEYS})
        for key, (shape, dtype) in want.items():
            v = np.asarray(columns[key])
            if v.shape != shape or v.dtype != dtype:
                raise ValueError(f"checkpoint array {key} has shape {v.shape} and dtype {v.dtype}, "
                                 f"expected {shape} and {dtype}")
        for c, a in self._cols.items():
            a[start:stop] = columns[c]
        for kind, t in self._tables.items():
            t[start:stop] = columns[f"pair_{kind}"]
        if self.tier != "none":
            self._chunk_sums[start] = {key: np.array(columns[key]) for key in _SUM_KEYS}
        self._filled[start:stop] = True

    def _pair_store(self) -> PairStore:
        if self.tier == "none":
            return PairStore(n=self.n, n_rows=self.n_rows, tier="none", rule=None)
        parts = [self._chunk_sums[s] for s in sorted(self._chunk_sums)]
        comb = {key: np.sum(np.stack([p[key] for p in parts]), axis=0) for key in parts[0]}
        sums = {kind[4:]: comb[kind] for kind in comb if kind.startswith("sum_")}
        return PairStore(n=self.n, n_rows=self.n_rows, tier=self.tier, rule=self.rule,
                         index=self._tables.get("index"), absent=self._tables.get("absent"),
                         present=self._tables.get("present"), sums=sums,
                         n_positive=comb["n_positive"], n_negative=comb["n_negative"])

    def finish(self, *, n_model_calls: int, n_predictions: int) -> ExplanationSet:
        """Combine chunk sums in chunk order, summarize the verdicts, assemble the set."""
        if not self._filled.all():
            missing = np.flatnonzero(~self._filled)
            raise ValueError(f"{len(missing):,} rows were not added (first: row {int(missing[0])})")
        _diag = _owner("diagnostics")
        records = self._cols["diagnostics"]
        d = self._desc
        verdict = _diag.summarize(records, d["verdict_context"], d["index"])
        c = self._cols
        return ExplanationSet(
            **{k: d[k] for k in ("feature_names", "groups", "is_group", "plan", "output_name", "output_kind",
                                 "output_words", "model_name", "reference", "index")},
            data=c["data"], codes=c["codes"], categorical=d["categorical"], categories=d["categories"],
            prediction=c["prediction"], baseline=c["baseline"], efficiency_gap=c["efficiency_gap"],
            roundoff_floor=c["roundoff_floor"], values=c["values"], raw_values=c["raw_values"],
            alone=c["alone"], full_context=c["full_context"], pairs_part=c.get("pairs_part"),
            higher_part=c.get("higher_part"), standard_error=c.get("standard_error"), pairs=self._pair_store(),
            diagnostics=records, verdict_context=d["verdict_context"], verdict=verdict,
            guarantees=_set_guarantees(self.plan, self.tier, self.rule, self.has_split, records),
            n_model_calls=int(n_model_calls), n_predictions=int(n_predictions), provenance=d["provenance"])


# ------------------------------------------------------------------ rows and subsets
def _feature_values(es: ExplanationSet, i: int) -> np.ndarray:
    """(n,) object: float for numeric players, the category string for coded ones, None if missing."""
    out = np.empty(len(es.feature_names), dtype=object)
    for j, name in enumerate(es.feature_names):
        code = int(es.codes[i, j])
        if code >= 0:
            out[j] = es.categories[name][code]
        elif es.is_group[j] or name in es.categories:
            out[j] = None
        else:
            out[j] = float(es.data[i, j])
    return out


def row(es: ExplanationSet, i: int) -> Explanation:
    """Explanation of row i rebuilt from the columns. Fields keep the
    set's guarantees; levels, raw pair indices and coalition tables are not kept for rows of a set."""
    N = len(es)
    if not -N <= int(i) < N:
        raise IndexError(f"row {i} is out of range for {N:,} rows")
    i = int(i) % N
    p = es.pairs
    tables = {}
    for kind in _PAIR_KINDS:
        t = getattr(p, kind)
        tables[kind] = None if t is None else p.table(i, kind)
    opt = lambda a: None if a is None else a[i].copy()  # noqa: E731
    B = es.verdict_context.background_rows
    expl = Explanation(
        feature_names=list(es.feature_names), feature_values=_feature_values(es, i),
        display_values=[str(s) for s in _display(es, np.array([i]), np.arange(len(es.feature_names)))[0]],
        groups=None if es.groups is None else {k: list(v) for k, v in es.groups.items()},
        output_name=es.output_name, output_kind=es.output_kind, output_words=es.output_words,
        model_name=es.model_name, reference=es.reference, method=es.plan.method, plan=es.plan,
        n_evaluations=es.plan.n_evaluations, n_predictions=es.plan.n_evaluations * B, n_model_calls=None,
        background_rows=B, prediction=float(es.prediction[i]), baseline=float(es.baseline[i]),
        values=es.values[i].copy(), raw_values=es.raw_values[i].copy(),
        efficiency_gap=float(es.efficiency_gap[i]), roundoff_floor=float(es.roundoff_floor[i]),
        alone=es.alone[i].copy(), full_context=es.full_context[i].copy(), pairs_part=opt(es.pairs_part),
        higher_part=opt(es.higher_part), pair_absent=tables["absent"], pair_present=tables["present"],
        pair_index=tables["index"], pair_index_rule=None if tables["index"] is None else p.rule,
        pair_index_raw={}, levels={}, standard_error=opt(es.standard_error), diagnostics=es.diagnostics[i].copy(),
        verdict=es.row_verdict(i), guarantees={}, provenance=dict(es.provenance), row_label=es.index[i])
    base = {k: v for k, v in _base_guarantees(es).items() if getattr(expl, k, None) is not None}
    expl.guarantees = _X._demote(base, es.diagnostics[i])
    return expl


def _row_ids(N: int, rows: RowSelector) -> np.ndarray:
    if isinstance(rows, (bool, np.bool_)):
        raise TypeError("rows are selected by an int, a slice, a list of ints or a boolean mask")
    if isinstance(rows, slice):
        return np.arange(N)[rows]
    sel = np.asarray(rows)
    if sel.size == 0:
        return np.zeros(0, dtype=np.intp)
    if sel.dtype == bool:
        if sel.shape != (N,):
            raise IndexError(f"a boolean mask needs {N:,} entries, not {sel.shape[0]:,}")
        return np.flatnonzero(sel)
    if sel.ndim != 1 or not np.issubdtype(sel.dtype, np.integer):
        raise TypeError("rows are selected by an int, a slice, a list of ints or a boolean mask")
    out_of_range = (sel < -N) | (sel >= N)
    if out_of_range.any():
        raise IndexError(f"row {int(sel[out_of_range][0])} is out of range for {N:,} rows")
    return sel % N


def select(es: ExplanationSet, rows: RowSelector) -> ExplanationSet:
    """Set of the selected rows (slice, int list or bool mask), in the order given. Per-row fields are
    sliced; the pair store follows PairStore.select (sums of a subset only from kept tables); the set
    verdict is summarised again for the subset. n_model_calls stays the run's total (calls are shared
    by rows); n_predictions counts the selected rows' own predictions."""
    N = len(es)
    ids = _row_ids(N, rows)
    if len(ids) == N and np.array_equal(ids, np.arange(N)):
        verdict = es.verdict
    else:
        verdict = _owner("diagnostics").summarize(es.diagnostics[ids], es.verdict_context,
                                                  [es.index[k] for k in ids])
    cut = lambda a: None if a is None else a[ids].copy()  # noqa: E731
    per_row = ("data", "codes", "prediction", "baseline", "efficiency_gap", "roundoff_floor", "values",
               "raw_values", "alone", "full_context", "pairs_part", "higher_part", "standard_error", "diagnostics")
    return dataclasses.replace(
        es, index=[es.index[k] for k in ids], pairs=es.pairs.select(ids), verdict=verdict,
        n_predictions=len(ids) * es.plan.n_evaluations * es.verdict_context.background_rows,
        groups=None if es.groups is None else {k: list(v) for k, v in es.groups.items()},
        guarantees=_subset_guarantees(es, ids), provenance=dict(es.provenance),
        **{f: cut(getattr(es, f)) for f in per_row})


def _subset_guarantees(es: ExplanationSet, ids: np.ndarray) -> dict[str, str]:
    """Labels of a subset: demoted only if check D0 fired in one of its rows."""
    base = _base_guarantees(es)
    if len(ids) and _noisy_rows(es.diagnostics[ids]).any():
        return {k: _X._G_NOISY for k in base}
    return base


def cohort(es: ExplanationSet, labels) -> dict[str, ExplanationSet]:
    """Sets of the rows sharing a label, in order of first appearance. ``labels``: N labels, or a column
    (name or position, through feature_index) whose display strings are the labels."""
    N = len(es)
    if isinstance(labels, (str, int, np.integer)) and not isinstance(labels, (bool, np.bool_)):
        j = feature_index(labels, es.feature_names)
        keys = [str(s) for s in _display(es, np.arange(N), np.array([j]))[:, 0]]
    else:
        lab = np.asarray(labels, dtype=object).reshape(-1)
        if lab.shape[0] != N:
            raise ValueError(f"cohort needs {N:,} labels (one per row) or a column name, not {lab.shape[0]:,} labels")
        keys = [str(s) for s in lab]
    groups: dict[str, list[int]] = {}
    for r, k in enumerate(keys):
        groups.setdefault(k, []).append(r)
    return {k: select(es, ids) for k, ids in groups.items()}


# ------------------------------------------------------------------ display, echo
def display(es: ExplanationSet) -> np.ndarray:
    """(N, n) str: category strings untruncated for coded players, fmt_value(., 3) for numbers, 'nan' for
    missing values."""
    return _display(es, np.arange(len(es)), np.arange(len(es.feature_names)))


def _display(es: ExplanationSet, ids: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """display() restricted to the rows `ids` and the columns `cols`."""
    data, codes = es.data[np.ix_(ids, cols)], es.codes[np.ix_(ids, cols)]
    out = np.empty(data.shape, dtype=object)
    numeric = codes < 0
    uniq, inv = np.unique(data[numeric], return_inverse=True)
    out[numeric] = np.array([fmt_value(float(v), 3) for v in uniq], dtype=object)[inv.reshape(-1)]
    for j, name in enumerate(es.feature_names[c] for c in cols):
        coded = ~numeric[:, j]
        if coded.any():
            cats = np.asarray(list(es.categories[name]), dtype=object)
            out[coded, j] = cats[codes[coded, j]]
    return out.astype(str)


def _status(fired: int) -> str:
    """Row status from the fired bits."""
    if fired & CHECK_BITS["D0"]:
        return "warning"
    if fired & CHECK_BITS["D4"]:
        return "fallback"
    return "warning" if fired else "no_warning"


def _plural(k: int, word: str) -> str:
    return f"{fmt_int(k)} {word}" + ("" if k == 1 else "s")


def _echo_label(es: ExplanationSet) -> str:
    """The values' label for the echo; for a demoted set, how many rows were not repeatable."""
    label = es.guarantees.get("values", es.plan.guarantee.label)
    if label != _X._G_NOISY:
        return label
    k = int(_noisy_rows(es.diagnostics).sum())
    return f"no guarantee: output not repeatable in {fmt_int(k)} of {fmt_int(len(es))} rows"


def echo(es: ExplanationSet) -> str:
    """Echo: what was explained, reference, size, method with its guarantee label
    and cost, the set verdict's status, next steps."""
    N, n, plan = len(es), len(es.feature_names), es.plan
    words = es.output_words
    v = es.verdict
    if v.n_warned:
        counts = ", ".join(f"{cid}: {fmt_int(c)}" for cid, c in v.counts.items())
        status = f"WARNING: {fmt_int(v.n_warned)} of {fmt_int(N)} rows warned ({counts}); see .verdict"
    else:
        status = v.headline
    # the two mean levels with one number of decimals (fmt_levels), as the global titles and text
    lv = fmt_levels([float(np.mean(es.prediction)), float(np.mean(es.baseline))]) if N else ["–", "–"]
    nxt = ".plot()   .plot.dependence(name)   " + ("" if es.pairs.tier == "none" else ".plot.interactions()   ")
    lines = [
        f"ExplanationSet · {_X._what(es.model_name, words.label)} ({words.units})",
        f"  reference   {es.reference} = {lv[1]} ({_X.removal_words(es)})",
        f"  explained   {_plural(N, 'row')}, {_plural(n, 'feature')} · mean prediction {lv[0]}",
        f"  method      {rule_words(plan.method, plan.params, 'plan')}, {_echo_label(es)} · "
        f"{_plural(plan.n_evaluations, 'coalition')} per row,",
        f"{_INDENT}{_plural(es.n_predictions, 'prediction')}{_X.repeat_clause(plan, N)}, "
        f"{_plural(es.n_model_calls, 'model call')}",
        f"  status      {status}",
        f"  next        {nxt}.text()   [i]",
    ]
    return _X.wrap_echo(lines)


# ------------------------------------------------------------------ conversions
def _no_kw(kind: str, kw: Mapping[str, Any]) -> None:
    if kw:
        raise TypeError(f"to_pandas({kind!r}) takes no options; got {', '.join(sorted(kw))}")


def to_pandas(es: ExplanationSet, kind: str = "wide", **kw):
    """DataFrame ('wide', 'long', 'rows'; 'importance' and 'pairs' from reductions);
    attrs['guarantees'] maps each labelled column to its guarantee label."""
    if kind not in _FRAME_KINDS:
        near = difflib.get_close_matches(str(kind), _FRAME_KINDS, n=1, cutoff=0.0)
        hint = f"; did you mean {near[0]!r}?" if near else ""
        raise ValueError(f"unknown kind {kind!r}{hint} (kinds: {', '.join(_FRAME_KINDS)})")
    if kind in ("importance", "pairs"):
        _red = _owner("reductions")
        return (_red.importance_frame if kind == "importance" else _red.pairs_frame)(es, **kw)
    _no_kw(kind, kw)
    pd = optional_import("pandas", "pandas")
    g = es.guarantees
    names = list(es.feature_names)
    if kind == "wide":
        df = pd.DataFrame(es.values.copy(), index=pd.Index(list(es.index)), columns=names)
        df.attrs["guarantees"] = {c: g["values"] for c in names}
        return df
    if kind == "rows":
        fired = es.diagnostics["fired"].astype(np.int64)
        checks = [", ".join(cid for cid, bit in CHECK_BITS.items() if f & bit) for f in fired]
        df = pd.DataFrame({"prediction": es.prediction.copy(), "baseline": es.baseline.copy(),
                           "gap": es.efficiency_gap.copy(), "status": [_status(int(f)) for f in fired],
                           "warned_checks": checks}, index=pd.Index(list(es.index)))
        df.attrs["guarantees"] = {"prediction": g["prediction"], "baseline": g["baseline"],
                                  "gap": g["efficiency_gap"]}
        return df
    N, n = es.values.shape
    cols: dict[str, Any] = {"row": np.repeat(np.asarray(es.index, dtype=object), n),
                            "feature": np.tile(np.asarray(names, dtype=object), N),
                            "value_display": display(es).reshape(-1), "data": es.data.reshape(-1).copy(),
                            "value": es.values.reshape(-1).copy(), "alone": es.alone.reshape(-1).copy()}
    labels = {"value": g["values"], "alone": g["alone"]}
    if es.pairs_part is not None:
        cols.update(pairs=es.pairs_part.reshape(-1).copy(), larger_groups=es.higher_part.reshape(-1).copy())
        labels.update(pairs=g["pairs_part"], larger_groups=g["higher_part"])
    if es.standard_error is not None:
        cols["standard_error"] = es.standard_error.reshape(-1).copy()
    df = pd.DataFrame(cols)
    df.attrs["guarantees"] = labels
    return df


def shap_data(es: ExplanationSet) -> tuple[np.ndarray, np.ndarray]:
    """(data, display_data) of the 2-D export in shap's convention: ``data`` (N, n) float with
    the integer category code of a coded player (its index in ``es.categories``) and the number of a
    numeric one, NaN for missing values and groups; ``display_data`` (N, n) object with the original
    values: floats for numbers, category strings for coded players, display strings for groups."""
    coded = es.codes >= 0
    data = np.where(coded, es.codes.astype(np.float64), es.data)
    data[:, np.asarray(es.is_group, dtype=bool)] = np.nan
    shown = display(es)
    out = np.empty(data.shape, dtype=object)
    for j, name in enumerate(es.feature_names):
        if es.is_group[j]:
            out[:, j] = shown[:, j]
        elif coded[:, j].any() or name in es.categories:
            col = shown[:, j].astype(object)
            col[~coded[:, j]] = "nan"           # a missing category: no code, shown as missing
            out[:, j] = col
        else:
            out[:, j] = es.data[:, j].astype(object)
    return data, out


def to_shap(es: ExplanationSet):
    """2-D shap.Explanation (N, n): values, baselines, data and display_data in shap's convention
    (``shap_data``), feature names. The output label is passed as a plain string: shap reads a list of
    output names as an output axis, and a row slice ``s[i]`` then keeps all N base values
    (shap.plots.waterfall fails)."""
    shap = optional_import("shap", "shap")
    data, shown = shap_data(es)
    return shap.Explanation(es.values.copy(), base_values=es.baseline.copy(), data=data,
                            display_data=shown, feature_names=list(es.feature_names),
                            output_names=es.output_label,
                            error_std=None if es.standard_error is None else es.standard_error.copy())
