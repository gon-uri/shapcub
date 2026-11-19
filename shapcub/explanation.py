"""Behaviour of ``Explanation``: construction with adjustment and order split, the
echo, the table, pandas frames and the shap / shapiq conversions. numpy only at module level;
pandas, shap and shapiq are imported inside the functions that need them.

Guarantees of what is built here: ``alone``, ``full_context``, ``pairs_part``, the pair ends,
``prediction``, ``baseline`` and ``efficiency_gap`` are exact for every model; ``values``,
``raw_values`` and ``higher_part`` carry the method's label; the order split itself is exact
(``higher_part`` has exactly the error of ``values``).
"""
from __future__ import annotations

import math
import re
import textwrap
import warnings
from itertools import combinations
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from . import _types
from ._common import (G_ALL, G_ORDER, OutputWords, ShapcubWarning, _fmt_difference, class_order, fmt_fixed,
                      fmt_int, fmt_levels, fmt_sig, guarantee_for, optional_import, rule_words, to_jsonable)
from ._types import CHECK_BITS, Explanation, Floors, Plan, Quantities, Verdict
from . import style as _style

if TYPE_CHECKING:
    from .evaluation import CoalitionStore
    from .rules import CubatureResult

__all__ = ["Explanation", "order_split", "build_explanation", "echo", "table_text", "to_pandas", "to_shap",
           "to_shap_interactions", "to_shapiq", "to_dict", "feature_order", "row_labels", "is_game",
           "removal_words", "wrap_echo", "shap_data"]

_MINUS = "−"
_TABLE_ALL_ROWS = 20      # all rows if n <= 20, else top 15 + remainder
_TABLE_TOP = 15
_LEVEL_METHOD = "hybrid"  # only the hybrid keeps its nested levels
_PAIR_COLUMNS = ("absent", "present", "index")
_RAW_PAIR_RULES = ("trapezoid", "simpson")   # extra pair-frame columns index_trapezoid, index_simpson
ECHO_WIDTH = 100          # every echo (repr) wraps at 100 columns
ECHO_INDENT = " " * 14    # continuation lines align with the value column
# When check D0 fires (the model's output is not repeatable) no label may say
# exact; every guarantee label of the explanation is replaced by this one (the single place: demote)
_G_NOISY = "not repeatable: no guarantee"


# ------------------------------------------------------------------ construction
def order_split(values: np.ndarray, q: Quantities) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """(alone, pairs_part, higher_part): a, d0/2 and values - a - d0/2.

    alone and pairs_part are exact for every model; higher_part has exactly the error of `values`.
    Without dg0 (H(1,b), permutation, trivial) the last two are None.
    """
    alone = np.asarray(q.alone, dtype=np.float64).copy()
    if q.dg0 is None:
        return alone, None, None
    pairs_part = 0.5 * np.asarray(q.dg0, dtype=np.float64)
    higher = np.asarray(values, dtype=np.float64) - alone - pairs_part
    return alone, pairs_part, higher


def _guarantees(method: str, params: Mapping[str, Any], q: Quantities, *, has_split: bool,
                has_raw_pairs: bool) -> dict[str, str]:
    """Field name -> guarantee label for every labelled field that is present."""
    val = guarantee_for(method, params).label
    g = {"prediction": G_ALL, "baseline": G_ALL, "efficiency_gap": G_ALL, "values": val, "raw_values": val,
         "alone": G_ALL, "full_context": G_ALL}
    if has_split:
        g.update(pairs_part=G_ALL, higher_part=val)
    if q.pair_absent is not None:
        g["pair_absent"] = G_ALL
    if q.pair_present is not None:
        g["pair_present"] = G_ALL
    if q.pair_index is not None:
        exact_index = method == "enumeration" or q.pair_index_rule == "row-sum"
        g["pair_index"] = G_ALL if exact_index else G_ORDER(3)
    if has_raw_pairs:
        g["pair_index_raw"] = G_ORDER(3)
    return g


def _not_repeatable(record: Any) -> bool:
    """True when check D0 fired in this diagnostics record."""
    return record is not None and bool(int(record["fired"]) & CHECK_BITS["D0"])


def _demote(guarantees: Mapping[str, str], record: Any) -> dict[str, str]:
    """The guarantee labels a row may carry: unchanged, or every one replaced by _G_NOISY when check
    D0 fired in its record (the model's output is not repeatable, so nothing is exact)."""
    if _not_repeatable(record):
        return {k: _G_NOISY for k in guarantees}
    return dict(guarantees)


def build_explanation(*, plan: Plan, store: "CoalitionStore", result: "CubatureResult", q: Quantities,
                      verdict: Verdict, record: np.void, floors: Floors, column: int,
                      names: Sequence[str], feature_values: np.ndarray,
                      display_values: Sequence[str] | None, groups: Mapping[str, Sequence[str]] | None,
                      output_name: str, output_kind: str, output_words: OutputWords, model_name: str,
                      reference: str, adjust: bool, provenance: Mapping[str, Any]) -> Explanation:
    """The only constructor used by api: adjustment, order split, guarantees, levels
    and provenance. Raw rule output stays in ``raw_values``; ``values`` = raw - G/n when ``adjust``."""
    n = len(names)
    raw = np.asarray(result.values, dtype=np.float64).reshape(n).copy()
    prediction = float(store.v_grand[column])
    baseline = float(store.v_empty[column])
    gap = float(raw.sum() - (prediction - baseline))
    values = raw - gap / n if adjust else raw.copy()
    alone, pairs_part, higher = order_split(values, q)
    raw_pairs = {k: np.asarray(v, dtype=np.float64) for k, v in
                 (("trapezoid", q.pair_trapezoid), ("simpson", q.pair_simpson)) if v is not None}
    levels: dict[str, np.ndarray] = {}
    if plan.method == _LEVEL_METHOD and result.levels:
        levels = {lev.rule: np.asarray(lev.values, dtype=np.float64).copy() for lev in result.levels}
    se = result.params.get("standard_error") if plan.method == "permutation" else None
    m = int(store.coalitions().shape[0])
    words = _types.to_dict(output_words)
    prov: dict[str, Any] = {
        "shapcub": _package_version(), "numpy": np.__version__, "method": plan.method,
        "params": dict(plan.params), "n_evaluations": m, "background_rows": plan.background_rows,
        "background_sha1": None, "output_words": words, "adjust": bool(adjust), "model": model_name,
    }
    prov.update(provenance)
    coalitions = store.coalitions()
    return Explanation(
        feature_names=[str(s) for s in names],
        feature_values=_object_vector(feature_values, n),
        display_values=None if display_values is None else [str(s) for s in display_values],
        groups=None if groups is None else {str(k): [str(c) for c in v] for k, v in groups.items()},
        output_name=output_name, output_kind=output_kind, output_words=output_words, model_name=model_name,
        reference=reference, method=plan.method, plan=plan, n_evaluations=m,
        n_predictions=m * int(plan.background_rows), n_model_calls=int(store.n_model_calls),
        background_rows=int(plan.background_rows), prediction=prediction, baseline=baseline,
        values=values, raw_values=raw, efficiency_gap=gap, roundoff_floor=float(floors.G),
        alone=alone, full_context=np.asarray(q.full_context, dtype=np.float64).copy(),
        pairs_part=pairs_part, higher_part=higher,
        pair_absent=q.pair_absent, pair_present=q.pair_present, pair_index=q.pair_index,
        pair_index_rule=q.pair_index_rule, pair_index_raw=raw_pairs, levels=levels,
        standard_error=None if se is None else np.asarray(se, dtype=np.float64),
        diagnostics=record, verdict=verdict,
        guarantees=_demote(_guarantees(plan.method, plan.params, q, has_split=pairs_part is not None,
                                      has_raw_pairs=bool(raw_pairs)), record),
        provenance=prov, _coalitions=coalitions,
        _raw_table=np.asarray(store.raw, dtype=np.float64)[:, column].copy())


def _object_vector(items: Sequence[Any] | np.ndarray, n: int) -> np.ndarray:
    """(n,) object array of the given items, element by element: a tuple per group stays one entry
    (np.asarray would make an (n, k) array when every group has k columns)."""
    out = np.empty(n, dtype=object)
    items = list(items)
    if len(items) != n:
        raise ValueError(f"{len(items)} feature values for {n} players")
    for i, v in enumerate(items):
        out[i] = v
    return out


def _package_version() -> str:
    from . import __version__
    return __version__


# ------------------------------------------------------------------ shared helpers (also used by plots)
def feature_order(values: np.ndarray) -> np.ndarray:
    """Row order of every view and table: |value| descending, ties by index (stable)."""
    return np.argsort(-np.abs(np.asarray(values, dtype=np.float64)), kind="stable")


def row_labels(expl: Explanation, width: int = 20) -> list[str]:
    """'name = value' labels: names shortened without collisions, values cut at 12
    characters; groups read 'name = (k columns)'; names alone without instance values."""
    shorts = _style.unique_labels(expl.feature_names, width)
    groups = expl.groups or {}
    out = []
    for i, (name, short) in enumerate(zip(expl.feature_names, shorts)):
        if name in groups:
            value: str | None = f"({len(groups[name])} columns)"
        elif expl.display_values is not None:
            value = expl.display_values[i]
        else:
            value = None
        out.append(_style.name_value(short, value, name_width=max(width, len(short))))
    return out


def _fired(expl: Explanation, *ids: str) -> bool:
    bits = int(expl.diagnostics["fired"])
    return any(bits & CHECK_BITS[i] for i in ids)


def _plural(k: int, word: str) -> str:
    return f"{fmt_int(k)} {word}" + ("" if k == 1 else "s")


def _is_set_row(expl: Explanation) -> bool:
    return expl.row_label is not None and expl.n_model_calls is None


def _set_row_words(expl: Explanation) -> str:
    calls = expl.plan.n_model_calls
    tail = f" ({_plural(calls, 'model call')} in all)" if calls is not None else ""
    return f"row {expl.row_label} of a data set{tail}"


# ------------------------------------------------------------------ echo
def _status_short(v: Verdict) -> str:
    """Status line of the echo: the headline's first clause and '(see .verdict)' when warned."""
    if v.status == "no_warning":
        return v.headline
    first = v.headline.split(". ")[0].rstrip(".")
    return first.replace("; the values are approximate", "") + " (see .verdict)"


def is_game(obj: Any) -> bool:
    """True for a result of explain_game: provenance['game'] is True or the model name is 'game'
    (explain_game sets both)."""
    prov = getattr(obj, "provenance", None) or {}
    return prov.get("game") is True or getattr(obj, "model_name", None) == "game"


def removal_words(obj: Any) -> str:
    """How absent players are treated, for the echo's reference line."""
    return "players removed from the coalition" if is_game(obj) else "features replaced independently"


_BREAKS = re.compile(r"(?<=, )|(?<= · )|(?= \()")   # preferred break points of an echo line


def _wrap_line(line: str) -> list[str]:
    """One echo line wrapped at ECHO_WIDTH: breaks after ', ' or ' · ' or before ' (' when possible,
    else at spaces; continuation lines start at the value column."""
    if len(line) <= ECHO_WIDTH:
        return [line]
    out: list[str] = []
    cur = ""
    room = ECHO_WIDTH - len(ECHO_INDENT)
    tokens: list[str] = []
    for t in (t for t in _BREAKS.split(line) if t):
        # a piece longer than a line is split at spaces, so that the next piece can join its last
        # line (a long status sentence otherwise leaves one word alone on a line)
        tokens.extend(re.split(r"(?<= )", t) if len(t) > room else [t])
    for tok in (t for t in tokens if t):
        if not cur:
            cur = tok if not out else ECHO_INDENT + tok.lstrip()
        elif len(cur) + len(tok.rstrip()) <= ECHO_WIDTH:
            cur += tok
        else:
            out.append(cur.rstrip())
            cur = ECHO_INDENT + tok.lstrip()
    out.append(cur.rstrip())
    final: list[str] = []
    for i, piece in enumerate(out):  # a piece still too long: plain word wrapping
        final.extend(textwrap.wrap(piece, width=ECHO_WIDTH, initial_indent="" if i == 0 else ECHO_INDENT,
                                   subsequent_indent=ECHO_INDENT, break_long_words=False,
                                   break_on_hyphens=False) if len(piece) > ECHO_WIDTH else [piece])
    return final


def wrap_echo(lines: Sequence[str]) -> str:
    """Join echo lines, each wrapped at ECHO_WIDTH (100) columns."""
    return "\n".join(w for line in lines for w in _wrap_line(line))


def repeat_clause(plan: Plan, rows: int = 1) -> str:
    """', +{k} prediction(s) for the repeatability check' when the plan evaluated the full coalition a
    second time per row (one background row, or a game; planning._repeat_predictions), else ''.
    n_predictions counts coalitions x background rows; this clause states the extra ones."""
    from . import planning as _planning
    from .evaluation import REPEAT_NOTE_SEPARATE
    r = _planning._repeat_predictions(plan) * int(rows)
    if not r:
        return ""
    sep = " (in a separate call)" if REPEAT_NOTE_SEPARATE in plan.notes else ""   # image and text
    return f", {_planning._repeat_words(r)}{sep}"


def extra_clause(expl: Explanation) -> str:
    """', +{k} evaluation(s) for triples' when expl.triple / expl.interactions evaluated coalitions the plan
    had not (with the kept game), else ''."""
    k = 0 if getattr(expl, "_extra_raw", None) is None else len(expl._extra_raw)
    return f", +{fmt_int(k)} evaluation{'' if k == 1 else 's'} for triples" if k else ""


GAME_CLAUSE = "for the game defined by these players, this removal and this output"


def media_line(expl: Explanation) -> str | None:
    """One line naming the players, the removal and the output of an image or text explanation and saying
    that every guarantee holds for the game they define; None for tabular explanations."""
    m = getattr(expl, "media", None)
    if m is None:
        return None
    return (f"players: {m.players_text()} · removal: {m.removal_text()} · output: {m.output} · every guarantee "
            f"holds {GAME_CLAUSE}")


def echo(expl: Explanation) -> str:
    """repr of an Explanation: output in words and units, reference, size, method with guarantee
    label and cost, status headline, next steps."""
    n = len(expl.feature_names)
    method = rule_words(expl.method, expl.plan.params, "plan")
    label = expl.guarantees.get("values", guarantee_for(expl.method, expl.plan.params).label)
    cost = f"{_plural(expl.n_evaluations, 'coalition')}, {_plural(expl.n_predictions, 'prediction')}"
    cost += repeat_clause(expl.plan) + extra_clause(expl)
    if _is_set_row(expl):
        who = _set_row_words(expl)
    else:
        who = "1 row"
        if expl.n_model_calls is not None:
            cost += f", {_plural(expl.n_model_calls, 'model call')}"
    # levels as the figure titles and the text print them (fmt_levels: one number of decimals)
    vN, v0 = fmt_levels([expl.prediction, expl.baseline])
    diff = _fmt_difference([expl.prediction, expl.baseline], expl.difference)
    game = media_line(expl)
    if game is not None:                  # image or text: name players, removal and output
        m = expl.media
        kind = m.player_kind or "player"
        lines = [
            f"Explanation · {m.modality} · {_what(expl.model_name, expl.output_label)} ({expl.units})",
            f"  players     {m.players_text()}",
            f"  removal     {m.removal_text()}",
            f"  output      {m.output}",
            f"  reference   {expl.reference} = {v0}",
            f"  explained   1 {m.modality}, {_plural(n, kind)} · prediction {vN} · difference {diff}",
            f"  method      {method}, {label} · {cost}",
            f"  guarantee   holds {GAME_CLAUSE}",
            f"  status      {_status_short(expl.verdict)}",
            "  next        .plot()   .plot.pair(i, j)   .triple(i, j, k)   .interactions()   .verdict",
        ]
        return wrap_echo(lines)
    lines = [
        f"Explanation · {_what(expl.model_name, expl.output_label)} ({expl.units})",
        f"  reference   {expl.reference} = {v0} ({removal_words(expl)})",
        f"  explained   {who}, {_plural(n, 'feature')} · prediction {vN} · difference {diff}",
        f"  method      {method}, {label} · {cost}",
        f"  status      {_status_short(expl.verdict)}",
        "  next        .plot()   .text()   .plot.waterfall()   .to_pandas()   .verdict",
    ]
    return wrap_echo(lines)


def _what(model_name: str, label: str) -> str:
    """'{model} → {output}' of the echo; a plain function whose output is labelled by its own name reads
    'output of {model}' rather than '{model} → {model}'."""
    if label == model_name and model_name != "game":
        return f"output of {model_name}"
    return f"{model_name} → {label}"


# ------------------------------------------------------------------ table
def _decimals(*arrays: np.ndarray | None) -> int:
    """4 decimals, more when the largest entry is below 0.1, so it keeps 4 significant digits."""
    big = max((float(np.nanmax(np.abs(a))) for a in arrays if a is not None and np.size(a)), default=0.0)
    if big <= 0 or not math.isfinite(big):
        return 4
    return max(4, 3 - math.floor(math.log10(big)))


def _guarantee_line(expl: Explanation, has_split: bool) -> str:
    if expl.guarantees.get("values") == _G_NOISY:
        return f"guarantees: none for any column ({_G_NOISY})"
    if expl.guarantees.get("values") == G_ALL:
        return "guarantees: every column exact for every model"
    exact_cols = "alone, pairs" if has_split else "alone, full context"
    approx_cols = "value and 3+ groups" if has_split else "value"
    if expl.method == "permutation":
        return f"guarantees: {exact_cols} exact for every model; value: {expl.guarantees['values']}"
    if _fired(expl, "D1", "D2", "D6"):
        return f"guarantees: {exact_cols} exact for every model; {approx_cols} approximate (see warning)"
    k = class_order(expl.method, expl.plan.params)
    cols = "value, 3+ groups" if has_split else "value"
    return (f"guarantees: {exact_cols} exact for every model; {cols} exact if no group of {k + 1} or more "
            "features interacts")


def _cell(v: float, d: int, head: str) -> str:
    """One table cell; a standard error that could not be estimated (NaN, too few samples) reads 'n/a'."""
    if head == "std. error":
        return "n/a" if not math.isfinite(float(v)) else fmt_fixed(v, d, signed=False)
    return fmt_fixed(v, d)


def table_text(expl: Explanation) -> str:
    """str of an Explanation: the table (all rows if n <= 20, else top 15 and the
    remainder), the guarantee line, the headline and the remedy."""
    n = len(expl.feature_names)
    has_split = expl.pairs_part is not None and expl.higher_part is not None
    B = expl.background_rows
    method = rule_words(expl.method, expl.plan.params, "plan")
    first = (f"shapcub · {method} · {_plural(expl.n_evaluations, 'coalition')} × "
             f"{_plural(B, 'background row')} = {_plural(expl.n_predictions, 'prediction')}"
             f"{repeat_clause(expl.plan)}{extra_clause(expl)}")
    if _is_set_row(expl):
        first += f" · {_set_row_words(expl)}"
    elif expl.n_model_calls is not None:
        first += f"{',' if repeat_clause(expl.plan) else ''} in {_plural(expl.n_model_calls, 'model call')}"
    cols: list[tuple[str, np.ndarray, int]] = [("value", expl.values, 2), ("alone", expl.alone, 3)]
    if has_split:
        cols += [("pairs", expl.pairs_part, 3), ("3+ groups", expl.higher_part, 2)]
    else:
        cols += [("full context", expl.full_context, 2)]
    if expl.standard_error is not None:
        cols += [("std. error", expl.standard_error, 2)]
    d = _decimals(expl.values, expl.alone, expl.full_context, expl.prediction, expl.baseline)
    lines: list[str] = []
    if expl.verdict.status == "fallback":
        lines.append("values unreliable (see warning)")
    lines.append(first)
    if getattr(expl, "media", None) is not None:
        lines.append(media_line(expl))
    ref = expl.reference if getattr(expl, "media", None) is not None else "reference average"
    lines += [f"{expl.output_label} {fmt_fixed(expl.prediction, d, signed=False)} · {ref} "
              f"{fmt_fixed(expl.baseline, d, signed=False)} · difference {fmt_fixed(expl.difference, d)}"]
    G = fmt_sig(expl.efficiency_gap, 2, signed=True)
    if expl.provenance.get("adjust", True):
        lines.append(f"values adjusted to add up to the difference (raw gap {G} spread equally; "
                     "raw values in .raw_values)")
    else:
        lines.append(f"values not adjusted (adjust=False): they miss the difference by the raw gap {G}")
    if has_split:
        lines.append("value = alone + pairs + 3+ groups")
    order = feature_order(expl.values)
    labels = row_labels(expl, width=30)
    if n <= _TABLE_ALL_ROWS:
        shown, rest = order, order[:0]
    else:
        shown, rest = order[:_TABLE_TOP], order[_TABLE_TOP:]
    names = [labels[i] for i in shown]
    cells = [[_cell(arr[i], d, h) for i in shown] for h, arr, _ in cols]
    if len(rest):
        names.append(f"sum of {len(rest)} other features")
        for c, (h, arr, _) in zip(cells, cols):
            c.append(fmt_fixed(float(np.sum(np.asarray(arr)[rest])), d, signed=(h != "std. error"))
                     if h != "std. error" else "")
    wn = max([18, len("feature")] + [len(s) for s in names])
    widths = [max([len(h)] + [len(s) for s in c]) for (h, _, _), c in zip(cols, cells)]
    head = "feature".ljust(wn) + "".join(" " * sep + h.rjust(w) for (h, _, sep), w in zip(cols, widths))
    lines += ["", head]
    for r, name in enumerate(names):
        lines.append(name.ljust(wn) + "".join(" " * sep + c[r].rjust(w)
                                              for (_, _, sep), c, w in zip(cols, cells, widths)))
    lines += [_guarantee_line(expl, has_split), "", expl.verdict.headline + " See expl.verdict."]
    if expl.verdict.remedy:
        lines.append(expl.verdict.remedy)
    return "\n".join(lines)


# ------------------------------------------------------------------ pandas
def pair_error(expl: Explanation) -> ValueError:
    """The error of every pair view of an explanation without pair tables: names the coalition
    sizes the method does not evaluate (2: others absent, n-2: others present), or says that the tables
    were not kept (interactions=False, or a row of a data set that keeps none)."""
    from .diagnostics import _pair_ends
    method = expl.method
    absent, present = _pair_ends(method, expl.plan.params)
    if absent and present:
        return ValueError(f"pair quantities were not kept for this explanation (method {method} evaluates "
                          "them; explain with interactions=True, or for a data set with a larger "
                          "max_result_memory)")
    missing = [w for w, have in (("2", absent), ("n-2", present)) if not have]
    return ValueError(f"pair quantities need the coalitions of size 2 and the coalitions of size n-2; method {method} "
                      f"does not evaluate the coalitions of size {' or '.join(missing)}")


def pair_rows(expl: Explanation) -> tuple[np.ndarray, np.ndarray]:
    """Pairs i < j ordered by |pair_index| descending (ties in np.triu_indices order)."""
    if expl.pair_index is None:
        raise pair_error(expl)
    n = len(expl.feature_names)
    iu, ju = np.triu_indices(n, 1)
    idx = np.asarray(expl.pair_index, dtype=np.float64)[iu, ju]
    order = np.argsort(-np.abs(idx), kind="stable")
    return iu[order], ju[order]


def to_pandas(expl: Explanation, kind: str = "features", top: int | None = None):
    """DataFrame of the features or of the pairs; ``attrs['guarantees']`` maps each labelled
    column to its guarantee label. Rows ordered by |value| (|index| for pairs) descending."""
    pd = optional_import("pandas", "pandas")
    if kind == "features":
        order = feature_order(expl.values)
        if top is not None:
            order = order[: int(top)]
        g = expl.guarantees
        disp = expl.display_values if expl.display_values is not None else [None] * len(expl.feature_names)
        cols: dict[str, Any] = {"value_display": [disp[i] for i in order],
                                "value": np.asarray(expl.values)[order], "alone": np.asarray(expl.alone)[order]}
        labels = {"value": g["values"], "alone": g["alone"]}
        if expl.pairs_part is not None and expl.higher_part is not None:
            cols["pairs"] = np.asarray(expl.pairs_part)[order]
            cols["larger_groups"] = np.asarray(expl.higher_part)[order]
            labels.update(pairs=g["pairs_part"], larger_groups=g["higher_part"])
        cols["raw_value"] = np.asarray(expl.raw_values)[order]
        cols["full_context"] = np.asarray(expl.full_context)[order]
        cols["interaction_total"] = expl.interaction_total[order]
        labels.update(raw_value=g["raw_values"], full_context=g["full_context"], interaction_total=g["alone"] if g["full_context"] == g["alone"] else g["full_context"])
        if expl.standard_error is not None:
            cols["standard_error"] = np.asarray(expl.standard_error)[order]
        df = pd.DataFrame(cols, index=pd.Index([expl.feature_names[i] for i in order]))
        df.attrs["guarantees"] = {c: labels[c] for c in df.columns if c in labels}
        return df
    if kind == "pairs":
        if expl.pair_present is None or expl.pair_absent is None:
            raise pair_error(expl)
        iu, ju = pair_rows(expl)
        if top is not None:
            iu, ju = iu[: int(top)], ju[: int(top)]
        names = expl.feature_names
        cols = {"absent": np.asarray(expl.pair_absent, dtype=np.float64)[iu, ju],
                "present": np.asarray(expl.pair_present, dtype=np.float64)[iu, ju],
                "index": np.asarray(expl.pair_index, dtype=np.float64)[iu, ju]}
        labels = {"absent": expl.guarantees["pair_absent"], "present": expl.guarantees["pair_present"],
                  "index": expl.guarantees["pair_index"]}
        for rule in _RAW_PAIR_RULES:  # the raw estimates before the row-sum projection
            if rule in expl.pair_index_raw:
                cols[f"index_{rule}"] = np.asarray(expl.pair_index_raw[rule], dtype=np.float64)[iu, ju]
                labels[f"index_{rule}"] = expl.guarantees.get("pair_index_raw", G_ORDER(3))
        df = pd.DataFrame(cols, index=pd.Index([f"{names[i]} × {names[j]}" for i, j in zip(iu, ju)]))
        df.attrs["guarantees"] = labels
        return df
    raise ValueError(f"unknown kind {kind!r}; use 'features' or 'pairs'")


# ------------------------------------------------------------------ conversions
def _conversion_warnings(expl: Explanation) -> None:
    """ShapcubWarning when the totals of a conversion are off by the gap (adjust=False) and, in
    fallback status, the verdict headline."""
    if not expl.provenance.get("adjust", True) and expl.efficiency_gap != 0.0:
        warnings.warn(f"the values were not adjusted (adjust=False): their sum misses the prediction minus "
                      f"the baseline by {fmt_sig(expl.efficiency_gap, 2, signed=True)}, and so do the "
                      "totals of this conversion", ShapcubWarning, stacklevel=3)
    if expl.verdict.status == "fallback":
        warnings.warn(expl.verdict.headline, ShapcubWarning, stacklevel=3)


def shap_data(expl: Explanation) -> tuple[np.ndarray, np.ndarray | None]:
    """(data, display_data) in shap's convention: numbers as floats; a categorical or other
    non-numeric player gets the integer code of its value (0: one row, one category) in ``data`` and
    its original value in ``display_data``; groups and missing values are NaN in ``data``."""
    data = np.asarray(expl.data, dtype=np.float64).copy()
    grouped = set(expl.groups) if expl.groups else set()
    for i, (name, v) in enumerate(zip(expl.feature_names, expl.feature_values)):
        if name not in grouped and v is not None and not _types._is_number(v):
            data[i] = 0.0
    if expl.display_values is None:
        return data, None
    display = np.empty(len(data), dtype=object)
    for i, (name, v) in enumerate(zip(expl.feature_names, expl.feature_values)):
        numeric = name not in grouped and _types._is_number(v)
        display[i] = float(v) if numeric else (v if isinstance(v, str) and name not in grouped
                                               else expl.display_values[i])
    return data, display


def to_shap(expl: Explanation):
    """shap.Explanation with values, base value, data and display_data in shap's convention
    (``shap_data``), feature and output names and the standard error (permutation). The
    ``Explanation.data`` alias itself keeps NaN for non-numeric players."""
    shap = optional_import("shap", "shap")
    _conversion_warnings(expl)
    data, display = shap_data(expl)
    return shap.Explanation(np.asarray(expl.values, dtype=np.float64).copy(), base_values=float(expl.baseline),
                            data=data, display_data=display, feature_names=list(expl.feature_names),
                            output_names=[expl.output_label],
                            error_std=None if expl.standard_error is None else np.asarray(expl.standard_error))


def to_shap_interactions(expl: Explanation) -> np.ndarray:
    """(n, n) matrix M with M_ij = pair_index_ij / 2 (i != j) and M_ii = values_i - (c_i - a_i)/2
    (app:eff(b)); rows sum to ``values`` because the projected index keeps the row sums."""
    if expl.pair_index is None:
        raise pair_error(expl)
    _conversion_warnings(expl)
    M = 0.5 * np.asarray(expl.pair_index, dtype=np.float64).copy()
    np.fill_diagonal(M, np.asarray(expl.values, dtype=np.float64) - 0.5 * expl.interaction_total)
    return M


def to_shapiq(expl: Explanation, index: str = "k-SII"):
    """shapiq.InteractionValues of order <= 2: 'k-SII' with the empty entry = baseline and
    singles values - (c - a)/2, or 'SII' with singles = values; pairs = pair_index."""
    if index not in ("k-SII", "SII"):
        raise ValueError(f"index must be 'k-SII' or 'SII', not {index!r}")
    shapiq = optional_import("shapiq", "shapiq")
    _conversion_warnings(expl)
    n = len(expl.feature_names)
    values = np.asarray(expl.values, dtype=np.float64)
    has_pairs = expl.pair_index is not None and n >= 2
    singles = values - 0.5 * expl.interaction_total if (has_pairs and index == "k-SII") else values
    lookup: dict[tuple[int, ...], int] = {}
    entries: list[float] = []
    if index == "k-SII":
        lookup[()] = 0
        entries.append(float(expl.baseline))
    for i in range(n):
        lookup[(i,)] = len(entries)
        entries.append(float(singles[i]))
    if has_pairs:
        P = np.asarray(expl.pair_index, dtype=np.float64)
        for i, j in combinations(range(n), 2):
            lookup[(i, j)] = len(entries)
            entries.append(float(P[i, j]))
    return shapiq.InteractionValues(np.asarray(entries), index=index, max_order=2 if has_pairs else 1,
                                    min_order=0 if index == "k-SII" else 1, n_players=n,
                                    interaction_lookup=lookup, estimated=expl.method != "enumeration",
                                    estimation_budget=int(expl.n_evaluations), baseline_value=float(expl.baseline))


# ------------------------------------------------------------------ dict / JSON
def _json_value(v: Any) -> Any:
    """JSON-ready value; objects JSON cannot hold (datetimes, ...) become their str."""
    try:
        return to_jsonable(v)
    except TypeError:
        if isinstance(v, Mapping):
            return {str(k): _json_value(x) for k, x in v.items()}
        if isinstance(v, (list, tuple, np.ndarray)):
            return [_json_value(x) for x in v]
        return str(v)


def _array(a: np.ndarray | None) -> Any:
    return None if a is None else to_jsonable(np.asarray(a, dtype=np.float64))


def to_dict(expl: Explanation) -> dict[str, Any]:
    """JSON-ready dict of every public field (arrays as nested lists, non-finite floats as strings,
    descriptor dataclasses through ``_types.to_dict``); the coalition table is not included."""
    rec = expl.diagnostics
    return {
        "feature_names": list(expl.feature_names),
        "feature_values": [_json_value(v) for v in expl.feature_values],
        "display_values": None if expl.display_values is None else list(expl.display_values),
        "groups": None if expl.groups is None else {k: list(v) for k, v in expl.groups.items()},
        "output_name": expl.output_name, "output_kind": expl.output_kind,
        "output_words": _types.to_dict(expl.output_words), "model_name": expl.model_name,
        "reference": expl.reference, "method": expl.method, "plan": _types.to_dict(expl.plan),
        "n_evaluations": int(expl.n_evaluations), "n_predictions": int(expl.n_predictions),
        "n_model_calls": None if expl.n_model_calls is None else int(expl.n_model_calls),
        "background_rows": int(expl.background_rows),
        "prediction": to_jsonable(float(expl.prediction)), "baseline": to_jsonable(float(expl.baseline)),
        "values": _array(expl.values), "raw_values": _array(expl.raw_values),
        "efficiency_gap": to_jsonable(float(expl.efficiency_gap)),
        "roundoff_floor": to_jsonable(float(expl.roundoff_floor)),
        "alone": _array(expl.alone), "full_context": _array(expl.full_context),
        "pairs_part": _array(expl.pairs_part), "higher_part": _array(expl.higher_part),
        "pair_absent": _array(expl.pair_absent), "pair_present": _array(expl.pair_present),
        "pair_index": _array(expl.pair_index), "pair_index_rule": expl.pair_index_rule,
        "pair_index_raw": {k: _array(v) for k, v in expl.pair_index_raw.items()},
        "levels": {k: _array(v) for k, v in expl.levels.items()},
        "standard_error": _array(expl.standard_error),
        "diagnostics": {name: to_jsonable(rec[name].item()) for name in rec.dtype.names},
        "verdict": _types.to_dict(expl.verdict),
        "guarantees": dict(expl.guarantees),
        "provenance": _json_value(dict(expl.provenance)),
        "row_label": _json_value(expl.row_label),
        "media": media_dict(expl.media),
    }


def media_dict(m: Any) -> dict[str, Any] | None:
    """JSON-ready summary of MediaInfo for to_dict: everything but the image arrays, the extra arrays and
    the callables (a text keeps its input and spans; an image its shape). save() keeps the arrays."""
    if m is None:
        return None
    out: dict[str, Any] = {
        "modality": m.modality, "player_labels": list(m.player_labels), "player_kind": m.player_kind,
        "player_params": _json_value(m.player_params), "removal": m.removal,
        "removal_params": _json_value(m.removal_params), "output": m.output,
        "output_params": _json_value(m.output_params), "players_words": m.players_text(),
        "removal_words": m.removal_text()}
    if m.modality == "text":
        out.update(input=m.input, spans=np.asarray(m.players).tolist())
    else:
        out.update(input_shape=list(np.shape(m.input)))
    return out
