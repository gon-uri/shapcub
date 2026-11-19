"""The entry points of shapcub: ``explain``, ``Explainer``, ``plan``, ``explain_game``, ``load``.

Orchestration only (data flow). Every model call happens in ``evaluation.evaluate_rows``
(or, for a game, ``CoalitionStore.evaluate``); everything after it reads the coalition store, so
the explanation, the checks, the texts and the global views cost no further model call.

pandas, matplotlib, shap and shapiq are never imported here at module level.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import numbers
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

import importlib

from . import _types
from ._common import (
    DEFAULTS,
    G_ALL,  # noqa: F401  (re-exported for users of the api module)
    OUTPUT_KINDS as _OUTPUT_KINDS,
    Progress,
    ShapcubNote,
    ShapcubWarning,
    fmt_value,
    output_words,
    named_output_words,
    ModelError,
    parse_bytes,
    parse_method,
    unknown_keyword_error,
)
from ._types import Explanation, ExplanationSet, Plan, VerdictContext

class _Lazy:
    """A sibling module imported on first use, so that ``import shapcub`` loads only _common and
    _types (and no optional library); later modules are imported inside functions."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attr: str):
        return getattr(importlib.import_module(f"{__package__}.{self._name}"), attr)


_diag, _eval, _X = _Lazy("diagnostics"), _Lazy("evaluation"), _Lazy("explanation")
_inter, _mask, _planning = _Lazy("interactions"), _Lazy("masking"), _Lazy("planning")

_GOALS = ("default", "rough", "exact")
_CONTEXT_FILE = "context.json"      # beside the checkpoint chunks: what a fully resumed run cannot recompute

# options of the constructor, in signature order; __call__ names them in its TypeError
_CTOR_OPTIONS = ("budget", "goal", "assume_order", "method", "noisy", "interactions", "output", "target",
                 "units", "feature_names", "categorical", "groups", "adjust", "seed", "max_background",
                 "max_predictions", "max_memory", "max_result_memory", "n_jobs", "verbose")
_CALL_OPTIONS = ("progress", "checkpoint")


# ------------------------------------------------------------------ validation helpers
# Every keyword of explain / Explainer / plan / explain_game is checked here: a wrong type gives a
# TypeError, an out-of-range value a ValueError, and each message says what was passed, what is
# accepted and what to do. Nothing is coerced with bool() or int().
def _shown(value: Any) -> str:
    r = repr(value)
    return r if len(r) <= 40 else r[:37] + "..."


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _check_bool(name: str, value: Any) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name}={_shown(value)} is not accepted: {name} is True or False; "
                        f"pass {name}=True or {name}=False")
    return bool(value)


def _check_int(name: str, value: Any, minimum: int, what: str, action: str) -> int:
    if not _is_int(value):
        raise TypeError(f"{name}={_shown(value)} is not accepted: {name} is {what} (an int); {action}")
    if value < minimum:
        raise ValueError(f"{name}={value} is not accepted: {name} must be at least {minimum} ({what}); {action}")
    return int(value)


def _check_seed(seed: Any) -> int | None:
    if seed is None:
        return None
    return _check_int("seed", seed, 0, "None or a whole number",
                      "pass seed=0 (or any int >= 0) for a fixed random draw")


def _check_budget(budget: Any) -> int | None:
    if budget is None:
        return None
    return _check_int("budget", budget, 1, "a number of coalitions per row",
                      "pass for example budget=500, or omit budget to let shapcub choose")


def _check_common(goal: Any, method: Any, assume_order: Any) -> str:
    if not isinstance(goal, str) or goal not in _GOALS:
        raise ValueError(f'unknown goal {_shown(goal)}; use goal="default", goal="rough" or goal="exact"')
    if not isinstance(method, str):
        raise TypeError(f"method={_shown(method)} is not accepted: method is a string such as 'auto', 'hybrid' "
                        "or 'H(2,1)'; omit method to let shapcub choose")
    method = "auto" if method.strip().lower() == "auto" else method
    if method != "auto":
        parse_method(method)
    if assume_order is not None:
        _check_int("assume_order", assume_order, 1, "the assumed interaction order",
                   "pass for example assume_order=2, or omit it")
    return method


def _check_memory(name: str, value: Any) -> int | str:
    try:
        parse_bytes(value)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"{name}={_shown(value)} is not accepted: {name} is a number of bytes (an int) or a "
                        f"string such as '256MB' or '1GiB'; pass for example {name}='512MB'") from None
    return value


def _check_names(name: str, value: Any) -> list | None:
    """None or a sequence of strings (a single string is refused: it would be split into letters)."""
    if value is None:
        return None
    if isinstance(value, (str, bytes, Mapping)) or not hasattr(value, "__iter__"):
        raise TypeError(f"{name}={_shown(value)} is not accepted: {name} is a list of column names; "
                        f"pass for example {name}=['age', 'income']")
    out = list(value)
    bad = [v for v in out if not isinstance(v, (str, int, np.integer)) or isinstance(v, (bool, np.bool_))]
    if bad:
        raise TypeError(f"{name} contains {_shown(bad[0])}: {name} is a list of column names (strings); "
                        f"pass for example {name}=['age', 'income']")
    return out


def _check_optional_str(name: str, value: Any, example: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise TypeError(f"{name}={_shown(value)} is not accepted: {name} is a string or None; "
                        f"pass for example {name}={example!r}")
    return value


def _check_groups(groups: Any) -> dict | None:
    if groups is None:
        return None
    if not isinstance(groups, Mapping) or not all(
            hasattr(v, "__iter__") and not isinstance(v, (str, bytes, Mapping)) for v in groups.values()):
        raise TypeError(f"groups={_shown(groups)} is not accepted: groups maps a group name to a list of "
                        "columns; pass for example groups={'size': ['sqm', 'rooms']}")
    return {k: list(v) for k, v in groups.items()}


def _check_max_background(value: Any) -> int | None:
    if value is None:
        return None
    return _check_int("max_background", value, 1, "a number of background rows",
                      "pass for example max_background=100, or None to keep every row")


def _check_max_predictions(value: Any) -> int:
    return _check_int("max_predictions", value, 1, "a number of model predictions per row",
                      "pass for example max_predictions=1_000_000")


def _check_progress(value: Any) -> Any:
    if callable(value) or isinstance(value, (bool, np.bool_)) or (isinstance(value, str) and value == "auto"):
        return value
    raise ValueError(f"progress={_shown(value)} is not accepted: progress is 'auto', True, False or a "
                     "callable; pass progress=False to silence it")


def _check_checkpoint(value: Any) -> Any:
    if value is not None and not isinstance(value, (str, os.PathLike)):
        raise TypeError(f"checkpoint={_shown(value)} is not accepted: checkpoint is a folder path (str or "
                        "Path) or None; pass for example checkpoint='run1'")
    return value


def _unknown(key: str, accepted: Sequence[str]) -> TypeError:
    """unknown_keyword_error, without repeating the key when the message already starts with it."""
    err = unknown_keyword_error(key, accepted)
    text = str(err)
    if text.startswith(f"{key}: {key} "):
        return TypeError(text[len(key) + 2:])
    return err


def _check_fitted(model: Any) -> None:
    """ModelError naming the class for a scikit-learn style estimator that was never fitted."""
    if "sklearn" not in sys.modules or not callable(getattr(model, "fit", None)):
        return
    try:
        from sklearn.exceptions import NotFittedError
        from sklearn.utils.validation import check_is_fitted
        check_is_fitted(model)
    except NotFittedError:
        raise ModelError(f"the model {type(model).__name__} is not fitted: call model.fit(...) first, "
                         "then explain it") from None
    except Exception:          # not an estimator, or a check this estimator does not support
        return


def _verdict_context(*, has_pairs: bool, **fields: Any) -> VerdictContext:
    """VerdictContext with whether pair tables are kept (interactions=), which notes I1, I2 read."""
    return VerdictContext(has_pairs=bool(has_pairs), **fields)


def _model_units(masker) -> str | None:
    """units= of the Explainer; for a plain function of rows (output kind "game", which is still a
    model with a background, not explain_game) "units of the output" when none was given."""
    if masker.output_kind == "game" and not masker.units:
        return "units of the output"
    return masker.units


def _n_rows_of(obj: Any) -> int:
    return len(_mask._rows_2d(obj, "background"))


def _is_single(x: Any) -> bool:
    """True for one row: a Series, a 1-D array or list, or a 2-D table with one row."""
    if _mask._is_pandas(x, "Series"):
        return True
    if _mask._is_pandas(x, "DataFrame"):
        return len(x) == 1
    arr = np.asarray(x, dtype=object) if isinstance(x, (list, tuple)) else np.asarray(x)
    return arr.ndim == 1 or (arr.ndim == 2 and arr.shape[0] == 1)


def _row_labels(x: Any, n_rows: int) -> list:
    if _mask._is_pandas(x, "DataFrame"):
        return list(x.index)
    return list(range(n_rows))


def _plural(k: int, word: str) -> str:
    return f"{k:,} {word}" + ("" if k == 1 else "s")


def _reference(B: int, B0: int | None = None, defaulted_from: int | None = None) -> str:
    base = "the background row" if B == 1 else f"average over {B:,} background rows"
    if defaulted_from is not None:
        return f"{base} (sampled from the {defaulted_from:,} explained rows)"
    if B0 is not None and B0 > B:
        return f"{base} (sampled from {B0:,})"
    return base


def _no_model(Z):  # stand-in for plan(): Masker needs a callable, and plan() never calls it
    raise RuntimeError("plan() never calls the model")


# ------------------------------------------------------------------ progress
class _ProgressPrinter:
    """Start line and 'about {t} left' lines on stderr: on a TTY one line rewritten at most every 2 s,
    otherwise at most one line per 30 s; only while more than 10 s are left."""

    def __init__(self, always: bool, n_rows: int, calls: int, predictions: int) -> None:
        self.stream = sys.stderr
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.always = always
        self.last = 0.0
        self.dirty = False
        if always or predictions > 10 ** 6:
            self.active = True
            self.stream.write(f"shapcub: {_plural(n_rows, 'row')}, {_plural(calls, 'model call')}, "
                              f"{_plural(predictions, 'prediction')} planned\n")
            self.stream.flush()
        else:
            self.active = False

    @staticmethod
    def _left(s: float) -> str:
        if s < 90:
            return f"{int(round(s))} s"
        if s < 5400:
            return f"{int(round(s / 60))} min"
        return f"{s / 3600:.1f} h"

    def __call__(self, p: Progress) -> None:
        if not self.active:
            return
        left = p.seconds_left
        now = time.monotonic()
        if not self.always and (left is None or left <= 10):
            return
        if now - self.last < (2.0 if self.tty else 30.0) and p.calls_done < p.calls_total:
            return
        self.last = now
        t = "?" if left is None else self._left(left)
        line = (f"shapcub: {p.calls_done:,}/{p.calls_total:,} model calls · rows {p.rows_done:,}/"
                f"{p.rows_total:,} · about {t} left")
        if self.tty:
            self.stream.write("\r" + line)
            self.dirty = True
        else:
            self.stream.write(line + "\n")
        self.stream.flush()

    def close(self) -> None:
        if self.dirty:
            self.stream.write("\n")
            self.stream.flush()
            self.dirty = False


def _progress_fn(progress: Any, n_rows: int, calls: int, predictions: int):
    """(callback or None, closer)."""
    if callable(progress) and not isinstance(progress, bool):
        return progress, (lambda: None)
    if progress is False:
        return None, (lambda: None)
    if progress is True or progress == "auto":
        pr = _ProgressPrinter(progress is True, n_rows, calls, predictions)
        return pr, pr.close
    raise ValueError(f"progress must be 'auto', True, False or a callable, not {progress!r}")


# ------------------------------------------------------------------ one row from its store
def _explain_column(plan: Plan, store, column: int, *, ctx: VerdictContext, words, names, feature_values,
                    display_values, groups, output_name: str, output_kind: str, model_name: str,
                    reference: str, adjust: bool, interactions: bool, provenance: Mapping[str, Any]
                    ) -> Explanation:
    """Rule, quantities, checks and the Explanation of one output column of one stored row."""
    result = _inter.run_rule(plan, store.replay(column))
    q = _inter.compute(store, plan, result, column, interactions=interactions)
    stats = _diag.statistics(q, result, plan)
    floors = _eval.roundoff_floors(store, plan, column)
    gs = None if store.grand_spread is None else np.asarray(store.grand_spread, dtype=np.float64).reshape(-1)[[column]]
    verdict, record = _diag.run(q, result, stats, floors=floors, grand_spread=gs,
                                max_abs_raw=float(np.asarray(store.max_abs_raw).reshape(-1)[column]), context=ctx)
    return _X.build_explanation(
        plan=plan, store=store, result=result, q=q, verdict=verdict, record=record, floors=floors,
        column=column, names=names, feature_values=feature_values, display_values=display_values,
        groups=groups, output_name=output_name, output_kind=output_kind, output_words=words,
        model_name=model_name, reference=reference, adjust=adjust, provenance=provenance)


def _user_stacklevel() -> int:
    """stacklevel for warnings.warn called by the caller of this function: the first frame outside
    the shapcub package, so that the warning names the user's line."""
    here = os.path.dirname(os.path.abspath(__file__))
    f, level = sys._getframe(1), 1
    while f is not None and os.path.dirname(os.path.abspath(f.f_code.co_filename)) == here:
        f, level = f.f_back, level + 1
    return level


def _warn_once(obj: Explanation | ExplanationSet) -> None:
    """One ShapcubWarning with the verdict headline when anything was flagged."""
    v = obj.verdict
    flagged = v.status != "no_warning" if isinstance(obj, Explanation) else v.n_warned > 0
    if flagged:
        warnings.warn(v.headline, ShapcubWarning, stacklevel=_user_stacklevel())


# ------------------------------------------------------------------ the Explainer
class Explainer:
    """Configure once, then explain one row or a whole data set with the same plan.

    An Explainer holds a model, a background (the reference rows) and the options. Calling it on
    rows computes Shapley values: ``Explainer(model, background)(x)`` returns an
    :class:`Explanation` for one row and an :class:`ExplanationSet` for several rows. All rows of
    a call share one plan, one set of coalitions and batched model calls. ``.plan(x)`` shows the
    method, the cost and the guarantee before any model call.

    Terms used below:

    * **background**: reference rows, usually a sample of the training data. A feature that is
      "absent" takes its values from these rows (features replaced independently, also called
      marginal or interventional imputation), and the model output is averaged over them.
    * **coalition**: the row being explained with some features kept and the others replaced by
      background values. Each coalition costs one prediction per background row.
    * **interaction order**: the size of the largest group of features that acts jointly in the
      explained output. A sum of single-feature effects has order 1; ``x1 * x2`` has order 2.
    * **guarantee label**: every number carries one. "exact for every model" holds for any model.
      "exact if interaction order <= 4" means: equal to the Shapley values of the explained
      output, up to rounding, whenever no group of 5 or more features interacts. The library
      cannot check the order of your model; the checks run on every row and can only warn. No
      warning never proves the values exact.

    Parameters
    ----------
    model : estimator or callable
        A fitted estimator with ``predict_proba`` or ``predict`` (scikit-learn style, xgboost,
        LightGBM, a Pipeline), or any function that maps a batch of rows (array or DataFrame, the
        same kind as the background) to one output per row (shape ``(m,)``) or several
        (``(m, K)``). The output must be deterministic: the same row must give the same output
        (checked on the instance's copies; with one background row the instance is predicted
        twice). An unfitted scikit-learn estimator is refused here, before any call.
    background : DataFrame, 2-D array, one row, or None, default None
        Reference rows. If x or the background is a pandas object, columns are matched by name;
        otherwise by position. More than ``max_background`` rows are subsampled
        deterministically (a :class:`ShapcubNote` says so). None: allowed only when several
        rows are explained; then a sample of the explained rows is used, with a note.
    budget : int or None, default None
        Coalitions per explained row (not predictions). None lets the planner choose. A budget
        below the cheapest method (``2n + 2`` coalitions for H(1,1)) raises ``BudgetError``.
    goal : {"default", "rough", "exact"}, default "default"
        "exact" evaluates all ``2**n`` coalitions (exact for every model; at most 20 features).
        "rough" uses a sampling estimator with a standard error, except for small problems,
        whose coalitions all fit within ``max_predictions`` and are then all evaluated.
    assume_order : int or None, default None
        Your own assumption that no group of more than ``assume_order`` features interacts. The
        planner then picks the cheapest rule exact under that assumption (small problems are
        still evaluated on all coalitions). The checks still run and say when the results
        contradict it.
    method : str, default "auto"
        "auto" (the planner decides), "hybrid", "enumeration" (all coalitions, at most 20
        features), "permutation" (sampling with a standard error) or "H(a,b)" with
        ``a, b >= 1`` (end-layer rule, exact if interaction order <= a + b). A named method is
        never silently replaced.
    noisy : bool, default False
        True for a model whose output is random at prediction time. Uses a sampling estimator
        with a standard error (all coalitions only when ``budget`` covers ``2**n``). The rules
        and their checks assume a deterministic output and must not be used for noisy outputs.
    interactions : bool, default True
        Keep the pair tables (pair effects and the pairwise interaction index). False saves
        memory; pair views then raise ``ValueError``.
    output : str, default "auto"
        Which model output is explained: "auto", "proba", "predict", "decision_function",
        "margin" or "log_odds". "auto": ``predict_proba`` for a classifier with
        ``classes_``, else ``decision_function`` for a classifier without ``predict_proba``
        (``LinearSVC``, ``SVC()``: its score, not the class label ``predict`` returns), else
        ``predict``, else the callable itself. "margin": the raw score
        (xgboost ``output_margin``, LightGBM ``raw_score``, else ``decision_function``).
        "log_odds": log-odds of the target class. A probability adds interactions of every
        order through the link function, so for classifiers "log_odds" or "margin" usually
        stays closer to the exactness class. A model without the needed method raises
        ``TypeError``.
    target : int, str or None, default None
        The output column to explain: a class label as in ``classes_``, a column index, or
        "all" (one result per class, from the same model calls, returned as a dict). Needed
        when the model returns more than two columns; a binary classifier explains column 1.
    units : str or None, default None
        Units of a regression output (for example "EUR"), used in texts and axis labels.
    feature_names : list of str or None, default None
        Names for the columns of an array input. Default: the DataFrame's column names, or
        ``x0, x1, ...``.
    categorical : list of str or None, default None
        Columns to treat as categorical in the global views, in addition to those detected from
        the dtypes (category, object, string, bool).
    groups : dict of str to list, or None, default None
        Groups of columns explained as one player, for example a one-hot block:
        ``{"colour": ["red", "green", "blue"]}``. A group's value is the Shapley value of the
        game played by the groups; it is not the sum of its columns' values in general.
    adjust : bool, default True
        Spread the efficiency gap (the amount by which the raw values miss
        ``prediction - baseline``) equally over the features, so that the values add up. The raw
        rule output stays in ``raw_values``. Inside the exactness class the gap is rounding only.
    seed : int or None, default None
        Seed of every random choice: background subsampling and sampling estimators (None uses
        the fixed seed 0 for those, so repeated runs are identical either way). For the hybrid
        rule an int also assigns features to the columns of its array at random; None keeps
        the deterministic assignment. Must be None or an int >= 0.
    max_background : int or None, default 100
        Most background rows used. None keeps every row (cost grows linearly with it).
    max_predictions : int, default 1_000_000
        Per-row number of predictions up to which the planner evaluates all coalitions (exact
        for every model) instead of a rule.
    max_memory : int or str, default "256MB"
        Memory cap of one model call (bytes, or a string such as "512MB" or "1GiB"); sets how
        many coalitions are batched into a call. It never changes the values of a row-wise
        deterministic model.
    max_result_memory : int or str, default "512MB"
        Memory cap of the pair tables kept by an :class:`ExplanationSet`. Above it the set keeps
        only the pair index, or only its sums over rows; views that need more then raise
        ``ValueError`` naming the memory needed.
    n_jobs : int, default 1
        Only 1 is accepted in this version (row batching already fills each model call).
    verbose : bool, default False
        Print the plan before evaluating.

    Raises
    ------
    TypeError
        An option of the wrong type (booleans accept only True or False), an unknown keyword, or
        a model that is neither callable nor has the method ``output`` needs.
    ValueError
        An out-of-range option (unknown ``goal``, ``method`` or ``output``, ``assume_order < 1``,
        ``n_jobs != 1``) or an empty background.
    ModelError
        The estimator is not fitted (a ``RuntimeError`` subclass).

    Warns
    -----
    ShapcubNote
        When the background has more than ``max_background`` rows and is subsampled.

    See Also
    --------
    explain : the same in one call.
    plan : the plan preview without an Explainer.

    Notes
    -----
    Creating an Explainer calls no model. Each call ``ex(x)`` evaluates ``plan.n_evaluations``
    coalitions per row, that is ``rows * coalitions * background rows`` predictions, batched
    into as few model calls as ``max_memory`` allows; with one background row, one more
    prediction per row (the instance again, in the same call) checks that the output is
    repeatable. Every view, text and table afterwards
    costs no model call.

    How the method is chosen (``plan.details()`` shows every option): small problems, whose
    ``2**n`` coalitions cost at most ``max_predictions`` predictions, use all coalitions and are
    exact for every model. Otherwise the default is the hybrid rule, exact if no group of 5 or
    more features interacts. Outside that class no rule has an error bound. In the authors'
    benchmark (tabular models with 12 to 101 features) the hybrid had lower median error than
    the best of 13 sampling and regression estimators at its own budget in all 32 settings
    outside its exactness class; that describes those models, not yours. When about 10%
    relative error is enough, sampling and regression estimators (KernelSHAP family, permutation
    sampling) are as cheap or cheaper. For tree ensembles a tree-specific algorithm such as
    ``shap.TreeExplainer`` is the better choice. Do not rely on the rules for threshold-like
    models (a hard cut, a single deep tree): the checks usually warn but can miss it.

    A data set keeps pair tables only for methods with a pair index (all coalitions, hybrid,
    H(a, b) with a, b >= 2) and ``interactions=True``.

    Examples
    --------
    >>> import numpy as np, shapcub
    >>> X = np.random.default_rng(0).normal(size=(200, 4))
    >>> def f(Z):
    ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
    >>> ex = shapcub.Explainer(f, X[:100])
    >>> ex.plan(X[100]).method                  # no model call yet
    'enumeration'
    >>> expl = ex(X[100])                       # one row -> Explanation
    >>> expl.guarantees["values"]
    'exact for every model'
    >>> bool(np.isclose(expl.values.sum(), expl.prediction - expl.baseline))
    True
    >>> es = ex(X[100:130])                     # several rows -> ExplanationSet
    >>> len(es), es.values.shape
    (30, (30, 4))

    The rule instead of all coalitions, and what it promises:

    >>> ex = shapcub.Explainer(f, X[:100], method="hybrid")
    >>> ex.plan(X[100]).guarantee.label
    'exact if interaction order <= 4'
    """

    def __init__(self, model, background=None, *, budget: int | None = None, goal="default",
                 assume_order: int | None = None, method: str = "auto", noisy: bool = False,
                 interactions: bool = True, output: str = "auto", target: int | str | None = None,
                 units: str | None = None, feature_names: Sequence[str] | None = None,
                 categorical: Sequence[str] | None = None,
                 groups: Mapping[str, Sequence[str | int]] | None = None, adjust: bool = True,
                 seed: int | None = None, max_background: int | None = 100,
                 max_predictions: int = 1_000_000, max_memory: int | str = "256MB",
                 max_result_memory: int | str = "512MB", n_jobs: int = 1,
                 verbose: bool = False, **unknown) -> None:
        """Check and store the options; see the class docstring. No model call."""
        for key in unknown:
            raise _unknown(key, ("model", "background") + _CTOR_OPTIONS)
        if not _is_int(n_jobs):
            raise TypeError(f"n_jobs={_shown(n_jobs)} is not accepted: n_jobs is 1 in this version; omit n_jobs")
        if n_jobs != 1:
            raise ValueError(f"n_jobs={n_jobs} is not accepted: n_jobs > 1 is not implemented (row batching "
                             "already fills each model call); omit n_jobs")
        _check_fitted(model)
        self.model = model
        self.background = background
        self.budget = _check_budget(budget)
        self.method = _check_common(goal, method, assume_order)
        self.goal = goal
        self.assume_order = None if assume_order is None else int(assume_order)
        self.noisy = _check_bool("noisy", noisy)
        self.interactions = _check_bool("interactions", interactions)
        if not isinstance(output, str) or output not in _mask.OUTPUTS:
            raise ValueError(f"unknown output {output!r}; accepted: {', '.join(map(repr, _mask.OUTPUTS))}")
        _mask._resolve_output(model, output)         # TypeError now for a model without the method
        self.output = output
        if isinstance(target, (bool, np.bool_)) or not (target is None or isinstance(target, (str, int, np.integer))):
            raise TypeError(f"target={_shown(target)} is not accepted: target is a class label as in classes_, "
                            "a column index (int) or 'all'; pass for example target=1")
        self.target = target
        self.units = _check_optional_str("units", units, "EUR")
        self.feature_names = _check_names("feature_names", feature_names)
        self.categorical = _check_names("categorical", categorical)
        self.groups = _check_groups(groups)
        self.adjust = _check_bool("adjust", adjust)
        self.seed = _check_seed(seed)
        max_background = _check_max_background(max_background)
        self.max_background = max_background
        self.max_predictions = _check_max_predictions(max_predictions)
        self.max_memory = _check_memory("max_memory", max_memory)
        self.max_result_memory = _check_memory("max_result_memory", max_result_memory)
        self.verbose = _check_bool("verbose", verbose)
        self._B0 = None if background is None else _n_rows_of(background)
        if self._B0 == 0:
            raise ValueError("the background is empty: pass at least one reference row")
        if self._B0 is not None and max_background is not None and self._B0 > max_background:
            # one note when the Explainer is built
            warnings.warn(f"background: {max_background} rows sampled from {self._B0:,} (max_background); "
                          f"to choose the reference rows yourself, pass at most {max_background} rows or a "
                          "larger max_background=", ShapcubNote, stacklevel=_user_stacklevel())

    # -------------------------------------------------------------- shared pieces
    def _masker(self, x, *, quiet: bool = False) -> _mask.Masker:
        with warnings.catch_warnings():
            if quiet:
                warnings.simplefilter("ignore", ShapcubNote)
            return _mask.Masker(self.model, x, self.background, output=self.output, target=self.target,
                                units=self.units, groups=self.groups, feature_names=self.feature_names,
                                categorical=self.categorical, max_memory=self.max_memory,
                                max_background=self.max_background, seed=self.seed)

    def _notes(self, masker: _mask.Masker) -> list[str]:
        B = masker.background_rows
        if self.background is None:
            return [f"background: {B:,} rows sampled from the {masker.background_rows_given:,} rows being "
                    "explained (pass background= to choose the reference)"]
        if masker.background_rows_given > B:
            return [f"background subsampled from {masker.background_rows_given:,} to {B:,} rows (max_background)"]
        return []

    def _reference(self, masker: _mask.Masker) -> str:
        B = masker.background_rows
        if self.background is None:
            return _reference(B, defaulted_from=masker.background_rows_given)
        return _reference(B, masker.background_rows_given)

    def _plan(self, masker: _mask.Masker, n_rows: int | None) -> Plan:
        return _planning.choose(
            masker.n, background_rows=masker.background_rows, budget=self.budget, goal=self.goal,
            assume_order=self.assume_order, method=self.method, noisy=self.noisy, seed=self.seed,
            model=self.model, max_predictions=self.max_predictions, output_kind=masker.output_kind,
            n_columns=len(masker.columns), n_rows=n_rows,
            bytes_per_row=None if n_rows is None else masker.bytes_per_row, max_memory=self.max_memory,
            max_result_memory=self.max_result_memory, has_pairs=self.interactions, notes=self._notes(masker))

    def _options(self) -> dict[str, Any]:
        """Options that change the results, for the checkpoint fingerprint (JSON-ready)."""
        def js(v):
            return v if v is None or isinstance(v, (bool, int, float, str)) else repr(v)
        return {"budget": self.budget, "goal": self.goal, "assume_order": self.assume_order,
                "method": self.method, "noisy": self.noisy, "interactions": self.interactions,
                "output": self.output, "target": js(self.target), "units": self.units,
                "feature_names": self.feature_names, "categorical": self.categorical,
                "groups": None if self.groups is None else {k: [js(c) for c in v] for k, v in self.groups.items()},
                "adjust": self.adjust, "seed": self.seed, "max_background": self.max_background,
                "max_predictions": self.max_predictions, "max_result_memory": str(self.max_result_memory),
                "chunk_rows": int(DEFAULTS["CHECKPOINT_ROWS"])}

    # -------------------------------------------------------------- public
    def plan(self, x=None) -> Plan:
        """Preview the method, cost and guarantee of explaining ``x``, without any model call.

        The plan is what ``self(x)`` would do: which method, why, how many coalitions per row,
        predictions and model calls, and the guarantee label. ``print(plan)`` gives the text;
        ``plan.details()`` adds the table of every option and the lower bound.

        Parameters
        ----------
        x : row(s) or None, default None
            One row (Series, 1-D array, one-row frame) gives the per-row plan. Several rows add
            the data-set lines: rows, total predictions, model calls and result memory. None
            plans for one row shaped like the background.

        Returns
        -------
        Plan
            The plan; see :class:`Plan`.

        Raises
        ------
        ValueError
            ``x`` is None and the Explainer has no background, or the rows do not match the
            background's columns.
        BudgetError
            ``budget`` is below the cost of the requested or cheapest method (a ``ValueError``).

        Notes
        -----
        No model call. The plan depends on the number of features, the background rows used
        and the options, never on the model's outputs.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(200, 14))
        >>> ex = shapcub.Explainer(lambda Z: Z.sum(axis=1), X[:100])
        >>> p = ex.plan(X[100])
        >>> p.method, p.n_evaluations, p.guarantee.label
        ('hybrid', 466, 'exact if interaction order <= 4')
        >>> p.n_predictions                         # 466 coalitions x 100 background rows
        46600
        >>> ex.plan(X[100:200]).n_rows
        100
        """
        if x is None:
            if self.background is None:
                raise ValueError("plan needs x or a background to count the background rows")
            first = _mask._rows_2d(self.background, "background")
            x1 = first.iloc[:1] if _mask._is_pandas(first, "DataFrame") else first[:1]
            return self._plan(self._masker(x1, quiet=True), None)
        masker = self._masker(x, quiet=True)
        return self._plan(masker, None if _is_single(x) else masker.n_rows)

    def __call__(self, x, *, progress="auto", checkpoint: str | Path | None = None,
                 **unknown) -> "Explanation | ExplanationSet | dict[str, Explanation | ExplanationSet]":
        """Explain one row, several rows, or every class of a classifier.

        The rows are evaluated with the plan that ``self.plan(x)`` shows; the options are those
        given when the Explainer was created.

        Parameters
        ----------
        x : row(s)
            One row (pandas Series, 1-D array or list, one-row DataFrame) or several (DataFrame,
            2-D array). Columns must match the background (by name for pandas, else by
            position).
        progress : "auto", bool or callable, default "auto"
            Progress lines on stderr. "auto" prints them only for runs above one million
            predictions and while more than 10 s are left; True always; False never. A callable
            receives a ``Progress`` record (calls, predictions and rows done, seconds left)
            after every model call.
        checkpoint : str, Path or None, default None
            Folder for a data set run: results are written every 100 rows, and a later call
            with the same folder and inputs resumes where it stopped, with bit-identical
            results. A folder from another run raises ``ValueError`` naming what differs. The
            model itself cannot be fingerprinted: do not reuse a folder after refitting it.

        Returns
        -------
        Explanation or ExplanationSet or dict
            :class:`Explanation` for one row, :class:`ExplanationSet` for several. With
            ``target="all"`` a dict from class label (or output column) to one of these, all
            computed from the same model calls.

        Raises
        ------
        TypeError
            An option that belongs to the constructor (``budget``, ``method``, ...), an unknown
            keyword, or a wrong type for ``progress`` or ``checkpoint``.
        ValueError
            Rows that do not match the background (missing or extra columns), one row without a
            background, a model with more than two output columns and no ``target``, or NaN or
            infinite model outputs.
        BudgetError
            ``budget`` is below the cost of the method (a ``ValueError``).
        ModelError
            The model raised on the masked rows; chained to the original exception.

        Warns
        -----
        ShapcubWarning
            Once per call, with the verdict headline, when any check fired (for a data set: in
            any row).
        ShapcubNote
            When the background is sampled from the explained rows, or a probability had to be
            clipped for ``output="log_odds"``.

        Notes
        -----
        Cost: ``rows * plan.n_evaluations * background rows`` predictions, batched across rows
        into ``plan.n_model_calls`` model calls (see ``self.plan(x)``); with one background row,
        one more prediction per row, in the same calls, checks that the output is repeatable.
        Everything computed afterwards (views, texts, tables, ``es[i]``) costs no model call.

        Guarantee: each number carries the label in ``.guarantees``. The checks run on every row
        and can only warn; when none fires, the values are still not proven exact.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(200, 4))
        >>> ex = shapcub.Explainer(lambda Z: Z[:, 0] * Z[:, 1], X[:100])
        >>> type(ex(X[100])).__name__, type(ex(X[100:110])).__name__
        ('Explanation', 'ExplanationSet')
        >>> ex(X[100], budget=50)
        Traceback (most recent call last):
        ...
        TypeError: budget is set when the Explainer is created: ...
        """
        for key in unknown:
            if key in _CTOR_OPTIONS:
                raise TypeError(f"{key} is set when the Explainer is created: Explainer(model, background, {key}=…)")
            raise _unknown(key, _CALL_OPTIONS)
        _check_progress(progress)
        _check_checkpoint(checkpoint)
        single = _is_single(x)
        masker = self._masker(x)
        plan = self._plan(masker, None if single else masker.n_rows)
        if self.verbose:
            print(plan)
        dep = _diag.dependence_note(masker.background_numeric, masker.background_numeric_names)
        design = _eval.probe_design(lambda g: _inter.run_rule(plan, g), plan.n)
        if single:
            return self._explain_row(masker, plan, design, dep, progress)
        return self._explain_set(x, masker, plan, design, dep, progress, checkpoint)

    # -------------------------------------------------------------- one row
    def _columns(self, masker: _mask.Masker) -> list[tuple[Any, str, Any]]:
        """(dict key or None, output_name, target_label) per explained output column."""
        cols = list(masker._cols)
        if len(cols) == 1 and not (isinstance(self.target, str) and self.target == "all"):
            return [(None, masker.output_name, masker.target_label)]
        labels = masker._classes if masker._classes is not None and len(masker._classes) == masker._n_out else None
        base = masker.output_name
        out = []
        for j in cols:
            j = int(j)
            if labels is not None:
                out.append((labels[j], f"{base}[:, {j}] (class '{labels[j]}')", str(labels[j])))
            else:
                out.append((j, f"{base}[:, {j}]", None))
        return out

    def _context(self, masker, plan, dep) -> VerdictContext:
        return _verdict_context(plan=plan, feature_names=tuple(masker.feature_names), output_kind=masker.output_kind,
                                output_dtype=str(masker.output_dtype), background_rows=masker.background_rows,
                                assume_order=self.assume_order, dependence=dep,
                                has_pairs=bool(self.interactions) and plan.pair_storage != "none")

    def _provenance(self, masker) -> dict[str, Any]:
        return {"background_sha1": masker.background_sha1, "background_rows_given": masker.background_rows_given}

    def _explain_row(self, masker, plan, design, dep, progress):
        cb, close = _progress_fn(progress, 1, plan.n_model_calls or 1, plan.n_predictions)
        try:
            (_, store), = list(_eval.evaluate_rows(masker, design, [0], progress=cb))
        finally:
            close()
        ctx = self._context(masker, plan, dep)
        out = {}
        for c, (key, name, label) in enumerate(self._columns(masker)):
            words = output_words(masker.output_kind, name, label, _model_units(masker))
            e = _explain_column(plan, store, c, ctx=ctx, words=words, names=masker.feature_names,
                                feature_values=masker.feature_values, display_values=masker.display_values,
                                groups=masker.groups, output_name=name, output_kind=masker.output_kind,
                                model_name=masker.model_name, reference=self._reference(masker),
                                adjust=self.adjust, interactions=self.interactions,
                                provenance=self._provenance(masker))
            _warn_once(e)
            out[key] = e
        return out[None] if None in out else out

    # -------------------------------------------------------------- a data set
    def _fingerprint(self, masker, plan, column_key) -> dict[str, Any]:
        h = hashlib.sha1()
        h.update(np.ascontiguousarray(masker.data).tobytes())
        h.update(np.ascontiguousarray(masker.codes).tobytes())
        h.update(json.dumps(masker.categories, sort_keys=True, default=str).encode())
        h.update(json.dumps(masker.feature_names).encode())
        return {"shapcub": _X._package_version(), "plan": _types.to_dict(plan), "options": self._options(),
                "background_sha1": masker.background_sha1, "rows_sha1": h.hexdigest(),
                "model": masker.model_name, "column": None if column_key is None else str(column_key)}

    def _explain_set(self, x, masker, plan, design, dep, progress, checkpoint):
        from . import explanation_set as _ES
        from . import persist as _persist

        N, chunk = masker.n_rows, int(DEFAULTS["CHECKPOINT_ROWS"])
        index = _row_labels(x, N)
        reference = self._reference(masker)
        prov = self._provenance(masker)
        want_all = isinstance(self.target, str) and self.target == "all"
        if checkpoint is not None and want_all and masker._cols is None:
            raise ValueError("checkpoint= with target='all' needs a classifier with classes_ (the number of "
                             "output columns must be known before the first model call)")

        # columns known before any call (classifiers): checkpoints can be opened now
        pre_cols = self._columns(masker) if masker._cols is not None else None
        ckpts: dict[Any, Any] = {}
        done: dict[Any, set] = {}
        if checkpoint is not None:
            root = Path(checkpoint)
            # a model without classes_ (regressor, callable): without target='all' (refused above) the
            # explained output is one column under the key None, whatever the model returns; its name
            # is known only after the first call (and read back from the context file on a full resume)
            keys = [None] if pre_cols is None else [key for key, _, _ in pre_cols]
            dirs = _class_dirs(keys)
            for key in keys:
                d = root if key is None else root / dirs[key]
                ckpts[key] = _persist.Checkpoint(d, self._fingerprint(masker, plan, key), N, chunk)
                done[key] = set(ckpts[key].done_chunks())
        chunks = [(s, min(s + chunk, N)) for s in range(0, N, chunk)]
        todo_rows = [r for s, e in chunks if not all((s, e) in done.get(k, ()) for k in ckpts) or not ckpts
                     for r in range(s, e)]

        builders: dict[Any, Any] = {}
        words_of: dict[Any, Any] = {}
        ctx = None
        cols = pre_cols

        def make_builders(ctx_, cols_, words_):
            for key, name, _ in cols_:
                builders[key] = _ES.SetBuilder(
                    plan, N, names=masker.feature_names, groups=masker.groups, is_group=masker.is_group,
                    categorical=masker.categorical, categories=masker.categories, index=index,
                    output_name=name, output_kind=masker.output_kind, output_words=words_[key],
                    model_name=masker.model_name, reference=reference, verdict_context=ctx_,
                    provenance=prov, max_result_memory=self.max_result_memory, chunk_rows=chunk)

        if not todo_rows:                          # fully resumed: no model call at all
            ctx, words_of, cols = _read_context(Path(checkpoint), cols)
            make_builders(ctx, cols, words_of)
        calls_before = masker.n_model_calls
        m = plan.n_evaluations
        calls_planned = math.ceil(len(todo_rows) * m / masker._per_call) if todo_rows else 0
        cb, close = _progress_fn(progress, len(todo_rows), calls_planned, len(todo_rows) * m * plan.background_rows)
        nofv = np.full(masker.n, None, dtype=object)
        try:
            for row, store in (_eval.evaluate_rows(masker, design, todo_rows, progress=cb) if todo_rows else ()):
                if ctx is None:                    # output dtype, names and labels exist only now
                    ctx = self._context(masker, plan, dep)
                    cols = self._columns(masker)
                    words_of = {key: output_words(masker.output_kind, name, label, _model_units(masker))
                                for key, name, label in cols}
                    make_builders(ctx, cols, words_of)
                    if checkpoint is not None:
                        _write_context(Path(checkpoint), ctx, words_of, cols)
                        # load finished chunks now that the builders exist
                        for key, ck in ckpts.items():
                            for s, e in sorted(done[key]):
                                builders[key].load_chunk(s, e, ck.read_chunk(s, e))
                data, codes = masker.row_data([row])
                for c, (key, name, _) in enumerate(cols):
                    s, e = row - row % chunk, min(row - row % chunk + chunk, N)
                    if ckpts and (s, e) in done[key]:
                        continue
                    ex = _explain_column(plan, store, c, ctx=ctx, words=words_of[key], names=masker.feature_names,
                                         feature_values=nofv, display_values=None, groups=masker.groups,
                                         output_name=name, output_kind=masker.output_kind,
                                         model_name=masker.model_name, reference=reference, adjust=self.adjust,
                                         interactions=self.interactions, provenance=prov)
                    builders[key].add(row, ex, data=data[0], codes=codes[0])
                    if row == e - 1 and key in ckpts:
                        ckpts[key].write_chunk(s, e, builders[key].export_chunk(s, e))
                        done[key].add((s, e))
        finally:
            close()
        if not todo_rows:
            for key, ck in ckpts.items():
                for s, e in sorted(done[key]):
                    builders[key].load_chunk(s, e, ck.read_chunk(s, e))
        resumed = len(todo_rows) < N
        # a resumed set reports the whole run's planned cost, so that it equals the uninterrupted set
        calls = masker.n_model_calls - calls_before
        if resumed and plan.n_model_calls is not None:
            calls = plan.n_model_calls
        preds = N * plan.n_evaluations * plan.background_rows    # the repeatability check is said, not counted
        out = {}
        for key, _, _ in cols:
            es = builders[key].finish(n_model_calls=calls, n_predictions=preds)
            _warn_once(es)
            out[key] = es
        return out[None] if None in out else out


def _safe(key: Any) -> str:
    s = "".join(ch if ch.isalnum() or ch in "-_.=+" else "_" for ch in str(key))
    return s or "_"


def _class_dirs(keys: Sequence[Any]) -> dict[Any, str]:
    """Checkpoint subdirectory per class key: ``class_{safe label}``; labels that sanitise to the same
    name (``"a b"`` and ``"a_b"``, or labels differing only in case on a case-insensitive file system)
    get a short hash of the label, so that two classes never share a directory."""
    names = {k: f"class_{_safe(k)}" for k in keys if k is not None}
    seen: dict[str, int] = {}
    for v in names.values():
        seen[v.lower()] = seen.get(v.lower(), 0) + 1
    for k, v in names.items():
        if seen[v.lower()] > 1:
            names[k] = f"{v}-{hashlib.sha1(str(k).encode()).hexdigest()[:8]}"
    return names


def _write_context(root: Path, ctx: VerdictContext, words_of: Mapping[Any, Any], cols) -> None:
    """What a later, fully resumed call cannot recompute without a model call: the verdict context
    (output dtype), the output words of each column and the output name and label of each column
    (a regressor's name, e.g. ``predict[:, 1]``, is known only after a call). Written atomically."""
    root.mkdir(parents=True, exist_ok=True)
    doc = {"context": _types.to_dict(ctx),
           "words": {str(k): _types.to_dict(w) for k, w in words_of.items()},
           "columns": {str(k): [name, label] for k, name, label in cols}}
    tmp = root / f".{_CONTEXT_FILE}.tmp{os.getpid()}"
    tmp.write_text(json.dumps(doc, allow_nan=False))
    os.replace(tmp, root / _CONTEXT_FILE)


def _read_context(root: Path, cols) -> tuple[VerdictContext, dict, list]:
    """(context, words per key, columns); ``cols`` None (a model without classes_) -> the single
    column under the key None, its name and label read from the file."""
    path = root / _CONTEXT_FILE
    if not path.exists():
        raise ValueError(f"checkpoint {root} has every chunk but no {_CONTEXT_FILE}; delete the directory "
                         "and run again")
    doc = json.loads(path.read_text())
    ctx = _types.from_dict(VerdictContext, doc["context"])
    if cols is None:
        name, label = doc["columns"][str(None)]
        cols = [(None, name, label)]
    words = {key: _types.from_dict(_types.OutputWords, doc["words"][str(key)]) for key, _, _ in cols}
    return ctx, words, cols


# ------------------------------------------------------------------ functions
def explain(model, x, background=None, **options) -> "Explanation | ExplanationSet | dict[str, Any]":
    """Explain one prediction, or a data set, with Shapley values that carry a stated guarantee.

    A feature's Shapley value is its share of ``prediction - baseline``: the model's output for
    ``x`` minus the average output over the background (the reference rows). The values add up
    to that difference. shapcub computes them from a fixed set of coalitions (``x`` with some
    features replaced by background values) chosen before any model call, and states for every
    number when it is exact.

    ``explain(model, x, background, **options)`` is ``Explainer(model, background,
    **options)(x)``. Use :class:`Explainer` to explain several inputs with the same settings.

    Parameters
    ----------
    model : estimator or callable
        A fitted estimator with ``predict_proba`` or ``predict``, or any function from a batch
        of rows to one output per row. The output must be deterministic. See :class:`Explainer`.
    x : row(s)
        One row (Series, 1-D array or list, one-row DataFrame) gives an :class:`Explanation`;
        several rows (DataFrame, 2-D array) give an :class:`ExplanationSet`.
    background : DataFrame, 2-D array or None, default None
        Reference rows, usually a sample of the training data; at most ``max_background`` (100)
        are used, sampled deterministically, with a note. None is allowed only for several
        rows, which then serve as their own reference.
    **options
        Any option of :class:`Explainer` (``budget``, ``goal``, ``assume_order``, ``method``,
        ``noisy``, ``interactions``, ``output``, ``target``, ``units``, ``feature_names``,
        ``categorical``, ``groups``, ``adjust``, ``seed``, ``max_background``,
        ``max_predictions``, ``max_memory``, ``max_result_memory``, ``n_jobs``, ``verbose``)
        and of its call (``progress``, ``checkpoint``).

    Returns
    -------
    Explanation or ExplanationSet or dict
        One row: :class:`Explanation`. Several rows: :class:`ExplanationSet`. With
        ``target="all"``: a dict from class label to one of these.

    Raises
    ------
    TypeError
        An unknown option, an option of the wrong type, or a model without the needed method.
    ValueError
        One row without a background, columns that do not match, an out-of-range option, a
        multi-class model without ``target``, or NaN or infinite model outputs.
    BudgetError
        ``budget`` below the cost of the method (a ``ValueError``).
    ModelError
        The model is not fitted, or raised on the masked rows (a ``RuntimeError``).

    Warns
    -----
    ShapcubWarning
        Once, with the verdict headline, when a check fired.
    ShapcubNote
        When the background was subsampled or taken from the explained rows.

    See Also
    --------
    Explainer : all options in detail.
    plan : the method, cost and guarantee before any model call.
    explain_game : a set function instead of a model.

    Notes
    -----
    Cost: ``plan.n_evaluations`` coalitions per row, each predicted on every background row,
    batched into few model calls (``expl.n_model_calls``). With few features all ``2**n``
    coalitions are used (exact for every model). Otherwise the default hybrid rule is exact if
    no group of 5 or more features interacts, for example 466 coalitions instead of 16,384 at
    14 features. Whether your model is in that class cannot be checked: the checks run on
    every row and can only warn, and a row without warning is not proven exact. Do not use the
    rules for noisy outputs (pass ``noisy=True``) and do not rely on them for threshold-like
    models; for tree ensembles a tree-specific algorithm (``shap.TreeExplainer``) is the better
    choice, and for a loose target (about 10% error) sampling estimators are as cheap or cheaper.

    Examples
    --------
    A model on scikit-learn's bundled diabetes data (10 features, so all 1,024 coalitions fit
    within the default ``max_predictions``):

    >>> import shapcub
    >>> from sklearn.datasets import load_diabetes
    >>> from sklearn.svm import SVR
    >>> X, y = load_diabetes(return_X_y=True, as_frame=True)
    >>> model = SVR(C=50.0).fit(X[:300], y[:300])
    >>> expl = shapcub.explain(model, X.iloc[300], X[:300])
    >>> print(expl.verdict)
    No warning: all 1,024 coalitions were evaluated, so the values are exact up to rounding.
    >>> expl.guarantees["values"]
    'exact for every model'
    >>> round(float(expl.values.sum() - (expl.prediction - expl.baseline)), 9)
    0.0

    Read on with ``expl`` (the echo), ``expl.plot()``, ``print(expl.text())`` and
    ``expl.to_pandas()``. Several rows give an ExplanationSet:

    >>> es = shapcub.explain(model, X.iloc[300:320], X[:300], progress=False)
    >>> len(es), es.verdict.n_warned
    (20, 0)
    """
    call = {k: options.pop(k) for k in _CALL_OPTIONS if k in options}
    return Explainer(model, background, **options)(x, **call)


def explain_game(game: Callable[[np.ndarray], np.ndarray], n: int, *,
                 feature_names: Sequence[str] | None = None, feature_values: Sequence | None = None,
                 background_rows: int = 1, output_name: str = "game", output_kind="game",
                 output_dtype: np.dtype = np.float64, budget: int | None = None, goal="default",
                 assume_order: int | None = None, method: str = "auto", noisy: bool = False,
                 interactions: bool = True, adjust: bool = True, seed: int | None = None,
                 max_predictions: int = 1_000_000, keep_game: bool = False) -> Explanation:
    """Explain a set function (a cooperative game) instead of a model.

    A game gives a number for every coalition of ``n`` players. Here it is a function that
    receives a boolean array of shape ``(m, n)`` (row ``r`` marks the players present in
    coalition ``r``) and returns ``m`` floats. The result is an :class:`Explanation` with the
    same views, texts and checks as for a model; the echo says "players removed from the
    coalition" instead of "features replaced independently".

    Parameters
    ----------
    game : callable
        ``game(S) -> values`` with ``S`` a bool array ``(m, n)`` and ``values`` of shape
        ``(m,)``. It must be deterministic (checked on the full coalition, see Notes); pass
        ``noisy=True`` for a random game.
    n : int
        Number of players, at least 1.
    feature_names : list of str or None, default None
        One name per player; default ``x0, x1, ...``. Names must be distinct.
    feature_values : sequence or None, default None
        One value per player, shown beside its name in tables and figures.
    background_rows : int, default 1
        Number of model outputs averaged behind each game value, if the game stands for such an
        average. Used only for the cost accounting and the rounding level of the checks.
    output_name : str, default "game"
        Name of the output in texts and axis labels.
    output_kind : str, default "game"
        Kind of output for the wording: "game", "prediction", "probability", "log_odds" or
        "margin".
    output_dtype : numpy dtype, default np.float64
        Precision of the game's values; float32 raises the rounding level of the checks.
    budget, goal, assume_order, method, noisy : see Explainer
        As in :class:`Explainer`.
    interactions, adjust, seed, max_predictions : see Explainer
        As in :class:`Explainer`.
    keep_game : bool, default False
        Keep a reference to ``game`` on the explanation (never saved), so that
        :meth:`Explanation.triple` and :meth:`Explanation.interactions` can evaluate the
        coalitions of size 3 and n - 3 that a rule did not evaluate (two per triple).

    Returns
    -------
    Explanation
        The values of the ``n`` players, with guarantee labels and verdict.

    Raises
    ------
    TypeError
        ``game`` is not callable, or an option has the wrong type.
    ValueError
        ``n < 1``, a wrong number of names or values, duplicate names, a game that returns
        several columns, an out-of-range option, or NaN or infinite values.
    BudgetError
        ``budget`` below the cost of the method (a ``ValueError``).

    Warns
    -----
    ShapcubWarning
        Once, with the verdict headline, when a check fired.

    Notes
    -----
    Cost: one call of ``game`` with ``plan.n_evaluations`` coalitions plus the full coalition a
    second time, which checks that the game is repeatable (D0: a game that returns different values
    for the same coalition is warned about, and its labels say "not repeatable: no guarantee").
    A :class:`~shapcub.games.TableGame` or :class:`~shapcub.games.DividendGame` is deterministic by
    construction and is called on the ``plan.n_evaluations`` coalitions only. With
    ``keep_game=True`` the game is called again only by ``expl.triple`` and ``expl.interactions``,
    for coalitions the plan did not evaluate; the echo and the notes count them.

    Examples
    --------
    A game with one pair interaction: the pair's value is split equally.

    >>> import numpy as np, shapcub
    >>> def v(S):
    ...     return 2.0 * S[:, 0] + 1.0 * (S[:, 1] & S[:, 2])
    >>> expl = shapcub.explain_game(v, 4, feature_names=["a", "b", "c", "d"])
    >>> expl.values.round(6).tolist()
    [2.0, 0.5, 0.5, 0.0]
    >>> expl.guarantees["values"]
    'exact for every model'

    With a rule, a kept game lets a triple be evaluated later (2 more game evaluations):

    >>> def w(S):
    ...     return S.sum(axis=1) + 3.0 * (S[:, 0] & S[:, 1] & S[:, 2])
    >>> expl = shapcub.explain_game(w, 16, method="hybrid", keep_game=True)
    >>> t = expl.triple(0, 1, 2)
    >>> t.absent, t.present, t.extra_evaluations
    (3.0, 3.0, 2)
    """
    n = _check_int("n", n, 1, "the number of players", "pass for example n=5")
    if not callable(game):
        raise TypeError("game must be a callable on boolean coalition arrays of shape (m, n)")
    budget = _check_budget(budget)
    method = _check_common(goal, method, assume_order)
    seed = _check_seed(seed)
    noisy = _check_bool("noisy", noisy)
    interactions = _check_bool("interactions", interactions)
    adjust = _check_bool("adjust", adjust)
    keep_game = _check_bool("keep_game", keep_game)
    max_predictions = _check_max_predictions(max_predictions)
    B = _check_int("background_rows", background_rows, 1, "the number of background rows behind each value",
                   "pass for example background_rows=100, or omit it")
    if not isinstance(output_name, str):
        raise TypeError(f"output_name={_shown(output_name)} is not accepted: output_name is a string; "
                        "pass for example output_name='payoff'")
    if not isinstance(output_kind, str) or output_kind not in _OUTPUT_KINDS:
        raise ValueError(f"output_kind={_shown(output_kind)} is not accepted: output_kind is one of "
                         f"{', '.join(map(repr, _OUTPUT_KINDS))}; omit it for a game")
    try:
        output_dtype = np.dtype(output_dtype)
    except TypeError:
        raise TypeError(f"output_dtype={_shown(output_dtype)} is not accepted: output_dtype is a numeric numpy "
                        "dtype; pass for example output_dtype=np.float32") from None
    if output_dtype.kind not in "iuf":
        raise ValueError(f"output_dtype={output_dtype} is not accepted: output_dtype is a numeric numpy dtype; "
                         "pass for example output_dtype=np.float32")
    if feature_names is not None and (isinstance(feature_names, (str, bytes, Mapping))
                                      or not hasattr(feature_names, "__iter__")):
        raise TypeError(f"feature_names={_shown(feature_names)} is not accepted: feature_names is a list of "
                        "n names; pass for example feature_names=['a', 'b']")
    if feature_values is not None and (isinstance(feature_values, (str, bytes, Mapping))
                                       or not hasattr(feature_values, "__len__")):
        raise TypeError(f"feature_values={_shown(feature_values)} is not accepted: feature_values is a list "
                        "of n values; pass for example feature_values=[1.0, 'red']")
    names = [f"x{i}" for i in range(n)] if feature_names is None else [str(s) for s in feature_names]
    if len(names) != n:
        raise ValueError(f"feature_names has {len(names)} name{'' if len(names) == 1 else 's'} for {n} players; "
                         f"pass {n} names, one per player, or omit feature_names")
    if len(set(names)) != n:
        raise ValueError("duplicate feature names")
    if feature_values is not None and len(feature_values) != n:
        raise ValueError(f"feature_values has {len(feature_values)} values for {n} players")
    plan = _planning.choose(n, background_rows=B, budget=budget, goal=goal, assume_order=assume_order,
                            method=method, noisy=noisy, seed=seed, model=None,
                            max_predictions=max_predictions, output_kind=output_kind)
    design = _eval.probe_design(lambda g: _inter.run_rule(plan, g), n)
    # a game has no repeated input: its full coalition is evaluated twice in the one call (D0), except
    # for the package's own table and dividend games, which are deterministic by construction
    games = importlib.import_module(f"{__package__}.games")
    repeat = not isinstance(game, (games.TableGame, games.DividendGame))
    plan = _planning._with_repeat_check(plan, True if repeat else None)
    store = _eval.CoalitionStore.evaluate(_eval._RepeatCheck(game) if repeat else game, design,
                                          output_dtype=np.dtype(output_dtype))
    if store.n_outputs != 1:
        raise ValueError(f"the game returned {store.n_outputs} output columns; explain_game explains one: "
                         "return m floats")
    ctx = _verdict_context(plan=plan, feature_names=tuple(names), output_kind=output_kind,
                           output_dtype=str(np.dtype(output_dtype)), background_rows=B,
                           assume_order=None if assume_order is None else int(assume_order), dependence=None,
                           has_pairs=interactions, is_game=True)
    words = output_words(output_kind, output_name, None, None)
    if feature_values is None:
        values = np.full(n, None, dtype=object)
        display = None
    else:
        values = np.empty(n, dtype=object)
        values[:] = list(feature_values)
        display = [fmt_value(v, 3) if isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))
                   else str(v) for v in values]
    e = _explain_column(plan, store, 0, ctx=ctx, words=words, names=names, feature_values=values,
                        display_values=display, groups=None, output_name=output_name, output_kind=output_kind,
                        model_name="game", reference=_reference(B), adjust=adjust, interactions=interactions,
                        provenance={"game": True})
    if keep_game:
        e._game = game
    _warn_once(e)
    return e


MEDIA_MAX_PREDICTIONS = 20_000      # all coalitions up to 14 players, the hybrid above


def _explain_media_game(game: Callable[[np.ndarray], np.ndarray], n: int, *, names: Sequence[str],
                        media: "_types.MediaInfo", model_name: str = "model", output_name: str | None = None,
                        output_kind: str = "game", target_label: str | None = None, units: str | None = None,
                        output_dtype: Any = None, feature_values: Sequence | None = None,
                        budget: int | None = None, method: str = "auto", noisy: bool = False,
                        seed: int | None = None, max_predictions: int = 20_000,
                        interactions: bool = True, adjust: bool = True) -> Explanation:
    """The Explanation of an image or text game: the entry the front ends call.

    Internal (``shapcub.image`` and ``shapcub.language`` call it; users call ``explain_image`` and
    ``explain_text``). The flow is that of :func:`explain_game`, with three differences:

    * cost policy: ``max_predictions`` defaults to 20,000, so all coalitions are evaluated up to 14
      players (exact for every model) and the hybrid rule above, with its label and checks;
    * repeatability: the full coalition is evaluated a second time in a SEPARATE call of ``game``
      (``evaluation._SeparateRepeatCheck``), so that a model batched with ``FixedBatches`` sees the
      full input in another batch; the plan carries ``evaluation.REPEAT_NOTE_SEPARATE``;
    * the result carries ``media`` (with ``media.game`` set to ``game``) and keeps the game
      (``expl._game``), so that ``expl.triple`` can evaluate coalitions a rule did not.

    Parameters
    ----------
    game : callable
        ``game(S) -> values``: S a bool array (m, n), values (m,) floats (one explained output per
        coalition; for a model, already reduced to the target, e.g. log-odds of the class fixed on
        the full input). Typically an ``evaluation.RenderedGame``, whose ``n_model_calls`` and
        ``n_predictions`` (inputs scored) the explanation reports; any other callable is counted
        by its calls and coalitions.
    n : int
        Number of players, at least 1; equals ``media.n_players``.
    names : sequence of str
        Distinct player names (``feature_names``), e.g. "segment 1", or "great (word 4)".
    media : MediaInfo
        Input, players, removal and output; returned as ``expl.media`` with ``game`` attached.
    model_name : str, default "model"
        The model's name for the echo.
    output_name : str or None, default None
        The output's name for texts and axes; None uses ``media.output``.
    output_kind : str, default "game"
        "game", "prediction", "probability", "log_odds" or "margin" (wording and units).
    target_label : str or None, default None
        The target class's name (for the output words).
    units : str or None, default None
        Units of a "game" or "prediction" output.
    output_dtype : numpy dtype or None, default None
        Precision of the model's outputs (float32 raises the rounding level of the checks);
        None reads ``game.output_dtype`` or the dtype returned.
    feature_values : sequence or None, default None
        One display value per player (e.g. the word), or None.
    budget, method, noisy, seed, interactions, adjust : see Explainer
        As in :func:`explain_game`.
    max_predictions : int, default 20_000
        All coalitions when ``2**n`` fits, else the planner's rule.

    Returns
    -------
    Explanation
        With ``media`` set, the game kept, ``model_name`` and ``provenance["media"]`` set to the
        modality.

    Raises
    ------
    TypeError, ValueError, BudgetError
        As :func:`explain_game`; also when ``media`` is not a MediaInfo or its number of players
        differs from ``n``.

    Notes
    -----
    Cost: ``plan.n_evaluations`` coalitions in one call of ``game`` (batched into model calls by
    the game itself) plus the full coalition again in one more call.

    Examples
    --------
    >>> import numpy as np
    >>> from shapcub import api, _types
    >>> text = "not bad at all"
    >>> spans = np.array([[0, 3], [4, 7], [8, 10], [11, 14]])
    >>> media = _types.MediaInfo(modality="text", input=text, players=spans,
    ...     player_labels=("not", "bad", "at", "all"), player_kind="word", player_params={"unit": "word"},
    ...     removal="delete", removal_params={}, output="score of a toy model", output_params={})
    >>> def game(S):
    ...     return 2.0 * (S[:, 0] & S[:, 1]) - 1.0 * S[:, 1]
    >>> expl = api._explain_media_game(game, 4, names=["not", "bad", "at", "all"], media=media)
    >>> expl.values.tolist(), expl.media.modality
    ([1.0, 0.0, 0.0, 0.0], 'text')
    """
    import dataclasses as _dc
    n = _check_int("n", n, 1, "the number of players", "pass for example n=5")
    if not callable(game):
        raise TypeError("game must be a callable on boolean coalition arrays of shape (m, n)")
    if not isinstance(media, _types.MediaInfo):
        raise TypeError(f"media must be a shapcub._types.MediaInfo, not {type(media).__name__}")
    if media.n_players != n:
        raise ValueError(f"media has {media.n_players} players, n is {n}")
    budget = _check_budget(budget)
    method = _check_common("default", method, None)
    seed = _check_seed(seed)
    noisy = _check_bool("noisy", noisy)
    interactions = _check_bool("interactions", interactions)
    adjust = _check_bool("adjust", adjust)
    max_predictions = _check_max_predictions(max_predictions)
    if not isinstance(model_name, str):
        raise TypeError("model_name must be a str")
    output_name = media.output if output_name is None else output_name
    if not isinstance(output_name, str):
        raise TypeError("output_name must be a str or None")
    if not isinstance(output_kind, str) or output_kind not in _OUTPUT_KINDS:
        raise ValueError(f"output_kind={_shown(output_kind)} is not accepted: one of "
                         f"{', '.join(map(repr, _OUTPUT_KINDS))}")
    names = [str(s) for s in _check_names("names", names) or []]
    if len(names) != n or len(set(names)) != n:
        raise ValueError(f"names must hold {n} distinct names, one per player")
    if feature_values is not None and len(feature_values) != n:
        raise ValueError(f"feature_values has {len(feature_values)} values for {n} players")
    if output_dtype is not None:
        output_dtype = np.dtype(output_dtype)
    plan = _planning.choose(n, background_rows=1, budget=budget, goal="default", assume_order=None,
                            method=method, noisy=noisy, seed=seed, model=None,
                            max_predictions=max_predictions, output_kind=output_kind)
    design = _eval.probe_design(lambda g: _inter.run_rule(plan, g), n)
    plan = _planning._with_repeat_check(plan, None)
    plan = _dc.replace(plan, notes=tuple(plan.notes) + (_eval.REPEAT_NOTE_SEPARATE,))
    store = _eval.CoalitionStore.evaluate(_eval._SeparateRepeatCheck(game), design, output_dtype=output_dtype)
    if store.n_outputs != 1:
        raise ValueError(f"the game returned {store.n_outputs} output columns; it must return one value per "
                         "coalition (reduce the model's scores to the target first)")
    ctx = _verdict_context(plan=plan, feature_names=tuple(names), output_kind=output_kind,
                           output_dtype=str(store.output_dtype), background_rows=1, assume_order=None,
                           dependence=None, has_pairs=interactions, is_game=True)
    words = output_words(output_kind, output_name, target_label, units)
    if media.output_params.get("output_name_given"):        # output_name= of explain_text / explain_image
        words = named_output_words(words, output_name)
    if feature_values is None:
        values, display = np.full(n, None, dtype=object), None
    else:
        values = np.empty(n, dtype=object)
        values[:] = list(feature_values)
        display = [str(v) for v in values]
    kind = media.player_kind or "player"
    e = _explain_column(plan, store, 0, ctx=ctx, words=words, names=names, feature_values=values,
                        display_values=display, groups=None, output_name=output_name, output_kind=output_kind,
                        model_name=model_name, reference=f"every {kind} absent",
                        adjust=adjust, interactions=interactions,
                        provenance={"game": True, "media": media.modality, "model": model_name})
    e.media = _dc.replace(media, game=game)
    e._game = game
    e.verdict = _media_verdict(e.verdict, n)
    _warn_once(e)
    return e


def _media_verdict(verdict: "_types.Verdict", n: int) -> "_types.Verdict":
    """The verdict of an image or text explanation with the remedy it can act on: explain_image and
    explain_text take no ``goal=``, and their ``max_predictions`` (20,000) is below 2**n above 14 players,
    so 'goal="exact"' becomes 'method="enumeration", max_predictions=2**n' everywhere in the verdict."""
    import dataclasses as _dc
    old = 'goal="exact"'
    new = f'method="enumeration", max_predictions={2 ** n:_}'
    if old not in verdict.remedy and old not in verdict.headline and not any(old in c.sentence for c in verdict.checks):
        return verdict
    checks = tuple(_dc.replace(c, sentence=c.sentence.replace(old, new)) for c in verdict.checks)
    return _dc.replace(verdict, headline=verdict.headline.replace(old, new), remedy=verdict.remedy.replace(old, new),
                       checks=checks)


def _rows_first(fn):
    """plan(model, x, background) in the order of explain() gets the targeted message of a model given
    first, not Python's bare 'takes from 1 to 2 positional arguments' (the signature stays the same)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if len(args) > 2 and _looks_like_model(args[0]):
            raise TypeError(_MODEL_FIRST)
        return fn(*args, **kwargs)
    return wrapper


_MODEL_FIRST = ("plan takes the rows first: shapcub.plan(X, background, model=model), or "
                "shapcub.Explainer(model, background).plan(X)")


@_rows_first
def plan(x_or_n, background=None, *, budget: int | None = None, goal="default",
         assume_order: int | None = None, method: str = "auto", noisy: bool = False,
         groups: Mapping[str, Sequence[str | int]] | None = None, model=None, seed: int | None = None,
         max_background: int | None = 100, max_predictions: int = 1_000_000,
         max_memory: int | str = "256MB", max_result_memory: int | str = "512MB",
         output: str = "auto", target: int | str | None = None) -> Plan:
    """Preview the method, cost and guarantee for some rows or a number of features; no model call.

    Use it before a long run: it says which method would be used and why, how many coalitions
    per row, predictions and model calls it costs, and what the results will guarantee.
    ``print(shapcub.plan(...))`` gives the text; ``.details()`` adds every option.

    Parameters
    ----------
    x_or_n : row(s) or int
        One row gives the per-row plan; several rows add the data-set lines (rows, total
        predictions, model calls, result memory). An int ``n`` plans for ``n`` features.
        The rows come first: ``plan(X, background, model=model)``.
    background : DataFrame, 2-D array or None, default None
        Reference rows; their number (after ``max_background``) multiplies the cost. None with
        one row or an int counts one background row; None with several rows samples the
        background from them, as :func:`explain` would.
    budget, goal, assume_order, method, noisy, groups, seed : see Explainer
        As in :class:`Explainer`.
    max_background, max_predictions, max_memory, max_result_memory : see Explainer
        As in :class:`Explainer`.
    model : estimator, callable or None, default None
        Only used to name the output scale and to add the note that recommends a tree-specific
        algorithm for tree ensembles. Never called.
    output, target : see Explainer
        Accepted so that the options of :func:`explain` can be passed unchanged. ``output`` (with
        ``model``) names the output scale; neither changes the method or the number of model
        calls.

    Returns
    -------
    Plan
        The plan; see :class:`Plan`.

    Raises
    ------
    TypeError
        A model passed first (``plan(model, X)``), or an option of the wrong type.
    ValueError
        ``x_or_n < 1``, an out-of-range option, ``goal="exact"`` with more than 20 features, or
        rows that do not match the background.
    BudgetError
        ``budget`` below the cost of the requested or cheapest method (a ``ValueError``).

    Notes
    -----
    No model call. The method depends only on the number of features, the background size and
    the options: a data set changes the cost lines, never the method.

    Examples
    --------
    >>> import shapcub
    >>> p = shapcub.plan(14)                    # 14 features, one background row
    >>> p.method, p.n_evaluations
    ('enumeration', 16384)
    >>> p = shapcub.plan(14, budget=1000)       # a budget below 2**14 coalitions
    >>> p.method, p.n_evaluations, p.guarantee.label
    ('hybrid', 466, 'exact if interaction order <= 4')
    >>> shapcub.plan(14, budget=150).method     # below the hybrid's 466 and H(2,2)'s 212
    'hermite(2,1)'
    """
    if _looks_like_model(x_or_n):
        raise TypeError(_MODEL_FIRST)
    budget = _check_budget(budget)
    method = _check_common(goal, method, assume_order)
    seed = _check_seed(seed)
    noisy = _check_bool("noisy", noisy)
    groups = _check_groups(groups)
    max_background = _check_max_background(max_background)
    max_predictions = _check_max_predictions(max_predictions)
    _check_memory("max_memory", max_memory)
    _check_memory("max_result_memory", max_result_memory)
    if model is not None:
        _check_fitted(model)
    if not isinstance(output, str) or output not in _mask.OUTPUTS:
        raise ValueError(f"unknown output {output!r}; accepted: {', '.join(map(repr, _mask.OUTPUTS))}")
    del target                                       # one output column or all: same method and cost
    kind = "game"
    if model is not None:
        kind = _mask._resolve_output(model, output)[1]
    if _is_int(x_or_n):
        if x_or_n < 1:
            raise ValueError(f"plan({x_or_n}) is not accepted: pass the number of features (an int >= 1) or "
                             "the rows to explain")
        B = 1 if background is None else _n_rows_of(background)
        if max_background is not None:
            B = min(B, int(max_background))
        notes = []
        if background is not None and max_background is not None and _n_rows_of(background) > B:
            notes.append(f"background subsampled from {_n_rows_of(background):,} to {B:,} rows (max_background)")
        return _planning.choose(int(x_or_n), background_rows=B, budget=budget, goal=goal, assume_order=assume_order,
                                method=method, noisy=noisy, seed=seed, model=model,
                                max_predictions=max_predictions, output_kind=kind,
                                max_memory=max_memory, max_result_memory=max_result_memory, notes=notes)
    single = _is_single(x_or_n)
    bg = background
    if bg is None and single:
        bg = x_or_n                                  # B = 1: the row itself stands in for the count
    masker = _mask.Masker(_no_model, x_or_n, bg, groups=groups, max_background=max_background, seed=seed)
    notes = []
    if background is None and not single:
        notes.append(f"background: {masker.background_rows:,} rows sampled from the "
                     f"{masker.background_rows_given:,} rows being explained (pass background= to choose the reference)")
    elif background is not None and masker.background_rows_given > masker.background_rows:
        notes.append(f"background subsampled from {masker.background_rows_given:,} to "
                     f"{masker.background_rows:,} rows (max_background)")
    B = 1 if background is None and single else masker.background_rows
    return _planning.choose(masker.n, background_rows=B, budget=budget, goal=goal, assume_order=assume_order,
                            method=method, noisy=noisy, seed=seed, model=model,
                            max_predictions=max_predictions, output_kind=kind, n_columns=len(masker.columns),
                            n_rows=None if single else masker.n_rows,
                            bytes_per_row=None if single else masker.bytes_per_row, max_memory=max_memory,
                            max_result_memory=max_result_memory, notes=notes)


def _looks_like_model(obj: Any) -> bool:
    if isinstance(obj, (np.ndarray, list, tuple, numbers.Number)) or _mask._is_pandas(obj, "DataFrame") \
            or _mask._is_pandas(obj, "Series"):
        return False
    return any(callable(getattr(obj, m, None)) for m in ("predict", "predict_proba")) or callable(obj)


def load(path: str | Path) -> Explanation | ExplanationSet:
    """Read an Explanation or ExplanationSet written by ``.save(path)``.

    The result has the same values, labels, verdict and views as the one saved.

    Parameters
    ----------
    path : str or Path
        A ``.npz`` file written by :meth:`Explanation.save` or :meth:`ExplanationSet.save`.

    Returns
    -------
    Explanation or ExplanationSet
        Arrays come back bit-identical, and the plan, verdict and labels equal. Instance values
        of unusual types (for example datetimes) come back as None, and row labels other than
        numbers and strings as their ``str``.

    Raises
    ------
    FileNotFoundError
        No file at ``path``.
    ValueError
        The file was written by a newer format version, or is not a file written by shapcub.

    Notes
    -----
    No model call, and no pickle: the file holds numpy arrays and a JSON header only, so
    loading a file from someone else does not run code.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np, shapcub
    >>> X = np.random.default_rng(0).normal(size=(50, 3))
    >>> expl = shapcub.explain(lambda Z: Z[:, 0] * Z[:, 1], X[0], X)
    >>> path = expl.save(os.path.join(tempfile.mkdtemp(), "row0"))
    >>> path.name
    'row0.npz'
    >>> back = shapcub.load(path)
    >>> bool(np.array_equal(back.values, expl.values))
    True
    """
    from . import persist as _persist
    return _persist.load(path)


__all__ = ["Explainer", "explain", "explain_game", "plan", "load"]
