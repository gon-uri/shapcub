"""Result dataclasses of the practitioner layer.

Every behaviour method is a thin delegate that imports its owning module inside the method, so this
module imports nothing beyond numpy and ``_common``. Implemented here: ``PairStore`` (pure numpy),
``Verdict.warnings``, the plain properties, and ``to_dict``/``from_dict`` for the descriptor
dataclasses (``Guarantee``, ``OutputWords``, ``Progress``, ``Floors``, ``Check``, ``Verdict``,
``SetVerdict``, ``PlanOption``, ``Plan``, ``VerdictContext``), whose round trip is equality, NaN and
infinities included. Guarantee labels of fields: [ALL] = G_ALL, [VAL] = the values' label, [PAIR] =
the pair index's label, [ROWS] = G_ROWS, [EST] = G_EST, [-] = no guarantee.
"""
from __future__ import annotations

import dataclasses
import functools
import importlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping
from types import MappingProxyType

import numpy as np

from ._common import (DEFAULTS, Goal, Guarantee, Method, OutputKind, OutputWords, Progress, ProgressArg,
                      RowSelector, Status, Theme, Tier, fmt_bytes, from_jsonable, to_jsonable)

if TYPE_CHECKING:  # cross-module types are referenced only for type checking
    from .plots import LocalPlots
    from .plots_global import GlobalPlots

CHECK_BITS: Mapping[str, int] = MappingProxyType({"D0": 1, "D1": 2, "D2": 4, "D3": 8, "D4": 16, "D5": 32, "D6": 64})

DIAGNOSTICS_DTYPE = np.dtype([  # one record per explained row; 146 bytes
    ("gap", "f8"), ("s_raw", "f8"), ("max_abs_value", "f8"), ("delta", "f8"), ("gap_h22", "f8"),
    ("R", "f8"), ("R_arg", "i4"), ("C", "f8"), ("C_arg", "i4"), ("F", "f8"), ("F_a", "i4"), ("F_b", "i4"),
    ("s_end", "f8"), ("se_max", "f8"), ("spread", "f8"),
    ("floor_G", "f8"), ("floor_R", "f8"), ("floor_C", "f8"), ("floor_F", "f8"),
    ("floor_spread", "f8"), ("fired", "u2"),
])  # statistics are max |.| over players or pairs with their argmax; NaN / -1 when not computed


def _owner(module: str) -> Any:
    """The module a delegate calls, imported on use; ImportError naming it when it does not exist yet."""
    full = f"{__package__}.{module}"
    try:
        return importlib.import_module(full)
    except ModuleNotFoundError as err:
        if err.name != full:
            raise
        raise ImportError(f"{full} is not available: this method delegates to {full}, "
                          "which is not installed or not built yet") from None


# ------------------------------------------------------------------ NaN-aware equality
def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return bool(a == b)


def _fields_equal(x: Any, y: Any) -> bool:
    if y.__class__ is not x.__class__:
        return NotImplemented  # type: ignore[return-value]
    return all(_same(getattr(x, f.name), getattr(y, f.name)) for f in dataclasses.fields(x))


def _fields_hash(x: Any) -> int:
    return hash(tuple("nan" if isinstance(v, float) and math.isnan(v) else v
                      for v in (getattr(x, f.name) for f in dataclasses.fields(x))))


@dataclass(frozen=True)
class Floors:
    """Round-off floors (thresholds of D1, D2, D3) and the noise scale sigma."""

    G: float
    R: float
    C: float
    F: float
    sigma: float

    def __eq__(self, other: object) -> bool:
        return _fields_equal(self, other)

    def __hash__(self) -> int:
        return _fields_hash(self)


@dataclass
class Quantities:
    """Order-split, pair and array quantities; (n, n) arrays symmetric, zero diagonal."""

    n: int
    delta: float                                  # [ALL]
    alone: np.ndarray                             # (n,) [ALL]
    full_context: np.ndarray                      # (n,) [ALL]
    dg0: np.ndarray | None = None                 # (n,) [ALL]
    dg1: np.ndarray | None = None                 # (n,) [ALL]
    pair_absent: np.ndarray | None = None         # (n, n) [ALL]
    pair_present: np.ndarray | None = None        # (n, n) [ALL]
    pair_mid: np.ndarray | None = None            # (n, n) array midpoint [PAIR]
    banzhaf_mid: np.ndarray | None = None         # (n,) m-hat [-]
    pair_trapezoid: np.ndarray | None = None      # (n, n) [PAIR]
    pair_simpson: np.ndarray | None = None        # (n, n) [PAIR]
    pair_index: np.ndarray | None = None          # (n, n) projected [PAIR]
    pair_index_rule: str | None = None
    exact_values: np.ndarray | None = None        # (n,) enumeration only [ALL]
    exact_pairs: np.ndarray | None = None         # (n, n) enumeration only [ALL]


@dataclass(frozen=True)
class Check:
    """One diagnostic check or note (D0..D6, I1..I6)."""

    id: str
    fired: bool
    statistic: float
    threshold: float
    sentence: str
    source: str

    def __eq__(self, other: object) -> bool:
        return _fields_equal(self, other)

    def __hash__(self) -> int:
        return _fields_hash(self)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready (non-finite floats as strings)."""
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Check":
        return from_dict(cls, d)


@dataclass(frozen=True)
class Verdict:
    """The result of the checks of one explained row, in plain words.

    Every explained row is checked from the same model calls (no extra cost). The checks look for
    signs that the explained output lies outside the method's exactness class: values that do not
    add up, two rules that disagree, pair checks above the rounding level, a threshold-like
    output, a large sampling error, or an output that changes for the same input. They can only
    warn: a verdict without warning does not prove the values exact, and nothing certifies them.

    ``print(verdict)`` gives the headline, the remedy and one sentence per fired check;
    :meth:`long` adds the benchmark context of the hybrid rule.

    Attributes
    ----------
    status : {"no_warning", "warning", "fallback"}
        "warning": a check fired; "fallback": the output behaves like a threshold and the
        values should not be read (use ``method="permutation"``).
    headline : str
        One sentence; also the text of the :class:`ShapcubWarning`.
    remedy : str
        What to do next, or "" when nothing is needed.
    checks : tuple of Check
        Every check and note that applies, fired or not: ``id`` (D0 to D6 checks, I1 to I6
        notes), ``fired``, ``statistic``, ``threshold``, ``sentence`` and ``source``.

    Examples
    --------
    A product of six features is outside the hybrid rule's class (order 4 or less):

    >>> import warnings
    >>> import numpy as np, shapcub
    >>> X = np.random.default_rng(0).normal(size=(60, 8))
    >>> def f(Z):
    ...     return np.prod(Z[:, :6], axis=1) + Z.sum(axis=1)
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore")
    ...     expl = shapcub.explain(f, X[0], X, method="hybrid")
    >>> expl.verdict.status
    'warning'
    >>> print(expl.verdict.headline)
    WARNING: interactions of 5 or more features detected; the values are approximate.
    >>> [c.id for c in expl.verdict.checks if c.fired and c.id.startswith("D")]
    ['D2', 'D3']
    """

    status: Status
    headline: str
    remedy: str
    checks: tuple[Check, ...]

    def __str__(self) -> str:
        """Headline, remedy and one line per fired check or note (``print(verdict)``)."""
        _diag = _owner("diagnostics")
        return _diag.verdict_text(self, long=False)

    def _repr_pretty_(self, p, cycle: bool) -> None:
        """IPython/Jupyter: a cell ending with the object shows its text, as ``print`` does."""
        p.text("..." if cycle else str(self))

    def long(self) -> str:
        """The verdict text with the benchmark context of the hybrid rule added.

        For the hybrid rule this adds what the authors' benchmark measured (black-box models up
        to 16 features, tree models up to 101, features replaced independently) and that this
        describes those models, not a bound for yours. For other methods it equals
        ``str(verdict)``.

        Returns
        -------
        str
            Lines of text, wrapped at 100 columns.

        Notes
        -----
        No model call: the text is built from the stored checks.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 8))
        >>> expl = shapcub.explain(lambda Z: Z.sum(axis=1), X[0], X, method="hybrid")
        >>> print(expl.verdict)
        No warning: no check detected interactions outside the exactness class of the hybrid rule
        (exact if interaction order <= 4). This does not prove the values exact.
        >>> "benchmark" in expl.verdict.long()
        True
        """
        _diag = _owner("diagnostics")
        return _diag.verdict_text(self, long=True)

    @property
    def warnings(self) -> list[str]:
        """The sentences of the checks that fired, one string per check (list of str).

        Empty when no check fired, which does not prove the values exact. Notes (I1 to I6) are
        not included; see ``str(verdict)`` for them.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> expl = shapcub.explain(lambda Z: Z[:, 0] * Z[:, 1], X[0], X)
        >>> expl.verdict.warnings
        []
        """
        return [c.sentence for c in self.checks if c.fired and c.id.startswith("D")]

    def to_dict(self) -> dict[str, Any]:
        """The verdict as a JSON-ready dict (non-finite numbers as "nan", "inf", "-inf").

        For logging the checks of a row beside its values.

        Returns
        -------
        dict
            Keys ``status``, ``headline``, ``remedy`` and ``checks`` (a list of dicts).

        Notes
        -----
        No model call. ``Verdict.from_dict(v.to_dict()) == v``.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> v = shapcub.explain(lambda Z: Z[:, 0] * Z[:, 1], X[0], X).verdict
        >>> sorted(v.to_dict())
        ['checks', 'headline', 'remedy', 'status']
        >>> shapcub.Verdict.from_dict(v.to_dict()) == v
        True
        """
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Verdict":
        """Rebuild a verdict from :meth:`to_dict` output.

        The inverse of :meth:`to_dict`.

        Parameters
        ----------
        d : mapping
            A dict as returned by :meth:`to_dict` (for example after ``json.loads``).

        Returns
        -------
        Verdict
            Equal to the verdict that was converted.

        Raises
        ------
        ValueError
            A field is missing or unknown.

        Notes
        -----
        No model call.

        Examples
        --------
        >>> import json
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> v = shapcub.explain(lambda Z: Z[:, 0] * Z[:, 1], X[0], X).verdict
        >>> shapcub.Verdict.from_dict(json.loads(json.dumps(v.to_dict()))) == v
        True
        """
        return from_dict(cls, d)


@dataclass(frozen=True)
class SetVerdict:
    """Summary of the verdicts of a data set ('Set verdict')."""

    n_rows: int
    n_warned: int
    counts: Mapping[str, int]          # check id -> rows in which it fired (fallback rows as 'D4')
    status_counts: Mapping[str, int]
    headline: str
    worst_rows: tuple[int, ...]        # positions of the 5 largest |gap| / s_raw
    notes: tuple[str, ...]             # note sentences that fired in any row, once each
    worst_labels: tuple[str, ...] | None = None  # str of the row labels of worst_rows (same order); None:
    #                                    positions are printed

    def __str__(self) -> str:
        """diagnostics.set_verdict_text(self)."""
        _diag = _owner("diagnostics")
        return _diag.set_verdict_text(self)

    def _repr_pretty_(self, p, cycle: bool) -> None:
        """IPython/Jupyter: a cell ending with the object shows its text, as ``print`` does."""
        p.text("..." if cycle else str(self))

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SetVerdict":
        return from_dict(cls, d)


@dataclass(frozen=True)
class PlanOption:
    """One alternative shown in the plan."""

    name: str
    n_evaluations: int | None
    guarantee_short: str


@dataclass(frozen=True)
class Plan:
    """The method chosen before any model call, with its cost, guarantee and reasons.

    Returned by :func:`plan` and :meth:`Explainer.plan`, and kept on every result
    (``expl.plan``, ``es.plan``). ``print(plan)`` shows the method, why it was chosen, the
    cost in coalitions, predictions and model calls, the guarantee and the alternatives;
    :meth:`details` adds the table of every option and the lower bound.

    Attributes
    ----------
    n : int
        Number of players (features, a group counted once).
    background_rows : int
        Background rows used (after ``max_background``).
    method : str
        The canonical name: "trivial" (one feature), "enumeration" (all coalitions), "hybrid",
        "hermite(a,b)" or "permutation". Every spelling ``method=`` accepts maps to it:
        "H(2,2)" and "hermite(2,2)" give "hermite(2,2)" (printed "end-layer rule H(2,2)"), and
        "enumeration" is printed "all coalitions". Any of these names can be passed back as
        ``method=plan.method``.
    params : dict
        Parameters of the method, for example ``{"a": 2, "b": 1}`` or ``{"seed": None}``.
    n_evaluations : int
        Coalitions per row, the empty and full coalitions included.
    n_predictions : int
        Predictions per row: ``n_evaluations * background_rows``.
    guarantee : Guarantee
        ``guarantee.label`` (for example "exact if interaction order <= 4"), ``.kind``,
        ``.order`` and ``.words``.
    row, reason : str
        The decision rule that applied and the reason in words.
    notes : tuple of str
        Notes such as a subsampled background or a tree ensemble.
    options : tuple of PlanOption
        The alternatives: ``name``, ``n_evaluations`` and ``guarantee_short``.
    lower_bound_order4 : int
        Fewest coalitions with which any method that sees the model only through coalition
        values can be exact for every model of interaction order 4 or less.
    budget, goal, assume_order, noisy
        The options the plan was made with.
    output_kind : str
        "probability", "log_odds", "margin", "prediction" or "game".
    n_rows, n_model_calls, coalitions_per_call, result_bytes, pair_storage
        Data-set lines (None for one row): rows, model calls of the whole run, coalitions per
        call, memory of the results, and which pair tables a set keeps ("full", "index",
        "sums" or "none").
    n_columns : int or None
        Columns of the input (more than ``n`` when groups are used).

    Examples
    --------
    >>> import shapcub
    >>> p = shapcub.plan(14, budget=1000)
    >>> p.method, p.n_evaluations, p.lower_bound_order4
    ('hybrid', 466, 184)
    >>> print(p)
    shapcub plan · 14 features · background of 1 row
      method        hybrid rule
    ...
    """

    n: int
    background_rows: int
    method: Method
    params: dict
    n_evaluations: int
    n_predictions: int
    guarantee: Guarantee
    row: str
    reason: str
    notes: tuple[str, ...]
    options: tuple[PlanOption, ...]
    lower_bound_order4: int
    budget: int | None
    goal: str
    assume_order: int | None
    noisy: bool
    output_kind: str = "game"
    n_columns: int | None = None
    n_rows: int | None = None
    n_model_calls: int | None = None
    coalitions_per_call: int | None = None
    result_bytes: int | None = None
    pair_storage: Tier | None = None

    def __str__(self) -> str:
        """The plan in words: method, why, cost, guarantee, alternatives (``print(plan)``)."""
        _planning = _owner("planning")
        return _planning.plan_text(self)

    def _repr_pretty_(self, p, cycle: bool) -> None:
        """IPython/Jupyter: a cell ending with the object shows its text, as ``print`` does."""
        p.text("..." if cycle else str(self))

    def details(self) -> str:
        """The plan text followed by the table of every option and the lower bound.

        Use it to compare the cost and guarantee of the alternatives before choosing one.

        Returns
        -------
        str
            ``str(plan)``, then one line per option (coalitions per row, predictions,
            guarantee; ``*`` marks the chosen one), the lower bound for order 4 and the scope of
            the benchmark behind the hybrid rule.

        Notes
        -----
        No model call.

        Examples
        --------
        >>> import shapcub
        >>> text = shapcub.plan(14, budget=1000).details()
        >>> [line for line in text.splitlines() if line.startswith("* ")]
        ['* hybrid             466           466   exact if interaction order <= 4']
        """
        _planning = _owner("planning")
        return _planning.plan_details(self)

    def to_dict(self) -> dict[str, Any]:
        """The plan as a JSON-ready dict (non-finite numbers as "nan", "inf", "-inf").

        For logging the plan of a run beside its results.

        Returns
        -------
        dict
            One key per attribute; ``guarantee`` and ``options`` as nested dicts.

        Notes
        -----
        No model call. ``Plan.from_dict(p.to_dict()) == p``.

        Examples
        --------
        >>> import shapcub
        >>> d = shapcub.plan(14).to_dict()
        >>> d["method"], d["n_evaluations"]
        ('enumeration', 16384)
        """
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Plan":
        """Rebuild a plan from :meth:`to_dict` output.

        The inverse of :meth:`to_dict`.

        Parameters
        ----------
        d : mapping
            A dict as returned by :meth:`to_dict`.

        Returns
        -------
        Plan
            Equal to the plan that was converted.

        Raises
        ------
        ValueError
            A field is missing or unknown.

        Notes
        -----
        No model call.

        Examples
        --------
        >>> import shapcub
        >>> p = shapcub.plan(14)
        >>> shapcub.Plan.from_dict(p.to_dict()) == p
        True
        """
        return from_dict(cls, d)


@dataclass(frozen=True)
class VerdictContext:
    """Row-independent inputs of the verdict; with one DIAGNOSTICS_DTYPE record it rebuilds a Verdict."""

    plan: Plan
    feature_names: tuple[str, ...]
    output_kind: str
    output_dtype: str                  # numpy dtype name of the model output
    background_rows: int
    assume_order: int | None
    dependence: Check | None           # I5, computed once per Explainer
    has_pairs: bool = True             # pair tables are kept (interactions=True); notes I1, I2 read it
    is_game: bool = False              # explain_game (a set function): note I6 is for models only

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "VerdictContext":
        return from_dict(cls, d)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


MEDIA_MODALITIES = ("image", "text")


def _json_ready(name: str, value: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of a parameter dict, checked to survive JSON (so that save and load keep it)."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} is a dict of JSON-ready parameters, not {type(value).__name__}")
    out = {str(k): v for k, v in value.items()}

    def no_arrays(v: Any, where: str) -> None:
        if isinstance(v, np.ndarray):
            raise TypeError(f"{name}[{where!r}] is an array: {name} must hold only numbers, strings, bools, None, "
                            "lists and dicts of these (it is saved as JSON); put arrays in arrays=")
        if isinstance(v, Mapping):
            for k, x in v.items():
                no_arrays(x, f"{where}.{k}")
        elif isinstance(v, (list, tuple)):
            for x in v:
                no_arrays(x, where)
    for k, v in out.items():
        no_arrays(v, k)
    try:
        json.dumps(_encode(out), allow_nan=False)
    except (TypeError, ValueError) as err:
        raise TypeError(f"{name} must hold only numbers, strings, bools, None, lists and dicts of these "
                        f"(it is saved as JSON): {err}") from None
    return out


@dataclass(frozen=True, eq=False)
class MediaInfo:
    """What an image or text explanation explains: the input, its players, the removal and the output.

    An image or text explanation is the explanation of a *game*: the players (segments, words,
    sentences), the removal rule (what an absent player looks like) and the output (which number
    of the model). Every guarantee of such an explanation holds for the game defined by these
    three, and the echo and every figure note name them. ``Explanation.media`` holds this record
    (None for tabular explanations).

    Attributes
    ----------
    modality : {"image", "text"}
    input : ndarray or str
        The original input: an image array (H, W, 3) or (H, W), or the text.
    players : ndarray of int
        Image: the label map (H, W) with values 0..n-1 (player i is the pixels labelled i).
        Text: (n, 2) character spans ``[start, stop)`` into ``input``, one row per player.
    player_labels : tuple of str
        One display label per player ("segment 3", or the word itself; words may repeat).
    player_kind : str
        Singular noun of a player: "segment", "word", "sentence", "span", ...
    player_params : dict
        How the players were formed (JSON-ready), e.g. ``{"method": "slic", "k": 12,
        "leftover_fraction": 0.0}``.
    removal : str
        Name of the removal rule: "blur", "mean", "grey", "black", "mask", "delete",
        "placeholder" (built in), "baseline" or "callable" (user supplied).
    removal_params : dict
        Its parameters (JSON-ready), e.g. ``{"sigma": 11.2}``.
    output : str
        The explained output in words, e.g. "log-odds of class 'tabby cat'".
    output_params : dict
        The output's parameters (JSON-ready), e.g. ``{"kind": "log_odds", "target": 281}``.
    players_words, removal_words : str
        The players and the removal in words for the echo and the notes ("12 SLIC segments",
        "absent segments blurred, sigma 11 px"); "" builds them from the fields above.
    arrays : dict of str to ndarray
        Further arrays the front end needs later (saved with the explanation).
    render : callable or None
        ``render(coalition)`` with ``coalition`` a bool array (n,) returns the input exactly as
        the model saw it (image array or string). Not saved; a loaded explanation rebuilds it
        for the built-in removal strings and has None otherwise.
    game : callable or None
        The game ``game(S) -> values`` (S a bool array (m, n)) while the session lives; it lets
        ``expl.triple`` evaluate coalitions the plan did not. Never saved.
    """

    modality: str
    input: Any
    players: np.ndarray
    player_labels: tuple[str, ...]
    player_kind: str
    player_params: dict[str, Any]
    removal: str
    removal_params: dict[str, Any]
    output: str
    output_params: dict[str, Any]
    players_words: str = ""
    removal_words: str = ""
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    render: Callable[[np.ndarray], Any] | None = field(default=None, repr=False)
    game: Callable[[np.ndarray], np.ndarray] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.modality not in MEDIA_MODALITIES:
            raise ValueError(f"modality={self.modality!r} is not accepted: use 'image' or 'text'")
        labels = tuple(str(s) for s in self.player_labels)
        n = len(labels)
        if n < 1:
            raise ValueError("player_labels is empty: a game needs at least one player")
        players = np.asarray(self.players)
        if players.dtype.kind not in "iu":
            raise TypeError(f"players must be an integer array, not dtype {players.dtype}")
        if self.modality == "image":
            if players.ndim != 2:
                raise ValueError(f"an image's players are a label map (H, W), got shape {players.shape}")
            if players.size and (players.min() < 0 or players.max() > n - 1):
                raise ValueError(f"the label map must hold values 0..{n - 1} (one per player label)")
            if not isinstance(self.input, np.ndarray) or self.input.shape[:2] != players.shape:
                raise ValueError("the image input must be an array whose first two dimensions match the label map")
        else:
            if players.shape != (n, 2):
                raise ValueError(f"a text's players are (n, 2) character spans, got shape {players.shape} "
                                 f"for {n} labels")
            if not isinstance(self.input, str):
                raise TypeError("the text input must be a str")
            if players.size and (players.min() < 0 or players.max() > len(self.input)
                                 or np.any(players[:, 1] < players[:, 0])):
                raise ValueError("every span must satisfy 0 <= start <= stop <= len(text)")
        for name in ("player_kind", "removal", "output", "players_words", "removal_words"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a str")
        arrays = {}
        for k, a in dict(self.arrays).items():
            a = np.asarray(a)
            if a.dtype.hasobject:
                raise TypeError(f"arrays[{k!r}] holds Python objects; only numeric, bool or string arrays are saved")
            arrays[str(k)] = a
        players = players.astype(np.int64, copy=True)
        players.flags.writeable = False
        set_ = object.__setattr__
        set_(self, "players", players)
        set_(self, "player_labels", labels)
        set_(self, "player_params", _json_ready("player_params", self.player_params))
        set_(self, "removal_params", _json_ready("removal_params", self.removal_params))
        set_(self, "output_params", _json_ready("output_params", self.output_params))
        set_(self, "arrays", arrays)

    @property
    def n_players(self) -> int:
        """Number of players (int)."""
        return len(self.player_labels)

    def players_text(self) -> str:
        """The players in words: ``players_words``, or "{n} {kind}s" with the method when known."""
        if self.players_words:
            return self.players_words
        n, kind = self.n_players, self.player_kind or "player"
        method = self.player_params.get("method")
        noun = kind if n == 1 else (kind + "es" if kind.endswith(("s", "x", "ch", "sh")) else kind + "s")
        return f"{n:,} {method} {noun}" if isinstance(method, str) and method else f"{n:,} {noun}"

    def removal_text(self) -> str:
        """The removal in words: ``removal_words``, or its name with its parameters."""
        if self.removal_words:
            return self.removal_words
        params = ", ".join(f"{k} {v}" for k, v in self.removal_params.items()
                           if isinstance(v, (str, int, float, bool)))
        return f"'{self.removal}'" + (f" ({params})" if params else "")

    def game_words(self) -> str:
        """'the game defined by these players (…), this removal (…) and this output (…)'."""
        return (f"the game defined by these players ({self.players_text()}), this removal "
                f"({self.removal_text()}) and this output ({self.output})")


@dataclass(frozen=True, eq=False)
class Triple:
    """The interaction of three players: with the others absent, present, and its index.

    Returned by :meth:`Explanation.triple`. ``absent`` and ``present`` are third differences by
    inclusion and exclusion over the 8 coalitions of the triple, with every other player absent
    (``absent``) or present (``present``); both are exact for every model. ``index`` is the
    Shapley interaction index of the three players, given only when all coalitions were
    evaluated (then exact for every model), else None.

    Attributes
    ----------
    players : tuple of int
        The three player positions, ascending.
    names : tuple of str
        Their names.
    absent, present : float
        ``sum over S in T of (-1)**(3-|S|) v(S)`` and the same with every other player added.
    index : float or None
        The Shapley interaction index of the triple, or None.
    guarantees : dict of str to str
        Guarantee label of ``absent``, ``present`` and (when given) ``index``.
    coalitions : ndarray of bool, shape (16, n)
        The coalitions used: the 8 subsets of the triple (empty, i, j, k, ij, ik, jk, ijk), then
        the same 8 with every other player present.
    outputs : ndarray of float, shape (16,)
        The explained output on each of these coalitions.
    extra_evaluations : int
        Coalitions evaluated for this request because the plan had not evaluated them (0 when
        every value came from the plan's evaluations).
    """

    players: tuple[int, int, int]
    names: tuple[str, str, str]
    absent: float
    present: float
    index: float | None
    guarantees: dict[str, str]
    coalitions: np.ndarray
    outputs: np.ndarray
    extra_evaluations: int = 0

    def __repr__(self) -> str:
        from ._common import fmt_sig
        idx = "not available (needs all coalitions)" if self.index is None else fmt_sig(self.index, 3, signed=True)
        extra = f" · {self.extra_evaluations} coalitions evaluated for this triple" if self.extra_evaluations else ""
        return (f"Triple {' × '.join(self.names)} · others absent {fmt_sig(self.absent, 3, signed=True)} · "
                f"others present {fmt_sig(self.present, 3, signed=True)} · index {idx}{extra}")


@dataclass(eq=False)
class Explanation:
    """The Shapley values of one prediction, with their parts, guarantee labels and checks.

    Returned by :func:`explain` for one row (and by ``es[i]`` for a row of a data set). All
    numbers are in the units of the explained output. Typing ``expl`` prints a summary (what
    was explained, against which reference, by which method at which cost, and the verdict);
    ``print(expl)`` prints the table of values and parts.

    Each value is split into three parts that add up to it:

    * **alone**: the feature's effect on its own, with every other feature absent (replaced by
      background values). Exact for every model.
    * **pairs**: half of each pair interaction the feature takes part in, read with all other
      features absent. Exact for every model.
    * **3+ groups**: the remainder, from groups of 3 or more features. It carries all of the
      error of the values when the method is a rule outside its exactness class.

    Attributes
    ----------
    values : ndarray, shape (n,)
        The Shapley values. They add up to ``prediction - baseline`` (with ``adjust=True``).
    raw_values : ndarray, shape (n,)
        The rule's output before the efficiency gap was spread over the features.
    prediction : float
        The explained output for the row, averaged over the background rows (it equals the
        model's output when features act only through the model). Exact for every model.
    baseline : float
        The average explained output over the background rows. Exact for every model.
    efficiency_gap : float
        ``sum(raw_values) - (prediction - baseline)``, measured. Rounding only inside the
        exactness class; a larger gap is a warning, not an error bound.
    alone, full_context : ndarray, shape (n,)
        Each feature's effect with all other features absent, and with all present. Exact for
        every model.
    pairs_part, higher_part : ndarray, shape (n,) or None
        The pairs and 3+ groups parts (None for methods without the order split).
    pair_absent, pair_present : ndarray, shape (n, n) or None
        Pair interaction effects with all other features absent, and with all present. Exact
        for every model.
    pair_index : ndarray, shape (n, n) or None
        The pairwise interaction index, under its own guarantee label (``guarantees``).
    standard_error : ndarray, shape (n,) or None
        Estimated standard error of each value (sampling methods only).
    guarantees : dict of str to str
        Guarantee label of each field, for example ``{"values": "exact if interaction order
        <= 4", "alone": "exact for every model", ...}``. When the output was not repeatable,
        every label reads "not repeatable: no guarantee".
    verdict : Verdict
        The checks in words; see :class:`Verdict`.
    plan : Plan
        The plan the row was explained with.
    method : str
        The method used ("enumeration", "hybrid", "hermite(a,b)", "permutation", "trivial").
    feature_names : list of str
        Player names (group names for groups).
    feature_values : ndarray of object
        The row's values (a tuple per group).
    n_evaluations, n_predictions, n_model_calls, background_rows : int
        Cost of this explanation (``n_model_calls`` is None for a row of a data set, whose
        calls are shared).
    levels : dict
        For the hybrid rule: the nested rules' raw values (used by the checks).
    provenance : dict
        Versions, method, parameters and a hash of the background, for reproducibility.
    media : MediaInfo or None
        For an image or text explanation: the input, the players, the removal and the output
        that define the explained game (every guarantee holds for that game). None for tabular
        explanations.

    See Also
    --------
    ExplanationSet : the results of several rows.

    Notes
    -----
    Nothing on an Explanation calls the model again: views, texts, tables and conversions read
    the stored results.

    Examples
    --------
    >>> import numpy as np, shapcub
    >>> X = np.random.default_rng(0).normal(size=(50, 4))
    >>> def f(Z):
    ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
    >>> expl = shapcub.explain(f, X[0], X)
    >>> (expl.values.round(3) + 0.0).tolist()
    [0.124, -0.051, -0.008, 0.0]
    >>> (expl.alone.round(3) + 0.0).tolist()           # x1 and x2 alone
    [0.124, 0.044, 0.088, 0.0]
    >>> (expl.pairs_part.round(3) + 0.0).tolist()      # half of the x1 x x2 interaction each
    [0.0, -0.096, -0.096, 0.0]
    >>> expl.method, expl.n_evaluations, expl.n_model_calls
    ('enumeration', 16, 1)

    Do not read a feature with value near 0 as unused by the model from a rule's output alone:
    outside the exactness class small values carry leaked error. "alone" and "pairs" are exact
    for every model.
    """

    feature_names: list[str]
    feature_values: np.ndarray                     # (n,) object: instance values, tuple per group [-]
    display_values: list[str] | None               # untruncated display strings [-]
    groups: dict[str, list[str]] | None
    output_name: str
    output_kind: str
    output_words: OutputWords
    model_name: str
    reference: str                                 # 'average over 20 background rows'
    method: Method
    plan: Plan
    n_evaluations: int
    n_predictions: int
    n_model_calls: int | None                      # None for a row of a data set (calls are shared)
    background_rows: int
    prediction: float                              # v(N) [ALL]
    baseline: float                                # v(empty) [ALL]
    values: np.ndarray                             # (n,) adjusted if adjust [VAL]
    raw_values: np.ndarray                         # (n,) rule output [VAL]
    efficiency_gap: float                          # sum raw - delta, measured [ALL]
    roundoff_floor: float                          # floors.G [-]
    alone: np.ndarray                              # (n,) [ALL]
    full_context: np.ndarray                       # (n,) [ALL]
    pairs_part: np.ndarray | None                  # (n,) half dg0 [ALL]
    higher_part: np.ndarray | None                 # (n,) values - alone - pairs_part [VAL]
    pair_absent: np.ndarray | None                 # (n, n) [ALL]
    pair_present: np.ndarray | None                # (n, n) [ALL]
    pair_index: np.ndarray | None                  # (n, n) [PAIR]
    pair_index_rule: str | None
    pair_index_raw: dict[str, np.ndarray]          # 'trapezoid', 'simpson' -> (n, n) [PAIR]; {} for es[i]
    levels: dict[str, np.ndarray]                  # hybrid: nested rules' raw values [G_ORDER(2,3,3,4,4)]; {} for es[i]
    standard_error: np.ndarray | None              # (n,) permutation only [-]
    diagnostics: np.void                           # one DIAGNOSTICS_DTYPE record [-]
    verdict: Verdict
    guarantees: dict[str, str]                     # field -> label
    provenance: dict[str, Any] = field(default_factory=dict)
    row_label: Any = None                          # set when rebuilt by es[i]
    _coalitions: np.ndarray | None = None          # (m, n) bool; None for rows of a data set
    _raw_table: np.ndarray | None = None           # (m,) float64
    media: MediaInfo | None = None                 # image or text explanations; None for tabular
    _game: Callable[[np.ndarray], np.ndarray] | None = field(default=None, repr=False)  # kept game; never saved
    _extra_coalitions: np.ndarray | None = None    # (e, n) bool evaluated after the plan (triples) [-]
    _extra_raw: np.ndarray | None = None           # (e,) float64 their outputs

    @property
    def difference(self) -> float:
        """``prediction - baseline`` (float), the amount the values share; exact for every model.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> bool(np.isclose(expl.values.sum(), expl.difference))
        True
        """
        return float(self.prediction - self.baseline)

    @property
    def interaction_total(self) -> np.ndarray:
        """``full_context - alone`` per feature, ndarray (n,). Exact for every model.

        How much the feature's effect changes when every other feature is present instead of
        absent: the sum of all interactions it takes part in, at the full coalition.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> (expl.interaction_total.round(3) + 0.0).tolist()
        [0.0, -0.191, -0.191, 0.0]
        """
        return np.asarray(self.full_context, dtype=np.float64) - np.asarray(self.alone, dtype=np.float64)

    @property
    def output_label(self) -> str:
        """Name of the explained output as used on axes, for example "P(class 1)" (str).

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> expl.output_label
        'model output'
        """
        return self.output_words.label

    @property
    def units(self) -> str:
        """Units of the explained output (str), from ``units=`` or the output kind.

        ``units=`` applies to regression models and plain functions of rows (default "units of the
        target" and "units of the output"); classifier outputs have fixed units, and
        :func:`explain_game` reports "game units".

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> shapcub.explain(f, X[0], X).units
        'units of the output'
        >>> shapcub.Explainer(f, X, units="euros")(X[0]).units
        'euros'
        """
        return self.output_words.units

    @property
    def base_values(self) -> float:
        """Alias of ``baseline`` under shap's name (float).

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> expl.base_values == expl.baseline
        True
        """
        return self.baseline

    @property
    def data(self) -> np.ndarray:
        """The row's values as floats under shap's name, ndarray (n,); NaN for text and groups.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> expl.data.round(3).tolist()
        [0.126, -0.132, 0.64, 0.105]
        """
        grouped = set(self.groups) if self.groups else set()
        return np.array([float(v) if _is_number(v) and name not in grouped else np.nan
                         for name, v in zip(self.feature_names, self.feature_values)], dtype=np.float64)

    @property
    def display_data(self) -> list[str] | None:
        """The row's values as display strings under shap's name (list of str, or None).

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> expl.display_data
        ['0.126', '−0.132', '0.64', '0.105']
        """
        return self.display_values

    @property
    def plot(self) -> "LocalPlots":
        """The figures of this explanation: call it, or pick a view (needs matplotlib).

        ``expl.plot()`` draws the default composite; ``expl.plot.bars()``,
        ``.waterfall()``, ``.ledger()`` and ``.context()`` draw one view each. Typing
        ``expl.plot`` lists them. Every view returns a matplotlib Figure and costs no model
        call. ``width=6.5`` (inches) draws a figure for a paper's page, ``width=3.3`` for a
        column: the type keeps its size, never below 7 pt. ``width=`` sets only the width; a
        figure taller than a page (9 in) warns, and ``max_display=`` (and ``top=``) shorten it.
        ``compact=True`` draws lower rows and ``title=False`` leaves out the title (a paper's
        caption carries it): for a figure in a paper, ``width=6.5, compact=True, title=False``.
        See :class:`~shapcub.plots.LocalPlots`.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> fig = expl.plot(notes=False)
        >>> type(fig).__name__
        'Figure'
        """
        if self.media is not None:          # image or text: the media views
            return _owner("media_plots").MediaPlots(self)
        _plots = _owner("plots")
        return _plots.LocalPlots(self)

    def __repr__(self) -> str:
        """Summary: what was explained, reference, method, cost, verdict and next steps."""
        _expl = _owner("explanation")
        return _expl.echo(self)

    def __str__(self) -> str:
        """Table of values and their parts per feature, guarantee line and verdict."""
        _expl = _owner("explanation")
        return _expl.table_text(self)

    def text(self, **kw) -> str:
        """A short description of the explanation in plain words (at most 60 words by default).

        It names the prediction and the reference, the largest contributions, at most one
        notable pattern (a feature whose interactions reverse its own effect, a strong pair, or
        a large share from groups of 3 or more) and the guarantee in the verdict's terms. The
        verbs describe contributions, not causes. Deterministic.

        Parameters
        ----------
        max_words : int, default 60
            Word limit. Over it, fewer features are listed and the pattern is dropped.
        coverage : float, default 0.8
            List the fewest features whose absolute values reach this share of the total, in
            (0, 1].
        k_max : int, default 3
            Most features listed, at least 1.
        floor : float, default 0.05
            Share of the largest value below which a feature's sign change is not mentioned.
        pair_share : float, default 0.1
            Share of the total absolute value a pair index needs to be mentioned.
        high_share : float, default 0.33
            Share of a feature's absolute parts that groups of 3 or more need to be mentioned.

        Returns
        -------
        str
            One paragraph.

        Raises
        ------
        ValueError
            ``max_words`` below the shortest possible text (the message gives its length),
            ``coverage`` outside (0, 1], or ``k_max < 1``.

        Notes
        -----
        No model call. The text never certifies the values: a rule's text says when they are
        exact and that no check fired, not that they are exact.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> print(expl.text(max_words=40))
        Output 0.0411 against an average of −0.0243 over 50 reference rows (+0.0655). Largest
        contributions: x0 = 0.126 +0.12 and x1 = −0.132 −0.051 (96% of all absolute
        contributions). Computed from all 16 coalitions, so exact up to rounding.
        """
        _text = _owner("text")
        return _text.short_text(self, **kw)

    def to_pandas(self, kind: Literal["features", "pairs"] = "features", top: int | None = None):
        """A table of the values and parts per feature, or of the pairs (needs pandas).

        The same numbers as the figures, for your own analysis, with their guarantee labels.

        Parameters
        ----------
        kind : {"features", "pairs"}, default "features"
            "features": one row per feature, ordered by absolute value, with columns
            ``value_display``, ``value``, ``alone``, ``pairs``, ``larger_groups`` (when the
            order split exists), ``raw_value``, ``full_context``, ``interaction_total`` and
            ``standard_error`` (sampling only). "pairs": one row per pair ``"a × b"``, ordered
            by absolute pair index, with ``absent``, ``present`` and ``index`` (plus the raw
            rule estimates for rules).
        top : int or None, default None
            Keep only the first ``top`` rows; None keeps all.

        Returns
        -------
        pandas.DataFrame
            ``df.attrs["guarantees"]`` maps each labelled column to its guarantee label.

        Raises
        ------
        ValueError
            An unknown ``kind``, or ``kind="pairs"`` when no pair tables exist (method without
            them, or ``interactions=False``).
        OptionalDependencyError
            pandas is not installed (an ``ImportError``).

        Notes
        -----
        No model call.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> df = expl.to_pandas()
        >>> list(df.index), df.attrs["guarantees"]["value"]
        (['x0', 'x1', 'x2', 'x3'], 'exact for every model')
        >>> expl.to_pandas("pairs", top=1).index[0]
        'x1 × x2'
        """
        _expl = _owner("explanation")
        return _expl.to_pandas(self, kind, top)

    def save(self, path: str | Path) -> Path:
        """Write the explanation to one ``.npz`` file; read it back with :func:`shapcub.load`.

        The file keeps everything needed for the views, texts and tables, so a result can be
        looked at later without the model.

        Parameters
        ----------
        path : str or Path
            File name; ``.npz`` is appended when missing. An existing file is replaced.

        Returns
        -------
        Path
            The path written.

        Notes
        -----
        No model call. numpy arrays plus a JSON header, no pickle; the write is atomic (a
        temporary file, then a rename).

        Examples
        --------
        >>> import os, tempfile
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> expl.save(os.path.join(tempfile.mkdtemp(), "row0")).name
        'row0.npz'
        """
        _persist = _owner("persist")
        return _persist.save(self, path)

    def to_shap(self):
        """The values as a ``shap.Explanation``, for shap's plots (needs shap).

        Lets you use shap's figures and tools on values computed by shapcub.

        Returns
        -------
        shap.Explanation
            ``values``, ``base_values`` (the baseline), ``data`` and ``display_data`` in shap's
            convention, feature names, and the standard error for sampling methods.

        Raises
        ------
        OptionalDependencyError
            shap is not installed (an ``ImportError``).

        Warns
        -----
        ShapcubWarning
            When the values were not adjusted (``adjust=False``) and so miss the difference by
            the gap, or when the status is "fallback": shap's figures do not show either.

        Notes
        -----
        No model call. shap's figures show the values only, without guarantee labels or
        verdict.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> sv = expl.to_shap()                    # doctest: +SKIP
        >>> sv.values.shape                        # doctest: +SKIP
        (4,)
        """
        _expl = _owner("explanation")
        return _expl.to_shap(self)

    def to_shap_interactions(self) -> np.ndarray:
        """An (n, n) matrix in the layout of shap's interaction values.

        Off the diagonal ``M[i, j] = pair_index[i, j] / 2``; on the diagonal the rest of the
        value, so that every row sums to ``values``.

        Returns
        -------
        ndarray, shape (n, n)
            Symmetric matrix of floats.

        Raises
        ------
        ValueError
            No pair index exists (method without one, or ``interactions=False``).

        Warns
        -----
        ShapcubWarning
            When the values were not adjusted (``adjust=False``), or the status is "fallback".

        Notes
        -----
        No model call. The pair entries carry the pair index's guarantee label
        (``guarantees["pair_index"]``).

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> M = expl.to_shap_interactions()
        >>> bool(np.allclose(M.sum(axis=1), expl.values))
        True
        """
        _expl = _owner("explanation")
        return _expl.to_shap_interactions(self)

    def to_shapiq(self, index: Literal["SII", "k-SII"] = "k-SII"):
        """The values and pair indices as ``shapiq.InteractionValues`` of order 2 (needs shapiq).

        Lets you use shapiq's figures and tools on values computed by shapcub.

        Parameters
        ----------
        index : {"k-SII", "SII"}, default "k-SII"
            "k-SII": the singles are corrected so that singles and pairs add up to the
            prediction; "SII": the singles are the Shapley values. The pairs are
            ``pair_index`` in both.

        Returns
        -------
        shapiq.InteractionValues

        Raises
        ------
        ValueError
            Another ``index``, or no pair index exists.
        OptionalDependencyError
            shapiq is not installed (an ``ImportError``; shapiq needs Python 3.12 or newer).

        Warns
        -----
        ShapcubWarning
            When the values were not adjusted (``adjust=False``), or the status is "fallback".

        Notes
        -----
        No model call.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> iv = expl.to_shapiq()                  # doctest: +SKIP
        >>> iv.index, iv.max_order                 # doctest: +SKIP
        ('k-SII', 2)
        """
        _expl = _owner("explanation")
        return _expl.to_shapiq(self, index)

    def coalition_table(self) -> tuple[np.ndarray, np.ndarray]:
        """The coalitions that were evaluated and the explained output on each.

        This is the raw material every number of the explanation was computed from.

        Returns
        -------
        coalitions : ndarray of bool, shape (m, n)
            One row per coalition; True marks the features kept from ``x``.
        values : ndarray of float, shape (m,)
            The explained output of each coalition, averaged over the background rows.

        Raises
        ------
        ValueError
            For a row of a data set (``es[i]``): the tables are not kept there; explain the row
            on its own.

        Notes
        -----
        No model call; copies of the stored arrays. Useful to recompute the values with
        another method, for example the rules in :mod:`shapcub.rules`.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> S, v = expl.coalition_table()
        >>> S.shape, v.shape
        ((16, 4), (16,))
        """
        if self._coalitions is None or self._raw_table is None:
            raise ValueError("coalition tables are not kept for rows of a data set; explain the row on its own")
        return self._coalitions.copy(), self._raw_table.copy()

    def triple(self, i: int | str, j: int | str, k: int | str) -> "Triple":
        """The interaction of three players, with the others absent and present, and its index.

        ``absent`` is the third difference over the 8 coalitions of the triple with every other
        player absent: ``v(ijk) - v(ij) - v(ik) - v(jk) + v(i) + v(j) + v(k) - v(empty)``;
        ``present`` is the same with every other player present. Both are exact for every model.
        ``index`` is the Shapley interaction index of the triple, given when all coalitions
        were evaluated, else None.

        Parameters
        ----------
        i, j, k : int or str
            Three different players, by position or name.

        Returns
        -------
        Triple
            ``absent``, ``present``, ``index``, their ``guarantees``, the 16 ``coalitions``
            used and the explained ``outputs`` on them.

        Raises
        ------
        ValueError
            Fewer than 3 players, a player given twice, a row of a data set (its coalitions
            are not kept), or coalitions the plan did not evaluate while no game is attached.
        FeatureNameError
            An unknown player name (a ``KeyError``).

        Notes
        -----
        No model call when the plan evaluated the coalitions of size 3 and n - 3 (all
        coalitions: up to 14 players for images and texts, up to 20 by default for tables).
        The other rules evaluate sizes up to 2 and from n - 2 only, so each new triple needs
        the triple itself and the others alone: 2 more evaluations of the game, made here when
        the game is still attached (``explain_game(..., keep_game=True)``, or an image or text
        explanation in the session that made it) and counted in ``extra_evaluations``, in the
        echo and in the notes. Otherwise the error says to explain again with all coalitions.

        Examples
        --------
        A game with one three-way term: its interaction is 1 with the others absent or present.

        >>> import numpy as np, shapcub
        >>> def v(S):
        ...     return 1.0 * (S[:, 0] & S[:, 1] & S[:, 2]) + 0.5 * S[:, 3]
        >>> expl = shapcub.explain_game(v, 5, feature_names=list("abcde"))
        >>> t = expl.triple("a", "b", "c")
        >>> t.absent, t.present, t.index
        (1.0, 1.0, 1.0)
        >>> t.guarantees["index"]
        'exact for every model'
        """
        _higher = _owner("higher")
        return _higher.triple(self, i, j, k)

    def interactions(self, order: int = 3, top: int = 10):
        """A table of the largest interactions among groups of ``order`` players.

        With all coalitions evaluated, the Shapley interaction index of every group of that
        size is computed and the ``top`` largest are listed with their values with the others
        absent and present. With a rule (order 3 only), the candidates are the triples formed
        from the largest pairs, listed with their values with the others absent and present
        (the index needs all coalitions).

        Parameters
        ----------
        order : int, default 3
            Group size, at least 2 (2 lists the pairs).
        top : int, default 10
            Number of groups listed, at least 1.

        Returns
        -------
        pandas.DataFrame or list of dict
            One row per group, largest first (by ``|index|``, else by the larger of
            ``|absent|`` and ``|present|``): ``players`` (positions), ``absent``, ``present``,
            ``index`` (NaN when not available), indexed by ``"a × b × c"``.
            ``df.attrs["guarantees"]`` maps each column to its guarantee label. Without pandas,
            a list of dicts with the same keys plus ``"group"`` and ``"guarantees"``.

        Raises
        ------
        TypeError
            ``order`` or ``top`` is not an int.
        ValueError
            ``order`` below 2 or above the number of players, ``top < 1``, an order above 3
            without all coalitions, a row of a data set, or coalitions the plan did not evaluate
            while no game is attached.

        Notes
        -----
        No model call with all coalitions (fast Moebius transforms of the stored table).
        With a rule, 2 game evaluations per candidate triple that the plan did not evaluate,
        made when the game is attached (at most ``4 * top`` candidates) and stated in the echo
        and the notes. The absent and present values are exact for every model; the index is
        exact for every model and exists only with all coalitions.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> def v(S):
        ...     return 2.0 * (S[:, 0] & S[:, 2] & S[:, 4]) + 0.3 * (S[:, 1] & S[:, 3])
        >>> expl = shapcub.explain_game(v, 6, feature_names=list("abcdef"))
        >>> rows = expl.interactions(order=3, top=2)       # a pandas DataFrame
        >>> list(rows.index)[0], float(rows["index"].iloc[0])
        ('a × c × e', 2.0)
        """
        _higher = _owner("higher")
        return _higher.interactions(self, order=order, top=top)

    def to_dict(self) -> dict[str, Any]:
        """Every public field as a JSON-ready dict (arrays as nested lists).

        For storage or exchange as text; :meth:`save` keeps the arrays exactly and is smaller.

        Returns
        -------
        dict
            Non-finite numbers as the strings "nan", "inf", "-inf". The coalition table is not
            included.

        Notes
        -----
        No model call.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> d = expl.to_dict()
        >>> d["method"], len(d["values"])
        ('enumeration', 4)
        """
        _expl = _owner("explanation")
        return _expl.to_dict(self)

    def to_json(self) -> str:
        """:meth:`to_dict` as JSON text.

        Strict JSON that any language can read.

        Returns
        -------
        str
            Strict JSON (non-finite numbers as strings).

        Notes
        -----
        No model call.

        Examples
        --------
        >>> import json
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> expl = shapcub.explain(f, X[0], X)
        >>> json.loads(expl.to_json())["feature_names"]
        ['x0', 'x1', 'x2', 'x3']
        """
        return json.dumps(to_jsonable(self.to_dict()), allow_nan=False)


# ------------------------------------------------------------------ PairStore helpers
_TABLE_KINDS = ("index", "absent", "present")
_MEAN_KINDS = ("index", "abs_index", "absent", "present", "abs_absent", "abs_present")


@functools.lru_cache(maxsize=32)
def _triu(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n, 1)


def _unpack(n: int, packed: np.ndarray) -> np.ndarray:
    """(P,) upper-triangle values -> (n, n) float64 symmetric table with zero diagonal."""
    iu, ju = _triu(n)
    out = np.zeros((n, n), dtype=np.float64)
    out[iu, ju] = packed
    out[ju, iu] = packed
    return out


def _chunked_sum(a: np.ndarray, absolute: bool) -> np.ndarray:
    """float64 column sums of a (rows, P) array: per chunk of CHECKPOINT_ROWS rows in row order,
    chunk results combined in chunk order."""
    step = int(DEFAULTS["CHECKPOINT_ROWS"])
    parts = []
    for s in range(0, a.shape[0], step):
        blk = np.asarray(a[s:s + step], dtype=np.float64)
        parts.append((np.abs(blk) if absolute else blk).sum(axis=0))
    if not parts:
        return np.zeros(a.shape[1], dtype=np.float64)
    return np.sum(np.stack(parts), axis=0)


def _ceil_2sig(b: int) -> int:
    """Smallest number >= b with two significant digits, so a printed need is never too small."""
    unit = 10 ** max(0, len(str(int(b))) - 2)
    return -(-int(b) // unit) * unit


def _subset_message(need: int) -> str:
    return ("pair quantities of a row subset need per-row pair tables; explain with "
            f"max_result_memory >= {fmt_bytes(_ceil_2sig(need))}")


@dataclass(eq=False)
class PairStore:
    """Pair quantities of a data set; pairs i<j packed in np.triu_indices(n, 1) order.
    Implemented here (pure numpy). Sums are float64, accumulated per checkpoint chunk in row order and
    combined in chunk order."""

    n: int
    n_rows: int
    tier: Tier
    rule: str | None
    index: np.ndarray | None = None        # (N, P) float32, tiers full and index [PAIR]
    absent: np.ndarray | None = None       # (N, P) float32, tier full [ALL]
    present: np.ndarray | None = None      # (N, P) float32, tier full [ALL]
    sums: dict[str, np.ndarray] = field(default_factory=dict)  # (P,) float64 keys index, abs_index, absent, abs_absent, present, abs_present
    n_positive: np.ndarray | None = None   # (P,) int64 rows with index > 0
    n_negative: np.ndarray | None = None   # (P,) int64 rows with index < 0
    unavailable: str | None = None         # reason text when a row subset lost the sums

    @property
    def _n_pairs(self) -> int:
        return self.n * (self.n - 1) // 2

    def _missing(self, kind: str) -> ValueError:
        if self.unavailable:
            return ValueError(self.unavailable)
        if self.tier == "none":
            return ValueError("no pair quantities were computed (the method has no pair index, "
                              "or interactions=False)")
        need = (4 if kind == "index" else 12) * self.n_rows * self._n_pairs
        return ValueError(f"per-row pair values ({kind}) are not kept in pair storage tier '{self.tier}'; "
                          f"explain with max_result_memory >= {fmt_bytes(_ceil_2sig(need))}")

    def _tables(self, kind: str) -> np.ndarray:
        if kind not in _TABLE_KINDS:
            raise ValueError(f"kind must be one of {', '.join(_TABLE_KINDS)}, not {kind!r}")
        t = getattr(self, kind)
        if t is None:
            raise self._missing(kind)
        return t

    def _row_ids(self, rows: Any) -> np.ndarray:
        sel = rows if isinstance(rows, slice) else np.asarray(rows)
        return np.atleast_1d(np.arange(self.n_rows)[sel])

    def table(self, row: int, kind: Literal["index", "absent", "present"] = "index") -> np.ndarray:
        """(n, n) float64 symmetric table of one row; ValueError when the tier does not keep it."""
        t = self._tables(kind)
        if not -self.n_rows <= int(row) < self.n_rows:
            raise IndexError(f"row {row} is out of range for {self.n_rows} rows")
        return _unpack(self.n, t[int(row)])

    def column(self, i: int, j: int, kind: Literal["index", "absent", "present"] = "index") -> np.ndarray:
        """(N,) values of one pair over rows; ValueError naming max_result_memory when not kept."""
        t = self._tables(kind)
        if not (-self.n <= int(i) < self.n and -self.n <= int(j) < self.n):
            raise IndexError(f"pair ({i}, {j}) is out of range for {self.n} features")
        a, b = int(i) % self.n, int(j) % self.n
        if a == b:
            raise ValueError("a pair needs two different features")
        a, b = min(a, b), max(a, b)
        pos = a * (2 * self.n - a - 1) // 2 + (b - a - 1)
        return np.asarray(t[:, pos], dtype=np.float64)

    def mean(self, kind: Literal["index", "abs_index", "absent", "present", "abs_absent", "abs_present"],
             rows: np.ndarray | None = None) -> np.ndarray:
        """(n, n) mean over rows (tables, or sums when rows is None); ValueError when not computable."""
        if kind not in _MEAN_KINDS:
            raise ValueError(f"kind must be one of {', '.join(_MEAN_KINDS)}, not {kind!r}")
        absolute = kind.startswith("abs_")
        base = kind[4:] if absolute else kind
        if rows is None and kind in self.sums:
            if self.n_rows == 0:
                raise ValueError("no rows to average")
            return _unpack(self.n, np.asarray(self.sums[kind], dtype=np.float64) / self.n_rows)
        t = getattr(self, base)
        if t is None:
            raise self._missing(base)
        sel = t if rows is None else t[self._row_ids(rows)]
        if sel.shape[0] == 0:
            raise ValueError("no rows to average")
        return _unpack(self.n, _chunked_sum(sel, absolute) / sel.shape[0])

    def select(self, rows: np.ndarray) -> "PairStore":
        """Row subset: tables sliced; sums recomputed from tables, else unavailable set.
        Selecting every row in order keeps the store's own sums."""
        ids = self._row_ids(rows)
        if len(ids) == self.n_rows and np.array_equal(ids, np.arange(self.n_rows)):
            return dataclasses.replace(self, sums=dict(self.sums))
        tables = {k: (None if getattr(self, k) is None else getattr(self, k)[ids]) for k in _TABLE_KINDS}
        sums: dict[str, np.ndarray] = {}
        for k, t in tables.items():
            if t is not None:
                sums[k] = _chunked_sum(t, False)
                sums["abs_" + k] = _chunked_sum(t, True)
        n_pos = n_neg = None
        if tables["index"] is not None:
            n_pos = np.count_nonzero(tables["index"] > 0, axis=0).astype(np.int64)
            n_neg = np.count_nonzero(tables["index"] < 0, axis=0).astype(np.int64)
        unavailable = self.unavailable
        if unavailable is None and self.tier in ("index", "sums"):
            per = 12 if self.tier == "index" else 4
            unavailable = _subset_message(per * self.n_rows * self._n_pairs)
        return PairStore(n=self.n, n_rows=len(ids), tier=self.tier, rule=self.rule, index=tables["index"],
                         absent=tables["absent"], present=tables["present"], sums=sums, n_positive=n_pos,
                         n_negative=n_neg, unavailable=unavailable)


@dataclass(eq=False)
class ExplanationSet:
    """The Shapley values of N rows, explained with one plan; global views without model calls.

    Returned by :func:`explain` or an :class:`Explainer` for several rows. Per-row results are
    stored as arrays of N rows (``values`` is (N, n)). Typing ``es`` prints a summary;
    ``es.plot()`` draws reliance (mean absolute value) beside a beeswarm; ``es.text()``
    describes the set in words; ``es[i]`` is the :class:`Explanation` of row ``i``.

    Global views are reductions of the stored rows. Their intervals are over rows: they show
    how much another sample of rows would move a mean, not an estimation error of the values.

    Attributes
    ----------
    values, raw_values, alone, full_context : ndarray, shape (N, n)
        As on :class:`Explanation`, one row per explained row.
    pairs_part, higher_part, standard_error : ndarray, shape (N, n) or None
        As on :class:`Explanation`.
    prediction, baseline, efficiency_gap : ndarray, shape (N,)
        Per row.
    pairs : PairStore
        Pair quantities. Which are kept per row depends on ``max_result_memory`` (tier "full",
        "index", "sums" or "none", see ``plan.pair_storage``).
    data : ndarray, shape (N, n)
        Feature values as floats (NaN for text and groups); ``codes`` and ``categories`` hold
        the categories.
    index : list
        Row labels (the DataFrame index, or positions).
    verdict : SetVerdict
        How many rows warned and which checks fired; ``print(es.verdict)``.
    guarantees : dict of str to str
        Guarantee label of each field (demoted when any row's output was not repeatable).
    plan : Plan
        The plan of the run, with its data-set lines.
    n_model_calls, n_predictions : int
        Cost of the whole run.

    See Also
    --------
    Explanation : one row.

    Notes
    -----
    Views, texts, tables, ``es[i]`` and row subsets cost no model call.

    Examples
    --------
    >>> import numpy as np, shapcub
    >>> X = np.random.default_rng(0).normal(size=(50, 4))
    >>> def f(Z):
    ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
    >>> es = shapcub.explain(f, X[:20], X)
    >>> len(es), es.values.shape
    (20, (20, 4))
    >>> es.verdict.n_warned
    0
    >>> type(es[3]).__name__, len(es[:5])
    ('Explanation', 5)
    """

    feature_names: list[str]
    groups: dict[str, list[str]] | None
    is_group: np.ndarray                   # (n,) bool
    plan: Plan
    output_name: str
    output_kind: str
    output_words: OutputWords
    model_name: str
    reference: str
    index: list[Any]                       # N row labels
    data: np.ndarray                       # (N, n) float64, NaN for non-numeric and groups [-]
    codes: np.ndarray                      # (N, n) int32 into categories[name]; -1 numeric or missing [-]
    categorical: np.ndarray                # (n,) bool: categorical colours (groups False)
    categories: dict[str, list[str]]       # player -> untruncated display strings of its codes
    prediction: np.ndarray                 # (N,) [ALL]
    baseline: np.ndarray                   # (N,) [ALL]
    efficiency_gap: np.ndarray             # (N,) [ALL]
    roundoff_floor: np.ndarray             # (N,) [-]
    values: np.ndarray                     # (N, n) float64 [VAL]
    raw_values: np.ndarray                 # (N, n) [VAL]
    alone: np.ndarray                      # (N, n) [ALL]
    full_context: np.ndarray               # (N, n) [ALL]
    pairs_part: np.ndarray | None          # (N, n) [ALL]
    higher_part: np.ndarray | None         # (N, n) [VAL]
    standard_error: np.ndarray | None      # (N, n) permutation [-]
    pairs: PairStore
    diagnostics: np.ndarray                # (N,) DIAGNOSTICS_DTYPE
    verdict_context: VerdictContext
    verdict: SetVerdict
    guarantees: dict[str, str]
    n_model_calls: int
    n_predictions: int
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def interaction_total(self) -> np.ndarray:
        """``full_context - alone`` per row and feature, ndarray (N, n). Exact for every model.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> es.interaction_total.shape
        (20, 4)
        """
        return np.asarray(self.full_context, dtype=np.float64) - np.asarray(self.alone, dtype=np.float64)

    @property
    def base_values(self) -> np.ndarray:
        """Alias of ``baseline`` under shap's name, ndarray (N,).

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> es.base_values.shape
        (20,)
        """
        return self.baseline

    @property
    def display(self) -> np.ndarray:
        """Feature values as display strings, ndarray of str (N, n), built on demand.

        Numbers with 3 significant digits, categories in full.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> es.display[0].tolist()
        ['0.126', '−0.132', '0.64', '0.105']
        """
        _eset = _owner("explanation_set")
        return _eset.display(self)

    @property
    def display_data(self) -> np.ndarray:
        """Alias of ``display`` under shap's name, ndarray of str (N, n).

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> es.display_data.shape
        (20, 4)
        """
        return self.display

    @property
    def output_label(self) -> str:
        """Name of the explained output as used on axes (str).

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> es.output_label
        'model output'
        """
        return self.output_words.label

    @property
    def units(self) -> str:
        """Units of the explained output (str).

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> es.units
        'units of the output'
        """
        return self.output_words.units

    @property
    def warned(self) -> np.ndarray:
        """Which rows have a fired check, ndarray of bool (N,).

        A row without a fired check is not proven exact; see :meth:`row_verdict`.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> int(es.warned.sum())
        0
        """
        return np.asarray(self.diagnostics["fired"]) != 0

    @property
    def plot(self) -> "GlobalPlots":
        """The figures of the data set: call it, or pick a view (needs matplotlib).

        ``es.plot()`` draws reliance beside the beeswarm and prints the notes (the method, the
        guarantees and the text; ``notes=False`` prints nothing); ``es.plot.importance()``,
        ``.beeswarm()``, ``.dependence(feature)``, ``.interactions()``, ``.waterfall()``,
        ``.compare(rows)`` and
        ``.group_difference(mask)`` draw one view each. Typing ``es.plot`` lists them. Every
        view returns a matplotlib Figure and costs no model call. ``width=6.5`` (inches) draws
        a figure for a paper's page, ``width=3.3`` for a column (bars-like views; the two-panel
        views need 4.5 in): the type keeps its size, never below 7 pt. ``width=`` sets only the
        width; a figure taller than a page (9 in) warns, and ``max_display=`` (and ``top=``)
        shorten it. ``compact=True`` draws lower rows (the views with a row per feature or pair
        list) and ``title=False`` leaves out the title (a paper's caption carries it): for a
        figure in a paper, ``width=6.5, compact=True, title=False``.
        See :class:`~shapcub.plots_global.GlobalPlots`.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> type(es.plot(notes=False)).__name__
        'Figure'
        """
        _pg = _owner("plots_global")
        return _pg.GlobalPlots(self)

    def row_verdict(self, i: int) -> Verdict:
        """The :class:`Verdict` of row ``i``, rebuilt from its stored check record.

        Use it to read why a row in ``es.verdict.worst_rows`` or ``es.warned`` was flagged.

        Parameters
        ----------
        i : int
            Row position, 0 to N - 1 (negative positions count from the end).

        Returns
        -------
        Verdict
            The same verdict the row would have had if explained on its own with the same plan.

        Raises
        ------
        IndexError
            ``i`` out of range (the message of ``es[i]``).
        TypeError
            ``i`` is not an int.

        Notes
        -----
        No model call.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> es.row_verdict(0).status
        'no_warning'
        """
        N = len(self.diagnostics)
        if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)):
            raise TypeError(f"row_verdict takes a row position (an int), not {type(i).__name__}")
        if not -N <= int(i) < N:
            raise IndexError(f"row {int(i)} is out of range for {N:,} rows")
        _diag = _owner("diagnostics")
        return _diag.verdict_from_record(self.diagnostics[int(i)], self.verdict_context)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, rows: RowSelector) -> "Explanation | ExplanationSet":
        """One row as an :class:`Explanation`, or a subset of rows as an :class:`ExplanationSet`.

        Rows are selected by position, as in numpy; features cannot be selected this way.

        Parameters
        ----------
        rows : int, slice, list of int, or bool array
            An int gives the row's :class:`Explanation` (``row_label`` set, no coalition
            table, ``n_model_calls`` None). A slice, a list of positions or a boolean mask of
            length N gives a set of those rows.

        Returns
        -------
        Explanation or ExplanationSet

        Raises
        ------
        TypeError
            A tuple such as ``es[:, "age"]`` (feature subsets do not add up to the difference;
            the message names what to use instead), a bool, or another type.
        IndexError
            A position out of range.

        Notes
        -----
        No model call. A subset recomputes pair means from per-row tables; if the set kept
        only their sums (large sets, see ``max_result_memory``), pair views of the subset raise
        ``ValueError`` naming the memory needed.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> es[0].row_label, len(es[es.prediction > 0])
        (0, 6)
        """
        if isinstance(rows, tuple):
            key = rows[1] if len(rows) > 1 else None
            if isinstance(key, str):
                name = key
            elif _is_number(key) and float(key).is_integer() and -len(self.feature_names) <= int(key) < len(self.feature_names):
                name = self.feature_names[int(key)]
            else:
                name = self.feature_names[0]
            raise TypeError(f'feature subsets do not add up to the difference; use es.plot.dependence("{name}"), '
                            f'es.to_pandas("wide")["{name}"] or features=[…] in a view')
        if isinstance(rows, (bool, np.bool_)):
            raise TypeError("rows are selected by an int, a slice, a list of ints or a boolean mask")
        if isinstance(rows, (int, np.integer)):
            _eset = _owner("explanation_set")
            return _eset.row(self, int(rows))
        if isinstance(rows, (slice, list, range, np.ndarray)):
            _eset = _owner("explanation_set")
            return _eset.select(self, rows)
        raise TypeError("rows are selected by an int, a slice, a list of ints or a boolean mask, "
                        f"not {type(rows).__name__}")

    def __repr__(self) -> str:
        """Summary: what was explained, reference, method, cost, set verdict and next steps."""
        _eset = _owner("explanation_set")
        return _eset.echo(self)

    def text(self, **kw) -> str:
        """A short description of the data set in plain words (at most 80 words by default).

        It gives the mean prediction and reference, the features with the largest mean absolute
        value (reliance), how the top feature's value goes with its contribution, the strongest
        pair, ties, and the guarantee in the verdict's terms. Deterministic.

        Parameters
        ----------
        max_words : int, default 80
            Word limit. Over it, sentences are dropped (tie, pair, pattern, highlight), then
            fewer features are listed.
        coverage : float, default 0.5
            List the fewest features whose reliance reaches this share of the total, in (0, 1].
        k_max : int, default 3
            Most features listed, at least 1.
        rho_min : float, default 0.5
            Smallest absolute rank correlation between a feature's value and its contribution
            that is mentioned, in [0, 1].
        pair_share : float, default 0.25
            Share of the reliance of the more important member that a pair needs to be
            mentioned.
        highlight : int or None, default None
            A row position: adds where that row's largest contribution sits among the others.
        rows : int, slice, list or bool array, or None, default None
            Describe only these rows.

        Returns
        -------
        str
            One paragraph.

        Raises
        ------
        ValueError
            ``max_words`` below the shortest possible text, ``coverage`` outside (0, 1],
            ``k_max < 1``, ``rho_min`` outside [0, 1], or ``rows`` needing pair tables the set
            did not keep.

        Notes
        -----
        No model call. Words such as "went with" describe association across rows, not
        cause.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> print(es.text(max_words=50))
        Over 20 rows, the model output averaged −0.2753 against a reference average of −0.0243
        (50 background rows). Largest mean absolute contribution (reliance): x0 0.67, 53% of
        the total reliance. Computed from all 16 coalitions for every row, so exact up to
        rounding.
        """
        _tg = _owner("text_global")
        return _tg.global_text(self, **kw)

    def to_pandas(self, kind: Literal["wide", "long", "rows", "importance", "pairs"] = "wide", **kw):
        """A table of the set (needs pandas).

        Per-row values, per-row status, or the reductions behind the importance and interaction
        views, with their guarantee labels.

        Parameters
        ----------
        kind : {"wide", "long", "rows", "importance", "pairs"}, default "wide"
            "wide": values, one row per explained row and one column per feature. "long": one
            row per (row, feature) with ``value_display``, ``data``, ``value``, ``alone``,
            ``pairs``, ``larger_groups`` and ``standard_error`` where they exist. "rows": per
            row ``prediction``, ``baseline``, ``gap``, ``status``, ``warned_checks``.
            "importance": per feature reliance, its parts and intervals over rows. "pairs": per
            pair mean absolute and mean index, mean pair effects with the others absent and
            present, and the share of rows with the same sign.
        **kw
            Only for "importance": ``rows``, ``ci`` (interval level, default 0.95, None for
            none), ``n_boot`` (resamples, default 1000) and ``ci_seed`` (default 0). Only for
            "pairs": ``rows`` and ``top``.

        Returns
        -------
        pandas.DataFrame
            ``df.attrs["guarantees"]`` maps each labelled column to its guarantee label.

        Raises
        ------
        ValueError
            An unknown ``kind`` (the message suggests the nearest).
        TypeError
            Keywords for a kind that takes none ("wide", "long", "rows").
        OptionalDependencyError
            pandas is not installed (an ``ImportError``).

        Notes
        -----
        No model call. The intervals of "importance" are over rows (another sample of rows),
        not an estimation error.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> es.to_pandas().shape, es.to_pandas("long").shape
        ((20, 4), (80, 8))
        >>> es.to_pandas("rows").columns.tolist()
        ['prediction', 'baseline', 'gap', 'status', 'warned_checks']
        >>> es.to_pandas("pairs").index[0]
        'x1 × x2'
        """
        _eset = _owner("explanation_set")
        return _eset.to_pandas(self, kind, **kw)

    def save(self, path: str | Path) -> Path:
        """Write the set to one ``.npz`` file; read it back with :func:`shapcub.load`.

        The file keeps everything needed for the global views, texts and tables, and every
        row's verdict, so the set can be looked at later without the model.

        Parameters
        ----------
        path : str or Path
            File name; ``.npz`` is appended when missing. An existing file is replaced.

        Returns
        -------
        Path
            The path written.

        Notes
        -----
        No model call. numpy arrays plus a JSON header, no pickle; the write is atomic.

        Examples
        --------
        >>> import os, tempfile
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> path = es.save(os.path.join(tempfile.mkdtemp(), "set"))
        >>> len(shapcub.load(path))
        20
        """
        _persist = _owner("persist")
        return _persist.save(self, path)

    def to_shap(self):
        """The values as a 2-D ``shap.Explanation`` (N, n), for shap's plots (needs shap).

        Lets you use shap's figures, for example ``shap.plots.beeswarm``, on shapcub's values.

        Returns
        -------
        shap.Explanation
            ``values``, ``base_values``, ``data`` and ``display_data`` in shap's convention
            (category codes as numbers in ``data``), feature names.

        Raises
        ------
        OptionalDependencyError
            shap is not installed (an ``ImportError``).

        Notes
        -----
        No model call. shap's figures show the values only, without guarantee labels or
        verdict.

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> es.to_shap().values.shape              # doctest: +SKIP
        (20, 4)
        """
        _eset = _owner("explanation_set")
        return _eset.to_shap(self)

    def cohort(self, labels) -> dict[str, "ExplanationSet"]:
        """Split the set into one set per label.

        Useful to compare cohorts, for example the views of rows predicted positive and negative.

        Parameters
        ----------
        labels : sequence of length N, or a feature name or position
            One label per row (for example ``model.predict(X) > 0.5``), or a feature whose
            display strings serve as labels (useful for categorical features).

        Returns
        -------
        dict of str to ExplanationSet
            Keys are ``str(label)``, in order of first appearance.

        Raises
        ------
        ValueError
            ``labels`` has the wrong length.
        FeatureNameError
            No feature with that name (a ``KeyError``; the message suggests close names).

        Notes
        -----
        No model call. Each subset is a row selection (see ``es[rows]``).

        Examples
        --------
        >>> import numpy as np, shapcub
        >>> X = np.random.default_rng(0).normal(size=(50, 4))
        >>> def f(Z):
        ...     return Z[:, 0] + Z[:, 1] * Z[:, 2]
        >>> es = shapcub.explain(f, X[:20], X)
        >>> groups = es.cohort(X[:20, 3] > 0)
        >>> {k: len(v) for k, v in groups.items()}
        {'True': 13, 'False': 7}
        """
        _eset = _owner("explanation_set")
        return _eset.cohort(self, labels)


@dataclass(frozen=True)
class Importance:
    """Reliance and its order split over rows; arrays (n,) in player order."""

    feature_names: list[str]
    order: np.ndarray                      # player ids by reliance desc, ties by index
    reliance: np.ndarray                   # R = mean|phi| [VAL]
    alone: np.ndarray | None               # mirrored A [VAL]
    pairs: np.ndarray | None               # mirrored P [VAL]
    larger_groups: np.ndarray | None       # mirrored H [VAL]; A + P + H = R
    mean_abs_alone: np.ndarray             # [ALL]
    mean_abs_pairs: np.ndarray | None      # [ALL]
    mean_abs_larger_groups: np.ndarray | None   # [VAL]
    abs_share_larger_groups: np.ndarray | None  # description only, never evidence [VAL]
    ci_low: np.ndarray | None              # [ROWS]
    ci_high: np.ndarray | None             # [ROWS]
    tied_with_next: np.ndarray | None      # (n,) bool in player order [ROWS]
    gap_share: float                       # mean_r |G_r| / n [ALL]
    n_rows: int
    n_warned: int
    guarantees: dict[str, str]


@dataclass(frozen=True)
class InteractionMatrix:
    """Mean pair quantities over rows; (n, n) symmetric, NaN diagonal."""

    feature_names: list[str]
    mean_abs: np.ndarray                   # [PAIR]
    mean_signed: np.ndarray                # [PAIR]; row sums = mean interaction_total [ALL]
    mean_absent: np.ndarray | None         # [ALL]; None when not kept for these rows
    mean_present: np.ndarray | None        # [ALL]
    same_sign: np.ndarray                  # max(#>0, #<0) / N [-]
    reverses: np.ndarray | None            # bool: mean ends differ in sign and both exceed the floor
    top_pairs: list[tuple[int, int]]
    n_rows: int
    d3_rows: int                           # rows in which D3 fired
    guarantees: dict[str, str]


@dataclass(frozen=True)
class Average:
    """Mean values, baseline and prediction over selected rows."""

    values: np.ndarray                     # (n,) [VAL]
    baseline: float                        # [ALL]
    prediction: float                      # [ALL]
    order: np.ndarray                      # |mean phi| desc
    n_rows: int
    label: str


@dataclass(frozen=True)
class FeatureColours:
    """Colour data of one player for beeswarm and dependence."""

    kind: Literal["numeric", "categorical", "none"]
    rank: np.ndarray | None                # (N,) average-rank percentile in [0, 1], NaN missing
    codes: np.ndarray | None               # (N,) 0..len(categories)-1 coloured, -2 other, -1 missing
    categories: list[str]                  # coloured categories, ordered by mean phi
    n_other: int                           # categories drawn in the "other" colour (Tokens.other)
    key: str


# ------------------------------------------------------------------ to_dict / from_dict
def _opt(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    return lambda v: None if v is None else fn(v)


def _flt(v: Any) -> float:
    return float(from_jsonable(v))


def _tup(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    return lambda v: tuple(fn(x) for x in v)


def _int_map(v: Mapping[str, Any]) -> dict[str, int]:
    return {str(k): int(x) for k, x in v.items()}


def _sub(cls: type) -> Callable[[Any], Any]:
    return lambda v: from_dict(cls, v)


_DECODERS: dict[type, dict[str, Callable[[Any], Any]]] = {
    Guarantee: {"kind": str, "order": _opt(int), "label": str, "words": str},
    OutputWords: {"label": str, "short": str, "text": str, "units": str},
    Progress: {"calls_done": int, "calls_total": int, "predictions_done": int, "predictions_total": int,
               "rows_done": int, "rows_total": int, "seconds_left": _opt(_flt)},
    Floors: {"G": _flt, "R": _flt, "C": _flt, "F": _flt, "sigma": _flt},
    Check: {"id": str, "fired": bool, "statistic": _flt, "threshold": _flt, "sentence": str, "source": str},
    Verdict: {"status": str, "headline": str, "remedy": str, "checks": _tup(_sub(Check))},
    SetVerdict: {"n_rows": int, "n_warned": int, "counts": _int_map, "status_counts": _int_map,
                 "headline": str, "worst_rows": _tup(int), "notes": _tup(str),
                 "worst_labels": _opt(_tup(str))},
    PlanOption: {"name": str, "n_evaluations": _opt(int), "guarantee_short": str},
    Plan: {"n": int, "background_rows": int, "method": str, "params": lambda v: dict(from_jsonable(v)),
           "n_evaluations": int, "n_predictions": int, "guarantee": _sub(Guarantee), "row": str,
           "reason": str, "notes": _tup(str), "options": _tup(_sub(PlanOption)),
           "lower_bound_order4": int, "budget": _opt(int), "goal": str, "assume_order": _opt(int),
           "noisy": bool, "output_kind": str, "n_columns": _opt(int), "n_rows": _opt(int),
           "n_model_calls": _opt(int), "coalitions_per_call": _opt(int), "result_bytes": _opt(int),
           "pair_storage": _opt(str)},
    VerdictContext: {"plan": _sub(Plan), "feature_names": _tup(str), "output_kind": str, "output_dtype": str,
                     "background_rows": int, "assume_order": _opt(int), "dependence": _opt(_sub(Check)),
                     "has_pairs": bool, "is_game": bool},
}


def _encode(v: Any) -> Any:
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return to_dict(v)
    if isinstance(v, (list, tuple)):
        return [_encode(x) for x in v]
    if isinstance(v, Mapping):
        return {str(k): _encode(x) for k, x in v.items()}
    return to_jsonable(v)


def to_dict(obj: Any) -> dict[str, Any]:
    """JSON-ready dict of a descriptor dataclass (non-finite floats as 'nan', 'inf', '-inf')."""
    if type(obj) not in _DECODERS:
        raise TypeError(f"to_dict supports {', '.join(c.__name__ for c in _DECODERS)}, not {type(obj).__name__}")
    return {f.name: _encode(getattr(obj, f.name)) for f in dataclasses.fields(obj)}


def from_dict(cls: type, d: Mapping[str, Any]) -> Any:
    """Inverse of to_dict: from_dict(type(x), to_dict(x)) == x."""
    if cls not in _DECODERS:
        raise TypeError(f"from_dict supports {', '.join(c.__name__ for c in _DECODERS)}, not {cls.__name__}")
    decoders = _DECODERS[cls]
    unknown = set(d) - set(decoders)
    if unknown:
        raise ValueError(f"unknown fields for {cls.__name__}: {', '.join(sorted(unknown))}")
    required = {f.name for f in dataclasses.fields(cls)
                if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING}
    missing = required - set(d)
    if missing:
        raise ValueError(f"missing fields for {cls.__name__}: {', '.join(sorted(missing))}")
    return cls(**{k: decoders[k](v) for k, v in d.items()})


__all__ = [
    "Method", "Goal", "OutputKind", "Status", "Theme", "Tier", "RowSelector", "ProgressArg",
    "CHECK_BITS", "DIAGNOSTICS_DTYPE", "Floors", "Quantities", "Check", "Verdict", "SetVerdict",
    "PlanOption", "Plan", "VerdictContext", "MEDIA_MODALITIES", "MediaInfo", "Triple", "Explanation",
    "PairStore", "ExplanationSet", "Importance",
    "InteractionMatrix", "Average", "FeatureColours", "to_dict", "from_dict",
]
