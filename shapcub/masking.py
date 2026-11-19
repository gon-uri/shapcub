"""Masking: the value function v(S) = (1/B) sum_b f(z_b^S) of marginal imputation.

A coalition of players keeps the explained row's values in the columns of its players and takes
the other columns from each background row ("features replaced independently"). ``Masker``
builds the masked rows in memory-capped batches (one model call per batch, the B rows of a
coalition never split), reads the chosen output column(s), and averages over the background in
float64. Every number it returns is a model evaluation, not an estimate. The full coalition's B
rows are identical inputs, whose spread is the repeatability check D0; with one background row
the full coalition is predicted a second time in the same call. numpy only; pandas is
imported inside the functions that need it.
"""
from __future__ import annotations

import difflib
import functools
import hashlib
import numbers
import types
import warnings
from collections import Counter
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from ._common import ModelError, ShapcubNote, feature_index, fmt_sig, fmt_value, optional_import, parse_bytes

OBJECT_BYTES = 16          # bytes counted per cell of object, string and category columns
PROBABILITY_CLIP = 1e-12   # p is clipped to [1e-12, 1 - 1e-12] before log-odds
_CLIPPED_LOGIT = float(np.log((1.0 - PROBABILITY_CLIP) / PROBABILITY_CLIP))
_DF_RTOL = 1e-6            # decision_function agrees with logit(predict_proba) within this (relative) ...
_DF_PMIN = 1e-8            # ... on the predictions with min(p, 1 - p) >= _DF_PMIN; beyond, the sign must agree
OUTPUTS = ("auto", "proba", "predict", "decision_function", "margin", "log_odds")
_TREE_WORDS = ("tree", "forest", "boost", "xgb", "lgbm", "gbm", "booster")
_TREE_PACKAGES = ("xgboost", "lightgbm", "catboost")


# ------------------------------------------------------------------ small helpers
def _is_pandas(obj: Any, kind: str) -> bool:
    """True if obj is a pandas DataFrame or Series (kind), without importing pandas."""
    return any(c.__name__ == kind and c.__module__.split(".")[0] == "pandas" for c in type(obj).__mro__)


def _pandas():
    return optional_import("pandas", "pandas")


def _plain(v: Any) -> Any:
    """Python scalar of a numpy scalar (str, int, float, bool); other objects unchanged."""
    return v.item() if isinstance(v, np.generic) and v.dtype.kind in "biufUS" else v


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    try:
        return bool(v != v)  # NaN, NaT, pd.NA raise or compare unequal
    except (TypeError, ValueError):
        return True


def _suggest(name: Any, pool: Sequence[Any]) -> str:
    close = difflib.get_close_matches(str(name), [str(p) for p in pool], n=1, cutoff=0.6)
    return f"{name!r} (did you mean {close[0]!r}?)" if close else repr(name)


def _rows_2d(obj: Any, what: str) -> Any:
    """DataFrame, or a 2-D numpy array, from a frame, Series, 1-D or 2-D array or list."""
    if _is_pandas(obj, "DataFrame"):
        return obj
    if _is_pandas(obj, "Series"):
        return obj.to_frame().T.infer_objects()
    arr = np.asarray(obj)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"{what} must be one row or a 2-D table of rows, got an array of shape {arr.shape}")
    return arr


def _first_appearance_codes(texts: np.ndarray, missing: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """int32 codes into the categories in order of first appearance; -1 for missing values."""
    codes = np.full(len(texts), -1, dtype=np.int32)
    valid = ~missing
    if not valid.any():
        return codes, []
    uniq, first, inv = np.unique(texts[valid].astype(object), return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(order), dtype=np.int32)
    rank[order] = np.arange(len(order), dtype=np.int32)
    codes[valid] = rank[inv.reshape(-1)]
    return codes, [str(u) for u in uniq[order]]


# ------------------------------------------------------------------ players
def _column_labels(x: Any, background: Any) -> tuple[list, bool]:
    """Column labels in the model's column order (the background's if it is pandas) and whether
    the inputs are pandas."""
    for obj in (background, x):
        if _is_pandas(obj, "DataFrame"):
            return list(obj.columns), True
        if _is_pandas(obj, "Series"):
            return list(obj.index), True
    ref = background if background is not None else x
    arr = np.asarray(ref)
    d = arr.shape[-1] if arr.ndim >= 1 else 0
    return list(range(d)), False


def resolve_players(x, background, *, groups: Mapping[str, Sequence[str | int]] | None = None,
                    feature_names: Sequence[str] | None = None) -> tuple[list[str], np.ndarray, list[str]]:
    """Player names, (n, d) 0/1 incidence matrix (uint8) and column names, without a model.

    Columns are named by the background's (or x's) pandas labels, else by ``feature_names``, else
    ``x0, x1, ...``. ``feature_names`` (one per column) renames the singleton players; a group
    is named by its key. Groups list columns by name or position; players are ordered by the
    first appearance of their columns."""
    labels, is_pd = _column_labels(x, background)
    d = len(labels)
    if d == 0:
        raise ValueError("the data have no columns (n = 0)")
    if is_pd:
        columns = [str(c) for c in labels]
        if len(set(columns)) != d:
            dup = sorted({c for c in columns if columns.count(c) > 1})
            raise ValueError(f"duplicate column names: {', '.join(map(repr, dup))}")
    else:
        columns = [f"x{j}" for j in range(d)] if feature_names is None else [str(f) for f in feature_names]
    if feature_names is not None and len(feature_names) != d:
        raise ValueError(f"feature_names has {len(feature_names)} names for {d} columns; pass {d} names, "
                         "one per column, or omit feature_names")
    display = columns if feature_names is None else [str(f) for f in feature_names]
    member: dict[int, str] = {}
    for g, keys in (groups or {}).items():
        if not isinstance(g, str):
            raise TypeError(f"group names are strings, not {type(g).__name__}")
        keys = [keys] if isinstance(keys, (str, int)) else list(keys)
        if not keys:
            raise ValueError(f"group {g!r} lists no column")
        for key in keys:
            j = feature_index(key, columns)
            if j in member:
                raise ValueError(f"column {columns[j]!r} appears in group {member[j]!r} and in group {g!r}")
            member[j] = g
    players: list[str] = []
    col_player = np.empty(d, dtype=np.intp)
    placed: dict[str, int] = {}
    for j in range(d):
        g = member.get(j)
        if g is None:
            col_player[j] = len(players)
            players.append(display[j])
        else:
            if g not in placed:
                placed[g] = len(players)
                players.append(g)
            col_player[j] = placed[g]
    if len(set(players)) != len(players):
        dup = sorted({p for p in players if players.count(p) > 1})
        raise ValueError(f"duplicate feature names: {', '.join(map(repr, dup))}")
    incidence = np.zeros((len(players), d), dtype=np.uint8)
    incidence[col_player, np.arange(d)] = 1
    return players, incidence, columns


def is_tree_model(model) -> bool:
    """Class-name heuristic for tree models (plan note only); a Pipeline is judged by its last step."""
    est = model.steps[-1][1] if type(model).__name__ == "Pipeline" and hasattr(model, "steps") else model
    name = type(est).__name__.lower()
    return any(w in name for w in _TREE_WORDS) or type(est).__module__.split(".")[0] in _TREE_PACKAGES


def model_name(model) -> str:
    """Echo name of a model: class name, 'Pipeline(last step)', or a function's name."""
    if isinstance(model, (types.FunctionType, types.BuiltinFunctionType, types.MethodType)):
        return "lambda" if model.__name__ == "<lambda>" else model.__name__
    if isinstance(model, functools.partial):
        return model_name(model.func)
    if type(model).__name__ == "Pipeline" and hasattr(model, "steps"):
        return f"Pipeline({type(model.steps[-1][1]).__name__})"
    return type(model).__name__


def _sample_rows(n_rows: int, max_background: int | None, seed: int | None) -> np.ndarray | None:
    """Sorted row positions of the deterministic sample, or None to keep all rows."""
    if max_background is None or n_rows <= max_background:
        return None
    if max_background < 1:
        raise ValueError("max_background must be at least 1 (or None to keep every row)")
    rng = np.random.default_rng(0 if seed is None else seed)
    return np.sort(rng.choice(n_rows, max_background, replace=False))


def default_background(X, max_background: int | None, seed: int | None):
    """Deterministic sample of the rows being explained, used when background=None:
    ``default_rng(0 if seed is None else seed).choice(N, max_background, replace=False)``, sorted;
    all rows when N <= max_background or max_background is None. Same type as X."""
    rows = _rows_2d(X, "x")
    idx = _sample_rows(len(rows), max_background, seed)
    if idx is None:
        return rows
    return rows.iloc[idx] if _is_pandas(rows, "DataFrame") else rows[idx]


# ------------------------------------------------------------------ output resolution
def _classes(model) -> list | None:
    try:
        c = getattr(model, "classes_", None)
    except Exception:  # an unfitted estimator may raise anything from a property
        return None
    if c is None:
        return None
    return [_plain(v) for v in np.asarray(c).reshape(-1)]


def _resolve_output(model, output: str) -> tuple[Callable, str, str, bool]:
    """(call, kind, base name, reads classes_); TypeError for a missing method."""
    if output not in OUTPUTS:
        raise ValueError(f"unknown output {output!r}; accepted: {', '.join(map(repr, OUTPUTS))}")
    has = {m: callable(getattr(model, m, None)) for m in ("predict_proba", "predict", "decision_function")}
    name = model_name(model)
    if output == "auto":
        if has["predict_proba"] and _classes(model) is not None:
            output = "proba"
        elif has["decision_function"] and _classes(model) is not None:
            output = "decision_function"     # a classifier without predict_proba (LinearSVC, SVC()):
            #                                  its score, not the class label predict() returns
        elif has["predict"]:
            output = "predict"
        elif callable(model):
            return model, "game", name, False
        else:
            raise TypeError(f"the model {name} is neither callable nor has a predict method")
    if output in ("proba", "log_odds"):
        if not has["predict_proba"]:
            raise TypeError(f"output={output!r} needs a model with predict_proba; {name} has none: omit output "
                            "(or pass output='predict') to explain what it predicts")
        kind = "probability" if output == "proba" else "log_odds"
        return model.predict_proba, kind, "predict_proba", True
    if output == "predict":
        if not has["predict"]:
            raise TypeError(f"output='predict' needs a model with predict; {name} has none: omit output to "
                            "let shapcub choose")
        return model.predict, "prediction", "predict", False
    if output == "decision_function":
        if not has["decision_function"]:
            raise TypeError(f"output='decision_function' needs a model with decision_function; {name} has none")
        return model.decision_function, "margin", "decision_function", True
    package = type(model).__module__.split(".")[0]
    if package == "xgboost" and has["predict"]:
        return functools.partial(model.predict, output_margin=True), "margin", "predict(output_margin=True)", True
    if package == "lightgbm" and has["predict"]:
        return functools.partial(model.predict, raw_score=True), "margin", "predict(raw_score=True)", True
    if has["decision_function"]:
        return model.decision_function, "margin", "decision_function", True
    raise ValueError(f"output='margin' needs an xgboost or LightGBM model or a decision_function; {name} has none")


# ------------------------------------------------------------------ the masker
class Masker:
    """Value function: bool coalitions (m, n) -> float64 values (m, K), one or many rows.

    Values are model outputs averaged over the background rows (no approximation beyond the
    model's own floating point). The model is never called at construction."""

    n: int
    n_rows: int
    feature_names: list[str]
    groups: dict[str, list[str]] | None
    is_group: np.ndarray
    columns: list[str]
    feature_values: np.ndarray
    display_values: list[str]
    data: np.ndarray
    codes: np.ndarray
    categories: dict[str, list[str]]
    categorical: np.ndarray
    background_rows: int
    background_rows_given: int
    background_numeric: np.ndarray | None
    background_numeric_names: list[str] | None
    background_sha1: str | None
    bytes_per_row: int
    output_name: str
    output_kind: str
    output_labels: list[str]
    target_label: str | None
    units: str | None
    model_name: str
    is_tree_model: bool
    n_model_calls: int
    n_predictions: int
    output_dtype: np.dtype | None
    grand_spread: np.ndarray | None
    max_abs_raw: np.ndarray | None

    def __init__(self, model, x, background, *, output: str = "auto", target: int | str | None = None,
                 units: str | None = None, groups: Mapping[str, Sequence[str | int]] | None = None,
                 feature_names: Sequence[str] | None = None, categorical: Sequence[str] | None = None,
                 max_memory: int | str = "256MB", max_background: int | None = 100,
                 seed: int | None = None) -> None:
        """Validate inputs, build the incidence matrix, data and codes; never calls the model."""
        self._call, self.output_kind, self._base_name, reads_classes = _resolve_output(model, output)
        self.model_name = model_name(model)
        self.is_tree_model = is_tree_model(model)
        self.units = units
        self._target = target
        self._classes = _classes(model) if reads_classes else None

        xr = _rows_2d(x, "x")
        self.n_rows = len(xr)
        if self.n_rows == 0:
            raise ValueError("x has no rows")
        if background is None:
            if self.n_rows == 1:
                tail = "" if max_background is None else f"; at most {max_background} rows are used (max_background)"
                raise ValueError("a reference set is needed: pass background=<rows of the training data>, "
                                 f"for example background=X_train{tail}")
            bg = default_background(xr, max_background, seed)
            self.background_rows_given = self.n_rows
            warnings.warn(f"background: {len(bg)} rows sampled from the {self.n_rows:,} rows being explained "
                          "(pass background= to choose the reference)", ShapcubNote, stacklevel=2)
        else:
            bg = _rows_2d(background, "background")
            self.background_rows_given = len(bg)
            idx = _sample_rows(len(bg), max_background, seed)
            if idx is not None:
                bg = bg.iloc[idx] if _is_pandas(bg, "DataFrame") else bg[idx]
        if len(bg) == 0:
            raise ValueError("the background is empty: pass at least one reference row")
        self.background_rows = len(bg)
        # one background row: no two predictions of the same input to compare, so the full coalition
        # is predicted twice in the same call (repeatability check D0, +1 prediction per explained row)
        self._repeat_check = self.background_rows == 1

        players, incidence, self.columns = resolve_players(xr, bg, groups=groups, feature_names=feature_names)
        self.feature_names = players
        self.n = len(players)
        self._col_player = np.argmax(incidence, axis=0)
        self.is_group = np.array([g in (groups or {}) for g in players], dtype=bool)
        self.groups = None if not groups else {
            p: [self.columns[j] for j in np.flatnonzero(incidence[i])] for i, p in enumerate(players) if self.is_group[i]}

        if _is_pandas(xr, "DataFrame") or _is_pandas(bg, "DataFrame"):
            self._setup_pandas(xr, bg)
        else:
            self._setup_numpy(xr, bg)
        self._setup_players(categorical)

        self.bytes_per_row = int(sum(self._cell_bytes))
        self._per_call = max(1, parse_bytes(max_memory) // (self.background_rows * self.bytes_per_row))
        self.n_model_calls = 0
        self.n_predictions = 0
        self.output_dtype = None
        self.grand_spread = None
        self.max_abs_raw = None
        self._cols: np.ndarray | None = None
        self._n_out: int | None = None
        self.output_name = self._base_name if self.output_kind != "log_odds" else f"log-odds from {self._base_name}"
        # log-odds of a binary classifier: its decision_function when it agrees with logit(predict_proba)
        # on the first model call (exact log-odds, no cancellation near p = 0 or 1); else predict_proba
        # with the rounding scale 1/min(p, 1 - p) of each prediction carried to the round-off floors
        self._decision = (model.decision_function if self.output_kind == "log_odds"
                          and callable(getattr(model, "decision_function", None))
                          and self._classes is not None and len(self._classes) == 2 else None)
        self._log_odds_source: str | None = None if self._decision is not None else (
            "predict_proba" if self.output_kind == "log_odds" else None)
        self._clipped = 0                              # 1 once a log-odds prediction was clipped
        self._max_scale: np.ndarray | None = None      # set by rows()
        self.output_labels = [self.output_name]
        self.target_label = None
        if self._classes is not None:
            c = len(self._classes)
            self._set_columns(c if self._base_name == "predict_proba" else (1 if c == 2 else c))

    # -------------------------------------------------------------- input set-up
    def _setup_numpy(self, xr: np.ndarray, bg: np.ndarray) -> None:
        d = len(self.columns)
        if xr.shape[1] != d or bg.shape[1] != d:
            raise ValueError(f"x has {xr.shape[1]} columns and the background {bg.shape[1]}; they must match: pass x with the background's columns")
        dt = np.result_type(xr, bg)
        self._pandas_mode = False
        self._X = np.ascontiguousarray(xr, dtype=dt)
        self._BG = np.ascontiguousarray(bg, dtype=dt)
        self._dtypes = [dt] * d
        self._cell_bytes = [OBJECT_BYTES if dt.kind in "OUSV" else dt.itemsize] * d
        self._x_cols = [self._X[:, j] for j in range(d)]
        self._bg_cols = [self._BG[:, j] for j in range(d)]
        if dt.kind == "O":
            self._numeric = [all(isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))
                                 for v in np.concatenate([self._X[:, j], self._BG[:, j]])) for j in range(d)]
        else:
            self._numeric = [dt.kind in "iuf"] * d
        self._cat_codes = [None] * d
        self.background_sha1 = self._sha1_numpy(self._BG)

    @staticmethod
    def _sha1_numpy(a: np.ndarray) -> str:
        h = hashlib.sha1(f"{a.dtype.str}{a.shape}".encode())
        h.update(repr(a.tolist()).encode() if a.dtype.kind == "O" else np.ascontiguousarray(a).tobytes())
        return h.hexdigest()

    def _setup_pandas(self, xr: Any, bg: Any) -> None:
        pd = _pandas()
        self._pandas_mode = True
        if not _is_pandas(bg, "DataFrame"):
            if bg.shape[1] != xr.shape[1]:
                raise ValueError(f"x has {xr.shape[1]} columns and the background {bg.shape[1]}; they must match: pass x with the background's columns")
            bg = pd.DataFrame(bg, columns=list(xr.columns))
        labels = list(bg.columns)
        if _is_pandas(xr, "DataFrame"):
            missing = [c for c in labels if c not in set(xr.columns)]
            extra = [c for c in xr.columns if c not in set(labels)]
            if missing or extra or xr.columns.duplicated().any():
                parts = []
                if missing:
                    parts.append("missing from x: " + ", ".join(_suggest(c, extra) for c in missing))
                if extra:
                    parts.append("not in the background: " + ", ".join(map(repr, extra)))
                if not parts:
                    parts.append("x has duplicate column names")
                raise ValueError("x and the background have different columns; " + "; ".join(parts))
            x_values = [xr[c].to_numpy(dtype=object) for c in labels]
        else:
            if xr.shape[1] != len(labels):
                raise ValueError(f"x has {xr.shape[1]} columns and the background {len(labels)}; they must match: pass x with the background's columns")
            x_values = [np.asarray(xr[:, j], dtype=object) for j in range(len(labels))]
        bg = bg.reset_index(drop=True)
        self._labels = labels
        self._dtypes, self._cell_bytes, self._numeric = [], [], []
        self._x_cols, self._bg_cols, self._cat_codes = [], [], []
        for col, xv in zip(labels, x_values):
            dt = bg[col].dtype
            s = bg[col]
            if isinstance(dt, pd.CategoricalDtype):
                codes = dt.categories.get_indexer(pd.Index(xv, dtype=object))
                bad = [v for v, c in zip(xv, codes) if c < 0 and not _is_missing(v)]
                if bad:
                    raise ValueError(f"column {col!r}: x's value {bad[0]!r} is not a category of the background's dtype")
                xc, bc, numeric, nbytes = codes.astype(np.int64), s.cat.codes.to_numpy().astype(np.int64), False, OBJECT_BYTES
                self._cat_codes.append(list(map(str, dt.categories)))
            else:
                try:
                    coerced = pd.array(xv, dtype=dt)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"column {col!r}: x's values cannot be converted to the background's dtype {dt}") from exc
                self._cat_codes.append(None)
                if isinstance(dt, np.dtype) and dt.kind != "O":
                    xc, bc = np.asarray(coerced.to_numpy(), dtype=dt), s.to_numpy()
                    numeric, nbytes = dt.kind in "iuf", dt.itemsize
                else:
                    xc, bc = coerced.to_numpy(dtype=object), s.to_numpy(dtype=object)
                    numeric = bool(pd.api.types.is_numeric_dtype(dt) and not pd.api.types.is_bool_dtype(dt))
                    nbytes = int(getattr(dt, "itemsize", OBJECT_BYTES)) if numeric else OBJECT_BYTES
                    if pd.api.types.is_bool_dtype(dt):
                        nbytes = int(getattr(dt, "itemsize", 1))
            self._dtypes.append(dt)
            self._x_cols.append(xc)
            self._bg_cols.append(bc)
            self._numeric.append(numeric)
            self._cell_bytes.append(nbytes)
        uniform = self._dtypes[0]
        self._uniform = (isinstance(uniform, np.dtype) and uniform.kind != "O"
                         and all(isinstance(t, np.dtype) and t == uniform for t in self._dtypes))
        if self._uniform:
            self._X = np.stack(self._x_cols, axis=1)
            self._BG = np.stack(self._bg_cols, axis=1)
        h = hashlib.sha1(repr([(str(c), str(t)) for c, t in zip(labels, self._dtypes)]).encode())
        h.update(pd.util.hash_pandas_object(bg, index=False).to_numpy().tobytes())
        self.background_sha1 = h.hexdigest()

    def _cell_texts(self, j: int, need_texts: bool = True
                    ) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None]:
        """(display strings (N,), missing (N,), float values or None) of column j over the rows.
        The strings of a numeric column are built only when ``need_texts`` (group members)."""
        xc = self._x_cols[j]
        if self._cat_codes[j] is not None:
            cats = self._cat_codes[j]
            texts = np.array([cats[c] if c >= 0 else "nan" for c in xc], dtype=object)
            return texts, xc < 0, None
        if self._numeric[j]:
            vals = np.array([np.nan if _is_missing(v) else float(v) for v in xc], dtype=np.float64) \
                if xc.dtype == object else xc.astype(np.float64)
            texts = np.array([fmt_value(v, 3) for v in vals], dtype=object) if need_texts else None
            return texts, np.isnan(vals), vals
        if self._pandas_mode:
            pd = _pandas()
            obj = pd.Series(self._rebuild(j, xc)).astype(object).to_numpy()
        else:
            obj = xc.astype(object)
        missing = np.array([_is_missing(v) for v in obj], dtype=bool)
        texts = np.array([str(_plain(v)) for v in obj], dtype=object)
        return texts, missing, None

    def _setup_players(self, categorical: Sequence[str] | None) -> None:
        N, n = self.n_rows, self.n
        self.data = np.full((N, n), np.nan, dtype=np.float64)
        self.codes = np.full((N, n), -1, dtype=np.int32)
        self.categories = {}
        self.categorical = np.zeros(n, dtype=bool)
        cell = [self._cell_texts(j, need_texts=bool(self.is_group[self._col_player[j]]))
                for j in range(len(self.columns))]
        values: list[Any] = []
        for i, name in enumerate(self.feature_names):
            cols = np.flatnonzero(self._col_player == i)
            if self.is_group[i]:
                texts = np.array([", ".join(t) for t in zip(*(cell[j][0] for j in cols))], dtype=object)
                self.codes[:, i], self.categories[name] = _first_appearance_codes(texts, np.zeros(N, bool))
                values.append(tuple(_plain(self._value(j, 0)) for j in cols))
                continue
            j = int(cols[0])
            texts, missing, nums = cell[j]
            if nums is not None:
                self.data[:, i] = nums
            elif self._cat_codes[j] is not None:
                self.codes[:, i] = self._x_cols[j].astype(np.int32)
                self.categories[name] = list(self._cat_codes[j])
                self.categorical[i] = True
            else:
                self.codes[:, i], self.categories[name] = _first_appearance_codes(texts, missing)
                self.categorical[i] = True
            values.append(_plain(self._value(j, 0)))
        for key in categorical or ():
            self.categorical[feature_index(key, self.feature_names)] = True
        self.feature_values = np.empty(n, dtype=object)
        self.feature_values[:] = values
        self.display_values = [self._display(0, i) for i in range(n)]
        numeric = [j for j in range(len(self.columns)) if self._numeric[j]]
        self.background_numeric_names = [str(self.columns[j]) for j in numeric] if numeric else None
        if numeric:
            self.background_numeric = np.stack([
                np.array([np.nan if _is_missing(v) else float(v) for v in self._bg_cols[j]], dtype=np.float64)
                if self._bg_cols[j].dtype == object else self._bg_cols[j].astype(np.float64) for j in numeric], axis=1)
        else:
            self.background_numeric = None

    def _value(self, j: int, r: int) -> Any:
        """Instance value of column j in explained row r (category label for categoricals)."""
        v = self._x_cols[j][r]
        if self._cat_codes[j] is not None:
            return self._dtypes[j].categories[v] if v >= 0 else np.nan
        return v

    def _display(self, r: int, i: int) -> str:
        """Untruncated display string of player i in explained row r."""
        if not np.isnan(self.data[r, i]):
            return fmt_value(self.data[r, i], 3)
        name = self.feature_names[i]
        c = self.codes[r, i]
        if name in self.categories and c >= 0:
            return self.categories[name][c]
        return "nan"

    def row_data(self, rows: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """(data (len, n) float64, codes (len, n) int32) of explained rows."""
        idx = np.asarray(rows, dtype=np.intp)
        return self.data[idx], self.codes[idx]

    # -------------------------------------------------------------- outputs
    def _set_columns(self, n_out: int) -> None:
        """Choose the explained output column(s) for a model with n_out columns."""
        labels = self._classes if self._classes is not None and len(self._classes) == n_out else None
        base = self.output_name if self.output_kind == "log_odds" else self._base_name
        target = self._target
        self._n_out = n_out
        if n_out == 1:
            if target is not None:
                raise ValueError(f"target={target!r} was given, but the model returns a single output column")
            self._cols = np.array([0])
            if self._classes is not None and len(self._classes) == 2:
                self.target_label = str(self._classes[1])
                self.output_name = f"{base} (class '{self.target_label}')"
            self.output_labels = [self.output_name]
            return
        if target is None:
            if labels is not None and n_out == 2:
                target = 1
            elif labels is not None:
                raise ValueError(f"the model returns {n_out} classes {labels!r}; choose one with "
                                 f"target={labels[0]!r} (a class label) or target='all' (one explanation per class)")
            else:
                raise ValueError(f"the model returns {n_out} output columns; choose one with target=0 "
                                 "(a column index) or target='all' (one explanation per column)")
        elif isinstance(target, str) and target == "all":
            self._cols = np.arange(n_out)
            self.output_labels = [str(c) for c in labels] if labels is not None else [str(j) for j in range(n_out)]
            self.output_name = base
            return
        else:
            target = self._column_of(target, labels, n_out)
        self._cols = np.array([target])
        self.target_label = str(labels[target]) if labels is not None else None
        tail = f" (class '{self.target_label}')" if labels is not None else ""
        self.output_name = f"{base}[:, {target}]{tail}"
        self.output_labels = [self.output_name]

    @staticmethod
    def _column_of(target: Any, labels: list | None, n_out: int) -> int:
        """Column of a class label (first) or of a column index."""
        if labels is not None:
            for j, c in enumerate(labels):
                if type(c) is type(_plain(target)) and c == _plain(target):
                    return j
        if isinstance(target, (int, np.integer)) and not isinstance(target, (bool, np.bool_)):
            if 0 <= int(target) < n_out:
                return int(target)
        what = f"a class label in {labels!r} or " if labels is not None else ""
        example = repr(labels[-1]) if labels is not None else str(n_out - 1)
        raise ValueError(f"target={target!r} is not {what}a column index below {n_out}; pass for example "
                         f"target={example}, or target='all' for every column")

    def _select(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """((rows, K) explained output, (rows, K) rounding scale or None) from the model's raw output
        (log-odds applied here). The scale s of a log-odds prediction bounds its rounding error by
        u * s: the larger of |log-odds| and 1 / min(p, 1 - p) for a binary classifier (cancellation in
        1 - p), of |log-odds| and 1 / p_k + max_j 1 / p_j for several classes; None for other outputs,
        whose floors use the largest |value|."""
        if arr.ndim == 1:
            arr = arr[:, None]
        if self.output_kind != "log_odds":
            return arr[:, self._cols], None
        f = arr.astype(np.float64)
        bad = (f <= PROBABILITY_CLIP) | (f >= 1.0 - PROBABILITY_CLIP)
        if not self._clipped and bad.any():
            self._clipped = 1
            warnings.warn(f"log-odds: some predicted probabilities are within {PROBABILITY_CLIP:g} of 0 or 1 and "
                          f"are clipped there (log-odds at most {fmt_sig(_CLIPPED_LOGIT, 3)} in size); the values "
                          "describe the clipped output, and the round-off floors grow accordingly. "
                          "output='decision_function' avoids this when the model has one", ShapcubNote, stacklevel=2)
        p = np.clip(f, PROBABILITY_CLIP, 1.0 - PROBABILITY_CLIP)
        if arr.shape[1] == 2:
            q = p[:, self._cols]
            lo = np.log(q) - np.log1p(-q)
            return lo, np.maximum(np.abs(lo), 1.0 / np.minimum(q, 1.0 - q))
        lp = np.log(p)
        inv = 1.0 / p
        lo = lp[:, self._cols] - lp.mean(axis=1, keepdims=True)
        return lo, np.maximum(np.abs(lo), inv[:, self._cols] + inv.max(axis=1, keepdims=True))

    def _from_decision(self, df: np.ndarray, rows: int) -> np.ndarray:
        """(rows, K) log-odds of the explained column(s) from a binary decision_function (positive
        class = classes_[1]); column 0 is the negative of it."""
        d = np.asarray(df, dtype=np.float64)
        if d.ndim == 2 and d.shape[1] == 1:
            d = d[:, 0]
        if d.shape != (rows,):
            raise ValueError(f"decision_function returned shape {np.shape(df)} for {rows:,} masked rows")
        sign = np.where(self._cols == 1, 1.0, -1.0)
        return d[:, None] * sign[None, :]

    def _decision_agrees(self, df: np.ndarray, proba: np.ndarray) -> bool:
        """True when decision_function is logit(predict_proba[:, 1]) on these rows: within _DF_RTOL where
        min(p, 1 - p) >= _DF_PMIN, the same sign elsewhere (where logit(p) itself is unreliable)."""
        d = np.asarray(df, dtype=np.float64).reshape(-1)
        p0 = np.asarray(proba)
        eps = float(np.finfo(p0.dtype).eps) if p0.dtype.kind == "f" else 2.0 ** -52
        p = p0.astype(np.float64)
        if p.ndim != 2 or p.shape[1] != 2 or len(d) != len(p) or not np.isfinite(d).all():
            return False
        p1 = p[:, 1]
        m = np.minimum(p1, 1.0 - p1)
        mid = m >= _DF_PMIN
        with np.errstate(divide="ignore", invalid="ignore"):
            lo = np.log(p1[mid]) - np.log1p(-p1[mid])
        tol = _DF_RTOL * np.maximum(1.0, np.abs(lo)) + 64 * eps / m[mid]
        if not np.all(np.abs(d[mid] - lo) <= tol):
            return False
        ext = ~mid
        return bool(np.all(np.sign(d[ext]) == np.sign(p1[ext] - 0.5)) and np.all(np.abs(d[ext]) >= 15.0))

    # -------------------------------------------------------------- evaluation
    def _rebuild(self, j: int, arr: np.ndarray):
        """pandas column of the background's dtype from a column of masked cells."""
        pd = _pandas()
        dt = self._dtypes[j]
        if self._cat_codes[j] is not None:
            return pd.Series(pd.Categorical.from_codes(arr, dtype=dt), copy=False)
        if isinstance(dt, np.dtype) and dt.kind != "O":
            return pd.Series(arr, dtype=dt, copy=False)
        if isinstance(dt, np.dtype):
            return pd.Series(arr, dtype=object, copy=False)
        return pd.Series(pd.array(arr, dtype=dt), copy=False)

    def _block(self, row_pos: np.ndarray, cmask: np.ndarray):
        """Masked rows (U*B, d) in coalition-major order: unit u, then background row b."""
        U, B = len(cmask), self.background_rows
        if not self._pandas_mode or self._uniform:
            block = np.where(cmask[:, None, :], self._X[row_pos][:, None, :], self._BG[None, :, :])
            block = block.reshape(U * B, -1)
            if not self._pandas_mode:
                return block
            return _pandas().DataFrame(block, columns=self._labels, copy=False)
        cols = {}
        for j, label in enumerate(self._labels):
            cells = np.where(cmask[:, j, None], self._x_cols[j][row_pos][:, None], self._bg_cols[j][None, :])
            cols[label] = self._rebuild(j, cells.reshape(-1))
        return _pandas().DataFrame(cols, copy=False)

    def _dtypes_text(self) -> str:
        counts = Counter(str(t) for t in self._dtypes)
        return ", ".join(f"{c} {t}" for t, c in counts.items())

    def _predict(self, block: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
        """One model call on a masked block: (decision_function output or None, output of the chosen
        method or None once decision_function replaces it). The first call of a binary log-odds Masker
        calls both and keeps decision_function if it agrees (counted as one model call)."""
        if self._decision is not None and self._log_odds_source != "predict_proba":
            df = np.asarray(self._decision(block))
            if self._log_odds_source == "decision_function":
                return df, None
            proba = np.asarray(self._call(block))
            agree = self._decision_agrees(df, proba)
            self._log_odds_source = "decision_function" if agree else "predict_proba"
            return (df if agree else None), proba
        return None, np.asarray(self._call(block))

    def _call_units(self, row_pos: np.ndarray, coal: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """One model call on the units (row, coalition): ((U, K) background means, (U, K) spread
        max - min of the B predictions for full coalitions, NaN elsewhere, (U, K) largest rounding
        scale of the B predictions or None, see _select).

        With one background row (``_repeat_check``) each full coalition's row is appended once more
        to the same call: its spread is then |first - second| prediction of that identical input
        (D0), and its value is the first prediction, as without the copy."""
        U, B = len(coal), self.background_rows
        full = coal.all(axis=1)
        dup = np.flatnonzero(full) if self._repeat_check else np.zeros(0, dtype=np.intp)
        if len(dup):
            row_pos, coal = np.concatenate([row_pos, row_pos[dup]]), np.concatenate([coal, coal[dup]])
        rows = len(coal) * B                     # masked rows in this call, the copies included
        block = self._block(row_pos, coal[:, self._col_player])
        try:
            df, arr = self._predict(block)
        except Exception as exc:
            unfitted = "fit" in type(exc).__name__.lower() or "fit" in str(exc).lower()
            hint = "; it looks unfitted: call model.fit(...) first" if unfitted else ""
            raise ModelError(f"the model raised on {rows:,} masked rows built from x and the background "
                             f"(columns {self._dtypes_text()}); call it on background.head() to check{hint}") from exc
        del block
        self.n_model_calls += 1
        self.n_predictions += rows
        for a in (x for x in (arr, df) if x is not None):
            if a.ndim not in (1, 2) or a.shape[0] != rows:
                raise ValueError(f"the model returned an output of shape {a.shape} for {rows:,} masked rows; "
                                 f"expected {rows:,} rows")
            if a.dtype.kind not in "biuf":
                raise ValueError(f"the model output is not numeric (dtype {a.dtype}); "
                                 "for a classifier use output='proba' or output='log_odds'")
        if arr is not None:
            n_out = 1 if arr.ndim == 1 else arr.shape[1]
            if self._n_out is None:
                self._set_columns(n_out)
            elif n_out != self._n_out:
                raise ValueError(f"the model returned {n_out} output columns, earlier {self._n_out}")
        if self.output_dtype is None:
            self.output_dtype = (df if df is not None else arr).dtype
        if df is not None:
            sel = self._from_decision(df, rows)
            scale = np.abs(sel)
        else:
            sel, scale = self._select(arr)
        K = sel.shape[1]
        block3 = sel[:U * B].reshape(U, B, K)
        vals = np.mean(block3, axis=1, dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError("the model returned NaN or infinite values on masked rows")
        spread = np.full((U, K), np.nan)
        if full.any():
            f = block3[full].astype(np.float64)
            if len(dup):                          # the copies, in the order of the full units
                f = np.concatenate([f, sel[U * B:].reshape(len(dup), B, K).astype(np.float64)], axis=1)
            spread[full] = f.max(axis=1) - f.min(axis=1)
        unit_scale = None
        if scale is not None:
            unit_scale = scale[:U * B].reshape(U, B, K).max(axis=1)
            if len(dup):
                unit_scale[dup] = np.maximum(unit_scale[dup], scale[U * B:].reshape(len(dup), B, K).max(axis=1))
        return vals, spread, unit_scale

    def _coalitions(self, coalitions: np.ndarray) -> np.ndarray:
        c = np.asarray(coalitions)
        if c.ndim == 1:
            c = c[None, :]
        if c.ndim != 2 or c.shape[1] != self.n:
            raise ValueError(f"coalitions must have shape (m, {self.n}), got {c.shape}")
        return c.astype(bool, copy=False)

    def _batches(self, coalitions: np.ndarray, rows: Sequence[int]
                 ) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray | None]]:
        """(first unit, end unit, values, spread, rounding scale or None) per model call; units run
        row-major, then coalition-major, k coalitions per call."""
        rows = np.asarray(rows, dtype=np.intp).reshape(-1)
        if rows.size and (rows.min() < 0 or rows.max() >= self.n_rows):
            raise IndexError(f"explained rows must lie in 0..{self.n_rows - 1}")
        m = len(coalitions)
        total = len(rows) * m
        for start in range(0, total, self._per_call):
            units = np.arange(start, min(total, start + self._per_call))
            vals, spread, scale = self._call_units(rows[units // m], coalitions[units % m])
            yield start, start + len(units), vals, spread, scale

    def rows(self, coalitions: np.ndarray, rows: Sequence[int]) -> np.ndarray:
        """Evaluate the same coalitions for several explained rows in shared batches; (len(rows), m, K).
        Sets ``grand_spread`` (largest over these rows), ``max_abs_raw`` and ``max_scale`` (largest
        rounding scale of a log-odds prediction, None for other outputs)."""
        c = self._coalitions(coalitions)
        R, m = len(rows), len(c)
        out: np.ndarray | None = None
        spreads = []
        scales = []
        for start, stop, vals, spread, scale in self._batches(c, rows):
            if out is None:
                out = np.empty((R * m, vals.shape[1]), dtype=np.float64)
            out[start:stop] = vals
            spreads.append(spread[~np.isnan(spread).any(axis=1)])
            if scale is not None:
                scales.append(scale.max(axis=0))
        K = len(self._cols) if self._cols is not None else 1
        out = np.zeros((R * m, K)) if out is None else out
        out = out.reshape(R, m, out.shape[1])
        found = np.concatenate(spreads) if spreads else np.zeros((0, K))
        self.grand_spread = found.max(axis=0) if len(found) else None
        self.max_abs_raw = np.abs(out).max(axis=(0, 1)) if out.size else None
        self._max_scale = np.max(scales, axis=0) if scales else None
        return out

    def __call__(self, coalitions: np.ndarray) -> np.ndarray:
        """Evaluate coalitions for the first (or only) row in memory-capped batches; (m, K) float64."""
        return self.rows(coalitions, [0])[0]
