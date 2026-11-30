"""Shared data loader of the examples and notebooks: Adult census, offline.

    from _data import load_adult
    X_train, X_test, y_train, y_test = load_adult()          # 4,000 training rows, the rest for test

The loader reads the copy of Adult census cached by the ``shapiq_benchmark`` package (the copy the
experiments use); it never downloads anything. The benchmark copy is ordinal-coded and standardised;
its rows are the complete rows of the raw table in order, so the raw values are read from the same
cache, checked against the codes, and returned with readable column names and decoded categories
(pandas ``category`` columns; numbers as int64).

The split follows the experiment code of the companion repository arrayshap-paper
(``experiments/common.py``): a fixed permutation seeded by ``[seed, crc32("adult_census")]``,
the first ``min(n_train, 0.8 N)`` rows for training and every remaining row for testing.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

SEED_SPLIT = 20261110

#: raw column name -> readable name (in the order of the benchmark's feature columns)
NAMES = {"age": "age", "workclass": "work class", "fnlwgt": "sampling weight", "education": "education",
         "education-num": "education (years)", "marital-status": "marital status", "occupation": "occupation",
         "relationship": "relationship", "race": "race", "sex": "sex", "capital-gain": "capital gain",
         "capital-loss": "capital loss", "hours-per-week": "hours per week", "native-country": "native country"}
CATEGORICAL = ["workclass", "education", "marital-status", "occupation", "relationship", "race", "sex",
               "native-country"]

_HOW_TO_GET = (
    "This loader never downloads. To obtain the data, run once on a machine with network access\n"
    "    pip install \"shapiq>=1.8,<1.9\"    # Python 3.12 or later; shapiq ships shapiq_benchmark\n"
    "    python -c \"import shapiq_benchmark.datasets as sd; sd.load_dataset('adult_census')\"\n"
    "which caches the table under shapiq_benchmark's data folder (~/.cache/shapiq by default, or the\n"
    "folder named by the SHAPIQ_DATA_DIR environment variable); copy that folder here if needed."
)


def _load_full() -> tuple[pd.DataFrame, np.ndarray]:
    """All complete rows of Adult census: readable frame and 0/1 labels (1 = income above 50K)."""
    try:
        import shapiq_benchmark.datasets as sd
        from shapiq_benchmark.datasets._tabular import get_data_dir
    except ImportError as err:
        raise ImportError("Adult census is read from the cache of the shapiq_benchmark package, "
                          "which is not installed.\n" + _HOW_TO_GET) from err
    csv = Path(get_data_dir()) / "tabular" / "adult_census.csv"
    if not csv.exists():
        raise FileNotFoundError("Adult census is not in shapiq_benchmark's cache "
                                "(tabular/adult_census.csv in its data folder).\n" + _HOW_TO_GET)

    d = sd.load_dataset("adult_census")                  # reads the cached table; no download
    codes = np.asarray(d.x, dtype=np.float32).astype(np.float64)
    y = np.asarray(d.y).astype(int)
    full = pd.read_csv(csv, low_memory=False)
    raw = full.dropna().reset_index(drop=True)
    names = list(d.feature_names)
    for c in CATEGORICAL:
        levels = sorted(full[c].dropna().unique())       # the benchmark's OrdinalEncoder saw every row
        if not (np.asarray(levels, dtype=object)[codes[:, names.index(c)].astype(int)] == raw[c]).all():
            raise ValueError(f"the cached Adult census table does not match its codes in column {c!r}")
    frame = pd.DataFrame({NAMES[c]: (pd.Categorical(raw[c]) if c in CATEGORICAL else raw[c].astype(np.int64))
                          for c in NAMES})
    return frame, y


def load_adult(n_train: int = 4000, seed: int = SEED_SPLIT
               ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Adult census split into (X_train, X_test, y_train, y_test), offline.

    X_*: pandas DataFrames with 14 readable columns ("age", "work class", ..., "native country");
    the 8 categorical columns are pandas categoricals with the original category strings.
    y_*: pandas Series of 0/1 named "income >50K". The index of every object is the row number in
    the full table of 45,222 complete rows. Training rows: the first min(n_train, 0.8 N) of a
    permutation seeded by [seed, crc32("adult_census")]; test rows: all the others, in that order.
    """
    X, y = _load_full()
    perm = np.random.default_rng([seed, zlib.crc32(b"adult_census")]).permutation(len(X))
    n = min(int(n_train), int(0.8 * len(X)))
    train, test = perm[:n], perm[n:]
    y = pd.Series(y, index=X.index, name="income >50K")
    return X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]
