"""Saving results and checkpointing data-set runs; numpy only, never pickle.

A saved file is one ``.npz``: the numeric arrays of an ``Explanation`` or ``ExplanationSet`` (codes, not
display strings; diagnostics records as a structured array) plus ``__meta__``, a 0-d unicode array
holding JSON of the descriptor dataclasses (``_types.to_dict``) and the scalar fields. ``load`` reads it
with ``allow_pickle=False`` and returns arrays bit-identical to those saved and descriptors equal to
them (``Check`` and ``Floors`` compare NaN fields as equal).

What is not kept as given (documented): instance values (``Explanation.feature_values``) other
than None, bools, numbers, strings and tuples of these (for example datetimes) come back as None; row
labels of other types come back as their ``str``; tuples inside ``Plan.params`` and ``provenance`` come
back as lists; the strings 'nan', 'inf', '-inf' are decoded only in float fields and ``Plan.params``.

A ``Checkpoint`` keeps the per-chunk columns of a data-set run in a directory with a run fingerprint
(``manifest.json``); every file is written under a temporary name and moved into place with
``os.replace``, so an interruption leaves either the whole chunk or nothing.
"""
from __future__ import annotations

import dataclasses
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from ._common import from_jsonable, to_jsonable
from ._types import (DIAGNOSTICS_DTYPE, Explanation, ExplanationSet, OutputWords, PairStore, Plan, SetVerdict,
                     Verdict, VerdictContext, from_dict, to_dict)

FORMAT_VERSION = 1

_META = "__meta__"
_MANIFEST = "manifest.json"
_CHUNK_RE = re.compile(r"^rows_(\d{7})_(\d{7})\.npz$")

# Array fields; optional ones are absent from the file when None.
_EXPL_ARRAYS = ("values", "raw_values", "alone", "full_context")
_EXPL_OPTIONAL = ("pairs_part", "higher_part", "pair_absent", "pair_present", "pair_index", "standard_error",
                  "_coalitions", "_raw_table", "_extra_coalitions", "_extra_raw")
_MEDIA_MODULES = {"image": "image", "text": "language"}    # modality -> shapcub module with renderer(media)
_EXPL_FLOATS = ("prediction", "baseline", "efficiency_gap", "roundoff_floor")
_EXPL_PLAIN = ("feature_names", "display_values", "groups", "output_name", "output_kind", "model_name",
               "reference", "method", "n_evaluations", "n_predictions", "n_model_calls", "background_rows",
               "pair_index_rule", "guarantees")
_SET_ARRAYS = ("is_group", "data", "codes", "categorical", "prediction", "baseline", "efficiency_gap",
               "roundoff_floor", "values", "raw_values", "alone", "full_context", "diagnostics")
_SET_OPTIONAL = ("pairs_part", "higher_part", "standard_error")
_SET_PLAIN = ("feature_names", "groups", "output_name", "output_kind", "model_name", "reference", "categories",
              "guarantees", "n_model_calls", "n_predictions")
_PAIR_TABLES = ("index", "absent", "present", "n_positive", "n_negative")


# ------------------------------------------------------------------ scalar encoding
def _encode_value(v: Any, fallback: str) -> list:
    """[tag, ...] JSON form of one instance value or row label; numpy scalars keep their dtype."""
    if v is None:
        return ["none"]
    if isinstance(v, np.generic) and v.dtype.kind in "biuf":
        return ["np", v.dtype.str, to_jsonable(v.item())]
    if isinstance(v, bool):
        return ["bool", v]
    if isinstance(v, int):
        return ["int", v]
    if isinstance(v, float):
        return ["float", to_jsonable(v)]
    if isinstance(v, str):
        return ["str", str(v)]
    if isinstance(v, tuple):
        return ["tuple", [_encode_value(x, fallback) for x in v]]
    return ["str", str(v)] if fallback == "str" else ["none"]


def _decode_value(e: list) -> Any:
    tag = e[0]
    if tag == "none":
        return None
    if tag == "float":
        return float(from_jsonable(e[1]))
    if tag == "np":
        return np.dtype(e[1]).type(from_jsonable(e[2]))
    if tag == "tuple":
        return tuple(_decode_value(x) for x in e[1])
    if tag in ("bool", "int", "str"):
        return e[1]
    raise ValueError(f"unknown value tag {tag!r} in a shapcub file")


def _float(v: Any) -> float:
    return float(from_jsonable(v))


def _version() -> str:
    return str(getattr(sys.modules.get(__package__), "__version__", "unknown"))


def _check_version(meta: Mapping[str, Any]) -> None:
    if int(meta.get("format_version", 0)) > FORMAT_VERSION:
        raise ValueError(f"written by shapcub {meta.get('shapcub', 'unknown')}; upgrade to read it")


# ------------------------------------------------------------------ atomic writes
def _write_atomic(path: Path, write: Callable[[io.BufferedWriter], None]) -> None:
    """Write through a temporary file in the same directory, then os.replace; nothing is left on failure."""
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _savez(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """An uncompressed .npz (the layout of np.savez) written with allow_pickle=False; any array name is
    kept, including names that np.savez would take as its own arguments ('file', 'allow_pickle')."""
    arrays = {str(k): np.asanyarray(a) for k, a in arrays.items()}
    for k, a in arrays.items():
        if a.dtype.hasobject:
            raise ValueError(f"array {k!r} holds Python objects and cannot be saved without pickle")

    def write(f: io.BufferedWriter) -> None:
        with zipfile.ZipFile(f, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for k, a in arrays.items():
                with zf.open(f"{k}.npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, a, allow_pickle=False)

    _write_atomic(path, write)


def _npz_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.suffix == ".npz" else p.with_name(p.name + ".npz")


# ------------------------------------------------------------------ Explanation
def _explanation_parts(e: Explanation) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    arrays: dict[str, np.ndarray] = {k: np.asarray(getattr(e, k)) for k in _EXPL_ARRAYS}
    arrays.update({k: np.asarray(getattr(e, k)) for k in _EXPL_OPTIONAL if getattr(e, k) is not None})
    arrays["diagnostics"] = np.asarray(e.diagnostics, dtype=DIAGNOSTICS_DTYPE)
    raw_keys, level_keys = list(e.pair_index_raw), list(e.levels)
    arrays.update({f"pair_index_raw_{i}": np.asarray(e.pair_index_raw[k]) for i, k in enumerate(raw_keys)})
    arrays.update({f"levels_{i}": np.asarray(e.levels[k]) for i, k in enumerate(level_keys)})
    meta: dict[str, Any] = {k: to_jsonable(getattr(e, k)) for k in _EXPL_PLAIN}
    meta.update({k: to_jsonable(float(getattr(e, k))) for k in _EXPL_FLOATS})
    meta.update(
        feature_values=[_encode_value(v, "none") for v in np.asarray(e.feature_values, dtype=object).ravel()],
        output_words=to_dict(e.output_words), plan=to_dict(e.plan), verdict=to_dict(e.verdict),
        provenance=to_jsonable(e.provenance), row_label=_encode_value(e.row_label, "str"),
        pair_index_raw=raw_keys, levels=level_keys)
    if e.media is not None:
        meta["media"] = _media_parts(e.media, arrays)
    return meta, arrays


# ------------------------------------------------------------------ media
def _media_parts(m: Any, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """JSON of a MediaInfo; its arrays (input image, label map or spans, extra arrays) go into ``arrays``
    as 'media.input', 'media.players', 'media.arrays.{i}'. Callables (render, game) are not saved."""
    meta: dict[str, Any] = {
        "modality": m.modality, "player_labels": list(m.player_labels), "player_kind": m.player_kind,
        "player_params": to_jsonable(m.player_params), "removal": m.removal,
        "removal_params": to_jsonable(m.removal_params), "output": m.output,
        "output_params": to_jsonable(m.output_params), "players_words": m.players_words,
        "removal_words": m.removal_words, "arrays": list(m.arrays)}
    if isinstance(m.input, str):
        meta["input"] = m.input
    else:
        x = np.asarray(m.input)
        # an image read from 8-bit pixels (uint8 / 255, as shapcub.image reads it) is stored as its uint8
        # pixels: 4 times smaller, and rebuilt bit for bit on load
        if x.dtype == np.float32 and x.size:
            u8 = np.rint(x * 255.0).clip(0, 255).astype(np.uint8)
            if np.array_equal(u8.astype(np.float32) / np.float32(255), x):
                x = u8
                meta["input_storage"] = "uint8/255"
        arrays["media.input"] = x
    players = np.asarray(m.players)
    if m.modality == "image" and players.dtype.kind in "iu" and players.size and players.min() >= 0:
        # the label map in the smallest unsigned type (uint8 up to 255 players): 8 times smaller than int64
        players = players.astype(np.min_scalar_type(int(players.max())), copy=False)
        meta["players_dtype"] = str(np.asarray(m.players).dtype)
    arrays["media.players"] = players
    for i, k in enumerate(m.arrays):
        arrays[f"media.arrays.{i}"] = np.asarray(m.arrays[k])
    return meta


def renderer_for(media: Any) -> Callable[[np.ndarray], Any] | None:
    """The render function of a MediaInfo rebuilt from its stored fields: ``shapcub.image.renderer(media)``
    or ``shapcub.language.renderer(media)`` (each front end defines it for its built-in removal strings and
    returns None otherwise); None when that module or function does not exist."""
    import importlib
    name = f"{__package__}.{_MEDIA_MODULES.get(media.modality, '')}"
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as err:
        if err.name in (name, __package__):
            return None
        raise
    build = getattr(module, "renderer", None)
    return None if build is None else build(media)


def _media_from(meta: Mapping[str, Any], z: Mapping[str, np.ndarray]) -> Any:
    from ._types import MediaInfo
    x = meta["input"] if "input" in meta else z["media.input"]
    if meta.get("input_storage") == "uint8/255":
        x = np.asarray(x).astype(np.float32) / np.float32(255)
    players = z["media.players"]
    if "players_dtype" in meta:
        players = players.astype(meta["players_dtype"])
    m = MediaInfo(
        modality=meta["modality"], input=x,
        players=players, player_labels=tuple(meta["player_labels"]), player_kind=meta["player_kind"],
        player_params=dict(meta["player_params"]), removal=meta["removal"],
        removal_params=dict(meta["removal_params"]), output=meta["output"],
        output_params=dict(meta["output_params"]), players_words=meta["players_words"],
        removal_words=meta["removal_words"],
        arrays={k: z[f"media.arrays.{i}"] for i, k in enumerate(meta["arrays"])})
    render = renderer_for(m)
    return m if render is None else dataclasses.replace(m, render=render)


def _explanation_from(meta: Mapping[str, Any], z: Mapping[str, np.ndarray]) -> Explanation:
    fv = np.empty(len(meta["feature_values"]), dtype=object)
    fv[:] = [_decode_value(v) for v in meta["feature_values"]]
    kw: dict[str, Any] = {k: meta[k] for k in _EXPL_PLAIN}
    kw.update({k: _float(meta[k]) for k in _EXPL_FLOATS})
    kw.update({k: z[k] for k in _EXPL_ARRAYS})
    kw.update({k: z[k] if k in z else None for k in _EXPL_OPTIONAL})
    kw.update(
        feature_values=fv, output_words=from_dict(OutputWords, meta["output_words"]),
        plan=from_dict(Plan, meta["plan"]), verdict=from_dict(Verdict, meta["verdict"]),
        provenance=dict(meta["provenance"]), row_label=_decode_value(meta["row_label"]),
        diagnostics=z["diagnostics"][()],
        pair_index_raw={k: z[f"pair_index_raw_{i}"] for i, k in enumerate(meta["pair_index_raw"])},
        levels={k: z[f"levels_{i}"] for i, k in enumerate(meta["levels"])},
        media=_media_from(meta["media"], z) if meta.get("media") is not None else None)
    return Explanation(**kw)


# ------------------------------------------------------------------ ExplanationSet
def _set_parts(es: ExplanationSet) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    arrays: dict[str, np.ndarray] = {k: np.asarray(getattr(es, k)) for k in _SET_ARRAYS}
    arrays.update({k: np.asarray(getattr(es, k)) for k in _SET_OPTIONAL if getattr(es, k) is not None})
    ps = es.pairs
    arrays.update({f"pairs.{k}": np.asarray(getattr(ps, k)) for k in _PAIR_TABLES if getattr(ps, k) is not None})
    arrays.update({f"pairs.sums.{k}": np.asarray(v) for k, v in ps.sums.items()})
    meta: dict[str, Any] = {k: to_jsonable(getattr(es, k)) for k in _SET_PLAIN}
    meta.update(
        index=[_encode_value(v, "str") for v in es.index], plan=to_dict(es.plan),
        output_words=to_dict(es.output_words), verdict_context=to_dict(es.verdict_context),
        verdict=to_dict(es.verdict), provenance=to_jsonable(es.provenance),
        pairs={"n": int(ps.n), "n_rows": int(ps.n_rows), "tier": ps.tier, "rule": ps.rule,
               "unavailable": ps.unavailable, "sums": list(ps.sums)})
    return meta, arrays


def _set_from(meta: Mapping[str, Any], z: Mapping[str, np.ndarray]) -> ExplanationSet:
    pm = meta["pairs"]
    pairs = PairStore(n=int(pm["n"]), n_rows=int(pm["n_rows"]), tier=pm["tier"], rule=pm["rule"],
                      sums={k: z[f"pairs.sums.{k}"] for k in pm["sums"]}, unavailable=pm["unavailable"],
                      **{k: z.get(f"pairs.{k}") for k in _PAIR_TABLES})
    kw: dict[str, Any] = {k: meta[k] for k in _SET_PLAIN}
    kw.update({k: z[k] for k in _SET_ARRAYS})
    kw.update({k: z.get(k) for k in _SET_OPTIONAL})
    kw.update(
        index=[_decode_value(v) for v in meta["index"]], plan=from_dict(Plan, meta["plan"]),
        output_words=from_dict(OutputWords, meta["output_words"]),
        verdict_context=from_dict(VerdictContext, meta["verdict_context"]),
        verdict=from_dict(SetVerdict, meta["verdict"]), provenance=dict(meta["provenance"]), pairs=pairs)
    return ExplanationSet(**kw)


# ------------------------------------------------------------------ public functions
def save(obj: Explanation | ExplanationSet, path: str | Path) -> Path:
    """One .npz with arrays and a JSON __meta__ entry; numpy only, no pickle. Returns the path
    written ('.npz' appended when missing); the write is atomic."""
    if type(obj) is Explanation:
        kind, (meta, arrays) = "Explanation", _explanation_parts(obj)
    elif type(obj) is ExplanationSet:
        kind, (meta, arrays) = "ExplanationSet", _set_parts(obj)
    else:
        raise TypeError(f"save takes an Explanation or an ExplanationSet, not {type(obj).__name__}")
    head = {"format_version": FORMAT_VERSION, "shapcub": _version(), "numpy": np.__version__, "kind": kind}
    arrays[_META] = np.array(json.dumps({**head, **meta}, allow_nan=False))
    p = _npz_path(path)
    _savez(p, arrays)
    return p


def load(path: str | Path) -> Explanation | ExplanationSet:
    """Read a file written by save (allow_pickle=False); ValueError for a newer format version.
    Arrays come back bit-identical, descriptors equal (see the module docstring for what is not kept)."""
    p = _npz_path(path)
    with np.load(p, allow_pickle=False) as npz:
        z = {k: npz[k] for k in npz.files}
    if _META not in z:
        raise ValueError(f"{p} is not a file written by shapcub (no {_META} entry)")
    meta = json.loads(str(z.pop(_META)[()]))
    _check_version(meta)
    if meta.get("kind") == "Explanation":
        return _explanation_from(meta, z)
    if meta.get("kind") == "ExplanationSet":
        return _set_from(meta, z)
    raise ValueError(f"{p} holds an unknown kind of result: {meta.get('kind')!r}")


# ------------------------------------------------------------------ checkpoint
def _normalised(v: Any) -> Any:
    """Value as it reads back from JSON (tuples as lists, non-finite floats as strings)."""
    return json.loads(json.dumps(to_jsonable(v), allow_nan=False))


class Checkpoint:
    """Chunked per-row results in a directory with a run fingerprint. Chunk files hold
    the arrays given to write_chunk and nothing else; read_chunk returns them bit-identical."""

    def __init__(self, directory: str | Path, fingerprint: Mapping[str, Any], n_rows: int,
                 chunk_rows: int = 100) -> None:
        """Create the directory or check the manifest; ValueError naming the field that differs."""
        if int(chunk_rows) < 1 or int(n_rows) < 0:
            raise ValueError("chunk_rows must be >= 1 and n_rows >= 0")
        self.directory = Path(directory)
        self.n_rows = int(n_rows)
        self.chunk_rows = int(chunk_rows)
        manifest = {"format_version": FORMAT_VERSION, "shapcub": _version(),
                    "fingerprint": _normalised(dict(fingerprint)),
                    "n_rows": self.n_rows, "chunk_rows": self.chunk_rows}
        mpath = self.directory / _MANIFEST
        if mpath.exists():
            self._compare(mpath, manifest)
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        if self._chunk_files():
            raise self._differs("manifest")
        text = json.dumps(manifest, allow_nan=False, indent=1).encode()
        _write_atomic(mpath, lambda f: f.write(text))

    def _differs(self, name: str) -> ValueError:
        return ValueError(f"checkpoint {self.directory} belongs to another run: {name} differs")

    def _compare(self, mpath: Path, new: Mapping[str, Any]) -> None:
        try:
            old = json.loads(mpath.read_text())
        except (OSError, ValueError):
            raise self._differs("manifest") from None
        if not isinstance(old, dict) or not isinstance(old.get("fingerprint"), dict):
            raise self._differs("manifest")
        _check_version(old)
        a, b = new["fingerprint"], old["fingerprint"]
        for name in list(a) + [k for k in b if k not in a]:
            if name not in a or name not in b or a[name] != b[name]:
                raise self._differs(name)
        for name in ("n_rows", "chunk_rows"):
            if old.get(name) != new[name]:
                raise self._differs(name)

    def _chunk_files(self) -> list[tuple[int, int]]:
        found = (_CHUNK_RE.match(p.name) for p in self.directory.iterdir()) if self.directory.is_dir() else ()
        return [(int(m.group(1)), int(m.group(2))) for m in found if m]

    def _on_grid(self, start: int, stop: int) -> bool:
        return (0 <= start < self.n_rows and start % self.chunk_rows == 0
                and stop == min(start + self.chunk_rows, self.n_rows))

    def _path(self, start: int, stop: int) -> Path:
        return self.directory / f"rows_{start:07d}_{stop:07d}.npz"

    def done_chunks(self) -> list[tuple[int, int]]:
        """Chunks already written for this run, in row order (files off the chunk grid are ignored)."""
        return sorted(c for c in self._chunk_files() if self._on_grid(*c))

    def write_chunk(self, start: int, stop: int, columns: Mapping[str, np.ndarray]) -> None:
        """Write one chunk atomically (temporary name, then os.replace)."""
        start, stop = int(start), int(stop)
        if not self._on_grid(start, stop):
            raise ValueError(f"rows [{start}, {stop}) are not a chunk of {self.n_rows} rows in chunks of "
                             f"{self.chunk_rows}")
        if _META in columns:
            raise ValueError(f"{_META!r} is reserved")
        _savez(self._path(start, stop), {str(k): np.asarray(v) for k, v in columns.items()})

    def read_chunk(self, start: int, stop: int) -> dict[str, np.ndarray]:
        """Arrays of one written chunk, bit-identical to those written (allow_pickle=False)."""
        with np.load(self._path(int(start), int(stop)), allow_pickle=False) as npz:
            return {k: npz[k] for k in npz.files}


__all__ = ["FORMAT_VERSION", "save", "load", "Checkpoint", "renderer_for"]
