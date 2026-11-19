"""Docstrings of the public API: required numpydoc sections, parameters that match the signatures,
and examples that run.

The entries checked are those of tests/_api_entries.py (GROUPS), which must cover every name
exported by shapcub and every public method and property of the result classes and the plot
accessors. The practitioner layer is held to the full standard; the low-level cubature layer
(shapcub.rules, theory, designs, games), whose docstrings follow the paper, only needs a summary
line.
"""
from __future__ import annotations

import doctest
import inspect
import re
import warnings

import pytest

import _api_entries as api_md
import shapcub
from shapcub._types import Explanation, ExplanationSet, Plan, Verdict
from shapcub.plots import LocalPlots
from shapcub.plots_global import GlobalPlots

ENTRIES = api_md.entries()
LOW = {e.call for e in api_md.entries(api_md.LOW_LEVEL_GROUP)}
ERRORS = {e.call for e in api_md.entries(api_md.ERRORS_GROUP)}
FULL = [e for e in ENTRIES if e.call not in LOW and e.call not in ERRORS]
CALLABLE = [e for e in FULL if e.kind in ("function", "method")]
MAX_LINE = 100

# callables that cannot raise anything worth a section (beyond OSError of the file system)
NO_RAISES = {"expl.save", "es.save", "expl.to_dict", "expl.to_json", "plan.details", "plan.to_dict",
             "verdict.long", "verdict.to_dict"}
# keyword catch-alls that exist only to give a helpful error message, not options
HIDDEN_VARKW = {"unknown"}


def _id(e):
    return e.call if not (e.kind == "method" and e.obj.__name__ == "__call__") else e.call + "()"


def _doc(e) -> str:
    return inspect.getdoc(e.obj) or ""


def _sections(e):
    return api_md.split_sections(_doc(e))


# ------------------------------------------------------------------ coverage
def test_every_exported_name_has_an_entry():
    covered = {e.call for e in ENTRIES}
    for name in shapcub.__all__:
        if name == "__version__":
            continue
        assert f"shapcub.{name}" in covered, f"shapcub.{name} is exported but not documented"


@pytest.mark.parametrize("cls", [shapcub.Explainer, Explanation, ExplanationSet, Plan, Verdict,
                                 LocalPlots, GlobalPlots], ids=lambda c: c.__name__)
def test_every_public_method_and_property_has_an_entry(cls):
    documented = {(e.owner, e.obj.__name__ if e.kind == "method" else e.obj.fget.__name__)
                  for e in ENTRIES if e.owner is cls}
    for name, raw in vars(cls).items():
        public = not name.startswith("_") or name in ("__call__", "__getitem__")
        if not public:
            continue
        if isinstance(raw, (property, classmethod, staticmethod)) or inspect.isfunction(raw):
            assert (cls, name) in documented, f"{cls.__name__}.{name} has no entry in GROUPS"


# ------------------------------------------------------------------ form
@pytest.mark.parametrize("e", ENTRIES, ids=_id)
def test_summary_line(e):
    doc = _doc(e)
    assert doc, f"{e.call} has no docstring"
    first = doc.splitlines()[0]
    assert first.strip() and first.rstrip().endswith("."), f"{e.call}: summary {first!r}"
    indent = {"module": 0, "function": 4, "class": 4}.get(e.kind, 8)
    if e.kind == "class" and e.call.startswith("shapcub._common."):
        indent = 4
    room = MAX_LINE - indent - 3                # the opening quotes share the source line
    assert len(first) <= room, f"{e.call}: summary line too long ({len(first)} > {room})"


@pytest.mark.parametrize("e", [e for e in ENTRIES if e.call not in LOW], ids=_id)
def test_lines_fit_100_columns(e):
    raw = e.obj.__doc__ if e.kind != "property" else e.obj.fget.__doc__
    long = [ln for ln in raw.splitlines()[1:] if len(ln) > MAX_LINE]
    assert not long, f"{e.call}: lines over {MAX_LINE} columns: {long[:2]}"


@pytest.mark.parametrize("e", FULL + [e for e in ENTRIES if e.call in ERRORS], ids=_id)
def test_description_after_summary(e):
    head, _ = _sections(e)
    if e.kind == "property":
        return                                  # a property's summary is its description
    assert len(head) >= 3 and head[1] == "" and any(ln.strip() for ln in head[2:]), (
        f"{e.call}: needs a short description after the summary line")


@pytest.mark.parametrize("e", FULL, ids=_id)
def test_examples_section(e):
    _, sec = _sections(e)
    assert "Examples" in sec and any(ln.startswith(">>>") for ln in sec["Examples"]), (
        f"{e.call}: needs an Examples section with code")


@pytest.mark.parametrize("e", CALLABLE, ids=_id)
def test_callable_sections(e):
    _, sec = _sections(e)
    if _signature_names(e):
        assert "Parameters" in sec, f"{e.call}: needs Parameters"
    assert "Returns" in sec, f"{e.call}: needs Returns"
    assert "Notes" in sec, f"{e.call}: needs Notes (cost in model calls, guarantee)"
    if e.call not in NO_RAISES:
        assert "Raises" in sec, f"{e.call}: needs Raises"


def test_explainer_class_sections():
    _, sec = api_md.split_sections(inspect.getdoc(shapcub.Explainer))
    for name in ("Parameters", "Raises", "Notes", "Examples"):
        assert name in sec


def test_cost_is_stated_in_notes():
    for e in CALLABLE:
        notes = " ".join(_sections(e)[1].get("Notes", []))
        assert re.search(r"model call|Cost|cost", notes), f"{e.call}: Notes do not state the cost"


# ------------------------------------------------------------------ parameters
def _documented(e) -> list[str]:
    _, sec = _sections(e)
    names: list[str] = []
    for line in sec.get("Parameters", []):
        if line and not line.startswith(" "):
            spec = line.split(" : ")[0]
            names += [n.strip() for n in spec.split(",") if n.strip()]
    return names


def _signature_names(e) -> list[str]:
    obj = shapcub.Explainer.__init__ if e.call == "shapcub.Explainer" else e.obj
    if e.kind not in ("function", "method", "class"):
        return []
    out = []
    for p in inspect.signature(obj).parameters.values():
        if p.name in ("self", "cls") or p.name in HIDDEN_VARKW:
            continue
        out.append(("**" if p.kind is p.VAR_KEYWORD else "*" if p.kind is p.VAR_POSITIONAL else "")
                   + p.name)
    return out


def _expected(e) -> list[str]:
    """Signature names, with a forwarder's **kw replaced by the keywords of its target."""
    names = _signature_names(e)
    fwd = api_md.forward_of(e)
    if fwd is None:
        return names
    fn, skip, extra = fwd
    target = [p.name for p in list(inspect.signature(fn).parameters.values())[skip:]
              if p.kind is not p.VAR_KEYWORD]
    return [n for n in names if not n.startswith("**")] + [
        n for n in target + list(extra) if n not in names]


@pytest.mark.parametrize("e", [e for e in FULL if e.kind in ("function", "method")]
                         + [e for e in FULL if e.call == "shapcub.Explainer"], ids=_id)
def test_parameters_match_signature(e):
    documented = _documented(e)
    expected = _expected(e)
    assert len(documented) == len(set(documented)), f"{e.call}: a parameter is documented twice"
    missing = [n for n in expected if n not in documented]
    extra = [n for n in documented if n not in expected]
    assert not missing, f"{e.call}: parameters not documented: {missing}"
    assert not extra, f"{e.call}: documented but not in the signature: {extra}"


# ------------------------------------------------------------------ examples run
@pytest.fixture
def _quiet_tmp(tmp_path, monkeypatch):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    monkeypatch.chdir(tmp_path)
    yield
    import matplotlib.pyplot as plt
    plt.close("all")


def _doctests(e):
    finder = doctest.DocTestFinder(recurse=False)
    obj = e.obj.fget if e.kind == "property" else e.obj
    return [t for t in finder.find(obj, e.call, globs={}) if t.examples]


@pytest.mark.parametrize("e", FULL + [e for e in ENTRIES if e.call in ERRORS], ids=_id)
def test_examples_run(e, _quiet_tmp):
    tests = _doctests(e)
    if e in FULL:
        assert tests, f"{e.call}: no runnable example"
    for t in tests:
        if any("sklearn" in ex.source for ex in t.examples):
            pytest.importorskip("sklearn")
        if any("pandas" in ex.source or "to_pandas" in ex.source or "as_frame=True" in ex.source
               for ex in t.examples):                 # scikit-learn's as_frame=True needs pandas too
            pytest.importorskip("pandas")
        for ex in t.examples:                         # optional packages the example imports (torch, ...)
            for line in ex.source.splitlines():
                m = re.match(r"\s*import\s+(.+)", line)
                for mod in (m.group(1).split(",") if m else []):
                    name = mod.split(" as ")[0].strip().split(".")[0]
                    if name in ("torch", "torchvision", "transformers", "skimage", "PIL", "scipy"):
                        pytest.importorskip(name, reason=f"the example of {e.call} imports {name}")
        runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)
        out: list[str] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            runner.run(t, out=out.append)
        result = runner.summarize(verbose=False)
        assert result.failed == 0, f"{e.call}: example failed\n" + "".join(out)

