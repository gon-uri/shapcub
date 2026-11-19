"""The public API of shapcub as the docstring tests check it (tests/test_docstrings.py).

GROUPS lists every documented object with the way a user writes it; it must cover every name
exported by shapcub and every public method and property of the result classes and the plot
accessors (the tests check both). Methods that forward their keywords (``expl.plot.bars(**kw)``,
``expl.text(**kw)``, ...) are checked against the signature of the function they forward to
(FORWARDS), so that their docstrings name every keyword.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import shapcub
from shapcub import image, language, plots, plots_global, plots_pairs, text, text_global  # noqa: F401
from shapcub._types import Explanation, ExplanationSet, Plan, Verdict
from shapcub.plots import LocalPlots
from shapcub.plots_global import GlobalPlots


@dataclass(frozen=True)
class Entry:
    """One documented object: ``call`` is how a user writes it (``expl.plot.bars``)."""

    call: str
    obj: Any
    kind: str           # "function", "class", "method", "property", "module"
    owner: type | None = None


# Keyword-forwarding methods -> (function they call, number of its leading positional
# parameters filled by the accessor, extra keywords it reads from **kw).
FORWARDS: dict[tuple[type, str], tuple[Callable, int, tuple[str, ...]]] = {
    (Explanation, "text"): (text.short_text, 1, ()),
    (ExplanationSet, "text"): (text_global.global_text, 1, ()),
    (LocalPlots, "__call__"): (plots.plot, 1, plots._COMPOSITE_KW),
    (LocalPlots, "bars"): (plots.bars, 1, ()),
    (LocalPlots, "waterfall"): (plots.waterfall, 1, ()),
    (LocalPlots, "ledger"): (plots.ledger, 1, ()),
    (LocalPlots, "context"): (plots.context, 1, ()),
    (GlobalPlots, "__call__"): (plots_global.summary, 1, plots_global._SUMMARY_KW),
    (GlobalPlots, "importance"): (plots_global.importance, 1, ()),
    (GlobalPlots, "beeswarm"): (plots_global.beeswarm, 1, ()),
    (GlobalPlots, "waterfall"): (plots_global.waterfall_average, 1, ()),
    (GlobalPlots, "compare"): (plots_global.compare, 1, ()),
    (GlobalPlots, "group_difference"): (plots_global.group_difference, 1, ()),
    (GlobalPlots, "dependence"): (plots_pairs.dependence, 1, ()),
    (GlobalPlots, "interactions"): (plots_pairs.interactions, 1, ()),
}


def _m(owner: type, name: str, call: str) -> Entry:
    raw = owner.__dict__[name]
    kind = "property" if isinstance(raw, property) else "method"
    return Entry(call, getattr(owner, name), kind, owner)


GROUPS: list[tuple[str, str, list[Entry]]] = [
    ("Entry points", "Explain one prediction, a data set or a set function; preview the cost.", [
        Entry("shapcub.explain", shapcub.explain, "function"),
        Entry("shapcub.Explainer", shapcub.Explainer, "class"),
        _m(shapcub.Explainer, "__call__", "ex"),
        _m(shapcub.Explainer, "plan", "ex.plan"),
        Entry("shapcub.plan", shapcub.plan, "function"),
        Entry("shapcub.explain_game", shapcub.explain_game, "function"),
    ]),
    ("Images", "Explain a prediction on an image: segments as players, a removal, an output, adapters.", [
        Entry("shapcub.explain_image", shapcub.explain_image, "function"),
        Entry("shapcub.image.players", shapcub.image.players, "function"),
        Entry("shapcub.image.ImagePlayers", shapcub.image.ImagePlayers, "class"),
        Entry("shapcub.image.from_torchvision", shapcub.image.from_torchvision, "function"),
        Entry("shapcub.image.from_transformers", shapcub.image.from_transformers, "function"),
        Entry("shapcub.image.sam_masks", shapcub.image.sam_masks, "function"),
        Entry("shapcub.image.renderer", shapcub.image.renderer, "function"),
    ]),
    ("Text", "Explain a prediction on a text: words, sentences or spans as players, a removal, an output, "
             "adapters.", [
        Entry("shapcub.explain_text", shapcub.explain_text, "function"),
        Entry("shapcub.language.units", shapcub.language.units, "function"),
        Entry("shapcub.language.TextUnits", shapcub.language.TextUnits, "class"),
        Entry("shapcub.language.from_transformers", shapcub.language.from_transformers, "function"),
        Entry("shapcub.language.from_causal_lm", shapcub.language.from_causal_lm, "function"),
        Entry("shapcub.language.model_input", shapcub.language.model_input, "function"),
        Entry("shapcub.language.renderer", shapcub.language.renderer, "function"),
    ]),
    ("Results", "What a call returns: values, parts, guarantee labels, checks.", [
        Entry("shapcub.Explanation", Explanation, "class"),
        _m(Explanation, "difference", "expl.difference"),
        _m(Explanation, "interaction_total", "expl.interaction_total"),
        _m(Explanation, "output_label", "expl.output_label"),
        _m(Explanation, "units", "expl.units"),
        _m(Explanation, "base_values", "expl.base_values"),
        _m(Explanation, "data", "expl.data"),
        _m(Explanation, "display_data", "expl.display_data"),
        _m(Explanation, "coalition_table", "expl.coalition_table"),
        _m(Explanation, "triple", "expl.triple"),
        _m(Explanation, "interactions", "expl.interactions"),
        Entry("shapcub.ExplanationSet", ExplanationSet, "class"),
        _m(ExplanationSet, "__getitem__", "es[rows]"),
        _m(ExplanationSet, "row_verdict", "es.row_verdict"),
        _m(ExplanationSet, "cohort", "es.cohort"),
        _m(ExplanationSet, "warned", "es.warned"),
        _m(ExplanationSet, "interaction_total", "es.interaction_total"),
        _m(ExplanationSet, "base_values", "es.base_values"),
        _m(ExplanationSet, "display", "es.display"),
        _m(ExplanationSet, "display_data", "es.display_data"),
        _m(ExplanationSet, "output_label", "es.output_label"),
        _m(ExplanationSet, "units", "es.units"),
        Entry("shapcub.Plan", Plan, "class"),
        _m(Plan, "details", "plan.details"),
        Entry("shapcub.Verdict", Verdict, "class"),
        _m(Verdict, "long", "verdict.long"),
        _m(Verdict, "warnings", "verdict.warnings"),
    ]),
    ("Local views", "Figures of one explanation (matplotlib; no model call).", [
        _m(Explanation, "plot", "expl.plot"),
        Entry("shapcub.plots.LocalPlots", LocalPlots, "class"),
        _m(LocalPlots, "__call__", "expl.plot"),
        _m(LocalPlots, "bars", "expl.plot.bars"),
        _m(LocalPlots, "waterfall", "expl.plot.waterfall"),
        _m(LocalPlots, "ledger", "expl.plot.ledger"),
        _m(LocalPlots, "context", "expl.plot.context"),
    ]),
    ("Image figures", "Figures of an image explanation: expl.plot() and expl.plot.<view>() call these.", [
        Entry("shapcub.media_plots.MediaPlots", shapcub.media_plots.MediaPlots, "class"),
        Entry("shapcub.media_plots.image_plot", shapcub.media_plots.image_plot, "function"),
        Entry("shapcub.media_plots.image_overlay", shapcub.media_plots.image_overlay, "function"),
        Entry("shapcub.media_plots.image_links", shapcub.media_plots.image_links, "function"),
        Entry("shapcub.media_plots.image_pair", shapcub.media_plots.image_pair, "function"),
        Entry("shapcub.media_plots.image_triple", shapcub.media_plots.image_triple, "function"),
    ]),
    ("Text figures", "Figures of a text explanation: expl.plot() and expl.plot.<view>() call these.", [
        Entry("shapcub.media_plots.text_plot", shapcub.media_plots.text_plot, "function"),
        Entry("shapcub.media_plots.text_arcs", shapcub.media_plots.text_arcs, "function"),
        Entry("shapcub.media_plots.text_pair", shapcub.media_plots.text_pair, "function"),
        Entry("shapcub.media_plots.text_triple", shapcub.media_plots.text_triple, "function"),
        Entry("shapcub.compare_cards", shapcub.compare_cards, "function"),
    ]),
    ("Global views", "Figures of a data set (matplotlib; no model call).", [
        _m(ExplanationSet, "plot", "es.plot"),
        Entry("shapcub.plots_global.GlobalPlots", GlobalPlots, "class"),
        _m(GlobalPlots, "__call__", "es.plot"),
        _m(GlobalPlots, "importance", "es.plot.importance"),
        _m(GlobalPlots, "beeswarm", "es.plot.beeswarm"),
        _m(GlobalPlots, "dependence", "es.plot.dependence"),
        _m(GlobalPlots, "interactions", "es.plot.interactions"),
        _m(GlobalPlots, "waterfall", "es.plot.waterfall"),
        _m(GlobalPlots, "compare", "es.plot.compare"),
        _m(GlobalPlots, "group_difference", "es.plot.group_difference"),
    ]),
    ("Texts", "Short descriptions in plain words.", [
        _m(Explanation, "text", "expl.text"),
        _m(ExplanationSet, "text", "es.text"),
    ]),
    ("Tables and conversions", "pandas tables, shap and shapiq objects, dicts and JSON.", [
        _m(Explanation, "to_pandas", "expl.to_pandas"),
        _m(ExplanationSet, "to_pandas", "es.to_pandas"),
        _m(Explanation, "to_shap", "expl.to_shap"),
        _m(ExplanationSet, "to_shap", "es.to_shap"),
        _m(Explanation, "to_shap_interactions", "expl.to_shap_interactions"),
        _m(Explanation, "to_shapiq", "expl.to_shapiq"),
        _m(Explanation, "to_dict", "expl.to_dict"),
        _m(Explanation, "to_json", "expl.to_json"),
        _m(Plan, "to_dict", "plan.to_dict"),
        _m(Plan, "from_dict", "shapcub.Plan.from_dict"),
        _m(Verdict, "to_dict", "verdict.to_dict"),
        _m(Verdict, "from_dict", "shapcub.Verdict.from_dict"),
    ]),
    ("Persistence", "Save results to one .npz file and read them back.", [
        _m(Explanation, "save", "expl.save"),
        _m(ExplanationSet, "save", "es.save"),
        Entry("shapcub.load", shapcub.load, "function"),
    ]),
    ("Warnings and errors", "Warning categories, and the errors raised (all importable from shapcub, "
     "e.g. ``except shapcub.BudgetError``).", [
        Entry("shapcub.ShapcubWarning", shapcub.ShapcubWarning, "class"),
        Entry("shapcub.ShapcubNote", shapcub.ShapcubNote, "class"),
        Entry("shapcub.ShapcubError", shapcub.ShapcubError, "class"),
        Entry("shapcub.BudgetError", shapcub.BudgetError, "class"),
        Entry("shapcub.ModelError", shapcub.ModelError, "class"),
        Entry("shapcub.FeatureNameError", shapcub.FeatureNameError, "class"),
        Entry("shapcub.OptionalDependencyError", shapcub.OptionalDependencyError, "class"),
        Entry("shapcub.MissingCoalitionError", shapcub.MissingCoalitionError, "class"),
    ]),
    ("Cubature rules (low-level layer)", "The rules underneath, on a game given as a function of "
     "boolean coalitions. Their docstrings follow the paper's notation.", [
        Entry("shapcub.hybrid", shapcub.hybrid, "function"),
        Entry("shapcub.hermite", shapcub.hermite, "function"),
        Entry("shapcub.simpson_oa", shapcub.simpson_oa, "function"),
        Entry("shapcub.ffd_rd", shapcub.ffd_rd, "function"),
        Entry("shapcub.CubatureResult", shapcub.CubatureResult, "class"),
        Entry("shapcub.lower_bound", shapcub.lower_bound, "function"),
        Entry("shapcub.n_evaluations", shapcub.n_evaluations, "function"),
        Entry("shapcub.error_constant", shapcub.error_constant, "function"),
        Entry("shapcub.rules", shapcub.rules, "module"),
        Entry("shapcub.designs", shapcub.designs, "module"),
        Entry("shapcub.games", shapcub.games, "module"),
        Entry("shapcub.theory", shapcub.theory, "module"),
    ]),
]

# The low-level layer only needs a summary line; the errors need a description; every other entry
# is held to the full numpydoc standard.
LOW_LEVEL_GROUP = "Cubature rules (low-level layer)"
ERRORS_GROUP = "Warnings and errors"


def entries(group: str | None = None) -> list[Entry]:
    return [e for g, _, es in GROUPS if group is None or g == group for e in es]


def forward_of(entry: Entry) -> tuple[Callable, int, tuple[str, ...]] | None:
    if entry.owner is None:
        return None
    return FORWARDS.get((entry.owner, entry.obj.__name__ if callable(entry.obj) else ""))


_SECTIONS = ("Parameters", "Returns", "Raises", "Warns", "Attributes", "See Also", "Notes",
             "Examples")


def split_sections(doc: str) -> tuple[list[str], dict[str, list[str]]]:
    """(lines before the first section, {section: lines}) of a dedented numpydoc docstring."""
    lines = doc.splitlines()
    head: list[str] = []
    sections: dict[str, list[str]] = {}
    current: list[str] = head
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line.strip() in _SECTIONS and nxt.strip() and set(nxt.strip()) == {"-"}:
            current = sections.setdefault(line.strip(), [])
            i += 2
            continue
        current.append(line)
        i += 1
    return head, sections
