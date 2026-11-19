"""shapcub: Shapley values with a stated guarantee.

Explaining a model (the practitioner layer, ``shapcub.api``)::

    import shapcub
    expl = shapcub.explain(model, x, background)     # one row -> Explanation; several -> ExplanationSet
    expl; expl.plot(); print(expl.text()); print(expl.verdict)
    print(shapcub.plan(x, background, model=model))  # method, cost and guarantee, no model call
    es = shapcub.Explainer(model, background)(X)     # many rows; es.plot(), es.text(), es[i], es.save(path)
    shapcub.load(path); shapcub.explain_game(v, n)   # a set function instead of a model

Every number carries a guarantee label ("exact for every model", "exact if interaction order <= k",
...); the checks run on every row and can only warn. pandas, matplotlib, shap and shapiq are
optional and imported only when needed.

The cubature rules underneath:

Deterministic rules that return exact Shapley values for every game whose Harsanyi dividends
vanish above a given size (the *interaction degree of exactness*), from a fixed set of
coalition values:

* :func:`hermite` -- end-layer rules H(a, b), exact to order ``a + b``;
* :func:`simpson_oa` -- Simpson's rule with a shared strength-5 orthogonal-array midpoint;
* :func:`hybrid` -- end-layer derivatives plus the orthogonal-array midpoint;
* :func:`ffd_rd` -- the published FFD-RD rule of Zhou, Mee, Hamers and Zheng (JASA 2025).

A game is any callable on boolean coalition arrays of shape ``(m, n)`` returning ``m`` floats.
The optional module ``shapcub.shapiq_compat`` wraps the rules as ``shapiq`` approximators.

In every rule ``seed=None`` (the default) means "no random column assignment" (deterministic),
not fresh randomness; ``ffd_rd`` is Algorithm 1 as published only with an explicit ``seed``.
Outside its exactness class every rule is biased and not efficient; see the "Fails on"
paragraphs of the rule docstrings, ``CubatureResult.efficiency_gap`` and
``shapcub.theory.weight_norm`` (noise amplification).
"""
__version__ = "0.2.0"

from . import designs, games, rules, theory
from ._common import (BudgetError, FeatureNameError, MissingCoalitionError, ModelError, OptionalDependencyError,
                      ShapcubError, ShapcubNote, ShapcubWarning)
from ._types import Explanation, ExplanationSet, Plan, Verdict
from .api import Explainer, explain, explain_game, load, plan
from .rules import CubatureResult, ffd_rd, hermite, hybrid, simpson_oa
from .theory import error_constant, lower_bound, n_evaluations

# Image and text front ends: ``shapcub.explain_image`` is ``shapcub.image.explain`` and
# ``shapcub.explain_text`` is ``shapcub.language.explain``. They are resolved on attribute access, so that
# ``import shapcub`` imports neither module (nor scikit-image, pillow, matplotlib, torch or transformers).
_LAZY_EXPORTS = {"explain_image": ("image", "explain"), "explain_text": ("language", "explain"),
                 "compare_cards": ("media_plots", "compare_cards")}
_LAZY_MODULES = ("image", "language", "higher", "media_plots")


def __getattr__(name: str):
    """Lazy exports: the front-end functions and modules are imported on first attribute access."""
    import importlib
    if name in _LAZY_EXPORTS or name in _LAZY_MODULES:
        mod, attr = _LAZY_EXPORTS.get(name, (name, None))
        full = f"{__name__}.{mod}"
        try:
            module = importlib.import_module(full)
        except ModuleNotFoundError as err:
            if err.name != full:
                raise
            raise AttributeError(f"shapcub.{name} is not available: the module {full} is not installed or not "
                                 "built yet") from None
        return module if attr is None else getattr(module, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))

__all__ = [
    "Explainer",
    "explain",
    "explain_game",
    "explain_image",
    "explain_text",
    "compare_cards",
    "plan",
    "load",
    "Explanation",
    "ExplanationSet",
    "Plan",
    "Verdict",
    "ShapcubWarning",
    "ShapcubNote",
    "ShapcubError",
    "BudgetError",
    "ModelError",
    "FeatureNameError",
    "OptionalDependencyError",
    "MissingCoalitionError",
    "designs",
    "games",
    "rules",
    "theory",
    "CubatureResult",
    "hermite",
    "simpson_oa",
    "hybrid",
    "ffd_rd",
    "lower_bound",
    "n_evaluations",
    "error_constant",
    "__version__",
]
