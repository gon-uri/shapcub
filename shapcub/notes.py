"""Printed notes of a figure: what the figure shows, how it was computed, what
is guaranteed, the verdict, the short text, the labels that were shortened and the parts too small to draw.

The default figure is clean: method, guarantee and warning words are not drawn into it. They are composed
here from what the results already carry (the echo lines, `guarantees`, `verdict`, `text()`) and printed
once when the figure is created with `notes=True`; the same text is `fig.notes`. Every note passes the
wording rule (_common.wording_violations). Imports numpy only.
"""
from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from shapcub._common import fmt_sig

if TYPE_CHECKING:
    from shapcub._types import Explanation, ExplanationSet

__all__ = ["NOTES_WIDTH", "NOTES_MAX_LINES", "VIEW_WORDS", "local_notes", "global_notes", "emit", "header_line",
           "game_line", "triple_guarantee"]

NOTES_WIDTH = 100           # columns
NOTES_MAX_LINES = 18        # about: the full labels of shortened labels are never dropped, so they can pass it
_INDENT = "  "

# what each view shows (the first line of its notes); views may pass their own words with shows=
VIEW_WORDS: Mapping[str, str] = {
    # local views
    "plot": "each feature's contribution and its three parts, then the largest pair interactions",
    "bars": "each feature's contribution with its three parts (on its own, + in pairs, + in groups of 3+)",
    "waterfall": "the path from the reference average to the prediction, one step per feature",
    "ledger": "the largest pair interactions: the pair's effect with the other features absent and present, "
              "and the pair index",
    "context": "each feature on its own (others absent) and in full context (others present)",
    # global views
    "summary": "the mean absolute contribution of each feature beside its contribution in every row",
    "importance": "the mean absolute contribution of each feature, its parts and a 95% interval over rows",
    "beeswarm": "the contribution of each feature in every row, one dot per row, coloured by the feature's value",
    "average_waterfall": "the average path from the reference average to the mean prediction",
    "compare": "the contributions of the selected rows side by side",
    "group_difference": "the difference of the mean contributions of two groups of rows, with 95% intervals",
    "interactions": "the mean absolute pair index of every pair, and the top pairs",
    "dependence": "a feature's contribution against its value, coloured by its strongest partner",
    # image and text views (media_plots passes shows= when it needs other words)
    "overlay": "each player's contribution drawn on the input, in the direction colour, opacity by size",
    "links": "the largest pair interactions as links between the players, width by the size of the pair index",
    "arcs": "the largest pair interactions as arcs between the units, width by the size of the pair index",
    "pair": "one pair's four coalitions with the other players absent and present, each as the model saw it, "
            "with its output and the pair's interaction",
    "triple": "one triple's eight coalitions with the other players absent and present, each as the model saw "
              "it, with its output and the triple's interaction",
    "triples": "the largest three-way interactions with the other players absent and present",
}

# guarantee fields drawn by each view, and their names in the notes
_VIEW_FIELDS: Mapping[str, tuple[str, ...]] = {
    "plot": ("values", "alone", "pairs_part", "higher_part", "pair_absent", "pair_index"),
    "bars": ("values", "alone", "pairs_part", "higher_part"),
    "waterfall": ("values",),
    "ledger": ("pair_absent", "pair_index"),
    "context": ("alone", "full_context"),
    "summary": ("values", "alone", "pairs_part", "higher_part"),
    "importance": ("values", "alone", "pairs_part", "higher_part"),
    "beeswarm": ("values",),
    "average_waterfall": ("values",),
    "compare": ("values", "alone", "pairs_part", "higher_part"),
    "group_difference": ("values",),
    "interactions": ("pair_index",),
    "dependence": ("values", "alone", "pair_index"),
    "overlay": ("values",),
    "links": ("pair_index",),
    "arcs": ("pair_index",),
    "pair": ("pair_absent",),
    "triple": (),                       # the triple's own labels: triple_guarantee()
    "triples": (),
}
_FIELD_WORDS: Mapping[str, str] = {
    "values": "contributions", "alone": "on its own", "pairs_part": "+ in pairs",
    "higher_part": "+ in groups of 3+", "pair_absent": "pair effects with others absent and present",
    "pair_index": "pair index", "full_context": "in full context",
}
_KIND_WORDS: Mapping[str, str] = {"alone": "on its own", "pairs": "+ in pairs", "higher": "+ in groups of 3+"}


def _wrap(paragraph: str) -> list[str]:
    # a word longer than a line (a very long full label) is broken, so that no line passes NOTES_WIDTH
    return textwrap.wrap(" ".join(paragraph.split()), NOTES_WIDTH, subsequent_indent=_INDENT,
                         break_long_words=True, break_on_hyphens=False) or [""]


def _echo_fields(echo: str) -> dict[str, str]:
    """The echo's labelled fields ('reference', 'explained', 'method', 'status', ...) joined to one line each."""
    fields: dict[str, str] = {}
    key = None
    for line in echo.splitlines()[1:]:
        head = line[:14].strip()
        if head and line.startswith("  ") and not line.startswith("    "):
            key, _, rest = line.strip().partition(" ")
            fields[key] = rest.strip()
        elif key is not None:
            fields[key] += " " + line.strip()
    return fields


def _method(method: str, guarantees: Mapping[str, str]) -> str:
    """The echo's method field without the values' guarantee label (the Guaranteed line states it)."""
    label = guarantees.get("values")
    return method.replace(f", {label}", "") if label else method


_GAME_CLAUSE = "for the game defined by these players, this removal and this output"


def _guaranteed(guarantees: Mapping[str, str], view: str, media: bool = False) -> str | None:
    groups: dict[str, list[str]] = {}
    for f in _VIEW_FIELDS.get(view, ("values",)):
        label = guarantees.get(f)
        if label:
            groups.setdefault(label, []).append(_FIELD_WORDS[f])
    if not groups:
        return None
    head = f"Guaranteed {_GAME_CLAUSE}: " if media else "Guaranteed: "
    return head + "; ".join(f"{', '.join(names)}: {label}" for label, names in groups.items()) + "."


def game_line(expl: Explanation) -> str | None:
    """The notes' sentence of an image or text explanation that names the players, the removal and the
    output; None for tabular explanations."""
    m = getattr(expl, "media", None)
    if m is None:
        return None
    return (f"Players: {m.players_text()}. Removal: {m.removal_text()}. Output: {m.output}. Every "
            f"guarantee holds {_GAME_CLAUSE}.")


def triple_guarantee(expl: Explanation, triple: Any) -> str:
    """'Guaranteed …: three-way interaction with others absent and present: {label}[; index: {label}].' for
    the notes of a triple figure (a ``Triple`` from expl.triple); names the game when media is set."""
    groups: dict[str, list[str]] = {}
    words = {"absent": "three-way interaction with others absent", "present": "with others present",
             "index": "triple index"}
    for f in ("absent", "present", "index"):
        label = triple.guarantees.get(f)
        if label:
            groups.setdefault(label, []).append(words[f])
    head = f"Guaranteed {_GAME_CLAUSE}: " if getattr(expl, "media", None) is not None else "Guaranteed: "
    return head + "; ".join(f"{', '.join(names)}: {label}" for label, names in groups.items()) + "."


def _shows(view: str, shows: str | None) -> str:
    if shows is not None:
        return shows
    if view not in VIEW_WORDS:
        raise ValueError(f"unknown view {view!r}: pass shows= (the words for what the figure shows)")
    return VIEW_WORDS[view]


def _fold(prefix: str, items: list[str], budget: int) -> list[str]:
    """'prefix item; item; ...' wrapped, folded to `budget` lines with '... and k more'."""
    if not items:
        return []
    budget = max(1, budget)
    for k in range(len(items), 0, -1):
        tail = "" if k == len(items) else f"; and {len(items) - k} more"
        lines = _wrap(prefix + "; ".join(items[:k]) + tail + ".")
        if len(lines) <= budget:
            return lines
    return _wrap(f"{prefix}{len(items)}; the full labels are in to_pandas().")


def _undrawn_items(undrawn: Sequence[tuple]) -> list[str]:
    out = []
    for u in undrawn:
        label, kind = str(u[0]), _KIND_WORDS.get(str(u[1]), str(u[1]))
        out.append(f"{label} {kind}" + (f" {fmt_sig(float(u[2]), 2, signed=True)}" if len(u) > 2 else ""))
    return out


_HINT = "Draw these notes into the figure with annotations=True; notes=False prints nothing."
_SHORT_PREFIX = "Shortened labels, in full: "
_SMALL_PREFIX = "Too small to draw (values in to_pandas()): "


def _compose(shows: str, facts: Sequence[str], text: str, extras: Sequence[str], truncated, undrawn,
             max_lines: int = NOTES_MAX_LINES) -> str:
    """The notes in reading order: what the figure shows, the view's own sentences (`extras`, most
    important first), the facts (reference and method, guarantee labels, verdict), the short text,
    the full form of every shortened label, the parts too small to draw, the closing hint.

    Budget (about `max_lines`): the full labels are never dropped or folded (they are why the notes
    exist; a label shortened in several rows is named once). When the notes are too long the least
    important general sentence goes first: the closing hint, then the view's sentences after the second
    (last first), then the short text, then the first two view sentences; the list of undrawn parts is
    folded to what is left ('; and k more', at least two lines). The first line and the facts stay."""
    full = list(dict.fromkeys(str(f) for _, f in truncated))
    undrawn = list(dict.fromkeys(tuple(u) for u in undrawn))
    first = _wrap(f"{shows}.")
    fact_lines = [ln for p in facts for ln in _wrap(p)]
    labels = _wrap(_SHORT_PREFIX + "; ".join(full) + ".") if full else []
    ex = [_wrap(p) for p in extras if p]
    txt = _wrap(text) if text else []
    hint = _wrap(_HINT)
    small_min = min(2, len(_fold(_SMALL_PREFIX, _undrawn_items(undrawn), 10 ** 6))) if undrawn else 0

    def total() -> int:
        return (len(first) + sum(map(len, ex)) + len(fact_lines) + len(txt) + len(labels) + small_min
                + len(hint))
    if total() > max_lines:
        hint = []
    while len(ex) > 2 and total() > max_lines:
        ex.pop()
    if total() > max_lines:
        txt = []
    while ex and total() > max_lines:
        ex.pop()
    head = first + [ln for e in ex for ln in e] + fact_lines + txt + labels
    small = _fold(_SMALL_PREFIX, _undrawn_items(undrawn), max(2, max_lines - len(head) - len(hint)))
    return "\n".join(head + small + hint)


def header_line(title: str, subtitle: str | None = None) -> str:
    """The notes' line for a title and subtitle that are not drawn (title=False): 'Title (not drawn):
    {title}. {subtitle}.'; the figure's caption in a paper carries them."""
    parts = [str(p).strip().rstrip(".") for p in (title, subtitle) if p and str(p).strip()]
    return "Title (not drawn): " + ". ".join(parts) + "."


def local_notes(expl: Explanation, view: str, *, truncated: Sequence[tuple[str, str]] = (),
                undrawn: Sequence[tuple] = (), shows: str | None = None, extras: Sequence[str] = (),
                title: str | None = None) -> str:
    """Notes of a local figure, about NOTES_MAX_LINES lines of at most NOTES_WIDTH columns.

    Lines: 'shapcub · {view}: what the figure shows' (VIEW_WORDS[view], or `shows`); the view's own
    sentences (`extras`, most important first); the reference and the method with its cost (from the
    echo); the guarantee labels of the parts the view draws; the verdict headline and, when it warns,
    the remedy; the short text (expl.text()); the full form of every label that was shortened
    (`truncated`: (short, full) pairs, as style.fit_row_labels returns them; never dropped); the parts
    too small to draw (`undrawn`: (label, kind) or (label, kind, value) with kind 'alone', 'pairs',
    'higher'; folded to fit); how to draw the notes into the figure. The budget rule is _compose's.
    `title` (header_line, for a figure drawn with title=False) is the first fact: never dropped.
    Every line passes the wording rule.
    """
    f = _echo_fields(expl.__repr__())
    v = expl.verdict
    facts = [title] if title else []
    facts.append(f"Reference: {f.get('reference', expl.reference)}. "
                 f"Computed: {_method(f.get('method', expl.method), expl.guarantees)}.")
    game = game_line(expl)
    if game:
        facts.append(game)
    g = _guaranteed(expl.guarantees, view, media=game is not None)
    if g:
        facts.append(g)
    remedy = getattr(v, "remedy", None) if v.status != "no_warning" else None
    facts.append(v.headline + (f" {remedy}" if remedy else ""))
    words = _shows(view, shows)
    media = getattr(expl, "media", None)
    if media is not None:          # tabular view words reused for an image or text explanation
        noun = media.player_kind or "player"
        words = (words.replace("the reference average", f"the output with {expl.reference}")
                 .replace("features", f"{noun}s").replace("feature", noun))
    return _compose(f"shapcub · {view}: {words}", facts, expl.text(), extras, truncated, undrawn)


def global_notes(es: ExplanationSet, view: str, *, truncated: Sequence[tuple[str, str]] = (),
                 undrawn: Sequence[tuple] = (), shows: str | None = None, extras: Sequence[str] = (),
                 title: str | None = None) -> str:
    """Notes of a global figure, as local_notes, from the set: what the figure shows, the
    view's own sentences, the reference, the rows explained, the method with its cost, the guarantee
    labels, the set verdict's headline, the 80-word text (es.text()), shortened labels and undrawn
    parts; `title` (header_line, title=False) as the first fact."""
    f = _echo_fields(es.__repr__())
    facts = [title] if title else []
    facts.append(f"Reference: {f.get('reference', es.reference)}; explained: {f.get('explained', '')}. "
                 f"Computed: {_method(f.get('method', ''), es.guarantees)}.")
    g = _guaranteed(es.guarantees, view)
    if g:
        facts.append(g)
    facts.append(es.verdict.headline)
    return _compose(f"shapcub · {view}: {_shows(view, shows)}", facts, es.text(), extras, truncated, undrawn)


def emit(fig: Any, text: str, notes: bool = True) -> Any:
    """Attach `text` as fig.notes and, with notes=True, print it once to standard output (a second emit
    on the same figure does not print again). A figure drawn with width= that is taller than a page
    (style.PAGE_HEIGHT_IN) warns once (UserWarning): width= sets only the width. Returns fig."""
    from shapcub import style as _style
    w = _style.given_width()
    h = float(fig.get_figheight()) if w is not None and hasattr(fig, "get_figheight") else 0.0
    if h > _style.PAGE_HEIGHT_IN + 1e-6:
        import warnings
        warnings.warn(f"width={w:g} gives a figure {h:.1f} in tall, taller than a page of text "
                      f"({_style.PAGE_HEIGHT_IN:g} in): width= sets only the width. Fewer rows shorten it: "
                      "max_display= (and top= for the pair rows, where the view has them); compact=True "
                      "(where the view has it) and title=False shorten it too.", UserWarning,
                      stacklevel=4)
    fig.notes = text
    if notes and not getattr(fig, "_shapcub_notes_printed", False):
        print(text)
        fig._shapcub_notes_printed = True
    return fig
