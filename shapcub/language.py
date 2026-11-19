"""Text front end: explain a prediction on a text with words, sentences or spans as players.

An explanation of a text is the explanation of a **game**: the players (the units: words, sentences or
character spans of the text), the removal rule (what an absent unit looks like to the model) and the
output (which number of the model). Every guarantee holds "for the game defined by these players, this
removal and this output", and the echo and every note name the three.

* ``units(text, unit="word", *, tokenizer=None, spans=None, punctuation=False)`` -> :class:`TextUnits`:
  character spans into the ORIGINAL text, display labels (repeated words stay separate players, told
  apart by position), and, with a tokenizer, the alignment of every token to its unit.
* ``explain(model, text, ...)`` (also ``shapcub.explain_text``) -> ``Explanation`` with
  ``expl.media`` set (players, removal, output, a ``render`` function giving the text of any
  coalition as the model saw it; :func:`model_input` gives the exact token ids for token-level removal).
* ``from_transformers(model, tokenizer)`` (sequence classifiers; removal at token-id level) and
  ``from_causal_lm(model, tokenizer, answer=..., template=None, rival=None)`` (generative models; the summed
  log-probability of a fixed answer, teacher forced) are adapters: callables with fixed-size padded
  batches and attention masks, so that an input's score does not depend on the other inputs of its batch.

Removal (``removal=``): ``"mask"`` (every token of an absent unit replaced by the tokenizer's mask token,
or its unknown token when it has none, at token-id level; special tokens are never removed), ``"delete"``
(the unit's characters removed, white space tidied), ``"placeholder"`` (a visible string, "…" by
default, replaces each absent unit). Text outside every unit (punctuation, white space, a prompt
template) is always kept.

Core stays numpy-only: torch and transformers are imported only inside the adapters' calls.
"""
from __future__ import annotations

import copy
import functools
import inspect
import math
import re
import sys
import unicodedata
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from ._common import BudgetError, OptionalDependencyError, ShapcubNote, check_output_name

__all__ = ["TextUnits", "units", "explain", "from_transformers", "from_causal_lm", "TextClassifier",
           "CausalLMScorer", "renderer", "model_input", "UNITS", "REMOVALS", "OUTPUTS", "DEFAULT_PLACEHOLDER"]

UNITS: tuple[str, ...] = ("word", "sentence", "span")
REMOVALS: tuple[str, ...] = ("auto", "mask", "delete", "placeholder")
OUTPUTS: tuple[str, ...] = ("log_odds", "logit", "probability")
DEFAULT_PLACEHOLDER = "…"
_NAME_MAX = 24                      # characters of a word or span name before "…"
_SENTENCE_WORDS = 6                 # words of a sentence shown as its display value


# ================================================================== units
@functools.lru_cache(maxsize=1)
def _patterns() -> tuple[re.Pattern, re.Pattern]:
    """(word regex, scanner regex), built once: word characters are \\w plus every combining mark (category
    M, so 'cafe' + U+0301 and Devanagari vowel signs stay inside their word) plus ZWNJ / ZWJ inside a word;
    variation selectors are left to the symbol scanner (emoji)."""
    marks: list[str] = []
    start = prev = None
    for cp in range(sys.maxunicode + 1):
        if unicodedata.category(chr(cp))[0] == "M" and not (0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF):
            if start is None:
                start = cp
            prev = cp
        elif start is not None:
            marks.append(f"\\U{start:08x}-\\U{prev:08x}" if prev != start else f"\\U{start:08x}")
            start = None
    if start is not None:
        marks.append(f"\\U{start:08x}-\\U{prev:08x}")
    w = "[\\w" + "".join(marks) + "]"
    wc = "[\\w" + "".join(marks) + "\\u200c\\u200d]"
    word = f"{w}{wc}*(?:(?:['’\\-‐‑]|(?<=\\d)[.,:](?=\\d)){w}{wc}*)*"
    scan = re.compile(f"(?P<word>{word})|(?P<space>\\s+)|(?P<other>.)", re.DOTALL)
    return re.compile(word), scan


def _is_ri(ch: str) -> bool:
    return 0x1F1E6 <= ord(ch) <= 0x1F1FF


def _word_spans(text: str, punctuation: bool) -> list[tuple[int, int]]:
    """Words (regex, Unicode), symbol clusters (emoji: one per pictograph with its modifiers, ZWJ sequences
    and flags kept whole) and, with punctuation=True, runs of punctuation marks."""
    _, scan = _patterns()
    out: list[list[int]] = []
    kind_of_last = None                          # "word", "symbol", "punct" or None (white space / other)
    for m in scan.finditer(text):
        a, b = m.span()
        if m.lastgroup == "word":
            out.append([a, b])
            kind_of_last = "word"
            continue
        if m.lastgroup == "space":
            kind_of_last = None
            continue
        ch = text[a]
        cat = unicodedata.category(ch)
        joined = kind_of_last == "symbol" and out and out[-1][1] == a
        if cat[0] == "P":
            if punctuation:
                if kind_of_last == "punct" and out[-1][1] == a:
                    out[-1][1] = b
                else:
                    out.append([a, b])
                kind_of_last = "punct"
            else:
                kind_of_last = None
            continue
        if joined:
            last = text[out[-1][1] - 1]
            ri_pair = _is_ri(ch) and _is_ri(last) and (out[-1][1] - out[-1][0]) == 1
            modifier = (cat in ("Mn", "Me", "Cf") or 0x1F3FB <= ord(ch) <= 0x1F3FF
                        or 0xE0020 <= ord(ch) <= 0xE007F)
            if last == "‍" or ri_pair or modifier:
                out[-1][1] = b
                continue
        if cat[0] == "S" or cat in ("Co", "Cn") or (cat == "So"):
            out.append([a, b])
            kind_of_last = "symbol"
        else:                                    # a lone format or control character: no unit
            kind_of_last = None
    return [(a, b) for a, b in out]


# Abbreviations after which "." does not end a sentence, by how they are told apart from ordinary words
# ("The cat sat. The dog ran." must split; "Sat. 5 May" must not):
_ABBR_ANY = frozenset("vs etc cf approx e.g i.e a.m p.m u.s u.k ph.d p.s".split())        # in any case
_ABBR_TITLE = frozenset("""
mr mrs ms dr prof sr jr st mt ft gen gov sen rep rev capt col lt sgt inc ltd co corp bros dept univ assn
ave blvd rd""".split())                   # with a capital only ("Dr. Smith", "St. Louis"; "the main st. The" splits)
_ABBR_DATE = frozenset("jan feb mar apr jun jul aug sep sept oct nov dec mon tue wed thu fri sat sun".split())
# ^ with a capital and a number next ("Jan. 5", "Sat. 3 May"; "I saw Jan. She" and "We saw the Sun. It" split)
_ABBR_NUMBER = frozenset("no nos fig figs eq eqs vol vols ch sec pp art est".split())
# ^ in any case, with a number next ("No. 5", "fig. 3", "Eq. (2)", "est. 1990"; "she said no. We" splits); a
# number is also a lettered or roman one ("Fig. S2", "Eq. A.3", "Vol. II"; not a lone letter: "Sec. B" splits)
_NUMBER_NEXT = re.compile(r"\(?(?:\d|[A-Z]\.?\d|[IVXLC]{2,}\b)")
_ABBR_LOWER = frozenset("ed eds".split())  # lower case only ("2nd ed. The"; "We met Ed. He" splits)
_ABBREVIATIONS = _ABBR_ANY | _ABBR_TITLE | _ABBR_DATE | _ABBR_NUMBER | _ABBR_LOWER | {"al"}


def _is_abbreviation(token: str, before: str, after: str) -> bool:
    """Whether ``token`` (the word before a single ".", openers stripped) is an abbreviation, given the text
    ``before`` it and the text ``after`` the "." (white space stripped)."""
    word = token.lower()
    capital = token[:1].isupper()
    number_next = re.match(r"\(?\d", after) is not None
    if word in _ABBR_ANY:
        return True
    if word == "al":                                       # "et al." only ("I met Al. He waved." splits)
        return re.search(r"\bet\s*$", before) is not None
    if word in _ABBR_TITLE:
        return capital
    if word in _ABBR_DATE:
        return capital and number_next
    if word in _ABBR_NUMBER:
        return _NUMBER_NEXT.match(after) is not None
    if word in _ABBR_LOWER:
        return not capital
    return False
_ENDERS = re.compile(r"(?:\.{2,}|…|[.!?।؟]+)[\"'”’»)\]]*(?=\s|$)|[。！？]+[」』”’）]*")
_OPENERS = "\"'“‘«([¿¡"


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """The built-in sentence splitter (see :func:`units`)."""
    cuts: set[int] = set()
    for m in re.finditer(r"\n[ \t]*\n", text):              # blank lines always separate
        cuts.add(m.start())
    for m in _ENDERS.finditer(text):
        a, b = m.span()
        rest = text[b:].lstrip()
        if not rest:
            continue
        nxt = rest[0]
        if text[a] in "。！？":
            cuts.add(b)
            continue
        if nxt.islower():                                 # "e.g. the", "... and then": no boundary
            continue
        if not (nxt.isupper() or nxt.isdigit() or nxt in _OPENERS or (nxt.isalpha() and not nxt.islower())):
            continue
        token = re.search(r"(\S+)$", text[:a])
        if text[a:b].rstrip("\"'”’»)]") == "." and token is not None:
            raw = token.group(1).lstrip(_OPENERS)
            word = raw.lower()
            if _is_abbreviation(raw, text[:token.start(1)], rest) or re.fullmatch(r"[^\W\d_]", word) \
                    or re.fullmatch(r"(?:[^\W\d_]\.)+[^\W\d_]", word):
                continue                                  # "Dr. Smith", "J. Smith", "U.S. Army"
        cuts.add(b)
    out = []
    start = 0
    for c in sorted(cuts) + [len(text)]:
        seg = text[start:c]
        a = start + (len(seg) - len(seg.lstrip()))
        b = start + len(seg.rstrip())
        if b > a:
            out.append((a, b))
        start = c
    return out


def _shorten(s: str, limit: int = _NAME_MAX) -> str:
    s = " ".join(s.split())
    return s if len(s) <= limit else s[:limit - 1].rstrip() + "…"


def _first_words(s: str, k: int = _SENTENCE_WORDS) -> str:
    w = s.split()
    return " ".join(w) if len(w) <= k else " ".join(w[:k]) + " …"


def _names(labels: Sequence[str], unit: str) -> tuple[str, ...]:
    """Distinct display names: sentences 'sentence k'; words and spans their text (shortened), with the
    position '(k)' added to every occurrence of a text that occurs more than once."""
    n = len(labels)
    if unit == "sentence":
        return tuple(f"sentence {i + 1}" for i in range(n))
    base = [_shorten(s) or "(blank)" for s in labels]
    counts: dict[str, int] = {}
    for b in base:
        counts[b] = counts.get(b, 0) + 1
    names = [f"{b} ({i + 1})" if counts[b] > 1 else b for i, b in enumerate(base)]
    if len(set(names)) != n:                              # a text that looks like "the (3)": number all
        names = [f"{b} ({i + 1})" for i, b in enumerate(base)]
    if len(set(names)) != n:
        names = [f"{unit} {i + 1}: {b}" for i, b in enumerate(base)]
    return tuple(names)


@dataclass(frozen=True, eq=False)
class TextUnits:
    """The players of a text: character spans into the original text, labels and names.

    Built by :func:`units`. Repeated words stay separate players: ``labels`` may repeat, ``names``
    are made distinct by position ("the (1)", "the (5)").

    Attributes
    ----------
    text : str
        The original text.
    spans : ndarray of int, shape (n, 2)
        ``[start, stop)`` character offsets of each unit into ``text``, in reading order for words
        and sentences (as given for ``spans=``).
    labels : tuple of str
        The text of each unit (``text[start:stop]``; may repeat).
    names : tuple of str
        Distinct display names ("good", "the (5)", "sentence 2").
    unit : str
        "word", "sentence" or "span".
    params : dict
        How the units were formed (JSON-ready): ``unit``, ``punctuation``, ``tokenizer`` (name or
        None), ``merged`` (units merged because a token straddled them).
    token_ids, token_offsets, token_unit : ndarray or None
        With a tokenizer: the token ids of the whole text (special tokens included, shape (L,)),
        their character offsets (L, 2) and the unit of each token (L,), -1 for tokens that belong to
        no unit (special tokens, punctuation, white space), which are never removed. None without a
        tokenizer.

    Examples
    --------
    >>> from shapcub import language
    >>> u = language.units("The film was not good, but the acting was great.")
    >>> len(u), u.names[:5], u.names[-1]
    (10, ('The', 'film', 'was (3)', 'not', 'good'), 'great')
    >>> u.spans[4].tolist(), u.text[17:21]
    ([17, 21], 'good')
    """

    text: str
    spans: np.ndarray
    labels: tuple[str, ...]
    names: tuple[str, ...]
    unit: str
    params: dict[str, Any] = field(default_factory=dict)
    token_ids: np.ndarray | None = None
    token_offsets: np.ndarray | None = None
    token_unit: np.ndarray | None = None

    @property
    def n(self) -> int:
        """Number of units (int)."""
        return len(self.labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __repr__(self) -> str:
        shown = ", ".join(repr(s) for s in self.names[:8]) + (", …" if self.n > 8 else "")
        tok = f", tokenizer {self.params.get('tokenizer')!r}" if self.token_ids is not None else ""
        return f"TextUnits({self.n} {self.unit}{'' if self.n == 1 else 's'}{tok}: {shown})"


def _make_units(text: str, spans: Sequence[tuple[int, int]], unit: str, params: dict,
                names: tuple[str, ...] | None = None, **tokens: Any) -> TextUnits:
    arr = np.asarray(spans, dtype=np.int64).reshape(-1, 2)
    arr.flags.writeable = False
    labels = tuple(text[a:b] for a, b in arr)
    return TextUnits(text=text, spans=arr, labels=labels, names=_names(labels, unit) if names is None else names,
                     unit=unit, params=dict(params), **tokens)


def _check_unit_names(names: Any, n: int, unit: str) -> tuple[str, ...]:
    """User-given unit names: n distinct, non-empty one-line strs (white space collapsed)."""
    if isinstance(names, str) or not isinstance(names, (list, tuple, np.ndarray)):
        raise TypeError("names must be a sequence of str, one per unit, e.g. ('weather', 'sister', ...)")
    out = []
    for k, s in enumerate(list(names)):
        if not isinstance(s, str):
            raise TypeError(f"names[{k}] is {type(s).__name__}; every name must be a str")
        t = " ".join(s.split())
        if not t:
            raise ValueError(f"names[{k}] is empty: every {unit} needs a name")
        out.append(t)
    if len(out) != n:
        raise ValueError(f"names has {len(out)} names for {_plural(n, unit)}; give one name per {unit} "
                         f"(the {unit}s found: units(text, unit={unit!r}).labels)")
    seen: dict[str, int] = {}
    for k, t in enumerate(out):
        if t in seen:
            raise ValueError(f"names[{seen[t]}] and names[{k}] are both {t!r}: the names must be distinct")
        seen[t] = k
    return tuple(out)


def units(text: str, unit: str = "word", *, tokenizer: Any = None, spans: Sequence[tuple[int, int]] | None = None,
          punctuation: bool = False, names: Sequence[str] | None = None) -> TextUnits:
    """Split a text into units (the players): words, sentences, or spans given by the user.

    Words: runs of Unicode word characters (letters, digits, underscore and combining marks), joined
    across an apostrophe or a hyphen ("don't", "well-known") and across a point or comma between
    digits ("3.14", "1,000"). Each emoji or other symbol (with its modifiers, ZWJ sequences and
    flags kept whole) is a unit of its own. Punctuation is attached to no unit and always kept; with
    ``punctuation=True`` each run of punctuation marks ("...", "!?") is a unit too. Scripts written
    without spaces (Chinese, Japanese, Thai) give one word per run of letters: pass ``spans=``.

    Sentences: a built-in splitter. A sentence ends at ".", "!", "?", "…", "..." (or "।", "؟"),
    followed by closing quotes or brackets, then white space and a sentence start (an upper-case
    letter, a digit, an opening quote or bracket, a letter without case), or at "。", "！", "？"; a
    blank line always ends one. It does not split after the abbreviations of a built-in
    list, after single initials ("J. Smith") or dotted acronyms ("U.S."), inside decimals ("3.14"),
    or before a lower-case word ("... and then"). Abbreviations that are also ordinary words count
    only in their own form: titles and name parts with a capital ("Dr. Smith", "St. Louis", "Gen.
    Grant", "Inc."), weekdays and months with a capital and a number next ("Jan. 5", "Sat. 3 May"),
    "No.", "Fig.", "Vol.", "Art.", "Eq.", "est." in any case with a number next ("fig. 3", also
    "Fig. S2", "Eq. A.3", "Vol. II"; a lone letter as in "Sec. B" is not one), "ed." in
    lower case, "al." after "et"; "e.g.", "i.e.", "etc.", "vs.", "cf.", "a.m." always. So "The cat
    sat. The dog ran.", "She said no. We left." and "I met Ed. He waved." are two sentences each.
    Still ambiguous: such a word ending a sentence before a number ("The answer was no. 5 people
    came." is one sentence), a title or street word that does end one ("along Oak Dr. The house"
    is one), "etc." or "a.m." ending a sentence (not split). It does NOT handle:
    abbreviations outside its list followed by a capitalised word ("esp. Five" is split), sentences
    that start in lower case or end without punctuation (a single line break does not split),
    quotations that contain several sentences (split inside the quote), dotted acronyms that really
    end a sentence ("in the U.S. The" is not split), or languages whose sentences end otherwise. For
    such texts pass ``spans=``.

    Spans: ``spans=[(start, stop), ...]`` character ranges of the text, non-empty and not
    overlapping; text outside every span is always kept. ``unit`` is then "span".

    With a ``tokenizer`` (a Hugging Face fast tokenizer: it must return offsets) the units are
    aligned to its tokens: each unit takes every token that overlaps it (word pieces "un ##believ
    ##able" stay one unit), its span grows to the tokens' characters, and units that share a token
    are merged into one (they could not be removed apart at token level). Special tokens and tokens
    outside every unit belong to no unit and are never removed. The alignment is stored in
    ``token_ids``, ``token_offsets`` and ``token_unit``.

    Parameters
    ----------
    text : str
        The text (at least one unit).
    unit : {"word", "sentence", "span"}, default "word"
        The unit; "span" needs ``spans=`` (which also implies it).
    tokenizer : tokenizer or None, default None
        A Hugging Face fast tokenizer to align the units to.
    spans : sequence of (int, int) or None, default None
        User-given character ranges ``[start, stop)``.
    punctuation : bool, default False
        Words only: make each run of punctuation marks a unit.
    names : sequence of str or None, default None
        Your own distinct names for the units, one per unit in reading order (for example
        ``("weather", "sister", "library")`` for three sentences). They are the player names
        everywhere (tables, figures, ``expl.triple("sister", ...)``); each unit's text stays in
        ``labels`` and the figures still show it. None names words and spans by their text and
        sentences "sentence k". Recorded as ``params["named"] = True``. With a tokenizer that
        merges units the names no longer fit and an error is raised.

    Returns
    -------
    TextUnits

    Raises
    ------
    TypeError
        ``text`` is not a str, or the tokenizer gives no offsets (a slow tokenizer).
    ValueError
        Unknown ``unit``, a text with no unit (empty, white space or punctuation only), bad spans;
        ``names`` not one distinct non-empty name per unit.

    Notes
    -----
    Cost: no model call; splitting and aligning to a tokenizer are string operations. The units
    define the players of the game, so every guarantee of an explanation holds for these units.

    Examples
    --------
    >>> from shapcub import language
    >>> language.units("Dr. Smith arrived at 3.30 p.m. on Monday. It rained... Then it stopped!",
    ...                unit="sentence").labels
    ('Dr. Smith arrived at 3.30 p.m. on Monday.', 'It rained...', 'Then it stopped!')
    >>> u = language.units("I love it 😀 !!", punctuation=True)
    >>> u.labels
    ('I', 'love', 'it', '😀', '!!')
    >>> language.units("not bad at all", spans=[(0, 7), (8, 14)]).names
    ('not bad', 'at all')
    >>> u = language.units("The cat sat. The dog ran.", unit="sentence", names=("cat", "dog"))
    >>> u.names, u.labels
    (('cat', 'dog'), ('The cat sat.', 'The dog ran.'))
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    if not isinstance(punctuation, (bool, np.bool_)):
        raise TypeError("punctuation must be True or False")
    if spans is not None:
        if unit not in ("word", "span"):
            raise ValueError(f"spans= gives the units; unit={unit!r} cannot be combined with it")
        unit = "span"
        try:
            arr = np.asarray([(int(a), int(b)) for a, b in spans], dtype=np.int64).reshape(-1, 2)
        except (TypeError, ValueError):
            raise TypeError("spans must be a sequence of (start, stop) pairs of ints") from None
        if len(arr) == 0:
            raise ValueError("spans is empty: give at least one (start, stop) range")
        for k, (a, b) in enumerate(arr):
            if not 0 <= a < b <= len(text):
                raise ValueError(f"span {k + 1} ({a}, {b}) is not accepted: each span needs "
                                 f"0 <= start < stop <= len(text) = {len(text)}")
        order = np.argsort(arr[:, 0], kind="stable")
        s = arr[order]
        if np.any(s[1:, 0] < s[:-1, 1]):
            raise ValueError("spans overlap: each character may belong to at most one unit")
        found = [tuple(r) for r in arr.tolist()]
        params = {"unit": "span", "punctuation": False}
    elif unit == "word":
        found = _word_spans(text, bool(punctuation))
        params = {"unit": "word", "punctuation": bool(punctuation)}
    elif unit == "sentence":
        found = _sentence_spans(text)
        params = {"unit": "sentence", "punctuation": False, "splitter": "built-in"}
    elif unit == "span":
        raise ValueError("unit='span' needs spans=[(start, stop), ...]")
    else:
        raise ValueError(f"unit={unit!r} is not accepted: use 'word', 'sentence', or spans=[...]")
    if not found:
        if not text.strip():
            raise ValueError("the text is empty (or only white space): there is nothing to explain")
        raise ValueError(f"the text has no {unit}s (only punctuation): pass punctuation=True to make punctuation "
                         "marks players, or spans=[(start, stop), ...]")
    params.update(tokenizer=None, merged=0)
    given = None
    if names is not None:
        given = _check_unit_names(names, len(found), unit)
        params["named"] = True
    u = _make_units(text, found, unit, params, names=given)
    return u if tokenizer is None else _align(u, tokenizer)


def _tokenizer_name(tokenizer: Any) -> str:
    return str(getattr(tokenizer, "name_or_path", "") or type(tokenizer).__name__)


def _encode(tokenizer: Any, text: str, *, special: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ids (L,), offsets (L, 2), special mask (L,) of a text, never truncated."""
    try:
        enc = tokenizer(text, add_special_tokens=special, return_offsets_mapping=True,
                        return_special_tokens_mask=True, truncation=False)
    except NotImplementedError:
        raise TypeError("the tokenizer gives no character offsets (a 'slow' tokenizer): load the fast one, "
                        "e.g. AutoTokenizer.from_pretrained(name, use_fast=True)") from None
    if "offset_mapping" not in enc:
        raise TypeError("the tokenizer gives no character offsets: a Hugging Face fast tokenizer is needed")
    ids = np.asarray(enc["input_ids"], dtype=np.int64).reshape(-1)
    off = np.asarray(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
    sp = np.asarray(enc.get("special_tokens_mask", np.zeros(len(ids))), dtype=bool).reshape(-1)
    specials = set(getattr(tokenizer, "all_special_ids", []) or [])
    sp = sp | np.isin(ids, list(specials)) if specials else sp
    return ids, off, sp


def _align(u: TextUnits, tokenizer: Any) -> TextUnits:
    """The units aligned to a tokenizer's tokens (see :func:`units`)."""
    text = u.text
    ids, off, special = _encode(tokenizer, text)
    n = u.n
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    starts, stops = u.spans[:, 0], u.spans[:, 1]
    tok_hits: list[list[int]] = []
    tok_range: list[tuple[int, int]] = []
    for t, (a, b) in enumerate(off):
        a, b = int(a), int(b)
        while a < b and text[a].isspace():                # byte-level BPE offsets may hold the space
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        tok_range.append((a, b))
        if special[t] or b <= a:
            tok_hits.append([])
            continue
        hits = np.nonzero((starts < b) & (stops > a))[0].tolist()
        tok_hits.append(hits)
        for h in hits[1:]:
            parent[find(h)] = find(hits[0])
    roots = sorted({find(i) for i in range(n)}, key=lambda r: min(starts[i] for i in range(n) if find(i) == r))
    new_index = {r: k for k, r in enumerate(roots)}
    m = len(roots)
    lo = np.full(m, np.iinfo(np.int64).max, dtype=np.int64)
    hi = np.full(m, -1, dtype=np.int64)
    for i in range(n):
        k = new_index[find(i)]
        lo[k], hi[k] = min(lo[k], starts[i]), max(hi[k], stops[i])
    token_unit = np.full(len(ids), -1, dtype=np.int64)
    for t, hits in enumerate(tok_hits):
        if hits:
            k = new_index[find(hits[0])]
            token_unit[t] = k
            a, b = tok_range[t]
            lo[k], hi[k] = min(lo[k], a), max(hi[k], b)
    spans = np.stack([lo, hi], axis=1) if m else np.zeros((0, 2), dtype=np.int64)
    params = dict(u.params, tokenizer=_tokenizer_name(tokenizer), merged=int(n - m))
    names = None
    if u.params.get("named"):                              # the user's names, kept when no unit was merged
        if m != n:
            raise ValueError(f"the tokenizer {_tokenizer_name(tokenizer)!r} merges {n - m} of the named units (a token "
                             "straddles two of them), so the names no longer fit one per unit: give spans= that "
                             "follow the tokens, or fewer names")
        names = tuple(u.names)
    elif m == n and tuple(u.names) != _names(u.labels, u.unit):    # names set by dataclasses.replace: kept
        names = tuple(u.names)
    ids.flags.writeable = off.flags.writeable = token_unit.flags.writeable = False
    return _make_units(text, spans, u.unit, params, names=names, token_ids=ids, token_offsets=off,
                       token_unit=token_unit)


# ================================================================== rendering (removal at string level)
_CLOSING = set(",.;:!?)]}…%»”’、。，！？：；）")
_OPENING = set("([{«“‘¿¡")


def _join(left: str, right: str) -> str:
    """Join two kept pieces across a deleted unit, tidying white space."""
    if not right:
        return left
    if not left.strip():
        return left + right.lstrip(" \t")
    lw = len(left) - len(left.rstrip())
    rw = len(right) - len(right.lstrip())
    if lw and rw:
        lws, rws = left[len(left) - lw:], right[:rw]
        keep = rws if rws.count("\n") > lws.count("\n") else lws
        return left[:len(left) - lw] + keep + right[rw:]
    if lw and right[0] in _CLOSING and "\n" not in left[len(left) - lw:]:
        return left[:len(left) - lw] + right
    if rw and left[-1] in _OPENING and "\n" not in right[:rw]:
        return left + right[rw:]
    return left + right


def _render_delete(text: str, spans: np.ndarray, keep: np.ndarray) -> str:
    """The text with absent units deleted and white space tidied (the full coalition gives ``text``)."""
    order = np.argsort(spans[:, 0], kind="stable")
    out, pos, cut = "", 0, False
    for i in order:
        a, b = int(spans[i, 0]), int(spans[i, 1])
        for piece in (text[pos:a], text[a:b] if keep[i] else None):
            if piece is None:
                cut = True
            elif piece:
                out = _join(out, piece) if cut else out + piece
                cut = False
        pos = b
    tail = text[pos:]
    if tail:
        out = _join(out, tail) if cut else out + tail
    elif cut:
        out = out.rstrip(" \t")
    return out


def _render_placeholder(text: str, spans: np.ndarray, keep: np.ndarray, placeholder: str) -> str:
    """The text with each absent unit replaced by ``placeholder``."""
    order = np.argsort(spans[:, 0], kind="stable")
    parts, pos = [], 0
    for i in order:
        a, b = int(spans[i, 0]), int(spans[i, 1])
        parts.append(text[pos:a])
        parts.append(text[a:b] if keep[i] else placeholder)
        pos = b
    parts.append(text[pos:])
    return "".join(parts)


def _mask_ids(token_ids: np.ndarray, token_unit: np.ndarray, keep: np.ndarray, mask_id: int) -> np.ndarray:
    """Token ids with every token of an absent unit replaced by ``mask_id`` (special tokens kept)."""
    ids = np.array(token_ids, dtype=np.int64, copy=True)
    owned = token_unit >= 0
    absent = np.zeros(len(ids), dtype=bool)
    absent[owned] = ~keep[token_unit[owned]]
    ids[absent] = mask_id
    return ids


def _render_mask_string(text: str, offsets: np.ndarray, token_unit: np.ndarray, keep: np.ndarray,
                        token: str) -> str:
    """The text with the characters of every token of an absent unit replaced by the mask token's text
    (a display of the token ids the model receives; tokens sharing characters give one run of masks)."""
    absent = [(int(offsets[t, 0]), int(offsets[t, 1])) for t in range(len(token_unit))
              if token_unit[t] >= 0 and not keep[token_unit[t]] and offsets[t, 1] > offsets[t, 0]]
    absent.sort()
    parts, pos = [], 0
    k = 0
    while k < len(absent):
        a, b = absent[k]
        count = 1
        while k + count < len(absent) and absent[k + count][0] < b:      # overlapping (byte-level pieces)
            b = max(b, absent[k + count][1])
            count += 1
        while a < b and text[a].isspace():
            a += 1
        parts.append(text[pos:max(a, pos)])
        parts.append(token * count)
        pos = max(pos, b)
        k += count
    parts.append(text[pos:])
    return "".join(parts)


def renderer(media: Any) -> Callable[[np.ndarray], str] | None:
    """The render function of a text explanation's ``media`` (built-in removals; else None).

    ``render(coalition)`` (a bool array (n,)) returns the text as the model saw it: absent units
    deleted (white space tidied), replaced by the placeholder, or, for ``"mask"``, every token of an
    absent unit shown as the mask token's text (the exact ids are :func:`model_input`). It reads
    only the stored fields, so a loaded explanation renders exactly as the live one;
    ``shapcub.persist`` calls it on load. Imports nothing optional.

    Parameters
    ----------
    media : MediaInfo
        ``expl.media`` of a text explanation.

    Returns
    -------
    callable or None
        None for another modality or an unknown removal.

    Raises
    ------
    ValueError
        From the returned function, for a coalition whose length is not the number of units.

    Notes
    -----
    Cost: no model call; rendering is a string operation on the stored fields.

    Examples
    --------
    >>> import numpy as np
    >>> from shapcub import language
    >>> from shapcub._types import MediaInfo
    >>> media = MediaInfo(modality="text", input="not bad, really",
    ...     players=np.array([[0, 3], [4, 7], [9, 15]]), player_labels=("not", "bad", "really"),
    ...     player_kind="word", player_params={}, removal="delete", removal_params={},
    ...     output="score", output_params={})
    >>> language.renderer(media)(np.array([True, False, True]))
    'not, really'
    """
    if getattr(media, "modality", None) != "text":
        return None
    text = media.input
    spans = np.asarray(media.players, dtype=np.int64)
    n = len(spans)

    def as_keep(c: np.ndarray) -> np.ndarray:
        keep = np.asarray(c, dtype=bool).reshape(-1)
        if keep.shape != (n,):
            raise ValueError(f"a coalition of this text has {n} entries, got {keep.shape[0]}")
        return keep

    if media.removal == "delete":
        return lambda c: _render_delete(text, spans, as_keep(c))
    if media.removal == "placeholder":
        ph = str(media.removal_params.get("placeholder", DEFAULT_PLACEHOLDER))
        return lambda c: _render_placeholder(text, spans, as_keep(c), ph)
    if media.removal == "mask" and "token_offsets" in media.arrays and "token_unit" in media.arrays:
        off, tu = media.arrays["token_offsets"], media.arrays["token_unit"]
        tok = str(media.removal_params.get("token", "[MASK]"))
        return lambda c: _render_mask_string(text, off, tu, as_keep(c), tok)
    return None


def model_input(expl: Any, coalition: Any) -> str | np.ndarray | dict[str, str]:
    """What the model received for a coalition: token ids for ``removal="mask"``, else the string.

    For ``"mask"`` the int64 ids (special tokens included) with every token of an absent unit
    replaced by the mask (or unknown) token id. For ``"delete"`` and ``"placeholder"`` the rendered
    text, with a causal language model the full prompt (the template filled; the answer's tokens
    follow it). For a causal language model with a rival reply (``from_causal_lm(...,
    rival=...)``) a dict ``{"answer": prompt + answer, "rival": prompt + rival}``: the two texts
    the model was teacher forced on (each reply's tokens are those of the reply tokenized alone).

    Parameters
    ----------
    expl : Explanation or MediaInfo
        A text explanation (or its ``media``).
    coalition : array of bool (n,), or sequence of player names or positions
        The players present.

    Returns
    -------
    str, ndarray of int64, or dict of str to str

    Raises
    ------
    ValueError
        Not a text explanation, or a removal this function cannot rebuild.

    Notes
    -----
    Cost: no model call; the input is rebuilt from the stored fields (``media``).

    Examples
    --------
    >>> import numpy as np, shapcub
    >>> def score(texts):
    ...     w = [t.split() for t in texts]
    ...     return np.array([1.0 * ("good" in x) - 2.0 * ("not" in x and "good" in x) for x in w])
    >>> expl = shapcub.explain_text(score, "not good at all", removal="delete")
    >>> shapcub.language.model_input(expl, ["good", "all"])
    'good all'
    """
    media = getattr(expl, "media", expl)
    if getattr(media, "modality", None) != "text":
        raise ValueError("model_input needs a text explanation (expl.media.modality == 'text')")
    n = media.n_players
    keep = _coalition(coalition, n, getattr(expl, "feature_names", None))
    if media.removal == "mask":
        ids = media.arrays.get("token_ids")
        if ids is None:
            raise ValueError("this explanation stores no token ids")
        return _mask_ids(ids, media.arrays["token_unit"], keep, int(media.removal_params["token_id"]))
    render = media.render or renderer(media)
    if render is None:
        raise ValueError(f"removal {media.removal!r} cannot be rendered again")
    s = render(keep)
    template = media.output_params.get("template")
    prompt = _fill(template, s) if isinstance(template, str) else s
    rival = media.output_params.get("rival")
    if isinstance(rival, str):
        return {"answer": prompt + str(media.output_params.get("answer", "")), "rival": prompt + rival}
    return prompt


def _coalition(c: Any, n: int, names: Sequence[str] | None) -> np.ndarray:
    a = np.asarray(c) if not isinstance(c, (list, tuple)) else None
    if a is not None and a.dtype == bool:
        if a.shape != (n,):
            raise ValueError(f"a coalition has {n} entries, got shape {a.shape}")
        return a
    keep = np.zeros(n, dtype=bool)
    for p in (c if a is None else a.tolist()):
        if isinstance(p, str):
            if names is None or p not in names:
                raise ValueError(f"unknown player {p!r}")
            keep[list(names).index(p)] = True
        else:
            if not 0 <= int(p) < n:
                raise ValueError(f"player {p} is out of range 0..{n - 1}")
            keep[int(p)] = True
    return keep


def _fill(template: str | None, text: str) -> str:
    return text if template is None else template.replace("{text}", text)


# ================================================================== adapters (torch / transformers, lazy)
def _torch():
    try:
        import torch
    except ImportError as exc:
        raise OptionalDependencyError("torch is needed for this adapter; pip install torch transformers") from exc
    return torch


def _device_of(model: Any):
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError, TypeError):
        return None


def _model_name(model: Any) -> str:
    cfg = getattr(model, "config", None)
    name = getattr(cfg, "_name_or_path", "") or getattr(cfg, "name_or_path", "")
    return str(name) if name else type(model).__name__


def _max_positions(model: Any, tokenizer: Any) -> int | None:
    limits = []
    cfg = getattr(model, "config", None)
    for key in ("max_position_embeddings", "n_positions"):
        v = getattr(cfg, key, None)
        if isinstance(v, int) and v > 0:
            limits.append(v)
            break
    v = getattr(tokenizer, "model_max_length", None)
    if isinstance(v, int) and 0 < v < 1_000_000:
        limits.append(v)
    return min(limits) if limits else None


def _too_long(L: int, limit: int, what: str) -> ValueError:
    return ValueError(f"{what} is {L} tokens long and the model reads at most {limit}: it would be truncated, "
                      "which shapcub never does silently. Explain a shorter text (at most "
                      f"{limit} tokens with the special tokens), for example one paragraph at a time; sentence "
                      "units or spans do not shorten it, since the whole text is always one of the inputs")


def _as_float(t: Any) -> np.ndarray:
    """Scores as numpy: float16 kept (the checks then use the 16-bit rounding level), bfloat16 and
    other types as float32."""
    torch = _torch()
    if t.dtype not in (torch.float32, torch.float64, torch.float16):
        t = t.float()
    return t.detach().cpu().numpy()


class TextClassifier:
    """A transformers sequence classifier as a scorer: texts or token ids -> logits (m, K).

    Built by :func:`from_transformers`. ``__call__(texts)`` tokenizes each text (never truncated: a
    text longer than ``max_length`` tokens raises) and ``score_ids(batch)`` takes token ids directly
    (the token-level removal ``"mask"``). Every batch is padded on the right to ``pad_to`` tokens (the
    longest input of the batch when ``pad_to`` is None) with an attention mask, so that padding
    cannot change a score; ``explain`` fixes ``pad_to`` once per explanation, so every input is scored
    with the same shape. The model is put in evaluation mode and run without gradients.

    Attributes
    ----------
    model, tokenizer
        The model and its (fast) tokenizer.
    name : str
        The model's name for the echo.
    class_names : tuple of str or None
        From ``model.config.id2label``.
    mask_token, mask_token_id : str, int
        The mask token, or the unknown token when the tokenizer has no mask token.
    max_length : int or None
        The longest input the model reads (from its config and the tokenizer).
    pad_to : int or None
        Fixed padded length, or None.
    """

    kind = "classifier"

    def __init__(self, model: Any, tokenizer: Any, *, max_length: int | None = None) -> None:
        if not callable(model):
            raise TypeError("model must be a transformers model (callable)")
        if tokenizer is None or not callable(tokenizer):
            raise TypeError("tokenizer must be the model's Hugging Face tokenizer")
        self.model, self.tokenizer = model, tokenizer
        if hasattr(model, "eval"):
            model.eval()
        self.name = _model_name(model)
        cfg = getattr(model, "config", None)
        id2label = getattr(cfg, "id2label", None)
        self.class_names = (tuple(str(id2label[k]) for k in sorted(id2label)) if isinstance(id2label, dict)
                            and id2label else None)
        mask_id = getattr(tokenizer, "mask_token_id", None)
        if mask_id is not None:
            self.mask_token, self.mask_token_id = str(tokenizer.mask_token), int(mask_id)
        elif getattr(tokenizer, "unk_token_id", None) is not None:
            self.mask_token, self.mask_token_id = str(tokenizer.unk_token), int(tokenizer.unk_token_id)
        else:
            self.mask_token, self.mask_token_id = None, None
        self.max_length = int(max_length) if max_length is not None else _max_positions(model, tokenizer)
        pad = getattr(tokenizer, "pad_token_id", None)
        self.pad_id = int(pad) if pad is not None else 0
        self.pad_to: int | None = None
        names = getattr(tokenizer, "model_input_names", None) or ["input_ids", "attention_mask"]
        self._token_types = "token_type_ids" in names

    def with_padding(self, pad_to: int | None) -> "TextClassifier":
        """A copy that pads every batch to ``pad_to`` tokens."""
        out = copy.copy(self)
        out.pad_to = None if pad_to is None else int(pad_to)
        return out

    def encode(self, text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Token ids, offsets and special-token mask of ``text`` (never truncated; too long raises)."""
        ids, off, sp = _encode(self.tokenizer, text)
        if self.max_length is not None and len(ids) > self.max_length:
            raise _too_long(len(ids), self.max_length, "the text")
        return ids, off, sp

    def score_ids(self, batch: Any) -> np.ndarray:
        """Logits (m, K) of token-id sequences (an int array (m, L) or a list of int arrays)."""
        torch = _torch()
        seqs = [np.asarray(s, dtype=np.int64).reshape(-1) for s in batch]
        m = len(seqs)
        longest = max((len(s) for s in seqs), default=0)
        P = self.pad_to if self.pad_to is not None else longest
        if longest > P:
            raise ValueError(f"an input has {longest} tokens, more than the fixed padded length {P}")
        if self.max_length is not None and longest > self.max_length:
            raise _too_long(longest, self.max_length, "an input")
        ids = np.full((m, P), self.pad_id, dtype=np.int64)
        att = np.zeros((m, P), dtype=np.int64)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = s
            att[r, :len(s)] = 1
        dev = _device_of(self.model)
        kw = {"input_ids": torch.as_tensor(ids, device=dev), "attention_mask": torch.as_tensor(att, device=dev)}
        if self._token_types:
            kw["token_type_ids"] = torch.zeros_like(kw["input_ids"])
        with torch.inference_mode():
            out = self.model(**kw)
        logits = getattr(out, "logits", out[0] if isinstance(out, (tuple, list)) else out)
        return _as_float(logits)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        """Logits (m, K) of texts (each tokenized with special tokens, never truncated)."""
        if isinstance(texts, str):
            raise TypeError("pass a list of texts, not one str")
        return self.score_ids([self.encode(t)[0] for t in texts])

    def __repr__(self) -> str:
        return f"TextClassifier({self.name!r}, mask token {self.mask_token!r})"


class CausalLMScorer:
    """A causal language model as a scorer: texts -> log-probability of a fixed answer (m,).

    Built by :func:`from_causal_lm`. For each text the prompt is ``template`` with ``{text}`` replaced
    (the text itself without a template); its tokens (the tokenizer's special tokens, plus the BOS
    token in front when the tokenizer has one and does not add it) are followed by the answer's tokens
    (tokenized once, alone, without special tokens), and the score is the sum (or mean, ``reduce``) over
    the answer's tokens of ``log p(token | everything before it)``: teacher forcing, one forward pass per
    input. With ``rival`` the score is ``log p(answer) - log p(rival)``, both summed over their tokens
    and teacher forced after the same prompt (two forward passes per input). Batches are padded on the
    LEFT to ``pad_to`` tokens with an attention mask and position ids counted from the first real
    token, so that padding cannot change a score. Only the positions that predict the answer's tokens
    are turned into vocabulary scores when the model's ``forward`` takes ``logits_to_keep`` (or
    ``num_logits_to_keep``); otherwise every position is, and the needed ones are read. They are
    moved to the CPU before the float64 log-softmax (Apple MPS has no float64). Nothing is truncated:
    a prompt plus answer longer than ``max_length`` raises.

    Attributes
    ----------
    model, tokenizer
    name : str
    answer : str
        The fixed answer.
    answer_ids : ndarray of int64
        Its tokens.
    rival : str or None
        The rival answer, or None.
    rival_ids : ndarray of int64 or None
        Its tokens.
    template : str or None
        The prompt template, with ``{text}``.
    reduce : {"sum", "mean"}
    max_length, pad_to : int or None
    """

    kind = "causal_lm"

    def __init__(self, model: Any, tokenizer: Any, *, answer: str, template: str | None = None,
                 reduce: str = "sum", max_length: int | None = None, rival: str | None = None) -> None:
        if not callable(model):
            raise TypeError("model must be a transformers causal language model (callable)")
        if tokenizer is None or not callable(tokenizer):
            raise TypeError("tokenizer must be the model's Hugging Face tokenizer")
        if not isinstance(answer, str) or not answer:
            raise ValueError("answer must be a non-empty str: the fixed answer whose log-probability is explained")
        if rival is not None and (not isinstance(rival, str) or not rival):
            raise ValueError("rival must be a non-empty str (the answer to compare with) or None")
        if template is not None and (not isinstance(template, str) or "{text}" not in template):
            raise ValueError("template must be a str containing '{text}', e.g. 'Review: {text}\\nSentiment:'")
        if reduce not in ("sum", "mean"):
            raise ValueError(f"reduce={reduce!r} is not accepted: 'sum' or 'mean'")
        if rival is not None and reduce != "sum":
            raise ValueError("rival= gives log p(answer) - log p(rival), each summed over its tokens; it needs "
                             "reduce='sum' (a difference of means is not a log-odds)")
        self.model, self.tokenizer = model, tokenizer
        if hasattr(model, "eval"):
            model.eval()
        self.name = _model_name(model)
        self.answer, self.template, self.reduce = answer, template, reduce
        self.answer_ids = self._tokens(answer, "answer")
        self.rival = rival
        self.rival_ids = None if rival is None else self._tokens(rival, "rival")
        if self.rival_ids is not None and np.array_equal(self.rival_ids, self.answer_ids):
            raise ValueError(f"the answer {answer!r} and the rival {rival!r} have the same tokens: the score would be "
                             "0 for every input")
        self.max_length = int(max_length) if max_length is not None else _max_positions(model, tokenizer)
        pad = getattr(tokenizer, "pad_token_id", None)
        if pad is None:
            pad = getattr(tokenizer, "eos_token_id", None)
        self.pad_id = int(pad) if pad is not None else 0
        self.pad_to: int | None = None
        self.bos_id = getattr(tokenizer, "bos_token_id", None)
        try:
            params = inspect.signature(model.forward).parameters
        except (AttributeError, TypeError, ValueError):
            params = {}
        self._positions = "position_ids" in params
        # the model's own way to build the vocabulary scores of the last positions only (None: all positions)
        self._keep_arg = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in params), None)

    def _tokens(self, s: str, what: str) -> np.ndarray:
        ids = np.asarray(self.tokenizer(s, add_special_tokens=False)["input_ids"], dtype=np.int64).reshape(-1)
        if len(ids) == 0:
            raise ValueError(f"the {what} {s!r} has no tokens")
        ids.flags.writeable = False
        return ids

    def with_padding(self, pad_to: int | None) -> "CausalLMScorer":
        """A copy that pads every batch to ``pad_to`` tokens."""
        out = copy.copy(self)
        out.pad_to = None if pad_to is None else int(pad_to)
        return out

    def prompt(self, text: str) -> str:
        """The prompt for a text: the template filled, or the text itself."""
        return _fill(self.template, text)

    def encode_prompt(self, text: str) -> np.ndarray:
        """Token ids of the prompt for a text (BOS added when the tokenizer has one and does not add it)."""
        p = np.asarray(self.tokenizer(self.prompt(text), add_special_tokens=True)["input_ids"],
                       dtype=np.int64).reshape(-1)
        if self.bos_id is not None and (len(p) == 0 or p[0] != self.bos_id):
            p = np.concatenate([[int(self.bos_id)], p])
        if len(p) == 0:
            raise ValueError("the prompt has no tokens (all units absent, no template, and the tokenizer has no "
                             "BOS token): give a template=, e.g. 'Text: {text}\\nAnswer:'")
        longest = len(p) + max(len(self.answer_ids), 0 if self.rival_ids is None else len(self.rival_ids))
        if self.max_length is not None and longest > self.max_length:
            raise _too_long(longest, self.max_length, "the prompt with the answer")
        return p

    def encode(self, text: str) -> np.ndarray:
        """Token ids of prompt then answer for a text (never truncated; too long raises)."""
        return np.concatenate([self.encode_prompt(text), self.answer_ids])

    def score_ids(self, batch: Any, target: np.ndarray | None = None) -> np.ndarray:
        """Log-probabilities (m,) of the last tokens of token sequences, which must end with ``target``.

        ``target`` is ``answer_ids`` when None (the rival's tokens to score the rival). The sum (or
        mean) over the target's tokens of ``log p(token | everything before it)``.
        """
        torch = _torch()
        tgt = self.answer_ids if target is None else np.asarray(target, dtype=np.int64).reshape(-1)
        seqs = [np.asarray(s, dtype=np.int64).reshape(-1) for s in batch]
        m, A = len(seqs), len(tgt)
        longest = max((len(s) for s in seqs), default=0)
        P = self.pad_to if self.pad_to is not None else longest
        if longest > P:
            raise ValueError(f"an input has {longest} tokens, more than the fixed padded length {P}")
        ids = np.full((m, P), self.pad_id, dtype=np.int64)
        att = np.zeros((m, P), dtype=np.int64)
        for r, s in enumerate(seqs):                       # left padding: the answer ends every row
            if len(s) <= A or not np.array_equal(s[-A:], tgt):
                raise ValueError("every sequence must hold prompt tokens followed by the answer's tokens")
            ids[r, P - len(s):] = s
            att[r, P - len(s):] = 1
        pos = np.clip(np.cumsum(att, axis=1) - 1, 0, None)
        dev = _device_of(self.model)
        kw = {"input_ids": torch.as_tensor(ids, device=dev), "attention_mask": torch.as_tensor(att, device=dev)}
        if self._positions:
            kw["position_ids"] = torch.as_tensor(pos, device=dev)
        if self._keep_arg is not None:                     # positions P-A-1 .. P-1 only (the last A+1)
            kw[self._keep_arg] = A + 1
        with torch.inference_mode():
            out = self.model(**kw)
            logits = getattr(out, "logits", out[0] if isinstance(out, (tuple, list)) else out)
            T = logits.shape[1]                            # P, or A + 1 when the model kept the last ones
            if T < A + 1:
                raise ValueError(f"the model returned scores for {T} positions; {A + 1} are needed")
            low = logits.dtype not in (torch.float64,)
            # to the CPU first, then float64: Apple MPS has no float64
            part = logits[:, T - A - 1:T - 1, :].detach().to("cpu").double()
            lp = torch.log_softmax(part, dim=-1)
            target_t = torch.as_tensor(np.broadcast_to(tgt, (m, A)).copy())
            tok = lp.gather(-1, target_t[..., None])[..., 0].numpy()
        total = np.array([math.fsum(r) for r in tok], dtype=np.float64)
        if self.reduce == "mean":
            total /= A
        return total.astype(np.float32) if low else total

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        """Answer log-probabilities (m,) given each text (in the template); with a rival the difference."""
        if isinstance(texts, str):
            raise TypeError("pass a list of texts, not one str")
        prompts = [self.encode_prompt(t) for t in texts]
        a = self.score_ids([np.concatenate([p, self.answer_ids]) for p in prompts])
        if self.rival_ids is None:
            return a
        r = self.score_ids([np.concatenate([p, self.rival_ids]) for p in prompts], target=self.rival_ids)
        d = np.asarray(a, dtype=np.float64) - np.asarray(r, dtype=np.float64)
        return d.astype(a.dtype)

    def __repr__(self) -> str:
        vs = "" if self.rival is None else f" against {self.rival!r}"
        return f"CausalLMScorer({self.name!r}, answer {self.answer!r}{vs})"


def from_transformers(model: Any, tokenizer: Any, *, max_length: int | None = None) -> TextClassifier:
    """Wrap a transformers sequence classifier (and its fast tokenizer) for :func:`explain`.

    The result scores texts (``adapter(list_of_str) -> logits (m, K)``) and token ids
    (``adapter.score_ids``). With it, ``explain`` removes units at token-id level by default
    (``removal="mask"``): every token of an absent unit is replaced by the tokenizer's mask token
    (the unknown token when it has none); special tokens are never removed and the text is never
    re-tokenized. Inputs are padded to a fixed length with an attention mask, in fixed-size batches;
    nothing is truncated (a longer text raises). torch and transformers are imported only when it
    runs. The model runs on the device it is on (move it first, e.g. ``model.to("mps")``); a model
    in float16 gives float16 scores (the checks then use the 16-bit rounding level).

    Parameters
    ----------
    model : transformers model
        A sequence classifier (``AutoModelForSequenceClassification``); put in evaluation mode.
    tokenizer : transformers tokenizer
        Its fast tokenizer (offsets are needed to align words to tokens).
    max_length : int or None, default None
        The longest input; None reads it from the model's config and the tokenizer.

    Returns
    -------
    TextClassifier

    Raises
    ------
    TypeError
        ``model`` or ``tokenizer`` is not callable.

    Notes
    -----
    Cost: no model call until the adapter runs; each call of the adapter is one forward pass per
    batch of ``batch_size`` padded inputs. The adapter adds no approximation: a guarantee of the
    explanation holds for the game it defines (these units, this removal, this output).

    Examples
    --------
    >>> from shapcub import language
    >>> # model = AutoModelForSequenceClassification.from_pretrained(name)
    >>> # tok = AutoTokenizer.from_pretrained(name)
    >>> # expl = language.explain(language.from_transformers(model, tok), "not a good film")
    >>> language.from_transformers is not None
    True
    """
    return TextClassifier(model, tokenizer, max_length=max_length)


def from_causal_lm(model: Any, tokenizer: Any, *, answer: str, template: str | None = None,
                   reduce: str = "sum", max_length: int | None = None, rival: str | None = None) -> CausalLMScorer:
    """Wrap a causal language model: the output is a fixed answer's log-probability, teacher forced.

    For each text (with ``template``, the template with ``{text}`` replaced by it) the score is
    ``sum over the answer's tokens a_t of log p(a_t | prompt, a_1 .. a_(t-1))`` (``reduce="mean"``
    divides by their number), from one forward pass. With ``rival`` the score is
    ``log p(answer) - log p(rival)``, each teacher forced from the start of the reply after the same
    prompt: the log-odds of the answer against the rival, in which an opening the two replies share
    cancels (" The answer is 2" against " The answer is 3" compares the last tokens). Only the
    positions that predict the reply's tokens are turned into vocabulary scores when the model
    supports it (``logits_to_keep``), with the same scores as the full computation up to
    floating-point rounding. The answer is tokenized once, alone; the prompt's tokens follow the
    tokenizer's rules plus a BOS token in front when the tokenizer has one and does not add it.
    Batches are padded on the left to a fixed length with an attention mask and position ids from
    the first real token, so padding cannot change a score. Nothing is
    truncated. With it, ``explain`` removes units by deletion by default (``"placeholder"`` also
    works; ``"mask"`` does not).

    Parameters
    ----------
    model : transformers model
        A causal LM (``AutoModelForCausalLM``); put in evaluation mode.
    tokenizer : transformers tokenizer
        Its tokenizer.
    answer : str
        The fixed answer (for example the model's own greedy answer, with its leading space).
    template : str or None, default None
        A prompt with ``{text}``, e.g. ``"Review: {text}\\nSentiment:"``; the template is always
        kept.
    reduce : {"sum", "mean"}, default "sum"
        Sum or mean over the answer's tokens.
    max_length : int or None, default None
        The longest input; None reads it from the model's config and the tokenizer.
    rival : str or None, default None
        A second reply (tokenized alone, like ``answer``); the score becomes the log-odds
        ``log p(answer) - log p(rival)`` and the explanation's output words say so ("log-odds of
        the answer 'yes' against 'no'"). Needs ``reduce="sum"``; costs two forward passes per input.

    Returns
    -------
    CausalLMScorer

    Raises
    ------
    ValueError
        Empty answer or rival, a rival with the answer's tokens, a template without ``{text}``,
        unknown ``reduce``, ``reduce="mean"`` with a rival.

    Notes
    -----
    Cost: no model call until the scorer runs; each call is one forward pass per padded batch (the
    answer's tokens are scored by teacher forcing in that pass, not generated), two with a rival.
    The scorer adds no approximation: a guarantee holds for the game defined by the units, the
    removal and this output.

    Examples
    --------
    >>> from shapcub import language
    >>> # lm = AutoModelForCausalLM.from_pretrained(name); tok = AutoTokenizer.from_pretrained(name)
    >>> # scorer = language.from_causal_lm(lm, tok, answer=" positive",
    >>> #                                  template="Review: {text}\\nSentiment:")
    >>> # expl = language.explain(scorer, "The plot was thin but the acting was superb.",
    >>> #                         unit="sentence")
    >>> language.from_causal_lm is not None
    True
    """
    return CausalLMScorer(model, tokenizer, answer=answer, template=template, reduce=reduce, max_length=max_length,
                          rival=rival)


# ================================================================== outputs
def _reduce(output: str, target: int, scores: str) -> Callable[[np.ndarray], np.ndarray]:
    """(m, K) scores -> (m,) values of the target class: log-odds, logit or probability."""
    def fn(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        if s.ndim != 2:
            raise ValueError(f"the model returned shape {s.shape}; expected (m, classes)")
        others = np.delete(s, target, axis=1)
        if scores == "probability":
            p = s[:, target]
            if output == "probability":
                return p
            with np.errstate(divide="ignore"):
                return np.log(p) - np.log(others.sum(axis=1))
        z = s[:, target]
        if output == "logit":
            return z
        mx = s.max(axis=1, keepdims=True)
        if output == "probability":
            e = np.exp(s - mx)
            return e[:, target] / e.sum(axis=1)
        mo = others.max(axis=1, keepdims=True)
        return z - (mo[:, 0] + np.log(np.exp(others - mo).sum(axis=1)))
    return fn


def _target_index(target: Any, class_names: Sequence[str] | None, K: int) -> int:
    if isinstance(target, str):
        if class_names is None or target not in class_names:
            raise ValueError(f"target={target!r} is not a class name; the classes are "
                             f"{list(class_names) if class_names else 'unnamed (pass class_names=)'}")
        return list(class_names).index(target)
    if isinstance(target, (bool, np.bool_)) or not isinstance(target, (int, np.integer)):
        raise TypeError("target must be a class index (int), a class name (str) or None")
    if not 0 <= int(target) < K:
        raise ValueError(f"target={target} is out of range: the model has {K} classes (0..{K - 1})")
    return int(target)


# ================================================================== explain
def _check_choice(name: str, value: Any, allowed: Sequence[str]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name}={value!r} is not accepted: one of {', '.join(map(repr, allowed))}")
    return value


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}" + ("" if n == 1 else ("es" if word.endswith(("s", "x", "ch", "sh")) else "s"))


def explain(model: Any, text: str, units: TextUnits | None = None, *, unit: str = "word", removal: str = "auto",
            placeholder: str | None = None, output: str = "log_odds", target: int | str | None = None,
            class_names: Sequence[str] | None = None, batch_size: int = 32, budget: int | None = None,
            method: str = "auto", max_predictions: int = 20_000, noisy: bool = False, seed: int | None = None,
            scores: str = "logits", output_name: str | None = None):
    """Explain a model's output on a text: words, sentences or spans are the players.

    ``shapcub.explain_text`` is this function.

    The explanation is that of a game: the players (``units``), the removal (what an absent unit
    looks like) and the output (which number of the model); every guarantee holds for the game
    defined by these three, and the echo and every note name them. With 14 units or fewer all
    coalitions are evaluated and every number is exact for every model; above, the planner's rule is
    used, with its label and checks (values from the cheaper rules are approximate on language
    models, which carry interactions of high order, and the checks will often warn). Each unit's
    effect alone and in full context, and each pair's interaction with the others absent and
    present, are exact for every model in every case, as are ``expl.triple(i, j, k)`` (absent and
    present).

    Parameters
    ----------
    model : callable or adapter
        ``f(list_of_str) -> scores`` of shape (m,) or (m, classes); or :func:`from_transformers` (a
        classifier: logits, token-id removal) or :func:`from_causal_lm` (the answer's
        log-probability).
    text : str
        The text.
    units : TextUnits or None, default None
        The players (:func:`units`); None builds them with ``unit`` (aligned to the classifier's
        tokenizer for ``removal="mask"``).
    unit : {"word", "sentence"}, default "word"
        The unit when ``units`` is None.
    removal : {"auto", "mask", "delete", "placeholder"}, default "auto"
        "auto": "mask" with a classifier adapter, "delete" for a causal LM or for sentences, else
        "placeholder". "mask" needs the classifier adapter (a plain callable receives strings: use
        ``placeholder="[MASK]"``).
    placeholder : str or None, default None
        The string of ``"placeholder"`` ("…" when None).
    output : {"log_odds", "logit", "probability"}, default "log_odds"
        For scores (m, classes): the log-odds of the target class (its logit minus the log-sum-exp
        of the others), its logit, or its probability. For scores (m,) and for a causal LM the score
        itself (``output`` is then not used).
    target : int, str or None, default None
        The class explained; None takes the class with the largest score on the full text (fixed
        once, never re-chosen per coalition).
    class_names : sequence of str or None, default None
        Class names; None uses the classifier's ``id2label``.
    batch_size : int, default 32
        Inputs per model call (every call gets exactly this many, padded).
    budget, method, noisy, seed : see ``shapcub.explain_game``
        Cost and rule options.
    max_predictions : int, default 20_000
        All coalitions when ``2**n`` fits (n <= 14); a plan costing more raises BudgetError.
    scores : {"logits", "probability"}, default "logits"
        What a plain callable returns for (m, classes) outputs.
    output_name : str or None, default None
        A short noun phrase naming the explained output, such as ``'log-odds of the answer "2"'``
        (at most 80 characters). It replaces the generic words ("the model's score", or the
        class or answer words) in the echo, the table, the notes, the figure titles and the axis
        labels, and is saved with the explanation. None keeps the generic words; a function's
        ``__name__`` is never used to guess them.

    Returns
    -------
    Explanation
        With ``expl.media``: the text, the spans, labels, removal, output and ``render``; see
        :func:`model_input` for the exact model input of any coalition.

    Raises
    ------
    TypeError, ValueError
        Bad arguments; an empty or punctuation-only text; a text the model would truncate.
    BudgetError
        The plan needs more than ``max_predictions`` model evaluations (a very long text: use
        ``unit="sentence"``, a part with ``units(text, spans=...)``, or ``budget=``).

    Notes
    -----
    Cost: the plan's coalitions (``2**n`` up to 14 units), in batches of ``batch_size``, plus the
    full text again in a separate call (repeatability check). For a plain callable or a classifier
    adapter one more call, on the full text alone and before the plan, reads the shape of the scores
    and fixes the target class (``expl.media.output_params["target_fixed_by"]``); it is not part of
    ``expl.n_model_calls``, which counts the calls that produced the explanation's numbers. When the
    first model call predicts a run longer than 10 s, an estimate and then progress lines are
    printed on stderr.

    Examples
    --------
    >>> import numpy as np, shapcub
    >>> def score(texts):                         # 'good' +1, 'not' x 'good' -2
    ...     out = []
    ...     for t in texts:
    ...         w = t.split()
    ...         out.append(1.0 * ("good" in w) - 2.0 * ("not" in w and "good" in w))
    ...     return np.array(out)
    >>> expl = shapcub.explain_text(score, "the film was not good", removal="delete")
    >>> expl.values.round(6).tolist()
    [0.0, 0.0, 0.0, -1.0, 0.0]
    >>> float(expl.pair_absent[3, 4])
    -2.0
    >>> expl.media.render(np.array([True, True, True, False, True]))
    'the film was good'
    """
    from . import api, evaluation
    from ._types import MediaInfo

    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    if not callable(model):
        raise TypeError("model must be a callable f(list_of_str) -> scores, or an adapter from "
                        "language.from_transformers / language.from_causal_lm")
    removal = _check_choice("removal", removal, REMOVALS)
    output = _check_choice("output", output, OUTPUTS)
    scores = _check_choice("scores", scores, ("logits", "probability"))
    if placeholder is not None and not isinstance(placeholder, str):
        raise TypeError("placeholder must be a str or None")
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError(f"batch_size={batch_size!r} is not accepted: a positive int")
    output_name = check_output_name(output_name)
    if units is not None and not isinstance(units, TextUnits):
        raise TypeError("units must be a TextUnits from shapcub.language.units(...), or None")
    if units is not None and units.text != text:
        raise ValueError("units were built for another text: build them with units(text, ...) on this text")
    is_clf = isinstance(model, TextClassifier)
    is_lm = isinstance(model, CausalLMScorer)
    kind = units.unit if units is not None else unit
    if units is None and unit not in ("word", "sentence"):
        raise ValueError(f"unit={unit!r} is not accepted: 'word' or 'sentence' (spans: units=units(text, spans=...))")
    if removal == "auto":
        removal = "mask" if is_clf else ("delete" if (is_lm or kind == "sentence") else "placeholder")
    if removal == "mask" and not is_clf:
        raise ValueError("removal='mask' replaces token ids and needs a classifier adapter "
                         "(language.from_transformers(model, tokenizer)); with a plain callable use "
                         "removal='placeholder', placeholder='[MASK]'" if not is_lm else
                         "removal='mask' is not available for a causal language model: use 'delete' or 'placeholder'")
    if removal != "placeholder" and placeholder is not None:
        raise ValueError(f"placeholder= is used only with removal='placeholder' (removal is {removal!r})")
    if is_clf and removal == "mask" and model.mask_token_id is None:
        raise ValueError("the tokenizer has neither a mask token nor an unknown token: use removal='delete'")

    # ---- units (aligned to the classifier's tokenizer for token-level masking)
    if units is None:
        units_ = globals()["units"](text, unit, tokenizer=model.tokenizer if (is_clf and removal == "mask") else None)
    elif is_clf and removal == "mask":                    # (re)aligned to this model's tokenizer
        units_ = _align(units, model.tokenizer)
    else:
        units_ = units
    n = units_.n
    spans = np.asarray(units_.spans)
    noun = units_.unit
    if is_clf and removal == "mask" and model.max_length is not None and len(units_.token_ids) > model.max_length:
        raise _too_long(len(units_.token_ids), model.max_length, "the text")

    # ---- the cost, before any model call
    from . import planning
    plan = planning.choose(n, background_rows=1, budget=budget, goal="default", assume_order=None,
                           method=method, noisy=noisy, seed=seed, model=None, max_predictions=max_predictions,
                           output_kind="game")
    if plan.n_evaluations > max_predictions:
        fewer = ("explain sentences (unit='sentence') or your own spans (units(text, spans=[...]))"
                 if noun == "word" else "explain a shorter text, or group the text into fewer, longer spans "
                 "(units(text, spans=[...]))")
        raise BudgetError(f"{_plural(n, noun)} need {plan.n_evaluations:,} model evaluations ({plan.method}), more "
                          f"than max_predictions={max_predictions:,}; nothing was evaluated. Use fewer units: "
                          f"{fewer}; or pass budget= (a cheaper rule, less accurate), or raise max_predictions")

    # ---- removal: the render function (display) and what the model is given
    ph = DEFAULT_PLACEHOLDER if placeholder is None else placeholder
    arrays: dict[str, np.ndarray] = {}
    removal_params: dict[str, Any] = {}
    if removal == "mask":
        removal_params = {"token": model.mask_token, "token_id": int(model.mask_token_id), "level": "token ids"}
        arrays = {"token_ids": units_.token_ids, "token_offsets": units_.token_offsets,
                  "token_unit": units_.token_unit}
        which = "mask token" if model.mask_token_id == getattr(model.tokenizer, "mask_token_id", None) \
            else "unknown token (the tokenizer has no mask token)"
        removal_words = (f"every token of an absent {noun} replaced by the {which} {model.mask_token} "
                         "(token ids; special tokens kept)")
    elif removal == "delete":
        removal_words = f"absent {noun}s deleted, white space tidied"
    else:
        removal_params = {"placeholder": ph}
        removal_words = f"absent {noun}s replaced by '{ph}'"
    params = dict(units_.params)
    if noun == "word":
        players_words = (_plural(n, "word") + (", punctuation marks included" if params.get("punctuation")
                                               else ", punctuation kept as is"))
    elif noun == "sentence":
        players_words = _plural(n, "sentence") + " (built-in splitter)"
    else:
        players_words = _plural(n, "span") + " (text outside them kept)"
    if units_.token_ids is not None:
        players_words += ", aligned to the tokenizer's tokens"
        if params.get("merged"):
            players_words += f" ({params['merged']} merged)"

    # ---- output
    output_params: dict[str, Any]
    target_label = None
    if is_lm:
        model = model.with_padding(None)
        A = len(model.answer_ids)
        how = "sum" if model.reduce == "sum" else "mean"
        if model.rival is None:
            out_words = (f"log-probability of the answer '{model.answer.strip()}' ({how} over "
                         f"{_plural(A, 'token')}, teacher forced)")
            output_params = {"kind": "answer_logprob", "answer": model.answer, "template": model.template,
                             "reduce": model.reduce, "answer_tokens": int(A)}
        else:
            R = len(model.rival_ids)
            out_words = (f"log-odds of the answer '{model.answer.strip()}' against '{model.rival.strip()}' "
                         "(teacher forced)")
            output_params = {"kind": "answer_logodds", "answer": model.answer, "rival": model.rival,
                             "template": model.template, "reduce": model.reduce, "answer_tokens": int(A),
                             "rival_tokens": int(R)}
        output_kind, units_word, reduce_fn = "game", "nats", None
    else:
        output_params, out_words, output_kind, units_word, reduce_fn = {}, "", "game", None, None

    media_base = dict(modality="text", input=text, players=spans, player_labels=units_.labels, player_kind=noun,
                      player_params=params, removal=removal, removal_params=removal_params, output="",
                      output_params={}, players_words=players_words, removal_words=removal_words, arrays=arrays)
    render = renderer(MediaInfo(**media_base))
    assert render is not None

    if is_clf and removal == "mask":
        tid, tunit, mid = units_.token_ids, units_.token_unit, int(model.mask_token_id)
        scorer = model.with_padding(len(tid))
        game_render = lambda c: _mask_ids(tid, tunit, c, mid)        # noqa: E731
        score = scorer.score_ids
    else:
        if is_clf or is_lm:
            full = model.encode(text) if is_clf else model.encode_prompt(text)
            L = len(full[0]) if is_clf else len(full) + max(len(model.answer_ids), len(model.rival_ids)
                                                             if model.rival_ids is not None else 0)
            extra = 0
            if removal == "placeholder":
                extra = n * max(1, len(model.tokenizer(ph, add_special_tokens=False)["input_ids"]))
            model = model.with_padding(int(math.ceil((L + extra + 8) / 8.0) * 8))
        game_render = render
        score = model

    if not is_lm:
        probe = evaluation.FixedBatches(score, batch_size)
        try:
            first = np.asarray(probe([game_render(np.ones(n, dtype=bool))]))
        except ValueError as err:
            if "score returned shape" not in str(err):
                raise
            raise ValueError(f"the model {str(err)[len('score '):]}: a model takes a list of m strings and returns "
                             "scores (m,) or (m, classes); a tokenizer or a transformers model alone is not a "
                             "model: wrap them with language.from_transformers(model, tokenizer)") from None
        if (scores == "logits" and first.ndim == 2 and first.shape[1] >= 2 and np.all((first >= 0) & (first <= 1))
                and np.allclose(first.sum(axis=1), 1.0, atol=1e-3)):
            warnings.warn("the model's scores on the full text are all in [0, 1] and add up to 1: they look like "
                          "probabilities, but scores='logits' (the default) treats them as logits. If the model "
                          "returns probabilities, pass scores='probability'", ShapcubNote, stacklevel=2)
        if first.ndim == 2 and first.shape[1] == 1:
            first = first[:, 0]
        if first.ndim == 1:
            out_words, units_word = "the model's score", "units of the score"
            output_params = {"kind": "score"}
            if target is not None:
                raise ValueError("target= needs scores of shape (m, classes); this model returns one number per text")
        else:
            K = first.shape[1]
            if K < 2 and output != "logit":
                raise ValueError("log-odds and probability need at least 2 classes")
            if scores == "probability" and output == "logit":
                raise ValueError("output='logit' needs logits; this model returns probabilities (scores='probability')")
            names = list(class_names) if class_names is not None else (model.class_names if is_clf else None)
            if names is not None and len(names) != K:
                raise ValueError(f"class_names has {len(names)} names for {K} classes")
            t = int(np.argmax(first[0])) if target is None else _target_index(target, names, K)
            target_label = names[t] if names is not None else str(t)
            reduce_fn = _reduce(output, t, scores)
            label = {"log_odds": "log-odds", "logit": "logit", "probability": "probability"}[output]
            out_words = f"{label} of class '{target_label}'"
            output_kind = {"log_odds": "log_odds", "logit": "margin", "probability": "probability"}[output]
            output_params = {"kind": output, "target": t, "target_label": target_label, "scores": scores,
                             "target_fixed_by": "argmax on the full text" if target is None else "target="}
    if output_name is not None:                             # the user's words for the output, everywhere
        out_words = output_name
        output_params = dict(output_params, output_name_given=True)
    media = MediaInfo(**dict(media_base, output=out_words, output_params=output_params, render=render))
    game = evaluation.RenderedGame(game_render, score, batch_size, output=reduce_fn)
    game.batches.progress = evaluation.MediaProgress("texts", batch_size)   # estimate + progress when > 10 s
    mname = model.name if (is_clf or is_lm) else str(getattr(model, "__name__", "") or type(model).__name__)
    if mname in ("<lambda>", "function"):
        mname = "model"
    feature_values = [_first_words(s) for s in units_.labels] if noun == "sentence" else None
    expl = api._explain_media_game(game, n, names=list(units_.names), media=media, model_name=mname,
                                   output_name=out_words, output_kind=output_kind, target_label=target_label,
                                   units=units_word, feature_values=feature_values, budget=budget, method=method,
                                   noisy=noisy, seed=seed, max_predictions=max_predictions)
    return expl
