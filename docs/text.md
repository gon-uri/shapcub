# Explaining text

`shapcub.explain_text` explains one output of a language model on one text: how much each word (or
sentence, or span) moved the output, which units acted together, and when each number is exact. This
page is the reference: the calls, the units, the removal, the output, the cost, the figures, the
adapters and their licences, recipes and limits.
[Notebook 06](../notebooks/06_text.ipynb) walks through full examples, a classifier and a small
generative model.

The example on this page, with its figures and numbers, explains the sentiment classifier
`distilbert/distilbert-base-uncased-finetuned-sst-2-english` (see
[Adapters and their licences](#adapters-and-their-licences)).

## What is explained, and what is exact

A text explanation is the explanation of a **game**, defined by three choices:

- the **players** (here called *units*): words, sentences or character spans of the text, kept or
  removed together. Punctuation and any text outside the units are always kept;
- the **removal**: what an absent unit looks like to the model (mask token, deletion or a visible
  placeholder);
- the **output**: which number of the model is explained (by default, the log-odds of the class the
  model predicts on the full text; for a generative model, the log-probability of a fixed answer).

A *coalition* is a set of units kept, the others removed. Every guarantee holds "for the game defined
by these players, this removal and this output", and the echo and every note name the three.

Exact for every model: each unit's effect on its own and in full context; each pair's (and any chosen
triple's) interaction with all other units absent and present; and every number, Shapley values and
interaction indices included, when all coalitions are evaluated (up to 14 units with the default
`max_predictions=20_000`). Above that, a cheaper rule is used; its values are approximate on language
models, which carry interactions of many words at once, and the checks will often warn.

The pair quantities with the others absent and present are known: the two contexts of Archipelago's
interaction detection (Tsang, Rambhatla and Liu, NeurIPS 2020); the one with the others absent is
MoXI's self-context interaction (Sumiyasu, Kawamoto and Kera, CVPR 2024). That a negation appears as a
strong pair is not new either. shapcub adds one planned set of evaluations that gives all of them with
labels, the pair card and the figures.

## The calls

```python
import shapcub
from shapcub import language

clf = language.from_transformers(model, tokenizer)                  # a classifier
expl = shapcub.explain_text(clf, "The film was not bad at all.")    # words, [MASK], log-odds
expl.plot()
```

```python
units = language.units(text, unit="word", *, tokenizer=None, spans=None, punctuation=False)  # -> TextUnits
expl = shapcub.explain_text(model, text, units=None, *, unit="word", removal="auto", placeholder=None,
                            output="log_odds", target=None, class_names=None, batch_size=32,
                            budget=None, method="auto", max_predictions=20_000, noisy=False,
                            seed=None, scores="logits")                                    # -> Explanation
```

`shapcub.explain_text` is `shapcub.language.explain` (the module is `language`: `shapcub.text`
holds the library's narrative texts). The full signatures are in the [API reference](api.md).

**model**: a function `f(list_of_str) -> scores` of shape (m,) or (m, classes), or one of the
adapters below. `expl.media.render(coalition)` returns the input of any coalition as a string, and
`language.model_input(expl, coalition)` what the model received exactly (token ids with the mask
removal, the filled prompt for a generative model).

## Units

| `unit=` | units | remark |
|---|---|---|
| `"word"` (default) | words found by a Unicode regular expression; apostrophes and hyphens inside a word, and numbers such as 3.5, stay in one word | punctuation is kept and is not a player, unless `punctuation=True` |
| `"sentence"` | sentences from a built-in splitter (ends at `. ! ? …` followed by a capital, handles common abbreviations and initials) | the default removal is then deletion |
| `spans=[(start, stop), ...]` | character ranges you give | text outside every span is always kept |

Repeated words are separate players, told apart by position ("the (5)"). With a tokenizer (the
classifier adapter does this for you), each unit takes every token it overlaps, so word pieces of one
word are removed together, and units sharing a token are merged (`units.params["merged"]`). Scripts
without spaces between words (Chinese, Japanese, Thai) give one unit per run of letters; use `spans=`.

## Removal

| `removal=` | an absent unit becomes | default for |
|---|---|---|
| `"mask"` | the tokenizer's mask token (or its unknown token) in place of every token of the unit, at token-id level; the length is kept | a classifier adapter with words |
| `"delete"` | nothing: its characters are removed and white space tidied | sentences; a generative model |
| `"placeholder"` | a visible string, "…" by default (`placeholder=`) | a plain function with words |

`removal="auto"` picks as in the last column. The removal is printed in the echo and every note. Masking
at token-id level avoids a known artifact of string masking (a mask string glued to the next word changes
how that word is tokenized).

## Output

For a classifier (scores (m, classes)): `"log_odds"` (default; the target's logit minus the log-sum-exp
of the others), `"logit"`, or `"probability"`. The target class is fixed once on the full text (top
class, or `target=` by position or name) and never re-chosen per coalition. For scores (m,) and for a
generative model the score itself is explained.

## Cost

2^n texts for n units up to 14 (128 for the 7 words of the example), in batches of `batch_size`; plus
one call on the full text before the plan (it fixes the target; not counted in `expl.n_model_calls`)
and one separate call with the full text again (the repeatability check). Above 14 units the planner's
rule (`shapcub.plan(20, max_predictions=20_000)` shows the hybrid with 2,468 texts for 20 words); a
plan above `max_predictions` raises `BudgetError`, whose message suggests `unit="sentence"`, spans or
`budget=`. For a paragraph, sentences are the natural units. (`shapcub.plan(n)` is the plan of a game
with n players and speaks of features; `explain_text` scores the full text a second time in a separate
model call, not in the same one.) To get every number exact for more than 14 units, pass
`method="enumeration"` and a `max_predictions` of at least 2^n, as the remedy of the checks says.

## Figures

All figures are clean by default; their notes are printed under them (`annotations=True` draws them,
`notes=False` prints nothing). All take `width=`, `compact=`, `title=` and `ax=`. Each returns a
matplotlib Figure (not drawn through pyplot): save it with `expl.plot().savefig(path)`.

### The composite: `expl.plot()`

![The text with highlighted words and value bars, then the largest pair interactions with excerpts](img/text_composite.png)

- **The text**, wrapped to the figure, each unit highlighted in its direction colour (warm raises the
  output, cool lowers it), more strongly the larger its value; punctuation and text outside the units
  are muted. Under each unit a small bar whose length is the value, on one scale for all units: a long
  word with a strong highlight is not larger than a short one with the same bar.
- **The largest pair interactions**: dumbbells (others absent: open end; present: filled end; tick:
  pair index), each labelled with the two units in an excerpt of the text. `triples=True` adds the
  largest three-way interactions.
- Here: "not" +5.4 and "bad" +2.1 (notes); the pair not × bad has +15 with the others absent, +21 with
  them present and an index of +19.

**Not to conclude:** a highlight says how the score changed when the word was masked, in this game; not
that the model "understands" negation, nor what deletion or another sentence would give. Pair numbers
are not shares of the values.

### Arcs: `expl.plot.arcs()`

![Arcs between word pairs over "I did not expect to enjoy it, but I loved every minute."](img/text_arcs.png)

The largest pair indices as arcs over the text (width by size, colour by sign); only pairs above 10 %
of the largest are drawn (`top=6`, `min_share=0.1`). On a wrapped text an arc between lines is drawn in
two halves. Here, with 12 words: not × expect +3.5, not × enjoy −3.4, not × but +2.9 (notes).

### The pair card: `expl.plot.pair(i, j)`

![Eight texts as the model received them, with their log-odds: not and bad with the others masked, then present](img/text_pair.png)

Two blocks, the others absent and present; each has the four coalitions of the pair (neither, only
one, only the other, both), each row the text exactly as the model received it (the mask token in
muted ink, the two units in bold) with its output, and the block's interaction
`both − only a − only b + neither`. With the others masked: 6.326 − (−2.391) − (−7.676) + (−1.596) =
+15. `expl.plot.triple(i, j, k)` has eight rows per block and the triple index when all coalitions were
evaluated. Long texts are shortened around the group: `context=k` keeps k words around it for word
units, k neighbouring sentences (or spans) for sentence and span units, and each stretch left out is
one "[…]" (default: the whole strings up to 40 units, else 8 words or 1 sentence; `fig.card["inputs"]`
always holds the full strings). With deletion, the block with the others absent says once that every
other unit is deleted, and a small caret (keyed in the legend row) marks where one of the group's units
was deleted. The interactions and the index are printed with the decimals of the outputs above them.

**Your own unit names.** With `language.units(..., names=...)` the ledger rows of `expl.plot()` carry
the names alone and each unit is tagged with its name above the text, so the names map to sentences.

**One group under several outputs.** `shapcub.compare_cards([expl_a, expl_b], ("sister", "employers"),
labels=["answer A", "answer B"])` draws the pair's cards for each explanation one under the other, with
one key. The explanations must share the text, the units and the removal (only the output differs);
`rows="absent"` or `"present"` keeps one block of each card.

The tabular views also work with unit names: `expl.plot.bars()`, `.waterfall()`, `.ledger()`,
`.context()`.

## Adapters and their licences

| adapter | what |
|---|---|
| `language.from_transformers(model, tokenizer, *, max_length=None)` | a Hugging Face sequence classifier: logits (m, K); removal at token-id level; right padding to a fixed length with an attention mask; never truncates (a too-long text raises) |
| `language.from_causal_lm(model, tokenizer, *, answer, template=None, reduce="sum", max_length=None)` | a causal language model: the summed (or mean) log-probability of the fixed `answer` after the prompt (`template` with `{text}` replaced), teacher forced in one forward pass; left padding with position ids from the first real token |

Both adapters put the model in evaluation mode and run it on the device it is on (move it first, for
example `model.to("mps")`); a model in float16 gives float16 scores, and the checks use the 16-bit
rounding level. When the first model call says the run will take more than 10 s, a line on stderr
gives the estimate.

Code licences: transformers Apache-2.0, torch BSD-3. Weights used in shapcub's examples (licences from
the model cards):

| weights | used in | licence | size |
|---|---|---|---|
| `distilbert/distilbert-base-uncased-finetuned-sst-2-english` (sentiment, NEGATIVE / POSITIVE) | notebook 06, these figures, a slow test | Apache-2.0 | 268 MB |
| `HuggingFaceTB/SmolLM2-135M-Instruct` (small generative model) | notebook 06 | Apache-2.0 | 269 MB |

To put them on disk once:

```python
from huggingface_hub import snapshot_download
snapshot_download("distilbert/distilbert-base-uncased-finetuned-sst-2-english",
                  allow_patterns=["*.json", "*.txt", "model.safetensors"])
```

## Recipes

**A paragraph.** `unit="sentence"`, or `units=language.units(text, spans=[...])` for clauses you choose.
A sentence-level explanation is another game, not a summary of a word-level one.

**A generative model.** Fix the answer and the prompt; the output is how much the text changes the
log-probability of *that* answer:

```python
import torch
lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation="eager")
messages = [{"role": "user", "content": "Is this movie review positive or negative? "
                                        "Answer with one word.\nReview: {text}"}]
template = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
scorer = language.from_causal_lm(lm, tok, answer="Negative", template=template)
expl = shapcub.explain_text(scorer, "The film was not bad at all.")     # removal: delete
assert abs(expl.prediction - scorer(["The film was not bad at all."])[0]) < 1e-4
```

Load the model in 32-bit floats. Checkpoints stored in bfloat16 load in bfloat16 by default, and with
SmolLM2-135M in bfloat16 the score of the same text changed by about 0.1 with the amount of left
padding in its batch (notebook 06), so the explanation would not describe the model run on one text
alone. The last line checks it.

**A plain function** (an API, a rule-based model): it receives strings; use `removal="delete"` or
`"placeholder"`, and make it deterministic.

**Save and load.** `expl.save(path)` stores the text, the spans and the outputs; a loaded explanation
draws every figure and renders any coalition again for the built-in removals.

## Limits

- The values describe the game: these units, this removal, this output; they change with each.
- Above 14 units the values are approximate without error bound; `alone`, `pairs` and the pair values
  with the others absent and present stay exact.
- A masked or deleted text is not a text the model saw in training.
- Right-to-left scripts are drawn left to right in stored order (a note says so); characters without a
  glyph in the figure's fonts (most emoji) are drawn as an empty box, listed in the notes.
- The sentence splitter is a set of rules, with the limits listed in its docstring.
- Generative models: the answer is fixed and must be given (`answer=`); the explanation is about the
  probability of that answer, not about what the model would write.
- The target-fixing call is not counted in `expl.n_model_calls`.
