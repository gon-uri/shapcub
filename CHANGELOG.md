# Changelog

All notable changes to `shapcub` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html) (before 1.0, a minor version may change
the interface).

Version 0.2.0 is the first public release. Version 0.1.0 was not published, so it has no
release date.

## [0.2.0] - 2026-11-30

The user layer: explain a model's predictions with a plan, guarantee labels, checks, texts and
figures, on top of the unchanged rules of 0.1.0.

### Added

- **Explaining a model.** `shapcub.explain(model, x, background)` for one row (an `Explanation`)
  or several (an `ExplanationSet`); `shapcub.Explainer(model, background)` for many rows with one
  plan and shared model calls; `shapcub.explain_game(v, n)` for a set function on boolean
  coalitions. A model is a fitted estimator (`predict_proba`, `predict` or `decision_function`)
  or any function of a batch of rows; `target=` chooses a column. Absent features take their
  values from the background rows (at most `max_background`, 100 by default, with a note when
  rows are sampled). Options include `output=` (probability, `"log_odds"`, `"margin"`),
  `groups=`, `categorical=` and `noisy=True` (a sampling estimator with a standard error).
- **Plans.** `shapcub.plan(...)` and `Explainer.plan(...)` name the method, why it was chosen,
  its cost and its guarantee label before any model call; `budget=`, `goal="exact"`,
  `goal="rough"` and `assume_order=` change the choice; `Plan.details()` lists every option.
  Small problems are evaluated on all coalitions.
- **Guarantee labels.** Every number carries the condition under which it is exact ("exact for
  every model", "exact if interaction order <= k", ...). The wording rule keeps every library
  string from implying exactness outside these patterns.
- **Each value split into parts:** the feature on its own, its share of pair interactions, and
  the remainder from groups of 3 or more; pair interactions with the other features absent and
  present, and a pair interaction index, from the same evaluations.
- **Checks and verdict.** Checks run on every explained row and can only warn; `expl.verdict`
  states every check in words, a set verdict counts warned rows, and a row whose output is not
  repeatable is labelled "not repeatable: no guarantee".
- **Texts.** `expl.text()` (at most 60 words) and `es.text()` (at most 80 words), and the
  echo shown when an explanation is displayed.
- **Local figures:** `expl.plot()` (composite) and `expl.plot.bars()`, `.waterfall()`,
  `.ledger()`, `.context()`.
- **Global figures:** `es.plot()` and `es.plot.importance()`, `.beeswarm()`, `.dependence()`,
  `.interactions()`, `.waterfall()`, `.compare()`; `es.cohort(...)` splits a set by labels.
  They summarise stored rows and make no model call.
- **One visual style** for all figures: notes printed with each figure (`fig.notes`) and
  drawn into it only with `annotations=True`; `width=`, `compact=` and `title=` options;
  figures can be drawn into a caller's axes.
- **Save and load:** `expl.save(path)`, `es.save(path)` and `shapcub.load(path)`.
- **Checkpoints:** `Explainer(...)(X, checkpoint=...)` writes every 100 rows and resumes where
  it stopped with bit-identical results.
- **Conversions:** `to_pandas()`, `to_shap()`, `to_shap_interactions()`, `to_shapiq()`,
  `to_dict()` / `to_json()`.
- **Errors and warnings:** `ShapcubError` and its subclasses (`BudgetError`, `ModelError`,
  `FeatureNameError`, `OptionalDependencyError`, `MissingCoalitionError`), `ShapcubWarning`,
  `ShapcubNote`.
- **Documentation:** a user guide in `docs/` (what is guaranteed, choosing a method, reading the
  figures, coming from shap or shapiq, FAQ, the rules for mathematical readers, API reference
  generated from the docstrings), four notebooks, and the example
  script `examples/adult_census.py` with its output.
- **Images.** `shapcub.explain_image(model, image)` (= `shapcub.image.explain`) explains one
  output of an image model with segments as players: `shapcub.image.players` builds them (SLIC,
  Felzenszwalb, quickshift or watershed merged to exactly `k` connected segments, a grid, a label
  map, or masks with `leftover="nearest"` or `"rest"`, optionally snapped to a patch grid);
  removals `"blur"` (default), `"mean"`, `"grey"`, `"black"`, a `baseline=` image or a callable
  fill; outputs `"log_odds"` (default), `"logit"`, `"probability"` of a target fixed once on the
  full image. Adapters `image.from_torchvision`, `image.from_transformers` (fixed-size batches)
  and `image.sam_masks` (Segment Anything masks through `transformers`).
- **Text.** `shapcub.explain_text(model, text)` (= `shapcub.language.explain`) with words,
  sentences or character spans as players (`shapcub.language.units`, aligned to a tokenizer);
  removals `"mask"` (token-id level), `"delete"`, `"placeholder"`. Adapters
  `language.from_transformers` (classifiers) and `language.from_causal_lm` (the log-probability of
  a fixed answer of a generative model, teacher forced).
- **One game, named everywhere.** An image or text explanation is that of the game defined by its
  players, removal and output; the echo, the table and every note name the three, and every
  guarantee is stated for that game. With up to 14 players all coalitions are evaluated
  (`max_predictions=20_000`), so every number is exact for every model. `expl.media` holds the
  input, the players, the removal, the output and `render(coalition)`, the input of any coalition
  exactly as the model received it; saved and loaded with the explanation.
- **Triples and higher orders, for every explanation.** `expl.triple(i, j, k)`: the three-way
  interaction with the other players absent and present (exact for every model) and its index
  (with all coalitions); with a cheaper rule the missing coalitions are evaluated on request while
  the game is kept. `expl.interactions(order=3, top=10)` lists the largest groups.
- **Figures of images and text** (`expl.plot` returns `MediaPlots`): for images the composite
  (photo, value overlay, pair rows with thumbnails), `.overlay()`, `.links()`, `.pair(i, j)` and
  `.triple(i, j, k)` (cards showing every coalition's image with its output); for text the
  composite (highlighted text with value bars, pair rows with excerpts), `.arcs()`, `.pair(i, j)`
  and `.triple(i, j, k)`; `triples=True` adds the largest three-way interactions. The tabular views
  work with segment and unit names.
- **Documentation for images and text:** `docs/images.md`, `docs/text.md`, notebooks
  `05_images` and `06_text` (they need open-licence weights already on disk:
  `microsoft/resnet-18`, `distilbert/distilbert-base-uncased-finetuned-sst-2-english`,
  `HuggingFaceTB/SmolLM2-135M-Instruct`, all Apache-2.0).
- **Text and output options.** `language.from_causal_lm(..., rival=)`: the
  log-odds of the answer against a rival reply, both teacher forced from the start of the reply;
  `output_name=` in `explain_text` and `explain_image` names the output in the echo, table, notes
  and figures; `language.units(..., names=)` gives the units your own names. The causal LM scorer
  runs on Apple MPS (no float64 there) and builds vocabulary scores only for the scored positions
  when the model takes `logits_to_keep`; the sentence splitter does not take ordinary words such
  as "sat", "sun" or "no" for abbreviations ("The cat sat. The dog ran." is two sentences).
- **Image players.** `image.players(..., names=)` names the players (in the order
  of the masks or labels, each name kept on its own mask); `image.players(masks=..., grow=g)`
  dilates each mask by g pixels so that the outline Segment Anything leaves uncovered is not a
  "rest" ring around the object. `docs/images.md` adds a vision-language recipe and the
  probability scale from a stored explanation.
- **Figures.** `shapcub.compare_cards([expl_a, expl_b], group, labels=None,
  rows="both")` draws one pair's (or triple's) cards under several outputs of one input, one under
  the other with one key (it refuses explanations of another input, players or removal). Players you
  named name the card cells, link lists and text ledger rows; image chips keep their numbers and are
  keyed in the legend row; a named text is tagged with the names. Text cards: `context=` counts
  sentences (or spans) for sentence and span units, each stretch left out is one "[…]", and deletion
  marks show only where a unit of the group was deleted (keyed in the legend row). A card prints its
  interactions and index with the decimals of its cells.

- **Optional extras** `pandas`, `plot`, `shap`, `shapiq`, `image`, `language`, `all`, `test` and
  `notebooks`; pandas, matplotlib, shap, shapiq, scikit-image, pillow, torch and transformers are
  imported only by the functions that need them.

## [0.1.0] - Not published

The cubature rules and their support code (modules `rules`, `designs`, `theory`, `games`,
`shapiq_compat`; unchanged in 0.2.0).

### Added

- **Rules** (`shapcub.rules`), returning a `CubatureResult` with the values, the number of
  evaluations, the efficiency gap and `efficient_values()`:
  `hermite` (end-layer rules H(a, b), exact to interaction order a + b), `simpson_oa`
  (Simpson's rule with a shared strength-5 orthogonal-array midpoint), `hybrid` (end-layer
  derivatives plus the orthogonal-array midpoint), and `ffd_rd` (Algorithm 1 of the FFD-RD rule
  of Zhou, Mee, Hamers and Zheng, as a baseline).
- **Designs** (`shapcub.designs`): layers and end layers of the Boolean cube, strength-5 binary
  orthogonal arrays and their column assignment, strength checks, the recursive FFD design, and
  de-duplication of coalitions.
- **Theory helpers** (`shapcub.theory`): `lower_bound`, `n_evaluations`, `weight_norm`,
  `hermite_weights`, `birkhoff_weights`, `error_constant`, `quadrature_error_constant`,
  `predicted_efficiency_gap`, `design_is_exact`.
- **Games** (`shapcub.games`): random k-additive games with known Shapley values
  (`random_k_additive`, `DividendGame`), table games, brute-force Shapley values, imputation,
  threshold and counting games.
- **shapiq wrappers** (`shapcub.shapiq_compat`): `HermiteSHAP` and `HybridSHAP` as shapiq
  approximators (needs shapiq).

[0.2.0]: #020---unreleased
[0.1.0]: #010---unreleased
