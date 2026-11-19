# Reading the figures

This page walks through every figure shapcub draws. It starts with the conventions all views share,
then covers the views of one prediction (local) and the views of a data set (global). Each view gets
the call, the figure, a walk through its marks, what the view does **not** show, and the options
worth knowing.

All figures on this page were drawn by shapcub on the example below (offline, fixed seeds). Every
number quoted below is printed on a figure or in the notes the figure prints when it is created.

- [The example](#the-example)
- [Conventions shared by all views](#conventions-shared-by-all-views): [colour](#colour-means-direction) ·
  [the thick bar and its three lanes](#the-thick-bar-and-its-three-lanes) ·
  [clean figure, notes, annotations](#clean-figure-printed-notes-annotationstrue) ·
  [where did the guarantee words go?](#where-did-the-guarantee-words-go) · [themes](#light-and-dark) ·
  [your own axes](#drawing-into-your-own-axes) · [saving](#saving-and-resolution)
- One prediction: [composite](#composite-explplot) · [bars](#bars-explplotbars) ·
  [pair ledger](#pair-ledger-explplotledger) · [context view](#context-view-explplotcontext) ·
  [waterfall](#waterfall-explplotwaterfall)
- A data set: [composite](#set-composite-esplot) · [importance](#importance-esplotimportance) ·
  [beeswarm](#beeswarm-esplotbeeswarm) · [dependence](#dependence-esplotdependencefeature) ·
  [interactions](#interaction-matrix-and-top-pairs-esplotinteractions) ·
  [average waterfall](#average-waterfall-esplotwaterfall) · [compare](#compare-rows-esplotcomparerows) ·
  [group difference](#group-difference-esplotgroup_differencemask) · [highlight](#highlight-one-row-in-the-population)

## The example

The model is a formula for a house price in thousand euros, so we know exactly how its features act
together:

- **size** and **distance** interact as a pair (the term −30 · size · distance, both standardised);
- **renovated** and **building age** interact as a pair;
- **garden**, **view** and **parking** interact as a group of three;
- school score, heating, street noise, floor and crime rate act on their own;
- **listing id** and **photos** are ignored by the model.

A few terms used throughout:

- **Contribution** (the value): the feature's Shapley value for this prediction, in the units of the
  output. The contributions of all features add up to the prediction minus the reference average.
- **Background** (reference rows): rows of the training data. A feature that is "absent" takes its
  values from these rows. The **reference average** is the model's average prediction over them.
  Here 100 rows are drawn from the 1,000 training rows passed in.
- **Coalition**: the explained row with some features kept and the others replaced by background
  values. shapcub evaluates the model on a fixed set of coalitions.
- **Interaction order**: the size of the largest group of features that act jointly in the
  explained output. This model has order 3 (the garden-view-parking group).

```python
import shapcub

ex = shapcub.Explainer(model, X_train, units="thousand euros")
expl = ex(x)          # one row  -> Explanation
es = ex(X_test)       # 300 rows -> ExplanationSet
```

By default, at 14 features, shapcub uses the **hybrid rule**: 466 coalitions per row. Its
guarantee label is "exact if interaction order <= 4": the values equal the Shapley values of the
explained output, up to rounding, whenever no group of 5 or more features interacts. This model is
inside that class. Computing the same row from all 2^14 coalitions gives:

```
hybrid vs all 2^14 coalitions on this row: largest |difference| 4.8e-14
```

That agreement is a property of this example. For your model the library cannot check the order,
so read the verdict: it is printed with every figure (see
[Where did the guarantee words go?](#where-did-the-guarantee-words-go)).

## Conventions shared by all views

### Colour means direction

Colour has one job per figure.

| colour | meaning | where |
|---|---|---|
| warm (coral) | pushes the prediction **up** | contributions, steps, differences, pair effects |
| cool (indigo) | pushes the prediction **down** | the same |
| muted grey | exactly 0: pushes neither way | e.g. the circles of a feature without effect |
| slate (dark grey-blue) | a size without a sign: mean \|contribution\|, mean \|pair index\| | importance, interactions |
| teal, light to dark | the **feature's value**, low to high | beeswarm, dependence |
| up to five fixed colours, grey for the rest | categories of a categorical feature; grey also for missing values | beeswarm, dependence |
| amber with an icon | a warning (only with `annotations=True`) | the verdict card |

The sign is also the side of the zero line: a bar to the left lowers the prediction, a bar to the
right raises it. Above the zero line, a cue says so in words ("← lowers the prediction ■ | ■ raises
the prediction →"), so the figure reads without a legend for direction and in grey-scale print. Text
is always in ink, never in a data colour.

The kind of contribution (on its own, in pairs, in groups of 3+) is **never** a hue. It is shown by
position, shade and texture, as described next.

### The thick bar and its three lanes

The bars view, the composite, compare and importance draw each feature as one **thick net bar** with
three **thin lanes** under it (see the [bars view](#bars-explplotbars) below):

| mark | meaning |
|---|---|
| thick bar, rounded at its end | the net contribution, from 0 to its value; the number at its end is the value (bold) |
| first thin lane, solid | **on its own**: the feature's effect with all other features absent |
| second thin lane, lighter tint | **+ in pairs**: its share of the pair effects, measured with all other features absent |
| third thin lane, lightest tint with a 45° hatch | **+ in groups of 3+**: the rest, value minus the two parts above |

The lanes form a small waterfall: each starts where the previous one ended, and the last ends exactly
under the tip of the thick bar (a hairline drop line joins them). Each lane takes the colour of **its
own** direction, so a part that pushes the other way is visible at once: in the bars below, building
age adds +7.7 on its own (warm) and its pairs take back −6.2 (cool tint), leaving +1.4. A part at the
rounding level is not drawn; a part narrower than 3 pixels is drawn as a 1-pixel tick, and its value
is listed in the notes ("Too small to draw").

The legend reads as an equation: "net contribution = on its own + in pairs + in groups of 3+". The
tail row ("4 other features") is a net bar only, with its value and a muted label: the summed parts
of many features cancel and would stretch the scale far beyond every other bar, so they are not
drawn. The notes give them in one line, the x scale is fitted without them, and `to_pandas()` has
each feature's parts. The rounded end never lengthens a bar: every bar ends at its value.

### Clean figure, printed notes, `annotations=True`

Every view takes two keywords:

- `notes=True` (default): when the figure is created, shapcub prints a short plain-text block (about
  18 lines at most) and stores it as `fig.notes`. It says what the figure shows, how the values were
  computed and against which reference, what is guaranteed, the verdict and its remedy, the text
  summary (60 words for one row, 80 for a set), full labels that were shortened in the figure and
  parts too small to draw. `notes=False` prints nothing; `fig.notes` is still set.
- `annotations=False` (default): the figure is **clean**: title, subtitle, legend, marks, value
  labels and axis titles. It has no method description, no guarantee words, no verdict, no caption.
  This is the figure to paste into a slide or a paper. With `annotations=True` the same figure also
  draws the guarantee label under each legend entry, the text summary as a caption, and the verdict as
  a card (amber with an icon when it warns).

Here is one view both ways, for a small neural network's predicted probability on scikit-learn's
breast-cancer data (30 features). The checks fired on this explanation:

```python
fig = expl_bc.plot.bars(max_display=6)                                   # clean; prints the notes
fig_a = expl_bc.plot.bars(max_display=6, annotations=True, notes=False)  # the same, annotated
```

<table><tr>
<td><img src="img/conv_warning_bars.png" alt="Clean bars of a warned prediction: no warning in the figure"></td>
<td><img src="img/conv_warning_bars_annotated.png" alt="The same bars with annotations=True: guarantee labels under the legend, caption and an amber warning card"></td>
</tr><tr><td>default (clean)</td><td><code>annotations=True</code></td></tr></table>

And the notes that the first call printed (the same text is in `fig.notes` and `fig_a.notes`):

```text
shapcub · bars: each feature's contribution with its three parts (on its own, + in pairs, + in
  groups of 3+).
The row "24 other features" is larger than the smallest bar above it only because it adds 24 values;
  each of them alone is smaller. It is a net bar only; its summed parts: on its own +0.11, + in
  pairs +0.44, + in groups of 3+ −0.14 (each feature's parts are in to_pandas()).
Reference: average over 50 background rows = 0.157 (features replaced independently). Computed:
  hybrid rule · 2,978 coalitions, 148,900 predictions, 1 model call.
Guaranteed: contributions, + in groups of 3+: exact if interaction order <= 4; on its own, + in
  pairs: exact for every model.
WARNING: interactions of 5 or more features detected; the values are approximate. Remedy:
  cross-check with method="permutation".
Predicted probability 0.998 against an average of 0.157 over 50 reference rows (+0.842). Largest
  contributions: worst smoothness = 0.0946 +0.13, worst symmetry = 0.231 +0.075 and worst area = 507
  +0.065 (32% of all absolute contributions). Warning: the checks detected interactions of 5 or more
  features, so the values are approximate.
Too small to draw (values in to_pandas()): worst radius = 12.8 + in groups of 3+ +0.0013.
```

Compare the two figures. The annotated legend says which marks are exact for every model ("on its
own", "+ in pairs") and which only inside the hybrid rule's class (the net bar; the groups-of-3+ lane,
which "carries the error"). The card gives the verdict and the remedy. Note also the third lane: in
this model the groups of 3+ pull every bar back (cool hatch), and the tail row of 24 features is
larger than any single bar; it is a net bar only, its parts summed in the notes.

### Where did the guarantee words go?

The guarantee labels and the verdict are not drawn into a figure by default: they are in its
**notes**, and in the figure only with `annotations=True`.

Say it plainly: **a clean figure of a warned explanation carries no warning.** The clean bars above
look just like those of an explanation without a warning. So when a figure leaves your notebook, take the
notes with it:

- in a report or a paper, put `fig.notes` (or at least its "Guaranteed" and verdict lines) in the
  caption or the methods section;
- when the figure travels on its own (a slide, a chat message), draw it with `annotations=True`;
- in code, check `expl.verdict.status` (or `es.warned` for a set) before you present the values.

The Python warning (`ShapcubWarning`) that an explanation raises when a check fires is unchanged.

### Rounding-level numbers print as 0

A number smaller than 100 times its rounding floor (the expected floating-point noise for this
model) is printed as `0` and not drawn. listing id and photos, which the model ignores, show 0 in
every view. The converse does not hold: outside the exactness class, a feature the model ignores
need not print 0, because the adjustment that makes values add up gives every feature a share of the
gap. Small values are not evidence about whether the model uses a feature; "on its own" and "+ in
pairs" give such a feature 0 for every model.

### Values are adjusted to add up

By default (`adjust=True`) the values add up exactly to the prediction minus the reference average:
any gap left by the rule is spread equally over all features. The rule's own output is in
`expl.raw_values`. The table printed by `print(expl)` gives the gap (here +1.1e-13).

### Light and dark

`theme="auto"` (the default) picks the dark theme when the axes face colour of your matplotlib style
is dark; `theme="light"` and `theme="dark"` force one. The dark theme is a separate set of colours
chosen for a dark surface (lighter indigo, lighter ink, part tints mixed into the dark surface), not
an inverted light figure.

```python
with matplotlib.rc_context({"figure.facecolor": "#1e1e1e", "axes.facecolor": "#1e1e1e"}):
    fig = expl.plot.bars()
```

![The bars view in the dark theme](img/conv_dark.png)

### Drawing into your own axes

Every view takes `ax=` (a composite takes a sequence of axes, one per panel) and the views with an x
axis take `xlim=`. `shapcub.style.common_xlim([...])` returns one x range that covers several
explanations.

```python
from matplotlib.figure import Figure
import shapcub.style

fig = Figure(figsize=(14, 8), dpi=200, layout="constrained")
axes = fig.subplots(1, 2, sharex=True)
lim = shapcub.style.common_xlim([es[1], es[2]])
es[1].plot.bars(ax=axes[0], max_display=6, xlim=lim, notes=False)
es[2].plot.bars(ax=axes[1], max_display=6, xlim=lim, notes=False)
```

![Two rows drawn into a caller's figure with one x range](img/conv_own_axes.png)

In your axes shapcub draws the same title, legend and marks, sized to the axes. Things to know:

- The title, legend and row labels sit outside the axes. A figure made without a layout engine
  (`plt.subplots()` as is) is switched to constrained layout so that they get room; a figure that
  already has a layout engine keeps it. The image and text views never change your figure's layout
  engine (on axes placed with `fig.add_axes` constrained layout would move them): give their headers
  room, or create the figure with `layout="constrained"`.

- Give the axes room. Rows too low for the three lanes are drawn as net bars only (the notes say
  so); a figure 8 inches tall fits the lanes for 7 rows in each panel here.
- Each panel lays out its own header, so headers of neighbouring panels need not line up (above, the
  right legend wraps onto two lines).
- Draw every panel before you change the layout: the value labels are placed when a view is drawn.
- `common_xlim` pads the range as the views pad their own, so the values printed beside the bars fit.

### Saving and resolution

Every view returns a `matplotlib.figure.Figure` and never draws through pyplot. Figures are created
at 200 dpi, so `fig.savefig("bars.png")` is sharp without arguments. In Jupyter the returned figure
displays once, at its logical size: about twice as sharp as a default matplotlib figure, not larger.
In a script, call `fig.savefig(...)`, or pass `show=True` to display it. The figures are designed for
a width of about 900 pixels on screen; for print, save as PDF or SVG.

**Figures for a paper.** Pass `width=` in inches to any view, e.g. `expl.plot(width=6.5)` for a
page or `es.plot.importance(width=3.3)` for one column of a two-column paper. The figure is exactly
that wide and the type keeps its size (no text below 7 pt), so it can be included at 100 % without
shrinking: bars get shorter, long labels are cut in the middle (full in the notes), legends wrap and
two-panel views stack their panels. The summary, the beeswarm and the interaction view need at least
4.5 in; a width a view cannot hold raises a ValueError that names its smallest width. `width=` sets
only the width; two more options make the figure shorter. `compact=True` (the local views, and the
global views with a row per feature or a list of pairs) draws the rows at the least height that keeps
every text legible and apart: bar rows with lanes at 70 % of their height, thinner bars and lanes,
tighter spaces between title, legend and panels, and no smaller text. `title=False` (every view)
leaves out the title and subtitle and gives their space back; the paper's caption carries them, and
the notes still print them. For a figure in a paper: `expl.plot(width=6.5, compact=True,
title=False)`. Here it is 7.2 in tall instead of 9.5 in:

![The composite for a paper: 6.5 in wide, compact rows, no title](img/local_paper.png)

The font is Inter if installed, else Helvetica Neue, Helvetica, Arial, Liberation Sans, and finally
DejaVu Sans (always available with matplotlib). Every layout is tested with DejaVu Sans. Long feature
names are shortened in the middle ("nativ…untry") and given in full in the notes.

---

## One prediction

### Composite: `expl.plot()`

```python
expl.plot()
```

![Composite view of one prediction](img/local_composite.png)

**How to read it.**

1. The title gives the prediction (594) and the reference average (398); the subtitle gives the
   difference (+196 in all), printed with the same decimals as the two levels. The table from
   `print(expl)` gives it to four decimals (+195.6589).
2. The top panel is the [bars view](#bars-explplotbars).
3. The bottom panel, "Largest pair interactions", is the [pair ledger](#pair-ledger-explplotledger).
   Both panels share the x axis (same zero and scale), each with its own axis title.
4. The method, the guarantees, the verdict and the 60-word text are in the notes printed with the
   figure; `annotations=True` draws them.

**What it does not show.** Each panel's own limits are listed in its section below.

**Options.** `max_display`, `split` (bars), `top`, `share` (ledger), `xlim`, `annotations=True`,
`notes=False`, `ax=` (two axes).

### Bars: `expl.plot.bars()`

```python
expl.plot.bars(max_display=12)          # 12 rows, so that renovated and building age are drawn
```

![Bars view: net contribution with its three lanes](img/local_bars.png)

**How to read it.**

1. **Thick bar**: the feature's contribution, from 0, warm to the right (raises the prediction),
   cool to the left (lowers it). The bold signed number at its end is the value. Rows are sorted by
   |value|. Each row label gives the feature's name and, in muted ink, its value in this row
   ("size (m²)  131").
2. **Three thin lanes** under the bar, as described in
   [the conventions](#the-thick-bar-and-its-three-lanes):
   - **on its own** (solid): the change in the prediction when only this feature takes the row's
     value and all others stay at the background (exact for every model);
   - **+ in pairs** (lighter tint): the feature's half of each pair effect measured with all other
     features absent (exact for every model);
   - **+ in groups of 3+** (lightest tint, hatched): the rest. It is the only part that can carry
     error.
3. **"2 other features"**: the features beyond `max_display`, summed, with a muted label. Here the
   two left out are the ignored features, which sum to 0; the composite above (10 rows) shows a
   non-zero tail.

In this example the split matches the formula. School score acts alone: one solid lane. Size and
distance have a pair lane from their pair. Garden, view and parking each have a small hatched lane
(+1.2 each in the table) from their group of three. **renovated = 1** is the instructive row: on its
own it adds +0.2 (too small to draw, so a tick, and listed in the notes), but its pair share is
−6.2, so its value (−6.0) comes almost entirely from its interaction with building age; its pair lane
is cool. Building age shows the reverse: +7.7 on its own, −6.2 from the pair, +1.4 in all.

**What it does not show.**

- Which features a feature interacts with. Use the ledger.
- How large the error is. The hatched lane is the remainder, not an error bar. Inside the exactness
  class it is exact; outside, it holds the error together with real higher-order effects, and the
  figure cannot tell them apart.
- Anything about other rows or about causes. A value describes the model's output for this row
  against this background, not an effect in the world.
- The split is one of several possible ones: it measures pairs with all other features absent. The
  context view shows the other end.

**Options.** `max_display=10`, `split=False` (net bars only), `xlim`, `ax`, `theme`, `annotations`,
`notes`.

### Pair ledger: `expl.plot.ledger()`

```python
expl.plot.ledger()
```

![Pair ledger: pair effects with others absent and present, and the pair index](img/local_ledger.png)

A **pair effect** is how much more (or less) two features change the prediction together than
separately. The ledger lists the leading pairs, sorted by |pair index|; its title names the
strongest.

**How to read it.** Each pair is a dumbbell, coloured by direction:

1. **Open circle**: the pair effect with all other features absent (at the background). Exact for
   every model.
2. **Filled circle**: the pair effect with all other features present (at the row's values). Exact
   for every model.
3. The **grey stem** between them: how much the pair effect depends on the other features. Its
   length is the net effect of the larger groups that contain the pair.
4. **Ink tick**: the pair index (the Shapley interaction index of the pair), an average of the pair
   effect over contexts. Its guarantee is "exact if interaction order <= 3" (in the notes).
5. The three right-aligned columns print the open circle ("absent"), the filled circle ("present")
   and the tick ("index", bold). A pair whose ends have opposite signs shows two colours.
6. The last line sums the pairs not shown.

Read against the formula: building age × renovated and size × distance are pure pairs, so open and
filled circles coincide. view × parking runs from +7.2 (others absent) to +11 (others present): the
difference comes from garden, the third member of their group. The 86 other pairs sum to 0.

**What it does not show.** Groups of 3 or more by name: a stem says that a larger group is at work,
not which one. Outside the order-3 class the tick is an estimate without a bound. Pairs below the
cut (`top`, `share`) are only summed.

**Options.** `top=8` (most pairs), `share=0.9` (stop once the shown pairs reach this share of the
total |index|), `xlim`, `ax`. When no pair is above rounding level, the ledger says so in one line.

### Context view: `expl.plot.context()`

```python
expl.plot.context()
```

![Context view: each feature alone and in full context](img/local_context.png)

**How to read it.**

1. **Open circle**: the feature's effect on its own, all other features absent (the first lane of
   the bars).
2. **Filled circle**: the effect in full context, all other features present: the change when only
   this feature is switched from the background to the row's value.
3. Each circle takes the colour of its own direction; the **grey stem** between them is the total of
   all interactions involving the feature. No stem (one circle covers the other) means the feature
   acts alone in this row.
4. The columns at the right print both ends ("on its own", "in context", bold). Rows are sorted by
   |interactions| + |alone|. Both ends are exact for every model.

Here building age is +7.7 on its own (warm) and −4.8 in full context (cool): with renovated present,
its effect changes sign. Renovated goes from +0.20 to −12.

**What it does not show.** The value itself (it is not, in general, the midpoint). Which partner
causes the stem (use the ledger).

**Options.** `max_display=10`, `xlim`, `ax`.

### Waterfall: `expl.plot.waterfall()`

```python
expl.plot.waterfall()
```

![Waterfall from the reference average to the prediction](img/local_waterfall.png)

**How to read it.**

1. Top-down: the first row, **reference average** (bold, ink tick, 398), the last row,
   **prediction** (bold, ink tick, 594).
2. Each step is one feature's contribution, starting where the previous step ended, in the order of
   the bars, warm when it raises the prediction and cool when it lowers it, rounded at the end where
   it arrives. Hairline connectors join the steps; the signed number is printed beside each.
3. "4 other features" is the summed tail, with a muted label.
4. The steps add up exactly to the difference. With `adjust=False`, a final grey step shows the
   rule's gap.

The x axis is the prediction itself, so it need not start at 0.

**What it does not show.** The split into alone, pairs and groups. The order of steps is a display
choice: it does not mean one feature acts "before" another.

**Options.** `max_display=10`, `xlim`, `ax`.

---

## A data set

The global views reduce the stored results of `es = ex(X_test)`. They cost no model call. Rows are
named by the index of the explained frame (here 1000 to 1299). Their notes give the 80-word text of
the set (`es.text()`) and the set verdict ("No row was warned" here).

### Set composite: `es.plot()`

```python
es.plot()
```

![Importance beside the beeswarm](img/global_summary.png)

**How to read it.** Left, under "Mean |contribution|": the [importance view](#importance-esplotimportance).
Right, under "Contribution in each row": the [beeswarm](#beeswarm-esplotbeeswarm), on the same
feature rows. One legend row covers both panels: slate for the bars and their parts, the interval
whisker, and the teal key for the feature value. The notes add which neighbours are tied (here crime
rate ≈ heating; building age ≈ floor; renovated ≈ parking ≈ garden).

**Options.** `max_display`, `split`, `ci`, `rows`, `features`, `highlight`, `xlim`, `annotations`,
`notes`, `ax=` (two axes).

### Importance: `es.plot.importance()`

```python
es.plot.importance()
```

![Reliance with its three parts and intervals over rows](img/global_importance.png)

**Reliance** is the mean |contribution| over rows: how much the output moves with the feature. It is
not importance for accuracy. It has no sign, so it is drawn in **slate**, not in the direction
colours.

**How to read it.**

1. **Thick slate bar**: the reliance, with its value in bold. The title names the features that
   move the prediction most.
2. **Lanes** in slate shades (solid, lighter, hatched): each row's split is turned so that its value
   points right, then averaged. The three parts add up to the reliance. They can be negative and can
   cancel across rows.
3. **Whisker**: a 95% bootstrap interval over rows (an ink hairline with caps, knocked out where it
   crosses its bar). It shows how much the mean would move with another sample of rows from the same
   population. It is not an estimation error.
4. Beyond `max_display`, a muted row "N other features" gives the largest reliance among them.

**Ties.** Two neighbours whose paired difference has an interval that contains 0 cannot be ranked
apart. The clean figure does not mark them: the notes list them ("crime rate ≈ heating; …"), and
`annotations=True` draws a bracket marked ≈ at the right. Overlapping whiskers are not the
criterion. With `annotations=True` a dotted line also marks the **gap share** when some rows have an
efficiency gap above rounding level: reliance below it is no evidence that the model uses the
feature. (No row has one here.)

Here renovated has almost no solid lane and a full pair lane: across the 300 rows it acts through
its pair with building age. `es.to_pandas("importance")` gives the numbers: alone 0.06, pairs 5.17.

**What it does not show.** The direction of the effects (use the beeswarm). Absolute sizes of the
parts, which can cancel in the mirrored average: they are in `es.to_pandas("importance")`
(`mean_abs_alone`, ...). Whether the guarantee holds (the notes).

**Options.** `max_display=20`, `split=False`, `ci=None` (no whiskers, no ties), `rows=` (for
example `rows=~es.warned`), `features=`, `highlight=`, `xlim`, `ax`.

### Beeswarm: `es.plot.beeswarm()`

```python
es.plot.beeswarm()
```

![Beeswarm: one dot per row and feature](img/global_beeswarm.png)

**How to read it.**

1. One **dot** per row, at the feature's contribution in that row, on the x axis. Rows of the figure
   are in importance order.
2. Vertical spread shows how many rows have similar contributions (the swarm never clips points).
3. **Colour** is the feature's value, not the direction. For numbers, its rank within the feature on
   a teal ramp, light (low) to dark (high), with the key "feature value low ▬ high" in the legend
   row. For categories, a key at the right of the row lists up to five categories in their own
   colours, ordered by mean contribution; other categories and missing values are grey.

Size: large homes (dark) sit right. Distance: far (dark) sits left. Heating: four tight clusters,
one per category, because heating acts alone.

**What it does not show.** Interactions: a wide swarm can come from the feature's own nonlinearity
or from interactions. Use the dependence view. Colour is a rank, not the raw value.

**Options.** `max_display=20`, `rows`, `features`, `highlight`, `xlim`, `ax`.

### Dependence: `es.plot.dependence(feature)`

```python
es.plot.dependence("size (m²)", show_pair=True)
```

![Dependence of size, coloured by distance, with the pair panel](img/global_dependence.png)

**How to read it.**

1. **Dot**: one row, at the feature's value (x) and its contribution (y).
2. **Ink line "on its own"**: the feature's effect on its own (exact for every model), through the
   observed values, labelled at its end. The vertical gap from the line to a dot is the part that
   comes from the feature's interactions (the legend says so).
3. **Colour**: the value of the **colour partner**, the feature with the largest mean |pair index|
   with this one, on the teal ramp (2nd to 98th percentile). The subtitle names it; the notes give
   its score.
4. **Pair panel** (`show_pair=True`): each row's pair index for the feature and its partner, on the
   same x axis.

Size is linear on its own (the line). The dots fan out around it by distance: for large homes, near
ones (light) sit above the line and far ones (dark) below; for small homes it is the other way. The
pair panel shows near and far homes swapping sides of zero between small and large sizes.

For a categorical feature, the x axis lists the categories ordered by mean contribution:

```python
es.plot.dependence("heating")
```

![Dependence of heating, a categorical feature with no partner](img/global_dependence_heating.png)

Each category's rows are spread side by side in its column, and the effect on its own is a short ink
dash at the column's centre (markers only: no line runs through the dots). Heating has no pair above
rounding level, so there is no colour partner (the dots are slate and the notes say why), and the dots
lie at the level of their dash: heating acts alone.

**What it does not show.** Interactions with features other than the partner. That the partner
causes the spread: the choice uses the pair index, under its own guarantee. Points of a category
whose values are equal (or differ only by rounding) are spread side by side, one position per row.

**Options.** `color="auto"` | a feature name | `None`, `show_alone=True`, `show_pair=False`,
`rows`, `highlight`, `xlim`, `ax`.

### Interaction matrix and top pairs: `es.plot.interactions()`

```python
es.plot.interactions()
```

![Matrix of mean absolute pair index with the top pairs](img/global_interactions.png)

**How to read it.**

1. **Tile**: the mean |pair index| of two features over the rows, on the slate ramp (light = 0, dark
   = the largest; the key is in the legend row). The matrix is a lower triangle. Tiles at or above
   45% of the largest carry their number when all of those numbers fit their tiles; otherwise no
   tile does and the Top pairs list carries the numbers. `annotations=True` numbers them all.
2. **Top pairs** beside the matrix (below it beyond 20 features): slate bars of mean |pair index|, value in
   bold, then two columns: **mean index** (signed) and **same sign**, the share of rows where the
   index has its more common sign.

The three known structures stand out: size × distance (20), building age × renovated (10), and the
three pairs of garden, view and parking. Size × distance has mean |index| 20 but a mean of +3.5 and
the same sign in 57% of rows: it is large in each row, but its sign changes from row to row, so the
signed mean is small. Every other tile is 0.

**What it does not show.** Groups of 3 or more as such. The direction of a pair in a given row (use
`kind="signed"`, which colours the tiles by direction, or the dependence pair panel). Reliance per
feature (use importance).

**Options.** `kind="abs"` | `"signed"` | `"both"`, `max_display=20`, `top=10`, `rows`,
`highlight` (rings the row's three largest pairs), `ax`.

### Average waterfall: `es.plot.waterfall()`

```python
es.plot.waterfall()
```

![Average waterfall over all rows](img/global_waterfall.png)

**How to read it.** As the local waterfall, with means: from the reference average to the average
prediction, one step per feature's mean contribution, warm or cool by its sign. Steps are sorted by
|mean contribution|, not by reliance. The subtitle warns that contributions of opposite sign cancel.

**What it does not show.** Size. Contributions of opposite sign cancel: size has reliance 66 but a
mean step of +12. Use importance for size.

**Options.** `rows=` (a cohort), `label=`, `max_display=10`, `highlight`, `xlim`, `ax`.

### Compare rows: `es.plot.compare(rows)`

```python
es.plot.compare([0, 1, 2])
```

![Local bars of three rows side by side](img/global_compare.png)

**How to read it.** The bars view of each row (thick bar and three lanes, direction colours), with
one shared x axis and one feature order (the union of the rows' top features). Each panel head names
the row, its prediction and its difference; each panel has its own direction cue. Row labels are
names only, since each panel has its own values.

**What it does not show.** The rows' feature values (use `es[i].plot.bars()`). More than six rows
(use importance or the beeswarm).

**Options.** `max_display=10`, `ax`.

### Group difference: `es.plot.group_difference(mask)`

```python
near = (X_test["distance (km)"] < 5).to_numpy()
es.plot.group_difference(near, names=("within 5 km", "5 km or farther"))
```

![Mean contribution in one group minus the other](img/global_group_difference.png)

**How to read it.**

1. **Bar**: mean contribution in the first group minus mean contribution in the second (the
   subtitle gives the group sizes). The cue at the zero line names the direction: "← higher for 5 km
   or farther | higher for within 5 km →", and the colour follows it.
2. **Whisker**: 95% bootstrap interval over rows, resampled within each group.
3. A value printed in **muted** ink has an interval that includes 0; the legend row states the rule
   once.

Distance contributes +59 more in the near group, as the formula says. The size bar (+9.3) is muted:
its interval crosses 0, so in this sample the two groups cannot be told apart on size. Garden (−1.5)
is in ink: its interval excludes 0.

**What it does not show.** Why the groups differ: features are correlated with the grouping, and a
difference in contributions is not a causal effect of group membership.

**Options.** `names=("group A", "group B")`, `max_display=20`, `ax`.

### Highlight one row in the population

```python
es.plot(highlight=pos)                 # pos: position of the row in the set
```

![The explained row highlighted in the set composite](img/global_highlight.png)

**How to read it.** An ink ring marks the row on every feature, and a thin ink line joins its rings
from feature to feature. In the importance panel the ring sits at the row's |contribution| (the
legend: "row 1000: its |contribution|"); in the beeswarm it sits on the row's own dot.
`highlight=` works the same way in importance, beeswarm, dependence (ring, a line to the "on its own"
line and the row's name), interactions (rings on the row's three largest pairs) and the average
waterfall.

**What it does not show.** The row's split; use `es[pos].plot()` for the local views of that row.

---

Coming from shap or shapiq? See [coming_from_shap.md](coming_from_shap.md). The worked example on
Adult census is in [`examples/adult_census.py`](../examples/adult_census.py).
