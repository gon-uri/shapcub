# Explaining images

`shapcub.explain_image` explains one output of an image model on one image: how much each region of
the image (a *segment*) moved the output, which segments acted together, and when each number is
exact. This page is the reference: the calls, the players, the removal, the output, the cost, the
figures, the adapters and their licences, recipes and limits.
[Notebook 05](../notebooks/05_images.ipynb) walks through a full example.

The example on this page, with its figures and numbers, explains `microsoft/resnet-18` on
scikit-image's `chelsea` photo (see [Adapters and their licences](#adapters-and-their-licences)).

## What is explained, and what is exact

An image explanation is the explanation of a **game**, defined by three choices:

- the **players**: segments of the image, each a set of connected pixels, kept or removed together;
- the **removal**: what an absent segment looks like to the model (by default, a blurred copy of the
  image pasted into it);
- the **output**: which number of the model is explained (by default, the log-odds of the class the
  model predicts on the full image).

A *coalition* is a set of segments kept as in the image, the others removed. The model is evaluated
on the image of each planned coalition. Every guarantee holds "for the game defined by these players,
this removal and this output", and the echo and every note name the three. Another segmentation,
removal or output is another game, with other values.

Exact for every model:

- each segment's effect on its own (only that segment present) and in full context (only that segment
  absent);
- each pair's interaction with all other segments absent and with all other segments present; the
  same for any chosen triple (`expl.triple(i, j, k)`);
- every number, Shapley values and interaction indices included, when all coalitions are evaluated:
  with the default limit (`max_predictions=20_000`) that is up to 14 segments (4,096 images at the
  default k = 12).

With more segments the planner picks a cheaper rule (the hybrid). Its values are approximate on vision
models, whose outputs carry interactions of many segments at once, and the checks will often warn.

The two pair quantities with the others absent and present are known quantities: they are the two
contexts of the interaction detection step of Archipelago (Tsang, Rambhatla and Liu, NeurIPS 2020),
and the one with the others absent is the self-context interaction of MoXI (Sumiyasu, Kawamoto and
Kera, CVPR 2024). shapcub adds one planned set of model evaluations that gives all of them with
guarantee labels, the pair card and the figures.

## The calls

```python
import shapcub
from shapcub import image

model = image.from_transformers(net, processor)            # or image.from_torchvision(net, transform)
expl = shapcub.explain_image(model, photo)                 # 12 SLIC segments, blur, log-odds
expl                                                       # the echo: players, removal, output, verdict
expl.plot()                                                # composite figure
```

```python
players = image.players(image, method="slic", k=12, *, compactness=10.0, labels=None, masks=None,
                        leftover="nearest", patch=None, seed=0, grow=0,
                        names=None)                                         # -> ImagePlayers
expl = shapcub.explain_image(model, image, players=None, *, k=12, segmenter="slic", removal="blur",
                             baseline=None, output="log_odds", target=None, class_names=None,
                             batch_size=32, budget=None, method="auto", max_predictions=20_000,
                             noisy=False, seed=None, scores="logits")      # -> Explanation
```

`shapcub.explain_image` is `shapcub.image.explain`. The full signatures and options are in the
[API reference](api.md).

- **image**: an array (H, W, 3) or (H, W), uint8 or float in [0, 1], or a PIL image. A grey image is
  given to the model as three equal channels; an alpha channel is dropped with a note.
- **model**: any function `f(batch) -> scores`, with `batch` a float32 array (m, H, W, 3) in [0, 1]
  and `scores` of shape (m,) or (m, classes); logits by default (`scores="probability"` if it returns
  probabilities). It is called with exactly `batch_size` images every time.

The result is an ordinary `Explanation`: the table, `expl.text()`, the verdict, `expl.to_pandas()`,
`save` and `shapcub.load` work as for tabular models. `expl.media` holds the image, the label map, the
removal and output, and `expl.media.render(coalition)`, which returns any coalition's image exactly as
the model received it.

## Players: segments

`image.players` returns `ImagePlayers`: an integer label map (H, W) with values 0..n−1, the names
"segment 1".."segment n" numbered top left to bottom right by their centres, the method and its
parameters, and the fraction of pixels left over by masks. Its repr names them, for example
`ImagePlayers(12 SLIC segments (merged to exactly 12 from 49); 224 x 224 px)`.

| players | how | needs |
|---|---|---|
| `method="slic"` (default) | SLIC superpixels (`slic_zero`), then neighbours of similar colour merged until exactly `k` connected regions remain | scikit-image |
| `"felzenszwalb"`, `"quickshift"`, `"watershed"` | the same merge to exactly `k` after another over-segmentation | scikit-image |
| `method="grid"` | `k=(rows, columns)` or a square number of cells; ignores the content | nothing |
| `labels=` | any integer map of the image's size, relabelled; negative values mean "not covered" | nothing |
| `masks=` | a list of boolean masks, possibly overlapping or incomplete (see below) | nothing |
| `patch=p` | snaps any of the above to a p x p pixel grid by majority vote (models that cut the image into patches) | nothing |

**Masks.** They are painted largest first, so that smaller masks win where they overlap; masks smaller
than 0.1 % of the image are dropped. Pixels no mask covers go to the nearest segment
(`leftover="nearest"`, the default) or to one extra player called "rest" (`leftover="rest"`). The
fraction left over is stored and printed. A "rest" player that covers much of the image can carry a
large value that says little about any one region. Players are numbered by position, not in the order
of the masks: `players.params["mask_of_segment"]` gives, for each player, the index in `masks` it comes
from (`None` for "rest"); with `labels=`, `params["label_of_segment"]` gives the label value.

**Naming the players.** `names=` replaces "segment 1".."segment n" in every table, text and figure.
With `masks=` give one name per mask, in the order of the masks; with `labels=`, one per label value,
in increasing order. Each name stays on its own mask although the players are renumbered by position.
The "rest" player keeps the name "rest" unless you add one more name, last. A mask that gives no player
(too small, or hidden by smaller masks) drops its name, with a note. With a built-in method give the
names in player order, after looking at the segmentation (draw `players.labels`, or read
`players.anchors`). Names must be distinct and not empty.

```python
players = image.players(photo, masks=[cat_left, cat_right, door], leftover="rest", grow=2,
                        names=("left cat", "right cat", "door"))     # the rest player stays "rest"
```

**Masks stop short of the outline.** Segment Anything masks usually end 1-2 pixels inside an object's
outline. With `leftover="rest"` those pixels go to the "rest" player, which then contains a thin ring
around every object; when "rest" is removed, the blur turns that ring into a soft silhouette of each
object. An interaction "object × rest" then partly measures the object's own outline. `grow=g` dilates
every mask by g pixels before painting (smaller masks still win where they overlap; nothing goes outside
the image), so the outline belongs to the object. Look at `players.labels` (or the value overlay)
around the objects to choose g; 2 or 3 pixels closed the ring on the SAM masks we tried.

Growing does not remove the deeper issue: any removal leaves the object's outline as a shape the model
may still read. The blur leaves a silhouette, and "grey" or "mean" leave a patch in the object's shape.
The explanation is of the game defined by this removal, outline included.

**Choosing k.** Fewer, larger segments keep every number exact and the figures readable; more,
smaller segments localise better but, above 14, the values are no longer exact. The segmentation is
part of the game: its values describe these segments, not objects in the image.

## Removal: what an absent segment looks like

| `removal=` | an absent segment's pixels become | remark |
|---|---|---|
| `"blur"` (default) | a Gaussian blur of the whole image, sigma 5 % of the shorter side | adds the fewest new edges |
| `"mean"` | the image's mean colour | |
| `"grey"` | grey 0.5 | |
| `"black"` | black | a note says it: the fill draws the segment's outline, which the model can read |
| `baseline=img` | that image's pixels (same size) | `removal="baseline"` |
| a callable `fill(image, absent_mask) -> image` | its pixels where the mask is true | called twice on one coalition to check it is deterministic, unless `noisy=True` |

The removal changes the values. In [notebook 05](../notebooks/05_images.ipynb) the same 12 segments
under the four built-in fills keep the same two segments on top, but the order of the others and the
total (prediction minus reference) change. No removal is right in general: each asks a different
question. Report it with the values; shapcub prints it in the echo and every note.

## Output

For scores of shape (m, classes):

- `"log_odds"` (default): z_c minus the log-sum-exp of the other logits, for the target class c;
- `"logit"`: z_c;
- `"probability"`: the probability of c (the note about the probability scale applies: it saturates
  near 0 and 1 and adds interactions of its own).

The target class is fixed once, on the full image (the top class, or `target=` by position or name),
and never re-chosen for an image with segments removed. For scores of shape (m,) the number itself is
explained.

## Cost

With n segments and `max_predictions=20_000` (the default for images and text):

| n | method | model evaluations |
|---|---|---|
| up to 14 | all coalitions | 2^n (4,096 at n = 12) |
| 15 and more | the planner's rule (hybrid) | far fewer (528 at n = 16), with its label and checks |

Plus one call with the full image and the image with every segment absent before the plan (it fixes
the number of classes and the target; both scores are reused for those two coalitions) and one
separate call with the full image again, in a batch of copies of it (the repeatability check: a model
whose score depends on the other images of its batch, such as a network left in training mode, gives
another score there and the check fires). In the run above, 12 segments took 4,096 evaluations in 130
model calls of 32 images. Preview it before any model call:

```python
print(shapcub.plan(12, max_predictions=20_000))
```

`shapcub.plan(n)` is the plan of a game with n players: its method, coalitions and predictions are
those of `explain_image`, but its wording is tabular (features, background values) and it describes a
repeatability check in the same model call, where `explain_image` makes a separate one.

On a laptop, 4,096 images of 224 x 224 through a ResNet-18 took about 9 s on an Apple GPU (MPS); on a
CPU alone about two minutes. When the first model call says the whole run will take more than 10 s, a
line on stderr gives the estimate, then "about … left" lines follow; Ctrl-C stops the run and leaves
nothing behind.

**Large images.** Every coalition is rendered at the image's full size, `batch_size` images at a time:
a 4000 x 3000 photograph takes 4.3 GB per batch of 32 (a note says so), and on a laptop its 4,096
coalitions took 8 minutes and 11 GB through a classifier that shrinks every image to 224 x 224 anyway.
Resize the image to about the model's input size first, and segment that.

## Figures

All figures are clean by default; their notes (method, guarantee, verdict, the largest numbers in
words, and the players, removal and output) are printed under them; `annotations=True` draws the notes
into the figure, `notes=False` prints nothing. All take `width=`, `compact=`, `title=` and `ax=`. Each
returns a matplotlib Figure and does not draw through pyplot: save it with `expl.plot().savefig(path)`
(`plt.savefig` would save an empty figure).

### The composite: `expl.plot()`

![The photo beside the value overlay, then the four largest pair interactions with thumbnails](img/image_composite.png)

- Left, the image as the model sees it. Right, the **value overlay**: the image greyed and lightened,
  each segment filled in its direction colour (warm raises the output, cool lowers it) with opacity
  0.6 · |value| / largest |value|, white hairline boundaries, a numbered chip per segment.
- Below, the largest pair interactions: the dumbbell joins the interaction with the others absent
  (open end) and present (filled end); the tick is the pair index; the columns repeat the numbers;
  the thumbnail outlines the two segments. `triples=True` adds the largest three-way interactions.
- Here the overlay shows segments 9, 2 and 10 raising the log-odds of 'tiger cat' most (+2.3, +2.2,
  +1.2 in the notes), and the largest pair, segment 1 × segment 2, has +5.6 with the others absent
  and +0.43 with them present.

**Not to conclude:** a strong fill says the score changed when this segment was blurred, in this game;
not that the model "looks at" it, nor that it matters under another removal. A pale segment can still
sit in a large pair. Pair numbers are not shares of a value.

### Links: `expl.plot.links()`

![The largest pair indices as links between segment chips over the greyed photo](img/image_links.png)

Line width is |pair index|, colour its sign. Only pairs above the rounding level and above 10 % of the
largest are drawn (at most 8); the list beside the image gives their values. An unlinked pair may still
interact a little.

### The pair card: `expl.plot.pair(i, j)`

![Two rows of four images: the pair's coalitions with the others absent and present, each with its log-odds](img/image_pair.png)

Top row: every other segment absent; bottom row: every other segment present. From left to right:
neither, only the first, only the second, both, each exactly as the model received it, with its output.
Solid outlines are members present, dashed ones members absent. The row's interaction is
`both − only a − only b + neither`: here −2.376 − (−5.367) − (−8.931) + (−6.370) = +5.6 on top. The
eight images were all evaluated by the plan; drawing the card costs no model call.
`expl.plot.triple(i, j, k)` does the same with eight cells per row. The row interactions and the pair
index are printed with the decimals of the cell outputs. Players you named ("left cat") title the
cells by name ("only left cat"); in the overlay and the links the chips keep their numbers and the
legend row keys the named ones ("5 left cat").

**One pair under several outputs.** Two questions about one photo give two explanations of the same
image, players and removal; `shapcub.compare_cards([expl_yes, expl_count], ("left cat", "right cat"),
labels=["Q1 'Is there a cat?'", "Q2 'How many cats?'"])` stacks their pair cards with a heading each
(label, output, pair index) and one key; it refuses explanations that differ in anything but the output.

The tabular views also work, with segment names: `expl.plot.bars()`, `.waterfall()`, `.ledger()`,
`.context()`. [Reading the figures](reading_the_figures.md) explains them.

## Adapters and their licences

| adapter | what | licence of the code |
|---|---|---|
| `image.from_torchvision(model, transform=None, *, device=None, batch_size=32, half=False)` | a `torch.nn.Module`; `transform` acts on a float tensor (m, 3, H, W) in [0, 1] (for example `weights.transforms()`) | torch and torchvision: BSD-3 |
| `image.from_transformers(model, processor=None, *, device=None, batch_size=32, half=False)` | a Hugging Face image classifier and its image processor; class names from `id2label` | transformers: Apache-2.0 |
| `image.sam_masks(image, model_id="facebook/sam-vit-base", ...)` | masks from Segment Anything, through the `transformers` mask-generation pipeline, for `players(masks=)` | transformers: Apache-2.0 |

Both classifier adapters run the network in evaluation mode under `torch.inference_mode()`, pick
"cuda", else "mps", else "cpu", and give every forward pass exactly `batch_size` images (the last batch
padded), so an image's score does not depend on the images that share its batch. They move the model
to the device and set evaluation mode in place. `half=True` runs in float16 (faster on GPUs; rounding
of about 1e-3 relative in the outputs); it converts the model's weights to float16 in place, and the
logits come back as float16, so the checks use the 16-bit rounding level. A model already in 16 bits
needs `half=True` (or `model.float()`); the adapter says so. Pass the adapter's `batch_size` to
`explain_image` too: a smaller one pads every forward pass (a note says so).

**Weights.** Check the licence of the weights you load, not only the code; shapcub's own examples use
only permissive ones:

| weights | used in | licence (model card) | size |
|---|---|---|---|
| `microsoft/resnet-18` (ImageNet-1k classifier) | notebook 05, these figures | Apache-2.0 | 47 MB |
| `facebook/sam-vit-base` (Segment Anything ViT-B) | `sam_masks` default, notebook 05 if cached | Apache-2.0 | 375 MB |
| `Zigeng/SlimSAM-uniform-77` | a smaller `sam_masks` checkpoint | Apache-2.0 | 39 MB |

To put weights on disk once (Hugging Face hub):

```python
from huggingface_hub import snapshot_download
snapshot_download("microsoft/resnet-18",
                  allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])
```

## Recipes

**Explain exactly the pixels the network sees.** Image processors usually resize and crop. Do that
step once yourself and turn the processor's resizing off, so that the segments are drawn on the model's
input (otherwise, segments outside the crop get exactly 0):

```python
processor = AutoImageProcessor.from_pretrained("microsoft/resnet-18", do_resize=False)
model = image.from_transformers(AutoModelForImageClassification.from_pretrained("microsoft/resnet-18"),
                                processor)
# photo: resized so that the shorter side is 256, then the central 224 x 224 square
expl = shapcub.explain_image(model, photo)
```

**A plain function.** Any `f(batch) -> scores` works; it is your job to make it deterministic and
independent of the batch it is called with.

**Masks from Segment Anything** (Apache-2.0):

```python
masks = image.sam_masks(photo, pred_iou_thresh=0.7, stability_score_thresh=0.8)
players = image.players(photo, masks=masks[:11], leftover="rest", grow=2)  # the 11 largest + "rest" = 12
```

**Masks from a YOLO segmentation model (your code; not part of shapcub).** Ultralytics YOLO and its
weights are licensed AGPL-3.0, so shapcub neither imports nor downloads them, not even optionally. If
that licence suits your project, run the model yourself and pass its masks:

```python
# your code, under the Ultralytics licence (AGPL-3.0)
from ultralytics import YOLO
result = YOLO("yolo11n-seg.pt")(photo_uint8)[0]
masks = [skimage.transform.resize(m, photo_uint8.shape[:2], order=0) > 0.5
         for m in result.masks.data.cpu().numpy()]
players = shapcub.image.players(photo_uint8, masks=masks, leftover="rest")
```

The same holds for FastSAM (AGPL-3.0).

**A vision-language model (a recipe, not a supported adapter).** A model that answers questions
about an image can be explained through a plain function: for a fixed question, the score of an image
is the log-odds of one answer token against all other tokens at the first position of the reply (its
next-token logit minus the log-sum-exp of the others). The arithmetic, from a row of logits:

```python
import numpy as np

def answer_log_odds(logits, answer_id):
    """Log-odds of token answer_id against all other tokens, for each row of next-token logits."""
    z = np.asarray(logits, dtype=np.float64)
    others = np.delete(z, answer_id, axis=-1)
    top = others.max(axis=-1)
    return z[..., answer_id] - (top + np.log(np.exp(others - top[..., None]).sum(axis=-1)))
```

The scorer below is written for a `transformers` image-text-to-text model with a chat template. It
depends on the model's processor (how it takes images, how many image tokens it makes, how the answer
is tokenized), so check each step on your model. It gives every forward pass the same number of images
(the last batch is padded with copies) and every image the same prompt (same image size, so the same
number of image tokens and no padding), and runs in float32:

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

class AnswerScorer:
    """f(batch (m, H, W, 3) in [0, 1]) -> (m,): log-odds of `answer` as the first token of the reply."""

    def __init__(self, model, processor, question, answer, batch_size=8):
        self.model, self.proc, self.batch_size = model.eval(), processor, batch_size
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        self.prompt = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        ids = processor.tokenizer.encode(answer, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{answer!r} is {len(ids)} tokens; choose an answer of one token")
        self.answer_id = ids[0]

    def __call__(self, batch):
        out = []
        for s in range(0, len(batch), self.batch_size):
            b = batch[s:s + self.batch_size]
            k = len(b)
            b = np.concatenate([b, np.repeat(b[-1:], self.batch_size - k, axis=0)])   # fixed batch size
            imgs = [np.round(np.asarray(x) * 255).astype(np.uint8) for x in b]
            inp = self.proc(text=[self.prompt] * len(imgs), images=imgs, return_tensors="pt")
            assert bool(inp["attention_mask"].all()), "the prompts were padded"
            inp = {key: v.to(self.model.device) for key, v in inp.items()}
            with torch.inference_mode():
                z = self.model(**inp).logits[:, -1].float().cpu().numpy()
            out.append(answer_log_odds(z, self.answer_id)[:k])
        return np.concatenate(out)

model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float32).to(device)
f = AnswerScorer(model, AutoProcessor.from_pretrained(model_id), "Is there a cat? Answer yes or no.", "yes")
expl = shapcub.explain_image(f, photo, players, batch_size=f.batch_size,
                             output_name="log-odds of 'yes' as the first token of the reply")
```

The answer must be one token as the reply starts it (some tokenizers have "yes" and " yes"; compare
with the token the model generates on the full image). Each forward pass takes the question again;
the cost is 2^n images for n players up to 14.

**The probability scale from a stored explanation.** An explanation of log-odds holds the output of
every evaluated coalition. When all coalitions were evaluated (`expl.method == "enumeration"`, up to
14 players by default), the explanation on another scale is a function of that table, with no model
call. For log-odds, the probability of the target is `1 / (1 + exp(-log-odds))`:

```python
S, v = expl.coalition_table()                     # every coalition and its log-odds
assert len(S) == 2 ** S.shape[1], "not every coalition was evaluated"
table = {row.tobytes(): p for row, p in zip(S, 1 / (1 + np.exp(-v)))}

def game(coalitions):
    return np.array([table[row.tobytes()] for row in np.asarray(coalitions, dtype=bool)])

prob = shapcub.explain_game(game, S.shape[1], feature_names=list(expl.feature_names),
                            output_name="probability of the target class", output_kind="probability")
```

`prob` has the values, pairs and checks on the probability scale, the same as
`explain_image(..., output="probability")` would give. What is lost: it is the explanation of a game,
not of an image, so it has no image, label map or removal, and the image figures (overlay, links, pair
card) are not available; the tabular figures (`bars`, `waterfall`, `ledger`) work. With a cheaper rule
(more than 14 players) the table lacks coalitions and the model must be called again.

**A vision transformer.** Give `patch=16` (its patch size) so that segment boundaries follow the patch
grid; removal replaces pixels (tokens are not dropped).

**Save and load.** `expl.save(path)` stores the image, the label map and the outputs; a loaded
explanation draws every figure and, for a built-in removal, renders any coalition again. A callable
fill is not saved. An image read from 8-bit pixels is stored as its 8-bit pixels and the label map in
the smallest integer type, so the file is about 4 bytes per pixel (4 MB at 1,024 x 1,024) and loads
back bit for bit. `expl.triple(i, j, k)` works after loading when all coalitions were evaluated; after
a cheaper rule it needs the model, which is not saved.

## Limits

- The values describe the game: these segments, this removal, this output. They do not show what the
  model "attends to", and they change with each of the three.
- Above 14 segments (default limit) the values and pair indices are approximate, without error bound;
  `alone`, `pairs` and the pair values with the others absent and present stay exact.
- Removing a segment makes an image the model never saw in training; every removal has this problem in
  some form.
- Determinism is assumed: a model whose output changes between two calls on the same image is caught
  by the repeatability check, which then labels the numbers "not repeatable: no guarantee". A GPU
  model can differ in its last bits between batch sizes; the adapters fix the batch size for this
  reason.
- Learned segmenters (SAM and the like) give masks that depend on the checkpoint and its version; the
  guarantee is for the stored segmentation.
- Triples evaluated after the explanation with a cheaper rule add model calls that `expl.n_model_calls`
  does not count (the notes say so).
