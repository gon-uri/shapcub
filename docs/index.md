# shapcub documentation

`shapcub` computes Shapley values from a fixed, planned set of model evaluations and says, for every
number, when it is exact. This page maps the documentation and suggests a reading order. The
[README](../README.md) has the quick start, installation and a short "Is it for my problem?" table.

The name is short for *Shapley cubature*: the library's core methods are cubature rules, which the
page [The rules](rules.md) describes.

## The pages

| page | what it answers |
|---|---|
| [README](../README.md) | What shapcub gives you, the three-line quick start, when to use something else, install. |
| [What is guaranteed](guarantees.md) | What each guarantee label means, which parts are exact for every model, every check the verdict can print and what it cannot prove; ends with the paper's statements in words. |
| [Choosing a method](choosing_a_method.md) | How the plan picks a method before any model call, what each method costs, how to steer it (`budget=`, `goal=`, `assume_order=`, `noisy=True`, `max_background`, `interactions=False`, `groups=`), and when to use something else. |
| [Reading the figures](reading_the_figures.md) | Every figure, one prediction and a data set: what colour means, the thick bar and its three lanes, the clean figure and its printed notes (`annotations=True` draws them), then for each view the call, a walk through its marks, what it does not show, the options. |
| [Explaining images](images.md) | Image models: segments as players, the removal (blur, mean, grey, black, your own), the output, the cost, the overlay, links and pair card, the adapters for PyTorch and Hugging Face with the licences of their weights, masks from segmentation models, limits. |
| [Explaining text](text.md) | Text models: words, sentences or spans as players, mask / delete / placeholder removal, classifiers and generative models (the probability of a fixed answer), the highlighted text, arcs and pair card, adapters and licences, limits. |
| [Coming from shap or shapiq](coming_from_shap.md) | The map from shap's and shapiq's calls to shapcub's, evidence that both compute the same quantity, what differs, and moving results both ways. |
| [FAQ](faq.md) | Short answers: warnings, "No warning", differences from KernelExplainer, PyTorch and plain functions, the background, run time, interaction values, error messages. |
| [API reference](api.md) | Every public function, class and method, generated from the docstrings (`help()` shows the same text). |
| [The rules](rules.md) | For mathematical readers: the cubature rules with their costs, formulas and error constants, the strength-5 arrays, the shapiq wrappers. |

Hands-on material:

| notebook or script | what you learn |
|---|---|
| [01 Quick start](../notebooks/01_quickstart.ipynb) | Explain one prediction; read the figure, table, text and verdict; the plan; probability or log-odds; groups and categorical columns; save and hand over to `shap`. |
| [02 Interactions](../notebooks/02_interactions.ipynb) | The split into on its own / in pairs / groups of 3+, the pair ledger, which numbers are exact for every model, pairs over a data set, shapcub's pair index next to shapiq's. |
| [03 Explaining a data set](../notebooks/03_explaining_a_dataset.ipynb) | Plan and run a few hundred rows of Adult census, read the global figures and what they do not support, checkpoints and resume. Needs the cached Adult census copy (see the README). |
| [04 Guarantees and limits](../notebooks/04_guarantees_and_limits.ipynb) | The labels against brute-force Shapley values, a wrong answer with no warning, noisy and threshold-like models, budgets, sampling at equal cost, tree algorithms. |
| [05 Images](../notebooks/05_images.ipynb) | A pretrained image classifier (ResNet-18) on a photo: segments, one call, every figure mark by mark, a pair card and a triple, four removals side by side, a grid and masks, probability against log-odds, the checks above 14 segments, cost. Needs cached weights (the notebook says which). |
| [06 Text](../notebooks/06_text.ipynb) | A sentiment classifier on short sentences (a negation, an intensifier), the figures, a triple, sentences as units, and a small generative model explained through the probability of a fixed answer. Needs cached weights. |
| [examples/adult_census.py](../examples/adult_census.py) | One script, top to bottom: a classifier on Adult census, one prediction and 300 rows, every figure; its [printed output](../examples/adult_census/output.txt). |

Every output shown in the guides and the notebooks is real: it is what the code shown printed or
drew when it was run.

## Suggested reading order

**If you use shap and want to explain a model** (no proofs needed):

1. [README](../README.md): the quick start, the figures and "Is it for my problem?".
2. [Notebook 01](../notebooks/01_quickstart.ipynb): one prediction, end to end.
3. [Reading the figures](reading_the_figures.md): what each mark means, where the guarantee words went, and
   what not to conclude.
4. [Notebook 03](../notebooks/03_explaining_a_dataset.ipynb): a whole data set.
5. [What is guaranteed](guarantees.md), up to "What the checks cannot do": the labels and the
   verdict in plain words.
6. As needed: [Coming from shap or shapiq](coming_from_shap.md), [Choosing a method](choosing_a_method.md),
   [FAQ](faq.md), [Notebook 02](../notebooks/02_interactions.ipynb) on interactions,
   [Notebook 04](../notebooks/04_guarantees_and_limits.ipynb) on the limits.

**If you explain an image or a text model:**

1. [README](../README.md), section "Images and text".
2. [Notebook 05](../notebooks/05_images.ipynb) or [notebook 06](../notebooks/06_text.ipynb).
3. [Explaining images](images.md) or [Explaining text](text.md): every option, the adapters, the
   licences, the limits.
4. [What is guaranteed](guarantees.md): the labels; for images and text they hold for the game
   defined by the players, the removal and the output.

**If you want to know exactly what is guaranteed:**

1. [README](../README.md), sections "How it works", "For mathematical readers" and "Limitations".
2. [What is guaranteed](guarantees.md): the precise paragraphs of each section, then
   [For mathematical readers](guarantees.md#for-mathematical-readers) (the paper's statements in words).
3. [The rules](rules.md): formulas, costs, error constants and arrays.
4. [Notebook 04](../notebooks/04_guarantees_and_limits.ipynb): the labels checked against brute
   force, and a game built so that the checks miss the error.
5. [Choosing a method](choosing_a_method.md) and the [API reference](api.md) for the exact options.
