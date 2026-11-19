"""Tiny local models for the image and text front-end tests: no network, no downloaded weights.

Each front end appends its own section (image engineer: images; text engineer: text). Keep the sections
independent: other test files import from here.
"""
from __future__ import annotations

import re

import numpy as np


# ================================================================== text (tests/test_language.py)
# Word-level tokenizers built in memory with the `tokenizers` library (Apache-2.0) and tiny random
# transformers models (Apache-2.0 code, random weights with a fixed seed): nothing is downloaded.
TEXT_WORDS = ("the a film movie was is not good bad great at all but acting plot and it very really i "
              "love hate this that so , . ! ? un ##believ ##able ##s ' positive negative neutral review "
              "sentiment : answer yes no").split()


def word_tokenizer(*, mask: bool = True, max_length: int = 64, pieces: bool = True):
    """A BERT-style fast tokenizer: lower-cased WordPiece over TEXT_WORDS, '[CLS] … [SEP]', with offsets.

    ``mask=False`` builds it without a mask token (masking then falls back to '[UNK]'). With ``pieces``
    "unbelievable" splits into "un ##believ ##able" (a word in three pieces)."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    words = [w for w in TEXT_WORDS if pieces or not (w.startswith("##") or w == "un")]
    vocab = {t: i for i, t in enumerate(specials + words)}
    tk = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]", max_input_chars_per_word=100))
    tk.normalizer = normalizers.Lowercase()
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
                                                      special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    kw = dict(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]",
              model_max_length=max_length)
    if mask:
        kw["mask_token"] = "[MASK]"
    return PreTrainedTokenizerFast(**kw)


def gpt_tokenizer(*, bos: bool = True, max_length: int = 64):
    """A GPT-style fast tokenizer: word level over TEXT_WORDS (no lower-casing, no special tokens added);
    '<s>' is its BOS token (the adapter puts it in front) and '<pad>' its padding token."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    specials = ["<pad>", "<unk>", "<s>"]
    vocab = {t: i for i, t in enumerate(specials + [w for w in TEXT_WORDS if not w.startswith("##")]
                                         + ["The", "Review", "Sentiment", "Answer"])}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.normalizer = normalizers.NFC()
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    kw = dict(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", model_max_length=max_length)
    if bos:
        kw["bos_token"] = "<s>"
    return PreTrainedTokenizerFast(**kw)


def tiny_bert(tokenizer, *, num_labels: int = 3, seed: int = 0, layers: int = 2, max_positions: int = 64):
    """A random BERT-style sequence classifier (2 layers, width 32), eval mode, fixed seed."""
    import torch
    from transformers import BertConfig, BertForSequenceClassification
    torch.manual_seed(seed)
    labels = {0: "negative", 1: "neutral", 2: "positive"} if num_labels == 3 else \
        {i: f"class {i}" for i in range(num_labels)}
    cfg = BertConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=layers, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=max_positions, num_labels=num_labels,
                     id2label=labels, label2id={v: k for k, v in labels.items()}, initializer_range=0.4,
                     hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1,
                     pad_token_id=tokenizer.pad_token_id)
    return BertForSequenceClassification(cfg).eval()


def tiny_gpt(tokenizer, *, seed: int = 0, layers: int = 2, max_positions: int = 64):
    """A random GPT-2-style causal LM (2 layers, width 32), eval mode, fixed seed."""
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=len(tokenizer), n_positions=max_positions, n_embd=32, n_layer=layers, n_head=2,
                     initializer_range=0.4, resid_pdrop=0.1, embd_pdrop=0.1, attn_pdrop=0.1,
                     bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.bos_token_id,
                     pad_token_id=tokenizer.pad_token_id)
    return GPT2LMHeadModel(cfg).eval()


# ---- hand-written scorers with known values (plain callables on strings)
_WORD = re.compile(r"\w+(?:'\w+)*")
BAG = {"good": 1.0, "great": 1.5, "bad": -1.0, "film": 0.25, "acting": 0.125, "plot": -0.375, "very": 0.0625}
NEGATION = (("not", "good"), -2.0)        # pair term: present together
TRIPLE = (("not", "bad", "all"), 1.5)      # three-way term: all three present


def bag_value(words) -> float:
    """The planted game from a list of present words: bag of words (counted), the negation pair and the
    triple (presence)."""
    s = set(words)
    v = sum(BAG.get(w, 0.0) for w in words)
    if set(NEGATION[0]) <= s:
        v += NEGATION[1]
    if set(TRIPLE[0]) <= s:
        v += TRIPLE[1]
    return v


def bag_scorer(texts):
    """Scores (m,) of the planted game on the words of each string (lower-cased regex words)."""
    return np.array([bag_value(_WORD.findall(t.lower())) for t in texts])


def bag_classifier(texts):
    """Logits (m, 2): [0, planted game] (the log-odds of class 1 is the planted game)."""
    v = bag_scorer(texts)
    return np.stack([np.zeros_like(v), v], axis=1)


# ================================================================== image (tests/test_image.py)
# Hand-written scorers with closed-form values, and small random torch models built locally (torch BSD-3,
# torchvision BSD-3, transformers Apache-2.0; random weights with a fixed seed): nothing is downloaded.
import itertools as _itertools                                         # noqa: E402
from dataclasses import dataclass as _dataclass, field as _field     # noqa: E402


def random_image(H: int = 24, W: int = 32, seed: int = 0, dtype=np.uint8) -> np.ndarray:
    """A noise image (H, W, 3): uint8, or float in [0, 1] for a float dtype."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    return img if dtype == np.uint8 else (img / 255.0).astype(dtype)


@_dataclass
class SegmentScorer:
    """A hand-written image "model" whose output for every coalition is known in closed form.

    ``x_i(image)`` is 1 when segment ``i`` is intact (more than half of its pixels equal the original
    image's) and 0 otherwise. The score is

        v(x) = c0 + sum_i a_i x_i + sum_{(p, q)} b_pq x_p x_q + sum_{(r, s, t)} c_rst x_r x_s x_t,

    so its Harsanyi dividends are a_i on singletons, b on the planted pairs and c on the planted
    triples, and every Shapley quantity follows from the definitions. With ``classes=2`` the model
    returns logits (v, 0), whose log-odds of class 0 equal v exactly; with ``classes=None`` it
    returns v itself (shape (m,)). ``calls`` records every batch it received.
    """

    original: np.ndarray                        # float32 (H, W, 3) in [0, 1], as the model sees it
    labels: np.ndarray                          # (H, W) int, 0..n-1
    linear: np.ndarray                          # (n,)
    pairs: dict = _field(default_factory=dict)  # {(p, q): b}
    triples: dict = _field(default_factory=dict)
    c0: float = 0.25
    classes: int | None = 2
    calls: list = _field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.linear)

    def intact(self, batch: np.ndarray) -> np.ndarray:
        eq = np.all(np.asarray(batch) == self.original[None], axis=-1)               # (m, H, W)
        lab = np.asarray(self.labels).ravel()
        cnt = np.bincount(lab, minlength=self.n)
        frac = np.stack([np.bincount(lab, weights=e.ravel(), minlength=self.n) for e in eq]) / cnt
        return frac > 0.5

    def value(self, x: np.ndarray) -> np.ndarray:
        """Closed form on a bool array (m, n)."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        v = self.c0 + x @ self.linear
        for (p, q), b in self.pairs.items():
            v = v + b * x[:, p] * x[:, q]
        for (r, s, t), c in self.triples.items():
            v = v + c * x[:, r] * x[:, s] * x[:, t]
        return v

    def table(self) -> np.ndarray:
        """All 2^n values by bitmask (bit i <-> player i)."""
        return self.value(all_coalitions(self.n))

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        batch = np.asarray(batch)
        self.calls.append(batch.copy())
        v = self.value(self.intact(batch))
        if self.classes is None:
            return v
        out = np.zeros((len(batch), self.classes))
        out[:, 0] = v
        return out


def planted_scorer(original: np.ndarray, labels: np.ndarray, *, seed: int = 0, classes: int | None = 2,
                   pair: tuple[int, int] = (0, 2), triple: tuple[int, int, int] = (1, 3, 4)) -> SegmentScorer:
    """A SegmentScorer with random linear terms, one planted pair (+1.5) and one planted triple (-2.0)."""
    n = int(np.max(labels)) + 1
    rng = np.random.default_rng(seed)
    return SegmentScorer(original=np.asarray(original, np.float32), labels=np.asarray(labels),
                         linear=np.round(rng.normal(size=n), 3), pairs={pair: 1.5}, triples={triple: -2.0},
                         classes=classes)


def all_coalitions(n: int) -> np.ndarray:
    """(2^n, n) bool, row k = bitmask k (bit i <-> player i)."""
    return ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(bool)


def subsets(t):
    """All subsets of the tuple t, by size."""
    for r in range(len(t) + 1):
        yield from _itertools.combinations(t, r)


def tiny_cnn(n_classes: int = 5, seed: int = 0):
    """A small random CNN (torch): conv-relu-conv-relu-pool-linear; eval mode, float32."""
    import torch
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.ReLU(),
        torch.nn.Conv2d(8, 8, 3, padding=1, stride=2), torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten(), torch.nn.Linear(32, n_classes))
    return net.eval()


def resnet18_random(n_classes: int = 1000, seed: int = 0):
    """torchvision's ResNet-18 architecture with random weights (no download)."""
    import torch
    import torchvision
    torch.manual_seed(seed)
    return torchvision.models.resnet18(weights=None, num_classes=n_classes).eval()


def tiny_vit(image_size: int = 32, n_classes: int = 3, seed: int = 0):
    """A tiny random ViT classifier and its image processor, both built locally."""
    import torch
    import transformers
    torch.manual_seed(seed)
    cfg = transformers.ViTConfig(image_size=image_size, patch_size=8, hidden_size=16, num_hidden_layers=1,
                                 num_attention_heads=2, intermediate_size=16, num_labels=n_classes,
                                 id2label={i: f"thing {i}" for i in range(n_classes)},
                                 label2id={f"thing {i}": i for i in range(n_classes)})
    model = transformers.ViTForImageClassification(cfg).eval()
    processor = transformers.ViTImageProcessor(size={"height": image_size, "width": image_size},
                                               image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])
    return model, processor
