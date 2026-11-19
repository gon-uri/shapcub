"""Sentence splitter: "Fig.", "Eq.", "Vol.", "Ch.", "No." followed by a lettered or roman reference
("Fig. S2", "Eq. A.3", "Vol. II") do not end a sentence.
"""
from __future__ import annotations

import pytest

from shapcub import language as L


@pytest.mark.parametrize("text", [
    "See Fig. S2 for details.",
    "See fig. A1 for details.",
    "See Eq. A.3 here.",
    "Read Vol. II now.",
    "Read Ch. IV first.",
    "Under Art. III we act.",
    "Room No. B12 is open.",
])
def test_lettered_and_roman_reference_numbers_do_not_end_a_sentence(text):
    assert L.units(text, unit="sentence").labels == (text,)


@pytest.mark.parametrize("text, want", [
    ("We read Vol. IV. It was long.", ("We read Vol. IV.", "It was long.")),
    ("She said no. We left.", ("She said no.", "We left.")),
    ("See Fig. 2. Next.", ("See Fig. 2.", "Next.")),
    ("The cat sat. The dog ran.", ("The cat sat.", "The dog ran.")),
])
def test_reference_numbers_keep_the_other_splits(text, want):
    assert L.units(text, unit="sentence").labels == want
