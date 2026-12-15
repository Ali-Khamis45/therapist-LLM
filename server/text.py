"""Text normalisation shared by the deterministic matchers."""

from __future__ import annotations

import re

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'"})
_NON_WORD = re.compile(r"[^a-z0-9\s]")

_LEADING_FILLERS = (
    "i would say",
    "that would be",
    "i suppose",
    "i guess",
    "i think",
    "id say",
    "honestly",
    "probably",
    "definitely",
    "that is",
    "thats",
    "it is",
    "its",
    "maybe",
    "well",
    "yeah",
    "yes",
    "hmm",
    "like",
    "um",
    "uh",
    "er",
    "oh",
    "so",
)
_TRAILING_FILLERS = (
    "to be honest",
    "i suppose",
    "i guess",
    "i think",
    "for sure",
    "honestly",
    "probably",
    "actually",
    "maybe",
    "please",
)


def normalize(text: str) -> str:
    """Lowercase, drop apostrophes, turn other punctuation into spaces, collapse spaces."""
    lowered = text.lower().translate(_APOSTROPHES).replace("'", "")
    return " ".join(_NON_WORD.sub(" ", lowered).split())


def strip_fillers(normalized: str) -> str:
    """Remove hedging words around a short spoken answer ("um, I guess several days")."""
    text = normalized
    changed = True
    while changed and text:
        changed = False
        for filler in _LEADING_FILLERS:
            if text.startswith(filler + " "):
                text = text[len(filler) + 1 :]
                changed = True
        for filler in _TRAILING_FILLERS:
            if text.endswith(" " + filler):
                text = text[: -len(filler) - 1]
                changed = True
    return text
