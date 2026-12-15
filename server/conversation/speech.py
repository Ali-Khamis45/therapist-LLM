"""Shaping model output for speech: whole sentences, a limited number of them."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator

# End of a sentence: closing punctuation, optional closing quote or bracket, then space.
_BOUNDARY = re.compile(r"[.!?][\"'”’)\]]*\s+")
_TERMINAL = re.compile(r"[.!?][\"'”’)\]]*$")


def is_question(sentence: str) -> bool:
    return bool(re.search(r"\?[\"'”’)\]]*\s*$", sentence))


async def limit_sentences(deltas: AsyncIterator[str], max_sentences: int) -> AsyncIterator[str]:
    """Regroup streamed text into sentences and stop after `max_sentences`.

    Speech synthesis works sentence by sentence anyway, so nothing is lost by waiting for
    each one. A trailing fragment that was cut off mid-sentence is dropped, unless it is
    all there is.
    """
    pending = ""
    emitted = 0
    async for delta in deltas:
        pending += delta.replace("\n", " ")
        while match := _BOUNDARY.search(pending):
            sentence, pending = pending[: match.end()], pending[match.end() :]
            if sentence.strip():
                yield sentence
                emitted += 1
                if emitted >= max_sentences:
                    return
    rest = pending.strip()
    if rest and (emitted == 0 or _TERMINAL.search(rest)):
        yield rest


# Set phrases a small model falls back on. Naming them in the prompt makes it use them
# more, so they are removed here instead.
_STOCK_OPENING = re.compile(
    r"^(i hear you|i understand|i see|okay|i can understand that|"
    r"that sounds (really |very |incredibly )?(hard|difficult|tough))[.!]*$",
    re.I,
)


def is_stock_opening(sentence: str) -> bool:
    """True for a first sentence that is only a set phrase and says nothing specific."""
    return bool(_STOCK_OPENING.match(sentence.strip().replace("’", "'")))
