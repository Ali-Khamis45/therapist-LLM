"""Turn a spoken answer into one of an item's options.

Exact phrases are matched in code. Anything else goes to the model, which must pick from
a closed list and is told to answer "unclear" instead of guessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from server.assessments.models import Instrument, Item, Option
from server.conversation import prompts
from server.llm import LLM
from server.text import normalize, strip_fillers


class Intent(StrEnum):
    ANSWER = "answer"
    STOP = "stop"
    REPEAT = "repeat"
    UNCLEAR = "unclear"


@dataclass(frozen=True)
class ParsedAnswer:
    intent: Intent
    value: int | None = None


_STOP = frozenset(
    {
        "stop", "stop please", "please stop", "i want to stop", "can we stop", "lets stop",
        "skip this", "i dont want to do this", "i dont want to continue", "cancel", "quit",
        "stop the questionnaire",
    }
)  # fmt: skip
_REPEAT = frozenset(
    {
        "repeat", "repeat that", "repeat please", "can you repeat that", "say that again",
        "can you say that again", "what was the question", "pardon", "sorry what",
        "repeat the question",
    }
)  # fmt: skip


def match_option(text: str, options: tuple[Option, ...]) -> Option | None:
    """Match only when the whole utterance (minus hedging words) is an option or alias."""
    spoken = strip_fillers(normalize(text))
    for option in options:
        if spoken == normalize(option.label) or spoken in {normalize(a) for a in option.aliases}:
            return option
    return None


async def parse_answer(llm: LLM, instrument: Instrument, item: Item, text: str) -> ParsedAnswer:
    options = instrument.options_for(item)

    exact = match_option(text, options)
    if exact is not None:
        return ParsedAnswer(Intent.ANSWER, exact.value)
    normalized = normalize(text)
    if normalized in _STOP:
        return ParsedAnswer(Intent.STOP)
    if normalized in _REPEAT:
        return ParsedAnswer(Intent.REPEAT)

    by_label = {option.label: option for option in options}
    schema = {
        "type": "object",
        "properties": {
            "choice": {"type": "string", "enum": [*by_label, "unclear", "stop", "repeat"]}
        },
        "required": ["choice"],
        "additionalProperties": False,
    }
    output = await llm.json(
        [
            {"role": "system", "content": prompts.ANSWER_PARSER},
            {
                "role": "user",
                "content": (
                    f"Question: {instrument.stem} {item.text}\n"
                    f"Options: {'; '.join(by_label)}\n"
                    f"Answer: {text}"
                ),
            },
        ],
        schema,
        max_tokens=30,
    )
    choice = output.get("choice") if output else None
    if choice in by_label:
        return ParsedAnswer(Intent.ANSWER, by_label[choice].value)
    if choice == "stop":
        return ParsedAnswer(Intent.STOP)
    if choice == "repeat":
        return ParsedAnswer(Intent.REPEAT)
    return ParsedAnswer(Intent.UNCLEAR)
