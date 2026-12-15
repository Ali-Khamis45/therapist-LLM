"""Turn a spoken answer into one of an item's options.

Exact phrases are matched in code. Anything else goes to the model, which must pick from
a closed list and is told to answer "unclear" instead of guessing.
"""

from __future__ import annotations

import re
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


_UNSURE = frozenset(
    {
        "i dont know", "dont know", "not sure", "im not sure", "i am not sure", "hard to say",
        "no idea", "i have no idea", "i cant tell", "it depends",
    }
)  # fmt: skip

# Small models rarely admit an answer is unclear: asked "how often?", they will turn a
# bare "yes" into "nearly every day". So for frequency scales the model's pick is only
# accepted when the person's own words contain a frequency expression. A plain negation
# ("not really") is accepted only for the lowest option. Everything else is asked again.
_FREQUENCY_CUE = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    r"|day|days|daily|everyday|night|nights|nightly|morning|mornings|evening|evenings"
    r"|week|weeks|weekly|weekend|weekends|time|times|once|twice"
    r"|always|never|often|sometimes|occasionally|rarely|seldom|hardly|constantly|nonstop"
    r"|every|most|mostly|half|few|couple|several|usually|frequently|regularly|whenever"
    r"|now and then|on and off)\b"
)
_NEGATION_CUE = re.compile(
    r"\b(no|not|nope|none|nothing|dont|doesnt|didnt|havent|hasnt|isnt|wasnt)\b"
)


def _supported(text: str, option: Option, options: tuple[Option, ...]) -> bool:
    """Do the person's words back up the option the model picked on a frequency scale?"""
    normalized = normalize(text)
    if _FREQUENCY_CUE.search(normalized):
        return True
    lowest = min(options, key=lambda candidate: candidate.value)
    return option is lowest and bool(_NEGATION_CUE.search(normalized))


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
    if normalized in _UNSURE:
        return ParsedAnswer(Intent.UNCLEAR)

    by_label = {option.label: option for option in options}
    # "said" comes first so the model restates the answer before it picks an option.
    schema = {
        "type": "object",
        "properties": {
            "said": {"type": "string"},
            "choice": {"type": "string", "enum": [*by_label, "unclear", "stop", "repeat"]},
        },
        "required": ["said", "choice"],
        "additionalProperties": False,
    }
    described = "\n".join(
        f"- {option.label}: {option.hint}" if option.hint else f"- {option.label}"
        for option in options
    )
    output = await llm.json(
        [
            {"role": "system", "content": prompts.ANSWER_PARSER},
            {
                "role": "user",
                "content": (
                    f"Question: {instrument.stem} {item.text}\n"
                    f"Options:\n{described}\n"
                    f"The person's answer: {text}"
                ),
            },
        ],
        schema,
        max_tokens=60,
    )
    choice = output.get("choice") if output else None
    if choice in by_label:
        option = by_label[choice]
        if instrument.scale == "frequency" and not _supported(text, option, options):
            return ParsedAnswer(Intent.UNCLEAR)
        return ParsedAnswer(Intent.ANSWER, option.value)
    if choice == "stop":
        return ParsedAnswer(Intent.STOP)
    if choice == "repeat":
        return ParsedAnswer(Intent.REPEAT)
    return ParsedAnswer(Intent.UNCLEAR)
