"""Yes/no understanding: exact phrases first, the model only for everything else."""

from __future__ import annotations

import re
from enum import StrEnum

from server.conversation import prompts
from server.llm import LLM
from server.text import normalize


class YesNo(StrEnum):
    YES = "yes"
    NO = "no"
    UNSURE = "unsure"  # they answered, but could not say either way
    UNCLEAR = "unclear"  # they did not answer the question


_YES = frozenset(
    {
        "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "alright", "all right",
        "yes please", "sure thing", "lets do it", "go ahead", "i would", "i do", "i am",
        "i have", "that sounds good", "sounds good", "why not", "fine", "yes i am",
        "yes i do", "yes i have", "yes i would", "of course",
    }
)  # fmt: skip
_NO = frozenset(
    {
        "no", "nope", "nah", "no thanks", "no thank you", "not now", "not really",
        "not right now", "id rather not", "maybe later", "i dont think so", "im not",
        "i dont", "i havent", "no im not", "no i dont", "no i havent", "not today",
    }
)  # fmt: skip

_UNSURE = frozenset(
    {
        "i dont know", "dont know", "i really dont know", "not sure", "im not sure",
        "i am not sure", "maybe", "i guess", "i guess so", "kind of", "sort of", "no idea",
        "hard to say", "i cant tell",
    }
)  # fmt: skip

# The model may only call a reply "unsure" if it holds one of these. Otherwise it uses
# "unsure" for replies that are simply about something else.
_UNSURE_CUE = re.compile(
    r"\b(dont know|not sure|unsure|maybe|perhaps|guess|no idea|hard to say|cant tell|"
    r"couldnt tell|couldnt say|cant say|kind of|sort of|i think so|probably|not certain)\b"
)

# Replies that say how often something happens. To "have you been having thoughts of
# ending your life?", "sometimes" or "not often" means yes.
_FREQUENCY = re.compile(
    r"\b(sometimes|occasionally|now and then|now and again|from time to time|on and off|"
    r"once or twice|a few times|a couple of times|often|a lot|all the time|constantly|"
    r"every (day|night)|most (days|nights)|more and more|lately|recently)\b"
)
_STARTS_WITH_NO = re.compile(r"^(no|nope|nah|never)\b")

# "meaning" comes first so the model has to restate the reply before it rates it. Without
# it, a small model reads an off-topic reply as a yes.
_SCHEMA = {
    "type": "object",
    "properties": {
        "meaning": {"type": "string"},
        "answer": {"type": "string", "enum": [choice.value for choice in YesNo]},
    },
    "required": ["meaning", "answer"],
    "additionalProperties": False,
}


def match_yes_no(text: str) -> YesNo | None:
    """Exact match on common short replies. None means the model has to decide."""
    normalized = normalize(text)
    # "No, no, no" and "sure, sure" are one answer said more than once.
    words = normalized.split()
    if len(set(words)) == 1:
        normalized = words[0]
    if normalized in _YES:
        return YesNo.YES
    if normalized in _NO:
        return YesNo.NO
    if normalized in _UNSURE:
        return YesNo.UNSURE
    return None


def says_how_often(text: str) -> bool:
    """True if the reply says how often something happens and does not open with a no."""
    normalized = normalize(text)
    return bool(_FREQUENCY.search(normalized)) and not _STARTS_WITH_NO.match(normalized)


async def classify_yes_no(
    llm: LLM, question: str, answer: str, *, frequency_means_yes: bool = False
) -> YesNo:
    """Read `answer` as a reply to `question`.

    Set `frequency_means_yes` for questions of the form "have you been having ...?",
    where a short reply such as "sometimes" is a yes. This applies to short replies only:
    a longer one may hold such a word for any reason, and is left to the model.
    """
    exact = match_yes_no(answer)
    if exact is not None:
        return exact
    if frequency_means_yes and len(normalize(answer).split()) <= 4 and says_how_often(answer):
        return YesNo.YES
    output = await llm.json(
        [
            {"role": "system", "content": prompts.YES_NO},
            {"role": "user", "content": f"Question: {question}\nReply: {answer}"},
        ],
        _SCHEMA,
        max_tokens=50,
    )
    try:
        result = YesNo(output["answer"]) if output else YesNo.UNCLEAR
    except (KeyError, ValueError):
        return YesNo.UNCLEAR
    if result is YesNo.UNSURE and not _UNSURE_CUE.search(normalize(answer)):
        result = YesNo.UNCLEAR
    return result
