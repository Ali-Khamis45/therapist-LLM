"""Yes/no understanding: exact phrases first, the model only for everything else."""

from __future__ import annotations

from enum import StrEnum

from server.conversation import prompts
from server.llm import LLM
from server.text import normalize


class YesNo(StrEnum):
    YES = "yes"
    NO = "no"
    UNCLEAR = "unclear"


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

_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": [choice.value for choice in YesNo]}},
    "required": ["answer"],
    "additionalProperties": False,
}


def match_yes_no(text: str) -> YesNo | None:
    """Exact match on common short replies. None means the model has to decide."""
    normalized = normalize(text)
    if normalized in _YES:
        return YesNo.YES
    if normalized in _NO:
        return YesNo.NO
    return None


async def classify_yes_no(llm: LLM, question: str, answer: str) -> YesNo:
    exact = match_yes_no(answer)
    if exact is not None:
        return exact
    output = await llm.json(
        [
            {"role": "system", "content": prompts.YES_NO},
            {"role": "user", "content": f"Question: {question}\nReply: {answer}"},
        ],
        _SCHEMA,
        max_tokens=20,
    )
    try:
        return YesNo(output["answer"]) if output else YesNo.UNCLEAR
    except (KeyError, ValueError):
        return YesNo.UNCLEAR
