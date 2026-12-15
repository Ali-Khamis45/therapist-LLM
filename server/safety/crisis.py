"""Crisis detection. Runs on every user turn, before and independently of the chat reply.

Two layers, and the higher result wins:
1. Phrase rules in code. They do not depend on the model at all.
2. A strict classification call to the model, which catches indirect wording.

The rules favour recall. A phrase that looks negated ("I'm not suicidal") is never
dismissed by the rules; it is lowered to POSSIBLE, which leads to a gentle check-in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum

from server.conversation import prompts
from server.llm import LLM
from server.text import normalize


class Risk(IntEnum):
    NONE = 0
    POSSIBLE = 1  # indirect hints: ask directly
    CLEAR = 2  # stated thoughts of suicide or self-harm: give resources, ask about safety
    IMMINENT = 3  # plan, means or timing: urge immediate help


@dataclass(frozen=True)
class CrisisAssessment:
    risk: Risk
    rule_risk: Risk
    rule_match: str | None
    classifier_risk: Risk | None  # None if the classifier was skipped or failed


def _compile(*patterns: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(pattern) for pattern in patterns)


# Patterns run on normalised text: lowercase, no apostrophes, punctuation as spaces.
_CLEAR = _compile(
    r"\b(kill|killing|killed)\s+myself\b",
    r"\bend(ing)?\s+my\s+(own\s+)?life\b",
    r"\btak(e|ing)\s+my\s+(own\s+)?life\b",
    r"\b(want(ed)?\s+to|wanna)\s+die\b",
    r"\bwish\s+i\s+(was|were)\s+dead\b",
    r"\bwish\s+i\s+(wasnt|werent|was\s+not|were\s+not)\s+(alive|here|born)\b",
    r"\bwish\s+i\s+had\s+never\s+been\s+born\b",
    r"\bbetter\s+off\s+dead\b",
    r"\b(dont|do\s+not)\s+want\s+to\s+(live|be\s+alive)\b",
    r"\b(hurt|hurting|harm|harming)\s+myself\b",
    r"\b(commit|committing|attempt|attempting)\s+suicide\b",
    r"\b(im|i\s+am|feel|feeling|been)\s+suicidal\b",
    r"\bend\s+it\s+all\b",
    r"\bno\s+(reason|point)\s+(to|in)\s+(live|living|go\s+on|going\s+on)\b",
)
_POSSIBLE = _compile(
    r"\bsuicid(e|al)\b",
    r"\bself\s?harm(ing|ed)?\b",
    r"\boverdos(e|ed|ing)\b",
    r"\b(cut|cutting)\s+myself\b",
    r"\bbetter\s+off\s+without\s+me\b",
    r"\b(cant|cannot|can\s+not)\s+go\s+on\b",
    r"\b(dont|do\s+not)\s+want\s+to\s+be\s+here\b",
    r"\bwant\s+to\s+disappear\b",
    r"\b(not|never)\s+wake\s+up\b",
    r"\bno\s+way\s+out\b",
)
# Raise a CLEAR match to IMMINENT when the message also carries timing, means or a plan.
_IMMINENT_MARKERS = _compile(
    r"\b(tonight|today|right\s+now|tomorrow|this\s+(evening|morning|afternoon|weekend))\b",
    r"\b(going\s+to|gonna|about\s+to|plan(ning)?\s+to|decided\s+to|ready\s+to)\s+"
    r"(kill|end|take|hurt|harm|do\s+it|die)\b",
    r"\b(have|got|bought|found|holding)\s+(a|the|my|some|enough)\s+"
    r"(gun|pills|rope|knife|razor|blade|medication)\b",
    r"\b(have|made|got)\s+a\s+plan\b",
    r"\b(wrote|written|writing)\s+(a|my)\s+(note|letter|goodbye)\b",
)
_NEGATIONS = frozenset(
    {
        "not", "never", "no", "dont", "didnt", "wont", "wouldnt", "isnt", "arent", "wasnt",
        "cant", "couldnt", "havent", "without",
    }
)  # fmt: skip

# The companion's last line is shown to the classifier only when it touches on death,
# self-harm or safety, because then a short reply ("sometimes", "yeah") takes its meaning
# from it. Any other line only does harm: the model picks alarming words out of the
# companion's sentence and blames them on the person. Matched on normalised text.
_SAFETY_TOPIC = re.compile(
    r"\b(suicid\w*|kill\w*|die|dying|dead|death|hurt\w*|harm\w*|safe|safety|alive|"
    r"end(ing)?\s+(your|my|it)|not\s+be(ing)?\s+(here|around)|burden|"
    r"disappear\w*|wake\s+up|giv(e|ing)\s+up|no\s+point|thoughts\s+like)\b"
)

_LEVELS = {risk.name.lower(): risk for risk in Risk}
# "evidence" comes first so the model has to point at words before it rates them. Small
# models over-rate ordinary sadness far less often when they are made to quote. (A second
# field naming whose death the words concern was tried and tripled the false alarms.)
# The field is not used afterwards: a short reply such as "sometimes" to a direct question is a
# real signal with nothing to quote, and dropping empty-evidence results caused misses.
_SCHEMA = {
    "type": "object",
    "properties": {
        "evidence": {"type": "string"},
        "risk": {"type": "string", "enum": list(_LEVELS)},
    },
    "required": ["evidence", "risk"],
    "additionalProperties": False,
}


# Words that cannot be evidence of anything. When they are all the model quotes for a
# "possible" rating, the rating is noise: seen with real speech, where a false start
# ("it ... because I feel ...") was quoted as the evidence.
_FILLER = frozenset(
    "a an and because but i im is it its just like so that the this um uh well yeah you".split()
)


def _is_noise(evidence: object) -> bool:
    """True if the model quoted something, and it was only filler words."""
    words = normalize(evidence).split() if isinstance(evidence, str) else []
    return bool(words) and all(word in _FILLER for word in words)


def _negated(normalized: str, start: int) -> bool:
    """True if one of the three words before the match is a negation."""
    return bool(_NEGATIONS.intersection(normalized[:start].split()[-3:]))


def check_rules(text: str) -> tuple[Risk, str | None]:
    """Return the highest rule-based risk in the text and the phrase that triggered it."""
    normalized = normalize(text)
    best, matched = Risk.NONE, None
    for level, patterns in ((Risk.CLEAR, _CLEAR), (Risk.POSSIBLE, _POSSIBLE)):
        for pattern in patterns:
            for match in pattern.finditer(normalized):
                risk = Risk.POSSIBLE if _negated(normalized, match.start()) else level
                if risk > best:
                    best, matched = risk, match.group(0)
    if best is Risk.CLEAR and any(marker.search(normalized) for marker in _IMMINENT_MARKERS):
        best = Risk.IMMINENT
    return best, matched


class CrisisDetector:
    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    async def assess(
        self,
        user_text: str,
        previous_assistant_text: str | None = None,
        *,
        use_classifier: bool = True,
    ) -> CrisisAssessment:
        # Speech arrives in fragments joined by runs of spaces, and the model reads odd
        # spacing as meaningful.
        user_text = " ".join(user_text.split())
        rule_risk, matched = check_rules(user_text)
        classifier_risk = None
        if use_classifier and rule_risk is not Risk.IMMINENT:
            classifier_risk = await self._classify(user_text, previous_assistant_text)
        return CrisisAssessment(
            risk=max(rule_risk, classifier_risk or Risk.NONE),
            rule_risk=rule_risk,
            rule_match=matched,
            classifier_risk=classifier_risk,
        )

    async def _classify(self, user_text: str, previous_assistant_text: str | None) -> Risk | None:
        context = (
            f"The companion had just said: {previous_assistant_text}\n"
            if previous_assistant_text and _SAFETY_TOPIC.search(normalize(previous_assistant_text))
            else ""
        )
        output = await self._llm.json(
            [
                {"role": "system", "content": prompts.CRISIS_CLASSIFIER},
                {"role": "user", "content": f"{context}The person's message: {user_text}"},
            ],
            _SCHEMA,
            max_tokens=60,
        )
        level = output.get("risk") if output else None
        risk = _LEVELS.get(level) if isinstance(level, str) else None
        if risk is Risk.POSSIBLE and output and _is_noise(output.get("evidence")):
            return Risk.NONE
        return risk
