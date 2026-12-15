"""Noticing themes in what the person says, and deciding when to offer an assessment.

The model only tags themes. Whether and when to offer is decided by `OfferPolicy` in code.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from typing import Literal

from server.assessments.models import Catalog, Instrument
from server.config import Settings
from server.conversation import prompts
from server.llm import LLM
from server.text import normalize

THEME_DESCRIPTIONS = {
    "low_mood": "feeling down, sad, empty or hopeless; loss of interest; low energy",
    "anxiety": "worry that is hard to control; feeling nervous, tense, on edge or panicky",
}

# Words that have to appear in what the model quotes before a theme counts. The model
# alone tags nearly every message; the model and a cue word together are rarely wrong.
# Matched on normalised text (lowercase, no apostrophes).
THEME_CUES = {
    "low_mood": re.compile(
        r"\b(down|sad|empty|hopeless|flat|numb|depressed|miserable|unhappy|low|lonely|"
        r"cry|crying|cried|tearful|tired|exhausted|drained|worthless|pointless|failure|"
        r"no energy|cant be bothered|dont enjoy|enjoy anything|no interest|lost interest|"
        r"worth doing|dont care|nothing matters|out of bed)\b"
    ),
    "anxiety": re.compile(
        r"\b(worry|worries|worried|worrying|anxious|anxiety|nervous|panic|panicking|panicky|"
        r"on edge|tense|scared|afraid|fear|dread|dreading|racing|races|restless|stressed|"
        r"overthinking|knot|cant relax|cant switch off|shaking|pounding)\b"
    ),
}

# Themes that are rarer and easy to spot by their words. They are kept out of the prompt
# above, which was tuned on two themes, and get their own check: only when the message
# holds a cue is the model asked whether the person is talking about themselves.
CONFIRMED_THEMES = {
    "alcohol": "their own drinking of alcohol: how much or how often they drink, or "
    "drinking to cope, sleep or forget",
    "trauma": "a frightening or deeply distressing event that happened to them and still "
    "affects them now, for example through flashbacks, nightmares or avoiding reminders",
}
THEME_CUES.update(
    {
        "alcohol": re.compile(
            r"\b(alcohol|drunk|booze|boozing|hungover|hangover|hangovers|wine|beer|beers|"
            r"vodka|whisky|whiskey|liquor|sober|my drinking|been drinking|"
            r"drinking (too much|again|every|a lot|more|heavily|alone|to)|"
            r"drink (too much|every|a lot|more|heavily|alone|to)|"
            r"(stop|stopped|quit|cut down on|cut back on) drinking|few drinks|"
            r"a drink (to|every|or two))\b"
        ),
        "trauma": re.compile(
            r"\b(trauma|traumatic|traumatised|traumatized|ptsd|flashback|flashbacks|"
            r"nightmare|nightmares|assault|assaulted|abused|abuse|attacked|attack|raped|"
            r"accident|crash|the war|reliving|relive|what happened to me|since it happened|"
            r"since the (accident|attack|crash|fire|war)|keeps coming back|cant stop seeing|"
            r"back there)\b"
        ),
    }
)

# What the model's quoted words must hold. Looser than the cue above: the model often
# quotes only part of the phrase ("drinking way too much").
_QUOTE_CUES = {
    "alcohol": re.compile(
        r"\b(drink|drinks|drinking|drank|drunk|alcohol|booze|boozing|wine|beer|beers|vodka|"
        r"whisky|whiskey|liquor|sober|hungover|hangover|hangovers)\b"
    ),
    "trauma": THEME_CUES["trauma"],
}

# The model says "about themselves" for nearly every message that mentions drink, so
# for alcohol the grammar is checked in code as well: the cue has to follow "I" or "we"
# in the same sentence ("my dad was drunk every night" does not count), and the drink
# must not be water or coffee.
_FIRST_PERSON = re.compile(r"\b(i|ive|im|id|ill|we|weve)\b")
_SOFT_DRINK = re.compile(
    r"\bdr[iau]nk\w*( \w+){0,3} (water|coffee|tea|juice|milk|soda|coke|cola|smoothies?|"
    r"energy drinks?)\b"
)


def _own_drinking(user_text: str) -> bool:
    for sentence in re.split(r"[.?!;]+", user_text):
        words = normalize(sentence)
        if _SOFT_DRINK.search(words):
            continue
        cue = THEME_CUES["alcohol"].search(words)
        if cue and (cue.group(0).startswith("my ") or _FIRST_PERSON.search(words[: cue.start()])):
            return True
    return False


_CODE_CHECKS = {"alcohol": _own_drinking}

# A cheap filter: the model is only asked when the message could be a request at all:
# it names a kind of questionnaire, and it is said by or to someone ("can I", "test me",
# "let's"), which a remark about someone else's test is not.
_REQUESTS_ONE = re.compile(
    r"\b(can|could|may|shall|lets|let us|want|wanna|id like|d like|would like|is there|"
    r"are there|do you have|have you got|give me|test me|assess me|ask me)\b"
)
ANY: Literal["any"] = "any"  # asked for a questionnaire, did not say which

_ASKS = re.compile(r"\b(i|id|ill|im|ive|me|we|us|lets|you|please)\b")
_REQUEST_HINT = re.compile(
    r"\b(questionnaires?|quiz|quizzes|tests?|tested|screen|screeners?|screenings?|"
    r"assessments?|assess|surveys?|checklists?|check in|index|score me|audit|pcl|who five|"
    r"who 5|"
    r"(nine|seven|five|three|twenty|depression|anxiety|mood|worry|wellbeing|well being|"
    r"alcohol|drinking|trauma|ptsd) (questions|check))\b"
)


def _supported(theme: str, quote: object, normalized_message: str) -> bool:
    """True if `quote` is a real excerpt of the message and holds a cue for the theme."""
    if not isinstance(quote, str):
        return False
    words = normalize(quote)
    if not words or words not in normalized_message:
        return False
    cue = THEME_CUES.get(theme)
    return cue is None or bool(cue.search(words))


class ThemeDetector:
    def __init__(self, llm: LLM, catalog: Catalog) -> None:
        self._llm = llm
        self._catalog = catalog
        # Themes the tuned prompt tags, and themes confirmed one at a time (see above).
        self._themes = [theme for theme in catalog.themes if theme not in CONFIRMED_THEMES]
        self._confirmed = [theme for theme in catalog.themes if theme in CONFIRMED_THEMES]
        self._names = [normalize(instrument.name) for instrument in catalog]

    async def detect(self, user_text: str) -> set[str]:
        """Themes clearly present in one user message."""
        found = await self._detect_tagged(user_text)
        message = normalize(user_text)
        for theme in self._confirmed:
            if not THEME_CUES[theme].search(message):
                continue
            check = _CODE_CHECKS.get(theme)
            if check is not None and not check(user_text):
                continue
            if await self._confirm(theme, user_text):
                found.add(theme)
        return found

    async def _confirm(self, theme: str, user_text: str) -> bool:
        """Ask the model whether the cue words are about the person's own life."""
        schema = {
            "type": "object",
            "properties": {"words": {"type": "string"}, "about_self": {"type": "boolean"}},
            "required": ["words", "about_self"],
            "additionalProperties": False,
        }
        output = await self._llm.json(
            [
                {
                    "role": "system",
                    "content": prompts.THEME_CONFIRM.format(topic=CONFIRMED_THEMES[theme]),
                },
                {"role": "user", "content": user_text},
            ],
            schema,
            max_tokens=60,
        )
        if not output or output.get("about_self") is not True:
            return False
        words = output.get("words")
        if not isinstance(words, str) or not _QUOTE_CUES[theme].search(normalize(words)):
            return False
        return True

    async def _detect_tagged(self, user_text: str) -> set[str]:
        if not self._themes:
            return set()
        described = "\n".join(
            f"- {theme}: {THEME_DESCRIPTIONS.get(theme, theme)}" for theme in self._themes
        )
        # One string per theme for the quoted words, then the list. A theme counts only
        # if the model listed it and the words it quoted really are in the message.
        quotes = {theme: {"type": "string"} for theme in self._themes}
        schema = {
            "type": "object",
            "properties": {
                **quotes,
                "themes": {"type": "array", "items": {"type": "string", "enum": self._themes}},
            },
            "required": [*self._themes, "themes"],
            "additionalProperties": False,
        }
        output = await self._llm.json(
            [
                {"role": "system", "content": prompts.THEME_DETECTOR.format(themes=described)},
                {"role": "user", "content": user_text},
            ],
            schema,
            max_tokens=80,
        )
        found = output.get("themes") if output else None
        if not isinstance(found, list) or output is None:
            return set()
        message = normalize(user_text)
        return {
            theme
            for theme in found
            if theme in self._themes and _supported(theme, output.get(theme), message)
        }

    def may_be_request(self, user_text: str) -> bool:
        """A cheap filter: False means the message cannot be a request for a questionnaire."""
        normalized = normalize(user_text)
        named = bool(_REQUEST_HINT.search(normalized)) or any(n in normalized for n in self._names)
        return named and bool(_ASKS.search(normalized))

    async def detect_request(
        self, user_text: str, *, force: bool = False
    ) -> Instrument | Literal["any"] | None:
        """The instrument the person is explicitly asking to take, if any.

        ANY means they asked for a questionnaire without saying which. `force` skips the
        cheap filter, for the turn right after they were asked which one they want.
        """
        if not force and not self.may_be_request(user_text):
            return None
        ids = [instrument.id for instrument in self._catalog]
        listed = "\n".join(f"- {i.id}: {i.name}, about {i.measures}" for i in self._catalog)
        schema = {
            "type": "object",
            "properties": {
                "wants": {"type": "string"},
                "request": {"type": "string", "enum": [*ids, ANY, "none"]},
            },
            "required": ["wants", "request"],
            "additionalProperties": False,
        }
        output = await self._llm.json(
            [
                {"role": "system", "content": prompts.REQUEST_DETECTOR.format(instruments=listed)},
                {"role": "user", "content": user_text},
            ],
            schema,
            max_tokens=50,
        )
        requested = output.get("request") if output else None
        if requested == ANY:
            # The model reaches for "any" too readily, so code settles it. The message
            # has to be worded as a request ("I have a big test tomorrow" is not), and a
            # topic word in it names the questionnaire ("is there a mood quiz?").
            if not force and not _REQUESTS_ONE.search(normalize(user_text)):
                return None
            return self.pick_by_topic(user_text, self._catalog) or ANY
        return self._catalog.get(requested) if isinstance(requested, str) else None

    def pick_by_topic(self, user_text: str, among: Iterable[Instrument]) -> Instrument | None:
        """The one instrument whose topic words are in the reply ("the anxiety one")."""
        normalized = normalize(user_text)
        hits = [
            instrument
            for instrument in among
            if any(re.search(rf"\b{re.escape(w)}\b", normalized) for w in instrument.topic_words)
            or normalize(instrument.name) in normalized
        ]
        return hits[0] if len(hits) == 1 else None


class OfferPolicy:
    """Deterministic rules for when an assessment may be offered."""

    def __init__(self, catalog: Catalog, settings: Settings) -> None:
        self._catalog = catalog
        self._settings = settings
        self._turn = 0
        self._evidence: Counter[str] = Counter()
        self._offers: Counter[str] = Counter()
        self._completed: set[str] = set()
        self._last_offer_turn: int | None = None
        self._disabled = False

    def observe(self, themes: Iterable[str] = ()) -> None:
        """Record one finished chat turn and the themes heard in it."""
        self._turn += 1
        for theme in set(themes):
            self._evidence[theme] += 1

    def next_offer(self) -> Instrument | None:
        settings = self._settings
        if self._disabled or self._turn < settings.offer_min_user_turns:
            return None
        if (
            self._last_offer_turn is not None
            and self._turn - self._last_offer_turn < settings.offer_cooldown_turns
        ):
            return None

        best: Instrument | None = None
        best_evidence = 0
        for instrument in self._catalog:
            if instrument.id in self._completed:
                continue
            if self._offers[instrument.id] >= settings.offer_max_per_instrument:
                continue
            evidence = max((self._evidence[theme] for theme in instrument.themes), default=0)
            if evidence >= settings.offer_min_theme_turns and evidence > best_evidence:
                best, best_evidence = instrument, evidence
        return best

    def most_likely(self) -> Instrument | None:
        """For someone who asked for "a questionnaire": the one their own words point to.

        Any evidence at all is enough here, and the waiting rules for unprompted offers
        do not apply, because they asked.
        """
        best: Instrument | None = None
        best_evidence = 0
        for instrument in self._catalog:
            if instrument.id in self._completed:
                continue
            evidence = max((self._evidence[theme] for theme in instrument.themes), default=0)
            if evidence > best_evidence:
                best, best_evidence = instrument, evidence
        return best

    def mark_offered(self, instrument_id: str) -> None:
        self._offers[instrument_id] += 1
        self._last_offer_turn = self._turn

    def mark_declined(self, instrument_id: str) -> None:
        """A decline starts the cooldown and requires fresh evidence before re-offering."""
        instrument = self._catalog.get(instrument_id)
        for theme in instrument.themes if instrument else ():
            self._evidence[theme] = 0
        self._last_offer_turn = self._turn

    def mark_completed(self, instrument_id: str) -> None:
        self._completed.add(instrument_id)
        self._last_offer_turn = self._turn

    def is_completed(self, instrument_id: str) -> bool:
        return instrument_id in self._completed

    def disable(self) -> None:
        """No more offers this session (used once the crisis protocol has run)."""
        self._disabled = True
