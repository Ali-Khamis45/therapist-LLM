"""Noticing themes in what the person says, and deciding when to offer an assessment.

The model only tags themes. Whether and when to offer is decided by `OfferPolicy` in code.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

from server.assessments.models import Catalog, Instrument
from server.config import Settings
from server.conversation import prompts
from server.llm import LLM
from server.text import normalize

THEME_DESCRIPTIONS = {
    "low_mood": "feeling down, sad, empty or hopeless; loss of interest; low energy",
    "anxiety": "worry that is hard to control; feeling nervous, tense, on edge or panicky",
}

_REQUEST_HINT = re.compile(
    r"\b(questionnaire|quiz|test|screen|screener|screening|assessment|survey|checklist)\b"
)


class ThemeDetector:
    def __init__(self, llm: LLM, catalog: Catalog) -> None:
        self._llm = llm
        self._catalog = catalog
        self._themes = catalog.themes
        self._names = [normalize(instrument.name) for instrument in catalog]

    async def detect(self, user_text: str) -> set[str]:
        """Themes clearly present in one user message."""
        if not self._themes:
            return set()
        described = "\n".join(
            f"- {theme}: {THEME_DESCRIPTIONS.get(theme, theme)}" for theme in self._themes
        )
        schema = {
            "type": "object",
            "properties": {
                "themes": {"type": "array", "items": {"type": "string", "enum": self._themes}}
            },
            "required": ["themes"],
            "additionalProperties": False,
        }
        output = await self._llm.json(
            [
                {"role": "system", "content": prompts.THEME_DETECTOR.format(themes=described)},
                {"role": "user", "content": user_text},
            ],
            schema,
            max_tokens=40,
        )
        found = output.get("themes") if output else None
        if not isinstance(found, list):
            return set()
        return {theme for theme in found if theme in self._themes}

    async def detect_request(self, user_text: str) -> Instrument | None:
        """The instrument the person is explicitly asking to take, if any."""
        normalized = normalize(user_text)
        mentions = _REQUEST_HINT.search(normalized) or any(n in normalized for n in self._names)
        if not mentions:
            return None
        ids = [instrument.id for instrument in self._catalog]
        listed = "\n".join(f"- {i.id}: {i.name}, about {i.measures}" for i in self._catalog)
        schema = {
            "type": "object",
            "properties": {"request": {"type": "string", "enum": [*ids, "none"]}},
            "required": ["request"],
            "additionalProperties": False,
        }
        output = await self._llm.json(
            [
                {"role": "system", "content": prompts.REQUEST_DETECTOR.format(instruments=listed)},
                {"role": "user", "content": user_text},
            ],
            schema,
            max_tokens=20,
        )
        requested = output.get("request") if output else None
        return self._catalog.get(requested) if isinstance(requested, str) else None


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
