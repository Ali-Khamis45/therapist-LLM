"""Item-by-item administration of one instrument. Wording comes straight from the catalog."""

from __future__ import annotations

from dataclasses import dataclass

from server.assessments.models import Instrument, Item, Option
from server.assessments.scoring import Result, score


@dataclass(frozen=True)
class RecordOutcome:
    flagged: bool  # the answer hit a safety flag


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "?", "!")) else text + "."


def spoken_options(options: tuple[Option, ...]) -> str:
    labels = [option.label.lower() for option in options]
    listed = (
        ", ".join(labels[:-1]) + ", or " + labels[-1] if len(labels) > 2 else " or ".join(labels)
    )
    return f"You can answer: {listed}."


class AssessmentSession:
    def __init__(self, instrument: Instrument) -> None:
        self.instrument = instrument
        self.answers: dict[str, int] = {}
        self._index = 0

    @property
    def is_complete(self) -> bool:
        return self._index >= len(self.instrument.items)

    @property
    def current_item(self) -> Item:
        if self.is_complete:
            raise RuntimeError("The assessment is already complete")
        return self.instrument.items[self._index]

    @property
    def progress(self) -> tuple[int, int]:
        """(1-based number of the current item, total items)."""
        return self._index + 1, len(self.instrument.items)

    def current_options(self) -> tuple[Option, ...]:
        return self.instrument.options_for(self.current_item)

    @property
    def options_changed(self) -> bool:
        """True when this item's options differ from the ones the person last heard."""
        if self._index == 0:
            return True
        previous = self.instrument.items[self._index - 1]
        return self.current_options() != self.instrument.options_for(previous)

    def opening(self) -> str:
        """Spoken once at the start: intro, the instrument's stem, first item, options."""
        parts = [
            self.instrument.intro,
            self.instrument.stem,
            _sentence(self.current_item.text),
            spoken_options(self.current_options()),
        ]
        return " ".join(part for part in parts if part)

    def question(self, *, with_options: bool = False) -> str:
        text = _sentence(self.current_item.text)
        if with_options:
            text += " " + spoken_options(self.current_options())
        return text

    def record(self, value: int) -> RecordOutcome:
        item = self.current_item
        if value not in {option.value for option in self.current_options()}:
            raise ValueError(f"{item.id}: {value!r} is not a valid answer")
        self.answers[item.id] = value
        self._index += 1
        if item.end_if is not None and value == item.end_if:
            for skipped in self.instrument.items[self._index :]:
                self.answers[skipped.id] = min(
                    option.value for option in self.instrument.options_for(skipped)
                )
            self._index = len(self.instrument.items)
        flagged = item.safety_flag is not None and value >= item.safety_flag.min_value
        return RecordOutcome(flagged=flagged)

    def result(self) -> Result:
        return score(self.instrument, self.answers)
