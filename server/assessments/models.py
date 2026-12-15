"""Schema for assessment instruments and the catalog loader.

Each instrument is one YAML file in `catalog/`. Item wording is the validated wording of
the instrument and must not be paraphrased.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

CATALOG_DIR = Path(__file__).parent / "catalog"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Option(_Strict):
    value: int
    label: str
    aliases: tuple[str, ...] = ()  # spoken phrases matched in code, without the model
    hint: str = ""  # what counts as this option; shown to the model that maps answers


class SafetyFlag(_Strict):
    """An answer at or above `min_value` starts the crisis protocol."""

    min_value: int = 1


class Item(_Strict):
    id: str
    text: str
    options: tuple[Option, ...] | None = None  # overrides the instrument's options
    safety_flag: SafetyFlag | None = None
    # An answer with this value ends the questionnaire: the items after it do not apply
    # and count their lowest value. (AUDIT-C: someone who never drinks is not asked how
    # much they drink.)
    end_if: int | None = None


class Band(_Strict):
    min: int
    max: int
    label: str
    meaning: str  # spoken explanation of the range
    next_step: str  # spoken suggestion


class Instrument(_Strict):
    id: str
    name: str
    spoken_name: str
    measures: str
    summary: str  # facts the chat model may use when asked about the instrument
    themes: tuple[str, ...]
    # When the person asks for "a questionnaire" without saying which, the topics are
    # read out as a list, and these words in the reply pick this one.
    topic: str
    topic_words: tuple[str, ...] = Field(min_length=1)
    menu_order: int  # position in that list
    offer: str  # spoken offer, ends with a yes/no question
    intro: str  # spoken before the first item
    stem: str = ""  # the instrument's lead-in question, verbatim; some have none
    options: tuple[Option, ...] = Field(min_length=2)
    items: tuple[Item, ...] = Field(min_length=1)
    # "frequency": options are about how often something happens. "intensity": about how
    # much. A spoken answer mapped by the model is then only accepted if the person's own
    # words say how often or how much.
    scale: Literal["frequency", "intensity", "other"] = "other"
    score_multiplier: int = 1
    higher_is_better: bool = False  # WHO-5: a high score is good news
    bands: tuple[Band, ...] = Field(min_length=1)
    source: str
    licence: str

    def options_for(self, item: Item) -> tuple[Option, ...]:
        return item.options or self.options

    @property
    def min_score(self) -> int:
        lowest = sum(min(o.value for o in self.options_for(i)) for i in self.items)
        return lowest * self.score_multiplier

    @property
    def max_score(self) -> int:
        highest = sum(max(o.value for o in self.options_for(i)) for i in self.items)
        return highest * self.score_multiplier

    def band_for(self, total: int) -> Band:
        for band in self.bands:
            if band.min <= total <= band.max:
                return band
        raise ValueError(f"{self.id}: score {total} is outside every band")

    @model_validator(mode="after")
    def _check_consistency(self) -> Instrument:
        item_ids = [item.id for item in self.items]
        if len(set(item_ids)) != len(item_ids):
            raise ValueError(f"{self.id}: item ids must be unique")
        for item in self.items:
            values = [option.value for option in self.options_for(item)]
            if len(set(values)) != len(values):
                raise ValueError(f"{self.id}/{item.id}: option values must be unique")
            if item.end_if is not None and item.end_if not in values:
                raise ValueError(f"{self.id}/{item.id}: end_if must be one of its values")

        if self.bands[0].min != self.min_score:
            raise ValueError(f"{self.id}: first band must start at {self.min_score}")
        if self.bands[-1].max != self.max_score:
            raise ValueError(f"{self.id}: last band must end at {self.max_score}")
        for previous, current in zip(self.bands, self.bands[1:], strict=False):
            if current.min != previous.max + 1:
                raise ValueError(f"{self.id}: bands must be contiguous without gaps or overlap")
        if any(band.min > band.max for band in self.bands):
            raise ValueError(f"{self.id}: a band has min above max")
        return self


class Catalog:
    def __init__(self, instruments: Iterable[Instrument]) -> None:
        self._by_id: dict[str, Instrument] = {}
        for instrument in instruments:
            if instrument.id in self._by_id:
                raise ValueError(f"Duplicate instrument id: {instrument.id}")
            self._by_id[instrument.id] = instrument

    def __iter__(self) -> Iterator[Instrument]:
        return iter(self._by_id.values())

    def __len__(self) -> int:
        return len(self._by_id)

    def get(self, instrument_id: str) -> Instrument | None:
        return self._by_id.get(instrument_id)

    @property
    def themes(self) -> list[str]:
        return sorted({theme for instrument in self for theme in instrument.themes})

    def prompt_facts(self) -> str:
        """One paragraph per instrument, placed in the chat model's system prompt."""
        lines = []
        for instrument in self:
            lines.append(
                f"- {instrument.name}: measures {instrument.measures}. "
                f"{len(instrument.items)} questions, score range "
                f"{instrument.min_score} to {instrument.max_score}. {instrument.summary}"
            )
        return "\n".join(lines)


def load_instrument(path: Path) -> Instrument:
    with path.open(encoding="utf-8") as handle:
        return Instrument.model_validate(yaml.safe_load(handle))


def load_catalog(directory: Path = CATALOG_DIR) -> Catalog:
    return Catalog(load_instrument(path) for path in sorted(directory.glob("*.yaml")))
