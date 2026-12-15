"""Scoring is plain arithmetic in code. The LLM never computes or reports a score."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from server.assessments.models import Band, Instrument


class ScoringError(ValueError):
    pass


@dataclass(frozen=True)
class Result:
    instrument_id: str
    instrument_name: str
    total: int
    max_total: int
    band: Band
    flagged_items: tuple[str, ...]


def score(instrument: Instrument, answers: Mapping[str, int]) -> Result:
    expected = {item.id for item in instrument.items}
    missing = expected - answers.keys()
    extra = answers.keys() - expected
    if missing:
        raise ScoringError(f"{instrument.id}: unanswered items {sorted(missing)}")
    if extra:
        raise ScoringError(f"{instrument.id}: unknown items {sorted(extra)}")

    raw = 0
    flagged = []
    for item in instrument.items:
        value = answers[item.id]
        allowed = {option.value for option in instrument.options_for(item)}
        if isinstance(value, bool) or value not in allowed:
            raise ScoringError(f"{instrument.id}/{item.id}: {value!r} is not a valid answer")
        raw += value
        if item.safety_flag is not None and value >= item.safety_flag.min_value:
            flagged.append(item.id)

    total = raw * instrument.score_multiplier
    return Result(
        instrument_id=instrument.id,
        instrument_name=instrument.name,
        total=total,
        max_total=instrument.max_score,
        band=instrument.band_for(total),
        flagged_items=tuple(flagged),
    )
