from __future__ import annotations

import pytest
from pydantic import ValidationError

from server.assessments.answer_parser import Intent, match_option, parse_answer
from server.assessments.engine import AssessmentSession
from server.assessments.models import Instrument
from server.assessments.scoring import ScoringError, score
from server.conversation.themes import THEME_DESCRIPTIONS


def answers_totalling(instrument, total):
    """Spread `total` points over the items, filling from the first item."""
    answers = {}
    for item in instrument.items:
        value = min(3, total)
        answers[item.id] = value
        total -= value
    assert total == 0
    return answers


# --- Catalog -------------------------------------------------------------------------


def test_catalog_loads_expected_instruments(catalog):
    assert {i.id for i in catalog} == {"phq9", "gad7"}


@pytest.mark.parametrize(
    ("instrument_id", "items", "max_score"), [("phq9", 9, 27), ("gad7", 7, 21)]
)
def test_instrument_shape(catalog, instrument_id, items, max_score):
    instrument = catalog.get(instrument_id)
    assert len(instrument.items) == items
    assert instrument.min_score == 0
    assert instrument.max_score == max_score
    assert [o.label for o in instrument.options] == [
        "Not at all",
        "Several days",
        "More than half the days",
        "Nearly every day",
    ]
    assert instrument.source and instrument.licence


def test_only_phq9_item_9_carries_a_safety_flag(catalog):
    flagged = [item.id for i in catalog for item in i.items if item.safety_flag]
    assert flagged == ["phq9_9"]
    assert catalog.get("phq9").items[8].safety_flag.min_value == 1


def test_every_catalog_theme_is_described(catalog):
    assert set(catalog.themes) <= set(THEME_DESCRIPTIONS)


def test_bands_with_a_gap_are_rejected(catalog):
    data = catalog.get("gad7").model_dump()
    data["bands"][1]["min"] = 6  # leaves score 5 uncovered
    with pytest.raises(ValidationError, match="contiguous"):
        Instrument.model_validate(data)


def test_bands_must_reach_the_maximum(catalog):
    data = catalog.get("gad7").model_dump()
    data["bands"][-1]["max"] = 20
    with pytest.raises(ValidationError, match="last band"):
        Instrument.model_validate(data)


# --- Scoring -------------------------------------------------------------------------

PHQ9_BANDS = [
    (0, "Minimal"), (4, "Minimal"), (5, "Mild"), (9, "Mild"), (10, "Moderate"),
    (14, "Moderate"), (15, "Moderately severe"), (19, "Moderately severe"),
    (20, "Severe"), (27, "Severe"),
]  # fmt: skip
GAD7_BANDS = [
    (0, "Minimal"), (4, "Minimal"), (5, "Mild"), (9, "Mild"), (10, "Moderate"),
    (14, "Moderate"), (15, "Severe"), (21, "Severe"),
]  # fmt: skip


@pytest.mark.parametrize(("total", "band"), PHQ9_BANDS)
def test_phq9_band_boundaries(catalog, total, band):
    instrument = catalog.get("phq9")
    result = score(instrument, answers_totalling(instrument, total))
    assert (result.total, result.max_total, result.band.label) == (total, 27, band)


@pytest.mark.parametrize(("total", "band"), GAD7_BANDS)
def test_gad7_band_boundaries(catalog, total, band):
    instrument = catalog.get("gad7")
    result = score(instrument, answers_totalling(instrument, total))
    assert (result.total, result.max_total, result.band.label) == (total, 21, band)


def test_score_reports_flagged_items(catalog):
    instrument = catalog.get("phq9")
    answers = dict.fromkeys((i.id for i in instrument.items), 0)
    assert score(instrument, answers).flagged_items == ()
    answers["phq9_9"] = 1
    assert score(instrument, answers).flagged_items == ("phq9_9",)


def test_score_rejects_incomplete_unknown_and_invalid_answers(catalog):
    instrument = catalog.get("gad7")
    complete = dict.fromkeys((i.id for i in instrument.items), 1)
    with pytest.raises(ScoringError, match="unanswered"):
        score(instrument, {k: v for k, v in complete.items() if k != "gad7_3"})
    with pytest.raises(ScoringError, match="unknown"):
        score(instrument, {**complete, "phq9_1": 0})
    with pytest.raises(ScoringError, match="not a valid answer"):
        score(instrument, {**complete, "gad7_3": 4})
    with pytest.raises(ScoringError, match="not a valid answer"):
        score(instrument, {**complete, "gad7_3": True})


# --- Engine --------------------------------------------------------------------------


def test_session_reads_items_verbatim_and_in_order(catalog):
    instrument = catalog.get("gad7")
    session = AssessmentSession(instrument)

    opening = session.opening()
    assert instrument.stem in opening
    assert instrument.items[0].text in opening
    assert "not at all, several days, more than half the days, or nearly every day" in opening

    for index, item in enumerate(instrument.items):
        assert session.progress == (index + 1, 7)
        assert session.question() == item.text + "."
        assert session.record(2).flagged is False
    assert session.is_complete
    assert session.result().total == 14


def test_session_flags_the_safety_item_and_rejects_bad_values(catalog):
    session = AssessmentSession(catalog.get("phq9"))
    with pytest.raises(ValueError):
        session.record(7)
    for _ in range(8):
        assert session.record(0).flagged is False
    assert session.record(1).flagged is True


# --- Answer parsing ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spoken", "value"),
    [
        ("Not at all", 0),
        ("not at all.", 0),
        ("Never", 0),
        ("um, several days I guess", 1),
        ("a few days", 1),
        ("I'd say more than half the days", 2),
        ("Most days, honestly", 2),
        ("Yeah, nearly every day", 3),
        ("every day", 3),
        ("No", 0),
        ("Not really", 0),
    ],
)
def test_exact_answers_match_without_the_model(catalog, spoken, value):
    assert match_option(spoken, catalog.get("phq9").options).value == value


@pytest.mark.parametrize("spoken", ["not nearly every day", "sometimes", "it depends", "yes"])
def test_ambiguous_answers_are_not_matched_in_code(catalog, spoken):
    assert match_option(spoken, catalog.get("phq9").options) is None


async def test_parse_answer_uses_the_model_only_when_needed(catalog, llm):
    instrument = catalog.get("phq9")
    item = instrument.items[0]

    parsed = await parse_answer(llm, instrument, item, "several days")
    assert (parsed.intent, parsed.value) == (Intent.ANSWER, 1)
    assert (
        await parse_answer(llm, instrument, item, "Can you repeat that?")
    ).intent is Intent.REPEAT
    assert (await parse_answer(llm, instrument, item, "I want to stop")).intent is Intent.STOP
    assert llm.calls("choice") == 0

    llm.answers["choice"] = "More than half the days"
    parsed = await parse_answer(llm, instrument, item, "maybe four or five days a week")
    assert (parsed.intent, parsed.value) == (Intent.ANSWER, 2)
    assert llm.calls("choice") == 1


@pytest.mark.parametrize(
    ("model_choice", "intent"),
    [("unclear", Intent.UNCLEAR), ("stop", Intent.STOP), ("repeat", Intent.REPEAT),
     ("Often", Intent.UNCLEAR), (None, Intent.UNCLEAR)],
)  # fmt: skip
async def test_parse_answer_never_guesses(catalog, llm, model_choice, intent):
    instrument = catalog.get("phq9")
    llm.answers["choice"] = model_choice
    parsed = await parse_answer(llm, instrument, instrument.items[0], "hard to say really")
    assert parsed.intent is intent
    assert parsed.value is None


@pytest.mark.parametrize(
    ("spoken", "model_choice", "value"),
    [
        # No frequency in the person's words: the model's pick is not trusted.
        ("yes", "Nearly every day", None),
        ("definitely", "Nearly every day", None),
        ("a lot", "More than half the days", None),
        ("ugh, that one's me", "Nearly every day", None),
        # A plain negation only supports the lowest option.
        ("not much", "More than half the days", None),
        ("not really, my appetite is fine", "Not at all", 0),
        # A frequency expression supports whatever the model picked.
        ("about four or five days a week", "More than half the days", 2),
        ("pretty much constantly", "Nearly every day", 3),
        ("now and then", "Several days", 1),
        ("I'd say 3 days", "Several days", 1),
    ],
)
async def test_model_pick_needs_support_in_the_persons_words(
    catalog, llm, spoken, model_choice, value
):
    instrument = catalog.get("phq9")
    llm.answers["choice"] = model_choice
    parsed = await parse_answer(llm, instrument, instrument.items[0], spoken)
    assert parsed.value == value
    assert parsed.intent is (Intent.UNCLEAR if value is None else Intent.ANSWER)


async def test_unsure_answers_are_unclear_without_asking_the_model(catalog, llm):
    instrument = catalog.get("phq9")
    llm.answers["choice"] = "Not at all"
    for spoken in ("I don't know", "Not sure.", "hard to say"):
        assert (await parse_answer(llm, instrument, instrument.items[0], spoken)).intent is (
            Intent.UNCLEAR
        )
    assert llm.calls("choice") == 0


def test_shipped_instruments_use_the_frequency_guard(catalog):
    assert {i.scale for i in catalog} == {"frequency"}
