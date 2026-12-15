from __future__ import annotations

import pytest
from pydantic import ValidationError

from server.assessments.answer_parser import Intent, match_option, parse_answer
from server.assessments.engine import AssessmentSession
from server.assessments.models import Instrument
from server.assessments.scoring import ScoringError, score
from server.conversation.themes import CONFIRMED_THEMES, THEME_CUES, THEME_DESCRIPTIONS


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
    assert {i.id for i in catalog} == {"phq9", "gad7", "who5", "auditc", "pcl5"}


@pytest.mark.parametrize(
    ("instrument_id", "items", "max_score"),
    [("phq9", 9, 27), ("gad7", 7, 21), ("who5", 5, 100), ("auditc", 3, 12), ("pcl5", 20, 80)],
)
def test_instrument_shape(catalog, instrument_id, items, max_score):
    instrument = catalog.get(instrument_id)
    assert len(instrument.items) == items
    assert instrument.min_score == 0
    assert instrument.max_score == max_score
    assert instrument.source and instrument.licence


@pytest.mark.parametrize("instrument_id", ["phq9", "gad7"])
def test_phq_family_options(catalog, instrument_id):
    assert [o.label for o in catalog.get(instrument_id).options] == [
        "Not at all",
        "Several days",
        "More than half the days",
        "Nearly every day",
    ]


def test_only_phq9_item_9_carries_a_safety_flag(catalog):
    flagged = [item.id for i in catalog for item in i.items if item.safety_flag]
    assert flagged == ["phq9_9"]
    assert catalog.get("phq9").items[8].safety_flag.min_value == 1


def test_every_catalog_theme_is_described(catalog):
    assert set(catalog.themes) <= set(THEME_DESCRIPTIONS) | set(CONFIRMED_THEMES)
    assert set(CONFIRMED_THEMES) <= set(THEME_CUES)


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


def test_every_shipped_instrument_checks_the_persons_own_words(catalog):
    assert {i.scale for i in catalog} <= {"frequency", "intensity"}


# --- WHO-5, AUDIT-C, PCL-5 -------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_each", "total", "band"), [(2, 40, "Below 50"), (3, 60, "50 or above")]
)
def test_who5_is_scored_as_a_percentage(catalog, raw_each, total, band):
    who5 = catalog.get("who5")
    result = score(who5, {item.id: raw_each for item in who5.items})
    assert (result.total, result.max_total, result.band.label) == (total, 100, band)


def test_who5_cut_off_is_below_50(catalog):
    who5 = catalog.get("who5")
    assert who5.band_for(48).label == "Below 50"  # raw 12
    assert who5.band_for(52).label == "50 or above"  # raw 13
    assert who5.higher_is_better


@pytest.mark.parametrize(
    ("total", "band"),
    [(2, "Below the threshold"), (3, "At the threshold"), (4, "Above the threshold")],
)
def test_auditc_thresholds(catalog, total, band):
    assert catalog.get("auditc").band_for(total).label == band


def test_auditc_stops_after_never_and_scores_zero(catalog):
    session = AssessmentSession(catalog.get("auditc"))
    session.record(0)  # "Never" to "How often do you have a drink containing alcohol?"
    assert session.is_complete
    assert session.result().total == 0


def test_auditc_reads_the_new_options_with_each_question(catalog):
    session = AssessmentSession(catalog.get("auditc"))
    assert session.options_changed
    session.record(3)
    assert session.options_changed
    assert "1 or 2" in session.question(with_options=session.options_changed)
    session.record(1)
    assert session.options_changed
    assert "daily or almost daily" in session.question(with_options=session.options_changed)


def test_same_options_are_not_read_again(catalog):
    session = AssessmentSession(catalog.get("pcl5"))
    session.record(1)
    assert not session.options_changed


@pytest.mark.parametrize(
    ("total", "band"), [(30, "Below the cut-point"), (31, "At or above the cut-point")]
)
def test_pcl5_cut_point(catalog, total, band):
    assert catalog.get("pcl5").band_for(total).label == band


def test_end_if_must_be_one_of_the_items_values(catalog):
    data = catalog.get("auditc").model_dump()
    data["items"][0]["end_if"] = 9
    with pytest.raises(ValidationError):
        Instrument.model_validate(data)


@pytest.mark.parametrize(
    ("spoken", "accepted"),
    [("yes", False), ("it does", False), ("quite a lot actually", True), ("not much", True)],
)
async def test_how_much_answers_need_a_word_for_how_much(catalog, llm, spoken, accepted):
    pcl5 = catalog.get("pcl5")
    llm.answers["choice"] = "Quite a bit"
    parsed = await parse_answer(llm, pcl5, pcl5.items[0], spoken)
    assert (parsed.intent is Intent.ANSWER) is accepted


@pytest.mark.parametrize(
    ("item", "spoken", "value"),
    [
        (0, "never", 0),
        (0, "once a week", 2),
        (1, "three", 1),
        (1, "a couple", 0),
        (2, "monthly", 2),
    ],
)
def test_auditc_plain_answers_match_without_the_model(catalog, item, spoken, value):
    auditc = catalog.get("auditc")
    options = auditc.options_for(auditc.items[item])
    assert match_option(spoken, options).value == value
