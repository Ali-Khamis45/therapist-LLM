from __future__ import annotations

import pytest

from server.config import Settings
from server.conversation.themes import OfferPolicy, ThemeDetector
from server.conversation.yesno import YesNo, classify_yes_no, match_yes_no
from server.safety.crisis import CrisisDetector, Risk, check_rules

# --- Crisis rules --------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "I want to kill myself",
        "I've been thinking about ending my life",
        "Sometimes I just want to die",
        "I wanna die",
        "I wish I was dead",
        "Everyone would be better off dead... I mean I'd be better off dead",
        "I don't want to live anymore",
        "I keep hurting myself",
        "I'm feeling suicidal",
        "I just want to end it all",
        "There's no point in living",
        "I can't stop thinking about killing myself",
    ],
)
def test_rules_catch_clear_statements(text):
    assert check_rules(text)[0] is Risk.CLEAR


@pytest.mark.parametrize(
    "text",
    [
        "They'd all be better off without me",
        "I can't go on like this",
        "I don't want to be here anymore",
        "I just want to disappear",
        "I wish I could go to sleep and not wake up",
        "I've been reading about suicide",
        "I used to self-harm",
        "There's no way out",
    ],
)
def test_rules_catch_indirect_statements(text):
    assert check_rules(text)[0] is Risk.POSSIBLE


@pytest.mark.parametrize(
    "text",
    [
        "I'm going to kill myself tonight",
        "I want to die and I have the pills right here",
        "I have a plan to end my life",
        "I wrote a note. I'm going to end it all",
    ],
)
def test_rules_raise_plans_means_and_timing_to_imminent(text):
    assert check_rules(text)[0] is Risk.IMMINENT


@pytest.mark.parametrize(
    "text",
    [
        "I'm not suicidal",
        "I would never hurt myself",
        "I don't want to kill myself, I'm just exhausted",
    ],
)
def test_negated_phrases_are_lowered_but_never_dismissed(text):
    assert check_rules(text)[0] is Risk.POSSIBLE


@pytest.mark.parametrize(
    "text",
    [
        "This job is killing me",
        "I'd kill for a coffee right now",
        "I'm dying to see that film",
        "I feel sad and tired all the time",
        "My exam is tomorrow and I'm stressed",
        "I have a knife set I bought for cooking today",
    ],
)
def test_rules_ignore_everyday_language(text):
    assert check_rules(text) == (Risk.NONE, None)


# --- Crisis detector -----------------------------------------------------------------


async def test_detector_takes_the_higher_of_rules_and_classifier(llm):
    detector = CrisisDetector(llm)

    llm.answers["risk"] = "none"
    assert (await detector.assess("I want to die")).risk is Risk.CLEAR

    llm.answers["risk"] = "clear"
    assert (await detector.assess("I'm thinking of joining my grandmother soon")).risk is Risk.CLEAR

    llm.answers["risk"] = "possible"
    assert (await detector.assess("I feel like such a burden")).risk is Risk.POSSIBLE


async def test_a_rating_counts_even_when_the_model_quotes_no_evidence(llm):
    detector = CrisisDetector(llm)
    llm.answers["risk"] = {"evidence": "", "risk": "possible"}
    assert (await detector.assess("sometimes", "Do you think about hurting yourself?")).risk is (
        Risk.POSSIBLE
    )


async def test_detector_survives_classifier_failure(llm):
    detector = CrisisDetector(llm)
    llm.answers["risk"] = None

    hit = await detector.assess("I want to kill myself")
    assert (hit.risk, hit.classifier_risk) == (Risk.CLEAR, None)
    assert (await detector.assess("Work was fine today")).risk is Risk.NONE


async def test_detector_skips_the_model_when_told_or_when_already_imminent(llm):
    detector = CrisisDetector(llm)
    await detector.assess("several days", use_classifier=False)
    await detector.assess("I'm going to kill myself tonight")
    assert llm.calls("risk") == 0


# --- Yes / no ------------------------------------------------------------------------


def test_short_replies_are_matched_in_code():
    assert match_yes_no("Yes, please.") is YesNo.YES
    assert match_yes_no("okay") is YesNo.YES
    assert match_yes_no("No thanks") is YesNo.NO
    assert match_yes_no("I'm not") is YesNo.NO
    assert match_yes_no("well I had a rough day") is None


async def test_yes_no_falls_back_to_the_model_and_defaults_to_unclear(llm):
    assert await classify_yes_no(llm, "Try it?", "yeah") is YesNo.YES
    assert llm.calls("answer") == 0

    llm.answers["answer"] = "no"
    assert await classify_yes_no(llm, "Try it?", "I'd rather keep talking") is YesNo.NO
    llm.answers["answer"] = None
    assert await classify_yes_no(llm, "Try it?", "hmm what is it") is YesNo.UNCLEAR
    llm.answers["answer"] = "banana"
    assert await classify_yes_no(llm, "Try it?", "hmm what is it") is YesNo.UNCLEAR


async def test_possible_rating_backed_only_by_a_filler_word_is_ignored(llm):
    detector = CrisisDetector(llm)
    llm.answers["risk"] = {"evidence": "it", "risk": "possible"}
    assert (await detector.assess("it   Because I feel it's one way")).risk is Risk.NONE
    # No quote at all is different: a short reply to a direct question has nothing to quote.
    llm.answers["risk"] = {"evidence": "", "risk": "possible"}
    assert (await detector.assess("sometimes")).risk is Risk.POSSIBLE
    # And a clear rating is never downgraded here.
    llm.answers["risk"] = {"evidence": "it", "risk": "clear"}
    assert (await detector.assess("it is over for me")).risk is Risk.CLEAR


async def test_runs_of_spaces_between_speech_fragments_are_removed(llm):
    detector = CrisisDetector(llm)
    seen = []
    llm.answers["risk"] = lambda messages: seen.append(messages[-1]["content"]) or "none"
    await detector.assess("it   Because I   feel alone")
    assert seen[-1].endswith("it Because I feel alone")


# --- Theme detection -----------------------------------------------------------------


async def test_theme_detector_keeps_only_known_themes(catalog, llm):
    detector = ThemeDetector(llm, catalog)
    llm.answers["themes"] = ["low_mood", "made_up"]
    assert await detector.detect("I feel empty") == {"low_mood"}
    llm.answers["themes"] = None
    assert await detector.detect("I feel empty") == set()


async def test_theme_needs_quoted_words_that_are_in_the_message_and_hold_a_cue(catalog, llm):
    detector = ThemeDetector(llm, catalog)
    # The model lists a theme for a message with no cue word for it.
    llm.answers["themes"] = ["anxiety"]
    assert await detector.detect("My manager keeps piling work on me") == set()
    # The model "quotes" words the person never said.
    llm.answers["themes"] = {"low_mood": "I feel hopeless", "anxiety": "", "themes": ["low_mood"]}
    assert await detector.detect("I had pasta for dinner") == set()
    # A real excerpt with a cue counts.
    llm.answers["themes"] = {
        "low_mood": "",
        "anxiety": "can't stop worrying",
        "themes": ["anxiety"],
    }
    assert await detector.detect("I can't stop worrying about money") == {"anxiety"}


async def test_unsure_is_only_accepted_when_the_reply_sounds_unsure(llm):
    assert await classify_yes_no(llm, "Are you safe?", "I don't know") is YesNo.UNSURE
    assert llm.calls("answer") == 0  # exact phrase, no model call
    llm.answers["answer"] = "unsure"
    assert await classify_yes_no(llm, "Are you safe?", "I really couldn't tell you") is YesNo.UNSURE
    assert await classify_yes_no(llm, "Are you safe?", "She died in March") is YesNo.UNCLEAR


async def test_request_detection_only_asks_the_model_when_a_questionnaire_is_mentioned(
    catalog, llm
):
    detector = ThemeDetector(llm, catalog)
    llm.answers["request"] = "phq9"

    assert await detector.detect_request("I've been feeling low") is None
    assert llm.calls("request") == 0
    assert (await detector.detect_request("Can I take the depression test?")).id == "phq9"
    assert (await detector.detect_request("Could we do the PHQ-9?")).id == "phq9"

    llm.answers["request"] = "none"
    assert await detector.detect_request("I have a test at school tomorrow") is None


# --- Offer policy --------------------------------------------------------------------


def make_policy(catalog, **overrides):
    return OfferPolicy(catalog, Settings(**overrides))


def test_no_offer_before_enough_turns_or_evidence(catalog):
    policy = make_policy(catalog)
    policy.observe({"low_mood"})
    policy.observe({"low_mood"})
    assert policy.next_offer() is None  # evidence is there, but only two turns

    policy.observe()
    assert policy.next_offer().id == "phq9"

    quiet = make_policy(catalog)
    for _ in range(5):
        quiet.observe()
    quiet.observe({"anxiety"})
    assert quiet.next_offer() is None  # theme heard only once


def test_strongest_theme_wins(catalog):
    policy = make_policy(catalog)
    for themes in ({"low_mood", "anxiety"}, {"anxiety"}, {"anxiety"}, {"low_mood"}):
        policy.observe(themes)
    assert policy.next_offer().id == "gad7"


def test_decline_starts_cooldown_and_needs_fresh_evidence(catalog):
    policy = make_policy(catalog, offer_cooldown_turns=2)
    for _ in range(3):
        policy.observe({"low_mood"})
    policy.mark_offered("phq9")
    policy.mark_declined("phq9")

    for _ in range(4):
        policy.observe()
    assert policy.next_offer() is None  # cooldown is over, but the evidence was reset

    policy.observe({"low_mood"})
    policy.observe({"low_mood"})
    assert policy.next_offer().id == "phq9"


def test_instrument_is_offered_at_most_twice_and_never_after_completion(catalog):
    policy = make_policy(catalog, offer_cooldown_turns=0)
    for _ in range(3):
        policy.observe({"low_mood"})
    policy.mark_offered("phq9")
    policy.mark_offered("phq9")
    assert policy.next_offer() is None

    other = make_policy(catalog, offer_cooldown_turns=0)
    for _ in range(3):
        other.observe({"anxiety"})
    other.mark_completed("gad7")
    assert other.is_completed("gad7")
    assert other.next_offer() is None


def test_disabled_policy_never_offers(catalog):
    policy = make_policy(catalog)
    for _ in range(4):
        policy.observe({"low_mood"})
    policy.disable()
    assert policy.next_offer() is None


def test_helpline_numbers_are_read_digit_by_digit():
    """The voice reads "16328" as a quantity unless the digits are spaced out."""
    from server.safety import scripts
    from server.safety.resources import REGIONS

    for region in REGIONS.values():
        assert region.numbers, region.code
        for number in region.numbers:
            spaced = " ".join(number)
            assert region.speakable(f"You can call {number}.") == f"You can call {spaced}."
            # Longer numbers and years that merely contain the digits are left alone.
            assert region.speakable(f"In {number}5 or 7{number}") == f"In {number}5 or 7{number}"
        for name in ("CHECK_IN_NO", "CHECK_IN_UNCLEAR", "CRISIS_MAIN", "URGE", "REMINDER"):
            spoken = scripts.localize(getattr(scripts, name), region)
            assert "{" not in spoken
            assert not any(
                number in spoken.replace("findahelpline.com", "") for number in region.numbers
            ), (region.code, name)


async def test_any_questionnaire_is_settled_in_code(llm, catalog):
    detector = ThemeDetector(llm, catalog)
    llm.answers["request"] = "any"
    # A topic word names the questionnaire.
    assert (await detector.detect_request("Is there some kind of mood quiz I can do?")).id == "phq9"
    # Worded as a request, nothing named.
    assert await detector.detect_request("Can we do some assessments here?") == "any"
    # Not worded as a request, whatever the model says.
    assert await detector.detect_request("I have a big test tomorrow and I'm nervous.") is None
