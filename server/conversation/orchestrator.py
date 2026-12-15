"""The state machine that owns the conversation.

The code decides what happens; the model only writes chat replies and classifies short
texts. Offers, questionnaire wording, scores and crisis responses are all fixed text.

    CHAT --theme evidence--> OFFER --yes--> ASSESSMENT --done--> RESULTS --> CHAT
    any state --crisis signal--> CRISIS (scripted) --> CHAT in safety mode

Each handler is an async generator of events: `Speak` (text to say aloud) and `UIEvent`
(something to show on screen). The terminal chat and the voice pipeline both consume them.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from server.assessments.answer_parser import Intent, match_option, parse_answer
from server.assessments.engine import AssessmentSession
from server.assessments.models import Catalog, Instrument
from server.assessments.scoring import Result
from server.config import Settings
from server.conversation import prompts
from server.conversation.guidance import turn_note
from server.conversation.speech import is_question, is_stock_opening, limit_sentences
from server.conversation.themes import ANY, OfferPolicy, ThemeDetector
from server.conversation.yesno import YesNo, classify_yes_no, match_yes_no
from server.llm import LLM, LLMError, Message
from server.safety import scripts
from server.safety.crisis import CrisisAssessment, CrisisDetector, Risk
from server.safety.resources import get_region, resources_payload
from server.text import normalize

log = logging.getLogger(__name__)

# A message that asks the companion something. An offer of a questionnaire never lands on
# such a turn: the person asked a question and gets an answer to it first.
# Signs, in the chat model's own reply, that it is running a questionnaire by itself.
_ASKS_AN_ITEM = re.compile(
    r"\b((first|next|second|third|fourth|fifth|last|final) (question|item|statement)|"
    r"question (number )?(one|two|three|four|five|\d+)|on a scale|scale (of|from)|"
    r"(0|zero) to (3|three|4|four|5|five)|(1|one) to (5|five|10|ten))\b"
)
_QUESTIONNAIRE_WORD = re.compile(
    r"\b(questionnaires?|checklists?|screenings?|screeners?|assessments?|quiz|quizzes|"
    r"surveys?)\b"
)
_PROPOSES = re.compile(
    r"\b(would you like|do you want|want|shall we|we could|we can|i can|i could|lets|let us|"
    r"how about|ready)\b( \w+){0,6}? "
    r"(try|take|do|start|begin|go through|run|complete|fill|answer|offer|give|ask)\b"
)

_POSITIONS = (
    ("first", "1", "one"),
    ("second", "2", "two"),
    ("third", "3", "three"),
    ("fourth", "4", "four"),
    ("fifth", "5", "five"),
)


def _listed(instruments: list[Instrument]) -> str:
    """ "low mood, anxiety, and drinking" """
    topics = [instrument.topic for instrument in instruments]
    return topics[0] if len(topics) == 1 else ", ".join(topics[:-1]) + ", and " + topics[-1]


def _pick_by_position(text: str, instruments: list[Instrument]) -> Instrument | None:
    """ "The third one", "number two", or just "three", for a list that was read out."""
    words = normalize(text).split()
    if len(words) > 4:
        return None  # a sentence, not a pick: "I didn't sleep last night"
    if "last" in words:
        return instruments[-1]
    bare = [word for word in words if word not in ("the", "number", "option", "please")]
    for index, (ordinal, digit, number) in enumerate(_POSITIONS[: len(instruments)]):
        if ordinal in words or bare in ([digit], [number]):
            return instruments[index]
    return None


_ASKS_SOMETHING = re.compile(
    r"\?|\b(what (should|can|do|would)|how (do|can|should) i|any (ideas|advice|suggestions|tips)|"
    r"should i|can you|could you|do you (think|have|know)|are you|tell me)\b",
    re.I,
)


class State(StrEnum):
    CHAT = "chat"
    OFFER = "offer"
    ASSESSMENT = "assessment"
    RESULTS = "results"
    CRISIS = "crisis"


class CrisisStep(StrEnum):
    CHECK_IN = "check_in"  # asked whether they are having thoughts of suicide or self-harm
    ASK_SAFETY = "ask_safety"  # gave resources and asked whether they are safe right now


@dataclass(frozen=True)
class Speak:
    text: str
    scripted: bool = False  # True for fixed text, False for a sentence from the model


@dataclass(frozen=True)
class UIEvent:
    kind: str
    data: dict[str, Any] = field(default_factory=dict)


Event = Speak | UIEvent


class _EarlyReply:
    """A chat reply that the model starts writing while the safety check is running.

    Nothing from it is spoken or remembered until the caller asks for `deltas()`, which
    it does only once the check has passed. Otherwise `cancel()` throws it away.
    """

    def __init__(self, stream: AsyncIterator[str]) -> None:
        self._queue: asyncio.Queue[str | LLMError | None] = asyncio.Queue()
        self._task = asyncio.create_task(self._pump(stream))

    async def _pump(self, stream: AsyncIterator[str]) -> None:
        try:
            async for delta in stream:
                await self._queue.put(delta)
        except LLMError as exc:
            await self._queue.put(exc)
        finally:
            await self._queue.put(None)

    async def deltas(self) -> AsyncIterator[str]:
        while (item := await self._queue.get()) is not None:
            if isinstance(item, LLMError):
                raise item
            yield item

    async def cancel(self) -> None:
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task


class Orchestrator:
    def __init__(self, llm: LLM, catalog: Catalog, settings: Settings | None = None) -> None:
        self._llm = llm
        self._catalog = catalog
        self._settings = settings or Settings()
        self._region = get_region(self._settings.region)
        self._crisis = CrisisDetector(llm)
        self._themes = ThemeDetector(llm, catalog)
        self._policy = OfferPolicy(catalog, self._settings)

        self.state = State.CHAT
        self.safety_mode = False
        self.history: list[Message] = []
        self.results: list[Result] = []

        self._notes: list[str] = []
        self._turn = 0
        self._pending_offer: Instrument | None = None
        self._session: AssessmentSession | None = None
        self._assessment_start = 0
        self._unclear_count = 0
        self._crisis_step: CrisisStep | None = None
        self._last_check_in_turn: int | None = None
        self._check_ins = 0  # how many times the check-in question has been asked
        self._choosing = False  # the topics were just listed; the next turn may pick one
        self._choice_asks = 0  # times "which one?" has been asked again
        self._took_over: Instrument | bool | None = None  # see _runs_questionnaire
        # Item wordings, to recognise the chat model reciting one. Short ones are left
        # out: three ordinary words turn up in ordinary sentences.
        self._item_texts = [
            text
            for instrument in catalog
            for item in instrument.items
            if len((text := normalize(item.text)).split()) >= 4
        ]
        self._last_urge_turn: int | None = None
        self._flagged_turns = 0
        self._safety_asked_again = False
        # First sentences of the model's recent replies, so it can be told not to reuse them.
        self._openings: list[str] = []
        # Words from turns whose handling was cut short (the person kept talking).
        self._unhandled = ""

    # --- Public API ----------------------------------------------------------------

    async def start(self) -> AsyncIterator[Event]:
        yield self._set_state(State.CHAT)
        yield self._script(scripts.GREETING)

    async def handle_user_turn(
        self, text: str, *, replaces_unanswered: bool = False
    ) -> AsyncIterator[Event]:
        text = " ".join(text.split())  # speech fragments arrive joined by runs of spaces
        if not text:
            return
        if replaces_unanswered and self._unhandled:
            # `text` is everything said since the companion last spoke, heard again as a
            # whole. It takes the place of the pieces noted so far.
            while self.history and self.history[-1]["role"] == "user":
                self.history.pop()
            self._unhandled, continued = "", True
        else:
            continued = bool(self._unhandled)
        # Counted once per turn that is answered. When the person carries on after a
        # pause, the pieces are one turn; counting each piece used up the wait before a
        # second check-in within a few sentences.
        if not continued:
            self._turn += 1
        previous = self._last_assistant_text()
        self._remember("user", text)

        # In a voice conversation a pause mid-sentence ends the turn, and when the person
        # carries on, the handling of the first half is cancelled. Those words must not be
        # lost, least of all to the safety check, so they are handled with this turn.
        text = f"{self._unhandled} {text}".strip()
        self._unhandled = text
        routine = self._is_routine_answer(text)

        in_assessment = self.state is State.ASSESSMENT
        # The classifier is not shown the companion's last line when that line was a
        # questionnaire item (it makes the model over-read symptom answers) or one of the
        # crisis protocol's own questions (the reply to those is read by the yes/no
        # check, and with the question in view the model flags any reply at all).
        # A short reply to a protocol question keeps the question: "sometimes" means
        # nothing without it.
        short = len(text.split()) <= 5
        scripted_question = in_assessment or (self._crisis_step is not None and not short)
        early = self._start_early_reply(text) if not routine else None
        try:
            assessment = await self._crisis.assess(
                text, None if scripted_question else previous, use_classifier=not routine
            )
            async for event in self._route(text, assessment, in_assessment, early):
                yield event
        finally:
            if early is not None:
                await early.cancel()
        self._unhandled = ""  # only reached when the turn was handled to the end

    async def _route(
        self,
        text: str,
        assessment: CrisisAssessment,
        in_assessment: bool,
        early: _EarlyReply | None,
    ) -> AsyncIterator[Event]:
        """Send the turn to the handler for the current state, crisis signals first."""
        risk = assessment.risk
        if risk is not Risk.NONE:
            log.info("Crisis signal %s (rule=%r)", risk.name, assessment.rule_match)
        if in_assessment and risk is Risk.POSSIBLE and assessment.rule_risk is Risk.NONE:
            # Answers here describe symptoms. A vague model-only hint does not interrupt;
            # phrase rules, clear statements and the instrument's own safety item still do.
            risk = Risk.NONE
        if risk is Risk.POSSIBLE and self.state is not State.CRISIS and self._checked_in_recently():
            risk = Risk.NONE

        if risk is not Risk.NONE or self.state is State.CRISIS:
            handler = self._crisis_turn(text, risk)
        elif self.state is State.OFFER:
            handler = self._offer_turn(text)
        elif self.state is State.ASSESSMENT:
            handler = self._assessment_turn(text)
        else:
            handler = self._chat_turn(text, early=early)
        async for event in handler:
            yield event

    def _start_early_reply(self, text: str) -> _EarlyReply | None:
        """Begin the chat reply before the safety check is back, when that is worth it.

        Only for a plain chat turn: no questionnaire request to detect first, no offer
        to make, and no safety mode, since each of those changes what the reply should be.
        """
        if not self._settings.parallel_safety_check:
            return None
        if self.state is not State.CHAT or self.safety_mode or self._choosing:
            return None
        if self._themes.may_be_request(text):
            return None
        if not _ASKS_SOMETHING.search(text) and self._policy.next_offer() is not None:
            return None
        return _EarlyReply(self._reply_stream(text, offer_turn=False))

    @property
    def expected_answers(self) -> str:
        """Words speech recognition should expect next, or "".

        Only where the answers are long, distinct phrases: the options of a questionnaire
        item, and the topics to choose from. Never for a yes/no question: nudging the
        recogniser toward "no" on "are you safe right now?" would be the wrong help.
        """
        if self.state is State.ASSESSMENT and self._session is not None:
            return " ".join(f"{option.label}." for option in self._session.current_options())
        if self._choosing:
            return " ".join(f"{i.topic.capitalize()}." for i in self._open_instruments())
        return ""

    @property
    def question_number(self) -> int | None:
        """The number of the question that is open, or None outside an assessment."""
        if self.state is not State.ASSESSMENT or self._session is None:
            return None
        return self._session.progress[0]

    def accepts_option(self, value: int, number: int | None = None) -> bool:
        """Whether a tapped answer belongs to the question that is open right now.

        `number` is the question the tap was made on. A tap that arrives after that
        question was already answered (a double tap, or a tap made while a spoken answer
        was still being worked out) must not be counted for the next question.
        """
        if self.state is not State.ASSESSMENT or self._session is None:
            return False
        if number is not None and number != self._session.progress[0]:
            return False
        return value in {option.value for option in self._session.current_options()}

    async def handle_option_selected(
        self, value: int, number: int | None = None
    ) -> AsyncIterator[Event]:
        """The person tapped an answer on screen during an assessment."""
        if not self.accepts_option(value, number):
            return
        async for event in self._record_answer(value):
            yield event

    # --- Chat ----------------------------------------------------------------------

    async def _chat_turn(
        self, text: str, *, flagged: bool = False, early: _EarlyReply | None = None
    ) -> AsyncIterator[Event]:
        offer: Instrument | None = None
        if not self.safety_mode:
            if self._choosing:
                handled = False
                async for event in self._choice_turn(text):
                    handled = True
                    yield event
                if handled:
                    return
            requested = await self._themes.detect_request(text)
            if requested == ANY:
                async for event in self._offer_questionnaire():
                    yield event
                return
            if requested is not None and not self._policy.is_completed(requested.id):
                async for event in self._start_assessment(requested, scripts.REQUEST_ACCEPTED):
                    yield event
                return
            if not _ASKS_SOMETHING.search(text):
                offer = self._policy.next_offer()

        stream = early.deltas() if early is not None and offer is None else None
        async for event in self._reply(text, offer_turn=offer is not None, stream=stream):
            yield event

        # The chat model started to offer or run a questionnaire on its own. That part of
        # its reply was dropped; the real offer, worded and scored by the app, goes here.
        took_over, self._took_over = self._took_over, None
        if took_over is not None and offer is None:
            named = took_over if isinstance(took_over, Instrument) else None
            async for event in self._offer_questionnaire(named):
                yield event

        if offer is not None:
            self._pending_offer = offer
            self._policy.mark_offered(offer.id)
            yield self._set_state(State.OFFER)
            yield UIEvent("offer", {"instrument": offer.id, "name": offer.name})
            yield self._script(offer.offer)

        if flagged:
            self._flagged_turns += 1
            if self._flagged_turns % self._settings.crisis_reminder_every == 0:
                yield self._script(scripts.REMINDER)

        if not self.safety_mode:
            self._policy.observe(await self._themes.detect(text))

    async def _choice_turn(self, text: str) -> AsyncIterator[Event]:
        """The reply to "which one would you like?".

        Yields nothing when the reply is about something else; the turn is then handled
        as ordinary chat.
        """
        self._choosing = False
        available = self._open_instruments()
        picked = self._themes.pick_by_topic(text, available) or _pick_by_position(text, available)
        answer = match_yes_no(text)
        words = len(normalize(text).split())
        asked_again = False
        if picked is None and answer is None and words > 2:
            requested = await self._themes.detect_request(text, force=True)
            if isinstance(requested, Instrument) and requested in available:
                picked = requested
            asked_again = requested == ANY
        if picked is not None:
            async for event in self._start_assessment(picked, scripts.REQUEST_ACCEPTED):
                yield event
        elif answer is YesNo.NO:
            yield self._script(scripts.OFFER_DECLINED)
        elif (answer is YesNo.YES or asked_again or words <= 2) and self._choice_asks < 2:
            # "Sure", a misheard word, or the same request again: none of them a choice.
            self._choice_asks += 1
            self._choosing = True
            yield self._script(scripts.CHOOSE_AGAIN.format(topics=_listed(available)))

    def _open_instruments(self) -> list[Instrument]:
        """Questionnaires not yet completed, in the order they are read out."""
        available = [i for i in self._catalog if not self._policy.is_completed(i.id)]
        return sorted(available, key=lambda instrument: instrument.menu_order)

    async def _offer_questionnaire(self, named: Instrument | None = None) -> AsyncIterator[Event]:
        """They want a questionnaire and have not said which one.

        If what they have said so far points to one, that one is offered with its own
        yes/no question. Otherwise the topics are listed and they choose.
        """
        available = self._open_instruments()
        if not available:
            yield self._script(scripts.NONE_LEFT)
            return
        pick = named if named in available else self._policy.most_likely()
        if pick is None and len(available) == 1:
            pick = available[0]
        if pick is not None:
            self._pending_offer = pick
            self._policy.mark_offered(pick.id)
            yield self._set_state(State.OFFER)
            yield UIEvent("offer", {"instrument": pick.id, "name": pick.name})
            yield self._script(pick.offer)
            return
        self._choosing = True
        self._choice_asks = 0
        yield self._script(scripts.CHOOSE.format(topics=_listed(available)))

    def _runs_questionnaire(self, sentence: str) -> Instrument | bool:
        """Whether a sentence of the chat model's reply offers or asks a questionnaire.

        The model is told not to, and sometimes does anyway, with items it makes up.
        Explaining what a questionnaire measures is fine and is not matched.
        """
        normalized = normalize(sentence)
        named = next((i for i in self._catalog if normalize(i.name) in normalized), None)
        asks_item = any(text in normalized for text in self._item_texts)
        if asks_item or _ASKS_AN_ITEM.search(normalized):
            return named or True
        about_one = named is not None or _QUESTIONNAIRE_WORD.search(normalized)
        if about_one and _PROPOSES.search(normalized):
            return named or True
        return False

    def _reply_stream(self, text: str, *, offer_turn: bool) -> AsyncIterator[str]:
        settings = self._settings
        note = turn_note(text)
        if note is not None:
            log.info("Turn guidance: %s", note[0])
        return self._llm.stream(
            self._messages(offer_turn=offer_turn, note=note[1] if note else None),
            max_tokens=settings.reply_max_tokens,
            temperature=settings.llm_temperature,
        )

    async def _reply(
        self, text: str, *, offer_turn: bool = False, stream: AsyncIterator[str] | None = None
    ) -> AsyncIterator[Event]:
        """Stream the model's reply, sentence by sentence, kept short for speech.

        On an offer turn the scripted offer follows and ends with its own question, so
        the reply is held to two sentences and any question in it is dropped.
        """
        settings = self._settings
        if stream is None:
            stream = self._reply_stream(text, offer_turn=offer_turn)
        # The history entry grows sentence by sentence, before each one is handed to
        # speech. If the person interrupts and this generator is dropped mid-reply, what
        # was already said is still in the history.
        entry: Message | None = None
        # A first sentence that is a set phrase, or one the model has opened with before,
        # is left out, so the same line is not heard turn after turn. It is kept in case
        # it turns out to be the whole reply.
        used = {normalize(opening) for opening in self._openings}
        repeated: str | None = None
        took_over: Instrument | bool | None = None
        self._took_over = None
        try:
            limit = 2 if offer_turn else settings.reply_max_sentences
            async for sentence in limit_sentences(stream, limit):
                if offer_turn and is_question(sentence):
                    continue
                if runs := self._runs_questionnaire(sentence):
                    log.info("Dropped a questionnaire the chat model started on its own")
                    took_over = runs
                    break
                if (
                    entry is None
                    and repeated is None
                    and (normalize(sentence) in used or is_stock_opening(sentence))
                ):
                    repeated = sentence
                    continue
                if entry is None:
                    entry = {"role": "assistant", "content": sentence.strip()}
                    self.history.append(entry)
                    self._openings = [*self._openings[-3:], sentence.strip()]
                else:
                    entry["content"] = f"{entry['content']} {sentence.strip()}"
                yield Speak(self._region.speakable(sentence))
        except LLMError as exc:
            log.warning("Chat reply failed: %s", exc)
        # Only a plain chat turn can follow up with the real offer. In safety mode, and
        # on a turn that already ends in an offer, the dropped part is simply left out.
        follow_up = took_over is not None and not offer_turn and not self.safety_mode
        if follow_up:
            self._took_over = took_over
        if entry is None and repeated is not None:
            self.history.append({"role": "assistant", "content": repeated.strip()})
            yield Speak(repeated)
        elif entry is None and not offer_turn and not follow_up:
            yield self._script(scripts.LLM_FAILED)

    # --- Offer ---------------------------------------------------------------------

    async def _offer_turn(self, text: str) -> AsyncIterator[Event]:
        instrument = self._pending_offer
        self._pending_offer = None
        if instrument is None:  # should not happen; recover into chat
            yield self._set_state(State.CHAT)
            async for event in self._chat_turn(text):
                yield event
            return

        answer = await classify_yes_no(self._llm, instrument.offer, text)
        if answer is YesNo.YES:
            async for event in self._start_assessment(instrument):
                yield event
            return

        self._policy.mark_declined(instrument.id)
        yield self._set_state(State.CHAT)
        if answer is YesNo.NO:
            yield self._script(scripts.OFFER_DECLINED)
        else:  # they moved on to something else: follow them
            async for event in self._chat_turn(text):
                yield event

    # --- Assessment ----------------------------------------------------------------

    async def _start_assessment(
        self, instrument: Instrument, prefix: str = ""
    ) -> AsyncIterator[Event]:
        self._assessment_start = len(self.history)
        self._session = AssessmentSession(instrument)
        self._unclear_count = 0
        yield self._set_state(State.ASSESSMENT)
        yield self._item_event()
        yield self._script(prefix + self._session.opening())

    async def _assessment_turn(self, text: str) -> AsyncIterator[Event]:
        session = self._session
        assert session is not None
        parsed = await parse_answer(self._llm, session.instrument, session.current_item, text)

        if parsed.intent is Intent.ANSWER and parsed.value is not None:
            async for event in self._record_answer(parsed.value):
                yield event
        elif parsed.intent is Intent.REPEAT:
            yield self._script(session.question(with_options=True))
        elif parsed.intent is Intent.STOP:
            self._policy.mark_declined(session.instrument.id)
            self._close_assessment()
            yield UIEvent("assessment_closed")
            yield self._set_state(State.CHAT)
            yield self._script(scripts.ASSESSMENT_STOPPED)
        else:
            self._unclear_count += 1
            reprompt = scripts.ANSWER_UNCLEAR + " " + session.question(with_options=True)
            if self._unclear_count >= 2:
                reprompt += " " + scripts.ANSWER_UNCLEAR_AGAIN
            yield self._script(reprompt)

    async def _record_answer(self, value: int) -> AsyncIterator[Event]:
        session = self._session
        assert session is not None
        instrument = session.instrument
        item = session.current_item
        outcome = session.record(value)
        self._unclear_count = 0

        if outcome.flagged:
            label = next(o.label for o in instrument.options_for(item) if o.value == value)
            self._notes.append(
                f'While answering {instrument.name}, the person answered "{label}" to the '
                f'item "{item.text}".'
            )
            if session.is_complete:
                yield UIEvent("result", self._finish_assessment())
            else:
                self._close_assessment()
                yield UIEvent("assessment_closed")
            async for event in self._main_crisis_script(scripts.ITEM_FLAG_PREFIX):
                yield event
        elif session.is_complete:
            payload = self._finish_assessment()
            result = self.results[-1]
            yield self._set_state(State.RESULTS)
            yield UIEvent("result", payload)
            yield self._script(scripts.results_speech(instrument, result))
            yield self._set_state(State.CHAT)
        else:
            yield self._item_event()
            yield self._script(session.question(with_options=session.options_changed))

    def _finish_assessment(self) -> dict[str, Any]:
        """Score the completed assessment, record it, and return the result card data."""
        session = self._session
        assert session is not None
        result = session.result()
        self._close_assessment()
        self.results.append(result)
        self._policy.mark_completed(result.instrument_id)
        self._notes.append(
            f"The person completed {result.instrument_name} in this conversation and the app "
            f"scored it: {result.total} out of {result.max_total}, in the "
            f'"{result.band.label}" range. This is a screening result, not a diagnosis.'
        )
        return {
            "instrument": result.instrument_id,
            "name": result.instrument_name,
            "total": result.total,
            "max_total": result.max_total,
            "band": result.band.label,
            "meaning": result.band.meaning,
            "next_step": result.band.next_step,
            "higher_is_better": session.instrument.higher_is_better,
            # The whole scale, so the screen can show where the score falls.
            "bands": [
                {"min": band.min, "max": band.max, "label": band.label}
                for band in session.instrument.bands
            ],
        }

    def _close_assessment(self) -> None:
        """Leave assessment mode and drop its item-by-item exchange from the chat history."""
        del self.history[self._assessment_start :]
        self._session = None
        self._unclear_count = 0

    def _item_event(self) -> UIEvent:
        session = self._session
        assert session is not None
        number, total = session.progress
        return UIEvent(
            "item",
            {
                "instrument": session.instrument.id,
                "name": session.instrument.name,
                "number": number,
                "total": total,
                "stem": session.instrument.stem,
                "text": session.current_item.text,
                "options": [
                    {"value": option.value, "label": option.label}
                    for option in session.current_options()
                ],
            },
        )

    # --- Crisis --------------------------------------------------------------------

    async def _crisis_turn(self, text: str, risk: Risk) -> AsyncIterator[Event]:
        if self._session is not None:
            self._close_assessment()
            self._remember("user", text)  # closing dropped it along with the item exchange
            yield UIEvent("assessment_closed")
        self._pending_offer = None
        step, self._crisis_step = self._crisis_step, None

        if risk is Risk.IMMINENT:
            handler = self._urge(text)
        elif self.safety_mode:
            handler = self._safety_chat(text)
        elif step is CrisisStep.ASK_SAFETY:
            handler = await self._after_safety_question(text, risk)
        elif step is CrisisStep.CHECK_IN:
            handler = await self._after_check_in(text, risk)
        elif risk is Risk.CLEAR:
            handler = self._main_crisis_script()
        else:
            handler = self._check_in()
        async for event in handler:
            yield event

    async def _after_check_in(self, text: str, risk: Risk) -> AsyncIterator[Event]:
        if risk >= Risk.CLEAR:
            return self._main_crisis_script()
        answer = await classify_yes_no(
            self._llm, scripts.CHECK_IN_QUESTION, text, frequency_means_yes=True
        )
        # "I'm not sure" to this question is not a no. Neither is silence on it when the
        # message itself still carries a hint.
        if answer in (YesNo.YES, YesNo.UNSURE) or (
            answer is YesNo.UNCLEAR and risk is Risk.POSSIBLE
        ):
            return self._main_crisis_script()
        if answer is YesNo.NO:
            first = self._check_ins <= 1
            return self._back_to_chat(scripts.CHECK_IN_NO if first else scripts.CHECK_IN_NO_AGAIN)
        return self._back_to_chat(scripts.CHECK_IN_UNCLEAR)

    async def _after_safety_question(self, text: str, risk: Risk) -> AsyncIterator[Event]:
        """They were asked "are you safe right now?".

        Yes: carry on in safety mode. No, or not sure: urge immediate help. If they did
        not answer it at all, ask once more; after that, stay with them in safety mode
        rather than treating talk about something else as an emergency.
        """
        answer = await classify_yes_no(self._llm, scripts.SAFE_QUESTION, text)
        if answer is YesNo.YES:
            return self._safe_now()
        if answer is not YesNo.UNCLEAR or risk >= Risk.CLEAR:
            return self._urge(text)
        if not self._safety_asked_again:
            self._safety_asked_again = True
            return self._ask_safety_again()
        return self._stay_in_safety_mode(text)

    async def _ask_safety_again(self) -> AsyncIterator[Event]:
        self._crisis_step = CrisisStep.ASK_SAFETY
        yield self._set_state(State.CRISIS)
        yield self._script(scripts.SAFE_AGAIN)

    async def _stay_in_safety_mode(self, text: str) -> AsyncIterator[Event]:
        self._enter_safety_mode()
        yield self._set_state(State.CHAT)
        async for event in self._chat_turn(text):
            yield event
        yield self._script(scripts.REMINDER)

    async def _check_in(self) -> AsyncIterator[Event]:
        self._crisis_step = CrisisStep.CHECK_IN
        self._last_check_in_turn = self._turn
        self._check_ins += 1
        yield self._set_state(State.CRISIS)
        yield self._script(scripts.CHECK_IN if self._check_ins == 1 else scripts.CHECK_IN_AGAIN)

    async def _back_to_chat(self, line: str) -> AsyncIterator[Event]:
        self._last_check_in_turn = self._turn
        yield self._set_state(State.CHAT)
        yield self._script(line)

    async def _main_crisis_script(self, prefix: str = "") -> AsyncIterator[Event]:
        self._crisis_step = CrisisStep.ASK_SAFETY
        self._safety_asked_again = False
        self._policy.disable()
        yield self._set_state(State.CRISIS)
        yield UIEvent("crisis_resources", {"resources": resources_payload(self._region)})
        yield self._script(prefix + scripts.CRISIS_MAIN)

    async def _safe_now(self) -> AsyncIterator[Event]:
        self._enter_safety_mode()
        yield self._set_state(State.CHAT)
        yield self._script(scripts.SAFE_NOW)

    async def _urge(self, text: str) -> AsyncIterator[Event]:
        """Urge immediate help. Avoid repeating the same script on back-to-back turns."""
        self._enter_safety_mode()
        yield self._set_state(State.CHAT)
        yield UIEvent("crisis_resources", {"resources": resources_payload(self._region)})
        recently = (
            self._last_urge_turn is not None
            and self._turn - self._last_urge_turn < self._settings.urge_repeat_turns
        )
        if recently:
            async for event in self._chat_turn(text):
                yield event
            yield self._script(scripts.REMINDER)
        else:
            self._last_urge_turn = self._turn
            yield self._script(scripts.URGE)

    async def _safety_chat(self, text: str) -> AsyncIterator[Event]:
        """A flagged turn after the protocol has already run: listen, remind now and then."""
        yield self._set_state(State.CHAT)
        async for event in self._chat_turn(text, flagged=True):
            yield event

    def _enter_safety_mode(self) -> None:
        self.safety_mode = True
        self._policy.disable()

    def _checked_in_recently(self) -> bool:
        return (
            self._last_check_in_turn is not None
            and self._turn - self._last_check_in_turn <= self._settings.check_in_cooldown_turns
        )

    # --- Helpers -------------------------------------------------------------------

    def _is_routine_answer(self, text: str) -> bool:
        """A plain option or yes/no answer needs no model-based crisis check (rules still run)."""
        if self.state is State.ASSESSMENT and self._session is not None:
            return match_option(text, self._session.current_options()) is not None
        if self.state is State.OFFER:
            return match_yes_no(text) is not None
        return False

    def _set_state(self, state: State) -> UIEvent:
        self.state = state
        return UIEvent("state", {"state": state.value})

    def _script(self, text: str) -> Speak:
        text = scripts.localize(text, self._region)
        self._remember("assistant", text)
        return Speak(text, scripted=True)

    def _remember(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})

    def _last_assistant_text(self) -> str | None:
        for message in reversed(self.history):
            if message["role"] == "assistant":
                return message["content"]
        return None

    def _messages(self, *, offer_turn: bool = False, note: str | None = None) -> list[Message]:
        """System prompt plus recent history, with strictly alternating roles."""
        system = prompts.build_system_prompt(
            self._catalog.prompt_facts(),
            notes=self._notes if self.results else [prompts.NO_SCORE_NOTE, *self._notes],
            safety_mode=self.safety_mode,
            helplines=self._region.prompt_note,
            offer_turn=offer_turn,
            used_openings=self._openings,
            turn_note=note,
        )
        merged: list[Message] = []
        for message in self.history[-self._settings.history_max_messages :]:
            if merged and merged[-1]["role"] == message["role"]:
                merged[-1]["content"] += "\n" + message["content"]
            else:
                merged.append(dict(message))
        if merged and merged[0]["role"] == "assistant":
            merged.insert(0, {"role": "user", "content": prompts.CONVERSATION_START})
        return [{"role": "system", "content": system}, *merged]
