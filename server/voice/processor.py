"""The pipeline stage that stands where an LLM service normally would.

It receives the user's finished turn as text, hands it to the Orchestrator, and turns
the Orchestrator's events into frames: text for speech synthesis, and JSON messages for
the browser. All decisions stay in the Orchestrator; this class only translates.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass

from pipecat.frames.frames import (
    DataFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIClientMessageFrame, RTVIServerMessageFrame

from server.conversation.orchestrator import Event, Orchestrator, Speak

log = logging.getLogger(__name__)

ANSWER_MESSAGE = "answer"  # browser -> server: the person tapped an option


@dataclass
class StartConversationFrame(DataFrame):
    """Queued once the browser has connected: speak the greeting."""


@dataclass
class OptionSelectedFrame(DataFrame):
    """A tapped answer, queued behind whatever turn is still being worked on."""

    value: int
    number: int | None = None


def _whole_number(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def last_user_text(messages: list[dict]) -> str:
    """The text of the turn that just ended, or "" if the last message is not the user's."""
    if not messages or messages[-1].get("role") != "user":
        return ""
    content = messages[-1].get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [part.get("text", "") for part in content if isinstance(part, dict)]
        return " ".join(part for part in parts if part).strip()
    return ""


class ConversationProcessor(FrameProcessor):
    def __init__(self, orchestrator: Orchestrator, **kwargs) -> None:
        super().__init__(**kwargs)
        self._orchestrator = orchestrator

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, StartConversationFrame):
            await self._deliver(self._orchestrator.start())
        elif isinstance(frame, LLMContextFrame):
            # End of a user turn. Consumed here, the way an LLM service would consume it.
            if getattr(frame, "speculation", False):
                return
            text = last_user_text(frame.context.get_messages())
            if text:
                log.info("User: %s", text)
                await self._deliver(self._orchestrator.handle_user_turn(text))
        elif isinstance(frame, RTVIClientMessageFrame) and frame.type == ANSWER_MESSAGE:
            await self._option_tapped(frame.data)
        elif isinstance(frame, OptionSelectedFrame):
            await self._deliver(
                self._orchestrator.handle_option_selected(frame.value, frame.number)
            )
        else:
            await self.push_frame(frame, direction)

    async def _option_tapped(self, data: object) -> None:
        """A tap arrives out of band, ahead of everything queued. Handle it in two steps.

        First, at once: stop whatever is being read out (the rest of the question, the
        list of options), the same way speech stops when the person starts talking.
        Second, in the normal queue: record the answer and ask the next question. Going
        through the queue keeps a tap and a spoken answer from being worked on at the same
        time, and lets the person interrupt what follows.

        A tap the Orchestrator would not accept (wrong moment, unknown option, a question
        that was already answered) is dropped without interrupting anything.
        """
        if not isinstance(data, dict):
            return
        value, number = data.get("value"), data.get("number")
        if not _whole_number(value) or not (number is None or _whole_number(number)):
            return
        if not self._orchestrator.accepts_option(value, number):
            return
        await self.broadcast_interruption()
        await self.queue_frame(OptionSelectedFrame(value=value, number=number))

    async def _deliver(self, events: AsyncIterator[Event]) -> None:
        """Speak and show what the Orchestrator produces.

        If the person interrupts, Pipecat cancels this coroutine; the `finally` still
        closes the response so the speech stage flushes cleanly.
        """
        started = False
        try:
            async for event in events:
                if isinstance(event, Speak):
                    if not started:
                        await self.push_frame(LLMFullResponseStartFrame())
                        started = True
                    # Text frames must carry their own spacing.
                    text = event.text if event.text[-1:].isspace() else event.text + " "
                    await self.push_frame(LLMTextFrame(text))
                else:
                    await self.push_frame(
                        RTVIServerMessageFrame(data={"type": event.kind, **event.data})
                    )
        finally:
            if started:
                await self.push_frame(LLMFullResponseEndFrame())
