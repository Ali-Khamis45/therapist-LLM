"""Text-only chat in the terminal, for testing the core without audio.

    uv run python -m server.cli

Type what you would say. `/tap N` picks answer N during a questionnaire, `/quit` exits.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import AsyncIterator

from server.assessments.models import load_catalog
from server.config import Settings
from server.conversation.orchestrator import Event, Orchestrator, Speak
from server.llm import OpenAICompatLLM

DIM = "\033[2m"
RESET = "\033[0m"


async def render(events: AsyncIterator[Event]) -> None:
    speaking = False
    async for event in events:
        if isinstance(event, Speak):
            if not speaking:
                print("\ncompanion> ", end="")
                speaking = True
            elif event.scripted:
                print(" ", end="")
            print(event.text, end="", flush=True)
        else:
            if speaking:
                print()
                speaking = False
            print(f"{DIM}[{event.kind}] {event.data or ''}{RESET}")
    if speaking:
        print()


async def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    settings = Settings.from_env()
    llm = OpenAICompatLLM(settings)
    problem = await llm.check()
    if problem:
        print(problem, file=sys.stderr)
        print(
            "Start Ollama and pull the model, for example:\n"
            f"  ollama serve &\n  ollama pull {settings.llm_model}",
            file=sys.stderr,
        )
        return 1

    orchestrator = Orchestrator(llm, load_catalog(), settings)
    print(f"{DIM}Model: {settings.llm_model}. /tap N answers by tap, /quit exits.{RESET}")
    await render(orchestrator.start())
    while True:
        try:
            text = (await asyncio.to_thread(input, "\nyou> ")).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/quit":
            break
        if text.startswith("/tap "):
            try:
                value = int(text.split(maxsplit=1)[1])
            except ValueError:
                print("Usage: /tap N")
                continue
            await render(orchestrator.handle_option_selected(value))
        else:
            await render(orchestrator.handle_user_turn(text))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
