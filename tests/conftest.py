from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from server.assessments.models import Catalog, load_catalog
from server.llm import LLMError, Message


class FakeLLM:
    """Stand-in model. Structured calls are answered from `answers`, keyed by the
    last property in the requested schema: risk, themes, request, choice, answer."""

    def __init__(self) -> None:
        self.reply = "That sounds really hard."
        self.fail_stream = False
        self.answers: dict[str, Any] = {
            "risk": "none",
            "themes": [],
            "request": "none",
            "choice": "unclear",
            "answer": "unclear",
            "about_self": False,
        }
        self.stream_calls: list[list[Message]] = []
        self.json_calls: list[tuple[str, list[Message]]] = []

    async def stream(
        self, messages: list[Message], *, max_tokens: int, temperature: float
    ) -> AsyncIterator[str]:
        self.stream_calls.append(messages)
        if self.fail_stream:
            raise LLMError("boom")
        for word in self.reply.split(" "):
            yield word + " "

    async def json(
        self, messages: list[Message], schema: dict[str, Any], *, max_tokens: int = 100
    ) -> dict[str, Any] | None:
        key = list(schema["properties"])[-1]
        self.json_calls.append((key, messages))
        value = self.answers[key]
        if callable(value):
            value = value(messages)
        if value is None or isinstance(value, dict):
            return value
        if key == "themes":
            # Like the real model: quote the message for each theme, then list them.
            return {**{theme: messages[-1]["content"] for theme in value}, "themes": value}
        if key == "risk":
            return {"evidence": "" if value == "none" else "their words", "risk": value}
        return {key: value}

    def calls(self, key: str) -> int:
        return sum(1 for name, _ in self.json_calls if name == key)


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    return load_catalog()
