"""LLM access. The rest of the code depends only on the small `LLM` protocol."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any, Protocol

from openai import AsyncOpenAI, OpenAIError

from server.config import Settings

log = logging.getLogger(__name__)

Message = dict[str, str]


class LLMError(Exception):
    """The model could not produce a reply."""


class LLM(Protocol):
    def stream(
        self, messages: list[Message], *, max_tokens: int, temperature: float
    ) -> AsyncIterator[str]:
        """Yield the reply as text deltas. Raises LLMError on failure."""
        ...

    async def json(
        self, messages: list[Message], schema: dict[str, Any], *, max_tokens: int = 100
    ) -> dict[str, Any] | None:
        """Return an object matching `schema`, or None if the model failed to produce one."""
        ...


class OpenAICompatLLM:
    """Talks to Ollama, vLLM, or any other OpenAI-compatible chat endpoint."""

    def __init__(self, settings: Settings, *, keep_loaded: bool = False) -> None:
        """`keep_loaded` is for the running app, with Ollama: see `reload`."""
        self._model = settings.llm_model
        self._keep_loaded = keep_loaded
        try:
            extra = json.loads(settings.llm_extra_body) if settings.llm_extra_body else None
        except json.JSONDecodeError as exc:
            raise ValueError(f"COMPANION_LLM_EXTRA_BODY is not valid JSON: {exc}") from exc
        if extra is not None and not isinstance(extra, dict):
            raise ValueError("COMPANION_LLM_EXTRA_BODY must be a JSON object")
        if keep_loaded:
            # Ollama: do not unload the model after a few idle minutes.
            extra = {**(extra or {}), "keep_alive": "-1m"}
        self._extra_body: dict[str, Any] | None = extra
        self._client = AsyncOpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)

    async def check(self) -> str | None:
        """Return None if the endpoint and model are usable, else a message for the user."""
        try:
            models = await self._client.models.list()
        except OpenAIError as exc:
            return f"Cannot reach the LLM server at {self._client.base_url}: {exc}"
        available = {model.id for model in models.data}
        if self._model not in available:
            return f"Model {self._model!r} is not available. Found: {sorted(available) or 'none'}"
        return None

    async def warm(self) -> None:
        """Load the model into memory so the first real reply is not delayed."""
        await self._touch(self._extra_body)

    async def reload(self) -> None:
        """Ollama: load the model afresh, now, and keep it loaded.

        Ollama decides how much of a model goes on the GPU at the moment it loads it,
        from the memory free right then. Loaded after the speech models, about a quarter
        of a 4B model ends up on the CPU on a 6 GB card, which is slower and changes its
        answers slightly. So the app loads it first, and never lets it be unloaded and
        loaded again later while the speech models are in the way.
        """
        if self._keep_loaded:
            await self.unload()
        await self.warm()

    async def unload(self) -> None:
        """Ollama: free the model's memory (when the app exits)."""
        if self._keep_loaded:
            await self._touch({**(self._extra_body or {}), "keep_alive": 0})

    async def _touch(self, extra_body: dict[str, Any] | None) -> None:
        try:
            await self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": "Hi"}],
                max_tokens=1,
                extra_body=extra_body,
            )
        except OpenAIError as exc:
            log.warning("Could not reach the model: %s", exc)

    async def stream(
        self, messages: list[Message], *, max_tokens: int, temperature: float
    ) -> AsyncIterator[str]:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
                extra_body=self._extra_body,
            )
            async for chunk in response:
                if chunk.choices and (delta := chunk.choices[0].delta.content):
                    yield delta
        except OpenAIError as exc:
            raise LLMError(str(exc)) from exc

    async def json(
        self, messages: list[Message], schema: dict[str, Any], *, max_tokens: int = 100
    ) -> dict[str, Any] | None:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=max_tokens,
                temperature=0,
                extra_body=self._extra_body,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "output", "schema": schema, "strict": True},
                },
            )
            parsed = json.loads(response.choices[0].message.content or "")
        except (OpenAIError, json.JSONDecodeError, IndexError) as exc:
            log.warning("Structured LLM call failed: %s", exc)
            return None
        return parsed if isinstance(parsed, dict) else None
