"""Runtime settings. Every value can be overridden with a COMPANION_<NAME> env var."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields

ENV_PREFIX = "COMPANION_"


@dataclass(frozen=True)
class Settings:
    # LLM endpoint: any OpenAI-compatible server (Ollama locally, vLLM on a GPU server).
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "gemma3:4b"
    llm_temperature: float = 0.5
    # Extra fields for every request to the LLM server, as JSON. Used to switch off the
    # "thinking" phase of models that have one, which would delay speech by seconds:
    #   Ollama:  {"reasoning_effort": "none"}
    #   vLLM:    {"chat_template_kwargs": {"enable_thinking": false}}
    llm_extra_body: str = ""
    reply_max_tokens: int = 200
    reply_max_sentences: int = 4  # spoken replies stay short

    # Speech. Whisper shares the GPU with the LLM; Kokoro runs on the CPU.
    stt_model: str = "small.en"
    stt_device: str = "cuda"
    stt_compute_type: str = "int8_float16"
    tts_voice: str = "af_heart"
    tts_speed: float = 1.0

    # Web server.
    host: str = "localhost"
    port: int = 7860

    # How many recent messages the chat model sees.
    history_max_messages: int = 24

    # Assessment offers.
    offer_min_user_turns: int = 3  # chat turns completed before any offer
    offer_min_theme_turns: int = 2  # turns in which a theme must have appeared
    offer_cooldown_turns: int = 6  # chat turns between offers
    offer_max_per_instrument: int = 2

    # Safety.
    check_in_cooldown_turns: int = 5  # do not repeat a "possible risk" check-in sooner
    crisis_reminder_every: int = 3  # in safety mode, remind of resources every N flagged turns
    urge_repeat_turns: int = 3  # do not repeat the urgent script verbatim sooner

    @classmethod
    def from_env(cls) -> Settings:
        overrides = {}
        for field in fields(cls):
            raw = os.environ.get(ENV_PREFIX + field.name.upper())
            if raw is not None:
                overrides[field.name] = type(field.default)(raw)
        return cls(**overrides)
