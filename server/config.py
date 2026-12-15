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
    # Ollama only. The app loads the model before the speech models and keeps it loaded
    # until it exits, so all of it stays on the GPU. Turn off for other model servers.
    llm_keep_loaded: bool = True
    # Start writing the reply while the safety check is still running, and hold it back
    # until the check has passed. Saves the length of the check on every chat turn, but
    # only on a server that really runs two requests at once (vLLM, or Ollama with
    # OLLAMA_NUM_PARALLEL=2). With one request at a time it makes things slower.
    parallel_safety_check: bool = False
    reply_max_tokens: int = 200
    reply_max_sentences: int = 4  # spoken replies stay short

    # Speech. Whisper shares the GPU with the LLM.
    # Measured with `python -m evals.hearing`. large-v3-turbo was trained on many languages
    # and accents and makes about half the mistakes of small.en on halting speech; it
    # takes 0.9 GB of GPU memory and 0.15 s more per turn. small.en (0.4 GB) is the
    # fallback for a smaller GPU or the CPU.
    stt_model: str = "large-v3-turbo"
    stt_device: str = "cuda"
    stt_compute_type: str = "int8_float16"
    # Where the voice (Kokoro) runs: "cpu", "cuda", or "auto" for the GPU when the
    # GPU build of onnxruntime is installed.
    tts_device: str = "auto"
    tts_voice: str = "af_heart"
    tts_speed: float = 1.0

    # Web server.
    host: str = "localhost"
    port: int = 7860
    # STUN/TURN servers for the audio connection, as a JSON list in the browser's own
    # format: [{"urls": "stun:stun.l.google.com:19302"},
    #          {"urls": "turn:host:3478", "username": "...", "credential": "..."}]
    # Not needed on localhost. Needed as soon as the server is on another machine.
    ice_servers: str = ""

    # How many recent messages the chat model sees.
    history_max_messages: int = 24

    # Assessment offers.
    offer_min_user_turns: int = 3  # chat turns completed before any offer
    offer_min_theme_turns: int = 2  # turns in which a theme must have appeared
    offer_cooldown_turns: int = 6  # chat turns between offers
    offer_max_per_instrument: int = 2

    # Safety.
    # Whose helplines are shown and spoken: "eg" (Egypt) or "us". See safety/resources.py.
    region: str = "eg"
    check_in_cooldown_turns: int = 8  # do not repeat a "possible risk" check-in sooner
    crisis_reminder_every: int = 3  # in safety mode, remind of resources every N flagged turns
    urge_repeat_turns: int = 3  # do not repeat the urgent script verbatim sooner

    @classmethod
    def from_env(cls) -> Settings:
        overrides = {}
        for field in fields(cls):
            raw = os.environ.get(ENV_PREFIX + field.name.upper())
            if raw is None:
                continue
            if isinstance(field.default, bool):
                overrides[field.name] = raw.strip().lower() in ("1", "true", "yes", "on")
            else:
                overrides[field.name] = type(field.default)(raw)
        return cls(**overrides)
