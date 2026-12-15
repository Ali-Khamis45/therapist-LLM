"""The shared speech models: checks that need no GPU and load no model."""

from __future__ import annotations

import inspect

import pipecat.services.kokoro.tts as kokoro_service
from pipecat.services.whisper.stt import WhisperSTTService

from server.voice import models


def test_cpu_voice_uses_only_the_cpu() -> None:
    assert models._tts_providers("cpu") == [models.CPU]


def test_voice_without_gpu_support_falls_back_to_cpu(monkeypatch) -> None:
    monkeypatch.setattr(models.onnxruntime, "get_available_providers", lambda: [models.CPU])
    assert models._tts_providers("auto") == [models.CPU]
    assert models._tts_providers("cuda") == [models.CPU]


def test_voice_prefers_the_gpu_and_keeps_the_cpu_as_fallback(monkeypatch) -> None:
    monkeypatch.setattr(
        models.onnxruntime, "get_available_providers", lambda: [models.CUDA, models.CPU]
    )
    providers = models._tts_providers("auto")
    assert providers[0][0] == models.CUDA
    assert providers[-1] == models.CPU


def test_pipecat_still_has_the_hooks_the_shared_models_rely_on() -> None:
    """models.py replaces two things inside Pipecat. If an upgrade renames them, fail here
    rather than quietly loading one model per connection again."""
    assert hasattr(kokoro_service, "Kokoro")
    assert "Kokoro(" in inspect.getsource(kokoro_service.KokoroTTSService.__init__)
    assert "_load" in vars(WhisperSTTService)
    assert "self._load()" in inspect.getsource(WhisperSTTService.__init__)
