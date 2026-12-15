"""The shared speech models: checks that need no GPU and load no model."""

from __future__ import annotations

import inspect

import pipecat.services.kokoro.tts as kokoro_service
import pytest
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


# --- Listener: hearing a piece together with what came before it ----------------------


class Segment:
    def __init__(self, text: str, no_speech_prob: float = 0.0) -> None:
        self.text, self.no_speech_prob = text, no_speech_prob


class ScriptedWhisper:
    """Stands in for Whisper. Each piece of "audio" is an array holding one number, and
    the transcript of joined audio is looked up by the numbers in it."""

    def __init__(self, transcripts: dict[tuple[int, ...], str]) -> None:
        self.transcripts = transcripts
        self.prompts: list[str | None] = []

    def transcribe(self, audio, *, initial_prompt=None, **_):
        self.prompts.append(initial_prompt)
        key = tuple(dict.fromkeys(int(value) for value in audio))
        return [Segment(self.transcripts[key])], None


def piece(number: int, seconds: float = 1.0):
    return models.np.full(int(seconds * models.SAMPLE_RATE), number, dtype=models.np.float32)


def test_a_piece_is_heard_with_the_ones_before_it_and_only_new_words_are_returned() -> None:
    whisper = ScriptedWhisper(
        {
            (1,): "in mine.",
            (1, 2): "In my entire life,",
            (1, 2, 3): "In my entire life, because of her.",
        }
    )
    listener = models.Listener(whisper)
    assert listener.hear(piece(1)) == "in mine."
    # Heard with the next piece, "mine" turns out to be "my". The live words cannot be
    # taken back, but the transcript of the turn is the corrected one.
    assert listener.hear(piece(2)) == "entire life,"
    assert listener.hear(piece(3)) == "because of her."
    assert listener.turn_text() == "In my entire life, because of her."


def test_a_repeated_word_is_not_swallowed() -> None:
    whisper = ScriptedWhisper({(1,): "No.", (1, 2): "No. No."})
    listener = models.Listener(whisper)
    assert listener.hear(piece(1)) == "No."
    assert listener.hear(piece(2)) == "No."


def test_a_new_turn_forgets_the_audio_and_the_context_is_passed_on() -> None:
    whisper = ScriptedWhisper({(1,): "Hello there.", (2,): "Several days."})
    listener = models.Listener(whisper)
    listener.hear(piece(1))
    listener.new_turn()
    listener.context = "You can answer: not at all, several days."
    assert listener.hear(piece(2)) == "Several days."
    assert listener.turn_text() == "Several days."
    assert whisper.prompts == [None, "You can answer: not at all, several days."]


def test_a_long_turn_lets_go_of_its_oldest_audio_but_keeps_the_words() -> None:
    long = models.WINDOW_SECONDS * 0.6
    whisper = ScriptedWhisper(
        {(1,): "First part.", (2,): "Second part.", (2, 3): "Second part. Third part."}
    )
    listener = models.Listener(whisper)
    listener.hear(piece(1, long))
    assert listener.hear(piece(2, long)) == "Second part."  # piece 1 no longer fits
    assert listener.hear(piece(3, 1.0)) == "Third part."
    assert listener.turn_text() == "First part. Second part. Third part."
    assert whisper.prompts[-1] == "First part."  # the words let go are still context


def test_noise_that_whisper_calls_not_speech_is_dropped() -> None:
    class Noise:
        def transcribe(self, audio, **_):
            return [Segment("Thank you.", no_speech_prob=0.9)], None

    assert models.Listener(Noise()).hear(piece(1)) == ""


def test_a_model_that_fails_is_replaced_by_the_fallback_and_the_piece_is_still_heard() -> None:
    class Broken:
        def transcribe(self, audio, **_):
            raise RuntimeError("CUDA failed with error out of memory")

    small = ScriptedWhisper({(1,): "Several days.", (1, 2): "Several days. I think."})
    loaded = []

    def fallback():
        loaded.append("small")
        return small

    listener = models.Listener(Broken(), fallback)
    assert listener.hear(piece(1)) == "Several days."
    assert listener.hear(piece(2)) == "I think."
    assert loaded == ["small"]  # switched once, and stayed switched


def test_without_a_fallback_the_failure_is_not_hidden() -> None:
    class Broken:
        def transcribe(self, audio, **_):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        models.Listener(Broken()).hear(piece(1))
