"""The two speech models, loaded once and shared by every conversation.

Pipecat's Whisper and Kokoro services each load their own copy of the model when they are
created, which is once per browser connection. That costs a second or two at the start
of every conversation, freezes the other conversations while it loads, and multiplies
the memory by the number of people talking. Here each model is loaded once, at server
start, and every connection gets a service that points at the shared copy.

Both models can be called from several conversations at once: faster-whisper and ONNX
Runtime are safe to call from more than one thread, and Kokoro turns text into phonemes
on the event loop, one request at a time.
"""

from __future__ import annotations

import functools
import logging
import time

import onnxruntime
import pipecat.services.kokoro.tts as kokoro_service
from faster_whisper import WhisperModel
from kokoro_onnx import Kokoro
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transcriptions.language import Language

from server.config import Settings
from server.voice.cuda import preload_cuda_libraries

log = logging.getLogger(__name__)

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"


# --- Speech to text -------------------------------------------------------------------


@functools.cache
def _whisper(model: str, device: str, compute_type: str) -> WhisperModel:
    started = time.perf_counter()
    loaded = WhisperModel(model, device=device, compute_type=compute_type)
    log.info("Whisper %s loaded on %s in %.1fs", model, device, time.perf_counter() - started)
    return loaded


class SharedWhisperSTT(WhisperSTTService):
    """Whisper speech recognition that uses the shared model instead of loading its own."""

    def _load(self) -> None:
        self._model = _whisper(str(self._settings.model), self._device, self._compute_type)
        if problem := self._unsupported_language():
            raise ValueError(problem)


def build_stt(settings: Settings) -> WhisperSTTService:
    device = settings.stt_device
    if device != "cpu" and not preload_cuda_libraries():
        log.warning("Falling back to CPU for speech recognition")
        device = "cpu"
    return SharedWhisperSTT(
        device=device,
        compute_type=settings.stt_compute_type if device != "cpu" else "int8",
        settings=WhisperSTTService.Settings(model=settings.stt_model, language=Language.EN),
    )


# --- Text to speech -------------------------------------------------------------------


def _tts_providers(device: str) -> list[str | tuple[str, dict]]:
    """Where Kokoro runs. "auto" means the GPU when this install can use it."""
    if device == "cpu":
        return [CPU]
    if CUDA not in onnxruntime.get_available_providers():
        if device == "cuda":
            log.warning("This onnxruntime build has no GPU support; the voice runs on the CPU")
        return [CPU]
    # Sentences differ in length, and by default cuDNN searches for the fastest method
    # again for every new length, which takes longer than the speech itself.
    return [(CUDA, {"cudnn_conv_algo_search": "HEURISTIC"}), CPU]


@functools.cache
def _kokoro(model_path: str, voices_path: str, device: str = "cpu") -> Kokoro:
    started = time.perf_counter()
    providers = _tts_providers(device)
    if providers[0] != CPU and hasattr(onnxruntime, "preload_dlls"):
        onnxruntime.preload_dlls()  # find CUDA and cuDNN inside site-packages
    session = onnxruntime.InferenceSession(model_path, providers=providers)
    used = session.get_providers()[0]
    if providers[0] != CPU and used == CPU:
        log.warning("The GPU could not be used for the voice; it runs on the CPU")
    kokoro = Kokoro.from_session(session, voices_path)
    log.info("Kokoro loaded on %s in %.1fs", used, time.perf_counter() - started)
    return kokoro


def build_tts(settings: Settings) -> KokoroTTSService:
    # KokoroTTSService creates its model by calling the name `Kokoro` in its own module,
    # with the model and voices paths. Pointing that name at the shared loader is the
    # only way to hand it a model that already exists.
    kokoro_service.Kokoro = functools.partial(_kokoro, device=settings.tts_device)
    return KokoroTTSService(
        settings=KokoroTTSService.Settings(voice=settings.tts_voice, speed=settings.tts_speed)
    )


def load_speech_models(settings: Settings) -> None:
    """Load both models now (downloading them on the first run) and warm up the voice.

    Called once at server start, so the first conversation does not pay for it.
    """
    build_stt(settings)
    tts = build_tts(settings)
    started = time.perf_counter()
    voice = tts._kokoro.get_voice_style(settings.tts_voice)
    for text in ("Hello.", "Thanks for telling me that. What has it been like for you?"):
        tts._kokoro.create(text, voice=voice, speed=settings.tts_speed, lang="en-us")
    log.info("Voice warmed up in %.1fs", time.perf_counter() - started)
