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

import asyncio
import contextlib
import functools
import logging
import time
from collections.abc import AsyncGenerator, Callable

import numpy as np
import onnxruntime
import pipecat.services.kokoro.tts as kokoro_service
from faster_whisper import WhisperModel
from kokoro_onnx import Kokoro
from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from server.config import Settings
from server.voice.cuda import preload_cuda_libraries

log = logging.getLogger(__name__)

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
TTS_GPU_MEMORY = 768 * 1024 * 1024


# --- Speech to text -------------------------------------------------------------------


@functools.cache
def _whisper(model: str, device: str, compute_type: str) -> WhisperModel:
    started = time.perf_counter()
    loaded = WhisperModel(model, device=device, compute_type=compute_type)
    log.info("Whisper %s loaded on %s in %.1fs", model, device, time.perf_counter() - started)
    return loaded


SAMPLE_RATE = 16000
WINDOW_SECONDS = 24  # how much of the turn so far is listened to again with a new piece
NO_SPEECH_ABOVE = 0.4  # a piece Whisper itself thinks is not speech is dropped
BEAM_SIZE = 5  # a beam of 1 was no faster with the turbo model, and slightly worse
FALLBACK_MODEL = "small.en"  # takes over if the configured model fails on the GPU


def _tail(text: str, words: int) -> str:
    return " ".join(text.split()[-words:])


def _plain(word: str) -> str:
    return "".join(ch for ch in word.lower() if ch.isalnum())


def _split_after(heard: list[str], already: list[str]) -> int:
    """Where in `heard` the part matching `already` ends.

    `heard` is the transcript of some audio plus more audio after it, `already` what the
    first part was transcribed as before. Whisper may word that part a little differently
    the second time, so the split is where the two match best.
    """
    target = [_plain(word) for word in already]
    best_split, best_cost = 0, len(target)
    # Edit distance between `target` and each prefix of `heard`, one row per prefix.
    row = list(range(len(target) + 1))
    for split, word in enumerate(heard, 1):
        previous, row[0] = row[0], split
        for j, wanted in enumerate(target, 1):
            previous, row[j] = (
                row[j],
                min(row[j] + 1, row[j - 1] + 1, previous + (_plain(word) != wanted)),
            )
        if row[-1] <= best_cost:  # on a tie the longer match: a word heard differently
            best_split, best_cost = split, row[-1]
    return best_split


class Listener:
    """Hears one person's speech piece by piece, without hearing each piece on its own.

    A pause of a fifth of a second ends a piece, so someone who stops to think arrives as
    a string of pieces of two or three words, and Whisper mishears a few words with
    nothing around them far more often than the same words inside a sentence. So each
    new piece is transcribed together with the audio of the pieces before it.

    `hear` returns only the words that are new, for the live transcript and for turn
    detection. `turn_text` is the better result: the latest transcript of everything
    since the companion last spoke, in which a later piece may have corrected how an
    earlier one was heard. The conversation uses that.

    `context` is text Whisper should expect to follow: the companion's last line and,
    during a questionnaire, the answers on offer. A short reply such as "several days"
    is heard more reliably with it.
    """

    def __init__(
        self, model: WhisperModel, fallback: Callable[[], WhisperModel] | None = None
    ) -> None:
        self._model = model
        # Called once, if the model fails, for a smaller model to carry on with. On a
        # 6 GB card the larger Whisper leaves little room, and losing a few words of
        # accuracy is better than a conversation in which nothing is heard.
        self._fallback = fallback
        self.context = ""
        self._pieces: list[tuple[np.ndarray, list[str]]] = []  # audio, words when heard
        self._window: list[str] = []  # latest transcript of all the pieces kept
        self._before_window: list[str] = []  # transcript of pieces no longer kept
        self._turn = 0

    def new_turn(self) -> None:
        """The companion has answered. What comes next is not a continuation."""
        self._turn += 1
        self._pieces, self._window, self._before_window = [], [], []

    def turn_text(self) -> str:
        return " ".join([*self._before_window, *self._window])

    def hear(self, audio: np.ndarray) -> str:
        """Transcribe one piece (float32 samples at 16 kHz) and remember it."""
        turn = self._turn
        pieces, window, before = list(self._pieces), self._window, self._before_window
        # A long turn does not fit in one listen. The oldest pieces are let go, and
        # their words are kept as they were last heard.
        room = WINDOW_SECONDS * SAMPLE_RATE - len(audio)
        while pieces and sum(len(samples) for samples, _ in pieces) > room:
            _, words = pieces.pop(0)
            split = _split_after(window, words) if pieces else len(window)
            before, window = [*before, *window[:split]], window[split:]

        joined = np.concatenate([*(samples for samples, _ in pieces), audio])
        context = " ".join(part for part in (_tail(self.context, 60), _tail(" ".join(before), 30)))
        heard = self._transcribe(joined, context.strip()).split()
        new = heard[_split_after(heard, window) :] if window else heard
        if turn != self._turn:
            # The companion started to answer while this piece was being transcribed (it
            # runs on another thread). The piece opens the new turn on its own.
            pieces, heard, before = [], new, []
        self._pieces, self._window, self._before_window = [*pieces, (audio, new)], heard, before
        return " ".join(new)

    def _transcribe(self, audio: np.ndarray, context: str) -> str:
        try:
            return self._decode(audio, context)
        except RuntimeError as exc:  # CTranslate2 reports CUDA failures this way
            if self._fallback is None:
                raise
            log.error("Speech recognition failed (%s). Carrying on with a smaller model.", exc)
            self._model, self._fallback = self._fallback(), None
            return self._decode(audio, context)

    def _decode(self, audio: np.ndarray, context: str) -> str:
        segments, _ = self._model.transcribe(
            audio,
            language="en",
            initial_prompt=context or None,
            condition_on_previous_text=False,
            without_timestamps=True,
            beam_size=BEAM_SIZE,
            # A second voice detector, inside faster-whisper, cuts out everything that is
            # not speech before Whisper hears it. Given a knock or a cough on its own,
            # the larger Whisper models write "Thank you." or "Amen." with full
            # confidence, and their own no-speech score stays at zero.
            vad_filter=True,
        )
        kept = [s.text.strip() for s in segments if s.no_speech_prob < NO_SPEECH_ABOVE]
        return " ".join(part for part in kept if part)


def _fall_back(failed: WhisperModel, device: str, compute_type: str) -> WhisperModel:
    """Free the model that failed and load the small one in its place."""
    with contextlib.suppress(Exception):
        failed.model.unload_model()
    return _whisper(FALLBACK_MODEL, device, compute_type)


class SharedWhisperSTT(WhisperSTTService):
    """Whisper speech recognition that uses the shared model instead of loading its own,
    and hears each piece of speech in the context of the turn (see `Listener`)."""

    listener: Listener

    def _load(self) -> None:
        name = str(self._settings.model)
        self._model = _whisper(name, self._device, self._compute_type)
        fallback = None
        if name != FALLBACK_MODEL:
            fallback = functools.partial(_fall_back, self._model, self._device, self._compute_type)
        # One listener per conversation; the model is shared.
        self.listener = Listener(self._model, fallback)
        if problem := self._unsupported_language():
            raise ValueError(problem)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        await self.start_processing_metrics()
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        text = await asyncio.to_thread(self.listener.hear, samples)
        await self.stop_processing_metrics()
        if text:
            await self._handle_transcription(text, True, Language.EN)
            yield TranscriptionFrame(text, self._user_id, time_now_iso8601(), Language.EN)


def build_stt(settings: Settings) -> SharedWhisperSTT:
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
    options = {
        # Sentences differ in length, and by default cuDNN searches for the fastest
        # method again for every new length, which takes longer than the speech itself.
        "cudnn_conv_algo_search": "HEURISTIC",
        # ONNX Runtime reserves GPU memory in doubling steps and ends up holding about
        # 1 GB for this model. 768 MiB is enough for the longest text Kokoro takes in one
        # go (measured with 1,000-character sentences), at the same speed, and the
        # 250 MiB it frees is what lets a larger Whisper fit on a 6 GB card.
        "gpu_mem_limit": str(TTS_GPU_MEMORY),
    }
    return [(CUDA, options), CPU]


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
    stt = build_stt(settings)
    stt.listener.hear(np.zeros(SAMPLE_RATE, dtype=np.float32))  # also loads the voice detector
    tts = build_tts(settings)
    started = time.perf_counter()
    voice = tts._kokoro.get_voice_style(settings.tts_voice)
    for text in ("Hello.", "Thanks for telling me that. What has it been like for you?"):
        tts._kokoro.create(text, voice=voice, speed=settings.tts_speed, lang="en-us")
    log.info("Voice warmed up in %.1fs", time.perf_counter() - started)
