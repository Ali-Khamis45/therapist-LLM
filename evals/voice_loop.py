"""Run the whole voice pipeline without a microphone or a browser.

    uv run python -m evals.voice_loop

A synthetic "user" voice is generated with Kokoro and fed in as microphone audio, in
real time. The audio goes through voice activity detection, Whisper, the Orchestrator
and Kokoro, exactly as in a live session. For each turn this prints what Whisper heard,
what the companion said, and the delay from the end of the user's speech to the first
audio of the reply.
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time

import numpy as np
from kokoro_onnx import Kokoro
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    TTSAudioRawFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIClientMessageFrame
from pipecat.services.kokoro.tts import KOKORO_CACHE_DIR
from pipecat.workers.runner import WorkerRunner

from server.assessments.models import load_catalog
from server.config import Settings
from server.llm import OpenAICompatLLM
from server.voice.models import _kokoro
from server.voice.pipeline import build_stages
from server.voice.processor import StartConversationFrame

MIC_RATE = 16000
CHUNK_MS = 20
USER_VOICE = "am_michael"

# A tuple is a tap on the screen instead of speech: ("tap", value). It is sent as soon as
# the reply to the line before it starts, to check that a tap cuts the speech off.
# A list is one sentence said haltingly: its parts are spoken with a pause between them.
SCRIPT = [
    "Hi. I've been feeling really down lately.",
    ["I've been struggling in", "a one-way relationship and I", "cannot process or do anything"],
    "I don't enjoy anything anymore, even the things I used to love.",
    "Can I take the depression questionnaire?",
    ("tap", 1),
    "Several days.",
    "Um, I would say nearly every day.",
    "I want to stop.",
    "Are you a real therapist?",
]


class Capture(FrameProcessor):
    """Last stage: records what would have gone to the speaker."""

    def __init__(self) -> None:
        super().__init__()
        self.reset()

    def reset(self) -> None:
        self.first_audio_at: float | None = None
        self.last_audio_at: float | None = None
        self.audio_seconds = 0.0
        self.text: list[str] = []
        self.response_ended = False
        self.interrupted_at: float | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame):
            now = time.perf_counter()
            self.first_audio_at = self.first_audio_at or now
            self.last_audio_at = now
            self.audio_seconds += len(frame.audio) / 2 / frame.sample_rate / frame.num_channels
        elif isinstance(frame, TTSTextFrame):
            self.text.append(frame.text)
        elif isinstance(frame, LLMFullResponseEndFrame):
            self.response_ended = True
        elif isinstance(frame, InterruptionFrame):
            # In a live session this is what makes the browser's audio stop: the output
            # stage throws away everything it has not played yet.
            self.interrupted_at = self.interrupted_at or time.perf_counter()
        await self.push_frame(frame, direction)


def synthesize_user(kokoro: Kokoro, text: str) -> bytes:
    samples, rate = kokoro.create(text, voice=USER_VOICE, speed=1.0, lang="en-us")
    target = np.linspace(0, len(samples) - 1, int(len(samples) * MIC_RATE / rate))
    resampled = np.interp(target, np.arange(len(samples)), samples)
    return (np.clip(resampled, -1, 1) * 32767).astype(np.int16).tobytes()


async def feed(worker: PipelineWorker, pcm: bytes) -> None:
    """Send audio as a microphone would: small chunks at real-time speed."""
    step = MIC_RATE * 2 * CHUNK_MS // 1000
    for start in range(0, len(pcm), step):
        chunk = pcm[start : start + step].ljust(step, b"\0")
        await worker.queue_frames([InputAudioRawFrame(chunk, MIC_RATE, 1)])
        await asyncio.sleep(CHUNK_MS / 1000)


async def wait_for_reply(worker: PipelineWorker, capture: Capture, timeout: float = 40.0) -> bool:
    """Keep the "microphone" silent until the reply has been fully synthesised."""
    silence = bytes(MIC_RATE * 2 * CHUNK_MS // 1000)
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        await worker.queue_frames([InputAudioRawFrame(silence, MIC_RATE, 1)])
        await asyncio.sleep(CHUNK_MS / 1000)
        quiet = capture.last_audio_at and time.perf_counter() - capture.last_audio_at > 1.2
        if capture.response_ended and quiet:
            return True
    return False


async def wait_for_first_audio(worker: PipelineWorker, capture: Capture, timeout=40.0) -> bool:
    silence = bytes(MIC_RATE * 2 * CHUNK_MS // 1000)
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline and capture.first_audio_at is None:
        await worker.queue_frames([InputAudioRawFrame(silence, MIC_RATE, 1)])
        await asyncio.sleep(CHUNK_MS / 1000)
    return capture.first_audio_at is not None


async def main() -> int:
    settings = Settings.from_env()
    llm = OpenAICompatLLM(settings)
    if problem := await llm.check():
        print(problem, file=sys.stderr)
        return 2

    # The language model first, as the app does: loaded after the speech models, part of
    # it lands on the CPU.
    await llm.warm()
    started = time.perf_counter()
    stages = build_stages(llm, load_catalog(), settings)
    print(
        f"models loaded in {time.perf_counter() - started:.1f}s "
        f"(LLM {settings.llm_model}, Whisper {settings.stt_model}, voice {settings.tts_voice})"
    )
    # The synthetic user's voice runs on the CPU, so that the GPU holds only what the
    # app itself holds and memory use here matches a live session.
    kokoro = _kokoro(
        str(KOKORO_CACHE_DIR / "kokoro-v1.0.onnx"), str(KOKORO_CACHE_DIR / "voices-v1.0.bin"), "cpu"
    )

    capture = Capture()
    worker = PipelineWorker(
        Pipeline([*stages.before_output(), capture]),
        params=PipelineParams(audio_in_sample_rate=MIC_RATE),
        enable_rtvi=False,
        idle_timeout_secs=None,
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())

    await worker.queue_frames([StartConversationFrame()])
    await wait_for_reply(worker, capture)
    print(f"\nAI: {''.join(capture.text).strip()}")

    delays = []
    failures = 0
    for index, line in enumerate(SCRIPT):
        if isinstance(line, tuple):
            # The reply to the previous line has just started. Tap an answer now.
            number = stages.orchestrator.question_number
            capture.reset()
            tapped_at = time.perf_counter()
            tap = RTVIClientMessageFrame(
                msg_id="tap", type="answer", data={"value": line[1], "number": number}
            )
            # Twice, as a double tap would arrive. Only the first may count.
            await worker.queue_frames([tap, tap])
            answered = await wait_for_reply(worker, capture)
            after = "".join(capture.text).strip()
            now_on = stages.orchestrator.question_number
            stopped = capture.interrupted_at is not None and (
                capture.first_audio_at is None or capture.interrupted_at < capture.first_audio_at
            )
            print(f"\nTAPPED: option {line[1]} on question {number}, while it was being read")
            if not answered or not stopped or number is None or now_on != number + 1:
                failures += 1
                print(
                    f"AI:    FAILED. speech stopped: {stopped}, now on question {now_on}, "
                    f"heard after the tap: {after or '(nothing)'}"
                )
                continue
            print(
                f"AI [{stages.orchestrator.state.value}] speech stopped after "
                f"{capture.interrupted_at - tapped_at:.3f}s, question {now_on} started after "
                f"{capture.first_audio_at - tapped_at:.2f}s: {after}"
            )
            continue
        turns_before = sum(1 for m in stages.orchestrator.history if m["role"] == "user")
        capture.reset()
        if isinstance(line, list):
            pause = bytes(MIC_RATE * 2 * 6 // 10)  # 0.6 s of silence
            for part in line[:-1]:
                await feed(worker, synthesize_user(kokoro, part) + pause)
            await feed(worker, synthesize_user(kokoro, line[-1]))
            line = " ... ".join(line)
            capture.reset()  # a reply that started during a pause was cut off; time the last
        else:
            await feed(worker, synthesize_user(kokoro, line))
        spoke_until = time.perf_counter()
        tap_next = index + 1 < len(SCRIPT) and isinstance(SCRIPT[index + 1], tuple)
        if tap_next:
            answered = await wait_for_first_audio(worker, capture)
        else:
            answered = await wait_for_reply(worker, capture)

        users = [m["content"] for m in stages.orchestrator.history if m["role"] == "user"]
        heard = users[-1] if len(users) > turns_before else "(nothing)"
        print(f"\nSAID:  {line}\nHEARD: {heard}")
        if not answered or capture.first_audio_at is None:
            failures += 1
            print("AI:    (no reply)")
            continue
        delay = capture.first_audio_at - spoke_until
        delays.append(delay)
        print(
            f"AI [{stages.orchestrator.state.value}] after {delay:.2f}s, "
            f"{capture.audio_seconds:.1f}s of speech: {''.join(capture.text).strip()}"
        )

    await runner.cancel()
    await asyncio.gather(running, return_exceptions=True)
    if delays:
        print(
            f"\nvoice-to-voice delay: median {statistics.median(delays):.2f}s, "
            f"max {max(delays):.2f}s over {len(delays)} turns; {failures} turns got no reply"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
