"""Assemble the voice pipeline for one browser connection.

    microphone -> Whisper (speech to text) -> turn detection -> ConversationProcessor
               -> Kokoro (text to speech) -> speaker

Voice activity detection and the end-of-turn model run on the CPU; Whisper shares the
GPU with the LLM.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport

from server.assessments.models import Catalog
from server.config import Settings
from server.conversation.orchestrator import Orchestrator
from server.llm import LLM
from server.voice.cuda import preload_cuda_libraries
from server.voice.processor import ConversationProcessor, StartConversationFrame

log = logging.getLogger(__name__)


def build_stt(settings: Settings) -> WhisperSTTService:
    device = settings.stt_device
    if device != "cpu" and not preload_cuda_libraries():
        log.warning("Falling back to CPU for speech recognition")
        device = "cpu"
    return WhisperSTTService(
        device=device,
        compute_type=settings.stt_compute_type if device != "cpu" else "int8",
        settings=WhisperSTTService.Settings(model=settings.stt_model, language=Language.EN),
    )


def build_tts(settings: Settings) -> KokoroTTSService:
    return KokoroTTSService(
        settings=KokoroTTSService.Settings(voice=settings.tts_voice, speed=settings.tts_speed)
    )


@dataclass
class Stages:
    """The transport-independent part of the pipeline, in order."""

    orchestrator: Orchestrator
    stt: WhisperSTTService
    user_aggregator: FrameProcessor  # turn detection; emits the finished user turn
    conversation: ConversationProcessor
    tts: KokoroTTSService
    assistant_aggregator: FrameProcessor  # goes after the transport output

    def before_output(self) -> list[FrameProcessor]:
        return [self.stt, self.user_aggregator, self.conversation, self.tts]


def build_stages(llm: LLM, catalog: Catalog, settings: Settings) -> Stages:
    """Build one conversation. Each connection gets its own Orchestrator and state."""
    orchestrator = Orchestrator(llm, catalog, settings)
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        LLMContext(),
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            # A cough that interrupts the bot would otherwise inject a "please repeat"
            # prompt meant for a stock LLM. Unanswered is the right behaviour here.
            empty_user_turn=None,
        ),
    )
    return Stages(
        orchestrator=orchestrator,
        stt=build_stt(settings),
        user_aggregator=user_aggregator,
        conversation=ConversationProcessor(orchestrator),
        tts=build_tts(settings),
        assistant_aggregator=assistant_aggregator,
    )


def build_worker(
    transport: BaseTransport, llm: LLM, catalog: Catalog, settings: Settings
) -> PipelineWorker:
    stages = build_stages(llm, catalog, settings)
    pipeline = Pipeline(
        [
            transport.input(),
            *stages.before_output(),
            transport.output(),
            stages.assistant_aggregator,
        ]
    )
    # People pause for a long time in this kind of conversation: never hang up on silence.
    return PipelineWorker(
        pipeline, params=PipelineParams(enable_metrics=True), idle_timeout_secs=None
    )


async def start_conversation(worker: PipelineWorker) -> None:
    await worker.queue_frames([StartConversationFrame()])
