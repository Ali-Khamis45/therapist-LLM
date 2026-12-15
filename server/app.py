"""Web server: WebRTC signalling for the voice pipeline, plus the web client.

    uv run python -m server.app        ->  http://localhost:7860

The browser sends its WebRTC offer to /api/offer. Each connection gets its own pipeline
and its own conversation state. Nothing is stored: audio and transcripts live in memory
for the length of the session only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import BackgroundTasks, FastAPI
from fastapi.staticfiles import StaticFiles
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import IceServer, SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.workers.runner import WorkerRunner

from server.assessments.models import load_catalog
from server.config import Settings
from server.llm import OpenAICompatLLM
from server.safety.resources import get_region, resources_payload
from server.voice.models import load_speech_models
from server.voice.pipeline import build_worker, start_conversation

log = logging.getLogger(__name__)

WEB_DIST = Path(__file__).parent.parent / "web" / "dist"


def parse_ice_servers(raw: str) -> list[dict]:
    """Read COMPANION_ICE_SERVERS: a JSON list of {"urls", "username"?, "credential"?}."""
    if not raw.strip():
        return []
    servers = json.loads(raw)
    if not isinstance(servers, list) or not all(
        isinstance(server, dict) and server.get("urls") for server in servers
    ):
        raise ValueError('COMPANION_ICE_SERVERS must be a JSON list of {"urls": ...} objects')
    return servers


settings = Settings.from_env()
llm = OpenAICompatLLM(settings, keep_loaded=settings.llm_keep_loaded)
catalog = load_catalog()
ice_servers = parse_ice_servers(settings.ice_servers)
handler = SmallWebRTCRequestHandler(
    ice_servers=[
        IceServer(
            urls=server["urls"],
            username=server.get("username"),
            credential=server.get("credential"),
        )
        for server in ice_servers
    ]
    or None
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if problem := await llm.check():
        log.error("%s", problem)
    else:
        # The language model goes onto the GPU first: see OpenAICompatLLM.reload.
        await llm.reload()
    # Load Whisper and Kokoro once, before anyone connects. The first run downloads them.
    await asyncio.to_thread(load_speech_models, settings)
    yield
    await handler.close()
    await llm.unload()


app = FastAPI(title="Wellbeing companion", lifespan=lifespan)


async def run_session(connection: SmallWebRTCConnection) -> None:
    """One browser connection: build the pipeline, greet, run until they leave."""
    warming = asyncio.create_task(llm.warm())  # ready by the time the greeting ends
    transport = SmallWebRTCTransport(
        webrtc_connection=connection,
        params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    )
    worker = build_worker(transport, llm, catalog, settings)
    runner = WorkerRunner(handle_sigint=False)  # uvicorn owns the signals

    @worker.rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi) -> None:
        await start_conversation(worker)

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client) -> None:
        await runner.cancel()

    await runner.add_workers(worker)
    await runner.run()
    await warming


@app.post("/api/offer")
async def offer(request: SmallWebRTCRequest, background_tasks: BackgroundTasks):
    async def on_connection(connection: SmallWebRTCConnection) -> None:
        background_tasks.add_task(run_session, connection)

    return await handler.handle_web_request(
        request=request, webrtc_connection_callback=on_connection
    )


@app.patch("/api/offer")
async def ice_candidate(request: SmallWebRTCPatchRequest):
    await handler.handle_patch_request(request)
    return {"status": "success"}


@app.get("/api/resources")
async def resources() -> list[dict[str, str]]:
    """Crisis resources for the always-visible help button."""
    return resources_payload(get_region(settings.region))


@app.get("/api/config")
async def config() -> dict[str, list[dict]]:
    """What the browser needs before it connects. The same relay servers as the server."""
    return {"iceServers": ice_servers}


@app.get("/api/health")
async def health() -> dict[str, str | None]:
    return {"model": settings.llm_model, "problem": await llm.check()}


if WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    if not WEB_DIST.is_dir():
        log.warning("Web client not built. Run: cd web && npm install && npm run build")
    uvicorn.run(app, host=settings.host, port=settings.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
