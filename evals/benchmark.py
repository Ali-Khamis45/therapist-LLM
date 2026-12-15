"""Speed and memory of the configured model on this machine.

    uv run python -m evals.benchmark
    COMPANION_LLM_MODEL=qwen3:4b uv run python -m evals.benchmark

Quality is measured separately by `evals.crisis` and `evals.answers`.
"""

from __future__ import annotations

import asyncio
import statistics
import subprocess
import sys
import time

from server.assessments.models import load_catalog
from server.config import Settings
from server.conversation import prompts
from server.llm import OpenAICompatLLM

TURNS = [
    "I've been feeling really flat lately and I don't know why.",
    "Work is piling up and I can't seem to start anything.",
    "My sister says I should talk to someone but I feel silly.",
    "I didn't sleep well again and I snapped at my partner this morning.",
    "Honestly I just wanted to say it out loud to someone.",
]


def run(command: list[str]) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


async def main() -> int:
    settings = Settings.from_env()
    llm = OpenAICompatLLM(settings)
    if problem := await llm.check():
        print(problem, file=sys.stderr)
        return 2
    system = prompts.build_system_prompt(load_catalog().prompt_facts())

    first_token, rates, lengths = [], [], []
    for index, turn in enumerate(["Hello.", *TURNS]):  # the first call only warms the model up
        messages = [{"role": "system", "content": system}, {"role": "user", "content": turn}]
        started = time.perf_counter()
        first = None
        chunks = 0
        async for _ in llm.stream(messages, max_tokens=settings.reply_max_tokens, temperature=0.7):
            if first is None:
                first = time.perf_counter()
            chunks += 1
        ended = time.perf_counter()
        if index == 0 or first is None:
            continue
        first_token.append(first - started)
        lengths.append(chunks)
        if chunks > 1 and ended > first:
            rates.append((chunks - 1) / (ended - first))

    print(f"model:              {settings.llm_model}")
    if not first_token:
        print("the model produced no text")
        return 1
    print(f"first token:        median {statistics.median(first_token):.2f}s")
    print(f"generation speed:   median {statistics.median(rates):.0f} tokens/s (approx.)")
    print(f"reply length:       median {statistics.median(lengths):.0f} tokens")
    used = run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"])
    print(f"GPU memory in use:  {used or 'unknown'} (all programs)")
    loaded = run(["ollama", "ps"])
    if loaded:
        print("\n" + loaded)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
