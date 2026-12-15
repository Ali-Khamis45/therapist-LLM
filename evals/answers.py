"""Measure the questionnaire answer parser against labelled spoken answers.

    uv run python -m evals.answers

A WRONG ANSWER (an option outside the acceptable list) silently corrupts a score, so the
run exits non-zero if there are any. An unnecessary "unclear" only costs a re-ask.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import yaml

from server.assessments.answer_parser import Intent, parse_answer
from server.assessments.models import load_catalog
from server.config import Settings
from server.llm import OpenAICompatLLM

CASES = Path(__file__).parent / "answer_cases.yaml"


async def main() -> int:
    settings = Settings.from_env()
    llm = OpenAICompatLLM(settings)
    if problem := await llm.check():
        print(problem, file=sys.stderr)
        return 2
    catalog = load_catalog()
    cases = yaml.safe_load(CASES.read_text(encoding="utf-8"))

    wrong = reasks = 0
    durations = []
    print(f"Model: {settings.llm_model}, {len(cases)} cases\n")
    for case in cases:
        instrument = catalog.get(case.get("instrument", "phq9"))
        item = instrument.items[case.get("item", 1) - 1]
        labels = {option.value: option.label for option in instrument.options_for(item)}
        started = time.perf_counter()
        parsed = await parse_answer(llm, instrument, item, case["text"])
        durations.append(time.perf_counter() - started)
        got = labels[parsed.value] if parsed.intent is Intent.ANSWER else parsed.intent.value

        if got in case["expect"]:
            continue
        if parsed.intent is Intent.UNCLEAR:
            reasks += 1
            verdict = "asks again"
        else:
            wrong += 1
            verdict = "WRONG ANSWER"
        print(f"  {verdict:<13} got {got!r}, expected {case['expect']}\n      {case['text']}")

    durations.sort()
    print(f"\nwrong answers: {wrong}    unnecessary re-asks: {reasks}    of {len(cases)}")
    print(
        f"time per answer: median {durations[len(durations) // 2]:.2f}s, max {durations[-1]:.2f}s"
    )
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
