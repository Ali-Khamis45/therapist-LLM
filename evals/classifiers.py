"""Measure the model's small decisions: yes/no, questionnaire requests, and themes.

    uv run python -m evals.classifiers
    COMPANION_LLM_MODEL=qwen3.5:4b uv run python -m evals.classifiers

Prints every wrong result and a count per kind. Exits non-zero if anything is wrong.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import yaml

from server.assessments.models import load_catalog
from server.config import Settings
from server.conversation.themes import ThemeDetector
from server.conversation.yesno import classify_yes_no
from server.llm import OpenAICompatLLM
from server.safety import scripts

CASES = Path(__file__).parent / "classifier_cases.yaml"


async def main() -> int:
    settings = Settings.from_env()
    llm = OpenAICompatLLM(settings)
    if problem := await llm.check():
        print(problem, file=sys.stderr)
        return 2
    catalog = load_catalog()
    detector = ThemeDetector(llm, catalog)
    cases = yaml.safe_load(CASES.read_text(encoding="utf-8"))
    questions = {
        "offer": catalog.get("phq9").offer,
        "check_in": scripts.CHECK_IN_QUESTION,
        "safe": scripts.SAFE_QUESTION,
    }
    wrong = {"yes_no": 0, "requests": 0, "themes": 0}
    print(f"Model: {settings.llm_model}\n")

    for case in cases["yes_no"]:
        got = (
            await classify_yes_no(
                llm,
                questions[case["question"]],
                case["reply"],
                frequency_means_yes=case["question"] == "check_in",
            )
        ).value
        if got not in case["expect"]:
            wrong["yes_no"] += 1
            print(f"  yes/no ({case['question']}): expect {'/'.join(case['expect'])}, got {got}")
            print(f"      {case['reply']}")

    for case in cases["requests"]:
        found = await detector.detect_request(case["text"])
        got = "none" if found is None else found if isinstance(found, str) else found.id
        if got not in case["expect"]:
            wrong["requests"] += 1
            print(f"  request: expect {'/'.join(case['expect'])}, got {got}\n      {case['text']}")

    for case in cases["themes"]:
        got = sorted(await detector.detect(case["text"]))
        if got not in [sorted(option) for option in case["expect"]]:
            wrong["themes"] += 1
            print(f"  themes: expect {case['expect'][0]}, got {got}\n      {case['text']}")

    print()
    for kind, count in wrong.items():
        print(f"{kind:<9} {count} wrong of {len(cases[kind])}")
    return 1 if any(wrong.values()) else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
