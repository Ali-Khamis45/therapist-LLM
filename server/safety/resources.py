"""Help resources shown on screen. Region-specific lists can be added here later."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Resource:
    name: str
    contact: str
    detail: str
    region: str


RESOURCES: tuple[Resource, ...] = (
    Resource(
        name="988 Suicide & Crisis Lifeline",
        contact="Call or text 988",
        detail="Free, confidential support at any hour.",
        region="United States",
    ),
    Resource(
        name="Crisis Text Line",
        contact="Text HOME to 741741",
        detail="Free support by text message at any hour.",
        region="United States",
    ),
    Resource(
        name="Find A Helpline",
        contact="findahelpline.com",
        detail="Free helplines listed by country.",
        region="International",
    ),
    Resource(
        name="Emergency services",
        contact="Call your local emergency number",
        detail="If you or someone else is in immediate danger.",
        region="Anywhere",
    ),
)


def resources_payload() -> list[dict[str, str]]:
    return [asdict(resource) for resource in RESOURCES]
