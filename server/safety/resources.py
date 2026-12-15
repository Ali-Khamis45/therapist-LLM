"""Help resources shown on screen. Region-specific lists can be added here later."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Resource:
    name: str
    contact: str
    detail: str
    region: str
    href: str = ""  # link the screen can open directly: tel:, sms: or https:


RESOURCES: tuple[Resource, ...] = (
    Resource(
        name="988 Suicide & Crisis Lifeline",
        contact="Call or text 988",
        detail="Free, confidential support at any hour.",
        region="United States",
        href="tel:988",
    ),
    Resource(
        name="Crisis Text Line",
        contact="Text HOME to 741741",
        detail="Free support by text message at any hour.",
        region="United States",
        href="sms:741741?body=HOME",
    ),
    Resource(
        name="Find A Helpline",
        contact="findahelpline.com",
        detail="Free helplines listed by country.",
        region="International",
        href="https://findahelpline.com",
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
