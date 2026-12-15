"""Help resources by region: what is shown on screen and what the fixed scripts say.

The region is a setting (COMPANION_REGION). Every number here has to be checked against
its source before a region is offered to the public; the notes say where each came from.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Resource:
    name: str
    contact: str
    detail: str
    region: str
    href: str = ""  # link the screen can open directly: tel:, sms: or https:


@dataclass(frozen=True)
class Region:
    code: str
    name: str
    resources: tuple[Resource, ...]
    # Phrases the fixed scripts are completed with. Numbers are written digit by digit
    # with spaces so the voice reads them one digit at a time.
    line: str  # after "you can ...", any time
    line_short: str  # after "you can ...", in a reminder
    main: str  # one or two whole sentences in the main crisis script
    urgent: str  # after "Please ...", when the danger is immediate
    prompt_note: str  # tells the chat model what the person has already been given
    numbers: tuple[str, ...] = ()  # phone numbers the voice must read digit by digit

    def speakable(self, text: str) -> str:
        """Space out this region's phone numbers, so "16328" is not read as a quantity.

        The fixed scripts are already written that way. This is for sentences the chat
        model writes, where the number arrives as one token.
        """
        for number in self.numbers:
            text = re.sub(rf"(?<!\d){number}(?!\d)", " ".join(number), text)
        return text


FIND_A_HELPLINE = Resource(
    name="Find A Helpline",
    contact="findahelpline.com",
    detail="Free helplines listed by country.",
    region="International",
    href="https://findahelpline.com",
)

# Egypt. Sources read on 2026-12-15:
# - 16328: named as the Ministry of Health and Population's mental health hotline, run by
#   the General Secretariat of Mental Health and Addiction Treatment and open around the
#   clock, by TherapyRoute's Egypt page (quoting the State Information Service), by
#   UNHCR Egypt's mental health page, and listed on Wikipedia's crisis-line list. No
#   Egyptian government page could be opened to read it at the source. The cost of the
#   call and the languages answered are not published; assume Arabic.
# - 123 (ambulance): Wikipedia's emergency-number list, TherapyRoute, WorldHotlines.
# - Left out on purpose: 08008880700 (sources disagree on whose line it is and its
#   hours), 16023 (an addiction line, described differently by different sources) and
#   Befrienders Cairo (reported closed).
EGYPT = Region(
    code="eg",
    name="Egypt",
    resources=(
        Resource(
            name="Mental health hotline",
            contact="Call 16328",
            detail=(
                "Ministry of Health and Population support line, at any hour. "
                "Usually answered in Arabic."
            ),
            region="Egypt",
            href="tel:16328",
        ),
        Resource(
            name="Ambulance",
            contact="Call 123",
            detail="If you or someone else is in immediate danger.",
            region="Egypt",
            href="tel:123",
        ),
        FIND_A_HELPLINE,
    ),
    line="call 1 6 3 2 8, the Ministry of Health's mental health line, at any time",
    line_short="call 1 6 3 2 8 at any time",
    main=(
        "In Egypt you can call 1 6 3 2 8, the Ministry of Health's mental health line. "
        "If you are somewhere else, findahelpline.com lists free helplines in your country."
    ),
    urgent="call 1 2 3 for an ambulance now, or call the mental health line on 1 6 3 2 8",
    prompt_note=(
        "call 16328, the Ministry of Health's mental health line in Egypt, 123 for an "
        "ambulance, or findahelpline.com elsewhere"
    ),
    numbers=("16328", "123"),
)

UNITED_STATES = Region(
    code="us",
    name="United States",
    resources=(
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
        FIND_A_HELPLINE,
        Resource(
            name="Emergency services",
            contact="Call 911",
            detail="If you or someone else is in immediate danger.",
            region="United States",
            href="tel:911",
        ),
    ),
    line="call or text 9 8 8 in the US at any time",
    line_short="call or text 9 8 8 at any time",
    main=(
        "In the US you can call or text 9 8 8 to reach the Suicide and Crisis Lifeline. "
        "Outside the US, findahelpline.com lists free helplines in your country."
    ),
    urgent="call or text 9 8 8 now, or call 9 1 1",
    prompt_note="call or text 988 in the US, findahelpline.com elsewhere",
    numbers=("988", "911"),
)

REGIONS = {region.code: region for region in (EGYPT, UNITED_STATES)}


def get_region(code: str) -> Region:
    try:
        return REGIONS[code.strip().lower()]
    except KeyError:
        known = ", ".join(sorted(REGIONS))
        raise ValueError(f"Unknown COMPANION_REGION {code!r}. Known regions: {known}") from None


def resources_payload(region: Region) -> list[dict[str, str]]:
    return [asdict(resource) for resource in region.resources]
