"""Job sources. Each module exposes `parse(...)` (pure, testable) and `fetch(client, ...)`."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from html import unescape

from bs4 import BeautifulSoup

COUNTRY_HINTS = {
    "gb": re.compile(r"\b(united kingdom|uk|england|scotland|wales|london|manchester|edinburgh|"
                     r"glasgow|cambridge|bristol|oxford|leeds|birmingham|belfast|reading)\b", re.I),
    "nl": re.compile(r"\b(netherlands|nederland|amsterdam|rotterdam|utrecht|the hague|den haag|"
                     r"eindhoven)\b", re.I),
    "de": re.compile(r"\b(germany|deutschland|berlin|munich|münchen|muenchen|hamburg|frankfurt|"
                     r"cologne|köln)\b", re.I),
}


def guess_country(location: str) -> str | None:
    for code, pattern in COUNTRY_HINTS.items():
        if pattern.search(location or ""):
            return code
    return None


def html_to_text(html: str | None) -> str:
    if not html:
        return ""
    return BeautifulSoup(unescape(html), "html.parser").get_text(" ", strip=True)


def from_unix(ts: float | int | None) -> datetime | None:
    if ts is None:
        return None
    if ts > 10_000_000_000:  # milliseconds
        ts = ts / 1000
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def from_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
