from __future__ import annotations

import hashlib
import re
from datetime import datetime

from pydantic import BaseModel, Field

_COMPANY_SUFFIXES = re.compile(
    r"\b(ltd|limited|plc|llc|inc|gmbh|ag|se|bv|b\.v\.|n\.v\.|nv|corp|corporation|co|uk|group|holdings?)\b\.?"
)


def norm(text: str | None) -> str:
    """Lowercase, strip punctuation and collapse whitespace."""
    text = (text or "").lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def norm_company(name: str | None) -> str:
    return re.sub(r"\s+", " ", _COMPANY_SUFFIXES.sub(" ", norm(name))).strip()


class Job(BaseModel):
    """One job posting, normalised across sources."""

    source: str  # e.g. "arbeitnow", "adzuna:gb", "greenhouse:monzo"
    external_id: str
    company: str
    title: str
    location: str = ""
    country: str | None = None  # ISO-2 lower: gb, nl, de (None = unknown)
    url: str
    description: str = ""
    remote: bool = False
    posted_at: datetime | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    visa_advertised: bool = False  # the posting/source itself says it sponsors visas
    sponsor_status: str = "unknown"  # listed | not_listed | advertised | not_required | unknown
    sponsor_match: str | None = None  # register entry we matched, for auditing
    raw: dict = Field(default_factory=dict, repr=False)

    @property
    def fingerprint(self) -> str:
        """Same role posted on several boards -> same fingerprint."""
        city = norm(self.location).split(" ")[0] if self.location else ""
        key = f"{norm_company(self.company)}|{norm(self.title)}|{city}"
        return hashlib.sha1(key.encode()).hexdigest()
