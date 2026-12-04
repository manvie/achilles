"""Arbeitnow: free public API, Germany/EU focus, with a visa-sponsorship filter. No key needed."""

from __future__ import annotations

import httpx

from achilles.models import Job
from achilles.sources import from_unix, guess_country, html_to_text

URL = "https://www.arbeitnow.com/api/job-board-api"


def parse(payload: dict, *, visa_only: bool) -> list[Job]:
    jobs = []
    for item in payload.get("data", []):
        location = item.get("location") or ""
        jobs.append(Job(
            source="arbeitnow",
            external_id=item["slug"],
            company=item.get("company_name") or "",
            title=item.get("title") or "",
            location=location,
            country=guess_country(location),
            url=item.get("url") or "",
            description=html_to_text(item.get("description")),
            remote=bool(item.get("remote")),
            posted_at=from_unix(item.get("created_at")),
            visa_advertised=visa_only,
            raw={k: item.get(k) for k in ("tags", "job_types")},
        ))
    return jobs


def fetch(client: httpx.Client, *, max_pages: int = 10) -> list[Job]:
    """Pull visa-sponsoring jobs (newest first) until the feed runs out or max_pages is reached."""
    jobs: list[Job] = []
    for page in range(1, max_pages + 1):
        resp = client.get(URL, params={"visa_sponsorship": "true", "page": page})
        resp.raise_for_status()
        payload = resp.json()
        batch = parse(payload, visa_only=True)
        jobs.extend(batch)
        if not batch or not (payload.get("links") or {}).get("next"):
            break
    return jobs
