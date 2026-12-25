"""Reed.co.uk: keyword search over live UK postings from any company. Free key from
reed.co.uk/developers/jobseeker, set as REED_API_KEY. The key is the username in HTTP basic
auth, with an empty password.

Calls per run = queries x UK places (about 60 with the default search.yaml). Search results
carry only a snippet of the description; paste the full advert into CL when you want a letter.
Many Reed postings are by recruitment agencies, so the "company" may be the agency: the
sponsor check then says "not listed" for the agency, which is why "unknown" is never "no".
"""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from achilles.config import SearchConfig
from achilles.models import Job
from achilles.sources import html_to_text

URL = "https://www.reed.co.uk/api/1.0/search"
PAGE = 100  # Reed's maximum per request


def _date(value: str | None) -> datetime | None:
    """Reed dates look like '22/12/2026'."""
    try:
        return datetime.strptime(value, "%d/%m/%Y").replace(tzinfo=timezone.utc) if value else None
    except ValueError:
        return None


def parse(payload: dict) -> list[Job]:
    jobs = []
    for item in payload.get("results", []):
        jobs.append(Job(
            source="reed",
            external_id=str(item["jobId"]),
            company=item.get("employerName") or "",
            title=html_to_text(item.get("jobTitle")),
            location=item.get("locationName") or "",
            country="gb",
            url=item.get("jobUrl") or f"https://www.reed.co.uk/jobs/{item['jobId']}",
            description=html_to_text(item.get("jobDescription")),  # a snippet, not the full advert
            posted_at=_date(item.get("date")),
            salary_min=item.get("minimumSalary"),
            salary_max=item.get("maximumSalary"),
            raw={"expires": item.get("expirationDate"), "applications": item.get("applications"),
                 "employer_id": item.get("employerId")},
        ))
    return jobs


def fetch(client: httpx.Client, cfg: SearchConfig, *, api_key: str, max_calls: int = 80) -> list[Job]:
    gb = cfg.locations.get("gb", {})
    places = gb.get("reed_where") or gb.get("adzuna_where") or ["London"]
    jobs: list[Job] = []
    calls = 0
    for place in places:
        for query in cfg.queries:
            if calls >= max_calls:
                return jobs
            resp = client.get(URL, auth=(api_key, ""), params={
                "keywords": query, "locationName": place, "distanceFromLocation": 15,
                "resultsToTake": PAGE, "permanent": "true"})
            calls += 1
            resp.raise_for_status()
            jobs.extend(parse(resp.json()))
    return jobs


DETAILS = "https://www.reed.co.uk/api/1.0/jobs/{id}"


def fetch_details(client: httpx.Client, api_key: str, job_id: str) -> str:
    """The full advert text for one Reed job (search results only carry a snippet)."""
    resp = client.get(DETAILS.format(id=job_id), auth=(api_key, ""))
    resp.raise_for_status()
    return html_to_text(resp.json().get("jobDescription"))
