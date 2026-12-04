"""Company career boards on Greenhouse, Lever and Ashby (public, no key needed)."""

from __future__ import annotations

import httpx

from achilles.models import Job
from achilles.sources import from_iso, from_unix, guess_country, html_to_text

ENDPOINTS = {
    "greenhouse": "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true",
    "lever": "https://api.lever.co/v0/postings/{slug}?mode=json",
    "lever_eu": "https://api.eu.lever.co/v0/postings/{slug}?mode=json",
    "ashby": "https://api.ashbyhq.com/posting-api/job-board/{slug}?includeCompensation=true",
}


def parse_greenhouse(payload: dict, company: str, slug: str) -> list[Job]:
    jobs = []
    for item in payload.get("jobs", []):
        loc = (item.get("location") or {}).get("name") or ""
        jobs.append(Job(
            source=f"greenhouse:{slug}", external_id=str(item["id"]), company=company,
            title=item.get("title") or "", location=loc, country=guess_country(loc),
            url=item.get("absolute_url") or "", description=html_to_text(item.get("content")),
            remote="remote" in loc.lower(), posted_at=from_iso(item.get("updated_at")),
        ))
    return jobs


def parse_lever(payload: list, company: str, slug: str) -> list[Job]:
    jobs = []
    for item in payload or []:
        cats = item.get("categories") or {}
        locs = cats.get("allLocations") or [cats.get("location") or ""]
        loc = " / ".join(x for x in locs if x)
        jobs.append(Job(
            source=f"lever:{slug}", external_id=item["id"], company=company,
            title=item.get("text") or "", location=loc, country=guess_country(loc),
            url=item.get("hostedUrl") or "",
            description=item.get("descriptionPlain") or html_to_text(item.get("description")),
            remote=(item.get("workplaceType") == "remote") or "remote" in loc.lower(),
            posted_at=from_unix(item.get("createdAt")),
        ))
    return jobs


def parse_ashby(payload: dict, company: str, slug: str) -> list[Job]:
    jobs = []
    for item in payload.get("jobs", []):
        locs = [item.get("location") or ""] + [
            (s.get("location") if isinstance(s, dict) else s) or "" for s in item.get("secondaryLocations") or []
        ]
        loc = " / ".join(x for x in locs if x)
        jobs.append(Job(
            source=f"ashby:{slug}", external_id=item["id"], company=company,
            title=item.get("title") or "", location=loc, country=guess_country(loc),
            url=item.get("jobUrl") or item.get("applyUrl") or "",
            description=item.get("descriptionPlain") or html_to_text(item.get("descriptionHtml")),
            remote=bool(item.get("isRemote")), posted_at=from_iso(item.get("publishedAt")),
        ))
    return jobs


PARSERS = {"greenhouse": parse_greenhouse, "lever": parse_lever, "lever_eu": parse_lever, "ashby": parse_ashby}


def fetch_board(client: httpx.Client, company: dict) -> list[Job]:
    ats, slug = company["ats"], company["slug"]
    resp = client.get(ENDPOINTS[ats].format(slug=slug))
    resp.raise_for_status()
    return PARSERS[ats](resp.json(), company["name"], slug)
