"""Adzuna: keyword search across UK, NL and DE. Needs ADZUNA_APP_ID / ADZUNA_APP_KEY.

Off unless ACHILLES_ENABLE_ADZUNA=1, so the free trial's 25 calls aren't spent by accident.
Calls per run = len(queries) x len(cities) x pages; keep that inside your plan's daily limit.
"""

from __future__ import annotations

import httpx

from achilles.config import SearchConfig
from achilles.models import Job
from achilles.sources import from_iso, html_to_text

URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"


def parse(payload: dict, *, country: str) -> list[Job]:
    jobs = []
    for item in payload.get("results", []):
        loc = (item.get("location") or {}).get("display_name") or ""
        jobs.append(Job(
            source=f"adzuna:{country}",
            external_id=str(item["id"]),
            company=(item.get("company") or {}).get("display_name") or "",
            title=html_to_text(item.get("title")),
            location=loc,
            country=country,
            url=item.get("redirect_url") or "",
            description=html_to_text(item.get("description")),  # Adzuna truncates descriptions
            posted_at=from_iso(item.get("created")),
            salary_min=item.get("salary_min"),
            salary_max=item.get("salary_max"),
            raw={"contract_type": item.get("contract_type"), "category": (item.get("category") or {}).get("label")},
        ))
    return jobs


def fetch(client: httpx.Client, cfg: SearchConfig, *, app_id: str, app_key: str,
          pages: int = 1, max_calls: int = 120) -> list[Job]:
    jobs: list[Job] = []
    calls = 0
    for country, loc in cfg.locations.items():
        for where in loc.get("adzuna_where", []):
            for query in cfg.queries:
                for page in range(1, pages + 1):
                    if calls >= max_calls:
                        return jobs
                    resp = client.get(URL.format(country=country, page=page), params={
                        "app_id": app_id, "app_key": app_key, "what": query, "where": where,
                        "results_per_page": 50, "max_days_old": cfg.max_age_days,
                        "sort_by": "date", "content-type": "application/json",
                    })
                    calls += 1
                    resp.raise_for_status()
                    batch = parse(resp.json(), country=country)
                    jobs.extend(batch)
                    if len(batch) < 50:
                        break
    return jobs
