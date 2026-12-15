"""Public search feeds: Bundesagentur für Arbeit (DE), Hacker News "Who is hiring?",
and public LinkedIn hiring posts found through the Brave Search API."""

from __future__ import annotations

import re
from datetime import datetime, timezone

import httpx

from achilles.config import SearchConfig
from achilles.models import Job
from achilles.sources import from_iso, from_unix, guess_country, html_to_text

# ------------------------------------------------- Bundesagentur für Arbeit ----

BA_BASE = "https://rest.arbeitsagentur.de/jobboerse/jobsuche-service"
BA_PATHS = ["/pc/v4/jobs", "/pc/v6/jobs"]  # v4 per the public docs' example; v6 is newer
BA_HEADERS = {"X-API-Key": "jobboerse-jobsuche"}  # the public key the official site itself uses
BA_QUERIES = ["Machine Learning", "Data Scientist", "Künstliche Intelligenz", "NLP", "AI Engineer"]


def parse_bundesagentur(payload: dict) -> list[Job]:
    jobs = []
    for item in payload.get("stellenangebote") or []:
        ref = item.get("refnr") or item.get("referenznummer")
        if not ref:
            continue
        place = item.get("arbeitsort") or {}
        loc = ", ".join(x for x in (place.get("ort"), place.get("land")) if x)
        jobs.append(Job(
            source="bundesagentur", external_id=ref, company=item.get("arbeitgeber") or "",
            title=item.get("titel") or item.get("stellenangebotsTitel") or item.get("beruf") or "",
            location=loc, country="de" if (place.get("land") or "Deutschland") == "Deutschland" else guess_country(loc),
            url=item.get("externeUrl") or f"https://www.arbeitsagentur.de/jobsuche/jobdetail/{ref}",
            posted_at=from_iso(item.get("aktuelleVeroeffentlichungsdatum") or item.get("veroeffentlichungsdatum")),
        ))
    return jobs


def fetch_bundesagentur(client: httpx.Client, cfg: SearchConfig, *, cities: list[str] | None = None) -> list[Job]:
    cities = cities or cfg.locations.get("de", {}).get("adzuna_where", ["Berlin", "München"])
    jobs: list[Job] = []
    path = None
    for city in cities:
        for query in BA_QUERIES:
            params = {"was": query, "wo": city, "umkreis": 25, "angebotsart": 1,
                      "veroeffentlichtseit": cfg.max_age_days, "size": 100, "page": 1}
            for candidate in ([path] if path else BA_PATHS):
                resp = client.get(BA_BASE + candidate, params=params, headers=BA_HEADERS)
                if resp.status_code != 404:
                    path = candidate
                    break
            resp.raise_for_status()
            jobs.extend(parse_bundesagentur(resp.json()))
    return jobs


# ---------------------------------------------- Hacker News: Who is hiring? ----

HN_SEARCH = "https://hn.algolia.com/api/v1/search_by_date"
HN_ITEM = "https://hn.algolia.com/api/v1/items/{id}"
_NO_VISA = re.compile(r"\b(no|not|cannot|can't|unable to)\b[^.|\n]{0,30}\b(visa|sponsor)", re.I)
_VISA = re.compile(r"\bvisa\b|\bsponsor", re.I)


def parse_hn_comment(comment: dict, include: list[re.Pattern]) -> Job | None:
    raw = comment.get("text") or ""
    text = html_to_text(raw)
    if not text or comment.get("deleted"):
        return None
    first = html_to_text(re.split(r"<p>", raw, maxsplit=1)[0])[:300]  # the "Company | Role | Place" line
    parts = [p.strip() for p in first.split("|") if p.strip()]
    if len(parts) < 2:
        return None
    company = re.sub(r"\(.*?\)", "", parts[0]).strip()
    role = next((p for p in parts[1:] if any(r.search(p) for r in include)), first)
    loc = next((p for p in parts[1:] if guess_country(p)), " ".join(parts[1:]))
    return Job(
        source="hackernews", external_id=str(comment["id"]), company=company, title=role[:200],
        location=loc[:200], country=guess_country(loc),
        url=f"https://news.ycombinator.com/item?id={comment['id']}", description=text,
        remote="remote" in first.lower(), posted_at=from_unix(comment.get("created_at_i")),
        visa_advertised=bool(_VISA.search(text)) and not _NO_VISA.search(text),
    )


def fetch_hackernews(client: httpx.Client, cfg: SearchConfig) -> list[Job]:
    hits = client.get(HN_SEARCH, params={"tags": "story,author_whoishiring", "hitsPerPage": 5}).json()["hits"]
    thread = next(h for h in hits if (h.get("title") or "").lower().startswith("ask hn: who is hiring"))
    item = client.get(HN_ITEM.format(id=thread["objectID"])).json()
    jobs = []
    for child in item.get("children") or []:
        job = parse_hn_comment(child, cfg.title_include)
        if job:
            jobs.append(job)
    return jobs


# ------------------------------------- LinkedIn hiring posts via Brave Search ----

BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
POST_ROLES = ['"machine learning"', '"applied scientist"', '"data scientist"', '"AI engineer"', "NLP"]
POST_CITIES = {"gb": "London", "nl": "Amsterdam", "de": "Berlin OR Munich"}


def parse_brave(payload: dict, country: str) -> list[Job]:
    jobs = []
    for r in (payload.get("web") or {}).get("results") or []:
        url = r.get("url") or ""
        if "linkedin.com/posts/" not in url and "linkedin.com/feed/update/" not in url:
            continue
        title = html_to_text(r.get("title"))
        author = title.split(" on LinkedIn")[0].split(" posted on")[0].strip()
        jobs.append(Job(
            source="linkedin_post", external_id=url.split("?")[0], company="", title=title[:200],
            location=POST_CITIES[country], country=country, url=url.split("?")[0],
            description=html_to_text(r.get("description")), raw={"author": author, "age": r.get("age")},
            posted_at=datetime.now(timezone.utc),  # search results don't carry a reliable date
        ))
    return jobs


def fetch_linkedin_posts(client: httpx.Client, *, api_key: str, max_calls: int = 15) -> list[Job]:
    jobs: list[Job] = []
    calls = 0
    for country, city in POST_CITIES.items():
        for role in POST_ROLES:
            if calls >= max_calls:
                return jobs
            q = f'site:linkedin.com/posts ("hiring" OR "we\'re hiring") {role} ({city})'
            resp = client.get(BRAVE_URL, params={"q": q, "count": 20, "freshness": "pw"},
                              headers={"X-Subscription-Token": api_key, "Accept": "application/json"})
            calls += 1
            resp.raise_for_status()
            jobs.extend(parse_brave(resp.json(), country))
    return jobs
