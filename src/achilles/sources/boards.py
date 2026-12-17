"""More company career-site systems: Workday, SmartRecruiters, Workable, Personio, Recruitee.

All are public, read-only feeds behind each company's own careers page; no keys needed.
companies.yaml entries:
  {name: BNY, ats: workday, url: "https://bnymellon.wd1.myworkdayjobs.com/en-US/BNY"}
  {name: Celonis, ats: personio, slug: celonis}     (likewise smartrecruiters / workable / recruitee)
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import httpx

from achilles.models import Job
from achilles.sources import from_iso, guess_country, html_to_text

# ---------------------------------------------------------------- Workday ----

WORKDAY_SEARCHES = ["machine learning", "data scientist", "artificial intelligence", "NLP", "AI engineer"]
_LOCALE = re.compile(r"^[a-z]{2}-[A-Z]{2}$")


def workday_parts(url: str) -> tuple[str, str, str]:
    """https://bnymellon.wd1.myworkdayjobs.com/en-US/BNY -> (host, tenant, site)."""
    u = urlparse(url if "://" in url else f"https://{url}")
    host = u.netloc
    segments = [s for s in u.path.split("/") if s and not _LOCALE.match(s)]
    if not segments:
        raise ValueError(f"Workday URL needs the site name after the host: {url}")
    if "myworkdaysite.com" in host and segments[0] == "recruiting":  # wd5.myworkdaysite.com/recruiting/<tenant>/<site>
        return host, segments[1], segments[2]
    return host, host.split(".")[0], segments[-1]


def workday_posted(text: str | None, now: datetime | None = None) -> datetime | None:
    """'Posted Today' / 'Posted Yesterday' / 'Posted 3 Days Ago' / 'Posted 30+ Days Ago'."""
    if not text:
        return None
    now = now or datetime.now(timezone.utc)
    t = text.lower()
    if "today" in t:
        return now
    if "yesterday" in t:
        return now - timedelta(days=1)
    m = re.search(r"(\d+)\+?\s*day", t)
    return now - timedelta(days=int(m.group(1))) if m else None


def parse_workday_list(payload: dict) -> list[dict]:
    return payload.get("jobPostings") or []


def parse_workday_detail(detail: dict, company: str, host: str, site: str, listing: dict) -> Job:
    info = detail.get("jobPostingInfo") or {}
    locs = [info.get("location") or listing.get("locationsText") or ""] + list(info.get("additionalLocations") or [])
    loc = " / ".join(x for x in locs if x)
    country = guess_country(loc) or guess_country((info.get("country") or {}).get("descriptor", ""))
    return Job(
        source=f"workday:{host.split('.')[0]}", external_id=info.get("jobReqId") or listing["externalPath"],
        company=company, title=info.get("title") or listing.get("title") or "", location=loc, country=country,
        url=info.get("externalUrl") or f"https://{host}/{site}{listing['externalPath']}",
        description=html_to_text(info.get("jobDescription")),
        remote="remote" in (info.get("remoteType") or loc).lower(),
        posted_at=from_iso(info.get("startDate")) or workday_posted(listing.get("postedOn")),
    )


def fetch_workday(client: httpx.Client, company: dict, *, title_ok=lambda t: True, location_ok=lambda l: True,
                  searches: list[str] = WORKDAY_SEARCHES, max_pages: int = 3) -> list[Job]:
    host, tenant, site = workday_parts(company["url"])
    base = f"https://{host}/wday/cxs/{tenant}/{site}"
    seen: dict[str, dict] = {}
    for text in searches:
        for page in range(max_pages):
            resp = client.post(f"{base}/jobs", json={"appliedFacets": {}, "limit": 20,
                                                     "offset": page * 20, "searchText": text})
            resp.raise_for_status()
            batch = parse_workday_list(resp.json())
            for item in batch:
                if (item.get("externalPath") and title_ok(item.get("title", ""))
                        and location_ok(item.get("locationsText", ""))):
                    seen.setdefault(item["externalPath"], item)
            if len(batch) < 20:
                break
    jobs = []
    for path, listing in seen.items():  # details only for relevant titles and places
        resp = client.get(f"{base}{path}")
        if resp.status_code == 200:
            jobs.append(parse_workday_detail(resp.json(), company["name"], host, site, listing))
    return jobs


# --------------------------------------------------------- SmartRecruiters ----

def parse_smartrecruiters(payload: dict, company: str, slug: str) -> list[Job]:
    jobs = []
    for item in payload.get("content", []):
        loc = item.get("location") or {}
        text = loc.get("fullLocation") or ", ".join(x for x in (loc.get("city"), loc.get("country")) if x)
        cc = (loc.get("country") or "").lower()
        jobs.append(Job(
            source=f"smartrecruiters:{slug}", external_id=str(item["id"]), company=company,
            title=item.get("name") or "", location=text,
            country={"gb": "gb", "uk": "gb", "nl": "nl", "de": "de"}.get(cc) or guess_country(text),
            url=f"https://jobs.smartrecruiters.com/{slug}/{item['id']}",
            remote=bool(loc.get("remote")), posted_at=from_iso(item.get("releasedDate")),
        ))
    return jobs


def fetch_smartrecruiters(client: httpx.Client, company: dict, max_pages: int = 5) -> list[Job]:
    slug, jobs = company["slug"], []
    for page in range(max_pages):
        resp = client.get(f"https://api.smartrecruiters.com/v1/companies/{slug}/postings",
                          params={"limit": 100, "offset": page * 100})
        resp.raise_for_status()
        batch = parse_smartrecruiters(resp.json(), company["name"], slug)
        jobs.extend(batch)
        if len(batch) < 100:
            break
    return jobs


# ---------------------------------------------------------------- Workable ----

def parse_workable(payload: dict, company: str, slug: str) -> list[Job]:
    jobs = []
    for item in payload.get("jobs", []):
        locs = item.get("locations") or [{"city": item.get("city"), "country": item.get("country")}]
        loc = " / ".join(", ".join(x for x in (l.get("city"), l.get("country")) if x) for l in locs)
        jobs.append(Job(
            source=f"workable:{slug}", external_id=item.get("shortcode") or item.get("code") or item["url"],
            company=company, title=item.get("title") or "", location=loc, country=guess_country(loc),
            url=item.get("url") or f"https://apply.workable.com/{slug}/j/{item.get('shortcode')}/",
            remote=bool(item.get("telecommuting")),
            posted_at=from_iso(item.get("published_on") or item.get("created_at")),
        ))
    return jobs


def fetch_workable(client: httpx.Client, company: dict) -> list[Job]:
    resp = client.get(f"https://apply.workable.com/api/v1/widget/accounts/{company['slug']}")
    resp.raise_for_status()
    return parse_workable(resp.json(), company["name"], company["slug"])


# ---------------------------------------------------------------- Personio ----

def parse_personio(xml_text: str, company: str, slug: str) -> list[Job]:
    root = ET.fromstring(xml_text)
    jobs = []
    for pos in root.iter("position"):
        get = lambda tag: (pos.findtext(tag) or "").strip()  # noqa: E731
        offices = [get("office")] + [(o.text or "").strip() for o in pos.findall("additionalOffices/office")]
        loc = " / ".join(x for x in offices if x)
        desc = " ".join(html_to_text(d.findtext("value")) for d in pos.findall("jobDescriptions/jobDescription"))
        jobs.append(Job(
            source=f"personio:{slug}", external_id=get("id"), company=company, title=get("name"),
            location=loc, country=guess_country(loc), url=f"https://{slug}.jobs.personio.de/job/{get('id')}",
            description=desc, remote="remote" in loc.lower(), posted_at=from_iso(get("createdAt")),
        ))
    return jobs


def fetch_personio(client: httpx.Client, company: dict) -> list[Job]:
    slug = company["slug"]
    resp = client.get(f"https://{slug}.jobs.personio.de/xml", params={"language": "en"})
    if resp.status_code >= 400:  # some boards have no English feed
        resp = client.get(f"https://{slug}.jobs.personio.de/xml")
    resp.raise_for_status()
    return parse_personio(resp.text, company["name"], slug)


# --------------------------------------------------------------- Recruitee ----

def parse_recruitee(payload: dict, company: str, slug: str) -> list[Job]:
    jobs = []
    for item in payload.get("offers", []):
        loc = item.get("location") or ", ".join(x for x in (item.get("city"), item.get("country")) if x)
        published = (item.get("published_at") or "").replace(" UTC", "+00:00").replace(" ", "T", 1)
        jobs.append(Job(
            source=f"recruitee:{slug}", external_id=str(item["id"]), company=company,
            title=item.get("title") or "", location=loc,
            country=(item.get("country_code") or "").lower().replace("uk", "gb") or guess_country(loc),
            url=item.get("careers_url") or "",
            description=html_to_text((item.get("description") or "") + " " + (item.get("requirements") or "")),
            remote=bool(item.get("remote")), posted_at=from_iso(published),
        ))
    return jobs


def fetch_recruitee(client: httpx.Client, company: dict) -> list[Job]:
    resp = client.get(f"https://{company['slug']}.recruitee.com/api/offers/")
    resp.raise_for_status()
    return parse_recruitee(resp.json(), company["name"], company["slug"])


FETCHERS = {"smartrecruiters": fetch_smartrecruiters, "workable": fetch_workable,
            "personio": fetch_personio, "recruitee": fetch_recruitee}
