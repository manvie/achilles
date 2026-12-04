"""Visa-sponsor checks against official registers.

UK: Home Office Register of Licensed Sponsors (CSV, updated every working day).
NL: IND Public Register of recognised sponsors for highly skilled migrants (HTML, updated monthly).
DE: no employer licence needed for the EU Blue Card, so status is "not_required".

Licences are held under legal names ("Monzo Bank Ltd"), not trading names ("Monzo"), so we
normalise both sides and fall back to fuzzy matching within the same first word.
"""

from __future__ import annotations

import csv
import io
import logging

import httpx
from bs4 import BeautifulSoup
from rapidfuzz import fuzz

from achilles.models import Job, norm_company

log = logging.getLogger(__name__)

UK_CONTENT_API = "https://www.gov.uk/api/content/government/publications/register-of-licensed-sponsors-workers"
NL_REGISTER = ("https://ind.nl/en/public-register-recognised-sponsors/"
               "public-register-regular-labour-and-highly-skilled-migrants")


class Register:
    def __init__(self, names: list[str], name: str):
        self.name = name
        self.exact: dict[str, str] = {}
        self.by_first: dict[str, list[str]] = {}
        for raw in names:
            key = norm_company(raw)
            if not key:
                continue
            self.exact.setdefault(key, raw)
            self.by_first.setdefault(key.split(" ")[0], []).append(key)

    def __len__(self) -> int:
        return len(self.exact)

    def match(self, company: str, threshold: int = 90) -> str | None:
        key = norm_company(company)
        if not key:
            return None
        if key in self.exact:
            return self.exact[key]
        best, best_score = None, 0
        for cand in self.by_first.get(key.split(" ")[0], []):
            # partial match lets "monzo" hit "monzo bank"; require the shorter side to be meaningful
            score = fuzz.ratio(key, cand)
            if len(key) >= 4 and (cand.startswith(key + " ") or key.startswith(cand + " ")):
                score = max(score, 95)
            if score > best_score:
                best, best_score = cand, score
        return self.exact[best] if best and best_score >= threshold else None


def parse_uk_csv(text: str) -> list[str]:
    reader = csv.DictReader(io.StringIO(text))
    col = next((c for c in reader.fieldnames or [] if "organisation" in c.lower()), None)
    return [row[col] for row in reader if col and row.get(col)]


def parse_nl_html(html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    names = []
    for row in soup.select("table tr"):
        cell = row.find("td")
        if cell and cell.get_text(strip=True):
            names.append(cell.get_text(" ", strip=True))
    return names


def load_uk(client: httpx.Client) -> Register | None:
    try:
        meta = client.get(UK_CONTENT_API).json()
        urls = [a.get("url", "") for a in (meta.get("details") or {}).get("attachments", [])]
        csv_url = next(u for u in urls if u.lower().endswith(".csv"))
        resp = client.get(csv_url)
        resp.raise_for_status()
        reg = Register(parse_uk_csv(resp.content.decode("utf-8-sig", errors="replace")), "uk")
        log.info("UK sponsor register: %d organisations", len(reg))
        return reg if len(reg) else None
    except Exception as exc:  # register unavailable -> statuses stay "unknown", never "not_listed"
        log.warning("UK register unavailable: %s", exc)
        return None


def load_nl(client: httpx.Client) -> Register | None:
    try:
        resp = client.get(NL_REGISTER)
        resp.raise_for_status()
        reg = Register(parse_nl_html(resp.text), "nl")
        log.info("NL sponsor register: %d organisations", len(reg))
        return reg if len(reg) > 100 else None  # a tiny result means the page layout changed
    except Exception as exc:
        log.warning("NL register unavailable: %s", exc)
        return None


def classify(job: Job, registers: dict[str, Register | None]) -> Job:
    status, match = "unknown", None
    if job.country == "de":
        status = "not_required"
    elif job.country in registers and registers[job.country] is not None:
        match = registers[job.country].match(job.company)
        status = "listed" if match else "not_listed"
    if status in ("unknown", "not_listed") and job.visa_advertised:
        status = "advertised"
    return job.model_copy(update={"sponsor_status": status, "sponsor_match": match})
