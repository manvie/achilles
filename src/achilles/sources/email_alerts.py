"""Job-alert emails (LinkedIn, Indeed, Glassdoor, Welcome to the Jungle, eFinancialCareers) read
from Gmail over IMAP with an app password. Read-only: messages are fetched with BODY.PEEK so they
stay unread, and nothing is moved or deleted.

The parser is deliberately generic: find links that match a sender's job-link pattern, take the
link text as the title, and read company/location from the text right around it.
"""

from __future__ import annotations

import email
import imaplib
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import unquote

import yaml
from bs4 import BeautifulSoup

from achilles.config import CONFIG_DIR
from achilles.models import Job
from achilles.sources import guess_country

_SEP = re.compile(r"\s+[·•|–-]\s+")
_NOISE = re.compile(r"^(apply|view job|easy apply|new|actively recruiting|promoted|\d+ (applicants|connections?).*|"
                    r"be an early applicant|see more jobs|.*ago)$", re.I)


def load_alert_config(path=None) -> dict:
    return yaml.safe_load(((path or CONFIG_DIR / "alerts.yaml")).read_text())


def _context_lines(anchor, title: str) -> list[str]:
    """Text lines that follow the title inside the smallest container holding more than the title."""
    node = anchor
    for _ in range(6):
        if node.parent is None:
            break
        node = node.parent
        if len(node.get_text(" ", strip=True)) > len(title) + 2:
            break
    lines = [l.strip() for l in node.get_text("\n").split("\n") if l.strip()]
    if title in lines:
        lines = lines[lines.index(title) + 1:]
    return [l for l in lines if not _NOISE.match(l)][:4]


def parse_alert_html(html: str, sender: str, spec: dict, received: datetime | None = None) -> list[Job]:
    soup = BeautifulSoup(html, "html.parser")
    pattern = re.compile(spec["link"])
    found: dict[str, tuple[str, object]] = {}
    for a in soup.find_all("a", href=True):
        m = pattern.search(a["href"]) or pattern.search(unquote(unquote(a["href"])))
        if not m:
            continue
        text = a.get_text(" ", strip=True)
        job_id = m.group(1)
        if text and len(text) > len(found.get(job_id, ("", None))[0]):
            found[job_id] = (text, a)
    jobs = []
    for job_id, (title, anchor) in found.items():
        lines = _context_lines(anchor, title)
        company, location = "", ""
        joined = next((l for l in lines if _SEP.search(l)), None)
        if joined:
            company, location = (_SEP.split(joined, maxsplit=1) + [""])[:2]
        elif lines:
            company = lines[0]
            location = lines[1] if len(lines) > 1 else ""
        jobs.append(Job(
            source=f"email:{sender}", external_id=job_id, company=company.strip(), title=title[:200],
            location=location.strip(), country=guess_country(location),
            url=spec["url"].format(id=job_id), posted_at=received,
        ))
    return jobs


def _html_part(msg) -> str:
    for part in msg.walk() if msg.is_multipart() else [msg]:
        if part.get_content_type() == "text/html":
            return part.get_payload(decode=True).decode(part.get_content_charset() or "utf-8", errors="replace")
    return ""


def fetch(user: str, app_password: str, cfg: dict | None = None) -> list[Job]:
    cfg = cfg or load_alert_config()
    jobs: list[Job] = []
    imap = imaplib.IMAP4_SSL("imap.gmail.com")
    try:
        imap.login(user, app_password)
        imap.select('"[Gmail]/All Mail"', readonly=True)
        for sender, spec in cfg["senders"].items():
            query = f'newer_than:{cfg.get("lookback_days", 2)}d from:({" OR ".join(spec["from"])})'
            status, data = imap.search(None, "X-GM-RAW", f'"{query}"')
            if status != "OK":
                continue
            for num in data[0].split()[:50]:
                status, parts = imap.fetch(num, "(BODY.PEEK[])")
                if status != "OK" or not parts or not isinstance(parts[0], tuple):
                    continue
                msg = email.message_from_bytes(parts[0][1])
                try:
                    received = parsedate_to_datetime(msg["Date"]).astimezone(timezone.utc)
                except (TypeError, ValueError):
                    received = datetime.now(timezone.utc)
                jobs.extend(parse_alert_html(_html_part(msg), sender, spec, received))
    finally:
        try:
            imap.logout()
        except Exception:
            pass
    return jobs
