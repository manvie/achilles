"""Cheap, deterministic filters that run before any LLM sees a job."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from achilles.config import SearchConfig
from achilles.models import Job, norm, norm_company


BOARD_SOURCES = {"greenhouse", "lever", "lever_eu", "ashby", "workday", "smartrecruiters",
                 "workable", "personio", "recruitee"}


def title_ok_text(title: str, cfg: SearchConfig) -> bool:
    t = title or ""
    return any(p.search(t) for p in cfg.title_include) and not any(p.search(t) for p in cfg.title_exclude)


def title_ok(job: Job, cfg: SearchConfig) -> bool:
    if job.source == "linkedin_post":  # a post's "title" is the author's headline; look at the snippet too
        text = f"{job.title} {job.description}"
        return any(p.search(text) for p in cfg.title_include)
    return title_ok_text(job.title, cfg)


def location_text_ok(text: str, cfg: SearchConfig) -> bool:
    """For a bare location string from a listing page. Unclear cases ("2 Locations", blank) pass,
    so the full posting can decide."""
    t = text or ""
    if not t.strip() or re.search(r"\d+\s+locations|remote", t, re.I):
        return True
    return any(p.search(t) for pats in cfg.location_patterns.values() for p in pats)


def location_ok(job: Job, cfg: SearchConfig) -> bool:
    if job.country and job.country in cfg.locations:
        return True
    return any(p.search(job.location or "") for pats in cfg.location_patterns.values() for p in pats)


def fresh(job: Job, cfg: SearchConfig, now: datetime | None = None) -> bool:
    if job.posted_at is None:
        return True
    now = now or datetime.now(timezone.utc)
    return now - job.posted_at <= timedelta(days=cfg.max_age_days)


def keep(job: Job, cfg: SearchConfig) -> tuple[bool, str]:
    if not title_ok(job, cfg):
        return False, "title"
    if not location_ok(job, cfg):
        return False, "location"
    if not fresh(job, cfg):
        return False, "stale"
    return True, "kept"


def dedupe(jobs: list[Job]) -> list[Job]:
    """Keep one job per fingerprint, preferring the company's own board (fullest description)."""
    rank = lambda j: (j.source.split(":")[0] in BOARD_SOURCES,  # noqa: E731
                      j.visa_advertised, len(j.description))
    best: dict[str, Job] = {}
    for job in jobs:
        fp = job.fingerprint
        if fp not in best or rank(job) > rank(best[fp]):
            best[fp] = job

    # Second pass: boards spell companies differently ("Monzo" vs "Monzo Bank Ltd"). Same title and
    # city, and one company name is a word-prefix of the other -> same role.
    groups: dict[tuple[str, str], list[Job]] = {}
    for job in best.values():
        city = norm(job.location).split(" ")[0] if job.location else ""
        groups.setdefault((norm(job.title), city), []).append(job)
    out: list[Job] = []
    for group in groups.values():
        kept: list[Job] = []
        for job in sorted(group, key=rank, reverse=True):
            c = norm_company(job.company)
            if not any(_same_company(c, norm_company(k.company)) for k in kept):
                kept.append(job)
        out.extend(kept)
    return out


def _same_company(a: str, b: str) -> bool:
    if not a or not b:
        return False
    short, long_ = sorted((a, b), key=len)
    return short == long_ or (len(short) >= 4 and long_.startswith(short + " "))
