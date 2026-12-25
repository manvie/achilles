"""Job fit: read an advert, judge each requirement against the evidence bank, and decide.

One model call extracts the advert's requirements and judges each one against the candidate's
verified facts. Code then checks the result and makes every decision that can be made by rule:
- each requirement must quote the advert, or it is dropped;
- cited facts must exist, or the citation is removed (and a "strong" rating with no fact falls
  to "partial");
- the score, the verdict and the CV choice are computed, not left to the model.

Verdicts follow the user's format: Apply / Apply (stretch) / Skip, with fit, gaps, blockers
(sponsorship, clearance, location, language), which CV to send and the likely interview format.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Literal

import psycopg
from pydantic import BaseModel, Field

from achilles import memory
from achilles.profile.models import Profile
from achilles.profile.sources import contains

Rating = Literal["strong", "partial", "gap", "unknown"]
RATING_VALUE = {"strong": 1.0, "partial": 0.5, "gap": 0.0, "unknown": 0.25}
APPLY, STRETCH = 70, 50  # score thresholds; starting values, to be tuned against her ratings

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    id          SERIAL PRIMARY KEY,
    advert_sha  TEXT NOT NULL,
    job_fingerprint TEXT,                    -- set when the advert came from the daily run
    advert      JSONB NOT NULL,              -- title, company, url, text
    result      JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS matches_sha ON matches (advert_sha);
"""


class Advert(BaseModel):
    text: str
    url: str | None = None
    title: str | None = None
    company: str | None = None
    job_fingerprint: str | None = None

    @property
    def sha(self) -> str:
        return hashlib.sha256(re.sub(r"\s+", " ", self.text).strip().lower().encode()).hexdigest()


class Requirement(BaseModel):
    text: str = Field(description="The requirement in a few words, e.g. 'Production LLM systems'")
    essential: bool = Field(description="True if the advert says required/must; False if nice-to-have")
    quote: str = Field(description="Verbatim words from the advert stating it, at most 25 words")
    rating: Rating = Field(description="strong: a fact clearly shows it. partial: related or weaker "
                                       "evidence. gap: the facts show nothing like it. unknown: "
                                       "the facts can't tell.")
    fact_ids: list[str] = Field(default_factory=list, description="Ids of the facts that support it")
    note: str = Field("", description="One short sentence: why this rating")


class Blocker(BaseModel):
    kind: Literal["sponsorship", "clearance", "location", "language", "other"]
    quote: str = Field(description="Verbatim advert words that create the blocker")
    note: str = ""


class MatchDraft(BaseModel):
    """What the model returns."""

    title: str
    company: str
    location: str = ""
    seniority: str = Field("", description="e.g. senior, lead, principal, manager, as the advert says")
    requirements: list[Requirement]
    blockers: list[Blocker] = Field(default_factory=list,
                                    description="Only hard stops the advert states outright, e.g. "
                                                "'no visa sponsorship', 'SC clearance required', "
                                                "'fluent German required'. Unclear means no blocker.")
    sponsorship: Literal["offered", "not_offered", "not_stated"] = "not_stated"
    salary: str = Field("", description="As stated, or empty")
    interview_process: str = Field("", description="Stages if the advert states them, else empty")
    cv_version: str = Field(description="Name of the best CV version for this role, from the list")
    why_company: str = Field("", description="What the advert says the team or company does that "
                                             "would interest this candidate, in one sentence")


class Match(BaseModel):
    """The checked result."""

    draft: MatchDraft
    score: int
    verdict: Literal["Apply", "Apply (stretch)", "Skip"]
    strengths: list[Requirement]
    gaps: list[Requirement]
    dropped: int = 0
    cost_usd: float = 0.0

    def summary(self) -> str:
        d = self.draft
        lines = [f"{self.verdict} ({self.score}/100): {d.title}, {d.company}, {d.location}".rstrip(", ")]
        if self.strengths:
            lines.append("Fit: " + "; ".join(r.text for r in self.strengths[:4]))
        if self.gaps:
            lines.append("Gaps: " + "; ".join(r.text for r in self.gaps[:4]))
        lines.append("Blockers: " + ("; ".join(f"{b.kind}: \"{b.quote}\"" for b in d.blockers) or "none stated"))
        lines.append(f"Sponsorship: {d.sponsorship.replace('_', ' ')}")
        lines.append(f"CV: {d.cv_version}")
        lines.append(f"Interview: {d.interview_process or 'not stated in the advert'}")
        return "\n".join(lines)


SYSTEM = """You assess how well a job advert fits one candidate, using only her evidence bank.

Rules:
- List every distinct requirement in the advert, at most 15, essential ones first.
- Rate each against the facts. "strong" needs a fact that clearly shows it; cite it. Do not give
  credit for skills the facts do not show, however likely they seem. Unconfirmed facts count as
  partial at most.
- Quote the advert word for word for each requirement and blocker.
- A blocker is only a hard stop the advert states outright. Missing information is not a blocker.
- The candidate needs visa sponsorship for the UK and the Netherlands (not for Germany).
- Choose the CV version whose role families best fit this job."""


def _prompt(profile: Profile, advert: Advert) -> str:
    cvs = "\n".join(f"- {c.name}: {', '.join(c.role_families)}" for c in profile.cv_versions)
    meta = " | ".join(x for x in [advert.title, advert.company, advert.url] if x)
    return (f"CV versions:\n{cvs}\n\nEvidence bank:\n{profile.evidence_text()}\n\n"
            f"Job advert{f' ({meta})' if meta else ''}:\n<<<\n{advert.text}\n>>>")


def check(draft: MatchDraft, profile: Profile, advert: Advert) -> Match:
    """Validate the model's draft and compute the score and verdict by rule."""
    known = {f.id: f for f in profile.live_facts()}
    reqs, dropped = [], 0
    for r in draft.requirements:
        if not contains(advert.text, r.quote):
            dropped += 1
            continue
        ids = [i for i in r.fact_ids if i in known]
        rating = r.rating
        if rating == "strong" and not ids:
            rating = "partial"  # "strong" needs evidence
        if rating == "strong" and all(known[i].status != "verified" for i in ids):
            rating = "partial"
        reqs.append(r.model_copy(update={"fact_ids": ids, "rating": rating}))
    blockers = [b for b in draft.blockers if contains(advert.text, b.quote)]
    cv_names = [c.name for c in profile.cv_versions]
    cv = draft.cv_version if draft.cv_version in cv_names else (cv_names[0] if cv_names else "")
    draft = draft.model_copy(update={"requirements": reqs, "blockers": blockers, "cv_version": cv})

    def coverage(items):
        return sum(RATING_VALUE[r.rating] for r in items) / len(items) if items else None
    ess, des = coverage([r for r in reqs if r.essential]), coverage([r for r in reqs if not r.essential])
    if ess is None and des is None:
        score = 0
    elif des is None:
        score = round(100 * ess)
    elif ess is None:
        score = round(100 * des)
    else:
        score = round(80 * ess + 20 * des)

    hard_blocker = any(b.kind in ("sponsorship", "clearance", "language") for b in blockers) \
        or draft.sponsorship == "not_offered"
    verdict = "Skip" if hard_blocker or score < STRETCH else ("Apply" if score >= APPLY else "Apply (stretch)")
    strengths = sorted([r for r in reqs if r.rating == "strong"], key=lambda r: not r.essential)
    gaps = sorted([r for r in reqs if r.rating in ("gap", "unknown")], key=lambda r: not r.essential)
    return Match(draft=draft, score=score, verdict=verdict, strengths=strengths, gaps=gaps, dropped=dropped)


def assess(conn: psycopg.Connection, llm, profile: Profile, advert: Advert, role: str = "smart") -> tuple[int, Match]:
    """Assess one advert. Returns (match id, match). The same advert is assessed only once."""
    with conn.cursor() as cur:
        cur.execute("SELECT id, result FROM matches WHERE advert_sha = %s ORDER BY id DESC LIMIT 1", (advert.sha,))
        row = cur.fetchone()
    if row:
        return row[0], Match.model_validate(row[1])

    lessons = memory.prompt_block(conn, "main")
    system = f"{SYSTEM}\n\n{lessons}" if lessons else SYSTEM
    draft, usage = llm.structured(system=system, prompt=_prompt(profile, advert), schema=MatchDraft,
                                  role=role, max_tokens=6000)
    match = check(draft, profile, advert).model_copy(update={"cost_usd": round(usage.cost_usd, 4)})
    memory.log_event(conn, "system", "system.llm_call", advert.sha[:12], {"task": "match", **usage.as_dict()})
    with conn.cursor() as cur:
        cur.execute("INSERT INTO matches (advert_sha, job_fingerprint, advert, result) VALUES (%s,%s,%s,%s) "
                    "RETURNING id", (advert.sha, advert.job_fingerprint, advert.model_dump_json(),
                                     match.model_dump_json()))
        match_id = cur.fetchone()[0]
    memory.log_event(conn, "main", "main.match_made", advert.job_fingerprint or advert.sha[:12],
                     {"match_id": match_id, "verdict": match.verdict, "score": match.score,
                      "title": match.draft.title, "company": match.draft.company})
    return match_id, match


def fetch_advert(url: str) -> Advert:
    """Read a job page's text. Pages built by JavaScript (Workday, some others) come back nearly
    empty; then the caller should ask for the advert text to be pasted instead."""
    import httpx
    from bs4 import BeautifulSoup

    resp = httpx.get(url, follow_redirects=True, timeout=20,
                     headers={"User-Agent": "Mozilla/5.0 (Macintosh) Achilles job assistant"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()
    text = re.sub(r"\n\s*\n+", "\n\n", soup.get_text("\n")).strip()
    if len(text) < 600:
        raise ValueError("The page has almost no readable text (it may load by JavaScript). "
                         "Paste the advert text instead.")
    title = soup.title.get_text(strip=True) if soup.title else None
    return Advert(text=text[:40_000], url=url, title=title)


def advert_from_job(conn: psycopg.Connection, fingerprint: str) -> Advert:
    """An advert from a job the daily run stored."""
    with conn.cursor() as cur:
        cur.execute("SELECT title, company, url, description FROM jobs WHERE fingerprint = %s", (fingerprint,))
        row = cur.fetchone()
    if not row:
        raise ValueError(f"no stored job {fingerprint}")
    title, company, url, description = row
    if not description or len(description) < 300:
        raise ValueError("The stored job has no full description. Open the link and paste the advert.")
    return Advert(text=description, url=url, title=title, company=company, job_fingerprint=fingerprint)


def to_json(match: Match) -> str:
    return json.dumps(json.loads(match.model_dump_json()), indent=2)


def load(conn: psycopg.Connection, match_id: int) -> tuple[Advert, Match]:
    with conn.cursor() as cur:
        cur.execute("SELECT advert, result FROM matches WHERE id = %s", (match_id,))
        row = cur.fetchone()
    if not row:
        raise ValueError(f"no match {match_id}")
    return Advert.model_validate(row[0]), Match.model_validate(row[1])
