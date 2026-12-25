"""Job cards: one cheap Haiku call per new job turns the advert into a structured card.

The card holds what the advert says (skills, salary, work mode and office days, sponsorship and
relocation, language and clearance, contract, people management, experience asked, closing date,
agency or direct, selection stages, benefits, tech stack, culture signals and red flags) and how
well it fits the candidate (requirements judged against her evidence bank, reasons for and against).

It runs only on new jobs that passed the free filters, in the morning run, as one Message Batch
(half price) with the instructions and evidence bank prompt-cached. Code then checks the card:
- quotes for work mode, sponsorship, culture and red flags must be in the advert, or they're dropped;
- salary numbers must appear in the advert, or the salary is blanked;
- requirements, blockers, score and verdict go through the same checks as the CL matcher;
- fully remote jobs are set aside (status 'filtered_remote'), never deleted.
Jobs with no usable description (most job-alert emails) are marked 'Unscored'.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Literal

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from achilles import memory
from achilles.match import Advert, Blocker, Match, MatchDraft, Requirement, check
from achilles.profile.models import Profile
from achilles.profile.sources import contains

log = logging.getLogger(__name__)
MIN_DESCRIPTION = 300   # characters; below this there is nothing to judge
SYNC_MAX = 3            # this few jobs aren't worth a batch
NUMBER = re.compile(r"\d[\d,.]*")

SCHEMA = """
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS card JSONB;
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS verdict TEXT;
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS carded_at TIMESTAMPTZ;
CREATE TABLE IF NOT EXISTS card_batches (
    batch_id     TEXT PRIMARY KEY,
    fingerprints TEXT[] NOT NULL,
    status       TEXT NOT NULL DEFAULT 'submitted',   -- submitted | collected
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    collected_at TIMESTAMPTZ
);
"""


class Reason(BaseModel):
    text: str = Field(description="One short sentence")
    fact_ids: list[str] = Field(default_factory=list, description="Facts behind it, if about her experience")


class JobCard(BaseModel):
    industry: str = Field(description="Industry or domain in 1-3 words, e.g. 'fintech', 'insurance', 'healthtech'")
    work_mode: Literal["onsite", "hybrid", "remote", "unclear"] = Field(
        description="remote only if the job is fully remote; any office time is hybrid")
    work_mode_quote: str = Field("", description="Verbatim advert words about where the work happens")
    office_days: str = Field("", description="e.g. '3 days a week in London', if stated")
    salary: str = Field("", description="Salary or range exactly as stated, else empty")
    sponsorship: Literal["offered", "not_offered", "not_stated"] = "not_stated"
    sponsorship_quote: str = Field("", description="Verbatim words about visas or right to work")
    relocation: str = Field("", description="Relocation support as stated, else empty")
    language: str = Field("", description="Required language other than English, e.g. 'fluent German', else empty")
    clearance: str = Field("", description="Security clearance required, e.g. 'SC', else empty")
    contract: Literal["permanent", "fixed_term", "contract", "unclear"] = "unclear"
    people_manager: Literal["individual_contributor", "people_manager", "unclear"] = "unclear"
    team_size: str = Field("", description="People to manage or team size, if stated")
    years_experience: str = Field("", description="Experience asked, e.g. '7+ years', if stated")
    closing_date: str = Field("", description="Application deadline as stated, else empty")
    agency: bool = Field(False, description="True if a recruitment agency posted it for an unnamed client")
    selection_stages: str = Field("", description="Interview or selection stages if stated, else empty")
    benefits: list[str] = Field(default_factory=list, description="Benefits as stated, short items")
    tech_stack: list[str] = Field(default_factory=list, description="Tools and technologies named")
    culture_signals: list[str] = Field(default_factory=list,
                                       description="Verbatim phrases about team, mentoring, learning, flexibility")
    red_flags: list[str] = Field(default_factory=list,
                                 description="Verbatim phrases suggesting pressure or overload, e.g. 'fast-paced', "
                                             "'wear many hats', 'rockstar', 'work hard play hard'")
    requirements: list[Requirement] = Field(description="Every distinct requirement, at most 12, judged against her facts")
    blockers: list[Blocker] = Field(default_factory=list)
    cv_version: str = Field(description="Best CV version for this job, from the list")
    good_match: list[Reason] = Field(default_factory=list, description="2-3 reasons this suits her, citing facts")
    bad_match: list[Reason] = Field(default_factory=list, description="1-3 reasons it may not, honestly")


SYSTEM = """You turn one job advert into a structured card for a job seeker, and judge how well it fits her.

Rules:
- Extract only what the advert says. Leave a field empty when the advert doesn't say it. Never guess.
- Quote the advert word for word wherever a field asks for a quote or verbatim phrases.
- work_mode is "remote" only for fully remote jobs; any office attendance is "hybrid".
- Judge requirements only against her facts below. "strong" needs a cited fact. Be honest about gaps.
- A blocker is only a hard stop the advert states (no sponsorship, clearance, a required language).
  She needs visa sponsorship for the UK and the Netherlands, not for Germany.
- Culture signals and red flags must be the advert's own words; add no judgement.

CV versions:
{cvs}

Her evidence bank:
{evidence}
"""


def system_prompt(profile: Profile, lessons: str = "") -> str:
    cvs = "\n".join(f"- {c.name}: {', '.join(c.role_families)}" for c in profile.cv_versions)
    text = SYSTEM.format(cvs=cvs, evidence=profile.evidence_text())
    return f"{text}\n{lessons}" if lessons else text


def user_prompt(job: dict) -> str:
    return (f"Job: {job['title']} | {job['company']} | {job['location'] or ''}\n"
            f"Advert:\n<<<\n{job['description'][:20000]}\n>>>")


# ---- checking a card ------------------------------------------------------------

def check_card(card: JobCard, job: dict, profile: Profile) -> tuple[JobCard, Match, str]:
    """Validate the card against the advert and compute the verdict. Returns (card, match, status)."""
    text = job["description"]
    known = {f.id for f in profile.live_facts()}
    upd: dict = {}
    if card.work_mode_quote and not contains(text, card.work_mode_quote):
        upd.update(work_mode="unclear", work_mode_quote="")
    if card.sponsorship_quote and not contains(text, card.sponsorship_quote):
        upd.update(sponsorship="not_stated", sponsorship_quote="")
    if card.salary and not all(contains(text, n) for n in NUMBER.findall(card.salary)):
        upd["salary"] = ""
    upd["culture_signals"] = [q for q in card.culture_signals if contains(text, q)]
    upd["red_flags"] = [q for q in card.red_flags if contains(text, q)]
    upd["good_match"] = [r.model_copy(update={"fact_ids": [i for i in r.fact_ids if i in known]})
                         for r in card.good_match]
    upd["bad_match"] = [r.model_copy(update={"fact_ids": [i for i in r.fact_ids if i in known]})
                        for r in card.bad_match]
    card = card.model_copy(update=upd)

    draft = MatchDraft(title=job["title"], company=job["company"], location=job["location"] or "",
                       requirements=card.requirements, blockers=card.blockers, sponsorship=card.sponsorship,
                       salary=card.salary, interview_process=card.selection_stages, cv_version=card.cv_version)
    advert = Advert(text=text, title=job["title"], company=job["company"])
    m = check(draft, profile, advert)
    card = card.model_copy(update={"requirements": m.draft.requirements, "blockers": m.draft.blockers,
                                   "cv_version": m.draft.cv_version})
    status = "filtered_remote" if card.work_mode == "remote" else "new"
    return card, m, status


def save_card(conn: psycopg.Connection, job: dict, card: JobCard, m: Match, status: str) -> None:
    payload = {"description_available": True, "card": json.loads(card.model_dump_json()),
               "match": json.loads(m.model_dump_json(exclude={"draft"}))}
    with conn.cursor() as cur:
        cur.execute("""UPDATE jobs SET card = %s, verdict = %s, score = %s, score_reason = %s, status = %s,
                       carded_at = now() WHERE fingerprint = %s""",
                    (json.dumps(payload), m.verdict, m.score, m.summary(), status, job["fingerprint"]))
    memory.log_event(conn, "main", "main.job_carded", job["fingerprint"],
                     {"verdict": m.verdict, "score": m.score, "work_mode": card.work_mode, "status": status,
                      "title": job["title"], "company": job["company"], "industry": card.industry})


def mark_unscored(conn: psycopg.Connection, fingerprints: list[str]) -> None:
    if not fingerprints:
        return
    with conn.cursor() as cur:
        cur.execute("""UPDATE jobs SET card = '{"description_available": false}', verdict = 'Unscored',
                       carded_at = now() WHERE fingerprint = ANY(%s)""", (fingerprints,))


# ---- choosing and preparing jobs --------------------------------------------------

def jobs_to_card(conn: psycopg.Connection, days: int = 3, limit: int = 300) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""SELECT fingerprint, source, external_id, company, title, location, url,
                              COALESCE(description, '') AS description
                       FROM jobs j
                       WHERE card IS NULL AND status = 'new' AND first_seen_at > now() - make_interval(days => %s)
                         AND NOT EXISTS (SELECT 1 FROM card_batches b
                                         WHERE b.status = 'submitted' AND j.fingerprint = ANY(b.fingerprints))
                       ORDER BY first_seen_at DESC LIMIT %s""", (days, limit))
        return cur.fetchall()


def enrich_reed(conn: psycopg.Connection, jobs: list[dict], client, api_key: str | None) -> None:
    """Reed search results carry a snippet; fetch the full advert (one free call per job)."""
    if not api_key or client is None:
        return
    from achilles.sources import reed

    for job in jobs:
        if job["source"] == "reed" and len(job["description"]) < 1500:
            try:
                full = reed.fetch_details(client, api_key, job["external_id"])
            except Exception as exc:  # noqa: BLE001
                log.warning("reed details %s: %s", job["external_id"], exc)
                continue
            if len(full) > len(job["description"]):
                job["description"] = full
                with conn.cursor() as cur:
                    cur.execute("UPDATE jobs SET description = %s WHERE fingerprint = %s", (full, job["fingerprint"]))


# ---- running ------------------------------------------------------------------------

def _apply(conn, profile: Profile, job: dict, card: JobCard) -> str:
    card, m, status = check_card(card, job, profile)
    save_card(conn, job, card, m, status)
    return status


def card_jobs(conn: psycopg.Connection, llm, profile: Profile, *, mode: str = "batch", wait_minutes: float = 20,
              days: int = 3, http=None, reed_key: str | None = None, poll_seconds: int = 30) -> dict:
    """Card every new job that passed the filters. Returns stats for the run log."""
    stats = {"carded": 0, "unscored": 0, "remote_set_aside": 0, "pending": 0, "failed": 0, "cost_usd": 0.0}
    _merge(stats, collect_pending(conn, llm, profile))
    jobs = jobs_to_card(conn, days=days)
    enrich_reed(conn, jobs, http, reed_key)
    describable = [j for j in jobs if len(j["description"]) >= MIN_DESCRIPTION]
    mark_unscored(conn, [j["fingerprint"] for j in jobs if len(j["description"]) < MIN_DESCRIPTION])
    stats["unscored"] += len(jobs) - len(describable)
    conn.commit()
    if not describable:
        return stats

    system = system_prompt(profile, memory.prompt_block(conn, "main"))
    if mode == "sync" or len(describable) <= SYNC_MAX:
        total = None
        for job in describable:
            try:
                card, usage = llm.structured(system=system, prompt=user_prompt(job), schema=JobCard,
                                             role="fast", max_tokens=3000, cache_system=True)
            except Exception as exc:  # noqa: BLE001 - one bad job must not stop the rest
                log.warning("card %s: %s", job["fingerprint"], exc)
                stats["failed"] += 1
                continue
            total = usage if total is None else total + usage
            stats["carded"] += 1
            stats["remote_set_aside"] += _apply(conn, profile, job, card) == "filtered_remote"
            conn.commit()
        if total:
            stats["cost_usd"] += total.cost_usd
            memory.log_event(conn, "system", "system.llm_call", None, {"task": "cards", **total.as_dict()})
        return stats

    requests = [(j["fingerprint"], llm.params(system=system, prompt=user_prompt(j), schema=JobCard, role="fast",
                                              max_tokens=3000, cache_system=True)) for j in describable]
    batch_id = llm.submit_batch(requests)
    with conn.cursor() as cur:
        cur.execute("INSERT INTO card_batches (batch_id, fingerprints) VALUES (%s, %s)",
                    (batch_id, [j["fingerprint"] for j in describable]))
    conn.commit()
    log.info("submitted card batch %s with %d jobs", batch_id, len(describable))
    deadline = time.monotonic() + wait_minutes * 60
    while time.monotonic() < deadline and not llm.batch_ended(batch_id):
        time.sleep(poll_seconds)
    _merge(stats, collect_pending(conn, llm, profile))
    return stats


def collect_pending(conn: psycopg.Connection, llm, profile: Profile) -> dict:
    """Apply results of any finished batches; leave unfinished ones for later."""
    stats = {"carded": 0, "remote_set_aside": 0, "pending": 0, "failed": 0, "cost_usd": 0.0}
    with conn.cursor() as cur:
        cur.execute("SELECT batch_id, fingerprints FROM card_batches WHERE status = 'submitted' ORDER BY created_at")
        pending = cur.fetchall()
    for batch_id, fingerprints in pending:
        if not llm.batch_ended(batch_id):
            stats["pending"] += len(fingerprints)
            continue
        results = llm.batch_results(batch_id, JobCard)
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT fingerprint, company, title, location, COALESCE(description, '') AS description "
                        "FROM jobs WHERE fingerprint = ANY(%s)", (fingerprints,))
            jobs = {r["fingerprint"]: r for r in cur.fetchall()}
        total = None
        for fp, (card, usage, err) in results.items():
            if usage:
                total = usage if total is None else total + usage
            if card is None or fp not in jobs:
                log.warning("card %s: %s", fp, err or "job missing")
                stats["failed"] += 1
                continue
            stats["carded"] += 1
            stats["remote_set_aside"] += _apply(conn, profile, jobs[fp], card) == "filtered_remote"
        with conn.cursor() as cur:
            cur.execute("UPDATE card_batches SET status = 'collected', collected_at = now() WHERE batch_id = %s",
                        (batch_id,))
        if total:
            stats["cost_usd"] += total.cost_usd
            memory.log_event(conn, "system", "system.llm_call", batch_id, {"task": "cards", **total.as_dict()})
        conn.commit()
    return stats


def _merge(into: dict, other: dict) -> None:
    for k, v in other.items():
        into[k] = into.get(k, 0) + v if k != "pending" else v  # "pending" is a snapshot, not a sum


# ---- reading cards ----------------------------------------------------------------------

def daily(conn: psycopg.Connection, n: int = 10, days: int = 7) -> list[dict]:
    """The best new matches: Apply first, then Apply (stretch), by score."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""SELECT fingerprint, company, title, location, url, sponsor_status, first_seen_at,
                              score, verdict, card, source
                       FROM jobs WHERE status = 'new' AND verdict IN ('Apply', 'Apply (stretch)')
                         AND carded_at > now() - make_interval(days => %s)
                       ORDER BY (verdict = 'Apply') DESC, score DESC, first_seen_at DESC LIMIT %s""", (days, n))
        return cur.fetchall()


def unscored(conn: psycopg.Connection, days: int = 7, limit: int = 50) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""SELECT fingerprint, company, title, location, url, source, first_seen_at FROM jobs
                       WHERE status = 'new' AND verdict = 'Unscored' AND carded_at > now() - make_interval(days => %s)
                       ORDER BY first_seen_at DESC LIMIT %s""", (days, limit))
        return cur.fetchall()


def by_status(conn: psycopg.Connection, status: str, limit: int = 100) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""SELECT fingerprint, company, title, location, url, verdict, score, last_seen_at
                       FROM jobs WHERE status = %s ORDER BY last_seen_at DESC LIMIT %s""", (status, limit))
        return cur.fetchall()


def set_status(conn: psycopg.Connection, fingerprint: str, status: str, note: str = "") -> None:
    """Her decisions (applied, not interested) are the main signal for Main's weekly lessons."""
    with conn.cursor() as cur:
        cur.execute("SELECT company, title, verdict, score, card->'card'->>'industry' FROM jobs WHERE fingerprint = %s",
                    (fingerprint,))
        row = cur.fetchone()
        cur.execute("UPDATE jobs SET status = %s WHERE fingerprint = %s", (status, fingerprint))
    company, title, verdict, score, industry = row or (None, None, None, None, None)
    memory.log_event(conn, "main", f"main.job_{status}", fingerprint,
                     {"company": company, "title": title, "verdict": verdict, "score": score,
                      "industry": industry, "note": note})
