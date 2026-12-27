"""The daily discovery pipeline as a LangGraph graph.

    collect -> filter -> dedupe -> sponsor_check -> store

Later stages (LLM scoring against the proof bank, a human-review interrupt, letter drafting)
plug in after `sponsor_check` as further nodes.
"""

from __future__ import annotations

import logging
import operator
from datetime import datetime, timezone
from typing import Annotated, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph

from achilles import filters, sponsors
from achilles.config import SearchConfig, env, load_companies
from achilles.models import Job
from achilles.sources import adzuna, arbeitnow, ats, boards, email_alerts, feeds, reed

log = logging.getLogger(__name__)


class State(TypedDict, total=False):
    started_at: datetime
    jobs: list[Job]
    stats: Annotated[dict, operator.or_]
    errors: Annotated[list, operator.add]
    dry_run: bool


def _client() -> httpx.Client:
    return httpx.Client(timeout=30, follow_redirects=True,
                        headers={"User-Agent": "achilles-job-search/0.1 (personal project)"})


def fetch_company(client: httpx.Client, company: dict, cfg: SearchConfig) -> list[Job]:
    """Dispatch one companies.yaml entry to the right careers-site reader."""
    kind = company["ats"]
    if kind in ats.PARSERS:
        return ats.fetch_board(client, company)
    if kind == "workday":
        return boards.fetch_workday(client, company, title_ok=lambda t: filters.title_ok_text(t, cfg),
                                    location_ok=lambda l: filters.location_text_ok(l, cfg))
    if kind in boards.FETCHERS:
        return boards.FETCHERS[kind](client, company)
    raise ValueError(f"unknown ats '{kind}' for {company.get('name')}")


def collect(state: State) -> State:
    from achilles.scout.overrides import _rows, effective_search, merge_companies
    rows = _rows()  # Scout changes she approved, on top of config/*.yaml
    cfg = effective_search(rows)
    jobs: list[Job] = []
    errors: list[dict] = []
    per_source: dict[str, int] = {}

    def run(name, fn):
        try:
            got = fn()
            jobs.extend(got)
            per_source[name] = len(got)
        except Exception as exc:  # one bad source never sinks the run
            log.warning("source %s failed: %s", name, exc)
            errors.append({"source": name, "error": str(exc)[:300]})

    with _client() as client:
        run("arbeitnow", lambda: arbeitnow.fetch(client))
        if env("ACHILLES_ENABLE_ADZUNA") == "1" and env("ADZUNA_APP_ID") and env("ADZUNA_APP_KEY"):
            run("adzuna", lambda: adzuna.fetch(client, cfg, app_id=env("ADZUNA_APP_ID"),
                                               app_key=env("ADZUNA_APP_KEY"),
                                               max_calls=int(env("ADZUNA_MAX_CALLS", "60"))))
        if env("REED_API_KEY") and "reed" not in set((env("ACHILLES_DISABLE") or "").split(",")):
            run("reed", lambda: reed.fetch(client, cfg, api_key=env("REED_API_KEY"),
                                           max_calls=int(env("REED_MAX_CALLS", "80"))))
        for company in merge_companies(load_companies(), rows):
            key = f"{company['ats']}:{company.get('slug') or company.get('url')}"
            run(key, lambda c=company: fetch_company(client, c, cfg))

        # public feeds (on unless switched off with ACHILLES_DISABLE=bundesagentur,hackernews,...)
        disabled = set((env("ACHILLES_DISABLE") or "").split(","))
        if "bundesagentur" not in disabled:
            run("bundesagentur", lambda: feeds.fetch_bundesagentur(client, cfg))
        if "hackernews" not in disabled:
            run("hackernews", lambda: feeds.fetch_hackernews(client, cfg))
        if env("BRAVE_API_KEY") and "linkedin_posts" not in disabled:
            run("linkedin_posts", lambda: feeds.fetch_linkedin_posts(client, api_key=env("BRAVE_API_KEY")))

    # job-alert emails (LinkedIn, Indeed, Glassdoor, WTTJ, eFinancialCareers)
    if env("GMAIL_USER") and env("GMAIL_APP_PASSWORD") and "email" not in set((env("ACHILLES_DISABLE") or "").split(",")):
        run("email_alerts", lambda: email_alerts.fetch(env("GMAIL_USER"), env("GMAIL_APP_PASSWORD").replace(" ", "")))

    return {"jobs": jobs, "errors": errors,
            "stats": {"collected": len(jobs), "per_source": per_source}}


def filter_jobs(state: State) -> State:
    from achilles.scout.overrides import effective_search
    cfg = effective_search()
    kept, reasons = [], {}
    for job in state["jobs"]:
        ok, why = filters.keep(job, cfg)
        reasons[why] = reasons.get(why, 0) + 1
        if ok:
            kept.append(job)
    return {"jobs": kept, "stats": {"filter": reasons}}


def dedupe(state: State) -> State:
    jobs = filters.dedupe(state["jobs"])
    return {"jobs": jobs, "stats": {"unique": len(jobs)}}


def sponsor_check(state: State) -> State:
    with _client() as client:
        registers = {"gb": sponsors.load_uk(client), "nl": sponsors.load_nl(client)}
    jobs = [sponsors.classify(j, registers) for j in state["jobs"]]
    counts: dict[str, int] = {}
    for j in jobs:
        counts[j.sponsor_status] = counts.get(j.sponsor_status, 0) + 1
    errors = [{"source": f"register:{k}", "error": "unavailable"} for k, v in registers.items() if v is None]
    return {"jobs": jobs, "errors": errors, "stats": {"sponsor": counts}}


def store(state: State) -> State:
    if state.get("dry_run"):
        return {"stats": {"new": None}}
    from achilles import db
    with db.connect() as conn:
        new = db.store(conn, state["jobs"])
        stats = {**state.get("stats", {}), "new": new}
        db.log_run(conn, state["started_at"], stats, state.get("errors", []))
    return {"stats": {"new": new}}


def card(state: State) -> State:
    """One Haiku call per new job (as a half-price batch) turns each advert into a job card with
    skills, salary, work mode, sponsorship, culture signals and a fit verdict. Needs a profile."""
    disabled = set((env("ACHILLES_DISABLE") or "").split(","))
    if state.get("dry_run") or not env("ANTHROPIC_API_KEY") or "cards" in disabled:
        return {}
    from achilles import cards, db
    from achilles.llm import AnthropicLLM
    from achilles.profile import store as profile_store
    try:
        with db.connect() as conn, _client() as http:
            profile = profile_store.load_profile(conn)
            if profile is None:
                return {"errors": ["cards: no profile loaded; skipped"]}
            stats = cards.card_jobs(conn, AnthropicLLM(), profile, mode=env("ACHILLES_CARDS_MODE", "batch"),
                                    wait_minutes=float(env("CARDS_WAIT_MINUTES", "15")),
                                    http=http, reed_key=env("REED_API_KEY"))
            stats["cost_usd"] = round(stats["cost_usd"], 4)
            db.add_run_stats(conn, {"cards": stats})
        return {"stats": {"cards": stats}}
    except Exception as exc:  # noqa: BLE001 - cards must never break the daily collection
        log.exception("cards failed")
        return {"errors": [f"cards: {exc}"]}


def build():
    g = StateGraph(State)
    for name, fn in [("collect", collect), ("filter", filter_jobs), ("dedupe", dedupe),
                     ("sponsor_check", sponsor_check), ("store", store), ("card", card)]:
        g.add_node(name, fn)
    g.add_edge(START, "collect")
    g.add_edge("collect", "filter")
    g.add_edge("filter", "dedupe")
    g.add_edge("dedupe", "sponsor_check")
    g.add_edge("sponsor_check", "store")
    g.add_edge("store", "card")
    g.add_edge("card", END)
    return g.compile()


def run(dry_run: bool = False) -> State:
    return build().invoke({"started_at": datetime.now(timezone.utc), "dry_run": dry_run,
                           "stats": {}, "errors": []})
