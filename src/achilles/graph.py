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
from achilles.sources import adzuna, arbeitnow, ats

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


def collect(state: State) -> State:
    cfg = SearchConfig.load()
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
        for company in load_companies():
            run(f"{company['ats']}:{company['slug']}", lambda c=company: ats.fetch_board(client, c))

    return {"jobs": jobs, "errors": errors,
            "stats": {"collected": len(jobs), "per_source": per_source}}


def filter_jobs(state: State) -> State:
    cfg = SearchConfig.load()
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


def build():
    g = StateGraph(State)
    for name, fn in [("collect", collect), ("filter", filter_jobs), ("dedupe", dedupe),
                     ("sponsor_check", sponsor_check), ("store", store)]:
        g.add_node(name, fn)
    g.add_edge(START, "collect")
    g.add_edge("collect", "filter")
    g.add_edge("filter", "dedupe")
    g.add_edge("dedupe", "sponsor_check")
    g.add_edge("sponsor_check", "store")
    g.add_edge("store", END)
    return g.compile()


def run(dry_run: bool = False) -> State:
    return build().invoke({"started_at": datetime.now(timezone.utc), "dry_run": dry_run,
                           "stats": {}, "errors": []})
