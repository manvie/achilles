"""Scout's weekly loop, as a LangGraph graph.

  gather      code: signals from her feedback and the job data
  plan        Haiku: up to 8 leads (a company to watch, a role to search, a city to add)
  investigate Haiku, step by step with tools: at most 4 steps per lead, 40 searches per run
  verify      code: every suggestion must rest on what a tool really returned
  judge       Sonnet, once: rank the survivors against her profile and lessons, keep at most 10
  propose     store them for her to approve or reject in the Main tab
  reflect     Haiku: propose lessons from the week's feedback (she approves those too)

Nothing reaches the daily search until she approves it.
"""

from __future__ import annotations

import json
import logging
from typing import Annotated, Literal, TypedDict

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from achilles import memory
from achilles.models import norm_company
from achilles.profile.sources import contains
from achilles.scout import overrides, signals
from achilles.scout.tools import Budget, Tools

log = logging.getLogger(__name__)

MAX_LEADS = 8
STEPS_PER_LEAD = 4
MAX_PROPOSALS = 10
MAX_COST_USD = 0.40  # hard stop for one run

SCHEMA = """
CREATE TABLE IF NOT EXISTS scout_proposals (
    id             BIGSERIAL PRIMARY KEY,
    run_id         TEXT NOT NULL,
    kind           TEXT NOT NULL CHECK (kind IN ('company', 'role', 'city')),
    title          TEXT NOT NULL,
    change         JSONB NOT NULL,
    reason         TEXT NOT NULL,
    rationale      TEXT NOT NULL DEFAULT '',
    evidence_url   TEXT NOT NULL,
    evidence_quote TEXT NOT NULL,
    facts          JSONB NOT NULL DEFAULT '{}',
    rank           INT,
    status         TEXT NOT NULL DEFAULT 'proposed' CHECK (status IN ('proposed', 'approved', 'rejected')),
    reject_reason  TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    decided_at     TIMESTAMPTZ
);
"""


# ---- what the models return ------------------------------------------------------------

class Lead(BaseModel):
    kind: Literal["company", "role", "city"]
    subject: str = Field(description="The company name, role title (2-4 words) or city")
    country: str = Field("", description="gb, nl or de, for a city or a company's main hiring country")
    why: str = Field(description="Which signal points here, in one sentence")


class Plan(BaseModel):
    leads: list[Lead] = Field(description=f"At most {MAX_LEADS}, most promising first")


class Suggestion(BaseModel):
    title: str = Field(description="Short, e.g. 'Watch Wise's Greenhouse board' or 'Search for decision scientist roles'")
    company: str = ""
    ats: str = Field("", description="For a company: greenhouse, lever, lever_eu, ashby, smartrecruiters, workable, "
                                     "personio, recruitee or workday")
    board: str = Field("", description="For a company: the board slug, or the Workday careers URL")
    role: str = Field("", description="For a role: the search words, 2-4 words, lower case")
    city: str = ""
    country: str = ""
    reason: str = Field(description="Why this suits her, in one or two sentences")
    evidence_url: str = Field(description="A page a tool returned in this lead that supports it")
    evidence_quote: str = Field(description="Words copied exactly from that page, at most 30 words")


class Step(BaseModel):
    thought: str = Field(description="One sentence: what you know and what you'll do next")
    action: Literal["web_search", "fetch_page", "find_board", "check_sponsor", "my_history", "suggest", "drop"]
    arg: str = Field("", description="Search words, a URL, a careers URL or 'ats slug', or a company name")
    arg2: str = Field("", description="find_board: the company name. check_sponsor: the country (gb, nl, de)")
    suggestion: Suggestion | None = Field(None, description="Only with action 'suggest'")


class Ranked(BaseModel):
    id: int
    keep: bool
    rationale: str = Field(description="One sentence on why it fits her or doesn't, citing her profile or feedback")


class Judgement(BaseModel):
    ranked: list[Ranked] = Field(description="Every candidate id, best first")


PLAN_SYSTEM = """You are Scout, the research part of a job-search assistant for one person.
Each week you choose a few leads worth researching, so her daily job search finds better roles.

Kinds of lead:
- company: a company whose own careers board should be searched every day
- role: a job title her daily search should also look for
- city: a city in one of her countries (gb, nl, de) worth adding

Choose leads from the signals: companies that keep appearing in alerts, companies with good
matches, the kinds of companies and roles she likes and applies to, thin cities. Avoid what she
turned down and anything researched recently or already waiting for her. Prefer fewer, better leads.
Never choose LinkedIn as a source of anything.

Her profile:
{profile}
{lessons}"""

STEP_SYSTEM = """You are Scout, researching one lead for a job seeker's daily search. Work in small steps.
Each turn, choose exactly one action:
- web_search(arg=words): search the web (LinkedIn is excluded)
- fetch_page(arg=url): read a page; it also lists any job boards linked from it
- find_board(arg=careers url or 'ats slug', arg2=company): check the company's job board works and
  how many relevant roles it has. A company suggestion needs this to succeed first.
- check_sponsor(arg=company, arg2=gb|nl|de): the official visa-sponsor register. She needs
  sponsorship in gb and nl, not in de. "unknown" is not "no".
- my_history(arg=company): jobs from this company already seen and her reactions
- suggest(suggestion=...): finish with one suggestion
- drop: finish without a suggestion when the evidence is weak

Rules: a suggestion must quote, word for word, a page a tool returned in this lead, and give
that page's URL. Never invent a board slug, a quote or a number. Drop rather than guess.
You have at most {steps} steps for this lead.

Her profile:
{profile}
{lessons}"""

JUDGE_SYSTEM = """You review suggestions for a job seeker's daily search before she sees them.
Keep the ones that clearly fit her profile, her feedback and her lessons; drop weak or
off-target ones. Rank the keepers best first. Judge only the candidates given; add none.

Her profile:
{profile}
{lessons}"""


# ---- the graph ---------------------------------------------------------------------------

def merge_stats(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class State(TypedDict, total=False):
    run_id: str
    signals: dict
    leads: list[dict]
    candidates: list[dict]
    verified: list[dict]
    kept: list[dict]
    stats: Annotated[dict, merge_stats]


def profile_text(profile) -> str:
    families = sorted({f for c in profile.cv_versions for f in c.role_families})
    roles = [f"{f.title} at {f.employer}" for f in profile.live_facts()
             if f.kind == "experience" and f.title and f.employer][:6]
    return (f"Name: {profile.identity.name}\nRole families she targets: {', '.join(families)}\n"
            f"Recent roles: {'; '.join(roles)}\nCountries: United Kingdom and the Netherlands "
            f"(needs visa sponsorship), Germany (no sponsorship needed). No fully remote roles.")


class Scout:
    def __init__(self, conn: psycopg.Connection, llm, profile, *, tavily_key: str | None, http=None,
                 registers=None, budget: Budget | None = None):
        self.conn, self.llm, self.profile = conn, llm, profile
        rows = overrides.active(conn)
        self.cfg = overrides.effective_search(rows)
        self.companies = overrides.effective_companies(rows)
        self.tools = Tools(conn, self.cfg, self.companies, tavily_key=tavily_key, http=http,
                           registers=registers, budget=budget)
        self.cost = 0.0
        self.usage = None
        self.profile_block = profile_text(profile)
        self.lessons = memory.prompt_block(conn, "scout")

    def _ask(self, system: str, prompt: str, schema, role: str = "fast", max_tokens: int = 2000):
        out, usage = self.llm.structured(system=system, prompt=prompt, schema=schema, role=role,
                                         max_tokens=max_tokens, cache_system=True)
        self.usage = usage if self.usage is None else self.usage + usage
        self.cost += usage.cost_usd
        return out

    def over_budget(self) -> bool:
        return self.cost >= MAX_COST_USD

    # ---- nodes ----

    def gather(self, state: State) -> State:
        return {"signals": signals.gather(self.conn, self.companies, self.cfg)}

    def plan(self, state: State) -> State:
        system = PLAN_SYSTEM.format(profile=self.profile_block, lessons=self.lessons)
        plan = self._ask(system, "Signals this week:\n" + signals.as_text(state["signals"]), Plan)
        leads, seen = [], set()
        for lead in plan.leads:
            key = f"{lead.kind}:{norm_company(lead.subject)}"
            if key in seen or key in state["signals"]["researched_recently"]:
                continue
            seen.add(key)
            leads.append(lead.model_dump() | {"key": key})
        return {"leads": leads[:MAX_LEADS]}

    def investigate(self, state: State) -> State:
        system = STEP_SYSTEM.format(steps=STEPS_PER_LEAD, profile=self.profile_block, lessons=self.lessons)
        candidates, steps_taken = [], 0
        for lead in state["leads"]:
            if self.over_budget():
                log.warning("scout: cost limit reached, stopping research")
                break
            transcript = [f"Lead: {lead['kind']} '{lead['subject']}' {lead['country']}\nWhy: {lead['why']}"]
            urls_this_lead: set[str] = set()
            for i in range(STEPS_PER_LEAD):
                prompt = "\n\n".join(transcript) + f"\n\nStep {i + 1} of {STEPS_PER_LEAD}."
                if i == STEPS_PER_LEAD - 1:
                    prompt += " This is the last step: suggest or drop."
                step = self._ask(system, prompt, Step)
                steps_taken += 1
                if step.action in ("suggest", "drop"):
                    if step.action == "suggest" and step.suggestion:
                        candidates.append({"lead": lead, "s": step.suggestion.model_dump(),
                                           "urls": sorted(urls_this_lead)})
                    break
                before = set(self.tools.evidence.texts)
                obs = self.tools.run(step.action, step.arg, step.arg2)
                urls_this_lead |= set(self.tools.evidence.texts) - before
                if step.action == "fetch_page":
                    urls_this_lead.add(step.arg)
                transcript.append(f"Step {i + 1}: {step.thought}\nAction: {step.action}({step.arg!r}"
                                  f"{', ' + repr(step.arg2) if step.arg2 else ''})\nResult:\n{obs[:6000]}")
            memory.log_event(self.conn, "scout", "scout.lead_researched", lead["key"],
                             {"run_id": state["run_id"], "why": lead["why"],
                              "suggested": bool(candidates and candidates[-1]["lead"] is lead)})
        return {"candidates": candidates, "stats": {"leads": len(state["leads"]), "steps": steps_taken}}

    def verify(self, state: State) -> State:
        verified, dropped = [], []
        for c in state["candidates"]:
            ok, why, change, facts = self.check(c)
            (verified if ok else dropped).append({**c, "change": change, "facts": facts, "why_not": why})
        for d in dropped:
            log.info("scout dropped '%s': %s", d["s"]["title"], d["why_not"])
        return {"verified": verified, "stats": {"suggested": len(state["candidates"]), "verified": len(verified),
                                                "dropped": [f"{d['s']['title']}: {d['why_not']}" for d in dropped]}}

    def check(self, c: dict) -> tuple[bool, str, dict, dict]:
        s, kind = c["s"], c["lead"]["kind"]
        ev = self.tools.evidence
        url, quote = s["evidence_url"].strip(), s["evidence_quote"].strip()
        if not quote or len(quote.split()) > 40:
            return False, "quote missing or too long", {}, {}
        text = ev.texts.get(url)
        if text is None:
            return False, "evidence page wasn't returned by a tool in this run", {}, {}
        if not contains(text, quote):
            return False, "quote not found on the evidence page", {}, {}
        facts: dict = {}
        if kind == "company":
            board = (s["ats"].strip().lower(), s["board"].strip())
            info = ev.boards.get(board)
            if not info:
                return False, "board wasn't checked with find_board", {}, {}
            if info["relevant"] == 0:
                return False, "board has no roles with her kind of title", {}, {}
            entry = info["entry"] | {"name": s["company"] or info["entry"]["name"]}
            key = (entry["ats"], entry.get("slug") or entry.get("url"))
            if any((x["ats"], x.get("slug") or x.get("url")) == key for x in self.companies):
                return False, "already in the daily search", {}, {}
            facts = {k: info[k] for k in ("roles", "relevant", "in_her_cities", "examples")}
            facts["sponsor"] = {k.split("|")[1]: v for k, v in ev.sponsors.items()
                                if norm_company(k.split("|")[0]) == norm_company(entry["name"])}
            return True, "", entry, facts
        if kind == "role":
            role = " ".join(s["role"].lower().split())
            if not 1 <= len(role.split()) <= 4:
                return False, "role must be 1-4 words", {}, {}
            if role in [q.lower() for q in self.cfg.queries]:
                return False, "role already searched", {}, {}
            if not contains(quote, role):
                return False, "quote doesn't mention the role", {}, {}
            return True, "", {"query": role}, facts
        if kind == "city":
            country, city = s["country"].strip().lower().replace("uk", "gb"), s["city"].strip()
            if country not in self.cfg.locations:
                return False, f"country {country or '?'} isn't one of hers", {}, {}
            if not city or any(p.search(city) for p in self.cfg.location_patterns.get(country, [])):
                return False, "city missing or already covered", {}, {}
            if not contains(text, city):
                return False, "evidence page doesn't mention the city", {}, {}
            return True, "", {"country": country, "city": city.title()}, facts
        return False, "unknown kind", {}, {}

    def judge(self, state: State) -> State:
        cands = state["verified"]
        if not cands:
            return {"kept": []}
        if self.over_budget():  # judging even one suggestion: it's the quality gate
            return {"kept": [{**c, "rationale": "", "rank": i + 1} for i, c in enumerate(cands[:MAX_PROPOSALS])]}
        listing = "\n".join(
            f"[{i}] {c['lead']['kind']}: {c['s']['title']}\n    reason: {c['s']['reason']}\n"
            f"    facts: {json.dumps(c['facts'], default=str)[:400]}\n    evidence: \"{c['s']['evidence_quote']}\""
            for i, c in enumerate(cands))
        system = JUDGE_SYSTEM.format(profile=self.profile_block, lessons=self.lessons)
        signals_text = signals.as_text(state["signals"])
        try:
            verdict = self._ask(system, f"Her signals:\n{signals_text}\n\nCandidates:\n{listing}", Judgement,
                                role="smart", max_tokens=1500)
        except Exception as exc:  # noqa: BLE001 - a failed judge must not throw away the week's research
            log.warning("scout judge failed (%s); keeping the verified suggestions unranked", exc)
            return {"kept": [{**c, "rationale": "", "rank": i + 1} for i, c in enumerate(cands[:MAX_PROPOSALS])],
                    "stats": {"judge_error": str(exc)[:300]}}
        kept, used = [], set()
        for r in verdict.ranked:
            if r.keep and 0 <= r.id < len(cands) and r.id not in used:
                used.add(r.id)
                kept.append({**cands[r.id], "rationale": r.rationale, "rank": len(kept) + 1})
        return {"kept": kept[:MAX_PROPOSALS]}

    def propose(self, state: State) -> State:
        ids = []
        with self.conn.cursor() as cur:
            for k in state["kept"]:
                s = k["s"]
                cur.execute("""INSERT INTO scout_proposals (run_id, kind, title, change, reason, rationale,
                               evidence_url, evidence_quote, facts, rank)
                               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                            (state["run_id"], k["lead"]["kind"], s["title"], json.dumps(k["change"]), s["reason"],
                             k["rationale"], s["evidence_url"], s["evidence_quote"],
                             json.dumps(k["facts"], default=str), k["rank"]))
                ids.append(cur.fetchone()[0])
        for pid, k in zip(ids, state["kept"]):
            memory.log_event(self.conn, "scout", "scout.proposal_made", str(pid),
                             {"title": k["s"]["title"], "kind": k["lead"]["kind"]})
        self.conn.commit()
        return {"stats": {"proposed": len(ids)}}

    def reflect(self, state: State) -> State:
        created = []
        for module in ("main", "scout"):
            if self.over_budget():
                break
            try:
                created += memory.reflect(self.conn, self.llm, module, days=7)
            except Exception as exc:  # noqa: BLE001 - lessons are a bonus, never fatal
                log.warning("reflect %s: %s", module, exc)
        return {"stats": {"lessons_proposed": len(created)}}


def build(scout: Scout):
    from langgraph.graph import END, StateGraph

    g = StateGraph(State)
    for name in ("gather", "plan", "investigate", "verify", "judge", "propose", "reflect"):
        g.add_node(name, getattr(scout, name))
    g.set_entry_point("gather")
    for a, b in [("gather", "plan"), ("plan", "investigate"), ("investigate", "verify"), ("verify", "judge"),
                 ("judge", "propose"), ("propose", "reflect")]:
        g.add_edge(a, b)
    g.add_edge("reflect", END)
    return g.compile()


def run(conn: psycopg.Connection, llm, profile, *, tavily_key: str | None, http=None, registers=None,
        budget: Budget | None = None) -> dict:
    from datetime import datetime, timezone

    scout = Scout(conn, llm, profile, tavily_key=tavily_key, http=http, registers=registers, budget=budget)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    final = build(scout).invoke({"run_id": run_id, "stats": {}})
    stats = final.get("stats", {}) | {
        "run_id": run_id, "searches": scout.tools.budget.used_searches, "pages": scout.tools.budget.used_pages,
        "cost_usd": round(scout.cost, 4)}
    if scout.usage:
        memory.log_event(conn, "system", "system.llm_call", run_id, {"task": "scout", **scout.usage.as_dict()})
    memory.log_event(conn, "scout", "scout.run", run_id, stats)
    conn.commit()
    return stats


# ---- her decisions -------------------------------------------------------------------------

def proposals(conn: psycopg.Connection, status: str = "proposed", limit: int = 50) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM scout_proposals WHERE status = %s ORDER BY created_at DESC, rank LIMIT %s",
                    (status, limit))
        return cur.fetchall()


def decide(conn: psycopg.Connection, proposal_id: int, approve: bool, reason: str = "") -> int | None:
    """Approve (the change goes into the daily search) or reject (with her reason, which Scout learns from)."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM scout_proposals WHERE id = %s AND status = 'proposed' FOR UPDATE", (proposal_id,))
        p = cur.fetchone()
        if not p:
            raise ValueError(f"no open proposal {proposal_id}")
        cur.execute("UPDATE scout_proposals SET status = %s, reject_reason = %s, decided_at = now() WHERE id = %s",
                    ("approved" if approve else "rejected", None if approve else (reason or None), proposal_id))
    override_id = overrides.add(conn, p["kind"], p["change"], proposal_id) if approve else None
    memory.log_event(conn, "scout", "scout.proposal_approved" if approve else "scout.proposal_rejected",
                     str(proposal_id), {"title": p["title"], "kind": p["kind"], "reason": reason})
    conn.commit()
    return override_id
