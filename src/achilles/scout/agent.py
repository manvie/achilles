"""Scout's weekly loop, as a LangGraph graph.

  gather      code: signals from her feedback and the job data
  expand      Haiku: her own leads (typed ideas, "Find more like this") become concrete leads
  plan        Haiku: up to 8 leads of its own (a company to watch, a role to search, a city to add)
  investigate Haiku, step by step with tools: at most 4 steps per lead, 40 searches per run
  verify      code: every suggestion must rest on what a tool really returned
  judge       Sonnet, once: rank the survivors against her profile and lessons, keep at most 10 of
              Scout's own; every lead of hers that survives is kept, so she always gets an answer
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
from achilles.scout import overrides, requests, signals
from achilles.scout.tools import Budget, Tools

log = logging.getLogger(__name__)

MAX_LEADS = 8
STEPS_PER_LEAD = 4
MAX_PROPOSALS = 10
MAX_COST_USD = 0.40  # hard stop for Scout's own research in one run
# Her leads get their own budget on top, so they never use up Scout's
PER_USER_LEAD = {"searches": 5, "pages": 3, "cost_usd": 0.02}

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


class RequestLeads(BaseModel):
    request_id: int
    leads: list[Lead] = Field(description=f"1 to {requests.LEADS_PER_REQUEST} concrete leads for this request")


class Expansion(BaseModel):
    items: list[RequestLeads] = Field(description="One entry per request id given")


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

EXPAND_SYSTEM = """You turn a job seeker's own ideas into concrete research leads for her daily job search.

Kinds of lead:
- company: a company whose own careers board should be searched every day
- role: a job title her daily search should also look for (2-4 words)
- city: a city in one of her countries (gb, nl, de)

For each request give 1 to {n} leads:
- A single named company, title or city stays one lead, exactly as she wrote it.
- A broad idea ("fintechs in Amsterdam with ML teams") becomes named companies, titles or cities
  that best match it; pick ones likely to hire people like her.
- "More like this: <title> at <company>" means teams like that one at OTHER companies, or a
  closely related title; never the same company again.
In each lead's "why", say which request it answers. Never choose LinkedIn as a source of anything.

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
    requests: list[dict]
    user_leads: list[dict]
    leads: list[dict]
    outcomes: dict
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
        self.max_cost = MAX_COST_USD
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
        return self.cost >= self.max_cost

    # ---- nodes ----

    def gather(self, state: State) -> State:
        return {"signals": signals.gather(self.conn, self.companies, self.cfg)}

    def expand(self, state: State) -> State:
        """Her queued leads -> concrete leads, researched first and with their own budget."""
        reqs = requests.queued(self.conn)
        if not reqs:
            return {"requests": [], "user_leads": []}
        listing = "\n".join(f"[{r['id']}] {r['text']}" + (f" (her note: {r['why']})" if r["why"] else "")
                             for r in reqs)
        system = EXPAND_SYSTEM.format(n=requests.LEADS_PER_REQUEST, profile=self.profile_block, lessons=self.lessons)
        try:
            out = self._ask(system, "Her requests:\n" + listing, Expansion, max_tokens=3000)
        except Exception as exc:  # noqa: BLE001 - her leads stay queued for the next run
            log.warning("scout: couldn't expand her leads (%s); they stay queued", exc)
            return {"requests": [], "user_leads": [], "stats": {"expand_error": str(exc)[:300]}}
        by_id = {r["id"]: r for r in reqs}
        user_leads, seen = [], set()
        for item in out.items:
            req = by_id.get(item.request_id)
            if not req:
                continue
            for lead in item.leads[:requests.LEADS_PER_REQUEST]:
                key = f"{lead.kind}:{norm_company(lead.subject)}"
                if key in seen:
                    continue
                seen.add(key)
                why = f"She asked: \"{req['text']}\"" + (f" ({req['why']})" if req["why"] else "")
                user_leads.append(lead.model_dump() | {"key": key, "origin": "user", "request_id": req["id"],
                                                        "why": f"{why}. {lead.why}"})
        n = len(user_leads)
        self.tools.budget.searches += PER_USER_LEAD["searches"] * n
        self.tools.budget.pages += PER_USER_LEAD["pages"] * n
        self.max_cost += PER_USER_LEAD["cost_usd"] * n
        return {"requests": reqs, "user_leads": user_leads, "stats": {"your_leads": len(reqs), "your_leads_expanded": n}}

    def plan(self, state: State) -> State:
        system = PLAN_SYSTEM.format(profile=self.profile_block, lessons=self.lessons)
        mine = state.get("user_leads") or []
        prompt = "Signals this week:\n" + signals.as_text(state["signals"])
        if mine:
            prompt += ("\n\nAlready being researched this week because she asked (choose different leads):\n"
                       + "\n".join(f"- {u['kind']}: {u['subject']}" for u in mine))
        plan = self._ask(system, prompt, Plan)
        leads, seen = [], {u["key"] for u in mine}
        for lead in plan.leads:
            key = f"{lead.kind}:{norm_company(lead.subject)}"
            if key in seen or key in state["signals"]["researched_recently"]:
                continue
            seen.add(key)
            leads.append(lead.model_dump() | {"key": key, "origin": "scout"})
        return {"leads": leads[:MAX_LEADS]}

    def investigate(self, state: State) -> State:
        system = STEP_SYSTEM.format(steps=STEPS_PER_LEAD, profile=self.profile_block, lessons=self.lessons)
        candidates, steps_taken, outcomes = [], 0, {}
        everything = (state.get("user_leads") or []) + state["leads"]
        for lead in everything:
            if self.over_budget():
                log.warning("scout: cost limit reached, stopping research")
                break
            outcomes[lead["key"]] = "no suggestion after the research steps"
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
                        outcomes[lead["key"]] = "suggested"
                    else:
                        outcomes[lead["key"]] = f"dropped: {step.thought}"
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
        return {"candidates": candidates, "outcomes": outcomes,
                "stats": {"leads": len(state["leads"]), "steps": steps_taken}}

    def verify(self, state: State) -> State:
        verified, dropped = [], []
        for c in state["candidates"]:
            ok, why, change, facts = self.check(c)
            (verified if ok else dropped).append({**c, "change": change, "facts": facts, "why_not": why})
        outcomes = dict(state.get("outcomes") or {})
        for d in dropped:
            log.info("scout dropped '%s': %s", d["s"]["title"], d["why_not"])
            outcomes[d["lead"]["key"]] = f"failed the fact-check: {d['why_not']}"
        return {"verified": verified, "outcomes": outcomes, "stats": {"suggested": len(state["candidates"]), "verified": len(verified),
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

    @staticmethod
    def _keep(ranked: list[dict], cands: list[dict]) -> list[dict]:
        """At most MAX_PROPOSALS of Scout's own; every verified lead of hers, whatever the ranking."""
        own = [c for c in ranked if c["lead"].get("origin") != "user"][:MAX_PROPOSALS]
        hers = [c for c in ranked if c["lead"].get("origin") == "user"]
        seen = {id(c["s"]) for c in hers}
        hers += [{**c, "rationale": ""} for c in cands
                 if c["lead"].get("origin") == "user" and id(c["s"]) not in seen]
        return [{**c, "rank": i + 1} for i, c in enumerate(own)] + [{**c, "rank": None} for c in hers]

    def judge(self, state: State) -> State:
        cands = state["verified"]
        if not cands:
            return {"kept": []}
        if self.over_budget():  # judging even one suggestion: it's the quality gate
            return {"kept": self._keep([{**c, "rationale": ""} for c in cands], cands)}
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
            return {"kept": self._keep([{**c, "rationale": ""} for c in cands], cands),
                    "stats": {"judge_error": str(exc)[:300]}}
        ranked, used = [], set()
        for r in verdict.ranked:
            if not (0 <= r.id < len(cands)) or r.id in used:
                continue
            used.add(r.id)
            c = cands[r.id]
            if r.keep or c["lead"].get("origin") == "user":  # hers always get an answer, with the judge's note
                ranked.append({**c, "rationale": r.rationale})
        return {"kept": self._keep(ranked, cands)}

    def propose(self, state: State) -> State:
        ids = []
        with self.conn.cursor() as cur:
            for k in state["kept"]:
                s = k["s"]
                cur.execute("""INSERT INTO scout_proposals (run_id, kind, title, change, reason, rationale,
                               evidence_url, evidence_quote, facts, rank, origin, request_id)
                               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                            (state["run_id"], k["lead"]["kind"], s["title"], json.dumps(k["change"]), s["reason"],
                             k["rationale"], s["evidence_url"], s["evidence_quote"],
                             json.dumps(k["facts"], default=str), k["rank"], k["lead"].get("origin", "scout"),
                             k["lead"].get("request_id")))
                ids.append(cur.fetchone()[0])
        for pid, k in zip(ids, state["kept"]):
            memory.log_event(self.conn, "scout", "scout.proposal_made", str(pid),
                             {"title": k["s"]["title"], "kind": k["lead"]["kind"],
                              "origin": k["lead"].get("origin", "scout")})
        answered = self._answer_requests(state, dict(zip((id(k) for k in state["kept"]), ids)))
        self.conn.commit()
        return {"stats": {"proposed": len(ids), "proposed_from_your_leads": sum(
            1 for k in state["kept"] if k["lead"].get("origin") == "user"), "your_leads_answered": answered}}

    def _answer_requests(self, state: State, pid_of: dict[int, int]) -> int:
        """Write an answer on each of her leads: suggested (with the proposals) or dropped (with reasons)."""
        outcomes = state.get("outcomes") or {}
        kept_by_key = {k["lead"]["key"]: pid_of[id(k)] for k in state["kept"]}
        answered = 0
        for req in state.get("requests") or []:
            leads = [u for u in state.get("user_leads") or [] if u["request_id"] == req["id"]]
            if leads and all(u["key"] not in outcomes for u in leads):
                continue  # not reached this run (budget): it stays queued for the next one
            lines, pids = [], []
            for u in leads:
                if u["key"] in kept_by_key:
                    pids.append(kept_by_key[u["key"]])
                    lines.append(f"{u['subject']}: suggested")
                else:
                    note = outcomes.get(u["key"], "not researched")
                    if note == "suggested":
                        note = "dropped by the reviewer"
                    lines.append(f"{u['subject']}: {note}")
            if not leads:
                lines = ["Couldn't turn this into a company, job title or city to research. Try naming one."]
            requests.record(self.conn, req["id"], "suggested" if pids else "dropped", "; ".join(lines),
                            [{k: u[k] for k in ("kind", "subject", "country")} for u in leads], pids, state["run_id"])
            answered += 1
        return answered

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
    for name in ("gather", "expand", "plan", "investigate", "verify", "judge", "propose", "reflect"):
        g.add_node(name, getattr(scout, name))
    g.set_entry_point("gather")
    for a, b in [("gather", "expand"), ("expand", "plan"), ("plan", "investigate"), ("investigate", "verify"), ("verify", "judge"),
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
        cur.execute("""SELECT p.*, r.text AS request_text FROM scout_proposals p
                       LEFT JOIN scout_requests r ON r.id = p.request_id
                       WHERE p.status = %s ORDER BY p.created_at DESC, p.rank NULLS LAST LIMIT %s""",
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
