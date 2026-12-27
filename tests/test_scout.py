"""Scout: tools and verification offline; the whole weekly loop against a throwaway Postgres.

The model and the web are faked: a scripted LLM answers each step, and an httpx MockTransport
plays Tavily and a Greenhouse board. Nothing leaves the machine.
"""

import json
import re
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx
import psycopg
import pytest

from achilles import db, memory
from achilles.config import SearchConfig
from achilles.llm import Usage
from achilles.models import Job
from achilles.profile import review, store
from achilles.scout import agent, overrides, requests, signals
from achilles.scout.agent import Expansion, Judgement, Plan, Ranked, RequestLeads, Step, Suggestion
from achilles.scout.tools import Budget, Tools, blocked
from achilles.sponsors import Register

ROOT = Path(__file__).resolve().parents[1]
DB_URL = os.environ.get("ACHILLES_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not DB_URL, reason="set ACHILLES_TEST_DATABASE_URL to a throwaway database")

CAREERS = "https://wise.com/careers"
NEWS = "https://example.com/news/wise-hiring"
CAREERS_TEXT = ("Join Wise in London. We are hiring machine learning engineers to fight fraud. "
                "See all roles at https://boards.greenhouse.io/wise and apply today.")
NEWS_TEXT = "Wise is growing its London data science team and plans to hire 40 people this year."
BOARD = {"jobs": [
    {"id": 1, "title": "Senior Machine Learning Engineer, Fraud", "location": {"name": "London, UK"},
     "absolute_url": "https://boards.greenhouse.io/wise/jobs/1", "content": "<p>Build models.</p>",
     "updated_at": "2026-12-20T10:00:00Z"},
    {"id": 2, "title": "Office Manager", "location": {"name": "London, UK"},
     "absolute_url": "https://boards.greenhouse.io/wise/jobs/2", "content": "", "updated_at": "2026-12-20T10:00:00Z"},
]}


def web(request: httpx.Request) -> httpx.Response:
    """Plays Tavily (search, extract) and Greenhouse."""
    url = str(request.url)
    if url.endswith("/search"):
        assert request.headers["Authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert "linkedin.com" in body["exclude_domains"]
        return httpx.Response(200, json={"results": [
            {"title": "Wise is hiring", "url": NEWS, "content": NEWS_TEXT},
            {"title": "Careers at Wise", "url": CAREERS, "content": "Work at Wise."},
            {"title": "A LinkedIn post", "url": "https://www.linkedin.com/posts/x", "content": "nope"},
        ]})
    if url.endswith("/extract"):
        target = json.loads(request.content)["urls"][0]
        text = CAREERS_TEXT if target == CAREERS else "nothing useful"
        return httpx.Response(200, json={"results": [{"url": target, "raw_content": text}]})
    if "boards-api.greenhouse.io/v1/boards/wise/" in url:
        return httpx.Response(200, json=BOARD)
    if "boards-api.greenhouse.io" in url:
        return httpx.Response(404, json={"error": "not found"})
    raise AssertionError(f"unexpected request {url}")


def http() -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(web))


def cfg() -> SearchConfig:
    return SearchConfig.load()


def registers() -> dict:
    return {"gb": Register(["Wise Payments Limited", "Monzo Bank Ltd"], "uk"), "nl": None}


def tools(conn=None, budget=None) -> Tools:
    return Tools(conn, cfg(), [{"name": "Monzo", "ats": "greenhouse", "slug": "monzo"}], tavily_key="test-key",
                 http=http(), registers=registers(), budget=budget)


# ---- tools ---------------------------------------------------------------------------------

def test_linkedin_is_never_searched_or_fetched():
    assert blocked("https://www.linkedin.com/jobs/view/1") and blocked("lnkd.in/abc")
    assert not blocked("https://wise.com/careers")
    t = tools()
    out = t.web_search("wise machine learning jobs london")
    assert "linkedin" not in out and NEWS in t.evidence.texts
    assert t.fetch_page("https://uk.linkedin.com/company/wise").startswith("refused")


def test_fetch_page_lists_the_job_boards_it_links_to():
    out = tools().fetch_page(CAREERS)
    assert "Join Wise in London" in out and "greenhouse wise" in out


def test_find_board_checks_the_board_live_and_counts_relevant_roles():
    t = tools()
    out = t.find_board("Wise", "greenhouse wise")
    assert out.startswith("board works") and "2 open roles, 1 with her kind of title" in out
    assert t.evidence.boards[("greenhouse", "wise")]["in_her_cities"] == 1
    assert "did not work" in t.find_board("Nobody", "greenhouse nobody-here")
    assert "already in the daily search" in t.find_board("Monzo", "https://boards.greenhouse.io/monzo")
    assert "no supported job board" in t.find_board("Wise", "https://wise.com/careers")


def test_sponsor_check_never_turns_unknown_into_no():
    t = tools()
    assert "listed as 'Wise Payments Limited'" in t.check_sponsor("Wise", "uk")
    assert "unknown" in t.check_sponsor("Wise", "nl")          # register unavailable today
    assert "not_required" in t.check_sponsor("Wise", "de")


def test_budget_stops_searches_but_not_the_run():
    t = tools(budget=Budget(searches=1))
    t.web_search("one")
    assert "budget used up" in t.web_search("two")


def test_no_key_means_no_web_but_no_crash():
    t = Tools(None, cfg(), [], tavily_key=None, http=http(), registers=registers())
    assert "unavailable" in t.web_search("x") and "unavailable" in t.fetch_page(CAREERS)


# ---- overrides -----------------------------------------------------------------------------

def test_approved_changes_extend_the_yaml_config():
    rows = [{"kind": "role", "value": {"query": "decision scientist"}},
            {"kind": "city", "value": {"country": "gb", "city": "Leeds"}},
            {"kind": "city", "value": {"country": "nl", "city": "Eindhoven"}},
            {"kind": "company", "value": {"name": "Wise", "ats": "greenhouse", "slug": "wise"}}]
    c = overrides.merge_search(cfg(), rows)
    assert "decision scientist" in c.queries
    assert any(p.search("Senior Decision Scientist") for p in c.title_include)
    assert "Leeds" in c.locations["gb"]["reed_where"] and "Eindhoven" in c.locations["nl"]["adzuna_where"]
    assert any(p.search("Eindhoven, NL") for p in c.location_patterns["nl"])
    assert "decision scientist" not in cfg().queries                    # the YAML base is untouched
    companies = overrides.merge_companies([{"name": "Monzo", "ats": "greenhouse", "slug": "monzo"}], rows * 2)
    assert [x["name"] for x in companies] == ["Monzo", "Wise"]


# ---- the weekly loop -------------------------------------------------------------------------

class ScriptedLLM:
    """Answers each structured call from a script, keyed by the schema asked for."""

    def __init__(self, script: dict[type, list]):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[tuple[str, str]] = []

    def structured(self, *, system, prompt, schema, role="fast", max_tokens=2000, cache_system=False):
        self.calls.append((schema.__name__, role))
        if schema not in self.script or not self.script[schema]:
            raise AssertionError(f"no scripted answer for {schema.__name__}")
        out = self.script[schema].pop(0)
        out = out(prompt) if callable(out) else out
        return out, Usage("claude-haiku-5-5" if role == "fast" else "claude-sonnet-5-5", 2000, 300)


def wise_suggestion(**kw) -> Suggestion:
    base = dict(title="Watch Wise's Greenhouse board", company="Wise", ats="greenhouse", board="wise",
                reason="Fintech like the banks she liked; fraud ML roles in London.",
                evidence_url=CAREERS, evidence_quote="We are hiring machine learning engineers to fight fraud")
    return Suggestion(**{**base, **kw})


def script(company_suggestion: Suggestion) -> dict:
    return {
        Plan: [Plan(leads=[
            agent.Lead(kind="company", subject="Wise", country="gb", why="Turns up in alert emails"),
            agent.Lead(kind="role", subject="Decision scientist", country="gb", why="Close to roles she liked"),
            agent.Lead(kind="city", subject="Leeds", country="gb", why="Few jobs found outside London"),
        ])],
        Step: [
            # Wise: search, read the careers page, check the board, check sponsorship, suggest
            Step(thought="find their careers page", action="web_search", arg="Wise careers machine learning"),
            Step(thought="read it", action="fetch_page", arg=CAREERS),
            Step(thought="check the board", action="find_board", arg="greenhouse wise", arg2="Wise"),
            Step(thought="good board", action="suggest", suggestion=company_suggestion),
            # the role: search once, then suggest with an invented quote (verify must drop it)
            Step(thought="look for evidence", action="web_search", arg="decision scientist jobs London"),
            Step(thought="suggest", action="suggest", suggestion=Suggestion(
                title="Search for decision scientist roles", role="decision scientist",
                reason="Close to her experience", evidence_url=NEWS,
                evidence_quote="decision scientist roles are booming across London")),
            # the city: nothing found
            Step(thought="no evidence for Leeds", action="drop"),
        ],
        Judgement: [lambda prompt: Judgement(ranked=[
            Ranked(id=0, keep=True, rationale="Fraud ML in fintech fits her model-risk background."),
        ])],
    }


@pytest.fixture
def conn(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    with psycopg.connect(DB_URL) as c, c.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS schema_version, scout_requests, scout_proposals, config_overrides, events, lessons, "
                    "profile_meta, profile_changes, profile_sources, facts, fact_history, matches, letters, jobs, "
                    "runs, card_batches CASCADE")
    c = db.connect()
    review.import_yaml(c, ROOT / "examples" / "sample_profile.yaml")
    now = datetime.now(timezone.utc)
    db.store(c, [Job(source="email:linkedin", external_id=str(i), company="Wise", title=f"ML Engineer {i}",
                     location="London", country="gb", url=f"https://www.linkedin.com/jobs/view/{i}",
                     posted_at=now) for i in range(3)])
    c.commit()
    yield c
    c.close()


def no_reflection(monkeypatch):
    monkeypatch.setattr(memory, "reflect", lambda *a, **k: [])


@needs_db
def test_signals_point_at_unwatched_alert_companies(conn):
    s = signals.gather(conn, [{"name": "Monzo", "ats": "greenhouse", "slug": "monzo"}], cfg())
    assert [r["company"] for r in s["unwatched_alert_companies"]] == ["Wise"]
    assert "Wise (3 jobs" in signals.as_text(s)


@needs_db
def test_weekly_run_verifies_every_suggestion_before_she_sees_it(conn, monkeypatch):
    no_reflection(monkeypatch)
    llm = ScriptedLLM(script(wise_suggestion()))
    stats = agent.run(conn, llm, store.load_profile(conn), tavily_key="test-key", http=http(),
                      registers=registers())
    assert stats["leads"] == 3 and stats["suggested"] == 2 and stats["verified"] == 1 and stats["proposed"] == 1
    assert any("quote not found" in d for d in stats["dropped"])     # the invented quote never reaches her
    assert ("Judgement", "smart") in llm.calls and stats["cost_usd"] > 0

    [p] = agent.proposals(conn)
    assert p["change"] == {"name": "Wise", "ats": "greenhouse", "slug": "wise"}
    assert p["facts"]["relevant"] == 1 and p["rationale"].startswith("Fraud ML")
    assert memory.seen(conn, "scout.lead_researched", "company:wise")
    assert memory.seen(conn, "scout.proposal_made", str(p["id"]))

    # approving puts the board into tomorrow's daily search; switching it off takes it out again
    oid = agent.decide(conn, p["id"], True)
    assert any(c.get("slug") == "wise" for c in overrides.effective_companies(overrides.active(conn)))
    overrides.switch_off(conn, oid)
    conn.commit()
    assert not overrides.active(conn)
    with pytest.raises(ValueError):
        agent.decide(conn, p["id"], False)                            # already decided


@needs_db
def test_a_company_needs_a_live_board_check(conn, monkeypatch):
    no_reflection(monkeypatch)
    s = script(wise_suggestion(board="wise-invented"))
    llm = ScriptedLLM(s)
    stats = agent.run(conn, llm, store.load_profile(conn), tavily_key="test-key", http=http(),
                      registers=registers())
    assert stats["proposed"] == 0 and any("wasn't checked with find_board" in d for d in stats["dropped"])


@needs_db
def test_researched_leads_are_skipped_and_rejections_are_remembered(conn, monkeypatch):
    no_reflection(monkeypatch)
    agent.run(conn, ScriptedLLM(script(wise_suggestion())), store.load_profile(conn), tavily_key="test-key",
              http=http(), registers=registers())
    [p] = agent.proposals(conn)
    agent.decide(conn, p["id"], False, "Not my kind of company: crypto-adjacent")

    s = signals.gather(conn, overrides.effective_companies(overrides.active(conn)), cfg())
    assert "company:wise" in s["researched_recently"] and s["unwatched_alert_companies"] == []
    assert s["rejected"][0]["reason"].startswith("Not my kind of company")

    # next week the planner proposes Wise again; it is skipped without any research
    again = ScriptedLLM({Plan: [Plan(leads=[agent.Lead(kind="company", subject="Wise", why="again")])]})
    stats = agent.run(conn, again, store.load_profile(conn), tavily_key="test-key", http=http(),
                      registers=registers())
    assert stats["leads"] == 0 and stats["proposed"] == 0
    assert memory.seen(conn, "scout.proposal_rejected", str(p["id"]))


@needs_db
def test_daily_run_uses_approved_changes(conn, monkeypatch):
    oid = overrides.add(conn, "role", {"query": "decision scientist"})
    conn.commit()
    c = overrides.effective_search()
    assert "decision scientist" in c.queries
    overrides.switch_off(conn, oid)
    conn.commit()
    assert "decision scientist" not in overrides.effective_search().queries


def test_models_that_refuse_forced_tool_calls_are_asked_instead(monkeypatch):
    """Sonnet 5.5 rejects tool_choice "tool"; the wrapper retries with "auto" and remembers."""
    import anthropic

    from achilles import llm as llm_mod

    monkeypatch.setattr(llm_mod, "NO_FORCED_TOOL", set())
    seen = []

    class Messages:
        def create(self, **p):
            seen.append((p["tool_choice"]["type"], p["messages"][0]["content"].endswith(llm_mod.TOOL_NUDGE)))
            if p["tool_choice"]["type"] == "tool":
                raise anthropic.BadRequestError(
                    "tool_choice: type \"tool\" and \"any\" are not supported for this model",
                    response=httpx.Response(400, request=httpx.Request("POST", "https://api.anthropic.com")),
                    body=None)
            block = type("B", (), {"type": "tool_use", "input": {"ranked": []}})()
            use = type("U", (), {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 0,
                                 "cache_creation_input_tokens": 0})()
            return type("R", (), {"content": [block], "usage": use})()

    client = llm_mod.AnthropicLLM.__new__(llm_mod.AnthropicLLM)
    client.client = type("C", (), {"messages": Messages()})()
    out, _ = client.structured(system="s", prompt="p", schema=Judgement, role="smart")
    out2, _ = client.structured(system="s", prompt="p", schema=Judgement, role="smart")
    assert out.ranked == [] and out2.ranked == []
    assert seen == [("tool", False), ("auto", True), ("auto", True)]      # forced is tried once only


@needs_db
def test_a_failed_judge_keeps_the_verified_suggestions(conn, monkeypatch):
    no_reflection(monkeypatch)
    s = script(wise_suggestion())

    def broken(prompt):
        raise RuntimeError("model unavailable")
    s[Judgement] = [broken]
    stats = agent.run(conn, ScriptedLLM(s), store.load_profile(conn), tavily_key="test-key", http=http(),
                      registers=registers())
    assert stats["proposed"] == 1 and "model unavailable" in stats["judge_error"]


# ---- her own leads ---------------------------------------------------------------------------

@needs_db
def test_leads_queue_add_dedupe_and_remove(conn):
    rid, created = requests.add(conn, "  Revolut  ", "a friend says they hire ML people")
    assert created and requests.queued(conn)[0]["text"] == "Revolut"
    with conn.cursor() as cur:
        cur.execute("SELECT fingerprint FROM jobs LIMIT 1")
        fp = cur.fetchone()[0]
    a, new_a = requests.more_like_this(conn, fp)
    b, new_b = requests.more_like_this(conn, fp)       # the same job twice keeps one entry
    assert new_a and not new_b and a == b
    assert requests.queued(conn)[1]["text"].startswith("More like this: ML Engineer")
    requests.remove(conn, rid)
    assert [r["id"] for r in requests.queued(conn)] == [a]
    with pytest.raises(ValueError):
        requests.add(conn, "   ")


def test_her_leads_are_never_cut_by_the_top_ten():
    own = [{"lead": {"origin": "scout"}, "s": {"t": i}, "rationale": ""} for i in range(12)]
    hers = [{"lead": {"origin": "user"}, "s": {"t": 100 + i}} for i in range(3)]
    kept = agent.Scout._keep(own + hers[:1], own + hers)     # the judge only ranked one of hers
    assert sum(k["lead"]["origin"] == "scout" for k in kept) == agent.MAX_PROPOSALS
    assert sum(k["lead"]["origin"] == "user" for k in kept) == 3
    assert [k["rank"] for k in kept[:3]] == [1, 2, 3] and kept[-1]["rank"] is None


def user_script() -> dict:
    s = script(wise_suggestion())
    s[Expansion] = [lambda prompt: Expansion(items=[
        RequestLeads(request_id=int(re.search(r"\[(\d+)\] Wise", prompt).group(1)),
                     leads=[agent.Lead(kind="company", subject="Wise", country="gb", why="she named it")]),
        RequestLeads(request_id=int(re.search(r"\[(\d+)\] a smaller", prompt).group(1)),
                     leads=[agent.Lead(kind="city", subject="Leeds", country="gb", why="matches her idea")]),
    ])]
    # Haiku's own plan repeats Wise (must be skipped) and adds a role
    s[Plan] = [lambda prompt: (
        "Already being researched this week because she asked" in prompt and "company: Wise" in prompt
    ) and Plan(leads=[agent.Lead(kind="company", subject="Wise", why="alerts"),
                      agent.Lead(kind="role", subject="Decision scientist", why="close to likes")])]
    s[Step] = [
        # her lead 1: Wise -> suggest
        Step(thought="find their careers page", action="web_search", arg="Wise careers machine learning"),
        Step(thought="read it", action="fetch_page", arg=CAREERS),
        Step(thought="check the board", action="find_board", arg="greenhouse wise", arg2="Wise"),
        Step(thought="good board", action="suggest", suggestion=wise_suggestion()),
        # her lead 2: Leeds -> drop
        Step(thought="too few relevant jobs in Leeds", action="drop"),
        # Scout's own role lead -> suggestion with an invented quote (fact-check fails)
        Step(thought="look for evidence", action="web_search", arg="decision scientist jobs London"),
        Step(thought="suggest", action="suggest", suggestion=Suggestion(
            title="Search for decision scientist roles", role="decision scientist", reason="close",
            evidence_url=NEWS, evidence_quote="decision scientist roles are booming across London")),
    ]
    s[Judgement] = [Judgement(ranked=[Ranked(id=0, keep=False, rationale="Fine, but similar to Monzo.")])]
    return s


@needs_db
def test_her_leads_go_first_with_their_own_budget_and_always_get_an_answer(conn, monkeypatch):
    no_reflection(monkeypatch)
    wise, _ = requests.add(conn, "Wise")
    idea, _ = requests.add(conn, "a smaller UK city with ML jobs", "I'd move for the right team")
    conn.commit()
    llm = ScriptedLLM(user_script())
    stats = agent.run(conn, llm, store.load_profile(conn), tavily_key="test-key", http=http(), registers=registers())
    assert [c[0] for c in llm.calls[:3]] == ["Expansion", "Plan", "Step"]        # hers are expanded first
    assert stats["your_leads"] == 2 and stats["leads"] == 1                      # Scout's duplicate Wise skipped
    assert stats["proposed_from_your_leads"] == 1 and stats["your_leads_answered"] == 2

    [p] = agent.proposals(conn)          # kept although the judge said keep=False: it's hers
    assert p["origin"] == "user" and p["request_text"] == "Wise" and p["rationale"].startswith("Fine")
    status = {r["id"]: r for r in requests.listing(conn)}
    assert status[wise]["status"] == "suggested" and status[wise]["proposal_ids"] == [p["id"]]
    assert status[idea]["status"] == "dropped" and "Leeds: dropped: too few relevant jobs" in status[idea]["outcome"]
    assert requests.queued(conn) == []
    assert memory.seen(conn, "scout.lead_suggested", str(wise))


@needs_db
def test_her_leads_add_budget_on_top_of_scouts(conn):
    for t in ("Wise", "Monzo"):
        requests.add(conn, t)
    llm = ScriptedLLM({Expansion: [lambda prompt: Expansion(items=[
        RequestLeads(request_id=int(m), leads=[agent.Lead(kind="company", subject=f"Co {m}", why="asked")])
        for m in re.findall(r"\[(\d+)\]", prompt)])]})
    scout = agent.Scout(conn, llm, store.load_profile(conn), tavily_key="test-key", http=http(),
                        registers=registers())
    out = scout.expand({})
    assert len(out["user_leads"]) == 2
    assert scout.tools.budget.searches == 40 + 2 * agent.PER_USER_LEAD["searches"]
    assert round(scout.max_cost, 2) == round(agent.MAX_COST_USD + 2 * agent.PER_USER_LEAD["cost_usd"], 2)


@needs_db
def test_an_idea_that_cant_become_a_lead_gets_a_clear_answer(conn, monkeypatch):
    no_reflection(monkeypatch)
    rid, _ = requests.add(conn, "something vague")
    conn.commit()
    llm = ScriptedLLM({Expansion: [Expansion(items=[RequestLeads(request_id=rid, leads=[])])],
                       Plan: [Plan(leads=[])]})
    agent.run(conn, llm, store.load_profile(conn), tavily_key="test-key", http=http(), registers=registers())
    [r] = requests.listing(conn)
    assert r["status"] == "dropped" and r["outcome"].startswith("Couldn't turn this into")
