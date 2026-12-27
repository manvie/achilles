"""Job cards. Offline checks first; the batch flow needs a throwaway Postgres."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import psycopg
import pytest

from achilles import cards, db, memory
from achilles.cards import JobCard, Reason
from achilles.llm import Usage
from achilles.match import Blocker
from achilles.models import Job
from achilles.profile import review, store
from test_match_letters import ADVERT, draft

ROOT = Path(__file__).resolve().parents[1]
JOB = {"fingerprint": "f1", "title": "ML Engineer", "company": "Beta Bank", "location": "Leeds",
       "description": ADVERT.text + "\nHybrid: 3 days a week in our Leeds office. Fast-paced environment. "
                                    "We invest in mentoring and a learning budget."}


def profile():
    return review.from_yaml((ROOT / "examples" / "sample_profile.yaml").read_text())


def card(**kw) -> JobCard:
    base = dict(industry="banking", work_mode="hybrid", work_mode_quote="3 days a week in our Leeds office",
                office_days="3 days a week, Leeds", salary="£70,000 to £85,000", sponsorship="offered",
                sponsorship_quote="We offer visa sponsorship", selection_stages="screening call, take-home, panel",
                culture_signals=["We invest in mentoring and a learning budget"], red_flags=["Fast-paced environment"],
                requirements=draft().requirements, cv_version="CV: ML Engineer",
                good_match=[Reason(text="Built a ticket classifier at scale", fact_ids=["acme-ticket-router"])],
                bad_match=[Reason(text="No PyTorch in her facts")])
    base.update(kw)
    return JobCard(**base)


# ---- offline -------------------------------------------------------------------------

def test_a_good_card_passes_and_gets_a_verdict():
    c, m, status = cards.check_card(card(), JOB, profile())
    assert status == "new" and m.verdict == "Apply (stretch)" and m.score == 63
    assert c.salary == "£70,000 to £85,000" and c.red_flags == ["Fast-paced environment"]


def test_invented_details_are_removed():
    c, m, _ = cards.check_card(card(salary="£120,000", culture_signals=["unlimited holiday"],
                                    sponsorship_quote="we sponsor everyone",
                                    good_match=[Reason(text="x", fact_ids=["no-such-fact"])]), JOB, profile())
    assert c.salary == "" and c.culture_signals == []
    assert c.sponsorship == "not_stated" and c.good_match[0].fact_ids == []


def test_fully_remote_jobs_are_set_aside_and_blockers_mean_skip():
    remote = dict(JOB, description=JOB["description"] + "\nThis is a fully remote role.")
    _, _, status = cards.check_card(card(work_mode="remote", work_mode_quote="This is a fully remote role"),
                                    remote, profile())
    assert status == "filtered_remote"
    german = dict(JOB, description=JOB["description"] + "\nFluent German is required.")
    _, m, _ = cards.check_card(card(blockers=[Blocker(kind="language", quote="Fluent German is required")]),
                               german, profile())
    assert m.verdict == "Skip"


def test_cost_counts_cache_and_batch_discounts():
    plain = Usage("claude-haiku-5-5", input_tokens=5000, output_tokens=500)
    cached_batch = Usage("claude-haiku-5-5", input_tokens=1000, output_tokens=500, cache_read=4000, batch=True)
    assert round(plain.cost_usd, 6) == 0.00075
    assert round(cached_batch.cost_usd, 6) == round((1000 * 0.1 + 4000 * 0.01 + 500 * 0.5) / 1e6 / 2, 6)


# ---- with Postgres -----------------------------------------------------------------------

DB_URL = os.environ.get("ACHILLES_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not DB_URL, reason="set ACHILLES_TEST_DATABASE_URL to a throwaway database")


class FakeBatchLLM:
    """Stands in for AnthropicLLM: params, submit_batch, batch_ended, batch_results, structured."""

    def __init__(self, cards_by_title: dict, ended_after: int = 0):
        self.cards, self.ended_after, self.polls, self.submitted, self.sync_calls = cards_by_title, ended_after, 0, [], []

    def params(self, *, system, prompt, schema, role="fast", max_tokens=8000, cache_system=False):
        assert cache_system  # cards always cache the instructions and evidence bank
        return {"prompt": prompt}

    def submit_batch(self, requests):
        self.submitted = requests
        return "batch_1"

    def batch_ended(self, batch_id):
        self.polls += 1
        return self.polls > self.ended_after

    def _card_for(self, prompt):
        return next(c for title, c in self.cards.items() if title in prompt)

    def batch_results(self, batch_id, schema):
        usage = Usage("claude-haiku-5-5", 1000, 400, cache_read=3500, batch=True)
        return {cid: (self._card_for(p["prompt"]), usage, "") for cid, p in self.submitted}

    def structured(self, *, system, prompt, schema, role="fast", max_tokens=8000, cache_system=False):
        self.sync_calls.append(cache_system)
        return self._card_for(prompt), Usage("claude-haiku-5-5", 1000, 400, cache_read=3500)


def job(title, description, **kw):
    return Job(source="greenhouse:x", external_id=title, company=kw.get("company", "Beta Bank"), title=title,
               location="Leeds, UK", country="gb", url=f"https://example.com/{title}", description=description,
               posted_at=datetime.now(timezone.utc))


@pytest.fixture
def conn(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    with psycopg.connect(DB_URL) as c, c.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS schema_version, scout_requests, scout_proposals, config_overrides, events, lessons, profile_meta, profile_changes, profile_sources, facts, "
                    "fact_history, matches, letters, jobs, runs, card_batches CASCADE")
    c = db.connect()
    review.import_yaml(c, ROOT / "examples" / "sample_profile.yaml")
    db.store(c, [job("ML Engineer", JOB["description"]),
                 job("Remote NLP Engineer", JOB["description"] + "\nThis is a fully remote role.", company="Gamma"),
                 job("Data Scientist", "", company="Delta"),                 # from an alert email: no description
                 job("Applied Scientist", JOB["description"], company="Epsilon"),
                 job("AI Engineer", JOB["description"], company="Zeta")])
    yield c
    c.close()


def fakes():
    good = card()
    return {"ML Engineer": good, "Applied Scientist": good, "AI Engineer": good,
            "Remote NLP Engineer": card(work_mode="remote", work_mode_quote="This is a fully remote role")}


@needs_db
def test_batch_is_submitted_collected_later_and_ranked(conn):
    p = store.load_profile(conn)
    llm = FakeBatchLLM(fakes(), ended_after=10)
    stats = cards.card_jobs(conn, llm, p, wait_minutes=0, poll_seconds=0)
    assert len(llm.submitted) == 4 and stats["unscored"] == 1 and stats["pending"] == 4
    assert cards.jobs_to_card(conn) == []  # jobs waiting in a batch aren't sent twice

    llm.ended_after = 0
    later = cards.collect_pending(conn, llm, p)
    assert later["carded"] == 4 and later["remote_set_aside"] == 1 and later["cost_usd"] > 0
    top = cards.daily(conn)
    assert len(top) == 3 and all(r["verdict"] == "Apply (stretch)" for r in top)
    assert top[0]["card"]["card"]["salary"] == "£70,000 to £85,000"
    assert [r["company"] for r in cards.unscored(conn)] == ["Delta"]
    assert memory.spend(conn, since=datetime(2000, 1, 1, tzinfo=timezone.utc)) > 0


@needs_db
def test_a_few_jobs_go_one_by_one_with_caching(conn):
    p = store.load_profile(conn)
    with conn.cursor() as cur:  # leave only two describable jobs
        cur.execute("UPDATE jobs SET status = 'dismissed' WHERE company IN ('Epsilon', 'Zeta')")
    conn.commit()
    llm = FakeBatchLLM(fakes())
    stats = cards.card_jobs(conn, llm, p)
    assert llm.submitted == [] and llm.sync_calls == [True, True] and stats["carded"] == 2


@needs_db
def test_decisions_are_logged_for_lessons(conn):
    p = store.load_profile(conn)
    cards.card_jobs(conn, FakeBatchLLM(fakes()), p, mode="sync")
    fp = cards.daily(conn)[0]["fingerprint"]
    cards.set_status(conn, fp, "applied")
    conn.commit()
    assert [r["fingerprint"] for r in cards.by_status(conn, "applied")] == [fp]
    assert memory.seen(conn, "main.job_applied", fp)


@needs_db
def test_feedback_hides_dislikes_logs_reasons_and_can_be_undone(conn):
    p = store.load_profile(conn)
    cards.card_jobs(conn, FakeBatchLLM(fakes()), p, mode="sync")
    fp = cards.daily(conn)[0]["fingerprint"]
    cards.give_feedback(conn, fp, "dislike", "Wrong seniority")
    conn.commit()
    assert fp not in [r["fingerprint"] for r in cards.daily(conn)]
    assert fp not in [r["fingerprint"] for r in cards.browse(conn)]
    hidden = [r for r in cards.browse(conn, show_hidden=True) if r["fingerprint"] == fp][0]
    assert (hidden["feedback"], hidden["feedback_reason"]) == ("dislike", "Wrong seniority")
    event = memory.events(conn, kinds=["main.job_disliked"])[0]
    assert event["payload"]["reason"] == "Wrong seniority" and event["payload"]["industry"] == "banking"

    cards.give_feedback(conn, fp, "clear")
    cards.give_feedback(conn, fp, "like")
    conn.commit()
    assert [r for r in cards.daily(conn) if r["fingerprint"] == fp][0]["feedback"] == "like"


@needs_db
def test_browse_filters_and_application_stages(conn):
    p = store.load_profile(conn)
    cards.card_jobs(conn, FakeBatchLLM(fakes()), p, mode="sync")
    assert {r["verdict"] for r in cards.browse(conn, verdicts=["Unscored"])} == {"Unscored"}
    assert [r["company"] for r in cards.browse(conn, text="Zeta")] == ["Zeta"]
    assert all(r["status"] != "filtered_remote" for r in cards.browse(conn))
    fp = cards.daily(conn)[0]["fingerprint"]
    cards.set_status(conn, fp, "applied")
    cards.set_status(conn, fp, "interviewing")
    conn.commit()
    assert [(r["fingerprint"], r["status"]) for r in cards.applications(conn)] == [(fp, "interviewing")]
    assert memory.seen(conn, "main.job_interviewing", fp)


def test_tidy_fixes_the_sloppy_answers_seen_in_real_runs():
    raw = json.loads(card().model_dump_json())
    raw.update(sponsorship='"not_stated"', contract="traineeship", people_manager='"individual_contributor"')
    del raw["work_mode"], raw["cv_version"]
    raw["tech_stack"] = '["Python", "SQL"]'
    raw["requirements"][0]["rating"] = "Strong"
    tidy = cards.JobCard.model_validate(raw)
    assert (tidy.sponsorship, tidy.contract, tidy.people_manager) == ("not_stated", "fixed_term",
                                                                      "individual_contributor")
    assert tidy.work_mode == "unclear" and tidy.cv_version == "" and tidy.tech_stack == ["Python", "SQL"]
    assert tidy.requirements[0].rating == "strong"
    with pytest.raises(Exception):  # no requirements at all can't be tidied: it gets re-asked
        cards.JobCard.model_validate({k: v for k, v in raw.items() if k != "requirements"})


@needs_db
def test_invalid_batch_results_are_asked_again_one_at_a_time(conn):
    class Sloppy(FakeBatchLLM):
        def batch_results(self, batch_id, schema):
            out = super().batch_results(batch_id, schema)
            first = next(iter(out))
            out[first] = (None, out[first][1], "invalid: requirements missing")
            return out

    p = store.load_profile(conn)
    llm = Sloppy(fakes())
    stats = cards.card_jobs(conn, llm, p, wait_minutes=0, poll_seconds=0)
    assert stats["carded"] == 4 and stats["retried"] == 1 and stats["failed"] == 0
    assert len(llm.sync_calls) == 1
