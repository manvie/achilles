"""Headless tests of the web app against a throwaway Postgres (skipped without one)."""

import os
from pathlib import Path

import psycopg
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from achilles import memory  # noqa: E402
from achilles.profile import review, store  # noqa: E402
from achilles.profile.models import ProposedChange  # noqa: E402

DB_URL = os.environ.get("ACHILLES_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="set ACHILLES_TEST_DATABASE_URL to a throwaway database")
ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "src" / "achilles" / "ui" / "app.py")


@pytest.fixture
def seeded(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    with psycopg.connect(DB_URL) as c:
        with c.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS schema_version, scout_requests, scout_proposals, config_overrides, events, lessons, profile_meta, profile_changes, "
                        "profile_sources, facts, fact_history, jobs, runs, matches, letters CASCADE")
            cur.execute(memory.SCHEMA)
            cur.execute(store.SCHEMA)
        review.import_yaml(c, ROOT / "examples" / "sample_profile.yaml")
        proposed = store.load_profile(c).fact("acme-ticket-router").model_copy(
            update={"metrics": ["40,000 tickets a month", "93% accuracy"]})
        store.save_changes(c, None, [ProposedChange(kind="conflict", fact_id="acme-ticket-router",
                                                    proposed=proposed, evidence="93% accuracy",
                                                    reason="accuracy differs", source="CV: ML Engineer")])
    yield


def run() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def test_pb_tab_shows_profile_and_pending_change(seeded):
    at = run()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Live facts"] == "3" and metrics["Waiting for you"] == "1"
    assert any("Contradiction" in m.value for m in at.markdown)


def test_accepting_a_change_updates_the_fact(seeded):
    at = run()
    next(b for b in at.button if b.label == "Accept").click().run()
    assert not at.exception
    with psycopg.connect(DB_URL) as c:
        assert "93% accuracy" in store.load_profile(c).fact("acme-ticket-router").metrics
        assert memory.seen(c, "pb.change_accepted", "acme-ticket-router")
    assert {m.label: m.value for m in at.metric}["Waiting for you"] == "0"


def test_answering_an_open_question_adds_a_fact(seeded):
    at = run()
    at.text_input(key="qa0").input("Used PyTorch for two NLP models")  # form: sent on submit
    next(b for b in at.button if b.label == "Save as fact").click().run()
    assert not at.exception
    with psycopg.connect(DB_URL) as c:
        p = store.load_profile(c)
        assert p.open_questions == []
        assert any(f.claim == "Used PyTorch for two NLP models" for f in p.facts)


def test_editing_a_fact_saves_a_new_version(seeded):
    at = run()
    at.text_area(key="claim-acme-ticket-router").input("Built a ticket router.")  # sent on submit
    next(b for b in at.button if b.label == "Save changes" and b.form_id == "f-acme-ticket-router").click().run()
    assert not at.exception
    with psycopg.connect(DB_URL) as c, c.cursor() as cur:
        cur.execute("SELECT version, data->>'claim' FROM facts WHERE id = 'acme-ticket-router'")
        assert cur.fetchone() == (2, "Built a ticket router.")


def test_cl_tab_checks_fit_writes_and_approves(seeded, monkeypatch, tmp_path):
    from achilles import llm as llm_module
    from test_match_letters import ADVERT, draft, letter

    fake = llm_module.FakeLLM(draft(), letter(), {"unsupported": []})
    monkeypatch.setattr(llm_module, "AnthropicLLM", lambda: fake)
    monkeypatch.setenv("ACHILLES_PRIVATE_DIR", str(tmp_path))
    with psycopg.connect(DB_URL) as c, c.cursor() as cur:
        from achilles import letters as letters_module, match as match_module
        cur.execute(match_module.SCHEMA)
        cur.execute(letters_module.SCHEMA)

    at = run()
    advert_box = next(t for t in at.text_area if t.label == "Advert text")
    advert_box.input(ADVERT.text)
    next(b for b in at.button if b.label == "Check fit").click().run()
    assert not at.exception, at.exception
    assert any("Apply (stretch)" in w.value for w in at.warning)

    next(b for b in at.button if b.label == "Write cover letter").click().run()
    assert not at.exception, at.exception
    letter_box = next(t for t in at.text_area if t.label == "Letter (edit freely)")
    assert "40,000 tickets a month" in letter_box.value

    next(b for b in at.button if b.label == "Approve and create files").click().run()
    assert not at.exception, at.exception
    assert any("Calibri" in s.value for s in at.success)
    assert len(list(tmp_path.glob("letters/*.docx"))) == 1 and len(list(tmp_path.glob("letters/*.pdf"))) == 1


def test_main_tab_shows_the_daily_ten_and_records_decisions(seeded, monkeypatch):
    from achilles import cards, db
    from test_cards import FakeBatchLLM, fakes, job, JOB

    with db.connect() as c:
        db.store(c, [job("ML Engineer", JOB["description"]), job("AI Engineer", JOB["description"], company="Zeta"),
                     job("Data Scientist", "", company="Delta")])
        cards.card_jobs(c, FakeBatchLLM(fakes()), store.load_profile(c), mode="sync")
        c.commit()
    at = run()
    assert {m.label: m.value for m in at.metric}["Today's matches"] == "2"
    assert any("Apply (stretch)" in w.value for w in at.warning)
    assert any("£70,000 to £85,000" in m.value for m in at.markdown)
    next(b for b in at.button if b.label == "Applied").click().run()
    assert not at.exception, at.exception
    assert {m.label: m.value for m in at.metric}["Today's matches"] == "1"
    with psycopg.connect(DB_URL) as c:
        assert len(cards.by_status(c, "applied")) == 1


def _carded_app(monkeypatch):
    from achilles import cards, db
    from test_cards import FakeBatchLLM, fakes, job, JOB

    with db.connect() as c:
        db.store(c, [job("ML Engineer", JOB["description"]), job("AI Engineer", JOB["description"], company="Zeta"),
                     job("Data Scientist", "", company="Delta")])
        cards.card_jobs(c, FakeBatchLLM(fakes()), store.load_profile(c), mode="sync")
        c.commit()
    return run()


def test_like_and_dislike_with_a_reason(seeded, monkeypatch):
    from achilles import cards

    at = _carded_app(monkeypatch)
    next(b for b in at.button if b.label == "Like").click().run()
    assert not at.exception, at.exception
    assert any(b.label == "Liked" for b in at.button)

    why = next(r for r in at.radio if r.key and r.key.startswith("fb-why-top-"))
    why.set_value("Agency or spam")
    next(b for b in at.button if b.key == "fb-dis-" + why.key[len("fb-why-"):]).click().run()
    assert not at.exception, at.exception
    with psycopg.connect(DB_URL) as c:
        hidden = [r for r in cards.browse(c, show_hidden=True) if r["feedback"] == "dislike"]
        assert len(hidden) == 1 and hidden[0]["feedback_reason"] == "Agency or spam"
        assert {m.label: m.value for m in at.metric}["Today's matches"] == "1"


def test_all_jobs_and_applications_views(seeded, monkeypatch):
    at = _carded_app(monkeypatch)
    at.radio(key="main-view").set_value("All jobs").run()
    assert not at.exception, at.exception
    assert any("3 job(s) shown" in c.value for c in at.caption)
    next(b for b in at.button if b.key and b.key.startswith("fb-app-all-")).click().run()
    at.radio(key="main-view").set_value("My applications").run()
    assert not at.exception, at.exception
    stage = next(s for s in at.selectbox if s.key and s.key.startswith("app-stage"))
    stage.set_value("interviewing").run()
    assert not at.exception, at.exception
    assert any("Interviewing: 1" in c.value for c in at.caption)


def test_advert_links_always_offer_a_search():
    from achilles.ui.links import advert_links

    both = advert_links({"title": "AI Lead", "company": "Acme", "url": "https://www.arbeitnow.com/jobs/x-1"})
    assert "Open the advert" in both and "google.com/search?q=%22AI+Lead%22+Acme+job" in both
    assert "Open the advert" not in advert_links({"title": "AI Lead", "company": "Acme", "url": ""})


def test_scout_suggestions_can_be_approved_and_switched_off(seeded):
    import json as _json

    from achilles import db
    from achilles.scout import overrides

    with db.connect() as c:
        with c.cursor() as cur:
            cur.execute("""INSERT INTO scout_proposals (run_id, kind, title, change, reason, rationale, evidence_url,
                           evidence_quote, facts, rank) VALUES ('r1', 'company', 'Watch Wise''s Greenhouse board', %s,
                           'Fraud ML in London.', 'Fits her background.', 'https://wise.com/careers',
                           'We are hiring machine learning engineers', %s, 1)""",
                        (_json.dumps({"name": "Wise", "ats": "greenhouse", "slug": "wise"}),
                         _json.dumps({"roles": 2, "relevant": 1, "in_her_cities": 1, "examples": ["MLE (London)"],
                                      "sponsor": {"gb": "listed as 'Wise Payments Limited'"}})))
        c.commit()
    at = run()
    at.radio(key="main-view").set_value("Scout's suggestions (1)").run()
    assert not at.exception, at.exception
    assert any("1 of 2 open roles fit your titles" in m.value for m in at.markdown)
    next(b for b in at.button if b.label == "Approve").click().run()
    assert not at.exception, at.exception
    with psycopg.connect(DB_URL) as c:
        assert [o["value"]["slug"] for o in overrides.active(c)] == ["wise"]
    at.radio(key="main-view").set_value("Scout's suggestions").run()
    next(b for b in at.button if b.label == "Stop").click().run()
    assert not at.exception, at.exception
    with psycopg.connect(DB_URL) as c:
        assert overrides.active(c) == []


def test_suggest_a_lead_and_find_more_like_this(seeded, monkeypatch):
    from achilles.scout import requests

    at = _carded_app(monkeypatch)
    next(b for b in at.button if b.key and b.key.startswith("fb-more-top-")).click().run()
    assert not at.exception, at.exception

    at.radio(key="main-view").set_value("Scout's suggestions").run()
    assert not at.exception, at.exception
    at.text_input[0].set_value("fintechs in Amsterdam with ML teams")
    at.text_input[1].set_value("I like payments")
    next(b for b in at.button if b.label == "Add to Scout's queue").click().run()
    assert not at.exception, at.exception
    with psycopg.connect(DB_URL) as c:
        texts = [r["text"] for r in requests.queued(c)]
    assert texts[0].startswith("More like this: ") and texts[1] == "fintechs in Amsterdam with ML teams"
    assert any("Waiting for Sunday" in m.value and "Amsterdam" in m.value for m in at.markdown)

    next(b for b in at.button if b.label == "Add to Scout's queue").click().run()   # empty form
    assert any("Type a company" in e.value for e in at.error)
    next(b for b in at.button if b.label == "Remove").click().run()
    with psycopg.connect(DB_URL) as c:
        assert len(requests.queued(c)) == 1
