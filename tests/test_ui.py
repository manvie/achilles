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
            cur.execute("DROP TABLE IF EXISTS events, lessons, profile_meta, profile_changes, "
                        "profile_sources, facts, fact_history, jobs, runs CASCADE")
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
