"""PB and memory. The first block runs offline; the second needs a throwaway Postgres:
    ACHILLES_TEST_DATABASE_URL=postgresql://postgres@localhost:5432/achilles_test pytest
"""

import os
from pathlib import Path

import psycopg
import pytest

from achilles import memory
from achilles.llm import FakeLLM, inline_schema
from achilles.profile import extract, review, store
from achilles.profile.extract import Extraction, ExtractedItem
from achilles.profile.models import Fact, Profile
from achilles.profile.sources import contains, default_name, fingerprint

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample_profile.yaml"
CV_TEXT = """Alex Example, Machine Learning Engineer
Acme Retail, Mar 2021 - present
- Built a support-ticket classifier that routes 40,000 tickets a month to the right team (91% accuracy)
- Scoped a demand-forecasting pilot for 12 stores
- Cut model training cost by 35% by moving feature pipelines to Spark
""" + "Skills: Python, LightGBM, Spark, SQL. " * 5


def sample() -> Profile:
    return review.from_yaml(SAMPLE.read_text())


# ---- offline --------------------------------------------------------------

def test_sample_profile_loads_and_round_trips():
    p = sample()
    assert p.fact("acme-forecast-pilot").avoid == ["built", "deployed"]
    assert review.from_yaml(review.to_yaml(p)) == p


def test_fact_ids_must_be_slugs_and_unique():
    with pytest.raises(ValueError):
        Fact(id="Bad Id", kind="skill", claim="x")
    p = sample()
    with pytest.raises(ValueError):
        Profile(identity=p.identity, facts=[p.facts[0], p.facts[0]])


def test_evidence_text_marks_limits_and_hides_retired():
    p = sample()
    p.facts[0] = p.facts[0].model_copy(update={"status": "retired"})
    text = p.evidence_text()
    assert "acme-ml-engineer" not in text
    assert "never say: built; deployed" in text


def test_fingerprint_ignores_layout_and_names_from_files():
    assert fingerprint("Led a team\n\n of 7  •") == fingerprint("led a team of 7")
    assert default_name(Path("Manvie_Singh_CV_Applied_AI.pdf"), "cv") == "CV: Applied AI"
    assert default_name(Path("Profile.pdf"), "linkedin") == "LinkedIn"


def test_contains_survives_line_breaks_but_rejects_invented_quotes():
    assert contains("routes 40,000\ntickets a\nmonth", "routes 40,000 tickets a month")
    assert not contains(CV_TEXT, "routes 50,000 tickets a month")


def test_yaml_diff():
    old = sample()
    new = old.model_copy(deep=True)
    new.facts[1] = new.facts[1].model_copy(update={"metrics": ["40,000 tickets a month", "92% accuracy"]})
    del new.facts[2]
    new.facts.append(Fact(id="acme-spark", kind="achievement", claim="Moved pipelines to Spark."))
    assert review.diff(old, new) == [("update", "acme-ticket-router"), ("add", "acme-spark"),
                                     ("retire", "acme-forecast-pilot")]


def extraction(*items) -> Extraction:
    return Extraction(items=list(items))


def test_compare_sorts_items_and_guards_against_invention():
    p = sample()
    router = p.fact("acme-ticket-router")
    result = extraction(
        ExtractedItem(match="same", fact_id="acme-ticket-router",
                      evidence="routes 40,000 tickets a month to the right team"),
        ExtractedItem(match="new", fact_id="acme-spark-cost",
                      fact=Fact(id="acme-spark-cost", kind="achievement", status="verified",
                                claim="Cut model training cost by 35% by moving pipelines to Spark.",
                                metrics=["35%"]),
                      evidence="Cut model training cost by 35%"),
        ExtractedItem(match="conflict", fact_id="acme-ticket-router", reason="accuracy differs",
                      fact=router.model_copy(update={"metrics": ["40,000 tickets a month", "95% accuracy"]}),
                      evidence="95% accuracy"),  # not in the CV: must be dropped
    )
    confirmed, proposals, dropped = extract.compare(p, "CV: ML Engineer", CV_TEXT, result)
    assert confirmed == ["acme-ticket-router"] and dropped == 1
    add = next(c for c in proposals if c.kind == "add")
    assert add.proposed.status == "needs_confirmation" and add.proposed.sources == ["CV: ML Engineer"]
    # the first fact only had this CV as a source and the new version never mentions it
    missing = {c.fact_id for c in proposals if c.kind == "missing"}
    assert missing == {"acme-ml-engineer", "acme-forecast-pilot"}


def test_compare_gives_new_facts_unique_ids():
    p = sample()
    item = ExtractedItem(match="new", fact_id="acme-ticket-router",
                         fact=Fact(id="acme-ticket-router", kind="skill", claim="Spark"),
                         evidence="Skills: Python, LightGBM, Spark")
    _, proposals, _ = extract.compare(p, "LinkedIn", CV_TEXT, extraction(item))
    assert proposals[0].fact_id == "acme-ticket-router-2"


def test_inline_schema_has_no_refs():
    schema = inline_schema(Extraction.model_json_schema())
    assert "$ref" not in str(schema) and "$defs" not in schema


# ---- with Postgres --------------------------------------------------------

DB_URL = os.environ.get("ACHILLES_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not DB_URL, reason="set ACHILLES_TEST_DATABASE_URL to a throwaway database")


@pytest.fixture
def conn():
    c = psycopg.connect(DB_URL)
    with c.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS schema_version, scout_requests, scout_proposals, config_overrides, events, lessons, profile_meta, profile_changes, "
                    "profile_sources, facts, fact_history CASCADE")
        cur.execute(memory.SCHEMA)
        cur.execute(store.SCHEMA)
    yield c
    c.rollback()
    c.close()


@needs_db
def test_import_export_versions_and_events(conn, tmp_path):
    actions = review.import_yaml(conn, SAMPLE)
    assert ("add", "acme-ticket-router") in actions and ("meta", "identity") in actions
    assert review.import_yaml(conn, SAMPLE) == []  # nothing changed, nothing written

    edited = sample()
    edited.facts[1] = edited.facts[1].model_copy(update={"claim": "Built a ticket router."})
    del edited.facts[2]
    path = tmp_path / "p.yaml"
    path.write_text(review.to_yaml(edited))
    review.import_yaml(conn, path)

    p = store.load_profile(conn)
    assert p.fact("acme-ticket-router").claim == "Built a ticket router."
    assert p.fact("acme-forecast-pilot").status == "retired"  # retired, never deleted
    with conn.cursor() as cur:
        cur.execute("SELECT version FROM facts WHERE id = 'acme-ticket-router'")
        assert cur.fetchone()[0] == 2
    kinds = [e["kind"] for e in memory.events(conn, module="pb")]
    assert "pb.fact_update" in kinds and "pb.fact_retire" in kinds


@needs_db
def test_ingest_skips_unchanged_files_and_applies_decisions(conn, tmp_path):
    review.import_yaml(conn, SAMPLE)
    cv = tmp_path / "Alex_CV_ML_Engineer.txt"
    cv.write_text(CV_TEXT)
    llm = FakeLLM(extraction(
        ExtractedItem(match="same", fact_id="acme-ticket-router", evidence="Built a support-ticket classifier"),
        ExtractedItem(match="same", fact_id="acme-ml-engineer", evidence="Acme Retail, Mar 2021 - present"),
        ExtractedItem(match="same", fact_id="acme-forecast-pilot", evidence="Scoped a demand-forecasting pilot"),
        ExtractedItem(match="new", fact_id="acme-spark-cost", evidence="Cut model training cost by 35%",
                      fact=Fact(id="acme-spark-cost", kind="achievement", metrics=["35%"],
                                claim="Cut model training cost by 35% by moving pipelines to Spark.")),
    ))
    summary = extract.ingest(conn, llm, cv, kind="cv", name="CV: ML Engineer")
    assert summary["proposed"] == 1 and summary["confirmed"] == 3
    # the same file again: no model call at all
    assert extract.ingest(conn, FakeLLM(), cv, kind="cv", name="CV: ML Engineer") == \
        {"source": "CV: ML Engineer", "changed": False}

    [(cid, change)] = store.pending_changes(conn)
    store.decide_change(conn, cid, accept=True)
    assert store.load_profile(conn).fact("acme-spark-cost").status == "verified"
    assert memory.seen(conn, "pb.change_accepted", "acme-spark-cost")
    assert memory.spend(conn, since=memory.events(conn)[-1]["at"]) >= 0
    with pytest.raises(ValueError):
        store.decide_change(conn, cid, accept=True)  # already decided


@needs_db
def test_lessons_need_approval_and_real_evidence(conn):
    ids = [memory.log_event(conn, "main", "main.job_rated", f"job{i}",
                            {"rating": "down", "company_type": "consultancy"}) for i in range(4)]
    llm = FakeLLM({"lessons": [
        {"text": "Rank consultancy roles lower.", "rationale": "Rated down 4 times.", "evidence": ids},
        {"text": "Prefer startups.", "rationale": "Invented.", "evidence": [999991, 999992, 999993]},
    ]})
    created = memory.reflect(conn, llm, "main")
    assert len(created) == 1  # the lesson citing non-existent events was dropped
    assert memory.prompt_block(conn, "main") == ""  # proposed lessons do nothing yet

    memory.decide_lesson(conn, created[0], accept=True)
    assert "Rank consultancy roles lower." in memory.prompt_block(conn, "main")
    assert memory.prompt_block(conn, "cl") == ""  # lessons stay in their module
    memory.retire_lesson(conn, created[0], "no longer true")
    assert memory.prompt_block(conn, "main") == ""
    with pytest.raises(ValueError):
        memory.log_event(conn, "nonsense", "x")
