"""Matcher and cover letters. Offline tests first; the last block needs a throwaway Postgres."""

import os
from pathlib import Path

import psycopg
import pytest

from achilles import letters, match, memory
from achilles.letters import LetterDraft, Paragraph, Sentence
from achilles.llm import FakeLLM
from achilles.match import Advert, Blocker, MatchDraft, Requirement
from achilles.profile import review, store

ROOT = Path(__file__).resolve().parents[1]
ADVERT = Advert(title="ML Engineer", company="Beta Bank", text="""
Beta Bank is building NLP tools that help support teams answer customers faster.
Essential: experience building NLP classifiers in production.
Essential: strong Python.
Essential: experience with PyTorch.
Nice to have: demand forecasting.
We offer visa sponsorship. Interviews: a screening call, a take-home task and a final panel.
Salary £70,000 to £85,000. Based in Leeds.
""" * 2)


def profile():
    return review.from_yaml((ROOT / "examples" / "sample_profile.yaml").read_text())


def req(text, quote, rating, ids=(), essential=True):
    return Requirement(text=text, essential=essential, quote=quote, rating=rating, fact_ids=list(ids), note="")


def draft(**kw) -> MatchDraft:
    base = dict(title="ML Engineer", company="Beta Bank", location="Leeds", cv_version="CV: ML Engineer",
                sponsorship="offered", interview_process="screening call, take-home, panel",
                requirements=[
                    req("NLP classifiers in production", "experience building NLP classifiers in production",
                        "strong", ["acme-ticket-router"]),
                    req("Python", "strong Python", "strong", ["acme-ticket-router"]),
                    req("PyTorch", "experience with PyTorch", "gap"),
                    req("Forecasting", "demand forecasting", "partial", ["acme-forecast-pilot"], essential=False),
                ])
    base.update(kw)
    return MatchDraft(**base)


# ---- matcher, offline ---------------------------------------------------------

def test_score_and_verdict_are_computed_by_rule():
    m = match.check(draft(), profile(), ADVERT)
    # essential: (1 + 1 + 0) / 3 = 0.667 -> 53.3; desirable: 0.5 -> 10; total 63
    assert m.score == 63 and m.verdict == "Apply (stretch)"
    assert [r.text for r in m.strengths] == ["NLP classifiers in production", "Python"]
    assert [r.text for r in m.gaps] == ["PyTorch"]
    assert "Interview: screening call" in m.summary()


def test_invented_quotes_and_facts_are_removed():
    d = draft(requirements=[
        req("Kubernetes", "must know Kubernetes", "strong", ["acme-ticket-router"]),   # quote not in advert
        req("Python", "strong Python", "strong", ["no-such-fact"]),                     # fact doesn't exist
    ], cv_version="CV: Invented")
    m = match.check(d, profile(), ADVERT)
    assert m.dropped == 1 and len(m.draft.requirements) == 1
    assert m.draft.requirements[0].rating == "partial" and m.draft.requirements[0].fact_ids == []
    assert m.draft.cv_version == "CV: ML Engineer"  # unknown CV name -> a real one


def test_sponsorship_refused_means_skip_whatever_the_score():
    advert = ADVERT.model_copy(update={"text": ADVERT.text + "\nWe cannot offer visa sponsorship for this role."})
    d = draft(sponsorship="not_offered", blockers=[Blocker(kind="sponsorship", quote="cannot offer visa sponsorship")])
    m = match.check(d, profile(), advert)
    assert m.verdict == "Skip" and m.draft.blockers[0].kind == "sponsorship"


# ---- letters, offline ----------------------------------------------------------

FILLER = ("I would bring the same care for the people who use what I build, and I enjoy turning a messy "
          "problem into a tool that teams trust and use every day without fuss.")


def letter(candidate_text="I built a support-ticket classifier that routes 40,000 tickets a month to the right team.",
           ids=("acme-ticket-router",), extra=()) -> LetterDraft:
    paras = [Paragraph(sentences=[Sentence(text="Beta Bank's work on helping support teams answer customers "
                                                "faster is exactly the kind of problem I like.", about="company")]),
             Paragraph(sentences=[Sentence(text=candidate_text, about="candidate", fact_ids=list(ids)), *extra]),
             Paragraph(sentences=[Sentence(text=FILLER, about="other") for _ in range(7)]),
             Paragraph(sentences=[Sentence(text="I would welcome the chance to talk.", about="other")])]
    return LetterDraft(paragraphs=paras)


def rules(d: LetterDraft, openings=()):
    return letters.check_rules(d.sentences(), d.text(), profile(), ADVERT, list(openings))


def test_a_supported_letter_passes():
    d = letter()
    assert 250 <= len(d.text().split()) <= 350
    assert rules(d) == []


def test_rule_checks_catch_invented_numbers_and_never_say_words():
    assert any("50,000" in p for p in rules(letter("I built a classifier routing 50,000 tickets a month.")))
    assert any("must never say" in p for p in rules(letter("I built a demand-forecasting pilot for 12 stores.",
                                                           ids=("acme-forecast-pilot",))))
    assert any("cites no known fact" in p for p in rules(letter("I led a team of ten.", ids=())))
    extra = [Sentence(text="I would need visa sponsorship.", about="other")]
    assert any("visa" in p.lower() for p in rules(letter(extra=extra)))
    assert any("Stock phrase" in p for p in rules(letter(extra=[Sentence(text="I am passionate about NLP.", about="other")])))
    assert any("opening" in p for p in rules(letter(), openings=["Beta Bank's work on helping support teams answer customers faster is exactly the kind of problem I like"]))


def test_files_are_written_in_calibri(tmp_path):
    from docx import Document

    text = letter().text()
    letters.write_docx(tmp_path / "l.docx", text, profile(), "Dear Hiring Manager,")
    note = letters.write_pdf(tmp_path / "l.pdf", text, profile(), "Dear Hiring Manager,")
    doc = Document(tmp_path / "l.docx")
    assert doc.styles["Normal"].font.name == "Calibri"
    assert doc.paragraphs[0].text == "Alex Example" and doc.paragraphs[-1].text == "Alex Example"
    assert (tmp_path / "l.pdf").read_bytes()[:4] == b"%PDF" and note


# ---- with Postgres ----------------------------------------------------------------

DB_URL = os.environ.get("ACHILLES_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not DB_URL, reason="set ACHILLES_TEST_DATABASE_URL to a throwaway database")


@pytest.fixture
def conn():
    c = psycopg.connect(DB_URL)
    with c.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS schema_version, scout_requests, scout_proposals, config_overrides, events, lessons, profile_meta, profile_changes, profile_sources, "
                    "facts, fact_history, matches, letters CASCADE")
        for schema in (memory.SCHEMA, store.SCHEMA, match.SCHEMA, letters.SCHEMA):
            cur.execute(schema)
    review.import_yaml(c, ROOT / "examples" / "sample_profile.yaml")
    yield c
    c.rollback()
    c.close()


@needs_db
def test_assess_saves_and_never_pays_twice_for_one_advert(conn):
    p = store.load_profile(conn)
    mid, m = match.assess(conn, FakeLLM(draft()), p, ADVERT)
    mid2, m2 = match.assess(conn, FakeLLM(), p, ADVERT)  # an empty FakeLLM would fail if called
    assert mid == mid2 and m2.verdict == m.verdict
    assert memory.seen(conn, "main.match_made", ADVERT.sha[:12])


@needs_db
def test_write_revises_until_clean_then_versions_edits_and_approval(conn, tmp_path):
    p = store.load_profile(conn)
    mid, m = match.assess(conn, FakeLLM(draft()), p, ADVERT)
    bad, good = letter("I built a classifier routing 90,000 tickets a month."), letter()
    llm = FakeLLM(bad, {"unsupported": []}, good, {"unsupported": []})
    first = letters.write(conn, llm, p, mid, m, ADVERT)
    assert first.problems == [] and first.version == 1 and len(llm.prompts) == 4
    assert "90,000" in llm.prompts[2]  # the revision was told what to fix

    edited = letters.save_edit(conn, first, first.text.replace("I would welcome", "I'd welcome"), p, ADVERT)
    assert edited.version == 2 and edited.problems == []
    approved = letters.approve(conn, edited, p, m, out_dir=tmp_path)
    assert Path(approved.files["docx"]).exists() and Path(approved.files["pdf"]).exists()
    assert letters.history(conn)[0]["status"] == "approved"
    kinds = {e["kind"] for e in memory.events(conn, module="cl")}
    assert {"cl.letter_drafted", "cl.letter_edited", "cl.letter_approved"} <= kinds


@needs_db
def test_write_gives_up_after_two_revisions_and_shows_the_problems(conn):
    p = store.load_profile(conn)
    mid, m = match.assess(conn, FakeLLM(draft()), p, ADVERT)
    bad = letter("I built a classifier routing 90,000 tickets a month.")
    llm = FakeLLM(*[x for _ in range(3) for x in (bad, {"unsupported": []})])
    result = letters.write(conn, llm, p, mid, m, ADVERT)
    assert any("90,000" in x for x in result.problems)  # shown to her, not hidden
