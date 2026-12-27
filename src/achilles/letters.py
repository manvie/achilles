"""CL: cover letters on demand, checked against the evidence bank, saved with every version.

Write → check → revise (at most twice) → the candidate edits and approves → Calibri .docx + .pdf.

The writer must cite the facts behind every sentence about the candidate. Code then checks what
can be checked by rule, so the model never marks its own work alone:
- every claim about her cites real facts;
- every number in a sentence appears in the facts it cites (or, for the company, in the advert);
- no "never say" wording of a cited fact appears;
- no visa or sponsorship talk, no contact details in the body, no stock phrases;
- 250 to 350 words; the opening is not a near-copy of a recent letter.
A cheap second model call then looks for claims the facts don't support.
"""

from __future__ import annotations

import difflib
import json
import re
from datetime import date
from pathlib import Path
from typing import Literal

import psycopg
from pydantic import BaseModel, Field

from achilles import memory
from achilles.config import env
from achilles.match import Advert, Match
from achilles.profile.models import Profile

MIN_WORDS, MAX_WORDS, MAX_REVISIONS = 250, 350, 2
STOCK_PHRASES = ["i am writing to express", "i am excited to apply", "passionate about", "thrilled",
                 "dynamic team", "fast-paced environment", "i believe i would be a great fit",
                 "perfect fit", "hit the ground running", "leverage my", "synergy", "proven track record"]
NUMBER = re.compile(r"\d[\d,.]*\s?%?\+?")

SCHEMA = """
CREATE TABLE IF NOT EXISTS letters (
    id          SERIAL PRIMARY KEY,
    match_id    INT,
    version     INT NOT NULL,
    text        TEXT NOT NULL,
    sentences   JSONB NOT NULL DEFAULT '[]',
    problems    JSONB NOT NULL DEFAULT '[]',
    instruction TEXT,
    status      TEXT NOT NULL DEFAULT 'draft',   -- draft | approved
    files       JSONB NOT NULL DEFAULT '{}',
    cost_usd    DOUBLE PRECISION NOT NULL DEFAULT 0,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS letters_match ON letters (match_id, version);
"""


class Sentence(BaseModel):
    text: str
    about: Literal["candidate", "company", "other"] = Field(
        description="candidate: a claim about her experience or skills. company: about the employer "
                    "or role. other: greetings, transitions, the close.")
    fact_ids: list[str] = Field(default_factory=list, description="Facts behind a candidate claim")


class Paragraph(BaseModel):
    sentences: list[Sentence]


class LetterDraft(BaseModel):
    paragraphs: list[Paragraph] = Field(description="3 or 4 paragraphs: why this role, two or three "
                                                    "matches with proof, a short close")

    def text(self) -> str:
        return "\n\n".join(" ".join(s.text.strip() for s in p.sentences) for p in self.paragraphs)

    def sentences(self) -> list[Sentence]:
        return [s for p in self.paragraphs for s in p.sentences]


class Unsupported(BaseModel):
    sentence: str = Field(description="The sentence, copied exactly")
    reason: str


class Review(BaseModel):
    unsupported: list[Unsupported] = Field(default_factory=list)


class Letter(BaseModel):
    id: int | None = None
    match_id: int | None = None
    version: int = 1
    text: str
    sentences: list[Sentence] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)
    status: str = "draft"
    files: dict[str, str] = Field(default_factory=dict)
    cost_usd: float = 0.0

    @property
    def words(self) -> int:
        return len(self.text.split())


WRITER = """You write cover letters for one candidate, in her voice: plain, warm, specific, British
English. It should read like a thoughtful person wrote it, not a template.

Structure: 3 or 4 short paragraphs, 250 to 350 words in total.
1. Why this role and team, using only what the advert says. No flattery.
2. Two or three of her strongest matches for this job's essential requirements, each with concrete
   proof and a number where the facts give one. Choose the best evidence; never list everything.
3. If an essential requirement is a gap, say briefly what her nearest real experience is. Otherwise skip it.
4. A short, confident close.

Hard rules:
- Every sentence about her must cite the facts it rests on, and say nothing the facts don't say.
  Copy numbers exactly as the facts give them. Respect each fact's "never say" list.
- Never mention visas, sponsorship or relocation.
- No greeting line, sign-off, name or contact details: the template adds those.
- Avoid stock phrases such as "passionate about", "I am writing to express", "proven track record"."""

REVIEWER = """You check a cover letter for claims about the candidate that her facts don't support.
For each sentence marked as a candidate claim, compare it with the facts it cites. Report a
sentence only if it states something those facts don't say: a different number, a bigger role,
a result that isn't there, or a skill not shown. Wording changes are fine. Report nothing if all
claims are supported."""


# ---- checks -----------------------------------------------------------------

def _fact_text(f) -> str:
    return " ".join(x for x in [f.claim, " ".join(f.metrics), f.title, f.employer, f.start, f.end] if x)


def _norm_num(n: str) -> str:
    return n.replace(",", "").replace(" ", "").rstrip(".")


def check_rules(draft_sentences: list[Sentence], text: str, profile: Profile, advert: Advert,
                recent_openings: list[str]) -> list[str]:
    facts = {f.id: f for f in profile.live_facts()}
    problems: list[str] = []
    words = len(text.split())
    if not MIN_WORDS <= words <= MAX_WORDS:
        problems.append(f"Length is {words} words; aim for {MIN_WORDS} to {MAX_WORDS}.")
    low = text.lower()
    for phrase in STOCK_PHRASES:
        if phrase in low:
            problems.append(f'Stock phrase: "{phrase}".')
    if re.search(r"\b(visa|sponsor\w*|relocat\w*)\b", low):
        problems.append("Mentions visas, sponsorship or relocation; leave that to the application form.")
    if re.search(r"[\w.+-]+@[\w-]+\.\w+|\+?\d[\d\s-]{9,}\d", text):
        problems.append("Contact details belong in the letterhead, not the body.")

    for s in draft_sentences:
        if s.about != "candidate":
            source = advert.text if s.about == "company" else ""
            for n in NUMBER.findall(s.text):
                if source and _norm_num(n) not in _norm_num(source):
                    problems.append(f'Number {n.strip()} is not in the advert: "{s.text}"')
            continue
        cited = [facts[i] for i in s.fact_ids if i in facts]
        if not cited:
            problems.append(f'Claim cites no known fact: "{s.text}"')
            continue
        evidence = _norm_num(" ".join(_fact_text(f) for f in cited))
        for n in NUMBER.findall(s.text):
            if _norm_num(n).rstrip("%+") not in evidence:
                problems.append(f'Number {n.strip()} is not in the cited facts: "{s.text}"')
        for f in cited:
            for phrase in f.avoid:
                core = re.sub(r"\s*\(.*?\)", "", phrase).strip().lower()
                if core and core in s.text.lower():
                    problems.append(f'Uses "{core}", which {f.id} must never say: "{s.text}"')

    opening = text.split(".")[0].lower()
    for prev in recent_openings:
        if difflib.SequenceMatcher(None, opening, prev.lower()).ratio() > 0.8:
            problems.append("The opening is nearly the same as a recent letter's; vary it.")
            break
    return problems


def check_text(text: str, profile: Profile, advert: Advert) -> list[str]:
    """Checks for a letter she edited by hand: sentences are no longer tagged, so numbers are
    checked against the whole evidence bank and the advert."""
    problems = check_rules([], text, profile, advert, [])
    pool = _norm_num(" ".join(_fact_text(f) for f in profile.live_facts()) + advert.text)
    for n in NUMBER.findall(text):
        if _norm_num(n).rstrip("%+") not in pool:
            problems.append(f"Number {n.strip()} appears in no fact and not in the advert.")
    return problems


# ---- writing ------------------------------------------------------------------

def _writer_prompt(profile: Profile, match: Match, advert: Advert, instruction: str,
                   previous: str = "", problems: list[str] | None = None) -> str:
    d = match.draft
    reqs = "\n".join(f"- [{'essential' if r.essential else 'desirable'}] {r.text}: {r.rating}"
                     f"{' via ' + ', '.join(r.fact_ids) if r.fact_ids else ''}" for r in d.requirements)
    parts = [f"Role: {d.title} at {d.company} ({d.location})", f"What the advert says about the team: {d.why_company}",
             f"Requirements and how she matches:\n{reqs}", f"Her evidence bank:\n{profile.evidence_text()}",
             f"Advert:\n<<<\n{advert.text[:12000]}\n>>>"]
    if previous:
        parts.append(f"Your previous draft:\n{previous}")
    if problems:
        parts.append("Fix every one of these problems:\n" + "\n".join(f"- {p}" for p in problems))
    if instruction:
        parts.append(f"Her instruction for this letter: {instruction}")
    return "\n\n".join(parts)


def _review(llm, profile: Profile, draft: LetterDraft) -> tuple[list[str], float]:
    facts = {f.id: f for f in profile.live_facts()}
    claims = [s for s in draft.sentences() if s.about == "candidate"]
    if not claims:
        return [], 0.0
    lines = []
    for s in claims:
        cited = "; ".join(f"[{i}] {facts[i].claim} ({', '.join(facts[i].metrics)})" for i in s.fact_ids if i in facts)
        lines.append(f"SENTENCE: {s.text}\nFACTS: {cited or 'none'}")
    review, usage = llm.structured(system=REVIEWER, prompt="\n\n".join(lines), schema=Review, role="fast")
    return [f'Not supported ({u.reason}): "{u.sentence}"' for u in review.unsupported], usage.cost_usd


def recent_openings(conn: psycopg.Connection, n: int = 10) -> list[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT ON (match_id) text FROM letters ORDER BY match_id, version DESC LIMIT %s", (n,))
        return [r[0].split(".")[0] for r in cur.fetchall()]


def write(conn: psycopg.Connection, llm, profile: Profile, match_id: int, match: Match, advert: Advert,
          instruction: str = "", base: Letter | None = None) -> Letter:
    """Draft (or redraft from `base`), check and revise up to twice, then save as a new version."""
    lessons = memory.prompt_block(conn, "cl")
    system = f"{WRITER}\n\n{lessons}" if lessons else WRITER
    openings = [o for o in recent_openings(conn) if not base or not base.text.startswith(o)]
    previous, problems, cost = (base.text if base else ""), [], 0.0
    draft = None
    for attempt in range(MAX_REVISIONS + 1):
        draft, usage = llm.structured(system=system, role="smart", schema=LetterDraft, max_tokens=4000,
                                      prompt=_writer_prompt(profile, match, advert, instruction, previous, problems))
        cost += usage.cost_usd
        memory.log_event(conn, "system", "system.llm_call", str(match_id), {"task": "cl.write", **usage.as_dict()})
        problems = check_rules(draft.sentences(), draft.text(), profile, advert, openings)
        unsupported, review_cost = _review(llm, profile, draft)
        cost += review_cost
        problems += unsupported
        if not problems:
            break
        previous = draft.text()

    with conn.cursor() as cur:
        cur.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM letters WHERE match_id = %s", (match_id,))
        version = cur.fetchone()[0]
    letter = Letter(match_id=match_id, version=version, text=draft.text(), sentences=draft.sentences(),
                    problems=problems, cost_usd=round(cost, 4))
    letter.id = _save(conn, letter, instruction)
    memory.log_event(conn, "cl", "cl.letter_drafted" if version == 1 else "cl.letter_revised", str(match_id),
                     {"letter_id": letter.id, "version": version, "problems": len(problems),
                      "instruction": instruction, "attempts": attempt + 1})
    return letter


def save_edit(conn: psycopg.Connection, base: Letter, text: str, profile: Profile, advert: Advert) -> Letter:
    """Her own edit becomes a new version. How much she changed is a signal for the weekly review."""
    letter = Letter(match_id=base.match_id, version=base.version + 1, text=text.strip(),
                    problems=check_text(text, profile, advert))
    letter.id = _save(conn, letter, "edited by hand")
    changed = 1 - difflib.SequenceMatcher(None, base.text, letter.text).ratio()
    memory.log_event(conn, "cl", "cl.letter_edited", str(base.match_id),
                     {"letter_id": letter.id, "changed_share": round(changed, 3), "before": base.text,
                      "after": letter.text})
    return letter


def _save(conn: psycopg.Connection, letter: Letter, instruction: str) -> int:
    with conn.cursor() as cur:
        cur.execute("INSERT INTO letters (match_id, version, text, sentences, problems, instruction, cost_usd) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                    (letter.match_id, letter.version, letter.text,
                     json.dumps([s.model_dump() for s in letter.sentences]), json.dumps(letter.problems),
                     instruction, letter.cost_usd))
        return cur.fetchone()[0]


def load(conn: psycopg.Connection, letter_id: int) -> Letter:
    with conn.cursor() as cur:
        cur.execute("SELECT id, match_id, version, text, sentences, problems, status, files, cost_usd "
                    "FROM letters WHERE id = %s", (letter_id,))
        r = cur.fetchone()
    return Letter(id=r[0], match_id=r[1], version=r[2], text=r[3], sentences=r[4], problems=r[5],
                  status=r[6], files=r[7], cost_usd=r[8])


def history(conn: psycopg.Connection, limit: int = 30) -> list[dict]:
    """Latest version of each letter, newest first, with the role it was for."""
    with conn.cursor() as cur:
        cur.execute("""SELECT DISTINCT ON (l.match_id) l.id, l.match_id, l.version, l.status, l.created_at,
                              m.result->'draft'->>'title', m.result->'draft'->>'company', l.files
                       FROM letters l LEFT JOIN matches m ON m.id = l.match_id
                       ORDER BY l.match_id, l.version DESC""")
        rows = cur.fetchall()
    keys = ["id", "match_id", "version", "status", "created_at", "title", "company", "files"]
    return sorted([dict(zip(keys, r)) for r in rows], key=lambda r: r["created_at"], reverse=True)[:limit]


# ---- files ----------------------------------------------------------------------

def private_dir() -> Path:
    path = Path(env("ACHILLES_PRIVATE_DIR", str(Path.home() / ".achilles"))).expanduser() / "letters"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:40]


def approve(conn: psycopg.Connection, letter: Letter, profile: Profile, match: Match,
            out_dir: Path | None = None, salutation: str = "Dear Hiring Manager,") -> Letter:
    """Mark a version approved and write it as Calibri .docx and .pdf. Returns the letter with file paths."""
    out_dir = out_dir or private_dir()
    stem = f"{date.today():%Y-%m-%d}_{_slug(match.draft.company)}_{_slug(match.draft.title)}_v{letter.version}"
    docx_path, pdf_path = out_dir / f"{stem}.docx", out_dir / f"{stem}.pdf"
    write_docx(docx_path, letter.text, profile, salutation)
    font_note = write_pdf(pdf_path, letter.text, profile, salutation)
    files = {"docx": str(docx_path), "pdf": str(pdf_path)}
    with conn.cursor() as cur:
        cur.execute("UPDATE letters SET status = 'approved', files = %s WHERE id = %s", (json.dumps(files), letter.id))
    memory.log_event(conn, "cl", "cl.letter_approved", str(letter.match_id),
                     {"letter_id": letter.id, "version": letter.version, "font": font_note})
    return letter.model_copy(update={"status": "approved", "files": files})


def _letterhead(profile: Profile) -> tuple[str, str]:
    i = profile.identity
    contact = " | ".join(x for x in [i.email, i.phone, i.linkedin] if x)
    return i.name, contact


def write_docx(path: Path, text: str, profile: Profile, salutation: str) -> None:
    from docx import Document
    from docx.shared import Cm, Pt

    doc = Document()
    for section in doc.sections:
        section.top_margin = section.bottom_margin = Cm(2.2)
        section.left_margin = section.right_margin = Cm(2.4)
    style = doc.styles["Normal"]
    style.font.name, style.font.size = "Calibri", Pt(11)
    style.element.rPr.rFonts.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia", "Calibri")
    style.paragraph_format.space_after = Pt(8)
    name, contact = _letterhead(profile)
    head = doc.add_paragraph()
    run = head.add_run(name)
    run.bold, run.font.size = True, Pt(14)
    doc.add_paragraph(contact).paragraph_format.space_after = Pt(16)
    doc.add_paragraph(f"{date.today():%-d %B %Y}")
    doc.add_paragraph(salutation)
    for para in text.split("\n\n"):
        doc.add_paragraph(para.strip())
    doc.add_paragraph("Kind regards,").paragraph_format.space_after = Pt(2)
    doc.add_paragraph(name)
    doc.save(path)


FONT_CANDIDATES = [  # (family, regular, bold): Calibri comes with Microsoft Office; Carlito has the same metrics
    ("Calibri", "~/Library/Fonts/Calibri.ttf", "~/Library/Fonts/Calibri Bold.ttf"),
    ("Calibri", "/Library/Fonts/Calibri.ttf", "/Library/Fonts/Calibri Bold.ttf"),
    ("Calibri", "/Library/Fonts/Microsoft/Calibri.ttf", "/Library/Fonts/Microsoft/Calibri Bold.ttf"),
    ("Calibri", "/Applications/Microsoft Word.app/Contents/Resources/DFonts/Calibri.ttf",
     "/Applications/Microsoft Word.app/Contents/Resources/DFonts/Calibri Bold.ttf"),
    ("Calibri", "/usr/share/fonts/truetype/msttcorefonts/calibri.ttf", "/usr/share/fonts/truetype/msttcorefonts/calibrib.ttf"),
    ("Carlito", "/usr/share/fonts/truetype/crosextra/Carlito-Regular.ttf",
     "/usr/share/fonts/truetype/crosextra/Carlito-Bold.ttf"),
    ("Carlito", "~/Library/Fonts/Carlito-Regular.ttf", "~/Library/Fonts/Carlito-Bold.ttf"),
]


def _register_font() -> tuple[str, str, str]:
    """Returns (regular font, bold font, note). Falls back to Helvetica if neither font is installed."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    for family, regular, bold in FONT_CANDIDATES:
        reg, bld = Path(regular).expanduser(), Path(bold).expanduser()
        if reg.exists():
            pdfmetrics.registerFont(TTFont(family, str(reg)))
            if bld.exists():
                pdfmetrics.registerFont(TTFont(f"{family}-Bold", str(bld)))
                return family, f"{family}-Bold", family
            return family, family, family
    return "Helvetica", "Helvetica-Bold", "Helvetica (Calibri not found; the .docx uses Calibri)"


def write_pdf(path: Path, text: str, profile: Profile, salutation: str) -> str:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph as P, SimpleDocTemplate, Spacer
    from xml.sax.saxutils import escape

    regular, bold, note = _register_font()
    body = ParagraphStyle("body", fontName=regular, fontSize=11, leading=14.5, spaceAfter=8)
    title = ParagraphStyle("title", parent=body, fontName=bold, fontSize=14, spaceAfter=2)
    name, contact = _letterhead(profile)
    story = [P(escape(name), title), P(escape(contact), body), Spacer(1, 10),
             P(f"{date.today():%-d %B %Y}", body), P(escape(salutation), body)]
    story += [P(escape(p.strip()), body) for p in text.split("\n\n")]
    story += [P("Kind regards,", body), P(escape(name), body)]
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2.4 * cm, rightMargin=2.4 * cm,
                      topMargin=2.2 * cm, bottomMargin=2.2 * cm, title=f"Cover letter, {name}").build(story)
    return note
