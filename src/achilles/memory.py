"""Two-level memory, shared by every module.

Level 1, `events`: what happened. Every rating, upload, accepted or rejected change, letter edit,
scout search and model call is logged as it occurs. Agents read it to avoid repeating work
("was this company already checked?") and the weekly review reads it to find patterns.

Level 2, `lessons`: what was learned. Short statements ("Rank consultancy roles down") that the
weekly review proposes from events. A lesson does nothing until Manvie accepts it; then it is
added to the prompts of the module it belongs to. At most MAX_ACTIVE lessons are live at once,
which keeps prompts short and cheap.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

MODULES = ("main", "pb", "cl", "scout", "system")
MAX_ACTIVE = 20
MAX_PROPOSALS = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          BIGSERIAL PRIMARY KEY,
    at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    module      TEXT NOT NULL,           -- main | pb | cl | scout | system
    kind        TEXT NOT NULL,           -- e.g. pb.change_accepted, main.job_rated, system.llm_call
    subject_id  TEXT,                    -- what it is about: a fact id, job fingerprint, company...
    payload     JSONB NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS events_kind_at ON events (kind, at DESC);
CREATE INDEX IF NOT EXISTS events_subject ON events (subject_id);

CREATE TABLE IF NOT EXISTS lessons (
    id          BIGSERIAL PRIMARY KEY,
    module      TEXT NOT NULL,
    text        TEXT NOT NULL,
    rationale   TEXT,
    evidence    BIGINT[] NOT NULL DEFAULT '{}',   -- event ids behind it
    status      TEXT NOT NULL DEFAULT 'proposed', -- proposed | active | rejected | retired
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    decided_at  TIMESTAMPTZ,
    note        TEXT
);
CREATE INDEX IF NOT EXISTS lessons_module_status ON lessons (module, status);
"""


def _check_module(module: str) -> None:
    if module not in MODULES:
        raise ValueError(f"unknown module {module!r}; expected one of {MODULES}")


# ---- level 1: events ------------------------------------------------------

def log_event(conn: psycopg.Connection, module: str, kind: str, subject_id: str | None = None,
              payload: dict | None = None) -> int:
    _check_module(module)
    with conn.cursor() as cur:
        cur.execute("INSERT INTO events (module, kind, subject_id, payload) VALUES (%s,%s,%s,%s) "
                    "RETURNING id", (module, kind, subject_id, json.dumps(payload or {}, default=str)))
        return cur.fetchone()[0]


def events(conn: psycopg.Connection, *, module: str | None = None, kinds: list[str] | None = None,
           subject_id: str | None = None, since: datetime | None = None,
           limit: int = 500) -> list[dict]:
    sql, args = ["SELECT * FROM events WHERE TRUE"], []
    if module:
        sql.append("AND module = %s"); args.append(module)
    if kinds:
        sql.append("AND kind = ANY(%s)"); args.append(kinds)
    if subject_id:
        sql.append("AND subject_id = %s"); args.append(subject_id)
    if since:
        sql.append("AND at >= %s"); args.append(since)
    sql.append("ORDER BY at DESC, id DESC LIMIT %s"); args.append(limit)
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(" ".join(sql), args)
        return cur.fetchall()


def seen(conn: psycopg.Connection, kind: str, subject_id: str) -> bool:
    """Has this already happened? Lets agents skip work they did before."""
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM events WHERE kind = %s AND subject_id = %s LIMIT 1", (kind, subject_id))
        return cur.fetchone() is not None


def spend(conn: psycopg.Connection, since: datetime) -> float:
    """Model spend in USD since a time, from logged model calls."""
    with conn.cursor() as cur:
        cur.execute("SELECT COALESCE(SUM((payload->>'cost_usd')::float), 0) FROM events "
                    "WHERE kind = 'system.llm_call' AND at >= %s", (since,))
        return float(cur.fetchone()[0])


# ---- level 2: lessons -----------------------------------------------------

def propose_lesson(conn: psycopg.Connection, module: str, text: str, evidence: list[int],
                   rationale: str = "") -> int:
    _check_module(module)
    with conn.cursor() as cur:
        cur.execute("INSERT INTO lessons (module, text, rationale, evidence) VALUES (%s,%s,%s,%s) "
                    "RETURNING id", (module, text.strip(), rationale, evidence))
        lesson_id = cur.fetchone()[0]
    log_event(conn, "system", "memory.lesson_proposed", str(lesson_id), {"module": module, "text": text})
    return lesson_id


def lessons(conn: psycopg.Connection, *, module: str | None = None,
            status: str | None = None) -> list[dict]:
    sql, args = ["SELECT * FROM lessons WHERE TRUE"], []
    if module:
        sql.append("AND module = %s"); args.append(module)
    if status:
        sql.append("AND status = %s"); args.append(status)
    sql.append("ORDER BY id")
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(" ".join(sql), args)
        return cur.fetchall()


def decide_lesson(conn: psycopg.Connection, lesson_id: int, accept: bool, note: str = "") -> None:
    """Accept (status active) or reject a proposed lesson."""
    if accept and len(lessons(conn, status="active")) >= MAX_ACTIVE:
        raise ValueError(f"already {MAX_ACTIVE} active lessons; retire one first")
    status = "active" if accept else "rejected"
    _set_status(conn, lesson_id, status, note, expect="proposed")


def retire_lesson(conn: psycopg.Connection, lesson_id: int, note: str = "") -> None:
    _set_status(conn, lesson_id, "retired", note, expect="active")


def _set_status(conn, lesson_id: int, status: str, note: str, expect: str) -> None:
    with conn.cursor() as cur:
        cur.execute("UPDATE lessons SET status = %s, decided_at = now(), note = %s "
                    "WHERE id = %s AND status = %s", (status, note, lesson_id, expect))
        if cur.rowcount == 0:
            raise ValueError(f"lesson {lesson_id} is not {expect}")
    log_event(conn, "system", f"memory.lesson_{status}", str(lesson_id), {"note": note})


def prompt_block(conn: psycopg.Connection, module: str) -> str:
    """The active lessons for a module, ready to paste into a prompt. Empty if there are none."""
    active = lessons(conn, module=module, status="active")
    if not active:
        return ""
    lines = "\n".join(f"- [lesson {r['id']}] {r['text']}" for r in active)
    return f"Lessons the user has approved from past feedback. Follow them:\n{lines}\n"


# ---- weekly review: events -> proposed lessons ----------------------------

class LessonDraft(BaseModel):
    text: str = Field(description="One short, specific instruction for future runs, under 25 words.")
    rationale: str = Field(description="Why, in one sentence, citing the pattern in the events.")
    evidence: list[int] = Field(description="Ids of the events that show the pattern (at least 3).")


class LessonDrafts(BaseModel):
    lessons: list[LessonDraft] = Field(default_factory=list,
                                       description="0 to 3 lessons. Return none if no clear pattern.")


REFLECT_SYSTEM = """You review a log of a job seeker's interactions with her job-search assistant
and propose at most three lessons that would make the assistant more useful next week.

Rules:
- A lesson must rest on a repeated pattern of at least 3 events. One event is not a pattern.
- Propose nothing rather than a weak lesson. Do not repeat an existing lesson.
- Lessons are instructions to the assistant ("Rank consultancy roles lower"), never judgements
  about the person.
- Cite the event ids that show the pattern. Use only ids that appear in the log."""


def reflect(conn: psycopg.Connection, llm, module: str, days: int = 7) -> list[int]:
    """Propose up to three lessons for a module from the past `days` of events. Returns lesson ids."""
    _check_module(module)
    since = datetime.now(timezone.utc) - timedelta(days=days)
    recent = [e for e in events(conn, module=module, since=since, limit=400)
              if not e["kind"].startswith("system.")]
    if len(recent) < 3:
        return []
    existing = [r["text"] for r in lessons(conn, module=module) if r["status"] in ("active", "proposed")]
    log_lines = "\n".join(f"[{e['id']}] {e['at']:%Y-%m-%d} {e['kind']} {e['subject_id'] or ''} "
                          f"{json.dumps(e['payload'], default=str)[:300]}" for e in reversed(recent))
    prompt = (f"Module: {module}\n\nExisting lessons:\n" + ("\n".join(f"- {t}" for t in existing) or "(none)")
              + f"\n\nEvent log, oldest first:\n{log_lines}")
    drafts, usage = llm.structured(system=REFLECT_SYSTEM, prompt=prompt, schema=LessonDrafts, role="fast")
    log_event(conn, "system", "system.llm_call", None, {"task": "reflect", "module": module, **usage.as_dict()})

    valid_ids = {e["id"] for e in recent}
    created = []
    for d in drafts.lessons[:MAX_PROPOSALS]:
        evidence = [i for i in d.evidence if i in valid_ids]
        if len(evidence) < 3:  # the model cited events that don't exist, or too few
            continue
        created.append(propose_lesson(conn, module, d.text, evidence, d.rationale))
    return created
