"""Postgres storage for the profile. Every change is versioned and logged to memory, so any edit
can be traced and undone, and the weekly review can learn from what the candidate corrects."""

from __future__ import annotations

import json

import psycopg
from psycopg.rows import dict_row

from achilles import memory
from achilles.profile.models import CVVersion, Fact, Identity, Profile, ProposedChange
from achilles.profile.sources import fingerprint

SCHEMA = """
CREATE TABLE IF NOT EXISTS profile_meta (
    key         TEXT PRIMARY KEY,            -- identity | cv_versions | open_questions
    value       JSONB NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS profile_sources (
    id          SERIAL PRIMARY KEY,
    kind        TEXT NOT NULL,               -- cv | linkedin | website | manual
    name        TEXT NOT NULL,               -- e.g. 'CV: Applied AI'
    file_name   TEXT,
    sha256      TEXT NOT NULL,
    text        TEXT NOT NULL,
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (name, sha256)
);

CREATE TABLE IF NOT EXISTS facts (
    id          TEXT PRIMARY KEY,
    data        JSONB NOT NULL,
    status      TEXT NOT NULL,
    version     INT NOT NULL DEFAULT 1,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS fact_history (
    id          BIGSERIAL PRIMARY KEY,
    fact_id     TEXT NOT NULL,
    version     INT NOT NULL,
    data        JSONB NOT NULL,
    action      TEXT NOT NULL,               -- add | update | retire | restore
    reason      TEXT,
    at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS profile_changes (
    id          SERIAL PRIMARY KEY,
    source_id   INT REFERENCES profile_sources(id),
    change      JSONB NOT NULL,
    status      TEXT NOT NULL DEFAULT 'proposed',   -- proposed | accepted | rejected
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    decided_at  TIMESTAMPTZ
);
"""


# ---- reading --------------------------------------------------------------

def load_profile(conn: psycopg.Connection) -> Profile | None:
    with conn.cursor() as cur:
        cur.execute("SELECT key, value FROM profile_meta")
        meta = dict(cur.fetchall())
        cur.execute("SELECT data FROM facts ORDER BY data->>'kind', data->>'start' DESC NULLS LAST, id")
        facts = [Fact.model_validate(row[0]) for row in cur.fetchall()]
    if "identity" not in meta:
        return None
    return Profile(identity=Identity.model_validate(meta["identity"]),
                   cv_versions=[CVVersion.model_validate(c) for c in meta.get("cv_versions", [])],
                   open_questions=meta.get("open_questions", []), facts=facts)


def latest_source(conn: psycopg.Connection, name: str) -> dict | None:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM profile_sources WHERE name = %s ORDER BY uploaded_at DESC, id DESC "
                    "LIMIT 1", (name,))
        return cur.fetchone()


# ---- writing --------------------------------------------------------------

def set_meta(conn: psycopg.Connection, key: str, value) -> None:
    with conn.cursor() as cur:
        cur.execute("INSERT INTO profile_meta (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE "
                    "SET value = EXCLUDED.value, updated_at = now()", (key, json.dumps(value, default=str)))


def add_source(conn: psycopg.Connection, kind: str, name: str, text: str,
               file_name: str | None = None) -> tuple[int, bool]:
    """Store an uploaded source. Returns (source id, changed). An upload whose text matches the
    latest version of the same source is not stored again, so it costs no model call."""
    sha = fingerprint(text)
    prev = latest_source(conn, name)
    if prev and prev["sha256"] == sha:
        return prev["id"], False
    with conn.cursor() as cur:
        cur.execute("INSERT INTO profile_sources (kind, name, file_name, sha256, text) VALUES "
                    "(%s,%s,%s,%s,%s) ON CONFLICT (name, sha256) DO UPDATE SET uploaded_at = now() "
                    "RETURNING id", (kind, name, file_name, sha, text))
        source_id = cur.fetchone()[0]
    memory.log_event(conn, "pb", "pb.source_added", name, {"source_id": source_id, "kind": kind,
                                                           "replaces": prev["id"] if prev else None})
    return source_id, True


def save_fact(conn: psycopg.Connection, fact: Fact, action: str, reason: str = "") -> None:
    """Insert or replace a fact, keeping every earlier version in fact_history."""
    data = json.loads(fact.model_dump_json())
    with conn.cursor() as cur:
        cur.execute("""INSERT INTO facts (id, data, status) VALUES (%s, %s, %s)
                       ON CONFLICT (id) DO UPDATE SET data = EXCLUDED.data, status = EXCLUDED.status,
                           version = facts.version + 1, updated_at = now()
                       RETURNING version""", (fact.id, json.dumps(data), fact.status))
        version = cur.fetchone()[0]
        cur.execute("INSERT INTO fact_history (fact_id, version, data, action, reason) VALUES (%s,%s,%s,%s,%s)",
                    (fact.id, version, json.dumps(data), action, reason))
    memory.log_event(conn, "pb", f"pb.fact_{action}", fact.id, {"version": version, "reason": reason})


def add_source_to_fact(conn: psycopg.Connection, fact_id: str, source: str) -> None:
    """Record that one more source states an existing fact. Provenance only: no decision needed."""
    with conn.cursor() as cur:
        cur.execute("""UPDATE facts SET data = jsonb_set(data, '{sources}', (data->'sources') || to_jsonb(%s::text))
                       WHERE id = %s AND NOT (data->'sources') ? %s""", (source, fact_id, source))


def save_changes(conn: psycopg.Connection, source_id: int | None, changes: list[ProposedChange]) -> list[int]:
    ids = []
    with conn.cursor() as cur:
        for ch in changes:
            cur.execute("INSERT INTO profile_changes (source_id, change) VALUES (%s, %s) RETURNING id",
                        (source_id, ch.model_dump_json()))
            ids.append(cur.fetchone()[0])
    for change_id, ch in zip(ids, changes):
        memory.log_event(conn, "pb", "pb.change_proposed", ch.fact_id,
                         {"change_id": change_id, "kind": ch.kind, "source": ch.source})
    return ids


def pending_changes(conn: psycopg.Connection) -> list[tuple[int, ProposedChange]]:
    with conn.cursor() as cur:
        cur.execute("SELECT id, change FROM profile_changes WHERE status = 'proposed' ORDER BY id")
        return [(i, ProposedChange.model_validate(c)) for i, c in cur.fetchall()]


def decide_change(conn: psycopg.Connection, change_id: int, accept: bool, edited: Fact | None = None) -> None:
    """Accept or reject a proposed change. `edited` lets the candidate correct the fact while accepting.
    Whatever she decides is logged, because corrections are the best signal for the weekly review."""
    with conn.cursor() as cur:
        cur.execute("SELECT change FROM profile_changes WHERE id = %s AND status = 'proposed' FOR UPDATE",
                    (change_id,))
        row = cur.fetchone()
        if not row:
            raise ValueError(f"change {change_id} is not waiting for a decision")
        ch = ProposedChange.model_validate(row[0])
        cur.execute("UPDATE profile_changes SET status = %s, decided_at = now() WHERE id = %s",
                    ("accepted" if accept else "rejected", change_id))

    if accept:
        if ch.kind == "missing":
            current = load_profile(conn).fact(ch.fact_id)
            if current:
                save_fact(conn, current.model_copy(update={"status": "retired"}), "retire", ch.reason)
        else:
            fact = (edited or ch.proposed).model_copy(update={"status": "verified"})
            save_fact(conn, fact, "add" if ch.kind == "add" else "update", f"{ch.kind} from {ch.source}")
    memory.log_event(conn, "pb", "pb.change_accepted" if accept else "pb.change_rejected", ch.fact_id,
                     {"change_id": change_id, "kind": ch.kind, "edited": edited is not None})
