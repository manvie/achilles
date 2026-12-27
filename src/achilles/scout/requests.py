"""Her leads for Scout: ideas she types in, and "Find more like this" on a job.

They wait in a queue and are researched in the next weekly run, before Scout's own leads and with
their own budget, so they never push out what Scout finds by itself. Every lead gets an answer:
suggested (with the suggestion to approve) or dropped (with the reason).
"""

from __future__ import annotations

import json

import psycopg
from psycopg.rows import dict_row

from achilles import memory

MAX_PER_RUN = 20       # her leads researched in one run; the rest wait for the next run, oldest first
LEADS_PER_REQUEST = 3  # a broad idea becomes at most this many concrete leads

SCHEMA = """
CREATE TABLE IF NOT EXISTS scout_requests (
    id           BIGSERIAL PRIMARY KEY,
    text         TEXT NOT NULL,
    why          TEXT NOT NULL DEFAULT '',
    source       TEXT NOT NULL DEFAULT 'manual' CHECK (source IN ('manual', 'more_like_this')),
    context      JSONB NOT NULL DEFAULT '{}',
    status       TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'suggested', 'dropped')),
    outcome      TEXT NOT NULL DEFAULT '',
    leads        JSONB NOT NULL DEFAULT '[]',
    proposal_ids BIGINT[] NOT NULL DEFAULT '{}',
    run_id       TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS scout_requests_one_per_job
    ON scout_requests ((context->>'fingerprint')) WHERE source = 'more_like_this';
ALTER TABLE scout_proposals ADD COLUMN IF NOT EXISTS origin TEXT NOT NULL DEFAULT 'scout';
ALTER TABLE scout_proposals ADD COLUMN IF NOT EXISTS request_id BIGINT;
"""


def add(conn: psycopg.Connection, text: str, why: str = "", source: str = "manual",
        context: dict | None = None) -> tuple[int, bool]:
    """Queue a lead. Returns (id, created). 'Find more like this' on the same job twice keeps one entry."""
    text = " ".join(text.split())
    if not text:
        raise ValueError("a lead needs some text")
    if len(text) > 500:
        raise ValueError("keep a lead under 500 characters")
    with conn.cursor() as cur:
        cur.execute("""INSERT INTO scout_requests (text, why, source, context) VALUES (%s, %s, %s, %s)
                       ON CONFLICT DO NOTHING RETURNING id""",
                    (text, " ".join(why.split()), source, json.dumps(context or {})))
        row = cur.fetchone()
        if row is None:
            cur.execute("""SELECT id FROM scout_requests WHERE source = 'more_like_this'
                           AND context->>'fingerprint' = %s""", ((context or {}).get("fingerprint"),))
            return cur.fetchone()[0], False
    memory.log_event(conn, "scout", "scout.lead_requested", str(row[0]), {"text": text, "why": why, "source": source})
    return row[0], True


def more_like_this(conn: psycopg.Connection, fingerprint: str) -> tuple[int, bool]:
    """Queue 'find teams like this one elsewhere' from a job she likes."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""SELECT company, title, location, card->'card'->>'industry' AS industry
                       FROM jobs WHERE fingerprint = %s""", (fingerprint,))
        job = cur.fetchone()
    if not job:
        raise ValueError(f"no job {fingerprint}")
    industry = f", {job['industry']}" if job.get("industry") else ""
    text = f"More like this: {job['title']} at {job['company']}{industry}"
    return add(conn, text, source="more_like_this", context={"fingerprint": fingerprint, **job})


def queued(conn: psycopg.Connection, limit: int = MAX_PER_RUN) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM scout_requests WHERE status = 'queued' ORDER BY created_at, id LIMIT %s", (limit,))
        return cur.fetchall()


def listing(conn: psycopg.Connection, limit: int = 30) -> list[dict]:
    """Her leads, waiting ones first, then the latest answers."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""SELECT * FROM scout_requests
                       ORDER BY (status = 'queued') DESC, updated_at DESC, id DESC LIMIT %s""", (limit,))
        return cur.fetchall()


def record(conn: psycopg.Connection, request_id: int, status: str, outcome: str, leads: list[dict],
           proposal_ids: list[int], run_id: str) -> None:
    with conn.cursor() as cur:
        cur.execute("""UPDATE scout_requests SET status = %s, outcome = %s, leads = %s, proposal_ids = %s,
                       run_id = %s, updated_at = now() WHERE id = %s""",
                    (status, outcome, json.dumps(leads, default=str), proposal_ids, run_id, request_id))
    memory.log_event(conn, "scout", f"scout.lead_{status}", str(request_id), {"outcome": outcome})


def remove(conn: psycopg.Connection, request_id: int) -> None:
    """Take a lead she no longer wants out of the queue (only while it's still waiting)."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM scout_requests WHERE id = %s AND status = 'queued'", (request_id,))
        if cur.rowcount == 0:
            raise ValueError(f"no waiting lead {request_id}")
