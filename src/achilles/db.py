"""Postgres storage. Connection comes from DATABASE_URL, or Cloud SQL socket settings on Cloud Run."""

from __future__ import annotations

import hashlib
import json

import psycopg

from achilles.config import env
from achilles.models import Job

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    fingerprint     TEXT PRIMARY KEY,
    source          TEXT NOT NULL,
    external_id     TEXT NOT NULL,
    company         TEXT NOT NULL,
    title           TEXT NOT NULL,
    location        TEXT,
    country         TEXT,
    url             TEXT NOT NULL,
    description     TEXT,
    remote          BOOLEAN DEFAULT FALSE,
    posted_at       TIMESTAMPTZ,
    salary_min      DOUBLE PRECISION,
    salary_max      DOUBLE PRECISION,
    visa_advertised BOOLEAN DEFAULT FALSE,
    sponsor_status  TEXT,
    sponsor_match   TEXT,
    raw             JSONB,
    first_seen_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- filled in by later stages (matching, review, applications)
    score           DOUBLE PRECISION,
    score_reason    TEXT,
    status          TEXT NOT NULL DEFAULT 'new'
);
CREATE INDEX IF NOT EXISTS jobs_first_seen ON jobs (first_seen_at DESC);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs (status);

CREATE TABLE IF NOT EXISTS runs (
    id          SERIAL PRIMARY KEY,
    started_at  TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    stats       JSONB,
    errors      JSONB
);
"""

UPSERT = """
INSERT INTO jobs (fingerprint, source, external_id, company, title, location, country, url,
                  description, remote, posted_at, salary_min, salary_max, visa_advertised,
                  sponsor_status, sponsor_match, raw)
VALUES (%(fingerprint)s, %(source)s, %(external_id)s, %(company)s, %(title)s, %(location)s,
        %(country)s, %(url)s, %(description)s, %(remote)s, %(posted_at)s, %(salary_min)s,
        %(salary_max)s, %(visa_advertised)s, %(sponsor_status)s, %(sponsor_match)s, %(raw)s)
ON CONFLICT (fingerprint) DO UPDATE SET
    last_seen_at   = now(),
    sponsor_status = EXCLUDED.sponsor_status,
    sponsor_match  = EXCLUDED.sponsor_match
RETURNING (xmax = 0) AS inserted
"""


def conninfo() -> str:
    if url := env("DATABASE_URL"):
        return url
    instance = env("INSTANCE_CONNECTION_NAME")
    if not instance:
        raise RuntimeError("Set DATABASE_URL, or INSTANCE_CONNECTION_NAME + DB_* on Cloud Run")
    return psycopg.conninfo.make_conninfo(
        host=f"/cloudsql/{instance}", dbname=env("DB_NAME", "achilles"),
        user=env("DB_USER", "achilles"), password=env("DB_PASSWORD"),
    )


MIGRATION_LOCK = 4_242_001  # any number; makes sure only one process changes tables at a time


def _schemas() -> list[str]:
    from achilles import cards, letters, match, memory
    from achilles.profile import store as profile_store
    from achilles.scout import agent as scout_agent
    from achilles.scout import overrides as scout_overrides
    from achilles.scout import requests as scout_requests

    return [SCHEMA, memory.SCHEMA, profile_store.SCHEMA, match.SCHEMA, letters.SCHEMA, cards.SCHEMA,
            scout_overrides.SCHEMA, scout_agent.SCHEMA, scout_requests.SCHEMA]


def schema_version() -> str:
    return hashlib.sha1("\n".join(_schemas()).encode()).hexdigest()[:16]


def connect() -> psycopg.Connection:
    """Open a connection, creating or updating tables only when the code's schema has changed.

    Table changes (ALTER TABLE) lock the table, so running them on every connection made the UI
    and a running job deadlock. Now they run once per schema change, one process at a time."""
    conn = psycopg.connect(conninfo())
    version = schema_version()
    with conn.cursor() as cur:
        cur.execute("CREATE TABLE IF NOT EXISTS schema_version (version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ DEFAULT now())")
        cur.execute("SELECT 1 FROM schema_version WHERE version = %s", (version,))
        current = cur.fetchone() is not None
    conn.commit()
    if current:
        return conn
    with conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(%s)", (MIGRATION_LOCK,))
        cur.execute("SELECT 1 FROM schema_version WHERE version = %s", (version,))
        if cur.fetchone() is None:  # another process may have just done it
            for sql in _schemas():
                cur.execute(sql)
            cur.execute("INSERT INTO schema_version (version) VALUES (%s)", (version,))
    conn.commit()
    return conn


def store(conn: psycopg.Connection, jobs: list[Job]) -> int:
    """Upsert jobs; return how many were new."""
    new = 0
    with conn.cursor() as cur:
        for job in jobs:
            row = job.model_dump(exclude={"raw"})
            row.update(fingerprint=job.fingerprint, raw=json.dumps(job.raw, default=str))
            cur.execute(UPSERT, row)
            new += bool(cur.fetchone()[0])
    conn.commit()
    return new


def log_run(conn: psycopg.Connection, started_at, stats: dict, errors: list) -> None:
    with conn.cursor() as cur:
        cur.execute("INSERT INTO runs (started_at, stats, errors) VALUES (%s, %s, %s)",
                    (started_at, json.dumps(stats), json.dumps(errors)))
    conn.commit()


def add_run_stats(conn: psycopg.Connection, extra: dict) -> None:
    """Merge more stats (e.g. job cards) into the latest run's log row."""
    with conn.cursor() as cur:
        cur.execute("UPDATE runs SET stats = COALESCE(stats, '{}'::jsonb) || %s::jsonb "
                    "WHERE id = (SELECT max(id) FROM runs)", (json.dumps(extra),))
    conn.commit()


def recent(conn: psycopg.Connection, days: int = 1, limit: int = 100) -> list[dict]:
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        cur.execute("""
            SELECT company, title, location, sponsor_status, url, first_seen_at
            FROM jobs WHERE first_seen_at > now() - make_interval(days => %s)
            ORDER BY (sponsor_status IN ('listed','advertised','not_required')) DESC, first_seen_at DESC
            LIMIT %s""", (days, limit))
        return cur.fetchall()
