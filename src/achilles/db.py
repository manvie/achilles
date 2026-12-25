"""Postgres storage. Connection comes from DATABASE_URL, or Cloud SQL socket settings on Cloud Run."""

from __future__ import annotations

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


def connect() -> psycopg.Connection:
    from achilles import cards, letters, match, memory
    from achilles.profile import store as profile_store

    conn = psycopg.connect(conninfo())
    with conn.cursor() as cur:
        cur.execute(SCHEMA)
        cur.execute(memory.SCHEMA)
        cur.execute(profile_store.SCHEMA)
        cur.execute(match.SCHEMA)
        cur.execute(letters.SCHEMA)
        cur.execute(cards.SCHEMA)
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
