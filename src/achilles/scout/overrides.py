"""Approved Scout changes, stored in the database on top of config/*.yaml.

The YAML files stay the hand-edited base; overrides add companies, search roles and cities.
Each override remembers the proposal it came from and can be switched off from the UI.
"""

from __future__ import annotations

import copy
import json
import logging
import re

import psycopg
from psycopg.rows import dict_row

from achilles.config import SearchConfig, load_companies

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS config_overrides (
    id          BIGSERIAL PRIMARY KEY,
    kind        TEXT NOT NULL CHECK (kind IN ('company', 'role', 'city')),
    value       JSONB NOT NULL,
    proposal_id BIGINT,
    active      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    ended_at    TIMESTAMPTZ
);
"""


def add(conn: psycopg.Connection, kind: str, value: dict, proposal_id: int | None = None) -> int:
    with conn.cursor() as cur:
        cur.execute("INSERT INTO config_overrides (kind, value, proposal_id) VALUES (%s, %s, %s) RETURNING id",
                    (kind, json.dumps(value), proposal_id))
        return cur.fetchone()[0]


def switch_off(conn: psycopg.Connection, override_id: int) -> None:
    with conn.cursor() as cur:
        cur.execute("UPDATE config_overrides SET active = FALSE, ended_at = now() WHERE id = %s", (override_id,))


def active(conn: psycopg.Connection, kind: str | None = None) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM config_overrides WHERE active AND (%s::text IS NULL OR kind = %s) "
                    "ORDER BY created_at", (kind, kind))
        return cur.fetchall()


def role_pattern(role: str) -> str:
    """'decision scientist' -> a title regex matching those words in order."""
    words = [re.escape(w) for w in role.lower().split()]
    return r"\b" + r"\W+".join(words) + r"\b"


def merge_search(cfg: SearchConfig, rows: list[dict]) -> SearchConfig:
    cfg = copy.deepcopy(cfg)
    for r in rows:
        v = r["value"]
        if r["kind"] == "role":
            if v["query"] not in cfg.queries:
                cfg.queries.append(v["query"])
            cfg.title_include.append(re.compile(role_pattern(v["query"]), re.I))
        elif r["kind"] == "city" and v["country"] in cfg.locations:
            loc = cfg.locations[v["country"]]
            city = v["city"]
            if city.lower() not in [m.lower() for m in loc.get("match", [])]:
                loc.setdefault("match", []).append(city.lower())
                cfg.location_patterns.setdefault(v["country"], []).append(re.compile(re.escape(city), re.I))
            key = "reed_where" if v["country"] == "gb" else "adzuna_where"
            if city not in loc.get(key, []):
                loc.setdefault(key, []).append(city)
    return cfg


def merge_companies(base: list[dict], rows: list[dict]) -> list[dict]:
    seen = {(c["ats"], c.get("slug") or c.get("url")) for c in base}
    out = list(base)
    for r in rows:
        if r["kind"] != "company":
            continue
        c = r["value"]
        key = (c["ats"], c.get("slug") or c.get("url"))
        if key not in seen:
            out.append({k: c[k] for k in ("name", "ats", "slug", "url") if c.get(k)})
            seen.add(key)
    return out


def _rows() -> list[dict]:
    """Active overrides, or none if the database isn't reachable (the YAML base still works)."""
    try:
        from achilles import db
        with db.connect() as conn:
            return active(conn)
    except Exception as exc:  # noqa: BLE001 - e.g. a dry run with no database
        log.info("config overrides not loaded: %s", exc)
        return []


def effective_search(rows: list[dict] | None = None) -> SearchConfig:
    return merge_search(SearchConfig.load(), _rows() if rows is None else rows)


def effective_companies(rows: list[dict] | None = None) -> list[dict]:
    return merge_companies(load_companies(), _rows() if rows is None else rows)
