"""Signals: what the data says Scout should look into. Code only, no model.

- her taste: industries and companies of jobs she liked, applied to or reached interview with,
  and the reasons she gave for "Not for me"
- companies that keep turning up in alert emails or as Unscored, but whose own board isn't searched
- companies with good matches whose board isn't searched yet (watching it directly is faster)
- cities in her countries that bring back few jobs
- what Scout already researched recently, and suggestions she rejected, so it doesn't repeat itself
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone

import psycopg
from psycopg.rows import dict_row

from achilles.models import norm_company

LOOKBACK_DAYS = 56
RESEARCH_COOLDOWN_DAYS = 56
REJECT_COOLDOWN_DAYS = 180


def _q(conn, sql: str, args=()) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, args)
        return cur.fetchall()


def gather(conn: psycopg.Connection, companies: list[dict], cfg) -> dict:
    since = datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)
    watched = {norm_company(c["name"]) for c in companies}

    taste = _q(conn, """SELECT company, title, COALESCE(card->'card'->>'industry', '') AS industry,
                               CASE WHEN status IN ('applied','interviewing','offer') THEN status
                                    ELSE feedback END AS signal, feedback_reason
                        FROM jobs WHERE (feedback IS NOT NULL OR status IN ('applied','interviewing','offer'))
                          AND COALESCE(feedback_at, last_seen_at) > %s""", (since,))
    positive = [r for r in taste if r["signal"] in ("like", "applied", "interviewing", "offer")]
    negative = [r for r in taste if r["signal"] == "dislike"]

    unwatched_alerts = _q(conn, """SELECT company, COUNT(*) AS n, MAX(title) AS example
                                   FROM jobs WHERE first_seen_at > %s AND company <> ''
                                     AND (source LIKE 'email:%%' OR verdict = 'Unscored')
                                   GROUP BY company HAVING COUNT(*) >= 2 ORDER BY n DESC LIMIT 40""", (since,))
    good_unwatched = _q(conn, """SELECT company, COUNT(*) AS n, MAX(score) AS best, MAX(title) AS example
                                 FROM jobs WHERE first_seen_at > %s AND verdict IN ('Apply', 'Apply (stretch)')
                                   AND source NOT SIMILAR TO '(greenhouse|lever|lever_eu|ashby|workday|smartrecruiters|workable|personio|recruitee):%%'
                                 GROUP BY company ORDER BY best DESC, n DESC LIMIT 40""", (since,))

    city_counts = Counter()
    rows = _q(conn, "SELECT country, location FROM jobs WHERE first_seen_at > %s", (since - timedelta(days=0),))
    for country, loc in cfg.locations.items():
        for city in loc.get("reed_where") or loc.get("adzuna_where") or []:
            city_counts[(country, city)] = sum(1 for r in rows if city.lower() in (r["location"] or "").lower())

    cooldown = datetime.now(timezone.utc) - timedelta(days=RESEARCH_COOLDOWN_DAYS)
    researched = {r["subject_id"] for r in _q(conn, """SELECT DISTINCT subject_id FROM events
                                                       WHERE kind = 'scout.lead_researched' AND at > %s""",
                                              (cooldown,))}
    rejected = _q(conn, """SELECT title, reject_reason FROM scout_proposals
                           WHERE status = 'rejected' AND decided_at > %s""",
                  (datetime.now(timezone.utc) - timedelta(days=REJECT_COOLDOWN_DAYS),))
    pending = [r["title"] for r in _q(conn, "SELECT title FROM scout_proposals WHERE status = 'proposed'")]

    def fresh(company: str) -> bool:
        key = norm_company(company)
        return key not in watched and f"company:{key}" not in researched

    return {
        "positive": [{k: r[k] for k in ("company", "title", "industry", "signal")} for r in positive][:30],
        "negative_reasons": Counter(r["feedback_reason"].split(":")[0] for r in negative
                                    if r["feedback_reason"]).most_common(8),
        "liked_industries": Counter(r["industry"] for r in positive if r["industry"]).most_common(8),
        "disliked_industries": Counter(r["industry"] for r in negative if r["industry"]).most_common(8),
        "unwatched_alert_companies": [r for r in unwatched_alerts if fresh(r["company"])][:15],
        "good_unwatched_companies": [r for r in good_unwatched if fresh(r["company"])][:15],
        "city_counts": [{"country": c, "city": city, "jobs": n} for (c, city), n in sorted(city_counts.items(),
                                                                                          key=lambda x: x[1])],
        "roles_searched": list(cfg.queries),
        "researched_recently": sorted(researched)[:40],
        "rejected": [{"title": r["title"], "reason": r["reject_reason"]} for r in rejected][:20],
        "pending": pending,
    }


def as_text(s: dict) -> str:
    def lines(rows, fmt):
        return "\n".join(fmt(r) for r in rows) or "  (none yet)"

    return "\n".join([
        "Jobs she liked, applied to or interviewed for:",
        lines(s["positive"], lambda r: f"  - {r['company']}: {r['title']} [{r['industry'] or '?'}] ({r['signal']})"),
        f"Industries she leans to: {s['liked_industries'] or '(not enough feedback yet)'}",
        f"Industries she turned down: {s['disliked_industries'] or '(none)'}",
        f"Her reasons for 'Not for me': {s['negative_reasons'] or '(none)'}",
        "Companies seen in alert emails or without a description, whose own board isn't searched:",
        lines(s["unwatched_alert_companies"], lambda r: f"  - {r['company']} ({r['n']} jobs, e.g. {r['example']})"),
        "Companies with good matches whose own board isn't searched:",
        lines(s["good_unwatched_companies"],
              lambda r: f"  - {r['company']} (best score {r['best']:.0f}, e.g. {r['example']})"),
        "Jobs found per city in the last 8 weeks:",
        lines(s["city_counts"], lambda r: f"  - {r['country']} {r['city']}: {r['jobs']}"),
        f"Roles already searched: {', '.join(s['roles_searched'])}",
        f"Researched in the last 8 weeks (skip): {', '.join(s['researched_recently']) or '(none)'}",
        "Suggestions she rejected (don't propose these again, and learn from her reasons):",
        lines(s["rejected"], lambda r: f"  - {r['title']}: {r['reason'] or 'no reason'}"),
        f"Waiting for her decision already: {', '.join(s['pending']) or '(none)'}",
    ])
