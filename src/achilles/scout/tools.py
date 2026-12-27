"""Scout's tools. Each does one narrow job and returns plain text for the model to read.

- web_search      Tavily search (LinkedIn excluded)
- fetch_page      Tavily extract: the cleaned text of one page (LinkedIn refused)
- find_board      spot a company's applicant-tracking board in a URL or page and check it returns jobs
- check_sponsor   look a company up on the UK / NL sponsor register
- my_history      what the database already knows about a company: jobs seen, verdicts, her feedback

Every tool call is recorded, so the verify step can check that each suggestion rests on
something a tool really returned.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

import httpx
import psycopg
from psycopg.rows import dict_row

from achilles import filters
from achilles.config import SearchConfig

log = logging.getLogger(__name__)

TAVILY = "https://api.tavily.com"
BLOCKED_HOSTS = ("linkedin.com", "lnkd.in")
MAX_PAGE_CHARS = 12_000

# careers-site address patterns -> (ats, slug group). Workday keeps the whole careers URL.
BOARD_PATTERNS = [
    ("greenhouse", r"(?:boards|job-boards)(?:\.eu)?\.greenhouse\.io/(?:embed/job_board\?for=)?([\w-]+)"),
    ("lever_eu", r"jobs\.eu\.lever\.co/([\w-]+)"),
    ("lever", r"jobs\.lever\.co/([\w-]+)"),
    ("ashby", r"jobs\.ashbyhq\.com/([\w.-]+)"),
    ("smartrecruiters", r"(?:jobs|careers)\.smartrecruiters\.com/([\w-]+)"),
    ("workable", r"apply\.workable\.com/([\w-]+)"),
    ("personio", r"([\w-]+)\.jobs\.personio\.(?:de|com)"),
    ("recruitee", r"([\w-]+)\.recruitee\.com"),
]
WORKDAY = re.compile(r"https?://[\w-]+\.wd\d+\.myworkdayjobs\.com/(?:[a-z]{2}-[A-Z]{2}/)?[\w-]+")
NOT_SLUGS = {"embed", "jobs", "api", "v1", "careers", "www", "app", "boards", "job-boards"}


def blocked(url: str) -> bool:
    host = urlparse(url if "://" in url else f"https://{url}").netloc.lower()
    return any(host == b or host.endswith("." + b) for b in BLOCKED_HOSTS)


@dataclass
class Budget:
    searches: int = 40
    pages: int = 25
    used_searches: int = 0
    used_pages: int = 0

    def take(self, kind: str) -> bool:
        if kind == "search" and self.used_searches < self.searches:
            self.used_searches += 1
            return True
        if kind == "page" and self.used_pages < self.pages:
            self.used_pages += 1
            return True
        return False


@dataclass
class Evidence:
    """Everything the tools returned in one run: url -> text, and verified boards."""
    texts: dict[str, str] = field(default_factory=dict)
    boards: dict[tuple[str, str], dict] = field(default_factory=dict)
    sponsors: dict[str, str] = field(default_factory=dict)

    def add(self, url: str, text: str) -> None:
        if url and text:
            self.texts[url] = (self.texts.get(url, "") + "\n" + text)[-60_000:]


class Tools:
    def __init__(self, conn: psycopg.Connection | None, cfg: SearchConfig, companies: list[dict], *,
                 tavily_key: str | None, http: httpx.Client | None = None, registers: dict | None = None,
                 budget: Budget | None = None):
        self.conn, self.cfg, self.companies = conn, cfg, companies
        self.key, self.http = tavily_key, http or httpx.Client(timeout=30, follow_redirects=True)
        self._registers = registers
        self.budget = budget or Budget()
        self.evidence = Evidence()
        self.calls: list[dict] = []

    # ---- web ------------------------------------------------------------------

    def web_search(self, query: str) -> str:
        if not self.key:
            return "web search unavailable: no TAVILY_API_KEY"
        if not self.budget.take("search"):
            return "search budget used up for this run: finish this lead with what you have"
        resp = self.http.post(f"{TAVILY}/search", headers={"Authorization": f"Bearer {self.key}"},
                              json={"query": query, "max_results": 5, "search_depth": "basic",
                                    "exclude_domains": list(BLOCKED_HOSTS)})
        resp.raise_for_status()
        results = [r for r in resp.json().get("results", []) if not blocked(r.get("url", ""))]
        lines = []
        for r in results:
            self.evidence.add(r["url"], f"{r.get('title', '')}\n{r.get('content', '')}")
            lines.append(f"- {r.get('title', '')}\n  {r['url']}\n  {(r.get('content') or '')[:400]}")
        self.calls.append({"tool": "web_search", "query": query, "urls": [r["url"] for r in results]})
        return "\n".join(lines) or "no results"

    def fetch_page(self, url: str) -> str:
        if blocked(url):
            return "refused: LinkedIn pages are never fetched"
        if not self.key:
            return "page fetch unavailable: no TAVILY_API_KEY"
        if not self.budget.take("page"):
            return "page budget used up for this run"
        resp = self.http.post(f"{TAVILY}/extract", headers={"Authorization": f"Bearer {self.key}"},
                              json={"urls": [url]})
        resp.raise_for_status()
        got = resp.json().get("results") or []
        text = (got[0].get("raw_content") or "") if got else ""
        self.evidence.add(url, text)
        self.calls.append({"tool": "fetch_page", "url": url, "chars": len(text)})
        boards = self._spot_boards(url + "\n" + text)
        tail = f"\n\nJob boards linked from this page: {', '.join(boards)}" if boards else ""
        return (text[:MAX_PAGE_CHARS] or "page returned no text") + tail

    # ---- job boards -------------------------------------------------------------

    @staticmethod
    def spot_board(text: str) -> tuple[str, str] | None:
        if m := WORKDAY.search(text):
            return "workday", m.group(0)
        for ats, pattern in BOARD_PATTERNS:
            for m in re.finditer(pattern, text, re.I):
                if m.group(1).lower() not in NOT_SLUGS:
                    return ats, m.group(1)
        return None

    def _spot_boards(self, text: str) -> list[str]:
        found = []
        if m := WORKDAY.search(text):
            found.append(f"workday {m.group(0)}")
        for ats, pattern in BOARD_PATTERNS:
            for m in re.finditer(pattern, text, re.I):
                if m.group(1).lower() not in NOT_SLUGS:
                    found.append(f"{ats} {m.group(1)}")
        return list(dict.fromkeys(found))[:5]

    def find_board(self, company: str, where: str) -> str:
        """`where` is a careers URL, or 'ats slug' as printed by fetch_page."""
        parts = where.split()
        if len(parts) == 2 and parts[0] in {a for a, _ in BOARD_PATTERNS} | {"workday"}:
            spot = (parts[0], parts[1])
        else:
            spot = self.spot_board(where)
        if not spot:
            return ("no supported job board in that address (Greenhouse, Lever, Ashby, SmartRecruiters, "
                    "Workable, Personio, Recruitee, Workday)")
        ats, ident = spot
        entry = {"name": company, "ats": ats, ("url" if ats == "workday" else "slug"): ident}
        if any((c["ats"], c.get("slug") or c.get("url")) == (ats, ident) for c in self.companies):
            return f"{company} on {ats} ({ident}) is already in the daily search"
        from achilles.graph import fetch_company
        try:
            jobs = fetch_company(self.http, entry, self.cfg)
        except Exception as exc:  # noqa: BLE001
            self.calls.append({"tool": "find_board", "entry": entry, "ok": False})
            return f"board {ats} {ident} did not work: {str(exc)[:150]}"
        relevant = [j for j in jobs if filters.title_ok_text(j.title, self.cfg)]
        located = [j for j in relevant if filters.location_text_ok(j.location or "", self.cfg)]
        info = {"entry": entry, "roles": len(jobs), "relevant": len(relevant), "in_her_cities": len(located),
                "examples": [f"{j.title} ({j.location})" for j in (located or relevant)[:4]]}
        self.evidence.boards[(ats, ident)] = info
        self.calls.append({"tool": "find_board", "entry": entry, "ok": True, "roles": len(jobs)})
        return (f"board works: {ats} {ident}: {len(jobs)} open roles, {len(relevant)} with her kind of title, "
                f"{len(located)} of those in her cities. Examples: {'; '.join(info['examples']) or 'none'}")

    # ---- sponsor register and history ---------------------------------------------

    def registers(self) -> dict:
        if self._registers is None:
            from achilles import sponsors
            self._registers = {"gb": sponsors.load_uk(self.http), "nl": sponsors.load_nl(self.http)}
        return self._registers

    def check_sponsor(self, company: str, country: str) -> str:
        country = country.lower().replace("uk", "gb")
        if country == "de":
            status = "not_required (EU Blue Card needs no employer licence)"
        elif country not in ("gb", "nl"):
            return "only gb, nl and de are checked"
        else:
            reg = self.registers().get(country)
            if reg is None:
                status = "unknown (register unavailable today; unknown is not 'no')"
            else:
                hit = reg.match(company)
                status = f"listed as '{hit}'" if hit else "not_listed"
        self.evidence.sponsors[f"{company}|{country}"] = status
        self.calls.append({"tool": "check_sponsor", "company": company, "country": country, "status": status})
        return f"{company} ({country}): {status}"

    def my_history(self, company: str) -> str:
        if self.conn is None:
            return "no database"
        with self.conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""SELECT title, verdict, status, feedback, feedback_reason, first_seen_at::date AS seen
                           FROM jobs WHERE company ILIKE %s ORDER BY first_seen_at DESC LIMIT 12""",
                        (f"%{company}%",))
            rows = cur.fetchall()
        self.calls.append({"tool": "my_history", "company": company, "rows": len(rows)})
        if not rows:
            return f"no jobs from {company} seen so far"
        return "\n".join(f"- {r['seen']} {r['title']}: {r['verdict'] or 'not carded'}, {r['status']}"
                         + (f", she {r['feedback']}d it" if r["feedback"] else "")
                         + (f" ({r['feedback_reason']})" if r["feedback_reason"] else "") for r in rows)

    def run(self, action: str, arg: str, arg2: str = "") -> str:
        try:
            if action == "web_search":
                return self.web_search(arg)
            if action == "fetch_page":
                return self.fetch_page(arg)
            if action == "find_board":
                return self.find_board(arg2 or "unknown", arg)
            if action == "check_sponsor":
                return self.check_sponsor(arg, arg2 or "gb")
            if action == "my_history":
                return self.my_history(arg)
        except Exception as exc:  # noqa: BLE001 - a failing tool is an observation, not a crash
            log.warning("tool %s failed: %s", action, exc)
            return f"{action} failed: {str(exc)[:200]}"
        return f"unknown tool {action}"
