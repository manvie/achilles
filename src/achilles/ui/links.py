"""Links shown on job cards."""

from __future__ import annotations

from urllib.parse import quote_plus


def advert_links(r: dict) -> str:
    """'Open the advert' plus a web search for the same job.

    Some boards (Arbeitnow, for one) make the browser download the page instead of showing it, and
    alert-email links can expire. The search finds the same job on the company's own careers page."""
    query = quote_plus(f'"{r["title"]}" {r["company"] or ""} job'.strip())
    search = f"[Search for this job](<https://www.google.com/search?q={query}>)"
    url = (r.get("url") or "").strip()
    return f"[Open the advert](<{url}>) · {search}" if url.startswith("http") else search
