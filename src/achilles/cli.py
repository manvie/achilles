"""Command line: `achilles run | report | validate-boards`."""

from __future__ import annotations

import argparse
import json
import logging


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per HTTP request is too noisy
    p = argparse.ArgumentParser(prog="achilles")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="collect, filter, dedupe, sponsor-check and store today's jobs")
    r.add_argument("--dry-run", action="store_true", help="don't touch the database; print a sample")
    rep = sub.add_parser("report", help="show jobs first seen in the last N days")
    rep.add_argument("--days", type=int, default=1)
    sub.add_parser("validate-boards", help="check every company board in config/companies.yaml")
    args = p.parse_args(argv)

    if args.cmd == "run":
        from achilles.graph import run
        state = run(dry_run=args.dry_run)
        print(json.dumps({"stats": state.get("stats"), "errors": state.get("errors")}, indent=2, default=str))
        if args.dry_run:
            for j in state["jobs"][:25]:
                print(f"[{j.sponsor_status:>12}] {j.company} | {j.title} | {j.location} | {j.url}")

    elif args.cmd == "report":
        from achilles import db
        with db.connect() as conn:
            for row in db.recent(conn, days=args.days):
                print(f"[{row['sponsor_status']:>12}] {row['company']} | {row['title']} | "
                      f"{row['location']} | {row['url']}")

    elif args.cmd == "validate-boards":
        from achilles.config import SearchConfig, load_companies
        from achilles.graph import _client, fetch_company
        cfg = SearchConfig.load()
        with _client() as client:
            for c in load_companies():
                name = c.get("slug") or c.get("url")
                try:
                    n = len(fetch_company(client, c, cfg))
                    print(f"OK    {c['ats']:<15} {name:<45} {n} roles")
                except Exception as exc:
                    print(f"FAIL  {c['ats']:<15} {name:<45} {str(exc)[:80]}")


if __name__ == "__main__":
    main()
