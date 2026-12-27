"""Command line.

    achilles run | report | validate-boards          daily job discovery
    achilles profile ...                             PB: the profile builder
    achilles memory ...                              events and lessons
    achilles ui                                      the web app: Main, PB and CL tabs
    achilles match | letter --file advert.txt        job fit; cover letter
    achilles cards | top                             job cards for new jobs; today's best matches
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path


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
    sub.add_parser("ui", help="open the web app (needs: uv pip install -e '.[ui]')")
    cd = sub.add_parser("cards", help="make job cards for new jobs now (the morning run does this itself)")
    cd.add_argument("--sync", action="store_true", help="one call per job instead of a half-price batch")
    cd.add_argument("--days", type=int, default=3, help="jobs first seen in the last N days")
    cd.add_argument("--wait", type=float, default=20, help="minutes to wait for a batch to finish")
    tp = sub.add_parser("top", help="today's best matches")
    tp.add_argument("--n", type=int, default=10)
    for name, desc in (("match", "assess how well one job fits: verdict, fit, gaps, blockers, CV"),
                       ("letter", "assess a job, then write a checked cover letter for it")):
        sp = sub.add_parser(name, help=desc)
        src = sp.add_mutually_exclusive_group(required=True)
        src.add_argument("--file", type=Path, help="text file with the advert")
        src.add_argument("--url", help="job page (paste the text instead if the page loads by JavaScript)")
        sp.add_argument("--title", help="job title, if the advert text lacks it")
        sp.add_argument("--company", help="company, if the advert text lacks it")
        if name == "letter":
            sp.add_argument("--instruction", default="", help="e.g. 'lead with governance'")
            sp.add_argument("--approve", action="store_true", help="also write the .docx and .pdf")

    sc = sub.add_parser("scout", help="Scout: research companies, roles and cities to add (weekly)")
    scs = sc.add_subparsers(dest="action")
    scr = scs.add_parser("run", help="run Scout now (the default; about $0.15 and up to 40 searches)")
    scr.add_argument("--max-searches", type=int, default=40)
    scs.add_parser("list", help="suggestions waiting for a decision, and changes in use")
    for verb in ("approve", "reject"):
        sv = scs.add_parser(verb, help=f"{verb} a suggestion by id")
        sv.add_argument("id", type=int)
        sv.add_argument("--reason", default="")
    so = scs.add_parser("undo", help="stop using an approved change (by its change id from `scout list`)")
    so.add_argument("id", type=int)
    sg = scs.add_parser("suggest", help="queue a lead of yours for the next run (company, title, city or idea)")
    sg.add_argument("text")
    sg.add_argument("--why", default="")
    scs.add_parser("leads", help="your leads: waiting, and the answers from past runs")
    sx = scs.add_parser("remove", help="take a waiting lead out of the queue (by its id from `scout leads`)")
    sx.add_argument("id", type=int)

    pr = sub.add_parser("profile", help="PB: build and review the candidate profile")
    ps = pr.add_subparsers(dest="action", required=True)
    pi = ps.add_parser("import", help="load or update the profile from an edited YAML file")
    pi.add_argument("path", type=Path)
    pe = ps.add_parser("export", help="write the profile to a YAML file for editing")
    pe.add_argument("path", type=Path)
    pg = ps.add_parser("ingest", help="read a CV or LinkedIn PDF and propose changes (one model call)")
    pg.add_argument("files", type=Path, nargs="+")
    pg.add_argument("--kind", choices=["cv", "linkedin"], default="cv")
    pg.add_argument("--name", help="source name, e.g. 'CV: Applied AI' (default: from the file name)")
    ps.add_parser("changes", help="list changes waiting for a decision")
    for verb in ("accept", "reject"):
        pa = ps.add_parser(verb, help=f"{verb} proposed changes by id, or 'all'")
        pa.add_argument("ids", nargs="+")
    ps.add_parser("show", help="print the live facts as the models see them")

    mr = sub.add_parser("memory", help="events (what happened) and lessons (what was learned)")
    ms = mr.add_subparsers(dest="action", required=True)
    me = ms.add_parser("events", help="recent events")
    me.add_argument("--module")
    me.add_argument("--limit", type=int, default=30)
    ml = ms.add_parser("lessons", help="list lessons")
    ml.add_argument("--status", choices=["proposed", "active", "rejected", "retired"])
    mf = ms.add_parser("reflect", help="propose up to 3 lessons from recent events (one model call)")
    mf.add_argument("module")
    mf.add_argument("--days", type=int, default=7)
    for verb in ("accept", "reject", "retire"):
        mv = ms.add_parser(verb, help=f"{verb} a lesson")
        mv.add_argument("id", type=int)
        mv.add_argument("--note", default="")
    ms.add_parser("spend", help="model spend today and over the last 30 days")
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

    elif args.cmd == "ui":
        import subprocess
        import sys
        app = Path(__file__).parent / "ui" / "app.py"
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(app),
                        "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal"], check=False)

    elif args.cmd == "cards":
        from achilles import cards, db
        from achilles.config import env
        from achilles.graph import _client
        from achilles.llm import AnthropicLLM
        from achilles.profile import store
        with db.connect() as conn, _client() as http:
            profile = store.load_profile(conn)
            if profile is None:
                raise SystemExit("No profile yet: run `achilles profile import <file>` first.")
            stats = cards.card_jobs(conn, AnthropicLLM(), profile, mode="sync" if args.sync else "batch",
                                    wait_minutes=args.wait, days=args.days, http=http, reed_key=env("REED_API_KEY"))
            conn.commit()
        print(json.dumps({**stats, "cost_usd": round(stats["cost_usd"], 4)}))

    elif args.cmd == "top":
        from achilles import cards, db
        with db.connect() as conn:
            for r in cards.daily(conn, n=args.n):
                c = (r["card"] or {}).get("card", {})
                print(f"{r['verdict']:<16} {r['score']:>3.0f}  {r['company']} | {r['title']} | {r['location']}")
                bits = [c.get("work_mode", ""), c.get("office_days", ""), c.get("salary", ""), c.get("industry", "")]
                print("      " + " · ".join(b for b in bits if b) + f"  {r['url']}")

    elif args.cmd in ("match", "letter"):
        _match_or_letter(args)

    elif args.cmd == "scout":
        _scout(args)
    elif args.cmd == "profile":
        _profile(args)
    elif args.cmd == "memory":
        _memory(args)


def _scout(args) -> None:
    from achilles import db
    from achilles.scout import agent, overrides, requests

    action = args.action or "run"
    with db.connect() as conn:
        if action == "run":
            from achilles.config import env
            from achilles.graph import _client
            from achilles.llm import AnthropicLLM
            from achilles.profile import store
            from achilles.scout.tools import Budget
            profile = store.load_profile(conn)
            if profile is None:
                raise SystemExit("No profile yet: run `achilles profile import <file>` first.")
            if not env("TAVILY_API_KEY"):
                print("Note: TAVILY_API_KEY isn't set, so Scout can't search the web this run.")
            with _client() as http:
                stats = agent.run(conn, AnthropicLLM(), profile, tavily_key=env("TAVILY_API_KEY"), http=http,
                                  budget=Budget(searches=getattr(args, "max_searches", 40)))
            print(json.dumps(stats, indent=2, default=str))
        elif action == "list":
            for p in agent.proposals(conn):
                print(f"[{p['id']}] {p['kind']:<7} {p['title']}\n      {p['reason']}\n      "
                      f"evidence: \"{p['evidence_quote']}\" ({p['evidence_url']})")
            print("\nChanges in use:")
            for o in overrides.active(conn):
                print(f"  change {o['id']}: {o['kind']} {json.dumps(o['value'])}")
        elif action in ("approve", "reject"):
            oid = agent.decide(conn, args.id, action == "approve", args.reason)
            print(f"{action}d suggestion {args.id}" + (f" (change {oid} now in the daily search)" if oid else ""))
        elif action == "undo":
            overrides.switch_off(conn, args.id)
            conn.commit()
            print(f"change {args.id} switched off")
        elif action == "suggest":
            rid, _ = requests.add(conn, args.text, args.why)
            conn.commit()
            print(f"lead {rid} queued; Scout researches it in the next run, before its own leads")
        elif action == "leads":
            for r in requests.listing(conn):
                print(f"[{r['id']}] {r['status']:<9} {r['text']}" + (f"\n      {r['outcome']}" if r["outcome"] else ""))
        elif action == "remove":
            requests.remove(conn, args.id)
            conn.commit()
            print(f"lead {args.id} removed")


def _profile(args) -> None:
    from achilles import db
    from achilles.profile import extract, review, store

    with db.connect() as conn:
        if args.action == "import":
            for action, key in review.import_yaml(conn, args.path):
                print(f"{action:<7} {key}")
        elif args.action == "export":
            review.export_yaml(conn, args.path)
            print(f"wrote {args.path}")
        elif args.action == "ingest":
            from achilles.llm import AnthropicLLM
            llm = AnthropicLLM()
            for f in args.files:
                summary = extract.ingest(conn, llm, f, kind=args.kind, name=args.name)
                conn.commit()  # keep each file's work even if a later one fails
                print(json.dumps(summary))
        elif args.action == "changes":
            for cid, ch in store.pending_changes(conn):
                print(f"#{cid} {ch.kind:<8} {ch.fact_id}  ({ch.source})")
                if ch.reason:
                    print(f"    why: {ch.reason}")
                if ch.proposed and ch.kind != "missing":
                    print(f"    now: {ch.proposed.claim}")
                    if ch.proposed.metrics:
                        print(f"    numbers: {'; '.join(ch.proposed.metrics)}")
                if ch.evidence:
                    print(f"    source says: \"{ch.evidence}\"")
        elif args.action in ("accept", "reject"):
            ids = ([cid for cid, _ in store.pending_changes(conn)] if args.ids == ["all"]
                   else [int(i) for i in args.ids])
            for cid in ids:
                store.decide_change(conn, cid, accept=args.action == "accept")
            print(f"{args.action}ed {len(ids)} change(s)")
        elif args.action == "show":
            profile = store.load_profile(conn)
            print(profile.evidence_text() if profile else "no profile yet")
        conn.commit()


def _match_or_letter(args) -> None:
    from achilles import db, letters, match
    from achilles.llm import AnthropicLLM
    from achilles.profile import store

    advert = (match.fetch_advert(args.url) if args.url
              else match.Advert(text=args.file.read_text()))
    advert = advert.model_copy(update={k: v for k, v in (("title", args.title), ("company", args.company)) if v})
    llm = AnthropicLLM()
    with db.connect() as conn:
        profile = store.load_profile(conn)
        if profile is None:
            raise SystemExit("No profile yet: run `achilles profile import <file>` first.")
        match_id, m = match.assess(conn, llm, profile, advert)
        conn.commit()
        print(m.summary(), f"\n(cost ${m.cost_usd})\n")
        if args.cmd == "letter":
            if m.verdict == "Skip":
                print("Verdict is Skip; writing anyway, as you asked.\n")
            letter = letters.write(conn, llm, profile, match_id, m, advert, args.instruction)
            conn.commit()
            print(letter.text, f"\n\n({letter.words} words, cost ${letter.cost_usd}, letter #{letter.id})")
            for p in letter.problems:
                print(f"  ! {p}")
            if args.approve:
                letter = letters.approve(conn, letter, profile, m)
                conn.commit()
                print("\nSaved:", letter.files["docx"], "and", letter.files["pdf"])


def _memory(args) -> None:
    from datetime import datetime, timedelta, timezone

    from achilles import db, memory

    with db.connect() as conn:
        if args.action == "events":
            for e in memory.events(conn, module=args.module, limit=args.limit):
                print(f"{e['id']:>6} {e['at']:%Y-%m-%d %H:%M} {e['kind']:<26} {e['subject_id'] or ''}")
        elif args.action == "lessons":
            for r in memory.lessons(conn, status=args.status):
                print(f"#{r['id']} [{r['status']}] ({r['module']}) {r['text']}")
                if r["rationale"]:
                    print(f"    why: {r['rationale']}  (events {r['evidence']})")
        elif args.action == "reflect":
            from achilles.llm import AnthropicLLM
            ids = memory.reflect(conn, AnthropicLLM(), args.module, days=args.days)
            print(f"proposed {len(ids)} lesson(s): {ids}" if ids else "no clear pattern yet")
        elif args.action == "accept":
            memory.decide_lesson(conn, args.id, True, args.note)
        elif args.action == "reject":
            memory.decide_lesson(conn, args.id, False, args.note)
        elif args.action == "retire":
            memory.retire_lesson(conn, args.id, args.note)
        elif args.action == "spend":
            now = datetime.now(timezone.utc)
            today = now.replace(hour=0, minute=0, second=0, microsecond=0)
            print(f"today: ${memory.spend(conn, today):.4f}   "
                  f"last 30 days: ${memory.spend(conn, now - timedelta(days=30)):.4f}")
        conn.commit()


if __name__ == "__main__":
    main()
