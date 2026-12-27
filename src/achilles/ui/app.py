"""Achilles web app: three tabs, Main, PB and CL. Private, runs on your Mac.

    achilles ui            (or: streamlit run src/achilles/ui/app.py)

Needs DATABASE_URL in the environment, and ANTHROPIC_API_KEY to read a new CV.
"""

from __future__ import annotations

import tempfile
from contextlib import contextmanager
from pathlib import Path

import streamlit as st

from achilles import db, memory
from achilles.scout import agent as scout_agent
from achilles.ui.links import advert_links
from achilles.profile import extract, review, store
from achilles.profile.models import Fact, ProposedChange
from achilles.profile.sources import default_name

KINDS = ["experience", "achievement", "project", "skill", "education", "award"]
KIND_TITLE = {"experience": "Roles", "achievement": "Achievements", "project": "Projects",
              "skill": "Skills", "education": "Education", "award": "Awards"}
CHANGE_LABEL = {"add": "New fact", "update": "More detail", "conflict": "Contradiction",
                "missing": "No longer in source"}


@contextmanager
def conn():
    """One short connection per action, committed on success."""
    with db.connect() as c:
        yield c
        c.commit()


def split(text: str) -> list[str]:
    return [x.strip() for x in text.replace("\n", ";").split(";") if x.strip()]


def get_llm():
    from achilles.llm import AnthropicLLM
    return AnthropicLLM()


# ---- PB: profile builder ----------------------------------------------------

def pb_tab() -> None:
    with conn() as c:
        profile = store.load_profile(c)
        pending = store.pending_changes(c)
    if profile is None:
        st.info("No profile yet. Load one with `achilles profile import <file>`, or upload a CV below.")

    if profile:
        live = profile.live_facts()
        a, b, d, e = st.columns(4)
        a.metric("Live facts", len(live))
        b.metric("Unconfirmed", sum(f.status != "verified" for f in live))
        d.metric("Waiting for you", len(pending))
        e.metric("Open questions", len(profile.open_questions))

    upload_section()
    if pending:
        changes_section(profile, pending)
    if profile:
        if profile.open_questions:
            questions_section(profile)
        facts_section(profile)
        st.download_button("Download profile as YAML", review.to_yaml(profile),
                           file_name="profile.private.yaml", mime="text/yaml")


def upload_section() -> None:
    with st.expander("Upload a new or revised CV or LinkedIn PDF", expanded=False):
        f = st.file_uploader("File", type=["pdf", "docx", "txt"], key="upload")
        kind = st.radio("Type", ["cv", "linkedin"], horizontal=True,
                        format_func={"cv": "CV", "linkedin": "LinkedIn profile"}.get)
        if f is None:
            st.caption("Uploading a file whose text has not changed costs nothing.")
            return
        name = st.text_input("Source name", value=default_name(Path(f.name), kind),
                             help="Keep the same name for every version of the same CV.")
        if st.button("Read and propose changes", type="primary"):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / f.name
                path.write_bytes(f.getvalue())
                with st.spinner("Comparing with your profile..."), conn() as c:
                    summary = extract.ingest(c, get_llm(), path, kind=kind, name=name)
            if not summary["changed"]:
                st.success(f"{name}: no changes since the last upload. Nothing to review.")
            else:
                st.success(f"{name}: {summary['proposed']} change(s) to review, "
                           f"{summary['confirmed']} fact(s) confirmed. Cost ${summary['cost_usd']}.")
                st.rerun()


def changes_section(profile, pending: list[tuple[int, ProposedChange]]) -> None:
    st.subheader(f"Waiting for your decision ({len(pending)})")
    for cid, ch in pending:
        with st.container(border=True):
            st.markdown(f"**{CHANGE_LABEL[ch.kind]}** · `{ch.fact_id}` · from {ch.source}")
            if ch.reason:
                st.caption(ch.reason)
            old = profile.fact(ch.fact_id) if profile else None
            if old and ch.kind in ("update", "conflict"):
                left, right = st.columns(2)
                left.markdown(f"**Now**  \n{old.claim}  \n{'; '.join(old.metrics)}")
                right.markdown(f"**Proposed**  \n{ch.proposed.claim}  \n{'; '.join(ch.proposed.metrics)}")
            elif ch.proposed:
                st.write(ch.proposed.claim)
                if ch.proposed.metrics:
                    st.caption("Numbers: " + "; ".join(ch.proposed.metrics))
            if ch.evidence:
                st.markdown(f"> {ch.evidence}")

            edited = None
            if ch.kind != "missing":
                with st.expander("Correct it before accepting"):
                    claim = st.text_area("Claim", ch.proposed.claim, key=f"chg-claim{cid}")
                    avoid = st.text_input("Never say (separate with ;)", "; ".join(ch.proposed.avoid),
                                          key=f"chg-avoid{cid}")
                    if claim != ch.proposed.claim or avoid != "; ".join(ch.proposed.avoid):
                        edited = ch.proposed.model_copy(update={"claim": claim, "avoid": split(avoid)})
            accept_label = "Retire the fact" if ch.kind == "missing" else "Accept"
            b1, b2, _ = st.columns([1, 1, 4])
            if b1.button(accept_label, key=f"chg-ok{cid}", type="primary"):
                with conn() as c:
                    store.decide_change(c, cid, accept=True, edited=edited)
                st.rerun()
            if b2.button("Reject", key=f"chg-no{cid}"):
                with conn() as c:
                    store.decide_change(c, cid, accept=False)
                st.rerun()


def questions_section(profile) -> None:
    exp = st.expander(f"Questions jobs will ask ({len(profile.open_questions)})")
    exp.caption("Answer once; matching and letters will use the answer.")
    for i, q in enumerate(profile.open_questions):
        with exp.form(f"q{i}", border=True):
            st.write(q)
            answer = st.text_input("Your answer, as a fact (e.g. 'Used PyTorch for two NLP models at Amex')",
                                   key=f"qa{i}")
            c1, c2 = st.columns([1, 1])
            save, drop = c1.form_submit_button("Save as fact"), c2.form_submit_button("Not relevant")
        if save and answer.strip():
            fid = "answer-" + "-".join(w for w in q.lower().split()[:6] if w.isalnum())[:40].strip("-")
            fact = Fact(id=fid or f"answer-{i}", kind="skill", claim=answer.strip(),
                        sources=["Manvie (answer)"], status="verified")
            remaining = [x for x in profile.open_questions if x != q]
            with conn() as c:
                store.save_fact(c, fact, "add", f"answer to: {q}")
                store.set_meta(c, "open_questions", remaining)
            st.rerun()
        if drop:
            with conn() as c:
                store.set_meta(c, "open_questions", [x for x in profile.open_questions if x != q])
                memory.log_event(c, "pb", "pb.question_dismissed", None, {"question": q})
            st.rerun()


def facts_section(profile) -> None:
    st.subheader("Your evidence bank")
    f1, f2, f3 = st.columns([2, 2, 1])
    kinds = f1.multiselect("Kind", KINDS, default=[])
    query = f2.text_input("Search", placeholder="e.g. SHAP, Sublime, 2,100")
    show_retired = f3.checkbox("Show retired")
    facts = [f for f in profile.facts
             if (show_retired or f.status != "retired")
             and (not kinds or f.kind in kinds)
             and (not query or query.lower() in f.model_dump_json().lower())]
    st.caption(f"{len(facts)} fact(s)")
    for kind in KINDS:
        group = [f for f in facts if f.kind == kind]
        if group:
            st.markdown(f"**{KIND_TITLE[kind]}** ({len(group)})")
        for f in group:
            fact_row(f)


def fact_row(f: Fact) -> None:
    badge = {"verified": "", "needs_confirmation": " · unconfirmed", "retired": " · retired"}[f.status]
    with st.expander(f"{f.claim[:110]}{'…' if len(f.claim) > 110 else ''}{badge}"):
        fact_editor(f)


def fact_editor(f: Fact) -> None:
    with st.form(f"f-{f.id}", border=False):
        st.caption(f"`{f.id}` · {f.kind} · {f.employer or ''} {f.start or ''}–{f.end or ''} · "
                   f"sources: {', '.join(f.sources) or 'none'}")
        claim = st.text_area("Claim", f.claim, key=f"claim-{f.id}")
        c1, c2 = st.columns(2)
        metrics = c1.text_area("Numbers (one per line)", "\n".join(f.metrics), height=90, key=f"num-{f.id}")
        skills = c2.text_area("Skills (one per line)", "\n".join(f.skills), height=90, key=f"sk-{f.id}")
        avoid = st.text_area("Never say (one per line)", "\n".join(f.avoid), height=70, key=f"av-{f.id}")
        status = st.selectbox("Status", ["verified", "needs_confirmation", "retired"],
                              index=["verified", "needs_confirmation", "retired"].index(f.status),
                              key=f"st-{f.id}")
        if f.note:
            st.caption(f"Note: {f.note}")
        if st.form_submit_button("Save changes"):
            new = f.model_copy(update={"claim": claim.strip(), "metrics": split(metrics),
                                       "skills": split(skills), "avoid": split(avoid), "status": status})
            if new != f:
                action = "retire" if status == "retired" and f.status != "retired" else "update"
                with conn() as c:
                    store.save_fact(c, Fact.model_validate(new.model_dump()), action, "edited in PB tab")
                st.rerun()


# ---- placeholders for the next releases --------------------------------------

LABEL = {"individual_contributor": "individual contributor", "people_manager": "people manager",
         "fixed_term": "fixed-term", "not_stated": "not stated", "not_offered": "not offered"}


def nice(v) -> str:
    return LABEL.get(v, v) if isinstance(v, str) else v


def main_tab() -> None:
    with conn() as c:
        waiting = len(scout_agent.proposals(c))
    scout_label = f"Scout's suggestions ({waiting})" if waiting else "Scout's suggestions"
    view = st.radio("View", ["Today's matches", "All jobs", "My applications", scout_label], horizontal=True,
                    label_visibility="collapsed", key="main-view")
    if view == "Today's matches":
        today_view()
    elif view == "All jobs":
        all_jobs_view()
    elif view == "My applications":
        applications_view()
    else:
        scout_view()


SCOUT_REJECT_REASONS = ["Not my kind of company", "Wrong role or seniority", "Wrong location",
                        "No sponsorship", "Already know about it", "Other"]


LEAD_STATUS = {"queued": "Waiting for Sunday", "suggested": "Suggested", "dropped": "Dropped"}


def scout_view() -> None:
    from achilles.scout import overrides, requests

    st.caption("Scout researches companies, roles and cities each Sunday: your leads first, then up to 8 of its "
               "own. Nothing changes your daily search until you approve it.")
    suggest_lead_form()
    with conn() as c:
        waiting = scout_agent.proposals(c)
        in_use = overrides.active(c)
        mine = requests.listing(c)
        last = memory.events(c, kinds=["scout.run"], limit=1)
    queued = [r for r in mine if r["status"] == "queued"]
    if mine:
        with st.expander(f"Your leads ({len(queued)} waiting)" if queued else "Your leads", expanded=bool(queued)):
            for r in mine:
                left, right = st.columns([6, 1])
                origin = "From a job you liked · " if r["source"] == "more_like_this" else ""
                left.markdown(f"**{LEAD_STATUS[r['status']]}** · {r['text']}  \n"
                              f"{origin}added {r['created_at']:%d %b}" + (f" · {r['why']}" if r["why"] else ""))
                if r["outcome"]:
                    left.caption(r["outcome"])
                if r["status"] == "queued" and right.button("Remove", key=f"sl-rm-{r['id']}"):
                    with conn() as c:
                        requests.remove(c, r["id"])
                        c.commit()
                    st.rerun()
    if last:
        s = last[0]["payload"]
        st.caption(f"Last run {last[0]['at']:%a %d %b %H:%M}: {s.get('your_leads', 0)} of your leads and "
                   f"{s.get('leads', 0)} of Scout's researched, {s.get('searches', 0)} searches, "
                   f"{s.get('proposed', 0)} suggestions, ${s.get('cost_usd', 0):.2f}")
    if not waiting:
        st.info("No suggestions waiting. Scout runs every Sunday morning.")
    yours = [p for p in waiting if p.get("origin") == "user"]
    found = [p for p in waiting if p.get("origin") != "user"]
    if yours:
        st.markdown("##### From your leads")
        for p in yours:
            proposal_card(p)
    if found:
        if yours:
            st.markdown("##### Scout found")
        for p in found:
            proposal_card(p)
    if in_use:
        with st.expander(f"Changes in use ({len(in_use)})"):
            for o in in_use:
                v = o["value"]
                label = {"company": lambda: f"Company board: {v.get('name')} ({v['ats']})",
                         "role": lambda: f"Role: {v['query']}",
                         "city": lambda: f"City: {v['city']} ({v['country']})"}[o["kind"]]()
                left, right = st.columns([5, 1])
                left.markdown(f"{label} · since {o['created_at']:%d %b}")
                if right.button("Stop", key=f"sc-off-{o['id']}"):
                    with conn() as c:
                        overrides.switch_off(c, o["id"])
                        c.commit()
                    st.rerun()


def suggest_lead_form() -> None:
    from achilles.scout import requests

    with st.form("suggest-lead", clear_on_submit=True, border=True):
        st.markdown("**Suggest a lead**")
        text = st.text_input("A company, job title, city or idea",
                             placeholder="e.g. Revolut · Quant Researcher · Dublin · fintechs in Amsterdam with ML teams")
        why = st.text_input("Why (optional)", placeholder="e.g. a friend says they hire ML people")
        if st.form_submit_button("Add to Scout's queue"):
            if not text.strip():
                st.error("Type a company, job title, city or idea first.")
            else:
                with conn() as c:
                    requests.add(c, text, why)
                    c.commit()
                st.toast("Added. Scout researches it on Sunday, before its own leads.")


def proposal_card(p: dict) -> None:
    with st.container(border=True):
        st.markdown(f"**{p['title']}**  \n{p['reason']}")
        if p.get("request_text"):
            st.caption(f"You asked: {p['request_text']}")
        if p["rationale"]:
            st.caption(p["rationale"])
        facts = p["facts"] or {}
        bits = []
        if "roles" in facts:
            bits.append(f"{facts['relevant']} of {facts['roles']} open roles fit your titles, "
                        f"{facts['in_her_cities']} in your cities")
        for country, status in (facts.get("sponsor") or {}).items():
            bits.append(f"sponsor register ({country}): {status}")
        if bits:
            st.markdown(" · ".join(bits))
        if facts.get("examples"):
            st.caption("e.g. " + "; ".join(facts["examples"]))
        st.markdown(f"> “{p['evidence_quote']}”  \n[Source](<{p['evidence_url']}>)")
        a, b, _ = st.columns([1, 1.4, 3])
        if a.button("Approve", key=f"sc-ok-{p['id']}", type="primary"):
            with conn() as c:
                scout_agent.decide(c, p["id"], True)
            st.toast("Added to your daily search from tomorrow.")
            st.rerun()
        with b.popover("Reject"):
            why = st.radio("Why?", SCOUT_REJECT_REASONS, key=f"sc-why-{p['id']}")
            note = st.text_input("Anything else? (optional)", key=f"sc-note-{p['id']}")
            if st.button("Reject suggestion", key=f"sc-no-{p['id']}"):
                with conn() as c:
                    scout_agent.decide(c, p["id"], False, f"{why}: {note}" if note else why)
                st.rerun()


def today_view() -> None:
    from achilles import cards

    with conn() as c:
        top = cards.daily(c, n=10)
        waiting = cards.unscored(c)
        with c.cursor() as cur:
            cur.execute("SELECT COALESCE(SUM(array_length(fingerprints, 1)), 0) FROM card_batches WHERE status = 'submitted'")
            pending = cur.fetchone()[0]
    a, b, d = st.columns(3)
    a.metric("Today's matches", len(top))
    b.metric("Without a description", len(waiting))
    d.metric("Cards still being made", pending)
    if pending and st.button("Collect finished job cards"):
        with conn() as c, st.spinner("Collecting..."):
            cards.collect_pending(c, get_llm(), store.load_profile(c))
        st.rerun()
    if not top:
        st.info("No scored matches yet. Job cards are made in the morning run, or with `achilles cards`.")
    for r in top:
        job_card(r, where="top")
    if waiting:
        with st.expander(f"Jobs without a description ({len(waiting)}): open the link, paste into CL to check"):
            for r in waiting:
                job_card(r, where="wait", compact=True)


def all_jobs_view() -> None:
    from achilles import cards

    f1, f2, f3, f4 = st.columns([1.2, 2.2, 1.6, 1])
    days = f1.selectbox("First seen", [1, 3, 7, 14, 30], index=2, format_func=lambda d: f"last {d} day(s)")
    verdicts = f2.multiselect("Verdict", ["Apply", "Apply (stretch)", "Skip", "Unscored", "Not carded yet"],
                              placeholder="All verdicts")
    text = f3.text_input("Search", placeholder="title, company or city")
    hidden = f4.checkbox("Show hidden", help="Jobs you marked 'Not for me', and fully remote ones")
    limit = st.session_state.get("browse-limit", 30)
    with conn() as c:
        rows = cards.browse(c, days=days, verdicts=verdicts, text=text, show_hidden=hidden, limit=limit)
    st.caption(f"{len(rows)} job(s) shown")
    for r in rows:
        job_card(r, where="all", compact=True)
    if len(rows) == limit and st.button("Show more"):
        st.session_state["browse-limit"] = limit + 30
        st.rerun()


def applications_view() -> None:
    from achilles import cards

    with conn() as c:
        rows = cards.applications(c)
    if not rows:
        st.info("Nothing yet. Press 'Applied' on any job to track it here.")
        return
    counts = {s: sum(r["status"] == s for r in rows) for s in cards.APPLICATION_STAGES}
    st.caption(" · ".join(f"{s.capitalize()}: {n}" for s, n in counts.items()))
    for r in rows:
        with st.container(border=True):
            left, right = st.columns([4, 1.4])
            left.markdown(f"**{r['title']}** · {r['company']} · {r['location'] or ''}  \n"
                          f"{r['verdict'] or 'not carded'}"
                          + (f" · {r['score']:.0f}/100" if r["score"] is not None else "") + f" · {advert_links(r)}")
            stage = right.selectbox("Stage", cards.APPLICATION_STAGES, index=cards.APPLICATION_STAGES.index(r["status"]),
                                    key=f"app-stage{r['fingerprint']}", label_visibility="collapsed")
            if stage != r["status"]:
                with conn() as c:
                    cards.set_status(c, r["fingerprint"], stage)
                st.rerun()


def feedback_bar(r: dict, where: str) -> None:
    """Like / Not for me (with a reason) / Applied / Write a letter, on any job."""
    from achilles import cards

    k = f"{where}-{r['fingerprint']}"
    liked, disliked = r.get("feedback") == "like", r.get("feedback") == "dislike"
    applied = r.get("status") in cards.APPLICATION_STAGES
    state = ("You liked this" if liked else f"Not for me: {r.get('feedback_reason') or 'no reason'}" if disliked
             else r["status"].capitalize() if applied else "")
    b1, b2, b3, b4, b6, b5 = st.columns([1, 1.4, 1, 1.4, 1.5, 1.6])
    if b1.button("Liked" if liked else "Like", key=f"fb-like-{k}", type="primary" if liked else "secondary"):
        with conn() as c:
            cards.give_feedback(c, r["fingerprint"], "clear" if liked else "like")
        st.rerun()
    if disliked or r.get("status") == "filtered_remote":
        if b2.button("Undo", key=f"fb-undo-{k}"):
            with conn() as c:
                cards.give_feedback(c, r["fingerprint"], "clear")
            st.rerun()
    else:
        with b2.popover("Not for me"):
            reason = st.radio("Why?", cards.DISLIKE_REASONS, key=f"fb-why-{k}")
            note = st.text_input("Anything else? (optional)", key=f"fb-note-{k}")
            if st.button("Hide this job", key=f"fb-dis-{k}", type="primary"):
                with conn() as c:
                    cards.give_feedback(c, r["fingerprint"], "dislike", f"{reason}: {note}" if note else reason)
                st.toast(f"Hidden ({reason}). Find it again under All jobs, Show hidden.")
                st.rerun()
    if b3.button("Applied", key=f"fb-app-{k}", disabled=applied):
        with conn() as c:
            cards.set_status(c, r["fingerprint"], "applied")
        st.rerun()
    if b4.button("Write a letter", key=f"fb-cl-{k}"):
        st.session_state.cl_job = r["fingerprint"]
        st.success("Ready in the CL tab.")
    if b6.button("More like this", key=f"fb-more-{k}", help="Ask Scout to find similar teams at other companies "
                                                              "in its next weekly run"):
        from achilles.scout import requests
        with conn() as c:
            _, created = requests.more_like_this(c, r["fingerprint"])
            c.commit()
        st.toast("Added to Scout's queue for Sunday." if created else "Already in Scout's queue.")
    if state:
        b5.caption(state)


def job_card(r: dict, where: str, compact: bool = False) -> None:
    c = (r.get("card") or {}).get("card", {})
    with st.container(border=True):
        verdict, score = r.get("verdict"), r.get("score")
        head = f"**{r['title']}**, {r['company']}, {r['location'] or ''}"
        if compact:
            label = verdict or "Not carded yet"
            st.markdown(f"{head}  \n{label}{f' · {score:.0f}/100' if score is not None else ''} · {r['source']} · "
                        f"first seen {r['first_seen_at']:%d %b} · {advert_links(r)}")
        else:
            VERDICT_STYLE.get(verdict, st.info)(f"**{verdict}** · {score:.0f}/100 · {head}")
        if c:
            card_body(r, c, compact)
        feedback_bar(r, where)


def card_body(r: dict, c: dict, compact: bool) -> None:
    facts = [nice(c.get("work_mode")), c.get("office_days"), c.get("salary"), c.get("industry"),
             nice(c.get("contract")), nice(c.get("people_manager")), c.get("years_experience")]
    line = " · ".join(f for f in facts if f and f != "unclear")
    if compact:
        with st.expander("Job card"):
            card_details(r, c, line)
        return
    st.markdown(line)
    extra = [f"**Sponsorship** advert: {nice(c.get('sponsorship', 'not_stated'))}, register: {r['sponsor_status']}"]
    if c.get("relocation"):
        extra.append(f"**Relocation** {c['relocation']}")
    if c.get("closing_date"):
        extra.append(f"**Closes** {c['closing_date']}")
    st.markdown("  \n".join(extra))
    if c.get("agency"):
        st.caption("Posted by an agency: the sponsor check is about the agency, not the employer.")
    for bl in c.get("blockers", []):
        st.error(f"Blocker ({bl['kind']}): \"{bl['quote']}\"")
    left, right = st.columns(2)
    left.markdown("**Why it fits**\n\n" + ("\n".join(f"- {x['text']}" for x in c.get("good_match", [])) or "-"))
    right.markdown("**Watch out**\n\n" + ("\n".join(f"- {x['text']}" for x in c.get("bad_match", [])) or "-"))
    with st.expander("Details"):
        card_details(r, c, "")


def card_details(r: dict, c: dict, line: str) -> None:
    if line:
        st.markdown(line)
        st.markdown(f"**Sponsorship** advert: {nice(c.get('sponsorship', 'not_stated'))}, register: {r['sponsor_status']}")
        good = "; ".join(x["text"] for x in c.get("good_match", []))
        bad = "; ".join(x["text"] for x in c.get("bad_match", []))
        if good:
            st.markdown(f"**Why it fits** {good}")
        if bad:
            st.markdown(f"**Watch out** {bad}")
        for bl in c.get("blockers", []):
            st.markdown(f"**Blocker ({bl['kind']})** \"{bl['quote']}\"")
    reqs = c.get("requirements", [])
    if reqs:
        st.markdown("**Required skills**\n\n" + "\n".join(
            f"- {RATING_MARK.get(q['rating'], q['rating'])} · {q['text']}{' (essential)' if q['essential'] else ''}"
            for q in reqs))
    rows = [("Send", c.get("cv_version")), ("Tech stack", ", ".join(c.get("tech_stack", []))),
            ("Selection stages", c.get("selection_stages")), ("Benefits", "; ".join(c.get("benefits", []))),
            ("Relocation", c.get("relocation") if line else ""), ("Closes", c.get("closing_date") if line else ""),
            ("Language", c.get("language")), ("Clearance", c.get("clearance")),
            ("Team", c.get("team_size")), ("Where", c.get("work_mode_quote"))]
    st.markdown("  \n".join(f"**{k}** {v}" for k, v in rows if v))
    if c.get("culture_signals"):
        st.markdown("**Culture, in the advert's words** " + "; ".join(f"“{q}”" for q in c["culture_signals"]))
    if c.get("red_flags"):
        st.markdown("**Possible red flags** " + "; ".join(f"“{q}”" for q in c["red_flags"]))
    st.markdown(advert_links(r))


VERDICT_STYLE = {"Apply": st.success, "Apply (stretch)": st.warning, "Skip": st.error}
RATING_MARK = {"strong": "strong", "partial": "partial", "gap": "gap", "unknown": "unclear"}


def cl_tab() -> None:
    from achilles import letters, match

    with conn() as c:
        profile = store.load_profile(c)
    if profile is None:
        st.info("Load your profile in the PB tab first.")
        return

    cl_job = st.session_state.get("cl_job")
    if cl_job:
        with conn() as c, c.cursor() as cur:
            cur.execute("SELECT title, company FROM jobs WHERE fingerprint = %s", (cl_job,))
            row = cur.fetchone()
        if row:
            st.info(f"From Main: **{row[0]}**, {row[1]}")
            if st.button("Check fit for this job", type="primary", key="cl-from-main"):
                with st.spinner("Reading the advert against your profile..."), conn() as c:
                    advert = match.advert_from_job(c, cl_job)
                    st.session_state.match_id, _ = match.assess(c, get_llm(), profile, advert)
                st.session_state.pop("letter_id", None)
                st.session_state.pop("cl_job", None)
                st.rerun()

    with st.form("advert"):
        st.markdown("**1. The job**")
        how = st.radio("Advert", ["Paste the text", "Link to the job page"], horizontal=True,
                       label_visibility="collapsed")
        c1, c2 = st.columns(2)
        title = c1.text_input("Job title (optional)")
        company = c2.text_input("Company (optional)")
        text = st.text_area("Advert text", height=200) if how == "Paste the text" else ""
        url = st.text_input("Job page link") if how != "Paste the text" else ""
        go = st.form_submit_button("Check fit", type="primary")
    if go:
        try:
            advert = match.fetch_advert(url) if url else match.Advert(text=text)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            st.error(f"Couldn't read that page: {exc}")
            return
        if len(advert.text.strip()) < 300:
            st.error("Paste the full advert (at least a few paragraphs).")
            return
        advert = advert.model_copy(update={k: v for k, v in (("title", title), ("company", company)) if v})
        with st.spinner("Reading the advert against your profile..."), conn() as c:
            st.session_state.match_id, _ = match.assess(c, get_llm(), profile, advert)
        st.session_state.pop("letter_id", None)

    match_id = st.session_state.get("match_id")
    if match_id:
        with conn() as c:
            advert, m = match.load(c, match_id)
        fit_card(m, profile)
        letter_section(profile, match_id, advert, m)
    past_letters()


def fit_card(m, profile) -> None:
    d = m.draft
    st.markdown("**2. Fit**")
    VERDICT_STYLE[m.verdict](f"**{m.verdict}** · {m.score}/100 · {d.title}, {d.company}"
                             f"{', ' + d.location if d.location else ''}")
    a, b = st.columns(2)
    a.markdown("**Fit**\n\n" + "\n".join(f"- {r.text}" for r in m.strengths[:6]) if m.strengths else "**Fit**\n\n- none clear")
    b.markdown("**Gaps**\n\n" + "\n".join(f"- {r.text}{' (essential)' if r.essential else ''}" for r in m.gaps[:6])
               if m.gaps else "**Gaps**\n\n- none found")
    blockers = "; ".join(f'{x.kind}: "{x.quote}"' for x in d.blockers) or "none stated"
    st.markdown(f"**Blockers:** {blockers}  \n**Sponsorship:** {d.sponsorship.replace('_', ' ')}  \n"
                f"**Send:** {d.cv_version}  \n**Interview:** {d.interview_process or 'not stated in the advert'}"
                + (f"  \n**Salary:** {d.salary}" if d.salary else ""))
    with st.expander(f"Every requirement ({len(d.requirements)})"):
        facts = {f.id: f for f in profile.facts}
        for r in d.requirements:
            st.markdown(f"- **{RATING_MARK[r.rating]}** · {r.text}{' · essential' if r.essential else ''}  \n"
                        f"  _{r.note}_" + (f"  \n  evidence: {', '.join(r.fact_ids)}" if r.fact_ids else ""))
    st.caption(f"Assessment cost ${m.cost_usd}")


def letter_section(profile, match_id: int, advert, m) -> None:
    from achilles import letters

    st.markdown("**3. Cover letter**")
    instruction = st.text_input("Anything to steer it? (optional)", placeholder="e.g. lead with governance; keep it short",
                                key=f"letter-instr{match_id}")
    if st.button("Write cover letter" if "letter_id" not in st.session_state else "Redraft with this instruction",
                 type="primary", key=f"letter-write{match_id}"):
        base = None
        if "letter_id" in st.session_state:
            with conn() as c:
                base = letters.load(c, st.session_state.letter_id)
        with st.spinner("Writing, checking every claim, revising..."), conn() as c:
            st.session_state.letter_id = letters.write(c, get_llm(), profile, match_id, m, advert,
                                                       instruction, base=base).id
    letter_id = st.session_state.get("letter_id")
    if not letter_id:
        return
    with conn() as c:
        letter = letters.load(c, letter_id)
    st.caption(f"Version {letter.version} · {letter.words} words · cost ${letter.cost_usd}"
               f"{' · approved' if letter.status == 'approved' else ''}")
    for p in letter.problems:
        st.warning(p)
    edited = st.text_area("Letter (edit freely)", letter.text, height=380, key=f"letter-text{letter.id}")
    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("Save my edits", key=f"letter-save{letter.id}", disabled=edited.strip() == letter.text.strip()):
        with conn() as c:
            st.session_state.letter_id = letters.save_edit(c, letter, edited, profile, advert).id
        st.rerun()
    if b2.button("Approve and create files", key=f"letter-ok{letter.id}", type="primary",
                 disabled=edited.strip() != letter.text.strip()):
        with conn() as c:
            letter = letters.approve(c, letter, profile, m)
        st.success("Saved as Calibri .docx and .pdf.")
    if letter.files:
        file_buttons(letter.files, f"cur{letter.id}")
    claims = [s for s in letter.sentences if s.about == "candidate"]
    if claims:
        with st.expander("The fact behind each claim"):
            for s in claims:
                st.markdown(f"- {s.text}  \n  `{', '.join(s.fact_ids)}`")


def file_buttons(files: dict, key: str) -> None:
    cols = st.columns(4)
    for i, (kind, path) in enumerate(files.items()):
        p = Path(path)
        if p.exists():
            mime = "application/pdf" if kind == "pdf" else \
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            cols[i].download_button(f"Download .{kind}", p.read_bytes(), file_name=p.name, mime=mime,
                                    key=f"{key}{kind}")


def past_letters() -> None:
    from achilles import letters

    with conn() as c:
        rows = letters.history(c)
    if not rows:
        return
    with st.expander(f"Past letters ({len(rows)})"):
        for r in rows:
            st.markdown(f"**{r['company'] or '?'}**, {r['title'] or '?'} · v{r['version']} · {r['status']} · "
                        f"{r['created_at']:%d %b %Y}")
            if r["files"]:
                file_buttons(r["files"], f"past{r['id']}")


def memory_sidebar() -> None:
    from datetime import datetime, timedelta, timezone
    with st.sidebar, conn() as c:
        st.subheader("Memory")
        now = datetime.now(timezone.utc)
        st.caption(f"Model spend, last 30 days: ${memory.spend(c, now - timedelta(days=30)):.4f}")
        proposed = memory.lessons(c, status="proposed")
        if proposed:
            st.markdown("**Lessons to review**")
        for r in proposed:
            st.write(f"({r['module']}) {r['text']}")
            st.caption(r["rationale"] or "")
            a, b = st.columns(2)
            if a.button("Accept", key=f"la{r['id']}"):
                memory.decide_lesson(c, r["id"], True)
                c.commit(); st.rerun()
            if b.button("Reject", key=f"lr{r['id']}"):
                memory.decide_lesson(c, r["id"], False)
                c.commit(); st.rerun()
        active = memory.lessons(c, status="active")
        if active:
            st.markdown(f"**Active lessons ({len(active)})**")
            for r in active:
                st.caption(f"({r['module']}) {r['text']}")
        st.markdown("**Recent activity**")
        for e in memory.events(c, limit=8):
            what = e["kind"].split(".", 1)[-1].replace("_", " ")
            p = e["payload"] or {}
            about = " at ".join(x for x in [p.get("title"), p.get("company")] if x) or (e["subject_id"] or "")[:28]
            st.caption(f"{e['at']:%d %b %H:%M} · {what} · {about}")


def main() -> None:
    st.set_page_config(page_title="Achilles", layout="wide")
    st.title("Achilles")
    memory_sidebar()
    t_main, t_pb, t_cl = st.tabs(["Main", "PB · Profile", "CL · Cover letter"])
    with t_main:
        main_tab()
    with t_pb:
        pb_tab()
    with t_cl:
        cl_tab()


main()
