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
                    claim = st.text_area("Claim", ch.proposed.claim, key=f"c{cid}")
                    avoid = st.text_input("Never say (separate with ;)", "; ".join(ch.proposed.avoid),
                                          key=f"a{cid}")
                    if claim != ch.proposed.claim or avoid != "; ".join(ch.proposed.avoid):
                        edited = ch.proposed.model_copy(update={"claim": claim, "avoid": split(avoid)})
            accept_label = "Retire the fact" if ch.kind == "missing" else "Accept"
            b1, b2, _ = st.columns([1, 1, 4])
            if b1.button(accept_label, key=f"ok{cid}", type="primary"):
                with conn() as c:
                    store.decide_change(c, cid, accept=True, edited=edited)
                st.rerun()
            if b2.button("Reject", key=f"no{cid}"):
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

def main_tab() -> None:
    st.info("Coming in release 2: your daily ten well-matched jobs, with fit, gaps and blockers.")
    with conn() as c:
        rows = db.recent(c, days=1)
    st.caption(f"{len(rows)} job(s) first seen in the last day by the morning run.")


def cl_tab() -> None:
    st.info("Coming next: paste a job, see your best matches, and get a checked cover letter.")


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
            st.caption(f"{e['at']:%d %b %H:%M} · {what} · {e['subject_id'] or ''}")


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
