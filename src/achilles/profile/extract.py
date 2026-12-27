"""Read a new or revised source (CV, LinkedIn PDF) and propose changes to the profile.

One cheap model call compares the source with the current facts. Code then checks every result:
- each item must quote the source, and the quote must really be in it, or the item is dropped;
- facts the source simply repeats only gain this source as provenance, with no decision needed;
- new, changed, contradicted or vanished facts become proposals that wait for the candidate.
Nothing in the profile changes without her decision.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import psycopg
from pydantic import BaseModel, Field

from achilles import memory
from achilles.profile import store
from achilles.profile.models import Fact, Identity, Profile, ProposedChange
from achilles.profile.sources import contains, default_name, read_text

log = logging.getLogger(__name__)


class ExtractedItem(BaseModel):
    match: Literal["same", "updated", "new", "conflict"] = Field(
        description="same: an existing fact, stated the same way. updated: an existing fact with new "
                    "or more precise detail that does not contradict it. conflict: the source "
                    "contradicts an existing fact. new: not in the existing facts.")
    fact_id: str = Field(description="For same/updated/conflict, the existing fact's id. For new, a "
                                     "new lowercase slug such as 'sublime-eval-suite'.")
    fact: Fact | None = Field(None, description="The complete fact as it should read after this "
                                                "source. Required unless match is 'same'.")
    evidence: str = Field(description="A short verbatim quote from the source supporting this item.")
    reason: str = Field("", description="For updated or conflict: what differs, in one sentence.")


class Extraction(BaseModel):
    identity: Identity | None = Field(None, description="Name and contact details, if stated.")
    items: list[ExtractedItem]


SYSTEM = """You maintain a job seeker's evidence bank: a list of facts about her work that cover
letters and job matching rely on. You are given the current facts and one source document (a CV
or a LinkedIn profile). Compare them and report every claim in the source about her work,
education, skills or awards.

Rules:
- Be exact. Copy numbers as written ("2,100+", "~$0.50"). Never round, combine or infer numbers.
- One fact per distinct achievement or project. Job titles and dates are 'experience' facts.
- Record her part honestly in `role`: built, led, designed, co-founded, contributed, scoped.
  "Scoped" or "proposed" work was not built; say so in `avoid`.
- Mark 'conflict' whenever the source and an existing fact disagree on a number, date, title or
  outcome, even slightly, or state a result the other way round. Do not resolve conflicts.
- For 'updated', keep everything true in the existing fact and add the new detail.
- `evidence` must be copied word for word from the source, at most 30 words.
- Do not report a claim that is only in the existing facts."""


def _prompt(profile: Profile | None, source_name: str, text: str) -> str:
    current = profile.evidence_text() if profile else "(empty: this is the first source)"
    return (f"Current facts:\n{current}\n\nSource name: {source_name}\n"
            f"Source text:\n<<<\n{text}\n>>>")


def _unique_id(wanted: str, taken: set[str]) -> str:
    fid, n = wanted, 2
    while fid in taken:
        fid, n = f"{wanted}-{n}", n + 1
    return fid


def compare(profile: Profile | None, source_name: str, text: str, extraction: Extraction
            ) -> tuple[list[str], list[ProposedChange], int]:
    """Turn the model's comparison into (facts to tag with this source, proposals, items dropped)."""
    existing = {f.id: f for f in (profile.facts if profile else [])}
    taken = set(existing)
    confirmed, proposals, dropped, matched = [], [], 0, set()

    for item in extraction.items:
        if not contains(text, item.evidence):
            log.warning("dropped %s: quote not found in %s: %r", item.fact_id, source_name, item.evidence[:80])
            dropped += 1
            continue
        old = existing.get(item.fact_id)
        match = item.match if old or item.match == "new" else "new"  # unknown id -> treat as new
        if match != "new":
            matched.add(item.fact_id)
        if match == "same":
            confirmed.append(item.fact_id)
            continue
        if item.fact is None:
            dropped += 1
            continue
        if match == "new":
            fid = _unique_id(item.fact.id if item.fact.id else item.fact_id, taken)
            taken.add(fid)
            fact = item.fact.model_copy(update={"id": fid, "status": "needs_confirmation",
                                                "sources": [source_name]})
            proposals.append(ProposedChange(kind="add", fact_id=fid, proposed=fact,
                                            evidence=item.evidence, source=source_name))
            continue
        sources = sorted(set(old.sources) | {source_name})
        fact = item.fact.model_copy(update={"id": old.id, "sources": sources})
        if match == "updated" and fact.content() == old.content():
            confirmed.append(old.id)  # the model called it updated but nothing changed
            continue
        proposals.append(ProposedChange(kind=match, fact_id=old.id, proposed=fact, evidence=item.evidence,
                                        reason=item.reason, source=source_name))

    # Facts that only this source supported, and that the new version no longer mentions.
    for f in existing.values():
        if f.status != "retired" and f.sources == [source_name] and f.id not in matched:
            proposals.append(ProposedChange(kind="missing", fact_id=f.id, proposed=f, source=source_name,
                                            reason=f"No longer in {source_name}, its only source."))
    return confirmed, proposals, dropped


def ingest(conn: psycopg.Connection, llm, path: Path, kind: str = "cv", name: str | None = None) -> dict:
    """Store a source file and propose profile changes from it. Returns a summary."""
    name = name or default_name(path, kind)
    text = read_text(path)
    if len(text.strip()) < 200:
        raise ValueError(f"{path.name}: almost no text found; is it a scanned PDF?")
    source_id, changed = store.add_source(conn, kind, name, text, path.name)
    if not changed:
        return {"source": name, "changed": False}

    profile = store.load_profile(conn)
    lessons = memory.prompt_block(conn, "pb")  # approved lessons from past corrections
    system = f"{SYSTEM}\n\n{lessons}" if lessons else SYSTEM
    extraction, usage = llm.structured(system=system, prompt=_prompt(profile, name, text),
                                       schema=Extraction, role="fast", max_tokens=16000)
    memory.log_event(conn, "system", "system.llm_call", name, {"task": "pb.extract", **usage.as_dict()})

    if profile is None and extraction.identity:
        store.set_meta(conn, "identity", extraction.identity.model_dump())
    confirmed, proposals, dropped = compare(profile, name, text, extraction)
    for fid in confirmed:
        store.add_source_to_fact(conn, fid, name)
    store.save_changes(conn, source_id, proposals)
    return {"source": name, "changed": True, "confirmed": len(confirmed), "proposed": len(proposals),
            "dropped": dropped, "cost_usd": round(usage.cost_usd, 4)}
