"""The candidate profile: identity, CV versions, and a list of verified facts (the evidence bank).

Every claim a cover letter or match makes about the candidate must point to a fact here.
A fact records what was done, the numbers, where and when, the skills it shows, the candidate's
part in it, which sources say so, and wording that would overstate it.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

FactKind = Literal["experience", "achievement", "project", "skill", "education", "award"]
FactStatus = Literal["verified", "needs_confirmation", "retired"]
SLUG = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


class Fact(BaseModel):
    id: str = Field(description="Stable slug, e.g. 'amex-mitk'. Never reused for a different fact.")
    kind: FactKind
    claim: str = Field(description="One plain sentence stating what the candidate did or has.")
    employer: str | None = None
    title: str | None = None
    start: str | None = Field(None, description="YYYY-MM")
    end: str | None = Field(None, description="YYYY-MM, or 'present'")
    role: str | None = Field(None, description="Candidate's part: built, led, designed, co-founded, "
                                               "contributed, scoped, managed")
    metrics: list[str] = Field(default_factory=list, description="Numbers exactly as stated in sources")
    skills: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list, description="Names of sources that state it")
    status: FactStatus = "needs_confirmation"
    avoid: list[str] = Field(default_factory=list, description="Wording that would overstate this fact")
    note: str | None = None

    @field_validator("id")
    @classmethod
    def _slug(cls, v: str) -> str:
        if not SLUG.match(v):
            raise ValueError(f"fact id must be a lowercase slug like 'amex-mitk', got {v!r}")
        return v

    def content(self) -> dict:
        """Everything except provenance, for comparing two versions of a fact."""
        return self.model_dump(exclude={"sources"})


class Identity(BaseModel):
    name: str
    email: str | None = None
    phone: str | None = None
    linkedin: str | None = None
    website: str | None = None
    location: str | None = None


class CVVersion(BaseModel):
    name: str = Field(description="Source name, e.g. 'CV: Applied AI'")
    file: str | None = None
    headline: str | None = None
    role_families: list[str] = Field(default_factory=list,
                                     description="Role families this CV is the best choice for")


class Profile(BaseModel):
    identity: Identity
    cv_versions: list[CVVersion] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list,
                                      description="Skills or facts jobs ask about that no source covers")

    @field_validator("facts")
    @classmethod
    def _unique_ids(cls, facts: list[Fact]) -> list[Fact]:
        seen: set[str] = set()
        for f in facts:
            if f.id in seen:
                raise ValueError(f"duplicate fact id {f.id!r}")
            seen.add(f.id)
        return facts

    def fact(self, fact_id: str) -> Fact | None:
        return next((f for f in self.facts if f.id == fact_id), None)

    def live_facts(self) -> list[Fact]:
        return [f for f in self.facts if f.status != "retired"]

    def evidence_text(self) -> str:
        """The live facts as compact text for a prompt. At ~40 facts this is a few thousand tokens,
        so the whole bank goes into each prompt: no retrieval index needed."""
        out = []
        for f in self.live_facts():
            bits = [f"[{f.id}] ({f.kind}{', unconfirmed' if f.status != 'verified' else ''}) {f.claim}"]
            if f.employer or f.start:
                bits.append(f"  at {f.employer or '-'}, {f.start or '?'} to {f.end or '?'}")
            if f.metrics:
                bits.append(f"  numbers: {'; '.join(f.metrics)}")
            if f.avoid:
                bits.append(f"  never say: {'; '.join(f.avoid)}")
            out.append("\n".join(bits))
        return "\n".join(out)


ChangeKind = Literal["add", "update", "conflict", "missing"]


class ProposedChange(BaseModel):
    """A change to the profile that waits for the candidate's decision."""

    kind: ChangeKind
    fact_id: str
    proposed: Fact | None = Field(None, description="The fact as it would be after the change")
    evidence: str = Field("", description="The words in the source that support the change")
    reason: str = ""
    source: str = ""
