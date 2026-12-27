"""Edit the whole profile as one YAML file: export, edit, import.

This is the quickest way to review the first draft or make many edits at once. On import, each
difference from the stored profile is saved as a versioned change and logged as an edit, so the
candidate's corrections feed the weekly review. Removing a fact from the file retires it; nothing
is ever deleted.
"""

from __future__ import annotations

from pathlib import Path

import psycopg
import yaml

from achilles.profile import store
from achilles.profile.models import Fact, Profile


def to_yaml(profile: Profile) -> str:
    data = profile.model_dump(exclude_none=True)
    for f in data["facts"]:  # drop empty lists so the file stays readable
        for k in [k for k, v in f.items() if v == []]:
            del f[k]
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)


def from_yaml(text: str) -> Profile:
    return Profile.model_validate(yaml.safe_load(text))


def diff(old: Profile | None, new: Profile) -> list[tuple[str, str]]:
    """List of (action, fact id or meta key) needed to turn `old` into `new`."""
    out: list[tuple[str, str]] = []
    if old is None or old.identity != new.identity:
        out.append(("meta", "identity"))
    if old is None or old.cv_versions != new.cv_versions:
        out.append(("meta", "cv_versions"))
    if old is None or old.open_questions != new.open_questions:
        out.append(("meta", "open_questions"))
    before = {f.id: f for f in (old.facts if old else [])}
    after = {f.id: f for f in new.facts}
    for fid, f in after.items():
        if fid not in before:
            out.append(("add", fid))
        elif f != before[fid]:
            out.append(("update", fid))
    for fid, f in before.items():
        if fid not in after and f.status != "retired":
            out.append(("retire", fid))
    return out


def import_yaml(conn: psycopg.Connection, path: Path) -> list[tuple[str, str]]:
    new = from_yaml(path.read_text())
    old = store.load_profile(conn)
    actions = diff(old, new)
    after = {f.id: f for f in new.facts}
    for action, key in actions:
        if action == "meta":
            value = getattr(new, key)
            store.set_meta(conn, key, value.model_dump() if hasattr(value, "model_dump")
                           else [v.model_dump() if hasattr(v, "model_dump") else v for v in value])
        elif action == "retire":
            f: Fact = old.fact(key)
            store.save_fact(conn, f.model_copy(update={"status": "retired"}), "retire", "removed in YAML edit")
        else:
            store.save_fact(conn, after[key], action, "YAML edit")
    return actions


def export_yaml(conn: psycopg.Connection, path: Path) -> None:
    profile = store.load_profile(conn)
    if profile is None:
        raise ValueError("no profile yet; import a YAML file or ingest a CV first")
    path.write_text(to_yaml(profile))
