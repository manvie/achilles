from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(os.environ.get("ACHILLES_CONFIG_DIR", ROOT / "config"))


@dataclass
class SearchConfig:
    queries: list[str]
    title_include: list[re.Pattern]
    title_exclude: list[re.Pattern]
    locations: dict[str, dict]
    max_age_days: int = 21
    location_patterns: dict[str, list[re.Pattern]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | None = None) -> "SearchConfig":
        data = yaml.safe_load((path or CONFIG_DIR / "search.yaml").read_text())
        comp = lambda xs: [re.compile(x, re.I) for x in xs]  # noqa: E731
        locs = data["locations"]
        return cls(
            queries=data["queries"],
            title_include=comp(data["title_include"]),
            title_exclude=comp(data.get("title_exclude", [])),
            locations=locs,
            max_age_days=data.get("max_age_days", 21),
            location_patterns={c: comp(v["match"]) for c, v in locs.items()},
        )


def load_companies(path: Path | None = None) -> list[dict]:
    data = yaml.safe_load((path or CONFIG_DIR / "companies.yaml").read_text())
    return data.get("companies", [])


def env(name: str, default: str | None = None) -> str | None:
    """Secrets arrive as env vars (Cloud Run mounts them from Secret Manager)."""
    value = os.environ.get(name, default)
    return value.strip() if isinstance(value, str) else value
