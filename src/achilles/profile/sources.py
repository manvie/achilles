"""Turn an uploaded file into plain text, and fingerprint it so unchanged uploads cost nothing."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path


def read_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if suffix == ".docx":
        try:
            import docx  # python-docx, optional
        except ImportError as exc:
            raise RuntimeError("install python-docx to read .docx files, or upload a PDF") from exc
        return "\n".join(p.text for p in docx.Document(path).paragraphs)
    if suffix in (".txt", ".md"):
        return path.read_text()
    raise ValueError(f"unsupported file type {suffix}; use PDF, DOCX or TXT")


def normalise(text: str) -> str:
    """Collapse whitespace and unify bullets and dashes, so layout changes don't count as edits."""
    text = text.replace("\u2022", " ").replace("\u25cf", " ").replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", text).strip()


def fingerprint(text: str) -> str:
    return hashlib.sha256(normalise(text).lower().encode()).hexdigest()


def contains(haystack: str, needle: str) -> bool:
    """Does the source really contain this quote? Guards against the model inventing evidence.
    Compares letters and digits only, so line breaks and PDF hyphenation don't cause misses."""
    squash = lambda s: re.sub(r"[^a-z0-9%$.]", "", s.lower())  # noqa: E731
    n = squash(needle)
    return bool(n) and n in squash(haystack)


def default_name(path: Path, kind: str) -> str:
    """'Manvie_Singh_CV_Applied_AI.pdf' -> 'CV: Applied AI'; LinkedIn's 'Profile.pdf' -> 'LinkedIn'."""
    if kind == "linkedin":
        return "LinkedIn"
    stem = re.sub(r"^.*?_CV_", "", path.stem)
    return f"CV: {stem.replace('_', ' ')}" if kind == "cv" else f"{kind}: {stem}"
