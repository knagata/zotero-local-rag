"""Reuse PDF text-layer measurements, never index coverage verdicts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src import source_verification


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class SourcePageCache:
    """One bounded cache in the previous audit report, keyed by PDF bytes."""

    def __init__(self, report_path: Path, *, refresh: bool = False):
        import fitz

        implementation = _digest(Path(source_verification.__file__))
        self.version = f"1:{fitz.VersionBind}:{implementation}"
        self.entries: dict[str, list[int]] = {}
        self.reused = 0
        self.measured = 0
        self.previous = {} if refresh else self._load(report_path)

    def _load(self, path: Path) -> dict:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        cache = report.get("source_page_cache") if isinstance(report, dict) else None
        if not isinstance(cache, dict) or cache.get("version") != self.version:
            return {}
        entries = cache.get("entries")
        return entries if isinstance(entries, dict) else {}

    def measure(self, path: Path) -> dict[int, int]:
        before = _identity(path)
        digest = _digest(path)
        counts = self.entries.get(digest, self.previous.get(digest))
        hit = isinstance(counts, list) and bool(counts) and all(
            type(count) is int and count >= 0 for count in counts
        )
        if hit:
            pages = dict(enumerate(counts, start=1))
        else:
            pages = source_verification.source_page_chars(path)
            counts = list(pages.values())
        if _identity(path) != before:
            raise OSError("PDF changed while it was being audited")
        self.entries[digest] = counts
        self.reused += int(hit)
        self.measured += int(not hit)
        return pages

    def report(self) -> dict:
        return {"version": self.version, "entries": self.entries,
                "reused": self.reused, "measured": self.measured}
