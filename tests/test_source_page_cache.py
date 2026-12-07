import json
import os

import pytest

from scripts import source_page_cache


def test_cache_binds_pdf_bytes_even_when_size_and_mtime_match(tmp_path, monkeypatch):
    source = tmp_path / "source.pdf"
    source.write_bytes(b"old")
    original = source.stat()
    report = tmp_path / "audit.json"
    monkeypatch.setattr(source_page_cache.source_verification, "source_page_chars",
                        lambda path: {1: 20 if path.read_bytes() == b"old" else 30})
    cache = source_page_cache.SourcePageCache(report)
    assert cache.measure(source) == {1: 20}
    report.write_text(json.dumps({"source_page_cache": cache.report()}))
    cached = source_page_cache.SourcePageCache(report)
    assert cached.measure(source) == {1: 20}
    assert cached.reused == 1
    source.write_bytes(b"new")
    os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert cached.measure(source) == {1: 30}
    assert cached.measured == 1


@pytest.mark.parametrize("case", ["forced", "outdated", "invalid", "invalid-counts"])
def test_unusable_cache_runs_fresh_measurement(tmp_path, monkeypatch, case):
    source = tmp_path / "source.pdf"
    source.touch()
    report = tmp_path / "audit.json"
    def measure(path):
        return {1: 42}
    monkeypatch.setattr(source_page_cache.source_verification, "source_page_chars", measure)
    cache = source_page_cache.SourcePageCache(report)
    cache.measure(source)
    record = cache.report()
    if case == "outdated":
        record["version"] = "older"
    if case == "invalid-counts":
        record["entries"][source_page_cache._digest(source)] = [-1]
    report.write_text("{" if case == "invalid" else json.dumps({"source_page_cache": record}))
    next_cache = source_page_cache.SourcePageCache(report, refresh=(case == "forced"))
    assert next_cache.measure(source) == {1: 42}
    assert next_cache.measured == 1


def test_changed_during_measurement_is_not_saved(tmp_path, monkeypatch):
    source = tmp_path / "source.pdf"
    source.touch()
    def measure(path):
        path.write_bytes(b"replacement")
        return {1: 42}
    monkeypatch.setattr(source_page_cache.source_verification, "source_page_chars", measure)
    cache = source_page_cache.SourcePageCache(tmp_path / "report.json")
    with pytest.raises(OSError, match="changed"):
        cache.measure(source)
    assert cache.entries == {}
