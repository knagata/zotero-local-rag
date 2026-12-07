from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "verify_against_source", ROOT / "scripts" / "verify_against_source.py",
)
MODULE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MODULE)


def _connection():
    connection = MagicMock()
    connection.execute.return_value = []
    return connection


def test_cli_uses_the_explicit_manifest_and_chroma_paths():
    manifest = Path("/tmp/server-manifest.json")
    chroma_dir = Path("/tmp/server-chroma")
    observed: dict[str, Path] = {}

    def collection_rows(_collection: str, *, chroma_dir: Path):
        observed["chroma_dir"] = chroma_dir
        return []

    def manifest_loader(path: Path):
        observed["manifest"] = path
        return {"files": {}}

    with (
        patch.object(MODULE, "_collection_rows", side_effect=collection_rows),
        patch.object(MODULE, "load_manifest", side_effect=manifest_loader),
        patch.object(MODULE, "get_db_connection", return_value=_connection()),
        patch.object(sys, "argv", [
                "verify_against_source.py", "--collection", "zotero_paragraphs_v3",
            "--manifest", str(manifest), "--chroma-dir", str(chroma_dir),
        ]),
    ):
        assert MODULE.main() == 0

    assert observed == {"chroma_dir": chroma_dir, "manifest": manifest}


def test_cli_fails_when_a_readable_pdf_page_is_missing_from_the_index():
    with TemporaryDirectory() as directory:
        source = Path(directory) / "source.pdf"
        source.touch()
        with (
            patch.object(MODULE, "_collection_rows", return_value=[]),
            patch.object(MODULE, "load_manifest", return_value={
                "files": {"ATT": {"pdf_path": str(source), "title": "Source"}},
            }),
            patch.object(MODULE, "source_page_chars", return_value={1: 100}),
            patch.object(MODULE, "get_db_connection", return_value=_connection()),
            patch.object(
                sys, "argv",
                ["verify_against_source.py", "--collection", "zotero_paragraphs_v3"],
            ),
        ):
            assert MODULE.main() == 2


def test_cli_fails_when_a_source_pdf_cannot_be_read():
    # 2026-07-30 regression: an unreadable source PDF (moved, corrupted,
    # permission error) used to be recorded as a bare "error" entry excluded
    # from report["summary"], so report["passed"] stayed True even though the
    # one invariant this script exists to check was never actually verified.
    with TemporaryDirectory() as directory:
        source = Path(directory) / "source.pdf"
        source.touch()
        with (
            patch.object(MODULE, "_collection_rows", return_value=[]),
            patch.object(MODULE, "load_manifest", return_value={
                "files": {"ATT": {"pdf_path": str(source), "title": "Source"}},
            }),
            patch.object(MODULE, "source_page_chars", side_effect=RuntimeError("corrupted PDF")),
            patch.object(MODULE, "get_db_connection", return_value=_connection()),
            patch.object(
                sys, "argv",
                ["verify_against_source.py", "--collection", "zotero_paragraphs_v3"],
            ),
        ):
            assert MODULE.main() == 2


def test_missing_pdf_is_a_failure_instead_of_skipped(tmp_path):
    with (
        patch.object(MODULE, "_collection_rows", return_value=[]),
        patch.object(MODULE, "load_manifest", return_value={
            "files": {"ATT": {"pdf_path": str(tmp_path / "missing.pdf"), "title": "Missing"}},
        }),
        patch.object(MODULE, "get_db_connection", return_value=_connection()),
        patch.object(sys, "argv", ["verify_against_source.py", "--collection", "zotero_paragraphs_v3"]),
    ):
        assert MODULE.main() == 2


def test_cached_pdf_measurement_still_detects_live_index_loss(tmp_path, monkeypatch):
    import json
    import fitz

    source = tmp_path / "source.pdf"
    output = tmp_path / "audit.json"
    with fitz.open() as pdf:
        pdf.new_page().insert_text((50, 50), "Text on this page needs to remain searchable.")
        pdf.save(source)
    row = {"id": "row", "text": "Indexed text",
           "metadata": {"attachmentKey": "ATT", "itemKey": "ITEM", "page": 1}}
    monkeypatch.setattr(MODULE, "_collection_rows", lambda *args, **kwargs: [row])
    monkeypatch.setattr(MODULE, "load_manifest", lambda path: {
        "files": {"ATT": {"pdf_path": str(source)}}})
    monkeypatch.setattr(MODULE, "get_db_connection", _connection)
    monkeypatch.setattr(sys, "argv", ["verify_against_source.py", "--collection", "zotero_paragraphs_v3",
                                     "--reuse-source-pages", "--output", str(output)])
    assert MODULE.main() == 0
    assert json.loads(output.read_text())["source_page_cache"]["measured"] == 1

    monkeypatch.setattr(MODULE, "_collection_rows", lambda *args, **kwargs: [])
    assert MODULE.main() == 2
    report = json.loads(output.read_text())
    assert report["source_page_cache"]["reused"] == 1
    assert report["documents"][0]["lost_pages"] == [1]


def test_projected_scan_matches_native_fields_and_keeps_orphans(tmp_path):
    import chromadb

    client = chromadb.PersistentClient(path=str(tmp_path))
    try:
        collection = client.create_collection("audit_fixture", embedding_function=None)
        collection.add(
            ids=["orphan", "body"],
            documents=["", "Indexed page"],
            embeddings=[[1., 0.], [0., 1.]],
            metadatas=[{"unrelated": "omitted"}, {"itemKey": "I", "attachmentKey": "A",
                        "page": 1, "node_id": "N", "retrieval_policy": "normal", "other": True}],
        )
        native = collection.get(include=["documents", "metadatas"])
        fields = {"itemKey", "attachmentKey", "page", "node_id", "retrieval_policy"}
        expected = {key: (doc, {k: v for k, v in md.items() if k in fields})
                    for key, doc, md in zip(native["ids"], native["documents"], native["metadatas"])}
        rows = MODULE._collection_rows("audit_fixture", chroma_dir=tmp_path)
        assert {r["id"]: (r["text"], r["metadata"]) for r in rows} == expected
        assert MODULE.chunks_without_item(rows) == ["orphan"]
    finally:
        client.close()
