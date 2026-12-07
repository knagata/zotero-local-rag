#!/usr/bin/env python3
"""Check the index against the original files.

Read-only. Run before trusting any claim that the library is intact, and as
the gate before switching a rebuilt collection into service.

Why this exists rather than another index-to-index audit: on 2026-07-28 the
cutover audit returned ``passed: true`` for 521 items while five documents had
lost body text (up to 40 pages each), 1,774 chunks belonged to no item, and one
65,000-character essay had disappeared from search. None of those are bugs in
that audit -- it compares V3 against legacy, the manifest against Chroma, and
an item against itself, and two stores missing the same text agree.

The page check reads the source PDF. The companion checks need only the index
but cover the populations a per-item comparison cannot reach.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env_utils import load_dotenv_native  # noqa: E402

load_dotenv_native(ROOT)

from src.chunk_store import active_collection_name  # noqa: E402
from src.db_relations import get_db_connection  # noqa: E402
from src.manifest import load_manifest  # noqa: E402
from src.source_location import resolve_source_path  # noqa: E402
from src.source_verification import (  # noqa: E402
    chunks_without_item, compare_document, dangling_node_ids, indexed_page_chars,
    source_page_chars, unretrievable_documents,
)
from scripts.source_page_cache import SourcePageCache  # noqa: E402
from src.v3_data_plane import V3_COLLECTION, chroma_dir, manifest_path  # noqa: E402

# .env は MANIFEST_PATH / LEXICAL_DB_PATH を *相対パス* で持つ。素の Path() で
# 受けるとCWD基準になり、プロジェクトルート以外から起動したときに存在しない
# ファイルを見にいく（2026-08-04に実測）。解決規則は
# resolve_configured_path が唯一の正典。
MANIFEST = manifest_path(ROOT)
CHROMA_DIR = chroma_dir(ROOT)


def _collection_rows(collection_name: str, *, chroma_dir: Path = CHROMA_DIR) -> list[dict[str, Any]]:
    """Every chunk in one collection, as {"id", "text", "metadata"}."""
    path = (chroma_dir / "chroma.sqlite3").resolve()
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=30)) as db:
        segments = db.execute("""
            SELECT s.id FROM segments s JOIN collections c ON s.collection = c.id
            WHERE c.name = ? AND s.scope = 'METADATA'
        """, (collection_name,)).fetchall()
        if len(segments) != 1:
            raise RuntimeError(f"Expected one metadata segment for {collection_name}, got {len(segments)}")
        records = db.execute("""
            SELECT e.id, e.embedding_id, m.key, m.string_value, m.int_value,
                   m.float_value, m.bool_value
            FROM embeddings e LEFT JOIN embedding_metadata m ON m.id = e.id
                AND m.key IN ('chroma:document', 'itemKey', 'attachmentKey',
                              'page', 'node_id', 'retrieval_policy')
            WHERE e.segment_id = ?
            ORDER BY e.id
        """, segments[0])
        rows: list[dict[str, Any]] = []
        previous_id = None
        for row_id, chunk_id, key, string, integer, floating, boolean in records:
            if row_id != previous_id:
                rows.append({"id": chunk_id, "text": "", "metadata": {}})
                previous_id = row_id
            if key is not None:
                value = next((v for v in (string, integer, floating) if v is not None), bool(boolean))
                if key == "chroma:document":
                    rows[-1]["text"] = value or ""
                else:
                    rows[-1]["metadata"][key] = value
        return rows


def check_pages(args, by_attachment, documents, cache: SourcePageCache | None) -> None:
    files = (load_manifest(args.manifest).get("files") or {})
    selected = args.attachment or sorted(files)
    if args.limit > 0:
        selected = selected[: args.limit]
    for position, attachment_key in enumerate(selected, start=1):
        if cache and position % 100 == 0:
            print(f"[原本照合] 添付 {position - 1}/{len(selected)} 件を確認済み", flush=True)
        entry = files.get(attachment_key)
        if not isinstance(entry, dict):
            continue
        path = Path(str(entry.get("pdf_path") or ""))
        if path.suffix.lower() != ".pdf":
            continue
        try:
            path = resolve_source_path(attachment_key, entry)
            source = cache.measure(path) if cache else source_page_chars(path)
        except Exception as exc:  # noqa: BLE001 - an unreadable source is a finding
            documents.append({
                "attachment_key": attachment_key, "title": entry.get("title"),
                "error": f"{type(exc).__name__}: {exc}",
            })
            continue
        verdict = compare_document(
            attachment_key, source, indexed_page_chars(by_attachment.get(attachment_key, [])),
        )
        if verdict.failed or verdict.unreadable_pages:
            documents.append({
                "attachment_key": attachment_key,
                "title": entry.get("title"),
                "source_pages": verdict.source_pages,
                "lost_pages": verdict.lost_pages,
                "unreadable_pages": len(verdict.unreadable_pages),
                "source_chars": verdict.source_chars,
                "indexed_chars": verdict.indexed_chars,
            })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", default=None, help="Defaults to the active collection.")
    parser.add_argument(
        "--manifest", type=Path, default=MANIFEST,
        help="V3 manifest to inspect (defaults to MANIFEST_PATH or data/manifest_v3.json).",
    )
    parser.add_argument(
        "--chroma-dir", type=Path, default=CHROMA_DIR,
        help="Chroma persistence directory (defaults to CHROMA_DIR or data/chroma).",
    )
    parser.add_argument("--attachment", action="append", help="Limit the page check; repeatable.")
    parser.add_argument("--limit", type=int, default=0, help="Check at most N attachments (0 = all).")
    parser.add_argument("--skip-pages", action="store_true", help="Companion invariants only.")
    parser.add_argument("--output", type=Path, help="Write the full report as JSON.")
    parser.add_argument("--reuse-source-pages", action="store_true",
                        help="Reuse measurements from the previous full report at --output")
    parser.add_argument("--full-source-check", action="store_true",
                        help="Measure every PDF again and refresh the report cache")
    args = parser.parse_args()
    if args.reuse_source_pages and not args.output:
        parser.error("--reuse-source-pages requires --output")

    collection_name = args.collection or active_collection_name(chroma_dir=args.chroma_dir)
    if collection_name != V3_COLLECTION:
        parser.error(f"--collection must be {V3_COLLECTION!r}; the legacy data plane is retired")

    rows = _collection_rows(collection_name, chroma_dir=args.chroma_dir)
    by_attachment: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        metadata = row.get("metadata") or {}
        attachment = str(metadata.get("attachmentKey") or "")
        item = str(metadata.get("itemKey") or "")
        if attachment:
            by_attachment[attachment].append(row)
        if item:
            by_item[item].append(row)

    connection = get_db_connection()
    live_nodes = [r[0] for r in connection.execute("SELECT node_id FROM document_nodes")]

    report: dict[str, Any] = {
        "collection": collection_name,
        "manifest_path": str(args.manifest.resolve()),
        "chroma_dir": str(args.chroma_dir.resolve()),
        "chunks": len(rows),
        "orphan_chunks": chunks_without_item(rows),
        "dangling_node_chunks": dangling_node_ids(rows, live_nodes),
        "unretrievable_items": unretrievable_documents(by_item),
        "documents": [],
    }

    cache = None
    if args.reuse_source_pages and not (args.attachment or args.limit or args.skip_pages):
        cache = SourcePageCache(args.output, refresh=args.full_source_check)
    if not args.skip_pages:
        check_pages(args, by_attachment, report["documents"], cache)
    if cache:
        report["source_page_cache"] = cache.report()
        print(f"[原本照合] PDF再計測 {cache.measured}件、計測値再利用 {cache.reused}件", flush=True)

    lost = [d for d in report["documents"] if d.get("lost_pages")]
    # A source PDF this script could not read (moved, corrupted, permission
    # error) means the one invariant this script exists to check was never
    # actually verified for that document -- that must fail the audit, not
    # be recorded as a footnote excluded from the pass/fail computation
    # (found in code review, fixed 2026-07-30).
    unreadable = [d for d in report["documents"] if d.get("error")]
    report["summary"] = {
        "documents_with_lost_pages": len(lost),
        "lost_pages_total": sum(len(d["lost_pages"]) for d in lost),
        "orphan_chunks": len(report["orphan_chunks"]),
        "dangling_node_chunks": len(report["dangling_node_chunks"]),
        "unretrievable_items": len(report["unretrievable_items"]),
        "unreadable_source_documents": len(unreadable),
    }
    report["passed"] = not any(report["summary"].values())

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=args.output.parent, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(report, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.close()
                temporary.replace(args.output)
            finally:
                temporary.unlink(missing_ok=True)
    print(json.dumps({"passed": report["passed"], **report["summary"]}, ensure_ascii=False))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
