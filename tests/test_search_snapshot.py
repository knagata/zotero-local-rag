from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import indexing_lock, search_snapshot as snapshots
from src.env_utils import environment_with_saved_dotenv
from scripts import publish_search_snapshot as publisher, run_searchable_index as runner


@pytest.fixture(autouse=True)
def clear_reader_environment(monkeypatch):
    for key in (*snapshots.PATH_KEYS, snapshots.ORIGINAL_ENV, snapshots.ACTIVE_ROOT):
        monkeypatch.setenv(key, os.environ.get(key, ""))
        monkeypatch.delenv(key)


def fake_snapshot(root):
    directory = root / 'data/search_snapshots/first'
    (directory / 'chroma').mkdir(parents=True)
    for name in ('chroma/chroma.sqlite3', 'chroma/embedder_config_v3.json', 'lexical_v3.sqlite3', 'relations.db'):
        (directory / name).touch()
    (directory / 'manifest_v3.json').write_text(json.dumps({'hnsw_validated': True}))
    record = {'directory': str(directory), 'generation': 'first', 'ready': True,
              'attachments': 2, 'published_at': '2026-10-08', 'audit_passed': False}
    (directory / 'snapshot.json').write_text(json.dumps(record))
    snapshots.pointer_path(root).write_text(json.dumps(record))
    return directory


def test_reader_paths_remain_separate_while_writer_is_live(tmp_path, monkeypatch):
    directory = fake_snapshot(tmp_path)
    active = str(tmp_path / 'data/chroma')
    monkeypatch.setenv('CHROMA_DIR', active)
    snapshots.apply_search_snapshot(tmp_path)
    assert os.environ['CHROMA_DIR'] == str(directory / 'chroma')
    snapshots.apply_search_snapshot(tmp_path)  # nested imports retain canonical originals
    with indexing_lock.held(indexing_lock.default_path(tmp_path)):
        with indexing_lock.native_read_access(snapshots.read_lock_path(tmp_path)):
            assert snapshots.load_snapshot(tmp_path)['attachments'] == 2
        with pytest.raises(RuntimeError):
            with indexing_lock.native_read_access(indexing_lock.default_path(tmp_path)):
                pass
        child = environment_with_saved_dotenv(tmp_path)
        assert child['CHROMA_DIR'] == active
        assert 'MANIFEST_PATH' not in child
        assert snapshots.ACTIVE_ROOT not in child
        assert snapshots.ORIGINAL_ENV not in child
    assert snapshots.public_status(tmp_path)['available']
    assert snapshots.public_status(tmp_path)['audit_passed'] is False
    monkeypatch.setenv('CHROMA_DIR', active)
    with pytest.raises(ValueError, match='changed'):
        snapshots.read_lock_path(tmp_path)


@pytest.mark.parametrize('damage', ['outside', 'not-ready', 'generation', 'manifest', 'inflight', 'pending', 'missing', 'symlink'])
def test_invalid_snapshot_never_falls_back_to_live_writer(tmp_path, damage):
    directory = fake_snapshot(tmp_path)
    if damage == 'outside':
        snapshots.pointer_path(tmp_path).write_text(json.dumps({'directory': str(tmp_path)}))
    elif damage in ('not-ready', 'generation'):
        (directory / 'snapshot.json').write_text(json.dumps({'ready': damage == 'generation', 'generation': 'wrong'}))
    elif damage in ('manifest', 'inflight', 'pending'):
        data = {'hnsw_validated': damage != 'manifest'}
        data[{'inflight': 'inflight_attachments', 'pending': 'post_index_pending'}.get(damage, 'unused')] = ['partial']
        (directory / 'manifest_v3.json').write_text(json.dumps(data))
    else:
        p = directory / 'relations.db'
        p.unlink()
        if damage == 'symlink':
            other = tmp_path / 'live.db'; other.touch(); p.symlink_to(other)
    with pytest.raises(ValueError):
        snapshots.apply_search_snapshot(tmp_path)
    assert snapshots.public_status(tmp_path)['available'] is False


def test_absent_snapshot_preserves_historical_lock(tmp_path, monkeypatch):
    assert snapshots.apply_search_snapshot(tmp_path) is None
    assert snapshots.public_status(tmp_path) == {'available': False}
    assert snapshots.read_lock_path(tmp_path) == indexing_lock.default_path(tmp_path)
    assert snapshots.writer_environment({'A': 'b'}) == {'A': 'b'}
    monkeypatch.setenv(snapshots.ACTIVE_ROOT, str(tmp_path))
    with pytest.raises(ValueError, match='disappeared'):
        snapshots.apply_search_snapshot(tmp_path)
    with pytest.raises(ValueError, match='canonical paths'):
        snapshots.writer_environment(os.environ)


@pytest.mark.parametrize('target,value', [('pointer', None), ('snapshot.json', None),
                                        ('manifest_v3.json', None), ('snapshot.json', {'ready': True, 'generation': 'first'})])
def test_malformed_certificates_are_reported_without_breaking_admin(tmp_path, target, value):
    directory = fake_snapshot(tmp_path)
    path = snapshots.pointer_path(tmp_path) if target == 'pointer' else directory / target
    path.write_text(json.dumps(value))
    assert snapshots.public_status(tmp_path)['available'] is False


@pytest.mark.parametrize('value', ['[]', '{}', json.dumps({key: 7 for key in snapshots.PATH_KEYS})])
def test_writer_rejects_unrestorable_reader_paths(value):
    with pytest.raises(ValueError):
        snapshots.writer_environment({snapshots.ORIGINAL_ENV: value})


def native_source(root, monkeypatch):
    chromadb = pytest.importorskip('chromadb')
    directory = root / 'data/chroma'; directory.mkdir(parents=True)
    client = chromadb.PersistentClient(path=str(directory))
    try:
        col = client.create_collection('zotero_paragraphs_v3', embedding_function=None,
                                      configuration={'hnsw': {'space': 'cosine', 'num_threads': 1}})
        col.add(ids=['old1', 'old2'], embeddings=[[1., 0., 0.], [0., 1., 0.]], documents=['old first', 'old second'],
                metadatas=[{'itemKey': 'GOOD', 'attachmentKey': 'ATTGOOD'},
                           {'itemKey': 'BAD', 'attachmentKey': 'ATTBAD'}])
    finally:
        client.close()
    (directory / 'embedder_config_v3.json').write_text('{}')
    (root / 'data/manifest_v3.json').write_text(json.dumps({'hnsw_validated': True,
        'files': {'ATTGOOD': {}, 'ATTBAD': {}}}))
    with sqlite3.connect(root / 'data/lexical_v3.sqlite3') as db:
        db.execute('''create virtual table chunks_fts using fts5(
            chunk_id UNINDEXED,item_key UNINDEXED,lang UNINDEXED,source_type UNINDEXED,
            attachment_key UNINDEXED,note_key UNINDEXED,body,title,creators,tokenize='trigram')''')
        db.executemany('insert into chunks_fts values(?,?,?,?,?,?,?,?,?)', [
            ('old1','GOOD','en','pdf','ATTGOOD','','old first','',''),
            ('old2','BAD','en','pdf','ATTBAD','','old second','','')])
    with sqlite3.connect(root / 'data/relations.db') as db:
        db.execute('create table works(zotero_item_key text, title text)')
        db.executemany('insert into works values(?,?)',[('GOOD','good'),('BAD','bad')])
        db.execute('create table document_nodes(node_id text, item_key text, attachment_key text)')
        db.executemany('insert into document_nodes values(?,?,?)',[
            ('NODEGOOD','GOOD','ATTGOOD'),('NODEBAD','BAD','ATTBAD')])
        db.execute('create table document_node_chunks(node_id text, chunk_id text)')
        db.executemany('insert into document_node_chunks values(?,?)',[
            ('NODEGOOD','old1'),('NODEBAD','old2')])
        db.execute('create table document_node_summaries(node_id text, summary text)')
        db.executemany('insert into document_node_summaries values(?,?)',[
            ('NODEGOOD','good summary'),('NODEBAD','bad summary')])
    monkeypatch.setenv('CHROMA_DIR', str(directory))
    monkeypatch.setenv('MANIFEST_PATH', str(root / 'data/manifest_v3.json'))
    monkeypatch.setenv('LEXICAL_DB_PATH', str(root / 'data/lexical_v3.sqlite3'))
    monkeypatch.setenv('RELATIONS_DB_PATH', str(root / 'data/relations.db'))
    return chromadb, directory


def test_native_queries_keep_old_generation_during_real_write(tmp_path, monkeypatch):
    chromadb, source = native_source(tmp_path, monkeypatch)
    record = publisher.publish(tmp_path, initialize=True)
    saved = snapshots.pointer_path(tmp_path).read_bytes()
    assert publisher.publish(tmp_path, initialize=True)['generation'] == record['generation']
    with pytest.raises(ValueError, match='full DB audit'):
        publisher.publish(tmp_path)
    snapshots.apply_search_snapshot(tmp_path)
    with indexing_lock.held(indexing_lock.default_path(tmp_path)):
        writer = chromadb.PersistentClient(path=str(source))
        reader = chromadb.PersistentClient(path=os.environ['CHROMA_DIR'])
        try:
            writer.get_collection('zotero_paragraphs_v3', embedding_function=None).add(
                ids=['new'], embeddings=[[0., 0., 1.]], documents=['new document'])
            col = reader.get_collection('zotero_paragraphs_v3', embedding_function=None)
            assert col.count() == 2
            assert col.query(query_embeddings=[[1., 0., 0.]], n_results=1)['ids'][0] == ['old1']
            assert writer.get_collection('zotero_paragraphs_v3', embedding_function=None).count() == 3
        finally:
            reader.close(); writer.close()
    assert snapshots.pointer_path(tmp_path).read_bytes() == saved


def test_failed_refresh_keeps_previous_copy_and_requires_ready_source(tmp_path, monkeypatch):
    native_source(tmp_path, monkeypatch)
    old = publisher.publish(tmp_path, initialize=True)
    gate = tmp_path / 'data/quality'; gate.mkdir()
    (gate / 'server_database_gate.json').write_text(json.dumps({'gate': {'passed': True}}))
    def fail(*_):
        raise ValueError('native verification failed')
    monkeypatch.setattr(publisher, 'validate_database_gate', lambda path: {})
    monkeypatch.setattr(publisher, 'verify_native_copy', fail)
    with pytest.raises(ValueError, match='native verification'):
        publisher.publish(tmp_path)
    assert snapshots.load_snapshot(tmp_path)['generation'] == old['generation']
    (tmp_path / 'data/manifest_v3.json').write_text(json.dumps({'hnsw_validated': False}))
    with pytest.raises(ValueError, match='incomplete'):
        publisher.publish(tmp_path)


def test_partial_refresh_publishes_only_the_indexed_audit_allowlist(tmp_path, monkeypatch):
    chromadb, source = native_source(tmp_path, monkeypatch)
    source_client = chromadb.PersistentClient(path=str(source))
    try:
        summaries = source_client.create_collection('zotero_paragraphs_v3__sum_node', embedding_function=None)
        summaries.add(ids=['sum-good', 'sum-bad'], embeddings=[[1., 0., 0.], [0., 1., 0.]],
                      documents=['good summary', 'bad summary'],
                      metadatas=[{'itemKey': 'GOOD'}, {'itemKey': 'BAD'}])
    finally:
        source_client.close()
    gate_path = tmp_path / 'data/quality/server_database_gate.json'
    gate_path.parent.mkdir(parents=True)
    audit = {'gate': {'passed': False}, 'new_only': True,
             'indexed_gate': {'passed': True, 'eligible_item_keys': ['GOOD'],
                              'excluded_item_keys': ['BAD'], 'pending_ocr_attachments': ['WAIT']}}
    gate_path.write_text(json.dumps(audit))
    monkeypatch.setattr(publisher, 'validate_database_gate', lambda path, **kwargs: audit)
    record = publisher.publish(tmp_path, partial=True)
    assert record['audit_passed'] is False and record['partial'] is True
    assert record['eligible_items'] == 1 and record['excluded_items'] == 1
    snapshot = snapshots.load_snapshot(tmp_path)
    assert snapshot['partial'] is True
    assert snapshots.public_status(tmp_path)['partial'] is True
    client = chromadb.PersistentClient(path=str(Path(record['directory']) / 'chroma'))
    try:
        collection = client.get_collection('zotero_paragraphs_v3', embedding_function=None)
        assert client.get_collection('zotero_paragraphs_v3__sum_node', embedding_function=None).get()['ids'] == ['sum-good']
        filtered = collection.get(include=['metadatas'])
        assert filtered['ids'] == ['old1']
        assert filtered['metadatas'] == [{'itemKey': 'GOOD', 'attachmentKey': 'ATTGOOD'}]
    finally:
        client.close()
    with sqlite3.connect(Path(record['directory']) / 'lexical_v3.sqlite3') as db:
        assert db.execute('select chunk_id,item_key from chunks_fts').fetchall() == [('old1','GOOD')]
    with sqlite3.connect(Path(record['directory']) / 'relations.db') as db:
        assert db.execute('select zotero_item_key from works').fetchall() == [('GOOD',)]
        assert db.execute('select node_id from document_nodes').fetchall() == [('NODEGOOD',)]
        assert db.execute('select node_id from document_node_chunks').fetchall() == [('NODEGOOD',)]
        assert db.execute('select node_id from document_node_summaries').fetchall() == [('NODEGOOD',)]
    saved_manifest = json.loads((Path(record['directory']) / 'manifest_v3.json').read_text())
    assert list(saved_manifest['files']) == ['ATTGOOD']
    live_client = chromadb.PersistentClient(path=str(source))
    try:
        assert live_client.get_collection('zotero_paragraphs_v3', embedding_function=None).count() == 2
    finally:
        live_client.close()


def test_partial_refresh_requires_a_safe_indexed_gate_and_keeps_previous_snapshot(tmp_path, monkeypatch):
    native_source(tmp_path, monkeypatch)
    old = publisher.publish(tmp_path, initialize=True)
    gate_path = tmp_path / 'data/quality'; gate_path.mkdir()
    (gate_path / 'server_database_gate.json').write_text(json.dumps({'gate': {'passed': False}}))
    monkeypatch.setattr(publisher, 'validate_database_gate', lambda path, **kwargs: {
        'gate': {'passed': False}, 'indexed_gate': {'passed': False, 'eligible_item_keys': []}})
    with pytest.raises(ValueError, match='passing indexed-data audit'):
        publisher.publish(tmp_path, partial=True)
    assert snapshots.load_snapshot(tmp_path)['generation'] == old['generation']


def test_partial_snapshot_certificate_rejects_incomplete_counts(tmp_path):
    directory = fake_snapshot(tmp_path)
    proof = json.loads((directory / 'snapshot.json').read_text())
    proof.update({'partial': True, 'audit_passed': False})
    (directory / 'snapshot.json').write_text(json.dumps(proof))
    snapshots.pointer_path(tmp_path).write_text(json.dumps(proof))
    with pytest.raises(ValueError, match='partial-publication certificate'):
        snapshots.load_snapshot(tmp_path)


def test_partial_snapshot_certificate_must_match_manifest(tmp_path):
    directory = fake_snapshot(tmp_path)
    proof = json.loads((directory / 'snapshot.json').read_text())
    proof.update({'partial': True, 'audit_passed': False, 'eligible_items': 1,
                  'excluded_items': 0, 'pending_ocr_attachments': 0})
    (directory / 'snapshot.json').write_text(json.dumps(proof))
    snapshots.pointer_path(tmp_path).write_text(json.dumps(proof))
    with pytest.raises(ValueError, match='certificate disagree'):
        snapshots.load_snapshot(tmp_path)


def test_index_wrapper_does_not_reenable_paid_features_or_write_reader_copy(tmp_path, monkeypatch):
    directory = fake_snapshot(tmp_path)
    (tmp_path / '.env').write_text('PDF_AI_TOC_FAST_PATH_ENABLE=1\n')
    monkeypatch.setenv('PDF_AI_TOC_FAST_PATH_ENABLE', '0')
    monkeypatch.setenv('CHROMA_DIR', str(tmp_path / 'data/chroma'))
    snapshots.apply_search_snapshot(tmp_path)
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner.sys, 'argv', ['run_searchable_index.py', '--progress'])
    calls = []
    monkeypatch.setattr(runner.subprocess, 'run', lambda command, **kwargs: calls.append((command, kwargs)) or SimpleNamespace(returncode=0))
    assert runner.main() == 0
    assert len(calls) == 1
    assert calls[0][1]['env']['PDF_AI_TOC_FAST_PATH_ENABLE'] == '0'
    assert calls[0][1]['env']['CHROMA_DIR'] == str(tmp_path / 'data/chroma')
    assert calls[0][1]['env']['CHROMA_DIR'] != str(directory / 'chroma')


def test_graph_reader_lease_uses_snapshot_during_canonical_write(tmp_path, monkeypatch):
    from src import item_vectors
    fake_snapshot(tmp_path)
    snapshots.apply_search_snapshot(tmp_path)
    monkeypatch.setattr(item_vectors, 'PROJECT_ROOT', tmp_path)
    with indexing_lock.held(indexing_lock.default_path(tmp_path)):
        with item_vectors._native_read_ready():
            pass


def test_import_index_child_restores_canonical_environment(tmp_path, monkeypatch):
    import asyncio
    monkeypatch.syspath_prepend(str(publisher.ROOT / 'src'))
    import rag_mcp_server as server
    for key in (*snapshots.PATH_KEYS, snapshots.ORIGINAL_ENV, snapshots.ACTIVE_ROOT):
        monkeypatch.delenv(key, raising=False)
    fake_snapshot(tmp_path)
    monkeypatch.setenv('CHROMA_DIR', str(tmp_path / 'data/chroma'))
    snapshots.apply_search_snapshot(tmp_path)
    monkeypatch.setattr(server, 'PROJECT_ROOT', tmp_path)
    calls = []
    class Process:
        returncode = 0
        async def communicate(self):
            return b'Done', None
    async def start(*args, **kwargs):
        calls.append(kwargs)
        return Process()
    monkeypatch.setattr(server.asyncio, 'create_subprocess_exec', start)
    assert asyncio.run(server._index_imported_item('example'))['status'] == 'indexed'
    assert calls[0]['env']['CHROMA_DIR'] == str(tmp_path / 'data/chroma')
    assert snapshots.ACTIVE_ROOT not in calls[0]['env']


@pytest.mark.parametrize('fail', [False, True])
def test_audit_refreshes_reader_only_after_success_and_under_same_lock(tmp_path, monkeypatch, fail):
    from scripts import run_db_audit as audit
    fake_snapshot(tmp_path)
    monkeypatch.setattr(audit, 'ROOT', tmp_path)
    paths = tuple(tmp_path / f'{name}.json' for name in ('gate', 'reconciliation', 'source', 'status'))
    monkeypatch.setattr(audit, '_validated_report_paths', lambda: paths)
    def check():
        if fail:
            raise audit.AuditFailure(2)
    monkeypatch.setattr(audit, '_audit_once', check)
    calls = []
    def publish(root, *, database_gate, partial, writer):
        assert json.loads(indexing_lock.default_path(root).read_text()) == writer
        assert database_gate == paths[0]
        assert partial is False
        calls.append(database_gate)
        return {"generation": "fixture", "attachments": 0, "audit_passed": True, "partial": False}
    monkeypatch.setattr(publisher, 'publish_after_audit', publish)
    if fail:
        with pytest.raises(audit.AuditFailure):
            audit.main()
        assert not calls
    else:
        audit.main()
        assert len(calls) == 1


def test_initial_service_stop_failure_restores_services_already_stopped(tmp_path, monkeypatch):
    native_source(tmp_path, monkeypatch)
    monkeypatch.setattr(publisher, 'loaded_services', lambda: ['first', 'second'])
    restored = []
    def stop(labels):
        if labels == ['second']:
            raise OSError('service stop failed')
    monkeypatch.setattr(publisher, 'stop_services', stop)
    monkeypatch.setattr(publisher, 'restore_services', restored.extend)
    with pytest.raises(OSError, match='stop failed'):
        publisher.publish(tmp_path, initialize=True, restart_services=True)
    assert restored == ['first']
    assert not snapshots.pointer_path(tmp_path).exists()


def test_native_fts_nul_compatibility_requires_matching_document_contents(tmp_path, monkeypatch):
    chromadb, source = native_source(tmp_path, monkeypatch)
    client = chromadb.PersistentClient(path=str(source))
    try:
        client.get_collection('zotero_paragraphs_v3', embedding_function=None).update(
            ids=['old1'], documents=['abc\x00def ghijkl mnopqr'], embeddings=[[1., 0., 0.]])
    finally:
        client.close()
    with sqlite3.connect(source / 'chroma.sqlite3') as db:
        errors = db.execute('PRAGMA quick_check').fetchall()
    if errors == [('ok',)]:
        pytest.skip('Python SQLite and native Chroma use compatible NUL tokenization')
    assert errors == [(publisher.FTS_COMPAT_ERROR,)]
    record = publisher.publish(tmp_path, initialize=True)
    assert record['sqlite_compatibility']
    with sqlite3.connect(source / 'chroma.sqlite3') as db:
        db.execute("UPDATE embedding_fulltext_search_content SET c0=c0 || ' tampered' WHERE instr(c0,char(0))>0")
        assert publisher.verified_fts_compatibility(db) is False
    with pytest.raises(ValueError, match='SQLite snapshot verification failed'):
        publisher.sqlite_copy(source / 'chroma.sqlite3', tmp_path / 'bad-copy.sqlite3', chroma=True)


def test_failed_sqlite_copy_removes_unpublished_stage(tmp_path, monkeypatch):
    native_source(tmp_path, monkeypatch)
    old = publisher.publish(tmp_path, initialize=True)
    gate = tmp_path / 'data/quality'
    gate.mkdir()
    (gate / 'server_database_gate.json').write_text(json.dumps({'gate': {'passed': True}}))
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError('database or disk is full')
    monkeypatch.setattr(publisher, 'validate_database_gate', lambda path: {})
    monkeypatch.setattr(publisher, 'sqlite_copy', fail)
    with pytest.raises(sqlite3.OperationalError, match='disk is full'):
        publisher.publish(tmp_path)
    assert not list((tmp_path / 'data/search_snapshots').glob('.partial-*'))
    assert snapshots.load_snapshot(tmp_path)['generation'] == old['generation']
    assert (tmp_path / 'data/chroma/chroma.sqlite3').exists()


@pytest.mark.parametrize('platform', ['darwin', 'linux'])
def test_snapshot_space_check_fails_before_copy(tmp_path, monkeypatch, platform):
    source = tmp_path / 'chroma'
    source.mkdir()
    for name in ['chroma.sqlite3', 'chroma.sqlite3-wal']:
        (source / name).write_bytes(b'source')
    lexical = tmp_path / 'lexical.db'
    lexical.write_bytes(b'lexical')
    monkeypatch.setattr(publisher, 'lexical_path', lambda root: lexical)
    monkeypatch.setattr(publisher.sys, 'platform', platform)
    monkeypatch.setattr(publisher.shutil, 'disk_usage', lambda path: SimpleNamespace(free=0))
    with pytest.raises(RuntimeError, match='空き容量'):
        publisher.require_copy_space(tmp_path, source, tmp_path)
    monkeypatch.setattr(publisher.shutil, 'disk_usage', lambda path: SimpleNamespace(free=10 * 1024 ** 3))
    publisher.require_copy_space(tmp_path, source, tmp_path)


def test_pruning_retains_current_previous_open_and_unknown_copies(tmp_path, monkeypatch):
    current = fake_snapshot(tmp_path)
    home = current.parent
    for name in ('previous', 'unused', 'open', 'unknown'):
        directory = home / name
        directory.mkdir()
        if name != 'unknown':
            (directory / 'snapshot.json').write_text(json.dumps({'ready': True, 'generation': name}))
    record = snapshots.load_snapshot(tmp_path)
    record['previous'] = str(home / 'previous')
    monkeypatch.setattr(publisher, 'load_snapshot', lambda root: record)
    monkeypatch.setattr(publisher.shutil, 'which', lambda name: '/usr/bin/lsof')
    monkeypatch.setattr(publisher.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=f'n{home / "open" / "db"}\n'))
    assert publisher.prune_unused_copies(tmp_path) == ['unused']
    assert {p.name for p in home.iterdir()} == {'first', 'previous', 'open', 'unknown'}
    monkeypatch.setattr(publisher.shutil, 'which', lambda name: None)
    assert publisher.prune_unused_copies(tmp_path) == []


def test_pruning_does_not_delete_when_open_file_inspection_fails(tmp_path, monkeypatch):
    import subprocess
    current = fake_snapshot(tmp_path)
    unused = current.parent / 'unused'
    unused.mkdir()
    (unused / 'snapshot.json').write_text(json.dumps({'ready': True, 'generation': 'unused'}))
    monkeypatch.setattr(publisher.shutil, 'which', lambda name: '/usr/bin/lsof')
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])
    monkeypatch.setattr(publisher.subprocess, 'run', fail)
    with pytest.raises(subprocess.CalledProcessError):
        publisher.prune_unused_copies(tmp_path)
    assert unused.exists()


@pytest.mark.parametrize("changed", [False, True])
def test_refresh_revalidates_generation_under_writer_lock(tmp_path, monkeypatch, changed):
    from src import database_gate
    native_source(tmp_path, monkeypatch)
    old = publisher.publish(tmp_path, initialize=True)
    prior_pointer = snapshots.pointer_path(tmp_path).read_bytes()
    report = tmp_path / "custom-gate.json"
    monkeypatch.setenv("SERVER_DB_GATE_PATH", "custom-gate.json")
    external = tmp_path / "source-audit.json"
    external.write_text('{"passed": true}')
    report.write_text(json.dumps({
        "new_only": True, "new_collection": "zotero_paragraphs_v3",
        "gate": {"passed": True},
        "external_audits": {
            key: database_gate.external_audit_attestation(external)
            for key in ("zotero_reconciliation", "source_verification")
        },
        "database_state": {
            "fingerprint": "audited", "manifest_path": "manifest.json",
            "lexical_db_path": "lexical.sqlite3", "pipeline_config_path": "pipeline.json",
        },
    }))
    checks = []
    def fingerprint(**kwargs):
        assert indexing_lock.default_path(tmp_path).exists()
        checks.append("validate")
        return "changed" if changed else "audited"
    def copy(*args):
        assert checks == ["validate"]
        checks.append("copy")
        return old
    monkeypatch.setattr(database_gate, "live_database_state_fingerprint", fingerprint)
    monkeypatch.setattr(publisher, "build_copy", copy)
    if changed:
        with pytest.raises(RuntimeError, match="changed after its audit"):
            publisher.publish(tmp_path)
        assert checks == ["validate"]
        assert snapshots.pointer_path(tmp_path).read_bytes() == prior_pointer
    else:
        assert publisher.publish(tmp_path)["generation"] == old["generation"]
        assert checks == ["validate", "copy"]
    assert not indexing_lock.default_path(tmp_path).exists()


def test_fresh_audit_publishes_same_paths_without_rescanning(tmp_path, monkeypatch):
    from src import database_gate
    from src.v3_data_plane import lexical_path, manifest_path, pipeline_config_path
    native_source(tmp_path, monkeypatch)
    old = publisher.publish(tmp_path, initialize=True)
    gate = tmp_path / "gate.json"
    external = tmp_path / "report.json"
    external.write_text('{"passed": true}')
    report = {
        "new_only": True, "new_collection": "zotero_paragraphs_v3", "gate": {"passed": True},
        "external_audits": {
            key: database_gate.external_audit_attestation(external)
            for key in ("zotero_reconciliation", "source_verification")
        },
        "database_state": {"fingerprint": "fresh", "manifest_path": str(manifest_path(tmp_path)),
                           "lexical_db_path": str(lexical_path(tmp_path)),
                           "pipeline_config_path": str(pipeline_config_path(tmp_path))},
    }
    def unexpected_scan(**kwargs):
        pytest.fail("Already audited under the same lock")
    monkeypatch.setattr(database_gate, "live_database_state_fingerprint", unexpected_scan)
    monkeypatch.setattr(publisher, "loaded_services", lambda: [])
    with indexing_lock.held(indexing_lock.default_path(tmp_path)) as writer:
        gate.write_text(json.dumps(report))
        with pytest.raises(RuntimeError, match="writer lock"):
            publisher.publish_after_audit(tmp_path, database_gate=gate, partial=False, writer={})
        published = publisher.publish_after_audit(tmp_path, database_gate=gate, partial=False, writer=writer)
        assert published["generation"] != old["generation"] and published["audit_passed"]
        external.write_text('{"passed": true}\n')
        with pytest.raises(RuntimeError, match="changed after"):
            publisher.publish_after_audit(tmp_path, database_gate=gate, partial=False, writer=writer)
    assert snapshots.load_snapshot(tmp_path)["generation"] == published["generation"]
