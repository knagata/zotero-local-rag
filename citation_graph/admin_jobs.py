"""Bounded maintenance jobs and read-only status for the browser admin page."""
from __future__ import annotations

import fcntl
import json
import os
import signal
import sqlite3
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.env_utils import environment_with_saved_dotenv

ROOT = Path(__file__).resolve().parents[1]
JOBS_DIR = ROOT / "data" / "admin_jobs"
ACTIVE_LOCK = JOBS_DIR / ".active.lock"
START_LOCK = JOBS_DIR / ".start.lock"
RUNNER = ROOT / "scripts" / "run_admin_job.py"
UPDATE_STATUS_REPORT = ROOT / "data" / "admin_update_status.json"
UPDATE_STATUS_MAX_AGE_SECONDS = 45 * 60
FRESHNESS_AFFECTING_JOBS = frozenset({
    "quick_update", "library_update", "structure_update", "summary_batch", "citation_update",
    "mistral_ocr", "selected_steps", "debug_apply",
})


@dataclass(frozen=True)
class JobDefinition:
    key: str
    label: str
    description: str
    steps: tuple[tuple[str, tuple[str, ...]], ...]
    confirmation: str | None = None
    paid: bool = False


class JobAlreadyRunningError(RuntimeError):
    """A maintenance runner already owns the single-job slot."""


def _python(root: Path = ROOT) -> str:
    value = root / ".venv" / "bin" / "python"
    if not value.is_file():
        raise RuntimeError(f"Project Python not found: {value}")
    return str(value)


def job_definitions(root: Path = ROOT) -> dict[str, JobDefinition]:
    python = _python(root)
    gate = str(root / "data" / "quality" / "server_database_gate.json")
    library_step = (
        "ライブラリ差分更新",
        (python, str(root / "scripts" / "run_searchable_index.py"), "--progress"),
    )
    pre_audit_library_step = (
        "監査前のライブラリ差分再確認",
        library_step[1],
    )
    structure_step = (
        "文書構造・目次の差分更新",
        (python, str(root / "scripts" / "rebuild_document_structure.py"), "--all"),
    )
    audit_step = (
        "DB監査",
        (python, str(root / "scripts" / "run_db_audit.py"), "--allow-partial-index"),
    )
    citation_step = (
        "Citation Network更新",
        (python, str(root / "src" / "update_citations.py"), "--all"),
    )
    return {
        "update_check": JobDefinition(
            "update_check", "更新状況を確認",
            "Zotero・索引・文書構造・Citation台帳を読み取り専用で照合し、未更新件数を表示します。",
            (("更新状況を確認", (
                python, str(root / "scripts" / "check_admin_update_status.py"),
            )),),
        ),
        "quick_update": JobDefinition(
            "quick_update", "クイック実行",
            "索引・文書構造・目次を差分更新し、実行中の追加資料を再確認してからDB監査とCitation Network更新を行います。",
            (library_step, structure_step, pre_audit_library_step, audit_step, citation_step),
        ),
        "library_update": JobDefinition(
            "library_update", "ライブラリ差分更新",
            "Zotero差分と文書構造・目次を更新し、DB監査で整合性を確認します。",
            (library_step, structure_step, audit_step),
        ),
        "database_audit": JobDefinition(
            "database_audit", "DB監査",
            "Zotero・原本・索引を監査します。開始時に前回の合格証明を無効化します。",
            (audit_step,),
        ),
        "structure_update": JobDefinition(
            "structure_update", "文書構造・目次の差分更新",
            "原本の目次と見出しを再確認し、変更資料を更新後、DB監査で整合性を確認します。",
            (structure_step, audit_step),
        ),
        "summary_batch": JobDefinition(
            "summary_batch", "階層要約の差分更新（全件）",
            "既存の監査済み本文・構造から差分すべてをDeepSeekで要約します。索引化後に検索へ反映します。OCR待ち資料は対象外です。",
            (
                ("階層要約の全差分更新", (
                    python, str(root / "scripts" / "build_structure_summaries.py"),
                    "--all", "--mode", "llm", "--workers", "10",
                    "--embed", "--database-gate", gate, "--allow-pending-ocr", "--publish-search",
                )),
            ),
            paid=True,
        ),
        "citation_update": JobDefinition(
            "citation_update", "Citation Network更新",
            "未処理・エラー分の引用・参照関係を更新します。外部APIを利用します。",
            (citation_step,),
        ),
        "mistral_ocr": JobDefinition(
            "mistral_ocr", "Mistral OCR Batch",
            "Batchの送信、状態確認、完了結果の回収・品質確認・V3への採用を現在の状態から進めます。",
            (("Mistral OCR Batch処理", (
                python, str(root / "scripts" / "run_mistral_ocr_maintenance.py"),
            )),),
            paid=True,
        ),
    }


def public_job_definitions(root: Path = ROOT) -> list[dict[str, Any]]:
    return [
        {
            "key": job.key,
            "label": job.label,
            "description": job.description,
            "confirmation": job.confirmation,
            "paid": job.paid,
        }
        for job in job_definitions(root).values()
    ]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _record_path(job_id: str, root: Path = ROOT) -> Path:
    if not job_id or any(char not in "0123456789abcdefghijklmnopqrstuvwxyz-" for char in job_id):
        raise ValueError("invalid job id")
    return root / "data" / "admin_jobs" / f"{job_id}.json"


def _log_path(job_id: str, root: Path = ROOT) -> Path:
    return _record_path(job_id, root).with_suffix(".log")


def write_record(record: dict[str, Any], root: Path = ROOT) -> None:
    path = _record_path(str(record["id"]), root)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(encoded)
        temporary.flush()
        os.fsync(temporary.fileno())
        candidate = Path(temporary.name)
    candidate.chmod(0o600)
    os.replace(candidate, path)


def _write_json_private(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(encoded)
        temporary.flush()
        os.fsync(temporary.fileno())
        candidate = Path(temporary.name)
    candidate.chmod(0o600)
    os.replace(candidate, path)


def mark_update_status_recheck_pending(
    job_type: str, root: Path = ROOT, *, reason: str = "maintenance_started",
) -> None:
    if job_type not in FRESHNESS_AFFECTING_JOBS:
        return
    path = root / "data" / "admin_update_status.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = {}
    report.update({
        "recheck_required_at": _now(),
        "recheck_reason": reason,
        "recheck_job_type": job_type,
    })
    _write_json_private(path, report)


def schedule_followup_update_check(job_type: str, root: Path = ROOT) -> dict[str, Any] | None:
    if job_type not in FRESHNESS_AFFECTING_JOBS:
        return None
    mark_update_status_recheck_pending(job_type, root, reason="maintenance_completed")
    try:
        return start_job("update_check", "", f"post-job:{job_type}", root)
    except JobAlreadyRunningError:
        # A periodic/manual check won the race. It will replace the pending report.
        return None


def read_record(job_id: str, root: Path = ROOT) -> dict[str, Any]:
    return json.loads(_record_path(job_id, root).read_text(encoding="utf-8"))


def list_records(root: Path = ROOT, limit: int = 30) -> list[dict[str, Any]]:
    directory = root / "data" / "admin_jobs"
    if not directory.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
        if len(records) >= limit:
            break
    return records


def visible_history_records(root: Path = ROOT, limit: int = 20) -> list[dict[str, Any]]:
    """Return user-initiated maintenance history, excluding freshness polling."""
    return [
        record for record in list_records(root, limit=limit + 100)
        if record.get("type") != "update_check"
    ][:limit]


def public_record(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    return {key: value for key, value in record.items() if key != "token"}


def active_job(root: Path = ROOT) -> dict[str, Any] | None:
    for record in list_records(root):
        if record.get("status") in {"queued", "running", "stopping"}:
            pid = record.get("pid")
            if isinstance(pid, int):
                try:
                    os.kill(pid, 0)
                    command = _runner_command(pid)
                    if (
                        str(root / "scripts" / "run_admin_job.py") in command
                        and str(record.get("id") or "") in command
                        and str(record.get("token") or "") in command
                    ):
                        return record
                except OSError:
                    pass
    return None


def reconcile_stale_jobs(root: Path = ROOT) -> None:
    for record in list_records(root):
        if record.get("status") not in {"queued", "running", "stopping"}:
            continue
        pid = record.get("pid")
        command = _runner_command(pid) if isinstance(pid, int) else ""
        if (
            command
            and str(root / "scripts" / "run_admin_job.py") in command
            and str(record.get("id") or "") in command
            and str(record.get("token") or "") in command
        ):
            continue
        record.update({
            "status": "interrupted", "finished_at": _now(), "current_step": None,
        })
        write_record(record, root)


def start_job(
    job_type: str, confirmation: str, actor: str, root: Path = ROOT,
    *, selected_steps: list[str] | None = None, paid_consent: bool = False,
    debug_selection: dict | None = None,
) -> dict[str, Any]:
    definitions = job_definitions(root)
    if job_type == "selected_steps":
        from citation_graph.admin_plan import build_plan
        definitions[job_type] = build_plan(selected_steps, definitions)
    if job_type == "debug_apply":
        from citation_graph.debug_jobs import build_debug_job
        definitions[job_type] = build_debug_job(root, definitions, debug_selection)
    if job_type not in definitions:
        raise ValueError("unknown maintenance job")
    definition = definitions[job_type]
    requires_consent = definition.paid or job_type in {"quick_update", "library_update", "structure_update", "citation_update"}
    if requires_consent and paid_consent is not True:
        raise ValueError("API課金が行われることへの同意が必要です。")
    jobs_dir = root / "data" / "admin_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(jobs_dir / ".start.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        running = active_job(root)
        if running:
            raise JobAlreadyRunningError(f"job already running: {running['id']}")
        job_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        token = uuid.uuid4().hex
        record = {
            "id": job_id,
            "type": definition.key,
            "label": definition.label,
            "status": "queued",
            "created_at": _now(),
            "started_at": None,
            "finished_at": None,
            "current_step": None,
            "step_index": 0,
            "step_total": len(definition.steps),
            "selected_steps": selected_steps,
            "debug_selection": debug_selection,
            "paid_consent": paid_consent,
            "pid": None,
            "exit_code": None,
            "actor": actor,
            "token": token,
        }
        write_record(record, root)
        process = subprocess.Popen(
            [
                _python(root), str(root / "scripts" / "run_admin_job.py"),
                "--job-id", job_id, "--job-type", job_type, "--token", token,
            ],
            cwd=root,
            env=environment_with_saved_dotenv(root),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        record["pid"] = process.pid
        write_record(record, root)
        mark_update_status_recheck_pending(job_type, root)
        return record
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def _runner_command(pid: int) -> str:
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def stop_job(
    job_id: str, confirmation: str, actor: str, root: Path = ROOT,
) -> dict[str, Any]:
    if confirmation != "STOP":
        raise ValueError("confirmation must be STOP")
    record = read_record(job_id, root)
    if record.get("status") not in {"queued", "running", "stopping"}:
        raise ValueError("job is not running")
    pid = record.get("pid")
    token = str(record.get("token") or "")
    command = _runner_command(pid) if isinstance(pid, int) else ""
    if not command or str(RUNNER) not in command or job_id not in command or token not in command:
        raise RuntimeError("refusing to signal an unverified process")
    record["status"] = "stopping"
    record["stopped_by"] = actor
    write_record(record, root)
    os.killpg(os.getpgid(pid), signal.SIGTERM)
    return record


def log_tail(job_id: str, root: Path = ROOT, max_bytes: int = 64 * 1024) -> str:
    path = _log_path(job_id, root)
    if not path.exists():
        return ""
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(max(0, size - max_bytes))
        value = stream.read().decode("utf-8", errors="replace")
    return value[-max_bytes:]


def _artifact_counts(root: Path) -> dict[str, int | str]:
    database = root / "data" / "relations.db"
    try:
        connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
        rows = connection.execute(
            "SELECT status, COUNT(*) FROM artifact_processing_status GROUP BY status"
        ).fetchall()
        connection.close()
        counts = {str(status): int(count) for status, count in rows}
        counts["unresolved"] = counts.get("failed", 0) + counts.get("blocked", 0)
        return counts
    except sqlite3.Error as exc:
        return {"error": str(exc)[:200]}


def _mistral_batch_issues(state: dict) -> list[dict]:
    titles = {row.get("attachment_key"): row.get("title") for row in state.get("candidates") or []}
    issues = []
    for row in state.get("reports") or []:
        gate = row.get("gate") or {}
        if row.get("ok") is True and gate.get("passed") is True:
            continue
        issues.append({
            "attachment_key": row.get("attachment_key"),
            "title": titles.get(row.get("attachment_key")) or row.get("attachment_key") or "名称不明",
            "api_error": row.get("ok") is not True,
            "status_code": row.get("status_code"), "retryable": bool(row.get("retryable")),
            "reasons": gate.get("reasons") or [],
        })
    reported = {row.get("attachment_key") for row in state.get("reports") or []}
    for key in sorted(set(state.get("review_required_attachments") or []) - reported):
        issues.append({"attachment_key": key, "title": titles.get(key) or key,
                       "api_error": False, "status_code": None, "retryable": False,
                       "reasons": ["以前のOCR不合格・原本確認が必要"]})
    return issues


def _resolved_batch_issue_keys(root: Path, issues: list[dict]) -> set[str]:
    """Recognize explicitly completed OCR only after audited publication.

    This is display state, not an OCR permission or audit exception. Comparing
    saved source identities and current stat avoids hashing whole PDFs on polls.
    """
    if not issues:
        return set()
    from src.search_snapshot import load_snapshot

    try:
        snapshot = load_snapshot(root)
        if not snapshot or not (snapshot.get("audit_passed") is True or snapshot.get("partial") is True):
            return set()
        published = json.loads((Path(snapshot["directory"]) / "manifest_v3.json").read_text())
        current = json.loads((root / "data/manifest_v3.json").read_text())
    except (OSError, ValueError, TypeError, KeyError):
        return set()
    if not isinstance(current, dict) or not isinstance(published, dict):
        return set()
    live_files, published_files = current.get("files"), published.get("files")
    if not isinstance(live_files, dict) or not isinstance(published_files, dict):
        return set()
    resolved = set()
    for issue in issues:
        key = issue.get("attachment_key")
        live, approved = live_files.get(key), published_files.get(key)
        if not isinstance(live, dict) or not isinstance(approved, dict):
            continue
        if any(not isinstance(row.get("quality"), dict) or row["quality"].get("ocr_policy") != "ocr-complete"
               for row in (live, approved)):
            continue
        signature = live.get("content_signature")
        if not isinstance(signature, str) or not signature.startswith("sha256:"):
            continue
        fields = ("content_signature", "mtime", "size", "pipeline_fingerprint")
        if any(field not in live or field not in approved or live[field] != approved[field] for field in fields):
            continue
        try:
            path = Path(live["pdf_path"]).expanduser()
            stat = (path if path.is_absolute() else root / path).stat()
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if stat.st_size == live["size"] and stat.st_mtime == live["mtime"]:
            resolved.add(key)
    return resolved


def _mistral_batch_status(root: Path) -> dict[str, Any] | None:
    path = root / "data" / "mistral_ocr_batch_state.json"
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    job = state.get("job") if isinstance(state.get("job"), dict) else {}
    issues = _mistral_batch_issues(state)
    resolved = _resolved_batch_issue_keys(root, issues)
    return {
        "phase": str(state.get("phase") or "unknown"),
        "candidate_count": int(state.get("candidate_count") or 0),
        "total_requests": int(job.get("total_requests") or 0),
        "completed_requests": int(job.get("completed_requests") or 0),
        "succeeded_requests": int(job.get("succeeded_requests") or 0),
        "failed_requests": int(job.get("failed_requests") or 0),
        "last_checked_at": state.get("last_checked_at"),
        "adoption_pending": bool(state.get("adoptable_count") and not state.get("adoption_applied_at")),
        "adoptable_count": int(state.get("adoptable_count") or 0),
        "issues": [row for row in issues if row.get("attachment_key") not in resolved],
        "resolved_issues": [row for row in issues if row.get("attachment_key") in resolved],
    }


def _audit_run_status(root: Path) -> dict | None:
    try:
        value = json.loads((root / "data/quality/server_database_audit_status.json").read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            return None
    except (OSError, ValueError):
        return None
    if value.get("status") in {"running", "repairing", "publishing_partial"}:
        pid = value.get("pid")
        if isinstance(pid, int) and pid > 0:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                value = {**value, "status": "interrupted", "message": "DB監査・修復が途中で停止しました。ログと修復前バックアップを確認し、DB監査を再実行してください。"}
            except OSError:
                value = {**value, "message": "DB監査プロセスの稼働を確認できません。実行ログを確認してください。"}
    return value


def system_status(root: Path = ROOT) -> dict[str, Any]:
    from src.search_snapshot import public_status
    from citation_graph.admin_plan import public_stages
    from src.audit_diagnostics import item_failure_details, reason_detail

    reconcile_stale_jobs(root)
    manifest_path = root / "data" / "manifest_v3.json"
    gate_path = root / "data" / "quality" / "server_database_gate.json"
    lock_path = root / "data" / "indexing.lock"
    manifest: dict[str, Any] = {}
    gate: dict[str, Any] = {}
    audit_status = _audit_run_status(root)
    lock: dict[str, Any] | None = None
    update_status: dict[str, Any] | None = None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    try:
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if lock_path.exists():
        try:
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            lock = {"error": "indexing lock is unreadable"}
    try:
        update_status = json.loads(
            (root / "data" / "admin_update_status.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        pass
    if update_status is not None:
        update_status.pop("local_checks_signature", None)
        generated_at = update_status.get("generated_at")
        age_seconds: float | None = None
        try:
            generated = datetime.fromisoformat(str(generated_at))
            age_seconds = max(0.0, (datetime.now(timezone.utc) - generated).total_seconds())
        except (TypeError, ValueError):
            pass
        update_status = {
            **update_status,
            "age_seconds": age_seconds,
            "stale": age_seconds is None or age_seconds > UPDATE_STATUS_MAX_AGE_SECONDS,
            "recheck_pending": bool(update_status.get("recheck_required_at")),
        }
    latest_check = next(
        (record for record in list_records(root, limit=100)
         if record.get("type") == "update_check"),
        None,
    )
    failed_after_report = False
    if latest_check and latest_check.get("status") == "failed":
        try:
            failed_after_report = (
                update_status is None
                or datetime.fromisoformat(str(latest_check.get("finished_at")))
                > datetime.fromisoformat(str(update_status.get("generated_at")))
            )
        except (TypeError, ValueError):
            failed_after_report = True
    if failed_after_report:
        if update_status is None:
            update_status = {
                "generated_at": None, "age_seconds": None, "stale": True,
                "recheck_pending": False,
            }
        update_status["check_failed"] = True
        update_status["check_failed_at"] = latest_check.get("finished_at")
    return {
        "generated_at": _now(),
        "manifest": {
            "attachments": len(manifest.get("files") or {}),
            "notes": len(manifest.get("notes") or {}),
            "hnsw_validated": manifest.get("hnsw_validated"),
            "inflight": len(manifest.get("inflight_attachments") or []),
            "post_index_pending": len(manifest.get("post_index_pending") or []),
            "modified_at": datetime.fromtimestamp(
                manifest_path.stat().st_mtime, timezone.utc
            ).isoformat() if manifest_path.exists() else None,
        },
        "database_gate": {
            "passed": (gate.get("gate") or {}).get("passed") is True,
            "available": bool(gate),
            "indexed_gate": gate.get("indexed_gate", {}),
            "failed_items": (gate.get("gate") or {}).get("failed_items", 0),
            "global_failures": (gate.get("gate") or {}).get("global_failures", []),
            "failures": item_failure_details(gate) + gate.get("attachment_failures", []),
            "global_details": [reason_detail(reason) for reason in (gate.get("gate") or {}).get("global_failures", [])],
            "audit_status": audit_status,
            "modified_at": datetime.fromtimestamp(
                gate_path.stat().st_mtime, timezone.utc
            ).isoformat() if gate_path.exists() else None,
        },
        "indexing_lock": lock,
        "search_snapshot": public_status(root),
        "artifacts": _artifact_counts(root),
        "mistral_batch": _mistral_batch_status(root),
        "update_status": update_status,
        "active_job": public_record(active_job(root)),
        "jobs": [public_record(record) for record in visible_history_records(root, limit=20)],
        "definitions": public_job_definitions(root),
        "stages": public_stages(job_definitions(root)),
    }


def _log_step_failure(log, label: str, exit_code: int) -> None:
    if exit_code < 0:
        message = f"[停止] 「{label}」の処理がOSシグナル {-exit_code}で異常終了しました。"
        action = ("[必要な作業] 書込み途中の可能性があります。DB監査を実行して状態を確認してください。"
                  "修復・再実行の前にDB一式をバックアップし、原本と途中取込の記録は保持してください。")
    else:
        message = f"[停止] 「{label}」が終了コード {exit_code}で停止しました。"
        action = "[必要な作業] 直前のログにある理由と対処法を確認してください。"
    log.write(f"\n{message}\n{action}\n".encode())


def run_job(job_id: str, job_type: str, token: str, root: Path = ROOT) -> int:
    definition = job_definitions(root).get(job_type)
    if definition is None and job_type not in {"selected_steps", "debug_apply"}:
        return 2
    deadline = time.monotonic() + 5
    while True:
        record = read_record(job_id, root)
        if record.get("pid") == os.getpid():
            break
        if record.get("pid") is not None or time.monotonic() >= deadline:
            return 2
        time.sleep(0.01)
    if record.get("token") != token or record.get("type") != job_type:
        return 2
    if job_type == "selected_steps":
        from citation_graph.admin_plan import build_plan
        definition = build_plan(record.get("selected_steps"), job_definitions(root))
        if definition.paid and record.get("paid_consent") is not True:
            return 2
    if job_type == "debug_apply":
        from citation_graph.debug_jobs import build_debug_job
        definition = build_debug_job(root, job_definitions(root), record.get("debug_selection"))
    jobs_dir = root / "data" / "admin_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(jobs_dir / ".active.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            record.update({"status": "rejected", "finished_at": _now(), "exit_code": 3})
            write_record(record, root)
            return 3
        record.update({"status": "running", "started_at": _now(), "pid": os.getpid()})
        write_record(record, root)
        environment = environment_with_saved_dotenv(root)
        cancelled = False
        child: subprocess.Popen[bytes] | None = None

        def terminate(_signum, _frame):
            nonlocal cancelled
            cancelled = True
            if child and child.poll() is None:
                child.terminate()

        signal.signal(signal.SIGTERM, terminate)
        signal.signal(signal.SIGINT, terminate)
        log_path = _log_path(job_id, root)
        with log_path.open("ab", buffering=0) as log:
            for index, (label, command) in enumerate(definition.steps, start=1):
                if cancelled:
                    break
                record.update({"current_step": label, "step_index": index})
                write_record(record, root)
                log.write(f"\n[{_now()}] STEP {index}/{len(definition.steps)}: {label}\n".encode())
                try:
                    child = subprocess.Popen(
                        command, cwd=root, env=environment, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT,
                    )
                except OSError as exc:
                    log.write((f"[停止] 「{label}」を起動できませんでした: {exc}\n"
                               "[必要な作業] 実行ファイルの存在・権限と空き容量を確認して再実行してください。\n").encode())
                    record.update({"status": "failed", "finished_at": _now(), "exit_code": 127})
                    write_record(record, root)
                    return 127
                record["child_pid"] = child.pid
                write_record(record, root)
                exit_code = child.wait()
                record.pop("child_pid", None)
                if cancelled:
                    break
                if exit_code != 0:
                    _log_step_failure(log, label, exit_code)
                    record.update({
                        "status": "failed", "finished_at": _now(), "exit_code": exit_code,
                    })
                    write_record(record, root)
                    return exit_code
            final_status = "cancelled" if cancelled else "completed"
            exit_code = 130 if cancelled else 0
            record.update({
                "status": final_status, "finished_at": _now(), "exit_code": exit_code,
                "current_step": None,
            })
            write_record(record, root)
            log.write(f"\n[{_now()}] JOB {final_status} (exit={exit_code})\n".encode())
            return exit_code
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)
