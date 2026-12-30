"""Local append-only Error Analysis annotations (Open Coding + Axial Coding, stdlib only).

Stores revisions in ``<data-dir>/annotations.jsonl`` with thread-safe appends
and secret/PII redaction before persistence. Supports both experiment runs
(``target_kind="experiment_run"``) and standalone traces
(``target_kind="standalone_trace"``, e.g. Codex/Langfuse/non-MCP imports).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .io import redact_text, redact_value

ANNOTATIONS_FILENAME = "annotations.jsonl"
DEFAULT_CATEGORIES: tuple[str, ...] = (
    "unit_mismatch",
    "tool_routing",
    "tool_args",
    "context_missing",
    "loop_or_cost",
    "infra_noise",
    "prompt_instruction",
    "policy_violation",
    "other",
)
VALID_TARGET_KINDS: frozenset[str] = frozenset({"experiment_run", "standalone_trace"})
VALID_SEVERITIES: frozenset[str] = frozenset({"high", "medium", "low"})

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_CATEGORY_RE = re.compile(r"^[A-Za-z0-9\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff._-]{0,63}$")
_MAX_TEXT_LEN = 2000
_MAX_SHORT_LEN = 256
_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[Path, threading.Lock] = {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _file_lock(path: Path) -> threading.Lock:
    resolved = path.resolve(strict=False)
    with _LOCKS_GUARD:
        lock = _FILE_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _FILE_LOCKS[resolved] = lock
        return lock


def _annotations_path(data_dir: str | Path) -> Path:
    return Path(data_dir).resolve() / ANNOTATIONS_FILENAME


def _validate_rel_trace_path(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or "\x00" in cleaned:
        raise ValueError(f"Invalid trace_path: {raw!r}")
    parts = cleaned.split("/")
    if any(not p or p in (".", "..") or ":" in p for p in parts):
        raise ValueError(f"Invalid trace_path: {raw!r}")
    return "/".join(parts)


def _clean_optional_str(value: Any, *, field_name: str, max_len: int = _MAX_SHORT_LEN) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string or null")
    stripped = value.strip()
    if not stripped:
        return None
    if len(stripped) > max_len:
        raise ValueError(f"{field_name} exceeds maximum length of {max_len}")
    return redact_text(stripped)


def _derive_target_key(
    *,
    target_kind: str,
    experiment_id: str | None,
    trace_id: str | None,
    trace_path: str | None,
) -> str:
    if target_kind == "experiment_run":
        if not experiment_id or not _SAFE_SEGMENT_RE.match(experiment_id):
            raise ValueError("experiment_run annotation requires a valid experiment_id")
        if not trace_id or not _SAFE_SEGMENT_RE.match(trace_id):
            raise ValueError("experiment_run annotation requires a valid trace_id")
        return f"exp:{experiment_id}:{trace_id}"
    if not trace_path:
        raise ValueError("standalone_trace annotation requires a valid trace_path")
    return f"trace:{trace_path}"


def _read_raw_revisions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for idx, line in enumerate(handle, start=1):
            stripped = line.strip()
            if idx == 1:
                stripped = stripped.lstrip("\ufeff")
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                records.append(parsed)
    return records


def _append_revision_locked(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(redact_value(record), ensure_ascii=False, sort_keys=True) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()


def _replay_latest(revisions: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], int]:
    """Replay append-only revisions into latest active records by target_key."""
    latest_by_key: dict[str, dict[str, Any]] = {}
    max_rev = 0
    for rec in revisions:
        rev = rec.get("revision")
        if isinstance(rev, int) and not isinstance(rev, bool) and rev > max_rev:
            max_rev = rev
        target_key = rec.get("target_key")
        if not isinstance(target_key, str) or not target_key:
            continue
        action = rec.get("action")
        if action == "delete":
            latest_by_key.pop(target_key, None)
        elif action == "upsert":
            latest_by_key[target_key] = rec
    return latest_by_key, max_rev


@contextmanager
def _locked_annotations_file(path: Path) -> Iterator[None]:
    """Acquire both an in-process thread lock and a cross-process OS advisory lock."""
    thread_lock = _file_lock(path)
    lock_path = path.with_name(path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with thread_lock:
        with lock_path.open("a+b") as lock_handle:
            lock_handle.seek(0, os.SEEK_END)
            if lock_handle.tell() == 0:
                lock_handle.write(b"\0")
                lock_handle.flush()
            if os.name == "nt":
                import msvcrt

                deadline = time.monotonic() + 30.0
                while True:
                    lock_handle.seek(0)
                    try:
                        msvcrt.locking(lock_handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out acquiring lock for {path}")
                        time.sleep(0.01)
                try:
                    yield
                finally:
                    lock_handle.seek(0)
                    try:
                        msvcrt.locking(lock_handle.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
            else:
                import fcntl

                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def list_active_annotations(
    data_dir: str | Path,
    *,
    experiment_id: str | None = None,
    task_id: str | None = None,
    category: str | None = None,
    target_kind: str | None = None,
) -> list[dict[str, Any]]:
    """Return latest active annotations filtered by optional criteria."""
    path = _annotations_path(data_dir)
    with _locked_annotations_file(path):
        revisions = _read_raw_revisions(path)
    latest_by_key, _ = _replay_latest(revisions)
    items = list(latest_by_key.values())
    if experiment_id:
        items = [a for a in items if a.get("experiment_id") == experiment_id]
    if task_id:
        items = [a for a in items if a.get("task_id") == task_id]
    if category:
        items = [a for a in items if a.get("category") == category]
    if target_kind:
        items = [a for a in items if a.get("target_kind") == target_kind]
    items.sort(key=lambda a: (str(a.get("updated_at") or ""), str(a.get("target_key") or "")), reverse=True)
    return items


def summarize_annotations(annotations: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Axial Coding category distribution and status breakdown."""
    total = len(annotations)
    unresolved = sum(1 for a in annotations if not a.get("resolved"))
    cat_counts: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    severity_counts: Counter[str] = Counter()
    for ann in annotations:
        cat_counts[str(ann.get("category") or "other")] += 1
        kind_counts[str(ann.get("target_kind") or "unknown")] += 1
        if ann.get("task_id"):
            task_counts[str(ann["task_id"])] += 1
        severity_counts[str(ann.get("severity") or "medium")] += 1

    categories = [
        {
            "category": cat,
            "count": cnt,
            "ratio": round(cnt / total, 4) if total > 0 else 0.0,
        }
        for cat, cnt in sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    tasks = [
        {"task_id": tid, "count": cnt}
        for tid, cnt in sorted(task_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return {
        "total_count": total,
        "unresolved_count": unresolved,
        "resolved_count": total - unresolved,
        "category_count": len(categories),
        "categories": categories,
        "by_target_kind": {
            "experiment_run": kind_counts.get("experiment_run", 0),
            "standalone_trace": kind_counts.get("standalone_trace", 0),
        },
        "by_severity": {
            "high": severity_counts.get("high", 0),
            "medium": severity_counts.get("medium", 0),
            "low": severity_counts.get("low", 0),
        },
        "by_task": tasks,
        "preset_categories": list(DEFAULT_CATEGORIES),
    }


def upsert_annotation(data_dir: str | Path, payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Validate, redact, and append an annotation upsert revision. Returns (record, created)."""
    if not isinstance(payload, dict):
        raise ValueError("Annotation payload must be a JSON object")

    raw_kind = payload.get("target_kind")
    if not isinstance(raw_kind, str) or raw_kind not in VALID_TARGET_KINDS:
        raise ValueError(f"target_kind must be one of {sorted(VALID_TARGET_KINDS)}")

    experiment_id = _clean_optional_str(payload.get("experiment_id"), field_name="experiment_id")
    trace_id = _clean_optional_str(payload.get("trace_id"), field_name="trace_id")
    raw_trace_path = payload.get("trace_path")
    trace_path = _validate_rel_trace_path(raw_trace_path) if isinstance(raw_trace_path, str) and raw_trace_path.strip() else None
    if raw_trace_path is not None and not isinstance(raw_trace_path, str):
        raise ValueError("trace_path must be a string or null")

    target_key = _derive_target_key(
        target_kind=raw_kind,
        experiment_id=experiment_id,
        trace_id=trace_id,
        trace_path=trace_path,
    )

    task_id = _clean_optional_str(payload.get("task_id"), field_name="task_id")
    agent_version = _clean_optional_str(payload.get("agent_version"), field_name="agent_version")
    first_bad_event_id = _clean_optional_str(payload.get("first_bad_event_id"), field_name="first_bad_event_id")
    first_bad_event_type = _clean_optional_str(payload.get("first_bad_event_type"), field_name="first_bad_event_type")

    raw_seq = payload.get("first_bad_event_seq")
    first_bad_event_seq: int | None = None
    if raw_seq is not None:
        if isinstance(raw_seq, bool) or not isinstance(raw_seq, int) or raw_seq < 0:
            raise ValueError("first_bad_event_seq must be a non-negative integer or null")
        first_bad_event_seq = raw_seq

    raw_category = payload.get("category")
    if not isinstance(raw_category, str) or not raw_category.strip():
        raise ValueError("category must be a non-empty string")
    category = raw_category.strip()
    if not _SAFE_CATEGORY_RE.match(category):
        raise ValueError(
            "category may only contain letters, digits, CJK characters, '.', '_', or '-' (max 64 chars)"
        )

    open_code = _clean_optional_str(payload.get("open_code"), field_name="open_code", max_len=_MAX_TEXT_LEN)
    if not open_code:
        raise ValueError("open_code must be a non-empty string")

    severity = str(payload.get("severity") or "medium").strip().lower()
    if severity not in VALID_SEVERITIES:
        raise ValueError(f"severity must be one of {sorted(VALID_SEVERITIES)}")

    resolved = payload.get("resolved", False)
    if not isinstance(resolved, bool):
        raise ValueError("resolved must be a bool")

    path = _annotations_path(data_dir)
    now_iso = _utc_now()
    with _locked_annotations_file(path):
        revisions = _read_raw_revisions(path)
        latest_by_key, max_rev = _replay_latest(revisions)
        existing = latest_by_key.get(target_key)
        created = existing is None
        annotation_id = (
            str(existing.get("annotation_id"))
            if existing and isinstance(existing.get("annotation_id"), str) and existing.get("annotation_id")
            else f"ann-{uuid.uuid4().hex[:8]}"
        )
        created_at = (
            str(existing.get("created_at"))
            if existing and isinstance(existing.get("created_at"), str) and existing.get("created_at")
            else now_iso
        )
        record: dict[str, Any] = {
            "annotation_id": annotation_id,
            "revision": max_rev + 1,
            "action": "upsert",
            "target_key": target_key,
            "target_kind": raw_kind,
            "experiment_id": experiment_id,
            "task_id": task_id,
            "trace_id": trace_id,
            "trace_path": trace_path,
            "agent_version": agent_version,
            "first_bad_event_id": first_bad_event_id,
            "first_bad_event_seq": first_bad_event_seq,
            "first_bad_event_type": first_bad_event_type,
            "open_code": open_code,
            "category": category,
            "severity": severity,
            "resolved": resolved,
            "created_at": created_at,
            "updated_at": now_iso,
        }
        redacted = redact_value(record)
        _append_revision_locked(path, redacted)
    return redacted, created


def delete_annotation(
    data_dir: str | Path,
    *,
    target_key: str | None = None,
    annotation_id: str | None = None,
) -> dict[str, Any] | None:
    """Append a delete tombstone for an active annotation identified by target_key or annotation_id."""
    if not target_key and not annotation_id:
        raise ValueError("Provide target_key or annotation_id to delete an annotation")
    path = _annotations_path(data_dir)
    now_iso = _utc_now()
    with _locked_annotations_file(path):
        revisions = _read_raw_revisions(path)
        latest_by_key, max_rev = _replay_latest(revisions)
        matched: dict[str, Any] | None = None
        if target_key and target_key in latest_by_key:
            matched = latest_by_key[target_key]
        elif annotation_id:
            for item in latest_by_key.values():
                if item.get("annotation_id") == annotation_id:
                    matched = item
                    break
        if matched is None:
            return None
        tombstone: dict[str, Any] = {
            "annotation_id": matched["annotation_id"],
            "revision": max_rev + 1,
            "action": "delete",
            "target_key": matched["target_key"],
            "deleted_at": now_iso,
        }
        _append_revision_locked(path, tombstone)
    return tombstone


def export_annotations_jsonl(data_dir: str | Path, *, active_only: bool = True) -> str:
    """Export redacted annotations as JSONL text."""
    path = _annotations_path(data_dir)
    if active_only:
        records = list_active_annotations(data_dir)
    else:
        with _locked_annotations_file(path):
            records = _read_raw_revisions(path)
    if not records:
        return ""
    return "\n".join(json.dumps(redact_value(rec), ensure_ascii=False, sort_keys=True) for rec in records) + "\n"
