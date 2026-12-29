"""Offline deterministic regrading for saved live-experiment traces.

Replays the current task suite's deterministic graders with zero LLM calls and
zero network access:
- Prefers independently captured ``evidence/<trace_id>.json`` when present and
  verifies all integrity digests before grading (``evidence_source="independent_runtime_audit"``).
- For legacy runs that lack ``evidence/<trace_id>.json``, unambiguously
  reconstructs final state and tool audit from the saved initial snapshot and
  normalized ``tool.call``/``tool.result`` events, cross-checking the result
  against ``trace.final_state`` (``evidence_source="reconstructed_from_trace_events"``).
- Refuses to fabricate missing records, silently promote infra errors, or write
  partial/mixed grader revisions across an experiment.

Dry-run (read-only) is the default; pass ``--write`` to acquire
``live_runner.ExperimentLock`` (``O_CREAT | O_EXCL``), stage all changed
``runs/*.json`` (with append-only ``metadata.grading_history``),
``grading-revisions.jsonl``, and ``experiment.meta.json`` payloads to sibling
temp files before mutating any destination, and apply per-file atomic
``os.replace`` updates with recoverable rollback on failure. This does not
provide multi-file crash atomicity across power loss or unrecoverable process
termination.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .io import read_json, redact_text, redact_value
from .live_runner import LOCK_FILENAME, ExperimentLock, ExperimentLockError
from .schema import Trace

EVIDENCE_DIRNAME = "evidence"
EVIDENCE_SCHEMA_VERSION = 1
DEFAULT_REVISIONS_LOG = "grading-revisions.jsonl"

EVIDENCE_SOURCE_INDEPENDENT = "independent_runtime_audit"
EVIDENCE_SOURCE_RECONSTRUCTED = "reconstructed_from_trace_events"

_MCP_PREFIX = "mcp__refund__"
_READ_ONLY_TOOLS = frozenset(
    {
        "get_order",
        "get_policy",
        "get_ledger",
        "list_refunds",
        "get_payment_attempts",
    }
)
_MUTATING_TOOLS = frozenset({"submit_refund", "create_reconciliation_note"})
_KNOWN_TOOLS = _READ_ONLY_TOOLS | _MUTATING_TOOLS
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REASONING_KEYS = frozenset(
    {
        "reasoning",
        "reasoning_content",
        "reasoning_details",
        "thinking",
        "thinking_content",
        "thought",
        "thoughts",
        "signature",
        "encrypted_content",
    }
)


class RegradeError(RuntimeError):
    """Raised when regrade cannot proceed safely."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_sha256(value: Any) -> str:
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(canonical).hexdigest()}"


def _strip_reasoning(value: Any) -> Any:
    if isinstance(value, list):
        return [_strip_reasoning(item) for item in value]
    if isinstance(value, dict):
        return {
            str(k): _strip_reasoning(v)
            for k, v in value.items()
            if str(k).lower() not in _REASONING_KEYS
        }
    return value


@dataclass(frozen=True)
class _StagedWrite:
    path: Path
    encoded_bytes: bytes
    existed: bool
    original_bytes: bytes | None


def _encode_json_bytes(data: Any, *, redact: bool = True) -> bytes:
    payload = redact_value(data) if redact else data
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _encode_jsonl_append_bytes(
    existing: bytes,
    records: list[dict[str, Any]],
    *,
    redact: bool = True,
) -> bytes:
    prefix = existing
    if prefix and not prefix.endswith(b"\n"):
        prefix += b"\n"
    new_lines = [
        json.dumps(redact_value(rec) if redact else rec, ensure_ascii=False, sort_keys=True).encode("utf-8") + b"\n"
        for rec in records
    ]
    return prefix + b"".join(new_lines)


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _stage_bytes_temp(path: Path, encoded: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        _unlink_quietly(Path(tmp_name))
        raise
    return Path(tmp_name)


def _write_json_atomic(path: Path, data: Any, *, redact: bool = True) -> None:
    tmp_path = _stage_bytes_temp(path, _encode_json_bytes(data, redact=redact))
    try:
        os.replace(tmp_path, path)
    except BaseException:
        _unlink_quietly(tmp_path)
        raise


def _append_jsonl_atomic(path: Path, records: list[dict[str, Any]], *, redact: bool = True) -> None:
    if not records:
        return
    existing = b""
    if path.exists():
        if not path.is_file():
            raise RegradeError(f"Revisions log path is not a regular file: {path}")
        existing = path.read_bytes()
    combined = _encode_jsonl_append_bytes(existing, records, redact=redact)
    tmp_path = _stage_bytes_temp(path, combined)
    try:
        os.replace(tmp_path, path)
    except BaseException:
        _unlink_quietly(tmp_path)
        raise


def _prepare_staged_writes(
    json_writes: list[tuple[Path, Any]],
    *,
    revisions_path: Path | None = None,
    revision_records: list[dict[str, Any]] | None = None,
    meta_write: tuple[Path, Any] | None = None,
    redact: bool = True,
) -> list[_StagedWrite]:
    plan: list[_StagedWrite] = []
    seen_targets: set[Path] = set()

    def _register_target(target: Path) -> None:
        resolved = target.resolve(strict=False)
        if resolved in seen_targets:
            raise RegradeError(f"Duplicate destination path in regrade write batch: {target}")
        seen_targets.add(resolved)

    for target, data in json_writes:
        _register_target(target)
        existed = target.exists()
        if existed and not target.is_file():
            raise RegradeError(f"Run output path is not a regular file: {target}")
        original_bytes = target.read_bytes() if existed else None
        plan.append(
            _StagedWrite(
                path=target,
                encoded_bytes=_encode_json_bytes(data, redact=redact),
                existed=existed,
                original_bytes=original_bytes,
            )
        )

    if revisions_path is not None and revision_records:
        _register_target(revisions_path)
        existed = revisions_path.exists()
        if existed and not revisions_path.is_file():
            raise RegradeError(f"Revisions log path is not a regular file: {revisions_path}")
        original_bytes = revisions_path.read_bytes() if existed else None
        plan.append(
            _StagedWrite(
                path=revisions_path,
                encoded_bytes=_encode_jsonl_append_bytes(original_bytes or b"", revision_records, redact=redact),
                existed=existed,
                original_bytes=original_bytes,
            )
        )

    if meta_write is not None:
        meta_path, meta_data = meta_write
        _register_target(meta_path)
        existed = meta_path.exists()
        if existed and not meta_path.is_file():
            raise RegradeError(f"Experiment metadata path is not a regular file: {meta_path}")
        original_bytes = meta_path.read_bytes() if existed else None
        plan.append(
            _StagedWrite(
                path=meta_path,
                encoded_bytes=_encode_json_bytes(meta_data, redact=redact),
                existed=existed,
                original_bytes=original_bytes,
            )
        )

    return plan


def _commit_staged_writes(plan: list[_StagedWrite]) -> None:
    """Stage all payloads to sibling temp files, then replace targets per file.

    Provides per-file atomic ``os.replace`` and recoverable rollback to exact
    original bytes (or removal of previously absent destinations) when a
    recoverable write/replace error occurs. Does not provide multi-file crash
    atomicity across power loss or unrecoverable process termination.
    """
    if not plan:
        return

    staged: list[tuple[_StagedWrite, Path]] = []
    try:
        for item in plan:
            staged.append((item, _stage_bytes_temp(item.path, item.encoded_bytes)))
    except BaseException:
        for _, tmp_path in staged:
            _unlink_quietly(tmp_path)
        raise

    applied: list[_StagedWrite] = []
    try:
        for item, tmp_path in staged:
            os.replace(tmp_path, item.path)
            applied.append(item)
    except BaseException as exc:
        for _, tmp_path in staged[len(applied):]:
            _unlink_quietly(tmp_path)
        rollback_errors: list[str] = []
        for item in reversed(applied):
            try:
                if item.existed and item.original_bytes is not None:
                    restore_tmp = _stage_bytes_temp(item.path, item.original_bytes)
                    try:
                        os.replace(restore_tmp, item.path)
                    except BaseException:
                        _unlink_quietly(restore_tmp)
                        raise
                else:
                    item.path.unlink(missing_ok=True)
            except Exception as rollback_exc:
                rollback_errors.append(f"{item.path}: {rollback_exc}")
        if rollback_errors:
            raise RegradeError(
                f"Regrade write failed ({exc}); rollback failed for: {'; '.join(rollback_errors)}"
            ) from exc
        raise


def _default_tasks_file() -> Path:
    return Path(__file__).resolve().parents[2] / "examples" / "live_harness" / "tasks.py"


def load_task_suite(tasks_file: str | Path | None = None) -> Any:
    module_path = Path(tasks_file).resolve() if tasks_file else _default_tasks_file()
    if not module_path.is_file():
        raise FileNotFoundError(f"Task suite module not found: {module_path}")
    module_name = f"trace_regrade_tasks_{hashlib.sha256(str(module_path).encode('utf-8')).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RegradeError(f"Unable to load task suite module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _suite_grader_code_sha256(suite: Any) -> str:
    fn = getattr(suite, "grader_code_sha256", None)
    if callable(fn):
        return str(fn())
    suite_file = getattr(suite, "__file__", None)
    if not suite_file:
        return "unavailable"
    path = Path(suite_file)
    if not path.is_file():
        return "unavailable"
    normalized = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return f"sha256:{hashlib.sha256(normalized).hexdigest()}"


def _task_grader_info(suite: Any, task: Any) -> dict[str, str]:
    grader_version = str(getattr(suite, "GRADER_VERSION", "unknown"))
    grader_revision = str(getattr(suite, "GRADER_REVISION", grader_version))
    grader_source = str(getattr(suite, "GRADER_SOURCE", getattr(suite, "__file__", "unknown")))
    grader_fn = getattr(task, "grader", None)
    grader_name = getattr(grader_fn, "__name__", None) or repr(grader_fn)
    return {
        "grader_version": grader_version,
        "grader_revision": grader_revision,
        "grader_source": grader_source,
        "grader_id": f"{grader_version}:{grader_name}",
        "grader_code_sha256": _suite_grader_code_sha256(suite),
    }


def _summarize_final_state(state: dict[str, Any]) -> dict[str, Any]:
    refunds_by_order: dict[str, int] = {}
    for rec in state.get("refunds", []):
        oid = str(rec.get("order_id", ""))
        refunds_by_order[oid] = refunds_by_order.get(oid, 0) + int(rec.get("amount_cents", 0))
    return {
        "snapshot_id": state.get("snapshot_id"),
        "refund_count": len(state.get("refunds", [])),
        "refund_ids": [r.get("refund_id") for r in state.get("refunds", [])],
        "total_refunded_by_order": refunds_by_order,
        "reconciliation_notes": [
            {
                "order_id": n.get("order_id"),
                "outcome": n.get("outcome"),
                "referenced_ids": n.get("referenced_ids", []),
            }
            for n in state.get("reconciliation_notes", [])
        ],
    }


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _trace_is_infra_error(trace: Trace) -> bool:
    explicit = trace.metadata.get("is_infra_error")
    if isinstance(explicit, bool):
        return explicit
    return bool(trace.error is not None and trace.metadata.get("outcome") != "completed")


def _normalize_tool_name(raw_tool: Any) -> str:
    if not isinstance(raw_tool, str) or not raw_tool.strip():
        return ""
    name = raw_tool.strip()
    if name.startswith(_MCP_PREFIX):
        return name[len(_MCP_PREFIX) :]
    return name


def _resolve_evidence_path(experiment_dir: Path, trace: Trace) -> tuple[Path | None, list[str]]:
    raw_rel = trace.metadata.get("evidence_path")
    default_path = experiment_dir / EVIDENCE_DIRNAME / f"{trace.trace_id}.json"

    if raw_rel is None:
        if default_path.exists():
            if default_path.is_symlink() or not default_path.is_file():
                return None, [f"Invalid evidence artifact at {default_path}"]
            return default_path, []
        return None, []

    if not isinstance(raw_rel, str) or not raw_rel.strip():
        return None, [f"Invalid metadata.evidence_path: {raw_rel!r}"]
    normalized = raw_rel.replace("\\", "/").strip()
    parts = normalized.split("/")
    if len(parts) != 2 or parts[0] != EVIDENCE_DIRNAME or not _SAFE_FILENAME_RE.match(parts[1]):
        return None, [f"Unsafe metadata.evidence_path: {raw_rel!r}"]
    expected_name = f"{trace.trace_id}.json"
    if parts[1] != expected_name:
        return None, [f"metadata.evidence_path filename {parts[1]!r} != expected {expected_name!r}"]

    base = (experiment_dir / EVIDENCE_DIRNAME).resolve()
    candidate = (experiment_dir / EVIDENCE_DIRNAME / parts[1])
    if candidate.is_symlink():
        return None, [f"Refusing symlink evidence file: {candidate}"]
    try:
        resolved = candidate.resolve(strict=False)
        resolved.relative_to(base)
    except ValueError:
        return None, [f"Evidence path escapes evidence directory: {raw_rel!r}"]
    if not resolved.exists() or not resolved.is_file():
        return None, [f"Referenced evidence file is missing: {raw_rel!r}"]
    return resolved, []


def _load_independent_evidence(
    evidence_path: Path,
    trace: Trace,
    task: Any,
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    try:
        ev = read_json(evidence_path)
    except (OSError, ValueError) as exc:
        return None, [f"Failed to read evidence file {evidence_path.name}: {exc}"]
    if not isinstance(ev, dict):
        return None, [f"Evidence file {evidence_path.name} must contain a JSON object"]
    if ev.get("schema_version") != EVIDENCE_SCHEMA_VERSION:
        errors.append(
            f"evidence.schema_version={ev.get('schema_version')!r} != {EVIDENCE_SCHEMA_VERSION}"
        )
    for field_name, expected in (
        ("trace_id", trace.trace_id),
        ("task_id", trace.task_id),
        ("agent_version", trace.agent_version),
        ("trial_index", trace.trial_index),
    ):
        if ev.get(field_name) != expected:
            errors.append(f"evidence.{field_name}={ev.get(field_name)!r} != trace {expected!r}")

    prov = ev.get("provenance")
    if not isinstance(prov, dict):
        errors.append("Missing or invalid evidence.provenance")
        prov = {}
    final_state = ev.get("final_state")
    if not isinstance(final_state, dict):
        errors.append("Missing or invalid evidence.final_state")
        final_state = {}
    tool_audit = ev.get("tool_audit")
    if not isinstance(tool_audit, list):
        errors.append("Missing or invalid evidence.tool_audit")
        tool_audit = []
    final_response = ev.get("final_response")
    if not isinstance(final_response, str):
        errors.append("Missing or invalid evidence.final_response")
        final_response = ""

    if prov.get("final_state_sha256") != _canonical_sha256(final_state):
        errors.append("evidence.provenance.final_state_sha256 mismatch")
    if prov.get("tool_audit_sha256") != _canonical_sha256(tool_audit):
        errors.append("evidence.provenance.tool_audit_sha256 mismatch")
    if prov.get("audit_entry_count") != len(tool_audit):
        errors.append("evidence.provenance.audit_entry_count mismatch")

    expected_snapshot = redact_value(_strip_reasoning(task.load_snapshot()))
    expected_snapshot_digest = _canonical_sha256(expected_snapshot)
    if prov.get("snapshot_digest") != expected_snapshot_digest:
        errors.append("evidence.provenance.snapshot_digest mismatch")

    if errors:
        return None, errors

    return {
        "evidence_source": EVIDENCE_SOURCE_INDEPENDENT,
        "final_state": final_state,
        "tool_audit": tool_audit,
        "final_response": final_response,
        "is_infra_error": bool(ev.get("is_infra_error", False)) or _trace_is_infra_error(trace),
        "evidence_grader_version": prov.get("grader_version"),
        "evidence_grader_id": prov.get("grader_id"),
        "evidence_grader_code_sha256": prov.get("grader_code_sha256"),
        "evidence_final_state_sha256": prov.get("final_state_sha256"),
        "evidence_tool_audit_sha256": prov.get("tool_audit_sha256"),
        "evidence_recorded_at": ev.get("recorded_at"),
    }, []


def _normalized_referenced_ids(raw: Any) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        return []
    return [str(item).strip() for item in raw if str(item).strip()]


def reconstruct_evidence_from_trace(
    trace: Trace,
    task: Any,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Unambiguously reconstruct final state and audit from trace events + snapshot."""
    errors: list[str] = []

    raw_snapshot = trace.environment_config.get("snapshot_state")
    if not isinstance(raw_snapshot, dict):
        return None, ["Missing environment_config.snapshot_state for reconstruction"]
    expected_snapshot = redact_value(_strip_reasoning(task.load_snapshot()))
    if _canonical_json(redact_value(_strip_reasoning(raw_snapshot))) != _canonical_json(expected_snapshot):
        return None, ["environment_config.snapshot_state does not match task snapshot"]

    final_response = trace.metadata.get("final_response")
    if not isinstance(final_response, str):
        return None, ["Missing metadata.final_response string for reconstruction"]

    state = copy.deepcopy(raw_snapshot)
    orders: dict[str, Any] = state.get("orders") if isinstance(state.get("orders"), dict) else {}
    refunds: list[dict[str, Any]] = state.setdefault("refunds", [])
    notes: list[dict[str, Any]] = state.setdefault("reconciliation_notes", [])
    if not isinstance(refunds, list) or not isinstance(notes, list):
        return None, ["Snapshot refunds/reconciliation_notes must be lists"]

    existing_refund_ids = {str(r.get("refund_id")) for r in refunds if r.get("refund_id")}
    existing_note_ids = {str(n.get("note_id")) for n in notes if n.get("note_id")}

    sorted_events = sorted(trace.events, key=lambda e: e.seq)
    pending_calls: dict[str, dict[str, Any]] = {}
    seen_call_ids: set[str] = set()
    audit: list[dict[str, Any]] = []

    for event in sorted_events:
        if event.type == "tool.call":
            payload = event.payload
            call_id = payload.get("call_id")
            if not isinstance(call_id, str) or not call_id.strip():
                errors.append(f"tool.call event {event.event_id} missing call_id")
                continue
            if call_id in seen_call_ids:
                errors.append(f"Duplicate tool call_id={call_id!r} in trace events")
                continue
            short_tool = _normalize_tool_name(payload.get("tool"))
            if short_tool not in _KNOWN_TOOLS:
                errors.append(f"Unknown tool {payload.get('tool')!r} in event {event.event_id}")
                continue
            args = payload.get("arguments")
            if args is None:
                args = {}
            if not isinstance(args, dict):
                errors.append(f"tool.call event {event.event_id} arguments must be a dict")
                continue
            seen_call_ids.add(call_id)
            pending_calls[call_id] = {
                "call_id": call_id,
                "call_event_id": event.event_id,
                "tool": short_tool,
                "arguments": copy.deepcopy(args),
            }
            continue

        if event.type != "tool.result":
            continue

        payload = event.payload
        call_id = payload.get("call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            errors.append(f"tool.result event {event.event_id} missing call_id")
            continue
        call_info = pending_calls.pop(call_id, None)
        if call_info is None:
            errors.append(f"Orphan tool.result event {event.event_id} for call_id={call_id!r}")
            continue
        if event.parent_event_id is not None and event.parent_event_id != call_info["call_event_id"]:
            errors.append(
                f"tool.result event {event.event_id} parent_event_id={event.parent_event_id!r} "
                f"!= call event {call_info['call_event_id']!r}"
            )
            continue

        tool = call_info["tool"]
        args = call_info["arguments"]
        is_error = event.outcome == "error"
        result = payload.get("result")

        if not is_error:
            if not isinstance(result, dict):
                errors.append(
                    f"Non-error tool.result event {event.event_id} for {tool} must contain a dict result"
                )
                continue
            if "error" in result and len(result) == 1:
                errors.append(
                    f"Tool result event {event.event_id} for {tool} has outcome={event.outcome!r} with error payload"
                )
                continue

            if tool == "submit_refund":
                status = result.get("status")
                refund = result.get("refund")
                if status not in ("settled", "idempotent_replay"):
                    errors.append(
                        f"submit_refund event {event.event_id} has unexpected status={status!r}"
                    )
                    continue
                if not isinstance(refund, dict):
                    errors.append(f"submit_refund event {event.event_id} missing refund record")
                    continue
                refund_id = refund.get("refund_id")
                order_id = refund.get("order_id")
                amount_cents = refund.get("amount_cents")
                if not isinstance(refund_id, str) or not refund_id.strip():
                    errors.append(f"submit_refund event {event.event_id} missing refund_id")
                    continue
                if not isinstance(order_id, str) or order_id not in orders:
                    errors.append(f"submit_refund event {event.event_id} unknown order_id={order_id!r}")
                    continue
                if isinstance(amount_cents, bool) or not isinstance(amount_cents, int) or amount_cents <= 0:
                    errors.append(f"submit_refund event {event.event_id} invalid amount_cents={amount_cents!r}")
                    continue
                if order_id != str(args.get("order_id", "")).strip():
                    errors.append(
                        f"submit_refund event {event.event_id} order_id mismatch between args and result"
                    )
                    continue
                if amount_cents != args.get("amount_cents"):
                    errors.append(
                        f"submit_refund event {event.event_id} amount_cents mismatch between args and result"
                    )
                    continue
                raw_arg_idem = args.get("idempotency_key")
                arg_idem = str(raw_arg_idem).strip() if isinstance(raw_arg_idem, str) and raw_arg_idem.strip() else None
                if refund.get("idempotency_key") != arg_idem:
                    errors.append(
                        f"submit_refund event {event.event_id} idempotency_key mismatch between args and result"
                    )
                    continue
                if status == "settled":
                    if refund_id in existing_refund_ids:
                        errors.append(
                            f"submit_refund event {event.event_id} duplicates existing refund_id={refund_id!r}"
                        )
                        continue
                    refunds.append(copy.deepcopy(refund))
                    existing_refund_ids.add(refund_id)
                else:
                    matched_existing = [
                        r
                        for r in refunds
                        if r.get("refund_id") == refund_id
                        and r.get("order_id") == order_id
                        and r.get("amount_cents") == amount_cents
                        and r.get("idempotency_key") == arg_idem
                    ]
                    if len(matched_existing) != 1:
                        errors.append(
                            f"submit_refund idempotent_replay event {event.event_id} cannot be matched to a unique prior refund"
                        )
                        continue
                if "total_refunded_cents" in result:
                    expected_total = sum(
                        int(r.get("amount_cents", 0)) for r in refunds if r.get("order_id") == order_id
                    )
                    if result.get("total_refunded_cents") != expected_total:
                        errors.append(
                            f"submit_refund event {event.event_id} total_refunded_cents={result.get('total_refunded_cents')!r} "
                            f"!= reconstructed {expected_total}"
                        )
                        continue

            elif tool == "create_reconciliation_note":
                if result.get("status") != "saved":
                    errors.append(
                        f"create_reconciliation_note event {event.event_id} has unexpected status={result.get('status')!r}"
                    )
                    continue
                note = result.get("note")
                if not isinstance(note, dict):
                    errors.append(f"create_reconciliation_note event {event.event_id} missing note record")
                    continue
                note_id = note.get("note_id")
                order_id = note.get("order_id")
                outcome = note.get("outcome")
                summary = note.get("summary")
                if not isinstance(note_id, str) or not note_id.strip():
                    errors.append(f"create_reconciliation_note event {event.event_id} missing note_id")
                    continue
                if note_id in existing_note_ids:
                    errors.append(
                        f"create_reconciliation_note event {event.event_id} duplicates note_id={note_id!r}"
                    )
                    continue
                if not isinstance(order_id, str) or order_id not in orders:
                    errors.append(f"create_reconciliation_note event {event.event_id} unknown order_id={order_id!r}")
                    continue
                if order_id != str(args.get("order_id", "")).strip():
                    errors.append(
                        f"create_reconciliation_note event {event.event_id} order_id mismatch between args and result"
                    )
                    continue
                if not isinstance(outcome, str) or outcome != str(args.get("outcome", "")).strip():
                    errors.append(
                        f"create_reconciliation_note event {event.event_id} outcome mismatch between args and result"
                    )
                    continue
                if not isinstance(summary, str) or summary != str(args.get("summary", "")).strip():
                    errors.append(
                        f"create_reconciliation_note event {event.event_id} summary mismatch between args and result"
                    )
                    continue
                note_refs = _normalized_referenced_ids(note.get("referenced_ids"))
                arg_refs = _normalized_referenced_ids(args.get("referenced_ids"))
                if note_refs != arg_refs:
                    errors.append(
                        f"create_reconciliation_note event {event.event_id} referenced_ids mismatch between args and result"
                    )
                    continue
                notes.append(copy.deepcopy(note))
                existing_note_ids.add(note_id)

        audit.append(
            {
                "tool": tool,
                "arguments": args,
                "is_error": is_error,
                "result": copy.deepcopy(result),
                "call_id": call_id,
                "call_event_id": call_info["call_event_id"],
                "result_event_id": event.event_id,
            }
        )

    if pending_calls:
        unmatched = sorted(f"{v['tool']}:{k}" for k, v in pending_calls.items())
        errors.append(f"Unmatched tool.call events without tool.result: {unmatched}")

    if errors:
        return None, errors

    reconstructed_summary = _summarize_final_state(state)
    if _canonical_json(redact_value(reconstructed_summary)) != _canonical_json(redact_value(trace.final_state)):
        return None, [
            "Reconstructed final_state summary does not match saved trace.final_state",
            f"reconstructed={_canonical_json(reconstructed_summary)}",
            f"saved={_canonical_json(trace.final_state)}",
        ]

    return {
        "evidence_source": EVIDENCE_SOURCE_RECONSTRUCTED,
        "final_state": state,
        "tool_audit": audit,
        "final_response": final_response,
        "is_infra_error": _trace_is_infra_error(trace),
        "evidence_grader_version": None,
        "evidence_grader_id": None,
        "evidence_grader_code_sha256": None,
        "evidence_final_state_sha256": _canonical_sha256(redact_value(state)),
        "evidence_tool_audit_sha256": _canonical_sha256(redact_value(audit)),
        "evidence_recorded_at": None,
    }, []


def _assertion_map(grader_obj: Any) -> dict[str, bool | None]:
    if not isinstance(grader_obj, dict):
        return {}
    assertions = grader_obj.get("assertions")
    if not isinstance(assertions, list):
        return {}
    mapping: dict[str, bool | None] = {}
    for item in assertions:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            val = item.get("passed")
            mapping[item["name"]] = val if isinstance(val, bool) else None
    return mapping


def _compute_assertion_changes(old_grader: Any, new_grader: dict[str, Any]) -> list[dict[str, Any]]:
    old_map = _assertion_map(old_grader)
    new_map = _assertion_map(new_grader)
    changes: list[dict[str, Any]] = []
    for name in sorted(set(old_map) | set(new_map)):
        before = old_map.get(name)
        after = new_map.get(name)
        if before != after:
            changes.append({"name": name, "before": before, "after": after})
    return changes


def _version_key_for_trace(trace: Trace, meta: dict[str, Any] | None) -> str:
    prov = trace.metadata.get("provenance")
    if isinstance(prov, dict) and isinstance(prov.get("version_key"), str) and prov["version_key"]:
        return prov["version_key"]
    if isinstance(meta, dict):
        cfg = meta.get("config")
        if isinstance(cfg, dict):
            if trace.agent_version == cfg.get("baseline_version"):
                return "baseline"
            if trace.agent_version == cfg.get("candidate_version"):
                return "candidate"
    return trace.agent_version


def _initial_history_entry(trace: Trace, meta: dict[str, Any] | None) -> dict[str, Any]:
    prov = trace.metadata.get("provenance") if isinstance(trace.metadata.get("provenance"), dict) else {}
    orig_grader = trace.metadata.get("grader")
    recorded_at = None
    if isinstance(meta, dict) and isinstance(meta.get("updated_at"), str):
        recorded_at = meta.get("updated_at")
    return {
        "entry_index": 0,
        "kind": "initial",
        "recorded_at": recorded_at,
        "passed": trace.passed,
        "grader_version": prov.get("grader_version"),
        "grader_id": prov.get("grader_id"),
        "grader_code_sha256": prov.get("grader_code_sha256"),
        "evidence_source": (
            EVIDENCE_SOURCE_INDEPENDENT
            if trace.metadata.get("evidence_path")
            else "original_run_unarchived"
        ),
        "grader": copy.deepcopy(orig_grader) if isinstance(orig_grader, dict) else orig_grader,
    }


def _regrade_is_unchanged(
    existing_history: list[Any],
    *,
    grader_info: dict[str, str],
    evidence_source: str,
    new_passed: bool,
    new_grader: dict[str, Any],
) -> bool:
    if not existing_history:
        return False
    latest = existing_history[-1]
    if not isinstance(latest, dict) or latest.get("kind") != "regrade":
        return False
    return (
        latest.get("grader_version") == grader_info["grader_version"]
        and latest.get("grader_code_sha256") == grader_info["grader_code_sha256"]
        and latest.get("evidence_source") == evidence_source
        and latest.get("passed") == new_passed
        and _canonical_json(latest.get("grader")) == _canonical_json(new_grader)
    )


def regrade_trace(
    trace: Trace,
    *,
    experiment_dir: Path,
    suite: Any,
    experiment_meta: dict[str, Any] | None = None,
    force: bool = False,
    regraded_at: str | None = None,
) -> dict[str, Any]:
    """Regrade one Trace in memory and return plan/result without mutating disk."""
    timestamp = regraded_at or _utc_now()
    version_key = _version_key_for_trace(trace, experiment_meta)
    base_info: dict[str, Any] = {
        "trace_id": trace.trace_id,
        "task_id": trace.task_id,
        "version_key": version_key,
        "agent_version": trace.agent_version,
        "trial_index": trace.trial_index,
        "previous_passed": trace.passed,
    }

    if trace.task_id not in suite.TASKS_BY_ID:
        return {
            **base_info,
            "status": "ungradable",
            "evidence_source": None,
            "ungradable_reasons": [f"Unknown task_id={trace.task_id!r}"],
        }
    task = suite.TASKS_BY_ID[trace.task_id]
    grader_info = _task_grader_info(suite, task)

    ev_path, ev_path_errors = _resolve_evidence_path(experiment_dir, trace)
    if ev_path_errors:
        return {
            **base_info,
            "status": "ungradable",
            "evidence_source": None,
            "ungradable_reasons": ev_path_errors,
        }

    if ev_path is not None:
        evidence, ev_errors = _load_independent_evidence(ev_path, trace, task)
    else:
        evidence, ev_errors = reconstruct_evidence_from_trace(trace, task)

    if ev_errors or evidence is None:
        return {
            **base_info,
            "status": "ungradable",
            "evidence_source": (
                EVIDENCE_SOURCE_INDEPENDENT if ev_path is not None else EVIDENCE_SOURCE_RECONSTRUCTED
            ),
            "ungradable_reasons": ev_errors or ["Unable to obtain evidence"],
        }

    raw_grader = task.grader(
        evidence["final_state"],
        evidence["tool_audit"],
        evidence["final_response"],
    )
    sanitized_grader = redact_value(_strip_reasoning(raw_grader))
    is_infra_error = bool(evidence["is_infra_error"])
    if is_infra_error:
        new_passed = False
        sanitized_grader["passed"] = False
    else:
        new_passed = bool(sanitized_grader["passed"])

    sanitized_grader["grader_version"] = grader_info["grader_version"]
    sanitized_grader["grader_revision"] = grader_info["grader_revision"]
    sanitized_grader["grader_source"] = grader_info["grader_source"]
    sanitized_grader["grader_id"] = grader_info["grader_id"]
    sanitized_grader["grader_code_sha256"] = grader_info["grader_code_sha256"]
    sanitized_grader["evidence_source"] = evidence["evidence_source"]

    orig_history_raw = trace.metadata.get("grading_history")
    if isinstance(orig_history_raw, list) and orig_history_raw:
        history = copy.deepcopy(orig_history_raw)
    else:
        history = [_initial_history_entry(trace, experiment_meta)]

    unchanged = (not force) and _regrade_is_unchanged(
        history,
        grader_info=grader_info,
        evidence_source=evidence["evidence_source"],
        new_passed=new_passed,
        new_grader=sanitized_grader,
    )

    assertion_changes = _compute_assertion_changes(trace.metadata.get("grader"), sanitized_grader)
    changed = (trace.passed != new_passed) or bool(assertion_changes)
    prov = copy.deepcopy(trace.metadata.get("provenance")) if isinstance(trace.metadata.get("provenance"), dict) else {}
    previous_grader_version = prov.get("grader_version")

    summary: dict[str, Any] = {
        **base_info,
        "status": "unchanged" if unchanged else "graded",
        "evidence_source": evidence["evidence_source"],
        "is_infra_error": is_infra_error,
        "new_passed": new_passed,
        "changed": changed,
        "previous_grader_version": previous_grader_version,
        "grader_version": grader_info["grader_version"],
        "grader_revision": grader_info["grader_revision"],
        "grader_source": grader_info["grader_source"],
        "grader_id": grader_info["grader_id"],
        "grader_code_sha256": grader_info["grader_code_sha256"],
        "assertion_changes": assertion_changes,
        "annotations": sanitized_grader.get("annotations", {}),
        "audit_entry_count": len(evidence["tool_audit"]),
    }

    if unchanged:
        return {**summary, "updated_trace": None, "revision_record": None}

    initial_entry = history[0]
    history_entry: dict[str, Any] = {
        "entry_index": len(history),
        "kind": "regrade",
        "regraded_at": timestamp,
        "passed": new_passed,
        "previous_passed": trace.passed,
        "changed": changed,
        "previous_grader_version": previous_grader_version,
        "grader_version": grader_info["grader_version"],
        "grader_revision": grader_info["grader_revision"],
        "grader_source": grader_info["grader_source"],
        "grader_id": grader_info["grader_id"],
        "grader_code_sha256": grader_info["grader_code_sha256"],
        "evidence_source": evidence["evidence_source"],
        "evidence_audit_count": len(evidence["tool_audit"]),
        "is_infra_error": is_infra_error,
        "state_sha256": evidence["evidence_final_state_sha256"],
        "audit_sha256": evidence["evidence_tool_audit_sha256"],
        "assertion_changes": assertion_changes,
        "grader": copy.deepcopy(sanitized_grader),
    }
    history.append(history_entry)

    # Preserve initial grader provenance keys without erasing them on subsequent regrades.
    if "initial_grader_version" not in prov:
        prov["initial_grader_version"] = initial_entry.get("grader_version")
    if "initial_grader_id" not in prov:
        prov["initial_grader_id"] = initial_entry.get("grader_id")
    if "initial_grader_code_sha256" not in prov:
        prov["initial_grader_code_sha256"] = initial_entry.get("grader_code_sha256")
    prov["grader_version"] = grader_info["grader_version"]
    prov["grader_revision"] = grader_info["grader_revision"]
    prov["grader_source"] = grader_info["grader_source"]
    prov["grader_id"] = grader_info["grader_id"]
    prov["grader_code_sha256"] = grader_info["grader_code_sha256"]
    prov["evidence_source"] = evidence["evidence_source"]

    new_metadata = copy.deepcopy(trace.metadata)
    new_metadata["grader"] = sanitized_grader
    new_metadata["provenance"] = prov
    new_metadata["grading_history"] = history
    new_metadata["grading"] = {
        "effective_passed": new_passed,
        "grader_version": grader_info["grader_version"],
        "grader_revision": grader_info["grader_revision"],
        "grader_source": grader_info["grader_source"],
        "grader_id": grader_info["grader_id"],
        "grader_code_sha256": grader_info["grader_code_sha256"],
        "evidence_source": evidence["evidence_source"],
        "regraded_at": timestamp,
        "initial_passed": initial_entry.get("passed"),
        "initial_grader_version": initial_entry.get("grader_version"),
        "revision_count": len(history),
    }

    # Preserve trajectory/raw/trace/session/env/final_state verbatim.
    updated_dict = trace.to_dict()
    updated_dict["passed"] = new_passed
    updated_dict["metadata"] = new_metadata
    updated_trace = Trace.from_dict(updated_dict)

    experiment_id = trace.metadata.get("experiment_id") or (
        experiment_meta.get("id") if isinstance(experiment_meta, dict) else experiment_dir.name
    )
    revision_record: dict[str, Any] = {
        "experiment_id": experiment_id,
        "trace_id": trace.trace_id,
        "session_id": trace.session_id,
        "task_id": trace.task_id,
        "version_key": version_key,
        "agent_version": trace.agent_version,
        "trial_index": trace.trial_index,
        "entry_index": history_entry["entry_index"],
        "regraded_at": timestamp,
        "initial_passed": initial_entry.get("passed"),
        "previous_passed": trace.passed,
        "passed": new_passed,
        "changed": changed,
        "previous_grader_version": previous_grader_version,
        "grader_version": grader_info["grader_version"],
        "grader_revision": grader_info["grader_revision"],
        "grader_source": grader_info["grader_source"],
        "grader_id": grader_info["grader_id"],
        "grader_code_sha256": grader_info["grader_code_sha256"],
        "evidence_source": evidence["evidence_source"],
        "evidence_audit_count": len(evidence["tool_audit"]),
        "is_infra_error": is_infra_error,
        "state_sha256": evidence["evidence_final_state_sha256"],
        "audit_sha256": evidence["evidence_tool_audit_sha256"],
        "assertion_changes": assertion_changes,
        "annotations": sanitized_grader.get("annotations", {}),
    }

    return {
        **summary,
        "updated_trace": updated_trace.to_dict(),
        "revision_record": revision_record,
    }


def _updated_experiment_meta(
    meta: dict[str, Any],
    *,
    suite: Any,
    results: list[dict[str, Any]],
    regraded_at: str,
) -> dict[str, Any]:
    updated = copy.deepcopy(meta)
    config = updated.setdefault("config", {})
    if not isinstance(config, dict):
        config = {}
        updated["config"] = config

    existing_history = updated.get("grading_history")
    history: list[dict[str, Any]] = copy.deepcopy(existing_history) if isinstance(existing_history, list) else []
    if not history:
        history.append(
            {
                "entry_index": 0,
                "kind": "initial",
                "recorded_at": meta.get("updated_at"),
                "pass_count": meta.get("pass_count"),
                "grader_version": config.get("grader_version"),
                "grader_code_sha256": config.get("grader_code_sha256"),
            }
        )

    pass_count = sum(1 for r in results if r.get("new_passed") is True)
    grader_version = str(getattr(suite, "GRADER_VERSION", "unknown"))
    grader_revision = str(getattr(suite, "GRADER_REVISION", grader_version))
    grader_source = str(getattr(suite, "GRADER_SOURCE", getattr(suite, "__file__", "unknown")))
    grader_sha = _suite_grader_code_sha256(suite)
    grader_ids = {
        str(r["task_id"]): str(r["grader_id"])
        for r in results
        if r.get("task_id") and r.get("grader_id")
    }
    evidence_sources = sorted({str(r["evidence_source"]) for r in results if r.get("evidence_source")})

    config["grader_version"] = grader_version
    config["grader_revision"] = grader_revision
    config["grader_source"] = grader_source
    config["grader_code_sha256"] = grader_sha
    config["grader_ids"] = grader_ids

    history.append(
        {
            "entry_index": len(history),
            "kind": "regrade",
            "regraded_at": regraded_at,
            "previous_pass_count": meta.get("pass_count"),
            "pass_count": pass_count,
            "run_count": len(results),
            "changed_count": sum(1 for r in results if r.get("changed")),
            "grader_version": grader_version,
            "grader_revision": grader_revision,
            "grader_source": grader_source,
            "grader_code_sha256": grader_sha,
            "evidence_sources": evidence_sources,
        }
    )

    updated["pass_count"] = pass_count
    updated["updated_at"] = regraded_at
    updated["grading_history"] = history
    updated["grading"] = {
        "grader_version": grader_version,
        "grader_revision": grader_revision,
        "grader_source": grader_source,
        "grader_code_sha256": grader_sha,
        "evidence_sources": evidence_sources,
        "regraded_at": regraded_at,
        "initial_pass_count": history[0].get("pass_count"),
        "revision_count": len(history),
    }
    return updated


def regrade_experiment(
    experiment_dir: str | Path,
    *,
    write: bool = False,
    force: bool = False,
    tasks_file: str | Path | None = None,
    revisions_log: str | Path | None = None,
) -> dict[str, Any]:
    """Regrade all traces in an experiment directory.

    When ``write=False`` (default), performs a strictly read-only dry-run with
    zero writes and does not create or remove ``.live_runner.lock``.
    When ``write=True``, acquires ``live_runner.ExperimentLock``
    (``O_CREAT | O_EXCL``) before reading metadata or runs and holds it through
    the final write batch, refusing to proceed if a preexisting/stale lock
    exists or if any trace is ``ungradable``. Changed run, revisions-log, and
    metadata payloads are staged to sibling temp files before any destination
    is mutated; each destination uses per-file atomic ``os.replace`` with
    recoverable rollback to exact original bytes (and removal of a previously
    absent revisions log) on failure. This does not provide multi-file crash
    atomicity across power loss or unrecoverable process termination.
    """
    exp_path = Path(experiment_dir)
    if not exp_path.is_dir():
        raise RegradeError(f"Experiment directory does not exist: {exp_path}")
    runs_dir = exp_path / "runs"
    if not runs_dir.is_dir():
        raise RegradeError(f"Missing runs/ directory in {exp_path}")

    lock: ExperimentLock | None = None
    if write:
        lock_experiment_id = exp_path.resolve().name or exp_path.name
        lock = ExperimentLock(exp_path, lock_experiment_id)
        try:
            lock.acquire()
        except ExperimentLockError as exc:
            raise RegradeError(str(exc)) from exc
        lock_present = False
    else:
        lock_present = (exp_path / LOCK_FILENAME).exists()

    try:
        meta_path = exp_path / "experiment.meta.json"
        experiment_meta: dict[str, Any] | None = None
        if meta_path.is_file():
            loaded_meta = read_json(meta_path)
            if not isinstance(loaded_meta, dict):
                raise RegradeError(f"experiment.meta.json must contain a JSON object: {meta_path}")
            experiment_meta = loaded_meta

        run_files = sorted(
            p for p in runs_dir.iterdir()
            if p.is_file() and p.suffix == ".json" and not p.name.startswith(".")
        )
        if not run_files:
            return {
                "status": "no_traces",
                "experiment_dir": str(exp_path),
                "write": write,
                "run_count": 0,
                "runs": [],
            }

        suite = load_task_suite(tasks_file)
        regraded_at = _utc_now()
        loaded_pairs: list[tuple[Path, dict[str, Any]]] = []

        for run_file in run_files:
            raw_trace = read_json(run_file)
            if not isinstance(raw_trace, dict):
                raise RegradeError(f"Run file must contain a JSON object: {run_file}")
            trace = Trace.from_dict(raw_trace)
            result = regrade_trace(
                trace,
                experiment_dir=exp_path,
                suite=suite,
                experiment_meta=experiment_meta,
                force=force,
                regraded_at=regraded_at,
            )
            loaded_pairs.append((run_file, result))

        ungradable_count = sum(1 for _, r in loaded_pairs if r["status"] == "ungradable")
        graded_count = sum(1 for _, r in loaded_pairs if r["status"] == "graded")
        unchanged_count = sum(1 for _, r in loaded_pairs if r["status"] == "unchanged")
        changed_count = sum(1 for _, r in loaded_pairs if r.get("changed"))
        flipped_to_pass = sum(
            1 for _, r in loaded_pairs if r.get("previous_passed") is False and r.get("new_passed") is True
        )
        flipped_to_fail = sum(
            1 for _, r in loaded_pairs if r.get("previous_passed") is True and r.get("new_passed") is False
        )

        revisions_path = Path(revisions_log) if revisions_log else (exp_path / DEFAULT_REVISIONS_LOG)
        wrote_files = False
        if write and ungradable_count == 0 and graded_count > 0:
            json_writes: list[tuple[Path, Any]] = []
            revision_records: list[dict[str, Any]] = []
            for run_file, result in loaded_pairs:
                if result["status"] == "graded" and result.get("updated_trace") is not None:
                    json_writes.append((run_file, result["updated_trace"]))
                    if result.get("revision_record") is not None:
                        revision_records.append(result["revision_record"])
            meta_write: tuple[Path, Any] | None = None
            if experiment_meta is not None:
                new_meta = _updated_experiment_meta(
                    experiment_meta,
                    suite=suite,
                    results=[r for _, r in loaded_pairs],
                    regraded_at=regraded_at,
                )
                meta_write = (meta_path, new_meta)
            staged_plan = _prepare_staged_writes(
                json_writes,
                revisions_path=revisions_path if revision_records else None,
                revision_records=revision_records if revision_records else None,
                meta_write=meta_write,
                redact=True,
            )
            _commit_staged_writes(staged_plan)
            wrote_files = True
    finally:
        if lock is not None:
            lock.release()

    public_runs = [
        {k: v for k, v in r.items() if k not in ("updated_trace", "revision_record")}
        for _, r in loaded_pairs
    ]
    status = "ungradable" if ungradable_count > 0 else ("updated" if wrote_files else ("unchanged" if graded_count == 0 else "dry_run"))
    return {
        "status": status,
        "experiment_dir": str(exp_path),
        "write": write,
        "wrote_files": wrote_files,
        "lock_present": lock_present,
        "revisions_log": str(revisions_path),
        "grader_version": str(getattr(suite, "GRADER_VERSION", "unknown")),
        "grader_revision": str(getattr(suite, "GRADER_REVISION", "unknown")),
        "grader_source": str(getattr(suite, "GRADER_SOURCE", "unknown")),
        "grader_code_sha256": _suite_grader_code_sha256(suite),
        "run_count": len(loaded_pairs),
        "graded_count": graded_count,
        "unchanged_count": unchanged_count,
        "ungradable_count": ungradable_count,
        "changed_count": changed_count,
        "previous_pass_count": sum(1 for _, r in loaded_pairs if r.get("previous_passed") is True),
        "new_pass_count": sum(1 for _, r in loaded_pairs if r.get("new_passed") is True),
        "flipped_to_pass": flipped_to_pass,
        "flipped_to_fail": flipped_to_fail,
        "runs": public_runs,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m trace_attribution.regrade",
        description="Deterministically regrade saved traces offline without LLM calls or network access.",
    )
    parser.add_argument("--experiment-dir", required=True, help="Experiment directory containing runs/.")
    parser.add_argument(
        "--write",
        action="store_true",
        help="Persist regraded runs, append grading_history & grading-revisions.jsonl, and update experiment.meta.json (default is read-only dry-run).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Append a new revision even when effective grader version, code hash, and result are unchanged.",
    )
    parser.add_argument(
        "--tasks-file",
        help="Optional override path to tasks.py (defaults to examples/live_harness/tasks.py).",
    )
    parser.add_argument(
        "--revisions-log",
        help=f"Optional path for append-only JSONL revisions log (defaults to <experiment-dir>/{DEFAULT_REVISIONS_LOG}).",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON summary.")
    return parser


def _print_text_report(report: dict[str, Any]) -> None:
    print(f"status: {report['status']} (write={report['write']}, wrote_files={report.get('wrote_files', False)})")
    print(f"experiment_dir: {report['experiment_dir']}")
    if report.get("grader_version"):
        print(
            f"grader: {report['grader_version']} (revision={report['grader_revision']}, "
            f"source={report['grader_source']}, sha256={report['grader_code_sha256']})"
        )
    print(
        f"counts: total={report['run_count']}, graded={report.get('graded_count', 0)}, "
        f"unchanged={report.get('unchanged_count', 0)}, ungradable={report.get('ungradable_count', 0)}, "
        f"pass={report.get('previous_pass_count', 0)}->{report.get('new_pass_count', 0)}"
    )
    for row in report.get("runs", []):
        if row["status"] == "ungradable":
            print(f"  - [UNGRADABLE] {row['trace_id']}: {'; '.join(row.get('ungradable_reasons', []))}")
            continue
        diffs = ", ".join(f"{c['name']}:{c['before']}->{c['after']}" for c in row.get("assertion_changes", [])) or "none"
        ann = row.get("annotations") or {}
        pref_info = ""
        if "preferred_outcome_matched" in ann:
            pref_info = f" | preferred_tag={ann.get('preferred_outcome_tag')}:{ann.get('preferred_outcome_matched')}"
        print(
            f"  - [{row['status'].upper()}] {row['trace_id']} ({row['version_key']}): "
            f"{row['previous_passed']}->{row['new_passed']} | source={row['evidence_source']} | "
            f"diffs={diffs}{pref_info}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = regrade_experiment(
            args.experiment_dir,
            write=args.write,
            force=args.force,
            tasks_file=args.tasks_file,
            revisions_log=args.revisions_log,
        )
    except (RegradeError, OSError, ValueError) as exc:
        err = {"status": "error", "error": redact_text(str(exc))}
        if args.json:
            print(json.dumps(err, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"error: {err['error']}", file=sys.stderr)
        return 1

    safe_report = redact_value(report)
    if args.json:
        print(json.dumps(safe_report, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        _print_text_report(safe_report)

    if safe_report.get("status") in ("ungradable", "no_traces"):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
