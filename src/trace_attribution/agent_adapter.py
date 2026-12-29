"""Offline adapter converting coding agent traces into canonical Trace JSON.

Supported sources:
- codex: Codex CLI ``--json`` / ``--output-format json`` JSONL event streams,
  single JSON objects (event or ``{"events": [...]}`` wrapper), and JSON arrays.
- langfuse: Claude Code / agent traces exported from Langfuse, delegated
  directly to :mod:`trace_attribution.langfuse_adapter` without duplicating
  Langfuse parsing logic.
- auto: Detect Langfuse exports first, then Codex JSON/JSONL event inputs.

This module uses stdlib only, performs no network calls, reads no credentials,
strips private reasoning fields, redacts secrets/PII, and never infers task
success (``Trace.passed``) from agent messages, exit codes, or turn status.
"""

from __future__ import annotations

import hashlib
import json
import re
from codecs import BOM_UTF8
from pathlib import Path
from typing import Any

from .experiments import strip_private_reasoning
from .io import redact_text, redact_value
from .langfuse_adapter import convert_langfuse_export, load_langfuse_trace
from .schema import Event, Trace

SUPPORTED_AGENT_SOURCES: tuple[str, ...] = ("codex", "langfuse", "auto")

_SAFE_TRACE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_EVENT_TYPE_RE = re.compile(r"[^a-z0-9._-]+")

_CODEX_ITEM_WRAPPERS: frozenset[str] = frozenset({"item.started", "item.updated", "item.completed"})
_CODEX_TURN_START_TYPES: frozenset[str] = frozenset({"turn.started", "turn.start", "turn/start", "task_started"})
_CODEX_TURN_END_TYPES: frozenset[str] = frozenset({"turn.completed", "turn.end", "turn/end", "task_complete"})
_CODEX_TURN_FAIL_TYPES: frozenset[str] = frozenset({"turn.failed", "task_failed"})
_CODEX_STEP_START_TYPES: frozenset[str] = frozenset({"step.started", "step.start", "step/start", "step_started"})
_CODEX_STEP_END_TYPES: frozenset[str] = frozenset({"step.completed", "step.end", "step/end", "step_completed"})
_CODEX_STEP_FAIL_TYPES: frozenset[str] = frozenset({"step.failed", "step_failed"})
_CODEX_USER_TYPES: frozenset[str] = frozenset({"user.message", "user_message", "user/message", "input_item.user_message"})
_CODEX_ASSISTANT_TYPES: frozenset[str] = frozenset(
    {
        "agent.message",
        "agent_message",
        "assistant.message",
        "assistant_message",
        "assistant/message",
        "model.message",
        "model.generation",
        "message",
    }
)
_CODEX_COMMAND_TYPES: frozenset[str] = frozenset(
    {
        "command_execution",
        "command.execution",
        "shell_command",
        "exec_command",
        "exec_command_begin",
        "exec_command_end",
        "local_shell_call",
    }
)
_CODEX_FILE_CHANGE_TYPES: frozenset[str] = frozenset(
    {"file_change", "file.change", "patch_apply", "patch_apply_begin", "patch_apply_end"}
)
_CODEX_TOOL_CALL_TYPES: frozenset[str] = frozenset(
    {"mcp_tool_call", "mcp.tool.call", "tool_call", "tool.call", "tool/call", "function_call", "custom_tool_call"}
)
_CODEX_TOOL_RESULT_TYPES: frozenset[str] = frozenset(
    {
        "mcp_tool_result",
        "mcp.tool.result",
        "tool_result",
        "tool.result",
        "tool/result",
        "function_call_output",
        "custom_tool_call_output",
    }
)
_CODEX_REASONING_TYPES: frozenset[str] = frozenset(
    {"reasoning", "agent_reasoning", "thinking", "thought", "redacted_thinking"}
)
_CODEX_ERROR_TYPES: frozenset[str] = frozenset({"error", "agent.error", "runtime.error"})
_CODEX_SESSION_TYPES: frozenset[str] = frozenset(
    {"thread.started", "session.started", "session.start", "session_meta"}
)
_CODEX_HINT_KEYS: frozenset[str] = frozenset(
    {"type", "event", "item", "msg", "role", "thread_id", "session_id", "events"}
)
_ERROR_STATUSES: frozenset[str] = frozenset({"failed", "error", "cancelled", "canceled"})
_TIMEOUT_STATUSES: frozenset[str] = frozenset({"timeout", "timed_out"})


def _non_empty_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _parse_json_maybe(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not ((stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]"))):
        return value
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return value


def _extract_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                block_type = str(item.get("type") or "").strip().lower()
                if block_type in _CODEX_REASONING_TYPES:
                    continue
                for key in ("text", "input_text", "output_text", "content"):
                    if key in item and item[key] is not None:
                        piece = _extract_text(item[key])
                        if piece:
                            parts.append(piece)
                            break
        return "\n".join(parts)
    if isinstance(value, dict):
        for key in ("text", "input_text", "output_text", "content", "message"):
            if key in value and value[key] is not None:
                piece = _extract_text(value[key])
                if piece:
                    return piece
    return ""


def _extract_usage(raw: Any) -> dict[str, int]:
    if not isinstance(raw, dict):
        return {}
    usage: dict[str, int] = {}
    for key, val in raw.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            usage[str(key)] = int(val)
    return usage


def _extract_timestamp(record: dict[str, Any], inner: dict[str, Any] | None = None) -> str | None:
    for src in (inner, record):
        if not isinstance(src, dict):
            continue
        for key in ("timestamp", "ts", "time", "created_at", "started_at"):
            val = src.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return str(val)
    return None


def _extract_error_info(obj: dict[str, Any]) -> tuple[Any, str | None]:
    raw_err = obj.get("error")
    if isinstance(raw_err, dict):
        msg = _non_empty_str(raw_err.get("message")) or _non_empty_str(raw_err.get("detail"))
        code = _non_empty_str(raw_err.get("code")) or _non_empty_str(raw_err.get("error_code"))
        if code and msg:
            return raw_err, f"{code}: {msg}"
        return raw_err, msg or code or json.dumps(raw_err, ensure_ascii=False)
    if isinstance(raw_err, str) and raw_err.strip():
        return raw_err, raw_err.strip()
    msg = _non_empty_str(obj.get("message"))
    if msg:
        return msg, msg
    return None, None


def _sanitize_trace_id(raw: str) -> str:
    cleaned = _SAFE_TRACE_ID_RE.sub("-", raw.strip()).strip(".-_")
    if not cleaned:
        return ""
    if not cleaned[0].isalnum():
        cleaned = f"t-{cleaned}"
    return cleaned[:128]


def _sanitize_agent_event_type(raw_type: str) -> str:
    lower = raw_type.strip().lower().replace("/", ".")
    if lower.startswith("agent."):
        suffix = _SAFE_EVENT_TYPE_RE.sub(".", lower[len("agent.") :]).strip(".")
    else:
        suffix = _SAFE_EVENT_TYPE_RE.sub(".", lower).strip(".")
    suffix = re.sub(r"\.{2,}", ".", suffix)
    return f"agent.{suffix or 'unknown'}"


def _is_langfuse_export(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    if isinstance(data.get("observations"), list) and isinstance(data.get("trace"), dict):
        return True
    if isinstance(data.get("data"), list) and isinstance(data.get("meta"), dict):
        return True
    return False


def _looks_like_codex_object(data: dict[str, Any], *, suffix: str = "") -> bool:
    if suffix.lower() in (".jsonl", ".ndjson"):
        return True
    return any(key in data for key in _CODEX_HINT_KEYS)


def _read_utf8_text(path: str | Path) -> tuple[Path, str]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Not a regular file: {file_path}")
    raw = file_path.read_bytes().removeprefix(BOM_UTF8)
    try:
        return file_path, raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in {file_path}: {exc}") from exc


def _parse_jsonl_text(text: str, file_path: Path) -> list[Any]:
    records: list[Any] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if lineno == 1:
            line = line.removeprefix("\ufeff")
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL in {file_path} at line {lineno}: {exc}") from exc
    if not records:
        raise ValueError(f"No JSONL events found in {file_path}")
    return records


def _unwrap_codex_object(data: dict[str, Any], *, default_format: str) -> tuple[list[Any], str, dict[str, Any] | None]:
    events_field = data.get("events")
    if isinstance(events_field, list):
        wrapper_meta = {k: v for k, v in data.items() if k != "events"}
        return events_field, "json_object", wrapper_meta
    return [data], default_format, None


def _parse_codex_text(text: str, file_path: Path) -> tuple[list[Any], str, dict[str, Any] | None]:
    stripped = text.strip()
    if not stripped:
        raise ValueError(f"Input file is empty: {file_path}")
    suffix_is_jsonl = file_path.suffix.lower() in (".jsonl", ".ndjson")
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return _parse_jsonl_text(text, file_path), "jsonl", None

    if isinstance(parsed, list):
        if not parsed:
            raise ValueError(f"Codex JSON array contains no events: {file_path}")
        return parsed, "json_array", None
    if isinstance(parsed, dict):
        return _unwrap_codex_object(parsed, default_format="jsonl" if suffix_is_jsonl else "json_object")
    raise ValueError(f"Unsupported Codex input JSON type {type(parsed).__name__} in {file_path}")


def detect_agent_source(path: str | Path) -> str:
    """Detect whether a local file is a ``langfuse`` export or a ``codex`` event input."""
    file_path, text = _read_utf8_text(path)
    stripped = text.strip()
    if not stripped:
        raise ValueError(f"Input file is empty: {file_path}")
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        _parse_jsonl_text(text, file_path)
        return "codex"

    if isinstance(parsed, dict):
        if _is_langfuse_export(parsed):
            return "langfuse"
        if _looks_like_codex_object(parsed, suffix=file_path.suffix):
            return "codex"
        raise ValueError(
            f"Cannot auto-detect trace source for {file_path}: expected Langfuse UI/v2 JSON "
            "or Codex event JSON/JSONL. Pass --source codex or --source langfuse explicitly."
        )
    if isinstance(parsed, list):
        return "codex"
    raise ValueError(f"Cannot auto-detect trace source for {file_path}: top-level {type(parsed).__name__}")


def _derive_codex_agent_version(
    *,
    explicit_version: str | None,
    wrapper_meta: dict[str, Any] | None,
    records: list[dict[str, Any]],
) -> str:
    if explicit_version is not None:
        stripped = explicit_version.strip()
        if not stripped:
            raise ValueError("agent_version override must be a non-empty string")
        return stripped
    version_keys = ("agent_version", "cli_version", "codex_version", "version", "release")
    sources: list[dict[str, Any]] = []
    if wrapper_meta:
        sources.append(wrapper_meta)
    for rec in records:
        sources.append(rec)
        payload = rec.get("payload")
        if isinstance(payload, dict):
            sources.append(payload)
    for src in sources:
        for key in version_keys:
            val = _non_empty_str(src.get(key))
            if val is not None:
                return val.strip()
    return "codex@unknown"


def _extract_file_change_paths(changes: Any) -> list[str]:
    paths: list[str] = []
    if isinstance(changes, list):
        for entry in changes:
            if isinstance(entry, dict):
                path = _non_empty_str(entry.get("path")) or _non_empty_str(entry.get("file"))
                if path and path not in paths:
                    paths.append(path)
            elif isinstance(entry, str) and entry.strip() and entry not in paths:
                paths.append(entry)
    elif isinstance(changes, dict):
        for key in changes.keys():
            if isinstance(key, str) and key.strip() and key not in paths:
                paths.append(key)
    return paths


def _command_outcome(status: str | None, exit_code: Any) -> str:
    lower = (status or "").strip().lower()
    if lower in _TIMEOUT_STATUSES:
        return "timeout"
    if lower in _ERROR_STATUSES:
        return "error"
    if isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0:
        return "error"
    return "ok"


def _status_outcome(status: str | None, err: Any = None) -> str:
    lower = (status or "").strip().lower()
    if lower in _TIMEOUT_STATUSES:
        return "timeout"
    if lower in _ERROR_STATUSES or err not in (None, "", {}, []):
        return "error"
    return "ok"


def convert_codex_events(
    records: list[Any],
    *,
    task_id: str,
    agent_version: str | None = None,
    passed: bool | None = None,
    trial_index: int = 0,
    input_format: str = "jsonl",
    wrapper_meta: dict[str, Any] | None = None,
    redact: bool = True,
) -> Trace:
    """Convert parsed Codex CLI JSON/JSONL event records into a normalized Trace."""
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id must be a non-empty string")
    if passed is not None and not isinstance(passed, bool):
        raise ValueError("passed must be a bool or None")
    if isinstance(trial_index, bool) or not isinstance(trial_index, int):
        raise ValueError("trial_index must be an int")
    if not isinstance(records, list) or not records:
        raise ValueError("Codex events input must be a non-empty list of JSON objects")

    validated_records: list[dict[str, Any]] = []
    for idx, item in enumerate(records):
        if not isinstance(item, dict):
            raise ValueError(f"Codex event at index {idx} must be a JSON object")
        validated_records.append(item)

    clean_task_id = task_id.strip()
    clean_wrapper = dict(wrapper_meta) if isinstance(wrapper_meta, dict) else {}
    resolved_version = _derive_codex_agent_version(
        explicit_version=agent_version,
        wrapper_meta=clean_wrapper,
        records=validated_records,
    )

    session_id: str | None = (
        _non_empty_str(clean_wrapper.get("thread_id"))
        or _non_empty_str(clean_wrapper.get("session_id"))
        or _non_empty_str(clean_wrapper.get("sessionId"))
    )
    model_hint: str | None = _non_empty_str(clean_wrapper.get("model"))
    sandbox_hint: str | None = _non_empty_str(clean_wrapper.get("sandbox"))
    cli_version_hint: str | None = _non_empty_str(clean_wrapper.get("cli_version"))

    events: list[Event] = []
    used_event_ids: set[str] = set()
    session_start_id: str | None = None
    active_turn_id: str | None = None
    active_step_id: str | None = None
    call_event_ids: dict[str, str] = {}
    command_event_ids: dict[str, str] = {}
    file_change_event_ids: dict[str, str] = {}
    last_assistant_text: str | None = None
    last_error_text: str | None = None
    turn_failed = False
    completed_after_error = False
    unknown_event_count = 0
    total_usage: dict[str, int] = {}

    def _next_event_id(preferred: str | None, *, fallback_prefix: str = "codex-evt") -> str:
        seq_num = len(events) + 1
        base = preferred.strip() if isinstance(preferred, str) and preferred.strip() else f"{fallback_prefix}-{seq_num}"
        candidate = base
        counter = 2
        while candidate in used_event_ids:
            candidate = f"{base}:{counter}"
            counter += 1
        used_event_ids.add(candidate)
        return candidate

    def _add_usage(usage: dict[str, int]) -> None:
        for key, value in usage.items():
            total_usage[key] = total_usage.get(key, 0) + value

    def _emit(
        event_type: str,
        source: str,
        payload: dict[str, Any],
        *,
        event_id: str | None = None,
        parent_event_id: str | None = None,
        outcome: str = "ok",
        usage: dict[str, int] | None = None,
        timestamp: str | None = None,
    ) -> str:
        seq_num = len(events) + 1
        eid = _next_event_id(event_id)
        clean_payload = strip_private_reasoning(payload)
        ev = Event(
            seq=seq_num,
            event_id=eid,
            parent_event_id=parent_event_id,
            type=event_type,
            source=source,
            payload=clean_payload,
            outcome=outcome,
            usage=dict(usage or {}),
            timestamp=timestamp,
        )
        events.append(ev)
        return eid

    for raw_rec in validated_records:
        raw_type_val = raw_rec.get("type") or raw_rec.get("event")
        raw_type = raw_type_val.strip() if isinstance(raw_type_val, str) and raw_type_val.strip() else ""
        lower_type = raw_type.lower()

        # Unwrap Codex rollout wrappers (response_item / event_msg) while preserving timestamp.
        outer_ts = _extract_timestamp(raw_rec)
        rec = raw_rec
        if lower_type in ("response_item", "event_msg") and isinstance(raw_rec.get("payload"), dict):
            inner_payload = raw_rec["payload"]
            inner_type = _non_empty_str(inner_payload.get("type"))
            if inner_type:
                rec = inner_payload
                raw_type = inner_type.strip()
                lower_type = raw_type.lower()
        elif lower_type == "event" and isinstance(raw_rec.get("msg"), dict):
            inner_msg = raw_rec["msg"]
            inner_type = _non_empty_str(inner_msg.get("type"))
            if inner_type:
                rec = inner_msg
                raw_type = inner_type.strip()
                lower_type = raw_type.lower()

        ts = _extract_timestamp(raw_rec, rec) or outer_ts
        explicit_parent = _non_empty_str(rec.get("parent_event_id")) or _non_empty_str(raw_rec.get("parent_event_id"))
        default_parent = explicit_parent or active_step_id or active_turn_id or session_start_id

        # Capture session/model metadata when present.
        for key in ("thread_id", "session_id", "sessionId"):
            tid = _non_empty_str(rec.get(key)) or _non_empty_str(raw_rec.get(key))
            if tid and session_id is None:
                session_id = tid
        if model_hint is None:
            model_hint = _non_empty_str(rec.get("model")) or _non_empty_str(raw_rec.get("model"))
        if sandbox_hint is None:
            sandbox_hint = _non_empty_str(rec.get("sandbox")) or _non_empty_str(raw_rec.get("sandbox"))
        if cli_version_hint is None:
            cli_version_hint = _non_empty_str(rec.get("cli_version")) or _non_empty_str(raw_rec.get("cli_version"))

        # Handle Codex exec --json item.* lifecycle envelopes.
        if lower_type in _CODEX_ITEM_WRAPPERS and isinstance(rec.get("item"), dict):
            item = rec["item"]
            item_type_raw = _non_empty_str(item.get("type")) or "unknown"
            item_type = item_type_raw.strip().lower()
            phase = lower_type.split(".", 1)[1]  # started | updated | completed
            item_id = _non_empty_str(item.get("id")) or _non_empty_str(rec.get("event_id"))
            status = _non_empty_str(item.get("status"))
            item_usage = _extract_usage(item.get("usage") or rec.get("usage"))

            if item_type in _CODEX_REASONING_TYPES:
                _emit(
                    "agent.reasoning",
                    "codex",
                    {
                        "codex_type": raw_type,
                        "item_type": item_type_raw,
                        "phase": phase,
                        "redacted": True,
                        "reason": "private_reasoning_stripped",
                    },
                    event_id=item_id if phase == "started" else (f"{item_id}:{phase}" if item_id else None),
                    parent_event_id=default_parent,
                    usage=item_usage,
                    timestamp=ts,
                )
                if item_usage:
                    _add_usage(item_usage)
                continue

            if item_type in _CODEX_USER_TYPES or (item_type == "message" and str(item.get("role", "")).lower() == "user"):
                text = _extract_text(item.get("text") if "text" in item else item.get("content"))
                payload: dict[str, Any] = {
                    "text": text,
                    "codex_type": raw_type,
                    "item_type": item_type_raw,
                    "phase": phase,
                }
                if status:
                    payload["status"] = status
                _emit(
                    "user.message",
                    "prompt",
                    payload,
                    event_id=item_id,
                    parent_event_id=default_parent,
                    usage=item_usage,
                    timestamp=ts,
                )
                continue

            if item_type in _CODEX_ASSISTANT_TYPES or (
                item_type == "message" and str(item.get("role", "")).lower() in ("", "assistant", "model")
            ):
                text = _extract_text(item.get("text") if "text" in item else item.get("content"))
                if text:
                    last_assistant_text = text
                payload = {
                    "text": text,
                    "codex_type": raw_type,
                    "item_type": item_type_raw,
                    "phase": phase,
                }
                item_model = _non_empty_str(item.get("model")) or model_hint
                if item_model:
                    payload["model"] = item_model
                if status:
                    payload["status"] = status
                _emit(
                    "assistant.message",
                    "prompt",
                    payload,
                    event_id=item_id if phase == "completed" else (f"{item_id}:{phase}" if item_id else None),
                    parent_event_id=default_parent,
                    usage=item_usage,
                    timestamp=ts,
                )
                if item_usage:
                    _add_usage(item_usage)
                continue

            if item_type in _CODEX_COMMAND_TYPES:
                command = item.get("command")
                if isinstance(command, list):
                    command_display: Any = " ".join(str(part) for part in command)
                else:
                    command_display = command
                output = item.get("aggregated_output")
                if output is None:
                    output = item.get("output")
                if output is None:
                    output = item.get("stdout")
                exit_code = item.get("exit_code")
                payload = {
                    "tool": "command_execution",
                    "codex_type": raw_type,
                    "item_type": item_type_raw,
                    "phase": phase,
                    "command": command_display,
                    "args": {"command": command_display},
                }
                if item_id:
                    payload["call_id"] = item_id
                if output is not None:
                    payload["output"] = output
                if item.get("stderr") is not None:
                    payload["stderr"] = item["stderr"]
                if exit_code is not None:
                    payload["exit_code"] = exit_code
                if status:
                    payload["status"] = status
                parent = explicit_parent or (
                    command_event_ids.get(item_id) if item_id and phase != "started" else None
                ) or default_parent
                ev_id = _emit(
                    "command.execution",
                    "action",
                    payload,
                    event_id=item_id if phase == "started" or not (item_id and item_id in command_event_ids) else f"{item_id}:{phase}",
                    parent_event_id=parent,
                    outcome=_command_outcome(status, exit_code) if phase == "completed" else "ok",
                    timestamp=ts,
                )
                if item_id and phase == "started":
                    command_event_ids[item_id] = ev_id
                continue

            if item_type in _CODEX_FILE_CHANGE_TYPES:
                changes = item.get("changes")
                if changes is None:
                    changes = item.get("files")
                paths = _extract_file_change_paths(changes)
                payload = {
                    "codex_type": raw_type,
                    "item_type": item_type_raw,
                    "phase": phase,
                    "changes": changes if changes is not None else [],
                }
                if paths:
                    payload["paths"] = paths
                if item.get("diff") is not None:
                    payload["diff"] = item["diff"]
                if item.get("patch") is not None:
                    payload["patch"] = item["patch"]
                if status:
                    payload["status"] = status
                parent = explicit_parent or (
                    file_change_event_ids.get(item_id) if item_id and phase != "started" else None
                ) or default_parent
                ev_id = _emit(
                    "file.change",
                    "action",
                    payload,
                    event_id=item_id if phase == "started" or not (item_id and item_id in file_change_event_ids) else f"{item_id}:{phase}",
                    parent_event_id=parent,
                    outcome=_status_outcome(status, item.get("error")),
                    timestamp=ts,
                )
                if item_id and phase == "started":
                    file_change_event_ids[item_id] = ev_id
                continue

            if item_type in _CODEX_TOOL_CALL_TYPES:
                tool_name = (
                    _non_empty_str(item.get("tool"))
                    or _non_empty_str(item.get("name"))
                    or item_type_raw
                )
                server = _non_empty_str(item.get("server")) or _non_empty_str(item.get("server_name"))
                args = _parse_json_maybe(item.get("arguments") if "arguments" in item else item.get("args"))
                if args is None and "input" in item:
                    args = _parse_json_maybe(item.get("input"))
                call_id = _non_empty_str(item.get("call_id")) or _non_empty_str(item.get("tool_call_id")) or item_id
                has_result_or_error = ("result" in item and item["result"] is not None) or (
                    "output" in item and item["output"] is not None
                ) or ("error" in item and item["error"] is not None)

                call_key = call_id or item_id
                if phase == "started" or not (call_key and call_key in call_event_ids):
                    call_payload: dict[str, Any] = {
                        "tool": tool_name,
                        "codex_type": raw_type,
                        "item_type": item_type_raw,
                        "phase": "started" if phase == "started" else phase,
                        "arguments": args if args is not None else {},
                    }
                    if server:
                        call_payload["server"] = server
                    if call_id:
                        call_payload["call_id"] = call_id
                    if status and phase != "completed":
                        call_payload["status"] = status
                    call_eid = _emit(
                        "tool.call",
                        "action",
                        call_payload,
                        event_id=call_key,
                        parent_event_id=default_parent,
                        outcome="ok" if not (phase == "completed" and not has_result_or_error and _status_outcome(status) != "ok") else _status_outcome(status),
                        timestamp=ts,
                    )
                    if call_key:
                        call_event_ids[call_key] = call_eid

                if phase == "completed" and (has_result_or_error or (call_key and call_key in call_event_ids and len(events) > 0 and events[-1].event_id != call_key) or status):
                    raw_err, err_msg = _extract_error_info(item) if item.get("error") is not None else (None, None)
                    result_val = item.get("result")
                    if result_val is None and "output" in item:
                        result_val = item.get("output")
                    res_payload: dict[str, Any] = {
                        "tool": tool_name,
                        "codex_type": raw_type,
                        "item_type": item_type_raw,
                        "phase": phase,
                    }
                    if server:
                        res_payload["server"] = server
                    if call_id:
                        res_payload["call_id"] = call_id
                    if result_val is not None:
                        res_payload["result"] = _parse_json_maybe(result_val)
                    if raw_err is not None:
                        res_payload["error"] = raw_err
                    if err_msg and not isinstance(raw_err, str):
                        res_payload["error_message"] = err_msg
                    if status:
                        res_payload["status"] = status
                    res_parent = explicit_parent or (call_event_ids.get(call_key) if call_key else None) or default_parent
                    if has_result_or_error or (call_key and call_key in call_event_ids and events[-1].type != "tool.call"):
                        _emit(
                            "tool.result",
                            "action",
                            res_payload,
                            event_id=f"{call_key}:result" if call_key else None,
                            parent_event_id=res_parent,
                            outcome=_status_outcome(status, raw_err),
                            timestamp=ts,
                        )
                    elif status and _status_outcome(status) != "ok":
                        _emit(
                            "tool.result",
                            "action",
                            res_payload,
                            event_id=f"{call_key}:result" if call_key else None,
                            parent_event_id=res_parent,
                            outcome=_status_outcome(status),
                            timestamp=ts,
                        )
                continue

            if item_type in _CODEX_TOOL_RESULT_TYPES:
                call_id = _non_empty_str(item.get("call_id")) or _non_empty_str(item.get("tool_call_id")) or item_id
                tool_name = _non_empty_str(item.get("tool")) or _non_empty_str(item.get("name"))
                raw_err, _ = _extract_error_info(item) if item.get("error") is not None else (None, None)
                result_val = item.get("result") if "result" in item else item.get("output")
                res_payload = {
                    "codex_type": raw_type,
                    "item_type": item_type_raw,
                    "phase": phase,
                    "result": _parse_json_maybe(result_val),
                }
                if tool_name:
                    res_payload["tool"] = tool_name
                if call_id:
                    res_payload["call_id"] = call_id
                if raw_err is not None:
                    res_payload["error"] = raw_err
                if status:
                    res_payload["status"] = status
                parent = explicit_parent or (call_event_ids.get(call_id) if call_id else None) or default_parent
                _emit(
                    "tool.result",
                    "action",
                    res_payload,
                    event_id=f"{item_id}:result" if item_id else None,
                    parent_event_id=parent,
                    outcome=_status_outcome(status, raw_err),
                    timestamp=ts,
                )
                continue

            if item_type in _CODEX_ERROR_TYPES:
                raw_err, err_msg = _extract_error_info(item)
                if err_msg:
                    last_error_text = err_msg
                payload = {
                    "codex_type": raw_type,
                    "item_type": item_type_raw,
                    "phase": phase,
                    "error": raw_err if raw_err is not None else err_msg,
                }
                for code_key in ("error_code", "code", "reason_code", "status_code", "http_status"):
                    if item.get(code_key) is not None:
                        payload[code_key] = item[code_key]
                _emit(
                    "agent.error",
                    "runtime",
                    payload,
                    event_id=item_id,
                    parent_event_id=default_parent,
                    outcome="error",
                    timestamp=ts,
                )
                continue

            # Unknown item type -> preserve under agent.* without dropping.
            unknown_event_count += 1
            _emit(
                _sanitize_agent_event_type(item_type_raw),
                "codex",
                {
                    "codex_type": raw_type,
                    "item_type": item_type_raw,
                    "phase": phase,
                    "raw": strip_private_reasoning(raw_rec),
                },
                event_id=item_id,
                parent_event_id=default_parent,
                outcome=_status_outcome(status, item.get("error")),
                usage=item_usage,
                timestamp=ts,
            )
            if item_usage:
                _add_usage(item_usage)
            continue

        # Top-level lifecycle / direct event objects.
        rec_id = _non_empty_str(rec.get("event_id")) or _non_empty_str(rec.get("id")) or _non_empty_str(raw_rec.get("event_id"))
        rec_usage = _extract_usage(rec.get("usage") or raw_rec.get("usage"))
        rec_status = _non_empty_str(rec.get("status"))

        if lower_type in _CODEX_SESSION_TYPES:
            sid = _non_empty_str(rec.get("thread_id")) or _non_empty_str(rec.get("session_id")) or _non_empty_str(rec.get("id"))
            if sid:
                session_id = sid
            payload = {"codex_type": raw_type}
            if sid:
                payload["session_id"] = sid
            if model_hint:
                payload["model"] = model_hint
            if cli_version_hint:
                payload["cli_version"] = cli_version_hint
            session_start_id = _emit(
                "session.start",
                "runtime",
                payload,
                event_id=rec_id,
                parent_event_id=explicit_parent,
                timestamp=ts,
            )
            continue

        if lower_type in _CODEX_TURN_START_TYPES:
            payload = {"codex_type": raw_type}
            for key in ("turn", "turn_id"):
                if rec.get(key) is not None:
                    payload[key] = rec[key]
            if session_id:
                payload["session_id"] = session_id
            active_turn_id = _emit(
                "turn.start",
                "runtime",
                payload,
                event_id=rec_id,
                parent_event_id=explicit_parent or session_start_id,
                timestamp=ts,
            )
            continue

        if lower_type in _CODEX_TURN_END_TYPES:
            completed_after_error = True
            turn_failed = False
            payload = {"codex_type": raw_type}
            for key in ("turn", "turn_id", "reason"):
                if rec.get(key) is not None:
                    payload[key] = rec[key]
            if rec_usage:
                payload["usage"] = rec_usage
                _add_usage(rec_usage)
            last_msg = _non_empty_str(rec.get("last_agent_message"))
            if last_msg:
                last_assistant_text = last_msg
                payload["last_agent_message"] = last_msg
            _emit(
                "turn.end",
                "runtime",
                payload,
                event_id=rec_id,
                parent_event_id=explicit_parent or active_turn_id or session_start_id,
                outcome="ok",
                usage=rec_usage,
                timestamp=ts,
            )
            active_step_id = None
            active_turn_id = None
            continue

        if lower_type in _CODEX_TURN_FAIL_TYPES:
            turn_failed = True
            completed_after_error = False
            raw_err, err_msg = _extract_error_info(rec)
            if err_msg:
                last_error_text = err_msg
            payload = {"codex_type": raw_type, "error": raw_err if raw_err is not None else err_msg}
            for key in ("turn", "turn_id", "error_code", "code", "reason_code", "status_code", "http_status"):
                if rec.get(key) is not None:
                    payload[key] = rec[key]
            if rec_usage:
                _add_usage(rec_usage)
            _emit(
                "turn.end",
                "runtime",
                payload,
                event_id=rec_id,
                parent_event_id=explicit_parent or active_turn_id or session_start_id,
                outcome="error",
                usage=rec_usage,
                timestamp=ts,
            )
            active_step_id = None
            active_turn_id = None
            continue

        if lower_type in _CODEX_STEP_START_TYPES:
            payload = {"codex_type": raw_type}
            for key in ("turn", "step", "step_id"):
                if rec.get(key) is not None:
                    payload[key] = rec[key]
            active_step_id = _emit(
                "step.start",
                "runtime",
                payload,
                event_id=rec_id,
                parent_event_id=explicit_parent or active_turn_id or session_start_id,
                timestamp=ts,
            )
            continue

        if lower_type in _CODEX_STEP_END_TYPES or lower_type in _CODEX_STEP_FAIL_TYPES:
            is_fail = lower_type in _CODEX_STEP_FAIL_TYPES
            payload = {"codex_type": raw_type}
            for key in ("turn", "step", "step_id", "reason"):
                if rec.get(key) is not None:
                    payload[key] = rec[key]
            if is_fail:
                raw_err, err_msg = _extract_error_info(rec)
                payload["error"] = raw_err if raw_err is not None else err_msg
                if err_msg:
                    last_error_text = err_msg
            if rec_usage:
                _add_usage(rec_usage)
            _emit(
                "step.end",
                "runtime",
                payload,
                event_id=rec_id,
                parent_event_id=explicit_parent or active_step_id or active_turn_id or session_start_id,
                outcome="error" if is_fail else "ok",
                usage=rec_usage,
                timestamp=ts,
            )
            active_step_id = None
            continue

        role = str(rec.get("role", "")).strip().lower()
        if lower_type in _CODEX_USER_TYPES or (role == "user" and lower_type in ("", "message")):
            text = _extract_text(rec.get("text") if "text" in rec else (rec.get("message") if "message" in rec else rec.get("content")))
            _emit(
                "user.message",
                "prompt",
                {"text": text, "codex_type": raw_type or "user.message"},
                event_id=rec_id,
                parent_event_id=default_parent,
                usage=rec_usage,
                timestamp=ts,
            )
            continue

        if lower_type in _CODEX_ASSISTANT_TYPES or (role in ("assistant", "model") and lower_type in ("", "message")):
            text = _extract_text(rec.get("text") if "text" in rec else (rec.get("message") if "message" in rec else rec.get("content")))
            if text:
                last_assistant_text = text
            payload = {"text": text, "codex_type": raw_type or "assistant.message"}
            msg_model = _non_empty_str(rec.get("model")) or model_hint
            if msg_model:
                payload["model"] = msg_model
            if rec_usage:
                _add_usage(rec_usage)
            _emit(
                "assistant.message",
                "prompt",
                payload,
                event_id=rec_id,
                parent_event_id=default_parent,
                usage=rec_usage,
                timestamp=ts,
            )
            continue

        if lower_type in _CODEX_COMMAND_TYPES:
            command = rec.get("command")
            if isinstance(command, list):
                command_display = " ".join(str(part) for part in command)
            else:
                command_display = command
            call_id = _non_empty_str(rec.get("call_id")) or _non_empty_str(rec.get("tool_call_id")) or rec_id
            output = rec.get("aggregated_output")
            if output is None:
                output = rec.get("output") if "output" in rec else rec.get("stdout")
            exit_code = rec.get("exit_code")
            payload = {
                "tool": "command_execution",
                "codex_type": raw_type,
                "command": command_display,
                "args": {"command": command_display},
            }
            if call_id:
                payload["call_id"] = call_id
            if output is not None:
                payload["output"] = output
            if rec.get("stderr") is not None:
                payload["stderr"] = rec["stderr"]
            if exit_code is not None:
                payload["exit_code"] = exit_code
            if rec_status:
                payload["status"] = rec_status
            is_end = lower_type == "exec_command_end" or output is not None or exit_code is not None
            parent = explicit_parent or (
                command_event_ids.get(call_id) if call_id and is_end else None
            ) or default_parent
            ev_id = _emit(
                "command.execution",
                "action",
                payload,
                event_id=rec_id,
                parent_event_id=parent,
                outcome=_command_outcome(rec_status, exit_code) if is_end else "ok",
                timestamp=ts,
            )
            if call_id and call_id not in command_event_ids:
                command_event_ids[call_id] = ev_id
            continue

        if lower_type in _CODEX_FILE_CHANGE_TYPES:
            changes = rec.get("changes") if "changes" in rec else rec.get("files")
            paths = _extract_file_change_paths(changes)
            payload = {
                "codex_type": raw_type,
                "changes": changes if changes is not None else [],
            }
            if paths:
                payload["paths"] = paths
            for key in ("diff", "patch", "status"):
                if rec.get(key) is not None:
                    payload[key] = rec[key]
            _emit(
                "file.change",
                "action",
                payload,
                event_id=rec_id,
                parent_event_id=default_parent,
                outcome=_status_outcome(rec_status, rec.get("error")),
                timestamp=ts,
            )
            continue

        if lower_type in _CODEX_TOOL_CALL_TYPES:
            tool_name = _non_empty_str(rec.get("tool")) or _non_empty_str(rec.get("name")) or raw_type
            server = _non_empty_str(rec.get("server")) or _non_empty_str(rec.get("server_name"))
            call_id = _non_empty_str(rec.get("call_id")) or _non_empty_str(rec.get("tool_call_id")) or rec_id
            args = _parse_json_maybe(rec.get("arguments") if "arguments" in rec else rec.get("args"))
            if args is None and "input" in rec:
                args = _parse_json_maybe(rec.get("input"))
            payload = {
                "tool": tool_name,
                "codex_type": raw_type,
                "arguments": args if args is not None else {},
            }
            if server:
                payload["server"] = server
            if call_id:
                payload["call_id"] = call_id
            ev_id = _emit(
                "tool.call",
                "action",
                payload,
                event_id=rec_id,
                parent_event_id=default_parent,
                outcome="ok",
                timestamp=ts,
            )
            if call_id:
                call_event_ids[call_id] = ev_id
            continue

        if lower_type in _CODEX_TOOL_RESULT_TYPES:
            call_id = _non_empty_str(rec.get("call_id")) or _non_empty_str(rec.get("tool_call_id"))
            tool_name = _non_empty_str(rec.get("tool")) or _non_empty_str(rec.get("name"))
            raw_err, _ = _extract_error_info(rec) if rec.get("error") is not None else (None, None)
            result_val = rec.get("result") if "result" in rec else rec.get("output")
            payload = {
                "codex_type": raw_type,
                "result": _parse_json_maybe(result_val),
            }
            if tool_name:
                payload["tool"] = tool_name
            if call_id:
                payload["call_id"] = call_id
            if raw_err is not None:
                payload["error"] = raw_err
            if rec_status:
                payload["status"] = rec_status
            parent = explicit_parent or (call_event_ids.get(call_id) if call_id else None) or default_parent
            _emit(
                "tool.result",
                "action",
                payload,
                event_id=rec_id,
                parent_event_id=parent,
                outcome=_status_outcome(rec_status, raw_err),
                timestamp=ts,
            )
            continue

        if lower_type in _CODEX_REASONING_TYPES:
            _emit(
                "agent.reasoning",
                "codex",
                {
                    "codex_type": raw_type,
                    "redacted": True,
                    "reason": "private_reasoning_stripped",
                },
                event_id=rec_id,
                parent_event_id=default_parent,
                usage=rec_usage,
                timestamp=ts,
            )
            if rec_usage:
                _add_usage(rec_usage)
            continue

        if lower_type in _CODEX_ERROR_TYPES:
            raw_err, err_msg = _extract_error_info(rec)
            if err_msg:
                last_error_text = err_msg
                completed_after_error = False
            payload = {
                "codex_type": raw_type,
                "error": raw_err if raw_err is not None else err_msg,
            }
            for code_key in ("error_code", "code", "reason_code", "status_code", "http_status"):
                if rec.get(code_key) is not None:
                    payload[code_key] = rec[code_key]
            _emit(
                "agent.error",
                "runtime",
                payload,
                event_id=rec_id,
                parent_event_id=default_parent,
                outcome="error",
                timestamp=ts,
            )
            continue

        # Preserve any unknown event as agent.* without dropping it.
        unknown_event_count += 1
        _emit(
            _sanitize_agent_event_type(raw_type or "unknown"),
            "codex",
            {
                "codex_type": raw_type or None,
                "raw": strip_private_reasoning(raw_rec),
            },
            event_id=rec_id,
            parent_event_id=default_parent,
            outcome=_status_outcome(rec_status, rec.get("error")),
            usage=rec_usage,
            timestamp=ts,
        )
        if rec_usage:
            _add_usage(rec_usage)

    # Derive a safe, deterministic trace_id suitable for experiment bundles and raw/runs filenames.
    raw_trace_id = _non_empty_str(clean_wrapper.get("trace_id"))
    if raw_trace_id:
        trace_id = _sanitize_trace_id(raw_trace_id)
    elif session_id:
        trace_id = _sanitize_trace_id(f"codex-{session_id}")
    else:
        digest_input = json.dumps(
            {
                "task_id": clean_task_id,
                "agent_version": resolved_version,
                "trial_index": trial_index,
                "records": validated_records,
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
        trace_id = f"codex-{hashlib.sha256(digest_input).hexdigest()[:16]}"

    environment_config: dict[str, Any] = {"source": "codex"}
    if model_hint:
        environment_config["model"] = model_hint
    if sandbox_hint:
        environment_config["sandbox"] = sandbox_hint
    if cli_version_hint:
        environment_config["cli_version"] = cli_version_hint

    final_state: dict[str, Any] = {}
    if last_assistant_text is not None:
        final_state["final_response"] = last_assistant_text

    # Only populate Trace.error on terminal turn failure or an error with no subsequent turn completion.
    trace_error: str | None = None
    if turn_failed or (last_error_text and not completed_after_error):
        trace_error = redact_text(last_error_text) if redact and last_error_text else last_error_text

    codex_meta: dict[str, Any] = {
        "input_format": input_format,
        "record_count": len(validated_records),
        "unknown_event_count": unknown_event_count,
    }
    if session_id:
        codex_meta["thread_id"] = session_id
    if total_usage:
        codex_meta["usage"] = total_usage

    trace = Trace(
        trace_id=trace_id,
        session_id=session_id,
        task_id=clean_task_id,
        agent_version=resolved_version,
        trial_index=trial_index,
        passed=passed,
        error=trace_error,
        environment_config=environment_config,
        events=events,
        final_state=final_state,
        metadata={
            "adapter": {
                "name": "codex",
                "source": "codex",
                "input_format": input_format,
                "record_count": len(validated_records),
                "event_count": len(events),
                "unknown_event_count": unknown_event_count,
            },
            "codex": codex_meta,
        },
    )
    cleaned_dict = strip_private_reasoning(trace.to_dict())
    if redact:
        cleaned_dict = redact_value(cleaned_dict)
    return Trace.from_dict(cleaned_dict)


def load_agent_trace(
    path: str | Path,
    *,
    source: str = "auto",
    task_id: str,
    agent_version: str | None = None,
    passed: bool | None = None,
    trial_index: int = 0,
    redact: bool = True,
) -> Trace:
    """Load a local Codex or Langfuse (Claude Code) trace file into a normalized Trace."""
    normalized_source = source.strip().lower() if isinstance(source, str) else ""
    if normalized_source not in SUPPORTED_AGENT_SOURCES:
        raise ValueError(
            f"Unsupported agent trace source {source!r}; expected one of {SUPPORTED_AGENT_SOURCES}"
        )

    if normalized_source == "langfuse":
        return load_langfuse_trace(
            path,
            task_id=task_id,
            agent_version=agent_version,
            passed=passed,
            trial_index=trial_index,
            redact=redact,
        )

    file_path, text = _read_utf8_text(path)

    if normalized_source == "auto":
        stripped = text.strip()
        if not stripped:
            raise ValueError(f"Input file is empty: {file_path}")
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            records = _parse_jsonl_text(text, file_path)
            return convert_codex_events(
                records,
                task_id=task_id,
                agent_version=agent_version,
                passed=passed,
                trial_index=trial_index,
                input_format="jsonl",
                redact=redact,
            )

        if isinstance(parsed, dict) and _is_langfuse_export(parsed):
            return convert_langfuse_export(
                parsed,
                task_id=task_id,
                agent_version=agent_version,
                passed=passed,
                trial_index=trial_index,
                redact=redact,
            )
        if isinstance(parsed, list):
            if not parsed:
                raise ValueError(f"Codex JSON array contains no events: {file_path}")
            return convert_codex_events(
                parsed,
                task_id=task_id,
                agent_version=agent_version,
                passed=passed,
                trial_index=trial_index,
                input_format="json_array",
                redact=redact,
            )
        if isinstance(parsed, dict) and _looks_like_codex_object(parsed, suffix=file_path.suffix):
            suffix_is_jsonl = file_path.suffix.lower() in (".jsonl", ".ndjson")
            records, input_format, wrapper_meta = _unwrap_codex_object(
                parsed,
                default_format="jsonl" if suffix_is_jsonl else "json_object",
            )
            return convert_codex_events(
                records,
                task_id=task_id,
                agent_version=agent_version,
                passed=passed,
                trial_index=trial_index,
                input_format=input_format,
                wrapper_meta=wrapper_meta,
                redact=redact,
            )
        raise ValueError(
            f"Cannot auto-detect trace source for {file_path}: expected Langfuse UI/v2 JSON "
            "or Codex event JSON/JSONL. Pass --source codex or --source langfuse explicitly."
        )

    records, input_format, wrapper_meta = _parse_codex_text(text, file_path)
    return convert_codex_events(
        records,
        task_id=task_id,
        agent_version=agent_version,
        passed=passed,
        trial_index=trial_index,
        input_format=input_format,
        wrapper_meta=wrapper_meta,
        redact=redact,
    )
