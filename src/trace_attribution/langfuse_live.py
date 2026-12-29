"""Live Langfuse uploader and roundtrip verifier using stdlib OTLP/HTTP JSON + Scores API.

Uses Langfuse v4 documented endpoints because legacy POST /api/public/ingestion was sunset on
Langfuse Cloud on 2026-11-16:
- Project lookup: GET /api/public/projects
- Trace/observation ingestion: POST /api/public/otel/v1/traces (x-langfuse-ingestion-version: 4)
- Deterministic score ingestion: POST /api/public/scores
- Roundtrip verification: GET /api/public/v2/observations and GET /api/public/v3/scores

Credentials are read strictly from os.environ (LANGFUSE_SECRET_KEY, LANGFUSE_PUBLIC_KEY,
LANGFUSE_BASE_URL) and are never printed, returned, or written to disk.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .experiments import (
    META_FILENAME,
    RUNS_DIRNAME,
    _atomic_write_json,
    _evaluate_trace_pass,
    _is_ignored_filename,
    strip_private_reasoning,
)
from .io import load_trace, read_json, redact_text, redact_value
from .live_runner import ExperimentLock, ExperimentLockError
from .schema import Event, Trace

OTLP_MAPPING_VERSION = 3
_PROJECTION_SCOPE_VERSIONS: dict[int, str] = {
    1: "0.1.0",
    2: "0.2.0",
    3: "0.3.0",
}
_PROJECTION_SCOPE_VERSION = _PROJECTION_SCOPE_VERSIONS[OTLP_MAPPING_VERSION]
_GRADER_METADATA_KEYS: tuple[str, ...] = (
    "grader_version",
    "grader_revision",
    "grader_code_sha256",
    "evidence_source",
    "grading_revision",
)
_CAPTURE_GRADER_KEYS: tuple[str, ...] = (
    "grader_version",
    "grader_id",
    "grader_code_sha256",
)
_DYNAMIC_TRACE_GRADE_KEYS: tuple[str, ...] = (
    *_GRADER_METADATA_KEYS,
    "passed",
)
_COMPARED_IMMUTABLE_META_KEYS: tuple[str, ...] = (
    "mapping_version",
    "projection_schema",
    "local_trace_id",
    "local_event_id",
    "experiment_id",
    "task_id",
    "agent_version",
    "trial_index",
    "capture_grader_version",
    "capture_grader_id",
    "capture_grader_code_sha256",
    "event_count_raw",
    "projected_observation_count",
)
_INT_META_KEYS: frozenset[str] = frozenset(
    {
        "mapping_version",
        "trial_index",
        "event_count_raw",
        "projected_observation_count",
    }
)
_BOOL_META_KEYS: frozenset[str] = frozenset({"passed"})
_SCORE_OPTIONAL_META_KEYS: tuple[str, ...] = (
    "mapping_version",
    "projection_schema",
    "local_trace_id",
    "experiment_id",
    "task_id",
    "agent_version",
    "trial_index",
    "assertions_passed",
    "assertions_total",
    "causal_status",
)
_SCORE_INT_META_KEYS: frozenset[str] = frozenset(
    {
        "mapping_version",
        "trial_index",
        "assertions_passed",
        "assertions_total",
        "grading_revision",
    }
)
_AMBIGUOUS_HTTP_STATUSES: frozenset[int] = frozenset({408, 500, 502, 503, 504})
_NETWORK_EXC_TYPES = (OSError, urllib.error.URLError, TimeoutError, http.client.HTTPException)
_PRE_SEND_PHASES: frozenset[str] = frozenset({"tcp_connect", "proxy_tunnel", "tls_handshake"})
_GRADER_IDENTITY_SOURCE_KEYS: tuple[str, ...] = (
    "grader_version",
    "grader_revision",
    "grader_code_sha256",
    "evidence_source",
)
_GRADER_TIMESTAMP_KEYS: tuple[str, ...] = ("regraded_at", "graded_at", "recorded_at")

_HEX32_RE = re.compile(r"^[0-9a-fA-F]{32}$")
_ERROR_OUTCOMES: frozenset[str] = frozenset(
    {"error", "fail", "failed", "timeout", "rate_limited", "permission_denied", "disconnected"}
)
_RETRY_OUTCOMES: frozenset[str] = frozenset({"retry", "retrying"})
_MODEL_EVENT_PREFIXES = ("model.", "llm.")
_NON_GENERATION_MODEL_EVENTS: frozenset[str] = frozenset(
    {"llm.retry", "model.retry", "llm.backoff", "model.backoff"}
)
_TOOL_EVENT_PREFIXES = ("tool.", "action.")
_RETRIEVER_EVENT_PREFIXES = ("context.", "memory.")
_TOOL_INPUT_KEYS = ("arguments", "args", "input", "request", "query")
_TOOL_OUTPUT_KEYS = ("result", "output", "response", "text", "chunks", "content")
_TOOL_WRAPPER_KEYS: frozenset[str] = frozenset({"call_id", "tool", "name"})
_GEN_EXPLICIT_INPUT_KEYS = ("input", "messages", "prompt", "request", "query")
_GEN_EXPLICIT_OUTPUT_KEYS = ("output", "response", "content")
_METADATA_ONLY_KEYS: frozenset[str] = frozenset({"end_time", "duration_ms", "langfuse_type", "is_error"})
_LIFECYCLE_SPECS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    ("step.start", "step.end", ("turn", "step"), "step"),
    ("turn.start", "turn.end", ("turn",), "turn"),
)

HttpRequestFn = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, bytes]]


class LangfuseError(RuntimeError):
    """Sanitized Langfuse client error containing no credentials."""


class PreSendNetworkError(urllib.error.URLError):
    """Transport error proven to occur before any origin HTTP request bytes were sent."""

    def __init__(self, phase: str, cause: OSError) -> None:
        if phase not in _PRE_SEND_PHASES:
            raise ValueError(f"Unsupported pre-send phase: {phase!r}")
        if not isinstance(cause, OSError):
            raise TypeError(f"PreSendNetworkError cause must be an OSError, got {type(cause).__name__}")
        self.phase = phase
        super().__init__(cause)


def _is_proven_pre_send_error(exc: BaseException) -> bool:
    return (
        isinstance(exc, PreSendNetworkError)
        and exc.phase in _PRE_SEND_PHASES
        and isinstance(exc.reason, OSError)
        and not isinstance(exc.reason, urllib.error.URLError)
    )


@dataclass(frozen=True)
class LangfuseConfig:
    base_url: str
    public_key: str
    secret_key: str

    @classmethod
    def from_env(cls) -> LangfuseConfig:
        secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
        public_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
        base_url = os.environ.get("LANGFUSE_BASE_URL", "").strip().rstrip("/")
        missing = [
            name
            for name, val in (
                ("LANGFUSE_SECRET_KEY", secret_key),
                ("LANGFUSE_PUBLIC_KEY", public_key),
                ("LANGFUSE_BASE_URL", base_url),
            )
            if not val
        ]
        if missing:
            raise LangfuseError(f"Missing required environment variable(s): {', '.join(missing)}")
        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme not in ("https", "http") or not parsed.netloc:
            raise LangfuseError("LANGFUSE_BASE_URL must be a valid http(s) URL")
        if parsed.username or parsed.password:
            raise LangfuseError("LANGFUSE_BASE_URL must not embed credentials")
        return cls(base_url=base_url, public_key=public_key, secret_key=secret_key)

    def basic_auth_header(self) -> str:
        raw = f"{self.public_key}:{self.secret_key}".encode("utf-8")
        return "Basic " + base64.b64encode(raw).decode("ascii")

    def sanitize(self, text: str) -> str:
        cleaned = redact_text(text)
        if self.secret_key:
            cleaned = cleaned.replace(self.secret_key, "[REDACTED]")
        if self.public_key:
            cleaned = cleaned.replace(self.public_key, "[REDACTED]")
        return cleaned


def _build_tracking_opener(transport_state: dict[str, Any]) -> urllib.request.OpenerDirector:
    def _record_pre_send(phase: str, exc: BaseException) -> None:
        if (
            not transport_state["send_entered"]
            and not transport_state["redirect_seen"]
            and transport_state["pre_send_error"] is None
            and isinstance(exc, OSError)
            and not isinstance(exc, urllib.error.URLError)
        ):
            transport_state["pre_send_error"] = (phase, exc)

    def _mark_send_entered() -> None:
        transport_state["send_entered"] = True

    def _mark_connect_started() -> bool:
        if (
            transport_state["send_entered"]
            or transport_state["redirect_seen"]
            or transport_state["connect_started"]
        ):
            transport_state["send_entered"] = True
            return False
        transport_state["connect_started"] = True
        return True

    class _TrackedHTTPConnection(http.client.HTTPConnection):
        def _tunnel(self) -> None:
            was_in_tunnel = getattr(self, "_in_tunnel", False)
            self._in_tunnel = True
            try:
                super()._tunnel()
            except OSError as exc:
                if getattr(self, "_is_initial_connect", False):
                    _record_pre_send("proxy_tunnel", exc)
                raise
            finally:
                self._in_tunnel = was_in_tunnel

        def connect(self) -> None:
            is_initial = _mark_connect_started()
            self._is_initial_connect = is_initial
            was_in_connect = getattr(self, "_in_connect", False)
            self._in_connect = True
            try:
                super().connect()
            except OSError as exc:
                if is_initial:
                    _record_pre_send("tcp_connect", exc)
                raise
            finally:
                self._in_connect = was_in_connect

        def send(self, data: Any) -> Any:
            if self.sock is None:
                if self.auto_open:
                    self.connect()
                else:
                    raise http.client.NotConnected()
            if not (getattr(self, "_in_tunnel", False) and getattr(self, "_in_connect", False)):
                _mark_send_entered()
            return super().send(data)

    class _TrackedHTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req: urllib.request.Request) -> Any:
            return self.do_open(_TrackedHTTPConnection, req)

    class _TrackedRedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
            transport_state["redirect_seen"] = True
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    handlers: list[urllib.request.BaseHandler] = [
        _TrackedHTTPHandler(),
        _TrackedRedirectHandler(),
    ]
    if hasattr(http.client, "HTTPSConnection"):
        class _TrackedHTTPSConnection(http.client.HTTPSConnection):
            def _tunnel(self) -> None:
                was_in_tunnel = getattr(self, "_in_tunnel", False)
                self._in_tunnel = True
                try:
                    super()._tunnel()
                except OSError as exc:
                    if getattr(self, "_is_initial_connect", False):
                        _record_pre_send("proxy_tunnel", exc)
                    raise
                finally:
                    self._in_tunnel = was_in_tunnel

            def connect(self) -> None:
                is_initial = _mark_connect_started()
                self._is_initial_connect = is_initial
                was_in_connect = getattr(self, "_in_connect", False)
                self._in_connect = True
                try:
                    http.client.HTTPConnection.connect(self)
                except OSError as exc:
                    if is_initial:
                        _record_pre_send("tcp_connect", exc)
                    raise
                finally:
                    self._in_connect = was_in_connect
                server_hostname = self._tunnel_host if self._tunnel_host else self.host
                try:
                    self.sock = self._context.wrap_socket(self.sock, server_hostname=server_hostname)
                except OSError as exc:
                    if is_initial:
                        _record_pre_send("tls_handshake", exc)
                    raise

            def send(self, data: Any) -> Any:
                if self.sock is None:
                    if self.auto_open:
                        self.connect()
                    else:
                        raise http.client.NotConnected()
                if not (getattr(self, "_in_tunnel", False) and getattr(self, "_in_connect", False)):
                    _mark_send_entered()
                return super().send(data)

        class _TrackedHTTPSHandler(urllib.request.HTTPSHandler):
            def https_open(self, req: urllib.request.Request) -> Any:
                return self.do_open(_TrackedHTTPSConnection, req, context=self._context)

        handlers.append(_TrackedHTTPSHandler())

    return urllib.request.build_opener(*handlers)


def _default_http_request(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, bytes]:
    transport_state: dict[str, Any] = {
        "connect_started": False,
        "send_entered": False,
        "redirect_seen": False,
        "pre_send_error": None,
    }
    opener = _build_tracking_opener(transport_state)
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        err_body = exc.read() if exc.fp is not None else b""
        return int(exc.code), err_body
    except urllib.error.URLError as exc:
        recorded = transport_state["pre_send_error"]
        if (
            recorded is not None
            and not transport_state["send_entered"]
            and not transport_state["redirect_seen"]
            and exc.reason is recorded[1]
        ):
            phase, cause = recorded
            raise PreSendNetworkError(phase, cause) from exc
        raise
    except OSError as exc:
        recorded = transport_state["pre_send_error"]
        if (
            recorded is not None
            and not transport_state["send_entered"]
            and not transport_state["redirect_seen"]
            and exc is recorded[1]
        ):
            phase, cause = recorded
            raise PreSendNetworkError(phase, cause) from exc
        raise


def _decode_json_body(raw: bytes, cfg: LangfuseConfig) -> dict[str, Any]:
    if not raw:
        return {}
    text = raw.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LangfuseError(f"Invalid JSON response from Langfuse: {cfg.sanitize(text[:240])}") from exc
    if not isinstance(parsed, dict):
        raise LangfuseError("Unexpected non-object JSON response from Langfuse")
    return parsed


def _error_snippet(raw: bytes, cfg: LangfuseConfig) -> str:
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    return cfg.sanitize(text[:300])


def _validate_mapping_version(mapping_version: int) -> int:
    if isinstance(mapping_version, bool) or not isinstance(mapping_version, int) or mapping_version < 1:
        raise ValueError(f"mapping_version must be a positive int, got {mapping_version!r}")
    return mapping_version


def _projection_schema_name(mapping_version: int) -> str:
    return f"otlp_projection_v{mapping_version}"


def _projection_scope_version(mapping_version: int) -> str:
    return _PROJECTION_SCOPE_VERSIONS.get(mapping_version, f"0.{mapping_version}.0")


def to_otel_trace_id(local_trace_id: str, mapping_version: int = OTLP_MAPPING_VERSION) -> str:
    """Deterministically convert (local_trace_id, mapping_version) to a non-zero 32-hex OTLP traceId.

    mapping_version=1 preserves the legacy namespace. mapping_version>=2 always hashes with the
    version prefix so updated projections never collide with prior cloud traces.
    """
    version = _validate_mapping_version(mapping_version)
    if version == 1:
        compact = local_trace_id.replace("-", "").strip().lower()
        if _HEX32_RE.match(compact) and compact != "0" * 32:
            return compact
        digest = hashlib.sha256(f"trace:{local_trace_id}".encode("utf-8")).hexdigest()[:32]
    else:
        digest = hashlib.sha256(f"trace:v{version}:{local_trace_id}".encode("utf-8")).hexdigest()[:32]
    return digest if digest != "0" * 32 else "1".zfill(32)


def to_otel_span_id(trace_key: str, event_key: str) -> str:
    """Deterministically convert (trace_key, event_key) to a non-zero 16-hex OTLP spanId."""
    digest = hashlib.sha256(f"span:{trace_key}:{event_key}".encode("utf-8")).hexdigest()[:16]
    return digest if digest != "0" * 16 else "1".zfill(16)


def _deterministic_score_id(
    otlp_trace_id: str,
    score_name: str,
    *,
    grader_version: str | None = None,
    grader_code_sha256: str | None = None,
    grader_revision: str | None = None,
    grading_revision: int | None = None,
    revision_timestamp: str | None = None,
) -> str:
    """Return a deterministic score ID, namespaced by grader and revision identity when present."""
    version = _non_empty_str(grader_version)
    code_sha = _non_empty_str(grader_code_sha256)
    revision = _non_empty_str(grader_revision)
    rev_num = _positive_int(grading_revision)
    rev_ts = _format_iso_utc(revision_timestamp)
    parts = [f"score:{otlp_trace_id}:{score_name}"]
    if version or code_sha:
        parts.append(f"grader={version or ''}")
        parts.append(f"code={code_sha or ''}")
    elif revision:
        parts.append(f"grader_rev={revision}")
    if rev_num is not None:
        parts.append(f"rev={rev_num}")
    if rev_ts is not None:
        parts.append(f"ts={rev_ts}")
    return hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:32]


_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _parse_iso_datetime(raw: Any) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_iso_to_ns(raw: str | None) -> int | None:
    dt = _parse_iso_datetime(raw)
    if dt is None:
        return None
    delta = dt - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _format_iso_utc(raw: Any) -> str | None:
    dt = _parse_iso_datetime(raw)
    if dt is None:
        return None
    return dt.isoformat().replace("+00:00", "Z")


def _positive_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    return None


def _compatible_grading_sources(
    trace: Trace,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[dict[str, Any]], list[Any]]:
    """Return (grading_dict, latest_history_dict, compatible_identity_sources, raw_history)."""
    meta = trace.metadata if isinstance(trace.metadata, dict) else {}
    grading = meta.get("grading") if isinstance(meta.get("grading"), dict) else None
    grader = meta.get("grader") if isinstance(meta.get("grader"), dict) else None
    prov = meta.get("provenance") if isinstance(meta.get("provenance"), dict) else None
    raw_history = meta.get("grading_history") if isinstance(meta.get("grading_history"), list) else []
    latest_hist = raw_history[-1] if raw_history and isinstance(raw_history[-1], dict) else None

    candidates = [src for src in (grading, grader, prov, latest_hist) if src is not None]
    anchor = next(
        (src for src in candidates if any(_non_empty_str(src.get(k)) for k in _GRADER_IDENTITY_SOURCE_KEYS)),
        None,
    )
    anchor_version = _non_empty_str(anchor.get("grader_version")) if anchor else None
    anchor_sha = _non_empty_str(anchor.get("grader_code_sha256")) if anchor else None

    compatible: list[dict[str, Any]] = []
    for src in candidates:
        src_version = _non_empty_str(src.get("grader_version"))
        src_sha = _non_empty_str(src.get("grader_code_sha256"))
        if anchor_version and src_version and src_version != anchor_version:
            continue
        if anchor_sha and src_sha and src_sha != anchor_sha:
            continue
        compatible.append(src)
    return grading, latest_hist, compatible, raw_history


def _extract_grading_identity(trace: Trace) -> dict[str, Any]:
    """Extract current grader identity and grading revision without cross-revision splicing."""
    grading, _, compatible, raw_history = _compatible_grading_sources(trace)
    info: dict[str, Any] = {}
    for key in _GRADER_IDENTITY_SOURCE_KEYS:
        for src in compatible:
            val = _non_empty_str(src.get(key))
            if val is not None:
                info[key] = val
                break
    revision_num = _positive_int(grading.get("revision_count")) if grading is not None else None
    if revision_num is None and raw_history:
        revision_num = len(raw_history)
    if revision_num is not None:
        info["grading_revision"] = revision_num
    return info


def _extract_capture_grader_identity(trace: Trace) -> dict[str, str]:
    """Extract immutable capture-time grader identity from history[0] or original provenance."""
    meta = trace.metadata if isinstance(trace.metadata, dict) else {}
    prov = meta.get("provenance") if isinstance(meta.get("provenance"), dict) else {}
    raw_history = meta.get("grading_history") if isinstance(meta.get("grading_history"), list) else []
    initial_hist = (
        raw_history[0]
        if raw_history
        and isinstance(raw_history[0], dict)
        and raw_history[0].get("kind") in (None, "initial")
        else None
    )
    has_regrade = bool(
        isinstance(meta.get("grading"), dict)
        or len(raw_history) >= 2
        or any(k in prov for k in ("initial_grader_version", "initial_grader_id", "initial_grader_code_sha256"))
    )
    info: dict[str, str] = {}
    for key in _CAPTURE_GRADER_KEYS:
        val: str | None = None
        if initial_hist is not None:
            val = _non_empty_str(initial_hist.get(key))
        if val is None:
            val = _non_empty_str(prov.get(f"initial_{key}"))
        if val is None and not has_regrade:
            val = _non_empty_str(prov.get(key))
        if val is not None:
            info[f"capture_{key}"] = val
    return info


def _resolve_score_timestamps(trace: Trace) -> tuple[str | None, str | None]:
    """Return (score_timestamp, revision_timestamp) normalized to UTC ISO-8601 Z strings.

    revision_timestamp is populated only from grading revision metadata (never capture/event times)
    so forced regrades cannot reuse the same score ID with a different timestamp while legacy
    un-regraded traces retain their fallback score ID namespace.
    """
    grading, latest_hist, compatible, _ = _compatible_grading_sources(trace)
    ordered_ts_sources: list[dict[str, Any]] = []
    if grading is not None and grading in compatible:
        ordered_ts_sources.append(grading)
    if latest_hist is not None and latest_hist in compatible:
        ordered_ts_sources.append(latest_hist)
    for src in compatible:
        if src not in ordered_ts_sources:
            ordered_ts_sources.append(src)

    for src in ordered_ts_sources:
        for key in _GRADER_TIMESTAMP_KEYS:
            ts = _format_iso_utc(src.get(key))
            if ts is not None:
                return ts, ts

    meta = trace.metadata if isinstance(trace.metadata, dict) else {}
    top_regraded = _format_iso_utc(meta.get("regraded_at"))
    if top_regraded is not None:
        return top_regraded, top_regraded

    for key in ("recorded_at", "completed_at", "started_at"):
        ts = _format_iso_utc(meta.get(key))
        if ts is not None:
            return ts, None

    for ev in sorted(trace.events, key=lambda e: e.seq):
        ts = _format_iso_utc(ev.timestamp)
        if ts is not None:
            return ts, None
    return None, None


def _resolve_score_timestamp(trace: Trace) -> str | None:
    """Resolve a stable UTC ISO-8601 score timestamp from saved revision or capture timestamps."""
    score_ts, _ = _resolve_score_timestamps(trace)
    return score_ts


def _otel_attr(key: str, value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    if isinstance(value, str):
        return {"key": key, "value": {"stringValue": value}}
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return {
            "key": key,
            "value": {"arrayValue": {"values": [{"stringValue": v} for v in value]}},
        }
    return {
        "key": key,
        "value": {"stringValue": json.dumps(value, ensure_ascii=False, sort_keys=True)},
    }


def _append_attr(attrs: list[dict[str, Any]], key: str, value: Any) -> None:
    item = _otel_attr(key, value)
    if item is not None:
        attrs.append(item)


def _serialize_io(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _non_empty_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _is_retry_event(event: Event) -> bool:
    ev_type = event.type.lower()
    return (
        ev_type in _NON_GENERATION_MODEL_EVENTS
        or ev_type.endswith(".retry")
        or str(event.outcome).lower() in _RETRY_OUTCOMES
    )


def _is_error_event(event: Event) -> bool:
    if str(event.outcome).lower() in _ERROR_OUTCOMES:
        return True
    if event.payload.get("is_error") is True:
        return True
    if event.type.lower() == "tool.result" and event.payload.get("error") is not None:
        return True
    return False


def _extract_error_message(event: Event) -> str:
    err = event.payload.get("error")
    if err is not None:
        return err if isinstance(err, str) else json.dumps(err, ensure_ascii=False, sort_keys=True)
    msg = event.payload.get("message")
    if isinstance(msg, str) and msg.strip():
        return msg
    failure = event.payload.get("failure")
    if isinstance(failure, dict):
        f_msg = failure.get("message") or failure.get("code")
        if f_msg is not None:
            return str(f_msg)
    return str(event.outcome)


def _map_observation_type(event: Event) -> str:
    ev_type = event.type.lower()
    ev_src = event.source.lower()
    if ev_type in _NON_GENERATION_MODEL_EVENTS or ev_type.endswith(".retry"):
        return "span"
    if ev_type.startswith(_MODEL_EVENT_PREFIXES) or ev_type in ("generation", "agent.message"):
        return "generation"
    if ev_type.startswith(_TOOL_EVENT_PREFIXES) or ev_src in ("tool", "action", "tool_routing"):
        if ev_type in ("tool.call", "tool.result", "tool.invocation") or ev_src in ("tool", "tool_routing"):
            return "tool"
        return "span"
    if ev_type.startswith(_RETRIEVER_EVENT_PREFIXES) or ev_src in ("context", "memory"):
        return "retriever"
    return "span"


def _extract_tool_input(event: Event) -> Any:
    payload = event.payload
    for key in _TOOL_INPUT_KEYS:
        if key in payload and payload[key] is not None:
            return payload[key]
    remainder = {
        k: v
        for k, v in payload.items()
        if k not in _TOOL_WRAPPER_KEYS and k not in _TOOL_OUTPUT_KEYS and k not in _METADATA_ONLY_KEYS
    }
    return remainder if remainder else None


def _extract_tool_output(event: Event) -> Any:
    payload = event.payload
    for key in _TOOL_OUTPUT_KEYS:
        if key in payload and payload[key] is not None:
            return payload[key]
    remainder = {
        k: v
        for k, v in payload.items()
        if k not in _TOOL_WRAPPER_KEYS and k not in _TOOL_INPUT_KEYS and k not in _METADATA_ONLY_KEYS
    }
    return remainder if remainder else None


def _has_explicit_end(event: Event) -> bool:
    payload = event.payload
    if isinstance(payload.get("end_time"), str) and _parse_iso_to_ns(payload["end_time"]) is not None:
        return True
    dur_ms = payload.get("duration_ms")
    return isinstance(dur_ms, (int, float)) and not isinstance(dur_ms, bool) and dur_ms >= 0


def _explicit_end_ns(event: Event, start_ns: int) -> tuple[int, str] | None:
    payload = event.payload
    raw_end = _parse_iso_to_ns(payload.get("end_time") if isinstance(payload.get("end_time"), str) else None)
    if raw_end is not None and raw_end >= start_ns:
        return raw_end, "event_end_time"
    dur_ms = payload.get("duration_ms")
    if isinstance(dur_ms, (int, float)) and not isinstance(dur_ms, bool) and dur_ms >= 0:
        return start_ns + int(dur_ms * 1_000_000), "event_duration_ms"
    return None


def _is_generic_single_tool_event(event: Event) -> bool:
    if "langfuse_type" in event.payload:
        return True
    if _extract_tool_output(event) is not None:
        return True
    return _has_explicit_end(event)


def _extract_event_io(event: Event) -> tuple[Any, Any]:
    payload = event.payload
    inp: Any = None
    out: Any = None
    for key in _TOOL_INPUT_KEYS:
        if key in payload and payload[key] is not None:
            inp = payload[key]
            break
    for key in _TOOL_OUTPUT_KEYS:
        if key in payload and payload[key] is not None:
            out = payload[key]
            break
    if inp is None and out is None and payload:
        inp = payload
    return inp, out


def _extract_generation_output(event: Event) -> Any:
    payload = event.payload
    tool_calls = payload.get("tool_calls")
    has_tool_calls = isinstance(tool_calls, list) and len(tool_calls) > 0

    for key in _GEN_EXPLICIT_OUTPUT_KEYS:
        if key in payload and payload[key] is not None:
            val = payload[key]
            if has_tool_calls:
                if isinstance(val, dict) and "tool_calls" in val:
                    return val
                return {"output": val, "tool_calls": tool_calls}
            return val

    if has_tool_calls:
        out_obj: dict[str, Any] = {}
        if "text" in payload and payload["text"] is not None:
            out_obj["text"] = payload["text"]
        out_obj["tool_calls"] = tool_calls
        if payload.get("stop_reason") is not None:
            out_obj["stop_reason"] = payload["stop_reason"]
        return out_obj

    if "text" in payload and payload["text"] is not None:
        return payload["text"]
    for key in ("result", "chunks"):
        if key in payload and payload[key] is not None:
            return payload[key]
    return None


def _extract_generation_input(
    event: Event,
    ordered_events: list[Event],
) -> tuple[Any, dict[str, Any]]:
    payload = event.payload
    for key in _GEN_EXPLICIT_INPUT_KEYS:
        if key in payload and payload[key] is not None:
            raw_scope = payload.get("capture_scope")
            if isinstance(raw_scope, str) and raw_scope.strip():
                scope = raw_scope.strip()
            elif "langfuse_type" in payload:
                scope = "imported_observation_input"
            else:
                scope = "explicit_event_input"
            meta: dict[str, Any] = {"capture_scope": scope}
            wire_complete = payload.get("wire_prompt_complete")
            if isinstance(wire_complete, bool):
                meta["input_complete"] = wire_complete
                meta["wire_prompt_captured"] = wire_complete
            else:
                meta["wire_prompt_captured"] = False
            return payload[key], meta

    prior_events = [prev for prev in ordered_events if prev.seq < event.seq]
    supplied_system_prefix: dict[str, Any] | None = None
    refs: list[str] = []
    for prev in prior_events:
        if prev.type.lower() == "prompt.system":
            prefix_text = prev.payload.get("persona_prefix")
            if prefix_text is None:
                prefix_text = prev.payload.get("text")
            if prefix_text is not None:
                supplied_system_prefix = {
                    "event_id": prev.event_id,
                    "text": prefix_text,
                }
                if prev.payload.get("provenance") is not None:
                    supplied_system_prefix["provenance"] = prev.payload["provenance"]
                refs.append(prev.event_id)

    observed_history: list[dict[str, Any]] = []
    history_event_ids: list[str] = []
    for prev in prior_events:
        pt = prev.type.lower()
        if pt == "user.message":
            entry: dict[str, Any] = {"role": "user", "event_id": prev.event_id}
            if prev.payload.get("text") is not None:
                entry["content"] = prev.payload["text"]
            observed_history.append(entry)
            history_event_ids.append(prev.event_id)
        elif pt == "model.generation":
            entry = {"role": "assistant", "event_id": prev.event_id}
            if "text" in prev.payload and prev.payload["text"] is not None:
                entry["content"] = prev.payload["text"]
            tc = prev.payload.get("tool_calls")
            if isinstance(tc, list) and tc:
                entry["tool_calls"] = tc
            observed_history.append(entry)
            history_event_ids.append(prev.event_id)
        elif pt == "tool.call":
            entry = {
                "role": "tool_call",
                "event_id": prev.event_id,
                "tool": prev.payload.get("tool") or prev.payload.get("name"),
                "arguments": _extract_tool_input(prev),
            }
            cid = _non_empty_str(prev.payload.get("call_id"))
            if cid is not None:
                entry["call_id"] = cid
            observed_history.append(entry)
            history_event_ids.append(prev.event_id)
        elif pt == "tool.result":
            entry = {
                "role": "tool",
                "event_id": prev.event_id,
                "result": _extract_tool_output(prev),
                "outcome": prev.outcome,
            }
            cid = _non_empty_str(prev.payload.get("call_id"))
            if cid is not None:
                entry["call_id"] = cid
            observed_history.append(entry)
            history_event_ids.append(prev.event_id)

    refs.extend(history_event_ids)
    inp: dict[str, Any] = {
        "capture_scope": "observed_history_only",
        "complete": False,
        "wire_prompt_captured": False,
        "omitted_fields": [
            "undisclosed_runtime_base_system_prompt",
            "tool_schemas_wire_payload",
            "exact_http_request_body",
            "private_reasoning_thinking_replay",
        ],
        "observed_history": observed_history,
        "history_event_ids": history_event_ids,
    }
    if supplied_system_prefix is not None:
        inp["supplied_system_prefix"] = supplied_system_prefix

    meta = {
        "capture_scope": "observed_history_only",
        "input_complete": False,
        "wire_prompt_captured": False,
        "prompt_event_refs": refs,
    }
    return inp, meta


def _pair_tool_events(
    ordered_events: list[Event],
) -> tuple[dict[str, Event], dict[str, str]]:
    """Pair tool.call with matching tool.result by parent_event_id then call_id."""
    tool_calls = [ev for ev in ordered_events if ev.type.lower() == "tool.call"]
    tool_results = [ev for ev in ordered_events if ev.type.lower() == "tool.result"]
    call_by_id = {ev.event_id: ev for ev in tool_calls}
    calls_by_cid: dict[str, list[Event]] = {}
    for call_ev in tool_calls:
        cid = _non_empty_str(call_ev.payload.get("call_id"))
        if cid is not None:
            calls_by_cid.setdefault(cid, []).append(call_ev)

    paired_result_by_call: dict[str, Event] = {}
    coalesced_into: dict[str, str] = {}
    claimed_calls: set[str] = set()
    claimed_results: set[str] = set()

    # Pass A: direct parent_event_id match (guarding against disagreeing call_ids).
    for res_ev in tool_results:
        parent_id = res_ev.parent_event_id
        if not parent_id or parent_id not in call_by_id or parent_id in claimed_calls:
            continue
        call_ev = call_by_id[parent_id]
        c_cid = _non_empty_str(call_ev.payload.get("call_id"))
        r_cid = _non_empty_str(res_ev.payload.get("call_id"))
        if c_cid and r_cid and c_cid != r_cid:
            continue
        paired_result_by_call[call_ev.event_id] = res_ev
        coalesced_into[res_ev.event_id] = call_ev.event_id
        claimed_calls.add(call_ev.event_id)
        claimed_results.add(res_ev.event_id)

    # Pass B: remaining unmatched results paired by call_id.
    for res_ev in tool_results:
        if res_ev.event_id in claimed_results:
            continue
        r_cid = _non_empty_str(res_ev.payload.get("call_id"))
        if not r_cid:
            continue
        candidates = [c for c in calls_by_cid.get(r_cid, []) if c.event_id not in claimed_calls]
        if not candidates:
            continue
        preceding = [c for c in candidates if c.seq <= res_ev.seq]
        call_ev = preceding[-1] if preceding else candidates[0]
        paired_result_by_call[call_ev.event_id] = res_ev
        coalesced_into[res_ev.event_id] = call_ev.event_id
        claimed_calls.add(call_ev.event_id)
        claimed_results.add(res_ev.event_id)

    return paired_result_by_call, coalesced_into


def _lifecycle_key(event: Event, key_fields: tuple[str, ...]) -> tuple[Any, ...] | None:
    vals: list[Any] = []
    for field in key_fields:
        if field not in event.payload or event.payload[field] is None:
            return None
        vals.append(event.payload[field])
    return tuple(vals)


def _pair_lifecycle_events(
    ordered_events: list[Event],
    *,
    start_type: str,
    end_type: str,
    key_fields: tuple[str, ...],
) -> tuple[dict[str, Event], dict[str, str]]:
    """Pair start/end lifecycle events (e.g. step.start + step.end, turn.start + turn.end)."""
    starts = [ev for ev in ordered_events if ev.type.lower() == start_type]
    ends = [ev for ev in ordered_events if ev.type.lower() == end_type]
    start_by_id = {ev.event_id: ev for ev in starts}
    starts_by_key: dict[tuple[Any, ...], list[Event]] = {}
    for s_ev in starts:
        key = _lifecycle_key(s_ev, key_fields)
        if key is not None:
            starts_by_key.setdefault(key, []).append(s_ev)

    paired_end_by_start: dict[str, Event] = {}
    coalesced_into: dict[str, str] = {}
    claimed_starts: set[str] = set()
    claimed_ends: set[str] = set()

    # Pass A: parent_event_id match (guarding against disagreeing lifecycle keys).
    for e_ev in ends:
        parent_id = e_ev.parent_event_id
        if not parent_id or parent_id not in start_by_id or parent_id in claimed_starts:
            continue
        s_ev = start_by_id[parent_id]
        s_key = _lifecycle_key(s_ev, key_fields)
        e_key = _lifecycle_key(e_ev, key_fields)
        if s_key is not None and e_key is not None and s_key != e_key:
            continue
        paired_end_by_start[s_ev.event_id] = e_ev
        coalesced_into[e_ev.event_id] = s_ev.event_id
        claimed_starts.add(s_ev.event_id)
        claimed_ends.add(e_ev.event_id)

    # Pass B: match remaining by key_fields tuple (e.g. (turn, step) or (turn,)).
    for e_ev in ends:
        if e_ev.event_id in claimed_ends:
            continue
        e_key = _lifecycle_key(e_ev, key_fields)
        if e_key is None:
            continue
        candidates = [s for s in starts_by_key.get(e_key, []) if s.event_id not in claimed_starts]
        if not candidates:
            continue
        preceding = [s for s in candidates if s.seq <= e_ev.seq]
        s_ev = preceding[-1] if preceding else candidates[0]
        paired_end_by_start[s_ev.event_id] = e_ev
        coalesced_into[e_ev.event_id] = s_ev.event_id
        claimed_starts.add(s_ev.event_id)
        claimed_ends.add(e_ev.event_id)

    return paired_end_by_start, coalesced_into


def _lifecycle_span_name(start_ev: Event, label: str) -> str:
    val = start_ev.payload.get(label)
    if isinstance(val, int) and not isinstance(val, bool):
        return f"{label}.{val}"
    return label


def _normalize_usage_details(event: Event) -> dict[str, int]:
    raw: dict[str, Any] = {}
    if event.usage:
        raw.update(event.usage)
    payload_usage = event.payload.get("usage_details")
    if isinstance(payload_usage, dict):
        for k, v in payload_usage.items():
            raw.setdefault(str(k), v)
    alt_usage = event.payload.get("usage")
    if isinstance(alt_usage, dict):
        for k, v in alt_usage.items():
            raw.setdefault(str(k), v)

    details: dict[str, int] = {}
    for key, val in raw.items():
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            continue
        iv = int(val)
        lk = str(key).lower()
        if lk in ("input", "input_tokens", "prompt_tokens"):
            details["input"] = iv
        elif lk in ("output", "output_tokens", "completion_tokens"):
            details["output"] = iv
        elif lk in ("total", "total_tokens"):
            details["total"] = iv
        else:
            details[str(key)] = iv
    return details


def build_otlp_payload(
    trace: Trace,
    *,
    experiment_id: str,
    environment_kind: str = "local_controlled_sandbox",
    mapping_version: int = OTLP_MAPPING_VERSION,
) -> tuple[str, dict[str, Any]]:
    """Build an OTLP ExportTraceServiceRequest JSON payload for a real redacted Trace."""
    version = _validate_mapping_version(mapping_version)
    projection_schema = _projection_schema_name(version)
    redacted_dict = redact_value(strip_private_reasoning(trace.to_dict()))
    clean_trace = Trace.from_dict(redacted_dict)
    local_trace_id = clean_trace.trace_id or f"{clean_trace.task_id}:{clean_trace.agent_version}:t{clean_trace.trial_index}"
    otlp_trace_id = to_otel_trace_id(local_trace_id, mapping_version=version)
    root_span_id = to_otel_span_id(otlp_trace_id, "__root__")

    ordered_events = sorted(clean_trace.events, key=lambda e: e.seq)
    events_by_id = {ev.event_id: ev for ev in ordered_events}

    # Coalesce tool.call + tool.result and lifecycle start/end pairs.
    paired_result_by_call, coalesced_into = _pair_tool_events(ordered_events)
    paired_lifecycle_by_start: dict[str, tuple[Event, str]] = {}
    for start_type, end_type, key_fields, label in _LIFECYCLE_SPECS:
        paired_map, lc_coalesced = _pair_lifecycle_events(
            ordered_events,
            start_type=start_type,
            end_type=end_type,
            key_fields=key_fields,
        )
        for s_id, e_ev in paired_map.items():
            paired_lifecycle_by_start[s_id] = (e_ev, label)
        coalesced_into.update(lc_coalesced)

    emitted_events = [ev for ev in ordered_events if ev.event_id not in coalesced_into]
    event_span_ids = {
        ev.event_id: to_otel_span_id(otlp_trace_id, ev.event_id) for ev in emitted_events
    }

    def _resolve_parent_span_id(raw_parent_id: str | None, self_event_id: str) -> str:
        cur = raw_parent_id
        seen: set[str] = set()
        while cur and cur in coalesced_into and cur not in seen:
            seen.add(cur)
            cur = coalesced_into[cur]
        if cur and cur != self_event_id and cur in event_span_ids:
            return event_span_ids[cur]
        return root_span_id

    def _find_enclosing_step_start(ev: Event) -> Event | None:
        cur = ev.parent_event_id
        seen: set[str] = set()
        while cur and cur in events_by_id and cur not in seen:
            seen.add(cur)
            ancestor = events_by_id[cur]
            if ancestor.type.lower() == "step.start":
                return ancestor
            cur = ancestor.parent_event_id
        return None

    retries_by_step: dict[str, int] = {}
    for ev in ordered_events:
        ev_type_l = ev.type.lower()
        if ev_type_l in _NON_GENERATION_MODEL_EVENTS or ev_type_l.endswith(".retry"):
            step_anc = _find_enclosing_step_start(ev)
            if step_anc is not None:
                retries_by_step[step_anc.event_id] = retries_by_step.get(step_anc.event_id, 0) + 1

    parsed_ts = {ev.event_id: _parse_iso_to_ns(ev.timestamp) for ev in ordered_events}
    first_valid_ns = next((parsed_ts[ev.event_id] for ev in ordered_events if parsed_ts[ev.event_id] is not None), None)
    if first_valid_ns is None:
        first_valid_ns = int(datetime.now(timezone.utc).timestamp() * 1_000_000_000)

    span_timings: list[tuple[int, int, str, dict[str, Any]]] = []
    cursor = first_valid_ns
    for ev in emitted_events:
        ev_type_l = ev.type.lower()
        obs_type = _map_observation_type(ev)
        extra_timing: dict[str, Any] = {}

        if ev.event_id in paired_result_by_call:
            res_ev = paired_result_by_call[ev.event_id]
            c_ts = parsed_ts[ev.event_id]
            r_ts = parsed_ts[res_ev.event_id]
            start = c_ts if c_ts is not None else (r_ts if r_ts is not None else cursor)
            if c_ts is not None and r_ts is not None and r_ts >= start:
                end = r_ts
                timing_source = "tool_call_to_result"
            elif c_ts is not None and r_ts is not None and r_ts < start:
                end = start
                timing_source = "tool_call_to_result_clock_skew"
            else:
                explicit = _explicit_end_ns(res_ev, start) or _explicit_end_ns(ev, start)
                if explicit is not None:
                    end, timing_source = explicit
                else:
                    end = start
                    timing_source = "tool_call_without_result_timestamp"
        elif ev.event_id in paired_lifecycle_by_start:
            end_ev, lc_label = paired_lifecycle_by_start[ev.event_id]
            s_ts = parsed_ts[ev.event_id]
            e_ts = parsed_ts[end_ev.event_id]
            start = s_ts if s_ts is not None else (e_ts if e_ts is not None else cursor)
            if s_ts is not None and e_ts is not None and e_ts >= start:
                end = e_ts
                timing_source = f"{lc_label}_start_to_end"
            elif s_ts is not None and e_ts is not None and e_ts < start:
                end = start
                timing_source = f"{lc_label}_clock_skew"
            else:
                explicit = _explicit_end_ns(end_ev, start) or _explicit_end_ns(ev, start)
                if explicit is not None:
                    end, timing_source = explicit
                else:
                    end = start
                    timing_source = f"{lc_label}_without_end_timestamp"
        elif obs_type == "generation":
            g_ts = parsed_ts[ev.event_id]
            base_start = g_ts if g_ts is not None else cursor
            explicit = _explicit_end_ns(ev, base_start)
            if explicit is not None:
                start = base_start
                end, timing_source = explicit
            elif g_ts is not None:
                step_ev = _find_enclosing_step_start(ev)
                step_ts = parsed_ts.get(step_ev.event_id) if step_ev is not None else None
                if step_ev is not None and step_ts is not None and step_ts <= g_ts:
                    start = step_ts
                    end = g_ts
                    timing_source = "enclosing-step-to-message"
                    extra_timing["enclosing_step_event_id"] = step_ev.event_id
                    extra_timing["timing_note"] = (
                        "Observed window from enclosing step.start to assistant message completion timestamp; "
                        "includes any step, retry, or provider overhead before completion."
                    )
                    retry_count = retries_by_step.get(step_ev.event_id, 0)
                    if retry_count > 0:
                        extra_timing["retry_count_in_step"] = retry_count
                        extra_timing["includes_retry_overhead"] = True
                else:
                    start = g_ts
                    end = g_ts
                    timing_source = "instant_unmeasured"
            else:
                start = cursor
                end = cursor
                timing_source = (
                    "missing_timestamp_anchored_to_trace_start"
                    if cursor == first_valid_ns
                    else "missing_timestamp_anchored_to_cursor"
                )
        else:
            raw_ts = parsed_ts[ev.event_id]
            start = raw_ts if raw_ts is not None else cursor
            explicit = _explicit_end_ns(ev, start)
            if explicit is not None:
                end, timing_source = explicit
            else:
                end = start
                if ev_type_l == "tool.call" and not _is_generic_single_tool_event(ev):
                    timing_source = "unmatched_call_instant"
                elif ev_type_l == "tool.result":
                    timing_source = "unmatched_result_instant"
                elif ev_type_l in ("step.start", "step.end", "turn.start", "turn.end"):
                    timing_source = "unmatched_lifecycle_instant"
                elif raw_ts is None:
                    timing_source = (
                        "missing_timestamp_anchored_to_trace_start"
                        if start == first_valid_ns
                        else "missing_timestamp_anchored_to_cursor"
                    )
                else:
                    timing_source = "instant_unmeasured"

        span_timings.append((start, end, timing_source, extra_timing))
        cursor = max(cursor, end)

    ev_start_ns = [item[0] for item in span_timings]
    ev_end_ns = [item[1] for item in span_timings]
    root_start = min(ev_start_ns) if ev_start_ns else first_valid_ns
    max_child_end = max(ev_end_ns, default=root_start)
    trace_dur_ms = clean_trace.metadata.get("duration_ms")
    if isinstance(trace_dur_ms, (int, float)) and not isinstance(trace_dur_ms, bool) and trace_dur_ms >= 0:
        meta_root_end = root_start + int(trace_dur_ms * 1_000_000)
        root_end = max(max_child_end, meta_root_end)
        root_timing_source = "trace_metadata_duration_ms" if meta_root_end >= max_child_end else "observed_child_span_bounds"
    else:
        root_end = max_child_end
        root_timing_source = "observed_child_span_bounds" if ev_end_ns else "instant_unmeasured"

    provenance = clean_trace.metadata.get("provenance")
    prov = provenance if isinstance(provenance, dict) else {}
    env_kind = str(prov.get("environment_kind") or environment_kind)
    trace_name = f"{experiment_id}:{clean_trace.task_id}:{clean_trace.agent_version}:t{clean_trace.trial_index}"
    tags = [
        "trace-attribution",
        f"exp:{experiment_id}",
        f"task:{clean_trace.task_id}",
        f"version:{clean_trace.agent_version}",
        env_kind,
        f"mapping:v{version}",
    ]
    if prov.get("kind"):
        tags.append(str(prov["kind"]))

    effective_passed, is_ungraded, _ = _evaluate_trace_pass(clean_trace)
    immutable_projection = version >= 3
    grading_identity = {} if immutable_projection else _extract_grading_identity(clean_trace)
    capture_grader_identity = _extract_capture_grader_identity(clean_trace) if immutable_projection else {}
    projected_obs_count = 1 + len(emitted_events)

    def _shared_trace_attrs(target: list[dict[str, Any]]) -> None:
        _append_attr(target, "langfuse.trace.name", trace_name)
        _append_attr(target, "langfuse.release", clean_trace.agent_version)
        _append_attr(target, "langfuse.version", clean_trace.agent_version)
        _append_attr(target, "langfuse.environment", env_kind)
        _append_attr(target, "langfuse.trace.tags", tags)
        if clean_trace.session_id:
            _append_attr(target, "langfuse.session.id", clean_trace.session_id)
        _append_attr(target, "langfuse.trace.metadata.experiment_id", experiment_id)
        _append_attr(target, "langfuse.trace.metadata.task_id", clean_trace.task_id)
        _append_attr(target, "langfuse.trace.metadata.agent_version", clean_trace.agent_version)
        _append_attr(target, "langfuse.trace.metadata.trial_index", clean_trace.trial_index)
        _append_attr(target, "langfuse.trace.metadata.local_trace_id", local_trace_id)
        _append_attr(target, "langfuse.trace.metadata.mapping_version", version)
        _append_attr(target, "langfuse.trace.metadata.projection_schema", projection_schema)
        _append_attr(target, "langfuse.trace.metadata.environment_kind", env_kind)
        _append_attr(target, "langfuse.trace.metadata.causal_status", "unverified")
        if prov.get("kind"):
            _append_attr(target, "langfuse.trace.metadata.provenance_kind", str(prov["kind"]))
        if prov.get("model"):
            _append_attr(target, "langfuse.trace.metadata.model", str(prov["model"]))
        if prov.get("harness"):
            _append_attr(target, "langfuse.trace.metadata.harness", str(prov["harness"]))
        if prov.get("harness_version"):
            _append_attr(target, "langfuse.trace.metadata.harness_version", str(prov["harness_version"]))
        if prov.get("provider"):
            _append_attr(target, "langfuse.trace.metadata.provider", str(prov["provider"]))
        if prov.get("raw_source"):
            _append_attr(target, "langfuse.trace.metadata.raw_source", str(prov["raw_source"]))
        if immutable_projection:
            for key, val in capture_grader_identity.items():
                _append_attr(target, f"langfuse.trace.metadata.{key}", val)
        else:
            for key in _GRADER_METADATA_KEYS:
                val = grading_identity.get(key)
                if val is not None:
                    _append_attr(target, f"langfuse.trace.metadata.{key}", val)
            if not is_ungraded:
                _append_attr(target, "langfuse.trace.metadata.passed", effective_passed)

    root_attrs: list[dict[str, Any]] = []
    _shared_trace_attrs(root_attrs)
    _append_attr(root_attrs, "langfuse.observation.type", "agent")
    _append_attr(root_attrs, "langfuse.observation.input", _serialize_io(clean_trace.metadata.get("input")))
    root_output = clean_trace.metadata.get("final_response")
    if root_output is None and clean_trace.final_state:
        root_output = clean_trace.final_state
    _append_attr(root_attrs, "langfuse.observation.output", _serialize_io(root_output))
    _append_attr(root_attrs, "langfuse.observation.metadata.mapping_version", version)
    _append_attr(root_attrs, "langfuse.observation.metadata.projection_schema", projection_schema)
    _append_attr(root_attrs, "langfuse.observation.metadata.event_count_raw", len(ordered_events))
    _append_attr(root_attrs, "langfuse.observation.metadata.projected_observation_count", projected_obs_count)
    _append_attr(root_attrs, "langfuse.observation.metadata.timing_source", root_timing_source)

    if clean_trace.error:
        root_level = "ERROR"
        root_status = {"code": 2, "message": clean_trace.error}
        _append_attr(root_attrs, "langfuse.observation.status_message", clean_trace.error)
    elif not immutable_projection and not is_ungraded and not effective_passed:
        root_level = "WARNING"
        root_status = {"code": 1}
    else:
        root_level = "DEFAULT"
        root_status = {"code": 1}
    _append_attr(root_attrs, "langfuse.observation.level", root_level)

    spans: list[dict[str, Any]] = [
        {
            "traceId": otlp_trace_id,
            "spanId": root_span_id,
            "name": trace_name,
            "kind": 1,
            "startTimeUnixNano": str(root_start),
            "endTimeUnixNano": str(root_end),
            "attributes": root_attrs,
            "status": root_status,
        }
    ]

    for ev, (start_ns, end_ns, timing_source, extra_timing) in zip(emitted_events, span_timings):
        ev_type_l = ev.type.lower()
        obs_type = _map_observation_type(ev)
        span_id = event_span_ids[ev.event_id]
        parent_span_id = _resolve_parent_span_id(ev.parent_event_id, ev.event_id)

        attrs: list[dict[str, Any]] = []
        _shared_trace_attrs(attrs)
        _append_attr(attrs, "langfuse.observation.type", obs_type)
        _append_attr(attrs, "langfuse.observation.metadata.local_event_id", ev.event_id)
        _append_attr(attrs, "langfuse.observation.metadata.event_type", ev.type)
        _append_attr(attrs, "langfuse.observation.metadata.event_source", ev.source)
        _append_attr(attrs, "langfuse.observation.metadata.seq", ev.seq)
        _append_attr(attrs, "langfuse.observation.metadata.timing_source", timing_source)
        _append_attr(attrs, "langfuse.observation.metadata.mapping_version", version)
        for tk, tv in extra_timing.items():
            _append_attr(attrs, f"langfuse.observation.metadata.{tk}", tv)

        span_name = ev.type
        inp: Any = None
        out: Any = None
        obs_level = "DEFAULT"
        span_status: dict[str, Any] = {"code": 1}
        status_message: str | None = None
        effective_outcome = str(ev.outcome)

        if ev.event_id in paired_result_by_call:
            res_ev = paired_result_by_call[ev.event_id]
            tool_name = (
                ev.payload.get("tool")
                or ev.payload.get("name")
                or res_ev.payload.get("tool")
                or res_ev.payload.get("name")
            )
            span_name = str(tool_name) if tool_name else ev.type
            inp = _extract_tool_input(ev)
            out = _extract_tool_output(res_ev)
            call_id = _non_empty_str(ev.payload.get("call_id")) or _non_empty_str(res_ev.payload.get("call_id"))
            if call_id is not None:
                _append_attr(attrs, "langfuse.observation.metadata.call_id", call_id)
            _append_attr(attrs, "langfuse.observation.metadata.local_event_ids", [ev.event_id, res_ev.event_id])
            _append_attr(attrs, "langfuse.observation.metadata.call_event_id", ev.event_id)
            _append_attr(attrs, "langfuse.observation.metadata.result_event_id", res_ev.event_id)
            _append_attr(attrs, "langfuse.observation.metadata.event_types", [ev.type, res_ev.type])
            _append_attr(attrs, "langfuse.observation.metadata.call_event_type", ev.type)
            _append_attr(attrs, "langfuse.observation.metadata.result_event_type", res_ev.type)
            _append_attr(attrs, "langfuse.observation.metadata.result_seq", res_ev.seq)
            _append_attr(attrs, "langfuse.observation.metadata.call_outcome", ev.outcome)
            _append_attr(attrs, "langfuse.observation.metadata.result_outcome", res_ev.outcome)

            if _is_error_event(res_ev):
                obs_level = "ERROR"
                status_message = _extract_error_message(res_ev)
                span_status = {"code": 2, "message": status_message}
                effective_outcome = str(res_ev.outcome) if str(res_ev.outcome).lower() in _ERROR_OUTCOMES else "error"
                _append_attr(attrs, "langfuse.observation.metadata.lifecycle_status", "error")
            elif _is_error_event(ev):
                obs_level = "ERROR"
                status_message = _extract_error_message(ev)
                span_status = {"code": 2, "message": status_message}
                effective_outcome = str(ev.outcome) if str(ev.outcome).lower() in _ERROR_OUTCOMES else "error"
                _append_attr(attrs, "langfuse.observation.metadata.lifecycle_status", "error")
            elif str(res_ev.outcome).lower() == "warning" or str(ev.outcome).lower() == "warning":
                obs_level = "WARNING"
                span_status = {"code": 1}
                effective_outcome = "warning"
                _append_attr(attrs, "langfuse.observation.metadata.lifecycle_status", "completed")
            else:
                obs_level = "DEFAULT"
                span_status = {"code": 1}
                effective_outcome = str(res_ev.outcome)
                _append_attr(attrs, "langfuse.observation.metadata.lifecycle_status", "completed")

        elif ev.event_id in paired_lifecycle_by_start:
            end_ev, lc_label = paired_lifecycle_by_start[ev.event_id]
            span_name = _lifecycle_span_name(ev, lc_label)
            inp = ev.payload if ev.payload else None
            out = end_ev.payload if end_ev.payload else None
            _append_attr(attrs, "langfuse.observation.metadata.local_event_ids", [ev.event_id, end_ev.event_id])
            _append_attr(attrs, "langfuse.observation.metadata.start_event_id", ev.event_id)
            _append_attr(attrs, "langfuse.observation.metadata.end_event_id", end_ev.event_id)
            _append_attr(attrs, "langfuse.observation.metadata.event_types", [ev.type, end_ev.type])
            _append_attr(attrs, "langfuse.observation.metadata.end_event_type", end_ev.type)
            _append_attr(attrs, "langfuse.observation.metadata.end_seq", end_ev.seq)
            _append_attr(attrs, "langfuse.observation.metadata.start_outcome", ev.outcome)
            _append_attr(attrs, "langfuse.observation.metadata.end_outcome", end_ev.outcome)

            if _is_error_event(end_ev):
                obs_level = "ERROR"
                status_message = _extract_error_message(end_ev)
                span_status = {"code": 2, "message": status_message}
                effective_outcome = str(end_ev.outcome) if str(end_ev.outcome).lower() in _ERROR_OUTCOMES else "error"
                _append_attr(attrs, "langfuse.observation.metadata.lifecycle_status", "error")
            elif _is_error_event(ev):
                obs_level = "ERROR"
                status_message = _extract_error_message(ev)
                span_status = {"code": 2, "message": status_message}
                effective_outcome = str(ev.outcome) if str(ev.outcome).lower() in _ERROR_OUTCOMES else "error"
                _append_attr(attrs, "langfuse.observation.metadata.lifecycle_status", "error")
            elif str(end_ev.outcome).lower() == "warning" or str(ev.outcome).lower() == "warning":
                obs_level = "WARNING"
                span_status = {"code": 1}
                effective_outcome = "warning"
                _append_attr(attrs, "langfuse.observation.metadata.lifecycle_status", "completed")
            else:
                effective_outcome = str(end_ev.outcome)
                _append_attr(attrs, "langfuse.observation.metadata.lifecycle_status", "completed")

        elif obs_type == "generation":
            inp, gen_input_meta = _extract_generation_input(ev, ordered_events)
            out = _extract_generation_output(ev)
            for mk, mv in gen_input_meta.items():
                _append_attr(attrs, f"langfuse.observation.metadata.{mk}", mv)
            model_name = (
                ev.payload.get("model")
                or prov.get("model")
                or clean_trace.environment_config.get("model")
            )
            if model_name:
                _append_attr(attrs, "langfuse.observation.model.name", str(model_name))
                _append_attr(attrs, "gen_ai.request.model", str(model_name))
            model_params = ev.payload.get("model_parameters") or clean_trace.environment_config.get("sampling")
            if isinstance(model_params, dict) and model_params:
                _append_attr(attrs, "langfuse.observation.model.parameters", model_params)
            usage_details = _normalize_usage_details(ev)
            if usage_details:
                _append_attr(attrs, "langfuse.observation.usage_details", usage_details)
                if "input" in usage_details:
                    _append_attr(attrs, "gen_ai.usage.input_tokens", usage_details["input"])
                if "output" in usage_details:
                    _append_attr(attrs, "gen_ai.usage.output_tokens", usage_details["output"])
            if _is_error_event(ev):
                obs_level = "ERROR"
                status_message = _extract_error_message(ev)
                span_status = {"code": 2, "message": status_message}
            elif str(ev.outcome).lower() == "warning":
                obs_level = "WARNING"
                span_status = {"code": 1}

        elif ev_type_l == "tool.call":
            tool_name = ev.payload.get("tool") or ev.payload.get("name")
            span_name = str(tool_name) if tool_name else ev.type
            inp = _extract_tool_input(ev)
            out = _extract_tool_output(ev)
            cid = _non_empty_str(ev.payload.get("call_id"))
            if cid is not None:
                _append_attr(attrs, "langfuse.observation.metadata.call_id", cid)
            _append_attr(attrs, "langfuse.observation.metadata.local_event_ids", [ev.event_id])
            _append_attr(attrs, "langfuse.observation.metadata.event_types", [ev.type])
            if _is_error_event(ev):
                obs_level = "ERROR"
                status_message = _extract_error_message(ev)
                span_status = {"code": 2, "message": status_message}
                _append_attr(attrs, "langfuse.observation.metadata.lifecycle_status", "error")
            elif _is_generic_single_tool_event(ev):
                _append_attr(attrs, "langfuse.observation.metadata.lifecycle_status", "single_event")
                if str(ev.outcome).lower() == "warning":
                    obs_level = "WARNING"
            else:
                _append_attr(attrs, "langfuse.observation.metadata.raw_outcome", ev.outcome)
                _append_attr(attrs, "langfuse.observation.metadata.lifecycle_status", "incomplete")
                _append_attr(attrs, "langfuse.observation.metadata.incomplete_reason", "missing tool.result")
                effective_outcome = "incomplete"
                obs_level = "WARNING"
                status_message = "unmatched tool.call (missing tool.result)"
                span_status = {"code": 0, "message": status_message}

        elif ev_type_l == "tool.result":
            tool_name = ev.payload.get("tool") or ev.payload.get("name")
            span_name = str(tool_name) if tool_name else ev.type
            inp = None
            out = _extract_tool_output(ev)
            cid = _non_empty_str(ev.payload.get("call_id"))
            if cid is not None:
                _append_attr(attrs, "langfuse.observation.metadata.call_id", cid)
            _append_attr(attrs, "langfuse.observation.metadata.local_event_ids", [ev.event_id])
            _append_attr(attrs, "langfuse.observation.metadata.event_types", [ev.type])
            _append_attr(attrs, "langfuse.observation.metadata.lifecycle_status", "incomplete")
            _append_attr(attrs, "langfuse.observation.metadata.incomplete_reason", "missing tool.call")
            if _is_error_event(ev):
                obs_level = "ERROR"
                status_message = _extract_error_message(ev)
                span_status = {"code": 2, "message": status_message}
                effective_outcome = str(ev.outcome) if str(ev.outcome).lower() in _ERROR_OUTCOMES else "error"
            else:
                _append_attr(attrs, "langfuse.observation.metadata.raw_outcome", ev.outcome)
                effective_outcome = "incomplete"
                obs_level = "WARNING"
                status_message = "unmatched tool.result (missing tool.call)"
                span_status = {"code": 0, "message": status_message}

        elif ev_type_l in ("step.start", "step.end", "turn.start", "turn.end"):
            inp, out = _extract_event_io(ev)
            _append_attr(attrs, "langfuse.observation.metadata.local_event_ids", [ev.event_id])
            _append_attr(attrs, "langfuse.observation.metadata.event_types", [ev.type])
            _append_attr(attrs, "langfuse.observation.metadata.lifecycle_status", "incomplete")
            missing_peer = "end event" if ev_type_l.endswith(".start") else "start event"
            _append_attr(attrs, "langfuse.observation.metadata.incomplete_reason", f"missing {missing_peer}")
            if _is_error_event(ev):
                obs_level = "ERROR"
                status_message = _extract_error_message(ev)
                span_status = {"code": 2, "message": status_message}
            else:
                _append_attr(attrs, "langfuse.observation.metadata.raw_outcome", ev.outcome)
                effective_outcome = "incomplete"
                obs_level = "WARNING"
                status_message = f"unmatched {ev.type} (missing {missing_peer})"
                span_status = {"code": 0, "message": status_message}

        else:
            tool_name = ev.payload.get("tool") or ev.payload.get("name")
            span_name = str(tool_name) if (obs_type == "tool" and tool_name) else ev.type
            inp, out = _extract_event_io(ev)
            if _is_error_event(ev):
                obs_level = "ERROR"
                status_message = _extract_error_message(ev)
                span_status = {"code": 2, "message": status_message}
            elif _is_retry_event(ev):
                obs_level = "WARNING"
                status_message = _extract_error_message(ev)
                span_status = {"code": 0, "message": status_message}
            elif str(ev.outcome).lower() == "warning":
                obs_level = "WARNING"
                span_status = {"code": 1}

        _append_attr(attrs, "langfuse.observation.input", _serialize_io(inp))
        _append_attr(attrs, "langfuse.observation.output", _serialize_io(out))
        _append_attr(attrs, "langfuse.observation.metadata.outcome", effective_outcome)
        _append_attr(attrs, "langfuse.observation.level", obs_level)
        if status_message is not None:
            _append_attr(attrs, "langfuse.observation.status_message", status_message)

        spans.append(
            {
                "traceId": otlp_trace_id,
                "spanId": span_id,
                "parentSpanId": parent_span_id,
                "name": span_name,
                "kind": 1,
                "startTimeUnixNano": str(start_ns),
                "endTimeUnixNano": str(end_ns),
                "attributes": attrs,
                "status": span_status,
            }
        )

    payload = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "trace-attribution"}},
                        {"key": "deployment.environment", "value": {"stringValue": env_kind}},
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {
                            "name": "trace-attribution.langfuse-live",
                            "version": _projection_scope_version(version),
                        },
                        "spans": spans,
                    }
                ],
            }
        ]
    }
    return otlp_trace_id, payload


def build_score_payload(
    trace: Trace,
    *,
    otlp_trace_id: str,
    experiment_id: str,
    environment_kind: str = "local_controlled_sandbox",
    mapping_version: int = OTLP_MAPPING_VERSION,
) -> dict[str, Any] | None:
    """Build deterministic grader score payload, returning None if trace is ungraded."""
    if not isinstance(trace.passed, bool):
        return None
    version = _validate_mapping_version(mapping_version)
    effective_passed, is_ungraded, warnings = _evaluate_trace_pass(trace)
    if is_ungraded:
        return None

    grader = trace.metadata.get("grader")
    assertions = grader.get("assertions") if isinstance(grader, dict) and isinstance(grader.get("assertions"), list) else []
    total = len(assertions)
    passed_count = sum(1 for a in assertions if isinstance(a, dict) and a.get("passed") is True)
    prov = trace.metadata.get("provenance") if isinstance(trace.metadata.get("provenance"), dict) else {}
    env_kind = str(prov.get("environment_kind") or environment_kind)
    score_name = "deterministic_grader_pass"
    comment = f"Deterministic assertions passed {passed_count}/{total}; causal_status=unverified"
    if warnings:
        comment += "; note=" + "; ".join(warnings[:2])

    grading_identity = _extract_grading_identity(trace)
    score_timestamp, revision_timestamp = _resolve_score_timestamps(trace)
    score_id = _deterministic_score_id(
        otlp_trace_id,
        score_name,
        grader_version=grading_identity.get("grader_version"),
        grader_code_sha256=grading_identity.get("grader_code_sha256"),
        grader_revision=grading_identity.get("grader_revision"),
        grading_revision=grading_identity.get("grading_revision"),
        revision_timestamp=revision_timestamp,
    )
    score_meta: dict[str, Any] = {
        "experiment_id": experiment_id,
        "task_id": trace.task_id,
        "agent_version": trace.agent_version,
        "trial_index": trace.trial_index,
        "local_trace_id": trace.trace_id,
        "mapping_version": version,
        "projection_schema": _projection_schema_name(version),
        "assertions_passed": passed_count,
        "assertions_total": total,
        "causal_status": "unverified",
    }
    for key in _GRADER_METADATA_KEYS:
        val = grading_identity.get(key)
        if val is not None:
            score_meta[key] = val

    payload: dict[str, Any] = {
        "id": score_id,
        "traceId": otlp_trace_id,
        "name": score_name,
        "value": 1.0 if effective_passed else 0.0,
        "dataType": "NUMERIC",
        "environment": env_kind,
        "comment": comment,
        "metadata": score_meta,
    }
    if score_timestamp is not None:
        payload["timestamp"] = score_timestamp
    return redact_value(payload)


_CREATE_SCORE_BATCH_RESULT_KEYS: frozenset[str] = frozenset({"accepted", "rejected", "errors"})


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _format_create_score_batch_errors(errors: list[dict[str, Any]], cfg: LangfuseConfig) -> str:
    parts: list[str] = []
    for item in errors[:5]:
        msg = item["message"].strip()
        parts.append(msg if msg else "(empty message)")
    return cfg.sanitize("; ".join(parts))[:300]


def _validate_create_score_batch_results(
    body: dict[str, Any],
    status: int,
    cfg: LangfuseConfig,
) -> str | None:
    """Validate official CreateScoreBatchResults ({accepted, rejected, errors:[{message}]}) and return failure message.

    Returns None when body does not carry the required CreateScoreBatchResults top-level fields.
    """
    accepted = body.get("accepted")
    rejected = body.get("rejected")
    errors = body.get("errors")
    if (
        "accepted" not in body
        or "rejected" not in body
        or "errors" not in body
        or not _is_non_negative_int(accepted)
        or not _is_non_negative_int(rejected)
        or not isinstance(errors, list)
    ):
        return None
    if not all(isinstance(item, dict) and isinstance(item.get("message"), str) for item in errors):
        return f"Score upload returned HTTP {status} with invalid errors schema (accepted={accepted}, rejected={rejected})"
    if errors:
        detail = _format_create_score_batch_errors(errors, cfg)
        return f"Score upload returned HTTP {status} (accepted={accepted}, rejected={rejected}): {detail}"
    return (
        f"Score upload returned HTTP {status} (accepted={accepted}, rejected={rejected}, errors=0); "
        f"treating HTTP {status} as failure"
    )


def _parse_score_upload_response(
    status: int,
    raw: bytes,
    expected_score_id: str,
    cfg: LangfuseConfig,
) -> tuple[bool, str | None]:
    """Parse POST /api/public/scores response against OpenAPI 202/207 schemas and legacy 200 object.

    Official OpenAPI schemas:
    - HTTP 202 CreateScoreBatchResponse: {"message": "Accepted"}
    - HTTP 207 CreateScoreBatchResults: {"accepted": int, "rejected": int, "errors": [{"message": str}]}
    HTTP 207 is always reported as failure with sanitized counts/errors and never auto-retried.
    """
    if not (200 <= status < 300):
        return False, f"Score upload failed with HTTP {status}: {_error_snippet(raw, cfg)}"

    has_body = bool(raw and raw.strip())
    if status == 207:
        if not has_body:
            return False, "Score upload returned HTTP 207 with empty body"
        try:
            body = _decode_json_body(raw, cfg)
        except LangfuseError as exc:
            return False, f"Score upload returned HTTP 207 with invalid JSON: {exc}"
        batch_err = _validate_create_score_batch_results(body, status, cfg)
        if batch_err is not None:
            return False, batch_err
        return False, f"Score upload returned HTTP 207 with unrecognized body: {_error_snippet(raw, cfg)}"

    if status == 202:
        if not has_body:
            return False, 'Score upload returned HTTP 202 with empty body (expected {"message": "Accepted"})'
        try:
            body = _decode_json_body(raw, cfg)
        except LangfuseError as exc:
            return False, f"Score upload returned HTTP 202 with invalid JSON: {exc}"
        if body.get("message") == "Accepted" and not (_CREATE_SCORE_BATCH_RESULT_KEYS & body.keys()):
            return True, None
        batch_err = _validate_create_score_batch_results(body, status, cfg)
        if batch_err is not None:
            return False, batch_err
        return False, f"Score upload returned HTTP 202 with unrecognized body: {_error_snippet(raw, cfg)}"

    if status == 200:
        if not has_body:
            return False, "Score upload returned HTTP 200 with empty body (expected legacy score id object)"
        try:
            body = _decode_json_body(raw, cfg)
        except LangfuseError as exc:
            return False, f"Score upload returned HTTP 200 with invalid JSON: {exc}"
        if _CREATE_SCORE_BATCH_RESULT_KEYS & body.keys():
            batch_err = _validate_create_score_batch_results(body, status, cfg)
            if batch_err is not None:
                return False, batch_err
            return False, f"Score upload returned HTTP 200 with unrecognized batch body: {_error_snippet(raw, cfg)}"
        resp_id = body.get("id")
        if isinstance(resp_id, str) and resp_id.strip():
            if resp_id == expected_score_id:
                return True, None
            return (
                False,
                f"Score upload HTTP 200 returned id={cfg.sanitize(resp_id)!r} != expected id={expected_score_id!r}",
            )
        return False, f"Score upload returned HTTP 200 with unrecognized body: {_error_snippet(raw, cfg)}"

    return False, f"Score upload returned unexpected HTTP {status}: {_error_snippet(raw, cfg)}"


def _score_values_match(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    if isinstance(expected, bool) or not isinstance(expected, (int, float)):
        return False
    return float(actual) == float(expected)


def _unpack_otel_attrs(span: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in span.get("attributes") or []:
        if not isinstance(item, dict) or not isinstance(item.get("key"), str):
            continue
        val_obj = item.get("value")
        if not isinstance(val_obj, dict):
            continue
        if "stringValue" in val_obj:
            out[item["key"]] = val_obj["stringValue"]
        elif "intValue" in val_obj:
            try:
                out[item["key"]] = int(val_obj["intValue"])
            except (TypeError, ValueError):
                out[item["key"]] = val_obj["intValue"]
        elif "doubleValue" in val_obj:
            out[item["key"]] = float(val_obj["doubleValue"])
        elif "boolValue" in val_obj:
            out[item["key"]] = bool(val_obj["boolValue"])
        elif "arrayValue" in val_obj and isinstance(val_obj["arrayValue"], dict):
            out[item["key"]] = [
                v.get("stringValue")
                for v in val_obj["arrayValue"].get("values", [])
                if isinstance(v, dict)
            ]
    return out


def _canonicalize_io(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
        if isinstance(parsed, (dict, list, int, float, bool)) or parsed is None:
            return json.dumps(parsed, ensure_ascii=False, sort_keys=True)
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _meta_scalar_matches(
    key: str,
    actual: Any,
    expected: Any,
    *,
    int_keys: frozenset[str],
    bool_keys: frozenset[str] = frozenset(),
) -> bool:
    if key in int_keys:
        if isinstance(actual, bool):
            return False
        if isinstance(actual, int):
            return actual == expected
        if isinstance(actual, str):
            return actual.strip() == str(expected)
        return False
    if key in bool_keys:
        if isinstance(actual, bool):
            return actual is expected
        if isinstance(actual, str):
            lowered = actual.strip().lower()
            if lowered == "true":
                return expected is True
            if lowered == "false":
                return expected is False
        return False
    return isinstance(actual, str) and actual == str(expected)


def _timestamps_close_ms(actual_raw: Any, expected_ns: int, *, tolerance_ns: int = 1_000_000) -> bool:
    actual_ns = _parse_iso_to_ns(actual_raw if isinstance(actual_raw, str) else None)
    if actual_ns is None:
        return False
    return abs(actual_ns - expected_ns) <= tolerance_ns


def _expected_spans_index(
    otlp_payload: dict[str, Any],
    *,
    otlp_trace_id: str,
    mapping_version: int,
) -> dict[str, dict[str, Any]]:
    spans = otlp_payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    meta_keys = (
        _COMPARED_IMMUTABLE_META_KEYS
        if mapping_version >= 3
        else (*_COMPARED_IMMUTABLE_META_KEYS, *_DYNAMIC_TRACE_GRADE_KEYS)
    )
    index: dict[str, dict[str, Any]] = {}
    for span in spans:
        attrs = _unpack_otel_attrs(span)
        span_id = span["spanId"]
        raw_parent = span.get("parentSpanId")
        parent_span_id = _non_empty_str(raw_parent) if isinstance(raw_parent, str) else None
        expected_meta: dict[str, Any] = {}
        for key in meta_keys:
            if key == "local_event_id" or key in ("event_count_raw", "projected_observation_count"):
                val = attrs.get(f"langfuse.observation.metadata.{key}")
            elif key == "mapping_version":
                val = attrs.get("langfuse.observation.metadata.mapping_version")
                if val is None:
                    val = attrs.get("langfuse.trace.metadata.mapping_version")
            elif key == "projection_schema":
                val = attrs.get("langfuse.observation.metadata.projection_schema")
                if val is None:
                    val = attrs.get("langfuse.trace.metadata.projection_schema")
            else:
                val = attrs.get(f"langfuse.trace.metadata.{key}")
            if val is not None:
                expected_meta[key] = val
        index[span_id] = {
            "span_id": span_id,
            "trace_id": span.get("traceId") or otlp_trace_id,
            "parent_span_id": parent_span_id,
            "name": span["name"],
            "type": str(attrs.get("langfuse.observation.type") or "SPAN").upper(),
            "level": str(attrs.get("langfuse.observation.level") or "DEFAULT").upper(),
            "status_message": attrs.get("langfuse.observation.status_message"),
            "version": attrs.get("langfuse.version"),
            "environment": attrs.get("langfuse.environment"),
            "model": attrs.get("langfuse.observation.model.name"),
            "input": _canonicalize_io(attrs.get("langfuse.observation.input")),
            "output": _canonicalize_io(attrs.get("langfuse.observation.output")),
            "start_time_ns": int(span["startTimeUnixNano"]),
            "end_time_ns": int(span["endTimeUnixNano"]),
            "metadata": expected_meta,
        }
    return index


def _extract_remote_model_mismatch(
    span_id: str,
    row: dict[str, Any],
    expected_model: Any,
) -> str | None:
    """Validate optional remote providedModelName/model against the projected model.

    Absent, None, and blank string values are treated as absent so non-generation spans accept
    model='' and a blank providedModelName falls back to a nonblank model field.
    """
    pmn_present = "providedModelName" in row and row["providedModelName"] is not None
    model_present = "model" in row and row["model"] is not None

    pmn_raw = row.get("providedModelName")
    if pmn_present and not isinstance(pmn_raw, str):
        return f"span {span_id}: providedModelName has non-string type {type(pmn_raw).__name__}"
    model_raw = row.get("model")
    if model_present and not isinstance(model_raw, str):
        return f"span {span_id}: model has non-string type {type(model_raw).__name__}"

    pmn_val = pmn_raw if (pmn_present and pmn_raw.strip()) else None
    model_val = model_raw if (model_present and model_raw.strip()) else None

    if pmn_val is not None:
        field_name, actual_val, display_val = "providedModelName", pmn_val, pmn_val
    elif model_val is not None:
        field_name, actual_val, display_val = "model", model_val, model_val
    elif model_present:
        field_name, actual_val, display_val = "model", None, model_raw
    elif pmn_present:
        field_name, actual_val, display_val = "providedModelName", None, pmn_raw
    else:
        field_name, actual_val, display_val = "model", None, None

    if expected_model is None:
        if actual_val is not None:
            return f"span {span_id}: {field_name}={display_val!r} != None"
        return None

    if actual_val != expected_model:
        return f"span {span_id}: {field_name}={display_val!r} != {expected_model!r}"
    return None


def _inspect_remote_observations(
    observations: list[dict[str, Any]],
    otlp_payload: dict[str, Any],
    *,
    otlp_trace_id: str,
    mapping_version: int,
) -> dict[str, Any]:
    """Compare remote v2 observations against the exact projected OTLP span set."""
    expected_by_id = _expected_spans_index(
        otlp_payload,
        otlp_trace_id=otlp_trace_id,
        mapping_version=mapping_version,
    )
    expected_count = len(expected_by_id)
    observed_count = len(observations)
    if observed_count == 0:
        return {
            "state": "empty",
            "expected_count": expected_count,
            "observed_count": 0,
            "unique_observed_count": 0,
            "duplicate_ids": [],
            "missing_ids": sorted(expected_by_id),
            "unexpected_ids": [],
            "mismatches": [],
            "reason": None,
        }

    by_id: dict[str, list[dict[str, Any]]] = {}
    mismatches: list[str] = []
    for idx, row in enumerate(observations):
        if not isinstance(row, dict):
            mismatches.append(f"observation[{idx}] is not an object")
            continue
        oid = _non_empty_str(row.get("id"))
        if oid is None:
            mismatches.append(f"observation[{idx}] missing non-empty id")
            continue
        by_id.setdefault(oid, []).append(row)

    duplicate_ids = sorted(oid for oid, rows in by_id.items() if len(rows) > 1)
    expected_ids = set(expected_by_id)
    actual_ids = set(by_id)
    missing_ids = sorted(expected_ids - actual_ids)
    unexpected_ids = sorted(actual_ids - expected_ids)

    checked_meta_keys = (
        _COMPARED_IMMUTABLE_META_KEYS
        if mapping_version >= 3
        else (*_COMPARED_IMMUTABLE_META_KEYS, *_DYNAMIC_TRACE_GRADE_KEYS)
    )

    for oid in sorted(expected_ids & actual_ids):
        exp = expected_by_id[oid]
        for row in by_id[oid]:
            if row.get("traceId") != exp["trace_id"]:
                mismatches.append(f"span {oid}: traceId={row.get('traceId')!r} != {exp['trace_id']!r}")
            act_type = _non_empty_str(row.get("type"))
            if act_type is None or act_type.upper() != exp["type"]:
                mismatches.append(f"span {oid}: type={row.get('type')!r} != {exp['type']!r}")
            raw_parent = row.get("parentObservationId")
            if raw_parent is not None and not isinstance(raw_parent, str):
                mismatches.append(f"span {oid}: parentObservationId has non-string type {type(raw_parent).__name__}")
            else:
                act_parent = _non_empty_str(raw_parent) if isinstance(raw_parent, str) else None
                if act_parent != exp["parent_span_id"]:
                    mismatches.append(
                        f"span {oid}: parentObservationId={act_parent!r} != {exp['parent_span_id']!r}"
                    )
            if row.get("name") != exp["name"]:
                mismatches.append(f"span {oid}: name={row.get('name')!r} != {exp['name']!r}")
            if "version" in row and row["version"] != exp["version"]:
                mismatches.append(f"span {oid}: version={row['version']!r} != {exp['version']!r}")
            if "environment" in row and row["environment"] != exp["environment"]:
                mismatches.append(f"span {oid}: environment={row['environment']!r} != {exp['environment']!r}")
            if "level" in row:
                act_level = _non_empty_str(row["level"])
                if act_level is None or act_level.upper() != exp["level"]:
                    mismatches.append(f"span {oid}: level={row['level']!r} != {exp['level']!r}")
            if "statusMessage" in row:
                act_sm = row["statusMessage"]
                if exp["status_message"] is None:
                    if act_sm not in (None, ""):
                        mismatches.append(f"span {oid}: statusMessage={act_sm!r} != None")
                elif act_sm != exp["status_message"]:
                    mismatches.append(f"span {oid}: statusMessage={act_sm!r} != {exp['status_message']!r}")
            model_mismatch = _extract_remote_model_mismatch(oid, row, exp["model"])
            if model_mismatch is not None:
                mismatches.append(model_mismatch)
            if "startTime" in row:
                if not _timestamps_close_ms(row["startTime"], exp["start_time_ns"]):
                    mismatches.append(f"span {oid}: startTime={row['startTime']!r} does not match expected start")
            if "endTime" in row:
                if row["endTime"] is None:
                    if exp["end_time_ns"] != exp["start_time_ns"]:
                        mismatches.append(f"span {oid}: endTime=None for non-instant span")
                elif not _timestamps_close_ms(row["endTime"], exp["end_time_ns"]):
                    mismatches.append(f"span {oid}: endTime={row['endTime']!r} does not match expected end")
            if "input" in row:
                act_in = _canonicalize_io(row["input"])
                if act_in != exp["input"]:
                    mismatches.append(f"span {oid}: input differs from expected projection")
            if "output" in row:
                act_out = _canonicalize_io(row["output"])
                if act_out != exp["output"]:
                    mismatches.append(f"span {oid}: output differs from expected projection")
            row_meta = row.get("metadata")
            if isinstance(row_meta, dict):
                if mapping_version >= 3:
                    for dyn_key in _DYNAMIC_TRACE_GRADE_KEYS:
                        if dyn_key in row_meta and row_meta[dyn_key] is not None:
                            mismatches.append(
                                f"span {oid}: unexpected dynamic v3 trace metadata key {dyn_key!r}"
                            )
                for key in checked_meta_keys:
                    if key not in row_meta:
                        continue
                    act_val = row_meta[key]
                    exp_val = exp["metadata"].get(key)
                    if exp_val is None:
                        if act_val is not None:
                            mismatches.append(f"span {oid}: metadata.{key}={act_val!r} != None")
                    elif not _meta_scalar_matches(
                        key,
                        act_val,
                        exp_val,
                        int_keys=_INT_META_KEYS,
                        bool_keys=_BOOL_META_KEYS,
                    ):
                        mismatches.append(f"span {oid}: metadata.{key}={act_val!r} != {exp_val!r}")
            elif row_meta is not None:
                mismatches.append(f"span {oid}: metadata is not an object")

    is_exact = (
        observed_count == expected_count
        and not duplicate_ids
        and not missing_ids
        and not unexpected_ids
        and not mismatches
    )
    reason: str | None = None
    if not is_exact:
        parts: list[str] = [
            f"Expected {expected_count} projected observation(s), got {observed_count}"
        ]
        if duplicate_ids:
            sample = ", ".join(duplicate_ids[:5])
            parts.append(f"duplicate_ids={len(duplicate_ids)} [{sample}]")
        if missing_ids:
            sample = ", ".join(missing_ids[:5])
            parts.append(f"missing_ids={len(missing_ids)} [{sample}]")
        if unexpected_ids:
            sample = ", ".join(unexpected_ids[:5])
            parts.append(f"unexpected_ids={len(unexpected_ids)} [{sample}]")
        if mismatches:
            sample = "; ".join(mismatches[:5])
            parts.append(f"mismatches={len(mismatches)} ({sample})")
        reason = "; ".join(parts)

    return {
        "state": "exact_match" if is_exact else "mismatch",
        "expected_count": expected_count,
        "observed_count": observed_count,
        "unique_observed_count": len(actual_ids),
        "duplicate_ids": duplicate_ids,
        "missing_ids": missing_ids,
        "unexpected_ids": unexpected_ids,
        "mismatches": mismatches,
        "reason": reason,
    }


def _validate_flat_score_trace_id(raw_trace_id: Any, expected_trace_id: str) -> str | None:
    if not isinstance(raw_trace_id, str):
        return f"traceId has non-string type {type(raw_trace_id).__name__}"
    if raw_trace_id != expected_trace_id:
        return f"traceId={raw_trace_id!r} != {expected_trace_id!r}"
    return None


def _validate_score_subject(subject: Any, expected_trace_id: str) -> str | None:
    if not isinstance(subject, dict):
        return f"subject has invalid type {type(subject).__name__} (expected object)"
    if "kind" not in subject or subject["kind"] is None:
        return "subject.kind missing"
    kind = subject["kind"]
    if not isinstance(kind, str):
        return f"subject.kind has non-string type {type(kind).__name__}"
    if kind != "trace":
        return f"subject.kind={kind!r} != 'trace'"
    if "id" not in subject or subject["id"] is None:
        return "subject.id missing"
    subject_id = subject["id"]
    if not isinstance(subject_id, str):
        return f"subject.id has non-string type {type(subject_id).__name__}"
    if subject_id != expected_trace_id:
        return f"subject.id={subject_id!r} != {expected_trace_id!r}"
    if "traceId" in subject and subject["traceId"] is not None:
        nested_err = _validate_flat_score_trace_id(subject["traceId"], expected_trace_id)
        if nested_err is not None:
            return f"subject.{nested_err}"
    return None


def _verify_fetched_score(
    scores: list[dict[str, Any]],
    expected_score: dict[str, Any],
    *,
    expected_trace_id: str,
) -> tuple[bool, str | None]:
    """Verify fetched v3 score matches expected id, trace binding, name, value, and provided metadata."""
    expected_id = expected_score["id"]
    expected_name = expected_score["name"]
    expected_value = expected_score["value"]
    expected_meta = expected_score.get("metadata") if isinstance(expected_score.get("metadata"), dict) else {}

    matched = [row for row in scores if isinstance(row, dict) and row.get("id") == expected_id]
    if not matched:
        return False, f"Expected score id={expected_id!r} not found in v3 scores (got {len(scores)} score(s))"

    mismatches: list[str] = []
    for row in matched:
        has_subject = "subject" in row
        has_flat_trace_id = "traceId" in row and row["traceId"] is not None
        if not has_subject and not has_flat_trace_id:
            mismatches.append("missing subject (and no legacy traceId)")
        else:
            if has_subject:
                subj_err = _validate_score_subject(row["subject"], expected_trace_id)
                if subj_err is not None:
                    mismatches.append(subj_err)
            if has_flat_trace_id:
                flat_err = _validate_flat_score_trace_id(row["traceId"], expected_trace_id)
                if flat_err is not None:
                    mismatches.append(flat_err)
        if row.get("name") != expected_name:
            mismatches.append(f"name={row.get('name')!r} != {expected_name!r}")
        if not _score_values_match(row.get("value"), expected_value):
            mismatches.append(f"value={row.get('value')!r} != {expected_value!r}")
        if "dataType" in row and row["dataType"] is not None and row["dataType"] != expected_score.get("dataType"):
            mismatches.append(f"dataType={row.get('dataType')!r} != {expected_score.get('dataType')!r}")
        if "environment" in row and row["environment"] is not None and expected_score.get("environment") is not None:
            if row["environment"] != expected_score.get("environment"):
                mismatches.append(f"environment={row.get('environment')!r} != {expected_score.get('environment')!r}")
        if "timestamp" in row and row["timestamp"] is not None and expected_score.get("timestamp") is not None:
            exp_ts_ns = _parse_iso_to_ns(expected_score["timestamp"])
            if exp_ts_ns is not None and not _timestamps_close_ms(row["timestamp"], exp_ts_ns):
                mismatches.append(f"timestamp={row.get('timestamp')!r} != {expected_score.get('timestamp')!r}")

        actual_meta = row.get("metadata")
        for key in _GRADER_METADATA_KEYS:
            exp_val = expected_meta.get(key)
            if exp_val is None:
                continue
            if not isinstance(actual_meta, dict):
                mismatches.append(f"metadata missing for expected {key}={exp_val!r}")
                break
            act_val = actual_meta.get(key)
            if not _meta_scalar_matches(key, act_val, exp_val, int_keys=_SCORE_INT_META_KEYS):
                mismatches.append(f"metadata.{key}={act_val!r} != {exp_val!r}")
        if isinstance(actual_meta, dict):
            for key in _SCORE_OPTIONAL_META_KEYS:
                if key not in actual_meta or actual_meta[key] is None:
                    continue
                exp_val = expected_meta.get(key)
                if exp_val is None:
                    continue
                if not _meta_scalar_matches(key, actual_meta[key], exp_val, int_keys=_SCORE_INT_META_KEYS):
                    mismatches.append(f"metadata.{key}={actual_meta[key]!r} != {exp_val!r}")

    if mismatches:
        return False, f"Score verification mismatch for id={expected_id!r}: {'; '.join(mismatches)}"
    return True, None


def fetch_project_id(
    cfg: LangfuseConfig,
    *,
    timeout: float = 15.0,
    http_request: HttpRequestFn = _default_http_request,
) -> str:
    """Resolve the active Langfuse project id via GET /api/public/projects."""
    headers = {
        "Authorization": cfg.basic_auth_header(),
        "Accept": "application/json",
    }
    try:
        status, raw = http_request("GET", f"{cfg.base_url}/api/public/projects", headers, None, timeout)
    except (OSError, urllib.error.URLError, TimeoutError) as exc:
        raise LangfuseError(f"Project lookup network error: {cfg.sanitize(str(exc))}") from exc
    if not (200 <= status < 300):
        raise LangfuseError(
            f"Project lookup failed with HTTP {status}: {_error_snippet(raw, cfg)}"
        )
    data = _decode_json_body(raw, cfg)
    projects = data.get("data")
    if not isinstance(projects, list) or not projects or not isinstance(projects[0], dict):
        raise LangfuseError("Project lookup returned no projects for configured credentials")
    project_id = projects[0].get("id")
    if not isinstance(project_id, str) or not project_id.strip():
        raise LangfuseError("Project lookup returned missing project id")
    return project_id.strip()


def fetch_trace_export(
    cfg: LangfuseConfig,
    otlp_trace_id: str,
    *,
    timeout: float = 20.0,
    max_pages: int = 10,
    strict_scores: bool = True,
    http_request: HttpRequestFn = _default_http_request,
) -> dict[str, Any]:
    """Fetch complete v2 observations page(s) and v3 scores for a trace from Langfuse."""
    headers = {
        "Authorization": cfg.basic_auth_header(),
        "Accept": "application/json",
    }
    all_observations: list[dict[str, Any]] = []
    cursor: str | None = None
    seen_obs_cursors: set[str] = set()
    last_meta: dict[str, Any] = {}
    obs_complete = False
    for _ in range(max(1, max_pages)):
        params = {
            "traceId": otlp_trace_id,
            "fields": "core,basic,time,io,metadata,model,usage,metrics,trace_context",
            "limit": "100",
        }
        if cursor:
            params["cursor"] = cursor
        qs = urllib.parse.urlencode(params)
        url = f"{cfg.base_url}/api/public/v2/observations?{qs}"
        try:
            status, raw = http_request("GET", url, headers, None, timeout)
        except _NETWORK_EXC_TYPES as exc:
            raise LangfuseError(f"Observations fetch network error: {cfg.sanitize(str(exc))}") from exc
        if not (200 <= status < 300):
            raise LangfuseError(
                f"Observations fetch failed with HTTP {status}: {_error_snippet(raw, cfg)}"
            )
        page = _decode_json_body(raw, cfg)
        rows = page.get("data")
        if not isinstance(rows, list):
            raise LangfuseError("Observations fetch returned non-list data field")
        all_observations.extend(r for r in rows if isinstance(r, dict))
        meta = page.get("meta")
        last_meta = dict(meta) if isinstance(meta, dict) else {}
        next_cursor = last_meta.get("cursor")
        if not next_cursor or (isinstance(next_cursor, str) and not next_cursor.strip()):
            last_meta["cursor"] = None
            obs_complete = True
            break
        cursor_str = str(next_cursor).strip()
        if cursor_str in seen_obs_cursors:
            raise LangfuseError(f"Observations pagination cursor repeated: {cfg.sanitize(cursor_str)}")
        seen_obs_cursors.add(cursor_str)
        cursor = cursor_str
    if not obs_complete:
        raise LangfuseError(
            f"Observations pagination exceeded max_pages={max(1, max_pages)} with remaining cursor"
        )

    scores: list[dict[str, Any]] = []
    score_cursor: str | None = None
    score_page = 1
    seen_score_cursors: set[str] = set()
    scores_complete = False
    try:
        for _ in range(max(1, max_pages)):
            score_params: dict[str, str] = {
                "traceId": otlp_trace_id,
                "fields": "details,subject",
                "limit": "100",
            }
            if score_cursor:
                score_params["cursor"] = score_cursor
            elif score_page > 1:
                score_params["page"] = str(score_page)
            scores_url = f"{cfg.base_url}/api/public/v3/scores?{urllib.parse.urlencode(score_params)}"
            s_status, s_raw = http_request("GET", scores_url, headers, None, timeout)
            if not (200 <= s_status < 300):
                raise LangfuseError(
                    f"Scores fetch failed with HTTP {s_status}: {_error_snippet(s_raw, cfg)}"
                )
            s_body = _decode_json_body(s_raw, cfg)
            s_rows = s_body.get("data")
            if not isinstance(s_rows, list):
                raise LangfuseError("Scores fetch returned non-list data field")
            scores.extend(r for r in s_rows if isinstance(r, dict))
            s_meta = s_body.get("meta") if isinstance(s_body.get("meta"), dict) else {}
            next_s_cursor = s_meta.get("cursor")
            if next_s_cursor and not (isinstance(next_s_cursor, str) and not next_s_cursor.strip()):
                c_str = str(next_s_cursor).strip()
                if c_str in seen_score_cursors:
                    raise LangfuseError(f"Scores pagination cursor repeated: {cfg.sanitize(c_str)}")
                seen_score_cursors.add(c_str)
                score_cursor = c_str
                continue
            total_pages = s_meta.get("totalPages")
            if isinstance(total_pages, int) and not isinstance(total_pages, bool) and score_page < total_pages:
                score_page += 1
                continue
            scores_complete = True
            break
        if not scores_complete:
            raise LangfuseError(
                f"Scores pagination exceeded max_pages={max(1, max_pages)} before completion"
            )
    except _NETWORK_EXC_TYPES as exc:
        if strict_scores:
            raise LangfuseError(f"Scores fetch network error: {cfg.sanitize(str(exc))}") from exc
        scores = []
    except LangfuseError:
        if strict_scores:
            raise
        scores = []

    return {
        "data": all_observations,
        "meta": last_meta,
        "scores": scores,
    }


def _find_latest_matching_record(
    prior_meta: Any,
    *,
    otlp_trace_id: str,
    mapping_version: int,
    score_id: str | None = None,
) -> dict[str, Any] | None:
    if not isinstance(prior_meta, dict):
        return None
    candidates: list[dict[str, Any]] = [prior_meta]
    raw_history = prior_meta.get("upload_history")
    if isinstance(raw_history, list):
        candidates.extend(reversed([item for item in raw_history if isinstance(item, dict)]))
    for entry in candidates:
        if entry.get("trace_id") != otlp_trace_id:
            continue
        if entry.get("mapping_version", 1) != mapping_version:
            continue
        if score_id is not None:
            if entry.get("score_id") != score_id and entry.get("attempted_score_id") != score_id:
                continue
        return entry
    return None


def _find_uncertain_span_receipt(
    prior_meta: Any,
    *,
    otlp_trace_id: str,
    mapping_version: int,
) -> dict[str, Any] | None:
    entry = _find_latest_matching_record(
        prior_meta,
        otlp_trace_id=otlp_trace_id,
        mapping_version=mapping_version,
    )
    if entry is None:
        return None
    if entry.get("uploaded") is True:
        return None
    if entry.get("span_post_uncertain") is True or entry.get("upload_state") == "uncertain":
        return entry
    return None


def _find_uncertain_score_receipt(
    prior_meta: Any,
    *,
    otlp_trace_id: str,
    mapping_version: int,
    score_id: str,
) -> dict[str, Any] | None:
    entry = _find_latest_matching_record(
        prior_meta,
        otlp_trace_id=otlp_trace_id,
        mapping_version=mapping_version,
        score_id=score_id,
    )
    if entry is None:
        return None
    if entry.get("score_uploaded") is True and entry.get("score_id") == score_id:
        return None
    if entry.get("score_post_uncertain") is True:
        return entry
    return None


def _merge_upload_history(
    prev_meta: Any,
    new_record: dict[str, Any],
) -> dict[str, Any]:
    """Preserve prior cloud upload records in upload_history when mapping version, trace, or score changes."""
    merged = redact_value(dict(new_record))
    if not isinstance(prev_meta, dict):
        return merged

    history: list[dict[str, Any]] = []
    raw_history = prev_meta.get("upload_history")
    if isinstance(raw_history, list):
        history = [dict(item) for item in raw_history if isinstance(item, dict)]

    prev_snapshot = {k: v for k, v in prev_meta.items() if k != "upload_history"}
    prev_trace_id = prev_snapshot.get("trace_id")
    if isinstance(prev_trace_id, str) and prev_trace_id.strip():
        prev_version = prev_snapshot.get("mapping_version", 1)
        new_version = merged.get("mapping_version", OTLP_MAPPING_VERSION)
        prev_score_key = prev_snapshot.get("score_id") or prev_snapshot.get("attempted_score_id")
        new_score_key = merged.get("score_id") or merged.get("attempted_score_id")
        if (prev_trace_id, prev_version, prev_score_key) != (merged.get("trace_id"), new_version, new_score_key):
            if "mapping_version" not in prev_snapshot:
                prev_snapshot["mapping_version"] = prev_version
            dedup_key = (
                prev_snapshot.get("trace_id"),
                prev_snapshot.get("mapping_version"),
                prev_snapshot.get("score_id") or prev_snapshot.get("attempted_score_id"),
                prev_snapshot.get("uploaded_at"),
            )
            existing_keys = {
                (
                    item.get("trace_id"),
                    item.get("mapping_version"),
                    item.get("score_id") or item.get("attempted_score_id"),
                    item.get("uploaded_at"),
                )
                for item in history
            }
            if dedup_key not in existing_keys:
                history.append(prev_snapshot)

    if history:
        merged["upload_history"] = redact_value(history)
    return merged


def _append_error(record: dict[str, Any], message: str) -> None:
    existing = record.get("error")
    record["error"] = f"{existing}; {message}" if existing else message


def _reconcile_trace_read_only(
    cfg: LangfuseConfig,
    otlp_trace_id: str,
    otlp_payload: dict[str, Any],
    *,
    mapping_version: int,
    timeout: float,
    attempts: int,
    delay_s: float,
    http_request: HttpRequestFn,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Bounded read-only reconciliation returning (exported, obs_info, last_fetch_error)."""
    last_exported: dict[str, Any] | None = None
    last_info: dict[str, Any] | None = None
    last_err: str | None = None
    total = max(1, attempts)
    for attempt in range(total):
        try:
            exported = fetch_trace_export(
                cfg,
                otlp_trace_id,
                timeout=timeout,
                http_request=http_request,
            )
        except LangfuseError as exc:
            last_err = cfg.sanitize(str(exc))
        else:
            last_exported = exported
            last_err = None
            last_info = _inspect_remote_observations(
                exported.get("data") or [],
                otlp_payload,
                otlp_trace_id=otlp_trace_id,
                mapping_version=mapping_version,
            )
            if last_info["state"] in ("exact_match", "mismatch"):
                return last_exported, last_info, None
        if attempt < total - 1 and delay_s > 0:
            time.sleep(delay_s)
    return last_exported, last_info, last_err


def _reconcile_score_read_only(
    cfg: LangfuseConfig,
    otlp_trace_id: str,
    score_payload: dict[str, Any],
    *,
    timeout: float,
    attempts: int,
    delay_s: float,
    http_request: HttpRequestFn,
) -> tuple[str, dict[str, Any] | None, str | None]:
    """Bounded read-only score check returning (state, exported, detail).

    state is one of: 'exact_match', 'mismatch', 'absent', 'fetch_error'.
    """
    last_exported: dict[str, Any] | None = None
    last_err: str | None = None
    total = max(1, attempts)
    expected_id = score_payload["id"]
    for attempt in range(total):
        try:
            exported = fetch_trace_export(
                cfg,
                otlp_trace_id,
                timeout=timeout,
                http_request=http_request,
            )
        except LangfuseError as exc:
            last_err = cfg.sanitize(str(exc))
        else:
            last_exported = exported
            last_err = None
            scores = exported.get("scores") or []
            matched = [row for row in scores if isinstance(row, dict) and row.get("id") == expected_id]
            if matched:
                ok, err = _verify_fetched_score(scores, score_payload, expected_trace_id=otlp_trace_id)
                if ok:
                    return "exact_match", last_exported, None
                return "mismatch", last_exported, cfg.sanitize(err or "score mismatch")
        if attempt < total - 1 and delay_s > 0:
            time.sleep(delay_s)
    if last_err is not None:
        return "fetch_error", last_exported, last_err
    return "absent", last_exported, None


def upload_trace(
    trace: Trace,
    *,
    cfg: LangfuseConfig,
    project_id: str,
    experiment_id: str,
    environment_kind: str = "local_controlled_sandbox",
    mapping_version: int = OTLP_MAPPING_VERSION,
    timeout: float = 30.0,
    verify: bool = False,
    verify_retries: int = 3,
    verify_delay_s: float = 1.5,
    prior_langfuse_meta: dict[str, Any] | None = None,
    on_attempt_receipt: Callable[[dict[str, Any]], None] | None = None,
    http_request: HttpRequestFn = _default_http_request,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Upload or safely reuse a single real Trace and sync its deterministic score.

    Performs read-only remote preflight before any span POST because Langfuse traces/observations
    are immutable. Returns (status_record, optional_fetched_export).
    """
    version = _validate_mapping_version(mapping_version)
    projection_schema = _projection_schema_name(version)
    otlp_trace_id, otlp_payload = build_otlp_payload(
        trace,
        experiment_id=experiment_id,
        environment_kind=environment_kind,
        mapping_version=version,
    )
    projected_obs_count = len(otlp_payload["resourceSpans"][0]["scopeSpans"][0]["spans"])
    local_trace_id = trace.trace_id or f"{trace.task_id}:{trace.agent_version}:t{trace.trial_index}"
    cloud_url = f"{cfg.base_url}/project/{project_id}/traces/{otlp_trace_id}"
    now_iso = datetime.now(timezone.utc).isoformat()
    raw_prov = trace.metadata.get("provenance")
    provenance = redact_value(dict(raw_prov)) if isinstance(raw_prov, dict) else {}
    grading_identity = _extract_grading_identity(trace)
    score_payload = build_score_payload(
        trace,
        otlp_trace_id=otlp_trace_id,
        experiment_id=experiment_id,
        environment_kind=environment_kind,
        mapping_version=version,
    )

    status_record: dict[str, Any] = {
        "trace_id": otlp_trace_id,
        "local_trace_id": local_trace_id,
        "project_id": project_id,
        "mapping_version": version,
        "projection_schema": projection_schema,
        "provenance": provenance,
        "url": None,
        "uploaded": False,
        "reused": False,
        "action": "pending",
        "upload_state": "pending",
        "trace_action": "pending",
        "score_action": "pending" if score_payload is not None else "skipped_ungraded",
        "score_uploaded": False,
        "score_reused": False,
        "score_id": None,
        "attempted_score_id": None,
        "score_timestamp": score_payload.get("timestamp") if score_payload is not None else None,
        "score_http_status": None,
        "span_post_attempted": False,
        "span_post_count": 0,
        "span_post_uncertain": False,
        "score_post_attempted": False,
        "score_post_count": 0,
        "score_post_uncertain": False,
        "reconciliation_note": None,
        "verified": None,
        "raw_event_count": len(trace.events),
        "expected_observation_count": projected_obs_count,
        "observation_count": 0,
        "score_count": 0,
        "protocol": "otlp_http_json_v4",
        "uploaded_at": now_iso,
        "error": None,
    }
    for key in _GRADER_METADATA_KEYS:
        val = grading_identity.get(key)
        if val is not None:
            status_record[key] = val

    uncertain_span_receipt = _find_uncertain_span_receipt(
        prior_langfuse_meta,
        otlp_trace_id=otlp_trace_id,
        mapping_version=version,
    )
    uncertain_score_receipt = (
        _find_uncertain_score_receipt(
            prior_langfuse_meta,
            otlp_trace_id=otlp_trace_id,
            mapping_version=version,
            score_id=score_payload["id"],
        )
        if score_payload is not None
        else None
    )

    # 1. Read-only preflight before any span POST.
    try:
        preflight_export = fetch_trace_export(
            cfg,
            otlp_trace_id,
            timeout=timeout,
            http_request=http_request,
        )
    except LangfuseError as exc:
        err_msg = cfg.sanitize(str(exc))
        if uncertain_span_receipt is not None:
            status_record["action"] = "blocked_uncertain"
            status_record["upload_state"] = "uncertain"
            status_record["trace_action"] = "uncertain"
            status_record["span_post_uncertain"] = True
            status_record["score_action"] = "skipped_trace_not_ready" if score_payload is not None else "skipped_ungraded"
            status_record["error"] = (
                f"Preflight read failed with saved uncertain span receipt for trace_id={otlp_trace_id} "
                f"(mapping_version={version}): {err_msg}; refusing to auto-resend."
            )
        else:
            status_record["action"] = "failed_preflight"
            status_record["upload_state"] = "failed"
            status_record["trace_action"] = "failed"
            status_record["score_action"] = "skipped_trace_not_ready" if score_payload is not None else "skipped_ungraded"
            status_record["error"] = f"Preflight read failed before span POST: {err_msg}"
        if verify:
            status_record["verified"] = False
        return status_record, None

    preflight_obs = preflight_export.get("data") or []
    preflight_scores = preflight_export.get("scores") or []
    status_record["observation_count"] = len(preflight_obs)
    status_record["score_count"] = len(preflight_scores)

    preflight_info = _inspect_remote_observations(
        preflight_obs,
        otlp_payload,
        otlp_trace_id=otlp_trace_id,
        mapping_version=version,
    )
    active_export: dict[str, Any] | None = preflight_export
    active_scores: list[dict[str, Any]] = preflight_scores
    preflight_state = preflight_info["state"]

    if preflight_state == "mismatch":
        status_record["action"] = "blocked_preflight"
        status_record["upload_state"] = "mismatch"
        status_record["trace_action"] = "blocked"
        status_record["score_action"] = "skipped_trace_not_ready" if score_payload is not None else "skipped_ungraded"
        status_record["error"] = (
            f"Preflight mismatch blocked span POST for trace_id={otlp_trace_id} "
            f"(mapping_version={version}): {cfg.sanitize(preflight_info['reason'] or 'incompatible remote spans')}"
        )
        if verify:
            status_record["verified"] = False
        return status_record, preflight_export

    if preflight_state == "exact_match":
        status_record["uploaded"] = True
        status_record["reused"] = True
        status_record["url"] = cloud_url
        status_record["upload_state"] = "reused"
        status_record["trace_action"] = "reused"
        status_record["action"] = "reused"
        if uncertain_span_receipt is not None:
            status_record["reconciliation_note"] = (
                "Prior uncertain span receipt resolved by read-only preflight exact match; zero span POST."
            )
    else:
        # Preflight confirmed 0 observations remotely.
        if uncertain_span_receipt is not None:
            status_record["action"] = "blocked_uncertain"
            status_record["upload_state"] = "uncertain"
            status_record["trace_action"] = "uncertain"
            status_record["span_post_uncertain"] = True
            status_record["score_action"] = "skipped_trace_not_ready" if score_payload is not None else "skipped_ungraded"
            status_record["error"] = (
                f"Saved uncertain span upload receipt exists for trace_id={otlp_trace_id} "
                f"(mapping_version={version}) and preflight returned 0 observations; refusing to "
                "auto-resend because async ingestion absence may still be unknown. Verify in Langfuse "
                "before clearing the uncertain receipt or using a new mapping version."
            )
            if verify:
                status_record["verified"] = False
            return status_record, preflight_export

        # Durable best-effort pre-POST receipt before attempting span ingestion.
        attempt_receipt = dict(status_record)
        attempt_receipt["action"] = "uncertain_upload"
        attempt_receipt["upload_state"] = "uncertain"
        attempt_receipt["trace_action"] = "uncertain"
        attempt_receipt["span_post_attempted"] = True
        attempt_receipt["span_post_count"] = 1
        attempt_receipt["span_post_uncertain"] = True
        attempt_receipt["error"] = (
            f"OTLP span POST attempted for trace_id={otlp_trace_id} (mapping_version={version}); "
            "outcome not yet confirmed. Reconcile read-only before retrying."
        )
        if on_attempt_receipt is not None:
            on_attempt_receipt(attempt_receipt)

        trace_headers = {
            "Authorization": cfg.basic_auth_header(),
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-langfuse-ingestion-version": "4",
            "langfuse-project-id": project_id,
        }
        trace_body = json.dumps(otlp_payload, ensure_ascii=False).encode("utf-8")
        status_record["span_post_attempted"] = True
        status_record["span_post_count"] = 1
        send_err: str | None = None
        ambiguous_send = False
        try:
            http_status, raw = http_request(
                "POST",
                f"{cfg.base_url}/api/public/otel/v1/traces",
                trace_headers,
                trace_body,
                timeout,
            )
        except PreSendNetworkError as exc:
            if _is_proven_pre_send_error(exc):
                status_record["action"] = "failed_presend"
                status_record["upload_state"] = "failed_presend"
                status_record["trace_action"] = "failed_presend"
                status_record["span_post_count"] = 0
                status_record["span_post_uncertain"] = False
                status_record["score_action"] = (
                    "skipped_trace_not_ready" if score_payload is not None else "skipped_ungraded"
                )
                status_record["reconciliation_note"] = (
                    f"Proven unsent ({exc.phase}); no HTTP request bytes sent; "
                    "safe to retry after read-only preflight."
                )
                status_record["error"] = (
                    f"OTLP upload failed before request send ({exc.phase}): "
                    f"{cfg.sanitize(str(exc))}; safe to retry after read-only preflight."
                )
                if verify:
                    status_record["verified"] = False
                return status_record, None
            send_err = f"OTLP upload network error: {cfg.sanitize(str(exc))}"
            ambiguous_send = True
        except _NETWORK_EXC_TYPES as exc:
            send_err = f"OTLP upload network error: {cfg.sanitize(str(exc))}"
            ambiguous_send = True
        else:
            if http_status in _AMBIGUOUS_HTTP_STATUSES:
                send_err = f"OTLP upload failed with HTTP {http_status}: {_error_snippet(raw, cfg)}"
                ambiguous_send = True
            elif not (200 <= http_status < 300):
                status_record["action"] = "failed_upload"
                status_record["upload_state"] = "failed"
                status_record["trace_action"] = "failed"
                status_record["score_action"] = "skipped_trace_not_ready" if score_payload is not None else "skipped_ungraded"
                status_record["error"] = (
                    f"OTLP upload failed with HTTP {http_status}: {_error_snippet(raw, cfg)}"
                )
                if verify:
                    status_record["verified"] = False
                return status_record, None
            elif raw:
                try:
                    resp_obj = _decode_json_body(raw, cfg)
                    partial = resp_obj.get("partialSuccess")
                    if isinstance(partial, dict):
                        rejected = partial.get("rejectedSpans")
                        if isinstance(rejected, (int, float)) and rejected > 0:
                            msg = partial.get("errorMessage") or f"rejectedSpans={rejected}"
                            status_record["action"] = "failed_upload"
                            status_record["upload_state"] = "partial_rejected"
                            status_record["trace_action"] = "failed"
                            status_record["span_post_uncertain"] = True
                            status_record["score_action"] = (
                                "skipped_trace_not_ready" if score_payload is not None else "skipped_ungraded"
                            )
                            status_record["error"] = (
                                f"OTLP partial rejection: {cfg.sanitize(str(msg))}; "
                                "marked uncertain so retry reconciles read-only before any resend."
                            )
                            if verify:
                                status_record["verified"] = False
                            return status_record, None
                except LangfuseError:
                    pass

        if ambiguous_send:
            reconcile_attempts = max(1, verify_retries) if verify else 1
            rec_export, rec_info, rec_err = _reconcile_trace_read_only(
                cfg,
                otlp_trace_id,
                otlp_payload,
                mapping_version=version,
                timeout=timeout,
                attempts=reconcile_attempts,
                delay_s=verify_delay_s,
                http_request=http_request,
            )
            if rec_export is not None:
                active_export = rec_export
                active_scores = rec_export.get("scores") or []
                status_record["observation_count"] = len(rec_export.get("data") or [])
                status_record["score_count"] = len(active_scores)
            if rec_info is not None and rec_info["state"] == "exact_match":
                status_record["uploaded"] = True
                status_record["url"] = cloud_url
                status_record["upload_state"] = "reconciled"
                status_record["trace_action"] = "reconciled"
                status_record["action"] = "reconciled_after_timeout"
                status_record["span_post_uncertain"] = False
                status_record["reconciliation_note"] = (
                    f"Recovered after ambiguous span POST ({send_err}) via read-only exact match."
                )
            elif rec_info is not None and rec_info["state"] == "mismatch":
                status_record["action"] = "blocked_after_ambiguous_upload"
                status_record["upload_state"] = "mismatch"
                status_record["trace_action"] = "blocked"
                status_record["span_post_uncertain"] = True
                status_record["score_action"] = "skipped_trace_not_ready" if score_payload is not None else "skipped_ungraded"
                status_record["error"] = (
                    f"{send_err}; read-only reconciliation found mismatch: "
                    f"{cfg.sanitize(rec_info['reason'] or 'incompatible remote spans')}"
                )
                if verify:
                    status_record["verified"] = False
                return status_record, active_export
            else:
                detail = (
                    f"reconciliation read failed: {rec_err}"
                    if rec_err
                    else f"reconciliation observed {status_record['observation_count']} observation(s)"
                )
                status_record["action"] = "uncertain_upload"
                status_record["upload_state"] = "uncertain"
                status_record["trace_action"] = "uncertain"
                status_record["span_post_uncertain"] = True
                status_record["score_action"] = "skipped_trace_not_ready" if score_payload is not None else "skipped_ungraded"
                status_record["error"] = (
                    f"{send_err}; {detail}; outcome uncertain, saved uncertain receipt and "
                    "will not auto-resend spans on retry because absence may still be unknown."
                )
                if verify:
                    status_record["verified"] = False
                return status_record, active_export
        else:
            status_record["uploaded"] = True
            status_record["url"] = cloud_url
            status_record["upload_state"] = "uploaded"
            status_record["trace_action"] = "uploaded"
            status_record["action"] = "uploaded"
            active_export = None

    # 2. Score preflight check and optional POST (never re-POST existing exact match or mismatch).
    if score_payload is not None:
        expected_score_id = score_payload["id"]
        matched_scores = [
            row for row in active_scores if isinstance(row, dict) and row.get("id") == expected_score_id
        ]
        if matched_scores:
            score_ok, score_verify_err = _verify_fetched_score(
                active_scores,
                score_payload,
                expected_trace_id=otlp_trace_id,
            )
            if score_ok:
                status_record["score_uploaded"] = True
                status_record["score_reused"] = True
                status_record["score_id"] = expected_score_id
                status_record["score_action"] = "reused"
                if uncertain_score_receipt is not None:
                    note = "Prior uncertain score receipt resolved by exact remote score match; zero score POST."
                    existing_note = status_record.get("reconciliation_note")
                    status_record["reconciliation_note"] = f"{existing_note}; {note}" if existing_note else note
            else:
                status_record["score_uploaded"] = False
                status_record["score_action"] = "blocked_mismatch"
                _append_error(
                    status_record,
                    f"Existing score mismatch blocked score POST: {cfg.sanitize(score_verify_err or 'mismatch')}",
                )
        elif uncertain_score_receipt is not None:
            status_record["score_uploaded"] = False
            status_record["score_action"] = "blocked_uncertain"
            status_record["score_post_uncertain"] = True
            status_record["attempted_score_id"] = expected_score_id
            _append_error(
                status_record,
                f"Saved uncertain score receipt exists for score_id={expected_score_id!r} and score is absent "
                "on read-only preflight; refusing to auto-resend because async ingestion absence may still be unknown.",
            )
        else:
            score_attempt_receipt = dict(status_record)
            score_attempt_receipt["score_post_attempted"] = True
            score_attempt_receipt["score_post_count"] = 1
            score_attempt_receipt["score_post_uncertain"] = True
            score_attempt_receipt["attempted_score_id"] = expected_score_id
            score_attempt_receipt["score_action"] = "uncertain"
            score_attempt_receipt["error"] = (
                f"Score POST attempted for score_id={expected_score_id!r}; outcome not yet confirmed."
            )
            if on_attempt_receipt is not None:
                on_attempt_receipt(score_attempt_receipt)

            score_headers = {
                "Authorization": cfg.basic_auth_header(),
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
            # Current Langfuse OpenAPI expects CreateScoresRequest (JSON array of CreateScoreRequest).
            score_body = json.dumps([score_payload], ensure_ascii=False).encode("utf-8")
            status_record["score_post_attempted"] = True
            status_record["score_post_count"] = 1
            status_record["attempted_score_id"] = expected_score_id
            score_send_err: str | None = None
            score_ambiguous = False
            try:
                s_status, s_raw = http_request(
                    "POST",
                    f"{cfg.base_url}/api/public/scores",
                    score_headers,
                    score_body,
                    timeout,
                )
            except PreSendNetworkError as exc:
                if _is_proven_pre_send_error(exc):
                    status_record["score_uploaded"] = False
                    status_record["score_reused"] = False
                    status_record["score_id"] = None
                    status_record["score_action"] = "failed_presend"
                    status_record["score_post_count"] = 0
                    status_record["score_post_uncertain"] = False
                    note = (
                        f"Score upload proven unsent ({exc.phase}); no HTTP request bytes sent; "
                        "safe to retry after read-only preflight."
                    )
                    existing_note = status_record.get("reconciliation_note")
                    status_record["reconciliation_note"] = f"{existing_note}; {note}" if existing_note else note
                    _append_error(
                        status_record,
                        f"Score upload failed before request send ({exc.phase}): "
                        f"{cfg.sanitize(str(exc))}; safe to retry after read-only preflight.",
                    )
                else:
                    score_send_err = f"Score upload network error: {cfg.sanitize(str(exc))}"
                    score_ambiguous = True
            except _NETWORK_EXC_TYPES as exc:
                score_send_err = f"Score upload network error: {cfg.sanitize(str(exc))}"
                score_ambiguous = True
            else:
                status_record["score_http_status"] = s_status
                if s_status in _AMBIGUOUS_HTTP_STATUSES:
                    score_send_err = f"Score upload failed with HTTP {s_status}: {_error_snippet(s_raw, cfg)}"
                    score_ambiguous = True
                else:
                    ok, score_err = _parse_score_upload_response(
                        s_status,
                        s_raw,
                        expected_score_id,
                        cfg,
                    )
                    if ok:
                        status_record["score_uploaded"] = True
                        status_record["score_id"] = expected_score_id
                        status_record["score_action"] = "uploaded"
                        if status_record["trace_action"] == "reused":
                            status_record["action"] = "reused_score_uploaded"
                    else:
                        status_record["score_uploaded"] = False
                        status_record["score_action"] = "failed"
                        _append_error(status_record, score_err or "Score upload failed")

            if score_ambiguous:
                s_rec_state, s_rec_export, s_rec_detail = _reconcile_score_read_only(
                    cfg,
                    otlp_trace_id,
                    score_payload,
                    timeout=timeout,
                    attempts=max(1, verify_retries) if verify else 1,
                    delay_s=verify_delay_s,
                    http_request=http_request,
                )
                if s_rec_export is not None:
                    active_export = s_rec_export
                    active_scores = s_rec_export.get("scores") or []
                    status_record["observation_count"] = len(s_rec_export.get("data") or [])
                    status_record["score_count"] = len(active_scores)
                if s_rec_state == "exact_match":
                    status_record["score_uploaded"] = True
                    status_record["score_id"] = expected_score_id
                    status_record["score_action"] = "reconciled"
                    status_record["score_post_uncertain"] = False
                    note = f"Recovered score after ambiguous POST ({score_send_err}) via read-only exact match."
                    existing_note = status_record.get("reconciliation_note")
                    status_record["reconciliation_note"] = f"{existing_note}; {note}" if existing_note else note
                    if status_record["trace_action"] == "reused":
                        status_record["action"] = "reused_score_uploaded"
                elif s_rec_state == "mismatch":
                    status_record["score_uploaded"] = False
                    status_record["score_action"] = "blocked_mismatch"
                    status_record["score_post_uncertain"] = False
                    _append_error(
                        status_record,
                        f"{score_send_err}; reconciliation found score mismatch: {s_rec_detail}",
                    )
                else:
                    status_record["score_uploaded"] = False
                    status_record["score_action"] = "uncertain"
                    status_record["score_post_uncertain"] = True
                    extra = f"reconciliation read failed: {s_rec_detail}" if s_rec_detail else "score still absent"
                    _append_error(
                        status_record,
                        f"{score_send_err}; {extra}; saved uncertain score receipt and will not auto-resend.",
                    )

    # 3. Verification (skip redundant GETs when preflight already proved full exact match with zero POSTs).
    fetched_export: dict[str, Any] | None = active_export
    if verify:
        verified = False
        last_verify_error: str | None = None
        if status_record["span_post_count"] == 0 and status_record["score_post_count"] == 0:
            if score_payload is None or status_record["score_action"] == "reused":
                verified = True
                fetched_export = preflight_export
            else:
                fetched_export = preflight_export
                last_verify_error = "Score was not uploaded or matched; score verification incomplete"
        elif score_payload is not None and not status_record["score_uploaded"]:
            if fetched_export is None:
                try:
                    exported = fetch_trace_export(
                        cfg,
                        otlp_trace_id,
                        timeout=timeout,
                        http_request=http_request,
                    )
                except LangfuseError as exc:
                    last_verify_error = cfg.sanitize(str(exc))
                else:
                    status_record["observation_count"] = len(exported.get("data") or [])
                    status_record["score_count"] = len(exported.get("scores") or [])
                    fetched_export = exported
                    last_verify_error = "Score upload did not succeed; score verification skipped"
            else:
                last_verify_error = "Score upload did not succeed; score verification skipped"
        else:
            attempts = max(1, verify_retries)
            for attempt in range(attempts):
                try:
                    exported = fetch_trace_export(
                        cfg,
                        otlp_trace_id,
                        timeout=timeout,
                        http_request=http_request,
                    )
                except LangfuseError as exc:
                    last_verify_error = cfg.sanitize(str(exc))
                else:
                    obs = exported.get("data") or []
                    scores = exported.get("scores") or []
                    status_record["observation_count"] = len(obs)
                    status_record["score_count"] = len(scores)
                    fetched_export = exported
                    obs_info = _inspect_remote_observations(
                        obs,
                        otlp_payload,
                        otlp_trace_id=otlp_trace_id,
                        mapping_version=version,
                    )
                    if obs_info["state"] != "exact_match":
                        last_verify_error = cfg.sanitize(
                            obs_info["reason"]
                            or f"Expected {projected_obs_count} projected observation(s), got {len(obs)}"
                        )
                    elif score_payload is None:
                        verified = True
                        last_verify_error = None
                        break
                    else:
                        score_ok, score_verify_err = _verify_fetched_score(
                            scores,
                            score_payload,
                            expected_trace_id=otlp_trace_id,
                        )
                        if score_ok:
                            verified = True
                            last_verify_error = None
                            break
                        last_verify_error = cfg.sanitize(score_verify_err or "Score verification failed")
                if attempt < attempts - 1 and verify_delay_s > 0:
                    time.sleep(verify_delay_s)
        status_record["verified"] = verified
        if not verified and last_verify_error:
            _append_error(status_record, last_verify_error)

    return status_record, fetched_export


def upload_experiment(
    experiment_dir: str | Path,
    *,
    cfg: LangfuseConfig | None = None,
    mapping_version: int = OTLP_MAPPING_VERSION,
    verify: bool = False,
    verify_retries: int = 3,
    verify_delay_s: float = 1.5,
    update_metadata: bool = True,
    export_dir: str | Path | None = None,
    timeout: float = 30.0,
    http_request: HttpRequestFn = _default_http_request,
) -> dict[str, Any]:
    """Upload or safely reuse all real traces in an experiment directory to Langfuse."""
    version = _validate_mapping_version(mapping_version)
    projection_schema = _projection_schema_name(version)
    exp_path = Path(experiment_dir).resolve()
    if not exp_path.exists() or not exp_path.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {exp_path}")

    lock: ExperimentLock | None = None
    if update_metadata:
        lock = ExperimentLock(exp_path, exp_path.name)
        try:
            lock.acquire()
        except ExperimentLockError as exc:
            raise LangfuseError(redact_text(str(exc))) from exc

    try:
        experiment_id = exp_path.name
        environment_kind = "local_controlled_sandbox"
        meta_path = exp_path / META_FILENAME
        if meta_path.exists():
            meta = read_json(meta_path)
            if isinstance(meta, dict):
                if isinstance(meta.get("id"), str) and meta["id"].strip():
                    experiment_id = meta["id"].strip()
                prov = meta.get("provenance")
                if isinstance(prov, dict) and prov.get("environment_kind"):
                    environment_kind = str(prov["environment_kind"])

        runs_dir = exp_path / RUNS_DIRNAME
        run_files: list[Path] = []
        if runs_dir.exists() and runs_dir.is_dir():
            run_files = [
                p
                for p in sorted(runs_dir.iterdir(), key=lambda x: x.name)
                if not _is_ignored_filename(p.name) and p.suffix.lower() == ".json" and p.is_file()
            ]

        if not run_files:
            return {
                "status": "no_traces",
                "experiment_id": experiment_id,
                "mapping_version": version,
                "projection_schema": projection_schema,
                "trace_count": 0,
                "uploaded_count": 0,
                "span_posted_count": 0,
                "reused_count": 0,
                "score_posted_count": 0,
                "score_reused_count": 0,
                "uncertain_count": 0,
                "failed_count": 0,
                "verified_count": 0,
                "results": [],
                "message": f"No real trace JSON files found under {runs_dir.name}/; nothing uploaded.",
            }

        resolved_cfg = cfg if cfg is not None else LangfuseConfig.from_env()
        project_id = fetch_project_id(resolved_cfg, timeout=timeout, http_request=http_request)

        results: list[dict[str, Any]] = []
        uploaded_count = 0
        span_posted_count = 0
        reused_count = 0
        score_posted_count = 0
        score_reused_count = 0
        uncertain_count = 0
        failed_count = 0
        verified_count = 0
        export_root = Path(export_dir).resolve() if export_dir is not None else None

        for run_file in run_files:
            try:
                raw_dict = read_json(run_file)
                if not isinstance(raw_dict, dict):
                    raise ValueError("Trace file must contain a JSON object")
                trace = load_trace(run_file)
            except (OSError, ValueError) as exc:
                failed_count += 1
                results.append(
                    {
                        "file": run_file.name,
                        "uploaded": False,
                        "reused": False,
                        "action": "failed_malformed",
                        "verified": False,
                        "error": resolved_cfg.sanitize(f"Malformed trace file: {exc}"),
                    }
                )
                continue

            raw_meta = raw_dict.get("metadata")
            orig_prev_lf = (
                raw_meta.get("langfuse")
                if isinstance(raw_meta, dict) and isinstance(raw_meta.get("langfuse"), dict)
                else None
            )

            def _persist_lf_record(target_record: dict[str, Any]) -> None:
                updated_doc = dict(raw_dict)
                updated_meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
                updated_meta["langfuse"] = _merge_upload_history(orig_prev_lf, target_record)
                updated_doc["metadata"] = updated_meta
                _atomic_write_json(run_file, updated_doc, redact=False)

            record, exported = upload_trace(
                trace,
                cfg=resolved_cfg,
                project_id=project_id,
                experiment_id=experiment_id,
                environment_kind=environment_kind,
                mapping_version=version,
                timeout=timeout,
                verify=verify,
                verify_retries=verify_retries,
                verify_delay_s=verify_delay_s,
                prior_langfuse_meta=orig_prev_lf,
                on_attempt_receipt=_persist_lf_record if update_metadata else None,
                http_request=http_request,
            )
            if record["uploaded"] and not record["error"]:
                uploaded_count += 1
            else:
                failed_count += 1
            if record.get("reused") is True:
                reused_count += 1
            span_posted_count += int(record.get("span_post_count", 0) or 0)
            score_posted_count += int(record.get("score_post_count", 0) or 0)
            if record.get("score_reused") is True:
                score_reused_count += 1
            if record.get("span_post_uncertain") is True or record.get("score_post_uncertain") is True:
                uncertain_count += 1
            if record.get("verified") is True:
                verified_count += 1

            if update_metadata:
                _persist_lf_record(record)

            if export_root is not None and exported is not None and record.get("uploaded") is True:
                safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", record["local_trace_id"]).strip("._-") or record["trace_id"]
                export_name = f"{safe_stem}.langfuse-v{version}.json"
                _atomic_write_json(export_root / export_name, exported, redact=True)

            results.append(redact_value(record))

        return {
            "status": "completed" if failed_count == 0 else "partial_or_failed",
            "experiment_id": experiment_id,
            "project_id": project_id,
            "mapping_version": version,
            "projection_schema": projection_schema,
            "trace_count": len(run_files),
            "uploaded_count": uploaded_count,
            "span_posted_count": span_posted_count,
            "reused_count": reused_count,
            "score_posted_count": score_posted_count,
            "score_reused_count": score_reused_count,
            "uncertain_count": uncertain_count,
            "failed_count": failed_count,
            "verified_count": verified_count,
            "results": results,
        }
    finally:
        if lock is not None:
            lock.release()
