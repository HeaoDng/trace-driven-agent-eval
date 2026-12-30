"""Localhost HTTP server for live experiments, trace exploration, and Codex import (stdlib only)."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import mimetypes
import os
import re
import socket
import tempfile
import threading
from collections import Counter
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from .agent_adapter import load_agent_trace
from .annotations import (
    delete_annotation,
    export_annotations_jsonl,
    list_active_annotations,
    summarize_annotations,
    upsert_annotation,
)
from .experiments import (
    ExperimentFormatError,
    assemble_experiment,
    is_safe_identifier,
    list_experiments,
    read_redacted_raw_jsonl,
    resolve_experiment_dir,
    resolve_raw_trace_path,
    strip_private_reasoning,
)
from .io import read_json, redact_text, redact_value

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
CODEX_IMPORT_ENDPOINT = "/api/traces/import/codex"
ANNOTATIONS_ENDPOINT = "/api/annotations"
ANNOTATIONS_DELETE_ENDPOINT = "/api/annotations/delete"
ANNOTATIONS_EXPORT_ENDPOINT = "/api/annotations/export"
MAX_ANNOTATION_BODY_BYTES = 1024 * 1024
CODEX_IMPORTS_DIRNAME = "imports"
MAX_CODEX_IMPORT_BODY_BYTES = 20 * 1024 * 1024
MAX_CODEX_IMPORT_CONTENT_BYTES = 16 * 1024 * 1024
_MAX_TRACE_BODY_CACHE_BYTES = 32 * 1024 * 1024
_MAX_TRACE_BODY_CACHE_ITEMS = 16
_ALLOWED_IMPORT_EXTS: frozenset[str] = frozenset({".jsonl", ".ndjson", ".json"})
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PII_REDACTION_MARKERS: tuple[str, ...] = (
    "[REDACTED_EMAIL]",
    "[REDACTED_PHONE]",
    "[REDACTED_ID_CARD]",
    "[REDACTED_CARD]",
)

_MIME_OVERRIDES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".ico": "image/x-icon",
    ".txt": "text/plain; charset=utf-8",
}

_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)


def default_web_dir() -> Path:
    return Path(__file__).resolve().parent / "web"


def _has_traversal_syntax(raw_path: str) -> bool:
    lower = raw_path.lower()
    if "\x00" in raw_path or "\\" in raw_path:
        return True
    if "%2f" in lower or "%5c" in lower or "%00" in lower or "%2e%2e" in lower:
        return True
    segments = [seg for seg in raw_path.split("/") if seg]
    for seg in segments:
        if seg in (".", ".."):
            return True
    return False


def _guess_content_type(path: Path) -> str:
    override = _MIME_OVERRIDES.get(path.suffix.lower())
    if override:
        return override
    guessed, _ = mimetypes.guess_type(str(path))
    if not guessed:
        return "application/octet-stream"
    if guessed.startswith("text/"):
        return f"{guessed}; charset=utf-8"
    return guessed


def _resolve_static_file(web_dir: Path, rel_path: str) -> Path:
    base = web_dir.resolve()
    if _has_traversal_syntax(rel_path):
        raise ValueError("Invalid static asset path")
    decoded = unquote(rel_path).lstrip("/")
    if not decoded:
        decoded = "index.html"
    if _has_traversal_syntax(decoded):
        raise ValueError("Invalid static asset path")
    parts = [p for p in decoded.split("/") if p]
    if not parts or any(p in (".", "..") or ":" in p for p in parts):
        raise ValueError("Invalid static asset path")
    target = (base.joinpath(*parts)).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError("Static path escapes web root") from exc
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(decoded)
    return target


def _resolve_trace_file(data_dir: Path, rel_path: str) -> Path:
    """Resolve a canonical Trace JSON file below the configured data directory."""
    if not rel_path or _has_traversal_syntax(rel_path):
        raise ValueError("Invalid trace path")
    decoded = unquote(rel_path).lstrip("/")
    if not decoded or _has_traversal_syntax(decoded):
        raise ValueError("Invalid trace path")
    parts = [part for part in decoded.split("/") if part]
    if not parts or any(part in (".", "..") or ":" in part for part in parts):
        raise ValueError("Invalid trace path")
    if not parts[-1].lower().endswith(".json"):
        raise ValueError("Trace path must point to a .json file")
    base = data_dir.resolve()
    target = (base.joinpath(*parts)).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError("Trace path escapes data directory") from exc
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(decoded)
    return target


def _is_loopback_ip(raw_ip: str) -> bool:
    clean = raw_ip.strip()
    if "%" in clean:
        clean = clean.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(clean)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return addr.is_loopback


def _parse_host_header(raw_host: str) -> tuple[str | None, int | None]:
    host = raw_host.strip()
    if not host:
        return None, None
    try:
        parsed = urlsplit(f"//{host}")
        hostname = parsed.hostname.lower() if parsed.hostname else None
        port = parsed.port
    except ValueError:
        return None, None
    return hostname, port


def _validate_import_filename(raw_name: Any) -> str:
    if not isinstance(raw_name, str):
        raise ValueError("filename must be a string")
    name = raw_name.strip()
    if not name or len(name) > 255:
        raise ValueError("Invalid filename length")
    if _has_traversal_syntax(name) or "/" in name or "\\" in name or ":" in name:
        raise ValueError("Invalid filename: path separators or traversal are not allowed")
    if any(ord(ch) < 32 for ch in name):
        raise ValueError("Invalid filename: control characters are not allowed")
    if name in (".", "..") or Path(name).name != name:
        raise ValueError("Invalid filename")
    ext = Path(name).suffix.lower()
    if ext not in _ALLOWED_IMPORT_EXTS:
        raise ValueError("Unsupported file extension; expected .jsonl, .ndjson, or .json")
    return name


def _sanitize_import_stem(raw: str, fallback: str = "codex-trace") -> str:
    cleaned = _SAFE_STEM_RE.sub("-", raw.strip()).strip(".-_")
    if not cleaned:
        return fallback
    return cleaned[:96]


def _derive_import_task_id(raw_task_id: Any, filename: str, session_id: str | None) -> str:
    if raw_task_id is not None:
        if not isinstance(raw_task_id, str):
            raise ValueError("task_id must be a string")
        stripped = raw_task_id.strip()
        if stripped:
            return redact_text(stripped)[:128]
    stem = _sanitize_import_stem(Path(filename).stem, fallback="")
    if stem:
        return stem
    if session_id:
        return _sanitize_import_stem(session_id, fallback="codex-import")
    return "codex-import"


def _count_redactions(trace_dict: dict[str, Any]) -> dict[str, int]:
    reasoning_events = 0
    secret_count = 0
    pii_count = 0

    events = trace_dict.get("events")
    if isinstance(events, list):
        for ev in events:
            if not isinstance(ev, dict):
                continue
            ev_type = str(ev.get("type") or "").strip().lower()
            payload = ev.get("payload")
            is_reasoning_placeholder = (
                ev_type in ("agent.reasoning", "reasoning")
                or (
                    isinstance(payload, dict)
                    and payload.get("redacted") is True
                    and payload.get("reason") == "private_reasoning_stripped"
                )
            )
            if is_reasoning_placeholder:
                reasoning_events += 1

    def _scan(value: Any) -> None:
        nonlocal secret_count, pii_count
        if isinstance(value, str):
            if "[REDACTED]" in value:
                secret_count += value.count("[REDACTED]")
            for marker in _PII_REDACTION_MARKERS:
                if marker in value:
                    pii_count += value.count(marker)
            return
        if isinstance(value, list):
            for item in value:
                _scan(item)
            return
        if isinstance(value, dict):
            for val in value.values():
                _scan(val)

    _scan(trace_dict)
    return {
        "reasoning_events": reasoning_events,
        "secret_count": secret_count,
        "pii_count": pii_count,
        "total": reasoning_events + secret_count + pii_count,
    }


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _build_trace_list_entry(relative: str, payload: Any) -> dict[str, Any] | None:
    if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
        return None
    meta = payload.get("metadata")
    import_meta = meta.get("import") if isinstance(meta, dict) and isinstance(meta.get("import"), dict) else None
    entry: dict[str, Any] = {
        "path": relative,
        "trace_id": payload.get("trace_id"),
        "task_id": payload.get("task_id"),
        "agent_version": payload.get("agent_version"),
        "trial_index": payload.get("trial_index"),
        "passed": payload.get("passed"),
        "event_count": len(payload["events"]),
    }
    if import_meta:
        entry["source_filename"] = import_meta.get("source_filename")
        entry["imported_at"] = import_meta.get("imported_at")
    return entry


def _list_trace_files(
    data_dir: Path,
    cache: dict[Path, tuple[int, int, dict[str, Any] | None]] | None = None,
    lock: threading.Lock | None = None,
) -> list[dict[str, Any]]:
    """List canonical Trace JSON files beneath the configured data directory."""
    base = data_dir.resolve()
    if not base.exists() or not base.is_dir():
        return []
    items: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    for path in sorted(base.rglob("*.json")):
        try:
            resolved = path.resolve()
            relative = resolved.relative_to(base).as_posix()
            st = resolved.stat()
        except (OSError, ValueError):
            continue
        seen_paths.add(resolved)
        sig = (st.st_mtime_ns, st.st_size)
        entry: dict[str, Any] | None = None
        cache_hit = False
        if cache is not None and lock is not None:
            with lock:
                cached = cache.get(resolved)
                if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
                    entry = cached[2]
                    cache_hit = True
        if not cache_hit:
            try:
                payload = read_json(resolved)
                entry = _build_trace_list_entry(relative, payload)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                entry = None
            if cache is not None and lock is not None:
                with lock:
                    cache[resolved] = (sig[0], sig[1], entry)
        if entry is not None:
            # Ensure relative path reflects current traversal root.
            if entry["path"] != relative:
                entry = dict(entry)
                entry["path"] = relative
            items.append(entry)
    if cache is not None and lock is not None:
        with lock:
            stale = [k for k in cache.keys() if k not in seen_paths]
            for k in stale:
                del cache[k]
    return items


class TraceAttributionHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        data_dir: Path,
        web_dir: Path,
    ) -> None:
        self.data_dir = data_dir.resolve()
        self.web_dir = web_dir.resolve()
        self._cache_lock = threading.Lock()
        self._trace_list_cache: dict[Path, tuple[int, int, dict[str, Any] | None]] = {}
        self._trace_body_cache: dict[Path, tuple[int, int, bytes, bytes]] = {}
        self.address_family = socket.AF_INET6 if ":" in server_address[0] else socket.AF_INET
        super().__init__(server_address, handler_cls)

    def read_redacted_trace_bytes(self, trace_file: Path) -> bytes:
        resolved = trace_file.resolve()
        st = resolved.stat()
        raw_bytes = resolved.read_bytes()
        digest = hashlib.blake2b(raw_bytes, digest_size=16).digest()
        with self._cache_lock:
            cached = self._trace_body_cache.get(resolved)
            if (
                cached is not None
                and cached[0] == st.st_mtime_ns
                and cached[1] == st.st_size
                and cached[2] == digest
            ):
                return cached[3]
        text = raw_bytes.removeprefix(b"\xef\xbb\xbf").decode("utf-8")
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise TypeError("Trace JSON must be an object")
        encoded = (json.dumps(redact_value(payload), ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        with self._cache_lock:
            if len(encoded) <= _MAX_TRACE_BODY_CACHE_BYTES:
                self._trace_body_cache[resolved] = (st.st_mtime_ns, st.st_size, digest, encoded)
                total = sum(len(item[3]) for item in self._trace_body_cache.values())
                while (
                    len(self._trace_body_cache) > _MAX_TRACE_BODY_CACHE_ITEMS
                    or total > _MAX_TRACE_BODY_CACHE_BYTES
                ):
                    oldest = next(iter(self._trace_body_cache))
                    total -= len(self._trace_body_cache.pop(oldest)[3])
        return encoded

    def invalidate_trace_caches(self, path: Path) -> None:
        resolved = path.resolve()
        with self._cache_lock:
            self._trace_list_cache.pop(resolved, None)
            self._trace_body_cache.pop(resolved, None)


def _make_handler() -> type[BaseHTTPRequestHandler]:
    class ReadOnlyTraceHandler(BaseHTTPRequestHandler):
        server: TraceAttributionHTTPServer

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep default stdout quiet; callers may inspect HTTP responses directly.
            return

        def _send_bytes(
            self,
            status: int,
            body: bytes,
            content_type: str,
            *,
            cache_control: str = "no-store",
            extra_headers: dict[str, str] | None = None,
            head_only: bool = False,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", _CSP_HEADER)
            self.send_header("Cache-Control", cache_control)
            if extra_headers:
                for key, val in extra_headers.items():
                    self.send_header(key, val)
            self.end_headers()
            if not head_only:
                self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, Any], *, head_only: bool = False) -> None:
            encoded = (json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
            self._send_bytes(status, encoded, "application/json; charset=utf-8", head_only=head_only)

        def _send_error_json(self, status: int, message: str, *, head_only: bool = False) -> None:
            self._send_json(status, {"error": redact_text(message)}, head_only=head_only)

        def _reject_write_method(self) -> None:
            self._send_bytes(
                HTTPStatus.METHOD_NOT_ALLOWED,
                (json.dumps({"error": "Read-only server: only GET and HEAD are allowed"}) + "\n").encode("utf-8"),
                "application/json; charset=utf-8",
                extra_headers={"Allow": "GET, HEAD"},
            )

        def _check_loopback_post_origin(self) -> tuple[bool, str]:
            client_ip = self.client_address[0] if self.client_address else ""
            if not _is_loopback_ip(str(client_ip)):
                return False, "Import endpoint accepts loopback clients only"

            host_hdr = self.headers.get("Host")
            req_host: str | None = None
            req_port: int | None = None
            if host_hdr:
                req_host, req_port = _parse_host_header(host_hdr)
                if req_host is None or req_host not in LOOPBACK_HOSTS:
                    return False, "Import endpoint accepts loopback Host headers only"

            sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_fetch_site and sec_fetch_site not in ("same-origin", "none"):
                return False, "Cross-site import requests are rejected"

            origin = (self.headers.get("Origin") or "").strip()
            if origin:
                if origin.lower() == "null":
                    return False, "Origin 'null' is rejected for import"
                try:
                    parsed_origin = urlsplit(origin)
                    origin_host = parsed_origin.hostname.lower() if parsed_origin.hostname else None
                    origin_port = parsed_origin.port
                except ValueError:
                    return False, "Invalid Origin header"
                if parsed_origin.scheme not in ("http", "https") or origin_host not in LOOPBACK_HOSTS:
                    return False, "Cross-origin import requests are rejected"
                if req_host is not None:
                    eff_req_port = req_port if req_port is not None else (443 if parsed_origin.scheme == "https" else 80)
                    eff_origin_port = origin_port if origin_port is not None else (443 if parsed_origin.scheme == "https" else 80)
                    if origin_host != req_host or eff_origin_port != eff_req_port:
                        return False, "Cross-origin import requests are rejected"

            return True, ""

        def _handle_codex_import(self) -> None:
            ok, reason = self._check_loopback_post_origin()
            if not ok:
                self._send_error_json(HTTPStatus.FORBIDDEN, reason)
                return

            content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                self._send_error_json(
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    "Content-Type must be application/json",
                )
                return

            transfer_encoding = (self.headers.get("Transfer-Encoding") or "").strip().lower()
            if transfer_encoding:
                self._send_error_json(
                    HTTPStatus.LENGTH_REQUIRED,
                    "Chunked transfer encoding is not supported; send Content-Length",
                )
                return

            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                self._send_error_json(HTTPStatus.LENGTH_REQUIRED, "Content-Length header is required")
                return
            try:
                content_length = int(raw_len.strip())
            except ValueError:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid Content-Length header")
                return
            if content_length <= 0:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Request body must not be empty")
                return
            if content_length > MAX_CODEX_IMPORT_BODY_BYTES:
                self._send_error_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    f"Import request exceeds {MAX_CODEX_IMPORT_BODY_BYTES // (1024 * 1024)} MiB limit",
                )
                return

            raw_body = self.rfile.read(content_length)
            if len(raw_body) != content_length:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Incomplete request body")
                return
            try:
                req_obj = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid JSON request body: {exc}")
                return
            if not isinstance(req_obj, dict):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Request JSON must be an object")
                return

            try:
                safe_filename = _validate_import_filename(req_obj.get("filename"))
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return

            raw_content = req_obj.get("content")
            if not isinstance(raw_content, str):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "content must be a UTF-8 string")
                return
            content_bytes = raw_content.encode("utf-8")
            if len(content_bytes) > MAX_CODEX_IMPORT_CONTENT_BYTES:
                self._send_error_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    f"Uploaded file exceeds {MAX_CODEX_IMPORT_CONTENT_BYTES // (1024 * 1024)} MiB limit",
                )
                return
            if not raw_content.strip():
                self._send_json(
                    HTTPStatus.UNPROCESSABLE_ENTITY,
                    {"error": "Uploaded file is empty", "filename": safe_filename},
                )
                return

            raw_agent_version = req_obj.get("agent_version")
            agent_version: str | None = None
            if raw_agent_version is not None:
                if not isinstance(raw_agent_version, str):
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "agent_version must be a string")
                    return
                stripped_ver = raw_agent_version.strip()
                if stripped_ver:
                    agent_version = redact_text(stripped_ver)[:128]

            raw_trial = req_obj.get("trial_index", 0)
            if isinstance(raw_trial, bool) or not isinstance(raw_trial, int) or raw_trial < 0:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "trial_index must be a non-negative integer")
                return

            try:
                task_id = _derive_import_task_id(req_obj.get("task_id"), safe_filename, None)
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return

            ext = Path(safe_filename).suffix.lower()
            with tempfile.TemporaryDirectory(prefix="trace-attr-codex-") as tmp_dir:
                upload_path = Path(tmp_dir) / f"upload{ext}"
                upload_path.write_bytes(content_bytes)
                try:
                    trace = load_agent_trace(
                        upload_path,
                        source="codex",
                        task_id=task_id,
                        agent_version=agent_version,
                        trial_index=raw_trial,
                        redact=True,
                    )
                except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    msg = str(exc).replace(str(upload_path), safe_filename).replace(tmp_dir, "")
                    self._send_json(
                        HTTPStatus.UNPROCESSABLE_ENTITY,
                        {"error": redact_text(msg), "filename": safe_filename},
                    )
                    return

            trace_dict = redact_value(strip_private_reasoning(trace.to_dict()))
            meta = trace_dict.setdefault("metadata", {})
            if not isinstance(meta, dict):
                meta = {}
                trace_dict["metadata"] = meta
            imported_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
            meta["import"] = {
                "source": "codex",
                "source_filename": redact_text(safe_filename),
                "imported_at": imported_at,
                "size_bytes": len(content_bytes),
            }

            digest_input = (
                content_bytes
                + b"\0"
                + task_id.encode("utf-8")
                + b"\0"
                + (agent_version or "").encode("utf-8")
                + b"\0"
                + str(raw_trial).encode("utf-8")
            )
            digest8 = hashlib.sha256(digest_input).hexdigest()[:8]
            out_stem = _sanitize_import_stem(str(trace_dict.get("trace_id") or "codex-trace"))
            out_name = f"{out_stem}-{digest8}.trace.json"

            base_dir = self.server.data_dir.resolve()
            imports_dir = base_dir / CODEX_IMPORTS_DIRNAME
            try:
                imports_dir_resolved = imports_dir.resolve()
                imports_dir_resolved.relative_to(base_dir)
                target_path = (imports_dir_resolved / out_name).resolve()
                target_path.relative_to(imports_dir_resolved)
            except ValueError:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Resolved import path escapes data directory")
                return

            encoded_trace = (json.dumps(trace_dict, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
            try:
                _atomic_write_bytes(target_path, encoded_trace)
            except OSError as exc:
                self._send_error_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    f"Failed to persist imported trace: {type(exc).__name__}",
                )
                return

            self.server.invalidate_trace_caches(target_path)
            rel_path = target_path.relative_to(base_dir).as_posix()
            events = trace_dict.get("events") if isinstance(trace_dict.get("events"), list) else []
            type_counts = dict(sorted(Counter(str(ev.get("type") or "unknown") for ev in events if isinstance(ev, dict)).items()))
            adapter_meta = meta.get("adapter") if isinstance(meta.get("adapter"), dict) else {}
            redaction_stats = _count_redactions(trace_dict)

            response_payload: dict[str, Any] = {
                "path": rel_path,
                "filename": redact_text(safe_filename),
                "trace_id": trace_dict.get("trace_id"),
                "session_id": trace_dict.get("session_id"),
                "task_id": trace_dict.get("task_id"),
                "agent_version": trace_dict.get("agent_version"),
                "trial_index": trace_dict.get("trial_index"),
                "input_format": adapter_meta.get("input_format"),
                "record_count": adapter_meta.get("record_count"),
                "event_count": len(events),
                "unknown_event_count": adapter_meta.get("unknown_event_count", 0),
                "event_type_counts": type_counts,
                "redaction": redaction_stats,
                "metadata": redact_value(meta),
            }
            self._send_json(HTTPStatus.CREATED, response_payload)

        def _read_json_post_body(self, max_bytes: int) -> dict[str, Any] | None:
            ok, reason = self._check_loopback_post_origin()
            if not ok:
                self._send_error_json(HTTPStatus.FORBIDDEN, reason)
                return None

            content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                self._send_error_json(
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    "Content-Type must be application/json",
                )
                return None

            transfer_encoding = (self.headers.get("Transfer-Encoding") or "").strip().lower()
            if transfer_encoding:
                self._send_error_json(
                    HTTPStatus.LENGTH_REQUIRED,
                    "Chunked transfer encoding is not supported; send Content-Length",
                )
                return None

            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                self._send_error_json(HTTPStatus.LENGTH_REQUIRED, "Content-Length header is required")
                return None
            try:
                content_length = int(raw_len.strip())
            except ValueError:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid Content-Length header")
                return None
            if content_length <= 0:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Request body must not be empty")
                return None
            if content_length > max_bytes:
                self._send_error_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    f"Request body exceeds {max_bytes} byte limit",
                )
                return None

            raw_body = self.rfile.read(content_length)
            if len(raw_body) != content_length:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Incomplete request body")
                return None
            try:
                req_obj = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid JSON request body: {exc}")
                return None
            if not isinstance(req_obj, dict):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Request JSON must be an object")
                return None
            return req_obj

        def _handle_annotation_upsert(self) -> None:
            req_obj = self._read_json_post_body(MAX_ANNOTATION_BODY_BYTES)
            if req_obj is None:
                return
            try:
                record, created = upsert_annotation(self.server.data_dir, req_obj)
                all_items = list_active_annotations(self.server.data_dir)
                summary = summarize_annotations(all_items)
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return
            except OSError as exc:
                self._send_error_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    f"Failed to persist annotation: {type(exc).__name__}",
                )
                return
            self._send_json(
                HTTPStatus.CREATED if created else HTTPStatus.OK,
                {"annotation": record, "created": created, "summary": summary},
            )

        def _handle_annotation_delete(self) -> None:
            req_obj = self._read_json_post_body(MAX_ANNOTATION_BODY_BYTES)
            if req_obj is None:
                return
            target_key = req_obj.get("target_key")
            annotation_id = req_obj.get("annotation_id")
            if target_key is not None and not isinstance(target_key, str):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "target_key must be a string")
                return
            if annotation_id is not None and not isinstance(annotation_id, str):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "annotation_id must be a string")
                return
            try:
                tombstone = delete_annotation(
                    self.server.data_dir,
                    target_key=target_key.strip() if isinstance(target_key, str) and target_key.strip() else None,
                    annotation_id=annotation_id.strip() if isinstance(annotation_id, str) and annotation_id.strip() else None,
                )
                all_items = list_active_annotations(self.server.data_dir)
                summary = summarize_annotations(all_items)
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return
            except OSError as exc:
                self._send_error_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    f"Failed to delete annotation: {type(exc).__name__}",
                )
                return
            if tombstone is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "Annotation not found")
                return
            self._send_json(HTTPStatus.OK, {"deleted": tombstone, "summary": summary})

        def do_POST(self) -> None:
            parsed = urlsplit(self.path)
            if _has_traversal_syntax(parsed.path):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid path")
                return
            if parsed.path == CODEX_IMPORT_ENDPOINT:
                self._handle_codex_import()
                return
            if parsed.path == ANNOTATIONS_ENDPOINT:
                self._handle_annotation_upsert()
                return
            if parsed.path == ANNOTATIONS_DELETE_ENDPOINT:
                self._handle_annotation_delete()
                return
            self._reject_write_method()

        def do_PUT(self) -> None:
            self._reject_write_method()

        def do_PATCH(self) -> None:
            self._reject_write_method()

        def do_DELETE(self) -> None:
            self._reject_write_method()

        def do_OPTIONS(self) -> None:
            self._reject_write_method()

        def do_HEAD(self) -> None:
            self._handle_read(head_only=True)

        def do_GET(self) -> None:
            self._handle_read(head_only=False)

        def _handle_read(self, *, head_only: bool) -> None:
            parsed = urlsplit(self.path)
            raw_path = parsed.path

            if _has_traversal_syntax(raw_path):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid path", head_only=head_only)
                return

            if raw_path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"}, head_only=head_only)
                return

            if raw_path == ANNOTATIONS_ENDPOINT:
                qs = parse_qs(parsed.query, keep_blank_values=False)
                def _q(key: str) -> str | None:
                    vals = qs.get(key)
                    return vals[0].strip() if vals and vals[0].strip() else None
                try:
                    filtered = list_active_annotations(
                        self.server.data_dir,
                        experiment_id=_q("experiment_id"),
                        task_id=_q("task_id"),
                        category=_q("category"),
                        target_kind=_q("target_kind"),
                    )
                    summary = summarize_annotations(list_active_annotations(self.server.data_dir))
                except OSError as exc:
                    self._send_error_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        f"Failed to read annotations: {type(exc).__name__}",
                        head_only=head_only,
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {"annotations": filtered, "summary": summary},
                    head_only=head_only,
                )
                return

            if raw_path == ANNOTATIONS_EXPORT_ENDPOINT:
                try:
                    content = export_annotations_jsonl(self.server.data_dir, active_only=True)
                except OSError as exc:
                    self._send_error_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        f"Failed to export annotations: {type(exc).__name__}",
                        head_only=head_only,
                    )
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    content.encode("utf-8"),
                    "application/x-ndjson; charset=utf-8",
                    head_only=head_only,
                    extra_headers={"Content-Disposition": 'attachment; filename="annotations.jsonl"'},
                )
                return

            if raw_path == "/api/experiments":
                try:
                    items = list_experiments(self.server.data_dir)
                except OSError as exc:
                    self._send_error_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        f"Failed to list experiments: {type(exc).__name__}",
                        head_only=head_only,
                    )
                    return
                self._send_json(HTTPStatus.OK, {"experiments": items}, head_only=head_only)
                return

            if raw_path == "/api/traces":
                try:
                    items = _list_trace_files(
                        self.server.data_dir,
                        cache=self.server._trace_list_cache,
                        lock=self.server._cache_lock,
                    )
                except OSError as exc:
                    self._send_error_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        f"Failed to list traces: {type(exc).__name__}",
                        head_only=head_only,
                    )
                    return
                self._send_json(HTTPStatus.OK, {"traces": items}, head_only=head_only)
                return

            if raw_path.startswith("/api/traces/"):
                rel_path = raw_path[len("/api/traces/") :]
                try:
                    trace_file = _resolve_trace_file(self.server.data_dir, rel_path)
                except ValueError as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc), head_only=head_only)
                    return
                except FileNotFoundError:
                    self._send_error_json(
                        HTTPStatus.NOT_FOUND,
                        "Trace file not found",
                        head_only=head_only,
                    )
                    return
                try:
                    encoded = self.server.read_redacted_trace_bytes(trace_file)
                except TypeError:
                    self._send_error_json(
                        HTTPStatus.UNPROCESSABLE_ENTITY,
                        "Trace JSON must be an object",
                        head_only=head_only,
                    )
                    return
                except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                    self._send_error_json(
                        HTTPStatus.UNPROCESSABLE_ENTITY,
                        f"Failed to read trace: {type(exc).__name__}",
                        head_only=head_only,
                    )
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    encoded,
                    "application/json; charset=utf-8",
                    head_only=head_only,
                )
                return

            if raw_path.startswith("/api/experiments/"):
                tail = raw_path[len("/api/experiments/") :]
                parts = [p for p in tail.split("/") if p]
                if not parts or len(parts) not in (1, 3):
                    self._send_error_json(HTTPStatus.NOT_FOUND, "Not found", head_only=head_only)
                    return

                exp_id = unquote(parts[0])
                if not is_safe_identifier(exp_id):
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid experiment id", head_only=head_only)
                    return

                if len(parts) == 1:
                    try:
                        exp_dir = resolve_experiment_dir(self.server.data_dir, exp_id)
                        bundle = assemble_experiment(exp_dir, write=False)
                    except ValueError as exc:
                        status = (
                            HTTPStatus.UNPROCESSABLE_ENTITY
                            if isinstance(exc, ExperimentFormatError)
                            else HTTPStatus.BAD_REQUEST
                        )
                        self._send_error_json(status, str(exc), head_only=head_only)
                        return
                    except FileNotFoundError:
                        self._send_error_json(
                            HTTPStatus.NOT_FOUND,
                            f"Experiment not found: {exp_id}",
                            head_only=head_only,
                        )
                        return
                    except OSError as exc:
                        self._send_error_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            f"Failed to read experiment: {type(exc).__name__}",
                            head_only=head_only,
                        )
                        return
                    self._send_json(HTTPStatus.OK, bundle, head_only=head_only)
                    return

                # GET /api/experiments/<id>/raw/<trace-id>
                if parts[1] != "raw":
                    self._send_error_json(HTTPStatus.NOT_FOUND, "Not found", head_only=head_only)
                    return
                trace_id = unquote(parts[2])
                if not is_safe_identifier(trace_id):
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid trace id", head_only=head_only)
                    return
                try:
                    raw_file = resolve_raw_trace_path(self.server.data_dir, exp_id, trace_id)
                    content = read_redacted_raw_jsonl(raw_file)
                except ValueError as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc), head_only=head_only)
                    return
                except FileNotFoundError:
                    self._send_error_json(
                        HTTPStatus.NOT_FOUND,
                        f"Raw trace not found: {trace_id}",
                        head_only=head_only,
                    )
                    return
                except OSError as exc:
                    self._send_error_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        f"Failed to read raw trace: {type(exc).__name__}",
                        head_only=head_only,
                    )
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    content.encode("utf-8"),
                    "text/plain; charset=utf-8",
                    head_only=head_only,
                )
                return

            if raw_path.startswith("/api/"):
                self._send_error_json(HTTPStatus.NOT_FOUND, "API endpoint not found", head_only=head_only)
                return

            # Static files from packaged src/trace_attribution/web/
            try:
                asset_path = _resolve_static_file(self.server.web_dir, raw_path)
                body = asset_path.read_bytes()
            except ValueError:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid path", head_only=head_only)
                return
            except FileNotFoundError:
                self._send_error_json(
                    HTTPStatus.NOT_FOUND,
                    "Static asset not found",
                    head_only=head_only,
                )
                return
            except OSError as exc:
                self._send_error_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    f"Failed to read static asset: {type(exc).__name__}",
                    head_only=head_only,
                )
                return

            self._send_bytes(
                HTTPStatus.OK,
                body,
                _guess_content_type(asset_path),
                cache_control="no-cache",
                head_only=head_only,
            )

    return ReadOnlyTraceHandler


def create_server(
    data_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    web_dir: str | Path | None = None,
) -> TraceAttributionHTTPServer:
    """Create a read-only localhost HTTP server for live experiments."""
    if host not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing to bind non-loopback host {host!r}; allowed hosts: {sorted(LOOPBACK_HOSTS)}"
        )
    if not isinstance(port, int) or isinstance(port, bool) or not (0 <= port <= 65535):
        raise ValueError(f"Invalid port: {port!r}")
    resolved_web = Path(web_dir) if web_dir is not None else default_web_dir()
    return TraceAttributionHTTPServer(
        (host, port),
        _make_handler(),
        data_dir=Path(data_dir),
        web_dir=resolved_web,
    )


def serve_forever(
    data_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    web_dir: str | Path | None = None,
) -> None:
    """Run the read-only localhost server until interrupted."""
    server = create_server(data_dir, host=host, port=port, web_dir=web_dir)
    actual_host, actual_port = server.server_address[:2]
    print(f"Serving trace-attribution on http://{actual_host}:{actual_port} (read-only)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
