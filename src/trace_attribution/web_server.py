"""Read-only localhost HTTP server for live trace experiments (stdlib only)."""

from __future__ import annotations

import json
import mimetypes
import socket
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from .experiments import (
    ExperimentFormatError,
    is_safe_identifier,
    list_experiments,
    read_redacted_raw_jsonl,
    resolve_experiment_dir,
    resolve_raw_trace_path,
    assemble_experiment,
)
from .io import redact_text

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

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
        self.address_family = socket.AF_INET6 if ":" in server_address[0] else socket.AF_INET
        super().__init__(server_address, handler_cls)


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

        def do_POST(self) -> None:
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
