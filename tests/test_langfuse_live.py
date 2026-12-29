"""Offline regression tests for verifiable pre-send vs uncertain transport errors in langfuse_live."""

from __future__ import annotations

import http.client
import io
import json
import ssl
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest import mock

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from trace_attribution.langfuse_live import (
    LangfuseConfig,
    PreSendNetworkError,
    _build_tracking_opener,
    _default_http_request,
    _is_proven_pre_send_error,
    _unpack_otel_attrs,
    build_otlp_payload,
    build_score_payload,
    upload_experiment,
    upload_trace,
)
from trace_attribution.schema import Trace

_HANDSHAKE_TIMEOUT_MSG = "_ssl.c:1001: The handshake operation timed out"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_cfg() -> LangfuseConfig:
    return LangfuseConfig(
        base_url="https://us.cloud.langfuse.com",
        public_key="pk-lf-mock-pub",
        secret_key="sk-lf-mock-secret",
    )


def _make_trace_doc(trace_id: str = "tr-presend-1") -> dict[str, Any]:
    return {
        "trace_id": trace_id,
        "session_id": f"sess_{trace_id}",
        "task_id": "t-presend",
        "agent_version": "v3",
        "trial_index": 0,
        "passed": True,
        "error": None,
        "environment_config": {"sandbox": "clean", "model": "mock-model"},
        "metadata": {
            "task_title": "Presend test task",
            "input": {"prompt": "test"},
            "final_response": "done",
            "duration_ms": 100,
            "grader": {
                "passed": True,
                "grader_version": "gv1",
                "assertions": [{"name": "state_check", "passed": True, "expected": 1, "actual": 1}],
            },
            "provenance": {
                "kind": "live_model",
                "harness": "test-harness",
                "harness_version": "0.1.0",
                "model": "mock-model",
                "provider": "Mock",
                "environment_kind": "local_controlled_sandbox",
            },
        },
        "events": [
            {
                "seq": 1,
                "event_id": f"{trace_id}-m1",
                "parent_event_id": None,
                "type": "model.generation",
                "source": "prompt",
                "payload": {"model": "mock-model", "input": "hi", "output": "ok"},
                "outcome": "ok",
                "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
                "timestamp": "2026-12-28T12:00:00Z",
            }
        ],
    }


def _otlp_to_v2_observations(otlp_payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for span in otlp_payload["resourceSpans"][0]["scopeSpans"][0]["spans"]:
        attrs = _unpack_otel_attrs(span)
        start_s = int(span["startTimeUnixNano"]) / 1_000_000_000
        end_s = int(span["endTimeUnixNano"]) / 1_000_000_000
        meta: dict[str, Any] = {}
        for k, v in attrs.items():
            if k.startswith("langfuse.trace.metadata."):
                meta[k.removeprefix("langfuse.trace.metadata.")] = v
            elif k.startswith("langfuse.observation.metadata."):
                meta[k.removeprefix("langfuse.observation.metadata.")] = v
        row: dict[str, Any] = {
            "id": span["spanId"],
            "traceId": span["traceId"],
            "parentObservationId": span.get("parentSpanId"),
            "name": span["name"],
            "type": str(attrs.get("langfuse.observation.type") or "SPAN").upper(),
            "level": str(attrs.get("langfuse.observation.level") or "DEFAULT").upper(),
            "statusMessage": attrs.get("langfuse.observation.status_message"),
            "version": attrs.get("langfuse.version"),
            "environment": attrs.get("langfuse.environment"),
            "startTime": datetime.fromtimestamp(start_s, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
            "endTime": datetime.fromtimestamp(end_s, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
            "input": attrs.get("langfuse.observation.input"),
            "output": attrs.get("langfuse.observation.output"),
            "metadata": meta,
        }
        if "langfuse.observation.model.name" in attrs:
            row["model"] = attrs["langfuse.observation.model.name"]
        rows.append(row)
    return rows


def _v3_score_row(score_payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": score_payload["id"],
        "name": score_payload["name"],
        "value": score_payload["value"],
        "dataType": score_payload["dataType"],
        "environment": score_payload["environment"],
        "timestamp": score_payload["timestamp"],
        "comment": score_payload["comment"],
        "metadata": dict(score_payload["metadata"]),
        "subject": {"kind": "trace", "id": score_payload["traceId"]},
    }


class _FakeSocket:
    def __init__(
        self,
        sendall_exc: BaseException | None = None,
        *,
        recv_bytes: bytes = b"",
        read_exc: BaseException | None = None,
    ) -> None:
        self.sendall_exc = sendall_exc
        self.recv_bytes = recv_bytes
        self.read_exc = read_exc
        self.sent_chunks: list[bytes] = []
        self.closed = False

    def setsockopt(self, level: int, optname: int, value: Any) -> None:
        return None

    def sendall(self, data: bytes) -> None:
        self.sent_chunks.append(bytes(data))
        if self.sendall_exc is not None:
            raise self.sendall_exc

    def makefile(self, mode: str = "r", buffering: int = -1) -> Any:
        if self.read_exc is not None:
            exc = self.read_exc

            class _FailingReader(io.BytesIO):
                def readline(self, size: int | None = -1) -> bytes:
                    raise exc

            return _FailingReader(b"")
        return io.BytesIO(self.recv_bytes)

    def close(self) -> None:
        self.closed = True


class _FakeResponse:
    def __init__(self, status: int, body: bytes, reason: str = "OK", headers: dict[str, str] | None = None) -> None:
        self.status = status
        self.code = status
        self.reason = reason
        self._fp = io.BytesIO(body)
        self.will_close = True
        self.msg = http.client.HTTPMessage()
        for k, v in (headers or {}).items():
            self.msg[k] = v
        self.headers = self.msg

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def begin(self) -> None:
        return None

    def read(self, amt: int | None = -1) -> bytes:
        return self._fp.read(amt)

    def getheader(self, name: str, default: Any = None) -> Any:
        return self.msg.get(name, default)

    def getheaders(self) -> list[tuple[str, str]]:
        return list(self.msg.items())

    @property
    def fp(self) -> io.BytesIO:
        return self._fp

    def isclosed(self) -> bool:
        return self._fp.closed

    def close(self) -> None:
        self._fp.close()

    def info(self) -> http.client.HTTPMessage:
        return self.headers

    def getcode(self) -> int:
        return self.status


class _SSLContextShim:
    """Minimal ssl.SSLContext surface expected by stdlib HTTPSHandler/HTTPSConnection."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.verify_mode = ssl.CERT_REQUIRED
        self.check_hostname = True
        self.post_handshake_auth = None

    def set_alpn_protocols(self, protocols: list[str]) -> None:
        return None

    def wrap_socket(self, sock: Any, server_hostname: str | None = None) -> Any:
        return self._inner.wrap_socket(sock, server_hostname=server_hostname)


def _patch_https_context(ssl_ctx: Any) -> Any:
    """Inject a fake SSL context across Python 3.11+ without bypassing stdlib HTTPS setup."""
    return mock.patch.object(ssl, "_create_default_https_context", return_value=_SSLContextShim(ssl_ctx))


def _expected_connect_prefix(target: str) -> bytes:
    """Return the expected stdlib HTTPConnection._tunnel() CONNECT request line for host:port."""
    # Python 3.11 hardcodes HTTP/1.0 in HTTPConnection._tunnel; Python 3.13+ uses _http_vsn_str (HTTP/1.1).
    if sys.version_info < (3, 12):
        version = "HTTP/1.0"
    elif sys.version_info >= (3, 13):
        version = http.client.HTTPConnection._http_vsn_str
    else:
        conn = http.client.HTTPConnection("proxy.invalid", 8080)
        conn.set_tunnel("probe.invalid", 443)
        conn.sock = _FakeSocket(recv_bytes=b"HTTP/1.1 200 Connection established\r\n\r\n")
        conn._tunnel()
        first_line = conn.sock.sent_chunks[0].split(b"\r\n", 1)[0]
        version = first_line.rsplit(b" ", 1)[-1].decode("ascii")
        if version not in ("HTTP/1.0", "HTTP/1.1"):
            raise AssertionError(f"Unexpected stdlib CONNECT HTTP version: {first_line!r}")
    return f"CONNECT {target} {version}\r\n".encode("ascii")


class TestPreSendTransportClassification(unittest.TestCase):
    def test_default_transport_tls_handshake_timeout_raises_proven_presend(self) -> None:
        fake_sock = _FakeSocket()
        raw_exc = TimeoutError(_HANDSHAKE_TIMEOUT_MSG)

        class _FakeSSLContext:
            def wrap_socket(self, sock: Any, server_hostname: str | None = None) -> Any:
                raise raw_exc

        def _fake_tcp_connect(conn: http.client.HTTPConnection) -> None:
            conn.sock = fake_sock

        with (
            mock.patch("urllib.request.getproxies", return_value={}),
            mock.patch.object(http.client.HTTPConnection, "connect", new=_fake_tcp_connect),
            _patch_https_context(_FakeSSLContext()),
        ):
            with self.assertRaises(PreSendNetworkError) as ctx:
                _default_http_request(
                    "POST",
                    "https://us.cloud.langfuse.com/api/public/otel/v1/traces",
                    {"Content-Type": "application/json"},
                    b"{}",
                    5.0,
                )

        self.assertEqual(ctx.exception.phase, "tls_handshake")
        self.assertIs(ctx.exception.reason, raw_exc)
        self.assertIsInstance(ctx.exception, urllib.error.URLError)
        self.assertIsInstance(ctx.exception, OSError)
        self.assertTrue(_is_proven_pre_send_error(ctx.exception))
        self.assertEqual(fake_sock.sent_chunks, [])
        self.assertTrue(fake_sock.closed)

    def test_default_transport_tcp_connect_tunnel_and_ssl_errors_are_presend(self) -> None:
        # TCP connect failure (HTTPS)
        conn_refused = ConnectionRefusedError("connection refused")
        with (
            mock.patch("urllib.request.getproxies", return_value={}),
            mock.patch.object(http.client.HTTPConnection, "connect", side_effect=conn_refused),
        ):
            with self.assertRaises(PreSendNetworkError) as ctx:
                _default_http_request("POST", "https://us.cloud.langfuse.com/api/public/scores", {}, b"[]", 5.0)
        self.assertEqual(ctx.exception.phase, "tcp_connect")
        self.assertIs(ctx.exception.reason, conn_refused)

        # TCP connect failure (HTTP)
        conn_timeout = TimeoutError("connect timed out")
        with (
            mock.patch("urllib.request.getproxies", return_value={}),
            mock.patch.object(http.client.HTTPConnection, "connect", side_effect=conn_timeout),
        ):
            with self.assertRaises(PreSendNetworkError) as ctx:
                _default_http_request("POST", "http://example.invalid/api/public/scores", {}, b"[]", 5.0)
        self.assertEqual(ctx.exception.phase, "tcp_connect")
        self.assertIs(ctx.exception.reason, conn_timeout)

        # TLS certificate error inside wrap_socket
        ssl_err = ssl.SSLCertVerificationError("certificate verify failed")
        fake_sock = _FakeSocket()

        class _FakeSSLContext:
            def wrap_socket(self, sock: Any, server_hostname: str | None = None) -> Any:
                raise ssl_err

        def _fake_tcp_connect(conn: http.client.HTTPConnection) -> None:
            conn.sock = fake_sock

        with (
            mock.patch("urllib.request.getproxies", return_value={}),
            mock.patch.object(http.client.HTTPConnection, "connect", new=_fake_tcp_connect),
            _patch_https_context(_FakeSSLContext()),
        ):
            with self.assertRaises(PreSendNetworkError) as ctx:
                _default_http_request("POST", "https://us.cloud.langfuse.com/api/public/scores", {}, b"[]", 5.0)
        self.assertEqual(ctx.exception.phase, "tls_handshake")
        self.assertIs(ctx.exception.reason, ssl_err)
        self.assertTrue(fake_sock.closed)

        # Proxy CONNECT tunnel failure must keep proxy_tunnel phase (not overwritten by tcp_connect)
        tunnel_err = OSError("Tunnel connection failed: 502 Bad Gateway")
        tunnel_sock = _FakeSocket()

        def _fake_create_connection(addr: Any, timeout: Any = None, source_address: Any = None) -> _FakeSocket:
            return tunnel_sock

        with (
            mock.patch.dict("os.environ", {"https_proxy": "http://proxy.invalid:8080"}, clear=False),
            mock.patch.object(http.client.HTTPConnection, "_tunnel", side_effect=tunnel_err),
            mock.patch("urllib.request.getproxies", return_value={"https": "http://proxy.invalid:8080"}),
            mock.patch("urllib.request.proxy_bypass", return_value=False),
            mock.patch("socket.create_connection", side_effect=_fake_create_connection),
        ):
            with self.assertRaises(PreSendNetworkError) as ctx:
                _default_http_request("POST", "https://us.cloud.langfuse.com/api/public/scores", {}, b"[]", 5.0)
        self.assertEqual(ctx.exception.phase, "proxy_tunnel")
        self.assertIs(ctx.exception.reason, tunnel_err)
        self.assertEqual(tunnel_sock.sent_chunks, [])
        self.assertTrue(tunnel_sock.closed)

    def test_default_transport_proxy_connect_then_tls_failure_is_presend(self) -> None:
        # Subtest A: exact offline repro (mocked connect + mocked _tunnel calling conn.send(CONNECT)).
        with self.subTest(mode="mocked_tunnel_send_connect"):
            fake_sock = _FakeSocket()
            raw_exc = TimeoutError(_HANDSHAKE_TIMEOUT_MSG)

            class _FakeSSLContext:
                def wrap_socket(self, sock: Any, server_hostname: str | None = None) -> Any:
                    raise raw_exc

            def _fake_connect(conn: http.client.HTTPConnection) -> None:
                conn.sock = fake_sock
                if conn._tunnel_host:
                    conn._tunnel()

            def _fake_tunnel(conn: http.client.HTTPConnection) -> None:
                conn.send(b"CONNECT us.cloud.langfuse.com:443 HTTP/1.1\r\n\r\n")

            with (
                mock.patch("urllib.request.getproxies", return_value={"https": "http://proxy.invalid:8080"}),
                mock.patch("urllib.request.proxy_bypass", return_value=False),
                mock.patch.object(http.client.HTTPConnection, "connect", new=_fake_connect),
                mock.patch.object(http.client.HTTPConnection, "_tunnel", new=_fake_tunnel),
                _patch_https_context(_FakeSSLContext()),
            ):
                with self.assertRaises(PreSendNetworkError) as ctx:
                    _default_http_request(
                        "POST",
                        "https://us.cloud.langfuse.com/api/public/scores",
                        {"Content-Type": "application/json"},
                        b"{}",
                        5.0,
                    )

            self.assertEqual(ctx.exception.phase, "tls_handshake")
            self.assertIs(ctx.exception.reason, raw_exc)
            self.assertTrue(_is_proven_pre_send_error(ctx.exception))
            self.assertEqual(fake_sock.sent_chunks, [b"CONNECT us.cloud.langfuse.com:443 HTTP/1.1\r\n\r\n"])
            self.assertTrue(fake_sock.closed)

        # Subtest B: real stdlib HTTPConnection._tunnel() returning 200, then TLS handshake timeout.
        with self.subTest(mode="real_stdlib_tunnel_200_then_tls_timeout"):
            fake_sock = _FakeSocket(recv_bytes=b"HTTP/1.1 200 Connection established\r\n\r\n")
            raw_exc = TimeoutError(_HANDSHAKE_TIMEOUT_MSG)

            class _FakeSSLContext:
                def wrap_socket(self, sock: Any, server_hostname: str | None = None) -> Any:
                    self_hostname.append(server_hostname)
                    raise raw_exc

            self_hostname: list[str | None] = []
            with (
                mock.patch("urllib.request.getproxies", return_value={"https": "http://proxy.invalid:8080"}),
                mock.patch("urllib.request.proxy_bypass", return_value=False),
                mock.patch("socket.create_connection", return_value=fake_sock),
                _patch_https_context(_FakeSSLContext()),
            ):
                with self.assertRaises(PreSendNetworkError) as ctx:
                    _default_http_request(
                        "POST",
                        "https://us.cloud.langfuse.com/api/public/scores",
                        {"Content-Type": "application/json"},
                        b"{}",
                        5.0,
                    )

            self.assertEqual(ctx.exception.phase, "tls_handshake")
            self.assertIs(ctx.exception.reason, raw_exc)
            self.assertEqual(self_hostname, ["us.cloud.langfuse.com"])
            self.assertEqual(len(fake_sock.sent_chunks), 1)
            self.assertTrue(fake_sock.sent_chunks[0].startswith(_expected_connect_prefix("us.cloud.langfuse.com:443")))
            self.assertTrue(fake_sock.closed)

        # Subtest C: verify transport_state keeps send_entered=False during CONNECT+TLS handshake failure.
        with self.subTest(mode="transport_state_flags_during_proxy_tls"):
            fake_sock = _FakeSocket(recv_bytes=b"HTTP/1.1 200 Connection established\r\n\r\n")
            raw_exc = TimeoutError(_HANDSHAKE_TIMEOUT_MSG)

            class _FakeSSLContext:
                def wrap_socket(self, sock: Any, server_hostname: str | None = None) -> Any:
                    raise raw_exc

            state: dict[str, Any] = {
                "connect_started": False,
                "send_entered": False,
                "redirect_seen": False,
                "pre_send_error": None,
            }
            with (
                mock.patch("urllib.request.getproxies", return_value={"https": "http://proxy.invalid:8080"}),
                mock.patch("urllib.request.proxy_bypass", return_value=False),
                mock.patch("socket.create_connection", return_value=fake_sock),
                _patch_https_context(_FakeSSLContext()),
            ):
                opener = _build_tracking_opener(state)
                req = urllib.request.Request(
                    "https://us.cloud.langfuse.com/api/public/scores",
                    data=b"{}",
                    method="POST",
                )
                with self.assertRaises(urllib.error.URLError) as ctx:
                    opener.open(req, timeout=5.0)

            self.assertTrue(state["connect_started"])
            self.assertFalse(state["send_entered"])
            self.assertFalse(state["redirect_seen"])
            self.assertEqual(state["pre_send_error"], ("tls_handshake", raw_exc))
            self.assertIs(ctx.exception.reason, raw_exc)
            self.assertTrue(fake_sock.closed)

    def test_default_transport_proxy_connect_send_and_read_failures_are_presend(self) -> None:
        # Real _tunnel() CONNECT send() failures.
        for label, send_exc in (
            ("send_timeout", TimeoutError("proxy CONNECT send timed out")),
            ("send_broken_pipe", BrokenPipeError("proxy pipe closed")),
        ):
            with self.subTest(case=label):
                fake_sock = _FakeSocket(sendall_exc=send_exc)
                with (
                    mock.patch("urllib.request.getproxies", return_value={"https": "http://proxy.invalid:8080"}),
                    mock.patch("urllib.request.proxy_bypass", return_value=False),
                    mock.patch("socket.create_connection", return_value=fake_sock),
                ):
                    with self.assertRaises(PreSendNetworkError) as ctx:
                        _default_http_request("POST", "https://us.cloud.langfuse.com/api/public/scores", {}, b"{}", 5.0)
                self.assertEqual(ctx.exception.phase, "proxy_tunnel")
                self.assertIs(ctx.exception.reason, send_exc)
                self.assertEqual(len(fake_sock.sent_chunks), 1)
                self.assertTrue(fake_sock.sent_chunks[0].startswith(_expected_connect_prefix("us.cloud.langfuse.com:443")))
                self.assertTrue(fake_sock.closed)

        # Real _tunnel() CONNECT response read failures (OSError / RemoteDisconnected).
        for label, read_exc in (
            ("read_timeout", TimeoutError("proxy CONNECT read timed out")),
            ("remote_disconnected", http.client.RemoteDisconnected("proxy closed without response")),
        ):
            with self.subTest(case=label):
                fake_sock = _FakeSocket(read_exc=read_exc)
                with (
                    mock.patch("urllib.request.getproxies", return_value={"https": "http://proxy.invalid:8080"}),
                    mock.patch("urllib.request.proxy_bypass", return_value=False),
                    mock.patch("socket.create_connection", return_value=fake_sock),
                ):
                    with self.assertRaises(PreSendNetworkError) as ctx:
                        _default_http_request("POST", "https://us.cloud.langfuse.com/api/public/scores", {}, b"{}", 5.0)
                self.assertEqual(ctx.exception.phase, "proxy_tunnel")
                self.assertIs(ctx.exception.reason, read_exc)
                self.assertEqual(len(fake_sock.sent_chunks), 1)
                self.assertTrue(fake_sock.sent_chunks[0].startswith(_expected_connect_prefix("us.cloud.langfuse.com:443")))
                self.assertTrue(fake_sock.closed)

        # Real _tunnel() non-200 proxy response (502 Bad Gateway) raises OSError("Tunnel connection failed: ...").
        with self.subTest(case="proxy_502"):
            fake_sock = _FakeSocket(recv_bytes=b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            with (
                mock.patch("urllib.request.getproxies", return_value={"https": "http://proxy.invalid:8080"}),
                mock.patch("urllib.request.proxy_bypass", return_value=False),
                mock.patch("socket.create_connection", return_value=fake_sock),
            ):
                with self.assertRaises(PreSendNetworkError) as ctx:
                    _default_http_request("POST", "https://us.cloud.langfuse.com/api/public/scores", {}, b"{}", 5.0)
            self.assertEqual(ctx.exception.phase, "proxy_tunnel")
            self.assertIn("502 Bad Gateway", str(ctx.exception.reason))
            self.assertEqual(len(fake_sock.sent_chunks), 1)
            self.assertTrue(fake_sock.sent_chunks[0].startswith(_expected_connect_prefix("us.cloud.langfuse.com:443")))
            self.assertTrue(fake_sock.closed)

        # Malformed proxy response (BadStatusLine is HTTPException, not OSError) stays non-pre-send.
        with self.subTest(case="proxy_bad_status_line_not_presend"):
            fake_sock = _FakeSocket(recv_bytes=b"NOT_HTTP\r\n\r\n")
            with (
                mock.patch("urllib.request.getproxies", return_value={"https": "http://proxy.invalid:8080"}),
                mock.patch("urllib.request.proxy_bypass", return_value=False),
                mock.patch("socket.create_connection", return_value=fake_sock),
            ):
                with self.assertRaises(http.client.BadStatusLine) as ctx:
                    _default_http_request("POST", "https://us.cloud.langfuse.com/api/public/scores", {}, b"{}", 5.0)
            self.assertNotIsInstance(ctx.exception, PreSendNetworkError)

        # _TrackedHTTPConnection stays in sync when _tunnel() is used on plain HTTP.
        with self.subTest(case="tracked_http_connection_tunnel_send_failure"):
            http_sock = _FakeSocket(sendall_exc=TimeoutError("http proxy CONNECT timed out"))

            def _fake_http_connect(conn: http.client.HTTPConnection) -> None:
                conn.sock = http_sock
                conn._tunnel_host = "example.invalid"
                conn._tunnel_port = 80
                conn._tunnel()

            with (
                mock.patch("urllib.request.getproxies", return_value={}),
                mock.patch.object(http.client.HTTPConnection, "connect", new=_fake_http_connect),
            ):
                with self.assertRaises(PreSendNetworkError) as ctx:
                    _default_http_request("POST", "http://example.invalid/api/public/scores", {}, b"{}", 5.0)
            self.assertEqual(ctx.exception.phase, "proxy_tunnel")
            self.assertTrue(http_sock.closed)

    def test_default_transport_proxy_connect_tls_ok_then_origin_send_failure_not_presend(self) -> None:
        # Real _tunnel() succeeds (200), TLS handshake succeeds, then origin sendall() fails -> NOT pre-send.
        for send_exc in (
            TimeoutError(_HANDSHAKE_TIMEOUT_MSG),
            ConnectionResetError("Connection reset by peer"),
        ):
            with self.subTest(https_origin_send=type(send_exc).__name__):
                tcp_sock = _FakeSocket(recv_bytes=b"HTTP/1.1 200 Connection established\r\n\r\n")
                tls_sock = _FakeSocket(sendall_exc=send_exc)

                class _PassSSLContext:
                    def wrap_socket(self, sock: Any, server_hostname: str | None = None) -> Any:
                        return tls_sock

                state: dict[str, Any] = {
                    "connect_started": False,
                    "send_entered": False,
                    "redirect_seen": False,
                    "pre_send_error": None,
                }
                with (
                    mock.patch("urllib.request.getproxies", return_value={"https": "http://proxy.invalid:8080"}),
                    mock.patch("urllib.request.proxy_bypass", return_value=False),
                    mock.patch("socket.create_connection", return_value=tcp_sock),
                    _patch_https_context(_PassSSLContext()),
                ):
                    with self.assertRaises(urllib.error.URLError) as ctx:
                        _default_http_request(
                            "POST",
                            "https://us.cloud.langfuse.com/api/public/scores",
                            {"Content-Type": "application/json"},
                            b"{}",
                            5.0,
                        )
                    self.assertNotIsInstance(ctx.exception, PreSendNetworkError)
                    self.assertIs(ctx.exception.reason, send_exc)
                    self.assertEqual(len(tcp_sock.sent_chunks), 1)
                    self.assertTrue(tcp_sock.sent_chunks[0].startswith(_expected_connect_prefix("us.cloud.langfuse.com:443")))
                    self.assertEqual(len(tls_sock.sent_chunks), 1)
                    self.assertTrue(tls_sock.sent_chunks[0].startswith(b"POST /api/public/scores HTTP/1.1\r\n"))

                    # Also confirm _build_tracking_opener recorded send_entered=True after _tunnel() exited.
                    tcp_sock2 = _FakeSocket(recv_bytes=b"HTTP/1.1 200 Connection established\r\n\r\n")
                    tls_sock2 = _FakeSocket(sendall_exc=send_exc)

                    class _PassSSLContext2:
                        def wrap_socket(self, sock: Any, server_hostname: str | None = None) -> Any:
                            return tls_sock2

                    with (
                        mock.patch("socket.create_connection", return_value=tcp_sock2),
                        _patch_https_context(_PassSSLContext2()),
                    ):
                        opener = _build_tracking_opener(state)
                        req = urllib.request.Request(
                            "https://us.cloud.langfuse.com/api/public/scores",
                            data=b"{}",
                            method="POST",
                        )
                        with self.assertRaises(urllib.error.URLError):
                            opener.open(req, timeout=5.0)
                    self.assertTrue(state["send_entered"])
                    self.assertIsNone(state["pre_send_error"])

        # _TrackedHTTPConnection: CONNECT succeeds, then origin send() marks send_entered=True and is NOT pre-send.
        with self.subTest(http_origin_send_after_tunnel=True):
            send_exc = TimeoutError("origin send timed out")
            http_sock = _FakeSocket(recv_bytes=b"HTTP/1.1 200 Connection established\r\n\r\n")

            def _orig_send_fail(self_sock_data: bytes) -> None:
                http_sock.sent_chunks.append(bytes(self_sock_data))
                if self_sock_data.startswith(b"POST "):
                    raise send_exc

            http_sock.sendall = _orig_send_fail  # type: ignore[method-assign]

            def _fake_http_connect(conn: http.client.HTTPConnection) -> None:
                conn.sock = http_sock
                conn._tunnel_host = "example.invalid"
                conn._tunnel_port = 80
                conn._tunnel()

            state = {
                "connect_started": False,
                "send_entered": False,
                "redirect_seen": False,
                "pre_send_error": None,
            }
            with (
                mock.patch("urllib.request.getproxies", return_value={}),
                mock.patch.object(http.client.HTTPConnection, "connect", new=_fake_http_connect),
            ):
                opener = _build_tracking_opener(state)
                req = urllib.request.Request("http://example.invalid/api/public/scores", data=b"{}", method="POST")
                with self.assertRaises(urllib.error.URLError) as ctx:
                    opener.open(req, timeout=5.0)
            self.assertNotIsInstance(ctx.exception, PreSendNetworkError)
            self.assertIs(ctx.exception.reason, send_exc)
            self.assertTrue(state["send_entered"])
            self.assertIsNone(state["pre_send_error"])
            self.assertEqual(len(http_sock.sent_chunks), 2)
            self.assertTrue(http_sock.sent_chunks[0].startswith(_expected_connect_prefix("example.invalid:80")))
            self.assertTrue(http_sock.sent_chunks[1].startswith(b"POST /api/public/scores HTTP/1.1\r\n"))

        # Proxy + redirect hop 2 TLS handshake failure MUST NOT be classified as pre-send.
        with self.subTest(proxy_redirect_hop2_tls_timeout=True):
            hop_state = {"calls": 0}
            hop2_exc = TimeoutError(_HANDSHAKE_TIMEOUT_MSG)

            class _RedirectSSLContext:
                def wrap_socket(self, sock: Any, server_hostname: str | None = None) -> Any:
                    if server_hostname == "second.invalid":
                        raise hop2_exc
                    return sock

            def _make_proxy_sock(*args: Any, **kwargs: Any) -> _FakeSocket:
                return _FakeSocket(recv_bytes=b"HTTP/1.1 200 Connection established\r\n\r\n")

            def _fake_getresponse(conn: http.client.HTTPConnection) -> _FakeResponse:
                hop_state["calls"] += 1
                if hop_state["calls"] == 1:
                    return _FakeResponse(
                        302,
                        b"",
                        reason="Redirect",
                        headers={"Location": "https://second.invalid/api/public/scores"},
                    )
                raise AssertionError("Hop 2 should fail during TLS handshake")

            with (
                mock.patch("urllib.request.getproxies", return_value={"https": "http://proxy.invalid:8080"}),
                mock.patch("urllib.request.proxy_bypass", return_value=False),
                mock.patch("socket.create_connection", side_effect=_make_proxy_sock),
                _patch_https_context(_RedirectSSLContext()),
                mock.patch.object(http.client.HTTPConnection, "getresponse", new=_fake_getresponse),
            ):
                with self.assertRaises(urllib.error.URLError) as ctx:
                    _default_http_request(
                        "POST",
                        "https://first.invalid/api/public/scores",
                        {"Content-Type": "application/json"},
                        b"{}",
                        5.0,
                    )
            self.assertNotIsInstance(ctx.exception, PreSendNetworkError)
            self.assertIs(ctx.exception.reason, hop2_exc)

    def test_default_transport_post_send_read_and_redirect_errors_not_presend(self) -> None:
        # Even a handshake-shaped TimeoutError raised inside sendall() after connect() MUST NOT be pre-send.
        for send_exc in (
            TimeoutError(_HANDSHAKE_TIMEOUT_MSG),
            ConnectionResetError("Connection reset by peer"),
        ):
            fake_sock = _FakeSocket(sendall_exc=send_exc)

            class _PassSSLContext:
                def wrap_socket(self, sock: Any, server_hostname: str | None = None) -> Any:
                    return sock

            def _fake_tcp_connect(conn: http.client.HTTPConnection) -> None:
                conn.sock = fake_sock

            with (
                mock.patch("urllib.request.getproxies", return_value={}),
                mock.patch.object(http.client.HTTPConnection, "connect", new=_fake_tcp_connect),
                _patch_https_context(_PassSSLContext()),
            ):
                with self.assertRaises(urllib.error.URLError) as ctx:
                    _default_http_request(
                        "POST",
                        "https://us.cloud.langfuse.com/api/public/otel/v1/traces",
                        {"Content-Type": "application/json"},
                        b"{}",
                        5.0,
                    )
            self.assertNotIsInstance(ctx.exception, PreSendNetworkError)
            self.assertIs(ctx.exception.reason, send_exc)
            self.assertEqual(len(fake_sock.sent_chunks), 1)

        # Errors raised inside getresponse() after request bytes were sent MUST NOT be pre-send.
        for resp_exc in (
            TimeoutError("The read operation timed out"),
            TimeoutError(_HANDSHAKE_TIMEOUT_MSG),
            ConnectionResetError("reset after send"),
            http.client.RemoteDisconnected("Remote end closed connection without response"),
        ):
            fake_sock = _FakeSocket()

            class _PassSSLContext:
                def wrap_socket(self, sock: Any, server_hostname: str | None = None) -> Any:
                    return sock

            def _fake_tcp_connect(conn: http.client.HTTPConnection) -> None:
                conn.sock = fake_sock

            with (
                mock.patch("urllib.request.getproxies", return_value={}),
                mock.patch.object(http.client.HTTPConnection, "connect", new=_fake_tcp_connect),
                _patch_https_context(_PassSSLContext()),
                mock.patch.object(http.client.HTTPConnection, "getresponse", side_effect=resp_exc),
            ):
                with self.assertRaises(type(resp_exc)) as ctx:
                    _default_http_request(
                        "POST",
                        "https://us.cloud.langfuse.com/api/public/otel/v1/traces",
                        {"Content-Type": "application/json"},
                        b"{}",
                        5.0,
                    )
            self.assertNotIsInstance(ctx.exception, PreSendNetworkError)
            self.assertGreaterEqual(len(fake_sock.sent_chunks), 1)

        # Redirect hop 2 failing in TLS handshake MUST NOT be classified as pre-send.
        # (urllib follows 301/302/303 on POST and 307/308 on GET.)
        for method, status_code in (("POST", 302), ("GET", 307)):
            hop_state = {"calls": 0}
            hop2_exc = TimeoutError(_HANDSHAKE_TIMEOUT_MSG)

            class _RedirectSSLContext:
                def wrap_socket(self, sock: Any, server_hostname: str | None = None) -> Any:
                    if server_hostname == "second.invalid":
                        raise hop2_exc
                    return sock

            def _fake_tcp_connect(conn: http.client.HTTPConnection) -> None:
                conn.sock = _FakeSocket()

            def _fake_getresponse(conn: http.client.HTTPConnection) -> _FakeResponse:
                hop_state["calls"] += 1
                if hop_state["calls"] == 1:
                    return _FakeResponse(
                        status_code,
                        b"",
                        reason="Redirect",
                        headers={"Location": "https://second.invalid/api/public/otel/v1/traces"},
                    )
                raise AssertionError("Hop 2 should fail during TLS handshake")

            with (
                mock.patch("urllib.request.getproxies", return_value={}),
                mock.patch.object(http.client.HTTPConnection, "connect", new=_fake_tcp_connect),
                _patch_https_context(_RedirectSSLContext()),
                mock.patch.object(http.client.HTTPConnection, "getresponse", new=_fake_getresponse),
            ):
                with self.assertRaises(urllib.error.URLError) as ctx:
                    _default_http_request(
                        method,
                        "https://first.invalid/api/public/otel/v1/traces",
                        {"Content-Type": "application/json"},
                        b"{}" if method == "POST" else None,
                        5.0,
                    )
            self.assertNotIsInstance(ctx.exception, PreSendNetworkError)
            self.assertIs(ctx.exception.reason, hop2_exc)

    def test_is_proven_pre_send_error_rejects_urlerror_and_httperror_causes(self) -> None:
        http_err = urllib.error.HTTPError("https://example.invalid", 503, "Service Unavailable", {}, None)
        self.assertFalse(_is_proven_pre_send_error(PreSendNetworkError("tcp_connect", http_err)))
        self.assertFalse(_is_proven_pre_send_error(PreSendNetworkError("tcp_connect", urllib.error.URLError("x"))))
        self.assertFalse(_is_proven_pre_send_error(urllib.error.URLError(TimeoutError(_HANDSHAKE_TIMEOUT_MSG))))
        self.assertFalse(_is_proven_pre_send_error(TimeoutError("The read operation timed out")))


class TestPreSendUploadAndRetrySemantics(unittest.TestCase):
    def _make_routed_default_transport(
        self,
        *,
        remote_obs: list[dict[str, Any]],
        remote_scores: list[dict[str, Any]],
        call_log: list[tuple[str, str]],
        span_post_behavior: Any,
        score_post_behavior: Any,
        expected_obs: list[dict[str, Any]],
        expected_score: dict[str, Any],
    ):
        """Return (connect_fn, ssl_ctx, getresponse_fn) driving real _default_http_request offline."""
        state: dict[str, Any] = {"last_conn": None}

        class _RoutingSSLContext:
            def wrap_socket(self, sock: Any, server_hostname: str | None = None) -> Any:
                conn = state["last_conn"]
                if conn is not None and getattr(conn, "_method", None) == "POST":
                    path = getattr(conn, "_current_path", "")
                    if path == "/api/public/otel/v1/traces":
                        mode = span_post_behavior()
                        if mode == "tls_timeout":
                            raise TimeoutError(f"{_HANDSHAKE_TIMEOUT_MSG} sk-lf-mock-secret")
                    elif path == "/api/public/scores":
                        mode = score_post_behavior()
                        if mode == "tls_timeout":
                            raise TimeoutError(f"{_HANDSHAKE_TIMEOUT_MSG} sk-lf-mock-secret")
                return sock

        def _fake_tcp_connect(conn: http.client.HTTPConnection) -> None:
            state["last_conn"] = conn
            conn.sock = _FakeSocket()

        def _fake_putrequest(self_conn: http.client.HTTPConnection, method: str, url: str, *args: Any, **kwargs: Any) -> None:
            self_conn._current_path = url  # type: ignore[attr-defined]
            state["last_conn"] = self_conn
            call_log.append((method, url))
            http.client.HTTPConnection._orig_putrequest(self_conn, method, url, *args, **kwargs)  # type: ignore[attr-defined]

        def _fake_getresponse(conn: http.client.HTTPConnection) -> _FakeResponse:
            method = getattr(conn, "_method", "")
            path = getattr(conn, "_current_path", "")
            if method == "GET" and path == "/api/public/projects":
                return _FakeResponse(200, json.dumps({"data": [{"id": "proj_123"}]}).encode())
            if method == "GET" and path.startswith("/api/public/v2/observations?"):
                return _FakeResponse(200, json.dumps({"data": remote_obs, "meta": {"cursor": None}}).encode())
            if method == "GET" and path.startswith("/api/public/v3/scores?"):
                return _FakeResponse(200, json.dumps({"data": remote_scores}).encode())
            if method == "POST" and path == "/api/public/otel/v1/traces":
                mode = span_post_behavior(consume=True)
                if mode == "read_timeout":
                    raise TimeoutError("The read operation timed out")
                if mode == "ok":
                    remote_obs[:] = expected_obs
                    return _FakeResponse(200, json.dumps({}).encode())
                raise AssertionError(f"Unexpected span POST mode: {mode}")
            if method == "POST" and path == "/api/public/scores":
                mode = score_post_behavior(consume=True)
                if mode == "read_timeout":
                    raise TimeoutError("The read operation timed out")
                if mode == "ok":
                    remote_scores[:] = [_v3_score_row(expected_score)]
                    return _FakeResponse(202, json.dumps({"message": "Accepted"}).encode())
                raise AssertionError(f"Unexpected score POST mode: {mode}")
            raise AssertionError(f"Unexpected HTTP call: {method} {path}")

        return _fake_tcp_connect, _RoutingSSLContext(), _fake_putrequest, _fake_getresponse

    def test_span_tls_handshake_presend_is_retryable_and_preflights_first(self) -> None:
        cfg = _make_cfg()
        trace_doc = _make_trace_doc("tr-span-tls-retry")
        trace_obj = Trace.from_dict(trace_doc)
        otlp_id, expected_payload = build_otlp_payload(trace_obj, experiment_id="exp-span-tls")
        expected_obs = _otlp_to_v2_observations(expected_payload)
        expected_score = build_score_payload(trace_obj, otlp_trace_id=otlp_id, experiment_id="exp-span-tls")
        assert expected_score is not None

        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-span-tls"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-span-tls"})
            run_file = exp_dir / "runs" / "tr-span-tls-retry.json"
            _write_json(run_file, trace_doc)

            remote_obs: list[dict[str, Any]] = []
            remote_scores: list[dict[str, Any]] = []
            call_log: list[tuple[str, str]] = []
            span_modes = ["tls_timeout", "ok"]
            score_modes = ["ok"]

            def _span_mode(consume: bool = False) -> str:
                return span_modes.pop(0) if consume else span_modes[0]

            def _score_mode(consume: bool = False) -> str:
                return score_modes.pop(0) if consume else score_modes[0]

            orig_putrequest = http.client.HTTPConnection.putrequest
            http.client.HTTPConnection._orig_putrequest = orig_putrequest  # type: ignore[attr-defined]
            try:
                fake_connect, ssl_ctx, fake_putreq, fake_getresp = self._make_routed_default_transport(
                    remote_obs=remote_obs,
                    remote_scores=remote_scores,
                    call_log=call_log,
                    span_post_behavior=_span_mode,
                    score_post_behavior=_score_mode,
                    expected_obs=expected_obs,
                    expected_score=expected_score,
                )
                with (
                    mock.patch("urllib.request.getproxies", return_value={}),
                    mock.patch.object(http.client.HTTPConnection, "connect", new=fake_connect),
                    _patch_https_context(ssl_ctx),
                    mock.patch.object(http.client.HTTPConnection, "putrequest", new=fake_putreq),
                    mock.patch.object(http.client.HTTPConnection, "getresponse", new=fake_getresp),
                ):
                    s1 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=2, verify_delay_s=0.0)
                    # Consume the failed handshake mode for Run 2 (wrap_socket didn't consume it).
                    span_modes.pop(0)
                    run1_calls = list(call_log)
                    call_log.clear()

                    res1 = s1["results"][0]
                    self.assertEqual(s1["status"], "partial_or_failed")
                    self.assertEqual(s1["failed_count"], 1)
                    self.assertEqual(s1["uncertain_count"], 0)
                    self.assertEqual(s1["span_posted_count"], 0)
                    self.assertEqual(s1["score_posted_count"], 0)
                    self.assertFalse(res1["uploaded"])
                    self.assertEqual(res1["action"], "failed_presend")
                    self.assertEqual(res1["upload_state"], "failed_presend")
                    self.assertEqual(res1["trace_action"], "failed_presend")
                    self.assertTrue(res1["span_post_attempted"])
                    self.assertEqual(res1["span_post_count"], 0)
                    self.assertFalse(res1["span_post_uncertain"])
                    self.assertFalse(res1["verified"])
                    self.assertIn("tls_handshake", res1["error"])
                    self.assertNotIn("sk-lf-mock-secret", res1["error"])
                    self.assertEqual(
                        sum(1 for m, p in run1_calls if m == "POST" and p == "/api/public/otel/v1/traces"),
                        1,
                    )
                    self.assertEqual(
                        sum(1 for m, p in run1_calls if m == "POST" and p == "/api/public/scores"),
                        0,
                    )
                    persisted1 = json.loads(run_file.read_text(encoding="utf-8"))["metadata"]["langfuse"]
                    self.assertEqual(persisted1["upload_state"], "failed_presend")
                    self.assertFalse(persisted1["span_post_uncertain"])
                    self.assertEqual(persisted1["span_post_count"], 0)

                    # Run 2 MUST run read-only preflight before attempting span POST again.
                    s2 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=2, verify_delay_s=0.0)
                    run2_calls = list(call_log)
                    persisted2 = json.loads(run_file.read_text(encoding="utf-8"))["metadata"]["langfuse"]
            finally:
                delattr(http.client.HTTPConnection, "_orig_putrequest")

        first_post_idx = next(
            i for i, (m, p) in enumerate(run2_calls) if m == "POST" and p == "/api/public/otel/v1/traces"
        )
        self.assertTrue(
            any(m == "GET" and p.startswith("/api/public/v2/observations?") for m, p in run2_calls[:first_post_idx])
        )
        self.assertEqual(s2["status"], "completed")
        self.assertEqual(s2["uploaded_count"], 1)
        self.assertEqual(s2["span_posted_count"], 1)
        self.assertEqual(s2["score_posted_count"], 1)
        self.assertEqual(s2["uncertain_count"], 0)
        self.assertEqual(s2["verified_count"], 1)
        # Only the proven failed_presend attempt is retained in upload_history (no transient uncertain entry).
        self.assertEqual(len(persisted2["upload_history"]), 1)
        self.assertEqual(persisted2["upload_history"][0]["upload_state"], "failed_presend")
        self.assertFalse(persisted2["upload_history"][0]["span_post_uncertain"])
        self.assertEqual(persisted2["upload_history"][0]["span_post_count"], 0)

    def test_span_presend_retry_reuses_if_preflight_now_matches_and_blocks_mismatch(self) -> None:
        cfg = _make_cfg()
        trace_doc = _make_trace_doc("tr-span-tls-preflight")
        trace_obj = Trace.from_dict(trace_doc)
        otlp_id, expected_payload = build_otlp_payload(trace_obj, experiment_id="exp-pf")
        expected_obs = _otlp_to_v2_observations(expected_payload)
        expected_score = build_score_payload(trace_obj, otlp_trace_id=otlp_id, experiment_id="exp-pf")
        assert expected_score is not None

        prior_presend = {
            "trace_id": otlp_id,
            "mapping_version": 3,
            "uploaded": False,
            "action": "failed_presend",
            "upload_state": "failed_presend",
            "trace_action": "failed_presend",
            "span_post_attempted": True,
            "span_post_count": 0,
            "span_post_uncertain": False,
        }

        rec_flag = {"scored": False}

        def _http_reused(m: str, u: str, h: dict[str, str], b: bytes | None, t: float) -> tuple[int, bytes]:
            if m == "POST" and u.endswith("/api/public/otel/v1/traces"):
                raise AssertionError("Should reuse exact match instead of posting spans")
            if m == "POST" and u.endswith("/api/public/scores"):
                rec_flag["scored"] = True
                return 202, json.dumps({"message": "Accepted"}).encode()
            if m == "GET" and "/v2/observations?" in u:
                return 200, json.dumps({"data": expected_obs, "meta": {"cursor": None}}).encode()
            if m == "GET" and "/v3/scores?" in u:
                return 200, json.dumps({"data": [_v3_score_row(expected_score)] if rec_flag["scored"] else []}).encode()
            raise AssertionError(f"Unexpected call: {m} {u}")

        rec_reused, _ = upload_trace(
            trace_obj,
            cfg=cfg,
            project_id="proj_123",
            experiment_id="exp-pf",
            prior_langfuse_meta=prior_presend,
            verify=True,
            verify_retries=1,
            verify_delay_s=0.0,
            http_request=_http_reused,
        )
        self.assertTrue(rec_reused["reused"])
        self.assertEqual(rec_reused["span_post_count"], 0)
        self.assertEqual(rec_reused["score_post_count"], 1)
        self.assertEqual(rec_reused["action"], "reused_score_uploaded")
        self.assertTrue(rec_reused["verified"])

        # Partial mismatch on retry -> blocked_preflight, zero POSTs
        def _http_mismatch(m: str, u: str, h: dict[str, str], b: bytes | None, t: float) -> tuple[int, bytes]:
            if m == "POST":
                raise AssertionError(f"Unexpected POST on mismatch: {u}")
            if m == "GET" and "/v2/observations?" in u:
                return 200, json.dumps({"data": expected_obs[:1], "meta": {"cursor": None}}).encode()
            if m == "GET" and "/v3/scores?" in u:
                return 200, json.dumps({"data": []}).encode()
            raise AssertionError(f"Unexpected call: {m} {u}")

        rec_mm, _ = upload_trace(
            trace_obj,
            cfg=cfg,
            project_id="proj_123",
            experiment_id="exp-pf",
            prior_langfuse_meta=prior_presend,
            verify=True,
            verify_retries=1,
            verify_delay_s=0.0,
            http_request=_http_mismatch,
        )
        self.assertEqual(rec_mm["action"], "blocked_preflight")
        self.assertEqual(rec_mm["span_post_count"], 0)
        self.assertFalse(rec_mm["verified"])

    def test_span_read_timeout_bare_urlerror_reset_and_http_408_5xx_still_block(self) -> None:
        cfg = _make_cfg()
        trace_doc = _make_trace_doc("tr-span-uncertain")

        cases: list[tuple[str, Any]] = [
            ("read_timeout", TimeoutError("The read operation timed out")),
            ("bare_handshake_urlerror", urllib.error.URLError(TimeoutError(_HANDSHAKE_TIMEOUT_MSG))),
            ("conn_reset", ConnectionResetError("Connection reset by peer")),
            ("http_408", (408, b"Request Timeout")),
            ("http_500", (500, b"Internal Server Error")),
            ("http_502", (502, b"Bad Gateway")),
            ("http_503", (503, b"Service Unavailable")),
            ("http_504", (504, b"Gateway Timeout")),
        ]
        for label, outcome in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                exp_dir = Path(tmp) / f"exp-{label}"
                _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": f"exp-{label}"})
                _write_json(exp_dir / "runs" / "tr-span-uncertain.json", trace_doc)
                calls = {"span_posts": 0}

                def _http(m: str, u: str, h: dict[str, str], b: bytes | None, t: float) -> tuple[int, bytes]:
                    if m == "GET" and u.endswith("/api/public/projects"):
                        return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                    if m == "GET" and "/v2/observations?" in u:
                        return 200, json.dumps({"data": [], "meta": {"cursor": None}}).encode()
                    if m == "GET" and "/v3/scores?" in u:
                        return 200, json.dumps({"data": []}).encode()
                    if m == "POST" and u.endswith("/api/public/otel/v1/traces"):
                        calls["span_posts"] += 1
                        if isinstance(outcome, BaseException):
                            raise outcome
                        return outcome
                    raise AssertionError(f"Unexpected call: {m} {u}")

                s1 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=_http)
                self.assertEqual(calls["span_posts"], 1)
                self.assertEqual(s1["uncertain_count"], 1)
                self.assertEqual(s1["results"][0]["action"], "uncertain_upload")
                self.assertTrue(s1["results"][0]["span_post_uncertain"])
                self.assertEqual(s1["results"][0]["span_post_count"], 1)

                s2 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=_http)
                self.assertEqual(calls["span_posts"], 1)
                self.assertEqual(s2["uncertain_count"], 1)
                self.assertEqual(s2["results"][0]["action"], "blocked_uncertain")
                self.assertEqual(s2["results"][0]["span_post_count"], 0)

    def test_default_transport_read_timeout_blocks_span_retry(self) -> None:
        cfg = _make_cfg()
        trace_doc = _make_trace_doc("tr-span-default-read-timeout")
        trace_obj = Trace.from_dict(trace_doc)
        otlp_id, expected_payload = build_otlp_payload(trace_obj, experiment_id="exp-rt")
        expected_obs = _otlp_to_v2_observations(expected_payload)
        expected_score = build_score_payload(trace_obj, otlp_trace_id=otlp_id, experiment_id="exp-rt")
        assert expected_score is not None

        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-rt"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-rt"})
            _write_json(exp_dir / "runs" / "tr-span-default-read-timeout.json", trace_doc)

            call_log: list[tuple[str, str]] = []
            orig_putrequest = http.client.HTTPConnection.putrequest
            http.client.HTTPConnection._orig_putrequest = orig_putrequest  # type: ignore[attr-defined]
            try:
                fake_connect, ssl_ctx, fake_putreq, fake_getresp = self._make_routed_default_transport(
                    remote_obs=[],
                    remote_scores=[],
                    call_log=call_log,
                    span_post_behavior=lambda consume=False: "read_timeout",
                    score_post_behavior=lambda consume=False: "ok",
                    expected_obs=expected_obs,
                    expected_score=expected_score,
                )
                with (
                    mock.patch("urllib.request.getproxies", return_value={}),
                    mock.patch.object(http.client.HTTPConnection, "connect", new=fake_connect),
                    _patch_https_context(ssl_ctx),
                    mock.patch.object(http.client.HTTPConnection, "putrequest", new=fake_putreq),
                    mock.patch.object(http.client.HTTPConnection, "getresponse", new=fake_getresp),
                ):
                    s1 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0)
                    s2 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0)
            finally:
                delattr(http.client.HTTPConnection, "_orig_putrequest")

        self.assertEqual(s1["results"][0]["action"], "uncertain_upload")
        self.assertTrue(s1["results"][0]["span_post_uncertain"])
        self.assertEqual(s2["results"][0]["action"], "blocked_uncertain")
        self.assertEqual(sum(1 for m, p in call_log if m == "POST" and p == "/api/public/otel/v1/traces"), 1)

    def test_score_tls_handshake_presend_symmetric_and_read_timeout_blocks(self) -> None:
        cfg = _make_cfg()
        trace_doc = _make_trace_doc("tr-score-presend")
        trace_obj = Trace.from_dict(trace_doc)
        otlp_id, expected_payload = build_otlp_payload(trace_obj, experiment_id="exp-sc-ps")
        expected_obs = _otlp_to_v2_observations(expected_payload)
        expected_score = build_score_payload(trace_obj, otlp_trace_id=otlp_id, experiment_id="exp-sc-ps")
        assert expected_score is not None

        # Case A: score TLS handshake timeout via real _default_http_request -> retryable, preflights first on retry
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-sc-ps"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-sc-ps"})
            run_file = exp_dir / "runs" / "tr-score-presend.json"
            _write_json(run_file, trace_doc)

            remote_obs = list(expected_obs)
            remote_scores: list[dict[str, Any]] = []
            call_log: list[tuple[str, str]] = []
            score_modes = ["tls_timeout", "ok"]

            def _score_mode(consume: bool = False) -> str:
                return score_modes.pop(0) if consume else score_modes[0]

            orig_putrequest = http.client.HTTPConnection.putrequest
            http.client.HTTPConnection._orig_putrequest = orig_putrequest  # type: ignore[attr-defined]
            try:
                fake_connect, ssl_ctx, fake_putreq, fake_getresp = self._make_routed_default_transport(
                    remote_obs=remote_obs,
                    remote_scores=remote_scores,
                    call_log=call_log,
                    span_post_behavior=lambda consume=False: "ok",
                    score_post_behavior=_score_mode,
                    expected_obs=expected_obs,
                    expected_score=expected_score,
                )
                with (
                    mock.patch("urllib.request.getproxies", return_value={}),
                    mock.patch.object(http.client.HTTPConnection, "connect", new=fake_connect),
                    _patch_https_context(ssl_ctx),
                    mock.patch.object(http.client.HTTPConnection, "putrequest", new=fake_putreq),
                    mock.patch.object(http.client.HTTPConnection, "getresponse", new=fake_getresp),
                ):
                    s1 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=2, verify_delay_s=0.0)
                    score_modes.pop(0)
                    run1_calls = list(call_log)
                    call_log.clear()

                    res1 = s1["results"][0]
                    self.assertEqual(s1["status"], "partial_or_failed")
                    self.assertEqual(s1["uncertain_count"], 0)
                    self.assertEqual(s1["span_posted_count"], 0)
                    self.assertEqual(s1["score_posted_count"], 0)
                    self.assertTrue(res1["uploaded"])
                    self.assertTrue(res1["reused"])
                    self.assertFalse(res1["score_uploaded"])
                    self.assertEqual(res1["score_action"], "failed_presend")
                    self.assertTrue(res1["score_post_attempted"])
                    self.assertEqual(res1["score_post_count"], 0)
                    self.assertFalse(res1["score_post_uncertain"])
                    self.assertEqual(res1["attempted_score_id"], expected_score["id"])
                    self.assertFalse(res1["verified"])
                    self.assertIn("tls_handshake", res1["error"])
                    self.assertNotIn("sk-lf-mock-secret", res1["error"])
                    self.assertEqual(
                        sum(1 for m, p in run1_calls if m == "POST" and p == "/api/public/scores"),
                        1,
                    )
                    persisted1 = json.loads(run_file.read_text(encoding="utf-8"))["metadata"]["langfuse"]
                    self.assertEqual(persisted1["score_action"], "failed_presend")
                    self.assertFalse(persisted1["score_post_uncertain"])

                    s2 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=2, verify_delay_s=0.0)
                    run2_calls = list(call_log)
                    persisted2 = json.loads(run_file.read_text(encoding="utf-8"))["metadata"]["langfuse"]
            finally:
                delattr(http.client.HTTPConnection, "_orig_putrequest")

        first_score_post_idx = next(
            i for i, (m, p) in enumerate(run2_calls) if m == "POST" and p == "/api/public/scores"
        )
        self.assertTrue(
            any(m == "GET" and p.startswith("/api/public/v3/scores?") for m, p in run2_calls[:first_score_post_idx])
        )
        self.assertEqual(s2["status"], "completed")
        self.assertEqual(s2["span_posted_count"], 0)
        self.assertEqual(s2["score_posted_count"], 1)
        self.assertEqual(s2["uncertain_count"], 0)
        self.assertEqual(s2["verified_count"], 1)
        self.assertEqual(s2["results"][0]["action"], "reused_score_uploaded")
        self.assertEqual(s2["results"][0]["score_action"], "uploaded")
        self.assertNotIn("upload_history", persisted2)

        # Case B: score read timeout and bare handshake URLError remain uncertain and block retry
        for label, exc in (
            ("read_timeout", TimeoutError("The read operation timed out")),
            ("bare_handshake_urlerror", urllib.error.URLError(TimeoutError(_HANDSHAKE_TIMEOUT_MSG))),
        ):
            with self.subTest(score_case=label), tempfile.TemporaryDirectory() as tmp:
                exp_id_b = f"exp-sc-{label}"
                exp_dir = Path(tmp) / exp_id_b
                _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": exp_id_b})
                _write_json(exp_dir / "runs" / "tr-score-presend.json", trace_doc)
                _, payload_b = build_otlp_payload(trace_obj, experiment_id=exp_id_b)
                obs_b = _otlp_to_v2_observations(payload_b)
                calls = {"score_posts": 0}

                def _http(m: str, u: str, h: dict[str, str], b: bytes | None, t: float) -> tuple[int, bytes]:
                    if m == "GET" and u.endswith("/api/public/projects"):
                        return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                    if m == "GET" and "/v2/observations?" in u:
                        return 200, json.dumps({"data": obs_b, "meta": {"cursor": None}}).encode()
                    if m == "GET" and "/v3/scores?" in u:
                        return 200, json.dumps({"data": []}).encode()
                    if m == "POST" and u.endswith("/api/public/scores"):
                        calls["score_posts"] += 1
                        raise exc
                    raise AssertionError(f"Unexpected call: {m} {u}")

                s1 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=_http)
                self.assertEqual(calls["score_posts"], 1)
                self.assertEqual(s1["uncertain_count"], 1)
                self.assertEqual(s1["results"][0]["score_action"], "uncertain")
                self.assertTrue(s1["results"][0]["score_post_uncertain"])
                self.assertEqual(s1["results"][0]["score_post_count"], 1)

                s2 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=_http)
                self.assertEqual(calls["score_posts"], 1)
                self.assertEqual(s2["uncertain_count"], 1)
                self.assertEqual(s2["results"][0]["score_action"], "blocked_uncertain")
                self.assertEqual(s2["results"][0]["score_post_count"], 0)

        # Case C: fresh span upload succeeded, score failed pre-send -> retry reuses spans and posts score
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-sc-after-span"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-sc-after-span"})
            _write_json(exp_dir / "runs" / "tr-score-presend.json", trace_doc)
            expected_id_c, expected_payload_c = build_otlp_payload(trace_obj, experiment_id="exp-sc-after-span")
            expected_obs_c = _otlp_to_v2_observations(expected_payload_c)
            expected_score_c = build_score_payload(trace_obj, otlp_trace_id=expected_id_c, experiment_id="exp-sc-after-span")
            assert expected_score_c is not None
            state_c = {"obs": [], "scores": [], "span_posts": 0, "score_posts": 0}

            def _http_c(m: str, u: str, h: dict[str, str], b: bytes | None, t: float) -> tuple[int, bytes]:
                if m == "GET" and u.endswith("/api/public/projects"):
                    return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                if m == "GET" and "/v2/observations?" in u:
                    return 200, json.dumps({"data": state_c["obs"], "meta": {"cursor": None}}).encode()
                if m == "GET" and "/v3/scores?" in u:
                    return 200, json.dumps({"data": state_c["scores"]}).encode()
                if m == "POST" and u.endswith("/api/public/otel/v1/traces"):
                    state_c["span_posts"] += 1
                    state_c["obs"] = list(expected_obs_c)
                    return 200, json.dumps({}).encode()
                if m == "POST" and u.endswith("/api/public/scores"):
                    state_c["score_posts"] += 1
                    if state_c["score_posts"] == 1:
                        raise PreSendNetworkError("tls_handshake", TimeoutError(_HANDSHAKE_TIMEOUT_MSG))
                    state_c["scores"] = [_v3_score_row(expected_score_c)]
                    return 202, json.dumps({"message": "Accepted"}).encode()
                raise AssertionError(f"Unexpected call: {m} {u}")

            s1 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=_http_c)
            self.assertEqual(state_c["span_posts"], 1)
            self.assertEqual(state_c["score_posts"], 1)
            self.assertEqual(s1["span_posted_count"], 1)
            self.assertEqual(s1["score_posted_count"], 0)
            self.assertEqual(s1["uncertain_count"], 0)
            self.assertEqual(s1["results"][0]["score_action"], "failed_presend")
            self.assertFalse(s1["results"][0]["score_post_uncertain"])
            self.assertFalse(s1["results"][0]["verified"])

            s2 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=_http_c)
            self.assertEqual(state_c["span_posts"], 1)
            self.assertEqual(state_c["score_posts"], 2)
            self.assertEqual(s2["status"], "completed")
            self.assertEqual(s2["span_posted_count"], 0)
            self.assertEqual(s2["score_posted_count"], 1)
            self.assertEqual(s2["verified_count"], 1)
            self.assertEqual(s2["results"][0]["action"], "reused_score_uploaded")

    def test_persisted_uncertain_receipt_with_handshake_string_never_upgraded(self) -> None:
        cfg = _make_cfg()
        trace_doc = _make_trace_doc("tr-legacy-uncertain")
        trace_obj = Trace.from_dict(trace_doc)
        otlp_id, expected_payload = build_otlp_payload(trace_obj, experiment_id="exp-legacy")
        expected_obs = _otlp_to_v2_observations(expected_payload)
        expected_score = build_score_payload(trace_obj, otlp_trace_id=otlp_id, experiment_id="exp-legacy")
        assert expected_score is not None

        # Legacy uncertain span receipt containing the handshake timeout message stays blocked.
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-legacy"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-legacy"})
            doc_span = json.loads(json.dumps(trace_doc))
            doc_span["metadata"]["langfuse"] = {
                "trace_id": otlp_id,
                "mapping_version": 3,
                "uploaded": False,
                "action": "uncertain_upload",
                "upload_state": "uncertain",
                "trace_action": "uncertain",
                "span_post_attempted": True,
                "span_post_count": 1,
                "span_post_uncertain": True,
                "error": f"OTLP upload network error: <urlopen error {_HANDSHAKE_TIMEOUT_MSG}>",
            }
            _write_json(exp_dir / "runs" / "tr-legacy-uncertain.json", doc_span)

            def _http_empty(m: str, u: str, h: dict[str, str], b: bytes | None, t: float) -> tuple[int, bytes]:
                if m == "GET" and u.endswith("/api/public/projects"):
                    return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                if m == "GET" and "/v2/observations?" in u:
                    return 200, json.dumps({"data": [], "meta": {"cursor": None}}).encode()
                if m == "GET" and "/v3/scores?" in u:
                    return 200, json.dumps({"data": []}).encode()
                raise AssertionError(f"Legacy uncertain span receipt must not POST: {m} {u}")

            summary = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=_http_empty)
            self.assertEqual(summary["span_posted_count"], 0)
            self.assertEqual(summary["uncertain_count"], 1)
            self.assertEqual(summary["results"][0]["action"], "blocked_uncertain")
            self.assertTrue(summary["results"][0]["span_post_uncertain"])

        # Legacy uncertain score receipt containing the handshake timeout message stays blocked.
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-legacy-score"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-legacy"})
            doc_score = json.loads(json.dumps(trace_doc))
            doc_score["metadata"]["langfuse"] = {
                "trace_id": otlp_id,
                "mapping_version": 3,
                "uploaded": True,
                "reused": True,
                "score_uploaded": False,
                "score_id": None,
                "attempted_score_id": expected_score["id"],
                "score_action": "uncertain",
                "score_post_attempted": True,
                "score_post_count": 1,
                "score_post_uncertain": True,
                "error": f"Score upload network error: <urlopen error {_HANDSHAKE_TIMEOUT_MSG}>",
            }
            _write_json(exp_dir / "runs" / "tr-legacy-uncertain.json", doc_score)

            def _http_obs_only(m: str, u: str, h: dict[str, str], b: bytes | None, t: float) -> tuple[int, bytes]:
                if m == "GET" and u.endswith("/api/public/projects"):
                    return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                if m == "GET" and "/v2/observations?" in u:
                    return 200, json.dumps({"data": expected_obs, "meta": {"cursor": None}}).encode()
                if m == "GET" and "/v3/scores?" in u:
                    return 200, json.dumps({"data": []}).encode()
                raise AssertionError(f"Legacy uncertain score receipt must not POST: {m} {u}")

            summary = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=_http_obs_only)
            self.assertEqual(summary["score_posted_count"], 0)
            self.assertEqual(summary["uncertain_count"], 1)
            self.assertEqual(summary["results"][0]["score_action"], "blocked_uncertain")
            self.assertTrue(summary["results"][0]["score_post_uncertain"])


if __name__ == "__main__":
    unittest.main()
