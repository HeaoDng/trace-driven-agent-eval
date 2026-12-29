"""Focused unit tests for experiment assembly, read-only localhost server, and mocked Langfuse uploader."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest import mock

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from trace_attribution.cli import main as cli_main
from trace_attribution.evalset_manager import verify_store_integrity
from trace_attribution.experiments import assemble_experiment, strip_private_reasoning
from trace_attribution.langfuse_adapter import convert_langfuse_export
from trace_attribution.langfuse_live import (
    LangfuseConfig,
    LangfuseError,
    OTLP_MAPPING_VERSION,
    _deterministic_score_id,
    _inspect_remote_observations,
    _unpack_otel_attrs,
    _verify_fetched_score,
    build_otlp_payload,
    build_score_payload,
    fetch_trace_export,
    to_otel_trace_id,
    upload_experiment,
    upload_trace,
)
from trace_attribution.live_runner import LOCK_FILENAME, ExperimentLock
from trace_attribution.schema import Trace
from trace_attribution.web_server import create_server


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_trace_dict(
    *,
    trace_id: str,
    task_id: str,
    agent_version: str,
    trial_index: int,
    passed: bool | None,
    events: list[dict[str, Any]] | None = None,
    error: str | None = None,
    grader_passed: bool | None = None,
    assertions: list[dict[str, Any]] | None = None,
    final_response: str = "done",
    secret_note: str | None = None,
) -> dict[str, Any]:
    gp = passed if grader_passed is None else grader_passed
    meta: dict[str, Any] = {
        "task_title": f"Task {task_id}",
        "input": {"task_id": task_id, "prompt": "Solve task"},
        "final_response": final_response,
        "duration_ms": 250,
        "grader": {
            "passed": gp,
            "assertions": assertions
            if assertions is not None
            else [{"name": "state_check", "passed": bool(gp), "expected": 1, "actual": 1 if gp else 0}],
        },
        "provenance": {
            "kind": "live_model",
            "harness": "deepseek-harness",
            "harness_version": "0.1.0",
            "model": "nvidia/nemotron-3.5-super-vl:free",
            "provider": "OpenRouter",
            "environment_kind": "local_controlled_sandbox",
        },
    }
    if secret_note:
        meta["api_key"] = secret_note
    return {
        "trace_id": trace_id,
        "session_id": f"sess_{trace_id}",
        "task_id": task_id,
        "agent_version": agent_version,
        "trial_index": trial_index,
        "passed": passed,
        "error": error,
        "environment_config": {"sandbox": "clean", "model": "nvidia/nemotron-3.5-super-vl:free"},
        "events": events
        if events is not None
        else [
            {
                "seq": 1,
                "event_id": f"{trace_id}-m1",
                "parent_event_id": None,
                "type": "model.generation",
                "source": "prompt",
                "payload": {"model": "nvidia/nemotron-3.5-super-vl:free", "input": "hi", "output": "ok"},
                "outcome": "ok",
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                "timestamp": "2026-12-28T12:00:00Z",
            },
            {
                "seq": 2,
                "event_id": f"{trace_id}-t1",
                "parent_event_id": f"{trace_id}-m1",
                "type": "tool.call",
                "source": "action",
                "payload": {
                    "tool": "write_file",
                    "args": {"idempotency_key": "k-1"} if agent_version == "v2" else {},
                },
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:01Z",
            },
        ],
        "final_state": {"ok": bool(passed)},
        "metadata": meta,
    }


def _create_complete_experiment(root: Path, exp_id: str = "exp-complete", *, status: str = "completed") -> Path:
    exp_dir = root / exp_id
    _write_json(
        exp_dir / "experiment.meta.json",
        {
            "schema_version": 1,
            "id": exp_id,
            "title": "Test Live Experiment",
            "created_at": "2026-12-28T12:00:00Z",
            "status": status,
            "provenance": {
                "kind": "live_model",
                "harness": "deepseek-harness",
                "harness_version": "0.1.0",
                "model": "nvidia/nemotron-3.5-super-vl:free",
                "provider": "OpenRouter",
                "environment_kind": "local_controlled_sandbox",
            },
            "config": {
                "trials": 2,
                "baseline_version": "v1",
                "candidate_version": "v2",
            },
            "tasks": [
                {"id": "t-chal", "title": "Challenge", "description": "desc", "split": "challenge"},
                {"id": "t-reg", "title": "Regression", "description": "desc", "split": "regression"},
            ],
        },
    )
    _write_json(
        exp_dir / "manifest.json",
        {
            "baseline_version": "v1",
            "candidate_version": "v2",
            "items": [
                {
                    "category": "action",
                    "target": "write_file",
                    "summary": "Pass idempotency_key on write_file",
                }
            ],
        },
    )
    for task_id, base_pass in (("t-chal", False), ("t-reg", True)):
        for ver, passed in (("v1", base_pass), ("v2", True)):
            for trial in (0, 1):
                tid = f"{task_id}-{ver}-t{trial}"
                _write_json(
                    exp_dir / "runs" / f"{tid}.json",
                    _make_trace_dict(
                        trace_id=tid,
                        task_id=task_id,
                        agent_version=ver,
                        trial_index=trial,
                        passed=passed,
                    ),
                )
    return exp_dir


class TestExperimentAssembly(unittest.TestCase):
    def test_complete_experiment_bundle_and_eligibility_without_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = _create_complete_experiment(Path(tmp))
            bundle = assemble_experiment(exp_dir, write=True)

            self.assertEqual(bundle["schema_version"], 1)
            self.assertTrue((exp_dir / "experiment.json").exists())
            self.assertTrue(bundle["metrics"]["complete"])
            self.assertEqual(bundle["metrics"]["missing_runs"], [])
            self.assertTrue(bundle["metrics"]["gate"]["passed"])
            self.assertEqual(len(bundle["runs"]), 8)
            self.assertEqual(len(bundle["comparisons"]), 4)
            self.assertEqual(bundle["langfuse"]["uploaded_count"], 0)
            self.assertEqual(bundle["langfuse"]["failed_count"], 0)

            self.assertEqual(len(bundle["promotions"]), 1)
            promo = bundle["promotions"][0]
            self.assertEqual(promo["task_id"], "t-chal")
            self.assertTrue(promo["eligible"])
            self.assertFalse(promo["promoted"])
            self.assertEqual(promo["causal_status"], "unverified")
            self.assertTrue(promo["counterfactual_required"])

            # Explicit promotion writes immutable store while preserving causal_status=unverified.
            store = Path(tmp) / "evalset"
            promoted_bundle = assemble_experiment(exp_dir, evalset_dir=store, auto_promote=True)
            self.assertTrue(promoted_bundle["promotions"][0]["promoted"])
            self.assertEqual(promoted_bundle["promotions"][0]["causal_status"], "unverified")
            ok, errors = verify_store_integrity(store)
            self.assertTrue(ok, msg=str(errors))

    def test_incomplete_matrix_and_malformed_and_tmp_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = _create_complete_experiment(Path(tmp))
            (exp_dir / "runs" / "t-chal-v2-t1.json").unlink()
            (exp_dir / "runs" / ".inprogress.json.tmp").write_text("{partial", encoding="utf-8")
            (exp_dir / "runs" / "broken.json").write_text("{not-json", encoding="utf-8")

            bundle = assemble_experiment(exp_dir)
            self.assertFalse(bundle["metrics"]["complete"])
            self.assertFalse(bundle["metrics"]["gate"]["passed"])
            self.assertEqual(len(bundle["metrics"]["missing_runs"]), 1)
            self.assertEqual(bundle["metrics"]["missing_runs"][0]["trial_index"], 1)
            self.assertTrue(any("broken.json" in w for w in bundle["warnings"]))
            self.assertFalse(bundle["promotions"][0]["eligible"])
            self.assertEqual(bundle["promotions"][0]["causal_status"], "unverified")

    def test_duplicate_slot_not_counted_as_extra_trial_and_blocks_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = _create_complete_experiment(Path(tmp))
            dup_fail = _make_trace_dict(
                trace_id="t-reg-v2-t0-dup",
                task_id="t-reg",
                agent_version="v2",
                trial_index=0,
                passed=False,
            )
            _write_json(exp_dir / "runs" / "t-reg-v2-t0-dup.json", dup_fail)

            bundle = assemble_experiment(exp_dir)
            self.assertFalse(bundle["metrics"]["complete"])
            self.assertFalse(bundle["metrics"]["gate"]["passed"])
            self.assertEqual(len(bundle["runs"]), 9)
            reg_cand = next(m for m in bundle["metrics"]["candidate"] if m["task_id"] == "t-reg")
            self.assertEqual(reg_cand["k"], 2)
            self.assertEqual(reg_cand["pass_count"], 1)
            self.assertFalse(reg_cand["pass_pow_k"])
            self.assertTrue(any("Duplicate runs" in w for w in bundle["warnings"]))

    def test_running_status_blocks_gate_even_with_full_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = _create_complete_experiment(Path(tmp), status="running")
            bundle = assemble_experiment(exp_dir)
            self.assertTrue(bundle["metrics"]["complete"])
            self.assertFalse(bundle["metrics"]["gate"]["passed"])
            self.assertTrue(any("running" in r for r in bundle["metrics"]["gate"]["reasons"]))

    def test_infra_error_blocks_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = _create_complete_experiment(Path(tmp))
            err_trace = _make_trace_dict(
                trace_id="t-chal-v2-t0",
                task_id="t-chal",
                agent_version="v2",
                trial_index=0,
                passed=False,
                error="HTTP 429 rate limited",
            )
            _write_json(exp_dir / "runs" / "t-chal-v2-t0.json", err_trace)

            bundle = assemble_experiment(exp_dir)
            self.assertFalse(bundle["metrics"]["gate"]["passed"])
            self.assertTrue(any("infra" in r.lower() or "error" in r.lower() for r in bundle["metrics"]["gate"]["reasons"]))
            self.assertTrue(any("429" in w for w in bundle["warnings"]))

    def test_never_infer_pass_from_self_report_or_contradicting_grader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = _create_complete_experiment(Path(tmp))
            ungraded = _make_trace_dict(
                trace_id="t-chal-v2-t0",
                task_id="t-chal",
                agent_version="v2",
                trial_index=0,
                passed=None,
                grader_passed=True,
                final_response="I completed everything successfully!",
            )
            contradiction = _make_trace_dict(
                trace_id="t-reg-v2-t1",
                task_id="t-reg",
                agent_version="v2",
                trial_index=1,
                passed=True,
                assertions=[{"name": "disk_check", "passed": False, "expected": 1, "actual": 0}],
            )
            _write_json(exp_dir / "runs" / "t-chal-v2-t0.json", ungraded)
            _write_json(exp_dir / "runs" / "t-reg-v2-t1.json", contradiction)

            bundle = assemble_experiment(exp_dir)
            self.assertFalse(bundle["metrics"]["complete"])
            self.assertFalse(bundle["metrics"]["gate"]["passed"])
            chal_cand = next(m for m in bundle["metrics"]["candidate"] if m["task_id"] == "t-chal")
            reg_cand = next(m for m in bundle["metrics"]["candidate"] if m["task_id"] == "t-reg")
            self.assertEqual(chal_cand["pass_count"], 1)
            self.assertEqual(reg_cand["pass_count"], 1)
            self.assertTrue(any("passed=null" in w for w in bundle["warnings"]))
            self.assertTrue(any("assertion failed" in w for w in bundle["warnings"]))

    def test_cli_assemble_and_upload_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = _create_complete_experiment(Path(tmp))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["assemble", "--experiment-dir", str(exp_dir), "--write", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["metrics"]["gate"]["passed"])

            # --promote without --evalset-dir fails cleanly
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(err_buf):
                rc_bad = cli_main(["assemble", "--experiment-dir", str(exp_dir), "--promote", "--json"])
            self.assertEqual(rc_bad, 1)

            # Empty experiment directory does not fabricate upload data
            empty_exp = Path(tmp) / "empty-exp"
            empty_exp.mkdir()
            up_buf = io.StringIO()
            with contextlib.redirect_stdout(up_buf):
                rc_up = cli_main(["upload-langfuse", "--experiment-dir", str(empty_exp), "--json"])
            self.assertEqual(rc_up, 2)
            up_payload = json.loads(up_buf.getvalue())
            self.assertEqual(up_payload["status"], "no_traces")
            self.assertEqual(up_payload["uploaded_count"], 0)


class TestWebServer(unittest.TestCase):
    def _start_server(self, data_dir: Path, web_dir: Path):
        server = create_server(data_dir, host="127.0.0.1", port=0, web_dir=web_dir)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread

    def _request(self, server, method: str, path: str) -> tuple[int, dict[str, str], bytes]:
        port = server.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(method, path)
            resp = conn.getresponse()
            body = resp.read()
            headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, headers, body
        finally:
            conn.close()

    def test_empty_dir_health_and_static_serving_and_security(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "live-empty"
            web_dir = Path(tmp) / "web"
            web_dir.mkdir()
            (web_dir / "index.html").write_text("<!doctype html><h1>ok</h1>", encoding="utf-8")
            (web_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")
            (web_dir / "style.css").write_text("body { color: #000; }", encoding="utf-8")
            secret_env_val = "sk-lf-test-never-expose-999999"

            with mock.patch.dict("os.environ", {"LANGFUSE_SECRET_KEY": secret_env_val}):
                server, thread = self._start_server(data_dir, web_dir)
                try:
                    st, hdr, body = self._request(server, "GET", "/api/health")
                    self.assertEqual(st, 200)
                    self.assertEqual(json.loads(body), {"status": "ok"})
                    self.assertEqual(hdr["x-content-type-options"], "nosniff")
                    self.assertNotIn(secret_env_val, body.decode("utf-8"))

                    st, _, body = self._request(server, "GET", "/api/experiments")
                    self.assertEqual(st, 200)
                    self.assertEqual(json.loads(body), {"experiments": []})

                    st, hdr, body = self._request(server, "GET", "/")
                    self.assertEqual(st, 200)
                    self.assertIn("text/html", hdr["content-type"])
                    self.assertIn(b"<h1>ok</h1>", body)

                    st, hdr, _ = self._request(server, "GET", "/app.js")
                    self.assertEqual(st, 200)
                    self.assertIn("javascript", hdr["content-type"])

                    st, hdr, _ = self._request(server, "GET", "/style.css")
                    self.assertEqual(st, 200)
                    self.assertIn("text/css", hdr["content-type"])

                    # Path traversal checks
                    for bad_path in (
                        "/../secret",
                        "/%2e%2e/secret",
                        "/api/experiments/../secret",
                        "/api/experiments/%2e%2e/secret",
                        "/api/experiments/exp1%2fother",
                        "/api/experiments/exp1/raw/..%5csecret",
                    ):
                        st, _, _ = self._request(server, "GET", bad_path)
                        self.assertEqual(st, 400, msg=bad_path)

                    # Read-only enforcement
                    for method in ("POST", "PUT", "DELETE"):
                        st, hdr, _ = self._request(server, method, "/api/experiments")
                        self.assertEqual(st, 405, msg=method)
                        self.assertEqual(hdr["allow"], "GET, HEAD")
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=2)

    def test_serves_experiments_malformed_error_and_redacted_raw(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "live"
            web_dir = Path(tmp) / "web"
            web_dir.mkdir()
            exp_dir = _create_complete_experiment(data_dir, "exp-001")
            raw_dir = exp_dir / "raw"
            raw_dir.mkdir()
            (raw_dir / "t-chal-v1-t0.jsonl").write_text(
                json.dumps(
                    {
                        "type": "tool.call",
                        "api_key": "sk-dummy-secret-value-1234",
                        "reasoning_content": "hidden chain of thought",
                        "output": "visible output",
                    }
                )
                + "\n"
                + '{"truncated": "partial-line',
                encoding="utf-8",
            )
            bad_dir = data_dir / "exp-bad"
            bad_dir.mkdir()
            (bad_dir / "experiment.meta.json").write_text("{bad json", encoding="utf-8")

            server, thread = self._start_server(data_dir, web_dir)
            try:
                st, _, body = self._request(server, "GET", "/api/experiments")
                self.assertEqual(st, 200)
                items = json.loads(body)["experiments"]
                by_id = {item["id"]: item for item in items}
                self.assertEqual(by_id["exp-001"]["run_count"], 8)
                self.assertEqual(by_id["exp-001"]["pass_count"], 6)
                self.assertEqual(by_id["exp-001"]["expected_run_count"], 8)
                self.assertTrue(by_id["exp-001"]["gate_passed"])
                self.assertEqual(by_id["exp-bad"]["status"], "error")

                st, _, body = self._request(server, "GET", "/api/experiments/exp-001")
                self.assertEqual(st, 200)
                self.assertEqual(json.loads(body)["id"], "exp-001")

                st, _, body = self._request(server, "GET", "/api/experiments/exp-bad")
                self.assertEqual(st, 422)
                self.assertIn("error", json.loads(body))

                st, hdr, body = self._request(server, "GET", "/api/experiments/exp-001/raw/t-chal-v1-t0")
                self.assertEqual(st, 200)
                self.assertIn("text/plain", hdr["content-type"])
                text = body.decode("utf-8")
                self.assertNotIn("sk-dummy-secret-value-1234", text)
                self.assertNotIn("hidden chain of thought", text)
                self.assertIn("visible output", text)
                self.assertIn("[REDACTED]", text)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_serves_standalone_trace_json_and_lists_trace_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "traces"
            web_dir = Path(tmp) / "web"
            web_dir.mkdir()
            trace_path = data_dir / "codex-historical-session.trace.json"
            _write_json(
                trace_path,
                _make_trace_dict(
                    trace_id="codex-historical-session",
                    task_id="historical",
                    agent_version="codex-cli@0.147.0",
                    trial_index=0,
                    passed=True,
                    secret_note="sk-standalone-secret-value-123456",
                ),
            )

            server, thread = self._start_server(data_dir, web_dir)
            try:
                st, _, body = self._request(server, "GET", "/api/traces")
                self.assertEqual(st, 200)
                listing = json.loads(body)
                self.assertEqual(len(listing["traces"]), 1)
                self.assertEqual(listing["traces"][0]["path"], "codex-historical-session.trace.json")
                self.assertEqual(listing["traces"][0]["event_count"], 2)

                st, _, body = self._request(
                    server,
                    "GET",
                    "/api/traces/codex-historical-session.trace.json",
                )
                self.assertEqual(st, 200)
                payload = json.loads(body)
                self.assertEqual(payload["trace_id"], "codex-historical-session")
                self.assertNotIn("sk-standalone-secret-value-123456", body.decode("utf-8"))
                self.assertEqual(payload["metadata"]["api_key"], "[REDACTED]")

                st, _, _ = self._request(server, "GET", "/api/traces/../secret.json")
                self.assertEqual(st, 400)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_imports_codex_jsonl_into_redacted_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "traces"
            web_dir = Path(tmp) / "web"
            web_dir.mkdir()
            fixture = (_PROJECT_ROOT / "examples" / "fixtures" / "codex_exec_sample.jsonl").read_text(
                encoding="utf-8"
            )

            server, thread = self._start_server(data_dir, web_dir)
            try:
                body = json.dumps(
                    {
                        "filename": "codex-session.jsonl",
                        "content": fixture,
                        "task_id": "refund-zh",
                        "agent_version": "codex-cli@test",
                        "trial_index": 1,
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                port = server.server_address[1]
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request(
                        "POST",
                        "/api/traces/import/codex",
                        body=body,
                        headers={
                            "Content-Type": "application/json",
                            "Content-Length": str(len(body)),
                            "Origin": f"http://127.0.0.1:{port}",
                        },
                    )
                    response = conn.getresponse()
                    payload = json.loads(response.read())
                finally:
                    conn.close()

                self.assertEqual(response.status, 201)
                self.assertEqual(payload["task_id"], "refund-zh")
                self.assertEqual(payload["trial_index"], 1)
                self.assertGreater(payload["event_count"], 0)
                imported = data_dir / payload["path"]
                self.assertTrue(imported.is_file())
                imported_text = imported.read_text(encoding="utf-8")
                self.assertNotIn("sk-fake-codex-000000", imported_text)
                self.assertNotIn("PRIVATE_COT_MUST_NOT_LEAK", imported_text)
                self.assertIn("[REDACTED]", imported_text)
                self.assertIn("agent.reasoning", imported_text)

                st, _, listing_body = self._request(server, "GET", "/api/traces")
                self.assertEqual(st, 200)
                listing = json.loads(listing_body)
                self.assertEqual(len(listing["traces"]), 1)
                self.assertEqual(listing["traces"][0]["path"], payload["path"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_codex_import_rejects_cross_origin_and_bad_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "traces"
            web_dir = Path(tmp) / "web"
            web_dir.mkdir()
            server, thread = self._start_server(data_dir, web_dir)
            try:
                port = server.server_address[1]
                for origin, filename, expected in (
                    ("https://evil.example", "ok.jsonl", 403),
                    (f"http://127.0.0.1:{port}", "..\\escape.jsonl", 400),
                    (f"http://127.0.0.1:{port}", "ok.txt", 400),
                ):
                    body = json.dumps({"filename": filename, "content": "{}\n"}).encode("utf-8")
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    try:
                        conn.request(
                            "POST",
                            "/api/traces/import/codex",
                            body=body,
                            headers={
                                "Content-Type": "application/json",
                                "Content-Length": str(len(body)),
                                "Origin": origin,
                            },
                        )
                        response = conn.getresponse()
                        response.read()
                    finally:
                        conn.close()
                    self.assertEqual(response.status, expected)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_refuses_non_loopback_host(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                create_server(tmp, host="0.0.0.0", port=0)

    def test_web_bundle_export_preserves_clean_json_strings_and_redacts_secrets(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node is required to execute src/trace_attribution/web/app.js")

        app_js = _PROJECT_ROOT / "src" / "trace_attribution" / "web" / "app.js"
        policy_key = (
            '["normal", 2, ["EMPTY_RESPONSE", "RATE_LIMIT", "SERVER", "TIMEOUT", "TRANSPORT"], 500, 10000, 0.1]'
        )
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "live"
            web_dir = Path(tmp) / "web"
            web_dir.mkdir()
            exp_dir = _create_complete_experiment(data_dir, "exp-policy")
            trace_path = exp_dir / "runs" / "t-chal-v1-t0.json"
            trace_data = json.loads(trace_path.read_text(encoding="utf-8"))
            trace_data["events"].append(
                {
                    "seq": 3,
                    "event_id": "t-chal-v1-t0-r1",
                    "parent_event_id": "t-chal-v1-t0-m1",
                    "type": "llm.retry",
                    "source": "runtime",
                    "payload": {
                        "mode": "normal",
                        "policyKey": policy_key,
                    },
                    "outcome": "retry",
                    "usage": {},
                    "timestamp": "2026-12-28T12:00:02Z",
                }
            )
            _write_json(trace_path, trace_data)

            server, thread = self._start_server(data_dir, web_dir)
            try:
                st, _, body = self._request(server, "GET", "/api/experiments/exp-policy")
                self.assertEqual(st, 200)
                api_text = body.decode("utf-8")
                api_bundle = json.loads(api_text)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

        js_script = r"""
const assert = require("assert");
const app = require(process.argv[1]);
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));

// 1. Real API bundle roundtrip: clean JSON strings (including policyKey) stay byte-for-byte identical.
const exportedText = JSON.stringify(app.scrubForDisplay(input.apiBundle), null, 2);
process.stdout.write(exportedText);

// 2. Unit assertions for fidelity, secrets, reasoning, nested JSON strings, and duplicate object keys.
const policyKey = input.policyKey;
assert.strictEqual(app.scrubForDisplay(policyKey), policyKey);
assert.strictEqual(app.scrubForDisplay('{"b": 2, "a": 1.0}'), '{"b": 2, "a": 1.0}');
assert.strictEqual(app.scrubForDisplay('  ["x", 1, true, null]  '), '  ["x", 1, true, null]  ');
assert.strictEqual(app.scrubForDisplay('{"api_key":"[REDACTED]","ok":true}'), '{"api_key":"[REDACTED]","ok":true}');
assert.strictEqual(
  app.scrubForDisplay('{"reasoning":"[已隐藏内部推理字段]","ok":true}'),
  '{"reasoning":"[已隐藏内部推理字段]","ok":true}'
);
assert.strictEqual(
  app.scrubForDisplay('{"time_to_first_token":120,"policyKey":"[1, 2]"}'),
  '{"time_to_first_token":120,"policyKey":"[1, 2]"}'
);
assert.strictEqual(app.scrubForDisplay('{"a":"\\\\","b":"x\\"y","c":1}'), '{"a":"\\\\","b":"x\\"y","c":1}');
assert.strictEqual(app.scrubForDisplay('[]'), '[]');
assert.strictEqual(app.scrubForDisplay('{}'), '{}');
assert.strictEqual(app.scrubForDisplay('[REDACTED]'), '[REDACTED]');

// Clean nested JSON strings remain intact.
const cleanNested = JSON.stringify({ policyKey: policyKey, meta: '{"k": 1, "n": 1.0}' });
assert.strictEqual(app.scrubForDisplay(cleanNested), cleanNested);

// Sensitive fields and values remain redacted, with stats incremented.
const secStats = { redactedSecretCount: 0, hiddenReasoningCount: 0 };
const secOut = app.scrubForDisplay(
  '{"api_key":"sk-dummy-secret-99999","note":"Bearer dummy-bearer-99999","reasoning":"hidden-cot-text"}',
  secStats
);
assert.ok(!secOut.includes("sk-dummy-secret-99999"));
assert.ok(!secOut.includes("dummy-bearer-99999"));
assert.ok(!secOut.includes("hidden-cot-text"));
assert.ok(secOut.includes("[REDACTED]"));
assert.ok(secOut.includes("[已隐藏内部推理字段]"));
assert.strictEqual(secStats.redactedSecretCount, 1);
assert.strictEqual(secStats.hiddenReasoningCount, 1);

// Unicode-escaped secret/reasoning keys and secret values remain redacted.
const escKeyOut = app.scrubForDisplay('{"\\u0061pi_key":"dummy-val-12345","\\u0074hinking":"hidden-uni-cot"}');
assert.ok(!escKeyOut.includes("dummy-val-12345"));
assert.ok(!escKeyOut.includes("hidden-uni-cot"));
const escValOut = app.scrubForDisplay('{"note":"\\u0073k-dummy-escaped-99999"}');
assert.ok(!escValOut.includes("dummy-escaped-99999"));

// Duplicate object keys (literal, unicode-escaped, value-only, reasoning, empty key, __proto__, nested)
// must never fall through to returning the raw string and leaking shadowed content.
const dupCases = [
  ['{"api_key":"sk-dup-leak-11111","api_key":"[REDACTED]"}', "sk-dup-leak-11111"],
  ['{"api_key":"[REDACTED]","api_key":"sk-dup-leak-22222"}', "sk-dup-leak-22222"],
  ['{"\\u0061pi_key":"sk-dup-leak-33333","api_key":"[REDACTED]"}', "sk-dup-leak-33333"],
  ['{"note":"Bearer dup-bearer-leak-44444","note":"clean"}', "dup-bearer-leak-44444"],
  ['{"reasoning":"dup-hidden-cot-55555","reasoning":""}', "dup-hidden-cot-55555"],
  ['{"":"sk-empty-key-leak-66666","":"clean"}', "sk-empty-key-leak-66666"],
  ['{"__proto__":{"api_key":"sk-proto-leak-77777"},"__proto__":{"ok":true}}', "sk-proto-leak-77777"],
  ['[{"a":"Bearer arr-dup-leak-88888","a":"ok"}]', "arr-dup-leak-88888"],
];
for (const [raw, forbidden] of dupCases) {
  const out = app.scrubForDisplay(raw);
  assert.notStrictEqual(out, raw, "duplicate-key JSON must not return raw string: " + raw);
  assert.ok(!out.includes(forbidden), "leaked shadowed value: " + forbidden + " in " + out);
}

// Nested JSON strings with inner secrets, reasoning, or duplicate keys must redact inner and outer.
const nestedDirtyCases = [
  [JSON.stringify({ inner: '{"api_key":"sk-nested-leak-11111","ok":true}' }), "sk-nested-leak-11111"],
  [JSON.stringify({ inner: '{"api_key":"sk-nested-dup-22222","api_key":"[REDACTED]"}' }), "sk-nested-dup-22222"],
  [JSON.stringify({ inner: '{"reasoning_content":"nested-cot-33333","answer":"ok"}' }), "nested-cot-33333"],
  [
    JSON.stringify({
      level1: JSON.stringify({ level2: '{"note":"Bearer deep-nested-44444","note":"safe"}' }),
    }),
    "deep-nested-44444",
  ],
  ['{"inner":"{\\"api_key\\":\\"sk-outer-dup-55555\\"}","inner":"[1, 2]"}', "sk-outer-dup-55555"],
];
for (const [raw, forbidden] of nestedDirtyCases) {
  const out = app.scrubForDisplay(raw);
  assert.notStrictEqual(out, raw, "dirty nested JSON must not return raw string");
  assert.ok(!out.includes(forbidden), "leaked nested value: " + forbidden + " in " + out);
}

// Depth > 32 must still truncate rather than returning original deep JSON string.
let deep = '{"api_key":"sk-deep-secret-99999"}';
for (let i = 0; i < 34; i++) deep = '[' + deep + ']';
const deepOut = app.scrubForDisplay(deep);
assert.notStrictEqual(deepOut, deep);
assert.ok(deepOut.includes("[TRUNCATED_DEPTH]"));
assert.ok(!deepOut.includes("sk-deep-secret-99999"));

// Invalid JSON starting with '{' or '[' still falls back to scrubText.
const badJsonOut = app.scrubForDisplay('[not valid json Bearer fallback-leak-12345]');
assert.ok(!badJsonOut.includes("fallback-leak-12345"));
assert.ok(badJsonOut.includes("[REDACTED]"));

// scrubRawJsonl preserves compact policyKey while still redacting secrets.
const rawLine = JSON.stringify({
  policyKey: policyKey,
  api_key: "sk-jsonl-leak-12345",
  reasoning: "jsonl-cot-12345",
});
const scrubbedLine = JSON.parse(app.scrubRawJsonl(rawLine));
assert.strictEqual(scrubbedLine.policyKey, policyKey);
assert.strictEqual(scrubbedLine.api_key, "[REDACTED]");
assert.strictEqual(scrubbedLine.reasoning, "[已隐藏内部推理字段]");
"""
        proc = subprocess.run(
            [node_bin, "-e", js_script, str(app_js)],
            input=json.dumps({"apiBundle": api_bundle, "policyKey": policy_key}, ensure_ascii=False),
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"node stderr:\n{proc.stderr}")

        downloaded_bundle = json.loads(proc.stdout)
        self.assertEqual(downloaded_bundle, api_bundle)
        run_trace = next(r for r in downloaded_bundle["runs"] if r["trace_id"] == "t-chal-v1-t0")
        retry_ev = next(e for e in run_trace["events"] if e["type"] == "llm.retry")
        self.assertEqual(retry_ev["payload"]["policyKey"], policy_key)
        comp_events = [
            ev
            for comp in downloaded_bundle["comparisons"]
            for d in comp["diff"].get("all_diffs", [])
            for ev in (d.get("baseline_event"), d.get("candidate_event"))
            if isinstance(ev, dict) and isinstance(ev.get("payload"), dict) and "policyKey" in ev["payload"]
        ]
        self.assertTrue(comp_events)
        for ev in comp_events:
            self.assertEqual(ev["payload"]["policyKey"], policy_key)

    def test_standalone_trace_explorer_helpers_and_redaction(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node is required to execute src/trace_attribution/web/app.js")

        app_js = _PROJECT_ROOT / "src" / "trace_attribution" / "web" / "app.js"
        js_script = r"""
const assert = require("assert");
const app = require(process.argv[1]);

const expectedKinds = [
  [{ type: "user.message", outcome: "ok" }, "user"],
  [{ type: "assistant.message", outcome: "ok" }, "assistant"],
  [{ type: "model.generation", outcome: "ok" }, "generation"],
  [{ type: "tool.call", outcome: "ok" }, "tool_call"],
  [{ type: "tool.result", outcome: "ok" }, "tool_result"],
  [{ type: "command.execution", outcome: "ok" }, "command"],
  [{ type: "file.change", outcome: "ok" }, "file_change"],
  [{ type: "reasoning", outcome: "ok" }, "reasoning"],
  [{ type: "agent.reasoning", outcome: "ok" }, "reasoning"],
  [{ type: "agent.error", outcome: "error" }, "error"],
  [{ type: "session.start", outcome: "ok" }, "lifecycle"],
  [{ type: "agent.token_count", outcome: "ok" }, "noise"],
];
for (const [ev, kind] of expectedKinds) {
  assert.strictEqual(app.classifyStandaloneEvent(ev).kind, kind, "kind mismatch for " + ev.type);
}

const trace = {
  trace_id: "stx-test-1",
  session_id: "sess-1",
  task_id: "task-1",
  agent_version: "codex-cli@1.0",
  passed: null,
  environment_config: { api_key: "sk-env-leak-1111111111", model: "gpt-test" },
  metadata: { final_response: "ok", token: "tok-meta-leak-222222" },
  events: [
    {
      seq: 1,
      event_id: "s1",
      parent_event_id: null,
      type: "session.start",
      source: "runtime",
      outcome: "ok",
      timestamp: "2026-12-29T00:00:00.000Z",
      payload: { model: "gpt-test" },
      usage: {},
    },
    {
      seq: 2,
      event_id: "u1",
      parent_event_id: "s1",
      type: "user.message",
      source: "prompt",
      outcome: "ok",
      timestamp: "2026-12-29T00:00:01.000Z",
      payload: { text: "Check Bearer secret-bearer-333333 and fix bug" },
      usage: {},
    },
    {
      seq: 3,
      event_id: "r1",
      parent_event_id: "s1",
      type: "reasoning",
      source: "codex",
      outcome: "ok",
      timestamp: "2026-12-29T00:00:02.000Z",
      payload: { text: "TOP_SECRET_COT_TEXT_444", summary: "HIDDEN_SUMMARY_555", redacted: true },
      usage: {},
    },
    {
      seq: 4,
      event_id: "tc1",
      parent_event_id: "s1",
      type: "tool.call",
      source: "action",
      outcome: "ok",
      timestamp: "2026-12-29T00:00:03.000Z",
      payload: { tool: "write_file", arguments: { path: "a.py", api_key: "sk-arg-leak-6666666666" } },
      usage: { input_tokens: 100, output_tokens: 20 },
    },
    {
      seq: 5,
      event_id: "tr1",
      parent_event_id: "tc1",
      type: "tool.result",
      source: "action",
      outcome: "error",
      timestamp: "2026-12-29T00:00:04.500Z",
      payload: { tool: "write_file", error: "permission denied" },
      usage: {},
    },
    {
      seq: 6,
      event_id: "c1",
      parent_event_id: "s1",
      type: "command.execution",
      source: "action",
      outcome: "ok",
      timestamp: "2026-12-29T00:00:05.000Z",
      payload: { command: "python -m unittest", exit_code: 0, output: "OK" },
      usage: {},
    },
    {
      seq: 7,
      event_id: "f1",
      parent_event_id: "s1",
      type: "file.change",
      source: "action",
      outcome: "ok",
      timestamp: "2026-12-29T00:00:06.000Z",
      payload: { changes: [{ path: "src/app.py", kind: "update" }], paths: ["src/app.py"] },
      usage: {},
    },
    {
      seq: 8,
      event_id: "n1",
      parent_event_id: "s1",
      type: "agent.token_count",
      source: "codex",
      outcome: "ok",
      timestamp: "2026-12-29T00:00:06.500Z",
      payload: { total: 120 },
      usage: {},
    },
    {
      seq: 9,
      event_id: "a1",
      parent_event_id: "missing-parent",
      type: "assistant.message",
      source: "prompt",
      outcome: "ok",
      timestamp: "2026-12-29T00:00:07.000Z",
      payload: { text: "Done", reasoning_content: "HIDDEN_ASSISTANT_COT_777" },
      usage: {},
    },
    // Duplicate event_id and cycle guard checks.
    {
      seq: 10,
      event_id: "a1",
      parent_event_id: "cyc2",
      type: "agent.web_search",
      source: "codex",
      outcome: "ok",
      payload: { query: "docs" },
      usage: {},
    },
    {
      seq: 11,
      event_id: "cyc2",
      parent_event_id: "a1",
      type: "agent.web_search",
      source: "codex",
      outcome: "ok",
      payload: { query: "docs2" },
      usage: {},
    },
  ],
};

const model = app.buildStandaloneTraceModel(trace);
assert.strictEqual(model.entries.length, 11);
assert.strictEqual(model.summary.noiseCount, 1);
assert.strictEqual(model.summary.errorCount, 1);
assert.strictEqual(model.summary.reasoningCount, 1);
assert.strictEqual(model.summary.spanMs, 7000);
assert.strictEqual(model.summary.durationMs, null);
assert.strictEqual(model.byKey.get("tr1").relMs, 4500);
assert.strictEqual(model.byKey.get("a1").key, "a1");
assert.strictEqual(model.byKey.get("a1#2").key, "a1#2");

// Root contains s1, orphan a1, and cycle-broken node without losing any events.
const rootIds = model.tree.roots.map((n) => n.key);
assert.ok(rootIds.includes("s1"));
assert.ok(rootIds.includes("a1"));
assert.strictEqual(model.tree.nodesByKey.get("s1").hasErrorInSubtree, true);
assert.strictEqual(model.tree.nodesByKey.get("tc1").hasErrorInSubtree, true);
assert.strictEqual(model.tree.nodesByKey.get("tc1").children[0].key, "tr1");
assert.strictEqual(model.tree.nodesByKey.get("u1").hasErrorInSubtree, false);

// Ensure secrets and private reasoning never appear in cleanPayload, preview, searchText, or export.
const forbidden = [
  "sk-env-leak-1111111111",
  "tok-meta-leak-222222",
  "secret-bearer-333333",
  "TOP_SECRET_COT_TEXT_444",
  "HIDDEN_SUMMARY_555",
  "sk-arg-leak-6666666666",
  "HIDDEN_ASSISTANT_COT_777",
];
for (const e of model.entries) {
  const dump = JSON.stringify({ p: e.cleanPayload, preview: e.preview, s: e.searchText });
  for (const bad of forbidden) {
    assert.ok(!dump.includes(bad), "leaked " + bad + " in event " + e.key);
  }
}
const exported = JSON.stringify(app.scrubStandaloneTraceForExport(trace));
for (const bad of forbidden) {
  assert.ok(!exported.includes(bad), "leaked " + bad + " in export");
}

// Filters work against redacted search text and event categories.
assert.strictEqual(app.filterStandaloneEvents(model.entries, { search: "TOP_SECRET_COT_TEXT_444" }).length, 0);
assert.strictEqual(app.filterStandaloneEvents(model.entries, { search: "sk-arg-leak" }).length, 0);
assert.strictEqual(app.filterStandaloneEvents(model.entries, { category: "conversation" }).length, 2);
assert.strictEqual(app.filterStandaloneEvents(model.entries, { category: "tool" }).length, 4);
assert.strictEqual(app.filterStandaloneEvents(model.entries, { category: "reasoning" }).length, 1);
assert.strictEqual(app.filterStandaloneEvents(model.entries, { category: "error" }).length, 1);
assert.strictEqual(app.filterStandaloneEvents(model.entries, { hideNoise: true }).length, 10);
assert.strictEqual(app.filterStandaloneEvents(model.entries, { exactType: "command" }).length, 1);
assert.strictEqual(app.filterStandaloneEvents(model.entries, { search: "write_file" }).length, 2);
"""
        proc = subprocess.run(
            [node_bin, "-e", js_script, str(app_js)],
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"node stderr:\n{proc.stderr}")


class TestLangfuseLive(unittest.TestCase):
    def test_config_requires_env_and_sanitizes_secrets(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(LangfuseError):
                LangfuseConfig.from_env()
        cfg = LangfuseConfig(
            base_url="https://us.cloud.langfuse.com",
            public_key="pk-lf-mock-pub",
            secret_key="sk-lf-mock-secret",
        )
        scrubbed = cfg.sanitize("error echoing pk-lf-mock-pub and sk-lf-mock-secret")
        self.assertNotIn("pk-lf-mock-pub", scrubbed)
        self.assertNotIn("sk-lf-mock-secret", scrubbed)

    @staticmethod
    def _ns_to_iso_ms(ns_str: str) -> str:
        ms = int(ns_str) // 1_000_000
        dt = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
        return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")

    @classmethod
    def _otlp_to_v2_observations(
        cls,
        otlp_payload: dict[str, Any],
        *,
        stringify_ints: bool = False,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        spans = otlp_payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
        for sp in spans:
            attrs = _unpack_otel_attrs(sp)
            meta: dict[str, Any] = {}
            for k, v in attrs.items():
                if k.startswith("langfuse.trace.metadata."):
                    short = k.removeprefix("langfuse.trace.metadata.")
                    meta[short] = str(v) if (stringify_ints and isinstance(v, int) and not isinstance(v, bool)) else v
                elif k.startswith("langfuse.observation.metadata."):
                    short = k.removeprefix("langfuse.observation.metadata.")
                    meta[short] = str(v) if (stringify_ints and isinstance(v, int) and not isinstance(v, bool)) else v
            row: dict[str, Any] = {
                "id": sp["spanId"],
                "traceId": sp["traceId"],
                "parentObservationId": sp.get("parentSpanId"),
                "type": str(attrs.get("langfuse.observation.type") or "SPAN").upper(),
                "name": sp["name"],
                "startTime": cls._ns_to_iso_ms(sp["startTimeUnixNano"]),
                "endTime": cls._ns_to_iso_ms(sp["endTimeUnixNano"]),
                "version": attrs.get("langfuse.version"),
                "environment": attrs.get("langfuse.environment"),
                "level": attrs.get("langfuse.observation.level", "DEFAULT"),
                "statusMessage": attrs.get("langfuse.observation.status_message"),
                "metadata": meta,
            }
            if "langfuse.observation.model.name" in attrs:
                row["model"] = attrs["langfuse.observation.model.name"]
            if "langfuse.observation.input" in attrs:
                raw_in = attrs["langfuse.observation.input"]
                try:
                    row["input"] = json.loads(raw_in)
                except (TypeError, json.JSONDecodeError):
                    row["input"] = raw_in
            if "langfuse.observation.output" in attrs:
                raw_out = attrs["langfuse.observation.output"]
                try:
                    row["output"] = json.loads(raw_out)
                except (TypeError, json.JSONDecodeError):
                    row["output"] = raw_out
            rows.append(row)
        return rows

    def test_mocked_upload_verify_roundtrip_and_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-lf"
            _write_json(
                exp_dir / "experiment.meta.json",
                {"schema_version": 1, "id": "exp-lf", "provenance": {"environment_kind": "local_controlled_sandbox"}},
            )
            trace_dict = _make_trace_dict(
                trace_id="local-trace-1",
                task_id="t-chal",
                agent_version="v2",
                trial_index=0,
                passed=True,
                secret_note="sk-should-be-redacted-123456",
            )
            trace_dict["events"][0]["payload"]["reasoning_content"] = "private-thought"
            run_file = exp_dir / "runs" / "local-trace-1.json"
            _write_json(run_file, trace_dict)

            expected_otlp_id = to_otel_trace_id("local-trace-1")
            v2_otlp_id = to_otel_trace_id("local-trace-1", mapping_version=2)
            legacy_otlp_id = to_otel_trace_id("local-trace-1", mapping_version=1)
            self.assertEqual(OTLP_MAPPING_VERSION, 3)
            self.assertNotEqual(expected_otlp_id, v2_otlp_id)
            self.assertNotEqual(expected_otlp_id, legacy_otlp_id)
            calls: list[tuple[str, str, dict[str, str], Any]] = []
            stored_obs: list[dict[str, Any]] = []
            submitted_scores: list[dict[str, Any]] = []

            def fake_http(
                method: str,
                url: str,
                headers: dict[str, str],
                body: bytes | None,
                timeout: float,
            ) -> tuple[int, bytes]:
                parsed_body = json.loads(body.decode("utf-8")) if body else None
                calls.append((method, url, headers, parsed_body))
                if method == "GET" and url.endswith("/api/public/projects"):
                    return 200, json.dumps({"data": [{"id": "proj_123", "name": "test"}]}).encode()
                if method == "POST" and url.endswith("/api/public/otel/v1/traces"):
                    stored_obs.extend(self._otlp_to_v2_observations(parsed_body, stringify_ints=True))
                    return 200, json.dumps({"partialSuccess": {}}).encode()
                if method == "POST" and url.endswith("/api/public/scores"):
                    self.assertIsInstance(parsed_body, list)
                    self.assertEqual(len(parsed_body), 1)
                    sc = parsed_body[0]
                    submitted_scores.append(sc)
                    return 202, json.dumps({"message": "Accepted"}).encode()
                if method == "GET" and "/api/public/v2/observations?" in url:
                    return 200, json.dumps({"data": stored_obs, "meta": {"cursor": None}}).encode()
                if method == "GET" and "/api/public/v3/scores?" in url:
                    return 200, json.dumps({"data": submitted_scores}).encode()
                raise AssertionError(f"Unexpected HTTP call: {method} {url}")

            cfg = LangfuseConfig(
                base_url="https://us.cloud.langfuse.com",
                public_key="pk-lf-mock-pub",
                secret_key="sk-lf-mock-secret",
            )
            export_dir = Path(tmp) / "exports"
            prior_v2_export = export_dir / "local-trace-1.langfuse-v2.json"
            _write_json(prior_v2_export, {"legacy": "keep-intact"})

            summary = upload_experiment(
                exp_dir,
                cfg=cfg,
                verify=True,
                verify_retries=1,
                verify_delay_s=0.0,
                update_metadata=True,
                export_dir=export_dir,
                http_request=fake_http,
            )
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["mapping_version"], 3)
            self.assertEqual(summary["projection_schema"], "otlp_projection_v3")
            self.assertEqual(summary["uploaded_count"], 1)
            self.assertEqual(summary["span_posted_count"], 1)
            self.assertEqual(summary["reused_count"], 0)
            self.assertEqual(summary["score_posted_count"], 1)
            self.assertEqual(summary["score_reused_count"], 0)
            self.assertEqual(summary["uncertain_count"], 0)
            self.assertEqual(summary["failed_count"], 0)
            self.assertEqual(summary["verified_count"], 1)

            # Check OTLP request payload and headers
            otel_call = next(c for c in calls if c[1].endswith("/api/public/otel/v1/traces"))
            self.assertEqual(otel_call[2]["x-langfuse-ingestion-version"], "4")
            self.assertEqual(otel_call[2]["langfuse-project-id"], "proj_123")
            otel_text = json.dumps(otel_call[3])
            self.assertNotIn("sk-should-be-redacted-123456", otel_text)
            self.assertNotIn("private-thought", otel_text)
            scope = otel_call[3]["resourceSpans"][0]["scopeSpans"][0]["scope"]
            self.assertEqual(scope["version"], "0.3.0")
            spans = otel_call[3]["resourceSpans"][0]["scopeSpans"][0]["spans"]
            self.assertEqual(len(spans), 3)  # root + generation + tool
            self.assertEqual(len(spans[0]["traceId"]), 32)
            self.assertEqual(len(spans[1]["spanId"]), 16)
            child_attr_keys = {a["key"] for a in spans[1]["attributes"]}
            self.assertIn("langfuse.trace.metadata.experiment_id", child_attr_keys)
            self.assertIn("langfuse.trace.metadata.mapping_version", child_attr_keys)
            self.assertIn("langfuse.session.id", child_attr_keys)
            self.assertNotIn("langfuse.trace.metadata.passed", child_attr_keys)
            self.assertNotIn("langfuse.trace.metadata.grader_version", child_attr_keys)
            self.assertNotIn("langfuse.trace.metadata.grading_revision", child_attr_keys)

            # Check score request uses one-element batch with stable timestamp
            score_call = next(c for c in calls if c[1].endswith("/api/public/scores"))
            self.assertIsInstance(score_call[3], list)
            self.assertEqual(len(score_call[3]), 1)
            sent_score = score_call[3][0]
            self.assertEqual(sent_score["traceId"], expected_otlp_id)
            self.assertEqual(sent_score["value"], 1.0)
            self.assertEqual(sent_score["timestamp"], "2026-12-28T12:00:00Z")
            self.assertEqual(sent_score["id"], _deterministic_score_id(expected_otlp_id, "deterministic_grader_pass"))
            self.assertEqual(sent_score["metadata"]["mapping_version"], 3)
            self.assertEqual(sent_score["metadata"]["projection_schema"], "otlp_projection_v3")
            self.assertEqual(sent_score["metadata"]["causal_status"], "unverified")

            # Check trace metadata updated on disk with cloud URL and counts
            updated = json.loads(run_file.read_text(encoding="utf-8"))
            lf_meta = updated["metadata"]["langfuse"]
            self.assertTrue(lf_meta["uploaded"])
            self.assertFalse(lf_meta["reused"])
            self.assertEqual(lf_meta["action"], "uploaded")
            self.assertEqual(lf_meta["trace_action"], "uploaded")
            self.assertEqual(lf_meta["score_action"], "uploaded")
            self.assertEqual(lf_meta["span_post_count"], 1)
            self.assertEqual(lf_meta["score_post_count"], 1)
            self.assertTrue(lf_meta["verified"])
            self.assertEqual(lf_meta["score_id"], sent_score["id"])
            self.assertEqual(lf_meta["score_timestamp"], "2026-12-28T12:00:00Z")
            self.assertEqual(lf_meta["score_http_status"], 202)
            self.assertEqual(lf_meta["mapping_version"], 3)
            self.assertEqual(lf_meta["expected_observation_count"], 3)
            self.assertEqual(lf_meta["observation_count"], 3)
            self.assertEqual(
                lf_meta["url"],
                f"https://us.cloud.langfuse.com/project/proj_123/traces/{expected_otlp_id}",
            )

            # Exported v3 JSON roundtrips cleanly and preserves prior .langfuse-v2.json
            self.assertEqual(json.loads(prior_v2_export.read_text(encoding="utf-8")), {"legacy": "keep-intact"})
            export_file = export_dir / "local-trace-1.langfuse-v3.json"
            self.assertTrue(export_file.exists())
            imported = convert_langfuse_export(
                json.loads(export_file.read_text(encoding="utf-8")),
                task_id="t-chal",
            )
            self.assertEqual(imported.trace_id, expected_otlp_id)
            self.assertEqual(imported.agent_version, "v2")
            self.assertIsNone(imported.passed)

    def test_upload_http_error_reported_and_secrets_redacted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-fail"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-fail"})
            _write_json(
                exp_dir / "runs" / "tr-1.json",
                _make_trace_dict(trace_id="tr-1", task_id="t-1", agent_version="v1", trial_index=0, passed=False),
            )

            def failing_http(method, url, headers, body, timeout):
                if method == "GET" and url.endswith("/api/public/projects"):
                    return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                if method == "GET" and "/api/public/v2/observations?" in url:
                    return 200, json.dumps({"data": [], "meta": {"cursor": None}}).encode()
                if method == "GET" and "/api/public/v3/scores?" in url:
                    return 200, json.dumps({"data": []}).encode()
                return 500, b"boom sk-lf-mock-secret"

            cfg = LangfuseConfig(
                base_url="https://us.cloud.langfuse.com",
                public_key="pk-lf-mock-pub",
                secret_key="sk-lf-mock-secret",
            )
            summary = upload_experiment(exp_dir, cfg=cfg, update_metadata=True, http_request=failing_http)
            self.assertEqual(summary["status"], "partial_or_failed")
            self.assertEqual(summary["uploaded_count"], 0)
            self.assertEqual(summary["failed_count"], 1)
            self.assertEqual(summary["uncertain_count"], 1)
            err = summary["results"][0]["error"]
            self.assertIn("500", err)
            self.assertNotIn("sk-lf-mock-secret", err)

    @staticmethod
    def _span_attrs(span: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for item in span.get("attributes") or []:
            val_obj = item["value"]
            if "stringValue" in val_obj:
                out[item["key"]] = val_obj["stringValue"]
            elif "intValue" in val_obj:
                out[item["key"]] = int(val_obj["intValue"])
            elif "doubleValue" in val_obj:
                out[item["key"]] = float(val_obj["doubleValue"])
            elif "boolValue" in val_obj:
                out[item["key"]] = bool(val_obj["boolValue"])
            elif "arrayValue" in val_obj:
                out[item["key"]] = [
                    v.get("stringValue") for v in val_obj["arrayValue"].get("values", [])
                ]
        return out

    def test_to_otel_trace_id_version_namespace(self) -> None:
        raw_hex = "4e0ae0e58935d7635ebd3c98810b93d4"
        self.assertEqual(to_otel_trace_id(raw_hex, mapping_version=1), raw_hex)
        v2_a = to_otel_trace_id(raw_hex, mapping_version=2)
        v2_b = to_otel_trace_id(raw_hex, mapping_version=2)
        v3_default = to_otel_trace_id(raw_hex)
        self.assertEqual(v2_a, v2_b)
        self.assertNotEqual(v2_a, raw_hex)
        self.assertNotEqual(v2_a, v3_default)
        self.assertEqual(v3_default, to_otel_trace_id(raw_hex, mapping_version=3))
        with self.assertRaises(ValueError):
            to_otel_trace_id(raw_hex, mapping_version=0)

        trace = Trace.from_dict(
            _make_trace_dict(trace_id="ns-ver", task_id="t-1", agent_version="v1", trial_index=0, passed=False)
        )
        for ver, expected_scope, expected_root_level in (
            (1, "0.1.0", "WARNING"),
            (2, "0.2.0", "WARNING"),
            (3, "0.3.0", "DEFAULT"),
        ):
            _, p = build_otlp_payload(trace, experiment_id="exp-ns", mapping_version=ver)
            sc = p["resourceSpans"][0]["scopeSpans"][0]["scope"]
            root_sp = p["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
            root_attrs = self._span_attrs(root_sp)
            self.assertEqual(sc["version"], expected_scope)
            self.assertEqual(root_attrs["langfuse.observation.level"], expected_root_level)
            self.assertEqual(root_sp["status"]["code"], 1)

    def test_otlp_coalesces_tool_and_lifecycle_with_windows_and_usage(self) -> None:
        events = [
            {
                "seq": 0,
                "event_id": "ev-sys",
                "parent_event_id": None,
                "type": "prompt.system",
                "source": "prompt",
                "payload": {
                    "persona_prefix": "Verify ledger before refunding.",
                    "provenance": "configured_dsh_persona_prefix",
                },
                "outcome": "ok",
                "usage": {},
                "timestamp": None,
            },
            {
                "seq": 1,
                "event_id": "t-1",
                "parent_event_id": "ev-sys",
                "type": "turn.start",
                "source": "runtime",
                "payload": {"turn": 1},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:00.000Z",
            },
            {
                "seq": 2,
                "event_id": "s-1",
                "parent_event_id": "t-1",
                "type": "step.start",
                "source": "runtime",
                "payload": {"turn": 1, "step": 1},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:00.100Z",
            },
            {
                "seq": 3,
                "event_id": "u-1",
                "parent_event_id": "t-1",
                "type": "user.message",
                "source": "prompt",
                "payload": {"text": "Check ORD-1"},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:00.105Z",
            },
            {
                "seq": 4,
                "event_id": "m-1",
                "parent_event_id": "s-1",
                "type": "model.generation",
                "source": "prompt",
                "payload": {
                    "model": "test-model",
                    "stop_reason": "tool-calls",
                    "text": "",
                    "tool_calls": ["get_order", "submit_refund"],
                    "reasoning_content": "must-never-leak",
                    "replayState": {"opaque": "must-never-leak"},
                },
                "outcome": "ok",
                "usage": {"input_tokens": 100, "output_tokens": 25, "total_tokens": 125},
                "timestamp": "2026-12-28T12:00:02.100Z",
            },
            {
                "seq": 5,
                "event_id": "tc-1",
                "parent_event_id": "s-1",
                "type": "tool.call",
                "source": "tool",
                "payload": {"call_id": "call-1", "tool": "get_order", "arguments": {"order_id": "ORD-1"}},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:02.110Z",
            },
            {
                "seq": 6,
                "event_id": "tr-1",
                "parent_event_id": "tc-1",
                "type": "tool.result",
                "source": "tool",
                "payload": {"call_id": "call-1", "result": {"status": "delivered"}},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:02.135Z",
            },
            {
                "seq": 7,
                "event_id": "tc-2",
                "parent_event_id": "s-1",
                "type": "tool.call",
                "source": "tool",
                "payload": {"call_id": "call-2", "tool": "submit_refund", "arguments": {"order_id": "ORD-1"}},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:02.140Z",
            },
            {
                "seq": 8,
                "event_id": "tr-2",
                "parent_event_id": "s-1",  # intentionally matched by call_id, not parent_event_id
                "type": "tool.result",
                "source": "tool",
                "payload": {"call_id": "call-2", "error": "cap exceeded"},
                "outcome": "error",
                "usage": {},
                "timestamp": "2026-12-28T12:00:02.190Z",
            },
            {
                "seq": 9,
                "event_id": "se-1",
                "parent_event_id": "s-1",
                "type": "step.end",
                "source": "runtime",
                "payload": {"turn": 1, "step": 1},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:02.195Z",
            },
            {
                "seq": 10,
                "event_id": "s-2",
                "parent_event_id": "t-1",
                "type": "step.start",
                "source": "runtime",
                "payload": {"turn": 1, "step": 2},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:02.200Z",
            },
            {
                "seq": 11,
                "event_id": "r-1",
                "parent_event_id": "s-2",
                "type": "llm.retry",
                "source": "runtime",
                "payload": {"failure": {"code": "TRANSPORT", "message": "reset"}},
                "outcome": "retry",
                "usage": {},
                "timestamp": "2026-12-28T12:00:03.000Z",
            },
            {
                "seq": 12,
                "event_id": "m-2",
                "parent_event_id": "s-2",
                "type": "model.generation",
                "source": "prompt",
                "payload": {"model": "test-model", "stop_reason": "stop", "text": "Refund blocked."},
                "outcome": "ok",
                "usage": {"input_tokens": 200, "output_tokens": 40, "total_tokens": 240},
                "timestamp": "2026-12-28T12:00:05.200Z",
            },
            {
                "seq": 13,
                "event_id": "se-2",
                "parent_event_id": "s-2",
                "type": "step.end",
                "source": "runtime",
                "payload": {"turn": 1, "step": 2},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:05.205Z",
            },
            {
                "seq": 14,
                "event_id": "te-1",
                "parent_event_id": "t-1",
                "type": "turn.end",
                "source": "runtime",
                "payload": {"turn": 1, "reason": {"kind": "completed"}},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:05.210Z",
            },
        ]
        trace_dict = _make_trace_dict(
            trace_id="dsh-sample-1",
            task_id="refund-task",
            agent_version="v2",
            trial_index=0,
            passed=True,
            events=events,
        )
        trace_dict["metadata"]["duration_ms"] = 8000
        trace = Trace.from_dict(trace_dict)
        otlp_trace_id, payload = build_otlp_payload(trace, experiment_id="exp-dsh")
        spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]

        # 15 raw events - 2 tool.result - 2 step.end - 1 turn.end + 1 root = 11 spans
        self.assertEqual(len(spans), 11)
        payload_text = json.dumps(payload)
        self.assertNotIn("must-never-leak", payload_text)
        self.assertNotIn("replayState", payload_text)
        self.assertNotIn("reasoning_content", payload_text)

        # Topology check: every non-root parentSpanId points to an existing span
        span_ids = {s["spanId"] for s in spans}
        for s in spans:
            self.assertEqual(s["traceId"], otlp_trace_id)
            if "parentSpanId" in s:
                self.assertIn(s["parentSpanId"], span_ids)
                self.assertNotEqual(s["parentSpanId"], s["spanId"])

        by_local_id = {}
        root_span = spans[0]
        for s in spans[1:]:
            attrs = self._span_attrs(s)
            by_local_id[attrs["langfuse.observation.metadata.local_event_id"]] = (s, attrs)

        # Root preserves metadata.duration_ms (8000ms)
        root_attrs = self._span_attrs(root_span)
        self.assertEqual(
            int(root_span["endTimeUnixNano"]) - int(root_span["startTimeUnixNano"]),
            8_000_000_000,
        )
        self.assertEqual(root_attrs["langfuse.observation.metadata.event_count_raw"], 15)
        self.assertEqual(root_attrs["langfuse.observation.metadata.projected_observation_count"], 11)
        self.assertEqual(root_attrs["langfuse.observation.metadata.mapping_version"], 3)
        self.assertEqual(payload["resourceSpans"][0]["scopeSpans"][0]["scope"]["version"], "0.3.0")

        # Missing-timestamp prompt.system anchored at start with 0ms (no fake 1ms)
        sys_span, sys_attrs = by_local_id["ev-sys"]
        self.assertEqual(sys_span["startTimeUnixNano"], sys_span["endTimeUnixNano"])
        self.assertEqual(
            sys_attrs["langfuse.observation.metadata.timing_source"],
            "missing_timestamp_anchored_to_trace_start",
        )

        # Paired turn & step spans preserve exact lifecycle intervals
        turn_span, turn_attrs = by_local_id["t-1"]
        self.assertEqual(turn_span["name"], "turn.1")
        self.assertEqual(int(turn_span["endTimeUnixNano"]) - int(turn_span["startTimeUnixNano"]), 5_210_000_000)
        self.assertEqual(turn_attrs["langfuse.observation.metadata.local_event_ids"], ["t-1", "te-1"])
        self.assertEqual(turn_attrs["langfuse.observation.metadata.timing_source"], "turn_start_to_end")

        step1_span, step1_attrs = by_local_id["s-1"]
        self.assertEqual(step1_span["name"], "step.1")
        self.assertEqual(int(step1_span["endTimeUnixNano"]) - int(step1_span["startTimeUnixNano"]), 2_095_000_000)
        self.assertEqual(step1_attrs["langfuse.observation.metadata.local_event_ids"], ["s-1", "se-1"])

        # Tool spans coalesced: 2 real TOOL observations, NOT 4
        tool_spans = [
            (s, a) for s, a in by_local_id.values() if a["langfuse.observation.type"] == "tool"
        ]
        self.assertEqual(len(tool_spans), 2)
        tc1_span, tc1_attrs = by_local_id["tc-1"]
        self.assertEqual(tc1_span["name"], "get_order")
        self.assertEqual(int(tc1_span["endTimeUnixNano"]) - int(tc1_span["startTimeUnixNano"]), 25_000_000)
        self.assertEqual(tc1_attrs["langfuse.observation.metadata.local_event_ids"], ["tc-1", "tr-1"])
        self.assertEqual(tc1_attrs["langfuse.observation.metadata.event_types"], ["tool.call", "tool.result"])
        self.assertEqual(json.loads(tc1_attrs["langfuse.observation.input"]), {"order_id": "ORD-1"})
        self.assertEqual(json.loads(tc1_attrs["langfuse.observation.output"]), {"status": "delivered"})
        self.assertEqual(tc1_attrs["langfuse.observation.level"], "DEFAULT")

        # Tool error matched by call_id belongs to the same span
        tc2_span, tc2_attrs = by_local_id["tc-2"]
        self.assertEqual(tc2_span["name"], "submit_refund")
        self.assertEqual(int(tc2_span["endTimeUnixNano"]) - int(tc2_span["startTimeUnixNano"]), 50_000_000)
        self.assertEqual(tc2_attrs["langfuse.observation.metadata.local_event_ids"], ["tc-2", "tr-2"])
        self.assertEqual(tc2_attrs["langfuse.observation.metadata.lifecycle_status"], "error")
        self.assertEqual(tc2_attrs["langfuse.observation.level"], "ERROR")
        self.assertEqual(tc2_span["status"]["code"], 2)
        self.assertIn("cap exceeded", json.loads(tc2_attrs["langfuse.observation.output"])["error"])

        # llm.retry is a SPAN (not GENERATION), instantaneous, WARNING
        retry_span, retry_attrs = by_local_id["r-1"]
        self.assertEqual(retry_attrs["langfuse.observation.type"], "span")
        self.assertEqual(retry_span["startTimeUnixNano"], retry_span["endTimeUnixNano"])
        self.assertEqual(retry_attrs["langfuse.observation.level"], "WARNING")
        self.assertEqual(retry_span["status"]["code"], 0)

        # Empty-text generation preserves text="" AND tool_calls, window=enclosing-step-to-message
        m1_span, m1_attrs = by_local_id["m-1"]
        self.assertEqual(m1_attrs["langfuse.observation.type"], "generation")
        self.assertEqual(int(m1_span["endTimeUnixNano"]) - int(m1_span["startTimeUnixNano"]), 2_000_000_000)
        self.assertEqual(m1_attrs["langfuse.observation.metadata.timing_source"], "enclosing-step-to-message")
        m1_out = json.loads(m1_attrs["langfuse.observation.output"])
        self.assertEqual(m1_out["text"], "")
        self.assertEqual(m1_out["tool_calls"], ["get_order", "submit_refund"])
        m1_in = json.loads(m1_attrs["langfuse.observation.input"])
        self.assertEqual(m1_in["capture_scope"], "observed_history_only")
        self.assertFalse(m1_in["complete"])
        self.assertFalse(m1_in["wire_prompt_captured"])
        self.assertEqual(m1_in["supplied_system_prefix"]["text"], "Verify ledger before refunding.")
        self.assertEqual(m1_in["history_event_ids"], ["u-1"])

        # Step 2 generation captures retry overhead flag and prior observed tool history
        m2_span, m2_attrs = by_local_id["m-2"]
        self.assertEqual(int(m2_span["endTimeUnixNano"]) - int(m2_span["startTimeUnixNano"]), 3_000_000_000)
        self.assertTrue(m2_attrs["langfuse.observation.metadata.includes_retry_overhead"])
        self.assertEqual(m2_attrs["langfuse.observation.metadata.retry_count_in_step"], 1)
        m2_in = json.loads(m2_attrs["langfuse.observation.input"])
        self.assertEqual(m2_in["history_event_ids"], ["u-1", "m-1", "tc-1", "tr-1", "tc-2", "tr-2"])

        # Usage summed across ALL spans matches exact generation totals once
        total_in = 0
        total_out = 0
        total_all = 0
        gen_count = 0
        for s in spans:
            a = self._span_attrs(s)
            if "langfuse.observation.usage_details" in a:
                ud = json.loads(a["langfuse.observation.usage_details"])
                total_in += ud.get("input", 0)
                total_out += ud.get("output", 0)
                total_all += ud.get("total", 0)
            if a.get("langfuse.observation.type") == "generation":
                gen_count += 1
        self.assertEqual(gen_count, 2)
        self.assertEqual((total_in, total_out, total_all), (300, 65, 365))

    def test_otlp_unmatched_events_generic_import_and_parent_remap(self) -> None:
        events = [
            {
                "seq": 1,
                "event_id": "step-orphan",
                "parent_event_id": None,
                "type": "step.start",
                "source": "runtime",
                "payload": {"turn": 1, "step": 1},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:00.000Z",
            },
            {
                "seq": 2,
                "event_id": "call-unmatched",
                "parent_event_id": "step-orphan",
                "type": "tool.call",
                "source": "tool",
                "payload": {"call_id": "c-mismatch-1", "tool": "lookup", "arguments": {"id": 1}},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:00.100Z",
            },
            {
                "seq": 3,
                "event_id": "res-mismatch",
                "parent_event_id": "call-unmatched",  # call_id disagrees, must NOT merge
                "type": "tool.result",
                "source": "tool",
                "payload": {"call_id": "c-mismatch-2", "result": {"ok": True}},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:00.200Z",
            },
            {
                "seq": 4,
                "event_id": "res-orphan-err",
                "parent_event_id": None,
                "type": "tool.result",
                "source": "tool",
                "payload": {"call_id": "c-gone", "error": "timeout"},
                "outcome": "timeout",
                "usage": {},
                "timestamp": "2026-12-28T12:00:00.300Z",
            },
            {
                "seq": 5,
                "event_id": "call-paired",
                "parent_event_id": None,
                "type": "tool.call",
                "source": "tool",
                "payload": {"call_id": "c-ok", "tool": "fetch", "arguments": {"k": "v"}},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:01.000Z",
            },
            {
                "seq": 6,
                "event_id": "res-paired",
                "parent_event_id": "call-paired",
                "type": "tool.result",
                "source": "tool",
                "payload": {"call_id": "c-ok", "result": {"v": 1}},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:01.050Z",
            },
            {
                "seq": 7,
                "event_id": "child-of-result",
                "parent_event_id": "res-paired",  # must remap to call-paired after coalescing
                "type": "context.note",
                "source": "context",
                "payload": {"text": "after fetch"},
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:01.060Z",
            },
            {
                "seq": 8,
                "event_id": "generic-single-tool",
                "parent_event_id": None,
                "type": "tool.call",
                "source": "tool",
                "payload": {
                    "langfuse_type": "TOOL",
                    "tool": "external_tool",
                    "input": {"q": "abc"},
                    "output": {"hits": 2},
                    "end_time": "2026-12-28T12:00:02.500Z",
                },
                "outcome": "ok",
                "usage": {},
                "timestamp": "2026-12-28T12:00:02.000Z",
            },
        ]
        trace = Trace.from_dict(
            _make_trace_dict(
                trace_id="edge-case-trace",
                task_id="t-edge",
                agent_version="v1",
                trial_index=0,
                passed=False,
                events=events,
            )
        )
        _, payload = build_otlp_payload(trace, experiment_id="exp-edge")
        spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
        # 8 raw - 1 coalesced res-paired + 1 root = 8 spans
        self.assertEqual(len(spans), 8)
        by_local = {}
        for s in spans[1:]:
            a = self._span_attrs(s)
            by_local[a["langfuse.observation.metadata.local_event_id"]] = (s, a)

        # Root span in v3 ignores offline grade passed=False when trace.error is None
        v3_root = spans[0]
        v3_root_attrs = self._span_attrs(v3_root)
        self.assertEqual(v3_root_attrs["langfuse.observation.level"], "DEFAULT")
        self.assertEqual(v3_root["status"]["code"], 1)
        self.assertNotIn("langfuse.trace.metadata.passed", v3_root_attrs)

        # Unmatched step.start stays incomplete with end == start
        so_span, so_attrs = by_local["step-orphan"]
        self.assertEqual(so_span["startTimeUnixNano"], so_span["endTimeUnixNano"])
        self.assertEqual(so_attrs["langfuse.observation.metadata.lifecycle_status"], "incomplete")
        self.assertEqual(so_attrs["langfuse.observation.level"], "WARNING")
        self.assertEqual(so_span["status"]["code"], 0)

        # Disagreeing call_id prevented false merge; both remain incomplete instant spans
        cu_span, cu_attrs = by_local["call-unmatched"]
        rm_span, rm_attrs = by_local["res-mismatch"]
        self.assertEqual(cu_span["startTimeUnixNano"], cu_span["endTimeUnixNano"])
        self.assertEqual(cu_attrs["langfuse.observation.metadata.lifecycle_status"], "incomplete")
        self.assertEqual(cu_attrs["langfuse.observation.metadata.outcome"], "incomplete")
        self.assertEqual(cu_span["status"]["code"], 0)
        self.assertEqual(rm_span["startTimeUnixNano"], rm_span["endTimeUnixNano"])
        self.assertEqual(rm_attrs["langfuse.observation.metadata.lifecycle_status"], "incomplete")
        self.assertEqual(rm_span["status"]["code"], 0)

        # Orphan error result stays ERROR, end == start
        re_span, re_attrs = by_local["res-orphan-err"]
        self.assertEqual(re_span["startTimeUnixNano"], re_span["endTimeUnixNano"])
        self.assertEqual(re_attrs["langfuse.observation.level"], "ERROR")
        self.assertEqual(re_span["status"]["code"], 2)

        # Parent of child-of-result remapped cleanly to call-paired
        cp_span, _ = by_local["call-paired"]
        cr_span, _ = by_local["child-of-result"]
        self.assertEqual(cr_span["parentSpanId"], cp_span["spanId"])

        # Generic single-event imported tool keeps exact input/output/end_time and single_event status
        gt_span, gt_attrs = by_local["generic-single-tool"]
        self.assertEqual(gt_attrs["langfuse.observation.metadata.lifecycle_status"], "single_event")
        self.assertEqual(gt_attrs["langfuse.observation.metadata.timing_source"], "event_end_time")
        self.assertEqual(int(gt_span["endTimeUnixNano"]) - int(gt_span["startTimeUnixNano"]), 500_000_000)
        self.assertEqual(json.loads(gt_attrs["langfuse.observation.input"]), {"q": "abc"})
        self.assertEqual(json.loads(gt_attrs["langfuse.observation.output"]), {"hits": 2})

    def test_verify_mismatch_and_upload_history_idempotent_on_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-hist"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-hist"})
            trace_dict = _make_trace_dict(
                trace_id="tr-hist-1",
                task_id="t-1",
                agent_version="v2",
                trial_index=0,
                passed=True,
            )
            legacy_v1 = {
                "trace_id": to_otel_trace_id("tr-hist-1", mapping_version=1),
                "local_trace_id": "tr-hist-1",
                "project_id": "proj_123",
                "uploaded": True,
                "verified": True,
                "observation_count": 3,
                "uploaded_at": "2026-12-28T10:00:00+00:00",
                "url": "https://us.cloud.langfuse.com/project/proj_123/traces/legacy",
                "error": None,
            }
            trace_dict["metadata"]["langfuse"] = legacy_v1
            run_file = exp_dir / "runs" / "tr-hist-1.json"
            _write_json(run_file, trace_dict)

            expected_v3_id = to_otel_trace_id("tr-hist-1", mapping_version=3)
            _, expected_payload = build_otlp_payload(Trace.from_dict(trace_dict), experiment_id="exp-hist")
            canonical_obs = self._otlp_to_v2_observations(expected_payload)
            state: dict[str, Any] = {
                "preflight_obs": [],
                "post_obs": canonical_obs[:1],
                "otel_bodies": [],
                "score_ids": [],
                "score_timestamps": [],
                "scores": [],
            }

            def fake_http(method, url, headers, body, timeout):
                if method == "GET" and url.endswith("/api/public/projects"):
                    return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                if method == "POST" and url.endswith("/api/public/otel/v1/traces"):
                    state["otel_bodies"].append(json.loads(body.decode("utf-8")))
                    return 200, json.dumps({"partialSuccess": {}}).encode()
                if method == "POST" and url.endswith("/api/public/scores"):
                    batch = json.loads(body.decode("utf-8"))
                    self.assertIsInstance(batch, list)
                    self.assertEqual(len(batch), 1)
                    sc = batch[0]
                    state["score_ids"].append(sc["id"])
                    state["score_timestamps"].append(sc.get("timestamp"))
                    state["scores"] = [sc]
                    return 202, json.dumps({"message": "Accepted"}).encode()
                if method == "GET" and "/api/public/v2/observations?" in url:
                    rows = state["post_obs"] if state["otel_bodies"] else state["preflight_obs"]
                    return 200, json.dumps({"data": rows, "meta": {"cursor": None}}).encode()
                if method == "GET" and "/api/public/v3/scores?" in url:
                    return 200, json.dumps({"data": state["scores"]}).encode()
                raise AssertionError(f"Unexpected HTTP call: {method} {url}")

            cfg = LangfuseConfig(
                base_url="https://us.cloud.langfuse.com",
                public_key="pk-lf-mock-pub",
                secret_key="sk-lf-mock-secret",
            )

            # Empty preflight -> single POST -> too few observations in post-verify fails
            s1 = upload_experiment(
                exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=fake_http
            )
            self.assertEqual(s1["verified_count"], 0)
            self.assertEqual(s1["span_posted_count"], 1)
            self.assertIn("Expected 3 projected observation(s), got 1", s1["results"][0]["error"])

            # Existing too many observations (stale dup) -> blocked BEFORE any additional span POST
            state["otel_bodies"].clear()
            state["preflight_obs"] = canonical_obs + [canonical_obs[0]]
            s2 = upload_experiment(
                exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=fake_http
            )
            self.assertEqual(s2["verified_count"], 0)
            self.assertEqual(s2["span_posted_count"], 0)
            self.assertEqual(len(state["otel_bodies"]), 0)
            self.assertIn("Expected 3 projected observation(s), got 4", s2["results"][0]["error"])

            # Existing exact projected set -> reused with 0 span POST and 0 score POST; history preserved
            state["preflight_obs"] = canonical_obs
            s3 = upload_experiment(
                exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=fake_http
            )
            self.assertEqual(s3["verified_count"], 1)
            self.assertEqual(s3["failed_count"], 0)
            self.assertEqual(s3["span_posted_count"], 0)
            self.assertEqual(s3["reused_count"], 1)
            self.assertEqual(s3["score_posted_count"], 0)
            self.assertEqual(s3["score_reused_count"], 1)

            updated = json.loads(run_file.read_text(encoding="utf-8"))
            lf_meta = updated["metadata"]["langfuse"]
            self.assertEqual(lf_meta["trace_id"], expected_v3_id)
            self.assertEqual(lf_meta["mapping_version"], 3)
            self.assertEqual(lf_meta["upload_history"][0]["trace_id"], legacy_v1["trace_id"])
            self.assertEqual(lf_meta["upload_history"][0]["mapping_version"], 1)

            self.assertEqual(len(set(state["score_ids"])), 1)
            self.assertEqual(len(set(state["score_timestamps"])), 1)
            self.assertEqual(state["score_timestamps"][0], "2026-12-28T12:00:00Z")

    def test_score_identity_namespacing_shared_attrs_and_history_preservation(self) -> None:
        otlp_id = to_otel_trace_id("tr-grader-id")
        legacy_id = _deterministic_score_id(otlp_id, "deterministic_grader_pass")

        def _with_grading(
            *,
            passed: bool,
            grader_version: str | None,
            grader_revision: str | None,
            code_sha: str | None,
            evidence_source: str | None = None,
            revision_count: int | None = None,
            regraded_at: str | None = None,
            stale_prov_version: str | None = None,
            stale_prov_sha: str | None = None,
        ) -> Trace:
            d = _make_trace_dict(
                trace_id="tr-grader-id",
                task_id="refund-timeout-recovery",
                agent_version="v2",
                trial_index=0,
                passed=passed,
            )
            if grader_version is not None:
                d["metadata"]["grader"]["grader_version"] = grader_version
                d["metadata"]["provenance"]["grader_version"] = stale_prov_version or grader_version
            if grader_revision is not None:
                d["metadata"]["grader"]["grader_revision"] = grader_revision
                d["metadata"]["provenance"]["grader_revision"] = grader_revision
            if code_sha is not None:
                d["metadata"]["grader"]["grader_code_sha256"] = code_sha
                d["metadata"]["provenance"]["grader_code_sha256"] = stale_prov_sha or code_sha
            if evidence_source is not None:
                d["metadata"]["grader"]["evidence_source"] = evidence_source
                d["metadata"]["provenance"]["evidence_source"] = evidence_source
            if revision_count is not None or regraded_at is not None:
                grading: dict[str, Any] = {}
                if grader_version is not None:
                    grading["grader_version"] = grader_version
                if grader_revision is not None:
                    grading["grader_revision"] = grader_revision
                if code_sha is not None:
                    grading["grader_code_sha256"] = code_sha
                if evidence_source is not None:
                    grading["evidence_source"] = evidence_source
                if revision_count is not None:
                    grading["revision_count"] = revision_count
                if regraded_at is not None:
                    grading["regraded_at"] = regraded_at
                d["metadata"]["grading"] = grading
                d["metadata"]["grading_history"] = [
                    {
                        "entry_index": 0,
                        "kind": "initial",
                        "recorded_at": "2026-12-28T10:00:00+00:00",
                        "passed": True,
                    },
                    {
                        "entry_index": 1,
                        "kind": "regrade",
                        "regraded_at": regraded_at,
                        "grader_version": grader_version,
                        "grader_revision": grader_revision,
                        "grader_code_sha256": code_sha,
                        "evidence_source": evidence_source,
                        "passed": passed,
                    },
                ]
            return Trace.from_dict(d)

        # Legacy trace without grader identity keeps legacy ID and omits grader metadata keys
        plain_trace = _with_grading(passed=True, grader_version=None, grader_revision=None, code_sha=None)
        plain_score = build_score_payload(plain_trace, otlp_trace_id=otlp_id, experiment_id="exp-g")
        self.assertIsNotNone(plain_score)
        assert plain_score is not None
        self.assertEqual(plain_score["id"], legacy_id)
        self.assertEqual(plain_score["timestamp"], "2026-12-28T12:00:00Z")
        for key in ("grader_version", "grader_revision", "grader_code_sha256", "evidence_source", "grading_revision"):
            self.assertNotIn(key, plain_score["metadata"])

        # Distinct grader version / code hash produce distinct deterministic IDs
        t_v11 = _with_grading(
            passed=True,
            grader_version="refund-ops-graders@v1.1.0",
            grader_revision="1.1.0",
            code_sha="sha256:aaa111",
            evidence_source="independent_runtime_audit",
            revision_count=2,
            regraded_at="2026-12-28T12:51:44.355636+00:00",
        )
        t_v12 = _with_grading(
            passed=False,
            grader_version="refund-ops-graders@v1.2.0",
            grader_revision="1.2.0",
            code_sha="sha256:bbb222",
            evidence_source="independent_runtime_audit",
            revision_count=3,
            regraded_at="2026-12-29T01:55:00.123456+00:00",
        )
        t_v12_same_ts_fmt = _with_grading(
            passed=False,
            grader_version="refund-ops-graders@v1.2.0",
            grader_revision="1.2.0",
            code_sha="sha256:bbb222",
            evidence_source="independent_runtime_audit",
            revision_count=3,
            regraded_at="2026-12-29T01:55:00.123456Z",
        )
        t_v12_forced_rerun = _with_grading(
            passed=False,
            grader_version="refund-ops-graders@v1.2.0",
            grader_revision="1.2.0",
            code_sha="sha256:bbb222",
            evidence_source="independent_runtime_audit",
            revision_count=4,
            regraded_at="2026-12-29T03:00:00.654321+00:00",
        )
        t_v12_same_rev_new_ts = _with_grading(
            passed=False,
            grader_version="refund-ops-graders@v1.2.0",
            grader_revision="1.2.0",
            code_sha="sha256:bbb222",
            evidence_source="independent_runtime_audit",
            revision_count=3,
            regraded_at="2026-12-29T04:00:00+00:00",
        )
        t_v12_new_sha = _with_grading(
            passed=False,
            grader_version="refund-ops-graders@v1.2.0",
            grader_revision="1.2.0",
            code_sha="sha256:ccc333",
            evidence_source="independent_runtime_audit",
            revision_count=4,
            regraded_at="2026-12-29T02:00:00+00:00",
        )
        s_v11 = build_score_payload(t_v11, otlp_trace_id=otlp_id, experiment_id="exp-g")
        s_v12_a = build_score_payload(t_v12, otlp_trace_id=otlp_id, experiment_id="exp-g")
        s_v12_b = build_score_payload(t_v12, otlp_trace_id=otlp_id, experiment_id="exp-g")
        s_v12_fmt = build_score_payload(t_v12_same_ts_fmt, otlp_trace_id=otlp_id, experiment_id="exp-g")
        s_v12_forced = build_score_payload(t_v12_forced_rerun, otlp_trace_id=otlp_id, experiment_id="exp-g")
        s_v12_new_ts = build_score_payload(t_v12_same_rev_new_ts, otlp_trace_id=otlp_id, experiment_id="exp-g")
        s_v12_sha = build_score_payload(t_v12_new_sha, otlp_trace_id=otlp_id, experiment_id="exp-g")
        assert s_v11 and s_v12_a and s_v12_b and s_v12_fmt and s_v12_forced and s_v12_new_ts and s_v12_sha
        self.assertEqual(
            len({legacy_id, s_v11["id"], s_v12_a["id"], s_v12_forced["id"], s_v12_new_ts["id"], s_v12_sha["id"]}),
            6,
        )
        self.assertEqual(s_v12_a["id"], s_v12_b["id"])
        self.assertEqual(s_v12_a["id"], s_v12_fmt["id"])
        self.assertEqual(s_v12_a["id"], _deterministic_score_id(
            otlp_id,
            "deterministic_grader_pass",
            grader_version="refund-ops-graders@v1.2.0",
            grader_code_sha256="sha256:bbb222",
            grader_revision="1.2.0",
            grading_revision=3,
            revision_timestamp="2026-12-29T01:55:00.123456Z",
        ))
        self.assertEqual(s_v12_a["timestamp"], "2026-12-29T01:55:00.123456Z")
        self.assertEqual(s_v12_a["timestamp"], s_v12_fmt["timestamp"])
        self.assertEqual(s_v12_forced["timestamp"], "2026-12-29T03:00:00.654321Z")
        self.assertEqual(s_v12_forced["metadata"]["grading_revision"], 4)
        self.assertEqual(s_v12_a["value"], 0.0)
        self.assertEqual(s_v12_a["metadata"]["grader_version"], "refund-ops-graders@v1.2.0")
        self.assertEqual(s_v12_a["metadata"]["grader_revision"], "1.2.0")
        self.assertEqual(s_v12_a["metadata"]["grader_code_sha256"], "sha256:bbb222")
        self.assertEqual(s_v12_a["metadata"]["evidence_source"], "independent_runtime_audit")
        self.assertEqual(s_v12_a["metadata"]["grading_revision"], 3)

        # Un-regraded trace with grader identity keeps version+hash ID unaffected by capture/event timestamp
        unregraded_with_id = _with_grading(
            passed=True,
            grader_version="refund-ops-graders@v1.1.0",
            grader_revision="1.1.0",
            code_sha="sha256:aaa111",
        )
        unregraded_score_with_id = build_score_payload(unregraded_with_id, otlp_trace_id=otlp_id, experiment_id="exp-g")
        assert unregraded_score_with_id is not None
        self.assertEqual(
            unregraded_score_with_id["id"],
            _deterministic_score_id(
                otlp_id,
                "deterministic_grader_pass",
                grader_version="refund-ops-graders@v1.1.0",
                grader_code_sha256="sha256:aaa111",
                grader_revision="1.1.0",
            ),
        )
        self.assertEqual(unregraded_score_with_id["timestamp"], "2026-12-28T12:00:00Z")

        # Absent timestamps keep legacy no-identity fallback and revision-namespaced IDs without timestamp field
        no_ts_dict = _make_trace_dict(
            trace_id="tr-no-ts",
            task_id="refund-timeout-recovery",
            agent_version="v1",
            trial_index=0,
            passed=True,
        )
        for ev in no_ts_dict["events"]:
            ev["timestamp"] = None
        no_ts_otlp = to_otel_trace_id("tr-no-ts")
        no_ts_legacy = build_score_payload(Trace.from_dict(no_ts_dict), otlp_trace_id=no_ts_otlp, experiment_id="exp-g")
        assert no_ts_legacy is not None
        self.assertNotIn("timestamp", no_ts_legacy)
        self.assertEqual(no_ts_legacy["id"], _deterministic_score_id(no_ts_otlp, "deterministic_grader_pass"))

        no_ts_rev2 = json.loads(json.dumps(no_ts_dict))
        no_ts_rev2["metadata"]["grading"] = {
            "grader_version": "refund-ops-graders@v1.2.0",
            "grader_code_sha256": "sha256:bbb222",
            "revision_count": 2,
        }
        no_ts_rev3 = json.loads(json.dumps(no_ts_dict))
        no_ts_rev3["metadata"]["grading"] = {
            "grader_version": "refund-ops-graders@v1.2.0",
            "grader_code_sha256": "sha256:bbb222",
            "revision_count": 3,
        }
        s_no_ts_r2 = build_score_payload(Trace.from_dict(no_ts_rev2), otlp_trace_id=no_ts_otlp, experiment_id="exp-g")
        s_no_ts_r3 = build_score_payload(Trace.from_dict(no_ts_rev3), otlp_trace_id=no_ts_otlp, experiment_id="exp-g")
        assert s_no_ts_r2 and s_no_ts_r3
        self.assertNotIn("timestamp", s_no_ts_r2)
        self.assertNotIn("timestamp", s_no_ts_r3)
        self.assertNotEqual(s_no_ts_r2["id"], s_no_ts_r3["id"])

        # Revision timestamp without grader identity still avoids colliding on legacy ID
        ts_only_dict = _make_trace_dict(
            trace_id="tr-ts-only",
            task_id="refund-timeout-recovery",
            agent_version="v1",
            trial_index=0,
            passed=True,
        )
        ts_only_dict["metadata"]["regraded_at"] = "2026-12-29T05:00:00Z"
        ts_only_otlp = to_otel_trace_id("tr-ts-only")
        s_ts_only = build_score_payload(Trace.from_dict(ts_only_dict), otlp_trace_id=ts_only_otlp, experiment_id="exp-g")
        assert s_ts_only is not None
        self.assertEqual(s_ts_only["timestamp"], "2026-12-29T05:00:00Z")
        self.assertNotEqual(s_ts_only["id"], _deterministic_score_id(ts_only_otlp, "deterministic_grader_pass"))

        # Default v3 OTLP trace attrs omit dynamic grader identity, grading_revision, and passed
        _, otlp_payload_v3 = build_otlp_payload(t_v12, experiment_id="exp-g")
        spans_v3 = otlp_payload_v3["resourceSpans"][0]["scopeSpans"][0]["spans"]
        self.assertEqual(otlp_payload_v3["resourceSpans"][0]["scopeSpans"][0]["scope"]["version"], "0.3.0")
        for sp in spans_v3:
            attrs = self._span_attrs(sp)
            for dyn_key in (
                "grader_version",
                "grader_revision",
                "grader_code_sha256",
                "evidence_source",
                "grading_revision",
                "passed",
            ):
                self.assertNotIn(f"langfuse.trace.metadata.{dyn_key}", attrs)

        # Explicit legacy mapping_version=2 still preserves legacy trace attrs and scope 0.2.0
        _, otlp_payload_v2 = build_otlp_payload(t_v12, experiment_id="exp-g", mapping_version=2)
        self.assertEqual(otlp_payload_v2["resourceSpans"][0]["scopeSpans"][0]["scope"]["version"], "0.2.0")
        for sp in otlp_payload_v2["resourceSpans"][0]["scopeSpans"][0]["spans"]:
            attrs = self._span_attrs(sp)
            self.assertEqual(attrs["langfuse.trace.metadata.grader_version"], "refund-ops-graders@v1.2.0")
            self.assertEqual(attrs["langfuse.trace.metadata.grader_revision"], "1.2.0")
            self.assertEqual(attrs["langfuse.trace.metadata.grader_code_sha256"], "sha256:bbb222")
            self.assertEqual(attrs["langfuse.trace.metadata.evidence_source"], "independent_runtime_audit")
            self.assertEqual(attrs["langfuse.trace.metadata.grading_revision"], 3)
            self.assertIs(attrs["langfuse.trace.metadata.passed"], False)

        # Cross-revision conflict: stale provenance must not splice old sha onto newer metadata.grading
        conflict_dict = t_v12.to_dict()
        conflict_dict["metadata"]["grading"].pop("grader_code_sha256", None)
        conflict_dict["metadata"]["grader"].pop("grader_code_sha256", None)
        conflict_dict["metadata"]["grading_history"][-1].pop("grader_code_sha256", None)
        conflict_dict["metadata"]["provenance"]["grader_version"] = "refund-ops-graders@v1.1.0"
        conflict_dict["metadata"]["provenance"]["grader_code_sha256"] = "sha256:stale-old"
        conflict_score = build_score_payload(Trace.from_dict(conflict_dict), otlp_trace_id=otlp_id, experiment_id="exp-g")
        assert conflict_score is not None
        self.assertNotIn("grader_code_sha256", conflict_score["metadata"])

        # Un-regraded trace ignores metadata.langfuse.uploaded_at and uses first capture timestamp
        unregraded = _make_trace_dict(
            trace_id="tr-unregraded",
            task_id="refund-timeout-recovery",
            agent_version="v1",
            trial_index=0,
            passed=True,
        )
        unregraded["metadata"]["langfuse"] = {"uploaded_at": "2026-12-29T09:00:00+00:00"}
        unregraded_score = build_score_payload(
            Trace.from_dict(unregraded),
            otlp_trace_id=to_otel_trace_id("tr-unregraded"),
            experiment_id="exp-g",
        )
        assert unregraded_score is not None
        self.assertEqual(unregraded_score["timestamp"], "2026-12-28T12:00:00Z")

        # Uploading v1.2.0 after v1.1.0 on same immutable v3 trace reuses spans (0 span POST) and preserves old score in upload_history
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-score-hist"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-score-hist"})
            v12_doc = t_v12.to_dict()
            v12_doc["metadata"]["langfuse"] = {
                "trace_id": otlp_id,
                "local_trace_id": "tr-grader-id",
                "project_id": "proj_123",
                "mapping_version": 3,
                "uploaded": True,
                "score_uploaded": True,
                "score_id": s_v11["id"],
                "verified": True,
                "uploaded_at": "2026-12-28T13:00:00+00:00",
                "error": None,
            }
            run_file = exp_dir / "runs" / "tr-grader-id.json"
            _write_json(run_file, v12_doc)
            _, existing_v3_payload = build_otlp_payload(t_v12, experiment_id="exp-score-hist")
            existing_v3_obs = self._otlp_to_v2_observations(existing_v3_payload)
            remote_scores: list[dict[str, Any]] = [s_v11]
            span_posts: list[dict[str, Any]] = []
            posted: list[dict[str, Any]] = []

            def fake_http(method, url, headers, body, timeout):
                if method == "GET" and url.endswith("/api/public/projects"):
                    return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                if method == "POST" and url.endswith("/api/public/otel/v1/traces"):
                    span_posts.append(json.loads(body.decode("utf-8")))
                    return 200, json.dumps({"partialSuccess": {}}).encode()
                if method == "POST" and url.endswith("/api/public/scores"):
                    sc = json.loads(body.decode("utf-8"))[0]
                    posted.append(sc)
                    remote_scores.append(sc)
                    return 202, json.dumps({"message": "Accepted"}).encode()
                if method == "GET" and "/api/public/v2/observations?" in url:
                    return 200, json.dumps({"data": existing_v3_obs, "meta": {"cursor": None}}).encode()
                if method == "GET" and "/api/public/v3/scores?" in url:
                    return 200, json.dumps({"data": remote_scores}).encode()
                raise AssertionError(f"Unexpected HTTP call: {method} {url}")

            cfg = LangfuseConfig(
                base_url="https://us.cloud.langfuse.com",
                public_key="pk-lf-mock-pub",
                secret_key="sk-lf-mock-secret",
            )
            r1 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=fake_http)
            r2 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=fake_http)
            self.assertEqual(r1["verified_count"], 1)
            self.assertEqual(r1["span_posted_count"], 0)
            self.assertEqual(r1["reused_count"], 1)
            self.assertEqual(r1["score_posted_count"], 1)
            self.assertEqual(r1["results"][0]["action"], "reused_score_uploaded")
            self.assertEqual(r2["verified_count"], 1)
            self.assertEqual(r2["span_posted_count"], 0)
            self.assertEqual(r2["reused_count"], 1)
            self.assertEqual(r2["score_posted_count"], 0)
            self.assertEqual(r2["score_reused_count"], 1)
            self.assertEqual(r2["results"][0]["action"], "reused")
            self.assertEqual(len(span_posts), 0)
            self.assertEqual(len(posted), 1)
            saved_lf = json.loads(run_file.read_text(encoding="utf-8"))["metadata"]["langfuse"]
            self.assertEqual(saved_lf["score_id"], s_v12_a["id"])
            self.assertEqual(saved_lf["grader_version"], "refund-ops-graders@v1.2.0")
            self.assertEqual(len(saved_lf["upload_history"]), 1)
            self.assertEqual(saved_lf["upload_history"][0]["score_id"], s_v11["id"])

            # Forced same-grader-version rerun with new revision_count/regraded_at retains distinct score history and 0 span POST
            forced_doc = t_v12_forced_rerun.to_dict()
            forced_doc["metadata"]["langfuse"] = json.loads(run_file.read_text(encoding="utf-8"))["metadata"]["langfuse"]
            _write_json(run_file, forced_doc)
            r3 = upload_experiment(exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=fake_http)
            self.assertEqual(r3["verified_count"], 1)
            self.assertEqual(r3["span_posted_count"], 0)
            self.assertEqual(r3["score_posted_count"], 1)
            self.assertEqual(len(span_posts), 0)
            saved_after_forced = json.loads(run_file.read_text(encoding="utf-8"))["metadata"]["langfuse"]
            self.assertEqual(saved_after_forced["score_id"], s_v12_forced["id"])
            self.assertNotEqual(saved_after_forced["score_id"], s_v12_a["id"])
            self.assertEqual(saved_after_forced["score_timestamp"], "2026-12-29T03:00:00.654321Z")
            self.assertEqual(
                [item["score_id"] for item in saved_after_forced["upload_history"]],
                [s_v11["id"], s_v12_a["id"]],
            )

    def test_score_batch_202_207_and_legacy_200_responses(self) -> None:
        cfg = LangfuseConfig(
            base_url="https://us.cloud.langfuse.com",
            public_key="pk-lf-mock-pub",
            secret_key="sk-lf-mock-secret",
        )
        otlp_id = to_otel_trace_id("tr-batch-resp")
        secret_boundary_msg = ("x" * 290) + "sk-lf-mock-secret"

        cases: list[tuple[str, int, Any, bool, bool, str | None]] = [
            ("202_accepted", 202, b'{"message":"Accepted"}', True, True, None),
            ("202_empty", 202, b"", False, False, "empty body"),
            ("202_wrong_case", 202, b'{"message":"accepted"}', False, False, "unrecognized"),
            ("202_bad_json", 202, b"{not-json", False, False, "invalid JSON"),
            (
                "202_speculative_successes",
                202,
                lambda sid: json.dumps({"successes": [{"id": sid, "status": 201}], "errors": []}).encode(),
                False,
                False,
                "unrecognized",
            ),
            (
                "202_with_batch_errors",
                202,
                b'{"message":"Accepted","accepted":0,"rejected":1,"errors":[{"message":"invalid score"}]}',
                False,
                False,
                "accepted=0, rejected=1",
            ),
            (
                "207_rejected_single",
                207,
                b'{"accepted":0,"rejected":1,"errors":[{"message":"invalid sk-lf-mock-secret"}]}',
                False,
                False,
                "accepted=0, rejected=1",
            ),
            (
                "207_secret_at_truncation_boundary",
                207,
                json.dumps({"accepted": 0, "rejected": 1, "errors": [{"message": secret_boundary_msg}]}).encode(),
                False,
                False,
                "accepted=0, rejected=1",
            ),
            (
                "207_partial_mixed",
                207,
                b'{"accepted":1,"rejected":1,"errors":[{"message":"invalid traceId"}]}',
                False,
                False,
                "accepted=1, rejected=1",
            ),
            (
                "207_zero_rejected_still_fails",
                207,
                b'{"accepted":1,"rejected":0,"errors":[]}',
                False,
                False,
                "accepted=1, rejected=0, errors=0",
            ),
            ("207_missing_errors", 207, b'{"accepted":0,"rejected":1}', False, False, "unrecognized"),
            ("207_bool_count", 207, b'{"accepted":true,"rejected":0,"errors":[]}', False, False, "unrecognized"),
            ("207_negative_count", 207, b'{"accepted":-1,"rejected":1,"errors":[]}', False, False, "unrecognized"),
            (
                "207_invalid_error_item",
                207,
                b'{"accepted":0,"rejected":1,"errors":[{"detail":"bad"}]}',
                False,
                False,
                "invalid errors schema",
            ),
            (
                "207_speculative_successes",
                207,
                lambda sid: json.dumps({"successes": [{"id": sid, "status": 201}], "errors": []}).encode(),
                False,
                False,
                "unrecognized",
            ),
            ("207_empty", 207, b"", False, False, "empty body"),
            ("207_bad_json", 207, b"{not-json", False, False, "invalid JSON"),
            ("207_unrecognized", 207, b'{"ok":true}', False, False, "unrecognized"),
            ("200_legacy_obj", 200, lambda sid: json.dumps({"id": sid}).encode(), True, True, None),
            ("200_legacy_wrong_id", 200, b'{"id":"wrong-id"}', False, False, "wrong-id"),
            ("200_empty", 200, b"", False, False, "empty body"),
            ("200_unrecognized", 200, b'{"ok":true}', False, False, "unrecognized"),
            (
                "200_batch_results",
                200,
                b'{"accepted":0,"rejected":1,"errors":[{"message":"invalid"}]}',
                False,
                False,
                "accepted=0, rejected=1",
            ),
            ("201_unexpected", 201, lambda sid: json.dumps({"id": sid}).encode(), False, False, "unexpected HTTP 201"),
            ("204_unexpected", 204, b"", False, False, "unexpected HTTP 204"),
        ]
        for label, status_code, body_spec, expect_uploaded, expect_verified, expect_err_substr in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                exp_dir = Path(tmp) / f"exp-{label}"
                _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": f"exp-{label}"})
                trace_doc = _make_trace_dict(
                    trace_id="tr-batch-resp",
                    task_id="t-1",
                    agent_version="v2",
                    trial_index=0,
                    passed=True,
                )
                run_file = exp_dir / "runs" / "tr-batch-resp.json"
                _write_json(run_file, trace_doc)
                score_post_count = 0
                stored_obs: list[dict[str, Any]] = []
                sent_score: dict[str, Any] = {}

                def fake_http(method, url, headers, body, timeout):
                    nonlocal score_post_count, sent_score
                    if method == "GET" and url.endswith("/api/public/projects"):
                        return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                    if method == "POST" and url.endswith("/api/public/otel/v1/traces"):
                        stored_obs.extend(self._otlp_to_v2_observations(json.loads(body.decode("utf-8"))))
                        return 200, json.dumps({"partialSuccess": {}}).encode()
                    if method == "POST" and url.endswith("/api/public/scores"):
                        score_post_count += 1
                        batch = json.loads(body.decode("utf-8"))
                        self.assertIsInstance(batch, list)
                        self.assertEqual(len(batch), 1)
                        sent_score = batch[0]
                        raw_resp = body_spec(sent_score["id"]) if callable(body_spec) else body_spec
                        return status_code, raw_resp
                    if method == "GET" and "/api/public/v2/observations?" in url:
                        return 200, json.dumps({"data": stored_obs, "meta": {"cursor": None}}).encode()
                    if method == "GET" and "/api/public/v3/scores?" in url:
                        rows = [sent_score] if (expect_uploaded and sent_score) else []
                        return 200, json.dumps({"data": rows}).encode()
                    raise AssertionError(f"Unexpected HTTP call: {method} {url}")

                summary = upload_experiment(
                    exp_dir,
                    cfg=cfg,
                    verify=True,
                    verify_retries=2,
                    verify_delay_s=0.0,
                    http_request=fake_http,
                )
                self.assertEqual(score_post_count, 1)  # Never blindly retry score POST (including 207)
                res = summary["results"][0]
                self.assertEqual(res["score_uploaded"], expect_uploaded)
                self.assertEqual(res["verified"], expect_verified)
                self.assertEqual(res["score_http_status"], status_code)
                if expect_uploaded:
                    self.assertEqual(res["score_id"], sent_score["id"])
                    self.assertEqual(summary["failed_count"], 0)
                    self.assertEqual(summary["verified_count"], 1)
                else:
                    self.assertIsNone(res["score_id"])
                    self.assertEqual(summary["failed_count"], 1)
                    self.assertEqual(summary["verified_count"], 0)
                    self.assertNotIn("sk-lf-mock-secret", res["error"])
                    self.assertNotIn("sk-lf-mock", res["error"])
                    if expect_err_substr is not None:
                        self.assertIn(expect_err_substr, res["error"])
                    self.assertEqual(summary["status"], "partial_or_failed")

    def test_verify_rejects_wrong_old_score_value_name_and_grader_metadata(self) -> None:
        cfg = LangfuseConfig(
            base_url="https://us.cloud.langfuse.com",
            public_key="pk-lf-mock-pub",
            secret_key="sk-lf-mock-secret",
        )
        otlp_id = to_otel_trace_id("tr-verify-strict")
        base_doc = _make_trace_dict(
            trace_id="tr-verify-strict",
            task_id="refund-timeout-recovery",
            agent_version="v2",
            trial_index=0,
            passed=True,
        )
        base_doc["metadata"]["grading"] = {
            "grader_version": "refund-ops-graders@v1.2.0",
            "grader_revision": "1.2.0",
            "grader_code_sha256": "sha256:expected",
            "evidence_source": "independent_runtime_audit",
            "revision_count": 2,
            "regraded_at": "2026-12-29T01:55:00+00:00",
        }
        expected_score = build_score_payload(Trace.from_dict(base_doc), otlp_trace_id=otlp_id, experiment_id="exp-vs")
        assert expected_score is not None

        def _score_copy(**overrides: Any) -> dict[str, Any]:
            row = json.loads(json.dumps(expected_score))
            meta_ov = overrides.pop("metadata_override", None)
            row.update(overrides)
            if meta_ov is not None:
                row["metadata"] = meta_ov
            return row

        scenarios: list[tuple[str, list[dict[str, Any]], bool]] = [
            ("wrong_old_score_id", [_score_copy(id="legacy-old-score-id")], False),
            ("same_id_wrong_value", [_score_copy(value=0.0)], False),
            ("same_id_bool_value", [_score_copy(value=True)], False),
            ("same_id_wrong_name", [_score_copy(name="other_score")], False),
            ("same_id_wrong_trace", [_score_copy(traceId="f" * 32)], False),
            (
                "wrong_grader_version",
                [_score_copy(metadata_override={**expected_score["metadata"], "grader_version": "refund-ops-graders@v1.1.0"})],
                False,
            ),
            (
                "wrong_code_sha",
                [_score_copy(metadata_override={**expected_score["metadata"], "grader_code_sha256": "sha256:wrong"})],
                False,
            ),
            (
                "missing_evidence_source",
                [_score_copy(metadata_override={k: v for k, v in expected_score["metadata"].items() if k != "evidence_source"})],
                False,
            ),
            (
                "wrong_grading_revision",
                [_score_copy(metadata_override={**expected_score["metadata"], "grading_revision": 1})],
                False,
            ),
            (
                "conflicting_duplicate_same_id",
                [_score_copy(value=0.0), _score_copy(value=1.0)],
                False,
            ),
            ("exact_match", [_score_copy()], True),
        ]

        for label, fetched_rows, expect_ok in scenarios:
            with self.subTest(scenario=label), tempfile.TemporaryDirectory() as tmp:
                exp_dir = Path(tmp) / "exp-vs"
                _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-vs"})
                _write_json(exp_dir / "runs" / "tr-verify-strict.json", base_doc)

                stored_obs: list[dict[str, Any]] = []
                score_posted = False

                def fake_http(method, url, headers, body, timeout):
                    nonlocal score_posted
                    if method == "GET" and url.endswith("/api/public/projects"):
                        return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                    if method == "POST" and url.endswith("/api/public/otel/v1/traces"):
                        stored_obs.extend(self._otlp_to_v2_observations(json.loads(body.decode("utf-8"))))
                        return 200, json.dumps({"partialSuccess": {}}).encode()
                    if method == "POST" and url.endswith("/api/public/scores"):
                        score_posted = True
                        return 202, json.dumps({"message": "Accepted"}).encode()
                    if method == "GET" and "/api/public/v2/observations?" in url:
                        return 200, json.dumps({"data": stored_obs, "meta": {"cursor": None}}).encode()
                    if method == "GET" and "/api/public/v3/scores?" in url:
                        return 200, json.dumps({"data": fetched_rows if score_posted else []}).encode()
                    raise AssertionError(f"Unexpected HTTP call: {method} {url}")

                summary = upload_experiment(
                    exp_dir,
                    cfg=cfg,
                    verify=True,
                    verify_retries=1,
                    verify_delay_s=0.0,
                    http_request=fake_http,
                )
                self.assertEqual(summary["results"][0]["verified"], expect_ok)
                self.assertEqual(summary["verified_count"], 1 if expect_ok else 0)
                if not expect_ok:
                    self.assertEqual(summary["failed_count"], 1)

        # Partial grader identity verifies only the fields actually provided
        partial_doc = _make_trace_dict(
            trace_id="tr-verify-strict",
            task_id="refund-timeout-recovery",
            agent_version="v2",
            trial_index=0,
            passed=True,
        )
        partial_doc["metadata"]["provenance"]["grader_version"] = "refund-ops-graders@v1.1.0"
        partial_doc["metadata"]["provenance"]["grader_code_sha256"] = "sha256:partial"
        partial_score = build_score_payload(Trace.from_dict(partial_doc), otlp_trace_id=otlp_id, experiment_id="exp-vp")
        assert partial_score is not None
        self.assertNotIn("evidence_source", partial_score["metadata"])
        self.assertFalse(
            _verify_fetched_score(
                [{
                    "id": partial_score["id"],
                    "traceId": otlp_id,
                    "name": partial_score["name"],
                    "value": 1.0,
                    "metadata": {**partial_score["metadata"], "grading_revision": True},
                }],
                {**partial_score, "metadata": {**partial_score["metadata"], "grading_revision": 1}},
                expected_trace_id=otlp_id,
            )[0]
        )
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-vp"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-vp"})
            _write_json(exp_dir / "runs" / "tr-verify-strict.json", partial_doc)

            stored_obs: list[dict[str, Any]] = []
            score_posted = False

            def fake_partial_http(method, url, headers, body, timeout):
                nonlocal score_posted
                if method == "GET" and url.endswith("/api/public/projects"):
                    return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                if method == "POST" and url.endswith("/api/public/otel/v1/traces"):
                    stored_obs.extend(self._otlp_to_v2_observations(json.loads(body.decode("utf-8"))))
                    return 200, json.dumps({"partialSuccess": {}}).encode()
                if method == "POST" and url.endswith("/api/public/scores"):
                    score_posted = True
                    return 202, json.dumps({"message": "Accepted"}).encode()
                if method == "GET" and "/api/public/v2/observations?" in url:
                    return 200, json.dumps({"data": stored_obs, "meta": {"cursor": None}}).encode()
                if method == "GET" and "/api/public/v3/scores?" in url:
                    rows = (
                        [
                            {
                                "id": partial_score["id"],
                                "traceId": otlp_id,
                                "name": partial_score["name"],
                                "value": 1,
                                "metadata": {
                                    "grader_version": "refund-ops-graders@v1.1.0",
                                    "grader_code_sha256": "sha256:partial",
                                },
                            }
                        ]
                        if score_posted
                        else []
                    )
                    return 200, json.dumps({"data": rows}).encode()
                raise AssertionError(f"Unexpected HTTP call: {method} {url}")

            summary = upload_experiment(
                exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=fake_partial_http
            )
            self.assertEqual(summary["verified_count"], 1)

    def test_upload_experiment_shared_lock_and_readonly_dry_path(self) -> None:
        cfg = LangfuseConfig(
            base_url="https://us.cloud.langfuse.com",
            public_key="pk-lf-mock-pub",
            secret_key="sk-lf-mock-secret",
        )
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-lock"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-lock"})
            run_file = exp_dir / "runs" / "tr-lock.json"
            original_doc = _make_trace_dict(
                trace_id="tr-lock",
                task_id="t-1",
                agent_version="v2",
                trial_index=0,
                passed=True,
            )
            _write_json(run_file, original_doc)
            original_bytes = run_file.read_bytes()
            lock_path = exp_dir / LOCK_FILENAME
            otlp_id = to_otel_trace_id("tr-lock")

            # Preexisting lock blocks update_metadata=True before any HTTP call and is never removed
            other_lock = ExperimentLock(exp_dir, "exp-lock")
            other_lock.acquire()
            lock_bytes_before = lock_path.read_bytes()
            http_calls: list[str] = []

            def tracking_http(method, url, headers, body, timeout):
                http_calls.append(f"{method} {url}")
                if method == "GET" and url.endswith("/api/public/projects"):
                    return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                if method == "GET" and "/api/public/v2/observations?" in url:
                    return 200, json.dumps({"data": [], "meta": {"cursor": None}}).encode()
                if method == "GET" and "/api/public/v3/scores?" in url:
                    return 200, json.dumps({"data": []}).encode()
                if method == "POST" and url.endswith("/api/public/otel/v1/traces"):
                    return 200, json.dumps({"partialSuccess": {}}).encode()
                if method == "POST" and url.endswith("/api/public/scores"):
                    return 202, json.dumps({"message": "Accepted"}).encode()
                raise AssertionError(f"Unexpected HTTP call: {method} {url}")

            try:
                with self.assertRaises(LangfuseError):
                    upload_experiment(exp_dir, cfg=cfg, update_metadata=True, http_request=tracking_http)
                self.assertEqual(http_calls, [])
                self.assertTrue(lock_path.exists())
                self.assertEqual(lock_path.read_bytes(), lock_bytes_before)
                self.assertEqual(run_file.read_bytes(), original_bytes)

                # Non-updating path stays read-only local even while lock is present
                ro_summary = upload_experiment(exp_dir, cfg=cfg, update_metadata=False, http_request=tracking_http)
                self.assertEqual(ro_summary["uploaded_count"], 1)
                self.assertTrue(lock_path.exists())
                self.assertEqual(lock_path.read_bytes(), lock_bytes_before)
                self.assertEqual(run_file.read_bytes(), original_bytes)
            finally:
                other_lock.release()

            # Read-only path creates no lock when none exists
            ro_unlocked = upload_experiment(exp_dir, cfg=cfg, update_metadata=False, http_request=tracking_http)
            self.assertEqual(ro_unlocked["uploaded_count"], 1)
            self.assertFalse(lock_path.exists())
            self.assertEqual(run_file.read_bytes(), original_bytes)

            # Updating path holds lock through HTTP upload and releases cleanly afterward
            lock_seen_during_http: list[bool] = []

            def lock_check_http(method, url, headers, body, timeout):
                lock_seen_during_http.append(lock_path.exists())
                if method == "GET" and url.endswith("/api/public/projects"):
                    return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                if method == "GET" and "/api/public/v2/observations?" in url:
                    return 200, json.dumps({"data": [], "meta": {"cursor": None}}).encode()
                if method == "GET" and "/api/public/v3/scores?" in url:
                    return 200, json.dumps({"data": []}).encode()
                if method == "POST" and url.endswith("/api/public/otel/v1/traces"):
                    return 200, json.dumps({"partialSuccess": {}}).encode()
                if method == "POST" and url.endswith("/api/public/scores"):
                    return 202, json.dumps({"message": "Accepted"}).encode()
                raise AssertionError(f"Unexpected HTTP call: {method} {url}")

            upd_summary = upload_experiment(exp_dir, cfg=cfg, update_metadata=True, http_request=lock_check_http)
            self.assertEqual(upd_summary["uploaded_count"], 1)
            self.assertTrue(lock_seen_during_http)
            self.assertTrue(all(lock_seen_during_http))
            self.assertFalse(lock_path.exists())
            self.assertIn("langfuse", json.loads(run_file.read_text(encoding="utf-8"))["metadata"])

            # Error path still releases its own lock
            def error_http(method, url, headers, body, timeout):
                raise OSError("simulated network down")

            with self.assertRaises(LangfuseError):
                upload_experiment(exp_dir, cfg=cfg, update_metadata=True, http_request=error_http)
            self.assertFalse(lock_path.exists())

    def test_v3_immutable_projection_across_regrade_and_error_root_status(self) -> None:
        before_doc = _make_trace_dict(
            trace_id="tr-imm-1",
            task_id="refund-timeout-recovery",
            agent_version="v2",
            trial_index=0,
            passed=True,
        )
        before_doc["metadata"]["provenance"]["grader_version"] = "refund-ops-graders@v1.0.0"
        before_doc["metadata"]["provenance"]["grader_id"] = "refund-ops-graders"
        before_doc["metadata"]["provenance"]["grader_code_sha256"] = "sha256:init000"

        after_doc = json.loads(json.dumps(before_doc))
        after_doc["passed"] = False
        after_doc["metadata"]["grader"] = {
            "passed": False,
            "grader_version": "refund-ops-graders@v1.2.0",
            "grader_revision": "1.2.0",
            "grader_code_sha256": "sha256:new120",
            "evidence_source": "independent_runtime_audit",
            "assertions": [{"name": "state_check", "passed": False, "expected": 1, "actual": 0}],
        }
        after_doc["metadata"]["provenance"]["initial_grader_version"] = "refund-ops-graders@v1.0.0"
        after_doc["metadata"]["provenance"]["initial_grader_id"] = "refund-ops-graders"
        after_doc["metadata"]["provenance"]["initial_grader_code_sha256"] = "sha256:init000"
        after_doc["metadata"]["provenance"]["grader_version"] = "refund-ops-graders@v1.2.0"
        after_doc["metadata"]["provenance"]["grader_revision"] = "1.2.0"
        after_doc["metadata"]["provenance"]["grader_code_sha256"] = "sha256:new120"
        after_doc["metadata"]["provenance"]["evidence_source"] = "independent_runtime_audit"
        after_doc["metadata"]["grading"] = {
            "effective_passed": False,
            "grader_version": "refund-ops-graders@v1.2.0",
            "grader_revision": "1.2.0",
            "grader_code_sha256": "sha256:new120",
            "evidence_source": "independent_runtime_audit",
            "revision_count": 2,
            "regraded_at": "2026-12-29T02:00:00+00:00",
        }
        after_doc["metadata"]["grading_history"] = [
            {
                "entry_index": 0,
                "kind": "initial",
                "recorded_at": "2026-12-28T10:00:00+00:00",
                "passed": True,
                "grader_version": "refund-ops-graders@v1.0.0",
                "grader_id": "refund-ops-graders",
                "grader_code_sha256": "sha256:init000",
            },
            {
                "entry_index": 1,
                "kind": "regrade",
                "regraded_at": "2026-12-29T02:00:00+00:00",
                "passed": False,
                "grader_version": "refund-ops-graders@v1.2.0",
                "grader_revision": "1.2.0",
                "grader_code_sha256": "sha256:new120",
                "evidence_source": "independent_runtime_audit",
            },
        ]

        id_before, p_before = build_otlp_payload(Trace.from_dict(before_doc), experiment_id="exp-imm")
        id_after, p_after = build_otlp_payload(Trace.from_dict(after_doc), experiment_id="exp-imm")
        self.assertEqual(id_before, id_after)
        self.assertEqual(p_before, p_after)

        for sp in p_after["resourceSpans"][0]["scopeSpans"][0]["spans"]:
            attrs = self._span_attrs(sp)
            self.assertEqual(attrs["langfuse.trace.metadata.capture_grader_version"], "refund-ops-graders@v1.0.0")
            self.assertEqual(attrs["langfuse.trace.metadata.capture_grader_id"], "refund-ops-graders")
            self.assertEqual(attrs["langfuse.trace.metadata.capture_grader_code_sha256"], "sha256:init000")
            for forbidden in (
                "grader_version",
                "grader_revision",
                "grader_code_sha256",
                "evidence_source",
                "grading_revision",
                "passed",
            ):
                self.assertNotIn(f"langfuse.trace.metadata.{forbidden}", attrs)

        root_after = p_after["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
        self.assertEqual(self._span_attrs(root_after)["langfuse.observation.level"], "DEFAULT")
        self.assertEqual(root_after["status"]["code"], 1)

        # Regraded trace without initial_* keys must not leak overwritten provenance grader into capture attrs
        no_init_doc = json.loads(json.dumps(after_doc))
        no_init_doc["metadata"]["provenance"].pop("initial_grader_version")
        no_init_doc["metadata"]["provenance"].pop("initial_grader_id")
        no_init_doc["metadata"]["provenance"].pop("initial_grader_code_sha256")
        no_init_doc["metadata"]["grading_history"][0].pop("grader_version")
        no_init_doc["metadata"]["grading_history"][0].pop("grader_id")
        no_init_doc["metadata"]["grading_history"][0].pop("grader_code_sha256")
        _, p_no_init = build_otlp_payload(Trace.from_dict(no_init_doc), experiment_id="exp-imm")
        root_no_init_attrs = self._span_attrs(p_no_init["resourceSpans"][0]["scopeSpans"][0]["spans"][0])
        self.assertNotIn("langfuse.trace.metadata.capture_grader_version", root_no_init_attrs)
        self.assertNotIn("langfuse.trace.metadata.capture_grader_code_sha256", root_no_init_attrs)

        # Score retains full current grader identity and revision
        s_after = build_score_payload(Trace.from_dict(after_doc), otlp_trace_id=id_after, experiment_id="exp-imm")
        assert s_after is not None
        self.assertEqual(s_after["value"], 0.0)
        self.assertEqual(s_after["metadata"]["grader_version"], "refund-ops-graders@v1.2.0")
        self.assertEqual(s_after["metadata"]["grader_revision"], "1.2.0")
        self.assertEqual(s_after["metadata"]["grader_code_sha256"], "sha256:new120")
        self.assertEqual(s_after["metadata"]["evidence_source"], "independent_runtime_audit")
        self.assertEqual(s_after["metadata"]["grading_revision"], 2)

        # Actual trace.error still produces ERROR root status/level in v3
        err_doc = json.loads(json.dumps(before_doc))
        err_doc["error"] = "HTTP 502 gateway timeout"
        _, p_err = build_otlp_payload(Trace.from_dict(err_doc), experiment_id="exp-imm")
        err_root = p_err["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
        self.assertEqual(self._span_attrs(err_root)["langfuse.observation.level"], "ERROR")
        self.assertEqual(err_root["status"], {"code": 2, "message": "HTTP 502 gateway timeout"})

    def test_preflight_blocks_duplicates_partial_topology_and_content_mismatch(self) -> None:
        cfg = LangfuseConfig(
            base_url="https://us.cloud.langfuse.com",
            public_key="pk-lf-mock-pub",
            secret_key="sk-lf-mock-secret",
        )
        # Build a 34-span trace (1 root + 33 events) to mirror production duplication counts
        many_events = [
            {
                "seq": i,
                "event_id": f"ev-{i}",
                "parent_event_id": None,
                "type": "context.note",
                "source": "context",
                "payload": {"text": f"note-{i}"},
                "outcome": "ok",
                "usage": {},
                "timestamp": f"2026-12-28T12:00:{i:02d}Z",
            }
            for i in range(1, 34)
        ]
        trace_doc = _make_trace_dict(
            trace_id="tr-dup-34",
            task_id="t-dup",
            agent_version="v2",
            trial_index=0,
            passed=True,
            events=many_events,
        )
        otlp_id, expected_payload = build_otlp_payload(Trace.from_dict(trace_doc), experiment_id="exp-preflight")
        base_obs = self._otlp_to_v2_observations(expected_payload)
        self.assertEqual(len(base_obs), 34)

        def _mutated_obs(idx: int, **changes: Any) -> list[dict[str, Any]]:
            copied = json.loads(json.dumps(base_obs))
            meta_ov = changes.pop("meta_override", None)
            copied[idx].update(changes)
            if meta_ov is not None:
                copied[idx]["metadata"] = meta_ov
            return copied

        cases: list[tuple[str, list[dict[str, Any]], str]] = [
            ("duplicate_34_got_68", base_obs + json.loads(json.dumps(base_obs)), "Expected 34 projected observation(s), got 68"),
            ("partial_missing_span", base_obs[:-1], "Expected 34 projected observation(s), got 33"),
            ("unexpected_extra_id", base_obs + [{**base_obs[1], "id": "deadbeefdeadbeef"}], "unexpected_ids=1"),
            ("wrong_type", _mutated_obs(1, type="GENERATION"), "type='GENERATION' != 'RETRIEVER'"),
            ("wrong_parent", _mutated_obs(2, parentObservationId=base_obs[1]["id"]), "parentObservationId="),
            ("wrong_name", _mutated_obs(1, name="renamed"), "name='renamed'"),
            ("wrong_version", _mutated_obs(1, version="v1"), "version='v1' != 'v2'"),
            ("wrong_level", _mutated_obs(0, level="WARNING"), "level='WARNING' != 'DEFAULT'"),
            ("wrong_input", _mutated_obs(1, input={"tampered": True}), "input differs"),
            ("wrong_start_time", _mutated_obs(1, startTime="2026-12-28T12:00:05.000Z"), "startTime="),
            (
                "wrong_mapping_version_meta",
                _mutated_obs(0, meta_override={**base_obs[0]["metadata"], "mapping_version": 2}),
                "metadata.mapping_version=2 != 3",
            ),
            (
                "forbidden_dynamic_passed_in_v3",
                _mutated_obs(0, meta_override={**base_obs[0]["metadata"], "passed": True}),
                "unexpected dynamic v3 trace metadata key 'passed'",
            ),
        ]

        for label, remote_rows, expected_substr in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                exp_dir = Path(tmp) / "exp-preflight"
                _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-preflight"})
                _write_json(exp_dir / "runs" / "tr-dup-34.json", trace_doc)
                post_calls: list[str] = []

                def fake_http(method, url, headers, body, timeout):
                    if method == "POST":
                        post_calls.append(url)
                        raise AssertionError(f"POST must be blocked on preflight mismatch: {url}")
                    if method == "GET" and url.endswith("/api/public/projects"):
                        return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                    if method == "GET" and "/api/public/v2/observations?" in url:
                        return 200, json.dumps({"data": remote_rows, "meta": {"cursor": None}}).encode()
                    if method == "GET" and "/api/public/v3/scores?" in url:
                        return 200, json.dumps({"data": []}).encode()
                    raise AssertionError(f"Unexpected HTTP call: {method} {url}")

                summary = upload_experiment(
                    exp_dir,
                    cfg=cfg,
                    verify=True,
                    verify_retries=1,
                    verify_delay_s=0.0,
                    http_request=fake_http,
                )
                self.assertEqual(post_calls, [])
                self.assertEqual(summary["span_posted_count"], 0)
                self.assertEqual(summary["score_posted_count"], 0)
                self.assertEqual(summary["failed_count"], 1)
                self.assertEqual(summary["verified_count"], 0)
                res = summary["results"][0]
                self.assertFalse(res["uploaded"])
                self.assertEqual(res["action"], "blocked_preflight")
                self.assertEqual(res["observation_count"], len(remote_rows))
                self.assertIn(expected_substr, res["error"])
                self.assertIn(otlp_id, res["error"])

    def test_preflight_network_and_pagination_failures_prevent_any_post(self) -> None:
        cfg = LangfuseConfig(
            base_url="https://us.cloud.langfuse.com",
            public_key="pk-lf-mock-pub",
            secret_key="sk-lf-mock-secret",
        )
        trace_doc = _make_trace_dict(
            trace_id="tr-pre-net",
            task_id="t-1",
            agent_version="v2",
            trial_index=0,
            passed=True,
        )
        otlp_id = to_otel_trace_id("tr-pre-net")
        _, expected_payload = build_otlp_payload(Trace.from_dict(trace_doc), experiment_id="exp-prenet")
        obs_rows = self._otlp_to_v2_observations(expected_payload)

        # Observations network error -> no POST, secret redacted
        def obs_err_http(method, url, headers, body, timeout):
            if method == "POST":
                raise AssertionError(f"Unexpected POST: {url}")
            if method == "GET" and url.endswith("/api/public/projects"):
                return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
            raise TimeoutError("timed out echoing sk-lf-mock-secret")

        # Scores GET failure -> strict_scores prevents blind POST
        def scores_err_http(method, url, headers, body, timeout):
            if method == "POST":
                raise AssertionError(f"Unexpected POST: {url}")
            if method == "GET" and url.endswith("/api/public/projects"):
                return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
            if method == "GET" and "/api/public/v2/observations?" in url:
                return 200, json.dumps({"data": [], "meta": {"cursor": None}}).encode()
            if method == "GET" and "/api/public/v3/scores?" in url:
                return 503, b"unavailable sk-lf-mock-secret"
            raise AssertionError(f"Unexpected HTTP call: {method} {url}")

        for label, fn in (("obs_timeout", obs_err_http), ("scores_503", scores_err_http)):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                exp_dir = Path(tmp) / "exp-prenet"
                _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-prenet"})
                _write_json(exp_dir / "runs" / "tr-pre-net.json", trace_doc)
                summary = upload_experiment(exp_dir, cfg=cfg, verify=True, http_request=fn)
                self.assertEqual(summary["failed_count"], 1)
                self.assertEqual(summary["span_posted_count"], 0)
                self.assertEqual(summary["score_posted_count"], 0)
                self.assertEqual(summary["results"][0]["action"], "failed_preflight")
                self.assertNotIn("sk-lf-mock-secret", summary["results"][0]["error"])

        # Multi-page observations succeed; truncated pagination raises LangfuseError
        page_calls = 0

        def paged_http(method, url, headers, body, timeout):
            nonlocal page_calls
            if "/api/public/v2/observations?" in url:
                page_calls += 1
                if page_calls == 1:
                    return 200, json.dumps({"data": obs_rows[:2], "meta": {"cursor": "c1"}}).encode()
                return 200, json.dumps({"data": obs_rows[2:], "meta": {"cursor": None}}).encode()
            if "/api/public/v3/scores?" in url:
                return 200, json.dumps({"data": []}).encode()
            raise AssertionError(f"Unexpected URL: {url}")

        fetched = fetch_trace_export(cfg, otlp_id, max_pages=3, http_request=paged_http)
        self.assertEqual(len(fetched["data"]), 3)
        self.assertEqual(page_calls, 2)

        def truncated_http(method, url, headers, body, timeout):
            return 200, json.dumps({"data": obs_rows[:1], "meta": {"cursor": "stuck"}}).encode()

        with self.assertRaises(LangfuseError):
            fetch_trace_export(cfg, otlp_id, max_pages=2, http_request=truncated_http)

    def test_ambiguous_span_post_timeout_receipt_and_safe_retry(self) -> None:
        cfg = LangfuseConfig(
            base_url="https://us.cloud.langfuse.com",
            public_key="pk-lf-mock-pub",
            secret_key="sk-lf-mock-secret",
        )
        trace_doc = _make_trace_dict(
            trace_id="tr-timeout-1",
            task_id="t-to",
            agent_version="v2",
            trial_index=0,
            passed=True,
        )
        trace_obj = Trace.from_dict(trace_doc)
        otlp_id, expected_payload = build_otlp_payload(trace_obj, experiment_id="exp-to")
        expected_obs = self._otlp_to_v2_observations(expected_payload)
        expected_score = build_score_payload(trace_obj, otlp_trace_id=otlp_id, experiment_id="exp-to")
        assert expected_score is not None

        # Case A: timeout -> bounded reconciliation finds exact match -> recovers and posts score once
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-to"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-to"})
            run_file = exp_dir / "runs" / "tr-timeout-1.json"
            _write_json(run_file, trace_doc)
            state_a = {"obs_reads": 0, "span_posts": 0, "score_posts": 0, "scores": []}
            saved_attempt_states: list[bool] = []

            def http_recover(method, url, headers, body, timeout):
                if method == "GET" and url.endswith("/api/public/projects"):
                    return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                if method == "POST" and url.endswith("/api/public/otel/v1/traces"):
                    # Verify durable pre-POST uncertain receipt was already written to disk
                    on_disk = json.loads(run_file.read_text(encoding="utf-8"))["metadata"]["langfuse"]
                    saved_attempt_states.append(on_disk["span_post_uncertain"])
                    state_a["span_posts"] += 1
                    raise TimeoutError("read timed out sk-lf-mock-secret")
                if method == "POST" and url.endswith("/api/public/scores"):
                    state_a["score_posts"] += 1
                    sc = json.loads(body.decode("utf-8"))[0]
                    state_a["scores"] = [sc]
                    return 202, json.dumps({"message": "Accepted"}).encode()
                if method == "GET" and "/api/public/v2/observations?" in url:
                    state_a["obs_reads"] += 1
                    # Read 1: preflight empty; Read 2: reconcile empty; Read 3+: exact match
                    rows = [] if state_a["obs_reads"] <= 2 else expected_obs
                    return 200, json.dumps({"data": rows, "meta": {"cursor": None}}).encode()
                if method == "GET" and "/api/public/v3/scores?" in url:
                    return 200, json.dumps({"data": state_a["scores"]}).encode()
                raise AssertionError(f"Unexpected HTTP call: {method} {url}")

            summary_a = upload_experiment(
                exp_dir, cfg=cfg, verify=True, verify_retries=2, verify_delay_s=0.0, http_request=http_recover
            )
            self.assertEqual(saved_attempt_states, [True])
            self.assertEqual(state_a["span_posts"], 1)
            self.assertEqual(state_a["score_posts"], 1)
            self.assertEqual(summary_a["failed_count"], 0)
            self.assertEqual(summary_a["verified_count"], 1)
            self.assertEqual(summary_a["uncertain_count"], 0)
            res_a = summary_a["results"][0]
            self.assertEqual(res_a["action"], "reconciled_after_timeout")
            self.assertEqual(res_a["trace_action"], "reconciled")
            self.assertFalse(res_a["span_post_uncertain"])
            self.assertNotIn("upload_history", json.loads(run_file.read_text(encoding="utf-8"))["metadata"]["langfuse"])

        # Case B: timeout -> still empty -> persists uncertain receipt; retry reads first and never auto-resends on empty
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-to"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-to"})
            run_file = exp_dir / "runs" / "tr-timeout-1.json"
            _write_json(run_file, trace_doc)
            state_b = {"remote_obs": [], "remote_scores": [], "span_posts": 0, "score_posts": 0}

            def http_timeout_then_wait(method, url, headers, body, timeout):
                if method == "GET" and url.endswith("/api/public/projects"):
                    return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                if method == "POST" and url.endswith("/api/public/otel/v1/traces"):
                    state_b["span_posts"] += 1
                    raise TimeoutError("connection reset sk-lf-mock-secret")
                if method == "POST" and url.endswith("/api/public/scores"):
                    state_b["score_posts"] += 1
                    sc = json.loads(body.decode("utf-8"))[0]
                    state_b["remote_scores"].append(sc)
                    return 202, json.dumps({"message": "Accepted"}).encode()
                if method == "GET" and "/api/public/v2/observations?" in url:
                    return 200, json.dumps({"data": state_b["remote_obs"], "meta": {"cursor": None}}).encode()
                if method == "GET" and "/api/public/v3/scores?" in url:
                    return 200, json.dumps({"data": state_b["remote_scores"]}).encode()
                raise AssertionError(f"Unexpected HTTP call: {method} {url}")

            s_init = upload_experiment(
                exp_dir, cfg=cfg, verify=True, verify_retries=2, verify_delay_s=0.0, http_request=http_timeout_then_wait
            )
            self.assertEqual(state_b["span_posts"], 1)
            self.assertEqual(state_b["score_posts"], 0)
            self.assertEqual(s_init["uncertain_count"], 1)
            self.assertEqual(s_init["results"][0]["action"], "uncertain_upload")
            self.assertTrue(s_init["results"][0]["span_post_uncertain"])
            self.assertNotIn("sk-lf-mock-secret", s_init["results"][0]["error"])

            # Retry while remote still empty -> MUST NOT auto-resend
            s_retry_empty = upload_experiment(
                exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=http_timeout_then_wait
            )
            self.assertEqual(state_b["span_posts"], 1)
            self.assertEqual(s_retry_empty["span_posted_count"], 0)
            self.assertEqual(s_retry_empty["uncertain_count"], 1)
            self.assertEqual(s_retry_empty["results"][0]["action"], "blocked_uncertain")

            # Retry once remote eventually shows partial set -> blocks mismatch, 0 span POST
            state_b["remote_obs"] = expected_obs[:1]
            s_retry_partial = upload_experiment(
                exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=http_timeout_then_wait
            )
            self.assertEqual(state_b["span_posts"], 1)
            self.assertEqual(s_retry_partial["results"][0]["action"], "blocked_preflight")
            self.assertIn("Expected 3 projected observation(s), got 1", s_retry_partial["results"][0]["error"])

            # Retry once remote finally has exact match -> resolves uncertainty, 0 span POST, posts missing score
            state_b["remote_obs"] = expected_obs
            s_retry_ok = upload_experiment(
                exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=http_timeout_then_wait
            )
            self.assertEqual(state_b["span_posts"], 1)
            self.assertEqual(state_b["score_posts"], 1)
            self.assertEqual(s_retry_ok["span_posted_count"], 0)
            self.assertEqual(s_retry_ok["reused_count"], 1)
            self.assertEqual(s_retry_ok["verified_count"], 1)
            self.assertEqual(s_retry_ok["uncertain_count"], 0)
            self.assertFalse(s_retry_ok["results"][0]["span_post_uncertain"])
            self.assertEqual(s_retry_ok["results"][0]["action"], "reused_score_uploaded")

    def test_score_exact_skip_mismatch_block_and_uncertain_score_retry(self) -> None:
        cfg = LangfuseConfig(
            base_url="https://us.cloud.langfuse.com",
            public_key="pk-lf-mock-pub",
            secret_key="sk-lf-mock-secret",
        )
        trace_doc = _make_trace_dict(
            trace_id="tr-score-sync",
            task_id="t-sc",
            agent_version="v2",
            trial_index=0,
            passed=True,
        )
        trace_obj = Trace.from_dict(trace_doc)
        otlp_id, expected_payload = build_otlp_payload(trace_obj, experiment_id="exp-sc")
        expected_obs = self._otlp_to_v2_observations(expected_payload)
        expected_score = build_score_payload(trace_obj, otlp_trace_id=otlp_id, experiment_id="exp-sc")
        assert expected_score is not None

        # Exact matching score already present -> skip score POST and span POST
        rec_skip, _ = upload_trace(
            trace_obj,
            cfg=cfg,
            project_id="proj_123",
            experiment_id="exp-sc",
            verify=True,
            http_request=lambda m, u, h, b, t: (
                (_ for _ in ()).throw(AssertionError(f"Unexpected POST: {u}"))
                if m == "POST"
                else (
                    200,
                    json.dumps(
                        {"data": expected_obs, "meta": {"cursor": None}}
                        if "/v2/observations?" in u
                        else {"data": [expected_score]}
                    ).encode(),
                )
            ),
        )
        self.assertTrue(rec_skip["uploaded"])
        self.assertTrue(rec_skip["reused"])
        self.assertTrue(rec_skip["score_reused"])
        self.assertEqual(rec_skip["span_post_count"], 0)
        self.assertEqual(rec_skip["score_post_count"], 0)
        self.assertEqual(rec_skip["action"], "reused")
        self.assertTrue(rec_skip["verified"])

        # Same score ID remotely present with wrong value -> block score POST clearly
        bad_score = {**expected_score, "value": 0.0}
        rec_bad, _ = upload_trace(
            trace_obj,
            cfg=cfg,
            project_id="proj_123",
            experiment_id="exp-sc",
            verify=True,
            http_request=lambda m, u, h, b, t: (
                (_ for _ in ()).throw(AssertionError(f"Unexpected POST: {u}"))
                if m == "POST"
                else (
                    200,
                    json.dumps(
                        {"data": expected_obs, "meta": {"cursor": None}}
                        if "/v2/observations?" in u
                        else {"data": [bad_score]}
                    ).encode(),
                )
            ),
        )
        self.assertTrue(rec_bad["uploaded"])
        self.assertTrue(rec_bad["reused"])
        self.assertFalse(rec_bad["score_uploaded"])
        self.assertEqual(rec_bad["score_action"], "blocked_mismatch")
        self.assertEqual(rec_bad["score_post_count"], 0)
        self.assertFalse(rec_bad["verified"])
        self.assertIn("value=0.0 != 1.0", rec_bad["error"])

        # Score POST timeout -> saves uncertain score receipt; retry does not auto-resend while absent
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-sc"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-sc"})
            _write_json(exp_dir / "runs" / "tr-score-sync.json", trace_doc)
            state_s = {"score_posts": 0, "remote_scores": []}

            def http_score_timeout(method, url, headers, body, timeout):
                if method == "GET" and url.endswith("/api/public/projects"):
                    return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                if method == "POST" and url.endswith("/api/public/otel/v1/traces"):
                    raise AssertionError("Should reuse existing spans")
                if method == "POST" and url.endswith("/api/public/scores"):
                    state_s["score_posts"] += 1
                    raise TimeoutError("score socket timeout")
                if method == "GET" and "/api/public/v2/observations?" in url:
                    return 200, json.dumps({"data": expected_obs, "meta": {"cursor": None}}).encode()
                if method == "GET" and "/api/public/v3/scores?" in url:
                    return 200, json.dumps({"data": state_s["remote_scores"]}).encode()
                raise AssertionError(f"Unexpected HTTP call: {method} {url}")

            s1 = upload_experiment(
                exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=http_score_timeout
            )
            self.assertEqual(state_s["score_posts"], 1)
            self.assertEqual(s1["uncertain_count"], 1)
            self.assertEqual(s1["results"][0]["score_action"], "uncertain")
            self.assertTrue(s1["results"][0]["score_post_uncertain"])

            s2 = upload_experiment(
                exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=http_score_timeout
            )
            self.assertEqual(state_s["score_posts"], 1)
            self.assertEqual(s2["results"][0]["score_action"], "blocked_uncertain")

            # Once score appears with exact match -> resolves without another POST
            state_s["remote_scores"] = [expected_score]
            s3 = upload_experiment(
                exp_dir, cfg=cfg, verify=True, verify_retries=1, verify_delay_s=0.0, http_request=http_score_timeout
            )
            self.assertEqual(state_s["score_posts"], 1)
            self.assertEqual(s3["verified_count"], 1)
            self.assertEqual(s3["uncertain_count"], 0)
            self.assertEqual(s3["results"][0]["score_action"], "reused")
            self.assertFalse(s3["results"][0]["score_post_uncertain"])

    def test_remote_model_normalization_and_strict_checks(self) -> None:
        gen_model = "nvidia/nemotron-3.5-super-vl:free"
        trace_doc = _make_trace_dict(
            trace_id="tr-model-norm",
            task_id="t-model",
            agent_version="v2",
            trial_index=0,
            passed=True,
        )
        otlp_id, otlp_payload = build_otlp_payload(
            Trace.from_dict(trace_doc),
            experiment_id="exp-model",
        )
        base_obs = self._otlp_to_v2_observations(otlp_payload)
        root_obs = next(row for row in base_obs if row["type"] == "AGENT")
        gen_obs = next(row for row in base_obs if row["type"] == "GENERATION")
        tool_obs = next(row for row in base_obs if row["type"] == "TOOL")
        self.assertEqual(gen_obs["model"], gen_model)
        self.assertNotIn("model", root_obs)
        self.assertNotIn("model", tool_obs)

        def _inspect_with(target_id: str, **model_fields: Any) -> dict[str, Any]:
            rows = json.loads(json.dumps(base_obs))
            for row in rows:
                if row["id"] == target_id:
                    row.pop("model", None)
                    row.pop("providedModelName", None)
                    row.update(model_fields)
            return _inspect_remote_observations(
                rows,
                otlp_payload,
                otlp_trace_id=otlp_id,
                mapping_version=3,
            )

        # Valid empty/blank/absent optional model fields on non-generation spans.
        valid_cases: list[tuple[str, str, dict[str, Any]]] = [
            ("root_empty_model", root_obs["id"], {"model": ""}),
            ("tool_empty_model", tool_obs["id"], {"model": ""}),
            ("tool_whitespace_model", tool_obs["id"], {"model": "   "}),
            ("tool_none_model", tool_obs["id"], {"model": None}),
            ("tool_empty_pmn_and_model", tool_obs["id"], {"providedModelName": "", "model": ""}),
            ("tool_blank_pmn_and_none_model", tool_obs["id"], {"providedModelName": "  ", "model": None}),
            ("tool_omitted_both", tool_obs["id"], {}),
            ("gen_exact_model", gen_obs["id"], {"model": gen_model}),
            ("gen_exact_pmn_without_model", gen_obs["id"], {"providedModelName": gen_model}),
            ("gen_exact_pmn_with_empty_model", gen_obs["id"], {"providedModelName": gen_model, "model": ""}),
            ("gen_blank_pmn_falls_back_to_model", gen_obs["id"], {"providedModelName": "", "model": gen_model}),
            ("gen_whitespace_pmn_falls_back_to_model", gen_obs["id"], {"providedModelName": "  ", "model": gen_model}),
            ("gen_none_pmn_falls_back_to_model", gen_obs["id"], {"providedModelName": None, "model": gen_model}),
        ]
        for label, target_id, fields in valid_cases:
            with self.subTest(valid_case=label):
                info = _inspect_with(target_id, **fields)
                self.assertEqual(info["state"], "exact_match", msg=f"{label}: {info['mismatches']}")
                self.assertEqual(info["mismatches"], [])

        # Incompatible/missing/wrong/non-scalar cases must still fail.
        invalid_cases: list[tuple[str, str, dict[str, Any], str]] = [
            ("gen_missing_both", gen_obs["id"], {}, f"model=None != {gen_model!r}"),
            ("gen_none_model", gen_obs["id"], {"model": None}, f"model=None != {gen_model!r}"),
            ("gen_empty_model", gen_obs["id"], {"model": ""}, f"model='' != {gen_model!r}"),
            ("gen_whitespace_model", gen_obs["id"], {"model": "   "}, f"model='   ' != {gen_model!r}"),
            ("gen_blank_pmn_and_blank_model", gen_obs["id"], {"providedModelName": "", "model": ""}, f"model='' != {gen_model!r}"),
            ("gen_wrong_model", gen_obs["id"], {"model": "other/model"}, f"model='other/model' != {gen_model!r}"),
            ("gen_padded_model", gen_obs["id"], {"model": f" {gen_model} "}, f"model=' {gen_model} ' != {gen_model!r}"),
            (
                "gen_blank_pmn_falls_back_to_wrong_model",
                gen_obs["id"],
                {"providedModelName": "", "model": "other/model"},
                f"model='other/model' != {gen_model!r}",
            ),
            (
                "gen_wrong_pmn_overrides_matching_model",
                gen_obs["id"],
                {"providedModelName": "other/model", "model": gen_model},
                f"providedModelName='other/model' != {gen_model!r}",
            ),
            ("nongen_nonempty_model", tool_obs["id"], {"model": "unexpected/model"}, "model='unexpected/model' != None"),
            (
                "nongen_blank_pmn_falls_back_to_nonempty_model",
                tool_obs["id"],
                {"providedModelName": "", "model": "unexpected/model"},
                "model='unexpected/model' != None",
            ),
            (
                "nongen_nonempty_pmn_with_empty_model",
                tool_obs["id"],
                {"providedModelName": "unexpected/model", "model": ""},
                "providedModelName='unexpected/model' != None",
            ),
            ("nongen_list_model", tool_obs["id"], {"model": ["bad"]}, "model has non-string type list"),
            ("nongen_dict_model", tool_obs["id"], {"model": {"name": "bad"}}, "model has non-string type dict"),
            ("nongen_int_model", tool_obs["id"], {"model": 123}, "model has non-string type int"),
            ("nongen_bool_model", tool_obs["id"], {"model": True}, "model has non-string type bool"),
            ("nongen_list_pmn", tool_obs["id"], {"providedModelName": ["bad"], "model": ""}, "providedModelName has non-string type list"),
            ("gen_dict_model_after_blank_pmn", gen_obs["id"], {"providedModelName": "", "model": {"name": gen_model}}, "model has non-string type dict"),
            ("gen_list_pmn_with_valid_model", gen_obs["id"], {"providedModelName": ["bad"], "model": gen_model}, "providedModelName has non-string type list"),
            ("gen_valid_pmn_with_invalid_model", gen_obs["id"], {"providedModelName": gen_model, "model": ["bad"]}, "model has non-string type list"),
        ]
        for label, target_id, fields, expected_substr in invalid_cases:
            with self.subTest(invalid_case=label):
                info = _inspect_with(target_id, **fields)
                self.assertEqual(info["state"], "mismatch", msg=label)
                self.assertTrue(
                    any(expected_substr in m for m in info["mismatches"]),
                    msg=f"{label}: expected {expected_substr!r} in {info['mismatches']}",
                )

        # Accepting blank non-generation model must not weaken adjacent field checks.
        rows = json.loads(json.dumps(base_obs))
        for row in rows:
            if row["id"] == tool_obs["id"]:
                row["model"] = ""
                row["parentObservationId"] = root_obs["id"]
                row["output"] = {"tampered": True}
        combined = _inspect_remote_observations(rows, otlp_payload, otlp_trace_id=otlp_id, mapping_version=3)
        self.assertEqual(combined["state"], "mismatch")
        self.assertTrue(any("parentObservationId=" in m for m in combined["mismatches"]))
        self.assertTrue(any("output differs" in m for m in combined["mismatches"]))
        self.assertFalse(any("model=" in m for m in combined["mismatches"]))

    def test_scores_v3_fields_query_subject_binding_and_preflight_reuse(self) -> None:
        cfg = LangfuseConfig(
            base_url="https://us.cloud.langfuse.com",
            public_key="pk-lf-mock-pub",
            secret_key="sk-lf-mock-secret",
        )
        trace_doc = _make_trace_dict(
            trace_id="tr-score-v3-subject",
            task_id="refund-timeout-recovery",
            agent_version="v2",
            trial_index=0,
            passed=True,
        )
        trace_doc["metadata"]["grading"] = {
            "grader_version": "refund-ops-graders@v1.2.0",
            "grader_revision": "1.2.0",
            "grader_code_sha256": "sha256:v3subj",
            "evidence_source": "independent_runtime_audit",
            "revision_count": 2,
            "regraded_at": "2026-12-29T01:55:00+00:00",
        }
        trace_obj = Trace.from_dict(trace_doc)
        otlp_id, otlp_payload = build_otlp_payload(trace_obj, experiment_id="exp-subj")
        expected_obs = self._otlp_to_v2_observations(otlp_payload)
        expected_score = build_score_payload(trace_obj, otlp_trace_id=otlp_id, experiment_id="exp-subj")
        assert expected_score is not None

        def _v3_score(**overrides: Any) -> dict[str, Any]:
            row: dict[str, Any] = {
                "id": expected_score["id"],
                "projectId": "proj_123",
                "name": expected_score["name"],
                "value": 1,
                "dataType": expected_score["dataType"],
                "source": "API",
                "environment": expected_score["environment"],
                "timestamp": expected_score["timestamp"],
                "createdAt": "2026-12-29T02:09:12.000Z",
                "updatedAt": "2026-12-29T02:09:11.995Z",
                "comment": expected_score["comment"],
                "configId": None,
                "metadata": json.loads(json.dumps(expected_score["metadata"])),
                "subject": {"kind": "trace", "id": otlp_id},
            }
            for k, v in overrides.items():
                if v is _SENTINEL_REMOVE:
                    row.pop(k, None)
                else:
                    row[k] = v
            return row

        _SENTINEL_REMOVE = object()

        # 1. Every scores cursor page requests fields=details,subject and preserves raw v3 shape.
        cursor_queries: list[dict[str, list[str]]] = []
        v3_page_rows = [
            _v3_score(id="other-1"),
            _v3_score(id="other-2"),
            _v3_score(),
        ]

        def cursor_http(method, url, headers, body, timeout):
            if "/api/public/v2/observations?" in url:
                return 200, json.dumps({"data": expected_obs, "meta": {"cursor": None}}).encode()
            if "/api/public/v3/scores?" in url:
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
                cursor_queries.append(qs)
                idx = len(cursor_queries) - 1
                next_cur = f"sc-{idx + 1}" if idx < 2 else None
                return 200, json.dumps({"data": [v3_page_rows[idx]], "meta": {"cursor": next_cur}}).encode()
            raise AssertionError(f"Unexpected HTTP call: {method} {url}")

        exported_cursor = fetch_trace_export(cfg, otlp_id, max_pages=5, http_request=cursor_http)
        self.assertEqual(len(cursor_queries), 3)
        self.assertEqual(cursor_queries[0].get("fields"), ["details,subject"])
        self.assertEqual(cursor_queries[0].get("traceId"), [otlp_id])
        self.assertNotIn("cursor", cursor_queries[0])
        self.assertEqual(cursor_queries[1].get("fields"), ["details,subject"])
        self.assertEqual(cursor_queries[1].get("cursor"), ["sc-1"])
        self.assertEqual(cursor_queries[2].get("fields"), ["details,subject"])
        self.assertEqual(cursor_queries[2].get("cursor"), ["sc-2"])
        self.assertEqual(len(exported_cursor["scores"]), 3)
        for row in exported_cursor["scores"]:
            self.assertNotIn("traceId", row)
            self.assertEqual(row["subject"], {"kind": "trace", "id": otlp_id})
            self.assertEqual(row["metadata"]["grader_code_sha256"], "sha256:v3subj")

        # Legacy totalPages pagination also sends fields=details,subject on every page.
        page_queries: list[dict[str, list[str]]] = []

        def total_pages_http(method, url, headers, body, timeout):
            if "/api/public/v2/observations?" in url:
                return 200, json.dumps({"data": expected_obs, "meta": {"cursor": None}}).encode()
            if "/api/public/v3/scores?" in url:
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
                page_queries.append(qs)
                page_num = len(page_queries)
                return 200, json.dumps(
                    {
                        "data": [v3_page_rows[page_num - 1]],
                        "meta": {"totalPages": 2},
                    }
                ).encode()
            raise AssertionError(f"Unexpected HTTP call: {method} {url}")

        fetch_trace_export(cfg, otlp_id, max_pages=5, http_request=total_pages_http)
        self.assertEqual(len(page_queries), 2)
        self.assertEqual(page_queries[0].get("fields"), ["details,subject"])
        self.assertEqual(page_queries[1].get("fields"), ["details,subject"])
        self.assertEqual(page_queries[1].get("page"), ["2"])

        # 2. Valid subject/details combinations and legacy flat compatibility.
        valid_rows: list[tuple[str, dict[str, Any]]] = [
            ("v3_subject_and_details_no_flat", _v3_score()),
            ("v3_subject_with_null_flat_trace_id", _v3_score(traceId=None)),
            ("both_subject_and_flat_agree", _v3_score(traceId=otlp_id)),
            ("legacy_flat_trace_id_without_subject", _v3_score(subject=_SENTINEL_REMOVE, traceId=otlp_id)),
        ]
        for label, row in valid_rows:
            with self.subTest(valid_score=label):
                ok, err = _verify_fetched_score([row], expected_score, expected_trace_id=otlp_id)
                self.assertTrue(ok, msg=f"{label}: {err}")
                self.assertIsNone(err)

        # 3. Invalid identity bindings and missing/mismatched details metadata must fail.
        lean_row = {
            "createdAt": "2026-12-29T02:09:12.000Z",
            "dataType": "NUMERIC",
            "environment": expected_score["environment"],
            "id": expected_score["id"],
            "name": expected_score["name"],
            "projectId": "proj_123",
            "source": "API",
            "timestamp": expected_score["timestamp"],
            "updatedAt": "2026-12-29T02:09:11.995Z",
            "value": 1,
        }
        invalid_rows: list[tuple[str, dict[str, Any], str]] = [
            ("lean_10_core_omits_subject_and_metadata", lean_row, "missing subject"),
            ("missing_subject_and_flat", _v3_score(subject=_SENTINEL_REMOVE), "missing subject"),
            ("null_subject_no_flat", _v3_score(subject=None), "invalid type NoneType"),
            ("null_subject_with_valid_flat", _v3_score(subject=None, traceId=otlp_id), "invalid type NoneType"),
            ("string_subject", _v3_score(subject=f"trace:{otlp_id}"), "invalid type str"),
            ("list_subject", _v3_score(subject=["trace", otlp_id]), "invalid type list"),
            ("empty_subject_obj", _v3_score(subject={}), "subject.kind missing"),
            ("missing_kind", _v3_score(subject={"id": otlp_id}), "subject.kind missing"),
            ("null_kind", _v3_score(subject={"kind": None, "id": otlp_id}), "subject.kind missing"),
            ("non_string_kind_int", _v3_score(subject={"kind": 1, "id": otlp_id}), "subject.kind has non-string type int"),
            ("non_string_kind_bool", _v3_score(subject={"kind": True, "id": otlp_id}), "subject.kind has non-string type bool"),
            ("wrong_kind_case", _v3_score(subject={"kind": "TRACE", "id": otlp_id}), "subject.kind='TRACE' != 'trace'"),
            ("wrong_kind_padded", _v3_score(subject={"kind": " trace ", "id": otlp_id}), "subject.kind=' trace ' != 'trace'"),
            (
                "observation_subject_matching_parent_trace",
                _v3_score(subject={"kind": "observation", "id": "obs-1234", "traceId": otlp_id}),
                "subject.kind='observation' != 'trace'",
            ),
            (
                "observation_subject_matching_parent_and_flat",
                _v3_score(subject={"kind": "observation", "id": "obs-1234", "traceId": otlp_id}, traceId=otlp_id),
                "subject.kind='observation' != 'trace'",
            ),
            (
                "observation_subject_id_equals_trace_id",
                _v3_score(subject={"kind": "observation", "id": otlp_id, "traceId": otlp_id}),
                "subject.kind='observation' != 'trace'",
            ),
            ("session_subject", _v3_score(subject={"kind": "session", "id": otlp_id}), "subject.kind='session' != 'trace'"),
            ("experiment_subject", _v3_score(subject={"kind": "experiment", "id": otlp_id}), "subject.kind='experiment' != 'trace'"),
            ("missing_subject_id", _v3_score(subject={"kind": "trace"}), "subject.id missing"),
            ("null_subject_id", _v3_score(subject={"kind": "trace", "id": None}), "subject.id missing"),
            ("empty_subject_id", _v3_score(subject={"kind": "trace", "id": ""}), "subject.id='' !="),
            ("wrong_subject_id", _v3_score(subject={"kind": "trace", "id": "f" * 32}), f"subject.id={'f' * 32!r} !="),
            ("padded_subject_id", _v3_score(subject={"kind": "trace", "id": f" {otlp_id} "}), "subject.id="),
            ("non_string_subject_id_int", _v3_score(subject={"kind": "trace", "id": 12345}), "subject.id has non-string type int"),
            ("non_string_subject_id_bool", _v3_score(subject={"kind": "trace", "id": True}), "subject.id has non-string type bool"),
            (
                "conflict_wrong_subject_valid_flat",
                _v3_score(subject={"kind": "trace", "id": "e" * 32}, traceId=otlp_id),
                f"subject.id={'e' * 32!r} !=",
            ),
            (
                "conflict_valid_subject_wrong_flat",
                _v3_score(traceId="d" * 32),
                f"traceId={'d' * 32!r} !=",
            ),
            ("conflict_valid_subject_empty_flat", _v3_score(traceId=""), "traceId='' !="),
            ("conflict_valid_subject_int_flat", _v3_score(traceId=123), "traceId has non-string type int"),
            (
                "conflict_nested_subject_trace_id",
                _v3_score(subject={"kind": "trace", "id": otlp_id, "traceId": "c" * 32}),
                f"subject.traceId={'c' * 32!r} !=",
            ),
            (
                "invalid_nested_subject_trace_id_int",
                _v3_score(subject={"kind": "trace", "id": otlp_id, "traceId": 42}),
                "subject.traceId has non-string type int",
            ),
            ("missing_metadata", _v3_score(metadata=_SENTINEL_REMOVE), "metadata missing"),
            ("null_metadata", _v3_score(metadata=None), "metadata missing"),
            ("non_object_metadata", _v3_score(metadata=["bad"]), "metadata missing"),
            (
                "missing_grader_version",
                _v3_score(metadata={k: v for k, v in expected_score["metadata"].items() if k != "grader_version"}),
                "metadata.grader_version=None",
            ),
            (
                "missing_grader_code_sha256",
                _v3_score(metadata={k: v for k, v in expected_score["metadata"].items() if k != "grader_code_sha256"}),
                "metadata.grader_code_sha256=None",
            ),
            (
                "mismatched_grader_revision",
                _v3_score(metadata={**expected_score["metadata"], "grader_revision": "1.1.0"}),
                "metadata.grader_revision='1.1.0'",
            ),
            (
                "mismatched_grading_revision_bool",
                _v3_score(metadata={**expected_score["metadata"], "grading_revision": True}),
                "metadata.grading_revision=True",
            ),
            ("mismatched_data_type", _v3_score(dataType="CATEGORICAL"), "dataType='CATEGORICAL'"),
            ("mismatched_environment", _v3_score(environment="prod"), "environment='prod'"),
            ("mismatched_timestamp", _v3_score(timestamp="2026-12-28T00:00:00Z"), "timestamp='2026-12-28T00:00:00Z'"),
            ("mismatched_name", _v3_score(name="wrong_name"), "name='wrong_name'"),
            ("mismatched_value", _v3_score(value=0), "value=0 != 1.0"),
        ]
        for label, row, expected_substr in invalid_rows:
            with self.subTest(invalid_score=label):
                ok, err = _verify_fetched_score([row], expected_score, expected_trace_id=otlp_id)
                self.assertFalse(ok, msg=label)
                assert err is not None
                self.assertIn(expected_substr, err, msg=f"{label}: {err}")
        lean_ok, lean_err = _verify_fetched_score([lean_row], expected_score, expected_trace_id=otlp_id)
        self.assertFalse(lean_ok)
        assert lean_err is not None
        self.assertIn("metadata missing", lean_err)

        # 4. Exact preflight reuses v3 subject score with zero POST and preserves raw v3 export shape.
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-subj"
            export_dir = Path(tmp) / "exports"
            _write_json(exp_dir / "experiment.meta.json", {"schema_version": 1, "id": "exp-subj"})
            _write_json(exp_dir / "runs" / "tr-score-v3-subject.json", trace_doc)
            seen_score_urls: list[str] = []

            def reuse_http(method, url, headers, body, timeout):
                if method == "POST":
                    raise AssertionError(f"Exact preflight match must not POST: {url}")
                if method == "GET" and url.endswith("/api/public/projects"):
                    return 200, json.dumps({"data": [{"id": "proj_123"}]}).encode()
                if method == "GET" and "/api/public/v2/observations?" in url:
                    return 200, json.dumps({"data": expected_obs, "meta": {"cursor": None}}).encode()
                if method == "GET" and "/api/public/v3/scores?" in url:
                    seen_score_urls.append(url)
                    return 200, json.dumps({"data": [_v3_score()], "meta": {"cursor": None}}).encode()
                raise AssertionError(f"Unexpected HTTP call: {method} {url}")

            summary = upload_experiment(
                exp_dir,
                cfg=cfg,
                verify=True,
                verify_retries=1,
                verify_delay_s=0.0,
                export_dir=export_dir,
                http_request=reuse_http,
            )
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["span_posted_count"], 0)
            self.assertEqual(summary["score_posted_count"], 0)
            self.assertEqual(summary["reused_count"], 1)
            self.assertEqual(summary["score_reused_count"], 1)
            self.assertEqual(summary["verified_count"], 1)
            self.assertEqual(summary["failed_count"], 0)
            self.assertEqual(summary["results"][0]["action"], "reused")
            self.assertEqual(summary["results"][0]["score_action"], "reused")
            self.assertTrue(seen_score_urls)
            for s_url in seen_score_urls:
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(s_url).query)
                self.assertEqual(qs.get("fields"), ["details,subject"])
            export_path = export_dir / "tr-score-v3-subject.langfuse-v3.json"
            saved_export = json.loads(export_path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved_export["scores"]), 1)
            self.assertEqual(saved_export["scores"][0]["subject"], {"kind": "trace", "id": otlp_id})
            self.assertNotIn("traceId", saved_export["scores"][0])

        # 5. Preflight rejects observation subject (even with matching parent traceId) without POST.
        obs_subject_row = _v3_score(subject={"kind": "observation", "id": "obs-1234", "traceId": otlp_id})
        rec_blocked, _ = upload_trace(
            trace_obj,
            cfg=cfg,
            project_id="proj_123",
            experiment_id="exp-subj",
            verify=True,
            http_request=lambda m, u, h, b, t: (
                (_ for _ in ()).throw(AssertionError(f"Unexpected POST: {u}"))
                if m == "POST"
                else (
                    200,
                    json.dumps(
                        {"data": expected_obs, "meta": {"cursor": None}}
                        if "/v2/observations?" in u
                        else {"data": [obs_subject_row], "meta": {"cursor": None}}
                    ).encode(),
                )
            ),
        )
        self.assertTrue(rec_blocked["reused"])
        self.assertFalse(rec_blocked["score_uploaded"])
        self.assertEqual(rec_blocked["score_post_count"], 0)
        self.assertEqual(rec_blocked["score_action"], "blocked_mismatch")
        self.assertFalse(rec_blocked["verified"])
        self.assertIn("subject.kind='observation' != 'trace'", rec_blocked["error"])

    def test_strip_private_reasoning_removes_replay_and_preserves_domain_reason(self) -> None:
        cleaned = strip_private_reasoning(
            {
                "reason": "verified warehouse return",
                "stop_reason": "tool-calls",
                "reasoning": "hidden",
                "reasoning_details": [{"text": "hidden"}],
                "replay": {"x": 1},
                "replayState": {"y": 2},
                "signature": "sig",
                "content": [
                    {"type": "thinking", "text": "secret"},
                    {"type": "redacted_thinking", "data": "secret"},
                    {"type": "text", "text": "visible"},
                ],
            }
        )
        self.assertEqual(
            cleaned,
            {
                "reason": "verified warehouse return",
                "stop_reason": "tool-calls",
                "content": [{"type": "text", "text": "visible"}],
            },
        )


if __name__ == "__main__":
    unittest.main()
