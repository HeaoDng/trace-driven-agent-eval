"""Unit and HTTP API tests for local append-only Error Analysis annotations."""

from __future__ import annotations

import http.client
import json
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from trace_attribution.annotations import (
    ANNOTATIONS_FILENAME,
    delete_annotation,
    export_annotations_jsonl,
    list_active_annotations,
    summarize_annotations,
    upsert_annotation,
)
from trace_attribution.web_server import create_server


def _extract_js_secret_key_re() -> re.Pattern[str]:
    app_js = (_SRC_DIR / "trace_attribution" / "web" / "app.js").read_text(encoding="utf-8")
    match = re.search(r"const SECRET_KEY_RE =\s*/([^/]+)/i;", app_js)
    if not match:
        raise AssertionError("SECRET_KEY_RE not found in app.js")
    return re.compile(match.group(1), re.IGNORECASE)


class AnnotationsStoreTests(unittest.TestCase):
    def test_upsert_creates_updates_and_increments_revision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec1, created1 = upsert_annotation(
                tmp,
                {
                    "target_kind": "experiment_run",
                    "experiment_id": "exp-1",
                    "task_id": "refund-01",
                    "trace_id": "exp-1-refund-01-v2-t0",
                    "agent_version": "v2",
                    "first_bad_event_id": "ev-5",
                    "first_bad_event_seq": 5,
                    "first_bad_event_type": "tool.call",
                    "category": "unit_mismatch",
                    "open_code": "Converted 12000 cents as 12000 CNY",
                    "severity": "high",
                    "resolved": False,
                },
            )
            self.assertTrue(created1)
            self.assertEqual(rec1["revision"], 1)
            self.assertEqual(rec1["target_key"], "exp:exp-1:exp-1-refund-01-v2-t0")

            rec2, created2 = upsert_annotation(
                tmp,
                {
                    "target_kind": "experiment_run",
                    "experiment_id": "exp-1",
                    "task_id": "refund-01",
                    "trace_id": "exp-1-refund-01-v2-t0",
                    "agent_version": "v2",
                    "category": "单位错误",
                    "open_code": "Fixed prompt unit conversion hint",
                    "severity": "medium",
                    "resolved": True,
                },
            )
            self.assertFalse(created2)
            self.assertEqual(rec2["revision"], 2)
            self.assertEqual(rec2["annotation_id"], rec1["annotation_id"])
            self.assertEqual(rec2["created_at"], rec1["created_at"])
            self.assertEqual(rec2["category"], "单位错误")
            self.assertTrue(rec2["resolved"])

            active = list_active_annotations(tmp)
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0]["revision"], 2)

            raw_lines = (Path(tmp) / ANNOTATIONS_FILENAME).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), 2)

    def test_delete_tombstone_and_recreate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec1, _ = upsert_annotation(
                tmp,
                {
                    "target_kind": "standalone_trace",
                    "trace_path": "imports/demo-session.json",
                    "task_id": "demo-session",
                    "category": "tool_args",
                    "open_code": "Missing idempotency key",
                },
            )
            self.assertIsNone(delete_annotation(tmp, target_key="trace:does-not-exist.json"))

            tomb = delete_annotation(tmp, annotation_id=rec1["annotation_id"])
            self.assertIsNotNone(tomb)
            assert tomb is not None
            self.assertEqual(tomb["action"], "delete")
            self.assertEqual(tomb["revision"], 2)
            self.assertEqual(list_active_annotations(tmp), [])

            history = export_annotations_jsonl(tmp, active_only=False).splitlines()
            self.assertEqual(len(history), 2)
            self.assertEqual(export_annotations_jsonl(tmp, active_only=True), "")

            rec2, created2 = upsert_annotation(
                tmp,
                {
                    "target_kind": "standalone_trace",
                    "trace_path": "imports/demo-session.json",
                    "category": "tool_args",
                    "open_code": "Re-annotated after reviewing replay",
                },
            )
            self.assertTrue(created2)
            self.assertEqual(rec2["revision"], 3)
            self.assertNotEqual(rec2["annotation_id"], rec1["annotation_id"])

    def test_redacts_secrets_and_pii_before_persisting(self) -> None:
        secret_key = "sk-test1234567890abcdef"
        with tempfile.TemporaryDirectory() as tmp:
            rec, _ = upsert_annotation(
                tmp,
                {
                    "target_kind": "standalone_trace",
                    "trace_path": "imports/redact.json",
                    "category": "policy_violation",
                    "open_code": (
                        f"Leaked {secret_key}, Bearer mysecrettoken99, "
                        "alice@example.com, 13800138000, 110101199001011234"
                    ),
                },
            )
            disk_text = (Path(tmp) / ANNOTATIONS_FILENAME).read_text(encoding="utf-8")
            for text in (rec["open_code"], disk_text):
                self.assertNotIn(secret_key, text)
                self.assertNotIn("mysecrettoken99", text)
                self.assertNotIn("alice@example.com", text)
                self.assertNotIn("13800138000", text)
                self.assertNotIn("110101199001011234", text)
                self.assertIn("[REDACTED]", text)
                self.assertIn("[REDACTED_EMAIL]", text)
                self.assertIn("[REDACTED_PHONE]", text)
                self.assertIn("[REDACTED_ID_CARD]", text)

    def test_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_payloads: list[dict[str, Any]] = [
                {"target_kind": "invalid", "category": "other", "open_code": "x"},
                {"target_kind": "experiment_run", "experiment_id": "exp-1", "category": "other", "open_code": "x"},
                {"target_kind": "experiment_run", "experiment_id": "../bad", "trace_id": "t1", "category": "other", "open_code": "x"},
                {"target_kind": "standalone_trace", "trace_path": "../escape.json", "category": "other", "open_code": "x"},
                {"target_kind": "standalone_trace", "trace_path": "/abs.json", "category": "other", "open_code": "x"},
                {"target_kind": "standalone_trace", "trace_path": "C:/win.json", "category": "other", "open_code": "x"},
                {"target_kind": "standalone_trace", "trace_path": "a.json", "category": "bad category", "open_code": "x"},
                {"target_kind": "standalone_trace", "trace_path": "a.json", "category": "other", "open_code": "   "},
                {"target_kind": "standalone_trace", "trace_path": "a.json", "category": "other", "open_code": "x", "severity": "critical"},
                {"target_kind": "standalone_trace", "trace_path": "a.json", "category": "other", "open_code": "x", "resolved": "yes"},
                {"target_kind": "standalone_trace", "trace_path": "a.json", "category": "other", "open_code": "x", "first_bad_event_seq": -1},
                {"target_kind": "standalone_trace", "trace_path": "a.json", "category": "other", "open_code": "x", "first_bad_event_seq": True},
            ]
            for payload in bad_payloads:
                with self.subTest(payload=payload):
                    with self.assertRaises(ValueError):
                        upsert_annotation(tmp, payload)

    def test_mixed_sources_filters_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            upsert_annotation(
                tmp,
                {
                    "target_kind": "experiment_run",
                    "experiment_id": "exp-a",
                    "task_id": "task-1",
                    "trace_id": "tr-1",
                    "category": "unit_mismatch",
                    "open_code": "note 1",
                    "severity": "high",
                    "resolved": False,
                },
            )
            upsert_annotation(
                tmp,
                {
                    "target_kind": "experiment_run",
                    "experiment_id": "exp-a",
                    "task_id": "task-1",
                    "trace_id": "tr-2",
                    "category": "unit_mismatch",
                    "open_code": "note 2",
                    "severity": "medium",
                    "resolved": True,
                },
            )
            upsert_annotation(
                tmp,
                {
                    "target_kind": "standalone_trace",
                    "trace_path": "imports/codex-01.json",
                    "task_id": "task-2",
                    "category": "tool_routing",
                    "open_code": "note 3",
                    "severity": "low",
                    "resolved": False,
                },
            )
            all_items = list_active_annotations(tmp)
            self.assertEqual(len(all_items), 3)
            self.assertEqual(len(list_active_annotations(tmp, target_kind="standalone_trace")), 1)
            self.assertEqual(len(list_active_annotations(tmp, experiment_id="exp-a", category="unit_mismatch")), 2)
            self.assertEqual(len(list_active_annotations(tmp, task_id="task-2")), 1)

            summary = summarize_annotations(all_items)
            self.assertEqual(summary["total_count"], 3)
            self.assertEqual(summary["unresolved_count"], 2)
            self.assertEqual(summary["resolved_count"], 1)
            self.assertEqual(summary["category_count"], 2)
            self.assertEqual(summary["categories"][0]["category"], "unit_mismatch")
            self.assertEqual(summary["categories"][0]["count"], 2)
            self.assertAlmostEqual(summary["categories"][0]["ratio"], 0.6667, places=4)
            self.assertEqual(summary["by_target_kind"], {"experiment_run": 2, "standalone_trace": 1})
            self.assertEqual(summary["by_severity"], {"high": 1, "medium": 1, "low": 1})
            self.assertEqual(summary["by_task"][0], {"task_id": "task-1", "count": 2})

            secret_key_re = _extract_js_secret_key_re()
            for rec in all_items:
                for key in rec:
                    self.assertIsNone(secret_key_re.search(key), f"Annotation key {key!r} matches app.js SECRET_KEY_RE")

    def test_concurrent_appends_are_thread_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            errors: list[Exception] = []

            def _worker(idx: int) -> None:
                try:
                    upsert_annotation(
                        tmp,
                        {
                            "target_kind": "standalone_trace",
                            "trace_path": f"imports/concurrent-{idx}.json",
                            "category": "infra_noise",
                            "open_code": f"concurrent note {idx}",
                        },
                    )
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            active = list_active_annotations(tmp)
            self.assertEqual(len(active), 8)
            revs = sorted(item["revision"] for item in active)
            self.assertEqual(revs, list(range(1, 9)))

    def test_multiprocess_same_target_upserts_serialize_revisions(self) -> None:
        import subprocess

        worker_code = (
            "import sys; "
            f"sys.path.insert(0, {str(_SRC_DIR)!r}); "
            "from trace_attribution.annotations import upsert_annotation; "
            "data_dir, idx = sys.argv[1], sys.argv[2]; "
            "upsert_annotation(data_dir, {"
            "'target_kind': 'standalone_trace', "
            "'trace_path': 'imports/shared.json', "
            "'category': 'tool_args', "
            "'open_code': f'proc note {idx}'})"
        )
        with tempfile.TemporaryDirectory() as tmp:
            procs = [
                subprocess.Popen([sys.executable, "-c", worker_code, tmp, str(i)])
                for i in range(8)
            ]
            for proc in procs:
                self.assertEqual(proc.wait(timeout=20), 0)

            raw_lines = [
                json.loads(line)
                for line in (Path(tmp) / ANNOTATIONS_FILENAME).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(raw_lines), 8)
            self.assertEqual([r["revision"] for r in raw_lines], list(range(1, 9)))
            self.assertEqual(len({r["annotation_id"] for r in raw_lines}), 1)


class AnnotationsHTTPTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.server = create_server(self.data_dir, host="127.0.0.1", port=0)
        self.host, self.port = self.server.server_address[:2]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)
        self._tmp.cleanup()

    def _req(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            hdrs = dict(headers or {})
            if body is not None and "Content-Length" not in hdrs:
                hdrs["Content-Length"] = str(len(body))
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, raw
        finally:
            conn.close()

    def _post_json(
        self,
        path: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        headers = {"Content-Type": "application/json", "Origin": f"http://{self.host}:{self.port}"}
        if extra_headers:
            headers.update(extra_headers)
        status, resp_headers, raw = self._req(
            "POST",
            path,
            body=json.dumps(payload).encode("utf-8"),
            headers=headers,
        )
        return status, resp_headers, json.loads(raw.decode("utf-8"))

    def test_http_annotations_crud_filter_export_and_guards(self) -> None:
        status, _, raw = self._req("GET", "/api/annotations")
        self.assertEqual(status, 200)
        initial = json.loads(raw.decode("utf-8"))
        self.assertEqual(initial["annotations"], [])
        self.assertEqual(initial["summary"]["total_count"], 0)

        exp_payload = {
            "target_kind": "experiment_run",
            "experiment_id": "exp-web",
            "task_id": "t1",
            "trace_id": "exp-web-t1-v2-t0",
            "category": "unit_mismatch",
            "open_code": "Sent 12000 instead of 120.00",
            "severity": "high",
        }
        status, _, created = self._post_json("/api/annotations", exp_payload)
        self.assertEqual(status, 201)
        self.assertTrue(created["created"])
        self.assertEqual(created["annotation"]["revision"], 1)

        exp_payload["open_code"] = "Updated with sk-abc1234567890"
        status, _, updated = self._post_json("/api/annotations", exp_payload)
        self.assertEqual(status, 200)
        self.assertFalse(updated["created"])
        self.assertEqual(updated["annotation"]["revision"], 2)
        self.assertNotIn("sk-abc1234567890", updated["annotation"]["open_code"])

        status, _, standalone = self._post_json(
            "/api/annotations",
            {
                "target_kind": "standalone_trace",
                "trace_path": "imports/codex-demo.json",
                "category": "tool_routing",
                "open_code": "Picked wrong tool",
                "severity": "low",
            },
        )
        self.assertEqual(status, 201)
        self.assertEqual(standalone["summary"]["by_target_kind"], {"experiment_run": 1, "standalone_trace": 1})

        status, _, raw = self._req("GET", "/api/annotations?target_kind=standalone_trace&category=tool_routing")
        self.assertEqual(status, 200)
        filtered = json.loads(raw.decode("utf-8"))
        self.assertEqual(len(filtered["annotations"]), 1)
        self.assertEqual(filtered["summary"]["total_count"], 2)

        status, resp_headers, raw = self._req("GET", "/api/annotations/export")
        self.assertEqual(status, 200)
        self.assertIn("application/x-ndjson", resp_headers.get("content-type", ""))
        self.assertIn('filename="annotations.jsonl"', resp_headers.get("content-disposition", ""))
        exported_lines = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        self.assertEqual(len(exported_lines), 2)

        # Cross-origin POST rejected
        status, _, err = self._post_json(
            "/api/annotations",
            exp_payload,
            extra_headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(status, 403)
        self.assertIn("error", err)

        # Wrong Content-Type rejected
        status, _, _ = self._req(
            "POST",
            "/api/annotations",
            body=b"{}",
            headers={"Content-Type": "text/plain", "Origin": f"http://{self.host}:{self.port}"},
        )
        self.assertEqual(status, 415)

        # HTTP DELETE method rejected (uses POST /api/annotations/delete)
        status, _, _ = self._req("DELETE", "/api/annotations")
        self.assertEqual(status, 405)

        # Delete missing -> 404, existing -> 200
        status, _, _ = self._post_json("/api/annotations/delete", {"target_key": "trace:missing.json"})
        self.assertEqual(status, 404)

        status, _, deleted = self._post_json(
            "/api/annotations/delete",
            {"target_key": "trace:imports/codex-demo.json"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(deleted["deleted"]["action"], "delete")
        self.assertEqual(deleted["summary"]["total_count"], 1)


if __name__ == "__main__":
    unittest.main()
