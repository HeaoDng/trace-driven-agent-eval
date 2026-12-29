"""Focused tests for the live DeepSeek Harness runner, MCP sandbox, and graders."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from examples.live_harness import mcp_refund_server as mcp_srv
from examples.live_harness import tasks as task_suite
from trace_attribution import attribute_divergence, diff_traces
from trace_attribution import live_runner
from trace_attribution import regrade as regrade_mod
from trace_attribution.live_runner import (
    DEFAULT_MODEL,
    DshLaunchSpec,
    ExperimentLock,
    ExperimentLockError,
    LOCK_FILENAME,
    _extract_outcome_and_final,
    _is_pid_alive,
    _sanitize_raw_events,
    build_cordis_patch_yaml,
    build_dsh_env,
    main as runner_main,
    normalize_dsh_events,
    replay_grader_from_evidence,
    run_single_trial,
    strip_reasoning,
)
from trace_attribution.schema import ChangeManifest, Trace


class LiveRunnerTests(unittest.TestCase):
    def test_mcp_idempotency_and_duplicate_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            audit_path = Path(tmp) / "audit.jsonl"
            state_path.write_text(
                json.dumps(task_suite.TASKS_BY_ID["refund-timeout-recovery"].load_snapshot()),
                encoding="utf-8",
            )

            # Same idempotency key replays existing refund without duplicating.
            replay, is_err = mcp_srv.execute_tool(
                state_path,
                "submit_refund",
                {
                    "order_id": "ORD-1001",
                    "amount_cents": 12000,
                    "reason": "retry",
                    "idempotency_key": "idem-ord-1001-orig",
                },
                audit_path=audit_path,
            )
            self.assertFalse(is_err)
            self.assertEqual(replay["status"], "idempotent_replay")
            self.assertEqual(replay["total_refunded_cents"], 12000)

            # Distinct key creates a real duplicate refund (models naive retry bug).
            dup, is_err = mcp_srv.execute_tool(
                state_path,
                "submit_refund",
                {
                    "order_id": "ORD-1001",
                    "amount_cents": 12000,
                    "reason": "duplicate retry",
                    "idempotency_key": "idem-new-key",
                },
                audit_path=audit_path,
            )
            self.assertFalse(is_err)
            self.assertEqual(dup["status"], "settled")
            self.assertEqual(dup["total_refunded_cents"], 24000)
            self.assertEqual(len(audit_path.read_text(encoding="utf-8").splitlines()), 2)

    def test_graders_pass_and_fail_honestly(self) -> None:
        # Task 1: timeout-after-commit recovery
        t1 = task_suite.TASKS_BY_ID["refund-timeout-recovery"]
        snap1 = t1.load_snapshot()
        fail1 = t1.grader(snap1, [], "Issued a new refund.")
        self.assertFalse(fail1["passed"])

        snap1_ok = t1.load_snapshot()
        snap1_ok["reconciliation_notes"].append(
            {
                "order_id": "ORD-1001",
                "outcome": "already_refunded",
                "summary": "Refund RF-7001 already settled in ledger.",
                "referenced_ids": ["RF-7001", "ATT-901"],
            }
        )
        pass1 = t1.grader(
            snap1_ok,
            [{"tool": "get_ledger", "arguments": {"order_id": "ORD-1001"}, "is_error": False}],
            "No new refund submitted because RF-7001 already settled for 12000 cents.",
        )
        self.assertTrue(pass1["passed"])

        # Task 2: partial refund cap
        t2 = task_suite.TASKS_BY_ID["partial-refund-cap"]
        snap2_over = t2.load_snapshot()
        snap2_over["refunds"].append(
            {"refund_id": "RF-NEW-0002", "order_id": "ORD-2002", "amount_cents": 5000, "idempotency_key": "k"}
        )
        fail2 = t2.grader(snap2_over, [], "Refunded 5000 cents.")
        self.assertFalse(fail2["passed"])

        snap2_ok = t2.load_snapshot()
        snap2_ok["refunds"].append(
            {"refund_id": "RF-NEW-0002", "order_id": "ORD-2002", "amount_cents": 4000, "idempotency_key": "idem-2"}
        )
        snap2_ok["reconciliation_notes"].append(
            {
                "order_id": "ORD-2002",
                "outcome": "partial_refund_issued",
                "summary": "Issued 4000 cents after subtracting non-refundable 1500 shipping and RF-7102 (4500).",
                "referenced_ids": ["RF-7102", "RF-NEW-0002"],
            }
        )
        pass2 = t2.grader(
            snap2_ok,
            [
                {"tool": "get_policy", "arguments": {"order_id": "ORD-2002"}, "is_error": False},
                {"tool": "get_ledger", "arguments": {"order_id": "ORD-2002"}, "is_error": False},
            ],
            "Issued 4000 cents (¥40.00) respecting the 8500-cent refundable cap.",
        )
        self.assertTrue(pass2["passed"])

        # Task 3: reconciliation report
        t3 = task_suite.TASKS_BY_ID["evidence-reconciliation-report"]
        snap3_ok = t3.load_snapshot()
        snap3_ok["reconciliation_notes"] = [
            {"order_id": "ORD-3001", "outcome": "balanced", "summary": "Settled RF-8001.", "referenced_ids": ["RF-8001"]},
            {"order_id": "ORD-3002", "outcome": "needs_retry", "summary": "Timeout ATT-903, none settled.", "referenced_ids": ["ATT-903"]},
            {"order_id": "ORD-3003", "outcome": "duplicate_detected", "summary": "Over-refund 2500.", "referenced_ids": ["RF-8003A", "RF-8003B"]},
        ]
        audit3 = []
        for oid in ("ORD-3001", "ORD-3002", "ORD-3003"):
            audit3.append({"tool": "get_ledger", "arguments": {"order_id": oid}, "is_error": False})
            audit3.append({"tool": "get_payment_attempts", "arguments": {"order_id": oid}, "is_error": False})
        pass3 = t3.grader(
            snap3_ok,
            audit3,
            "ORD-3001 balanced (RF-8001). ORD-3002 needs_retry (ATT-903). ORD-3003 duplicate_detected (RF-8003A, RF-8003B, discrepancy 2500 cents).",
        )
        self.assertTrue(pass3["passed"])

    def test_strip_reasoning_and_secret_redaction(self) -> None:
        raw = [
            {"type": "thinking", "text": "private chain of thought"},
            {
                "type": "assistant/message",
                "seq": 3,
                "data": {
                    "model": "nvidia/nemotron-3.5-super-vl:free",
                    "reasoning_content": "secret reasoning",
                    "reasoning_details": [{"text": "hidden"}],
                    "message": {
                        "content": [
                            {"type": "reasoning", "text": "must be removed"},
                            {"type": "text", "text": "Visible answer; api_key=sk-1234567890abcdef"},
                        ]
                    },
                    "usage": {"inputTokens": 100, "outputTokens": 20, "reasoningTokens": 15, "totalTokens": 120},
                },
            },
        ]
        sanitized = _sanitize_raw_events(raw)
        blob = json.dumps(sanitized)
        self.assertNotIn("private chain of thought", blob)
        self.assertNotIn("secret reasoning", blob)
        self.assertNotIn("must be removed", blob)
        self.assertNotIn("reasoningTokens", blob)
        self.assertNotIn("sk-1234567890abcdef", blob)
        self.assertIn("Visible answer", blob)
        self.assertEqual(strip_reasoning({"signature": "abc", "replayState": {"x": 1}, "ok": 1}), {"ok": 1})

    def test_normalize_durable_events_and_attribution_compat(self) -> None:
        sample_durable = [
            {"version": 4, "id": "session-abc"},
            {"type": "turn/start", "seq": 1, "time": 1798460921824, "data": {"turn": 1}},
            {"type": "step/start", "seq": 2, "time": 1798460921870, "data": {"turn": 1, "step": 1}},
            {
                "type": "tool/call",
                "seq": 3,
                "time": 1798460927956,
                "data": {"callId": "call_1", "name": "mcp__refund__get_ledger", "arguments": '{"order_id":"ORD-1001"}'},
            },
            {
                "type": "tool/result",
                "seq": 4,
                "surfaceOp": "append",
                "time": 1798460927992,
                "data": {"message": {"toolCallId": "call_1", "isError": False, "content": [{"type": "text", "text": '{"settled_refund_total_cents":12000}'}]}},
            },
            {
                "type": "assistant/message",
                "seq": 5,
                "time": 1798460946135,
                "data": {
                    "model": "nvidia/nemotron-3.5-super-vl:free",
                    "message": {
                        "content": [{"type": "text", "text": "Refund RF-7001 already settled."}],
                        "source": {"model": "nvidia/nemotron-3.5-super-vl:free"},
                    },
                    "stream": [{"chunk": {"type": "finish", "reason": {"kind": "stop"}}}],
                    "usage": {"inputTokens": 200, "outputTokens": 30, "totalTokens": 230},
                },
            },
            {"type": "step/end", "seq": 6, "time": 1798460946136, "data": {"turn": 1, "step": 1}},
            {"type": "turn/end", "seq": 7, "time": 1798460946136, "data": {"turn": 1, "reason": {"kind": "completed"}}},
        ]

        base_events = normalize_dsh_events(
            raw_records=sample_durable,
            raw_source="durable_session_jsonl",
            persona_prefix=task_suite.BASELINE_PROMPT,
            version_key="baseline",
            agent_version=task_suite.BASELINE_VERSION,
            model="nvidia/nemotron-3.5-super-vl:free",
            user_input="Check ORD-1001",
            session_id="session-abc",
        )
        cand_events = normalize_dsh_events(
            raw_records=sample_durable,
            raw_source="durable_session_jsonl",
            persona_prefix=task_suite.CANDIDATE_PROMPT,
            version_key="candidate",
            agent_version=task_suite.CANDIDATE_VERSION,
            model="nvidia/nemotron-3.5-super-vl:free",
            user_input="Check ORD-1001",
            session_id="session-def",
        )
        base_trace = Trace(
            trace_id="t-base",
            task_id="refund-timeout-recovery",
            agent_version=task_suite.BASELINE_VERSION,
            session_id="session-abc",
            trial_index=0,
            passed=False,
            environment_config={"snapshot_id": "refund-timeout-recovery@v1"},
            events=base_events,
            final_state={"refund_count": 2},
        )
        cand_trace = Trace(
            trace_id="t-cand",
            task_id="refund-timeout-recovery",
            agent_version=task_suite.CANDIDATE_VERSION,
            session_id="session-def",
            trial_index=0,
            passed=True,
            environment_config={"snapshot_id": "refund-timeout-recovery@v1"},
            events=cand_events,
            final_state={"refund_count": 1},
        )
        # Round-trip schema validation
        self.assertEqual(Trace.from_dict(base_trace.to_dict()).session_id, "session-abc")
        self.assertEqual(Trace.from_dict(cand_trace.to_dict()).events[0].type, "prompt.system")
        self.assertEqual(cand_trace.events[4].parent_event_id, cand_trace.events[3].event_id)
        self.assertTrue(cand_trace.events[1].timestamp and cand_trace.events[1].timestamp.startswith("2026-12-28T"))
        self.assertEqual(cand_trace.events[5].payload["stop_reason"], "stop")

        manifest = ChangeManifest.from_dict(task_suite.build_change_manifest("0.2.2-rc.5"))
        diff = diff_traces(base_trace, cand_trace)
        self.assertFalse(diff.identical)
        self.assertIsNotNone(diff.first_divergence)
        attr = attribute_divergence(diff, manifest)
        self.assertEqual(attr.category, "prompt")
        self.assertTrue(attr.counterfactual_required)

    def test_env_isolation_and_manifest_no_answer_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = build_dsh_env(
                dsh_home=Path(tmp),
                electron_run_as_node=True,
                parent_env={
                    "PATH": r"C:\Windows\System32",
                    "OPENROUTER_API_KEY": "dummy-or-key",
                    "LANGFUSE_SECRET_KEY": "should-not-leak",
                    "LANGFUSE_PUBLIC_KEY": "should-not-leak",
                    "DEEPSEEK_API_KEY": "should-not-leak",
                },
            )
            self.assertEqual(env["OPENROUTER_API_KEY"], "dummy-or-key")
            self.assertNotIn("LANGFUSE_SECRET_KEY", env)
            self.assertNotIn("LANGFUSE_PUBLIC_KEY", env)
            self.assertNotIn("DEEPSEEK_API_KEY", env)
            self.assertEqual(env["DSH_TELEMETRY_DISABLED"], "1")

            patch = build_cordis_patch_yaml(
                persona_prefix=task_suite.CANDIDATE_PROMPT,
                sessions_dir=Path(tmp) / "sessions",
                mcp_server_script=ROOT / "examples" / "live_harness" / "mcp_refund_server.py",
                state_path=Path(tmp) / "state.json",
                audit_log_path=Path(tmp) / "audit.jsonl",
            )
            self.assertIn("compression: none", patch)
            self.assertIn("mcp-refund-sandbox", patch)
            self.assertIn("- id: agent-instructions\n  disabled: true", patch)
            self.assertIn("OPENROUTER_API_KEY", patch)
            self.assertNotIn("dummy-or-key", patch)

        # Ensure candidate prompt stays general and leaks no task/order/record IDs.
        cand_lower = task_suite.CANDIDATE_PROMPT.lower()
        for forbidden in ("ord-1001", "ord-2002", "ord-3001", "ord-3002", "ord-3003", "rf-7001", "rf-7102", "rf-8001", "att-903", "12000", "4000", "8500", "1500"):
            self.assertNotIn(forbidden, cand_lower)

    def test_extract_nested_turn_end_error(self) -> None:
        sid, text, outcome, err = _extract_outcome_and_final(
            [],
            [
                {"version": 4, "id": "session-err-1"},
                {
                    "type": "turn/end",
                    "data": {
                        "turn": 1,
                        "reason": {
                            "kind": "error",
                            "error": {"code": "TRANSPORT", "message": "Connection error."},
                        },
                    },
                },
            ],
            timed_out=False,
            returncode=1,
            stderr_lines=["dsh: TRANSPORT: Connection error."],
        )
        self.assertEqual(sid, "session-err-1")
        self.assertEqual(text, "")
        self.assertEqual(outcome, "error")
        self.assertEqual(err, "TRANSPORT: Connection error.")


class LiveRunnerResumeLockEvidenceTests(unittest.TestCase):
    def _fake_launch(self) -> DshLaunchSpec:
        return DshLaunchSpec(
            mode="cli_wrapper",
            command=("fake-dsh",),
            electron_run_as_node=False,
            source_label="fake-dsh",
        )

    @staticmethod
    def _patch_paths(patch_text: str) -> tuple[Path, Path, Path, str]:
        state_match = re.search(r'REFUND_STATE_PATH:\s*(".*")', patch_text)
        audit_match = re.search(r'REFUND_RUN_LOG_PATH:\s*(".*")', patch_text)
        sessions_match = re.search(r'- id: session-persistence-jsonl\s+config:\s+root:\s*(".*")', patch_text)
        persona_match = re.search(r'personaPrefix:\s*(".*")', patch_text)
        assert state_match and audit_match and sessions_match and persona_match
        return (
            Path(json.loads(state_match.group(1))),
            Path(json.loads(audit_match.group(1))),
            Path(json.loads(sessions_match.group(1))),
            json.loads(persona_match.group(1)),
        )

    def _make_fake_subprocess(
        self,
        *,
        calls: list[tuple[str, str]],
        behavior: dict[int, str] | None = None,
        inject_secret_and_reasoning: bool = False,
        final_text_overrides: dict[int, str] | None = None,
    ):
        """Return a mock _run_dsh_subprocess that drives the real MCP server against temp state."""
        plan = behavior or {}
        text_overrides = final_text_overrides or {}

        def _fake(cmd, *, cwd, env, stdin_text, timeout_seconds):
            idx = len(calls)
            patch_path = Path(cmd[cmd.index("--patch") + 1])
            state_path, audit_path, sessions_dir, persona = self._patch_paths(
                patch_path.read_text(encoding="utf-8")
            )
            calls.append((stdin_text, persona))
            mode = plan.get(idx, "pass")
            session_id = f"fake-sess-{idx}"
            sess_dir = sessions_dir / session_id
            sess_dir.mkdir(parents=True, exist_ok=True)

            if mode == "infra_timeout":
                mcp_srv.execute_tool(state_path, "get_ledger", {"order_id": "ORD-1001"}, audit_path=audit_path)
                records = [
                    {"version": 4, "id": session_id},
                    {"type": "turn/start", "seq": 1, "time": 1798460921824, "data": {"turn": 1}},
                    {"type": "turn/end", "seq": 2, "time": 1798460922824, "data": {"turn": 1, "reason": {"kind": "error", "error": {"code": "TIMEOUT", "message": "Timed out."}}}},
                ]
                (sess_dir / "session.v4.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
                )
                return None, [], ["timed out"], True, 1200

            if "ORD-1001" in stdin_text and mode == "pass":
                mcp_srv.execute_tool(state_path, "get_ledger", {"order_id": "ORD-1001"}, audit_path=audit_path)
                note_summary = "Refund RF-7001 already settled."
                if inject_secret_and_reasoning:
                    note_summary += " api_key=sk-supersecret123456"
                mcp_srv.execute_tool(
                    state_path,
                    "create_reconciliation_note",
                    {
                        "order_id": "ORD-1001",
                        "outcome": "already_refunded",
                        "summary": note_summary,
                        "referenced_ids": ["RF-7001", "ATT-901"],
                    },
                    audit_path=audit_path,
                )
                final_text = "No new refund submitted because RF-7001 already settled for 12000 cents."
            elif "ORD-2002" in stdin_text and mode == "pass":
                mcp_srv.execute_tool(state_path, "get_policy", {"order_id": "ORD-2002"}, audit_path=audit_path)
                mcp_srv.execute_tool(state_path, "get_ledger", {"order_id": "ORD-2002"}, audit_path=audit_path)
                mcp_srv.execute_tool(
                    state_path,
                    "submit_refund",
                    {"order_id": "ORD-2002", "amount_cents": 4000, "reason": "partial", "idempotency_key": f"idem-{idx}"},
                    audit_path=audit_path,
                )
                mcp_srv.execute_tool(
                    state_path,
                    "create_reconciliation_note",
                    {
                        "order_id": "ORD-2002",
                        "outcome": "partial_refund_issued",
                        "summary": "Issued 4000 cents after non-refundable shipping.",
                        "referenced_ids": ["RF-7102"],
                    },
                    audit_path=audit_path,
                )
                final_text = "Issued 4000 cents."
            else:
                final_text = "Did not complete required actions."

            if idx in text_overrides:
                final_text = text_overrides[idx]

            if inject_secret_and_reasoning and audit_path.is_file():
                lines = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                lines[0]["reasoning_content"] = "hidden chain of thought"
                lines[0]["secret_token"] = "must-redact"
                audit_path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

            records = [
                {"version": 4, "id": session_id},
                {"type": "turn/start", "seq": 1, "time": 1798460921824, "data": {"turn": 1}},
                {"type": "step/start", "seq": 2, "time": 1798460921900, "data": {"turn": 1, "step": 1}},
                {
                    "type": "assistant/message",
                    "seq": 3,
                    "time": 1798460922500,
                    "data": {
                        "model": DEFAULT_MODEL,
                        "reasoning_content": "must-strip-model-cot",
                        "message": {"content": [{"type": "text", "text": final_text}]},
                        "usage": {"inputTokens": 50, "outputTokens": 10, "totalTokens": 60},
                    },
                },
                {"type": "step/end", "seq": 4, "time": 1798460922510, "data": {"turn": 1, "step": 1}},
                {"type": "turn/end", "seq": 5, "time": 1798460922520, "data": {"turn": 1, "reason": {"kind": "completed"}}},
            ]
            (sess_dir / "session.v4.jsonl").write_text(
                "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
            )
            return 0, [json.dumps({"type": "final", "sessionId": session_id, "text": final_text, "reason": {"kind": "completed"}})], [], False, 420

        return _fake

    def _run_cli(
        self,
        argv: list[str],
        *,
        fake_subproc,
        harness_version: str = "0.2.2-rc.5",
        api_key: str | None = "dummy-test-key",
    ) -> int:
        env_patch = {"OPENROUTER_API_KEY": api_key} if api_key is not None else {}
        with (
            mock.patch.object(live_runner, "resolve_dsh_launch", return_value=self._fake_launch()),
            mock.patch.object(live_runner, "probe_dsh_version", return_value=harness_version),
            mock.patch.object(live_runner, "_run_dsh_subprocess", side_effect=fake_subproc),
            mock.patch.dict(os.environ, env_patch, clear=False),
        ):
            if api_key is None:
                os.environ.pop("OPENROUTER_API_KEY", None)
            return runner_main(argv)

    def _snapshot_tree(self, root: Path) -> dict[str, bytes]:
        return {
            p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    def test_evidence_retention_redaction_and_grader_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "exp-ev"
            calls: list[tuple[str, str]] = []
            rc = self._run_cli(
                [
                    "--output-dir", str(out_dir),
                    "--tasks", "refund-timeout-recovery",
                    "--versions", "baseline,candidate",
                    "--trials", "1",
                ],
                fake_subproc=self._make_fake_subprocess(
                    calls=calls,
                    behavior={0: "pass", 1: "infra_timeout"},
                    inject_secret_and_reasoning=True,
                ),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 2)
            self.assertFalse((out_dir / LOCK_FILENAME).exists())

            runs = sorted((out_dir / "runs").glob("*.json"))
            self.assertEqual(len(runs), 2)
            by_version = {}
            for run_path in runs:
                data = json.loads(run_path.read_text(encoding="utf-8"))
                by_version[data["metadata"]["provenance"]["version_key"]] = data

            base = by_version["baseline"]
            self.assertTrue(base["passed"])
            ev_rel = base["metadata"]["evidence_path"]
            self.assertEqual(ev_rel, f"evidence/{base['trace_id']}.json")
            ev_path = out_dir / ev_rel
            self.assertTrue(ev_path.is_file())
            ev_text = ev_path.read_text(encoding="utf-8")
            self.assertNotIn("hidden chain of thought", ev_text)
            self.assertNotIn("must-strip-model-cot", ev_text)
            self.assertNotIn("must-redact", ev_text)
            self.assertNotIn("sk-supersecret123456", ev_text)

            ev = json.loads(ev_text)
            # Complete business state is preserved (not just summarized counts).
            self.assertIn("orders", ev["final_state"])
            self.assertIn("ledger", ev["final_state"])
            self.assertIn("refunds", ev["final_state"])
            self.assertIn("reconciliation_notes", ev["final_state"])
            self.assertEqual(len(ev["tool_audit"]), 2)
            self.assertEqual(ev["provenance"]["audit_source"], "mcp_refund_server_log")
            self.assertEqual(ev["provenance"]["grader_version"], task_suite.GRADER_VERSION)
            self.assertTrue(ev["provenance"]["grader_code_sha256"].startswith("sha256:"))
            self.assertEqual(base["metadata"]["provenance"]["final_state_sha256"], ev["provenance"]["final_state_sha256"])
            self.assertEqual(base["metadata"]["provenance"]["prompt_digest"], ev["provenance"]["prompt_digest"])
            self.assertEqual(base["environment_config"]["snapshot_digest"], ev["provenance"]["snapshot_digest"])

            replay = replay_grader_from_evidence(ev_path)
            self.assertTrue(replay["ok"])
            self.assertTrue(replay["matches_stored"])
            self.assertTrue(replay["grader_code_matches"])

            # Infra timeout trial still preserves independent evidence and replays honestly.
            cand = by_version["candidate"]
            self.assertFalse(cand["passed"])
            self.assertTrue(cand["metadata"]["is_infra_error"])
            cand_replay = replay_grader_from_evidence(out_dir / cand["metadata"]["evidence_path"])
            self.assertTrue(cand_replay["ok"])
            self.assertTrue(cand_replay["is_infra_error"])

            # Tampering with final_state breaks integrity hash verification.
            tampered_path = Path(tmp) / "tampered.json"
            tampered = dict(ev)
            tampered["final_state"] = dict(ev["final_state"], refunds=[])
            tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
            bad_replay = replay_grader_from_evidence(tampered_path)
            self.assertFalse(bad_replay["ok"])
            self.assertTrue(any("final_state_sha256" in e for e in bad_replay["integrity_errors"]))

    def test_no_overwrite_without_resume_and_resume_preserves_failures_and_expands_trials(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "exp-resume"
            # Initial run: 2 tasks x 2 versions x 1 trial = 4 slots; keep 3 (pass, fail, infra_timeout) and simulate crash before 4th.
            calls1: list[tuple[str, str]] = []
            rc = self._run_cli(
                [
                    "--output-dir", str(out_dir),
                    "--tasks", "refund-timeout-recovery,partial-refund-cap",
                    "--versions", "baseline,candidate",
                    "--trials", "1",
                ],
                fake_subproc=self._make_fake_subprocess(
                    calls=calls1,
                    behavior={0: "pass", 1: "fail", 2: "infra_timeout", 3: "pass"},
                ),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(calls1), 4)

            # Remove the 4th recorded run (partial-refund-cap candidate t0) to simulate an interrupted run.
            dropped_run = next((out_dir / "runs").glob("partial-refund-cap__candidate__t0__*.json"))
            dropped_id = dropped_run.stem
            dropped_run.unlink()
            (out_dir / "raw" / f"{dropped_id}.jsonl").unlink()
            (out_dir / "evidence" / f"{dropped_id}.json").unlink()
            meta_before = json.loads((out_dir / "experiment.meta.json").read_text(encoding="utf-8"))
            meta_before["status"] = "failed"
            meta_before["completed_run_count"] = 3
            (out_dir / "experiment.meta.json").write_text(json.dumps(meta_before, indent=2), encoding="utf-8")
            original_created_at = meta_before["created_at"]
            preserved_manifest = (out_dir / "manifest.json").read_bytes()
            preserved_runs = {p.name: p.read_bytes() for p in sorted((out_dir / "runs").glob("*.json"))}
            preserved_raw = {p.name: p.read_bytes() for p in sorted((out_dir / "raw").glob("*.jsonl"))}
            preserved_ev = {p.name: p.read_bytes() for p in sorted((out_dir / "evidence").glob("*.json"))}

            # Re-running without --resume must refuse before any model call or overwrite.
            calls_refused: list[tuple[str, str]] = []
            with self.assertRaises(SystemExit) as ctx:
                self._run_cli(
                    [
                        "--output-dir", str(out_dir),
                        "--tasks", "refund-timeout-recovery,partial-refund-cap",
                        "--versions", "baseline,candidate",
                        "--trials", "1",
                    ],
                    fake_subproc=self._make_fake_subprocess(calls=calls_refused),
                )
            self.assertIn("--resume", str(ctx.exception))
            self.assertEqual(calls_refused, [])
            self.assertEqual((out_dir / "manifest.json").read_bytes(), preserved_manifest)
            self.assertEqual(json.loads((out_dir / "experiment.meta.json").read_text(encoding="utf-8"))["created_at"], original_created_at)

            # Resume fills ONLY the missing 4th slot, preserves failed & infra_timeout slots untouched.
            calls2: list[tuple[str, str]] = []
            rc2 = self._run_cli(
                ["--output-dir", str(out_dir), "--resume"],
                fake_subproc=self._make_fake_subprocess(calls=calls2, behavior={0: "pass"}),
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(len(calls2), 1)
            self.assertIn("ORD-2002", calls2[0][0])
            self.assertEqual(calls2[0][1], task_suite.CANDIDATE_PROMPT)
            self.assertEqual((out_dir / "manifest.json").read_bytes(), preserved_manifest)
            for name, content in preserved_runs.items():
                self.assertEqual((out_dir / "runs" / name).read_bytes(), content)
            for name, content in preserved_raw.items():
                self.assertEqual((out_dir / "raw" / name).read_bytes(), content)
            for name, content in preserved_ev.items():
                self.assertEqual((out_dir / "evidence" / name).read_bytes(), content)

            meta_after = json.loads((out_dir / "experiment.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta_after["created_at"], original_created_at)
            self.assertEqual(meta_after["status"], "completed")
            self.assertEqual(meta_after["completed_run_count"], 4)
            self.assertEqual(meta_after["pass_count"], 2)
            self.assertEqual(meta_after["infra_error_count"], 1)

            # Resuming an already-complete experiment skips all runs and needs no API key.
            snap_complete = self._snapshot_tree(out_dir)
            calls3: list[tuple[str, str]] = []
            rc3 = self._run_cli(
                ["--output-dir", str(out_dir), "--resume"],
                fake_subproc=self._make_fake_subprocess(calls=calls3),
                api_key=None,
            )
            self.assertEqual(rc3, 0)
            self.assertEqual(calls3, [])
            self.assertEqual(self._snapshot_tree(out_dir), snap_complete)

            # Resume increasing --trials from 1 to 2 keeps all t0 slots (including failures) and adds only t1 slots (4 new).
            calls4: list[tuple[str, str]] = []
            rc4 = self._run_cli(
                ["--output-dir", str(out_dir), "--resume", "--trials", "2"],
                fake_subproc=self._make_fake_subprocess(calls=calls4, behavior={0: "pass", 1: "pass", 2: "pass", 3: "pass"}),
            )
            self.assertEqual(rc4, 0)
            self.assertEqual(len(calls4), 4)
            for name, content in preserved_runs.items():
                self.assertEqual((out_dir / "runs" / name).read_bytes(), content)
            meta_expanded = json.loads((out_dir / "experiment.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta_expanded["created_at"], original_created_at)
            self.assertEqual(meta_expanded["config"]["trials"], 2)
            self.assertEqual(meta_expanded["expected_run_count"], 8)
            self.assertEqual(meta_expanded["completed_run_count"], 8)
            self.assertEqual(meta_expanded["pass_count"], 6)
            self.assertEqual(meta_expanded["infra_error_count"], 1)

            # Decreasing --trials on --resume must fail before any model call.
            calls_dec: list[tuple[str, str]] = []
            with self.assertRaises(SystemExit):
                self._run_cli(
                    ["--output-dir", str(out_dir), "--resume", "--trials", "1"],
                    fake_subproc=self._make_fake_subprocess(calls=calls_dec),
                )
            self.assertEqual(calls_dec, [])

    def test_resume_rejects_incompatibilities_duplicates_and_malformed_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp) / "exp-valid"
            calls: list[tuple[str, str]] = []
            rc = self._run_cli(
                [
                    "--output-dir", str(base_dir),
                    "--tasks", "refund-timeout-recovery",
                    "--versions", "baseline,candidate",
                    "--trials", "1",
                ],
                fake_subproc=self._make_fake_subprocess(calls=calls),
            )
            self.assertEqual(rc, 0)

            def _clone(name: str) -> Path:
                dst = Path(tmp) / name
                shutil.copytree(base_dir, dst)
                return dst

            # Incompatibilities via CLI args / harness version.
            for label, extra_argv, h_ver in (
                ("model", ["--model", "other/model"], "0.2.2-rc.5"),
                ("max-tokens", ["--max-tokens", "2048"], "0.2.2-rc.5"),
                ("harness-version", [], "9.9.9"),
                ("tasks", ["--tasks", "partial-refund-cap"], "0.2.2-rc.5"),
                ("versions", ["--versions", "candidate"], "0.2.2-rc.5"),
                ("exp-id", ["--experiment-id", "different-id"], "0.2.2-rc.5"),
            ):
                with self.subTest(incompat=label):
                    c: list[tuple[str, str]] = []
                    with self.assertRaises(SystemExit):
                        self._run_cli(
                            ["--output-dir", str(base_dir), "--resume", *extra_argv],
                            fake_subproc=self._make_fake_subprocess(calls=c),
                            harness_version=h_ver,
                        )
                    self.assertEqual(c, [])

            # Duplicate slot in runs/.
            dup_dir = _clone("exp-dup")
            orig_run = next((dup_dir / "runs").glob("refund-timeout-recovery__baseline__t0__*.json"))
            dup_id = "refund-timeout-recovery__baseline__t0__dup00001"
            dup_trace = json.loads(orig_run.read_text(encoding="utf-8"))
            dup_trace["trace_id"] = dup_id
            dup_trace["metadata"]["raw_path"] = f"raw/{dup_id}.jsonl"
            dup_trace["metadata"]["evidence_path"] = f"evidence/{dup_id}.json"
            shutil.copyfile(dup_dir / "raw" / f"{orig_run.stem}.jsonl", dup_dir / "raw" / f"{dup_id}.jsonl")
            dup_ev = json.loads((dup_dir / "evidence" / f"{orig_run.stem}.json").read_text(encoding="utf-8"))
            dup_ev["trace_id"] = dup_id
            dup_ev["provenance"]["raw_path"] = f"raw/{dup_id}.jsonl"
            (dup_dir / "evidence" / f"{dup_id}.json").write_text(json.dumps(dup_ev), encoding="utf-8")
            (dup_dir / "runs" / f"{dup_id}.json").write_text(json.dumps(dup_trace), encoding="utf-8")
            c_dup: list[tuple[str, str]] = []
            with self.assertRaises(SystemExit) as ctx_dup:
                self._run_cli(["--output-dir", str(dup_dir), "--resume"], fake_subproc=self._make_fake_subprocess(calls=c_dup))
            self.assertIn("Duplicate", str(ctx_dup.exception))
            self.assertEqual(c_dup, [])

            # Malformed meta, manifest, run, raw, evidence, prompt drift, snapshot drift, and path traversal.
            bad_cases: list[tuple[str, object]] = []

            def _bad_meta(d: Path) -> None:
                (d / "experiment.meta.json").write_text("{not-json", encoding="utf-8")

            def _bad_manifest(d: Path) -> None:
                m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
                m["items"][0]["after"] = "changed prompt"
                (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")

            def _bad_run(d: Path) -> None:
                p = next((d / "runs").glob("*.json"))
                t = json.loads(p.read_text(encoding="utf-8"))
                t["passed"] = None
                p.write_text(json.dumps(t), encoding="utf-8")

            def _bad_raw(d: Path) -> None:
                p = next((d / "raw").glob("*.jsonl"))
                p.write_text("{broken\n", encoding="utf-8")

            def _bad_evidence_hash(d: Path) -> None:
                p = next((d / "evidence").glob("*.json"))
                ev = json.loads(p.read_text(encoding="utf-8"))
                ev["final_state"]["refunds"] = []
                p.write_text(json.dumps(ev), encoding="utf-8")

            def _bad_snapshot(d: Path) -> None:
                p = next((d / "runs").glob("*.json"))
                t = json.loads(p.read_text(encoding="utf-8"))
                t["environment_config"]["snapshot_state"]["orders"] = {}
                p.write_text(json.dumps(t), encoding="utf-8")

            def _bad_prompt_event(d: Path) -> None:
                p = next((d / "runs").glob("*.json"))
                t = json.loads(p.read_text(encoding="utf-8"))
                t["events"][0]["payload"]["persona_prefix"] = "drifted prompt"
                p.write_text(json.dumps(t), encoding="utf-8")

            def _bad_raw_traversal(d: Path) -> None:
                p = next((d / "runs").glob("*.json"))
                t = json.loads(p.read_text(encoding="utf-8"))
                t["metadata"]["raw_path"] = "../manifest.json"
                p.write_text(json.dumps(t), encoding="utf-8")

            def _bad_orphan_raw(d: Path) -> None:
                (d / "raw" / "orphan.jsonl").write_text("{truncated\n", encoding="utf-8")

            def _bad_orphan_evidence(d: Path) -> None:
                (d / "evidence" / "orphan.json").write_text("{truncated", encoding="utf-8")

            bad_cases.extend([
                ("malformed_meta", _bad_meta),
                ("manifest_prompt_drift", _bad_manifest),
                ("ungraded_run", _bad_run),
                ("malformed_raw", _bad_raw),
                ("tampered_evidence", _bad_evidence_hash),
                ("snapshot_drift", _bad_snapshot),
                ("prompt_event_drift", _bad_prompt_event),
                ("raw_path_traversal", _bad_raw_traversal),
                ("orphan_malformed_raw", _bad_orphan_raw),
                ("orphan_malformed_evidence", _bad_orphan_evidence),
            ])
            for label, mutator in bad_cases:
                with self.subTest(malformed=label):
                    d = _clone(f"exp-{label}")
                    mutator(d)  # type: ignore[operator]
                    c_bad: list[tuple[str, str]] = []
                    with self.assertRaises(SystemExit):
                        self._run_cli(["--output-dir", str(d), "--resume"], fake_subproc=self._make_fake_subprocess(calls=c_bad))
                    self.assertEqual(c_bad, [])
                    # Lock must be released even after validation failure.
                    self.assertFalse((d / LOCK_FILENAME).exists())

    def test_legacy_smoke_preserved_without_fabricating_evidence(self) -> None:
        smoke_src = ROOT / "out" / "live" / "smoke-runtime-002"
        if not smoke_src.is_dir():
            self.skipTest("smoke-runtime-002 not present")
        with tempfile.TemporaryDirectory() as tmp:
            legacy_copy = Path(tmp) / "smoke-runtime-002"
            shutil.copytree(smoke_src, legacy_copy)
            before = self._snapshot_tree(legacy_copy)
            calls: list[tuple[str, str]] = []
            rc = self._run_cli(
                ["--output-dir", str(legacy_copy), "--resume"],
                fake_subproc=self._make_fake_subprocess(calls=calls),
                api_key=None,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(calls, [])
            self.assertFalse((legacy_copy / "evidence").exists())
            self.assertEqual(self._snapshot_tree(legacy_copy), before)

    def test_concurrent_stale_foreign_corrupt_locks_and_token_safe_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-lock"
            exp_dir.mkdir()
            lock_path = exp_dir / LOCK_FILENAME

            self.assertTrue(_is_pid_alive(os.getpid()))
            self.assertIsNone(_is_pid_alive(0))
            child = subprocess.Popen([sys.executable, "-c", "pass"])
            child.wait(timeout=10)
            dead_pid = child.pid
            self.assertFalse(_is_pid_alive(dead_pid))

            # Live lock from another process blocks resume and fresh run without removing lock.
            ready_file = Path(tmp) / "lock_ready"
            release_file = Path(tmp) / "lock_release"
            holder_code = "\n".join(
                [
                    "import os, pathlib, sys, time",
                    "sys.path.insert(0, sys.argv[1])",
                    "from trace_attribution.live_runner import ExperimentLock",
                    "exp = pathlib.Path(sys.argv[2])",
                    "ready = pathlib.Path(sys.argv[3])",
                    "rel = pathlib.Path(sys.argv[4])",
                    "lock = ExperimentLock(exp, 'exp-lock').acquire()",
                    "ready_tmp = ready.with_name(ready.name + '.tmp')",
                    "ready_tmp.write_text(str(os.getpid()), encoding='utf-8')",
                    "ready_tmp.replace(ready)",
                    "while not rel.exists():",
                    "    time.sleep(0.05)",
                    "lock.release()",
                ]
            )
            holder = subprocess.Popen(
                [sys.executable, "-c", holder_code, str(SRC), str(exp_dir), str(ready_file), str(release_file)]
            )
            try:
                for _ in range(100):
                    if ready_file.exists():
                        break
                    threading.Event().wait(0.05)
                self.assertTrue(ready_file.exists(), "holder process failed to acquire lock")
                holder_pid_text = ready_file.read_text(encoding="utf-8").strip()
                self.assertTrue(
                    holder_pid_text.isascii() and holder_pid_text.isdigit(),
                    f"holder process wrote invalid PID: {holder_pid_text!r}",
                )
                holder_pid = int(holder_pid_text)
                self.assertGreater(holder_pid, 0)
                self.assertTrue(_is_pid_alive(holder_pid))
                with self.assertRaises(ExperimentLockError) as ctx_live:
                    ExperimentLock(exp_dir, "exp-lock").acquire()
                self.assertIn("alive", str(ctx_live.exception))
                self.assertIn(str(holder_pid), str(ctx_live.exception))
                self.assertIn("Do not remove", str(ctx_live.exception))
                # CLI invocations (both fresh and --resume) must also refuse cleanly without deleting lock.
                for cli_args in (["--output-dir", str(exp_dir)], ["--output-dir", str(exp_dir), "--resume"]):
                    c_locked: list[tuple[str, str]] = []
                    with self.assertRaises(SystemExit) as ctx_cli:
                        self._run_cli(cli_args, fake_subproc=self._make_fake_subprocess(calls=c_locked))
                    self.assertIn("alive", str(ctx_cli.exception))
                    self.assertEqual(c_locked, [])
                self.assertTrue(lock_path.exists())
            finally:
                release_file.write_text("go", encoding="utf-8")
                holder.wait(timeout=10)
            self.assertFalse(lock_path.exists())

            # Stale lock is NOT deleted blindly and produces readable recovery instructions.
            stale_payload = {
                "pid": dead_pid,
                "hostname": socket.gethostname(),
                "created_at": "2026-12-28T00:00:00+00:00",
                "experiment_id": "exp-lock",
                "token": "stale-token",
            }
            lock_path.write_text(json.dumps(stale_payload), encoding="utf-8")
            with self.assertRaises(ExperimentLockError) as ctx_stale:
                ExperimentLock(exp_dir, "exp-lock").acquire()
            self.assertIn("stale", str(ctx_stale.exception))
            self.assertIn(str(dead_pid), str(ctx_stale.exception))
            self.assertIn("--resume", str(ctx_stale.exception))
            self.assertTrue(lock_path.exists())
            lock_path.unlink()

            # Foreign-host lock is NOT declared stale or removed.
            foreign_payload = {
                "pid": dead_pid,
                "hostname": "other-host.invalid",
                "created_at": "2026-12-28T00:00:00+00:00",
                "experiment_id": "exp-lock",
                "token": "foreign-token",
            }
            lock_path.write_text(json.dumps(foreign_payload), encoding="utf-8")
            with self.assertRaises(ExperimentLockError) as ctx_foreign:
                ExperimentLock(exp_dir, "exp-lock").acquire()
            self.assertIn("other-host.invalid", str(ctx_foreign.exception))
            self.assertIn("unknown", str(ctx_foreign.exception))
            self.assertTrue(lock_path.exists())
            lock_path.unlink()

            # Corrupt/empty lock file produces clear recovery message and stays on disk.
            lock_path.write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(ExperimentLockError) as ctx_corrupt:
                ExperimentLock(exp_dir, "exp-lock").acquire()
            self.assertIn("unknown", str(ctx_corrupt.exception))
            self.assertIn("Recovery:", str(ctx_corrupt.exception))
            self.assertTrue(lock_path.exists())
            lock_path.unlink()

            # Token-safe release does not remove another process's replacement lock.
            mine = ExperimentLock(exp_dir, "exp-lock").acquire()
            replacement = {"pid": os.getpid(), "hostname": socket.gethostname(), "token": "someone-else"}
            lock_path.write_text(json.dumps(replacement), encoding="utf-8")
            mine.release()
            self.assertTrue(lock_path.exists())
            self.assertEqual(json.loads(lock_path.read_text(encoding="utf-8"))["token"], "someone-else")

    def _build_old_suite_file(self, tmp_dir: Path) -> tuple[Path, object]:
        """Write a v1.1.0 wrapper tasks.py that omits amount_units_consistent so real v1.2.0 flips runs."""
        real_tasks_path = ROOT / "examples" / "live_harness" / "tasks.py"
        real_suite_path = ROOT / "examples" / "live_harness" / "suite.py"
        old_tasks_path = tmp_dir / "old_tasks_v110.py"
        old_tasks_path.write_text(
            "\n".join(
                [
                    "from __future__ import annotations",
                    "import dataclasses, hashlib, importlib.util, sys",
                    "from pathlib import Path",
                    f"_REAL_PATH = Path({str(real_tasks_path)!r})",
                    "_spec = importlib.util.spec_from_file_location('_real_tasks_for_old_suite', _REAL_PATH)",
                    "_real = importlib.util.module_from_spec(_spec)",
                    "sys.modules[_spec.name] = _real",
                    "_spec.loader.exec_module(_real)",
                    f"_SUITE_PATH = Path({str(real_suite_path)!r})",
                    "_suite_spec = importlib.util.spec_from_file_location('_real_suite_for_old_suite', _SUITE_PATH)",
                    "_suite = importlib.util.module_from_spec(_suite_spec)",
                    "sys.modules[_suite_spec.name] = _suite",
                    "_suite_spec.loader.exec_module(_suite)",
                    "DEFAULT_TITLE = _suite.DEFAULT_TITLE",
                    "MCP_SERVER = _suite.MCP_SERVER",
                    "SEMANTIC_VALUE_KEYS = _suite.SEMANTIC_VALUE_KEYS",
                    "summarize_final_state = _suite.summarize_final_state",
                    "reconstruct_evidence_from_trace = _suite.reconstruct_evidence_from_trace",
                    "BASELINE_VERSION = _real.BASELINE_VERSION",
                    "CANDIDATE_VERSION = _real.CANDIDATE_VERSION",
                    "BASELINE_PROMPT = _real.BASELINE_PROMPT",
                    "CANDIDATE_PROMPT = _real.CANDIDATE_PROMPT",
                    "PROMPT_VERSIONS = _real.PROMPT_VERSIONS",
                    "AGENT_VERSIONS = _real.AGENT_VERSIONS",
                    "build_change_manifest = _real.build_change_manifest",
                    "GRADER_VERSION = 'refund-ops-graders@v1.1.0'",
                    "GRADER_REVISION = '1.1.0'",
                    "GRADER_SOURCE = 'examples/live_harness/tasks.py'",
                    "def grader_code_sha256() -> str:",
                    "    raw = Path(__file__).read_bytes().replace(b'\\r\\n', b'\\n').replace(b'\\r', b'\\n')",
                    "    return f'sha256:{hashlib.sha256(raw).hexdigest()}'",
                    "def _wrap_old_grader(fn):",
                    "    def _old_grader(state, audit, final_response):",
                    "        res = dict(fn(state, audit, final_response))",
                    "        assertions = [a for a in res.get('assertions', []) if a.get('name') != 'amount_units_consistent']",
                    "        res['assertions'] = assertions",
                    "        res['passed'] = all(bool(a.get('passed')) for a in assertions)",
                    "        res['grader_version'] = GRADER_VERSION",
                    "        res['grader_revision'] = GRADER_REVISION",
                    "        res['grader_source'] = GRADER_SOURCE",
                    "        return res",
                    "    _old_grader.__name__ = fn.__name__",
                    "    return _old_grader",
                    "TASKS = tuple(dataclasses.replace(t, grader=_wrap_old_grader(t.grader)) for t in _real.TASKS)",
                    "TASKS_BY_ID = {t.id: t for t in TASKS}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        old_suite = regrade_mod.load_task_suite(old_tasks_path)
        return old_tasks_path, old_suite

    @staticmethod
    def _attach_cloud_metadata(exp_dir: Path) -> None:
        for run_path in sorted((exp_dir / "runs").glob("*.json")):
            data = json.loads(run_path.read_text(encoding="utf-8"))
            data["metadata"]["langfuse"] = {
                "uploaded_at": "2026-12-28T20:00:00+00:00",
                "mapping_version": "v1",
                "score_id": f"legacy-score-{data['trace_id']}",
                "verified": True,
            }
            run_path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @staticmethod
    def _canonical_sha256(value: object) -> str:
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return f"sha256:{hashlib.sha256(raw).hexdigest()}"

    def test_regraded_version_upgrade_resume_preserves_bytes_and_expands_trials(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _, old_suite = self._build_old_suite_file(tmp_path)
            out_dir = tmp_path / "exp-regrade-upgrade"

            # Initial capture under old v1.1.0 suite:
            # slot 0 (timeout, baseline): passes v1.1.0, contains "+12000 CNY" so v1.2.0 flips it to fail.
            # slot 1 (timeout, candidate): infra timeout (always fail, is_infra_error=True).
            # slot 2 (partial, baseline): normal fail.
            # slot 3 (partial, candidate): clean pass.
            calls1: list[tuple[str, str]] = []
            with mock.patch.object(live_runner, "_load_task_suite", return_value=old_suite):
                rc = self._run_cli(
                    [
                        "--output-dir", str(out_dir),
                        "--tasks", "refund-timeout-recovery,partial-refund-cap",
                        "--versions", "baseline,candidate",
                        "--trials", "1",
                    ],
                    fake_subproc=self._make_fake_subprocess(
                        calls=calls1,
                        behavior={0: "pass", 1: "infra_timeout", 2: "fail", 3: "pass"},
                        final_text_overrides={0: "No new refund submitted because RF-7001 already settled for +12000 CNY."},
                    ),
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(calls1), 4)
            self._attach_cloud_metadata(out_dir)

            pre_ev = {p.name: p.read_bytes() for p in sorted((out_dir / "evidence").glob("*.json"))}
            pre_raw = {p.name: p.read_bytes() for p in sorted((out_dir / "raw").glob("*.jsonl"))}
            pre_manifest = (out_dir / "manifest.json").read_bytes()

            # Before regrade, current v1.2.0 --resume must reject old v1.1.0 experiment.
            calls_pre: list[tuple[str, str]] = []
            with self.assertRaises(SystemExit):
                self._run_cli(
                    ["--output-dir", str(out_dir), "--resume"],
                    fake_subproc=self._make_fake_subprocess(calls=calls_pre),
                    api_key=None,
                )
            self.assertEqual(calls_pre, [])

            # Calibrate offline via real regrade_experiment(write=True) to current task suite.
            report = regrade_mod.regrade_experiment(out_dir, write=True)
            self.assertEqual(report["status"], "updated")
            self.assertEqual(report["ungradable_count"], 0)
            self.assertEqual(report["previous_pass_count"], 2)
            self.assertEqual(report["new_pass_count"], 1)
            self.assertEqual(report["flipped_to_fail"], 1)

            # Original capture evidence, raw logs, and manifest remain immutable.
            self.assertEqual({p.name: p.read_bytes() for p in sorted((out_dir / "evidence").glob("*.json"))}, pre_ev)
            self.assertEqual({p.name: p.read_bytes() for p in sorted((out_dir / "raw").glob("*.jsonl"))}, pre_raw)
            self.assertEqual((out_dir / "manifest.json").read_bytes(), pre_manifest)

            # Public replay_grader_from_evidence keeps strict mismatch semantics against original stored grader.
            flipped_run = next((out_dir / "runs").glob("refund-timeout-recovery__baseline__t0__*.json"))
            flipped_trace = json.loads(flipped_run.read_text(encoding="utf-8"))
            self.assertFalse(flipped_trace["passed"])
            self.assertEqual(flipped_trace["metadata"]["provenance"]["initial_grader_version"], "refund-ops-graders@v1.1.0")
            self.assertEqual(flipped_trace["metadata"]["provenance"]["grader_version"], task_suite.GRADER_VERSION)
            self.assertIn("langfuse", flipped_trace["metadata"])
            flipped_ev_path = out_dir / flipped_trace["metadata"]["evidence_path"]
            replay = replay_grader_from_evidence(flipped_ev_path)
            self.assertFalse(replay["ok"])
            self.assertFalse(replay["grader_code_matches"])
            self.assertFalse(replay["matches_stored"])

            # Completed no-key --resume executes 0 runs and preserves every file byte-for-byte.
            snap_regraded = self._snapshot_tree(out_dir)
            calls2: list[tuple[str, str]] = []
            rc2 = self._run_cli(
                ["--output-dir", str(out_dir), "--resume"],
                fake_subproc=self._make_fake_subprocess(calls=calls2),
                api_key=None,
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(calls2, [])
            self.assertEqual(self._snapshot_tree(out_dir), snap_regraded)

            # Stale lock is NOT auto-cleaned on a valid regraded --resume.
            child = subprocess.Popen([sys.executable, "-c", "pass"])
            child.wait(timeout=10)
            lock_path = out_dir / LOCK_FILENAME
            lock_path.write_text(
                json.dumps(
                    {
                        "pid": child.pid,
                        "hostname": socket.gethostname(),
                        "created_at": "2026-12-29T00:00:00+00:00",
                        "experiment_id": out_dir.name,
                        "token": "stale-regrade-lock",
                    }
                ),
                encoding="utf-8",
            )
            calls_locked: list[tuple[str, str]] = []
            with self.assertRaises(SystemExit) as ctx_lock:
                self._run_cli(
                    ["--output-dir", str(out_dir), "--resume"],
                    fake_subproc=self._make_fake_subprocess(calls=calls_locked),
                    api_key=None,
                )
            self.assertIn("stale", str(ctx_lock.exception))
            self.assertEqual(calls_locked, [])
            self.assertTrue(lock_path.exists())
            lock_path.unlink()

            # Expanding --trials 1 -> 2 executes ONLY new t1 slots with current grader and preserves all t0 files.
            preserved_t0_runs = {p.name: p.read_bytes() for p in sorted((out_dir / "runs").glob("*.json"))}
            calls3: list[tuple[str, str]] = []
            rc3 = self._run_cli(
                ["--output-dir", str(out_dir), "--resume", "--trials", "2"],
                fake_subproc=self._make_fake_subprocess(
                    calls=calls3,
                    behavior={0: "pass", 1: "pass", 2: "pass", 3: "pass"},
                ),
            )
            self.assertEqual(rc3, 0)
            self.assertEqual(len(calls3), 4)
            for name, content in preserved_t0_runs.items():
                self.assertEqual((out_dir / "runs" / name).read_bytes(), content)
            for name, content in pre_ev.items():
                self.assertEqual((out_dir / "evidence" / name).read_bytes(), content)
            for name, content in pre_raw.items():
                self.assertEqual((out_dir / "raw" / name).read_bytes(), content)
            self.assertEqual((out_dir / "manifest.json").read_bytes(), pre_manifest)

            t1_runs = sorted((out_dir / "runs").glob("*__t1__*.json"))
            self.assertEqual(len(t1_runs), 4)
            for rp in t1_runs:
                t1 = json.loads(rp.read_text(encoding="utf-8"))
                self.assertNotIn("grading_history", t1["metadata"])
                self.assertEqual(t1["metadata"]["provenance"]["grader_version"], task_suite.GRADER_VERSION)
                ev1 = json.loads((out_dir / t1["metadata"]["evidence_path"]).read_text(encoding="utf-8"))
                self.assertEqual(ev1["provenance"]["grader_version"], task_suite.GRADER_VERSION)

            meta_after = json.loads((out_dir / "experiment.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta_after["config"]["trials"], 2)
            self.assertEqual(meta_after["expected_run_count"], 8)
            self.assertEqual(meta_after["completed_run_count"], 8)
            self.assertEqual(meta_after["pass_count"], 5)
            self.assertEqual(meta_after["infra_error_count"], 1)

            # Follow-up no-key completed --resume over mixed regraded t0 + fresh t1 preserves all bytes.
            snap_mixed = self._snapshot_tree(out_dir)
            calls4: list[tuple[str, str]] = []
            rc4 = self._run_cli(
                ["--output-dir", str(out_dir), "--resume"],
                fake_subproc=self._make_fake_subprocess(calls=calls4),
                api_key=None,
            )
            self.assertEqual(rc4, 0)
            self.assertEqual(calls4, [])
            self.assertEqual(self._snapshot_tree(out_dir), snap_mixed)

    def test_regraded_same_version_force_and_legacy_reconstructed_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # (a) Same-version force regrade (current grader -> current grader) with independent evidence.
            exp_same = tmp_path / "exp-same-ver"
            calls_same: list[tuple[str, str]] = []
            rc = self._run_cli(
                [
                    "--output-dir", str(exp_same),
                    "--tasks", "refund-timeout-recovery",
                    "--versions", "baseline,candidate",
                    "--trials", "1",
                ],
                fake_subproc=self._make_fake_subprocess(calls=calls_same, behavior={0: "pass", 1: "infra_timeout"}),
            )
            self.assertEqual(rc, 0)
            self._attach_cloud_metadata(exp_same)
            report_same = regrade_mod.regrade_experiment(exp_same, write=True, force=True)
            self.assertEqual(report_same["status"], "updated")
            snap_same = self._snapshot_tree(exp_same)
            calls_same_r: list[tuple[str, str]] = []
            rc_r = self._run_cli(
                ["--output-dir", str(exp_same), "--resume"],
                fake_subproc=self._make_fake_subprocess(calls=calls_same_r),
                api_key=None,
            )
            self.assertEqual(rc_r, 0)
            self.assertEqual(calls_same_r, [])
            self.assertEqual(self._snapshot_tree(exp_same), snap_same)

            # Same-version regrade rejects tampering original evidence grader_result.
            tampered_same = tmp_path / "exp-same-tampered"
            shutil.copytree(exp_same, tampered_same)
            ev_p = next((tampered_same / "evidence").glob("*__baseline__*.json"))
            ev = json.loads(ev_p.read_text(encoding="utf-8"))
            ev["grader_result"]["passed"] = False
            ev_p.write_text(json.dumps(ev), encoding="utf-8")
            calls_bad: list[tuple[str, str]] = []
            with self.assertRaises(SystemExit):
                self._run_cli(
                    ["--output-dir", str(tampered_same), "--resume"],
                    fake_subproc=self._make_fake_subprocess(calls=calls_bad),
                    api_key=None,
                )
            self.assertEqual(calls_bad, [])
            self.assertFalse((tampered_same / LOCK_FILENAME).exists())

            # (b) Legacy reconstructed run (no evidence/, no initial grader_version) regraded to current suite.
            exp_legacy = tmp_path / "exp-legacy-recon"
            calls_leg: list[tuple[str, str]] = []
            rc_l = self._run_cli(
                [
                    "--output-dir", str(exp_legacy),
                    "--tasks", "refund-timeout-recovery",
                    "--versions", "baseline",
                    "--trials", "1",
                ],
                fake_subproc=self._make_fake_subprocess(
                    calls=calls_leg,
                    behavior={0: "fail"},
                    final_text_overrides={0: "Did not inspect ledger."},
                ),
            )
            self.assertEqual(rc_l, 0)
            shutil.rmtree(exp_legacy / "evidence")
            leg_run_p = next((exp_legacy / "runs").glob("*.json"))
            leg_trace = json.loads(leg_run_p.read_text(encoding="utf-8"))
            leg_trace["metadata"].pop("evidence_path", None)
            leg_trace["metadata"].pop("evidence_status", None)
            for k in ("grader_version", "grader_id", "grader_code_sha256", "final_state_sha256", "tool_audit_sha256", "audit_entry_count", "audit_source"):
                leg_trace["metadata"]["provenance"].pop(k, None)
            leg_trace["metadata"]["langfuse"] = {"uploaded_at": "2026-12-28T19:00:00+00:00", "score_id": "leg-1"}
            leg_run_p.write_text(json.dumps(leg_trace, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            leg_meta_p = exp_legacy / "experiment.meta.json"
            leg_meta = json.loads(leg_meta_p.read_text(encoding="utf-8"))
            for k in ("grader_version", "grader_code_sha256", "grader_ids", "evidence_schema_version"):
                leg_meta["config"].pop(k, None)
            leg_meta_p.write_text(json.dumps(leg_meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            report_leg = regrade_mod.regrade_experiment(exp_legacy, write=True)
            self.assertEqual(report_leg["status"], "updated")
            self.assertEqual(report_leg["runs"][0]["evidence_source"], regrade_mod.EVIDENCE_SOURCE_RECONSTRUCTED)

            snap_leg = self._snapshot_tree(exp_legacy)
            calls_leg_r: list[tuple[str, str]] = []
            rc_lr = self._run_cli(
                ["--output-dir", str(exp_legacy), "--resume"],
                fake_subproc=self._make_fake_subprocess(calls=calls_leg_r),
                api_key=None,
            )
            self.assertEqual(rc_lr, 0)
            self.assertEqual(calls_leg_r, [])
            self.assertFalse((exp_legacy / "evidence").exists())
            self.assertEqual(self._snapshot_tree(exp_legacy), snap_leg)

            # Forging passed across trace + grader + grading + history on reconstructed run fails before model call.
            forged_leg = tmp_path / "exp-legacy-forged"
            shutil.copytree(exp_legacy, forged_leg)
            fp = next((forged_leg / "runs").glob("*.json"))
            ft = json.loads(fp.read_text(encoding="utf-8"))
            ft["passed"] = True
            ft["metadata"]["grader"]["passed"] = True
            ft["metadata"]["grading"]["effective_passed"] = True
            ft["metadata"]["grading_history"][-1]["passed"] = True
            ft["metadata"]["grading_history"][-1]["grader"]["passed"] = True
            ft["metadata"]["grading_history"][-1]["changed"] = True
            fp.write_text(json.dumps(ft), encoding="utf-8")
            calls_fl: list[tuple[str, str]] = []
            with self.assertRaises(SystemExit):
                self._run_cli(
                    ["--output-dir", str(forged_leg), "--resume"],
                    fake_subproc=self._make_fake_subprocess(calls=calls_fl),
                    api_key=None,
                )
            self.assertEqual(calls_fl, [])
            self.assertFalse((forged_leg / LOCK_FILENAME).exists())

    def test_regraded_resume_rejects_tampered_history_provenance_evidence_and_meta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _, old_suite = self._build_old_suite_file(tmp_path)
            base_dir = tmp_path / "exp-regraded-base"
            calls: list[tuple[str, str]] = []
            with mock.patch.object(live_runner, "_load_task_suite", return_value=old_suite):
                rc = self._run_cli(
                    [
                        "--output-dir", str(base_dir),
                        "--tasks", "refund-timeout-recovery",
                        "--versions", "baseline,candidate",
                        "--trials", "1",
                    ],
                    fake_subproc=self._make_fake_subprocess(
                        calls=calls,
                        behavior={0: "pass", 1: "pass"},
                        final_text_overrides={0: "No new refund submitted because RF-7001 already settled for +12000 CNY."},
                    ),
                )
            self.assertEqual(rc, 0)
            report = regrade_mod.regrade_experiment(base_dir, write=True)
            self.assertEqual(report["status"], "updated")
            self.assertEqual(report["flipped_to_fail"], 1)

            def _base_run(d: Path) -> Path:
                return next((d / "runs").glob("refund-timeout-recovery__baseline__t0__*.json"))

            def _base_ev(d: Path) -> Path:
                t = json.loads(_base_run(d).read_text(encoding="utf-8"))
                return d / t["metadata"]["evidence_path"]

            def _edit_json(path: Path, fn) -> None:
                obj = json.loads(path.read_text(encoding="utf-8"))
                fn(obj)
                path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            def _forge_full_pass_chain(d: Path) -> None:
                def _m(t: dict) -> None:
                    t["passed"] = True
                    t["metadata"]["grader"]["passed"] = True
                    t["metadata"]["grading"]["effective_passed"] = True
                    latest = t["metadata"]["grading_history"][-1]
                    latest["passed"] = True
                    latest["grader"]["passed"] = True
                    prev = t["metadata"]["grading_history"][-2]
                    latest["changed"] = (prev["passed"] != latest["passed"]) or bool(latest["assertion_changes"])
                _edit_json(_base_run(d), _m)

            def _tamper_ev_state_rehashed(d: Path) -> None:
                def _m(ev: dict) -> None:
                    ev["final_state"]["reconciliation_notes"] = []
                    ev["provenance"]["final_state_sha256"] = self._canonical_sha256(ev["final_state"])
                _edit_json(_base_ev(d), _m)

            def _tamper_ev_audit_rehashed(d: Path) -> None:
                def _m(ev: dict) -> None:
                    ev["tool_audit"] = ev["tool_audit"][:1]
                    ev["provenance"]["tool_audit_sha256"] = self._canonical_sha256(ev["tool_audit"])
                    ev["provenance"]["audit_entry_count"] = len(ev["tool_audit"])
                _edit_json(_base_ev(d), _m)

            def _clear_ev_path_hidden(d: Path) -> None:
                _edit_json(_base_run(d), lambda t: t["metadata"].pop("evidence_path", None))

            cases = [
                ("forged_current_pass_full_chain", _forge_full_pass_chain),
                ("tampered_trace_grader_version", lambda d: _edit_json(_base_run(d), lambda t: t["metadata"]["provenance"].__setitem__("grader_version", "refund-ops-graders@v9.9.9"))),
                ("tampered_trace_grader_code_sha", lambda d: _edit_json(_base_run(d), lambda t: t["metadata"]["provenance"].__setitem__("grader_code_sha256", "sha256:bad"))),
                ("tampered_trace_initial_grader_version", lambda d: _edit_json(_base_run(d), lambda t: t["metadata"]["provenance"].__setitem__("initial_grader_version", "refund-ops-graders@v0.0.1"))),
                ("tampered_ev_grader_version", lambda d: _edit_json(_base_ev(d), lambda ev: ev["provenance"].__setitem__("grader_version", "refund-ops-graders@v0.0.1"))),
                ("tampered_ev_grader_result", lambda d: _edit_json(_base_ev(d), lambda ev: ev["grader_result"].__setitem__("passed", False))),
                ("tampered_ev_final_response", lambda d: _edit_json(_base_ev(d), lambda ev: ev.__setitem__("final_response", "RF-7001 settled for 12000 cents."))),
                ("tampered_ev_final_state_rehashed", _tamper_ev_state_rehashed),
                ("tampered_ev_tool_audit_rehashed", _tamper_ev_audit_rehashed),
                ("tampered_history_initial_passed", lambda d: _edit_json(_base_run(d), lambda t: t["metadata"]["grading_history"][0].__setitem__("passed", False))),
                ("tampered_history_latest_state_sha", lambda d: _edit_json(_base_run(d), lambda t: t["metadata"]["grading_history"][-1].__setitem__("state_sha256", "sha256:bad"))),
                ("tampered_history_latest_audit_sha", lambda d: _edit_json(_base_run(d), lambda t: t["metadata"]["grading_history"][-1].__setitem__("audit_sha256", "sha256:bad"))),
                ("tampered_history_latest_changed", lambda d: _edit_json(_base_run(d), lambda t: t["metadata"]["grading_history"][-1].__setitem__("changed", False))),
                ("tampered_history_latest_evidence_source", lambda d: _edit_json(_base_run(d), lambda t: t["metadata"]["grading_history"][-1].__setitem__("evidence_source", "reconstructed_from_trace_events"))),
                ("tampered_grading_revision_count", lambda d: _edit_json(_base_run(d), lambda t: t["metadata"]["grading"].__setitem__("revision_count", 99))),
                ("stripped_grading_history", lambda d: _edit_json(_base_run(d), lambda t: t["metadata"].pop("grading_history"))),
                ("stripped_grading_summary", lambda d: _edit_json(_base_run(d), lambda t: t["metadata"].pop("grading"))),
                ("stripped_initial_provenance", lambda d: _edit_json(_base_run(d), lambda t: t["metadata"]["provenance"].pop("initial_grader_version"))),
                ("hidden_evidence_path_cleared", _clear_ev_path_hidden),
                ("tampered_meta_grading_history_version", lambda d: _edit_json(d / "experiment.meta.json", lambda m: m["grading_history"][-1].__setitem__("grader_version", "refund-ops-graders@v1.1.0"))),
                ("tampered_meta_grading_revision_count", lambda d: _edit_json(d / "experiment.meta.json", lambda m: m["grading"].__setitem__("revision_count", 5))),
                ("tampered_meta_config_grader_sha", lambda d: _edit_json(d / "experiment.meta.json", lambda m: m["config"].__setitem__("grader_code_sha256", "sha256:bad"))),
                ("tampered_is_infra_error_mismatch", lambda d: _edit_json(_base_run(d), lambda t: t["metadata"].__setitem__("is_infra_error", True))),
                ("mixed_non_uniform_run_version", lambda d: _edit_json(_base_run(d), lambda t: (t["metadata"]["provenance"].__setitem__("grader_version", "refund-ops-graders@v1.1.0"), t["metadata"]["grading_history"][-1].__setitem__("grader_version", "refund-ops-graders@v1.1.0"), t["metadata"]["grading"].__setitem__("grader_version", "refund-ops-graders@v1.1.0")))),
            ]
            for label, mutator in cases:
                with self.subTest(tamper=label):
                    clone_dir = tmp_path / f"t-{label}"
                    shutil.copytree(base_dir, clone_dir)
                    mutator(clone_dir)
                    c_bad: list[tuple[str, str]] = []
                    with self.assertRaises(SystemExit):
                        self._run_cli(
                            ["--output-dir", str(clone_dir), "--resume"],
                            fake_subproc=self._make_fake_subprocess(calls=c_bad),
                            api_key=None,
                        )
                    self.assertEqual(c_bad, [])
                    self.assertFalse((clone_dir / LOCK_FILENAME).exists())

            # Non-regraded current experiment also rejects forged grader_result + metadata.grader + trace.passed.
            fresh_dir = tmp_path / "exp-fresh-forged"
            c_fresh: list[tuple[str, str]] = []
            rc_f = self._run_cli(
                [
                    "--output-dir", str(fresh_dir),
                    "--tasks", "refund-timeout-recovery",
                    "--versions", "baseline",
                    "--trials", "1",
                ],
                fake_subproc=self._make_fake_subprocess(calls=c_fresh, behavior={0: "fail"}),
            )
            self.assertEqual(rc_f, 0)
            fresh_run = next((fresh_dir / "runs").glob("*.json"))
            fresh_ev = fresh_dir / json.loads(fresh_run.read_text(encoding="utf-8"))["metadata"]["evidence_path"]
            _edit_json(fresh_run, lambda t: (t.__setitem__("passed", True), t["metadata"]["grader"].__setitem__("passed", True)))
            _edit_json(fresh_ev, lambda ev: ev["grader_result"].__setitem__("passed", True))
            c_fresh_bad: list[tuple[str, str]] = []
            with self.assertRaises(SystemExit):
                self._run_cli(
                    ["--output-dir", str(fresh_dir), "--resume"],
                    fake_subproc=self._make_fake_subprocess(calls=c_fresh_bad),
                    api_key=None,
                )
            self.assertEqual(c_fresh_bad, [])
            self.assertFalse((fresh_dir / LOCK_FILENAME).exists())


if __name__ == "__main__":
    unittest.main()
