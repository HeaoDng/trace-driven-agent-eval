"""Unit and CLI tests for the coding-agent Trace adapter (Codex CLI & Langfuse reuse)."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from codecs import BOM_UTF8
from pathlib import Path
from unittest import mock

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from trace_attribution import (
    ChangeItem,
    ChangeManifest,
    attribute_divergence,
    convert_codex_events,
    detect_agent_source,
    diff_traces,
    load_agent_trace,
    load_langfuse_trace,
)
from trace_attribution.cli import main as cli_main
from trace_attribution.experiments import assemble_experiment
from trace_attribution.io import load_trace

FIXTURES = _PROJECT_ROOT / "examples" / "fixtures"


class TestCodexAgentAdapter(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            code = cli_main(argv)
        return code, out_buf.getvalue(), err_buf.getvalue()

    def test_codex_jsonl_fixture_mapping_utf8_redaction_and_unset_pass(self) -> None:
        fixture = FIXTURES / "codex_exec_sample.jsonl"
        self.assertEqual(detect_agent_source(fixture), "codex")

        trace = load_agent_trace(
            fixture,
            source="codex",
            task_id="refund-codex-001",
        )
        self.assertEqual(trace.task_id, "refund-codex-001")
        self.assertEqual(trace.session_id, "0199a213-81c0-7800-8aa1-bbab2a035a53")
        self.assertEqual(trace.trace_id, "codex-0199a213-81c0-7800-8aa1-bbab2a035a53")
        self.assertEqual(trace.agent_version, "codex-cli-0.42.0")
        self.assertIsNone(trace.passed)
        self.assertIsNone(trace.error)
        self.assertEqual(
            trace.environment_config,
            {"source": "codex", "model": "gpt-5-codex", "cli_version": "codex-cli-0.42.0"},
        )
        self.assertEqual(trace.final_state, {"final_response": "已完成幂等检查并确认单元测试通过。"})

        event_types = [ev.type for ev in trace.events]
        self.assertEqual(
            event_types,
            [
                "session.start",
                "turn.start",
                "user.message",
                "agent.reasoning",
                "command.execution",
                "command.execution",
                "tool.call",
                "tool.result",
                "file.change",
                "agent.web_search",
                "assistant.message",
                "turn.end",
            ],
        )
        self.assertEqual([ev.seq for ev in trace.events], list(range(1, len(trace.events) + 1)))

        user_ev = trace.events[2]
        self.assertEqual(user_ev.source, "prompt")
        self.assertIn("请检查退款幂等逻辑并运行单元测试", user_ev.payload["text"])
        self.assertIn("[REDACTED_EMAIL]", user_ev.payload["text"])

        reasoning_ev = trace.events[3]
        self.assertTrue(reasoning_ev.payload["redacted"])
        self.assertNotIn("PRIVATE_COT_MUST_NOT_LEAK", json.dumps(reasoning_ev.to_dict()))

        cmd_start, cmd_end = trace.events[4], trace.events[5]
        self.assertEqual(cmd_start.source, "action")
        self.assertEqual(cmd_end.parent_event_id, cmd_start.event_id)
        self.assertEqual(cmd_end.outcome, "ok")
        self.assertEqual(cmd_end.payload["exit_code"], 0)
        self.assertIn("OK", cmd_end.payload["output"])
        self.assertIn("--api-key [REDACTED]", cmd_end.payload["command"])

        mcp_call, mcp_result = trace.events[6], trace.events[7]
        self.assertEqual(mcp_call.source, "action")
        self.assertEqual(mcp_call.payload["server"], "refund_mcp")
        self.assertEqual(mcp_call.payload["tool"], "check_ledger_status")
        self.assertEqual(mcp_call.payload["arguments"]["order_id"], "ORD-CODEX-1001")
        self.assertEqual(mcp_call.payload["arguments"]["token"], "[REDACTED]")
        self.assertEqual(mcp_result.parent_event_id, mcp_call.event_id)
        self.assertEqual(mcp_result.outcome, "ok")
        self.assertEqual(mcp_result.payload["result"], {"ledger_state": "unrefunded"})

        fc_ev = trace.events[8]
        self.assertEqual(fc_ev.type, "file.change")
        self.assertEqual(fc_ev.source, "action")
        self.assertEqual(fc_ev.payload["paths"], ["src/refund.py"])

        unknown_ev = trace.events[9]
        self.assertEqual(unknown_ev.type, "agent.web_search")
        self.assertEqual(unknown_ev.source, "codex")
        self.assertEqual(unknown_ev.payload["raw"]["item"]["query"], "codex jsonl schema")

        assistant_ev = trace.events[10]
        self.assertEqual(assistant_ev.source, "prompt")
        self.assertEqual(assistant_ev.payload["text"], "已完成幂等检查并确认单元测试通过。")

        turn_end_ev = trace.events[11]
        self.assertEqual(turn_end_ev.parent_event_id, trace.events[1].event_id)
        self.assertEqual(
            turn_end_ev.usage,
            {"input_tokens": 320, "cached_input_tokens": 80, "output_tokens": 64},
        )
        self.assertEqual(trace.metadata["adapter"]["unknown_event_count"], 1)
        self.assertEqual(trace.metadata["codex"]["usage"], turn_end_ev.usage)

        dumped = json.dumps(trace.to_dict(), ensure_ascii=False)
        for leak in (
            "PRIVATE_COT_MUST_NOT_LEAK",
            "sk-fake-codex-000000",
            "fake-codex-token-123456",
            "alice@example.com",
        ):
            self.assertNotIn(leak, dumped)

    def test_codex_single_object_wrapper_array_and_utf8_bom_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # Single JSON event object (unknown event preserved as agent.*).
            single_path = tmp_dir / "single.json"
            single_path.write_text(
                json.dumps({"type": "custom.metric", "value": 42, "note": "中文单对象"}, ensure_ascii=False),
                encoding="utf-8",
            )
            single_trace = load_agent_trace(single_path, source="auto", task_id="single-task")
            self.assertEqual(single_trace.agent_version, "codex@unknown")
            self.assertEqual(single_trace.metadata["adapter"]["input_format"], "json_object")
            self.assertEqual(len(single_trace.events), 1)
            self.assertEqual(single_trace.events[0].type, "agent.custom.metric")
            self.assertEqual(single_trace.events[0].payload["raw"]["note"], "中文单对象")

            # JSON wrapper object with {"events": [...]}.
            wrapper_path = tmp_dir / "wrapper.json"
            wrapper_path.write_text(
                json.dumps(
                    {
                        "thread_id": "wrap-thread-1",
                        "cli_version": "codex-cli-0.43.0",
                        "events": [
                            {"type": "user.message", "text": "修复并发问题"},
                            {
                                "type": "item.completed",
                                "item": {
                                    "id": "cmd_fail",
                                    "type": "command_execution",
                                    "command": "pytest",
                                    "aggregated_output": "1 failed",
                                    "exit_code": 1,
                                    "status": "failed",
                                },
                            },
                            {"type": "agent_message", "text": "测试失败，继续排查"},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            wrapper_trace = load_agent_trace(wrapper_path, source="codex", task_id="wrapper-task")
            self.assertEqual(wrapper_trace.trace_id, "codex-wrap-thread-1")
            self.assertEqual(wrapper_trace.agent_version, "codex-cli-0.43.0")
            self.assertEqual(wrapper_trace.metadata["adapter"]["input_format"], "json_object")
            self.assertIsNone(wrapper_trace.error)  # Non-zero shell exit alone does not set Trace.error.
            self.assertEqual(wrapper_trace.events[1].outcome, "error")
            self.assertEqual(wrapper_trace.events[1].payload["exit_code"], 1)

            # JSON array containing step, rollout response_item/event_msg, tool call/result, and error.
            array_path = tmp_dir / "events.json"
            array_path.write_text(
                json.dumps(
                    [
                        {"type": "step.started", "step": 1},
                        {
                            "type": "event_msg",
                            "payload": {"type": "user_message", "message": "检查配置"},
                        },
                        {
                            "type": "response_item",
                            "payload": {
                                "type": "function_call",
                                "call_id": "call_fn_1",
                                "name": "read_config",
                                "arguments": json.dumps({"path": "app.toml"}),
                            },
                        },
                        {
                            "type": "response_item",
                            "payload": {
                                "type": "function_call_output",
                                "call_id": "call_fn_1",
                                "output": json.dumps({"ok": True}),
                            },
                        },
                        {"type": "error", "message": "Reconnecting 1/5"},
                        {"type": "step.completed", "step": 1, "usage": {"output_tokens": 12}},
                        {"type": "turn.completed"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            array_trace = load_agent_trace(array_path, source="auto", task_id="array-task")
            self.assertEqual(array_trace.metadata["adapter"]["input_format"], "json_array")
            self.assertEqual(
                [ev.type for ev in array_trace.events],
                [
                    "step.start",
                    "user.message",
                    "tool.call",
                    "tool.result",
                    "agent.error",
                    "step.end",
                    "turn.end",
                ],
            )
            call_ev, res_ev = array_trace.events[2], array_trace.events[3]
            self.assertEqual(call_ev.payload["arguments"], {"path": "app.toml"})
            self.assertEqual(res_ev.parent_event_id, call_ev.event_id)
            self.assertEqual(res_ev.payload["result"], {"ok": True})
            self.assertIsNone(array_trace.error)  # Recovered by turn.completed.

            # UTF-8 BOM JSONL with CRLF, blank lines, and terminal turn.failed.
            bom_path = tmp_dir / "bom.jsonl"
            lines = [
                json.dumps({"type": "user.message", "text": "中文 BOM 测试"}, ensure_ascii=False),
                "",
                json.dumps({"type": "turn.failed", "error": {"code": "RATE_LIMIT", "message": "429"}}),
            ]
            bom_path.write_bytes(BOM_UTF8 + ("\r\n".join(lines) + "\r\n").encode("utf-8"))
            bom_trace = load_agent_trace(bom_path, source="auto", task_id="bom-task")
            self.assertEqual(bom_trace.metadata["adapter"]["input_format"], "jsonl")
            self.assertEqual(bom_trace.events[0].payload["text"], "中文 BOM 测试")
            self.assertEqual(bom_trace.error, "RATE_LIMIT: 429")
            self.assertEqual(bom_trace.events[1].outcome, "error")

    def test_codex_single_completed_mcp_item_emits_call_and_result(self) -> None:
        trace = convert_codex_events(
            [
                {
                    "type": "item.completed",
                    "item": {
                        "id": "mcp_only_completed",
                        "type": "mcp_tool_call",
                        "server": "orders",
                        "tool": "get_order",
                        "arguments": {"order_id": "ORD-9"},
                        "result": {"status": "paid"},
                        "status": "completed",
                    },
                }
            ],
            task_id="mcp-single",
        )
        self.assertEqual([ev.type for ev in trace.events], ["tool.call", "tool.result"])
        self.assertEqual(trace.events[1].parent_event_id, trace.events[0].event_id)
        self.assertEqual(trace.events[1].payload["result"], {"status": "paid"})

    def test_langfuse_source_reuses_existing_adapter_verbatim(self) -> None:
        fixture = FIXTURES / "langfuse_ui_trace_export.json"
        self.assertEqual(detect_agent_source(fixture), "langfuse")

        direct = load_langfuse_trace(fixture, task_id="lf-parity", agent_version="claude@v1")
        via_auto = load_agent_trace(fixture, source="auto", task_id="lf-parity", agent_version="claude@v1")
        via_explicit = load_agent_trace(
            fixture, source="langfuse", task_id="lf-parity", agent_version="claude@v1"
        )
        self.assertEqual(via_auto.to_dict(), direct.to_dict())
        self.assertEqual(via_explicit.to_dict(), direct.to_dict())

        # Ensure source="langfuse" delegates directly to load_langfuse_trace.
        with mock.patch("trace_attribution.agent_adapter.load_langfuse_trace", return_value=direct) as patched:
            res = load_agent_trace(fixture, source="langfuse", task_id="lf-parity", agent_version="claude@v1")
        self.assertIs(res, direct)
        patched.assert_called_once()

        # Observations v2 page without version still enforces Langfuse version requirement.
        v2_fixture = FIXTURES / "langfuse_observations_v2_page.json"
        with tempfile.TemporaryDirectory() as tmp:
            no_ver = json.loads(v2_fixture.read_text(encoding="utf-8"))
            for obs in no_ver["data"]:
                obs.pop("release", None)
                obs.pop("version", None)
            no_ver_path = Path(tmp) / "v2_no_version.json"
            no_ver_path.write_text(json.dumps(no_ver), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_agent_trace(no_ver_path, source="auto", task_id="lf-missing-ver")

    def test_auto_detect_rejects_ambiguous_object_and_invalid_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_obj = Path(tmp) / "unknown_shape.json"
            bad_obj.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                detect_agent_source(bad_obj)
            with self.assertRaises(ValueError):
                load_agent_trace(bad_obj, source="auto", task_id="t-bad")

            bad_jsonl = Path(tmp) / "broken.jsonl"
            bad_jsonl.write_text('{"type": "turn.started"}\n{not-json}\n', encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_agent_trace(bad_jsonl, source="codex", task_id="t-broken")
            self.assertIn("line 2", str(ctx.exception))

    def test_codex_traces_work_with_diff_attribution_and_experiment_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "codex-exp"
            runs_dir = exp_dir / "runs"
            runs_dir.mkdir(parents=True)

            base_jsonl = Path(tmp) / "base.jsonl"
            cand_jsonl = Path(tmp) / "cand.jsonl"
            base_events = [
                {"type": "thread.started", "thread_id": "base-th-001"},
                {"type": "turn.started"},
                {"type": "user.message", "text": "修复退款重复提交"},
                {
                    "type": "item.completed",
                    "item": {
                        "id": "call_1",
                        "type": "mcp_tool_call",
                        "server": "refund_mcp",
                        "tool": "refund_payment",
                        "arguments": {"order_id": "ORD-1"},
                        "result": {"refund_count": 2},
                        "status": "completed",
                    },
                },
                {"type": "turn.completed"},
            ]
            cand_events = [
                {"type": "thread.started", "thread_id": "cand-th-001"},
                {"type": "turn.started"},
                {"type": "user.message", "text": "修复退款重复提交"},
                {
                    "type": "item.completed",
                    "item": {
                        "id": "call_1",
                        "type": "mcp_tool_call",
                        "server": "refund_mcp",
                        "tool": "refund_payment",
                        "arguments": {"order_id": "ORD-1", "idempotency_key": "idem-ord-1"},
                        "result": {"refund_count": 1},
                        "status": "completed",
                    },
                },
                {"type": "turn.completed"},
            ]
            base_jsonl.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in base_events), encoding="utf-8")
            cand_jsonl.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in cand_events), encoding="utf-8")

            base_out = runs_dir / "codex-base-th-001.json"
            cand_out = runs_dir / "codex-cand-th-001.json"
            rc1, _, err1 = self._run_cli(
                [
                    "import-agent",
                    "--source",
                    "codex",
                    "--input",
                    str(base_jsonl),
                    "--output",
                    str(base_out),
                    "--task-id",
                    "refund-idem",
                    "--agent-version",
                    "codex@v1",
                    "--failed",
                    "--json",
                ]
            )
            rc2, _, err2 = self._run_cli(
                [
                    "import-agent",
                    "--source",
                    "codex",
                    "--input",
                    str(cand_jsonl),
                    "--output",
                    str(cand_out),
                    "--task-id",
                    "refund-idem",
                    "--agent-version",
                    "codex@v2",
                    "--passed",
                    "--json",
                ]
            )
            self.assertEqual(rc1, 0, msg=err1)
            self.assertEqual(rc2, 0, msg=err2)

            base_trace = load_trace(base_out)
            cand_trace = load_trace(cand_out)
            manifest = ChangeManifest(
                baseline_version="codex@v1",
                candidate_version="codex@v2",
                items=[ChangeItem("action", "refund_payment", "Pass idempotency_key")],
            )
            diff = diff_traces(base_trace, cand_trace)
            attr = attribute_divergence(diff, manifest)
            self.assertFalse(diff.identical)
            self.assertEqual(attr.category, "action")

            (exp_dir / "manifest.json").write_text(
                json.dumps(manifest.to_dict(), ensure_ascii=False), encoding="utf-8"
            )
            (exp_dir / "experiment.meta.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "codex-exp",
                        "title": "Codex synthetic bundle",
                        "created_at": "2026-12-29T00:00:00Z",
                        "status": "completed",
                        "provenance": {"source": "codex"},
                        "config": {
                            "trials": 1,
                            "baseline_version": "codex@v1",
                            "candidate_version": "codex@v2",
                        },
                        "tasks": [{"id": "refund-idem", "title": "Refund idempotency", "split": "challenge"}],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            bundle = assemble_experiment(exp_dir, write=False)
            self.assertTrue(bundle["metrics"]["complete"])
            self.assertTrue(bundle["metrics"]["gate"]["passed"])
            self.assertEqual(len(bundle["comparisons"]), 1)
            self.assertEqual(bundle["comparisons"][0]["attribution"]["category"], "action")

    def test_cli_import_agent_help_flags_and_langfuse_auto(self) -> None:
        with self.assertRaises(SystemExit) as help_ctx:
            self._run_cli(["import-agent", "--help"])
        self.assertEqual(help_ctx.exception.code, 0)

        with tempfile.TemporaryDirectory() as tmp:
            out_codex = Path(tmp) / "codex.json"
            rc, out, err = self._run_cli(
                [
                    "import-agent",
                    "--source",
                    "codex",
                    "--input",
                    str(FIXTURES / "codex_exec_sample.jsonl"),
                    "--output",
                    str(out_codex),
                    "--task-id",
                    "cli-codex-task",
                    "--agent-version",
                    "codex@v1",
                    "--trial-index",
                    "2",
                    "--passed",
                    "--json",
                ]
            )
            self.assertEqual(rc, 0, msg=err)
            summary = json.loads(out)
            self.assertEqual(summary["source"], "codex")
            self.assertEqual(summary["input_format"], "jsonl")
            self.assertEqual(summary["agent_version"], "codex@v1")
            self.assertEqual(summary["unknown_event_count"], 1)
            self.assertTrue(summary["passed"])
            self.assertTrue(summary["redacted"])
            loaded = load_trace(out_codex)
            self.assertEqual(loaded.trial_index, 2)
            self.assertIn("请检查退款幂等逻辑并运行单元测试", out_codex.read_text(encoding="utf-8"))

            # Langfuse auto-detect via CLI writes redacted Trace and returns langfuse summary.
            out_lf = Path(tmp) / "lf.json"
            rc_lf, out_lf_sum, err_lf = self._run_cli(
                [
                    "import-agent",
                    "--source",
                    "auto",
                    "--input",
                    str(FIXTURES / "langfuse_ui_trace_export.json"),
                    "--output",
                    str(out_lf),
                    "--task-id",
                    "cli-lf-task",
                    "--json",
                ]
            )
            self.assertEqual(rc_lf, 0, msg=err_lf)
            lf_sum = json.loads(out_lf_sum)
            self.assertEqual(lf_sum["source"], "langfuse")
            self.assertEqual(lf_sum["export_format"], "ui_trace_json")
            self.assertIsNone(lf_sum["passed"])

            # Invalid source returns non-zero with JSON error when --json is passed.
            missing_path = Path(tmp) / "missing.jsonl"
            rc_bad, bad_out, _ = self._run_cli(
                [
                    "import-agent",
                    "--source",
                    "codex",
                    "--input",
                    str(missing_path),
                    "--task-id",
                    "missing-task",
                    "--json",
                ]
            )
            self.assertEqual(rc_bad, 1)
            self.assertIn("error", json.loads(bad_out))


if __name__ == "__main__":
    unittest.main()
