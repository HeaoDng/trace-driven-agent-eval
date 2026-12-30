"""Tests for behavioral first divergence, trajectory invariants, spike alerts, and Wilson CI."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trace_attribution import cli
from trace_attribution.diff_engine import diff_traces
from trace_attribution.experiments import assemble_experiment
from trace_attribution.invariants import (
    check_pair_spikes,
    check_trace_invariants,
    resolve_task_invariants,
    validate_invariants_config,
)
from trace_attribution.metrics import compute_task_metrics, wilson_ci_95
from trace_attribution.schema import Event, RunResult, Trace


def _trace(
    trace_id: str,
    events: list[Event],
    *,
    task_id: str = "task-1",
    version: str = "v1",
    final_state: dict | None = None,
    passed: bool | None = True,
    metadata: dict | None = None,
) -> Trace:
    return Trace(
        trace_id=trace_id,
        task_id=task_id,
        agent_version=version,
        environment_config={},
        events=events,
        final_state=final_state or {},
        passed=passed,
        metadata=metadata or {},
    )


class TestBehavioralFirstDivergence(unittest.TestCase):
    def test_skips_prompt_and_lifecycle_anchors_to_reach_tool_diff(self) -> None:
        base = _trace(
            "b0",
            [
                Event(0, "b-p", None, "prompt.system", "prompt", {"persona_prefix": "v1"}),
                Event(1, "b-t", "b-p", "turn.start", "runtime", {"turn": 1}),
                Event(2, "b-s", "b-t", "step.start", "runtime", {"step": 1}),
                Event(3, "b-c", "b-s", "tool.call", "tool", {"tool": "get_ticket", "arguments": {"id": "TK-1"}}),
                Event(4, "b-e", "b-t", "turn.end", "runtime", {"turn": 1}),
            ],
            version="v1",
        )
        cand = _trace(
            "c0",
            [
                Event(0, "c-p", None, "prompt.system", "prompt", {"persona_prefix": "v2"}),
                Event(1, "c-t", "c-p", "turn.start", "runtime", {"turn": 2}),
                Event(2, "c-s", "c-t", "step.start", "runtime", {"step": 1}),
                Event(3, "c-c", "c-s", "tool.call", "tool", {"tool": "get_ticket", "arguments": {"id": "TK-2"}}),
                Event(4, "c-e", "c-t", "turn.end", "runtime", {"turn": 2}),
            ],
            version="v2",
        )
        diff = diff_traces(base, cand)
        self.assertIsNotNone(diff.first_divergence)
        self.assertEqual(diff.first_divergence.event_diff.baseline_event["type"], "prompt.system")
        self.assertIsNotNone(diff.first_behavioral_divergence)
        self.assertEqual(diff.first_behavioral_divergence.event_diff.baseline_event["type"], "tool.call")

    def test_skips_injected_system_reminder_user_message(self) -> None:
        base = _trace(
            "b0",
            [
                Event(0, "b-p", None, "prompt.system", "prompt", {"persona_prefix": "v1"}),
                Event(1, "b-r", "b-p", "user.message", "prompt", {"text": "<system-reminder>\nCurrent working directory: \"C:\\tmp\\run-a\"\n</system-reminder>"}),
                Event(2, "b-g", "b-r", "model.generation", "prompt", {"text": "calling get_order"}),
            ],
            version="v1",
        )
        cand = _trace(
            "c0",
            [
                Event(0, "c-p", None, "prompt.system", "prompt", {"persona_prefix": "v2"}),
                Event(1, "c-r", "c-p", "user.message", "prompt", {"text": "<system-reminder>\nCurrent working directory: \"C:\\tmp\\run-b\"\n</system-reminder>"}),
                Event(2, "c-g", "c-r", "model.generation", "prompt", {"text": "calling get_ledger"}),
            ],
            version="v2",
        )
        diff = diff_traces(base, cand)
        self.assertEqual(diff.first_divergence.event_diff.baseline_event["type"], "prompt.system")
        self.assertEqual(diff.first_behavioral_divergence.event_diff.baseline_event["type"], "model.generation")

    def test_anchor_only_diff_falls_back_to_final_state_or_none(self) -> None:
        base_same = _trace(
            "b0",
            [Event(0, "b-p", None, "prompt.system", "prompt", {"persona_prefix": "v1"})],
            final_state={"status": "open"},
        )
        cand_state = _trace(
            "c0",
            [Event(0, "c-p", None, "prompt.system", "prompt", {"persona_prefix": "v2"})],
            final_state={"status": "closed"},
        )
        d_state = diff_traces(base_same, cand_state)
        self.assertIsNotNone(d_state.first_behavioral_divergence)
        self.assertEqual(d_state.first_behavioral_divergence.kind, "final_state")

        cand_same_state = _trace(
            "c1",
            [Event(0, "c-p", None, "prompt.system", "prompt", {"persona_prefix": "v2"})],
            final_state={"status": "open"},
        )
        d_none = diff_traces(base_same, cand_same_state)
        self.assertIsNotNone(d_none.first_divergence)
        self.assertIsNone(d_none.first_behavioral_divergence)

    def test_does_not_skip_cross_type_anchor_to_behavioral_change(self) -> None:
        # Same-source anchor replaced with non-anchor is NOT skipped.
        base_rt = _trace("b0", [Event(0, "b-0", None, "step.start", "runtime", {})])
        cand_rt = _trace("c0", [Event(0, "c-0", None, "runtime.error", "runtime", {"message": "boom"}, outcome="error")])
        diff_rt = diff_traces(base_rt, cand_rt)
        self.assertIsNotNone(diff_rt.first_behavioral_divergence)
        self.assertEqual(diff_rt.first_behavioral_divergence.kind, diff_rt.first_divergence.kind)
        self.assertEqual(
            diff_rt.first_behavioral_divergence.event_diff.candidate_event["type"],
            "runtime.error",
        )

        # Cross-source (removed anchor + added tool.call) skips the removed anchor and surfaces tool.call.
        base = _trace("b1", [Event(0, "b-0", None, "step.start", "runtime", {})])
        cand = _trace("c1", [Event(0, "c-0", None, "tool.call", "tool", {"tool": "ping"})])
        diff = diff_traces(base, cand)
        self.assertIsNotNone(diff.first_behavioral_divergence)
        self.assertEqual(diff.first_behavioral_divergence.kind, "added")
        self.assertEqual(diff.first_behavioral_divergence.event_diff.candidate_event["type"], "tool.call")


class TestTrajectoryInvariants(unittest.TestCase):
    def test_config_validation_and_wildcard_merge(self) -> None:
        flat = validate_invariants_config({"must_call": ["get_ticket"], "blocking": True})
        self.assertIn("*", flat)
        merged = resolve_task_invariants(
            {
                "*": {"must_not_call": ["drop_db"], "max_tool_calls": 10},
                "task-1": {"must_call": ["read_policy"], "max_tool_calls": 5},
            },
            "task-1",
        )
        self.assertEqual(merged["must_not_call"], ["drop_db"])
        self.assertEqual(merged["must_call"], ["read_policy"])
        self.assertEqual(merged["max_tool_calls"], 5)

        for bad in (
            {"unknown_key": 1},
            {"must_call_before": [["only_one"]]},
            {"max_tool_calls": -1},
            {"max_repeat_calls": 1},
            {"blocking": "yes"},
        ):
            with self.assertRaises(ValueError):
                validate_invariants_config(bad)

    def test_must_call_forbidden_ordering_and_max_calls_with_mcp_prefix(self) -> None:
        trace = _trace(
            "t0",
            [
                Event(0, "e1", None, "tool.call", "tool", {"tool": "mcp__tickets__write_reply", "arguments": {"id": 1}}),
                Event(1, "e2", None, "tool.call", "tool", {"tool": "mcp__tickets__get_ticket", "arguments": {"id": 1}}),
                Event(2, "e3", None, "tool.call", "tool", {"tool": "mcp__tickets__delete_ticket", "arguments": {"id": 1}}),
            ],
        )
        checks = check_trace_invariants(
            trace,
            {
                "must_call": ["get_ticket", "get_policy"],
                "must_not_call": ["delete_ticket"],
                "must_call_before": [
                    ["get_ticket", "write_reply"],
                    ["get_policy", "archive_ticket"],  # not triggered -> should pass
                ],
                "max_tool_calls": 2,
                "blocking": False,
            },
        )
        by_name = {c["name"]: c for c in checks}
        self.assertTrue(by_name["must_call:get_ticket"]["passed"])
        self.assertFalse(by_name["must_call:get_policy"]["passed"])
        self.assertEqual(by_name["must_call:get_policy"]["severity"], "warning")
        self.assertFalse(by_name["must_not_call:delete_ticket"]["passed"])
        self.assertEqual(by_name["must_not_call:delete_ticket"]["event_ids"], ["e3"])
        self.assertFalse(by_name["must_call_before:get_ticket->write_reply"]["passed"])
        self.assertTrue(by_name["must_call_before:get_policy->archive_ticket"]["passed"])
        self.assertFalse(by_name["max_tool_calls"]["passed"])

    def test_repeat_tool_loop_preserves_distinct_uuids(self) -> None:
        u1 = "11111111-1111-4111-8111-111111111111"
        u2 = "22222222-2222-4222-8222-222222222222"
        u3 = "33333333-3333-4333-8333-333333333333"
        distinct_trace = _trace(
            "t-distinct",
            [
                Event(0, "c1", None, "tool.call", "tool", {"tool": "get_ticket", "arguments": {"ticket_id": u1}}, timestamp="t1"),
                Event(1, "c2", None, "tool.call", "tool", {"tool": "get_ticket", "arguments": {"ticket_id": u2}}, timestamp="t2"),
                Event(2, "c3", None, "tool.call", "tool", {"tool": "get_ticket", "arguments": {"ticket_id": u3}}, timestamp="t3"),
            ],
        )
        # Distinct UUID entity IDs are NOT a repeat loop even without extra_semantic_keys.
        self.assertTrue(check_trace_invariants(distinct_trace)[0]["passed"])

        # Identical UUID arguments across 3 consecutive calls ARE a repeat loop.
        same_trace = _trace(
            "t-same",
            [
                Event(0, "c1", None, "tool.call", "tool", {"tool": "get_ticket", "arguments": {"ticket_id": u1}}, timestamp="t1"),
                Event(1, "c2", None, "tool.call", "tool", {"tool": "get_ticket", "arguments": {"ticket_id": u1}}, timestamp="t2"),
                Event(2, "c3", None, "tool.call", "tool", {"tool": "get_ticket", "arguments": {"ticket_id": u1}}, timestamp="t3"),
            ],
        )
        loop_checks = check_trace_invariants(same_trace)
        self.assertEqual(loop_checks[0]["name"], "repeat_tool_loop")
        self.assertFalse(loop_checks[0]["passed"])
        self.assertEqual(loop_checks[0]["event_ids"], ["c1", "c2", "c3"])
        self.assertEqual(loop_checks[0]["severity"], "warning")

    def test_replace_hunk_preserves_earliest_divergence_index(self) -> None:
        base = _trace(
            "b-hunk",
            [
                Event(0, "b0", None, "tool.call", "tool", {"tool": "read_order"}),
                Event(1, "b1", None, "agent.message", "prompt", {"text": "old"}),
            ],
            version="v1",
        )
        cand = _trace(
            "c-hunk",
            [
                Event(0, "c0", None, "assistant.message", "prompt", {"text": "new"}),
            ],
            version="v2",
        )
        diff = diff_traces(base, cand)
        self.assertIsNotNone(diff.first_divergence)
        assert diff.first_divergence is not None
        self.assertEqual(diff.first_divergence.event_diff.kind, "removed")
        self.assertEqual(diff.first_divergence.event_diff.baseline_index, 0)

    def test_reminder_wrappers_do_not_swallow_real_user_text_between_them(self) -> None:
        base = _trace(
            "b-rem",
            [Event(0, "u0", None, "user.message", "prompt", {"text": "<system-reminder>a</system-reminder>\nreal action A\n<system-reminder>b</system-reminder>"})],
            version="v1",
        )
        cand = _trace(
            "c-rem",
            [Event(0, "u0", None, "user.message", "prompt", {"text": "<system-reminder>a</system-reminder>\nreal action B\n<system-reminder>b</system-reminder>"})],
            version="v2",
        )
        diff = diff_traces(base, cand)
        self.assertIsNotNone(diff.first_divergence)
        self.assertIsNotNone(diff.first_behavioral_divergence)

    def test_short_tool_name_handles_underscores_in_mcp_server_name(self) -> None:
        from trace_attribution.invariants import short_tool_name

        self.assertEqual(short_tool_name("mcp__refund_ops__get_ticket"), "get_ticket")
        self.assertEqual(short_tool_name("mcp__refund__get_order"), "get_order")
        trace = _trace(
            "t-mcp-us",
            [Event(0, "e1", None, "tool.call", "tool", {"tool": "mcp__refund_ops__get_ticket"})],
        )
        checks = {
            c["name"]: c
            for c in check_trace_invariants(
                trace,
                rules={"must_call": ["get_ticket"], "must_not_call": ["get_ticket"]},
            )
        }
        self.assertTrue(checks["must_call:get_ticket"]["passed"])
        self.assertFalse(checks["must_not_call:get_ticket"]["passed"])

    def test_step_and_token_spikes_and_missing_usage_handling(self) -> None:
        base_small = _trace(
            "b-small",
            [Event(0, "g0", None, "model.generation", "prompt", {})],
        )
        cand_small = _trace(
            "c-small",
            [
                Event(0, "g0", None, "model.generation", "prompt", {}),
                Event(1, "c0", None, "tool.call", "tool", {"tool": "a"}),
            ],
        )
        alerts_small = check_pair_spikes(base_small, cand_small)
        self.assertEqual([a["name"] for a in alerts_small], ["step_count_spike"])
        self.assertTrue(alerts_small[0]["passed"])

        base_big = _trace(
            "b-big",
            [
                Event(0, "g0", None, "model.generation", "prompt", {}, usage={"input_tokens": 100, "output_tokens": 50}),
                Event(1, "c0", None, "tool.call", "tool", {"tool": "a"}),
            ],
        )
        cand_big = _trace(
            "c-big",
            [
                Event(0, "g0", None, "model.generation", "prompt", {}, usage={"input_tokens": 600, "output_tokens": 200}),
                Event(1, "c0", None, "tool.call", "tool", {"tool": "a"}),
                Event(2, "c1", None, "tool.call", "tool", {"tool": "b"}),
                Event(3, "c2", None, "tool.call", "tool", {"tool": "c"}),
                Event(4, "c3", None, "tool.call", "tool", {"tool": "d"}),
            ],
        )
        alerts_big = {a["name"]: a for a in check_pair_spikes(base_big, cand_big)}
        self.assertFalse(alerts_big["step_count_spike"]["passed"])
        self.assertFalse(alerts_big["token_usage_spike"]["passed"])


class TestWilsonCIAndGateIntegration(unittest.TestCase):
    def test_wilson_ci_and_small_sample_warning(self) -> None:
        self.assertEqual(wilson_ci_95(1, 1), [0.2065, 1.0])
        self.assertEqual(wilson_ci_95(2, 2), [0.3424, 1.0])
        m_small = compute_task_metrics(
            "t1",
            [RunResult("t1", "v1", 0, True), RunResult("t1", "v1", 1, False)],
        )
        self.assertEqual(m_small.wilson_ci_95, [0.0945, 0.9055])
        self.assertIsNotNone(m_small.sample_size_warning)

        m_ok = compute_task_metrics(
            "t1",
            [RunResult("t1", "v1", i, True) for i in range(5)],
        )
        self.assertIsNone(m_ok.sample_size_warning)
        self.assertEqual(m_ok.wilson_ci_95, [0.5655, 1.0])

    def test_cli_and_assemble_warning_default_vs_blocking(self) -> None:
        base = _trace(
            "b0",
            [
                Event(0, "bp", None, "prompt.system", "prompt", {"persona_prefix": "v1"}),
                Event(1, "bt", None, "tool.call", "tool", {"tool": "read_ticket", "arguments": {"id": "1"}}),
            ],
            version="v1",
            passed=True,
        )
        cand = _trace(
            "c0",
            [
                Event(0, "cp", None, "prompt.system", "prompt", {"persona_prefix": "v2"}),
                Event(1, "ct1", None, "tool.call", "tool", {"tool": "read_ticket", "arguments": {"id": "1"}}),
                Event(2, "ct2", None, "tool.call", "tool", {"tool": "read_ticket", "arguments": {"id": "1"}}),
                Event(3, "ct3", None, "tool.call", "tool", {"tool": "read_ticket", "arguments": {"id": "1"}}),
            ],
            version="v2",
            passed=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            b_path = tmp_dir / "b.json"
            c_path = tmp_dir / "c.json"
            inv_warn_path = tmp_dir / "inv_warn.json"
            inv_block_path = tmp_dir / "inv_block.json"
            b_path.write_text(json.dumps(base.to_dict()), encoding="utf-8")
            c_path.write_text(json.dumps(cand.to_dict()), encoding="utf-8")
            inv_warn_path.write_text(json.dumps({"must_call": ["check_policy"]}), encoding="utf-8")
            inv_block_path.write_text(json.dumps({"must_call": ["check_policy"], "blocking": True}), encoding="utf-8")

            # compare default warning-only returns 0 and includes behavioral divergence + diagnostics.
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_warn = cli.main(
                    ["compare", "--baseline", str(b_path), "--candidate", str(c_path), "--invariants", str(inv_warn_path), "--json"]
                )
            self.assertEqual(rc_warn, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["first_divergence"]["event_diff"]["baseline_event"]["type"], "prompt.system")
            self.assertEqual(out["first_behavioral_divergence"]["kind"], "added")

            # --fail-on-invariants or blocking=true returns 1.
            buf_blk = io.StringIO()
            with redirect_stdout(buf_blk):
                rc_blk = cli.main(
                    ["compare", "--baseline", str(b_path), "--candidate", str(c_path), "--invariants", str(inv_block_path), "--json"]
                )
            self.assertEqual(rc_blk, 1)

            # assemble_experiment warning-only passes gate; blocking fails gate.
            exp_dir = tmp_dir / "exp"
            (exp_dir / "runs").mkdir(parents=True)
            (exp_dir / "experiment.meta.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "exp",
                        "title": "Inv test",
                        "created_at": "2026-12-30T00:00:00Z",
                        "status": "completed",
                        "provenance": {},
                        "config": {"trials": 1, "baseline_version": "v1", "candidate_version": "v2"},
                        "tasks": [{"id": "task-1", "split": "challenge"}],
                    }
                ),
                encoding="utf-8",
            )
            (exp_dir / "runs" / "b0.json").write_text(json.dumps(base.to_dict()), encoding="utf-8")
            (exp_dir / "runs" / "c0.json").write_text(json.dumps(cand.to_dict()), encoding="utf-8")

            b_warn = assemble_experiment(exp_dir, invariants={"must_call": ["check_policy"]})
            self.assertTrue(b_warn["metrics"]["gate"]["passed"])
            self.assertEqual(b_warn["diagnostics_summary"]["repeat_loop_count"], 1)
            self.assertGreaterEqual(b_warn["diagnostics_summary"]["invariant_warning_count"], 2)

            b_block = assemble_experiment(exp_dir, invariants={"must_call": ["check_policy"], "blocking": True})
            self.assertFalse(b_block["metrics"]["gate"]["passed"])
            self.assertEqual(b_block["diagnostics_summary"]["invariant_blocking_failure_count"], 1)

            b_force = assemble_experiment(exp_dir, fail_on_invariants=True)
            self.assertFalse(b_force["metrics"]["gate"]["passed"])
            self.assertGreaterEqual(b_force["diagnostics_summary"]["invariant_blocking_failure_count"], 1)


if __name__ == "__main__":
    unittest.main()
