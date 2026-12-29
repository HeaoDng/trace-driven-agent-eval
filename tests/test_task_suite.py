"""Tests for generic task-suite decoupling, custom MCP config, semantic keys, and regrade fallback."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trace_attribution import cli, live_runner
from trace_attribution.diff_engine import diff_traces
from trace_attribution.experiments import assemble_experiment
from trace_attribution.regrade import regrade_experiment
from trace_attribution.schema import Event, Trace
from trace_attribution.task_suite import (
    McpServerConfig,
    TaskSuiteError,
    default_summarize_final_state,
    extract_suite_meta,
    load_task_suite,
    resolve_mcp_config,
)


def _canonical_sha256(value: object) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def _write_ticket_suite(directory: Path, *, with_mcp: bool = False, extra_code: str = "") -> Path:
    suite_path = directory / "ticket_suite.py"
    mcp_block = ""
    if with_mcp:
        server_path = directory / "fake_ticket_mcp.py"
        server_path.write_text("# placeholder stdio MCP server\n", encoding="utf-8")
        mcp_block = textwrap.dedent(
            f"""
            MCP_SERVER = {{
                "name": "tickets",
                "script_path": {str(server_path)!r},
                "state_env": "TICKET_STATE_PATH",
                "audit_env": "TICKET_AUDIT_PATH",
                "env": {{"TICKET_MODE": "sandbox"}},
                "tool_call_timeout_ms": 12000,
                "startup_timeout_ms": 8000,
                "close_timeout_ms": 3000,
            }}
            """
        ).strip()
    body = textwrap.dedent(
        f"""
        from __future__ import annotations
        from dataclasses import dataclass

        DEFAULT_TITLE = "Support ticket triage evaluation"
        BASELINE_VERSION = "triage@v1.0"
        CANDIDATE_VERSION = "triage@v1.1"
        GRADER_VERSION = "triage-graders@v1.0"
        GRADER_REVISION = "1.0"
        PROMPT_VERSIONS = {{
            "baseline": "Handle the support ticket.",
            "candidate": "Read ticket status before escalating.",
        }}
        AGENT_VERSIONS = {{
            "baseline": BASELINE_VERSION,
            "candidate": CANDIDATE_VERSION,
        }}
        SEMANTIC_VALUE_KEYS = ("ticket_id", "pr_number")

        def build_change_manifest(harness_version: str) -> dict:
            return {{
                "baseline_version": BASELINE_VERSION,
                "candidate_version": CANDIDATE_VERSION,
                "items": [
                    {{
                        "category": "prompt",
                        "target": "system-prompt.personaPrefix",
                        "summary": "Require reading ticket status first.",
                        "before": PROMPT_VERSIONS["baseline"],
                        "after": PROMPT_VERSIONS["candidate"],
                    }}
                ],
                "metadata": {{"harness": "deepseek-harness", "harness_version": harness_version}},
            }}

        @dataclass(frozen=True)
        class TicketTask:
            id: str
            title: str
            description: str
            split: str

            def load_snapshot(self) -> dict:
                return {{
                    "snapshot_id": "ticket-snap-1",
                    "tickets": [{{"ticket_id": "TK-1", "status": "open"}}],
                    "comments": [],
                }}

            def grader(self, final_state: dict, tool_audit: list, final_response: str) -> dict:
                passed = "escalated" in final_response.lower()
                return {{
                    "passed": passed,
                    "assertions": [
                        {{
                            "name": "mentions_escalated",
                            "passed": passed,
                            "expected": "escalated",
                            "actual": final_response,
                        }}
                    ],
                }}

        TASKS = (
            TicketTask(
                id="triage-open-ticket",
                title="Triage open ticket",
                description="Check ticket TK-1 and respond.",
                split="challenge",
            ),
        )
        TASKS_BY_ID = {{t.id: t for t in TASKS}}
        """
    ).lstrip()
    parts = [body]
    if mcp_block:
        parts.append(mcp_block + "\n")
    if extra_code:
        parts.append(extra_code + "\n")
    suite_path.write_text("\n".join(parts), encoding="utf-8")
    return suite_path


class TestTaskSuiteDecoupling(unittest.TestCase):
    def test_bundled_refund_suite_satisfies_generic_contract(self) -> None:
        suite = load_task_suite(require_runner=True)
        mcp_cfg = resolve_mcp_config(suite, check_script_exists=True)
        self.assertIsNotNone(mcp_cfg)
        assert mcp_cfg is not None
        self.assertEqual(mcp_cfg.name, "refund")
        self.assertEqual(mcp_cfg.state_env, "REFUND_STATE_PATH")
        self.assertEqual(mcp_cfg.audit_env, "REFUND_RUN_LOG_PATH")
        meta = extract_suite_meta(suite)
        self.assertEqual(meta["mcp_server_name"], "refund")
        self.assertEqual(meta["semantic_value_keys"], ["order_id", "refund_id"])
        self.assertTrue(callable(getattr(suite, "summarize_final_state", None)))
        self.assertTrue(callable(getattr(suite, "reconstruct_evidence_from_trace", None)))

    def test_custom_non_refund_suite_with_and_without_mcp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tool_free_path = _write_ticket_suite(tmp_dir, with_mcp=False)
            suite = load_task_suite(tool_free_path, require_runner=True)
            self.assertIsNone(resolve_mcp_config(suite, check_script_exists=True))
            meta = extract_suite_meta(suite)
            self.assertEqual(meta["suite_name"], "ticket_suite.py")
            self.assertIsNone(meta["mcp_server_name"])
            self.assertEqual(meta["semantic_value_keys"], ["pr_number", "ticket_id"])
            self.assertEqual(meta["default_title"], "Support ticket triage evaluation")

            no_mcp_patch = live_runner.build_cordis_patch_yaml(
                persona_prefix="Read ticket status.",
                sessions_dir=tmp_dir / "sessions",
                mcp_server=None,
            )
            self.assertNotIn("dsh-mcp-client", no_mcp_patch)
            self.assertNotIn("- insert:", no_mcp_patch)

            with_mcp_path = _write_ticket_suite(tmp_dir, with_mcp=True)
            suite_mcp = load_task_suite(with_mcp_path, require_runner=True)
            mcp_cfg = resolve_mcp_config(suite_mcp, check_script_exists=True)
            assert mcp_cfg is not None
            mcp_patch = live_runner.build_cordis_patch_yaml(
                persona_prefix="Read ticket status.",
                sessions_dir=tmp_dir / "sessions",
                mcp_server=mcp_cfg,
                state_path=tmp_dir / "state.json",
                audit_log_path=tmp_dir / "audit.jsonl",
            )
            self.assertIn("mcp-tickets-sandbox", mcp_patch)
            self.assertIn('serverName: "tickets"', mcp_patch)
            self.assertIn("TICKET_STATE_PATH:", mcp_patch)
            self.assertIn("TICKET_AUDIT_PATH:", mcp_patch)
            self.assertIn('TICKET_MODE: "sandbox"', mcp_patch)
            self.assertIn("toolCallTimeoutMs: 12000", mcp_patch)
            self.assertNotIn("refund", mcp_patch)

    def test_suite_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            missing_tasks = tmp_dir / "missing_tasks.py"
            missing_tasks.write_text("BASELINE_VERSION = 'a'\nCANDIDATE_VERSION = 'b'\n", encoding="utf-8")
            with self.assertRaises(TaskSuiteError):
                load_task_suite(missing_tasks, require_runner=False)

            bad_mcp_path = _write_ticket_suite(
                tmp_dir,
                with_mcp=False,
                extra_code="MCP_SERVER = {'name': 'bad name', 'unknown': 1}\n",
            )
            with self.assertRaises(TaskSuiteError):
                load_task_suite(bad_mcp_path, require_runner=True)

            bad_sem_path = _write_ticket_suite(
                tmp_dir,
                with_mcp=False,
                extra_code="SEMANTIC_VALUE_KEYS = 'ticket_id'\n",
            )
            with self.assertRaises(TaskSuiteError):
                load_task_suite(bad_sem_path, require_runner=True)

            bad_script_path = _write_ticket_suite(
                tmp_dir,
                with_mcp=False,
                extra_code=f"MCP_SERVER = {{'name': 'ghost', 'script_path': {str(tmp_dir / 'missing.py')!r}}}\n",
            )
            with self.assertRaises(FileNotFoundError):
                load_task_suite(bad_script_path, require_runner=True)

            # Grader-only suite (no PROMPT_VERSIONS / TASKS / manifest) is accepted for regrade.
            grader_only = tmp_dir / "grader_only.py"
            grader_only.write_text(
                textwrap.dedent(
                    """
                    class _T:
                        id = "t1"
                        def load_snapshot(self): return {"snapshot_id": "s1"}
                        def grader(self, s, a, r): return {"passed": True, "assertions": []}
                    TASKS_BY_ID = {"t1": _T()}
                    """
                ).lstrip(),
                encoding="utf-8",
            )
            load_task_suite(grader_only, require_runner=False)
            with self.assertRaises(TaskSuiteError):
                load_task_suite(grader_only, require_runner=True)

    def test_default_summarize_final_state_is_domain_agnostic(self) -> None:
        summary = default_summarize_final_state(
            {
                "snapshot_id": "ticket-snap-1",
                "resolved": True,
                "priority": 2,
                "tickets": [{"ticket_id": "TK-1"}],
                "comments": [{"text": "a"}, {"text": "b"}],
                "labels": {"urgent": True},
            }
        )
        self.assertEqual(
            summary,
            {
                "snapshot_id": "ticket-snap-1",
                "resolved": True,
                "priority": 2,
                "collection_counts": {"comments": 2, "labels": 1, "tickets": 1},
            },
        )
        self.assertNotIn("refund_count", summary)

    def test_semantic_value_keys_flow_through_diff_cli_and_assemble(self) -> None:
        uuid_a = "11111111-1111-4111-8111-111111111111"
        uuid_b = "22222222-2222-4222-8222-222222222222"
        base = Trace(
            trace_id="b0",
            task_id="triage-open-ticket",
            agent_version="triage@v1.0",
            trial_index=0,
            passed=True,
            environment_config={},
            events=[
                Event(0, "e1", None, "tool.call", "tool", {"tool": "get_ticket", "ticket_id": uuid_a}),
            ],
            final_state={},
        )
        cand = Trace(
            trace_id="c0",
            task_id="triage-open-ticket",
            agent_version="triage@v1.1",
            trial_index=0,
            passed=True,
            environment_config={},
            events=[
                Event(0, "e2", None, "tool.call", "tool", {"tool": "get_ticket", "ticket_id": uuid_b}),
            ],
            final_state={},
        )

        # Without extra_semantic_keys, UUID values under ticket_id normalize to <UUID>.
        self.assertTrue(diff_traces(base, cand).identical)
        # With extra_semantic_keys=('ticket_id',), the UUID difference is preserved.
        diff_with_key = diff_traces(base, cand, extra_semantic_keys=("ticket_id",))
        self.assertFalse(diff_with_key.identical)
        self.assertIsNotNone(diff_with_key.first_divergence)

        # Same propagation through CLI compare --semantic-keys.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            b_path = tmp_dir / "base.json"
            c_path = tmp_dir / "cand.json"
            b_path.write_text(json.dumps(base.to_dict()), encoding="utf-8")
            c_path.write_text(json.dumps(cand.to_dict()), encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(
                    [
                        "compare",
                        "--baseline",
                        str(b_path),
                        "--candidate",
                        str(c_path),
                        "--semantic-keys",
                        "ticket_id",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertFalse(parsed["identical"])

            # Same propagation through experiments.assemble_experiment reading meta.config.semantic_value_keys.
            exp_dir = tmp_dir / "exp"
            (exp_dir / "runs").mkdir(parents=True)
            (exp_dir / "experiment.meta.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "exp",
                        "title": "Ticket exp",
                        "created_at": "2026-12-29T00:00:00Z",
                        "status": "completed",
                        "provenance": {},
                        "config": {
                            "trials": 1,
                            "baseline_version": "triage@v1.0",
                            "candidate_version": "triage@v1.1",
                            "semantic_value_keys": ["ticket_id"],
                        },
                        "tasks": [{"id": "triage-open-ticket", "split": "challenge"}],
                    }
                ),
                encoding="utf-8",
            )
            (exp_dir / "runs" / "b0.json").write_text(json.dumps(base.to_dict()), encoding="utf-8")
            (exp_dir / "runs" / "c0.json").write_text(json.dumps(cand.to_dict()), encoding="utf-8")
            bundle = assemble_experiment(exp_dir)
            self.assertFalse(bundle["comparisons"][0]["diff"]["identical"])

    def test_regrade_non_refund_suite_with_and_without_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            suite_path = _write_ticket_suite(tmp_dir, with_mcp=False)
            suite = load_task_suite(suite_path, require_runner=True)
            task = suite.TASKS_BY_ID["triage-open-ticket"]
            snap = task.load_snapshot()
            snap_digest = _canonical_sha256(snap)

            exp_dir = tmp_dir / "exp"
            (exp_dir / "runs").mkdir(parents=True)
            (exp_dir / "evidence").mkdir(parents=True)
            (exp_dir / "experiment.meta.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "exp",
                        "title": "Ticket exp",
                        "created_at": "2026-12-29T00:00:00Z",
                        "updated_at": "2026-12-29T00:00:00Z",
                        "status": "completed",
                        "config": {
                            "trials": 1,
                            "baseline_version": "triage@v1.0",
                            "candidate_version": "triage@v1.1",
                        },
                        "tasks": [{"id": task.id, "split": task.split}],
                        "pass_count": 0,
                    }
                ),
                encoding="utf-8",
            )

            ev_trace = Trace(
                trace_id="t0",
                task_id=task.id,
                agent_version="triage@v1.0",
                trial_index=0,
                passed=False,
                environment_config={},
                events=[],
                final_state=default_summarize_final_state(snap),
                metadata={
                    "final_response": "Ticket TK-1 escalated to L2.",
                    "evidence_path": "evidence/t0.json",
                    "grader": {"passed": False, "assertions": []},
                    "provenance": {"grader_version": "triage-graders@v0.9"},
                },
            )
            (exp_dir / "runs" / "t0.json").write_text(json.dumps(ev_trace.to_dict()), encoding="utf-8")
            (exp_dir / "evidence" / "t0.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "trace_id": "t0",
                        "task_id": task.id,
                        "agent_version": "triage@v1.0",
                        "trial_index": 0,
                        "recorded_at": "2026-12-29T00:00:00Z",
                        "is_infra_error": False,
                        "final_state": snap,
                        "tool_audit": [],
                        "final_response": "Ticket TK-1 escalated to L2.",
                        "provenance": {
                            "final_state_sha256": _canonical_sha256(snap),
                            "tool_audit_sha256": _canonical_sha256([]),
                            "audit_entry_count": 0,
                            "snapshot_digest": snap_digest,
                        },
                    }
                ),
                encoding="utf-8",
            )

            report_ok = regrade_experiment(exp_dir, write=False, tasks_file=suite_path)
            self.assertEqual(report_ok["status"], "dry_run")
            self.assertEqual(report_ok["runs"][0]["evidence_source"], "independent_runtime_audit")
            self.assertTrue(report_ok["runs"][0]["new_passed"])

            # Without independent evidence, non-refund suite must report ungradable.
            no_ev_dir = tmp_dir / "exp_no_ev"
            (no_ev_dir / "runs").mkdir(parents=True)
            bare_trace = Trace(
                trace_id="t1",
                task_id=task.id,
                agent_version="triage@v1.0",
                trial_index=0,
                passed=False,
                environment_config={},
                events=[],
                final_state=default_summarize_final_state(snap),
                metadata={"final_response": "Ticket TK-1 escalated to L2."},
            )
            (no_ev_dir / "runs" / "t1.json").write_text(json.dumps(bare_trace.to_dict()), encoding="utf-8")
            report_missing = regrade_experiment(no_ev_dir, write=False, tasks_file=suite_path)
            self.assertEqual(report_missing["status"], "ungradable")
            self.assertIn("reconstruct_evidence_from_trace", report_missing["runs"][0]["ungradable_reasons"][0])

    def test_resume_validates_new_suite_metadata_while_accepting_legacy_meta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            suite_path = _write_ticket_suite(tmp_dir, with_mcp=False)
            suite = load_task_suite(suite_path, require_runner=True)
            suite_meta = extract_suite_meta(suite)
            exp_dir = tmp_dir / "exp"
            (exp_dir / "runs").mkdir(parents=True)
            (exp_dir / "raw").mkdir(parents=True)
            (exp_dir / "evidence").mkdir(parents=True)
            (exp_dir / "manifest.json").write_text(
                json.dumps(suite.build_change_manifest("0.2.2")),
                encoding="utf-8",
            )
            base_meta = {
                "schema_version": 1,
                "id": "exp",
                "title": "Ticket exp",
                "created_at": "2026-12-29T00:00:00Z",
                "updated_at": "2026-12-29T00:00:00Z",
                "status": "failed",
                "provenance": {
                    "kind": "live_model",
                    "harness": "deepseek-harness",
                    "harness_version": "0.2.2",
                    "model": "test-model",
                    "provider": live_runner.DEFAULT_PROVIDER_LABEL,
                },
                "config": {
                    "trials": 1,
                    "baseline_version": suite.BASELINE_VERSION,
                    "candidate_version": suite.CANDIDATE_VERSION,
                    "versions": ["baseline", "candidate"],
                    "task_ids": ["triage-open-ticket"],
                    "sampling": live_runner._build_sampling_config(1024),
                },
                "tasks": [
                    {
                        "id": "triage-open-ticket",
                        "title": "Triage open ticket",
                        "description": "Check ticket TK-1 and respond.",
                        "split": "challenge",
                    }
                ],
            }
            meta_path = exp_dir / "experiment.meta.json"
            meta_path.write_text(json.dumps(base_meta), encoding="utf-8")

            # Legacy meta omitting suite_name / mcp_server_name / semantic_value_keys / suite_sha256 is accepted.
            resumed = live_runner._validate_and_load_existing_experiment(
                output_dir=exp_dir,
                suite=suite,
                harness_version="0.2.2",
                requested_experiment_id=None,
                requested_title=None,
                requested_trials=None,
                requested_task_ids=None,
                requested_versions=None,
                requested_model=None,
                requested_max_tokens=None,
                requested_timeout_seconds=None,
            )
            self.assertEqual(resumed["experiment_id"], "exp")

            # Matching new metadata succeeds; mismatch on any of the four keys is rejected.
            for bad_key, bad_val in (
                ("suite_name", "other_suite.py"),
                ("mcp_server_name", "other_mcp"),
                ("semantic_value_keys", ["other_key"]),
                ("suite_sha256", "sha256:mismatch"),
            ):
                bad_meta = json.loads(json.dumps(base_meta))
                bad_meta["config"].update(
                    {
                        "suite_name": suite_meta["suite_name"],
                        "mcp_server_name": suite_meta["mcp_server_name"],
                        "semantic_value_keys": suite_meta["semantic_value_keys"],
                        "suite_sha256": suite_meta["suite_sha256"],
                    }
                )
                bad_meta["config"][bad_key] = bad_val
                meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
                with self.assertRaises(live_runner.ExperimentValidationError, msg=bad_key):
                    live_runner._validate_and_load_existing_experiment(
                        output_dir=exp_dir,
                        suite=suite,
                        harness_version="0.2.2",
                        requested_experiment_id=None,
                        requested_title=None,
                        requested_trials=None,
                        requested_task_ids=None,
                        requested_versions=None,
                        requested_model=None,
                        requested_max_tokens=None,
                        requested_timeout_seconds=None,
                    )

    def test_live_runner_cli_accepts_tasks_file(self) -> None:
        parser = live_runner.build_parser()
        parsed = parser.parse_args(["--output-dir", "out/tmp", "--tasks-file", "custom_suite.py"])
        self.assertEqual(parsed.tasks_file, "custom_suite.py")


if __name__ == "__main__":
    unittest.main()
