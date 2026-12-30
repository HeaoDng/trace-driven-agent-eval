"""Unit and integration tests for Sub-project A (ablation + external cmd runner)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from trace_attribution.ablation import (
    AblationError,
    format_ablation_table,
    parse_ablation_spec,
    resolve_ablation_plan,
    strip_ablation_section,
    strip_all_ablation_markers,
)
from trace_attribution.cli import main as cli_main
from trace_attribution.experiments import assemble_experiment
from trace_attribution.live_runner import build_cordis_patch_yaml, run_ablation_experiment
from trace_attribution.runner_cmd import parse_cmd_stdout, render_cmd_argv
from trace_attribution.task_suite import McpServerConfig, load_task_suite


def _write_ablation_test_suite(suite_path: Path, counter_path: Path, fake_agent_path: Path) -> None:
    fake_agent_path.write_text(
        f'''import json, os, sys
from pathlib import Path

counter = Path({str(counter_path)!r})
count = int(counter.read_text(encoding="utf-8")) if counter.exists() else 0
counter.write_text(str(count + 1), encoding="utf-8")

prompt = Path(os.environ["TRACE_ATTR_PROMPT_FILE"]).read_text(encoding="utf-8")
task_text = Path(os.environ["TRACE_ATTR_TASK_FILE"]).read_text(encoding="utf-8")
state_path = Path(os.environ["TRACE_ATTR_STATE_PATH"])
audit_path = Path(os.environ["TRACE_ATTR_AUDIT_PATH"])
disable_mcp = os.environ.get("TRACE_ATTR_DISABLE_MCP") == "1"
disable_tools = [t for t in os.environ.get("TRACE_ATTR_DISABLE_TOOLS", "").split(",") if t]
mode = os.environ.get("FAKE_MODE", "jsonl")
memory_on = os.environ.get("ENABLE_MEMORY", "1") != "0"

has_unit_rule = "USE_CENTS" in prompt
has_hint = "EXTRA_HINT" in task_text
state = json.loads(state_path.read_text(encoding="utf-8"))
ok = has_unit_rule and (not disable_mcp) and ("check_history" not in disable_tools) and memory_on
state["ok"] = ok
state["has_unit_rule"] = has_unit_rule
state["has_hint"] = has_hint
state["disable_mcp"] = disable_mcp
state["disable_tools"] = disable_tools
state["memory_on"] = memory_on
state_path.write_text(json.dumps(state), encoding="utf-8")
audit_path.write_text(json.dumps({{"tool": "refund_check", "ok": ok}}) + "\\n", encoding="utf-8")

if mode == "plain":
    print(f"plain result ok={{ok}}")
else:
    events = [
        {{"type": "thread.started", "thread_id": "th-1"}},
        {{"type": "item.completed", "item": {{"type": "mcp_tool_call", "tool": "refund_check" if not disable_mcp else "fallback_guess", "arguments": {{"unit": "cents" if has_unit_rule else "yuan"}}}}}},
        {{"type": "item.completed", "item": {{"type": "agent_message", "text": f"done ok={{ok}}"}}}},
        {{"type": "turn.completed", "usage": {{"input_tokens": 12, "output_tokens": 8}}}},
    ]
    for ev in events:
        print(json.dumps(ev))
''',
        encoding="utf-8",
    )

    suite_path.write_text(
        '''from dataclasses import dataclass

BASELINE_VERSION = "demo@v1"
CANDIDATE_VERSION = "demo@v2"
AGENT_VERSIONS = {"baseline": BASELINE_VERSION, "candidate": CANDIDATE_VERSION}
PROMPT_VERSIONS = {
    "baseline": "Base prompt.\\n<!-- ablate:unit_rules -->USE_CENTS<!-- /ablate:unit_rules -->",
    "candidate": "Base prompt.\\n<!-- ablate:unit_rules -->USE_CENTS<!-- /ablate:unit_rules -->",
}
DEFAULT_TITLE = "Ablation test suite"
GRADER_VERSION = "ablation-test@v1"
GRADER_REVISION = "1"
GRADER_SOURCE = "test_suite.py"
DSH_ENABLE_ROWS = ["tool-fs"]
ABLATION_COMPONENTS = {
    "unit_rules": {"kind": "section", "target": "unit_rules", "description": "Unit hint"},
    "history_tool": {"kind": "tool", "target": "check_history", "description": "History lookup tool"},
    "memory": {"kind": "env", "target": "ENABLE_MEMORY", "value": "0", "description": "Memory flag"},
}

def build_change_manifest(harness_version):
    return {
        "baseline_version": BASELINE_VERSION,
        "candidate_version": CANDIDATE_VERSION,
        "items": [{"category": "prompt", "target": "unit_rules", "summary": "demo"}],
        "metadata": {"harness_version": harness_version},
    }

@dataclass
class _Task:
    id: str
    title: str
    description: str
    split: str = "challenge"

    def load_snapshot(self):
        return {"snapshot_id": self.id, "ok": False}

    def grader(self, final_state, tool_audit, final_response):
        passed = bool(final_state.get("ok"))
        return {
            "passed": passed,
            "assertions": [{"name": "ok_flag", "passed": passed, "expected": True, "actual": passed}],
        }

TASKS = [
    _Task(id="t1", title="Task 1", description="Refund 12000 <!-- ablate:task_hint -->EXTRA_HINT<!-- /ablate:task_hint -->"),
    _Task(id="t2", title="Task 2", description="Refund 5000 without hint marker"),
]
TASKS_BY_ID = {t.id: t for t in TASKS}
''',
        encoding="utf-8",
    )


class AblationUnitTests(unittest.TestCase):
    def test_parse_all_five_kinds_and_flags(self) -> None:
        comps = {
            "mem": {"kind": "env", "target": "ENABLE_MEMORY", "value": "0"},
            "rules": {"kind": "section", "target": "unit_rules"},
        }
        self.assertEqual(parse_ablation_spec("mcp").kind, "mcp")
        self.assertEqual(parse_ablation_spec("section:unit_rules").target, "unit_rules")
        self.assertEqual(parse_ablation_spec("tool:search_refund").target, "search_refund")
        env_spec = parse_ablation_spec("env:ENABLE_CACHE=0")
        self.assertEqual((env_spec.kind, env_spec.target, env_spec.value), ("env", "ENABLE_CACHE", "0"))
        self.assertEqual(parse_ablation_spec("dsh_row:tool-fs").target, "tool-fs")
        self.assertEqual(parse_ablation_spec("flag:mem", components=comps).value, "0")
        self.assertEqual(parse_ablation_spec("rules", components=comps).kind, "section")

    def test_rejects_invalid_specs_and_reserved_env(self) -> None:
        for bad in ("", "unknown:x", "section:", "env:PATH=/tmp", "env:OPENROUTER_API_KEY=x", "env:TRACE_ATTR_FOO=1", "env:PYTHONPATH=x", "flag:missing"):
            with self.subTest(bad=bad):
                with self.assertRaises(AblationError):
                    parse_ablation_spec(bad, components={})

    def test_marker_strip_and_balance_checks(self) -> None:
        raw = "Head\n<!-- ablate:rules -->RULE A<!-- /ablate:rules -->\nTail"
        cleaned, count = strip_ablation_section(raw, "rules")
        self.assertEqual(count, 1)
        self.assertNotIn("RULE A", cleaned)
        self.assertIn("Head", cleaned)
        self.assertIn("Tail", cleaned)

        full = strip_all_ablation_markers(raw)
        self.assertIn("RULE A", full)
        self.assertNotIn("<!--", full)

        with self.assertRaises(AblationError):
            strip_ablation_section("<!-- ablate:rules -->unclosed", "rules")
        with self.assertRaises(AblationError):
            strip_ablation_section("<!-- /ablate:rules -->", "rules")

    def test_enforcement_matrix_and_cordis_patch(self) -> None:
        mcp = McpServerConfig(name="refund", script_path=Path(__file__), state_env="S", audit_env="A")
        specs = [
            parse_ablation_spec("mcp"),
            parse_ablation_spec("section:rules"),
            parse_ablation_spec("tool:check_history"),
            parse_ablation_spec("env:ENABLE_MEMORY=0"),
            parse_ablation_spec("dsh_row:tool-fs"),
        ]
        dsh_plan = resolve_ablation_plan(
            specs,
            runner="dsh",
            persona_prefix="A <!-- ablate:rules -->R<!-- /ablate:rules --> B",
            task_texts={"t1": "go"},
            base_mcp=mcp,
            base_disabled_rows=("tool-fs", "tool-pwsh"),
            enabled_rows=("tool-fs",),
        )
        self.assertIsNone(dsh_plan.mcp_server)
        self.assertNotIn("R", dsh_plan.persona_prefix)
        self.assertIn("tool-fs", dsh_plan.disabled_rows)
        by_kind = {item["kind"]: item["enforcement"] for item in dsh_plan.items}
        self.assertEqual(by_kind["mcp"], "runner_enforced")
        self.assertEqual(by_kind["section"], "runner_enforced")
        self.assertEqual(by_kind["dsh_row"], "runner_enforced")
        self.assertEqual(by_kind["tool"], "env_signal")
        self.assertEqual(by_kind["env"], "env_signal")

        with self.assertRaises(AblationError):
            resolve_ablation_plan(
                [parse_ablation_spec("dsh_row:tool-fs")],
                runner="cmd",
                persona_prefix="hi",
                task_texts={"t1": "go"},
                base_mcp=mcp,
                base_disabled_rows=("tool-fs",),
            )

        with self.assertRaises(AblationError):
            resolve_ablation_plan(
                [parse_ablation_spec("section:nonexistent")],
                runner="cmd",
                persona_prefix="no marker here",
                task_texts={"t1": "go"},
                base_mcp=None,
                base_disabled_rows=(),
            )

        patch = build_cordis_patch_yaml(
            persona_prefix="p",
            sessions_dir=Path("."),
            mcp_server=mcp,
            disabled_rows=("tool-pwsh",),
            extra_mcp_env={"ENABLE_MEMORY": "0"},
            disable_tools=("check_history",),
        )
        self.assertNotIn("- id: tool-fs\n  disabled: true", patch)
        self.assertIn('TRACE_ATTR_DISABLE_TOOLS: "check_history"', patch)
        self.assertIn('ENABLE_MEMORY: "0"', patch)

        no_mcp_patch = build_cordis_patch_yaml(
            persona_prefix="p",
            sessions_dir=Path("."),
            mcp_server=None,
            disabled_rows=("tool-pwsh",),
        )
        self.assertNotIn("dsh-mcp-client", no_mcp_patch)


class RunnerCmdAndAblateIntegrationTests(unittest.TestCase):
    def test_render_cmd_argv_and_plain_text_fallback(self) -> None:
        argv = render_cmd_argv(
            'python script.py --prompt "{prompt_file}" --ablate {ablate}',
            {"prompt_file": r"C:\tmp dir\prompt.txt", "ablate": "mcp"},
        )
        self.assertEqual(argv, ["python", "script.py", "--prompt", r"C:\tmp dir\prompt.txt", "--ablate", "mcp"])

        events, raw, sid, final_text, fmt, _ = parse_cmd_stdout(
            ["just plain text output"],
            trace_id="tr-1",
            task_id="t1",
            agent_version="v1",
            trial_index=0,
            outcome="completed",
            error_msg=None,
        )
        self.assertEqual(fmt, "plain_text")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].type, "agent.message")
        self.assertEqual(final_text, "just plain text output")
        self.assertEqual(sid, "cmd-tr-1")
        self.assertEqual(len(raw), 1)

    def test_ablate_reuses_full_once_and_emits_summary_and_paired_bundles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite_path = root / "demo_suite.py"
            counter_path = root / "call_count.txt"
            fake_agent = root / "fake_agent.py"
            _write_ablation_test_suite(suite_path, counter_path, fake_agent)

            out_dir = root / "ablate_out"
            cmd_template = f'"{sys.executable}" "{fake_agent}"'
            summary = run_ablation_experiment(
                output_dir=out_dir,
                tasks_file=suite_path,
                ablate_raw=["flag:unit_rules", "mcp", "flag:memory", "section:task_hint"],
                runner="cmd",
                cmd_template=cmd_template,
                trials=1,
            )

            # 2 tasks * (1 full + 4 ablations) = 10 calls total (full ran ONCE, not 4 times!)
            self.assertEqual(int(counter_path.read_text(encoding="utf-8")), 10)
            self.assertTrue((out_dir / "ablation-summary.json").is_file())
            self.assertEqual(summary["baseline"]["pass_rate"], 1.0)
            self.assertEqual(len(summary["ablations"]), 4)

            by_raw = {row["spec"]["raw"]: row for row in summary["ablations"]}
            self.assertEqual(by_raw["flag:unit_rules"]["enforcement"], "runner_enforced")
            self.assertEqual(by_raw["flag:unit_rules"]["delta_pass_rate"], -1.0)
            self.assertEqual(by_raw["mcp"]["enforcement"], "env_signal")
            self.assertEqual(by_raw["mcp"]["delta_pass_rate"], -1.0)
            self.assertEqual(by_raw["flag:memory"]["enforcement"], "env_signal")
            self.assertEqual(by_raw["flag:memory"]["delta_pass_rate"], -1.0)
            self.assertEqual(by_raw["section:task_hint"]["enforcement"], "runner_enforced")
            self.assertEqual(by_raw["section:task_hint"]["delta_pass_rate"], 0.0)
            self.assertIsNotNone(by_raw["flag:unit_rules"]["first_behavioral_divergence"])

            # Every without-<slug> directory must assemble cleanly with matching id and resolve by id.
            from trace_attribution.experiments import resolve_experiment_dir

            for row in summary["ablations"]:
                exp_path = out_dir / row["experiment_dir"]
                bundle = assemble_experiment(exp_path, write=False)
                self.assertEqual(bundle["status"], "completed")
                self.assertTrue(bundle["metrics"]["complete"])
                self.assertEqual(bundle["id"], row["experiment_dir"])
                self.assertEqual(resolve_experiment_dir(out_dir, bundle["id"]), exp_path.resolve())
                # Ensure JSONL stdout actually parsed via agent_adapter rather than falling back to plain_text.
                for tr in bundle["runs"]:
                    self.assertNotEqual(tr["metadata"].get("adapter_format"), "plain_text", tr["metadata"].get("adapter_meta"))
                    self.assertTrue(any(ev["type"] == "tool.call" for ev in tr["events"]))

            # Legacy meta id differing from directory name must still resolve without 404.
            legacy_dir = out_dir / "legacy-folder"
            legacy_dir.mkdir()
            (legacy_dir / "experiment.meta.json").write_text(
                json.dumps({"schema_version": 1, "id": "parent__legacy-folder"}),
                encoding="utf-8",
            )
            self.assertEqual(resolve_experiment_dir(out_dir, "parent__legacy-folder"), legacy_dir.resolve())

            table = format_ablation_table(summary)
            self.assertIn("runner_enforced", table)
            self.assertIn("env_signal", table)

    def test_cli_ablate_rejects_dsh_row_on_cmd_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite_path = root / "demo_suite.py"
            counter_path = root / "call_count.txt"
            fake_agent = root / "fake_agent.py"
            _write_ablation_test_suite(suite_path, counter_path, fake_agent)

            rc = cli_main(
                [
                    "ablate",
                    "--output-dir",
                    str(root / "bad_out"),
                    "--tasks-file",
                    str(suite_path),
                    "--runner",
                    "cmd",
                    "--cmd-template",
                    f'"{sys.executable}" "{fake_agent}"',
                    "--ablate",
                    "dsh_row:tool-fs",
                ]
            )
            self.assertEqual(rc, 1)
            self.assertFalse(counter_path.exists())

    def test_cmd_runner_timeout_and_nonzero_exit(self) -> None:
        from trace_attribution.runner_cmd import run_cmd_subprocess

        with tempfile.TemporaryDirectory() as tmp:
            rc, out, err, timed_out, _ = run_cmd_subprocess(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                cwd=Path(tmp),
                env=dict(__import__("os").environ),
                stdin_text="",
                timeout_seconds=1,
            )
            self.assertTrue(timed_out)
            self.assertNotEqual(rc, 0)

            rc2, out2, err2, timed_out2, _ = run_cmd_subprocess(
                [sys.executable, "-c", "import sys; print('boom', file=sys.stderr); sys.exit(3)"],
                cwd=Path(tmp),
                env=dict(__import__("os").environ),
                stdin_text="",
                timeout_seconds=5,
            )
            self.assertFalse(timed_out2)
            self.assertEqual(rc2, 3)
            self.assertIn("boom", err2)
            self.assertEqual(out2, [])

    def test_cmd_runner_resume_and_ablation_spec_persistence(self) -> None:
        from trace_attribution.live_runner import main as runner_main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite_path = root / "demo_suite.py"
            counter_path = root / "call_count.txt"
            fake_agent = root / "fake_agent.py"
            _write_ablation_test_suite(suite_path, counter_path, fake_agent)

            exp_dir = root / "cmd_exp"
            cmd_template = f'"{sys.executable}" "{fake_agent}"'
            rc1 = runner_main(
                [
                    "--output-dir",
                    str(exp_dir),
                    "--tasks-file",
                    str(suite_path),
                    "--tasks",
                    "t1",
                    "--versions",
                    "baseline,candidate",
                    "--trials",
                    "1",
                    "--runner",
                    "cmd",
                    "--cmd-template",
                    cmd_template,
                    "--ablate",
                    "flag:unit_rules",
                ]
            )
            self.assertEqual(rc1, 0)
            self.assertEqual(int(counter_path.read_text(encoding="utf-8")), 2)

            # Remove one completed candidate run and resume without passing --ablate.
            cand_runs = list((exp_dir / "runs").glob("*__candidate__*.json"))
            self.assertEqual(len(cand_runs), 1)
            cand_runs[0].unlink()

            rc2 = runner_main(
                [
                    "--output-dir",
                    str(exp_dir),
                    "--tasks-file",
                    str(suite_path),
                    "--runner",
                    "cmd",
                    "--cmd-template",
                    cmd_template,
                    "--resume",
                ]
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(int(counter_path.read_text(encoding="utf-8")), 3)
            re_run = json.loads(list((exp_dir / "runs").glob("*__candidate__*.json"))[0].read_text(encoding="utf-8"))
            self.assertEqual(re_run["metadata"]["ablation"]["specs"], ["flag:unit_rules"])

            # Mismatched --ablate on --resume must fail fast.
            with self.assertRaises(SystemExit):
                runner_main(
                    [
                        "--output-dir",
                        str(exp_dir),
                        "--tasks-file",
                        str(suite_path),
                        "--runner",
                        "cmd",
                        "--cmd-template",
                        cmd_template,
                        "--ablate",
                        "mcp",
                        "--resume",
                    ]
                )

    def test_cli_ablate_returns_exit_1_on_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite_path = root / "demo_suite.py"
            counter_path = root / "call_count.txt"
            slow_agent = root / "slow_agent.py"
            _write_ablation_test_suite(suite_path, counter_path, slow_agent)
            slow_agent.write_text("import time\ntime.sleep(3)\n", encoding="utf-8")

            out_dir = root / "timeout_out"
            rc = cli_main(
                [
                    "ablate",
                    "--output-dir",
                    str(out_dir),
                    "--tasks-file",
                    str(suite_path),
                    "--tasks",
                    "t1",
                    "--runner",
                    "cmd",
                    "--cmd-template",
                    f'"{sys.executable}" "{slow_agent}"',
                    "--ablate",
                    "mcp",
                    "--timeout-seconds",
                    "1",
                ]
            )
            self.assertEqual(rc, 1)
            summary = json.loads((out_dir / "ablation-summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "failed")
            self.assertGreater(summary["infra_error_count"], 0)

    def test_suite_optional_hooks_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite_path = root / "demo_suite.py"
            _write_ablation_test_suite(suite_path, root / "c.txt", root / "f.py")
            suite = load_task_suite(suite_path, require_runner=True)
            self.assertEqual(suite.DSH_ENABLE_ROWS, ["tool-fs"])
            self.assertIn("memory", suite.ABLATION_COMPONENTS)


if __name__ == "__main__":
    unittest.main()
