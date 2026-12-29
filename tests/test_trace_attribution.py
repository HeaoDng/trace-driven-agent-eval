"""Unit and CLI integration tests against the canonical src/trace_attribution API."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from codecs import BOM_UTF8
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import trace_attribution
from trace_attribution import (
    ChangeItem,
    ChangeManifest,
    Event,
    RunResult,
    Trace,
    attribute_divergence,
    check_regression_gate,
    compare_runs,
    compute_case_digest,
    compute_task_metrics,
    diff_traces,
    evaluate_promotion,
    load_latest_regression_cases,
    pass_at_1,
    pass_at_k,
    pass_pow_k,
    promote_case,
    verify_store_integrity,
)
from trace_attribution.cli import main as cli_main
from trace_attribution.evalset_manager import REVISIONS_FILENAME
from trace_attribution.langfuse_adapter import convert_langfuse_export, load_langfuse_trace
from trace_attribution.schema import ATTRIBUTION_CATEGORIES, CHANGE_CATEGORIES
from trace_attribution.io import (
    load_manifest,
    load_run_results,
    load_trace,
    read_json,
    read_jsonl,
    redact_text,
    redact_value,
)

FIXTURES = _PROJECT_ROOT / "examples" / "fixtures"


class TestPackageLayoutAndAPI(unittest.TestCase):
    def test_imports_from_src_package_only(self) -> None:
        pkg_path = Path(trace_attribution.__file__).resolve()
        self.assertTrue(pkg_path.is_relative_to(_SRC_DIR / "trace_attribution"))
        self.assertFalse((_PROJECT_ROOT / "trace_attribution").exists())
        self.assertTrue(hasattr(trace_attribution, "attribute_divergence"))
        self.assertFalse(hasattr(trace_attribution, "attribute_diff"))


class TestDiffAndAttribution(unittest.TestCase):
    def _make_trace(
        self,
        *,
        task_id: str,
        version: str,
        events: list[Event],
        env: dict | None = None,
        final_state: dict | None = None,
        passed: bool = True,
        error: str | None = None,
    ) -> Trace:
        return Trace(
            trace_id=f"tr-{task_id}-{version}",
            task_id=task_id,
            agent_version=version,
            environment_config=env or {"sandbox": "local"},
            events=events,
            final_state=final_state or {"ok": passed},
            passed=passed,
            error=error,
        )

    def test_tool_param_change_attributed_to_action(self) -> None:
        base = self._make_trace(
            task_id="refund-param",
            version="v1",
            passed=False,
            events=[
                Event(1, "b1", None, "model.decision", "prompt", {"plan": "refund"}),
                Event(2, "b2", "b1", "tool.call", "action", {"tool": "refund_payment", "args": {"order_id": "ORD-1", "amount": 50}}),
                Event(3, "b3", "b2", "tool.result", "action", {"refund_count": 2}, outcome="error"),
            ],
            final_state={"refund_count": 2, "invariant_ok": False},
        )
        cand = self._make_trace(
            task_id="refund-param",
            version="v2",
            passed=True,
            events=[
                Event(1, "c1", None, "model.decision", "prompt", {"plan": "refund"}),
                Event(
                    2,
                    "c2",
                    "c1",
                    "tool.call",
                    "action",
                    {"tool": "refund_payment", "args": {"order_id": "ORD-1", "amount": 50, "idempotency_key": "idem-ord-1"}},
                ),
                Event(3, "c3", "c2", "tool.result", "action", {"refund_count": 1}, outcome="ok"),
            ],
            final_state={"refund_count": 1, "invariant_ok": True},
        )
        manifest = ChangeManifest(
            baseline_version="v1",
            candidate_version="v2",
            items=[ChangeItem("action", "refund_payment", "Require idempotency_key argument on refund_payment")],
        )

        diff = diff_traces(base, cand)
        self.assertIsNotNone(diff.first_divergence)
        assert diff.first_divergence is not None
        self.assertEqual(diff.first_divergence.kind, "changed")
        self.assertEqual(diff.first_divergence.baseline_index, 1)
        self.assertIn("payload.args", diff.first_divergence.event_diff.field_diffs)

        attr = attribute_divergence(diff, manifest)
        self.assertEqual(attr.category, "action")
        self.assertGreaterEqual(attr.confidence, 0.85)
        self.assertTrue(attr.counterfactual_required)
        self.assertEqual(attr.evidence_event_ids, ["b2", "c2"])
        self.assertTrue(any("counterfactual" in r.lower() for r in attr.reasons))

    def test_tool_routing_change_detected(self) -> None:
        base = self._make_trace(
            task_id="route-task",
            version="v1",
            passed=False,
            events=[Event(1, "b1", None, "tool.call", "tool_routing", {"tool": "legacy_refund", "args": {"order_id": "ORD-9"}})],
        )
        cand = self._make_trace(
            task_id="route-task",
            version="v2",
            passed=True,
            events=[Event(1, "c1", None, "tool.call", "tool_routing", {"tool": "safe_refund", "args": {"order_id": "ORD-9"}})],
        )
        manifest = ChangeManifest(
            baseline_version="v1",
            candidate_version="v2",
            items=[ChangeItem("tool_routing", "refund_router", "Route refund requests to safe_refund")],
        )
        diff = diff_traces(base, cand)
        attr = attribute_divergence(diff, manifest)
        self.assertEqual(attr.category, "tool_routing")
        self.assertTrue(attr.counterfactual_required)
        self.assertIn("b1", attr.evidence_event_ids)
        self.assertIn("c1", attr.evidence_event_ids)

    def test_context_change_attribution(self) -> None:
        base = self._make_trace(
            task_id="ctx-task",
            version="v1",
            passed=False,
            events=[
                Event(1, "b1", None, "prompt.load", "prompt", {"text": "Answer using policy."}),
                Event(2, "b2", "b1", "context.retrieval", "context", {"chunks": ["old policy v1"]}),
            ],
        )
        cand = self._make_trace(
            task_id="ctx-task",
            version="v2",
            passed=True,
            events=[
                Event(1, "c1", None, "prompt.load", "prompt", {"text": "Answer using policy."}),
                Event(2, "c2", "c1", "context.retrieval", "context", {"chunks": ["updated policy v2"]}),
            ],
        )
        manifest = ChangeManifest(
            baseline_version="v1",
            candidate_version="v2",
            items=[ChangeItem("context", "policy_retrieval", "Refresh policy chunks to v2")],
        )
        diff = diff_traces(base, cand)
        attr = attribute_divergence(diff, manifest)
        self.assertEqual(attr.category, "context")
        self.assertGreaterEqual(attr.confidence, 0.85)
        self.assertTrue(attr.counterfactual_required)
        self.assertEqual(attr.evidence_event_ids, ["b2", "c2"])

    def test_taxonomy_excludes_memory_category(self) -> None:
        self.assertEqual(len(CHANGE_CATEGORIES), 6)
        self.assertEqual(len(ATTRIBUTION_CATEGORIES), 8)
        self.assertNotIn("memory", CHANGE_CATEGORIES)
        self.assertNotIn("memory", ATTRIBUTION_CATEGORIES)
        with self.assertRaises(ValueError):
            ChangeItem.from_dict({"category": "memory", "target": "mem", "summary": "removed"})

    def test_persistent_memory_change_maps_to_context_category(self) -> None:
        base = self._make_trace(
            task_id="memory-task",
            version="v1",
            passed=False,
            events=[
                Event(
                    1,
                    "bm1",
                    None,
                    "memory.retrieve",
                    "memory",
                    {"memory_ids": ["refund-policy-old"], "query": "refund eligibility"},
                )
            ],
        )
        candidate = self._make_trace(
            task_id="memory-task",
            version="v2",
            passed=True,
            events=[
                Event(
                    1,
                    "cm1",
                    None,
                    "memory.retrieve",
                    "memory",
                    {"memory_ids": ["refund-policy-current"], "query": "refund eligibility"},
                )
            ],
        )
        manifest = ChangeManifest(
            baseline_version="v1",
            candidate_version="v2",
            items=[ChangeItem("context", "refund_memory_index", "Refresh persistent refund memories visible in context")],
        )

        attr = attribute_divergence(diff_traces(base, candidate), manifest)

        self.assertEqual(attr.category, "context")
        self.assertIn("bm1", attr.evidence_event_ids)
        self.assertIn("cm1", attr.evidence_event_ids)
        self.assertTrue(attr.counterfactual_required)

    def test_experience_store_write_is_classified_as_context(self) -> None:
        base = self._make_trace(
            task_id="experience-write-task",
            version="v1",
            passed=False,
            events=[
                Event(
                    1,
                    "be1",
                    None,
                    "experience.write",
                    "experience_store",
                    {"experience_id": "exp-refund-1", "summary": "Check ledger first"},
                )
            ],
        )
        candidate = self._make_trace(
            task_id="experience-write-task",
            version="v2",
            passed=True,
            events=[
                Event(
                    1,
                    "ce1",
                    None,
                    "experience.write",
                    "experience_store",
                    {"experience_id": "exp-refund-1", "summary": "Check current ledger and policy first"},
                )
            ],
        )
        manifest = ChangeManifest(
            baseline_version="v1",
            candidate_version="v2",
            items=[ChangeItem("context", "experience_store", "Persist a refined refund experience visible in trace")],
        )

        attr = attribute_divergence(diff_traces(base, candidate), manifest)

        self.assertEqual(attr.category, "context")
        self.assertTrue(attr.counterfactual_required)

    def test_compiled_skill_with_experience_metadata_stays_skill(self) -> None:
        base = self._make_trace(
            task_id="skill-from-exp",
            version="v1",
            passed=False,
            events=[
                Event(
                    1,
                    "bs1",
                    None,
                    "load_skill",
                    "skill",
                    {"loaded_skill_ids": ["refund-v1"], "source_experience_id": "exp-1"},
                )
            ],
        )
        candidate = self._make_trace(
            task_id="skill-from-exp",
            version="v2",
            passed=True,
            events=[
                Event(
                    1,
                    "cs1",
                    None,
                    "load_skill",
                    "skill",
                    {"loaded_skill_ids": ["refund-v2"], "source_experience_id": "exp-2"},
                )
            ],
        )
        manifest = ChangeManifest(
            baseline_version="v1",
            candidate_version="v2",
            items=[ChangeItem("skill", "refund-v2", "Compile experience into versioned refund skill")],
        )

        attr = attribute_divergence(diff_traces(base, candidate), manifest)

        self.assertEqual(attr.category, "skill")
        self.assertTrue(attr.counterfactual_required)

    def test_prompt_and_skill_attribution(self) -> None:
        base_prompt = self._make_trace(
            task_id="prompt-task",
            version="v1",
            passed=False,
            events=[Event(1, "bp1", None, "system_prompt", "prompt", {"text": "Be terse."})],
        )
        cand_prompt = self._make_trace(
            task_id="prompt-task",
            version="v2",
            passed=True,
            events=[Event(1, "cp1", None, "system_prompt", "prompt", {"text": "Check state before acting."})],
        )
        m_prompt = ChangeManifest("v1", "v2", [ChangeItem("prompt", "system_prompt", "Add safety rule")])
        attr_prompt = attribute_divergence(diff_traces(base_prompt, cand_prompt), m_prompt)
        self.assertEqual(attr_prompt.category, "prompt")
        self.assertTrue(attr_prompt.counterfactual_required)

        base_skill = self._make_trace(
            task_id="skill-task",
            version="v1",
            passed=False,
            events=[Event(1, "bs1", None, "load_skill", "skill", {"loaded_skill_ids": ["refund-v1"]})],
        )
        cand_skill = self._make_trace(
            task_id="skill-task",
            version="v2",
            passed=True,
            events=[Event(1, "cs1", None, "load_skill", "skill", {"loaded_skill_ids": ["refund-v2"]})],
        )
        m_skill = ChangeManifest("v1", "v2", [ChangeItem("skill", "refund-v2", "Load updated refund skill")])
        attr_skill = attribute_divergence(diff_traces(base_skill, cand_skill), m_skill)
        self.assertEqual(attr_skill.category, "skill")
        self.assertTrue(attr_skill.counterfactual_required)

    def test_environment_change_vs_timeout_infra_noise(self) -> None:
        # Environment config mismatch / missing runtime module -> environment
        base_env = self._make_trace(
            task_id="env-task",
            version="v1",
            passed=False,
            env={"python_version": "3.10"},
            events=[Event(1, "be1", None, "sandbox.exec", "environment", {"stderr": "ModuleNotFoundError: foo"}, outcome="error")],
        )
        cand_env = self._make_trace(
            task_id="env-task",
            version="v2",
            passed=True,
            env={"python_version": "3.12"},
            events=[Event(1, "ce1", None, "sandbox.exec", "environment", {"stdout": "ok"}, outcome="ok")],
        )
        m_env = ChangeManifest("v1", "v2", [ChangeItem("environment", "sandbox_image", "Upgrade Python runtime")])
        attr_env = attribute_divergence(diff_traces(base_env, cand_env), m_env)
        self.assertEqual(attr_env.category, "environment")
        self.assertTrue(attr_env.counterfactual_required)

        # Transient gateway timeout (504 / outcome=timeout) -> infra_noise
        base_timeout = self._make_trace(
            task_id="timeout-task",
            version="v1",
            passed=False,
            events=[
                Event(1, "bt1", None, "tool.call", "action", {"tool": "query_balance", "args": {"order_id": "ORD-2"}}),
                Event(2, "bt2", "bt1", "tool.result", "action", {"http_status": 504, "error": "gateway timeout"}, outcome="timeout"),
            ],
        )
        cand_timeout = self._make_trace(
            task_id="timeout-task",
            version="v2",
            passed=True,
            events=[
                Event(1, "ct1", None, "tool.call", "action", {"tool": "query_balance", "args": {"order_id": "ORD-2"}}),
                Event(2, "ct2", "ct1", "tool.result", "action", {"balance": 100}, outcome="ok"),
            ],
        )
        diff_timeout = diff_traces(base_timeout, cand_timeout)
        attr_timeout = attribute_divergence(diff_timeout, manifest=None)
        self.assertEqual(attr_timeout.category, "infra_noise")
        self.assertTrue(attr_timeout.counterfactual_required)
        self.assertIn("bt2", attr_timeout.evidence_event_ids)

    def test_volatile_fields_normalized_and_semantic_idempotency_key_preserved(self) -> None:
        base = self._make_trace(
            task_id="norm-task",
            version="v1",
            events=[
                Event(
                    1,
                    "evt_aaaaaa111",
                    None,
                    "tool.call",
                    "action",
                    {
                        "request_id": "11111111-1111-4111-8111-111111111111",
                        "note": "ran at 2026-12-28T10:00:00Z sess_old1111",
                        "idempotency_key": "550e8400-e29b-41d4-a716-446655440000",
                    },
                    timestamp="2026-12-28T10:00:00Z",
                )
            ],
        )
        cand_same = self._make_trace(
            task_id="norm-task",
            version="v2",
            events=[
                Event(
                    1,
                    "evt_bbbbbb222",
                    None,
                    "tool.call",
                    "action",
                    {
                        "request_id": "22222222-2222-4222-8222-222222222222",
                        "note": "ran at 2026-12-28T10:00:00Z sess_new2222",
                        "idempotency_key": "550e8400-e29b-41d4-a716-446655440000",
                    },
                    timestamp="2026-12-28T12:00:00Z",
                )
            ],
        )
        cand_diff_idem = self._make_trace(
            task_id="norm-task",
            version="v2",
            events=[
                Event(
                    1,
                    "evt_cccccc333",
                    None,
                    "tool.call",
                    "action",
                    {
                        "request_id": "22222222-2222-4222-8222-222222222222",
                        "note": "ran at 2026-12-28T10:00:00Z sess_new2222",
                        "idempotency_key": "660e8400-e29b-41d4-a716-446655440000",
                    },
                    timestamp="2026-12-28T12:00:00Z",
                )
            ],
        )
        self.assertTrue(diff_traces(base, cand_same).identical)
        self.assertFalse(diff_traces(base, cand_diff_idem).identical)

    def test_replace_hunk_does_not_conflate_added_ledger_check_with_duplicate_call(self) -> None:
        base = load_trace(FIXTURES / "refund_baseline_trace.json")
        cand = load_trace(FIXTURES / "refund_candidate_trace.json")
        diff = diff_traces(base, cand)
        self.assertEqual(len(diff.added), 1)
        self.assertEqual(len(diff.removed), 2)
        self.assertEqual(len(diff.changed), 2)
        self.assertEqual(diff.added[0].candidate_event["type"], "ledger.status_check")
        self.assertEqual(diff.removed[0].baseline_event_id, "base-evt-5")
        self.assertEqual(diff.removed[1].baseline_event_id, "base-evt-6")
        self.assertIn("payload.args", diff.changed[0].field_diffs)

        # Force a SequenceMatcher 'replace' hunk via a common trailing event.
        b_rep = self._make_trace(
            task_id="replace-hunk",
            version="v1",
            passed=False,
            events=[
                Event(1, "br1", None, "tool.call", "action", {"tool": "refund_payment"}),
                Event(2, "br2", "br1", "tool.result", "action", {"status": "submitted"}),
                Event(3, "br3", "br2", "tool.call", "action", {"tool": "refund_payment"}),
                Event(4, "br4", "br3", "tool.result", "action", {"status": "duplicate"}, outcome="error"),
                Event(5, "br5", "br4", "final.answer", "assistant", {"text": "done"}),
            ],
        )
        c_rep = self._make_trace(
            task_id="replace-hunk",
            version="v2",
            passed=True,
            events=[
                Event(1, "cr1", None, "ledger.status_check", "action", {"tool": "check_ledger_status"}),
                Event(2, "cr2", "cr1", "tool.call", "action", {"tool": "refund_payment", "idempotency_key": "k1"}),
                Event(3, "cr3", "cr2", "tool.result", "action", {"status": "refunded"}),
                Event(4, "cr4", "cr3", "final.answer", "assistant", {"text": "done"}),
            ],
        )
        d_rep = diff_traces(b_rep, c_rep)
        self.assertEqual(len(d_rep.added), 1)
        self.assertEqual(len(d_rep.removed), 2)
        self.assertEqual(d_rep.added[0].candidate_event["type"], "ledger.status_check")
        self.assertEqual([e.baseline_event_id for e in d_rep.removed], ["br1", "br2"])

    def test_bundled_manifest_and_unknown_signal(self) -> None:
        base = self._make_trace(
            task_id="bundled",
            version="v1",
            passed=False,
            events=[Event(1, "b1", None, "system_prompt", "prompt", {"text": "old"})],
        )
        cand = self._make_trace(
            task_id="bundled",
            version="v2",
            passed=True,
            events=[Event(1, "c1", None, "system_prompt", "prompt", {"text": "new"})],
        )
        bundled = ChangeManifest(
            "v1",
            "v2",
            [
                ChangeItem("prompt", "system_prompt", "Rewrite prompt"),
                ChangeItem("skill", "refund_skill", "Update skill"),
            ],
        )
        attr = attribute_divergence(diff_traces(base, cand), bundled)
        self.assertEqual(attr.category, "prompt")
        self.assertTrue(attr.counterfactual_required)

        base_weak = self._make_trace(
            task_id="weak",
            version="v1",
            passed=False,
            events=[Event(1, "bw1", None, "misc.note", "assistant", {"text": "a"})],
        )
        cand_weak = self._make_trace(
            task_id="weak",
            version="v2",
            passed=True,
            events=[Event(1, "cw1", None, "misc.note", "assistant", {"text": "b"})],
        )
        attr_weak = attribute_divergence(diff_traces(base_weak, cand_weak), manifest=None)
        self.assertEqual(attr_weak.category, "unknown")
        self.assertTrue(attr_weak.counterfactual_required)


class TestMetricsAndRegression(unittest.TestCase):
    def _runs(self, task_id: str, version: str, flags: list[bool], *, is_reg: bool = False) -> list[RunResult]:
        return [
            RunResult(
                task_id=task_id,
                agent_version=version,
                trial_index=i,
                passed=flag,
                is_regression_task=is_reg,
            )
            for i, flag in enumerate(flags)
        ]

    def test_pass_metrics_and_flaky_flag(self) -> None:
        mixed = self._runs("t1", "v1", [True, False, True])
        self.assertTrue(pass_at_1(mixed))
        self.assertTrue(pass_at_k(mixed))
        self.assertFalse(pass_pow_k(mixed))

        m = compute_task_metrics("t1", mixed)
        self.assertEqual(m.k, 3)
        self.assertEqual(m.pass_count, 2)
        self.assertAlmostEqual(m.pass_rate, 0.6667)
        self.assertTrue(m.is_flaky)

        all_pass = self._runs("t2", "v1", [True, True, True])
        self.assertTrue(pass_pow_k(all_pass))
        self.assertFalse(compute_task_metrics("t2", all_pass).is_flaky)

        first_fail = self._runs("t3", "v1", [False, True, True])
        self.assertFalse(pass_at_1(first_fail))
        self.assertTrue(pass_at_k(first_fail))
        self.assertFalse(pass_pow_k(first_fail))

    def test_cross_task_classification_and_regression_gate(self) -> None:
        base = (
            self._runs("t_improved", "v1", [False, True, False])
            + self._runs("t_regressed_pass_pow", "v1", [True, True, True], is_reg=True)
            + self._runs("t_regressed_pass_at_k", "v1", [True, True, False])
            + self._runs("t_stable_pass", "v1", [True, True, True])
            + self._runs("t_stable_fail", "v1", [False, False, False])
            + self._runs("t_flaky", "v1", [True, False, False])
        )
        cand = (
            self._runs("t_improved", "v2", [True, True, True])
            + self._runs("t_regressed_pass_pow", "v2", [True, True, False], is_reg=True)
            + self._runs("t_regressed_pass_at_k", "v2", [False, False, False])
            + self._runs("t_stable_pass", "v2", [True, True, True])
            + self._runs("t_stable_fail", "v2", [False, False, False])
            + self._runs("t_flaky", "v2", [True, True, False])
        )
        comps = compare_runs(base, cand)
        status_by_id = {c.task_id: c.status for c in comps}
        self.assertEqual(status_by_id["t_improved"], "improved")
        self.assertEqual(status_by_id["t_regressed_pass_pow"], "regressed")
        self.assertEqual(status_by_id["t_regressed_pass_at_k"], "regressed")
        self.assertEqual(status_by_id["t_stable_pass"], "stable")
        self.assertEqual(status_by_id["t_stable_fail"], "stable")
        self.assertEqual(status_by_id["t_flaky"], "flaky")

        gate_promoted = check_regression_gate(comps)
        self.assertFalse(gate_promoted.passed)
        self.assertEqual(gate_promoted.regressed_promoted_tasks, ["t_regressed_pass_pow"])
        self.assertEqual(gate_promoted.other_regressed_tasks, ["t_regressed_pass_at_k"])

        # Without promoted regression task failing, default gate allows non-promoted warning,
        # while fail_on_any_regression=True blocks it.
        non_promoted = [c for c in comps if c.task_id != "t_regressed_pass_pow"]
        self.assertTrue(check_regression_gate(non_promoted, fail_on_any_regression=False).passed)
        self.assertFalse(check_regression_gate(non_promoted, fail_on_any_regression=True).passed)


class TestPromotionGateAndIntegrity(unittest.TestCase):
    def _metrics(self, version: str, flags: list[bool]):
        runs = [RunResult("refund-dup", version, i, passed=f) for i, f in enumerate(flags)]
        return compute_task_metrics("refund-dup", runs)

    def _trusted_attr(self):
        return trace_attribution.AttributionResult(
            category="action",
            confidence=0.90,
            evidence_event_ids=["base-evt-3"],
            counterfactual_required=True,
            reasons=["manifest + signal matched under rule-based matching"],
            candidate_categories=["action"],
        )

    def _passing_gate(self):
        return trace_attribution.RegressionGateResult(
            passed=True,
            promoted_task_ids=[],
            regressed_promoted_tasks=[],
            other_regressed_tasks=[],
            improved_tasks=["refund-dup"],
            flaky_tasks=[],
            reasons=[],
        )

    def test_promotion_redaction_idempotent_duplicate_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "store"
            dec1 = promote_case(
                store_dir=store,
                case_id="reg-1",
                task_id="refund-dup",
                case_input={
                    "order_id": "ORD-1",
                    "api_key": "sk-dummy1234567890",
                    "email": "alice@example.com",
                    "phone": "13800138000",
                    "headers": {"Authorization": "Bearer dummy-secret-token"},
                },
                expected_assertions=[{"type": "final_state_eq", "path": "refund_count", "expected": 1}],
                source_trace_id="tr-base-1",
                first_divergence=None,
                attribution=self._trusted_attr(),
                baseline_metrics=self._metrics("v1", [False, True, False]),
                candidate_metrics=self._metrics("v2", [True, True, True]),
                regression_gate=self._passing_gate(),
            )
            self.assertTrue(dec1.promoted)
            self.assertFalse(dec1.duplicate_skipped)
            self.assertEqual(dec1.revision, 1)
            self.assertEqual(dec1.causal_status, "unverified")
            assert dec1.case is not None
            self.assertEqual(dec1.case.causal_status, "unverified")
            reason_blob = " ".join(dec1.reasons).lower()
            self.assertIn("behavioral regression sample", reason_blob)
            self.assertIn("unverified", reason_blob)
            for forbidden in ("causal proof", "causally proven", "proves causality", "proved causality", "证明因果"):
                self.assertNotIn(forbidden, reason_blob)
            serialized = json.dumps(dec1.case.input)
            for leak in ("sk-dummy1234567890", "alice@example.com", "13800138000", "dummy-secret-token"):
                self.assertNotIn(leak, serialized)

            # Re-promoting with already-redacted input yields identical digest and skips appending.
            dec_dup = promote_case(
                store_dir=store,
                case_id="reg-1-dup",
                task_id="refund-dup",
                case_input={
                    "order_id": "ORD-1",
                    "api_key": "[REDACTED]",
                    "email": "[REDACTED_EMAIL]",
                    "phone": "[REDACTED_PHONE]",
                    "headers": {"Authorization": "[REDACTED]"},
                },
                expected_assertions=[{"type": "final_state_eq", "path": "refund_count", "expected": 1}],
                source_trace_id="tr-base-1",
                first_divergence=None,
                attribution=self._trusted_attr(),
                baseline_metrics=self._metrics("v1", [False, True, False]),
                candidate_metrics=self._metrics("v2", [True, True, True]),
                regression_gate=self._passing_gate(),
            )
            self.assertTrue(dec_dup.promoted)
            self.assertTrue(dec_dup.duplicate_skipped)
            self.assertEqual(dec_dup.causal_status, "unverified")
            self.assertIsNotNone(dec_dup.case)
            assert dec_dup.case is not None
            self.assertEqual(dec_dup.case.causal_status, "unverified")
            self.assertEqual(dec_dup.digest, dec1.digest)
            self.assertEqual(len(read_jsonl(store / REVISIONS_FILENAME)), 1)

            # Distinct case appends revision 2.
            dec2 = promote_case(
                store_dir=store,
                case_id="reg-2",
                task_id="refund-dup",
                case_input={"order_id": "ORD-2"},
                expected_assertions=[{"type": "final_state_eq", "path": "refund_count", "expected": 1}],
                source_trace_id="tr-base-2",
                first_divergence=None,
                attribution=self._trusted_attr(),
                baseline_metrics=self._metrics("v1", [False, False, False]),
                candidate_metrics=self._metrics("v2", [True, True, True]),
                regression_gate=self._passing_gate(),
            )
            self.assertTrue(dec2.promoted)
            self.assertEqual(dec2.revision, 2)
            self.assertEqual(dec2.causal_status, "unverified")
            latest = load_latest_regression_cases(store)
            self.assertEqual(len(latest), 2)
            self.assertTrue(all(c.causal_status == "unverified" for c in latest))

            ok, errors = verify_store_integrity(store)
            self.assertTrue(ok, msg=str(errors))

            # Tampering with causal_status breaks digest verification.
            rev_file = store / REVISIONS_FILENAME
            original_text = rev_file.read_text(encoding="utf-8")
            tampered_status = original_text.replace('"causal_status": "unverified"', '"causal_status": "verified"', 1)
            rev_file.write_text(tampered_status, encoding="utf-8")
            ok_status_bad, errors_status_bad = verify_store_integrity(store)
            self.assertFalse(ok_status_bad)
            self.assertTrue(errors_status_bad)

            # Tampering with stored input breaks digest verification.
            tampered = original_text.replace("ORD-2", "ORD-TAMPERED")
            rev_file.write_text(tampered, encoding="utf-8")
            ok_bad, errors_bad = verify_store_integrity(store)
            self.assertFalse(ok_bad)
            self.assertTrue(errors_bad)

    def test_evaluate_promotion_rejection_codes(self) -> None:
        ok, codes, _ = evaluate_promotion(
            baseline_metrics=self._metrics("v1", [True, True, True]),
            candidate_metrics=self._metrics("v2", [True, True, False]),
            attribution=trace_attribution.AttributionResult(
                category="infra_noise",
                confidence=0.50,
                evidence_event_ids=[],
                counterfactual_required=True,
                reasons=["timeout"],
            ),
            regression_gate=trace_attribution.RegressionGateResult(
                passed=False,
                promoted_task_ids=["t0"],
                regressed_promoted_tasks=["t0"],
                other_regressed_tasks=[],
                improved_tasks=[],
                flaky_tasks=[],
                reasons=["t0 regressed"],
            ),
            confidence_threshold=0.70,
        )
        self.assertFalse(ok)
        self.assertIn("BASELINE_ALREADY_PASSES", codes)
        self.assertIn("CANDIDATE_NOT_PASS_POW_K", codes)
        self.assertIn("DISALLOWED_ATTRIBUTION_INFRA_NOISE", codes)
        self.assertIn("CONFIDENCE_BELOW_THRESHOLD", codes)
        self.assertIn("REGRESSION_GATE_FAILED", codes)

    def test_eval_case_causal_status_default_and_validation(self) -> None:
        raw = {
            "case_id": "reg-legacy",
            "task_id": "t1",
            "split": "regression",
            "revision": 1,
            "input": {"order_id": "ORD-1"},
            "expected_assertions": [],
            "source_trace_id": "tr-1",
            "first_divergence_summary": {"kind": "changed", "summary": "s"},
            "attribution": {"category": "action", "confidence": 0.9},
            "digest": "sha256:abc",
            "created_at": "2026-12-28T00:00:00Z",
        }
        legacy_case = trace_attribution.EvalCase.from_dict(raw)
        self.assertEqual(legacy_case.causal_status, "unverified")
        with self.assertRaises(ValueError):
            trace_attribution.EvalCase.from_dict({**raw, "causal_status": "proven"})


class TestRedactionIOAndDigest(unittest.TestCase):
    def test_redaction_and_utf8_bom_loading(self) -> None:
        raw = (
            "Authorization: Bearer abc.def.ghi Basic dXNlcjpwYXNz "
            "api_key=sk-1234567890abcdef --token tok_xyz password=hunter2 "
            "mail=user@example.com phone=13912345678 id=110101199001011234 "
            "card=6222 0202 0001 2345 678"
        )
        cleaned = redact_text(raw)
        for leak in (
            "abc.def.ghi",
            "dXNlcjpwYXNz",
            "sk-1234567890abcdef",
            "tok_xyz",
            "hunter2",
            "user@example.com",
            "13912345678",
            "110101199001011234",
            "6222 0202 0001 2345 678",
            "678",
        ):
            self.assertNotIn(leak, cleaned)
        self.assertIn("Authorization: Bearer [REDACTED]", cleaned)
        self.assertIn("Basic [REDACTED]", cleaned)
        self.assertEqual(cleaned, redact_text(cleaned))

        nested = {
            "idempotency_key": "refund-ORD-1001-v1",
            "order_id": "ORD-1001",
            "clientSecret": "dummy-secret",
            "json_blob": json.dumps({"api_key": "dummy-blob-key", "note": "alice@example.com"}),
            "mobile": "13800138000",
        }
        redacted = redact_value(nested)
        self.assertEqual(redacted["idempotency_key"], "refund-ORD-1001-v1")
        self.assertEqual(redacted["order_id"], "ORD-1001")
        self.assertEqual(redacted["clientSecret"], "[REDACTED]")
        self.assertNotIn("dummy-blob-key", redacted["json_blob"])
        self.assertNotIn("alice@example.com", redacted["json_blob"])
        self.assertEqual(redacted["mobile"], "[REDACTED_PHONE]")
        self.assertEqual(redacted, redact_value(redacted))

        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "bom.json"
            jpath.write_bytes(BOM_UTF8 + json.dumps({"note": "中文BOM"}).encode("utf-8"))
            self.assertEqual(read_json(jpath)["note"], "中文BOM")

            jlpath = Path(tmp) / "bom.jsonl"
            jlpath.write_bytes(
                BOM_UTF8 + (json.dumps({"a": 1}) + "\n\n" + json.dumps({"b": "测试"}) + "\n").encode("utf-8")
            )
            rows = read_jsonl(jlpath)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["b"], "测试")

    def test_digest_stability_and_sensitivity(self) -> None:
        base_a = {
            "task_id": "t1",
            "split": "regression",
            "input": {"b": 2, "a": 1},
            "expected_assertions": [{"type": "eq", "path": "x", "expected": 1}],
            "source_trace_id": "tr-1",
            "first_divergence_summary": {"kind": "changed", "summary": "s"},
            "attribution": {"category": "action", "confidence": 0.9},
            "revision": 1,
            "created_at": "2026-12-28T00:00:00Z",
        }
        base_b = {
            **base_a,
            "input": {"a": 1, "b": 2},
            "revision": 99,
            "created_at": "2026-12-29T12:00:00Z",
        }
        base_c = {**base_a, "input": {"a": 1, "b": 3}}
        d_a = compute_case_digest(base_a)
        self.assertTrue(d_a.startswith("sha256:"))
        self.assertEqual(d_a, compute_case_digest(base_b))
        self.assertNotEqual(d_a, compute_case_digest(base_c))


class TestCLI(unittest.TestCase):
    def _run(self, argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(argv)
        return code, buf.getvalue()

    def test_compare_memory_fixture_reports_context_category(self) -> None:
        code, output = self._run(
            [
                "compare",
                "--baseline",
                str(FIXTURES / "memory_baseline_trace.json"),
                "--candidate",
                str(FIXTURES / "memory_candidate_trace.json"),
                "--manifest",
                str(FIXTURES / "memory_change_manifest.json"),
                "--json",
            ]
        )

        self.assertEqual(code, 0)
        report = json.loads(output)
        self.assertEqual(report["attribution"]["category"], "context")
        self.assertTrue(report["attribution"]["counterfactual_required"])

    def _assert_not_causal_proof(self, text: str) -> None:
        lower = text.lower()
        for forbidden in (
            "causal proof",
            "causally proven",
            "proves causality",
            "proved causality",
            "证明因果",
            "因果已验证",
        ):
            self.assertNotIn(forbidden, lower)

    def test_demo_compare_check_regression_and_promote(self) -> None:
        code_demo, out_demo = self._run(["demo", "--json"])
        self.assertEqual(code_demo, 0)
        demo = json.loads(out_demo)
        self.assertEqual(demo["diff_summary"]["added"], 1)
        self.assertEqual(demo["diff_summary"]["removed"], 2)
        self.assertEqual(demo["diff_summary"]["changed"], 2)
        self.assertEqual(demo["attribution_method"], "rule_based_matching")
        self.assertIn("not causal probability", demo["attribution_note"].lower())
        self.assertEqual(demo["attribution"]["category"], "action")
        self.assertGreaterEqual(demo["attribution"]["confidence"], 0.85)
        self.assertTrue(demo["attribution"]["counterfactual_required"])
        self.assertEqual(demo["causal_status"], "unverified")
        self.assertTrue(demo["regression_gate"]["passed"])
        self.assertTrue(demo["promotion"]["decision"]["promoted"])
        self.assertEqual(demo["promotion"]["decision"]["causal_status"], "unverified")
        self.assertEqual(demo["promotion"]["decision"]["case"]["causal_status"], "unverified")
        self.assertTrue(demo["promotion"]["store_integrity_ok"])
        self._assert_not_causal_proof(out_demo)
        self.assertNotIn("demo-fake-token-999999", out_demo)
        self.assertNotIn("sk-demo-fake0000000000", out_demo)

        code_demo_txt, out_demo_txt = self._run(["demo"])
        self.assertEqual(code_demo_txt, 0)
        self.assertIn("Rule-based attribution", out_demo_txt)
        self.assertIn("rule_match_confidence=", out_demo_txt)
        self.assertIn("not causal probability", out_demo_txt)
        self.assertIn("counterfactual_required=True", out_demo_txt)
        self.assertIn("Regression sample promotion: promoted=True", out_demo_txt)
        self.assertIn("causal_status=unverified", out_demo_txt)
        self._assert_not_causal_proof(out_demo_txt)

        code_cmp, out_cmp = self._run(
            [
                "compare",
                "--baseline",
                str(FIXTURES / "refund_baseline_trace.json"),
                "--candidate",
                str(FIXTURES / "refund_candidate_trace.json"),
                "--manifest",
                str(FIXTURES / "refund_change_manifest.json"),
                "--baseline-runs",
                str(FIXTURES / "refund_baseline_runs.jsonl"),
                "--candidate-runs",
                str(FIXTURES / "refund_candidate_runs.jsonl"),
                "--json",
            ]
        )
        self.assertEqual(code_cmp, 0)
        cmp_data = json.loads(out_cmp)
        self.assertEqual(cmp_data["attribution_method"], "rule_based_matching")
        self.assertIn("not causal probability", cmp_data["attribution_note"].lower())
        self.assertEqual(cmp_data["causal_status"], "unverified")
        self.assertEqual(cmp_data["attribution"]["category"], "action")
        self.assertGreaterEqual(cmp_data["attribution"]["confidence"], 0.85)
        self.assertTrue(cmp_data["attribution"]["counterfactual_required"])
        self.assertEqual(len(cmp_data["metrics_comparison"]), 3)
        self._assert_not_causal_proof(out_cmp)

        code_reg, out_reg = self._run(
            [
                "check-regression",
                "--baseline-runs",
                str(FIXTURES / "refund_baseline_runs.jsonl"),
                "--candidate-runs",
                str(FIXTURES / "refund_candidate_runs.jsonl"),
                "--fail-on-any-regression",
                "--json",
            ]
        )
        self.assertEqual(code_reg, 0)
        self.assertTrue(json.loads(out_reg)["gate"]["passed"])

        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "evalset"
            code_pro, out_pro = self._run(
                [
                    "promote",
                    "--baseline",
                    str(FIXTURES / "refund_baseline_trace.json"),
                    "--candidate",
                    str(FIXTURES / "refund_candidate_trace.json"),
                    "--manifest",
                    str(FIXTURES / "refund_change_manifest.json"),
                    "--baseline-runs",
                    str(FIXTURES / "refund_baseline_runs.jsonl"),
                    "--candidate-runs",
                    str(FIXTURES / "refund_candidate_runs.jsonl"),
                    "--evalset-dir",
                    str(store),
                    "--challenge-case",
                    str(FIXTURES / "refund_challenge_case.json"),
                    "--json",
                ]
            )
            self.assertEqual(code_pro, 0)
            pro_data = json.loads(out_pro)
            self.assertEqual(pro_data["attribution_method"], "rule_based_matching")
            self.assertTrue(pro_data["attribution"]["counterfactual_required"])
            self.assertTrue(pro_data["promotion"]["promoted"])
            self.assertEqual(pro_data["promotion"]["revision"], 1)
            self.assertEqual(pro_data["causal_status"], "unverified")
            self.assertEqual(pro_data["promotion"]["causal_status"], "unverified")
            self.assertEqual(pro_data["promotion"]["case"]["causal_status"], "unverified")
            self.assertIn("behavioral regression sample promoted", pro_data["promotion_outcome"].lower())
            self.assertIn("causal verification unverified", pro_data["promotion_outcome"].lower())
            self.assertTrue(pro_data["store_integrity_ok"])
            self._assert_not_causal_proof(out_pro)
            self.assertNotIn("demo-fake-token-999999", out_pro)
            self.assertNotIn("sk-demo-fake0000000000", out_pro)

            # Verify check-regression catches a promoted task dropping from pass^k.
            regressed_cand = Path(tmp) / "cand_regressed.jsonl"
            lines = (FIXTURES / "refund_candidate_runs.jsonl").read_text(encoding="utf-8").splitlines()
            lines[0] = lines[0].replace('"passed": true', '"passed": false').replace('"outcome": "pass"', '"outcome": "fail"')
            regressed_cand.write_text("\n".join(lines) + "\n", encoding="utf-8")
            code_fail, out_fail = self._run(
                [
                    "check-regression",
                    "--baseline-runs",
                    str(FIXTURES / "refund_baseline_runs.jsonl"),
                    "--candidate-runs",
                    str(regressed_cand),
                    "--evalset-dir",
                    str(store),
                    "--json",
                ]
            )
            self.assertEqual(code_fail, 1)
            fail_data = json.loads(out_fail)
            self.assertFalse(fail_data["gate"]["passed"])
            self.assertEqual(fail_data["gate"]["regressed_promoted_tasks"], ["refund-duplicate-001"])


class TestLangfuseAdapter(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(argv)
        return code, buf.getvalue()

    def test_ui_trace_export_mapping_order_redaction_and_unset_pass(self) -> None:
        trace = load_langfuse_trace(
            FIXTURES / "langfuse_ui_trace_export.json",
            task_id="refund-lf-ui-001",
        )
        self.assertEqual(trace.task_id, "refund-lf-ui-001")
        self.assertEqual(trace.trace_id, "tr-lf-ui-refund-001")
        self.assertEqual(trace.session_id, "sess-lf-ui-001")
        self.assertEqual(trace.agent_version, "refund-agent@v1.1.0")
        self.assertIsNone(trace.passed)
        self.assertIsNone(trace.error)
        self.assertEqual(trace.environment_config, {"source": "langfuse", "environment": "staging"})

        self.assertEqual(
            [ev.event_id for ev in trace.events],
            [
                "obs-lf-ui-root",
                "obs-lf-ui-plan",
                "obs-lf-ui-ledger",
                "obs-lf-ui-retry-warn",
                "obs-lf-ui-refund",
            ],
        )
        self.assertEqual([ev.seq for ev in trace.events], [1, 2, 3, 4, 5])
        parent_map = {ev.event_id: ev.parent_event_id for ev in trace.events}
        self.assertIsNone(parent_map["obs-lf-ui-root"])
        self.assertEqual(parent_map["obs-lf-ui-plan"], "obs-lf-ui-root")
        self.assertEqual(parent_map["obs-lf-ui-ledger"], "obs-lf-ui-root")
        self.assertEqual(parent_map["obs-lf-ui-retry-warn"], "obs-lf-ui-ledger")
        self.assertEqual(parent_map["obs-lf-ui-refund"], "obs-lf-ui-root")

        gen_ev = trace.events[1]
        self.assertEqual(gen_ev.type, "model.generation")
        self.assertEqual(gen_ev.source, "prompt")
        self.assertEqual(gen_ev.usage, {"input": 180, "output": 42, "total": 222})
        self.assertNotIn("langfuse_id", gen_ev.payload)
        self.assertNotIn("langfuse_trace_id", gen_ev.payload)
        self.assertNotIn("langfuse_parent_observation_id", gen_ev.payload)
        self.assertNotIn("version", gen_ev.payload)
        self.assertEqual(gen_ev.payload["langfuse_type"], "GENERATION")
        self.assertEqual(gen_ev.payload["langfuse_name"], "plan-refund")
        self.assertEqual(gen_ev.payload["model"], "example-model-v1")
        self.assertEqual(gen_ev.payload["usage_details"], {"input": 180, "output": 42, "total": 222})
        self.assertEqual(gen_ev.payload["cost_details"]["total"], 0.0003)

        ledger_ev = trace.events[2]
        self.assertEqual(ledger_ev.type, "tool.call")
        self.assertEqual(ledger_ev.source, "tool")
        self.assertEqual(ledger_ev.payload["tool"], "check_ledger_status")
        self.assertEqual(ledger_ev.payload["langfuse_type"], "TOOL")
        self.assertEqual(ledger_ev.payload["langfuse_name"], "check_ledger_status")

        err_ev = trace.events[3]
        self.assertEqual(err_ev.outcome, "error")
        self.assertEqual(err_ev.payload["status"]["level"], "ERROR")
        self.assertEqual(err_ev.payload["status"]["status_message"], "transient read retry observed")

        refund_ev = trace.events[4]
        self.assertEqual(refund_ev.type, "tool.call")
        self.assertEqual(refund_ev.source, "tool")
        self.assertEqual(refund_ev.payload["tool"], "refund_payment")
        self.assertNotIn("langfuse_id", refund_ev.payload)
        self.assertNotIn("langfuse_trace_id", refund_ev.payload)
        self.assertNotIn("langfuse_parent_observation_id", refund_ev.payload)
        self.assertEqual(refund_ev.payload["input"]["order_id"], "ORD-LF-1001")
        self.assertEqual(refund_ev.payload["input"]["idempotency_key"], "idem-lf-ui-1001")
        self.assertEqual(refund_ev.payload["input"]["api_key"], "[REDACTED]")
        self.assertEqual(refund_ev.payload["metadata"]["customer_phone"], "[REDACTED_PHONE]")

        lf_meta = trace.metadata["langfuse"]
        self.assertEqual(lf_meta["export_format"], "ui_trace_json")
        self.assertEqual(lf_meta["trace_name"], "refund-agent-run")
        self.assertEqual(lf_meta["tags"], ["refund", "synthetic"])
        self.assertEqual(len(lf_meta["scores"]), 1)

        dumped = json.dumps(trace.to_dict(), ensure_ascii=False)
        for leak in (
            "fake-langfuse-ui-token-123456",
            "sk-fake-langfuse-ui-000000",
            "fake-prompt-token-999999",
            "alice@example.com",
            "13800138000",
            "13912345678",
        ):
            self.assertNotIn(leak, dumped)

    def test_observations_v2_page_mapping_tie_break_redaction_and_unset_pass(self) -> None:
        trace = load_langfuse_trace(
            FIXTURES / "langfuse_observations_v2_page.json",
            task_id="refund-lf-v2-002",
        )
        self.assertEqual(trace.task_id, "refund-lf-v2-002")
        self.assertEqual(trace.trace_id, "tr-lf-v2-refund-002")
        self.assertEqual(trace.session_id, "sess-lf-v2-002")
        self.assertEqual(trace.agent_version, "refund-agent@v1.2.0")
        self.assertIsNone(trace.passed)
        self.assertIsNone(trace.error)
        self.assertEqual(trace.final_state, {})
        self.assertEqual(trace.environment_config, {"source": "langfuse", "environment": "local-eval"})

        # Equal startTime on root and gen must still place parent before child.
        self.assertEqual(
            [ev.event_id for ev in trace.events],
            ["obs-lf-v2-root", "obs-lf-v2-gen", "obs-lf-v2-tool"],
        )
        self.assertEqual(trace.events[1].parent_event_id, "obs-lf-v2-root")
        self.assertEqual(trace.events[1].type, "model.generation")
        self.assertEqual(trace.events[1].source, "prompt")
        self.assertNotIn("langfuse_id", trace.events[1].payload)
        self.assertNotIn("langfuse_trace_id", trace.events[1].payload)
        self.assertNotIn("langfuse_parent_observation_id", trace.events[1].payload)
        self.assertNotIn("version", trace.events[1].payload)
        self.assertEqual(trace.events[1].payload["model"], "example-model-v2")
        self.assertEqual(trace.events[1].usage, {"input": 210, "output": 38, "total": 248})
        self.assertEqual(trace.events[2].type, "tool.call")
        self.assertEqual(trace.events[2].source, "tool")
        self.assertEqual(trace.events[2].payload["tool"], "refund_payment")
        self.assertEqual(trace.events[2].outcome, "error")
        self.assertEqual(trace.events[2].payload["input"]["idempotency_key"], "idem-lf-v2-2002")
        self.assertEqual(trace.events[2].payload["input"]["token"], "[REDACTED]")

        lf_meta = trace.metadata["langfuse"]
        self.assertEqual(lf_meta["export_format"], "observations_api_v2")
        self.assertEqual(lf_meta["trace_name"], "refund-agent-v2-run")
        self.assertEqual(lf_meta["release"], "refund-agent@v1.2.0")
        self.assertEqual(lf_meta["version"], "1.2.0")
        self.assertEqual(lf_meta["tags"], ["refund", "synthetic", "api-v2", "generation"])
        self.assertEqual(lf_meta["meta"], {"cursor": None})

        dumped = json.dumps(trace.to_dict(), ensure_ascii=False)
        for leak in (
            "fake-v2-arg-token-654321",
            "sk-fake-v2-prompt-111111",
            "bob@example.com",
            "13900139000",
        ):
            self.assertNotIn(leak, dumped)

    def _clone_ui_export_with_fresh_ids_and_shifted_times(self) -> dict:
        from datetime import datetime, timedelta

        raw = read_json(FIXTURES / "langfuse_ui_trace_export.json")
        id_map = {
            obs["id"]: f"fresh-{idx}-{obs['id']}"
            for idx, obs in enumerate(raw["observations"], start=1)
        }
        new_trace_id = "tr-lf-ui-refund-fresh-999"

        def _shift(ts: str | None) -> str | None:
            if not ts:
                return ts
            dt = datetime.fromisoformat(ts) + timedelta(hours=3, minutes=17)
            return dt.isoformat().replace("+00:00", "Z")

        raw["trace"]["id"] = new_trace_id
        raw["trace"]["sessionId"] = "sess-lf-ui-fresh-999"
        raw["trace"]["timestamp"] = _shift(raw["trace"].get("timestamp"))
        for obs in raw["observations"]:
            obs["id"] = id_map[obs["id"]]
            obs["traceId"] = new_trace_id
            if obs.get("parentObservationId"):
                obs["parentObservationId"] = id_map[obs["parentObservationId"]]
            for ts_key in ("startTime", "endTime", "completionStartTime"):
                if obs.get(ts_key):
                    obs[ts_key] = _shift(obs[ts_key])
        for score in raw.get("scores", []):
            score["id"] = "score-lf-ui-fresh-999"
            score["traceId"] = new_trace_id
            if score.get("observationId") in id_map:
                score["observationId"] = id_map[score["observationId"]]
        return raw

    def test_ui_export_fresh_ids_and_shifted_timestamps_compare_identical(self) -> None:
        base = load_langfuse_trace(
            FIXTURES / "langfuse_ui_trace_export.json",
            task_id="refund-lf-ui-001",
        )
        cand_raw = self._clone_ui_export_with_fresh_ids_and_shifted_times()
        cand = convert_langfuse_export(cand_raw, task_id="refund-lf-ui-001")

        self.assertNotEqual(base.trace_id, cand.trace_id)
        self.assertNotEqual(base.events[0].event_id, cand.events[0].event_id)
        self.assertNotEqual(base.events[2].parent_event_id, cand.events[2].parent_event_id)
        self.assertNotEqual(base.events[3].parent_event_id, cand.events[3].parent_event_id)
        self.assertNotEqual(base.events[0].timestamp, cand.events[0].timestamp)
        # Duration metrics remain unchanged across the equivalent rerun clone.
        self.assertEqual(base.events[4].payload["latency"], cand.events[4].payload["latency"])

        diff = diff_traces(base, cand)
        self.assertTrue(diff.identical, msg=str(diff.to_dict()))
        self.assertIsNone(diff.first_divergence)
        self.assertEqual(diff.all_diffs, [])

    def test_ui_export_changed_latency_and_ttft_reported_as_divergence(self) -> None:
        base = load_langfuse_trace(
            FIXTURES / "langfuse_ui_trace_export.json",
            task_id="refund-lf-ui-001",
        )
        cand_latency_raw = self._clone_ui_export_with_fresh_ids_and_shifted_times()
        for obs in cand_latency_raw["observations"]:
            if obs["name"] == "refund_payment":
                obs["latency"] = 1.25
        cand_latency = convert_langfuse_export(cand_latency_raw, task_id="refund-lf-ui-001")

        diff_latency = diff_traces(base, cand_latency)
        self.assertFalse(diff_latency.identical)
        self.assertIsNotNone(diff_latency.first_divergence)
        assert diff_latency.first_divergence is not None
        self.assertEqual(diff_latency.first_divergence.kind, "changed")
        self.assertEqual(diff_latency.first_divergence.baseline_index, 4)
        assert diff_latency.first_divergence.event_diff is not None
        self.assertEqual(
            diff_latency.first_divergence.event_diff.field_diffs,
            {"payload.latency": {"change": "changed", "before": 0.55, "after": 1.25}},
        )

        base_ttft_raw = read_json(FIXTURES / "langfuse_ui_trace_export.json")
        cand_ttft_raw = self._clone_ui_export_with_fresh_ids_and_shifted_times()
        for obs in base_ttft_raw["observations"]:
            if obs["name"] == "plan-refund":
                obs["timeToFirstToken"] = 0.25
        for obs in cand_ttft_raw["observations"]:
            if obs["name"] == "plan-refund":
                obs["timeToFirstToken"] = 1.1
        diff_ttft = diff_traces(
            convert_langfuse_export(base_ttft_raw, task_id="refund-lf-ui-001"),
            convert_langfuse_export(cand_ttft_raw, task_id="refund-lf-ui-001"),
        )
        self.assertFalse(diff_ttft.identical)
        self.assertIsNotNone(diff_ttft.first_divergence)
        assert diff_ttft.first_divergence is not None
        self.assertEqual(diff_ttft.first_divergence.kind, "changed")
        self.assertEqual(diff_ttft.first_divergence.baseline_index, 1)
        assert diff_ttft.first_divergence.event_diff is not None
        self.assertEqual(
            diff_ttft.first_divergence.event_diff.field_diffs,
            {"payload.time_to_first_token": {"change": "changed", "before": 0.25, "after": 1.1}},
        )
        # Non-numeric values under time_to_first_token remain redacted.
        self.assertEqual(redact_value({"time_to_first_token": "fake-secret"}), {"time_to_first_token": "[REDACTED]"})

    def test_ui_export_reparented_observation_reported_despite_fresh_ids(self) -> None:
        base = load_langfuse_trace(
            FIXTURES / "langfuse_ui_trace_export.json",
            task_id="refund-lf-ui-001",
        )
        cand_raw = self._clone_ui_export_with_fresh_ids_and_shifted_times()
        plan_id = next(obs["id"] for obs in cand_raw["observations"] if obs["name"] == "plan-refund")
        for obs in cand_raw["observations"]:
            if obs["name"] == "ledger-check-retry":
                # Move retry event (index 3) from ledger tool (index 2) to plan generation (index 1).
                obs["parentObservationId"] = plan_id
        cand = convert_langfuse_export(cand_raw, task_id="refund-lf-ui-001")

        diff = diff_traces(base, cand)
        self.assertFalse(diff.identical)
        self.assertIsNotNone(diff.first_divergence)
        assert diff.first_divergence is not None
        self.assertEqual(diff.first_divergence.kind, "changed")
        self.assertEqual(diff.first_divergence.baseline_index, 3)
        self.assertEqual(diff.first_divergence.candidate_index, 3)
        assert diff.first_divergence.event_diff is not None
        self.assertEqual(
            diff.first_divergence.event_diff.field_diffs,
            {"parent_index": {"change": "changed", "before": 2, "after": 1}},
        )
        attr = attribute_divergence(diff, manifest=None)
        self.assertEqual(attr.category, "action")
        self.assertTrue(attr.counterfactual_required)
        self.assertTrue(any("parent/child structure" in r.lower() for r in attr.reasons))

        # Reparenting a child to root (None) is also detected and attributed to action.
        cand_root_raw = self._clone_ui_export_with_fresh_ids_and_shifted_times()
        for obs in cand_root_raw["observations"]:
            if obs["name"] == "refund_payment":
                obs["parentObservationId"] = None
        diff_root = diff_traces(base, convert_langfuse_export(cand_root_raw, task_id="refund-lf-ui-001"))
        self.assertFalse(diff_root.identical)
        assert diff_root.first_divergence is not None and diff_root.first_divergence.event_diff is not None
        self.assertEqual(diff_root.first_divergence.baseline_index, 4)
        self.assertEqual(
            diff_root.first_divergence.event_diff.field_diffs,
            {"parent_index": {"change": "changed", "before": 0, "after": None}},
        )
        attr_root = attribute_divergence(diff_root, manifest=None)
        self.assertEqual(attr_root.category, "action")
        self.assertTrue(attr_root.counterfactual_required)
        self.assertTrue(any("parent/child structure" in r.lower() for r in attr_root.reasons))

    def test_ui_export_changed_tool_name_attributes_to_tool_routing(self) -> None:
        base = load_langfuse_trace(
            FIXTURES / "langfuse_ui_trace_export.json",
            task_id="refund-lf-ui-001",
        )
        cand_raw = self._clone_ui_export_with_fresh_ids_and_shifted_times()
        cand_raw["trace"]["release"] = "refund-agent@v1.2.0"
        cand_raw["trace"]["version"] = "1.2.0"
        for obs in cand_raw["observations"]:
            obs["version"] = "1.2.0"
            if obs["name"] == "check_ledger_status":
                obs["name"] = "query_ledger_v2"
        cand = convert_langfuse_export(cand_raw, task_id="refund-lf-ui-001")

        diff = diff_traces(base, cand)
        self.assertFalse(diff.identical)
        self.assertIsNotNone(diff.first_divergence)
        assert diff.first_divergence is not None
        self.assertEqual(diff.first_divergence.kind, "changed")
        self.assertEqual(diff.first_divergence.baseline_index, 2)
        self.assertEqual(diff.first_divergence.candidate_index, 2)
        assert diff.first_divergence.event_diff is not None
        self.assertEqual(diff.first_divergence.event_diff.baseline_event_id, "obs-lf-ui-ledger")
        self.assertEqual(
            diff.first_divergence.event_diff.field_diffs["payload.tool"],
            {"change": "changed", "before": "check_ledger_status", "after": "query_ledger_v2"},
        )

        # Without a manifest, changed payload.tool still resolves cleanly to tool_routing.
        attr_no_manifest = attribute_divergence(diff, manifest=None)
        self.assertEqual(attr_no_manifest.category, "tool_routing")
        self.assertTrue(attr_no_manifest.counterfactual_required)

        # With a matching tool_routing manifest, confidence rises to the single-category rule score.
        manifest = ChangeManifest(
            baseline_version=base.agent_version,
            candidate_version=cand.agent_version,
            items=[ChangeItem("tool_routing", "ledger_router", "Route ledger checks to query_ledger_v2")],
        )
        attr_manifest = attribute_divergence(diff, manifest=manifest)
        self.assertEqual(attr_manifest.category, "tool_routing")
        self.assertGreaterEqual(attr_manifest.confidence, 0.85)
        self.assertTrue(attr_manifest.counterfactual_required)

    def test_version_fallback_and_validation_errors(self) -> None:
        raw_version_only = {
            "data": [
                {
                    "id": "obs-1",
                    "traceId": "tr-1",
                    "parentObservationId": None,
                    "type": "SPAN",
                    "startTime": "2026-12-28T10:00:00Z",
                    "version": "2.3.4",
                }
            ],
            "meta": {"cursor": None},
        }
        trace_v = convert_langfuse_export(raw_version_only, task_id="t-ver", passed=True)
        self.assertEqual(trace_v.agent_version, "2.3.4")
        self.assertTrue(trace_v.passed)

        raw_no_version = {
            "data": [
                {
                    "id": "obs-1",
                    "traceId": "tr-1",
                    "parentObservationId": None,
                    "type": "SPAN",
                    "startTime": "2026-12-28T10:00:00Z",
                }
            ],
            "meta": {},
        }
        with self.assertRaises(ValueError):
            convert_langfuse_export(raw_no_version, task_id="t-missing-ver")

        raw_multi_trace = {
            "data": [
                {"id": "obs-1", "traceId": "tr-a", "type": "SPAN", "release": "v1"},
                {"id": "obs-2", "traceId": "tr-b", "type": "SPAN", "release": "v1"},
            ],
            "meta": {},
        }
        with self.assertRaises(ValueError):
            convert_langfuse_export(raw_multi_trace, task_id="t-multi")

        raw_conflict_ui = {
            "trace": {"id": "tr-expected", "release": "v1"},
            "observations": [{"id": "obs-1", "traceId": "tr-other", "type": "SPAN"}],
        }
        with self.assertRaises(ValueError):
            convert_langfuse_export(raw_conflict_ui, task_id="t-conflict")

        with self.assertRaises(ValueError):
            convert_langfuse_export({"data": [], "meta": {}}, task_id="t-empty", agent_version="v1")

        with self.assertRaises(ValueError):
            convert_langfuse_export({"unexpected": True}, task_id="t-bad", agent_version="v1")

        # Absent cursor stays valid (complete final page).
        raw_absent_cursor = {
            "data": [
                {
                    "id": "obs-1",
                    "traceId": "tr-1",
                    "parentObservationId": None,
                    "type": "SPAN",
                    "startTime": "2026-12-28T10:00:00Z",
                    "release": "v1.0.0",
                }
            ],
            "meta": {},
        }
        trace_absent = convert_langfuse_export(raw_absent_cursor, task_id="t-absent-cursor")
        self.assertEqual(trace_absent.agent_version, "v1.0.0")

        # Non-empty meta.cursor indicates remaining pages and must be rejected.
        raw_paginated = read_json(FIXTURES / "langfuse_observations_v2_page.json")
        raw_paginated["meta"] = {"cursor": "next-page-cursor-123"}
        with self.assertRaises(ValueError) as ctx:
            convert_langfuse_export(raw_paginated, task_id="t-incomplete-page")
        msg = str(ctx.exception)
        self.assertIn("meta.cursor", msg)
        self.assertIn("data", msg)
        self.assertIn("UI trace export", msg)

        raw_paginated["meta"] = {"cursor": 2}
        with self.assertRaises(ValueError):
            convert_langfuse_export(raw_paginated, task_id="t-nonstring-cursor")

    def test_cli_import_langfuse_file_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "normalized_ui.json"
            code, summary_out = self._run_cli(
                [
                    "import-langfuse",
                    "--input",
                    str(FIXTURES / "langfuse_ui_trace_export.json"),
                    "--output",
                    str(out_path),
                    "--task-id",
                    "refund-cli-ui",
                    "--json",
                ]
            )
            self.assertEqual(code, 0)
            summary = json.loads(summary_out)
            self.assertEqual(summary["export_format"], "ui_trace_json")
            self.assertEqual(summary["agent_version"], "refund-agent@v1.1.0")
            self.assertEqual(summary["event_count"], 5)
            self.assertIsNone(summary["passed"])
            self.assertTrue(summary["redacted"])

            loaded = load_trace(out_path)
            self.assertEqual(loaded.task_id, "refund-cli-ui")
            self.assertIsNone(loaded.passed)
            raw_text = out_path.read_text(encoding="utf-8")
            self.assertNotIn("fake-langfuse-ui-token-123456", raw_text)
            self.assertNotIn("sk-fake-langfuse-ui-000000", raw_text)

            code_override, stdout_trace = self._run_cli(
                [
                    "import-langfuse",
                    "--input",
                    str(FIXTURES / "langfuse_observations_v2_page.json"),
                    "--task-id",
                    "refund-cli-v2",
                    "--agent-version",
                    "override-v9.0.0",
                    "--failed",
                    "--trial-index",
                    "2",
                ]
            )
            self.assertEqual(code_override, 0)
            parsed = json.loads(stdout_trace)
            self.assertEqual(parsed["agent_version"], "override-v9.0.0")
            self.assertFalse(parsed["passed"])
            self.assertEqual(parsed["trial_index"], 2)
            self.assertNotIn("fake-v2-arg-token-654321", stdout_trace)
            self.assertNotIn("sk-fake-v2-prompt-111111", stdout_trace)


if __name__ == "__main__":
    unittest.main()
