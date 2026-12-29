"""Focused tests for real DSH trace diffing correctness."""

from __future__ import annotations

import copy
import sys
import unittest
from collections import Counter
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from trace_attribution import ChangeItem, ChangeManifest, Event, Trace, attribute_divergence, diff_traces
from trace_attribution.diff_engine import _resolve_tool_names
from trace_attribution.io import load_manifest, load_trace

LIVE_SUITE_DIR = _PROJECT_ROOT / "out" / "live" / "nemotron-refund-suite-20261228"


def _make_trace(
    *,
    task_id: str,
    version: str,
    events: list[Event],
    final_state: dict | None = None,
    env: dict | None = None,
    passed: bool = True,
) -> Trace:
    return Trace(
        trace_id=f"tr-{task_id}-{version}",
        task_id=task_id,
        agent_version=version,
        environment_config=env if env is not None else {"sandbox": "local"},
        events=events,
        final_state=final_state if final_state is not None else {"ok": passed},
        passed=passed,
    )


def _assert_exact_once_coverage(tc: unittest.TestCase, base: Trace, cand: Trace, diff) -> None:
    base_events = sorted(base.events, key=lambda e: e.seq)
    cand_events = sorted(cand.events, key=lambda e: e.seq)
    base_tools = _resolve_tool_names(base_events)
    cand_tools = _resolve_tool_names(cand_events)
    base_sigs = [(ev.type, ev.source, tool) for ev, tool in zip(base_events, base_tools)]
    cand_sigs = [(ev.type, ev.source, tool) for ev, tool in zip(cand_events, cand_tools)]

    tc.assertEqual(len(diff.all_diffs), len(diff.added) + len(diff.removed) + len(diff.changed))

    removed_b = [ed.baseline_index for ed in diff.removed]
    changed_b = [ed.baseline_index for ed in diff.changed]
    added_c = [ed.candidate_index for ed in diff.added]
    changed_c = [ed.candidate_index for ed in diff.changed]

    tc.assertEqual(len(removed_b), len(set(removed_b)))
    tc.assertEqual(len(changed_b), len(set(changed_b)))
    tc.assertEqual(len(added_c), len(set(added_c)))
    tc.assertEqual(len(changed_c), len(set(changed_c)))
    tc.assertTrue(set(removed_b).isdisjoint(changed_b))
    tc.assertTrue(set(added_c).isdisjoint(changed_c))
    tc.assertTrue(all(0 <= i < len(base_events) for i in removed_b + changed_b))
    tc.assertTrue(all(0 <= i < len(cand_events) for i in added_c + changed_c))

    unmatched_b = Counter(base_sigs[i] for i in removed_b + changed_b)
    unmatched_c = Counter(cand_sigs[i] for i in added_c + changed_c)
    total_b = Counter(base_sigs)
    total_c = Counter(cand_sigs)
    equal_b = total_b - unmatched_b
    equal_c = total_c - unmatched_c
    tc.assertEqual(equal_b, equal_c)
    tc.assertEqual(sum(total_b.values()) - len(removed_b) - len(changed_b), sum(total_c.values()) - len(added_c) - len(changed_c))


class TestLiveDiffCorrectness(unittest.TestCase):
    def test_inserted_tool_call_and_reorder_preserve_later_tool_alignment(self) -> None:
        base = _make_trace(
            task_id="dsh-insert",
            version="v1",
            events=[
                Event(0, "b-step", None, "step.start", "runtime", {"step": 1}),
                Event(1, "b-c1", "b-step", "tool.call", "tool", {"tool": "mcp__refund__get_order", "call_id": "call_1", "arguments": {"order_id": "ORD-1"}}),
                Event(2, "b-r1", "b-c1", "tool.result", "tool", {"call_id": "call_1", "result": {"status": "delivered"}}),
                Event(3, "b-c2", "b-step", "tool.call", "tool", {"tool": "mcp__refund__get_ledger", "call_id": "call_2", "arguments": {"order_id": "ORD-1"}}),
                # Result linked via call_id only (parent points to step, not call).
                Event(4, "b-r2", "b-step", "tool.result", "tool", {"call_id": "call_2", "result": {"net": 0}}),
                Event(5, "b-c3", "b-step", "tool.call", "tool", {"tool": "mcp__refund__list_refunds", "call_id": "call_3", "arguments": {"order_id": "ORD-1"}}),
                Event(6, "b-r3", "b-c3", "tool.result", "tool", {"call_id": "call_3", "result": {"count": 1}}),
            ],
        )
        cand = _make_trace(
            task_id="dsh-insert",
            version="v2",
            events=[
                Event(0, "c-step", None, "step.start", "runtime", {"step": 1}),
                Event(1, "c-c1", "c-step", "tool.call", "tool", {"tool": "mcp__refund__get_order", "call_id": "call_10", "arguments": {"order_id": "ORD-1"}}),
                Event(2, "c-r1", "c-c1", "tool.result", "tool", {"call_id": "call_10", "result": {"status": "delivered"}}),
                # Inserted read call before get_ledger.
                Event(3, "c-cp", "c-step", "tool.call", "tool", {"tool": "mcp__refund__get_policy", "call_id": "call_11", "arguments": {"order_id": "ORD-1"}}),
                Event(4, "c-rp", "c-cp", "tool.result", "tool", {"call_id": "call_11", "result": {"max_cents": 12000}}),
                Event(5, "c-c2", "c-step", "tool.call", "tool", {"tool": "mcp__refund__get_ledger", "call_id": "call_12", "arguments": {"order_id": "ORD-1"}}),
                Event(6, "c-r2", "c-step", "tool.result", "tool", {"call_id": "call_12", "result": {"net": 0}}),
                Event(7, "c-c3", "c-step", "tool.call", "tool", {"tool": "mcp__refund__list_refunds", "call_id": "call_13", "arguments": {"order_id": "ORD-1"}}),
                Event(8, "c-r3", "c-c3", "tool.result", "tool", {"call_id": "call_13", "result": {"count": 1}}),
            ],
        )

        diff = diff_traces(base, cand)
        _assert_exact_once_coverage(self, base, cand, diff)
        self.assertEqual(len(diff.removed), 0)
        self.assertEqual(len(diff.changed), 0)
        self.assertEqual([ed.candidate_event_id for ed in diff.added], ["c-cp", "c-rp"])
        self.assertEqual(diff.added[0].candidate_event["payload"]["tool"], "mcp__refund__get_policy")

        # Pure reorder must not pair distinct tools as changed.
        reordered = _make_trace(
            task_id="dsh-reorder",
            version="v2",
            events=[
                Event(0, "r-step", None, "step.start", "runtime", {"step": 1}),
                Event(1, "r-c2", "r-step", "tool.call", "tool", {"tool": "mcp__refund__get_ledger", "call_id": "call_a", "arguments": {"order_id": "ORD-1"}}),
                Event(2, "r-r2", "r-c2", "tool.result", "tool", {"call_id": "call_a", "result": {"net": 0}}),
                Event(3, "r-c1", "r-step", "tool.call", "tool", {"tool": "mcp__refund__get_order", "call_id": "call_b", "arguments": {"order_id": "ORD-1"}}),
                Event(4, "r-r1", "r-c1", "tool.result", "tool", {"call_id": "call_b", "result": {"status": "delivered"}}),
                Event(5, "r-c3", "r-step", "tool.call", "tool", {"tool": "mcp__refund__list_refunds", "call_id": "call_c", "arguments": {"order_id": "ORD-1"}}),
                Event(6, "r-r3", "r-c3", "tool.result", "tool", {"call_id": "call_c", "result": {"count": 1}}),
            ],
        )
        d_re = diff_traces(base, reordered)
        _assert_exact_once_coverage(self, base, reordered, d_re)
        self.assertEqual(len(d_re.changed), 0)
        self.assertEqual(len(d_re.added), 2)
        self.assertEqual(len(d_re.removed), 2)

    def test_shifted_ancestor_indices_no_false_reparent_vs_genuine_reparent(self) -> None:
        base = _make_trace(
            task_id="topo",
            version="v1",
            events=[
                Event(0, "b-turn", None, "turn.start", "runtime", {"turn": 1}),
                Event(1, "b-step", "b-turn", "step.start", "runtime", {"step": 1}),
                Event(2, "b-gen", "b-step", "model.generation", "prompt", {"text": "check"}),
                Event(3, "b-call", "b-step", "tool.call", "tool", {"tool": "get_ledger", "call_id": "c1", "arguments": {"order_id": "ORD-1"}}),
                Event(4, "b-res", "b-call", "tool.result", "tool", {"call_id": "c1", "result": {"ok": True}}),
                Event(5, "b-end", "b-step", "step.end", "runtime", {"step": 1}),
            ],
        )
        # Insert an event before b-step so parent indices shift (b-step: 1->2, b-call: 3->4).
        cand_shifted = _make_trace(
            task_id="topo",
            version="v2",
            events=[
                Event(0, "c-turn", None, "turn.start", "runtime", {"turn": 1}),
                Event(1, "c-retry", "c-turn", "llm.retry", "runtime", {"retry": 1}),
                Event(2, "c-step", "c-turn", "step.start", "runtime", {"step": 1}),
                Event(3, "c-gen", "c-step", "model.generation", "prompt", {"text": "check"}),
                Event(4, "c-call", "c-step", "tool.call", "tool", {"tool": "get_ledger", "call_id": "c2", "arguments": {"order_id": "ORD-1"}}),
                Event(5, "c-res", "c-call", "tool.result", "tool", {"call_id": "c2", "result": {"ok": True}}),
                Event(6, "c-end", "c-step", "step.end", "runtime", {"step": 1}),
            ],
        )
        d_shift = diff_traces(base, cand_shifted)
        _assert_exact_once_coverage(self, base, cand_shifted, d_shift)
        self.assertEqual([ed.candidate_event_id for ed in d_shift.added], ["c-retry"])
        self.assertEqual(d_shift.removed, [])
        self.assertEqual(d_shift.changed, [])

        # Shift-masked genuine reparent: base_res parent is b-call(3), cand_res parent is
        # c-gen(3) whose numerical index is also 3 even though b-call shifted to index 4.
        cand_masked_reparent = _make_trace(
            task_id="topo",
            version="v2",
            events=[
                Event(0, "c-turn", None, "turn.start", "runtime", {"turn": 1}),
                Event(1, "c-retry", "c-turn", "llm.retry", "runtime", {"retry": 1}),
                Event(2, "c-step", "c-turn", "step.start", "runtime", {"step": 1}),
                Event(3, "c-gen", "c-step", "model.generation", "prompt", {"text": "check"}),
                Event(4, "c-call", "c-step", "tool.call", "tool", {"tool": "get_ledger", "call_id": "c2", "arguments": {"order_id": "ORD-1"}}),
                Event(5, "c-res", "c-gen", "tool.result", "tool", {"call_id": "c2", "result": {"ok": True}}),
                Event(6, "c-end", "c-step", "step.end", "runtime", {"step": 1}),
            ],
        )
        d_rep = diff_traces(base, cand_masked_reparent)
        _assert_exact_once_coverage(self, base, cand_masked_reparent, d_rep)
        self.assertEqual([ed.candidate_event_id for ed in d_rep.added], ["c-retry"])
        self.assertEqual(len(d_rep.changed), 1)
        self.assertEqual(d_rep.changed[0].baseline_event_id, "b-res")
        self.assertEqual(d_rep.changed[0].candidate_event_id, "c-res")
        self.assertEqual(d_rep.changed[0].field_diffs, {"parent_index": {"change": "changed", "before": 3, "after": 3}})

        # Reparenting to an inserted unaligned node and to root must also be detected.
        cand_new_parent = _make_trace(
            task_id="topo",
            version="v2",
            events=[
                Event(0, "c-turn", None, "turn.start", "runtime", {"turn": 1}),
                Event(1, "c-wrapper", "c-turn", "llm.retry", "runtime", {"retry": 1}),
                Event(2, "c-step", "c-turn", "step.start", "runtime", {"step": 1}),
                Event(3, "c-gen", "c-wrapper", "model.generation", "prompt", {"text": "check"}),
                Event(4, "c-call", "c-step", "tool.call", "tool", {"tool": "get_ledger", "call_id": "c2", "arguments": {"order_id": "ORD-1"}}),
                Event(5, "c-res", None, "tool.result", "tool", {"call_id": "c2", "result": {"ok": True}}),
                Event(6, "c-end", "c-step", "step.end", "runtime", {"step": 1}),
            ],
        )
        d_np = diff_traces(base, cand_new_parent)
        _assert_exact_once_coverage(self, base, cand_new_parent, d_np)
        changed_by_id = {ed.baseline_event_id: ed for ed in d_np.changed}
        self.assertEqual(set(changed_by_id.keys()), {"b-gen", "b-res"})
        self.assertEqual(changed_by_id["b-gen"].field_diffs, {"parent_index": {"change": "changed", "before": 1, "after": 1}})
        self.assertEqual(changed_by_id["b-res"].field_diffs, {"parent_index": {"change": "changed", "before": 3, "after": None}})

    def test_tool_parameter_change_vs_route_replacement(self) -> None:
        base_param = _make_trace(
            task_id="param-vs-route",
            version="v1",
            events=[
                Event(0, "b-step", None, "step.start", "runtime", {"step": 1}),
                Event(1, "b-c1", "b-step", "tool.call", "tool", {"tool": "submit_refund", "call_id": "c1", "arguments": {"order_id": "ORD-1", "amount_cents": 5000}}),
                Event(2, "b-r1", "b-c1", "tool.result", "tool", {"call_id": "c1", "result": {"status": "ok"}}),
            ],
        )
        cand_param = _make_trace(
            task_id="param-vs-route",
            version="v2",
            events=[
                Event(0, "c-step", None, "step.start", "runtime", {"step": 1}),
                Event(1, "c-cp", "c-step", "tool.call", "tool", {"tool": "get_policy", "call_id": "c0", "arguments": {"order_id": "ORD-1"}}),
                Event(2, "c-rp", "c-cp", "tool.result", "tool", {"call_id": "c0", "result": {"cap": 4000}}),
                Event(3, "c-c1", "c-step", "tool.call", "tool", {"tool": "submit_refund", "call_id": "c2", "arguments": {"order_id": "ORD-1", "amount_cents": 4000}}),
                Event(4, "c-r1", "c-c1", "tool.result", "tool", {"call_id": "c2", "result": {"status": "ok"}}),
            ],
        )
        d_param = diff_traces(base_param, cand_param)
        _assert_exact_once_coverage(self, base_param, cand_param, d_param)
        self.assertEqual([ed.candidate_event_id for ed in d_param.added], ["c-cp", "c-rp"])
        self.assertEqual(len(d_param.changed), 1)
        self.assertEqual(d_param.changed[0].baseline_event_id, "b-c1")
        self.assertEqual(d_param.changed[0].candidate_event_id, "c-c1")
        self.assertEqual(
            d_param.changed[0].field_diffs,
            {
                "payload.arguments": {
                    "change": "changed",
                    "before": {"order_id": "ORD-1", "amount_cents": 5000},
                    "after": {"order_id": "ORD-1", "amount_cents": 4000},
                }
            },
        )

        # Tool route replacement with missing payload.tool on tool.result and swapped order
        # inside the replace hunk must pair call<->call and result<->result, never cross-pair.
        base_route = _make_trace(
            task_id="route-replace",
            version="v1",
            events=[
                Event(0, "b-step", None, "step.start", "runtime", {"step": 1}),
                Event(1, "b-c1", "b-step", "tool.call", "tool", {"tool": "legacy_ledger", "call_id": "c1", "arguments": {"order_id": "ORD-1"}}),
                Event(2, "b-r1", "b-c1", "tool.result", "tool", {"call_id": "c1", "result": {"settled": 0}}),
                Event(3, "b-end", "b-step", "step.end", "runtime", {"step": 1}),
            ],
        )
        cand_route = _make_trace(
            task_id="route-replace",
            version="v2",
            events=[
                Event(0, "c-step", None, "step.start", "runtime", {"step": 1}),
                Event(1, "c-r1", "c-c1", "tool.result", "tool", {"call_id": "c2", "result": {"settled": 0}}),
                Event(2, "c-c1", "c-step", "tool.call", "tool", {"tool": "authoritative_ledger_v2", "call_id": "c2", "arguments": {"order_id": "ORD-1"}}),
                Event(3, "c-end", "c-step", "step.end", "runtime", {"step": 1}),
            ],
        )
        d_route = diff_traces(base_route, cand_route)
        _assert_exact_once_coverage(self, base_route, cand_route, d_route)
        self.assertEqual(d_route.added, [])
        self.assertEqual(d_route.removed, [])
        changed_by_b = {ed.baseline_event_id: ed for ed in d_route.changed}
        self.assertEqual(changed_by_b["b-c1"].candidate_event_id, "c-c1")
        self.assertEqual(
            changed_by_b["b-c1"].field_diffs["payload.tool"],
            {"change": "changed", "before": "legacy_ledger", "after": "authoritative_ledger_v2"},
        )
        self.assertEqual(changed_by_b["b-r1"].candidate_event_id, "c-r1")
        self.assertEqual(changed_by_b["b-r1"].field_diffs, {})
        attr_route = attribute_divergence(d_route, manifest=None)
        self.assertEqual(attr_route.category, "tool_routing")

    def test_duplicate_same_tool_calls_exact_once_coverage(self) -> None:
        base = _make_trace(
            task_id="dup-tools",
            version="v1",
            events=[
                Event(0, "b-step", None, "step.start", "runtime", {"step": 1}),
                Event(1, "b-c1", "b-step", "tool.call", "tool", {"tool": "get_order", "call_id": "dup", "arguments": {"order_id": "ORD-1"}}),
                Event(2, "b-r1", "b-c1", "tool.result", "tool", {"call_id": "dup", "result": {"id": "ORD-1"}}),
                Event(3, "b-c2", "b-step", "tool.call", "tool", {"tool": "get_order", "call_id": "c2", "arguments": {"order_id": "ORD-2"}}),
                Event(4, "b-r2", "b-c2", "tool.result", "tool", {"call_id": "c2", "result": {"id": "ORD-2"}}),
                Event(5, "b-c3", "b-step", "tool.call", "tool", {"tool": "get_order", "call_id": "c3", "arguments": {"order_id": "ORD-3"}}),
                Event(6, "b-r3", "b-c3", "tool.result", "tool", {"call_id": "c3", "result": {"id": "ORD-3"}}),
                # Conflicting call_id reused by a distinct tool must stay ambiguous for call_id fallback.
                Event(7, "b-c4", "b-step", "tool.call", "tool", {"tool": "get_ledger", "call_id": "dup", "arguments": {"order_id": "ORD-1"}}),
                Event(8, "b-r4", "b-step", "tool.result", "tool", {"call_id": "dup", "result": {"settled": 0}}),
            ],
        )
        cand = _make_trace(
            task_id="dup-tools",
            version="v2",
            events=[
                Event(0, "c-step", None, "step.start", "runtime", {"step": 1}),
                Event(1, "c-c1", "c-step", "tool.call", "tool", {"tool": "get_order", "call_id": "x1", "arguments": {"order_id": "ORD-1"}}),
                Event(2, "c-r1", "c-c1", "tool.result", "tool", {"call_id": "x1", "result": {"id": "ORD-1"}}),
                Event(3, "c-c2", "c-step", "tool.call", "tool", {"tool": "get_order", "call_id": "x2", "arguments": {"order_id": "ORD-9"}}),
                Event(4, "c-r2", "c-c2", "tool.result", "tool", {"call_id": "x2", "result": {"id": "ORD-9"}}),
                Event(5, "c-c4", "c-step", "tool.call", "tool", {"tool": "get_ledger", "call_id": "x4", "arguments": {"order_id": "ORD-1"}}),
                Event(6, "c-r4", "c-step", "tool.result", "tool", {"call_id": "x4", "result": {"settled": 0}}),
            ],
        )
        base_tools = _resolve_tool_names(base.events)
        self.assertEqual(base_tools[2], "get_order")  # resolved via parent_event_id
        self.assertIsNone(base_tools[8])  # ambiguous call_id without tool-call parent

        diff = diff_traces(base, cand)
        _assert_exact_once_coverage(self, base, cand, diff)
        self.assertEqual(diff.added, [])
        self.assertEqual([ed.baseline_event_id for ed in diff.removed], ["b-c3", "b-r3"])
        changed_by_b = {ed.baseline_event_id: ed for ed in diff.changed}
        self.assertIn("b-c2", changed_by_b)
        self.assertIn("payload.arguments", changed_by_b["b-c2"].field_diffs)

    def test_version_only_prompt_anchor_ignored_and_genuine_persona_preserved(self) -> None:
        base_anchor = Event(
            0,
            "ev-prompt-system",
            None,
            "prompt.system",
            "prompt",
            {
                "persona_prefix": "Verify ledger before refunding.",
                "version_key": "baseline",
                "agent_version": "refund-ops@v1.0.0",
                "provenance": "configured_dsh_persona_prefix",
            },
        )
        cand_version_only = Event(
            0,
            "ev-prompt-system",
            None,
            "prompt.system",
            "prompt",
            {
                "persona_prefix": "Verify ledger before refunding.",
                "version_key": "candidate",
                "agent_version": "refund-ops@v1.1.0",
                "provenance": "configured_dsh_persona_prefix",
            },
        )
        raw_base_snapshot = copy.deepcopy(base_anchor.payload)
        raw_cand_snapshot = copy.deepcopy(cand_version_only.payload)

        d_same = diff_traces(
            _make_trace(task_id="anchor", version="refund-ops@v1.0.0", events=[base_anchor]),
            _make_trace(task_id="anchor", version="refund-ops@v1.1.0", events=[cand_version_only]),
        )
        self.assertTrue(d_same.identical)
        self.assertIsNone(d_same.first_divergence)
        self.assertEqual(base_anchor.payload, raw_base_snapshot)
        self.assertEqual(cand_version_only.payload, raw_cand_snapshot)
        self.assertEqual(d_same.baseline_version, "refund-ops@v1.0.0")
        self.assertEqual(d_same.candidate_version, "refund-ops@v1.1.0")

        # Genuine persona text change remains first divergence without bookkeeping field noise.
        cand_persona = Event(
            0,
            "ev-prompt-system",
            None,
            "prompt.system",
            "prompt",
            {
                "persona_prefix": "Always verify ledger, policy, and refund records before deciding.",
                "version_key": "candidate",
                "agent_version": "refund-ops@v1.1.0",
                "provenance": "configured_dsh_persona_prefix",
            },
        )
        manifest = ChangeManifest(
            "refund-ops@v1.0.0",
            "refund-ops@v1.1.0",
            [ChangeItem("prompt", "system-prompt.personaPrefix", "Upgrade prompt procedure")],
        )
        d_persona = diff_traces(
            _make_trace(task_id="anchor", version="refund-ops@v1.0.0", events=[base_anchor]),
            _make_trace(task_id="anchor", version="refund-ops@v1.1.0", events=[cand_persona]),
        )
        self.assertFalse(d_persona.identical)
        assert d_persona.first_divergence is not None and d_persona.first_divergence.event_diff is not None
        self.assertEqual(d_persona.first_divergence.baseline_index, 0)
        self.assertEqual(list(d_persona.first_divergence.event_diff.field_diffs.keys()), ["payload.persona_prefix"])
        attr = attribute_divergence(d_persona, manifest)
        self.assertEqual(attr.category, "prompt")
        self.assertEqual(attr.evidence_event_ids, ["ev-prompt-system"])

        # Non-anchor prompt.system and business version fields remain visible.
        d_other_prov = diff_traces(
            _make_trace(
                task_id="non-anchor",
                version="v1",
                events=[
                    Event(
                        0,
                        "p1",
                        None,
                        "prompt.system",
                        "prompt",
                        {"persona_prefix": "same", "agent_version": "1.0", "version_key": "a", "provenance": "other"},
                    )
                ],
            ),
            _make_trace(
                task_id="non-anchor",
                version="v2",
                events=[
                    Event(
                        0,
                        "p2",
                        None,
                        "prompt.system",
                        "prompt",
                        {"persona_prefix": "same", "agent_version": "2.0", "version_key": "b", "provenance": "other"},
                    )
                ],
            ),
        )
        self.assertFalse(d_other_prov.identical)
        assert d_other_prov.first_divergence is not None and d_other_prov.first_divergence.event_diff is not None
        self.assertEqual(
            sorted(d_other_prov.first_divergence.event_diff.field_diffs.keys()),
            ["payload.agent_version", "payload.version_key"],
        )

        d_biz_version = diff_traces(
            _make_trace(
                task_id="biz-ver",
                version="v1",
                events=[Event(0, "t1", None, "tool.call", "tool", {"tool": "get_policy", "arguments": {"agent_version": "v1", "version_key": "k1"}})],
            ),
            _make_trace(
                task_id="biz-ver",
                version="v2",
                events=[Event(0, "t2", None, "tool.call", "tool", {"tool": "get_policy", "arguments": {"agent_version": "v2", "version_key": "k2"}})],
            ),
        )
        self.assertFalse(d_biz_version.identical)
        self.assertIn("payload.arguments", d_biz_version.changed[0].field_diffs)

    def test_fresh_transport_call_ids_ignored_and_business_ids_preserved(self) -> None:
        base_events = [
            Event(
                0,
                "b-gen",
                None,
                "model.generation",
                "prompt",
                {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "call_id": "call_1",
                            "tool_call_id": "call_1",
                            "name": "submit_refund",
                            "arguments": {
                                "order_id": "ORD-1",
                                "refund_id": "RF-1",
                                "idempotency_key": "550e8400-e29b-41d4-a716-446655440000",
                                "call_id": "SUP-CALL-100",
                            },
                        }
                    ]
                },
            ),
            Event(
                1,
                "b-call",
                "b-gen",
                "tool.call",
                "tool",
                {
                    "tool": "submit_refund",
                    "call_id": "call_abc1",
                    "tool_call_id": "tc_1",
                    "callId": "cid_1",
                    "toolCallId": "tcid_1",
                    "arguments": {
                        "order_id": "ORD-1",
                        "refund_id": "RF-1",
                        "idempotency_key": "550e8400-e29b-41d4-a716-446655440000",
                        "call_id": "SUP-CALL-100",
                    },
                },
            ),
            Event(
                2,
                "b-res",
                "b-call",
                "tool.result",
                "tool",
                {
                    "call_id": "call_abc1",
                    "tool_call_id": "tc_1",
                    "result": {"refund_id": "RF-1", "idempotency_key": "550e8400-e29b-41d4-a716-446655440000"},
                },
            ),
        ]
        cand_same_events = [
            Event(
                0,
                "c-gen",
                None,
                "model.generation",
                "prompt",
                {
                    "tool_calls": [
                        {
                            "id": "call_fresh_99",
                            "call_id": "call_fresh_99",
                            "tool_call_id": "call_fresh_99",
                            "name": "submit_refund",
                            "arguments": {
                                "order_id": "ORD-1",
                                "refund_id": "RF-1",
                                "idempotency_key": "550e8400-e29b-41d4-a716-446655440000",
                                "call_id": "SUP-CALL-100",
                            },
                        }
                    ]
                },
            ),
            Event(
                1,
                "c-call",
                "c-gen",
                "tool.call",
                "tool",
                {
                    "tool": "submit_refund",
                    "call_id": "call_xyz9",
                    "tool_call_id": "tc_9",
                    "callId": "cid_9",
                    "toolCallId": "tcid_9",
                    "arguments": {
                        "order_id": "ORD-1",
                        "refund_id": "RF-1",
                        "idempotency_key": "550e8400-e29b-41d4-a716-446655440000",
                        "call_id": "SUP-CALL-100",
                    },
                },
            ),
            Event(
                2,
                "c-res",
                "c-call",
                "tool.result",
                "tool",
                {
                    "call_id": "call_xyz9",
                    "tool_call_id": "tc_9",
                    "result": {"refund_id": "RF-1", "idempotency_key": "550e8400-e29b-41d4-a716-446655440000"},
                },
            ),
        ]
        # Even with normalize_uuids=False, non-UUID transport linkage IDs must be ignored.
        d_same = diff_traces(
            _make_trace(task_id="ids", version="v1", events=base_events),
            _make_trace(task_id="ids", version="v2", events=cand_same_events),
            normalize_uuids=False,
        )
        self.assertTrue(d_same.identical, msg=str(d_same.to_dict()))
        self.assertEqual(base_events[1].payload["call_id"], "call_abc1")
        self.assertEqual(base_events[0].payload["tool_calls"][0]["id"], "call_1")

        # Changing business IDs (idempotency_key, order_id, refund_id, nested call_id) must diff.
        for field, new_val in (
            ("idempotency_key", "660e8400-e29b-41d4-a716-446655440000"),
            ("order_id", "ORD-2"),
            ("refund_id", "RF-2"),
            ("call_id", "SUP-CALL-200"),
        ):
            with self.subTest(business_field=field):
                mutated = copy.deepcopy(cand_same_events)
                mutated[1] = Event(
                    mutated[1].seq,
                    mutated[1].event_id,
                    mutated[1].parent_event_id,
                    mutated[1].type,
                    mutated[1].source,
                    {
                        **mutated[1].payload,
                        "arguments": {**mutated[1].payload["arguments"], field: new_val},
                    },
                )
                d_mut = diff_traces(
                    _make_trace(task_id="ids", version="v1", events=base_events),
                    _make_trace(task_id="ids", version="v2", events=mutated),
                )
                self.assertFalse(d_mut.identical)
                self.assertIn("payload.arguments", d_mut.changed[0].field_diffs)

    @unittest.skipUnless(LIVE_SUITE_DIR.is_dir(), "live suite directory not present")
    def test_real_live_suite_pairs(self) -> None:
        manifest = load_manifest(LIVE_SUITE_DIR / "manifest.json")
        by_task: dict[str, dict[str, Trace]] = {}
        for path in sorted((LIVE_SUITE_DIR / "runs").glob("*.json")):
            trace = load_trace(path)
            by_task.setdefault(trace.task_id, {})[trace.metadata["provenance"]["version_key"]] = trace

        self.assertEqual(
            set(by_task.keys()),
            {"refund-timeout-recovery", "partial-refund-cap", "evidence-reconciliation-report"},
        )

        for task_id, pair in sorted(by_task.items()):
            with self.subTest(task_id=task_id):
                base, cand = pair["baseline"], pair["candidate"]
                raw_prompt_b = copy.deepcopy(base.events[0].payload)
                raw_prompt_c = copy.deepcopy(cand.events[0].payload)
                diff = diff_traces(base, cand)
                _assert_exact_once_coverage(self, base, cand, diff)

                self.assertFalse(diff.identical)
                assert diff.first_divergence is not None and diff.first_divergence.event_diff is not None
                self.assertEqual(diff.first_divergence.event_diff.baseline_event_id, "ev-prompt-system")
                self.assertEqual(
                    list(diff.first_divergence.event_diff.field_diffs.keys()),
                    ["payload.persona_prefix"],
                )
                # No bookkeeping, transport call_id, or shifted payload.tool diffs on real pairs.
                for ed in diff.changed:
                    self.assertNotIn("payload.call_id", ed.field_diffs)
                    self.assertNotIn("payload.tool", ed.field_diffs)
                    if task_id == "evidence-reconciliation-report" and "parent_index" in ed.field_diffs:
                        # Genuine mismatch: baseline step 5 end (dsh-64) aligned with candidate step 3 end (dsh-56).
                        self.assertEqual(ed.baseline_event_id, "dsh-64")
                        self.assertEqual(ed.candidate_event_id, "dsh-56")
                        self.assertEqual(ed.field_diffs["payload.step"], {"change": "changed", "before": 5, "after": 3})
                    else:
                        self.assertNotIn("parent_index", ed.field_diffs)

                attr = attribute_divergence(diff, manifest)
                self.assertEqual(attr.category, "prompt")
                self.assertEqual(attr.evidence_event_ids, ["ev-prompt-system"])
                # Raw payloads preserved.
                self.assertEqual(base.events[0].payload, raw_prompt_b)
                self.assertEqual(cand.events[0].payload, raw_prompt_c)
                self.assertIn("agent_version", base.events[0].payload)
                self.assertIn("version_key", base.events[0].payload)


if __name__ == "__main__":
    unittest.main()
