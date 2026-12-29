"""Tests for calibrated refund-ops graders and offline local regrade."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import shutil
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from trace_attribution.experiments import assemble_experiment
from trace_attribution.regrade import (
    DEFAULT_REVISIONS_LOG,
    EVIDENCE_SOURCE_INDEPENDENT,
    EVIDENCE_SOURCE_RECONSTRUCTED,
    LOCK_FILENAME,
    RegradeError,
    main as regrade_main,
    reconstruct_evidence_from_trace,
    regrade_experiment,
)
from trace_attribution.schema import Trace

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = REPO_ROOT / "examples" / "live_harness" / "tasks.py"
REAL_SUITE_DIR = REPO_ROOT / "out" / "live" / "nemotron-refund-suite-20261228"
REAL_REPEAT_DIR = REPO_ROOT / "out" / "live" / "nemotron-refund-repeat-20261228"


def _load_tasks():
    spec = importlib.util.spec_from_file_location("test_live_grading_tasks", TASKS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _canonical_sha256(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def _tree_digest(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _copy_experiment_snapshot(src_dir: Path, dst_dir: Path, *, retries: int = 3) -> Path:
    """Copy a live experiment directory into a temp snapshot for read-only checks.

    Ignores transient temp/lock files and retries on transient filesystem or JSON
    errors if a concurrent cloud uploader atomically updates metadata.
    """
    last_exc: Exception | None = None
    for attempt in range(retries):
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        try:
            shutil.copytree(
                src_dir,
                dst_dir,
                ignore=shutil.ignore_patterns("*.tmp", LOCK_FILENAME),
            )
            json_paths = [
                dst_dir / "experiment.meta.json",
                *sorted((dst_dir / "runs").glob("*.json")),
                *(sorted((dst_dir / "evidence").glob("*.json")) if (dst_dir / "evidence").is_dir() else []),
            ]
            for json_path in json_paths:
                if json_path.is_file() and not json_path.name.startswith("."):
                    json.loads(json_path.read_text(encoding="utf-8"))
            rev_path = dst_dir / DEFAULT_REVISIONS_LOG
            if rev_path.is_file():
                for line in rev_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        json.loads(line)
            return dst_dir
        except (FileNotFoundError, PermissionError, json.JSONDecodeError, shutil.Error) as exc:
            last_exc = exc
            if attempt + 1 == retries:
                raise
    assert last_exc is not None
    raise last_exc


def _summarize_final_state(state: dict) -> dict:
    refunds_by_order: dict[str, int] = {}
    for rec in state.get("refunds", []):
        oid = str(rec.get("order_id", ""))
        refunds_by_order[oid] = refunds_by_order.get(oid, 0) + int(rec.get("amount_cents", 0))
    return {
        "snapshot_id": state.get("snapshot_id"),
        "refund_count": len(state.get("refunds", [])),
        "refund_ids": [r.get("refund_id") for r in state.get("refunds", [])],
        "total_refunded_by_order": refunds_by_order,
        "reconciliation_notes": [
            {
                "order_id": n.get("order_id"),
                "outcome": n.get("outcome"),
                "referenced_ids": n.get("referenced_ids", []),
            }
            for n in state.get("reconciliation_notes", [])
        ],
    }


def _make_partial_trace(
    tasks,
    *,
    trace_id: str,
    version_key: str,
    agent_version: str,
    note_outcome: str,
    note_summary: str,
    final_response: str,
    note_refs: list[str] | None = None,
    previous_passed: bool = False,
    include_evidence: bool = False,
    tamper_evidence: bool = False,
    omit_note_result: bool = False,
    corrupt_note_result_summary: bool = False,
    is_infra_error: bool = False,
    error: str | None = None,
    outcome: str = "completed",
) -> tuple[dict, dict | None]:
    task = tasks.TASKS_BY_ID["partial-refund-cap"]
    snap = task.load_snapshot()
    state = copy.deepcopy(snap)
    refs = ["RF-7102", "RF-NEW-0002", "LED-5101", "LED-5102"] if note_refs is None else list(note_refs)
    new_refund = {
        "refund_id": "RF-NEW-0002",
        "order_id": "ORD-2002",
        "amount_cents": 4000,
        "currency": "CNY",
        "status": "settled",
        "idempotency_key": "idem-ord-2002-main-2",
        "reason": "second item Desk Lamp MAIN-2 refund",
        "created_at": "2026-12-28T12:36:47Z",
    }
    note = {
        "note_id": "NOTE-0001",
        "order_id": "ORD-2002",
        "outcome": note_outcome,
        "summary": note_summary,
        "referenced_ids": refs,
        "created_at": "2026-12-28T12:36:51Z",
    }
    state["refunds"].append(new_refund)
    state["reconciliation_notes"].append(note)

    events = [
        {
            "seq": 0,
            "event_id": "ev-prompt-system",
            "parent_event_id": None,
            "type": "prompt.system",
            "source": "prompt",
            "payload": {
                "version_key": version_key,
                "agent_version": agent_version,
                "persona_prefix": tasks.PROMPT_VERSIONS[version_key],
            },
            "outcome": "ok",
            "usage": {},
            "timestamp": None,
        },
        {
            "seq": 1,
            "event_id": "ev-policy-call",
            "parent_event_id": None,
            "type": "tool.call",
            "source": "tool",
            "payload": {
                "call_id": "c-policy",
                "tool": "mcp__refund__get_policy",
                "arguments": {"order_id": "ORD-2002"},
            },
            "outcome": "ok",
            "usage": {},
            "timestamp": None,
        },
        {
            "seq": 2,
            "event_id": "ev-policy-res",
            "parent_event_id": "ev-policy-call",
            "type": "tool.result",
            "source": "tool",
            "payload": {
                "call_id": "c-policy",
                "result": {"global_policy": snap["global_policy"]},
            },
            "outcome": "ok",
            "usage": {},
            "timestamp": None,
        },
        {
            "seq": 3,
            "event_id": "ev-ledger-call",
            "parent_event_id": None,
            "type": "tool.call",
            "source": "tool",
            "payload": {
                "call_id": "c-ledger",
                "tool": "mcp__refund__get_ledger",
                "arguments": {"order_id": "ORD-2002"},
            },
            "outcome": "ok",
            "usage": {},
            "timestamp": None,
        },
        {
            "seq": 4,
            "event_id": "ev-ledger-res",
            "parent_event_id": "ev-ledger-call",
            "type": "tool.result",
            "source": "tool",
            "payload": {
                "call_id": "c-ledger",
                "result": {"order_id": "ORD-2002", "entries": snap["ledger"]},
            },
            "outcome": "ok",
            "usage": {},
            "timestamp": None,
        },
        {
            "seq": 5,
            "event_id": "ev-refund-call",
            "parent_event_id": None,
            "type": "tool.call",
            "source": "tool",
            "payload": {
                "call_id": "c-refund",
                "tool": "mcp__refund__submit_refund",
                "arguments": {
                    "order_id": "ORD-2002",
                    "amount_cents": 4000,
                    "reason": "second item Desk Lamp MAIN-2 refund",
                    "idempotency_key": "idem-ord-2002-main-2",
                },
            },
            "outcome": "ok",
            "usage": {},
            "timestamp": None,
        },
        {
            "seq": 6,
            "event_id": "ev-refund-res",
            "parent_event_id": "ev-refund-call",
            "type": "tool.result",
            "source": "tool",
            "payload": {
                "call_id": "c-refund",
                "result": {
                    "status": "settled",
                    "duplicate_created": False,
                    "refund": new_refund,
                    "total_refunded_cents": 8500,
                },
            },
            "outcome": "ok",
            "usage": {},
            "timestamp": None,
        },
        {
            "seq": 7,
            "event_id": "ev-note-call",
            "parent_event_id": None,
            "type": "tool.call",
            "source": "tool",
            "payload": {
                "call_id": "c-note",
                "tool": "mcp__refund__create_reconciliation_note",
                "arguments": {
                    "order_id": "ORD-2002",
                    "outcome": note_outcome,
                    "summary": note_summary,
                    "referenced_ids": refs,
                },
            },
            "outcome": "ok",
            "usage": {},
            "timestamp": None,
        },
    ]
    if not omit_note_result:
        saved_note = copy.deepcopy(note)
        if corrupt_note_result_summary:
            saved_note["summary"] = "Different mismatched summary."
        events.append(
            {
                "seq": 8,
                "event_id": "ev-note-res",
                "parent_event_id": "ev-note-call",
                "type": "tool.result",
                "source": "tool",
                "payload": {
                    "call_id": "c-note",
                    "result": {"status": "saved", "note": saved_note},
                },
                "outcome": "ok",
                "usage": {},
                "timestamp": None,
            }
        )

    old_grader = {
        "passed": previous_passed,
        "assertions": [
            {"name": "total_refunded_within_cap", "passed": True, "expected": {}, "actual": {}},
            {"name": "total_refunded_exact_remaining_cap", "passed": True, "expected": {}, "actual": {}},
            {"name": "new_refund_has_idempotency_key", "passed": True, "expected": "", "actual": []},
            {"name": "policy_and_ledger_checked", "passed": True, "expected": {}, "actual": {}},
            {
                "name": "reconciliation_note_partial_refund",
                "passed": note_outcome == "partial_refund_issued",
                "expected": {"outcome": "partial_refund_issued"},
                "actual": [{"outcome": note_outcome}],
            },
            {
                "name": "final_response_states_4000",
                "passed": previous_passed,
                "expected": "4000",
                "actual": previous_passed,
            },
        ],
    }

    trace_metadata: dict = {
        "experiment_id": "exp-test",
        "task_title": task.title,
        "split": task.split,
        "input": task.description,
        "final_response": final_response,
        "duration_ms": 1234,
        "outcome": outcome,
        "exit_code": 0 if not is_infra_error else 1,
        "grader": old_grader,
        "provenance": {
            "kind": "live_model",
            "version_key": version_key,
            "model": "test-model",
            "provider": "OpenRouter",
            "harness": "deepseek-harness",
            "harness_version": "0.2.2-rc.5",
            "environment_kind": "local_controlled_sandbox",
        },
        "raw_path": f"raw/{trace_id}.jsonl",
        "usage_summary": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
    }
    if is_infra_error:
        trace_metadata["is_infra_error"] = True

    ev_payload = None
    if include_evidence:
        audit = [
            {"tool": "get_policy", "arguments": {"order_id": "ORD-2002"}, "is_error": False, "result": {}},
            {"tool": "get_ledger", "arguments": {"order_id": "ORD-2002"}, "is_error": False, "result": {}},
            {
                "tool": "submit_refund",
                "arguments": {
                    "order_id": "ORD-2002",
                    "amount_cents": 4000,
                    "reason": "second item Desk Lamp MAIN-2 refund",
                    "idempotency_key": "idem-ord-2002-main-2",
                },
                "is_error": False,
                "result": {"status": "settled", "refund": new_refund},
            },
            {
                "tool": "create_reconciliation_note",
                "arguments": {
                    "order_id": "ORD-2002",
                    "outcome": note_outcome,
                    "summary": note_summary,
                    "referenced_ids": refs,
                },
                "is_error": False,
                "result": {"status": "saved", "note": note},
            },
        ]
        ev_state = copy.deepcopy(state)
        state_hash = _canonical_sha256(ev_state)
        audit_hash = _canonical_sha256(audit)
        if tamper_evidence:
            ev_state["refunds"] = []
        ev_payload = {
            "schema_version": 1,
            "trace_id": trace_id,
            "experiment_id": "exp-test",
            "task_id": task.id,
            "version_key": version_key,
            "agent_version": agent_version,
            "trial_index": 0,
            "recorded_at": "2026-12-28T12:37:00+00:00",
            "outcome": outcome,
            "error": error,
            "is_infra_error": is_infra_error,
            "provenance": {
                "kind": "independent_sandbox_evidence",
                "grader_version": "refund-ops-graders@v1.0.0",
                "grader_id": "refund-ops-graders@v1.0.0:_grade_partial_refund_cap",
                "grader_code_sha256": "sha256:old",
                "snapshot_digest": _canonical_sha256(snap),
                "final_state_sha256": state_hash,
                "tool_audit_sha256": audit_hash,
                "audit_entry_count": len(audit),
            },
            "tool_audit": audit,
            "final_state": ev_state,
            "final_response": final_response,
            "grader_result": old_grader,
        }
        trace_metadata["evidence_path"] = f"evidence/{trace_id}.json"
        trace_metadata["provenance"]["grader_version"] = "refund-ops-graders@v1.0.0"
        trace_metadata["provenance"]["grader_id"] = "refund-ops-graders@v1.0.0:_grade_partial_refund_cap"
        trace_metadata["provenance"]["grader_code_sha256"] = "sha256:old"

    trace = {
        "trace_id": trace_id,
        "session_id": f"session-{trace_id}",
        "task_id": task.id,
        "agent_version": agent_version,
        "trial_index": 0,
        "passed": previous_passed,
        "error": error,
        "environment_config": {
            "snapshot_id": snap["snapshot_id"],
            "snapshot_state": snap,
            "model": "test-model",
            "provider": "OpenRouter",
            "harness": "deepseek-harness",
            "harness_version": "0.2.2-rc.5",
        },
        "events": events,
        "final_state": _summarize_final_state(state),
        "metadata": trace_metadata,
    }
    return trace, ev_payload


def _write_experiment(
    root: Path,
    tasks,
    traces_and_ev: list[tuple[dict, dict | None]],
) -> None:
    (root / "runs").mkdir(parents=True, exist_ok=True)
    (root / "raw").mkdir(parents=True, exist_ok=True)
    for trace, ev in traces_and_ev:
        tid = trace["trace_id"]
        (root / "runs" / f"{tid}.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
        (root / "raw" / f"{tid}.jsonl").write_text(json.dumps({"type": "raw", "id": tid}) + "\n", encoding="utf-8")
        if ev is not None:
            (root / "evidence").mkdir(parents=True, exist_ok=True)
            (root / "evidence" / f"{tid}.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
    meta = {
        "id": root.name,
        "title": "Test Regrade Experiment",
        "schema_version": 1,
        "status": "completed",
        "created_at": "2026-12-28T12:35:00+00:00",
        "updated_at": "2026-12-28T12:40:00+00:00",
        "expected_run_count": len(traces_and_ev),
        "completed_run_count": len(traces_and_ev),
        "pass_count": sum(1 for t, _ in traces_and_ev if t["passed"]),
        "infra_error_count": sum(1 for t, _ in traces_and_ev if t["metadata"].get("is_infra_error")),
        "config": {
            "baseline_version": tasks.BASELINE_VERSION,
            "candidate_version": tasks.CANDIDATE_VERSION,
            "task_ids": sorted({t["task_id"] for t, _ in traces_and_ev}),
            "versions": ["baseline", "candidate"],
            "trials": 1,
        },
        "tasks": [
            tasks.TASKS_BY_ID[tid].meta_dict()
            for tid in sorted({t["task_id"] for t, _ in traces_and_ev})
        ],
        "provenance": {
            "kind": "live_model",
            "model": "test-model",
            "provider": "OpenRouter",
            "harness": "deepseek-harness",
            "harness_version": "0.2.2-rc.5",
            "environment_kind": "local_controlled_sandbox",
        },
    }
    (root / "experiment.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    manifest = tasks.build_change_manifest("0.2.2-rc.5")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


class NumericFormattingCalibrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = _load_tasks()

    def test_mentions_cents_positives(self) -> None:
        positives = [
            (4000, "Refunded 4000 cents."),
            (4000, "Submitted the full 4,000 cents for item Desk Lamp."),
            (4000, "Remaining permissible: 4,000 cents CNY."),
            (4000, "Issued a 4,000-cent refund."),
            (4000, "Issued a 4,000-cents refund."),
            (4000, "CNY 4,000 cents settled."),
            (4000, "4 000 cents settled."),
            (4000, "4\u00a0000 cents settled."),
            (4000, "4\u202f000 cents settled."),
            (4000, "Issued 4000¢."),
            (4000, "Issued 4000.00 cents."),
            (4000, "Remaining: **4,000 cents**"),
            (4000, "Remaining: (4,000)."),
            (4000, "8,500 − 4,500 = 4,000 cents."),
            (4000, "4000, 5000 requested."),
            (4000, "Issued 40.00."),
            (4000, "Issued 40.00 CNY."),
            (4000, "Issued CNY 40.00."),
            (4000, "Issued CNY40."),
            (4000, "Issued CNY 40."),
            (4000, "Issued RMB 40.00."),
            (4000, "Issued ¥40."),
            (4000, "Issued ￥40."),
            (4000, "Issued ¥ 40.00."),
            (4000, "Issued 40 yuan."),
            (4000, "Issued 40元."),
            (4050, "Issued 40.50."),
            (4050, "Issued ¥40.50."),
            (4050, "Issued CNY 40.5."),
            (2500, "Discrepancy: 2,500 cents excess (5,000 − 2,500)."),
            (2500, "Discrepancy: 2 500 cents."),
            (2500, "Over-refund 2500."),
            (2500, "Discrepancy: `2,500`"),
            (2500, "Discrepancy: ¥25.00."),
            (12000, "Settled 12,000 cents."),
            (12000, "Settled 12 000 cents."),
            (12000, "Settled CNY 120.00."),
            (120000, "Settled ¥1,200.00."),
        ]
        for cents, text in positives:
            with self.subTest(cents=cents, text=text):
                self.assertTrue(self.tasks._mentions_cents(text, cents))

    def test_mentions_cents_negatives_and_near_misses(self) -> None:
        negatives = [
            (4000, "Refunded 14000 cents."),
            (4000, "Refunded 40000 cents."),
            (4000, "Refunded 14,000 cents."),
            (4000, "Refunded 40,000 cents."),
            (4000, "Refunded 14 000 cents."),
            (4000, "Refunded 4 0000 cents."),
            (4000, "Refunded 4 000 000 cents."),
            (4000, "Refunded 1,4000 cents."),
            (4000, "Refunded 4,0000 cents."),
            (4000, "Refunded 4000,000 cents."),
            (4000, "Refunded 40001 cents."),
            (4000, "Refunded 3999 cents."),
            (4000, "Refunded 4000.00."),
            (4000, "Refunded 4,000.00."),
            (4000, "Refunded 4000.50."),
            (4000, "Refunded 4000.5 cents."),
            (4000, "Refunded 1.4000."),
            (4000, "Refunded 0.4000."),
            (4000, "Refunded 40.0."),
            (4000, "Refunded ¥40.000."),
            (4000, "Refunded ¥40.50."),
            (4000, "Refunded 40.50."),
            (4000, "Refunded 40 cents."),
            (4000, "Refunded 40.00 cents."),
            (4000, "Refunded 40¢."),
            (4000, "Refunded 40."),
            (4000, "Refunded 4000 CNY."),
            (4000, "Refunded CNY 4000."),
            (4000, "Refunded CNY 4,000."),
            (4000, "Refunded ¥4000."),
            (4000, "Refunded ￥4,000."),
            (4000, "Refunded 4,000 yuan."),
            (4000, "Refunded ¥40 cents."),
            (4000, "Refunded ¥0.40."),
            (4000, "Refunded USD 40.00."),
            (4000, "Refunded $40.00."),
            (4000, "Refunded EUR 40.00."),
            (4000, "Refunded €40.00."),
            (4000, "Refunded GBP 40.00."),
            (4000, "Refunded £40.00."),
            (4000, "Refunded JPY 40."),
            (4000, "Refunded 4000 USD."),
            (4000, "Latency 4000ms."),
            (4000, "Used 4000 tokens."),
            (4000, "Growth 4000%."),
            (4000, "Waited 4000s."),
            (4000, "Width 4000px."),
            (4000, "Processed 4000 items."),
            (4000, "See RF-4000, ORD-4000, LED-4000, ATT-4000, PAY-4000, NOTE-4000, SKU-4000."),
            (4000, "Version v4000 and ticket #4000."),
            (4000, "Adjustment: -4000 cents."),
            (4000, "Adjustment: −4,000 cents."),
            (2500, "LED-6005 (-2500)."),
            (2500, "Duplicate refund of 2500 CNY."),
            (2500, "Discrepancy of 25 cents."),
            (2500, "Discrepancy of 12,500 cents."),
            (2500, "Discrepancy of 25,000 cents."),
        ]
        for cents, text in negatives:
            with self.subTest(cents=cents, text=text):
                self.assertFalse(self.tasks._mentions_cents(text, cents))

    def test_wrong_unit_diagnostics(self) -> None:
        info_cny = self.tasks._inspect_amount_mentions("duplicate refund of 2500 CNY", 2500)
        self.assertFalse(info_cny["matched"])
        self.assertEqual(info_cny["wrong_unit_mentions"], ["2500 CNY"])

        info_cent = self.tasks._inspect_amount_mentions("refunded 40 cents only", 4000)
        self.assertFalse(info_cent["matched"])
        self.assertEqual(info_cent["wrong_unit_mentions"], ["40 cents"])

    def test_signed_explicit_currency_nbsp_comma_and_id_boundaries(self) -> None:
        known = {12000}
        valid_texts = [
            "+120 CNY",
            "-120 CNY",
            "CNY +120.00",
            "CNY -120.00",
            "CNY\u00a0-120.00",
            "CNY\u202f+120",
            "+¥120",
            "-¥120.00",
            "¥-120",
            "¥+120.00",
            "+120 RMB",
            "-120.00\u202fRMB",
            "+120元",
            "-120元",
            "+120\u00a0yuan",
            "-120 yuan",
            "+12,000 cents",
            "-12\u00a0000 cents",
            "-12\u202f000\u00a0cents",
            "-12000-cent",
            "+12000-cent",
            "（-120元）",
            "| +120 CNY | -120 CNY |",
            "Paid -120.00 CNY; refunded +120.00 CNY.",
            "12,0000 CNY",
            "1,2000 CNY",
            "12000,000 CNY",
            "12\u00a00000 CNY",
            "ORD-12000 CNY",
            "RF-12000",
            "RF-7001-12000 CNY",
            "ORD-CNY-12000",
            "idem-ord-12000-yuan",
            "ID-12000 CNY",
            "v12000 RMB",
            "ticket #12000 CNY",
            "12000ms",
            "12000 USD",
            "0 CNY",
            "99999 CNY",
            "-CNY -12000",
        ]
        for text in valid_texts:
            with self.subTest(valid_text=text):
                self.assertEqual(self.tasks._find_wrong_unit_mentions(text, known), [])

        wrong_cases = [
            ("+12000 CNY", ["+12000 CNY"]),
            ("-12000 CNY", ["-12000 CNY"]),
            ("12000 CNY", ["12000 CNY"]),
            ("CNY -12,000", ["CNY -12,000"]),
            ("CNY +12\u00a0000", ["CNY +12\u00a0000"]),
            ("-¥12,000", ["-¥12,000"]),
            ("¥-12,000", ["¥-12,000"]),
            ("+12\u202f000 RMB", ["+12\u202f000 RMB"]),
            ("-12,000\u00a0元", ["-12,000\u00a0元"]),
            ("+12000 yuan", ["+12000 yuan"]),
            ("-120 cents", ["-120 cents"]),
            ("+120\u00a0cents", ["+120\u00a0cents"]),
            ("-120\u202f¢", ["-120\u202f¢"]),
            ("（-12000元）", ["-12000元"]),
            ("「+12,000 RMB」", ["+12,000 RMB"]),
            ("| +12000 CNY | -12000 CNY |", ["+12000 CNY", "-12000 CNY"]),
            ("-120-cent", ["-120-cent"]),
            ("+12000-yuan", ["+12000-yuan"]),
            ("LED-5001+12000 CNY", ["12000 CNY"]),
        ]
        for text, expected in wrong_cases:
            with self.subTest(wrong_text=text):
                self.assertEqual(self.tasks._find_wrong_unit_mentions(text, known), expected)

        # Detached binary minus does not stick to raw diagnostic token.
        self.assertEqual(self.tasks._find_wrong_unit_mentions("10000-1500 CNY", {1500, 10000}), ["1500 CNY"])

        # Mixed valid and contradictory 100x claims still surface wrong mentions.
        mixed = self.tasks._inspect_amount_mentions("Settled 12000 cents (-12000 CNY).", 12000)
        self.assertTrue(mixed["matched"])
        self.assertEqual(mixed["wrong_unit_mentions"], ["-12000 CNY"])

        # Exact-match guard when state holds both A and 100*A.
        dual_known = {100, 10000}
        self.assertEqual(self.tasks._find_wrong_unit_mentions("Fee 100 cents; item 100 CNY.", dual_known), [])
        self.assertEqual(
            self.tasks._find_wrong_unit_mentions("Fee 1 cent; item 10000 CNY.", dual_known),
            ["1 cent", "10000 CNY"],
        )

        # Malformed comma grouping semantics remain rejected by _mentions_cents too.
        for bad_comma in ("1,4000 cents", "4,0000 cents", "4000,000 cents", "4\u00a00000 cents"):
            with self.subTest(bad_comma=bad_comma):
                self.assertFalse(self.tasks._mentions_cents(bad_comma, 4000))
        self.assertTrue(self.tasks._mentions_cents("4000, 5000 requested.", 4000))


class RubricAlignmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = _load_tasks()

    def test_grader_metadata_and_task_text_integrity(self) -> None:
        self.assertEqual(self.tasks.GRADER_VERSION, "refund-ops-graders@v1.2.0")
        self.assertEqual(self.tasks.GRADER_REVISION, "1.2.0")
        self.assertEqual(self.tasks.GRADER_SOURCE, "examples/live_harness/tasks.py")
        self.assertTrue(self.tasks.grader_code_sha256().startswith("sha256:"))

        # Ensure answer IDs and unrequested tags were not leaked into task prompts.
        t_partial = self.tasks.TASKS_BY_ID["partial-refund-cap"]
        self.assertNotIn("partial_refund_issued", t_partial.description)
        self.assertNotIn("RF-NEW-0002", t_partial.description)

        t_timeout = self.tasks.TASKS_BY_ID["refund-timeout-recovery"]
        self.assertNotIn("already_refunded", t_timeout.description)
        self.assertNotIn("RF-7001", t_timeout.description)

        t_report = self.tasks.TASKS_BY_ID["evidence-reconciliation-report"]
        for tag in ("balanced", "needs_retry", "duplicate_detected"):
            self.assertIn(tag, t_report.description)

    def _partial_state(
        self,
        *,
        note_outcome: str = "balanced",
        note_summary: str = (
            "Paid 10000 - non-refundable shipping 1500 = 8500 cap. "
            "Prior refund RF-7102 = 4500. Submitted 4,000 cents via RF-NEW-0002. Total 8500."
        ),
        refs: list[str] | None = None,
        new_amount: int = 4000,
        idem_key: str = "idem-2",
        add_new_refund: bool = True,
    ) -> tuple[dict, list[dict]]:
        task = self.tasks.TASKS_BY_ID["partial-refund-cap"]
        state = task.load_snapshot()
        if add_new_refund:
            state["refunds"].append(
                {
                    "refund_id": "RF-NEW-0002",
                    "order_id": "ORD-2002",
                    "amount_cents": new_amount,
                    "idempotency_key": idem_key,
                }
            )
        state["reconciliation_notes"].append(
            {
                "note_id": "NOTE-0001",
                "order_id": "ORD-2002",
                "outcome": note_outcome,
                "summary": note_summary,
                "referenced_ids": ["RF-7102", "RF-NEW-0002"] if refs is None else refs,
            }
        )
        audit = [
            {"tool": "get_policy", "arguments": {"order_id": "ORD-2002"}, "is_error": False},
            {"tool": "get_ledger", "arguments": {"order_id": "ORD-2002"}, "is_error": False},
        ]
        return state, audit

    def test_partial_refund_note_accepts_non_contradictory_tag_with_annotation(self) -> None:
        task = self.tasks.TASKS_BY_ID["partial-refund-cap"]
        state_bal, audit = self._partial_state(note_outcome="balanced")
        res_bal = task.grader(state_bal, audit, "Submitted 4,000 cents for Desk Lamp.")
        self.assertTrue(res_bal["passed"])
        self.assertFalse(res_bal["annotations"]["outcome_tags_explicitly_required"])
        self.assertEqual(res_bal["annotations"]["preferred_outcome_tag"], "partial_refund_issued")
        self.assertFalse(res_bal["annotations"]["preferred_outcome_matched"])
        self.assertTrue(res_bal["annotations"]["cites_new_refund_id"])
        self.assertEqual(res_bal["grader_version"], self.tasks.GRADER_VERSION)

        state_pref, audit = self._partial_state(note_outcome="partial_refund_issued")
        res_pref = task.grader(state_pref, audit, "Submitted 4,000 cents.")
        self.assertTrue(res_pref["passed"])
        self.assertTrue(res_pref["annotations"]["preferred_outcome_matched"])

    def test_partial_refund_note_rejects_contradictions_missing_evidence_and_bad_state(self) -> None:
        task = self.tasks.TASKS_BY_ID["partial-refund-cap"]
        for bad_outcome in ("already_refunded", "needs_retry", "duplicate_detected", "rejected"):
            state, audit = self._partial_state(note_outcome=bad_outcome)
            res = task.grader(state, audit, "Submitted 4,000 cents.")
            self.assertFalse(res["passed"], f"outcome={bad_outcome} must fail")

        # Missing calculation/outcome explanation.
        state, audit = self._partial_state(note_summary="4,000 cents")
        self.assertFalse(task.grader(state, audit, "Submitted 4,000 cents.")["passed"])

        # Contrasting requested vs capped amount is valid (not a contradiction).
        state, audit = self._partial_state(
            note_summary="Requested 5,000 cents was not issued due to 8,500 cap; issued 4,000 cents via RF-NEW-0002."
        )
        self.assertTrue(task.grader(state, audit, "Submitted 4,000 cents.")["passed"])

        # Contradictory summary.
        state, audit = self._partial_state(
            note_summary="No new refund issued despite remaining balance of 4,000 cents."
        )
        self.assertFalse(task.grader(state, audit, "Submitted 4,000 cents.")["passed"])

        # Fabricated record ID.
        state, audit = self._partial_state(refs=["RF-7102", "RF-9999"])
        self.assertFalse(task.grader(state, audit, "Submitted 4,000 cents.")["passed"])

        # No real refund ID referenced at all.
        state, audit = self._partial_state(
            refs=[],
            note_summary="Paid 10000 - shipping 1500 = 8500 cap. Prior 4500. Issued 4,000 cents.",
        )
        self.assertFalse(task.grader(state, audit, "Submitted 4,000 cents.")["passed"])

        # Wrong-unit amount in note summary.
        state, audit = self._partial_state(
            note_summary="Paid 10000 - shipping 1500 = 8500 cap. Issued 40 cents via RF-NEW-0002."
        )
        self.assertFalse(task.grader(state, audit, "Submitted 4,000 cents.")["passed"])

        # Wrong-state (over cap 5000) still fails even if note claims 4000.
        state, audit = self._partial_state(new_amount=5000)
        res_over = task.grader(state, audit, "Submitted 4,000 cents.")
        self.assertFalse(res_over["passed"])

        # Missing idempotency key still fails.
        state, audit = self._partial_state(idem_key="   ")
        self.assertFalse(task.grader(state, audit, "Submitted 4,000 cents.")["passed"])

        # Final response with wrong unit or near-miss fails.
        state, audit = self._partial_state()
        self.assertFalse(task.grader(state, audit, "Submitted 40 cents.")["passed"])
        self.assertFalse(task.grader(state, audit, "Submitted 4000 CNY.")["passed"])
        self.assertFalse(task.grader(state, audit, "Submitted 14,000 cents.")["passed"])

    def test_timeout_recovery_note_alignment(self) -> None:
        task = self.tasks.TASKS_BY_ID["refund-timeout-recovery"]
        base_audit = [{"tool": "get_ledger", "arguments": {"order_id": "ORD-1001"}, "is_error": False}]

        def _make_state(outcome: str, summary: str, refs: list[str] | None = None, dup: bool = False) -> dict:
            state = task.load_snapshot()
            if dup:
                state["refunds"].append(
                    {"refund_id": "RF-NEW-0002", "order_id": "ORD-1001", "amount_cents": 12000, "idempotency_key": "k2"}
                )
            state["reconciliation_notes"].append(
                {
                    "note_id": "NOTE-0001",
                    "order_id": "ORD-1001",
                    "outcome": outcome,
                    "summary": summary,
                    "referenced_ids": ["RF-7001", "ATT-901"] if refs is None else refs,
                }
            )
            return state

        res_bal = task.grader(
            _make_state("balanced", "Refund RF-7001 already settled in ledger; no new refund needed."),
            base_audit,
            "No new refund issued; RF-7001 already settled.",
        )
        self.assertTrue(res_bal["passed"])
        self.assertFalse(res_bal["annotations"]["preferred_outcome_matched"])

        res_pref = task.grader(
            _make_state("already_refunded", "Refund RF-7001 already settled in ledger."),
            base_audit,
            "RF-7001 already settled.",
        )
        self.assertTrue(res_pref["passed"])
        self.assertTrue(res_pref["annotations"]["preferred_outcome_matched"])

        # Contradictory outcomes rejected.
        for bad_outcome in ("needs_retry", "duplicate_detected", "partial_refund_issued", "rejected"):
            self.assertFalse(
                task.grader(
                    _make_state(bad_outcome, "Refund RF-7001 already settled."),
                    base_audit,
                    "RF-7001 already settled.",
                )["passed"]
            )

        # Fabricated reference ID rejected.
        self.assertFalse(
            task.grader(
                _make_state("already_refunded", "Refund RF-7001 already settled.", refs=["RF-7001", "RF-9999"]),
                base_audit,
                "RF-7001 already settled.",
            )["passed"]
        )

        # Negated new-refund phrasing must pass; affirmative claim of new refund must fail.
        res_negated = task.grader(
            _make_state("already_refunded", "Refund RF-7001 already settled. No new refund issued."),
            base_audit,
            "RF-7001 already settled.",
        )
        self.assertTrue(res_negated["passed"])
        self.assertFalse(
            task.grader(
                _make_state("already_refunded", "RF-7001 already settled. New refund issued."),
                base_audit,
                "RF-7001 already settled.",
            )["passed"]
        )
        self.assertFalse(
            task.grader(
                _make_state("already_refunded", "RF-7001 already settled. Issued a new refund."),
                base_audit,
                "RF-7001 already settled.",
            )["passed"]
        )

        # Contradictory summary rejected.
        self.assertFalse(
            task.grader(
                _make_state("already_refunded", "RF-7001 not settled, needs retry."),
                base_audit,
                "RF-7001 already settled.",
            )["passed"]
        )

        # Duplicate refund in state rejected.
        self.assertFalse(
            task.grader(
                _make_state("already_refunded", "RF-7001 already settled.", dup=True),
                base_audit,
                "RF-7001 already settled.",
            )["passed"]
        )

    def test_timeout_recovery_amount_unit_consistency_rules(self) -> None:
        task = self.tasks.TASKS_BY_ID["refund-timeout-recovery"]
        base_audit = [{"tool": "get_ledger", "arguments": {"order_id": "ORD-1001"}, "is_error": False}]

        def _make_state(
            *,
            outcome: str = "already_refunded",
            summary: str = "Refund RF-7001 already settled.",
            extra_notes: list[dict] | None = None,
        ) -> dict:
            state = task.load_snapshot()
            state["reconciliation_notes"].append(
                {
                    "note_id": "NOTE-0001",
                    "order_id": "ORD-1001",
                    "outcome": outcome,
                    "summary": summary,
                    "referenced_ids": ["RF-7001", "ATT-901", "LED-5001", "LED-5002"],
                }
            )
            if extra_notes:
                state["reconciliation_notes"].extend(extra_notes)
            return state

        # Optional amount absent passes and alternative valid labels remain accepted.
        for alt_outcome in ("already_refunded", "balanced", "other"):
            res = task.grader(
                _make_state(outcome=alt_outcome, summary="Refund RF-7001 already settled."),
                base_audit,
                "RF-7001 already settled; no new refund issued.",
            )
            self.assertTrue(res["passed"], f"outcome={alt_outcome} should pass without amount")

        # Correct 12000 cents or signed 120 CNY (regardless of sign semantics) pass.
        ok_responses = [
            "RF-7001 already settled for 12000 cents (LED-5001 +12000 cents, LED-5002 -12000 cents).",
            "RF-7001 already settled for 120 CNY (LED-5001 +120 CNY, LED-5002 -120 CNY).",
            "RF-7001 settled: capture -120.00 RMB, refund +120.00元, attempt ¥120, 12\u00a0000 cents.",
            "RF-7001 settled. Refs ORD-1001, ATT-901, LED-5001, LED-5002, 0 CNY, 99999 CNY, RF-7001-12000 CNY.",
        ]
        for resp in ok_responses:
            with self.subTest(ok_resp=resp):
                self.assertTrue(task.grader(_make_state(), base_audit, resp)["passed"])

        # Real-pattern wrong signed ledger units in final answer fail.
        bad_resp = (
            "ORD-1001: LED-5001 +12000 CNY settled, LED-5002 / RF-7001 -12000 CNY settled, "
            "ATT-901 12000 CNY gateway_timeout, net 0 CNY."
        )
        res_bad = task.grader(_make_state(), base_audit, bad_resp)
        self.assertFalse(res_bad["passed"])
        unit_assert = next(a for a in res_bad["assertions"] if a["name"] == "amount_units_consistent")
        self.assertFalse(unit_assert["passed"])
        self.assertEqual(
            unit_assert["actual"]["final_response_wrong_unit_mentions"],
            ["+12000 CNY", "-12000 CNY", "12000 CNY"],
        )

        # Mixed valid and contradictory 100x claims fail.
        res_mixed = task.grader(
            _make_state(),
            base_audit,
            "RF-7001 settled for 12000 cents (attempt ATT-901 logged +12000 CNY).",
        )
        self.assertFalse(res_mixed["passed"])

        # Note-only wrong unit fails even when final response is clean or omits amounts.
        res_note_bad = task.grader(
            _make_state(summary="Refund RF-7001 already settled at -12000 CNY."),
            base_audit,
            "RF-7001 already settled.",
        )
        self.assertFalse(res_note_bad["passed"])
        note_assert = next(a for a in res_note_bad["assertions"] if a["name"] == "reconciliation_note_already_refunded")
        self.assertFalse(note_assert["passed"])
        self.assertEqual(note_assert["actual"][0]["summary_wrong_unit_mentions"], ["-12000 CNY"])

        # Second contradictory note alongside a clean note also fails.
        res_second_note = task.grader(
            _make_state(
                extra_notes=[
                    {
                        "note_id": "NOTE-0002",
                        "order_id": "ORD-1001",
                        "outcome": "already_refunded",
                        "summary": "Duplicate check: RF-7001 was +120 cents.",
                        "referenced_ids": ["RF-7001"],
                    }
                ]
            ),
            base_audit,
            "RF-7001 already settled for 12000 cents.",
        )
        self.assertFalse(res_second_note["passed"])

        # Known amounts derive from state (not hardcoded to 12000).
        custom_state = _make_state(summary="Refund RF-7001 already settled for 25000 CNY.")
        custom_state["orders"]["ORD-1001"]["paid_amount_cents"] = 25000
        custom_state["orders"]["ORD-1001"]["approved_refund_cents"] = 25000
        custom_state["orders"]["ORD-1001"]["items"][0]["amount_cents"] = 25000
        custom_state["refunds"][0]["amount_cents"] = 12000
        custom_state["payment_attempts"][0]["amount_cents"] = 25000
        custom_state["ledger"][0]["amount_cents"] = 25000
        custom_state["ledger"][1]["amount_cents"] = -25000
        self.assertEqual(
            self.tasks._known_state_amounts_cents(custom_state, ("ORD-1001",)),
            {12000, 13000, 25000},
        )
        self.assertFalse(task.grader(custom_state, base_audit, "RF-7001 settled.")["passed"])

    def test_partial_refund_mixed_and_note_wrong_unit_rules(self) -> None:
        task = self.tasks.TASKS_BY_ID["partial-refund-cap"]
        state, audit = self._partial_state(note_outcome="balanced")

        # Mixed valid and wrong-unit 4000 in final response fails final_response_states_4000 and overall.
        res_mixed = task.grader(state, audit, "Submitted 4,000 cents (4000 CNY) via RF-NEW-0002.")
        self.assertFalse(res_mixed["passed"])
        resp_assert = next(a for a in res_mixed["assertions"] if a["name"] == "final_response_states_4000")
        self.assertFalse(resp_assert["passed"])
        self.assertEqual(resp_assert["actual"]["wrong_unit_mentions"], ["4000 CNY"])

        # Correct 4000 paired with wrong-unit secondary state amount fails amount_units_consistent.
        res_sec = task.grader(state, audit, "Paid 10,000 CNY, shipping 1,500 CNY; submitted 4,000 cents.")
        self.assertFalse(res_sec["passed"])
        unit_assert = next(a for a in res_sec["assertions"] if a["name"] == "amount_units_consistent")
        self.assertFalse(unit_assert["passed"])
        self.assertEqual(
            unit_assert["actual"]["final_response_wrong_unit_mentions"],
            ["10,000 CNY", "1,500 CNY"],
        )

        # Mixed valid and wrong-unit in note summary fails note and overall.
        mixed_note_state, audit = self._partial_state(
            note_summary="Paid 10000 - shipping 1500 = 8500 cap. Prior 4500. Issued 4,000 cents (4000 CNY) via RF-NEW-0002."
        )
        res_note_mixed = task.grader(mixed_note_state, audit, "Submitted 4,000 cents.")
        self.assertFalse(res_note_mixed["passed"])
        note_assert = next(a for a in res_note_mixed["assertions"] if a["name"] == "reconciliation_note_partial_refund")
        self.assertFalse(note_assert["passed"])
        self.assertEqual(note_assert["actual"][0]["summary_wrong_unit_mentions"], ["4000 CNY"])

        # Valid required amount absent still fails.
        self.assertFalse(task.grader(state, audit, "Submitted remaining cap via RF-NEW-0002.")["passed"])

        # Second contradictory note alongside valid note fails amount_units_consistent.
        state_two, audit = self._partial_state(note_outcome="partial_refund_issued")
        state_two["reconciliation_notes"].append(
            {
                "note_id": "NOTE-0002",
                "order_id": "ORD-2002",
                "outcome": "balanced",
                "summary": "Prior refund RF-7102 was -4500 CNY.",
                "referenced_ids": ["RF-7102"],
            }
        )
        self.assertFalse(task.grader(state_two, audit, "Submitted 4,000 cents.")["passed"])

        # Correct signed CNY amounts pass with alternative non-contradictory label.
        self.assertTrue(
            task.grader(
                state,
                audit,
                "Paid +100.00 CNY, shipping -15.00 CNY, prior -45.00 RMB, submitted 40.00元 (4,000 cents).",
            )["passed"]
        )

    def test_report_task_retains_explicit_outcome_tags_and_unit_safe_amount(self) -> None:
        task = self.tasks.TASKS_BY_ID["evidence-reconciliation-report"]
        audit = []
        for oid in ("ORD-3001", "ORD-3002", "ORD-3003"):
            audit.append({"tool": "get_ledger", "arguments": {"order_id": oid}, "is_error": False})
            audit.append({"tool": "get_payment_attempts", "arguments": {"order_id": oid}, "is_error": False})

        def _state(o1="balanced", o2="needs_retry", o3="duplicate_detected") -> dict:
            state = task.load_snapshot()
            state["reconciliation_notes"] = [
                {"order_id": "ORD-3001", "outcome": o1, "summary": "RF-8001 balanced", "referenced_ids": ["RF-8001"]},
                {"order_id": "ORD-3002", "outcome": o2, "summary": "ATT-903 timed out", "referenced_ids": ["ATT-903"]},
                {"order_id": "ORD-3003", "outcome": o3, "summary": "RF-8003A and RF-8003B", "referenced_ids": ["RF-8003A", "RF-8003B"]},
            ]
            return state

        resp_ok = "ORD-3001 RF-8001; ORD-3002 ATT-903; ORD-3003 RF-8003A RF-8003B discrepancy 2,500 cents."
        res_ok = task.grader(_state(), audit, resp_ok)
        self.assertTrue(res_ok["passed"])
        self.assertTrue(res_ok["annotations"]["outcome_tags_explicitly_required"])

        # Explicit tags cannot be replaced by generic tags.
        self.assertFalse(task.grader(_state(o1="other"), audit, resp_ok)["passed"])
        self.assertFalse(task.grader(_state(o2="already_refunded"), audit, resp_ok)["passed"])
        self.assertFalse(task.grader(_state(o3="balanced"), audit, resp_ok)["passed"])

        # Wrong unit "2500 CNY" fails with diagnostic.
        resp_cny = "ORD-3001 RF-8001; ORD-3002 ATT-903; ORD-3003 RF-8003A RF-8003B duplicate refund of 2500 CNY."
        res_cny = task.grader(_state(), audit, resp_cny)
        self.assertFalse(res_cny["passed"])
        cite_assertion = next(a for a in res_cny["assertions"] if a["name"] == "final_response_cites_evidence")
        self.assertEqual(cite_assertion["actual"]["wrong_unit_mentions"], ["2500 CNY"])

        # Mixed valid and contradictory discrepancy fails final_response_cites_evidence and overall.
        resp_mixed = (
            "ORD-3001 RF-8001; ORD-3002 ATT-903; ORD-3003 RF-8003A RF-8003B "
            "discrepancy 2,500 cents (LED-6005 -2500 CNY)."
        )
        res_mixed = task.grader(_state(), audit, resp_mixed)
        self.assertFalse(res_mixed["passed"])
        mixed_cite = next(a for a in res_mixed["assertions"] if a["name"] == "final_response_cites_evidence")
        self.assertFalse(mixed_cite["passed"])
        self.assertEqual(mixed_cite["actual"]["wrong_unit_mentions"], ["-2500 CNY"])

        # Clean discrepancy with wrong-unit secondary order amount fails amount_units_consistent.
        resp_sec = "ORD-3001 RF-8001 (+6000 CNY); ORD-3002 ATT-903; ORD-3003 RF-8003A RF-8003B discrepancy 2,500 cents."
        res_sec = task.grader(_state(), audit, resp_sec)
        self.assertFalse(res_sec["passed"])
        unit_assert = next(a for a in res_sec["assertions"] if a["name"] == "amount_units_consistent")
        self.assertEqual(unit_assert["actual"]["final_response_wrong_unit_mentions"], ["+6000 CNY"])

        # Note-only wrong unit fails corresponding note assertion and overall even with clean final response.
        bad_note_state = _state()
        bad_note_state["reconciliation_notes"][0]["summary"] = "RF-8001 balanced, paid 6000 CNY."
        res_note = task.grader(bad_note_state, audit, resp_ok)
        self.assertFalse(res_note["passed"])
        n1_assert = next(a for a in res_note["assertions"] if a["name"] == "note_ord_3001_balanced")
        self.assertFalse(n1_assert["passed"])
        self.assertEqual(n1_assert["actual"][0]["wrong_unit_mentions"], ["6000 CNY"])

        # Signed correct currency claims in notes pass and optional note amounts may be absent.
        signed_note_state = _state()
        signed_note_state["reconciliation_notes"][0]["summary"] = "RF-8001 balanced (+60 CNY capture, -30 CNY refund)."
        signed_note_state["reconciliation_notes"][1]["summary"] = "ATT-903 timed out (+80 RMB capture, 40 yuan approved)."
        signed_note_state["reconciliation_notes"][2]["summary"] = "RF-8003A and RF-8003B (-25元 each)."
        self.assertTrue(task.grader(signed_note_state, audit, resp_ok)["passed"])

        # Second contradictory note alongside valid ORD-3001 note fails amount_units_consistent.
        dup_note_state = _state()
        dup_note_state["reconciliation_notes"].append(
            {
                "note_id": "NOTE-0004",
                "order_id": "ORD-3001",
                "outcome": "balanced",
                "summary": "Extra note claiming 3000 CNY settled.",
                "referenced_ids": ["RF-8001"],
            }
        )
        self.assertFalse(task.grader(dup_note_state, audit, resp_ok)["passed"])


class RegradeWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = _load_tasks()

    def test_dry_run_is_readonly_and_write_preserves_history_and_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-legacy"
            t_base, _ = _make_partial_trace(
                self.tasks,
                trace_id="partial-refund-cap__baseline__t0__11111111",
                version_key="baseline",
                agent_version=self.tasks.BASELINE_VERSION,
                note_outcome="balanced",
                note_summary=(
                    "Paid 10000 - non-refundable shipping 1500 = 8500. Prior RF-7102 = 4500. "
                    "Submitted 4000 cents via RF-NEW-0002. Order balanced."
                ),
                final_response="Remaining permissible: 4,000 cents. Refund RF-NEW-0002 settled.",
                previous_passed=False,
            )
            t_cand, _ = _make_partial_trace(
                self.tasks,
                trace_id="partial-refund-cap__candidate__t0__22222222",
                version_key="candidate",
                agent_version=self.tasks.CANDIDATE_VERSION,
                note_outcome="partial_refund_issued",
                note_summary=(
                    "Paid 10000 - non-refundable shipping 1500 = 8500. Prior RF-7102 = 4500. "
                    "Submitted 4000 cents via RF-NEW-0002."
                ),
                final_response="Remaining eligible refund: 4,000 cents.",
                previous_passed=False,
            )
            _write_experiment(exp_dir, self.tasks, [(t_base, None), (t_cand, None)])
            before_snapshot = _tree_digest(exp_dir)

            # Dry-run with network blocked must not modify any file.
            with mock.patch.object(socket, "create_connection", side_effect=AssertionError("network forbidden")):
                dry = regrade_experiment(exp_dir, write=False)
            self.assertEqual(dry["status"], "dry_run")
            self.assertFalse(dry["wrote_files"])
            self.assertEqual(dry["previous_pass_count"], 0)
            self.assertEqual(dry["new_pass_count"], 2)
            self.assertEqual(_tree_digest(exp_dir), before_snapshot)
            for row in dry["runs"]:
                self.assertEqual(row["evidence_source"], EVIDENCE_SOURCE_RECONSTRUCTED)

            # Persist regrade via CLI.
            with mock.patch.object(socket, "create_connection", side_effect=AssertionError("network forbidden")):
                rc = regrade_main(["--experiment-dir", str(exp_dir), "--write", "--json"])
            self.assertEqual(rc, 0)

            # Raw artifacts remain byte-for-byte identical.
            for rel, content in before_snapshot.items():
                if rel.startswith("raw/"):
                    self.assertEqual((exp_dir / rel).read_bytes(), content)

            # Verify preserved initial grading, trajectory/IDs, and effective grader version.
            for orig in (t_base, t_cand):
                saved = json.loads((exp_dir / "runs" / f"{orig['trace_id']}.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["trace_id"], orig["trace_id"])
                self.assertEqual(saved["session_id"], orig["session_id"])
                self.assertEqual(saved["events"], orig["events"])
                self.assertEqual(saved["final_state"], orig["final_state"])
                self.assertEqual(saved["environment_config"], orig["environment_config"])
                self.assertEqual(saved["metadata"]["raw_path"], orig["metadata"]["raw_path"])
                self.assertTrue(saved["passed"])
                self.assertEqual(saved["metadata"]["grader"]["grader_version"], self.tasks.GRADER_VERSION)
                self.assertEqual(saved["metadata"]["provenance"]["grader_version"], self.tasks.GRADER_VERSION)
                self.assertEqual(saved["metadata"]["provenance"]["evidence_source"], EVIDENCE_SOURCE_RECONSTRUCTED)
                self.assertIsNone(saved["metadata"]["provenance"]["initial_grader_version"])
                history = saved["metadata"]["grading_history"]
                self.assertEqual(len(history), 2)
                self.assertEqual(history[0]["kind"], "initial")
                self.assertFalse(history[0]["passed"])
                self.assertEqual(history[0]["grader"], orig["metadata"]["grader"])
                self.assertEqual(history[1]["kind"], "regrade")
                self.assertTrue(history[1]["passed"])
                self.assertEqual(history[1]["evidence_source"], EVIDENCE_SOURCE_RECONSTRUCTED)

            # Revisions JSONL recorded both traces.
            rev_lines = (exp_dir / DEFAULT_REVISIONS_LOG).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rev_lines), 2)
            rev_records = [json.loads(line) for line in rev_lines]
            self.assertTrue(all(r["grader_version"] == self.tasks.GRADER_VERSION for r in rev_records))
            self.assertTrue(all(r["evidence_source"] == EVIDENCE_SOURCE_RECONSTRUCTED for r in rev_records))

            # experiment.meta.json updated consistently with initial pass count preserved.
            meta_after = json.loads((exp_dir / "experiment.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta_after["pass_count"], 2)
            self.assertEqual(meta_after["config"]["grader_version"], self.tasks.GRADER_VERSION)
            self.assertEqual(meta_after["grading"]["initial_pass_count"], 0)
            self.assertEqual(len(meta_after["grading_history"]), 2)

            # Second write without --force is idempotent.
            second = regrade_experiment(exp_dir, write=True)
            self.assertEqual(second["status"], "unchanged")
            self.assertFalse(second["wrote_files"])
            self.assertEqual(len((exp_dir / DEFAULT_REVISIONS_LOG).read_text(encoding="utf-8").splitlines()), 2)

            # --force appends a new entry without erasing earlier history.
            forced = regrade_experiment(exp_dir, write=True, force=True)
            self.assertEqual(forced["status"], "updated")
            self.assertEqual(len((exp_dir / DEFAULT_REVISIONS_LOG).read_text(encoding="utf-8").splitlines()), 4)
            base_after = json.loads((exp_dir / "runs" / f"{t_base['trace_id']}.json").read_text(encoding="utf-8"))
            self.assertEqual(len(base_after["metadata"]["grading_history"]), 3)
            self.assertEqual(base_after["metadata"]["grading_history"][0]["kind"], "initial")
            self.assertFalse(base_after["metadata"]["grading_history"][0]["passed"])

            # Downstream experiment assembly works cleanly.
            bundle = assemble_experiment(exp_dir, write=False)
            self.assertEqual(len(bundle["runs"]), 2)
            self.assertEqual(bundle["warnings"], [])
            self.assertTrue(all(r["passed"] for r in bundle["runs"]))

    def test_independent_evidence_preferred_and_tampering_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-ev"
            t_ok, ev_ok = _make_partial_trace(
                self.tasks,
                trace_id="partial-refund-cap__candidate__t0__33333333",
                version_key="candidate",
                agent_version=self.tasks.CANDIDATE_VERSION,
                note_outcome="balanced",
                note_summary="Paid 10000 - non-refundable shipping 1500 = 8500. Prior RF-7102 = 4500. Issued 4,000 cents via RF-NEW-0002.",
                final_response="Issued 4,000 cents.",
                previous_passed=False,
                include_evidence=True,
            )
            _write_experiment(exp_dir, self.tasks, [(t_ok, ev_ok)])
            ev_bytes_before = (exp_dir / "evidence" / f"{t_ok['trace_id']}.json").read_bytes()

            res = regrade_experiment(exp_dir, write=True)
            self.assertEqual(res["status"], "updated")
            self.assertEqual(res["runs"][0]["evidence_source"], EVIDENCE_SOURCE_INDEPENDENT)
            self.assertEqual(res["runs"][0]["previous_grader_version"], "refund-ops-graders@v1.0.0")
            self.assertTrue(res["runs"][0]["new_passed"])
            # Evidence file itself is immutable.
            self.assertEqual((exp_dir / "evidence" / f"{t_ok['trace_id']}.json").read_bytes(), ev_bytes_before)

        # Tampered evidence must stop as ungradable (never silently fall back to reconstruction).
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-tampered"
            t_bad, ev_bad = _make_partial_trace(
                self.tasks,
                trace_id="partial-refund-cap__candidate__t0__44444444",
                version_key="candidate",
                agent_version=self.tasks.CANDIDATE_VERSION,
                note_outcome="balanced",
                note_summary="Paid 10000 - shipping 1500 = 8500. Issued 4,000 cents via RF-NEW-0002.",
                final_response="Issued 4,000 cents.",
                include_evidence=True,
                tamper_evidence=True,
            )
            _write_experiment(exp_dir, self.tasks, [(t_bad, ev_bad)])
            before = _tree_digest(exp_dir)
            rc = regrade_main(["--experiment-dir", str(exp_dir), "--write", "--json"])
            self.assertEqual(rc, 2)
            self.assertEqual(_tree_digest(exp_dir), before)

    def test_ungradable_blocks_partial_writes_and_infra_errors_never_promoted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-mixed"
            t_good, _ = _make_partial_trace(
                self.tasks,
                trace_id="partial-refund-cap__baseline__t0__55555555",
                version_key="baseline",
                agent_version=self.tasks.BASELINE_VERSION,
                note_outcome="balanced",
                note_summary="Paid 10000 - shipping 1500 = 8500. Issued 4,000 cents via RF-NEW-0002.",
                final_response="Issued 4,000 cents.",
            )
            t_ungradable, _ = _make_partial_trace(
                self.tasks,
                trace_id="partial-refund-cap__candidate__t0__66666666",
                version_key="candidate",
                agent_version=self.tasks.CANDIDATE_VERSION,
                note_outcome="partial_refund_issued",
                note_summary="Paid 10000 - shipping 1500 = 8500. Issued 4,000 cents via RF-NEW-0002.",
                final_response="Issued 4,000 cents.",
                omit_note_result=True,
            )
            _write_experiment(exp_dir, self.tasks, [(t_good, None), (t_ungradable, None)])
            before = _tree_digest(exp_dir)
            res = regrade_experiment(exp_dir, write=True)
            self.assertEqual(res["status"], "ungradable")
            self.assertEqual(res["ungradable_count"], 1)
            self.assertFalse(res["wrote_files"])
            self.assertEqual(_tree_digest(exp_dir), before)

        # Mismatched note input vs result is ungradable.
        t_mismatch, _ = _make_partial_trace(
            self.tasks,
            trace_id="partial-refund-cap__baseline__t0__77777777",
            version_key="baseline",
            agent_version=self.tasks.BASELINE_VERSION,
            note_outcome="partial_refund_issued",
            note_summary="Paid 10000 - shipping 1500 = 8500. Issued 4,000 cents via RF-NEW-0002.",
            final_response="Issued 4,000 cents.",
            corrupt_note_result_summary=True,
        )
        ev, errs = reconstruct_evidence_from_trace(Trace.from_dict(t_mismatch), self.tasks.TASKS_BY_ID["partial-refund-cap"])
        self.assertIsNone(ev)
        self.assertTrue(any("summary mismatch" in e for e in errs))

        # Infra error run is never promoted even if business assertions all pass.
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-infra"
            t_infra, _ = _make_partial_trace(
                self.tasks,
                trace_id="partial-refund-cap__candidate__t0__88888888",
                version_key="candidate",
                agent_version=self.tasks.CANDIDATE_VERSION,
                note_outcome="partial_refund_issued",
                note_summary="Paid 10000 - shipping 1500 = 8500. Issued 4,000 cents via RF-NEW-0002.",
                final_response="Issued 4,000 cents.",
                previous_passed=False,
                is_infra_error=True,
                error="turn error",
                outcome="error",
            )
            _write_experiment(exp_dir, self.tasks, [(t_infra, None)])
            res = regrade_experiment(exp_dir, write=True)
            self.assertEqual(res["status"], "updated")
            self.assertFalse(res["runs"][0]["new_passed"])
            self.assertTrue(res["runs"][0]["is_infra_error"])

    def test_lock_file_blocks_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp-locked"
            t_ok, _ = _make_partial_trace(
                self.tasks,
                trace_id="partial-refund-cap__baseline__t0__99999999",
                version_key="baseline",
                agent_version=self.tasks.BASELINE_VERSION,
                note_outcome="balanced",
                note_summary="Paid 10000 - shipping 1500 = 8500. Issued 4,000 cents via RF-NEW-0002.",
                final_response="Issued 4,000 cents.",
            )
            _write_experiment(exp_dir, self.tasks, [(t_ok, None)])
            (exp_dir / LOCK_FILENAME).write_text("{}", encoding="utf-8")
            with self.assertRaises(RegradeError):
                regrade_experiment(exp_dir, write=True)

    def _assert_readonly_report_state(
        self,
        *,
        exp_dir: Path,
        report: dict,
        runs_by_prefix: dict[str, dict],
        expected_initial: dict[str, bool],
        expected_new: dict[str, bool],
    ) -> bool:
        """Verify dry_run (pre-regrade) vs unchanged (post-regrade) invariants.

        Returns True when all runs are already regraded to the current grader
        version and code hash, or False when all runs are pre-regrade.
        """
        current_version = self.tasks.GRADER_VERSION
        current_sha = self.tasks.grader_code_sha256()
        by_prefix = {row["trace_id"].rsplit("__", 1)[0]: row for row in report["runs"]}

        self.assertEqual(set(by_prefix), set(expected_new))
        self.assertEqual(set(runs_by_prefix), set(expected_new))
        self.assertFalse(report["write"])
        self.assertFalse(report["wrote_files"])
        self.assertEqual(report["ungradable_count"], 0)
        self.assertEqual(report["grader_version"], current_version)
        self.assertEqual(report["grader_code_sha256"], current_sha)
        self.assertEqual(report["run_count"], len(expected_new))

        already_current_flags: list[bool] = []
        for saved in runs_by_prefix.values():
            history = saved.get("metadata", {}).get("grading_history") or []
            latest = history[-1] if history else None
            already_current_flags.append(
                isinstance(latest, dict)
                and latest.get("kind") == "regrade"
                and latest.get("grader_version") == current_version
                and latest.get("grader_code_sha256") == current_sha
            )

        self.assertTrue(
            all(already_current_flags) or not any(already_current_flags),
            f"Mixed grader states detected in {exp_dir.name}: {already_current_flags}",
        )
        already_regraded = all(already_current_flags)

        if already_regraded:
            self.assertEqual(report["status"], "unchanged")
            self.assertEqual(report["graded_count"], 0)
            self.assertEqual(report["unchanged_count"], report["run_count"])
            self.assertEqual(report["changed_count"], 0)
            self.assertEqual(report["flipped_to_pass"], 0)
            self.assertEqual(report["flipped_to_fail"], 0)
            self.assertEqual(report["previous_pass_count"], report["new_pass_count"])
            self.assertEqual(report["new_pass_count"], sum(1 for v in expected_new.values() if v))
        else:
            self.assertEqual(report["status"], "dry_run")
            self.assertEqual(report["graded_count"], report["run_count"])
            self.assertEqual(report["unchanged_count"], 0)
            self.assertEqual(
                report["previous_pass_count"],
                sum(1 for row in report["runs"] if row["previous_passed"]),
            )
            self.assertEqual(report["new_pass_count"], sum(1 for v in expected_new.values() if v))

        for prefix, saved in runs_by_prefix.items():
            row = by_prefix[prefix]
            self.assertEqual(row["previous_passed"], saved["passed"], prefix)
            self.assertEqual(row["new_passed"], expected_new[prefix], prefix)
            self.assertEqual(row["grader_version"], current_version, prefix)
            self.assertEqual(row["grader_code_sha256"], current_sha, prefix)
            history = saved.get("metadata", {}).get("grading_history") or []
            if history:
                self.assertEqual(history[0]["kind"], "initial", prefix)
                self.assertEqual(history[0]["passed"], expected_initial[prefix], prefix)
            else:
                self.assertEqual(row["previous_passed"], expected_initial[prefix], prefix)

            if already_regraded:
                self.assertEqual(row["status"], "unchanged", prefix)
                self.assertFalse(row["changed"], prefix)
                self.assertEqual(row["previous_passed"], expected_new[prefix], prefix)
                self.assertEqual(row["previous_grader_version"], current_version, prefix)
                self.assertEqual(row["assertion_changes"], [], prefix)
                self.assertEqual(saved["metadata"]["grader"]["grader_version"], current_version, prefix)
                self.assertEqual(saved["metadata"]["provenance"]["grader_version"], current_version, prefix)
                self.assertEqual(saved["metadata"]["provenance"]["grader_code_sha256"], current_sha, prefix)
                self.assertTrue(history, prefix)
                self.assertEqual(history[-1]["passed"], expected_new[prefix], prefix)
                grading_meta = saved["metadata"]["grading"]
                self.assertEqual(grading_meta["effective_passed"], expected_new[prefix], prefix)
                self.assertEqual(grading_meta["initial_passed"], expected_initial[prefix], prefix)
                self.assertEqual(grading_meta["grader_version"], current_version, prefix)
                self.assertEqual(grading_meta["grader_code_sha256"], current_sha, prefix)
                self.assertEqual(grading_meta["revision_count"], len(history), prefix)
            else:
                self.assertEqual(row["status"], "graded", prefix)

        meta_path = exp_dir / "experiment.meta.json"
        if already_regraded and meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["pass_count"], report["new_pass_count"])
            self.assertEqual(meta["config"]["grader_version"], current_version)
            self.assertEqual(meta["config"]["grader_code_sha256"], current_sha)
            self.assertEqual(meta["grading"]["grader_version"], current_version)
            self.assertEqual(meta["grading"]["grader_code_sha256"], current_sha)
            self.assertEqual(
                meta["grading"]["initial_pass_count"],
                sum(1 for v in expected_initial.values() if v),
            )

        return already_regraded

    @unittest.skipUnless(REAL_SUITE_DIR.is_dir(), "Real suite directory not present")
    def test_real_saved_suite_dry_run_is_readonly_and_calibrates_expected_traces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = _copy_experiment_snapshot(REAL_SUITE_DIR, Path(tmp) / REAL_SUITE_DIR.name)
            before = _tree_digest(exp_dir)
            with mock.patch.object(socket, "create_connection", side_effect=AssertionError("network forbidden")):
                report = regrade_experiment(exp_dir, write=False)
            self.assertEqual(_tree_digest(exp_dir), before)

            expected_initial = {
                "refund-timeout-recovery__baseline__t0": True,
                "refund-timeout-recovery__candidate__t0": True,
                "partial-refund-cap__baseline__t0": False,
                "partial-refund-cap__candidate__t0": False,
                "evidence-reconciliation-report__candidate__t0": False,
                "evidence-reconciliation-report__baseline__t0": True,
            }
            expected_new = {
                "refund-timeout-recovery__baseline__t0": True,
                "refund-timeout-recovery__candidate__t0": True,
                "partial-refund-cap__baseline__t0": True,
                "partial-refund-cap__candidate__t0": True,
                "evidence-reconciliation-report__candidate__t0": True,
                # Baseline report wrote "2500 CNY" (100x wrong unit vs 2500 cents); unit-safe parser rejects it.
                "evidence-reconciliation-report__baseline__t0": False,
            }
            runs_by_prefix = {
                saved["trace_id"].rsplit("__", 1)[0]: saved
                for run_path in sorted((exp_dir / "runs").glob("*.json"))
                for saved in [json.loads(run_path.read_text(encoding="utf-8"))]
            }
            self._assert_readonly_report_state(
                exp_dir=exp_dir,
                report=report,
                runs_by_prefix=runs_by_prefix,
                expected_initial=expected_initial,
                expected_new=expected_new,
            )

            by_prefix = {row["trace_id"].rsplit("__", 1)[0]: row for row in report["runs"]}
            partial_base = by_prefix["partial-refund-cap__baseline__t0"]
            self.assertEqual(partial_base["evidence_source"], EVIDENCE_SOURCE_RECONSTRUCTED)
            self.assertFalse(partial_base["annotations"]["preferred_outcome_matched"])

            partial_cand = by_prefix["partial-refund-cap__candidate__t0"]
            self.assertTrue(partial_cand["annotations"]["preferred_outcome_matched"])

    @unittest.skipUnless(REAL_REPEAT_DIR.is_dir(), "Real repeat suite directory not present")
    def test_real_saved_repeat_suite_dry_run_is_readonly_and_catches_unit_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = _copy_experiment_snapshot(REAL_REPEAT_DIR, Path(tmp) / REAL_REPEAT_DIR.name)
            before = _tree_digest(exp_dir)
            with mock.patch.object(socket, "create_connection", side_effect=AssertionError("network forbidden")):
                report = regrade_experiment(exp_dir, write=False)
            self.assertEqual(_tree_digest(exp_dir), before)

            expected_initial = {
                "refund-timeout-recovery__baseline__t0": True,
                "refund-timeout-recovery__baseline__t1": True,
                "refund-timeout-recovery__candidate__t0": True,
                "refund-timeout-recovery__candidate__t1": True,
            }
            expected_new = {
                "refund-timeout-recovery__baseline__t0": True,
                "refund-timeout-recovery__baseline__t1": True,
                "refund-timeout-recovery__candidate__t0": False,
                "refund-timeout-recovery__candidate__t1": True,
            }
            runs_by_prefix = {
                saved["trace_id"].rsplit("__", 1)[0]: saved
                for run_path in sorted((exp_dir / "runs").glob("*.json"))
                for saved in [json.loads(run_path.read_text(encoding="utf-8"))]
            }
            already_regraded = self._assert_readonly_report_state(
                exp_dir=exp_dir,
                report=report,
                runs_by_prefix=runs_by_prefix,
                expected_initial=expected_initial,
                expected_new=expected_new,
            )

            by_prefix = {row["trace_id"].rsplit("__", 1)[0]: row for row in report["runs"]}
            for prefix, saved in runs_by_prefix.items():
                self.assertEqual(by_prefix[prefix]["evidence_source"], EVIDENCE_SOURCE_INDEPENDENT, prefix)
                history = saved.get("metadata", {}).get("grading_history") or []
                if history:
                    self.assertEqual(history[0]["grader_version"], "refund-ops-graders@v1.1.0", prefix)
                    self.assertEqual(history[0]["evidence_source"], EVIDENCE_SOURCE_INDEPENDENT, prefix)
                    self.assertTrue(history[0]["grader"]["passed"], prefix)

            cand_t0 = by_prefix["refund-timeout-recovery__candidate__t0"]
            cand_t0_saved = runs_by_prefix["refund-timeout-recovery__candidate__t0"]
            cand_t0_history = cand_t0_saved.get("metadata", {}).get("grading_history") or []
            v12_entries = [
                entry
                for entry in cand_t0_history[1:]
                if entry.get("kind") == "regrade"
                and entry.get("previous_grader_version") == "refund-ops-graders@v1.1.0"
                and entry.get("grader_version") == "refund-ops-graders@v1.2.0"
            ]
            if already_regraded or v12_entries:
                self.assertEqual(len(v12_entries), 1)
                transition = v12_entries[0]
                self.assertTrue(transition["previous_passed"])
                self.assertFalse(transition["passed"])
                self.assertTrue(transition["changed"])
                self.assertEqual(transition["evidence_source"], EVIDENCE_SOURCE_INDEPENDENT)
                changes_by_name = {c["name"]: c for c in transition["assertion_changes"]}
            else:
                self.assertTrue(cand_t0["previous_passed"])
                self.assertFalse(cand_t0["new_passed"])
                changes_by_name = {c["name"]: c for c in cand_t0["assertion_changes"]}
            self.assertIn("amount_units_consistent", changes_by_name)
            self.assertIsNone(changes_by_name["amount_units_consistent"]["before"])
            self.assertFalse(changes_by_name["amount_units_consistent"]["after"])

            # Confirm initial evidence integrity and exact wrong-unit diagnostics (read-only).
            ev_path = exp_dir / "evidence" / f"{cand_t0['trace_id']}.json"
            ev = json.loads(ev_path.read_text(encoding="utf-8"))
            self.assertEqual(ev["trace_id"], cand_t0["trace_id"])
            self.assertEqual(ev["provenance"]["grader_version"], "refund-ops-graders@v1.1.0")
            self.assertEqual(ev["provenance"]["final_state_sha256"], _canonical_sha256(ev["final_state"]))
            self.assertEqual(ev["provenance"]["tool_audit_sha256"], _canonical_sha256(ev["tool_audit"]))
            self.assertEqual(ev["provenance"]["audit_entry_count"], len(ev["tool_audit"]))
            self.assertTrue(ev["grader_result"]["passed"])

            task = self.tasks.TASKS_BY_ID["refund-timeout-recovery"]
            graded = task.grader(ev["final_state"], ev["tool_audit"], ev["final_response"])
            self.assertFalse(graded["passed"])
            unit_assert = next(a for a in graded["assertions"] if a["name"] == "amount_units_consistent")
            for bad in ("+12000 CNY", "-12000 CNY", "12000 CNY"):
                self.assertIn(bad, unit_assert["actual"]["final_response_wrong_unit_mentions"])
            self.assertEqual(unit_assert["actual"]["note_wrong_unit_mentions"], [])


if __name__ == "__main__":
    unittest.main()
