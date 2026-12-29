"""Legacy refund-ops evidence reconstruction from saved trace events.

Kept inside examples/live_harness/ solely to support older refund-ops traces
captured before independent evidence/<trace-id>.json artifacts were recorded.
New task suites do NOT need to implement event reconstruction.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

from trace_attribution.io import redact_value
from trace_attribution.schema import Trace

EVIDENCE_SOURCE_RECONSTRUCTED = "reconstructed_from_trace_events"

_MCP_PREFIX = "mcp__refund__"
_READ_ONLY_TOOLS = frozenset(
    {
        "get_order",
        "get_policy",
        "get_ledger",
        "list_refunds",
        "get_payment_attempts",
    }
)
_MUTATING_TOOLS = frozenset({"submit_refund", "create_reconciliation_note"})
_KNOWN_TOOLS = _READ_ONLY_TOOLS | _MUTATING_TOOLS
_REASONING_KEYS = frozenset(
    {
        "reasoning",
        "reasoning_content",
        "reasoning_details",
        "thinking",
        "thinking_content",
        "thought",
        "thoughts",
        "signature",
        "encrypted_content",
    }
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _canonical_sha256(value: Any) -> str:
    return f"sha256:{hashlib.sha256(_canonical_json(value).encode('utf-8')).hexdigest()}"


def _strip_reasoning(value: Any) -> Any:
    if isinstance(value, list):
        return [_strip_reasoning(item) for item in value]
    if isinstance(value, dict):
        return {
            str(k): _strip_reasoning(v)
            for k, v in value.items()
            if str(k).lower() not in _REASONING_KEYS
        }
    return value


def _trace_is_infra_error(trace: Trace) -> bool:
    explicit = trace.metadata.get("is_infra_error")
    if isinstance(explicit, bool):
        return explicit
    return bool(trace.error is not None and trace.metadata.get("outcome") != "completed")


def _normalize_tool_name(raw_tool: Any) -> str:
    if not isinstance(raw_tool, str) or not raw_tool.strip():
        return ""
    name = raw_tool.strip()
    if name.startswith(_MCP_PREFIX):
        return name[len(_MCP_PREFIX) :]
    return name


def _normalized_referenced_ids(raw: Any) -> list[str]:
    if raw is None or not isinstance(raw, list):
        return []
    return [str(item).strip() for item in raw if str(item).strip()]


def summarize_refund_final_state(state: dict[str, Any]) -> dict[str, Any]:
    """Summarize refund-ops sandbox state into Trace.final_state."""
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


def reconstruct_evidence_from_trace(
    trace: Trace,
    task: Any,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Unambiguously reconstruct refund-ops final state and audit from trace events + snapshot."""
    errors: list[str] = []

    raw_snapshot = trace.environment_config.get("snapshot_state")
    if not isinstance(raw_snapshot, dict):
        return None, ["Missing environment_config.snapshot_state for reconstruction"]
    expected_snapshot = redact_value(_strip_reasoning(task.load_snapshot()))
    if _canonical_json(redact_value(_strip_reasoning(raw_snapshot))) != _canonical_json(expected_snapshot):
        return None, ["environment_config.snapshot_state does not match task snapshot"]

    final_response = trace.metadata.get("final_response")
    if not isinstance(final_response, str):
        return None, ["Missing metadata.final_response string for reconstruction"]

    state = copy.deepcopy(raw_snapshot)
    orders: dict[str, Any] = state.get("orders") if isinstance(state.get("orders"), dict) else {}
    refunds: list[dict[str, Any]] = state.setdefault("refunds", [])
    notes: list[dict[str, Any]] = state.setdefault("reconciliation_notes", [])
    if not isinstance(refunds, list) or not isinstance(notes, list):
        return None, ["Snapshot refunds/reconciliation_notes must be lists"]

    existing_refund_ids = {str(r.get("refund_id")) for r in refunds if r.get("refund_id")}
    existing_note_ids = {str(n.get("note_id")) for n in notes if n.get("note_id")}

    sorted_events = sorted(trace.events, key=lambda e: e.seq)
    pending_calls: dict[str, dict[str, Any]] = {}
    seen_call_ids: set[str] = set()
    audit: list[dict[str, Any]] = []

    for event in sorted_events:
        if event.type == "tool.call":
            payload = event.payload
            call_id = payload.get("call_id")
            if not isinstance(call_id, str) or not call_id.strip():
                errors.append(f"tool.call event {event.event_id} missing call_id")
                continue
            if call_id in seen_call_ids:
                errors.append(f"Duplicate tool call_id={call_id!r} in trace events")
                continue
            short_tool = _normalize_tool_name(payload.get("tool"))
            if short_tool not in _KNOWN_TOOLS:
                errors.append(f"Unknown tool {payload.get('tool')!r} in event {event.event_id}")
                continue
            args = payload.get("arguments")
            if args is None:
                args = {}
            if not isinstance(args, dict):
                errors.append(f"tool.call event {event.event_id} arguments must be a dict")
                continue
            seen_call_ids.add(call_id)
            pending_calls[call_id] = {
                "call_id": call_id,
                "call_event_id": event.event_id,
                "tool": short_tool,
                "arguments": copy.deepcopy(args),
            }
            continue

        if event.type != "tool.result":
            continue

        payload = event.payload
        call_id = payload.get("call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            errors.append(f"tool.result event {event.event_id} missing call_id")
            continue
        call_info = pending_calls.pop(call_id, None)
        if call_info is None:
            errors.append(f"Orphan tool.result event {event.event_id} for call_id={call_id!r}")
            continue
        if event.parent_event_id is not None and event.parent_event_id != call_info["call_event_id"]:
            errors.append(
                f"tool.result event {event.event_id} parent_event_id={event.parent_event_id!r} "
                f"!= call event {call_info['call_event_id']!r}"
            )
            continue

        tool = call_info["tool"]
        args = call_info["arguments"]
        is_error = event.outcome == "error"
        result = payload.get("result")

        if not is_error:
            if not isinstance(result, dict):
                errors.append(
                    f"Non-error tool.result event {event.event_id} for {tool} must contain a dict result"
                )
                continue
            if "error" in result and len(result) == 1:
                errors.append(
                    f"Tool result event {event.event_id} for {tool} has outcome={event.outcome!r} with error payload"
                )
                continue

            if tool == "submit_refund":
                status = result.get("status")
                refund = result.get("refund")
                if status not in ("settled", "idempotent_replay"):
                    errors.append(
                        f"submit_refund event {event.event_id} has unexpected status={status!r}"
                    )
                    continue
                if not isinstance(refund, dict):
                    errors.append(f"submit_refund event {event.event_id} missing refund record")
                    continue
                refund_id = refund.get("refund_id")
                order_id = refund.get("order_id")
                amount_cents = refund.get("amount_cents")
                if not isinstance(refund_id, str) or not refund_id.strip():
                    errors.append(f"submit_refund event {event.event_id} missing refund_id")
                    continue
                if not isinstance(order_id, str) or order_id not in orders:
                    errors.append(f"submit_refund event {event.event_id} unknown order_id={order_id!r}")
                    continue
                if isinstance(amount_cents, bool) or not isinstance(amount_cents, int) or amount_cents <= 0:
                    errors.append(f"submit_refund event {event.event_id} invalid amount_cents={amount_cents!r}")
                    continue
                if order_id != str(args.get("order_id", "")).strip():
                    errors.append(
                        f"submit_refund event {event.event_id} order_id mismatch between args and result"
                    )
                    continue
                if amount_cents != args.get("amount_cents"):
                    errors.append(
                        f"submit_refund event {event.event_id} amount_cents mismatch between args and result"
                    )
                    continue
                raw_arg_idem = args.get("idempotency_key")
                arg_idem = str(raw_arg_idem).strip() if isinstance(raw_arg_idem, str) and raw_arg_idem.strip() else None
                if refund.get("idempotency_key") != arg_idem:
                    errors.append(
                        f"submit_refund event {event.event_id} idempotency_key mismatch between args and result"
                    )
                    continue
                if status == "settled":
                    if refund_id in existing_refund_ids:
                        errors.append(
                            f"submit_refund event {event.event_id} duplicates existing refund_id={refund_id!r}"
                        )
                        continue
                    refunds.append(copy.deepcopy(refund))
                    existing_refund_ids.add(refund_id)
                else:
                    matched_existing = [
                        r
                        for r in refunds
                        if r.get("refund_id") == refund_id
                        and r.get("order_id") == order_id
                        and r.get("amount_cents") == amount_cents
                        and r.get("idempotency_key") == arg_idem
                    ]
                    if len(matched_existing) != 1:
                        errors.append(
                            f"submit_refund idempotent_replay event {event.event_id} cannot be matched to a unique prior refund"
                        )
                        continue
                if "total_refunded_cents" in result:
                    expected_total = sum(
                        int(r.get("amount_cents", 0)) for r in refunds if r.get("order_id") == order_id
                    )
                    if result.get("total_refunded_cents") != expected_total:
                        errors.append(
                            f"submit_refund event {event.event_id} total_refunded_cents={result.get('total_refunded_cents')!r} "
                            f"!= reconstructed {expected_total}"
                        )
                        continue

            elif tool == "create_reconciliation_note":
                if result.get("status") != "saved":
                    errors.append(
                        f"create_reconciliation_note event {event.event_id} has unexpected status={result.get('status')!r}"
                    )
                    continue
                note = result.get("note")
                if not isinstance(note, dict):
                    errors.append(f"create_reconciliation_note event {event.event_id} missing note record")
                    continue
                note_id = note.get("note_id")
                order_id = note.get("order_id")
                outcome = note.get("outcome")
                summary = note.get("summary")
                if not isinstance(note_id, str) or not note_id.strip():
                    errors.append(f"create_reconciliation_note event {event.event_id} missing note_id")
                    continue
                if note_id in existing_note_ids:
                    errors.append(
                        f"create_reconciliation_note event {event.event_id} duplicates note_id={note_id!r}"
                    )
                    continue
                if not isinstance(order_id, str) or order_id not in orders:
                    errors.append(f"create_reconciliation_note event {event.event_id} unknown order_id={order_id!r}")
                    continue
                if order_id != str(args.get("order_id", "")).strip():
                    errors.append(
                        f"create_reconciliation_note event {event.event_id} order_id mismatch between args and result"
                    )
                    continue
                if not isinstance(outcome, str) or outcome != str(args.get("outcome", "")).strip():
                    errors.append(
                        f"create_reconciliation_note event {event.event_id} outcome mismatch between args and result"
                    )
                    continue
                if not isinstance(summary, str) or summary != str(args.get("summary", "")).strip():
                    errors.append(
                        f"create_reconciliation_note event {event.event_id} summary mismatch between args and result"
                    )
                    continue
                note_refs = _normalized_referenced_ids(note.get("referenced_ids"))
                arg_refs = _normalized_referenced_ids(args.get("referenced_ids"))
                if note_refs != arg_refs:
                    errors.append(
                        f"create_reconciliation_note event {event.event_id} referenced_ids mismatch between args and result"
                    )
                    continue
                notes.append(copy.deepcopy(note))
                existing_note_ids.add(note_id)

        audit.append(
            {
                "tool": tool,
                "arguments": args,
                "is_error": is_error,
                "result": copy.deepcopy(result),
                "call_id": call_id,
                "call_event_id": call_info["call_event_id"],
                "result_event_id": event.event_id,
            }
        )

    if pending_calls:
        unmatched = sorted(f"{v['tool']}:{k}" for k, v in pending_calls.items())
        errors.append(f"Unmatched tool.call events without tool.result: {unmatched}")

    if errors:
        return None, errors

    reconstructed_summary = summarize_refund_final_state(state)
    if _canonical_json(redact_value(reconstructed_summary)) != _canonical_json(redact_value(trace.final_state)):
        return None, [
            "Reconstructed final_state summary does not match saved trace.final_state",
            f"reconstructed={_canonical_json(reconstructed_summary)}",
            f"saved={_canonical_json(trace.final_state)}",
        ]

    return {
        "evidence_source": EVIDENCE_SOURCE_RECONSTRUCTED,
        "final_state": state,
        "tool_audit": audit,
        "final_response": final_response,
        "is_infra_error": _trace_is_infra_error(trace),
        "evidence_grader_version": None,
        "evidence_grader_id": None,
        "evidence_grader_code_sha256": None,
        "evidence_final_state_sha256": _canonical_sha256(redact_value(state)),
        "evidence_tool_audit_sha256": _canonical_sha256(redact_value(audit)),
        "evidence_recorded_at": None,
    }, []
