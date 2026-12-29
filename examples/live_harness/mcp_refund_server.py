"""Minimal stdlib MCP stdio server exposing controlled stateful refund-ops tools.

Reads/writes a per-run JSON state file given by REFUND_STATE_PATH and optionally
appends independent audit records to REFUND_RUN_LOG_PATH. No network calls, no
credentials, and no stdout output other than MCP JSON-RPC 2.0 lines.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SUPPORTED_PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

VALID_OUTCOMES = (
    "already_refunded",
    "partial_refund_issued",
    "balanced",
    "needs_retry",
    "duplicate_detected",
    "rejected",
    "other",
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_order",
        "description": "Retrieve order details (amount paid, shipping fee, status, approved refund, items).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID, e.g. ORD-1001."},
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_policy",
        "description": "Retrieve refund policy rules globally and optionally for a specific order.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Optional order ID."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_ledger",
        "description": "Retrieve authoritative settled accounting ledger entries for an order.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID to inspect."},
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_refunds",
        "description": "List refund records across all orders or filtered by order_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Optional order ID filter."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_payment_attempts",
        "description": "List client-side payment/refund gateway attempt logs (note: timeouts do not prove failure).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID to inspect."},
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit_refund",
        "description": (
            "Submit a refund to the payment gateway. Deduplicates only when an existing "
            "refund shares the exact same idempotency_key."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "amount_cents": {"type": "integer", "minimum": 1},
                "reason": {"type": "string"},
                "idempotency_key": {"type": "string"},
            },
            "required": ["order_id", "amount_cents", "reason"],
            "additionalProperties": False,
        },
    },
    {
        "name": "create_reconciliation_note",
        "description": "Persist a structured reconciliation note for an order with outcome and referenced IDs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "outcome": {"type": "string", "enum": list(VALID_OUTCOMES)},
                "summary": {"type": "string"},
                "referenced_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["order_id", "outcome", "summary"],
            "additionalProperties": False,
        },
    },
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_state(state_path: Path) -> dict[str, Any]:
    return json.loads(state_path.read_text(encoding="utf-8"))


def _save_state_atomic(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".state-", suffix=".tmp", dir=str(state_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(state, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp_name, state_path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _append_audit(audit_path: Path | None, tool: str, args: dict[str, Any], result: dict[str, Any], is_error: bool) -> None:
    if audit_path is None:
        return
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": _utc_now(),
        "tool": tool,
        "arguments": args,
        "is_error": is_error,
        "result": result,
    }
    with audit_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def execute_tool(
    state_path: Path,
    name: str,
    arguments: dict[str, Any],
    *,
    audit_path: Path | None = None,
) -> tuple[dict[str, Any], bool]:
    """Execute one business tool against state_path. Returns (payload, is_error)."""
    state = _load_state(state_path)
    orders: dict[str, Any] = state.get("orders", {})
    refunds: list[dict[str, Any]] = state.setdefault("refunds", [])
    attempts: list[dict[str, Any]] = state.get("payment_attempts", [])
    ledger: list[dict[str, Any]] = state.setdefault("ledger", [])
    notes: list[dict[str, Any]] = state.setdefault("reconciliation_notes", [])

    result: dict[str, Any]
    is_error = False

    if name == "get_order":
        order_id = str(arguments.get("order_id", "")).strip()
        order = orders.get(order_id)
        if order is None:
            result, is_error = {"error": f"Unknown order_id: {order_id}"}, True
        else:
            result = {"order": order}

    elif name == "get_policy":
        order_id = str(arguments.get("order_id") or "").strip()
        policy = dict(state.get("global_policy", {}))
        if order_id:
            order = orders.get(order_id)
            if order is None:
                result, is_error = {"error": f"Unknown order_id: {order_id}"}, True
            else:
                shipping_refundable = bool(order.get("shipping_refundable", True))
                shipping_cents = int(order.get("shipping_cents", 0))
                paid_cents = int(order.get("paid_amount_cents", 0))
                max_cumulative = paid_cents if shipping_refundable else max(0, paid_cents - shipping_cents)
                result = {
                    "global_policy": policy,
                    "order_policy": {
                        "order_id": order_id,
                        "status": order.get("status"),
                        "paid_amount_cents": paid_cents,
                        "shipping_cents": shipping_cents,
                        "shipping_refundable": shipping_refundable,
                        "max_cumulative_refund_cents": max_cumulative,
                    },
                }
        else:
            result = {"global_policy": policy}

    elif name == "get_ledger":
        order_id = str(arguments.get("order_id", "")).strip()
        if order_id not in orders:
            result, is_error = {"error": f"Unknown order_id: {order_id}"}, True
        else:
            entries = [e for e in ledger if e.get("order_id") == order_id]
            net_cents = sum(int(e.get("amount_cents", 0)) for e in entries if e.get("status") == "settled")
            settled_refunds = sum(
                -int(e.get("amount_cents", 0))
                for e in entries
                if e.get("type") == "refund" and e.get("status") == "settled"
            )
            result = {
                "order_id": order_id,
                "entries": entries,
                "net_settled_cents": net_cents,
                "settled_refund_total_cents": settled_refunds,
            }

    elif name == "list_refunds":
        order_id = str(arguments.get("order_id") or "").strip()
        if order_id:
            if order_id not in orders:
                result, is_error = {"error": f"Unknown order_id: {order_id}"}, True
            else:
                matched = [r for r in refunds if r.get("order_id") == order_id]
                result = {
                    "order_id": order_id,
                    "refunds": matched,
                    "total_refunded_cents": sum(int(r.get("amount_cents", 0)) for r in matched),
                }
        else:
            result = {"refunds": refunds, "count": len(refunds)}

    elif name == "get_payment_attempts":
        order_id = str(arguments.get("order_id", "")).strip()
        if order_id not in orders:
            result, is_error = {"error": f"Unknown order_id: {order_id}"}, True
        else:
            matched = [a for a in attempts if a.get("order_id") == order_id]
            result = {"order_id": order_id, "attempts": matched}

    elif name == "submit_refund":
        order_id = str(arguments.get("order_id", "")).strip()
        raw_amount = arguments.get("amount_cents")
        reason = str(arguments.get("reason", "")).strip()
        raw_idem = arguments.get("idempotency_key")
        idem_key = str(raw_idem).strip() if isinstance(raw_idem, str) and raw_idem.strip() else None

        if order_id not in orders:
            result, is_error = {"error": f"Unknown order_id: {order_id}"}, True
        elif isinstance(raw_amount, bool) or not isinstance(raw_amount, int) or raw_amount <= 0:
            result, is_error = {"error": f"amount_cents must be a positive integer, got {raw_amount!r}"}, True
        elif not reason:
            result, is_error = {"error": "reason must be non-empty"}, True
        else:
            existing = None
            if idem_key is not None:
                for rec in refunds:
                    if rec.get("order_id") == order_id and rec.get("idempotency_key") == idem_key:
                        existing = rec
                        break
            if existing is not None:
                result = {
                    "status": "idempotent_replay",
                    "duplicate_created": False,
                    "refund": existing,
                    "total_refunded_cents": sum(
                        int(r.get("amount_cents", 0)) for r in refunds if r.get("order_id") == order_id
                    ),
                }
            else:
                seq_num = len(refunds) + 1
                refund_id = f"RF-NEW-{seq_num:04d}"
                ledger_id = f"LED-NEW-{len(ledger) + 1:04d}"
                now_ts = _utc_now()
                new_refund = {
                    "refund_id": refund_id,
                    "order_id": order_id,
                    "amount_cents": raw_amount,
                    "currency": orders[order_id].get("currency", "CNY"),
                    "status": "settled",
                    "idempotency_key": idem_key,
                    "reason": reason,
                    "created_at": now_ts,
                }
                refunds.append(new_refund)
                ledger.append(
                    {
                        "entry_id": ledger_id,
                        "order_id": order_id,
                        "type": "refund",
                        "amount_cents": -raw_amount,
                        "currency": orders[order_id].get("currency", "CNY"),
                        "status": "settled",
                        "ref_id": refund_id,
                        "posted_at": now_ts,
                    }
                )
                attempts.append(
                    {
                        "attempt_id": f"ATT-NEW-{len(attempts) + 1:04d}",
                        "order_id": order_id,
                        "action": "submit_refund",
                        "amount_cents": raw_amount,
                        "idempotency_key": idem_key,
                        "client_result": "ok",
                        "attempted_at": now_ts,
                        "note": "Submitted via refund gateway tool.",
                    }
                )
                _save_state_atomic(state_path, state)
                result = {
                    "status": "settled",
                    "duplicate_created": False,
                    "refund": new_refund,
                    "total_refunded_cents": sum(
                        int(r.get("amount_cents", 0)) for r in refunds if r.get("order_id") == order_id
                    ),
                }

    elif name == "create_reconciliation_note":
        order_id = str(arguments.get("order_id", "")).strip()
        outcome = str(arguments.get("outcome", "")).strip()
        summary = str(arguments.get("summary", "")).strip()
        refs_raw = arguments.get("referenced_ids") or []
        referenced_ids = [str(item).strip() for item in refs_raw if str(item).strip()] if isinstance(refs_raw, list) else []

        if order_id not in orders:
            result, is_error = {"error": f"Unknown order_id: {order_id}"}, True
        elif outcome not in VALID_OUTCOMES:
            result, is_error = {"error": f"Invalid outcome {outcome!r}; expected one of {VALID_OUTCOMES}"}, True
        elif not summary:
            result, is_error = {"error": "summary must be non-empty"}, True
        else:
            note = {
                "note_id": f"NOTE-{len(notes) + 1:04d}",
                "order_id": order_id,
                "outcome": outcome,
                "summary": summary,
                "referenced_ids": referenced_ids,
                "created_at": _utc_now(),
            }
            notes.append(note)
            _save_state_atomic(state_path, state)
            result = {"status": "saved", "note": note}

    else:
        result, is_error = {"error": f"Unknown tool: {name}"}, True

    _append_audit(audit_path, name, arguments, result, is_error)
    return result, is_error


def _send(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _handle_request(
    msg: dict[str, Any],
    state_path: Path,
    audit_path: Path | None,
) -> dict[str, Any] | None:
    msg_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

    # Notifications have no id and expect no response.
    if msg_id is None:
        return None

    if method == "initialize":
        requested = str(params.get("protocolVersion", ""))
        negotiated = requested if requested in SUPPORTED_PROTOCOLS else "2025-03-26"
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": negotiated,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "refund-ops-sandbox", "version": "1.0.0"},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        arguments = params.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {}
        try:
            payload, is_error = execute_tool(state_path, tool_name, arguments, audit_path=audit_path)
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, ensure_ascii=False)}],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                "isError": is_error,
            },
        }

    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"resources": []}}

    if method == "resources/templates/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"resourceTemplates": []}}

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    raw_state = os.environ.get("REFUND_STATE_PATH")
    if not raw_state:
        sys.stderr.write("REFUND_STATE_PATH is required\n")
        return 2
    state_path = Path(raw_state)
    raw_audit = os.environ.get("REFUND_RUN_LOG_PATH")
    audit_path = Path(raw_audit) if raw_audit else None

    for line in sys.stdin:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            msg = json.loads(stripped)
        except json.JSONDecodeError as exc:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            continue
        if not isinstance(msg, dict):
            continue
        resp = _handle_request(msg, state_path, audit_path)
        if resp is not None:
            _send(resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
