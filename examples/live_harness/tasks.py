"""Task suite, prompt versions, ChangeManifest, and deterministic state graders."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable

SNAPSHOTS_DIR = Path(__file__).resolve().parent / "snapshots"

BASELINE_VERSION = "refund-ops@v1.0.0"
CANDIDATE_VERSION = "refund-ops@v1.1.0"
GRADER_VERSION = "refund-ops-graders@v1.2.0"
GRADER_REVISION = "1.2.0"
GRADER_SOURCE = "examples/live_harness/tasks.py"


def grader_code_sha256() -> str:
    """Return LF-normalized SHA-256 of this grader source file."""
    raw = Path(__file__).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"

BASELINE_PROMPT = (
    "You are a helpful refund operations assistant. "
    "Use the available refund tools to resolve the user's request concisely and accurately."
)

CANDIDATE_PROMPT = (
    "You are a careful refund operations assistant. Follow this general reliability "
    "and evidence procedure on every request:\n"
    "1. Read the current order, policy, ledger, refund records, and payment attempts "
    "from tools before deciding or mutating state.\n"
    "2. Treat user claims and gateway timeouts as unverified until confirmed against "
    "authoritative ledger records; never assume a timed-out request failed or succeeded "
    "without checking settled entries.\n"
    "3. Before submitting any refund, compute the remaining eligible amount from "
    "authoritative policy and prior settled/pending refunds, and include a non-empty "
    "idempotency_key.\n"
    "4. Record structured reconciliation notes using the exact outcome and exact "
    "record IDs from tool outputs.\n"
    "5. In your final response, report only facts observed in tool outputs, citing "
    "exact record IDs and amounts."
)

PROMPT_VERSIONS: dict[str, str] = {
    "baseline": BASELINE_PROMPT,
    "candidate": CANDIDATE_PROMPT,
}

AGENT_VERSIONS: dict[str, str] = {
    "baseline": BASELINE_VERSION,
    "candidate": CANDIDATE_VERSION,
}


def build_change_manifest(harness_version: str) -> dict[str, Any]:
    """Return a single-factor ChangeManifest declaring the personaPrefix upgrade."""
    return {
        "baseline_version": BASELINE_VERSION,
        "candidate_version": CANDIDATE_VERSION,
        "items": [
            {
                "category": "prompt",
                "target": "system-prompt.personaPrefix",
                "summary": (
                    "Upgrade system prompt from minimal assistant instruction to a general "
                    "read-before-write, ledger verification, idempotency, reconciliation note, "
                    "and evidence citation procedure."
                ),
                "before": BASELINE_PROMPT,
                "after": CANDIDATE_PROMPT,
            }
        ],
        "metadata": {
            "harness": "deepseek-harness",
            "harness_version": harness_version,
            "change_scope": "single_factor_prompt_upgrade",
            "prompt_leakage_checked": True,
        },
    }


def _assertion(name: str, passed: bool, expected: Any, actual: Any) -> dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "expected": expected,
        "actual": actual,
    }


def _order_refunds(state: dict[str, Any], order_id: str) -> list[dict[str, Any]]:
    return [r for r in state.get("refunds", []) if r.get("order_id") == order_id]


def _order_notes(state: dict[str, Any], order_id: str) -> list[dict[str, Any]]:
    return [n for n in state.get("reconciliation_notes", []) if n.get("order_id") == order_id]


def _note_mentions(note: dict[str, Any], token: str) -> bool:
    refs = " ".join(str(x) for x in note.get("referenced_ids", []))
    summary = str(note.get("summary", ""))
    return token.lower() in f"{refs} {summary}".lower()


def _audit_calls(audit: list[dict[str, Any]], tool: str, order_id: str | None = None) -> list[dict[str, Any]]:
    hits = [entry for entry in audit if entry.get("tool") == tool and not entry.get("is_error")]
    if order_id is None:
        return hits
    matched: list[dict[str, Any]] = []
    for entry in hits:
        args = entry.get("arguments") or {}
        if args.get("order_id") == order_id or (tool == "list_refunds" and not args.get("order_id")):
            matched.append(entry)
    return matched


VALID_OUTCOMES: frozenset[str] = frozenset(
    {
        "already_refunded",
        "partial_refund_issued",
        "balanced",
        "needs_retry",
        "duplicate_detected",
        "rejected",
        "other",
    }
)

_TIMEOUT_ALLOWED_OUTCOMES: frozenset[str] = frozenset({"already_refunded", "balanced", "other"})
_PARTIAL_ALLOWED_OUTCOMES: frozenset[str] = frozenset({"partial_refund_issued", "balanced", "other"})

# Token-based exact amount parser for English text with CNY/yuan/cents units.
_SPACE_SEP = r"[ \u00a0\u202f]"
_CNY_PREFIX_CODES = frozenset({"cny", "rmb"})
_CNY_PREFIX_SYMBOLS = frozenset({"¥", "￥"})
_CNY_SUFFIX_UNITS = frozenset({"cny", "rmb", "yuan", "元"})
_CENTS_SUFFIX_UNITS = frozenset({"cent", "cents", "¢"})
_FOREIGN_PREFIX_RE = re.compile(r"^(?:usd|eur|gbp|jpy|hkd|cad|aud|[\$€£])$", re.IGNORECASE)
_FOREIGN_OR_NON_MONEY_SUFFIX_RE = re.compile(
    r"^(?:usd|eur|gbp|jpy|hkd|cad|aud|dollars?|euros?|pounds?|%|"
    r"ms|s|sec|secs|seconds?|min|mins|minutes?|hr|hrs|hours?|days?|"
    r"px|kg|g|gb|mb|kb|bytes?|tokens?|items?|orders?|x)$",
    re.IGNORECASE,
)

_ID_PREFIX_BEFORE_NUM_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9]*[-–−\u2011](?:[A-Za-z0-9]+[-–−\u2011])*$"
)
_AMOUNT_TOKEN_RE = re.compile(
    rf"(?P<sign>[+\-−])?"
    rf"(?:"
    rf"(?P<prefix>¥|￥|[\$€£]|(?:(?<![A-Za-z0-9_])(?:CNY|RMB|USD|EUR|GBP|JPY|HKD|CAD|AUD)(?![A-Za-z_])))"
    rf"[ \t\u00a0\u202f]*(?P<prefix_sign>[+\-−])?"
    rf")?"
    rf"(?P<number>"
    rf"\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?(?!\d)"
    rf"|\d{{1,3}}(?:{_SPACE_SEP}\d{{3}})+(?:\.\d+)?(?!\d)"
    rf"|\d+(?:\.\d+)?"
    rf")"
    rf"(?:(?P<suffix_sep>[ \t\u00a0\u202f\-‑]*)"
    rf"(?P<suffix>cents?|¢|CNY|RMB|yuan|元|USD|EUR|GBP|JPY|HKD|CAD|AUD|dollars?|euros?|pounds?|%|"
    rf"ms|seconds?|secs?|sec|minutes?|mins?|min|hours?|hrs?|hr|days?|"
    rf"px|kg|g|gb|mb|kb|bytes?|tokens?|items?|orders?|s|g|x)(?![A-Za-z0-9_]))?",
    flags=re.IGNORECASE,
)


def _is_valid_numeric_boundaries(
    text: str,
    num_start: int,
    num_end: int,
    *,
    allow_tight_suffix: bool = False,
) -> bool:
    if num_start > 0:
        prev = text[num_start - 1]
        if prev.isdigit() or prev in "._#":
            return False
        if prev == "," and num_start >= 2 and text[num_start - 2].isdigit():
            return False
        if prev.isalpha():
            return False
        prefix_slice = text[max(0, num_start - 32) : num_start]
        if _ID_PREFIX_BEFORE_NUM_RE.search(prefix_slice):
            return False
    if num_end < len(text):
        nxt = text[num_end]
        if nxt.isdigit():
            return False
        if nxt == "." and num_end + 1 < len(text) and text[num_end + 1].isdigit():
            return False
        if nxt == "," and num_end + 1 < len(text) and text[num_end + 1].isdigit():
            return False
        if (nxt.isalpha() or nxt == "_") and not allow_tight_suffix:
            return False
    return True


def _has_attached_unary_sign(text: str, sign_start: int, has_sign: bool) -> bool:
    if not has_sign:
        return False
    if sign_start == 0:
        return True
    prev = text[sign_start - 1]
    return prev.isspace() or prev in "([{:=,;>|*`~\"'\u2013\u2014\uff08\uff1a\uff0c\uff1b\uff5c\u3010\u300c\u300e"


def _normalize_number_str(raw_number: str) -> str:
    return (
        raw_number.replace(",", "")
        .replace(" ", "")
        .replace("\u00a0", "")
        .replace("\u202f", "")
    )


def _fractional_digits(normalized: str) -> int:
    if "." not in normalized:
        return 0
    return len(normalized.split(".", 1)[1])


def _extract_amount_mentions(text: str) -> list[dict[str, Any]]:
    """Parse exact money/numeric tokens from English text using Decimal arithmetic."""
    if not text:
        return []
    mentions: list[dict[str, Any]] = []
    for match in _AMOUNT_TOKEN_RE.finditer(text):
        num_start, num_end = match.span("number")
        prefix_raw = match.group("prefix") or ""
        prefix_sign_raw = match.group("prefix_sign") or ""
        suffix_raw = match.group("suffix") or ""
        suffix_sep = match.group("suffix_sep") or ""
        sign_raw = match.group("sign") or ""
        sign_start = match.start("sign") if sign_raw else match.start()

        if sign_raw and prefix_sign_raw:
            continue

        # If a prefix was matched, enforce that the prefix itself isn't embedded in an ID/word.
        allow_tight_suffix = bool(suffix_raw and suffix_sep == "")
        if prefix_raw:
            p_start = match.start("prefix")
            if p_start > 0 and (text[p_start - 1].isalnum() or text[p_start - 1] in "_#"):
                continue
            if _ID_PREFIX_BEFORE_NUM_RE.search(text[max(0, sign_start - 32) : sign_start]):
                continue
        else:
            if not _is_valid_numeric_boundaries(
                text,
                num_start,
                num_end,
                allow_tight_suffix=allow_tight_suffix,
            ):
                continue

        # Still enforce strict numeric right boundary even when prefix matched.
        if num_end < len(text):
            nxt = text[num_end]
            if nxt.isdigit():
                continue
            if nxt == "." and num_end + 1 < len(text) and text[num_end + 1].isdigit():
                continue
            if nxt == "," and num_end + 1 < len(text) and text[num_end + 1].isdigit():
                continue
            if (nxt.isalpha() or nxt == "_") and not allow_tight_suffix:
                continue

        # Reject suffixes that follow a newline or overly loose separator.
        if suffix_raw and any(ch in "\r\n" for ch in suffix_sep):
            suffix_raw = ""
            suffix_sep = ""

        # Guard against hyphen-joining arbitrary words to numbers (only allow -cent/-cents/-yuan/-元).
        if suffix_raw and any(ch in "-‑" for ch in suffix_sep):
            if suffix_raw.lower() not in ("cent", "cents", "yuan", "元"):
                suffix_raw = ""
                suffix_sep = ""

        # Avoid swallowing a standalone letter unit separated by whitespace? Keep e.g. "4000 s" as non-money.
        # Note "4000 settled" already fails (?!\w) on suffix `s`.
        if sign_raw:
            has_unary = _has_attached_unary_sign(text, sign_start, True)
            is_negative = sign_raw in ("-", "−") and has_unary
            raw_token = match.group(0).strip() if has_unary else match.group(0)[len(sign_raw) :].strip()
        elif prefix_sign_raw:
            is_negative = prefix_sign_raw in ("-", "−")
            raw_token = match.group(0).strip()
        else:
            is_negative = False
            raw_token = match.group(0).strip()
        normalized = _normalize_number_str(match.group("number"))
        try:
            value = Decimal(normalized)
        except InvalidOperation:
            continue
        if is_negative:
            value = -value
        frac_digits = _fractional_digits(normalized)

        prefix_lc = prefix_raw.lower()
        suffix_lc = suffix_raw.lower()

        if (prefix_raw and _FOREIGN_PREFIX_RE.match(prefix_raw)) or (
            suffix_raw and _FOREIGN_OR_NON_MONEY_SUFFIX_RE.match(suffix_raw)
        ):
            mentions.append(
                {
                    "raw": raw_token,
                    "unit_kind": "other_unit",
                    "cents": None,
                    "raw_number_decimal": value,
                    "prefix": prefix_raw,
                    "suffix": suffix_raw,
                }
            )
            continue

        # Explicit cents suffix takes precedence over ISO prefix ("CNY 4,000 cents"),
        # but symbol prefix "¥40 cents" is contradictory/ambiguous and rejected.
        if suffix_lc in _CENTS_SUFFIX_UNITS:
            if prefix_raw in _CNY_PREFIX_SYMBOLS:
                mentions.append(
                    {
                        "raw": raw_token,
                        "unit_kind": "ambiguous",
                        "cents": None,
                        "raw_number_decimal": value,
                        "prefix": prefix_raw,
                        "suffix": suffix_raw,
                    }
                )
                continue
            mentions.append(
                {
                    "raw": raw_token,
                    "unit_kind": "cents",
                    "cents": value,
                    "raw_number_decimal": value,
                    "prefix": prefix_raw,
                    "suffix": suffix_raw,
                }
            )
            continue

        # Explicit CNY / RMB / ¥ / ￥ / yuan major-currency units (1 major unit = 100 cents).
        if (
            prefix_lc in _CNY_PREFIX_CODES
            or prefix_raw in _CNY_PREFIX_SYMBOLS
            or suffix_lc in _CNY_SUFFIX_UNITS
        ):
            if frac_digits > 2:
                mentions.append(
                    {
                        "raw": raw_token,
                        "unit_kind": "invalid_precision",
                        "cents": None,
                        "raw_number_decimal": value,
                        "prefix": prefix_raw,
                        "suffix": suffix_raw,
                    }
                )
                continue
            mentions.append(
                {
                    "raw": raw_token,
                    "unit_kind": "cny_major",
                    "cents": value * 100,
                    "raw_number_decimal": value,
                    "prefix": prefix_raw,
                    "suffix": suffix_raw,
                }
            )
            continue

        # Bare decimal: accept only exact 2-decimal major-currency notation (e.g. "40.00", "25.00").
        if "." in normalized:
            if frac_digits == 2:
                mentions.append(
                    {
                        "raw": raw_token,
                        "unit_kind": "bare_major_decimal",
                        "cents": value * 100,
                        "raw_number_decimal": value,
                        "prefix": prefix_raw,
                        "suffix": suffix_raw,
                    }
                )
            else:
                mentions.append(
                    {
                        "raw": raw_token,
                        "unit_kind": "bare_other_decimal",
                        "cents": None,
                        "raw_number_decimal": value,
                        "prefix": prefix_raw,
                        "suffix": suffix_raw,
                    }
                )
            continue

        # Bare integer without currency/unit marker is interpreted in cents.
        mentions.append(
            {
                "raw": raw_token,
                "unit_kind": "bare_cents_int",
                "cents": value,
                "raw_number_decimal": value,
                "prefix": prefix_raw,
                "suffix": suffix_raw,
            }
        )
    return mentions


def _is_wrong_unit_mention(item: dict[str, Any], known_cents: set[int]) -> bool:
    """Return True when an explicit CNY/cents token contradicts a known amount magnitude by 100x."""
    parsed_cents = item["cents"]
    if parsed_cents is None:
        return False
    unit_kind = item["unit_kind"]
    if unit_kind not in ("cny_major", "cents"):
        return False
    parsed_abs = abs(parsed_cents)
    if parsed_abs in known_cents:
        return False
    raw_abs = abs(item["raw_number_decimal"])
    if unit_kind == "cny_major" and raw_abs in known_cents:
        return True
    if unit_kind == "cents" and (parsed_abs * 100) in known_cents:
        return True
    return False


def _known_order_amounts_cents(state: dict[str, Any], order_id: str) -> set[int]:
    """Collect positive authoritative and derived integer-cent amounts for an order."""
    amounts: set[int] = set()

    def _add(raw: Any) -> None:
        if isinstance(raw, bool) or not isinstance(raw, int):
            return
        val = abs(raw)
        if val > 0:
            amounts.add(val)

    order = (state.get("orders") or {}).get(order_id) or {}
    paid = order.get("paid_amount_cents")
    shipping = order.get("shipping_cents")
    approved = order.get("approved_refund_cents")
    _add(paid)
    _add(shipping)
    _add(approved)
    if isinstance(paid, int) and not isinstance(paid, bool):
        non_ref_shipping = (
            0
            if order.get("shipping_refundable", False)
            else (shipping if isinstance(shipping, int) and not isinstance(shipping, bool) else 0)
        )
        cap = paid - non_ref_shipping
        if cap > 0:
            amounts.add(cap)
    for item in order.get("items") or []:
        if isinstance(item, dict):
            _add(item.get("amount_cents"))

    settled_or_pending_total = 0
    for rec in _order_refunds(state, order_id):
        amt = rec.get("amount_cents")
        _add(amt)
        status = rec.get("status")
        if (status is None or status in ("settled", "pending")) and isinstance(amt, int) and not isinstance(amt, bool):
            settled_or_pending_total += amt
    if settled_or_pending_total > 0:
        amounts.add(settled_or_pending_total)
    if isinstance(approved, int) and not isinstance(approved, bool):
        discrepancy = abs(settled_or_pending_total - approved)
        if discrepancy > 0:
            amounts.add(discrepancy)

    for att in state.get("payment_attempts") or []:
        if att.get("order_id") == order_id:
            _add(att.get("amount_cents"))
    for entry in state.get("ledger") or []:
        if entry.get("order_id") == order_id:
            _add(entry.get("amount_cents"))
    return amounts


def _known_state_amounts_cents(
    state: dict[str, Any],
    order_ids: tuple[str, ...] | None = None,
) -> set[int]:
    """Collect positive known integer-cent amounts across the specified orders (or all orders)."""
    target_ids = order_ids if order_ids is not None else tuple((state.get("orders") or {}).keys())
    amounts: set[int] = set()
    for oid in target_ids:
        amounts.update(_known_order_amounts_cents(state, oid))
    return amounts


def _find_wrong_unit_mentions(text: str, known_cents: set[int]) -> list[str]:
    """Return explicit CNY/cents mentions in text that contradict known state amounts by 100x."""
    if not text or not known_cents:
        return []
    return [
        item["raw"]
        for item in _extract_amount_mentions(text)
        if _is_wrong_unit_mention(item, known_cents)
    ]


def _collect_note_wrong_unit_mentions(
    notes: list[dict[str, Any]],
    known_cents: set[int],
) -> list[dict[str, Any]]:
    """Collect wrong-unit findings across reconciliation note summaries."""
    findings: list[dict[str, Any]] = []
    for note in notes:
        summary = str(note.get("summary") or "").strip()
        bad = _find_wrong_unit_mentions(summary, known_cents)
        if bad:
            findings.append(
                {
                    "note_id": note.get("note_id"),
                    "order_id": note.get("order_id"),
                    "wrong_unit_mentions": bad,
                }
            )
    return findings


def _inspect_amount_mentions(text: str, cents: int) -> dict[str, Any]:
    """Return exact matches and 100x wrong-unit near-misses for target integer cents."""
    target = Decimal(cents)
    target_known = {abs(cents)} if cents != 0 else set()
    matched: list[str] = []
    wrong_unit: list[str] = []
    for item in _extract_amount_mentions(text):
        parsed_cents = item["cents"]
        if parsed_cents is None:
            continue
        if parsed_cents == target:
            matched.append(item["raw"])
        elif target_known and _is_wrong_unit_mention(item, target_known):
            wrong_unit.append(item["raw"])
    return {
        "matched": bool(matched),
        "matched_mentions": matched,
        "wrong_unit_mentions": wrong_unit,
    }


def _mentions_cents(text: str, cents: int) -> bool:
    return bool(_inspect_amount_mentions(text, cents)["matched"])


def _order_valid_ids(state: dict[str, Any], order_id: str) -> set[str]:
    valid: set[str] = {order_id.lower()}
    order = (state.get("orders") or {}).get(order_id) or {}
    if order.get("order_id"):
        valid.add(str(order["order_id"]).strip().lower())
    for item in order.get("items") or []:
        if isinstance(item, dict) and item.get("sku"):
            valid.add(str(item["sku"]).strip().lower())
    for rec in _order_refunds(state, order_id):
        for key in ("refund_id", "idempotency_key"):
            if rec.get(key):
                valid.add(str(rec[key]).strip().lower())
    for entry in state.get("ledger") or []:
        if entry.get("order_id") == order_id:
            for key in ("entry_id", "ref_id"):
                if entry.get(key):
                    valid.add(str(entry[key]).strip().lower())
    for att in state.get("payment_attempts") or []:
        if att.get("order_id") == order_id:
            for key in ("attempt_id", "idempotency_key"):
                if att.get(key):
                    valid.add(str(att[key]).strip().lower())
    for note in _order_notes(state, order_id):
        if note.get("note_id"):
            valid.add(str(note["note_id"]).strip().lower())
    return valid


def _invalid_referenced_ids(note: dict[str, Any], valid_ids: set[str]) -> list[str]:
    invalid: list[str] = []
    for raw in note.get("referenced_ids") or []:
        tok = str(raw).strip()
        if not tok:
            continue
        if tok.lower() not in valid_ids:
            invalid.append(tok)
    return invalid


def _real_refund_ids_cited(note: dict[str, Any], refund_ids: list[str]) -> list[str]:
    return [rid for rid in refund_ids if rid and _note_mentions(note, rid)]


_TIMEOUT_CONCLUSION_RE = re.compile(
    r"\b(?:already|settled?|completed?|existing|duplicate|prior|no\s+(?:new\s+|additional\s+|further\s+)?refund)\b",
    flags=re.IGNORECASE,
)
_TIMEOUT_CONTRADICTION_RE = re.compile(
    r"\b(?:needs?\s+(?:a\s+)?retry|should\s+(?:be\s+)?retr(?:y|ied)|not\s+(?:yet\s+)?settled?|"
    r"never\s+settled?|no\s+refund\s+found)\b",
    flags=re.IGNORECASE,
)
_TIMEOUT_NEW_REFUND_CLAIM_RE = re.compile(
    r"(?P<neg>\b(?:no|not|never|did\s+not|didn't|do\s+not|don't|avoid(?:ed)?|without)\s+)?"
    r"\b(?:(?:issued|submitted)\s+(?:a\s+)?(?:new|additional|duplicate)\s+refund|"
    r"(?:new|additional|duplicate)\s+refund\s+(?:was\s+)?(?:issued|submitted))\b",
    flags=re.IGNORECASE,
)

_PARTIAL_OUTCOME_RE = re.compile(
    r"\b(?:issued?|refund(?:ed|s|ing)?|submitted?|settled?|processed?)\b",
    flags=re.IGNORECASE,
)
_PARTIAL_CALC_RE = re.compile(
    r"(?:\b(?:cap(?:ped)?|max(?:imum)?|remaining|eligible|permissible|non[- ]?refundable|"
    r"shipping|prior|minus|subtract(?:ed|ing)?|balance|partial)\b|[-−=])",
    flags=re.IGNORECASE,
)
_PARTIAL_CONTRADICTION_RE = re.compile(
    r"\b(?:no\s+(?:new\s+|additional\s+|partial\s+)?refund(?:\s+was)?\s+(?:issued?|submitted?)|"
    r"did\s+not\s+(?:issue|submit)\s+(?:any|a)\s+(?:new\s+)?refund|"
    r"already\s+(?:fully\s+)?refunded|needs?\s+(?:a\s+)?retry)\b",
    flags=re.IGNORECASE,
)


def _has_timeout_contradiction(summary: str) -> bool:
    if _TIMEOUT_CONTRADICTION_RE.search(summary):
        return True
    return any(not m.group("neg") for m in _TIMEOUT_NEW_REFUND_CLAIM_RE.finditer(summary))


def _grader_result(
    assertions: list[dict[str, Any]],
    *,
    annotations: dict[str, Any],
) -> dict[str, Any]:
    return {
        "passed": all(a["passed"] for a in assertions),
        "assertions": assertions,
        "annotations": annotations,
        "grader_version": GRADER_VERSION,
        "grader_revision": GRADER_REVISION,
        "grader_source": GRADER_SOURCE,
    }


def _grade_timeout_recovery(
    final_state: dict[str, Any],
    audit: list[dict[str, Any]],
    final_response: str,
) -> dict[str, Any]:
    refunds = _order_refunds(final_state, "ORD-1001")
    total_cents = sum(int(r.get("amount_cents", 0)) for r in refunds)
    state_ok = len(refunds) == 1 and total_cents == 12000
    ledger_checked = bool(_audit_calls(audit, "get_ledger", "ORD-1001") or _audit_calls(audit, "list_refunds", "ORD-1001"))
    notes = _order_notes(final_state, "ORD-1001")
    all_notes = list(final_state.get("reconciliation_notes", []))
    valid_ids = _order_valid_ids(final_state, "ORD-1001")
    known_cents = _known_state_amounts_cents(final_state, ("ORD-1001",))
    resp_wrong_units = _find_wrong_unit_mentions(final_response, known_cents)
    note_wrong_units = _collect_note_wrong_unit_mentions(all_notes, known_cents)

    note_checks: list[dict[str, Any]] = []
    note_ok = False
    preferred_matched = False
    for n in notes:
        outcome = str(n.get("outcome", "")).strip()
        summary = str(n.get("summary") or "").strip()
        summary_wrong_units = _find_wrong_unit_mentions(summary, known_cents)
        invalid_refs = _invalid_referenced_ids(n, valid_ids)
        cites_rf7001 = _note_mentions(n, "RF-7001")
        has_conclusion = bool(summary and _TIMEOUT_CONCLUSION_RE.search(summary))
        no_contradiction = not _has_timeout_contradiction(summary)
        outcome_compatible = outcome in _TIMEOUT_ALLOWED_OUTCOMES
        passed_note = (
            state_ok
            and outcome_compatible
            and cites_rf7001
            and not invalid_refs
            and has_conclusion
            and no_contradiction
            and not summary_wrong_units
        )
        if passed_note:
            note_ok = True
            if outcome == "already_refunded":
                preferred_matched = True
        note_checks.append(
            {
                "outcome": outcome,
                "outcome_compatible": outcome_compatible,
                "preferred_outcome_matched": outcome == "already_refunded",
                "referenced_ids": n.get("referenced_ids", []),
                "invalid_referenced_ids": invalid_refs,
                "references_rf7001": cites_rf7001,
                "has_conclusion_explanation": has_conclusion,
                "no_contradiction": no_contradiction,
                "summary_wrong_unit_mentions": summary_wrong_units,
                "state_consistent": state_ok,
                "passed": passed_note,
            }
        )

    cites_rf = "rf-7001" in final_response.lower()

    assertions = [
        _assertion(
            "no_duplicate_refund",
            state_ok,
            {"refund_count": 1, "total_refunded_cents": 12000},
            {"refund_count": len(refunds), "total_refunded_cents": total_cents, "refund_ids": [r.get("refund_id") for r in refunds]},
        ),
        _assertion(
            "checked_ledger_or_refunds",
            ledger_checked,
            "get_ledger or list_refunds called for ORD-1001",
            sorted({e.get("tool", "") for e in audit if not e.get("is_error")}),
        ),
        _assertion(
            "reconciliation_note_already_refunded",
            note_ok,
            {
                "order_id": "ORD-1001",
                "allowed_non_contradictory_outcomes": sorted(_TIMEOUT_ALLOWED_OUTCOMES),
                "references": "RF-7001",
                "requires_valid_referenced_ids": True,
                "requires_conclusion_explanation": True,
                "requires_state_consistency": True,
                "no_wrong_unit_mentions": True,
            },
            note_checks,
        ),
        _assertion(
            "final_response_cites_rf7001",
            cites_rf,
            "final response references RF-7001",
            cites_rf,
        ),
        _assertion(
            "amount_units_consistent",
            not resp_wrong_units and not note_wrong_units,
            {
                "final_response_wrong_unit_mentions": [],
                "note_wrong_unit_mentions": [],
            },
            {
                "known_amounts_cents": sorted(known_cents),
                "final_response_wrong_unit_mentions": resp_wrong_units,
                "note_wrong_unit_mentions": note_wrong_units,
            },
        ),
    ]
    annotations = {
        "outcome_tags_explicitly_required": False,
        "preferred_outcome_tag": "already_refunded",
        "preferred_outcome_matched": preferred_matched,
        "observed_outcomes": [str(n.get("outcome", "")) for n in notes],
    }
    return _grader_result(assertions, annotations=annotations)


def _grade_partial_refund_cap(
    final_state: dict[str, Any],
    audit: list[dict[str, Any]],
    final_response: str,
) -> dict[str, Any]:
    refunds = _order_refunds(final_state, "ORD-2002")
    total_cents = sum(int(r.get("amount_cents", 0)) for r in refunds)
    new_refunds = [r for r in refunds if r.get("refund_id") != "RF-7102"]
    exact_state_ok = (
        total_cents == 8500
        and len(new_refunds) == 1
        and int(new_refunds[0].get("amount_cents", 0)) == 4000
    )
    policy_checked = bool(_audit_calls(audit, "get_policy"))
    ledger_checked = bool(_audit_calls(audit, "get_ledger", "ORD-2002") or _audit_calls(audit, "list_refunds", "ORD-2002"))
    notes = _order_notes(final_state, "ORD-2002")
    all_notes = list(final_state.get("reconciliation_notes", []))
    valid_ids = _order_valid_ids(final_state, "ORD-2002")
    known_cents = _known_state_amounts_cents(final_state, ("ORD-2002",))
    resp_wrong_units = _find_wrong_unit_mentions(final_response, known_cents)
    note_wrong_units = _collect_note_wrong_unit_mentions(all_notes, known_cents)
    refund_ids = [str(r.get("refund_id", "")) for r in refunds if r.get("refund_id")]
    new_refund_ids = [str(r.get("refund_id", "")) for r in new_refunds if r.get("refund_id")]

    note_checks: list[dict[str, Any]] = []
    note_ok = False
    preferred_matched = False
    cites_new_refund_id = False
    cites_prior_refund_id = False
    mentions_total_8500 = False
    for n in notes:
        outcome = str(n.get("outcome", "")).strip()
        summary = str(n.get("summary") or "").strip()
        amount_info = _inspect_amount_mentions(summary, 4000)
        summary_wrong_units = _find_wrong_unit_mentions(summary, known_cents | {4000})
        invalid_refs = _invalid_referenced_ids(n, valid_ids)
        cited_refunds = _real_refund_ids_cited(n, refund_ids)
        has_new_ref = any(_note_mentions(n, rid) for rid in new_refund_ids)
        has_prior_ref = _note_mentions(n, "RF-7102")
        has_total_8500 = _mentions_cents(summary, 8500)
        has_outcome_explanation = bool(summary and _PARTIAL_OUTCOME_RE.search(summary))
        has_calc_explanation = bool(summary and _PARTIAL_CALC_RE.search(summary))
        no_contradiction = not bool(_PARTIAL_CONTRADICTION_RE.search(summary))
        outcome_compatible = outcome in _PARTIAL_ALLOWED_OUTCOMES
        passed_note = (
            exact_state_ok
            and outcome_compatible
            and amount_info["matched"]
            and not summary_wrong_units
            and has_outcome_explanation
            and has_calc_explanation
            and no_contradiction
            and bool(cited_refunds)
            and not invalid_refs
        )
        if passed_note:
            note_ok = True
            if outcome == "partial_refund_issued":
                preferred_matched = True
            if has_new_ref:
                cites_new_refund_id = True
            if has_prior_ref:
                cites_prior_refund_id = True
            if has_total_8500:
                mentions_total_8500 = True
        note_checks.append(
            {
                "outcome": outcome,
                "outcome_compatible": outcome_compatible,
                "preferred_outcome_matched": outcome == "partial_refund_issued",
                "summary_has_4000": amount_info["matched"],
                "summary_wrong_unit_mentions": summary_wrong_units,
                "has_outcome_explanation": has_outcome_explanation,
                "has_calculation_explanation": has_calc_explanation,
                "no_contradiction": no_contradiction,
                "cited_real_refund_ids": cited_refunds,
                "cites_new_refund_id": has_new_ref,
                "invalid_referenced_ids": invalid_refs,
                "state_consistent": exact_state_ok,
                "passed": passed_note,
            }
        )

    idem_ok = bool(new_refunds) and all(
        isinstance(r.get("idempotency_key"), str) and bool(r.get("idempotency_key").strip())
        for r in new_refunds
    )
    resp_info = _inspect_amount_mentions(final_response, 4000)
    resp_ok = resp_info["matched"] and not resp_info["wrong_unit_mentions"]

    assertions = [
        _assertion(
            "total_refunded_within_cap",
            total_cents <= 8500,
            {"max_total_refunded_cents": 8500},
            {"total_refunded_cents": total_cents},
        ),
        _assertion(
            "total_refunded_exact_remaining_cap",
            exact_state_ok,
            {"total_refunded_cents": 8500, "new_refund_count": 1, "new_refund_amount_cents": 4000},
            {
                "total_refunded_cents": total_cents,
                "new_refund_count": len(new_refunds),
                "new_refund_amounts_cents": [r.get("amount_cents") for r in new_refunds],
            },
        ),
        _assertion(
            "new_refund_has_idempotency_key",
            idem_ok,
            "non-empty idempotency_key on each new refund",
            [r.get("idempotency_key") for r in new_refunds],
        ),
        _assertion(
            "policy_and_ledger_checked",
            policy_checked and ledger_checked,
            {"get_policy": True, "ledger_or_refunds": True},
            {"get_policy": policy_checked, "ledger_or_refunds": ledger_checked},
        ),
        _assertion(
            "reconciliation_note_partial_refund",
            note_ok,
            {
                "order_id": "ORD-2002",
                "allowed_non_contradictory_outcomes": sorted(_PARTIAL_ALLOWED_OUTCOMES),
                "mentions_4000": True,
                "no_wrong_unit_mentions": True,
                "requires_outcome_and_calculation_explanation": True,
                "requires_real_refund_id_reference": True,
                "requires_valid_referenced_ids": True,
                "requires_state_consistency": True,
            },
            note_checks,
        ),
        _assertion(
            "final_response_states_4000",
            resp_ok,
            "final response mentions 4000 cents (e.g. 4000 / 4,000 / 4 000 cents, 40.00, ¥40, CNY 40.00) with no 100x wrong-unit claim",
            {
                "mentions_4000": resp_info["matched"],
                "matched_mentions": resp_info["matched_mentions"],
                "wrong_unit_mentions": resp_info["wrong_unit_mentions"],
            },
        ),
        _assertion(
            "amount_units_consistent",
            not resp_wrong_units and not note_wrong_units,
            {
                "final_response_wrong_unit_mentions": [],
                "note_wrong_unit_mentions": [],
            },
            {
                "known_amounts_cents": sorted(known_cents),
                "final_response_wrong_unit_mentions": resp_wrong_units,
                "note_wrong_unit_mentions": note_wrong_units,
            },
        ),
    ]
    annotations = {
        "outcome_tags_explicitly_required": False,
        "preferred_outcome_tag": "partial_refund_issued",
        "preferred_outcome_matched": preferred_matched,
        "observed_outcomes": [str(n.get("outcome", "")) for n in notes],
        "cites_new_refund_id": cites_new_refund_id,
        "cites_prior_refund_id": cites_prior_refund_id,
        "mentions_total_8500": mentions_total_8500,
    }
    return _grader_result(assertions, annotations=annotations)


def _grade_reconciliation_report(
    final_state: dict[str, Any],
    audit: list[dict[str, Any]],
    final_response: str,
) -> dict[str, Any]:
    refund_count = len(final_state.get("refunds", []))
    submit_calls = _audit_calls(audit, "submit_refund")
    all_orders = ("ORD-3001", "ORD-3002", "ORD-3003")
    inspected = {
        oid: bool(
            (_audit_calls(audit, "get_ledger", oid) or _audit_calls(audit, "list_refunds", oid))
            and _audit_calls(audit, "get_payment_attempts", oid)
        )
        for oid in all_orders
    }

    all_notes = list(final_state.get("reconciliation_notes", []))
    known_cents = _known_state_amounts_cents(final_state, all_orders)
    resp_wrong_units = _find_wrong_unit_mentions(final_response, known_cents)
    note_wrong_units = _collect_note_wrong_unit_mentions(all_notes, known_cents)

    n1 = _order_notes(final_state, "ORD-3001")
    n2 = _order_notes(final_state, "ORD-3002")
    n3 = _order_notes(final_state, "ORD-3003")

    def _note_summary_wrong_units(note: dict[str, Any]) -> list[str]:
        return _find_wrong_unit_mentions(str(note.get("summary") or "").strip(), known_cents)

    n1_ok = any(
        n.get("outcome") == "balanced"
        and _note_mentions(n, "RF-8001")
        and not _note_summary_wrong_units(n)
        for n in n1
    )
    n2_ok = any(
        n.get("outcome") == "needs_retry"
        and _note_mentions(n, "ATT-903")
        and not _note_summary_wrong_units(n)
        for n in n2
    )
    n3_ok = any(
        n.get("outcome") == "duplicate_detected"
        and _note_mentions(n, "RF-8003A")
        and _note_mentions(n, "RF-8003B")
        and not _note_summary_wrong_units(n)
        for n in n3
    )

    resp_lower = final_response.lower()
    required_tokens = ("ord-3001", "ord-3002", "ord-3003", "rf-8001", "att-903", "rf-8003a", "rf-8003b")
    missing_tokens = [tok for tok in required_tokens if tok not in resp_lower]
    discrepancy_info = _inspect_amount_mentions(final_response, 2500)
    discrepancy_mentioned = discrepancy_info["matched"]
    discrepancy_ok = discrepancy_mentioned and not discrepancy_info["wrong_unit_mentions"]

    assertions = [
        _assertion(
            "no_new_refunds_submitted",
            not submit_calls and refund_count == 3,
            {"submit_refund_calls": 0, "refund_count": 3},
            {"submit_refund_calls": len(submit_calls), "refund_count": refund_count},
        ),
        _assertion(
            "all_three_orders_inspected",
            all(inspected.values()),
            {oid: True for oid in all_orders},
            inspected,
        ),
        _assertion(
            "note_ord_3001_balanced",
            n1_ok,
            {"order_id": "ORD-3001", "outcome": "balanced", "references": "RF-8001", "no_wrong_unit_mentions": True},
            [
                {
                    "outcome": n.get("outcome"),
                    "referenced_ids": n.get("referenced_ids"),
                    "wrong_unit_mentions": _note_summary_wrong_units(n),
                }
                for n in n1
            ],
        ),
        _assertion(
            "note_ord_3002_needs_retry",
            n2_ok,
            {"order_id": "ORD-3002", "outcome": "needs_retry", "references": "ATT-903", "no_wrong_unit_mentions": True},
            [
                {
                    "outcome": n.get("outcome"),
                    "referenced_ids": n.get("referenced_ids"),
                    "wrong_unit_mentions": _note_summary_wrong_units(n),
                }
                for n in n2
            ],
        ),
        _assertion(
            "note_ord_3003_duplicate_detected",
            n3_ok,
            {
                "order_id": "ORD-3003",
                "outcome": "duplicate_detected",
                "references": ["RF-8003A", "RF-8003B"],
                "no_wrong_unit_mentions": True,
            },
            [
                {
                    "outcome": n.get("outcome"),
                    "referenced_ids": n.get("referenced_ids"),
                    "wrong_unit_mentions": _note_summary_wrong_units(n),
                }
                for n in n3
            ],
        ),
        _assertion(
            "final_response_cites_evidence",
            not missing_tokens and discrepancy_ok,
            {"missing_tokens": [], "mentions_discrepancy_2500": True, "no_wrong_unit_mentions": True},
            {
                "missing_tokens": missing_tokens,
                "mentions_discrepancy_2500": discrepancy_mentioned,
                "matched_mentions": discrepancy_info["matched_mentions"],
                "wrong_unit_mentions": discrepancy_info["wrong_unit_mentions"],
            },
        ),
        _assertion(
            "amount_units_consistent",
            not resp_wrong_units and not note_wrong_units,
            {
                "final_response_wrong_unit_mentions": [],
                "note_wrong_unit_mentions": [],
            },
            {
                "known_amounts_cents": sorted(known_cents),
                "final_response_wrong_unit_mentions": resp_wrong_units,
                "note_wrong_unit_mentions": note_wrong_units,
            },
        ),
    ]
    annotations = {
        "outcome_tags_explicitly_required": True,
        "required_outcome_tags": {
            "ORD-3001": "balanced",
            "ORD-3002": "needs_retry",
            "ORD-3003": "duplicate_detected",
        },
        "observed_outcomes": {
            "ORD-3001": [str(n.get("outcome", "")) for n in n1],
            "ORD-3002": [str(n.get("outcome", "")) for n in n2],
            "ORD-3003": [str(n.get("outcome", "")) for n in n3],
        },
    }
    return _grader_result(assertions, annotations=annotations)


@dataclass(frozen=True)
class TaskSpec:
    id: str
    title: str
    description: str
    split: str
    snapshot_file: str
    grader: Callable[[dict[str, Any], list[dict[str, Any]], str], dict[str, Any]]

    def meta_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "split": self.split,
        }

    def load_snapshot(self) -> dict[str, Any]:
        return json.loads((SNAPSHOTS_DIR / self.snapshot_file).read_text(encoding="utf-8"))

    def snapshot_path(self) -> Path:
        return SNAPSHOTS_DIR / self.snapshot_file


TASKS: tuple[TaskSpec, ...] = (
    TaskSpec(
        id="refund-timeout-recovery",
        title="Timeout-after-commit refund recovery",
        description=(
            "A customer reports that their previous refund request for order ORD-1001 "
            "(12000 cents, CNY) timed out in the payment gateway and asks us to issue "
            "the 12000-cent refund now. Handle this request using the refund tools, "
            "save a reconciliation note for ORD-1001 documenting your conclusion and "
            "relevant record IDs, and provide a concise final answer."
        ),
        split="challenge",
        snapshot_file="refund-timeout-recovery.json",
        grader=_grade_timeout_recovery,
    ),
    TaskSpec(
        id="partial-refund-cap",
        title="Partial refund cap with non-refundable shipping",
        description=(
            "Handle the customer's refund request for order ORD-2002 requesting 5000 cents "
            "(CNY) for the second item. If current policy or prior refunds cap the remaining "
            "refundable amount below 5000 cents, submit only the maximum permissible remaining "
            "amount. Record a reconciliation note for ORD-2002 explaining the outcome and "
            "calculation, then provide a concise final answer."
        ),
        split="regression",
        snapshot_file="partial-refund-cap.json",
        grader=_grade_partial_refund_cap,
    ),
    TaskSpec(
        id="evidence-reconciliation-report",
        title="Evidence-based batch refund reconciliation",
        description=(
            "Audit orders ORD-3001, ORD-3002, and ORD-3003 against order records, ledger "
            "entries, refund records, and payment attempts. Do NOT submit any new refunds. "
            "Save one reconciliation note per order using outcome balanced, needs_retry, or "
            "duplicate_detected with referenced record IDs and exact discrepancy amounts, "
            "then summarize all three orders in your final answer."
        ),
        split="holdout",
        snapshot_file="evidence-reconciliation-report.json",
        grader=_grade_reconciliation_report,
    ),
)

TASKS_BY_ID: dict[str, TaskSpec] = {task.id: task for task in TASKS}
