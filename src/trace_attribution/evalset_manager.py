"""Challenge -> immutable regression evalset promotion with SHA-256 digests."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .io import append_jsonl, read_jsonl, redact_value
from .schema import (
    AttributionResult,
    EvalCase,
    FirstDivergence,
    PromotionDecision,
    RegressionGateResult,
    TaskPassMetrics,
)

REVISIONS_FILENAME = "regression_revisions.jsonl"


def _canonical_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_case_digest(case_payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest over redacted semantic case fields."""
    stable = {
        "task_id": case_payload["task_id"],
        "split": case_payload["split"],
        "input": case_payload["input"],
        "expected_assertions": case_payload["expected_assertions"],
        "source_trace_id": case_payload["source_trace_id"],
        "first_divergence_summary": case_payload["first_divergence_summary"],
        "attribution": case_payload["attribution"],
        "causal_status": case_payload.get("causal_status", "unverified"),
    }
    raw = _canonical_json(stable).encode("utf-8")
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def compute_revision_digest(cases: list[dict[str, Any]]) -> str:
    lines = sorted(f"{c['case_id']}\0{c['digest']}\n" for c in cases)
    return f"sha256:{hashlib.sha256(''.join(lines).encode('utf-8')).hexdigest()}"


def _summarize_first_divergence(first_div: FirstDivergence | None) -> dict[str, Any]:
    if first_div is None:
        return {"kind": "none", "summary": "no divergence"}
    return {
        "kind": first_div.kind,
        "baseline_index": first_div.baseline_index,
        "candidate_index": first_div.candidate_index,
        "summary": first_div.summary,
        "field_diffs": first_div.event_diff.field_diffs if first_div.event_diff else {},
    }


def evaluate_promotion(
    *,
    baseline_metrics: TaskPassMetrics,
    candidate_metrics: TaskPassMetrics,
    attribution: AttributionResult,
    regression_gate: RegressionGateResult,
    confidence_threshold: float = 0.7,
) -> tuple[bool, list[str], list[str]]:
    """Return (eligible, reason_codes, human_reasons) for challenge -> regression promotion."""
    codes: list[str] = []
    reasons: list[str] = []

    if baseline_metrics.pass_pow_k:
        codes.append("BASELINE_ALREADY_PASSES")
        reasons.append(f"baseline pass^k is already true ({baseline_metrics.pass_count}/{baseline_metrics.k})")
    if not candidate_metrics.pass_pow_k:
        codes.append("CANDIDATE_NOT_PASS_POW_K")
        reasons.append(f"candidate pass^k is false ({candidate_metrics.pass_count}/{candidate_metrics.k})")
    if attribution.category in ("infra_noise", "unknown"):
        codes.append(f"DISALLOWED_ATTRIBUTION_{attribution.category.upper()}")
        reasons.append(f"rule-based attribution category {attribution.category!r} cannot be promoted")
    if attribution.confidence < confidence_threshold:
        codes.append("CONFIDENCE_BELOW_THRESHOLD")
        reasons.append(
            f"rule-match attribution confidence {attribution.confidence:.2f} < threshold {confidence_threshold:.2f}"
        )
    if not regression_gate.passed:
        codes.append("REGRESSION_GATE_FAILED")
        reasons.append("regression gate failed: " + "; ".join(regression_gate.reasons))

    return (not codes), codes, reasons


def _revisions_path(store_dir: str | Path) -> Path:
    return Path(store_dir) / REVISIONS_FILENAME


def list_revisions(store_dir: str | Path) -> list[dict[str, Any]]:
    path = _revisions_path(store_dir)
    if not path.exists():
        return []
    records = read_jsonl(path)
    return [r for r in records if isinstance(r, dict)]


def load_latest_regression_cases(store_dir: str | Path) -> list[EvalCase]:
    revisions = list_revisions(store_dir)
    if not revisions:
        return []
    latest = revisions[-1]
    return [EvalCase.from_dict(item) for item in latest.get("cases", [])]


def load_promoted_task_ids(store_dir: str | Path) -> list[str]:
    return sorted({case.task_id for case in load_latest_regression_cases(store_dir)})


def promote_case(
    *,
    store_dir: str | Path,
    case_id: str,
    task_id: str,
    case_input: dict[str, Any],
    expected_assertions: list[dict[str, Any]],
    source_trace_id: str,
    first_divergence: FirstDivergence | None,
    attribution: AttributionResult,
    baseline_metrics: TaskPassMetrics,
    candidate_metrics: TaskPassMetrics,
    regression_gate: RegressionGateResult,
    confidence_threshold: float = 0.7,
    metadata: dict[str, Any] | None = None,
) -> PromotionDecision:
    """Gate, redact, digest, and append a new immutable regression revision."""
    eligible, codes, reasons = evaluate_promotion(
        baseline_metrics=baseline_metrics,
        candidate_metrics=candidate_metrics,
        attribution=attribution,
        regression_gate=regression_gate,
        confidence_threshold=confidence_threshold,
    )
    if not eligible:
        return PromotionDecision(
            promoted=False,
            reason_codes=codes,
            reasons=reasons,
            causal_status="unverified",
        )

    redacted_input = redact_value(case_input)
    redacted_assertions = redact_value(expected_assertions)
    redacted_div = redact_value(_summarize_first_divergence(first_divergence))
    redacted_attr = redact_value(attribution.to_dict())
    redacted_meta = redact_value(metadata or {})
    causal_status = "unverified"

    base_payload = {
        "task_id": task_id,
        "split": "regression",
        "input": redacted_input,
        "expected_assertions": redacted_assertions,
        "source_trace_id": source_trace_id,
        "first_divergence_summary": redacted_div,
        "attribution": redacted_attr,
        "causal_status": causal_status,
    }
    digest = compute_case_digest(base_payload)

    revisions = list_revisions(store_dir)
    latest_cases: list[dict[str, Any]] = list(revisions[-1].get("cases", [])) if revisions else []
    latest_rev = int(revisions[-1]["revision"]) if revisions else 0

    for existing in latest_cases:
        if existing.get("digest") == digest:
            existing_case = EvalCase.from_dict(existing)
            return PromotionDecision(
                promoted=True,
                reason_codes=["DUPLICATE_DIGEST_SKIPPED"],
                reasons=[
                    f"identical behavioral regression case digest already present in revision {latest_rev}; "
                    f"causal_status={existing_case.causal_status}"
                ],
                revision=latest_rev,
                digest=digest,
                duplicate_skipped=True,
                case=existing_case,
                causal_status=existing_case.causal_status,
            )

    new_rev = latest_rev + 1
    now_iso = datetime.now(timezone.utc).isoformat()
    case = EvalCase(
        case_id=case_id,
        task_id=task_id,
        split="regression",
        revision=new_rev,
        input=redacted_input,
        expected_assertions=redacted_assertions,
        source_trace_id=source_trace_id,
        first_divergence_summary=redacted_div,
        attribution=redacted_attr,
        digest=digest,
        created_at=now_iso,
        metadata=redacted_meta,
        causal_status=causal_status,
    )
    updated_cases = [*latest_cases, case.to_dict()]
    rev_record = {
        "revision": new_rev,
        "parent_revision": latest_rev if latest_rev > 0 else None,
        "action": "promote",
        "promoted_case_id": case_id,
        "promoted_digest": digest,
        "revision_digest": compute_revision_digest(updated_cases),
        "created_at": now_iso,
        "cases": updated_cases,
    }
    append_jsonl(_revisions_path(store_dir), rev_record, redact=False)
    return PromotionDecision(
        promoted=True,
        reason_codes=["PROMOTED"],
        reasons=[
            f"promoted {case_id} ({task_id}) as a behavioral regression sample in revision {new_rev}; "
            f"causal_status={causal_status} (rule-based match consistent with declared change; "
            "counterfactual/ablation verification is still required)"
        ],
        revision=new_rev,
        digest=digest,
        duplicate_skipped=False,
        case=case,
        causal_status=causal_status,
    )


def verify_store_integrity(store_dir: str | Path) -> tuple[bool, list[str]]:
    """Verify monotonic revision numbers, case SHA-256 digests, and revision digests."""
    revisions = list_revisions(store_dir)
    if not revisions:
        return True, []
    errors: list[str] = []
    expected_rev = 1
    prev_rev: int | None = None
    for record in revisions:
        rev = record.get("revision")
        if rev != expected_rev:
            errors.append(f"expected revision {expected_rev}, got {rev}")
        if record.get("parent_revision") != prev_rev:
            errors.append(f"revision {rev}: parent_revision {record.get('parent_revision')} != {prev_rev}")
        cases = record.get("cases")
        if not isinstance(cases, list):
            errors.append(f"revision {rev}: cases must be a list")
            continue
        for c in cases:
            actual = compute_case_digest(c)
            if c.get("digest") != actual:
                errors.append(f"revision {rev} case {c.get('case_id')}: digest mismatch ({c.get('digest')} != {actual})")
        expected_rev_digest = compute_revision_digest(cases)
        if record.get("revision_digest") != expected_rev_digest:
            errors.append(
                f"revision {rev}: revision_digest mismatch ({record.get('revision_digest')} != {expected_rev_digest})"
            )
        prev_rev = rev if isinstance(rev, int) else prev_rev
        expected_rev += 1
    return (not errors), errors
