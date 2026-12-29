"""Rule-based attribution from TraceDiff and ChangeManifest (observational evidence)."""

from __future__ import annotations

import json
import re
from typing import Any

from .schema import (
    AttributionResult,
    ChangeManifest,
    EventDiff,
    TraceDiff,
)

# Structured infrastructure / transient failure codes win over text heuristics.
_INFRA_CODES: tuple[str, ...] = (
    "TIMEOUT",
    "DEADLINE_EXCEEDED",
    "RATE_LIMIT",
    "RATE_LIMITED",
    "TOO_MANY_REQUESTS",
    "PERMISSION_DENIED",
    "ACCESS_DENIED",
    "CONNECTOR_DENIED",
    "UNAUTHORIZED",
    "FORBIDDEN",
    "CONNECTION_REFUSED",
    "CONNECTION_RESET",
    "ECONNREFUSED",
    "ECONNRESET",
    "NETWORK_ERROR",
    "SERVICE_UNAVAILABLE",
    "NOT_CONNECTED",
    "EXPIRED_TOKEN",
    "INVALID_GRANT",
    "HTTP_429",
    "HTTP_502",
    "HTTP_503",
    "HTTP_504",
)
_INFRA_HTTP_STATUSES: frozenset[int] = frozenset({401, 403, 429, 502, 503, 504})
_INFRA_OUTCOMES: frozenset[str] = frozenset({"timeout", "rate_limited", "permission_denied", "disconnected"})
_INFRA_TEXT_RE = re.compile(
    r"(?i)("
    r"timed out|deadline exceeded|timeout expired|i/o timeout|(?:request|gateway|read|connect|connection) time-?out|"
    r"rate[- ]limit|too many requests|\b429\b|"
    r"permission denied|access denied|accessdenied|unauthorized|forbidden|insufficient (?:permission|privilege|scope)|not authorized|"
    r"connection refused|connection reset|network is unreachable|econnrefused|econnreset|broken pipe|disconnected|"
    r"not connected|expired token|token (?:has |is )?expired|invalid_grant|service unavailable|bad gateway|gateway timeout"
    r")"
)
_ENV_TEXT_RE = re.compile(
    r"(?i)(command not found|executable file not found|module not found|modulenotfounderror|"
    r"image mismatch|runtime version|sandbox image|missing env|env var|wrong python|node version)"
)

_CONTEXT_HINTS = (
    "context",
    "compaction",
    "compact",
    "reassembl",
    "history",
    "retrieval",
    "rag",
    "summary",
    "truncat",
    "memory",
    "episodic",
    "semantic_memory",
    "procedural_memory",
    "experience_store",
    "memory_store",
)
_SKILL_HINTS = ("skill", "load_skill", "playbook", "skill_assembly", "loaded_skill_ids")
_ROUTING_HINTS = (
    "tool_routing",
    "tool_assembly",
    "tool_search",
    "router",
    "route",
    "select_tool",
    "loaded_tool_names",
    "available_tools",
    "selected_tool",
    "tool_catalog",
)
_PROMPT_HINTS = ("prompt", "system_prompt", "instruction", "system_message", "model_request", "agent.message")
_ACTION_HINTS = ("action", "tool_use", "tool_call", "tool_result", "mcp_tool", "custom_tool", "workflow", "idempotency")
_ENV_HINTS = ("environment", "env", "sandbox", "runtime", "image", "python_version", "node_version", "os")


def _extract_error_signals(event: dict[str, Any] | None) -> tuple[bool, str]:
    """Return (is_structured, matched_reason) if an event indicates infra_noise."""
    if not event:
        return False, ""
    outcome = str(event.get("outcome", "")).lower()
    if outcome in _INFRA_OUTCOMES:
        return True, f"event outcome={outcome}"
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return False, ""
    for code_key in ("error_code", "code", "reason_code"):
        raw = payload.get(code_key)
        if isinstance(raw, str) and raw.upper() in _INFRA_CODES:
            return True, f"structured {code_key}={raw}"
    status = payload.get("status_code", payload.get("http_status"))
    if isinstance(status, int) and status in _INFRA_HTTP_STATUSES:
        return True, f"http status={status}"
    # Only scan free text when the event actually represents a failure or carries error fields.
    text_parts: list[str] = []
    if outcome in ("error", "fail", "failed"):
        text_parts.append(json.dumps(payload, ensure_ascii=False))
    else:
        for err_key in ("error", "err", "exception", "stderr", "detail", "message"):
            if err_key in payload and payload[err_key] and (err_key != "message" or outcome != "ok"):
                text_parts.append(str(payload[err_key]))
    if text_parts:
        match = _INFRA_TEXT_RE.search(" ".join(text_parts))
        if match:
            return False, f"error text matched {match.group(0)!r}"
    return False, ""


def _check_infra_noise(diff: TraceDiff) -> tuple[bool, float, str, list[str]]:
    """Prioritize permission, timeout, disconnect, and rate-limit failures as infra_noise."""
    evidence: list[str] = []
    first = diff.first_divergence
    if first and first.event_diff:
        ed = first.event_diff
        for label, ev, ev_id in (
            ("baseline", ed.baseline_event, ed.baseline_event_id),
            ("candidate", ed.candidate_event, ed.candidate_event_id),
        ):
            structured, reason = _extract_error_signals(ev)
            if reason:
                if ev_id:
                    evidence.append(ev_id)
                return True, (0.90 if structured else 0.80), f"{label} first divergence {reason}", evidence

    # Check other diff events in case the first failure is immediately after a trigger event.
    for ed in diff.all_diffs[1:]:
        for label, ev, ev_id in (
            ("baseline", ed.baseline_event, ed.baseline_event_id),
            ("candidate", ed.candidate_event, ed.candidate_event_id),
        ):
            structured, reason = _extract_error_signals(ev)
            if reason:
                if ev_id:
                    evidence.append(ev_id)
                return True, (0.85 if structured else 0.75), f"{label} diff event {reason}", evidence

    # Check trace-level error strings.
    for label, err_text in (("baseline", diff.baseline_error), ("candidate", diff.candidate_error)):
        if err_text:
            match = _INFRA_TEXT_RE.search(err_text)
            if match:
                return True, 0.78, f"{label} trace error matched {match.group(0)!r}", _collect_evidence(diff)

    return False, 0.0, "", []


def _collect_evidence(diff: TraceDiff) -> list[str]:
    ids: list[str] = []
    first = diff.first_divergence
    if first and first.event_diff:
        if first.event_diff.baseline_event_id:
            ids.append(first.event_diff.baseline_event_id)
        if first.event_diff.candidate_event_id and first.event_diff.candidate_event_id not in ids:
            ids.append(first.event_diff.candidate_event_id)
    if not ids:
        for ed in diff.all_diffs[:3]:
            for ev_id in (ed.baseline_event_id, ed.candidate_event_id):
                if ev_id and ev_id not in ids:
                    ids.append(ev_id)
    return ids


def _contains_any(text: str, hints: tuple[str, ...]) -> bool:
    lower = text.lower()
    return any(hint in lower for hint in hints)


def _signal_scores(diff: TraceDiff) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Extract category-specific signal scores before shared ranking in attribute_divergence."""
    scores: dict[str, float] = {}
    notes: dict[str, list[str]] = {}

    def _add(cat: str, pts: float, note: str) -> None:
        scores[cat] = scores.get(cat, 0.0) + pts
        notes.setdefault(cat, []).append(note)

    first = diff.first_divergence
    if not first:
        return scores, notes

    ed: EventDiff | None = first.event_diff
    events = [ev for ev in (ed.baseline_event if ed else None, ed.candidate_event if ed else None) if ev]
    sources_types = " ".join(f"{ev.get('source', '')} {ev.get('type', '')}" for ev in events)
    payload_keys = " ".join(ed.field_diffs.keys()) if ed else ""
    if ed and not payload_keys:
        # Added/removed event: inspect keys of the present payload directly.
        for ev in events:
            payload = ev.get("payload")
            if isinstance(payload, dict):
                payload_keys += " " + " ".join(str(k) for k in payload.keys())
    combined = f"{sources_types} {payload_keys}"

    if _contains_any(combined, _CONTEXT_HINTS):
        _add("context", 3.0, f"divergence matches context signal ({sources_types.strip() or payload_keys.strip()})")
    if _contains_any(combined, _SKILL_HINTS):
        _add("skill", 3.0, f"divergence matches skill signal ({sources_types.strip() or payload_keys.strip()})")
    if _contains_any(combined, _ROUTING_HINTS):
        _add("tool_routing", 3.0, f"divergence matches tool_routing signal ({sources_types.strip() or payload_keys.strip()})")
    if _contains_any(sources_types, _ENV_HINTS) or diff.environment_diffs:
        env_reason = "environment_config differs" if diff.environment_diffs else f"source/type={sources_types.strip()}"
        _add("environment", 2.8, f"divergence matches environment signal ({env_reason})")
    # Check env-style failure text on non-infra failures.
    for ev in events:
        if str(ev.get("outcome", "")).lower() in ("error", "fail", "failed"):
            match = _ENV_TEXT_RE.search(json.dumps(ev.get("payload", {}), ensure_ascii=False))
            if match:
                _add("environment", 2.5, f"environment failure text matched {match.group(0)!r}")

    # Distinguish tool_routing (tool choice/set changed) vs action (tool arguments / added check step).
    if ed and ed.kind == "changed":
        b_tool = (ed.baseline_event or {}).get("payload", {}).get("tool") or (ed.baseline_event or {}).get("payload", {}).get("name")
        c_tool = (ed.candidate_event or {}).get("payload", {}).get("tool") or (ed.candidate_event or {}).get("payload", {}).get("name")
        if b_tool and c_tool and b_tool != c_tool:
            _add("tool_routing", 2.6, f"selected tool changed from {b_tool!r} to {c_tool!r}")
        elif any(k.startswith("payload.args") or k.startswith("payload.arguments") or k.startswith("payload.input") or "idempotency" in k for k in ed.field_diffs):
            _add("action", 3.0, f"tool call arguments changed: {', '.join(sorted(ed.field_diffs.keys()))}")
    if ed and "parent_index" in ed.field_diffs:
        pdiff = ed.field_diffs["parent_index"]
        _add(
            "action",
            2.4,
            f"execution parent/child structure changed (parent_index {pdiff.get('before')!r} -> {pdiff.get('after')!r})",
        )
    if _contains_any(combined, _ACTION_HINTS):
        _add("action", 2.4, f"divergence matches action/tool execution signal ({sources_types.strip()})")
    if _contains_any(sources_types, _PROMPT_HINTS):
        _add("prompt", 2.6, f"divergence matches prompt/message signal ({sources_types.strip()})")

    # If the event sequence was identical and only final_state changed, surface weak evidence only.
    if first.kind == "final_state" and not scores:
        _add("action", 0.5, "only final_state differs; event sequence is unchanged")

    return scores, notes


def _manifest_overlap(manifest: ChangeManifest, diff: TraceDiff) -> dict[str, int]:
    """Count token overlaps between manifest item targets/summaries and first divergence."""
    first = diff.first_divergence
    if not first:
        return {}
    blob_parts = [first.summary]
    if first.event_diff:
        blob_parts.append(json.dumps(first.event_diff.baseline_event or {}, ensure_ascii=False))
        blob_parts.append(json.dumps(first.event_diff.candidate_event or {}, ensure_ascii=False))
    blob = " ".join(blob_parts).lower()
    overlap: dict[str, int] = {}
    for item in manifest.items:
        tokens = [t for t in re.split(r"[^a-zA-Z0-9_]+", f"{item.target} {item.summary}".lower()) if len(t) >= 3]
        hits = sum(1 for tok in set(tokens) if tok in blob)
        if hits:
            overlap[item.category] = overlap.get(item.category, 0) + hits
    return overlap


def attribute_divergence(
    diff: TraceDiff,
    manifest: ChangeManifest | None = None,
) -> AttributionResult:
    """Attribute the first divergence via rule-based matching against ChangeManifest evidence.

    confidence reflects rule-match strength, not causal probability. Without explicit
    counterfactual or ablation experiment results, counterfactual_required stays True.
    """
    evidence_ids = _collect_evidence(diff)

    # 1. Always classify permission, timeout, disconnect, and rate-limit errors first.
    is_infra, infra_conf, infra_reason, infra_evidence = _check_infra_noise(diff)
    if is_infra:
        return AttributionResult(
            category="infra_noise",
            confidence=round(infra_conf, 2),
            evidence_event_ids=infra_evidence or evidence_ids,
            counterfactual_required=True,
            reasons=[f"infra_noise rule matched before change attribution: {infra_reason}"],
            candidate_categories=["infra_noise"],
        )

    if diff.identical or diff.first_divergence is None:
        return AttributionResult(
            category="unknown",
            confidence=0.0,
            evidence_event_ids=[],
            counterfactual_required=True,
            reasons=["no divergence found between baseline and candidate traces"],
            candidate_categories=[],
        )

    sig_scores, sig_notes = _signal_scores(diff)
    manifest_cats = manifest.changed_categories() if manifest else []
    overlaps = _manifest_overlap(manifest, diff) if manifest else {}

    all_cats = sorted(set(sig_scores.keys()) | set(manifest_cats))
    if not all_cats:
        return AttributionResult(
            category="unknown",
            confidence=0.2,
            evidence_event_ids=evidence_ids,
            counterfactual_required=True,
            reasons=["first divergence did not match any attribution rule and ChangeManifest is empty"],
            candidate_categories=[],
        )

    combined_scores: dict[str, float] = {}
    for cat in all_cats:
        score = sig_scores.get(cat, 0.0)
        if cat in manifest_cats:
            score += 2.2
        score += min(overlaps.get(cat, 0), 3) * 0.45
        combined_scores[cat] = score

    ranked = sorted(combined_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    winner, winner_score = ranked[0]
    runner_up_score = ranked[1][1] if len(ranked) > 1 else 0.0

    in_manifest = winner in manifest_cats
    has_signal = winner in sig_scores
    reasons: list[str] = []
    if has_signal:
        reasons.extend(sig_notes[winner])
    if in_manifest:
        targets = ", ".join(item.target for item in manifest.items_for(winner)) if manifest else ""
        reasons.append(f"ChangeManifest declares {winner} change(s): {targets}")
    if overlaps.get(winner):
        reasons.append(f"ChangeManifest tokens overlapped with first divergence ({overlaps[winner]} hit(s))")

    # Require both a signal or a clear manifest-only explanation (e.g., prompt change).
    if not has_signal and not (in_manifest and winner == "prompt" and len(manifest_cats) == 1):
        if in_manifest and len(manifest_cats) == 1:
            # Single declared manifest change without a specialized event signal -> moderate confidence.
            confidence = 0.62
            counterfactual = True
            reasons.append("only ChangeManifest supports this category; no specialized divergence signal matched")
        else:
            return AttributionResult(
                category="unknown",
                confidence=0.25,
                evidence_event_ids=evidence_ids,
                counterfactual_required=True,
                reasons=["divergence signals are ambiguous and ChangeManifest did not uniquely explain the shift"],
                candidate_categories=[cat for cat, _ in ranked],
            )
    else:
        if has_signal and in_manifest and len(manifest_cats) == 1:
            confidence = 0.90
            counterfactual = True
            reasons.append(
                "single ChangeManifest category matches the first divergence under rule-based matching; "
                "observational trace evidence alone cannot establish causation, so counterfactual/ablation verification is required"
            )
        elif has_signal and in_manifest:
            margin = winner_score - runner_up_score
            confidence = 0.78 if margin >= 1.5 else 0.68
            counterfactual = True
            reasons.append(
                f"multiple categories changed in ChangeManifest ({', '.join(manifest_cats)}); "
                "ablation/counterfactual rerun is recommended"
            )
        elif has_signal and not in_manifest:
            confidence = 0.60
            counterfactual = True
            reasons.append("divergence signal matched, but ChangeManifest did not declare this category")
        else:
            # Manifest-only prompt change.
            confidence = 0.65
            counterfactual = True
            reasons.append("prompt change declared in ChangeManifest with no tool/skill/context divergence")

    # Guard against near-ties among distinct categories.
    if runner_up_score > 0 and (winner_score - runner_up_score) < 0.5 and len(all_cats) > 1:
        confidence = min(confidence, 0.55)
        counterfactual = True
        reasons.append(f"close score tie with {ranked[1][0]!r} ({winner_score:.2f} vs {runner_up_score:.2f})")

    return AttributionResult(
        category=winner,
        confidence=round(confidence, 2),
        evidence_event_ids=evidence_ids,
        counterfactual_required=counterfactual,
        reasons=reasons,
        candidate_categories=[cat for cat, _ in ranked],
    )
