"""Trace normalization, sequence alignment, and first-divergence detection."""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable
from typing import Any

from .schema import Event, EventDiff, FirstDivergence, Trace, TraceDiff

DEFAULT_VOLATILE_KEYS: frozenset[str] = frozenset(
    {
        "timestamp",
        "ts",
        "created_at",
        "updated_at",
        "started_at",
        "ended_at",
        "processed_at",
        "end_time",
        "completion_start_time",
        "session_id",
        "event_id",
        "parent_event_id",
        "trace_id",
        "run_id",
        "request_id",
        "span_id",
        "duration_ms",
        "latency_ms",
        "elapsed_ms",
        "t",
    }
)

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_INLINE_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_ISO_TS_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?$"
)
_SESSION_TOKEN_RE = re.compile(r"\b(?:sess|session|evt|event|tr|trace|run)_[A-Za-z0-9]{6,}\b")


def normalize_string(value: str, *, normalize_uuids: bool = True) -> str:
    if _ISO_TS_RE.match(value):
        return "<TIMESTAMP>"
    if normalize_uuids and _UUID_RE.match(value):
        return "<UUID>"
    out = _INLINE_UUID_RE.sub("<UUID>", value) if normalize_uuids else value
    return _SESSION_TOKEN_RE.sub("<ID>", out)


_SEMANTIC_VALUE_KEYS: frozenset[str] = frozenset(
    {
        "idempotency_key",
        "task_id",
        "case_id",
    }
)


def _resolve_semantic_keys(extra_semantic_keys: Iterable[str] | None = None) -> frozenset[str]:
    if not extra_semantic_keys:
        return _SEMANTIC_VALUE_KEYS
    extra = {str(k).strip().lower() for k in extra_semantic_keys if str(k).strip()}
    return _SEMANTIC_VALUE_KEYS | extra if extra else _SEMANTIC_VALUE_KEYS


def normalize_value(
    value: Any,
    *,
    volatile_keys: frozenset[str] = DEFAULT_VOLATILE_KEYS,
    normalize_uuids: bool = True,
    extra_semantic_keys: Iterable[str] | None = None,
    _semantic_keys: frozenset[str] | None = None,
    _key_name: str = "",
) -> Any:
    """Recursively drop volatile metadata keys and normalize UUID/timestamp literals."""
    active_semantic = (
        _semantic_keys if _semantic_keys is not None else _resolve_semantic_keys(extra_semantic_keys)
    )
    if isinstance(value, str):
        if _key_name in active_semantic:
            return value
        return normalize_string(value, normalize_uuids=normalize_uuids)
    if isinstance(value, list):
        return [
            normalize_value(
                item,
                volatile_keys=volatile_keys,
                normalize_uuids=normalize_uuids,
                _semantic_keys=active_semantic,
                _key_name=_key_name,
            )
            for item in value
        ]
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key in sorted(value.keys()):
            key_str = str(key)
            if key_str.lower() in volatile_keys:
                continue
            result[key_str] = normalize_value(
                value[key],
                volatile_keys=volatile_keys,
                normalize_uuids=normalize_uuids,
                _semantic_keys=active_semantic,
                _key_name=key_str.lower(),
            )
        return result
    return value


_PROMPT_ANCHOR_PROVENANCE = "configured_dsh_persona_prefix"
_PROMPT_ANCHOR_BOOKKEEPING_KEYS: frozenset[str] = frozenset({"agent_version", "version_key"})
_TOOL_EVENT_TYPES: frozenset[str] = frozenset({"tool.call", "tool.result"})
_TOOL_LINK_KEYS: frozenset[str] = frozenset({"call_id", "tool_call_id", "callId", "toolCallId"})
_TOOL_CALL_ITEM_ID_KEYS: frozenset[str] = frozenset({"id"} | _TOOL_LINK_KEYS)


def _strip_structural_payload_metadata(event: Event) -> dict[str, Any]:
    """Return payload view omitting known bookkeeping/transport-linkage keys only."""
    payload = event.payload
    if not isinstance(payload, dict):
        return payload
    drop_keys: set[str] = set()
    if (
        event.type == "prompt.system"
        and payload.get("provenance") == _PROMPT_ANCHOR_PROVENANCE
    ):
        drop_keys.update(_PROMPT_ANCHOR_BOOKKEEPING_KEYS)
    if event.type.lower() in _TOOL_EVENT_TYPES:
        drop_keys.update(_TOOL_LINK_KEYS)

    tool_calls = payload.get("tool_calls")
    scrub_tool_calls = isinstance(tool_calls, list) and any(
        isinstance(item, dict) and any(k in item for k in _TOOL_CALL_ITEM_ID_KEYS)
        for item in tool_calls
    )
    if not drop_keys and not scrub_tool_calls:
        return payload

    cleaned = {k: v for k, v in payload.items() if k not in drop_keys}
    if scrub_tool_calls:
        cleaned["tool_calls"] = [
            {k: v for k, v in item.items() if k not in _TOOL_CALL_ITEM_ID_KEYS}
            if isinstance(item, dict)
            else item
            for item in tool_calls
        ]
    return cleaned


def normalize_event(
    event: Event,
    *,
    volatile_keys: frozenset[str] = DEFAULT_VOLATILE_KEYS,
    normalize_uuids: bool = True,
    extra_semantic_keys: Iterable[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": event.type,
        "source": event.source,
        "outcome": normalize_string(event.outcome, normalize_uuids=normalize_uuids),
        "payload": normalize_value(
            _strip_structural_payload_metadata(event),
            volatile_keys=volatile_keys,
            normalize_uuids=normalize_uuids,
            extra_semantic_keys=extra_semantic_keys,
        ),
    }


def diff_mappings(before: dict[str, Any], after: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return key-level differences between two normalized dicts."""
    diffs: dict[str, dict[str, Any]] = {}
    for key in sorted(set(before.keys()) | set(after.keys())):
        in_before = key in before
        in_after = key in after
        if in_before and not in_after:
            diffs[key] = {"change": "removed", "before": before[key], "after": None}
        elif not in_before and in_after:
            diffs[key] = {"change": "added", "before": None, "after": after[key]}
        elif before[key] != after[key]:
            diffs[key] = {"change": "changed", "before": before[key], "after": after[key]}
    return diffs


def _parent_index_refs(events: list[Event]) -> list[int | str | None]:
    """Map each event's parent_event_id to its trace-local sorted event index."""
    index_by_id = {ev.event_id: idx for idx, ev in enumerate(events)}
    refs: list[int | str | None] = []
    for ev in events:
        if ev.parent_event_id is None:
            refs.append(None)
        else:
            refs.append(index_by_id.get(ev.parent_event_id, "<external>"))
    return refs


def _event_field_diffs(
    base_norm: dict[str, Any],
    cand_norm: dict[str, Any],
    *,
    base_parent_ref: int | str | None = None,
    cand_parent_ref: int | str | None = None,
    parents_match: bool | None = None,
) -> dict[str, dict[str, Any]]:
    diffs: dict[str, dict[str, Any]] = {}
    for field_name in ("type", "source", "outcome"):
        if base_norm[field_name] != cand_norm[field_name]:
            diffs[field_name] = {
                "change": "changed",
                "before": base_norm[field_name],
                "after": cand_norm[field_name],
            }
    parent_differs = (
        (not parents_match)
        if parents_match is not None
        else (base_parent_ref != cand_parent_ref)
    )
    if parent_differs:
        diffs["parent_index"] = {
            "change": "changed",
            "before": base_parent_ref,
            "after": cand_parent_ref,
        }
    payload_diffs = diff_mappings(base_norm["payload"], cand_norm["payload"])
    for key, val in payload_diffs.items():
        diffs[f"payload.{key}"] = val
    return diffs


def _extract_call_id(payload: dict[str, Any]) -> str | None:
    for key in ("call_id", "tool_call_id", "callId", "toolCallId"):
        val = payload.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def _direct_tool_name(event: Event) -> str | None:
    if not isinstance(event.payload, dict):
        return None
    tool = event.payload.get("tool")
    if isinstance(tool, str) and tool:
        return tool
    if event.type.lower() in _TOOL_EVENT_TYPES:
        name = event.payload.get("name")
        if isinstance(name, str) and name:
            return name
    return None


def _resolve_tool_names(events: list[Event]) -> list[str | None]:
    """Resolve tool identity for calls and derive missing tool.result names via parent/call_id."""
    resolved: list[str | None] = [_direct_tool_name(ev) for ev in events]
    tool_by_event_id: dict[str, str] = {}
    tool_by_call_id: dict[str, str | None] = {}
    for ev, tool_name in zip(events, resolved):
        if tool_name is None:
            continue
        tool_by_event_id[ev.event_id] = tool_name
        if ev.type.lower() == "tool.call":
            call_id = _extract_call_id(ev.payload)
            if call_id:
                if call_id not in tool_by_call_id:
                    tool_by_call_id[call_id] = tool_name
                elif tool_by_call_id[call_id] != tool_name:
                    # Ambiguous call_id reused across distinct tools.
                    tool_by_call_id[call_id] = None
    for idx, ev in enumerate(events):
        if resolved[idx] is not None or ev.type.lower() != "tool.result":
            continue
        if ev.parent_event_id and ev.parent_event_id in tool_by_event_id:
            resolved[idx] = tool_by_event_id[ev.parent_event_id]
            continue
        call_id = _extract_call_id(ev.payload) if isinstance(ev.payload, dict) else None
        if call_id:
            derived = tool_by_call_id.get(call_id)
            if derived:
                resolved[idx] = derived
    return resolved


def _event_signature(event: Event, tool_name: str | None = None) -> tuple[str, str, str | None]:
    resolved_tool = tool_name if tool_name is not None else _direct_tool_name(event)
    return (event.type, event.source, resolved_tool)


def _parents_aligned(
    base_parent_ref: int | str | None,
    cand_parent_ref: int | str | None,
    base_to_cand: dict[int, int],
) -> bool:
    if isinstance(base_parent_ref, int) and isinstance(cand_parent_ref, int):
        return base_to_cand.get(base_parent_ref) == cand_parent_ref
    return base_parent_ref == cand_parent_ref


def _can_pair_in_replace(base_ev: Event, cand_ev: Event) -> bool:
    if cand_ev.source != base_ev.source:
        return False
    if {base_ev.type.lower(), cand_ev.type.lower()} == _TOOL_EVENT_TYPES:
        return False
    return True


def _summarize_divergence(event_diff: EventDiff) -> str:
    if event_diff.kind == "added":
        ev = event_diff.candidate_event or {}
        return f"Added event at candidate[{event_diff.candidate_index}]: {ev.get('source')}:{ev.get('type')}"
    if event_diff.kind == "removed":
        ev = event_diff.baseline_event or {}
        return f"Removed event at baseline[{event_diff.baseline_index}]: {ev.get('source')}:{ev.get('type')}"
    ev = event_diff.candidate_event or event_diff.baseline_event or {}
    changed_keys = ", ".join(sorted(event_diff.field_diffs.keys())) or "event"
    return (
        f"Changed event at baseline[{event_diff.baseline_index}] / "
        f"candidate[{event_diff.candidate_index}] ({ev.get('source')}:{ev.get('type')}): {changed_keys}"
    )


def _window_slice(events: list[dict[str, Any]], index: int | None, window: int, *, before: bool) -> list[dict[str, Any]]:
    if index is None or window <= 0:
        return []
    if before:
        start = max(0, index - window)
        return events[start:index]
    start = min(len(events), index + 1)
    end = min(len(events), start + window)
    return events[start:end]


def _window_after_insert(events: list[dict[str, Any]], index: int | None, window: int) -> list[dict[str, Any]]:
    if index is None or window <= 0:
        return []
    return events[index : min(len(events), index + window)]


DEFAULT_ANCHOR_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "prompt.system",
        "session.start",
        "turn.start",
        "step.start",
        "step.end",
        "turn.end",
    }
)


_SYSTEM_REMINDER_ONLY_RE = re.compile(
    r"^\s*(?:<system-reminder>(?:(?!</system-reminder>)[\s\S])*</system-reminder>\s*)+$",
    re.IGNORECASE,
)


def _is_anchor_event_diff(event_diff: EventDiff, anchor_event_types: frozenset[str]) -> bool:
    """Return True only when every present side of event_diff is an anchor/lifecycle event
    or a harness-injected ``<system-reminder>`` wrapper message."""
    events = [ev for ev in (event_diff.baseline_event, event_diff.candidate_event) if ev is not None]
    if not events:
        return False
    for ev in events:
        ev_type = str(ev.get("type", "")).lower()
        if ev_type in anchor_event_types:
            continue
        if ev_type == "user.message":
            payload = ev.get("payload")
            text = payload.get("text") if isinstance(payload, dict) else None
            if isinstance(text, str) and _SYSTEM_REMINDER_ONLY_RE.match(text):
                continue
        return False
    return True


def _build_first_divergence(
    first: EventDiff,
    base_norm: list[dict[str, Any]],
    cand_norm: list[dict[str, Any]],
    context_window: int,
) -> FirstDivergence:
    if first.kind == "added":
        after_b = _window_after_insert(base_norm, first.baseline_index, context_window)
        after_c = _window_slice(cand_norm, first.candidate_index, context_window, before=False)
    elif first.kind == "removed":
        after_b = _window_slice(base_norm, first.baseline_index, context_window, before=False)
        after_c = _window_after_insert(cand_norm, first.candidate_index, context_window)
    else:
        after_b = _window_slice(base_norm, first.baseline_index, context_window, before=False)
        after_c = _window_slice(cand_norm, first.candidate_index, context_window, before=False)
    return FirstDivergence(
        kind=first.kind,
        baseline_index=first.baseline_index,
        candidate_index=first.candidate_index,
        summary=_summarize_divergence(first),
        event_diff=first,
        before_baseline=_window_slice(base_norm, first.baseline_index, context_window, before=True),
        before_candidate=_window_slice(cand_norm, first.candidate_index, context_window, before=True),
        after_baseline=after_b,
        after_candidate=after_c,
    )


def diff_traces(
    baseline: Trace,
    candidate: Trace,
    *,
    context_window: int = 2,
    volatile_keys: frozenset[str] = DEFAULT_VOLATILE_KEYS,
    normalize_uuids: bool = True,
    extra_semantic_keys: Iterable[str] | None = None,
    anchor_event_types: frozenset[str] = DEFAULT_ANCHOR_EVENT_TYPES,
) -> TraceDiff:
    """Compare baseline and candidate traces and identify the first divergence."""
    active_semantic = _resolve_semantic_keys(extra_semantic_keys)
    base_events = sorted(baseline.events, key=lambda e: e.seq)
    cand_events = sorted(candidate.events, key=lambda e: e.seq)
    base_parent_refs = _parent_index_refs(base_events)
    cand_parent_refs = _parent_index_refs(cand_events)

    base_norm = [
        normalize_event(
            e,
            volatile_keys=volatile_keys,
            normalize_uuids=normalize_uuids,
            extra_semantic_keys=active_semantic,
        )
        for e in base_events
    ]
    cand_norm = [
        normalize_event(
            e,
            volatile_keys=volatile_keys,
            normalize_uuids=normalize_uuids,
            extra_semantic_keys=active_semantic,
        )
        for e in cand_events
    ]

    base_tools = _resolve_tool_names(base_events)
    cand_tools = _resolve_tool_names(cand_events)
    base_sigs = [_event_signature(e, tool) for e, tool in zip(base_events, base_tools)]
    cand_sigs = [_event_signature(e, tool) for e, tool in zip(cand_events, cand_tools)]
    all_base_sigs = set(base_sigs)
    all_cand_sigs = set(cand_sigs)

    matcher = difflib.SequenceMatcher(a=base_sigs, b=cand_sigs, autojunk=False)
    opcodes = matcher.get_opcodes()

    # Pass 1: resolve full event alignment across equal and replace hunks so parent
    # topology is compared through event correspondence rather than absolute indices.
    base_to_cand: dict[int, int] = {}
    aligned_hunks: list[tuple[Any, ...]] = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for offset in range(i2 - i1):
                base_to_cand[i1 + offset] = j1 + offset
            aligned_hunks.append((tag, i1, i2, j1, j2))
        elif tag == "replace":
            # Only pair events in a replace hunk when neither signature exists elsewhere
            # on the opposite side and both share the same source (never pairing tool.call
            # with tool.result); otherwise emit remove/add.
            used_cand: set[int] = set()
            leftover_base: list[int] = []
            pairs: list[tuple[int, int]] = []
            for bi in range(i1, i2):
                if base_sigs[bi] in all_cand_sigs:
                    leftover_base.append(bi)
                    continue
                match_ci: int | None = None
                for ci in range(j1, j2):
                    if (
                        ci not in used_cand
                        and cand_sigs[ci] not in all_base_sigs
                        and cand_events[ci].type == base_events[bi].type
                        and _can_pair_in_replace(base_events[bi], cand_events[ci])
                    ):
                        match_ci = ci
                        break
                if match_ci is None:
                    for ci in range(j1, j2):
                        if (
                            ci not in used_cand
                            and cand_sigs[ci] not in all_base_sigs
                            and _can_pair_in_replace(base_events[bi], cand_events[ci])
                        ):
                            match_ci = ci
                            break
                if match_ci is not None:
                    used_cand.add(match_ci)
                    pairs.append((bi, match_ci))
                    base_to_cand[bi] = match_ci
                else:
                    leftover_base.append(bi)
            leftover_cand = [ci for ci in range(j1, j2) if ci not in used_cand]
            aligned_hunks.append((tag, i1, i2, j1, j2, pairs, leftover_base, leftover_cand))
        else:
            aligned_hunks.append((tag, i1, i2, j1, j2))

    added: list[EventDiff] = []
    removed: list[EventDiff] = []
    changed: list[EventDiff] = []
    all_diffs: list[EventDiff] = []

    def _record(item: EventDiff) -> None:
        all_diffs.append(item)
        if item.kind == "added":
            added.append(item)
        elif item.kind == "removed":
            removed.append(item)
        else:
            changed.append(item)

    # Pass 2: emit diffs in original opcode order using aligned parent correspondence.
    for hunk in aligned_hunks:
        tag, i1, i2, j1, j2 = hunk[:5]
        if tag == "equal":
            for offset in range(i2 - i1):
                bi = i1 + offset
                ci = j1 + offset
                parents_match = _parents_aligned(
                    base_parent_refs[bi], cand_parent_refs[ci], base_to_cand
                )
                if base_norm[bi] != cand_norm[ci] or not parents_match:
                    _record(
                        EventDiff(
                            kind="changed",
                            baseline_index=bi,
                            candidate_index=ci,
                            baseline_event=base_norm[bi],
                            candidate_event=cand_norm[ci],
                            baseline_event_id=base_events[bi].event_id,
                            candidate_event_id=cand_events[ci].event_id,
                            field_diffs=_event_field_diffs(
                                base_norm[bi],
                                cand_norm[ci],
                                base_parent_ref=base_parent_refs[bi],
                                cand_parent_ref=cand_parent_refs[ci],
                                parents_match=parents_match,
                            ),
                        )
                    )
        elif tag == "insert":
            for ci in range(j1, j2):
                _record(
                    EventDiff(
                        kind="added",
                        baseline_index=i1,
                        candidate_index=ci,
                        baseline_event=None,
                        candidate_event=cand_norm[ci],
                        baseline_event_id=None,
                        candidate_event_id=cand_events[ci].event_id,
                    )
                )
        elif tag == "delete":
            for bi in range(i1, i2):
                _record(
                    EventDiff(
                        kind="removed",
                        baseline_index=bi,
                        candidate_index=j1,
                        baseline_event=base_norm[bi],
                        candidate_event=None,
                        baseline_event_id=base_events[bi].event_id,
                        candidate_event_id=None,
                    )
                )
        elif tag == "replace":
            _, _, _, _, _, pairs, leftover_base, leftover_cand = hunk
            hunk_diffs: list[EventDiff] = []
            for bi, match_ci in pairs:
                parents_match = _parents_aligned(
                    base_parent_refs[bi], cand_parent_refs[match_ci], base_to_cand
                )
                hunk_diffs.append(
                    EventDiff(
                        kind="changed",
                        baseline_index=bi,
                        candidate_index=match_ci,
                        baseline_event=base_norm[bi],
                        candidate_event=cand_norm[match_ci],
                        baseline_event_id=base_events[bi].event_id,
                        candidate_event_id=cand_events[match_ci].event_id,
                        field_diffs=_event_field_diffs(
                            base_norm[bi],
                            cand_norm[match_ci],
                            base_parent_ref=base_parent_refs[bi],
                            cand_parent_ref=cand_parent_refs[match_ci],
                            parents_match=parents_match,
                        ),
                    )
                )
            for bi in leftover_base:
                hunk_diffs.append(
                    EventDiff(
                        kind="removed",
                        baseline_index=bi,
                        candidate_index=j1,
                        baseline_event=base_norm[bi],
                        candidate_event=None,
                        baseline_event_id=base_events[bi].event_id,
                        candidate_event_id=None,
                    )
                )
            for ci in leftover_cand:
                hunk_diffs.append(
                    EventDiff(
                        kind="added",
                        baseline_index=i1,
                        candidate_index=ci,
                        baseline_event=None,
                        candidate_event=cand_norm[ci],
                        baseline_event_id=None,
                        candidate_event_id=cand_events[ci].event_id,
                    )
                )
            _kind_order = {"removed": 0, "changed": 1, "added": 2}
            hunk_diffs.sort(
                key=lambda d: (
                    d.baseline_index if d.baseline_index is not None else 10**9,
                    d.candidate_index if d.candidate_index is not None else 10**9,
                    _kind_order.get(d.kind, 3),
                )
            )
            for diff_item in hunk_diffs:
                _record(diff_item)

    env_diffs = diff_mappings(
        normalize_value(
            baseline.environment_config,
            volatile_keys=volatile_keys,
            normalize_uuids=normalize_uuids,
            _semantic_keys=active_semantic,
        ),
        normalize_value(
            candidate.environment_config,
            volatile_keys=volatile_keys,
            normalize_uuids=normalize_uuids,
            _semantic_keys=active_semantic,
        ),
    )
    final_diffs = diff_mappings(
        normalize_value(
            baseline.final_state,
            volatile_keys=volatile_keys,
            normalize_uuids=normalize_uuids,
            _semantic_keys=active_semantic,
        ),
        normalize_value(
            candidate.final_state,
            volatile_keys=volatile_keys,
            normalize_uuids=normalize_uuids,
            _semantic_keys=active_semantic,
        ),
    )

    first_div: FirstDivergence | None = None
    final_state_div: FirstDivergence | None = None
    if final_diffs:
        keys = ", ".join(sorted(final_diffs.keys()))
        final_state_div = FirstDivergence(
            kind="final_state",
            baseline_index=None,
            candidate_index=None,
            summary=f"Event sequences match after normalization; final_state differs: {keys}",
            event_diff=None,
            before_baseline=base_norm[-context_window:] if context_window > 0 else [],
            before_candidate=cand_norm[-context_window:] if context_window > 0 else [],
        )
    if all_diffs:
        first_div = _build_first_divergence(all_diffs[0], base_norm, cand_norm, context_window)
    elif final_state_div is not None:
        first_div = final_state_div

    normalized_anchors = frozenset(t.lower() for t in anchor_event_types)
    behavioral_diffs = [ed for ed in all_diffs if not _is_anchor_event_diff(ed, normalized_anchors)]
    first_behavioral_div: FirstDivergence | None = None
    if behavioral_diffs:
        first_behavioral_div = _build_first_divergence(
            behavioral_diffs[0], base_norm, cand_norm, context_window
        )
    elif final_diffs:
        keys = ", ".join(sorted(final_diffs.keys()))
        first_behavioral_div = FirstDivergence(
            kind="final_state",
            baseline_index=None,
            candidate_index=None,
            summary=f"No non-anchor event divergence; final_state differs: {keys}",
            event_diff=None,
            before_baseline=base_norm[-context_window:] if context_window > 0 else [],
            before_candidate=cand_norm[-context_window:] if context_window > 0 else [],
        )

    identical = not all_diffs and not final_diffs and not env_diffs
    return TraceDiff(
        task_id=candidate.task_id or baseline.task_id,
        baseline_version=baseline.agent_version,
        candidate_version=candidate.agent_version,
        identical=identical,
        environment_diffs=env_diffs,
        final_state_diffs=final_diffs,
        added=added,
        removed=removed,
        changed=changed,
        all_diffs=all_diffs,
        first_divergence=first_div,
        baseline_error=baseline.error,
        candidate_error=candidate.error,
        first_behavioral_divergence=first_behavioral_div,
    )
