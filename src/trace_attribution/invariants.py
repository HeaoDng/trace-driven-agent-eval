"""Lightweight trajectory invariants, repeat-loop detection, and step/token spike alerts (stdlib only)."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .diff_engine import DEFAULT_VOLATILE_KEYS, _resolve_tool_names, normalize_value
from .io import read_json
from .schema import Trace

_MCP_TOOL_PREFIX_RE = re.compile(r"^mcp__(.+?)__(.+)$")
_KNOWN_RULE_KEYS: frozenset[str] = frozenset(
    {
        "must_call",
        "must_not_call",
        "must_call_before",
        "max_tool_calls",
        "max_repeat_calls",
        "blocking",
    }
)


def short_tool_name(tool_name: str) -> str:
    """Strip an ``mcp__<server>__`` prefix when present for framework-agnostic matching."""
    match = _MCP_TOOL_PREFIX_RE.match(tool_name)
    return match.group(2) if match else tool_name


def _tool_matches(observed: str, expected: str) -> bool:
    if observed == expected:
        return True
    return short_tool_name(observed) == expected


def _validate_str_list(raw: Any, key: str) -> list[str]:
    if not isinstance(raw, list) or not all(isinstance(x, str) and x.strip() for x in raw):
        raise ValueError(f"Invariant field {key!r} must be a list of non-empty strings")
    return [x.strip() for x in raw]


def _validate_rule_dict(raw: Any, context: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"Invariant rule {context} must be a JSON object")
    unknown = sorted(set(raw.keys()) - _KNOWN_RULE_KEYS)
    if unknown:
        raise ValueError(f"Unknown invariant rule key(s) in {context}: {unknown}")
    out: dict[str, Any] = {}
    if "must_call" in raw:
        out["must_call"] = _validate_str_list(raw["must_call"], f"{context}.must_call")
    if "must_not_call" in raw:
        out["must_not_call"] = _validate_str_list(raw["must_not_call"], f"{context}.must_not_call")
    if "must_call_before" in raw:
        pairs_raw = raw["must_call_before"]
        if not isinstance(pairs_raw, list):
            raise ValueError(f"{context}.must_call_before must be a list of [first, second] pairs")
        pairs: list[list[str]] = []
        for idx, pair in enumerate(pairs_raw):
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(isinstance(item, str) and item.strip() for item in pair)
            ):
                raise ValueError(
                    f"{context}.must_call_before[{idx}] must be a 2-element list of non-empty strings"
                )
            pairs.append([pair[0].strip(), pair[1].strip()])
        out["must_call_before"] = pairs
    if "max_tool_calls" in raw and raw["max_tool_calls"] is not None:
        val = raw["max_tool_calls"]
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{context}.max_tool_calls must be a non-negative int")
        out["max_tool_calls"] = val
    if "max_repeat_calls" in raw and raw["max_repeat_calls"] is not None:
        val = raw["max_repeat_calls"]
        if isinstance(val, bool) or not isinstance(val, int) or val < 2:
            raise ValueError(f"{context}.max_repeat_calls must be an int >= 2")
        out["max_repeat_calls"] = val
    if "blocking" in raw:
        if not isinstance(raw["blocking"], bool):
            raise ValueError(f"{context}.blocking must be a bool")
        out["blocking"] = raw["blocking"]
    return out


def validate_invariants_config(raw: Any) -> dict[str, Any]:
    """Validate either a flat rule dict or a task-keyed map (supporting ``*`` defaults)."""
    if not isinstance(raw, dict):
        raise ValueError("Invariants config must be a JSON object")
    if not raw:
        return {}
    if set(raw.keys()).issubset(_KNOWN_RULE_KEYS):
        return {"*": _validate_rule_dict(raw, "root")}
    validated: dict[str, Any] = {}
    for task_key, rule in raw.items():
        if not isinstance(task_key, str) or not task_key.strip():
            raise ValueError(f"Invalid task key in invariants config: {task_key!r}")
        validated[task_key.strip()] = _validate_rule_dict(rule, task_key.strip())
    return validated


def load_invariants_config(path: str | Path) -> dict[str, Any]:
    """Load and validate an invariants JSON file."""
    return validate_invariants_config(read_json(path))


def resolve_task_invariants(config: dict[str, Any] | None, task_id: str) -> dict[str, Any]:
    """Merge wildcard ``*`` rules with task-specific overrides."""
    if not config:
        return {}
    validated = validate_invariants_config(config)
    base = dict(validated.get("*", {}))
    specific = validated.get(task_id)
    if not specific:
        return base
    merged = dict(base)
    for key in ("must_call", "must_not_call", "must_call_before"):
        if key in specific:
            merged[key] = list(base.get(key, [])) + list(specific[key])
    for key in ("max_tool_calls", "max_repeat_calls", "blocking"):
        if key in specific:
            merged[key] = specific[key]
    return merged


def _make_check(
    *,
    name: str,
    passed: bool,
    blocking: bool,
    expected: Any,
    actual: Any,
    event_ids: list[str],
    message: str,
) -> dict[str, Any]:
    if passed:
        severity = "info"
    elif blocking:
        severity = "error"
    else:
        severity = "warning"
    return {
        "name": name,
        "severity": severity,
        "passed": passed,
        "blocking": bool(blocking),
        "expected": expected,
        "actual": actual,
        "event_ids": list(event_ids),
        "message": message,
    }


def _call_args_signature(payload: dict[str, Any], *, volatile_keys: frozenset[str], extra_semantic_keys: Iterable[str]) -> str:
    raw_args: Any = None
    for key in ("arguments", "args", "input"):
        if key in payload:
            raw_args = payload[key]
            break
    normalized = normalize_value(
        raw_args,
        volatile_keys=volatile_keys,
        normalize_uuids=False,
        extra_semantic_keys=extra_semantic_keys,
    )
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sorted_tool_calls(trace: Trace) -> list[tuple[int, str, str, dict[str, Any]]]:
    events = sorted(trace.events, key=lambda e: e.seq)
    resolved = _resolve_tool_names(events)
    calls: list[tuple[int, str, str, dict[str, Any]]] = []
    for idx, (ev, tool_name) in enumerate(zip(events, resolved)):
        if ev.type.lower() != "tool.call":
            continue
        name = tool_name or str(ev.payload.get("tool") or ev.payload.get("name") or "<unknown>")
        calls.append((idx, ev.event_id, name, ev.payload if isinstance(ev.payload, dict) else {}))
    return calls


def detect_repeat_tool_loops(
    trace: Trace,
    *,
    max_repeat: int = 3,
    volatile_keys: frozenset[str] = DEFAULT_VOLATILE_KEYS,
    extra_semantic_keys: Iterable[str] = (),
    blocking: bool = False,
) -> list[dict[str, Any]]:
    """Flag consecutive calls to the same tool with identical normalized arguments."""
    calls = _sorted_tool_calls(trace)
    loops: list[dict[str, Any]] = []
    run_sig: tuple[str, str] | None = None
    run_tool = ""
    run_event_ids: list[str] = []

    def _flush() -> None:
        if len(run_event_ids) >= max_repeat:
            loops.append(
                _make_check(
                    name="repeat_tool_loop",
                    passed=False,
                    blocking=blocking,
                    expected=f"< {max_repeat} consecutive identical calls",
                    actual={"tool": run_tool, "consecutive_count": len(run_event_ids)},
                    event_ids=run_event_ids,
                    message=(
                        f"tool {run_tool!r} was called {len(run_event_ids)} consecutive times "
                        "with identical normalized arguments"
                    ),
                )
            )

    for _, ev_id, tool_name, payload in calls:
        args_sig = _call_args_signature(
            payload,
            volatile_keys=volatile_keys,
            extra_semantic_keys=extra_semantic_keys,
        )
        sig = (tool_name, args_sig)
        if sig == run_sig:
            run_event_ids.append(ev_id)
        else:
            _flush()
            run_sig = sig
            run_tool = tool_name
            run_event_ids = [ev_id]
    _flush()

    if not loops:
        return [
            _make_check(
                name="repeat_tool_loop",
                passed=True,
                blocking=blocking,
                expected=f"< {max_repeat} consecutive identical calls",
                actual={"max_consecutive_detected": 0},
                event_ids=[],
                message="no consecutive identical tool-call loop detected",
            )
        ]
    return loops


def check_trace_invariants(
    trace: Trace,
    rules: dict[str, Any] | None = None,
    *,
    max_repeat_calls: int = 3,
    volatile_keys: frozenset[str] = DEFAULT_VOLATILE_KEYS,
    extra_semantic_keys: Iterable[str] = (),
    force_blocking: bool = False,
) -> list[dict[str, Any]]:
    """Run default loop detection plus optional explicit trajectory invariants on one trace."""
    active_rules = _validate_rule_dict(rules, trace.task_id) if rules else {}
    rule_blocking = bool(force_blocking or active_rules.get("blocking", False))
    repeat_limit = int(active_rules.get("max_repeat_calls", max_repeat_calls))

    results: list[dict[str, Any]] = []
    results.extend(
        detect_repeat_tool_loops(
            trace,
            max_repeat=repeat_limit,
            volatile_keys=volatile_keys,
            extra_semantic_keys=extra_semantic_keys,
            blocking=rule_blocking if "max_repeat_calls" in active_rules or force_blocking else False,
        )
    )

    calls = _sorted_tool_calls(trace)

    for required in active_rules.get("must_call", []):
        hits = [ev_id for _, ev_id, name, _ in calls if _tool_matches(name, required)]
        results.append(
            _make_check(
                name=f"must_call:{required}",
                passed=bool(hits),
                blocking=rule_blocking,
                expected=f">= 1 call to {required}",
                actual=len(hits),
                event_ids=hits,
                message=(
                    f"tool {required!r} called {len(hits)} time(s)"
                    if hits
                    else f"required tool {required!r} was never called"
                ),
            )
        )

    for forbidden in active_rules.get("must_not_call", []):
        hits = [ev_id for _, ev_id, name, _ in calls if _tool_matches(name, forbidden)]
        results.append(
            _make_check(
                name=f"must_not_call:{forbidden}",
                passed=not hits,
                blocking=rule_blocking,
                expected=f"0 calls to {forbidden}",
                actual=len(hits),
                event_ids=hits,
                message=(
                    f"forbidden tool {forbidden!r} was not called"
                    if not hits
                    else f"forbidden tool {forbidden!r} was called {len(hits)} time(s)"
                ),
            )
        )

    for first_tool, second_tool in active_rules.get("must_call_before", []):
        second_hits = [(idx, ev_id) for idx, ev_id, name, _ in calls if _tool_matches(name, second_tool)]
        if not second_hits:
            results.append(
                _make_check(
                    name=f"must_call_before:{first_tool}->{second_tool}",
                    passed=True,
                    blocking=rule_blocking,
                    expected=f"{first_tool} before {second_tool} (when {second_tool} is called)",
                    actual="not_triggered",
                    event_ids=[],
                    message=f"{second_tool!r} was not called; ordering invariant not triggered",
                )
            )
            continue
        first_indices = [idx for idx, _, name, _ in calls if _tool_matches(name, first_tool)]
        earliest_first = min(first_indices) if first_indices else None
        violations = [
            ev_id
            for second_idx, ev_id in second_hits
            if earliest_first is None or earliest_first >= second_idx
        ]
        passed = not violations
        results.append(
            _make_check(
                name=f"must_call_before:{first_tool}->{second_tool}",
                passed=passed,
                blocking=rule_blocking,
                expected=f"{first_tool} before {second_tool}",
                actual="ok" if passed else f"{second_tool} called before {first_tool}",
                event_ids=violations if not passed else [ev_id for _, ev_id in second_hits],
                message=(
                    f"{first_tool!r} preceded all {second_tool!r} call(s)"
                    if passed
                    else f"{second_tool!r} was called without an earlier {first_tool!r} call"
                ),
            )
        )

    if "max_tool_calls" in active_rules:
        limit = int(active_rules["max_tool_calls"])
        call_count = len(calls)
        passed = call_count <= limit
        results.append(
            _make_check(
                name="max_tool_calls",
                passed=passed,
                blocking=rule_blocking,
                expected=f"<= {limit}",
                actual=call_count,
                event_ids=[ev_id for _, ev_id, _, _ in calls[limit:]] if not passed else [],
                message=(
                    f"tool call count {call_count} within limit {limit}"
                    if passed
                    else f"tool call count {call_count} exceeds limit {limit}"
                ),
            )
        )

    return results


def count_execution_steps(trace: Trace) -> int:
    """Count key execution steps (``tool.call`` and ``model.generation`` events)."""
    return sum(
        1
        for ev in trace.events
        if ev.type.lower() in ("tool.call", "model.generation")
    )


def _sum_usage_mapping(usage: dict[str, Any]) -> int | None:
    if not isinstance(usage, dict) or not usage:
        return None
    raw_total = usage.get("total_tokens", usage.get("totalTokens"))
    if isinstance(raw_total, (int, float)) and not isinstance(raw_total, bool):
        return int(raw_total)
    total = 0
    found = False
    for key in (
        "input_tokens",
        "output_tokens",
        "prompt_tokens",
        "completion_tokens",
        "inputTokens",
        "outputTokens",
    ):
        val = usage.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            total += int(val)
            found = True
    return total if found else None


def total_trace_tokens(trace: Trace) -> int | None:
    """Return total token count for a trace, or None when usage is unavailable."""
    for meta_key in ("usage", "usage_summary"):
        raw = trace.metadata.get(meta_key)
        if isinstance(raw, dict):
            parsed = _sum_usage_mapping(raw)
            if parsed is not None:
                return parsed
    total = 0
    found = False
    for ev in trace.events:
        parsed = _sum_usage_mapping(ev.usage)
        if parsed is not None:
            total += parsed
            found = True
    return total if found else None


def check_pair_spikes(
    baseline: Trace,
    candidate: Trace,
    *,
    step_ratio: float = 2.0,
    min_step_delta: int = 3,
    token_ratio: float = 2.0,
    min_token_delta: int = 500,
    force_blocking: bool = False,
) -> list[dict[str, Any]]:
    """Compare execution step count and token usage between baseline and candidate."""
    alerts: list[dict[str, Any]] = []

    base_steps = count_execution_steps(baseline)
    cand_steps = count_execution_steps(candidate)
    step_delta = cand_steps - base_steps
    step_spike = (
        base_steps > 0
        and cand_steps >= base_steps * step_ratio
        and step_delta >= min_step_delta
    )
    alerts.append(
        _make_check(
            name="step_count_spike",
            passed=not step_spike,
            blocking=force_blocking,
            expected=f"< {step_ratio}x baseline or delta < {min_step_delta}",
            actual={"baseline_steps": base_steps, "candidate_steps": cand_steps, "delta": step_delta},
            event_ids=[],
            message=(
                f"candidate execution steps spiked from {base_steps} to {cand_steps} (+{step_delta})"
                if step_spike
                else f"execution step count change within threshold ({base_steps} -> {cand_steps})"
            ),
        )
    )

    base_tokens = total_trace_tokens(baseline)
    cand_tokens = total_trace_tokens(candidate)
    if base_tokens is not None and cand_tokens is not None and base_tokens > 0:
        tok_delta = cand_tokens - base_tokens
        tok_spike = (
            cand_tokens >= base_tokens * token_ratio
            and tok_delta >= min_token_delta
        )
        alerts.append(
            _make_check(
                name="token_usage_spike",
                passed=not tok_spike,
                blocking=force_blocking,
                expected=f"< {token_ratio}x baseline or delta < {min_token_delta}",
                actual={"baseline_tokens": base_tokens, "candidate_tokens": cand_tokens, "delta": tok_delta},
                event_ids=[],
                message=(
                    f"candidate token usage spiked from {base_tokens} to {cand_tokens} (+{tok_delta})"
                    if tok_spike
                    else f"token usage change within threshold ({base_tokens} -> {cand_tokens})"
                ),
            )
        )

    return alerts
