"""Core dataclasses and serialization helpers for trace attribution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

CHANGE_CATEGORIES: tuple[str, ...] = (
    "prompt",
    "skill",
    "action",
    "tool_routing",
    "context",
    "environment",
)

ATTRIBUTION_CATEGORIES: tuple[str, ...] = CHANGE_CATEGORIES + (
    "infra_noise",
    "unknown",
)

EVAL_SPLITS: tuple[str, ...] = ("challenge", "regression", "holdout")

CAUSAL_STATUSES: tuple[str, ...] = ("unverified", "verified")


def _require_str(data: dict[str, Any], key: str, context: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{context}.{key} must be a non-empty string")
    return value


def _as_dict(value: Any, context: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a dict")
    return dict(value)


@dataclass(frozen=True)
class Event:
    seq: int
    event_id: str
    parent_event_id: str | None
    type: str
    source: str
    payload: dict[str, Any] = field(default_factory=dict)
    outcome: str = "ok"
    usage: dict[str, int] = field(default_factory=dict)
    timestamp: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Event:
        seq = data.get("seq")
        if isinstance(seq, bool) or not isinstance(seq, int):
            raise ValueError("Event.seq must be an int")
        parent = data.get("parent_event_id")
        if parent is not None and not isinstance(parent, str):
            raise ValueError("Event.parent_event_id must be a string or None")
        usage_raw = _as_dict(data.get("usage"), "Event.usage")
        usage = {str(k): int(v) for k, v in usage_raw.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        ts = data.get("timestamp")
        if ts is not None and not isinstance(ts, str):
            ts = str(ts)
        return cls(
            seq=seq,
            event_id=_require_str(data, "event_id", "Event"),
            parent_event_id=parent,
            type=_require_str(data, "type", "Event"),
            source=_require_str(data, "source", "Event"),
            payload=_as_dict(data.get("payload"), "Event.payload"),
            outcome=str(data.get("outcome", "ok")),
            usage=usage,
            timestamp=ts,
        )


@dataclass(frozen=True)
class Trace:
    task_id: str
    agent_version: str
    environment_config: dict[str, Any]
    events: list[Event]
    final_state: dict[str, Any]
    trace_id: str = ""
    session_id: str | None = None
    trial_index: int = 0
    passed: bool | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Trace:
        events_raw = data.get("events")
        if not isinstance(events_raw, list):
            raise ValueError("Trace.events must be a list")
        events = [Event.from_dict(item) for item in events_raw]
        passed_raw = data.get("passed")
        if passed_raw is not None and not isinstance(passed_raw, bool):
            raise ValueError("Trace.passed must be a bool or None")
        trial_index = data.get("trial_index", 0)
        if isinstance(trial_index, bool) or not isinstance(trial_index, int):
            raise ValueError("Trace.trial_index must be an int")
        session_id = data.get("session_id")
        if session_id is not None and not isinstance(session_id, str):
            session_id = str(session_id)
        error = data.get("error")
        if error is not None and not isinstance(error, str):
            error = str(error)
        return cls(
            task_id=_require_str(data, "task_id", "Trace"),
            agent_version=_require_str(data, "agent_version", "Trace"),
            environment_config=_as_dict(data.get("environment_config"), "Trace.environment_config"),
            events=events,
            final_state=_as_dict(data.get("final_state"), "Trace.final_state"),
            trace_id=str(data.get("trace_id", "")),
            session_id=session_id,
            trial_index=trial_index,
            passed=passed_raw,
            error=error,
            metadata=_as_dict(data.get("metadata"), "Trace.metadata"),
        )


@dataclass(frozen=True)
class ChangeItem:
    category: str
    target: str
    summary: str
    before: Any = None
    after: Any = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChangeItem:
        category = _require_str(data, "category", "ChangeItem")
        if category not in CHANGE_CATEGORIES:
            raise ValueError(f"Unknown change category: {category!r}; expected one of {CHANGE_CATEGORIES}")
        return cls(
            category=category,
            target=_require_str(data, "target", "ChangeItem"),
            summary=str(data.get("summary", "")),
            before=data.get("before"),
            after=data.get("after"),
        )


@dataclass(frozen=True)
class ChangeManifest:
    baseline_version: str
    candidate_version: str
    items: list[ChangeItem] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def changed_categories(self) -> list[str]:
        seen: list[str] = []
        for item in self.items:
            if item.category not in seen:
                seen.append(item.category)
        return seen

    def items_for(self, category: str) -> list[ChangeItem]:
        return [item for item in self.items if item.category == category]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChangeManifest:
        items_raw = data.get("items")
        if items_raw is None:
            # Also accept category-keyed map: {"action": [{"target": ..., "summary": ...}]}
            items: list[ChangeItem] = []
            changes_map = _as_dict(data.get("changes"), "ChangeManifest.changes")
            for cat, entries in changes_map.items():
                if not isinstance(entries, list):
                    entries = [entries]
                for entry in entries:
                    if isinstance(entry, dict):
                        items.append(ChangeItem.from_dict({"category": cat, **entry}))
                    else:
                        items.append(ChangeItem.from_dict({"category": cat, "target": str(cat), "summary": str(entry)}))
        elif isinstance(items_raw, list):
            items = [ChangeItem.from_dict(item) for item in items_raw]
        else:
            raise ValueError("ChangeManifest.items must be a list")
        return cls(
            baseline_version=_require_str(data, "baseline_version", "ChangeManifest"),
            candidate_version=_require_str(data, "candidate_version", "ChangeManifest"),
            items=items,
            metadata=_as_dict(data.get("metadata"), "ChangeManifest.metadata"),
        )


@dataclass(frozen=True)
class RunResult:
    task_id: str
    agent_version: str
    trial_index: int
    passed: bool
    trace_id: str = ""
    outcome: str = "ok"
    error: str | None = None
    duration_ms: int | None = None
    usage: dict[str, int] = field(default_factory=dict)
    is_regression_task: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunResult:
        trial_index = data.get("trial_index", 0)
        if isinstance(trial_index, bool) or not isinstance(trial_index, int):
            raise ValueError("RunResult.trial_index must be an int")
        passed = data.get("passed")
        if not isinstance(passed, bool):
            raise ValueError("RunResult.passed must be a bool")
        dur = data.get("duration_ms")
        if dur is not None and (isinstance(dur, bool) or not isinstance(dur, int)):
            raise ValueError("RunResult.duration_ms must be an int or None")
        usage_raw = _as_dict(data.get("usage"), "RunResult.usage")
        usage = {str(k): int(v) for k, v in usage_raw.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        error = data.get("error")
        if error is not None and not isinstance(error, str):
            error = str(error)
        return cls(
            task_id=_require_str(data, "task_id", "RunResult"),
            agent_version=_require_str(data, "agent_version", "RunResult"),
            trial_index=trial_index,
            passed=passed,
            trace_id=str(data.get("trace_id", "")),
            outcome=str(data.get("outcome", "pass" if passed else "fail")),
            error=error,
            duration_ms=dur,
            usage=usage,
            is_regression_task=bool(data.get("is_regression_task", False)),
            metadata=_as_dict(data.get("metadata"), "RunResult.metadata"),
        )


@dataclass(frozen=True)
class EventDiff:
    kind: str  # "added" | "removed" | "changed"
    baseline_index: int | None
    candidate_index: int | None
    baseline_event: dict[str, Any] | None = None
    candidate_event: dict[str, Any] | None = None
    baseline_event_id: str | None = None
    candidate_event_id: str | None = None
    field_diffs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FirstDivergence:
    kind: str  # "added" | "removed" | "changed" | "final_state"
    baseline_index: int | None
    candidate_index: int | None
    summary: str
    event_diff: EventDiff | None
    before_baseline: list[dict[str, Any]] = field(default_factory=list)
    before_candidate: list[dict[str, Any]] = field(default_factory=list)
    after_baseline: list[dict[str, Any]] = field(default_factory=list)
    after_candidate: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TraceDiff:
    task_id: str
    baseline_version: str
    candidate_version: str
    identical: bool
    environment_diffs: dict[str, dict[str, Any]]
    final_state_diffs: dict[str, dict[str, Any]]
    added: list[EventDiff]
    removed: list[EventDiff]
    changed: list[EventDiff]
    all_diffs: list[EventDiff]
    first_divergence: FirstDivergence | None
    baseline_error: str | None = None
    candidate_error: str | None = None
    first_behavioral_divergence: FirstDivergence | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AttributionResult:
    category: str
    confidence: float  # Rule-match confidence, not causal probability.
    evidence_event_ids: list[str]
    counterfactual_required: bool
    reasons: list[str]
    candidate_categories: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TaskPassMetrics:
    task_id: str
    agent_version: str
    k: int
    pass_count: int
    pass_rate: float
    pass_at_1: bool
    pass_at_k: bool
    pass_pow_k: bool
    is_flaky: bool
    wilson_ci_95: list[float] | None = None
    sample_size_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TaskComparison:
    task_id: str
    status: str  # "improved" | "regressed" | "stable" | "flaky"
    baseline: TaskPassMetrics | None
    candidate: TaskPassMetrics | None
    is_promoted_regression: bool = False
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RegressionGateResult:
    passed: bool
    promoted_task_ids: list[str]
    regressed_promoted_tasks: list[str]
    other_regressed_tasks: list[str]
    improved_tasks: list[str]
    flaky_tasks: list[str]
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    task_id: str
    split: str
    revision: int
    input: dict[str, Any]
    expected_assertions: list[dict[str, Any]]
    source_trace_id: str
    first_divergence_summary: dict[str, Any]
    attribution: dict[str, Any]
    digest: str
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)
    causal_status: str = "unverified"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalCase:
        split = _require_str(data, "split", "EvalCase")
        if split not in EVAL_SPLITS:
            raise ValueError(f"Unknown EvalCase.split: {split!r}; expected one of {EVAL_SPLITS}")
        revision = data.get("revision", 1)
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
            raise ValueError("EvalCase.revision must be a positive int")
        assertions = data.get("expected_assertions")
        if not isinstance(assertions, list):
            raise ValueError("EvalCase.expected_assertions must be a list")
        causal_status = data.get("causal_status", "unverified")
        if not isinstance(causal_status, str) or causal_status not in CAUSAL_STATUSES:
            raise ValueError(
                f"Unknown EvalCase.causal_status: {causal_status!r}; expected one of {CAUSAL_STATUSES}"
            )
        return cls(
            case_id=_require_str(data, "case_id", "EvalCase"),
            task_id=_require_str(data, "task_id", "EvalCase"),
            split=split,
            revision=revision,
            input=_as_dict(data.get("input"), "EvalCase.input"),
            expected_assertions=list(assertions),
            source_trace_id=_require_str(data, "source_trace_id", "EvalCase"),
            first_divergence_summary=_as_dict(data.get("first_divergence_summary"), "EvalCase.first_divergence_summary"),
            attribution=_as_dict(data.get("attribution"), "EvalCase.attribution"),
            digest=_require_str(data, "digest", "EvalCase"),
            created_at=_require_str(data, "created_at", "EvalCase"),
            metadata=_as_dict(data.get("metadata"), "EvalCase.metadata"),
            causal_status=causal_status,
        )


@dataclass(frozen=True)
class PromotionDecision:
    promoted: bool
    reason_codes: list[str]
    reasons: list[str]
    revision: int | None = None
    digest: str | None = None
    duplicate_skipped: bool = False
    case: EvalCase | None = None
    causal_status: str = "unverified"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
