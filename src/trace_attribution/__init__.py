"""Trace-level rule-based upgrade attribution and behavioral evalset promotion MVP."""

from .agent_adapter import convert_codex_events, detect_agent_source, load_agent_trace
from .attributor import attribute_divergence
from .diff_engine import diff_traces, normalize_value
from .evalset_manager import (
    compute_case_digest,
    evaluate_promotion,
    load_latest_regression_cases,
    promote_case,
    verify_store_integrity,
)
from .langfuse_adapter import convert_langfuse_export, load_langfuse_trace
from .metrics import (
    check_regression_gate,
    compare_runs,
    compute_task_metrics,
    pass_at_1,
    pass_at_k,
    pass_pow_k,
)
from .schema import (
    AttributionResult,
    ChangeItem,
    ChangeManifest,
    EvalCase,
    Event,
    EventDiff,
    FirstDivergence,
    PromotionDecision,
    RegressionGateResult,
    RunResult,
    TaskComparison,
    TaskPassMetrics,
    Trace,
    TraceDiff,
)

__all__ = [
    "AttributionResult",
    "ChangeItem",
    "ChangeManifest",
    "EvalCase",
    "Event",
    "EventDiff",
    "FirstDivergence",
    "PromotionDecision",
    "RegressionGateResult",
    "RunResult",
    "TaskComparison",
    "TaskPassMetrics",
    "Trace",
    "TraceDiff",
    "attribute_divergence",
    "check_regression_gate",
    "compare_runs",
    "compute_case_digest",
    "compute_task_metrics",
    "convert_codex_events",
    "convert_langfuse_export",
    "detect_agent_source",
    "diff_traces",
    "evaluate_promotion",
    "load_agent_trace",
    "load_langfuse_trace",
    "load_latest_regression_cases",
    "normalize_value",
    "pass_at_1",
    "pass_at_k",
    "pass_pow_k",
    "promote_case",
    "verify_store_integrity",
]
