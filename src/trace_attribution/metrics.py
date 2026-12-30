"""Pass@1 / Pass@k / Pass^k statistics, cross-task diffs, and regression gating."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
import math

from .schema import (
    RegressionGateResult,
    RunResult,
    TaskComparison,
    TaskPassMetrics,
)

SMALL_SAMPLE_THRESHOLD = 5
_WILSON_Z_95 = 1.959963984540054


def wilson_ci_95(pass_count: int, k: int) -> list[float]:
    """Compute the 95% Wilson score confidence interval [low, high] for pass_count/k."""
    if k <= 0:
        return [0.0, 0.0]
    p = pass_count / k
    z = _WILSON_Z_95
    z2 = z * z
    denom = 1.0 + z2 / k
    center = (p + z2 / (2.0 * k)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * k)) / k)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _sorted_runs(runs: Sequence[RunResult]) -> list[RunResult]:
    return sorted(runs, key=lambda r: r.trial_index)


def pass_at_1(runs: Sequence[RunResult]) -> bool:
    if not runs:
        return False
    return _sorted_runs(runs)[0].passed


def pass_at_k(runs: Sequence[RunResult]) -> bool:
    return any(r.passed for r in runs)


def pass_pow_k(runs: Sequence[RunResult]) -> bool:
    return bool(runs) and all(r.passed for r in runs)


def compute_task_metrics(task_id: str, runs: Sequence[RunResult]) -> TaskPassMetrics:
    if not runs:
        raise ValueError(f"No runs supplied for task {task_id!r}")
    ordered = _sorted_runs(runs)
    k = len(ordered)
    pass_count = sum(1 for r in ordered if r.passed)
    ci = wilson_ci_95(pass_count, k)
    warning = (
        f"small sample (k={k} < {SMALL_SAMPLE_THRESHOLD}): Wilson 95% CI is "
        f"[{ci[0]:.4f}, {ci[1]:.4f}]; observed pass^k may reflect variance"
        if k < SMALL_SAMPLE_THRESHOLD
        else None
    )
    return TaskPassMetrics(
        task_id=task_id,
        agent_version=ordered[0].agent_version,
        k=k,
        pass_count=pass_count,
        pass_rate=round(pass_count / k, 4),
        pass_at_1=ordered[0].passed,
        pass_at_k=pass_count > 0,
        pass_pow_k=pass_count == k,
        is_flaky=0 < pass_count < k,
        wilson_ci_95=ci,
        sample_size_warning=warning,
    )


def _group_by_task(runs: Iterable[RunResult]) -> dict[str, list[RunResult]]:
    grouped: dict[str, list[RunResult]] = defaultdict(list)
    for run in runs:
        grouped[run.task_id].append(run)
    return dict(grouped)


def compare_runs(
    baseline_runs: Sequence[RunResult],
    candidate_runs: Sequence[RunResult],
    *,
    promoted_task_ids: Iterable[str] = (),
) -> list[TaskComparison]:
    promoted_set = set(promoted_task_ids)
    # Honor RunResult.is_regression_task flags in addition to explicit promoted IDs.
    for run in (*baseline_runs, *candidate_runs):
        if run.is_regression_task:
            promoted_set.add(run.task_id)

    base_grouped = _group_by_task(baseline_runs)
    cand_grouped = _group_by_task(candidate_runs)
    task_ids = sorted(set(base_grouped.keys()) | set(cand_grouped.keys()))

    comparisons: list[TaskComparison] = []
    for task_id in task_ids:
        b = compute_task_metrics(task_id, base_grouped[task_id]) if task_id in base_grouped else None
        c = compute_task_metrics(task_id, cand_grouped[task_id]) if task_id in cand_grouped else None
        is_promoted = task_id in promoted_set

        if b is None and c is not None:
            status = "flaky" if c.is_flaky else "stable"
            note = "baseline missing"
        elif c is None and b is not None:
            status = "regressed" if b.pass_pow_k else ("flaky" if b.is_flaky else "stable")
            note = "candidate missing"
        else:
            assert b is not None and c is not None
            if b.pass_pow_k and not c.pass_pow_k:
                status = "regressed"
                note = f"pass^k dropped ({b.pass_count}/{b.k} -> {c.pass_count}/{c.k})"
                if c.is_flaky:
                    note += "; candidate is flaky"
            elif b.pass_at_k and not c.pass_at_k:
                status = "regressed"
                note = f"pass@k dropped ({b.pass_count}/{b.k} -> {c.pass_count}/{c.k})"
            elif not b.pass_pow_k and c.pass_pow_k:
                status = "improved"
                note = f"pass^k improved ({b.pass_count}/{b.k} -> {c.pass_count}/{c.k})"
            elif c.is_flaky or b.is_flaky:
                status = "flaky"
                note = f"inconsistent trials ({b.pass_count}/{b.k} -> {c.pass_count}/{c.k})"
            elif b.pass_pow_k and c.pass_pow_k:
                status = "stable"
                note = f"both passed ({c.pass_count}/{c.k})"
            else:
                status = "stable"
                note = f"both failed ({b.pass_count}/{b.k} -> {c.pass_count}/{c.k})"

        comparisons.append(
            TaskComparison(
                task_id=task_id,
                status=status,
                baseline=b,
                candidate=c,
                is_promoted_regression=is_promoted,
                note=note,
            )
        )
    return comparisons


def check_regression_gate(
    comparisons: Sequence[TaskComparison],
    *,
    promoted_task_ids: Iterable[str] = (),
    fail_on_any_regression: bool = False,
) -> RegressionGateResult:
    promoted_set = set(promoted_task_ids)
    for comp in comparisons:
        if comp.is_promoted_regression:
            promoted_set.add(comp.task_id)

    regressed_promoted: list[str] = []
    other_regressed: list[str] = []
    improved: list[str] = []
    flaky: list[str] = []
    reasons: list[str] = []

    for comp in comparisons:
        if comp.status == "improved":
            improved.append(comp.task_id)
        if comp.status == "flaky" or (comp.candidate and comp.candidate.is_flaky):
            flaky.append(comp.task_id)
        if comp.task_id in promoted_set:
            if comp.status == "regressed" or (comp.candidate is not None and not comp.candidate.pass_pow_k):
                regressed_promoted.append(comp.task_id)
                reasons.append(f"promoted regression task failed pass^k: {comp.task_id} ({comp.note})")
        elif comp.status == "regressed":
            other_regressed.append(comp.task_id)
            if fail_on_any_regression:
                reasons.append(f"task regressed: {comp.task_id} ({comp.note})")

    passed = not regressed_promoted and not (fail_on_any_regression and other_regressed)
    return RegressionGateResult(
        passed=passed,
        promoted_task_ids=sorted(promoted_set),
        regressed_promoted_tasks=sorted(regressed_promoted),
        other_regressed_tasks=sorted(other_regressed),
        improved_tasks=sorted(improved),
        flaky_tasks=sorted(set(flaky)),
        reasons=reasons,
    )
