"""Live experiment assembly, completeness gating, and read-only indexing (stdlib only)."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from .attributor import attribute_divergence
from .diff_engine import diff_traces
from .evalset_manager import (
    evaluate_promotion,
    load_promoted_task_ids,
    promote_case,
    verify_store_integrity,
)
from .io import load_manifest, load_trace, read_json, redact_text, redact_value
from .invariants import (
    check_pair_spikes,
    check_trace_invariants,
    resolve_task_invariants,
)
from .metrics import check_regression_gate, compare_runs, compute_task_metrics
from .schema import (
    AttributionResult,
    ChangeManifest,
    EVAL_SPLITS,
    RegressionGateResult,
    RunResult,
    TaskPassMetrics,
    Trace,
)

META_FILENAME = "experiment.meta.json"
MANIFEST_FILENAME = "manifest.json"
BUNDLE_FILENAME = "experiment.json"
RUNS_DIRNAME = "runs"
RAW_DIRNAME = "raw"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_IGNORED_SUFFIXES = (".tmp", ".part", ".swp", ".bak")
_INFRA_OUTCOMES: frozenset[str] = frozenset(
    {"timeout", "rate_limited", "permission_denied", "disconnected"}
)
_PRIVATE_REASONING_KEYS: frozenset[str] = frozenset(
    {
        "reasoning",
        "reasoning_content",
        "reasoning_details",
        "reasoning_text",
        "reasoning_tokens",
        "reasoningtokens",
        "reasoningcontent",
        "reasoningdetails",
        "thinking",
        "thought",
        "chain_of_thought",
        "private_reasoning",
        "internal_reasoning",
        "hidden_reasoning",
        "thought_signature",
        "signature",
        "encrypted_content",
        "replay",
        "replay_state",
        "replaystate",
        "providerthinkinglevel",
    }
)
_PRIVATE_REASONING_BLOCK_TYPES: frozenset[str] = frozenset(
    {
        "reasoning",
        "thinking",
        "redacted_thinking",
        "thought",
    }
)
_VALID_STATUSES: frozenset[str] = frozenset({"running", "completed", "failed"})


class ExperimentFormatError(ValueError):
    """Raised when an experiment directory or its metadata is malformed."""


def is_safe_identifier(value: str) -> bool:
    """Return True if value is a safe single path segment (no traversal or separators)."""
    if not isinstance(value, str) or not value:
        return False
    if ".." in value or "/" in value or "\\" in value or "\x00" in value:
        return False
    return bool(_SAFE_ID_RE.match(value))


def _is_ignored_filename(name: str) -> bool:
    if name.startswith("."):
        return True
    lower = name.lower()
    return any(lower.endswith(suffix) for suffix in _IGNORED_SUFFIXES)


def _atomic_write_json(path: Path, data: Any, *, redact: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = redact_value(data) if redact else data
    content = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def strip_private_reasoning(value: Any) -> Any:
    """Recursively remove private chain-of-thought, signature, and replay fields."""
    if isinstance(value, dict):
        return {
            str(k): strip_private_reasoning(v)
            for k, v in value.items()
            if str(k).lower() not in _PRIVATE_REASONING_KEYS
        }
    if isinstance(value, list):
        cleaned_list: list[Any] = []
        for item in value:
            if isinstance(item, dict):
                item_type = str(item.get("type") or "").strip().lower()
                if item_type in _PRIVATE_REASONING_BLOCK_TYPES:
                    continue
            cleaned_list.append(strip_private_reasoning(item))
        return cleaned_list
    if isinstance(value, tuple):
        return strip_private_reasoning(list(value))
    return value


def _is_contained_in(target: Path, parent: Path) -> bool:
    try:
        target.relative_to(parent)
        return True
    except ValueError:
        return False


def resolve_experiment_dir(data_dir: str | Path, experiment_id: str) -> Path:
    """Resolve and validate an experiment directory inside data_dir without traversal."""
    if not is_safe_identifier(experiment_id):
        raise ValueError(f"Invalid experiment id: {experiment_id!r}")
    base = Path(data_dir).resolve()
    candidate = base / experiment_id
    if candidate.is_symlink():
        resolved = candidate.resolve()
        if not _is_contained_in(resolved, base) or resolved.parent != base:
            raise ValueError(f"Experiment path escapes data directory: {experiment_id!r}")
        return resolved
    resolved = candidate.resolve()
    if resolved.parent != base or not _is_contained_in(resolved, base):
        raise ValueError(f"Experiment path escapes data directory: {experiment_id!r}")
    if resolved.exists():
        return resolved
    # Fallback: match experiment.meta.json id when folder name differs (e.g. ablation subdirs).
    if base.is_dir():
        for entry in sorted(base.iterdir(), key=lambda p: p.name):
            if _is_ignored_filename(entry.name) or not entry.is_dir() or not is_safe_identifier(entry.name):
                continue
            entry_resolved = entry.resolve()
            if entry_resolved.parent != base or not _is_contained_in(entry_resolved, base):
                continue
            meta_path = entry_resolved / META_FILENAME
            if not meta_path.is_file():
                continue
            try:
                meta = read_json(meta_path)
            except (OSError, ValueError):
                continue
            if isinstance(meta, dict) and meta.get("id") == experiment_id:
                return entry_resolved
    return resolved


def resolve_raw_trace_path(data_dir: str | Path, experiment_id: str, trace_id: str) -> Path:
    """Resolve and validate raw/<trace-id>.jsonl inside an experiment directory."""
    if not is_safe_identifier(trace_id):
        raise ValueError(f"Invalid trace id: {trace_id!r}")
    exp_dir = resolve_experiment_dir(data_dir, experiment_id)
    if not exp_dir.exists() or not exp_dir.is_dir():
        raise FileNotFoundError(f"Experiment not found: {experiment_id}")
    raw_dir = (exp_dir / RAW_DIRNAME).resolve()
    if not _is_contained_in(raw_dir, exp_dir) or raw_dir.parent != exp_dir:
        raise ValueError("Raw trace directory escapes experiment directory")
    raw_path = (raw_dir / f"{trace_id}.jsonl").resolve()
    if not _is_contained_in(raw_path, raw_dir) or raw_path.parent != raw_dir:
        raise ValueError(f"Raw trace path escapes raw directory: {trace_id!r}")
    if not raw_path.exists() or not raw_path.is_file():
        raise FileNotFoundError(f"Raw trace not found: {trace_id}")
    return raw_path


def read_redacted_raw_jsonl(raw_path: Path) -> str:
    """Read raw JSONL safely, redacting secrets and stripping private reasoning fields."""
    lines_out: list[str] = []
    with raw_path.open("r", encoding="utf-8", errors="replace") as handle:
        for idx, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            if idx == 1 and stripped.startswith("\ufeff"):
                stripped = stripped.lstrip("\ufeff")
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                lines_out.append(redact_text(stripped))
                continue
            cleaned = redact_value(strip_private_reasoning(parsed))
            lines_out.append(json.dumps(cleaned, ensure_ascii=False, sort_keys=True))
    return ("\n".join(lines_out) + "\n") if lines_out else ""


def _evaluate_trace_pass(trace: Trace) -> tuple[bool, bool, list[str]]:
    """Return (effective_passed, is_ungraded, contradiction_warnings).

    Never infers passed=True from model final_response or self-report.
    """
    warnings: list[str] = []
    trace_label = trace.trace_id or f"{trace.task_id}:{trace.agent_version}:t{trace.trial_index}"
    grader = trace.metadata.get("grader")
    grader_passed: bool | None = None
    assertion_failed = False

    if isinstance(grader, dict):
        raw_gp = grader.get("passed")
        if isinstance(raw_gp, bool):
            grader_passed = raw_gp
        assertions = grader.get("assertions")
        if isinstance(assertions, list):
            for assertion in assertions:
                if isinstance(assertion, dict) and assertion.get("passed") is False:
                    assertion_failed = True
                    break

    if trace.passed is None:
        warnings.append(
            f"Trace {trace_label} has passed=null (ungraded); treated as failed for gate and never inferred from self-report"
        )
        return False, True, warnings

    if trace.passed is False:
        if grader_passed is True:
            warnings.append(
                f"Trace {trace_label} has passed=false while metadata.grader.passed=true; keeping failed status"
            )
        return False, False, warnings

    # trace.passed is True: verify no error or failed deterministic grader assertion contradicts it.
    effective = True
    if trace.error:
        effective = False
        warnings.append(
            f"Trace {trace_label} has passed=true alongside trace error; overriding to failed for gate"
        )
    if grader_passed is False:
        effective = False
        warnings.append(
            f"Trace {trace_label} has passed=true while metadata.grader.passed=false; overriding to failed for gate"
        )
    if assertion_failed:
        effective = False
        warnings.append(
            f"Trace {trace_label} has passed=true while at least one grader assertion failed; overriding to failed for gate"
        )
    return effective, False, warnings


def _sum_trace_usage(trace: Trace) -> dict[str, int]:
    meta_usage = trace.metadata.get("usage")
    if isinstance(meta_usage, dict) and meta_usage:
        return {
            str(k): int(v)
            for k, v in meta_usage.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
    totals: dict[str, int] = {}
    for event in trace.events:
        for key, value in event.usage.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                totals[str(key)] = totals.get(str(key), 0) + int(value)
    return totals


def _trace_has_infra_signal(trace: Trace) -> tuple[bool, str | None]:
    if trace.error:
        return True, f"trace.error={redact_text(trace.error)}"
    for event in trace.events:
        outcome = str(event.outcome).lower()
        if outcome in _INFRA_OUTCOMES:
            return True, f"event {event.event_id} outcome={outcome}"
    return False, None


def _build_run_result(
    trace: Trace,
    *,
    effective_passed: bool,
    is_regression_task: bool,
) -> RunResult:
    raw_dur = trace.metadata.get("duration_ms")
    duration_ms = raw_dur if isinstance(raw_dur, int) and not isinstance(raw_dur, bool) else None
    if trace.error:
        outcome = "error"
    elif effective_passed:
        outcome = "pass"
    else:
        outcome = "fail"
    return RunResult(
        task_id=trace.task_id,
        agent_version=trace.agent_version,
        trial_index=trace.trial_index,
        passed=effective_passed,
        trace_id=trace.trace_id,
        outcome=outcome,
        error=trace.error,
        duration_ms=duration_ms,
        usage=_sum_trace_usage(trace),
        is_regression_task=is_regression_task,
        metadata={
            "passed_raw": trace.passed,
            "session_id": trace.session_id,
        },
    )


def _group_metrics(runs: list[RunResult]) -> list[TaskPassMetrics]:
    grouped: dict[str, list[RunResult]] = defaultdict(list)
    for run in runs:
        grouped[run.task_id].append(run)
    return [compute_task_metrics(task_id, grouped[task_id]) for task_id in sorted(grouped.keys())]


def _validate_meta(raw: Any, exp_dir: Path) -> tuple[dict[str, Any], list[str]]:
    if not isinstance(raw, dict):
        raise ExperimentFormatError(f"{META_FILENAME} must contain a JSON object in {exp_dir.name}")
    warnings: list[str] = []

    schema_version = raw.get("schema_version")
    if schema_version != 1:
        warnings.append(f"Unexpected schema_version={schema_version!r}; expected 1")

    exp_id = raw.get("id")
    if not isinstance(exp_id, str) or not exp_id.strip():
        raise ExperimentFormatError(f"{META_FILENAME}.id must be a non-empty string")
    if exp_id != exp_dir.name:
        warnings.append(f"Experiment meta id {exp_id!r} differs from directory name {exp_dir.name!r}")

    title = raw.get("title")
    if not isinstance(title, str) or not title.strip():
        warnings.append(f"{META_FILENAME}.title is missing or empty; using id")
        title = exp_id

    created_at = raw.get("created_at")
    if not isinstance(created_at, str) or not created_at.strip():
        warnings.append(f"{META_FILENAME}.created_at is missing or empty")
        created_at = ""

    status = raw.get("status")
    if not isinstance(status, str) or status not in _VALID_STATUSES:
        warnings.append(
            f"{META_FILENAME}.status={status!r} is not one of {sorted(_VALID_STATUSES)}; treating as non-completed"
        )
        status = str(status) if status is not None else "unknown"

    provenance = raw.get("provenance")
    if not isinstance(provenance, dict):
        warnings.append(f"{META_FILENAME}.provenance must be a dict")
        provenance = {}

    config = raw.get("config")
    if not isinstance(config, dict):
        warnings.append(f"{META_FILENAME}.config must be a dict")
        config = {}

    tasks_raw = raw.get("tasks")
    tasks: list[dict[str, Any]] = []
    if not isinstance(tasks_raw, list):
        warnings.append(f"{META_FILENAME}.tasks must be a list")
    else:
        seen_ids: set[str] = set()
        for idx, item in enumerate(tasks_raw):
            if not isinstance(item, dict):
                warnings.append(f"{META_FILENAME}.tasks[{idx}] must be an object; skipped")
                continue
            tid = item.get("id")
            if not isinstance(tid, str) or not tid.strip():
                warnings.append(f"{META_FILENAME}.tasks[{idx}].id must be a non-empty string; skipped")
                continue
            if tid in seen_ids:
                warnings.append(f"Duplicate task id {tid!r} in {META_FILENAME}.tasks")
                continue
            seen_ids.add(tid)
            split = item.get("split", "challenge")
            if split not in EVAL_SPLITS:
                warnings.append(
                    f"Task {tid!r} has unknown split={split!r}; expected one of {EVAL_SPLITS}"
                )
            tasks.append(dict(item))

    return (
        {
            "schema_version": 1 if schema_version is None else schema_version,
            "id": exp_id,
            "title": title,
            "created_at": created_at,
            "status": status,
            "provenance": redact_value(provenance),
            "config": redact_value(config),
            "tasks": redact_value(tasks),
        },
        warnings,
    )


def _select_representative_attribution(
    task_comparisons: list[dict[str, Any]],
    *,
    effective_pass_by_id: dict[str, bool],
    confidence_threshold: float,
) -> tuple[AttributionResult, dict[str, Any]]:
    """Select a conservative AttributionResult across paired trials for a task.

    Any infra_noise across any trial always wins. Otherwise, when baseline-fail ->
    candidate-pass pairs exist, evaluate conservatively over those transition pairs
    so a flaky-baseline pass-vs-pass trial does not mask the behavioral divergence.
    """
    def _from_dict(data: dict[str, Any]) -> AttributionResult:
        return AttributionResult(
            category=str(data.get("category", "unknown")),
            confidence=float(data.get("confidence", 0.0)),
            evidence_event_ids=list(data.get("evidence_event_ids", [])),
            counterfactual_required=bool(data.get("counterfactual_required", True)),
            reasons=list(data.get("reasons", [])),
            candidate_categories=list(data.get("candidate_categories", [])),
        )

    for item in task_comparisons:
        if item["attribution"].get("category") == "infra_noise":
            return _from_dict(item["attribution"]), item

    transition_pairs = [
        item
        for item in task_comparisons
        if not effective_pass_by_id.get(item["baseline_trace_id"], False)
        and effective_pass_by_id.get(item["candidate_trace_id"], False)
    ]
    pool = transition_pairs if transition_pairs else task_comparisons

    for item in pool:
        if item["attribution"].get("category") == "unknown":
            return _from_dict(item["attribution"]), item
    below = [
        item
        for item in pool
        if float(item["attribution"].get("confidence", 0.0)) < confidence_threshold
    ]
    if below:
        chosen = min(below, key=lambda x: float(x["attribution"].get("confidence", 0.0)))
        return _from_dict(chosen["attribution"]), chosen
    chosen = min(
        pool,
        key=lambda x: (float(x["attribution"].get("confidence", 0.0)), int(x["trial_index"])),
    )
    return _from_dict(chosen["attribution"]), chosen


def _load_challenge_assertions(
    task_id: str,
    candidate_traces: list[Trace],
) -> list[dict[str, Any]]:
    for trace in candidate_traces:
        grader = trace.metadata.get("grader")
        if isinstance(grader, dict) and isinstance(grader.get("assertions"), list):
            return list(grader["assertions"])
    return []


def assemble_experiment(
    experiment_dir: str | Path,
    *,
    write: bool = False,
    evalset_dir: str | Path | None = None,
    confidence_threshold: float = 0.7,
    auto_promote: bool = False,
    invariants: dict[str, Any] | None = None,
    fail_on_invariants: bool = False,
) -> dict[str, Any]:
    """Assemble an on-disk live experiment directory into the contract bundle dict."""
    exp_path = Path(experiment_dir).resolve()
    if not exp_path.exists() or not exp_path.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {exp_path}")

    meta_path = exp_path / META_FILENAME
    if not meta_path.exists():
        raise ExperimentFormatError(f"Missing {META_FILENAME} in {exp_path.name}")
    try:
        meta_raw = read_json(meta_path)
    except ValueError as exc:
        raise ExperimentFormatError(f"Malformed {META_FILENAME} in {exp_path.name}: {exc}") from exc

    meta, warnings = _validate_meta(meta_raw, exp_path)
    tasks: list[dict[str, Any]] = meta["tasks"]
    config: dict[str, Any] = meta["config"]
    status: str = meta["status"]

    # Load manifest (optional for assembly, required for strong rule attribution).
    manifest: ChangeManifest | None = None
    manifest_dict: dict[str, Any] | None = None
    manifest_path = exp_path / MANIFEST_FILENAME
    if not manifest_path.exists():
        warnings.append(f"Missing {MANIFEST_FILENAME}; rule attribution ran without declared changes")
    else:
        try:
            manifest = load_manifest(manifest_path)
            manifest_dict = redact_value(manifest.to_dict())
        except (OSError, ValueError) as exc:
            warnings.append(f"Malformed {MANIFEST_FILENAME}: {redact_text(str(exc))}")

    raw_trials = config.get("trials")
    if isinstance(raw_trials, int) and not isinstance(raw_trials, bool) and raw_trials >= 1:
        trials: int | None = raw_trials
    else:
        trials = None
        warnings.append(f"{META_FILENAME}.config.trials must be a positive int; got {raw_trials!r}")

    baseline_version = config.get("baseline_version")
    candidate_version = config.get("candidate_version")
    if not isinstance(baseline_version, str) or not baseline_version.strip():
        if manifest is not None:
            baseline_version = manifest.baseline_version
            warnings.append(f"{META_FILENAME}.config.baseline_version missing; fell back to manifest")
        else:
            baseline_version = ""
            warnings.append(f"{META_FILENAME}.config.baseline_version is missing")
    if not isinstance(candidate_version, str) or not candidate_version.strip():
        if manifest is not None:
            candidate_version = manifest.candidate_version
            warnings.append(f"{META_FILENAME}.config.candidate_version missing; fell back to manifest")
        else:
            candidate_version = ""
            warnings.append(f"{META_FILENAME}.config.candidate_version is missing")
    if baseline_version and candidate_version and baseline_version == candidate_version:
        warnings.append(
            f"baseline_version and candidate_version are identical ({baseline_version!r}); matrix cannot compare versions"
        )
    if manifest is not None:
        if baseline_version and manifest.baseline_version != baseline_version:
            warnings.append(
                f"manifest.baseline_version ({manifest.baseline_version!r}) != config.baseline_version ({baseline_version!r})"
            )
        if candidate_version and manifest.candidate_version != candidate_version:
            warnings.append(
                f"manifest.candidate_version ({manifest.candidate_version!r}) != config.candidate_version ({candidate_version!r})"
            )

    # Load all run files; tolerate concurrent atomic writes and never silently drop invalid files.
    runs_dir = exp_path / RUNS_DIRNAME
    traces: list[Trace] = []
    invalid_run_errors: list[str] = []
    if not runs_dir.exists():
        warnings.append(f"Missing {RUNS_DIRNAME}/ directory; no trace files found")
    elif not runs_dir.is_dir():
        err = f"{RUNS_DIRNAME} is not a directory"
        invalid_run_errors.append(err)
        warnings.append(err)
    else:
        for entry in sorted(runs_dir.iterdir(), key=lambda p: p.name):
            if _is_ignored_filename(entry.name) or entry.suffix.lower() != ".json":
                continue
            if not entry.is_file():
                continue
            if entry.is_symlink():
                resolved_entry = entry.resolve()
                if not _is_contained_in(resolved_entry, exp_path):
                    err = f"Skipped run file {entry.name}: symlink escapes experiment directory"
                    invalid_run_errors.append(err)
                    warnings.append(err)
                    continue
            try:
                loaded = load_trace(entry)
            except FileNotFoundError:
                warnings.append(f"Run file {entry.name} disappeared during read (concurrent atomic update)")
                continue
            except (OSError, ValueError) as exc:
                err = f"Malformed run file {RUNS_DIRNAME}/{entry.name}: {redact_text(str(exc))}"
                invalid_run_errors.append(err)
                warnings.append(err)
                continue
            redacted_dict = redact_value(strip_private_reasoning(loaded.to_dict()))
            if not redacted_dict.get("trace_id"):
                redacted_dict["trace_id"] = entry.stem
                warnings.append(
                    f"Run file {RUNS_DIRNAME}/{entry.name} had empty trace_id; defaulted to {entry.stem!r}"
                )
            traces.append(Trace.from_dict(redacted_dict))

    traces.sort(key=lambda t: (t.task_id, t.trial_index, t.agent_version, t.trace_id))

    # Evaluate pass flags strictly and check infra signals.
    task_split_by_id = {t["id"]: t.get("split", "challenge") for t in tasks}
    effective_pass_by_id: dict[str, bool] = {}
    ungraded_ids: list[str] = []
    infra_error_notes: list[str] = []
    run_results: list[RunResult] = []
    slots: dict[tuple[str, str, int], list[Trace]] = defaultdict(list)

    for trace in traces:
        effective_passed, is_ungraded, pass_warnings = _evaluate_trace_pass(trace)
        warnings.extend(pass_warnings)
        if is_ungraded:
            ungraded_ids.append(trace.trace_id)
        effective_pass_by_id[trace.trace_id] = effective_passed
        has_infra, infra_reason = _trace_has_infra_signal(trace)
        if has_infra and infra_reason:
            note = f"{trace.trace_id} ({trace.task_id}/{trace.agent_version}/t{trace.trial_index}): {infra_reason}"
            infra_error_notes.append(note)
            warnings.append(f"Infra/runtime error detected in {note}")
        slots[(trace.task_id, trace.agent_version, trace.trial_index)].append(trace)

    duplicate_slots: list[str] = []
    for (tid, ver, trial_idx), group in sorted(slots.items()):
        if len(group) > 1:
            msg = (
                f"Duplicate runs ({len(group)}) for task={tid} version={ver} trial={trial_idx}; "
                "collapsed into one statistical trial slot (fail-if-any) and gate blocked"
            )
            duplicate_slots.append(msg)
            warnings.append(msg)
        # Never treat duplicate same (task_id, agent_version, trial_index) as extra statistical trials,
        # and never drop any failed attempt: the slot passes only if every attempt in the slot passed.
        slot_passed = all(effective_pass_by_id[t.trace_id] for t in group)
        representative = next(
            (t for t in group if not effective_pass_by_id[t.trace_id]),
            group[0],
        )
        run_results.append(
            _build_run_result(
                representative,
                effective_passed=slot_passed,
                is_regression_task=task_split_by_id.get(tid) == "regression",
            )
        )

    # Completeness matrix check.
    missing_runs: list[dict[str, Any]] = []
    if tasks and trials is not None and baseline_version and candidate_version:
        expected_versions = (baseline_version, candidate_version)
        for task in tasks:
            tid = task["id"]
            for ver in expected_versions:
                for trial_idx in range(trials):
                    matched = slots.get((tid, ver, trial_idx), [])
                    if not matched:
                        missing_runs.append(
                            {
                                "task_id": tid,
                                "agent_version": ver,
                                "trial_index": trial_idx,
                                "reason": "missing",
                            }
                        )
                    elif any(t.passed is None for t in matched):
                        missing_runs.append(
                            {
                                "task_id": tid,
                                "agent_version": ver,
                                "trial_index": trial_idx,
                                "reason": "missing_passed_status",
                            }
                        )
        expected_task_ids = {t["id"] for t in tasks}
        for (tid, ver, trial_idx) in sorted(slots.keys()):
            if tid not in expected_task_ids:
                warnings.append(f"Unexpected task_id {tid!r} found in runs/ (not listed in meta.tasks)")
            elif ver not in expected_versions:
                warnings.append(f"Unexpected agent_version {ver!r} found in runs/ for task {tid!r}")
            elif not (0 <= trial_idx < trials):
                warnings.append(
                    f"Out-of-range trial_index={trial_idx} found in runs/ for task {tid!r} version={ver!r} (expected 0..{trials - 1})"
                )

    if missing_runs:
        warnings.append(f"Incomplete trial matrix: {len(missing_runs)} missing or ungraded run slot(s)")

    complete = (
        bool(tasks)
        and trials is not None
        and bool(baseline_version)
        and bool(candidate_version)
        and baseline_version != candidate_version
        and not missing_runs
        and not invalid_run_errors
        and not duplicate_slots
        and not ungraded_ids
    )

    # Pair baseline and candidate traces by (task_id, trial_index).
    raw_semantic_keys = config.get("semantic_value_keys")
    extra_semantic_keys: tuple[str, ...] = ()
    if raw_semantic_keys is not None:
        if isinstance(raw_semantic_keys, list) and all(isinstance(k, str) and k.strip() for k in raw_semantic_keys):
            extra_semantic_keys = tuple(k.strip().lower() for k in raw_semantic_keys)
        else:
            warnings.append(f"{META_FILENAME}.config.semantic_value_keys must be a list of non-empty strings")

    pair_keys = sorted({(t.task_id, t.trial_index) for t in traces})
    comparisons: list[dict[str, Any]] = []
    comparisons_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    infra_attribution_notes: list[str] = []
    blocking_invariant_notes: list[str] = []
    diagnostics_summary = {
        "repeat_loop_count": 0,
        "step_spike_count": 0,
        "usage_spike_count": 0,
        "invariant_warning_count": 0,
        "invariant_blocking_failure_count": 0,
    }

    if baseline_version and candidate_version and baseline_version != candidate_version:
        for tid, trial_idx in pair_keys:
            base_candidates = slots.get((tid, baseline_version, trial_idx), [])
            cand_candidates = slots.get((tid, candidate_version, trial_idx), [])
            if not base_candidates or not cand_candidates:
                continue
            base_trace = base_candidates[0]
            cand_trace = cand_candidates[0]
            diff = diff_traces(
                base_trace,
                cand_trace,
                context_window=2,
                extra_semantic_keys=extra_semantic_keys,
            )
            attribution = attribute_divergence(diff, manifest)
            task_rules = resolve_task_invariants(invariants, tid)
            inv_checks = check_trace_invariants(
                cand_trace,
                rules=task_rules,
                extra_semantic_keys=extra_semantic_keys,
                force_blocking=fail_on_invariants,
            )
            spike_checks = check_pair_spikes(
                base_trace,
                cand_trace,
                force_blocking=fail_on_invariants,
            )
            for check in (*inv_checks, *spike_checks):
                if check["passed"]:
                    continue
                if check["name"] == "repeat_tool_loop":
                    diagnostics_summary["repeat_loop_count"] += 1
                elif check["name"] == "step_count_spike":
                    diagnostics_summary["step_spike_count"] += 1
                elif check["name"] == "token_usage_spike":
                    diagnostics_summary["usage_spike_count"] += 1
                if check["blocking"]:
                    diagnostics_summary["invariant_blocking_failure_count"] += 1
                    blocking_invariant_notes.append(
                        f"{tid}/t{trial_idx} ({cand_trace.trace_id}): {check['name']} - {check['message']}"
                    )
                else:
                    diagnostics_summary["invariant_warning_count"] += 1
            if attribution.category == "infra_noise":
                infra_attribution_notes.append(
                    f"{tid}/t{trial_idx} ({base_trace.trace_id} vs {cand_trace.trace_id}): "
                    + "; ".join(attribution.reasons)
                )
            entry = {
                "task_id": tid,
                "trial_index": trial_idx,
                "baseline_trace_id": base_trace.trace_id,
                "candidate_trace_id": cand_trace.trace_id,
                "diff": redact_value(diff.to_dict()),
                "attribution": redact_value(attribution.to_dict()),
                "invariants": redact_value(inv_checks),
                "spike_alerts": redact_value(spike_checks),
                "causal_status": "unverified",
            }
            comparisons.append(entry)
            comparisons_by_task[tid].append(entry)

    # Compute Pass^k metrics and strict regression gate using existing core APIs.
    baseline_runs = [r for r in run_results if baseline_version and r.agent_version == baseline_version]
    candidate_runs = [r for r in run_results if candidate_version and r.agent_version == candidate_version]
    baseline_metrics = _group_metrics(baseline_runs)
    candidate_metrics = _group_metrics(candidate_runs)
    baseline_metrics_by_task = {m.task_id: m for m in baseline_metrics}
    candidate_metrics_by_task = {m.task_id: m for m in candidate_metrics}

    promoted_task_ids = [t["id"] for t in tasks if t.get("split") == "regression"]
    if evalset_dir is not None:
        try:
            promoted_task_ids.extend(load_promoted_task_ids(evalset_dir))
        except (OSError, ValueError) as exc:
            warnings.append(f"Failed to read evalset_dir for promoted tasks: {redact_text(str(exc))}")
    promoted_task_ids = sorted(set(promoted_task_ids))

    task_comps = compare_runs(baseline_runs, candidate_runs, promoted_task_ids=promoted_task_ids)
    raw_gate = check_regression_gate(
        task_comps,
        promoted_task_ids=promoted_task_ids,
        fail_on_any_regression=True,
    )

    gate_reasons = list(raw_gate.reasons)
    if status != "completed":
        gate_reasons.append(f"experiment status is {status!r}; gate requires 'completed'")
    if not tasks:
        gate_reasons.append("experiment defines no tasks")
    if trials is None:
        gate_reasons.append("experiment config.trials is missing or invalid")
    if not baseline_version or not candidate_version or baseline_version == candidate_version:
        gate_reasons.append("baseline_version and candidate_version must be distinct non-empty strings")
    if missing_runs:
        gate_reasons.append(f"incomplete trial matrix: {len(missing_runs)} missing or ungraded run slot(s)")
    if invalid_run_errors:
        gate_reasons.append(f"malformed run file(s) present: {len(invalid_run_errors)}")
    if duplicate_slots:
        gate_reasons.append(f"duplicate trial slot(s) present: {len(duplicate_slots)}")
    if infra_error_notes:
        gate_reasons.append(
            f"infrastructure/runtime error(s) detected in {len(infra_error_notes)} trace(s)"
        )
    if infra_attribution_notes:
        gate_reasons.append(
            f"infra_noise attribution detected in {len(infra_attribution_notes)} comparison(s)"
        )
    if blocking_invariant_notes:
        gate_reasons.append(
            f"blocking invariant/diagnostic failure(s): {len(blocking_invariant_notes)}"
        )

    gate = RegressionGateResult(
        passed=raw_gate.passed and not gate_reasons,
        promoted_task_ids=raw_gate.promoted_task_ids,
        regressed_promoted_tasks=raw_gate.regressed_promoted_tasks,
        other_regressed_tasks=raw_gate.other_regressed_tasks,
        improved_tasks=raw_gate.improved_tasks,
        flaky_tasks=raw_gate.flaky_tasks,
        reasons=gate_reasons,
    )

    # Promotion eligibility (and optional side-effect promotion only when explicitly requested).
    promotions: list[dict[str, Any]] = []
    for task in tasks:
        if task.get("split") != "challenge":
            continue
        tid = task["id"]
        b_m = baseline_metrics_by_task.get(tid)
        c_m = candidate_metrics_by_task.get(tid)
        paired = comparisons_by_task.get(tid, [])
        if b_m is None or c_m is None or not paired:
            promotions.append(
                {
                    "task_id": tid,
                    "case_id": f"reg-{meta['id']}-{tid}",
                    "eligible": False,
                    "promoted": False,
                    "status": "blocked",
                    "reason_codes": ["INCOMPLETE_TASK_RUNS"],
                    "reasons": ["baseline/candidate traces or paired comparisons are missing for this task"],
                    "causal_status": "unverified",
                    "counterfactual_required": True,
                }
            )
            continue

        rep_attr, rep_comp = _select_representative_attribution(
            paired,
            effective_pass_by_id=effective_pass_by_id,
            confidence_threshold=confidence_threshold,
        )
        eligible, codes, reasons = evaluate_promotion(
            baseline_metrics=b_m,
            candidate_metrics=c_m,
            attribution=rep_attr,
            regression_gate=gate,
            confidence_threshold=confidence_threshold,
        )
        if not complete and "INCOMPLETE_MATRIX" not in codes:
            eligible = False
            codes.append("INCOMPLETE_MATRIX")
            reasons.append("experiment trial matrix is incomplete")

        case_id = f"reg-{meta['id']}-{tid}"
        promo_entry: dict[str, Any] = {
            "task_id": tid,
            "case_id": case_id,
            "eligible": eligible,
            "promoted": False,
            "status": "eligible" if eligible else "blocked",
            "reason_codes": codes,
            "reasons": reasons,
            "attribution_category": rep_attr.category,
            "attribution_confidence": rep_attr.confidence,
            "source_trace_id": rep_comp["baseline_trace_id"],
            "counterfactual_required": True,
            "causal_status": "unverified",
        }

        if auto_promote and eligible and evalset_dir is not None:
            cand_traces = [
                t for t in traces if t.task_id == tid and t.agent_version == candidate_version
            ]
            base_trace = next(
                (t for t in traces if t.trace_id == rep_comp["baseline_trace_id"]),
                None,
            )
            cand_trace = next(
                (t for t in traces if t.trace_id == rep_comp["candidate_trace_id"]),
                None,
            )
            if base_trace is not None and cand_trace is not None:
                diff = diff_traces(base_trace, cand_trace, context_window=2)
                decision = promote_case(
                    store_dir=evalset_dir,
                    case_id=case_id,
                    task_id=tid,
                    case_input={
                        "task_id": tid,
                        "title": task.get("title", ""),
                        "description": task.get("description", ""),
                        "input": base_trace.metadata.get("input", {}),
                    },
                    expected_assertions=_load_challenge_assertions(tid, cand_traces),
                    source_trace_id=base_trace.trace_id,
                    first_divergence=diff.first_divergence,
                    attribution=rep_attr,
                    baseline_metrics=b_m,
                    candidate_metrics=c_m,
                    regression_gate=gate,
                    confidence_threshold=confidence_threshold,
                    metadata={
                        "experiment_id": meta["id"],
                        "provenance": meta["provenance"],
                    },
                )
                ok_store, store_errors = verify_store_integrity(evalset_dir)
                promo_entry["promoted"] = bool(decision.promoted and ok_store)
                promo_entry["status"] = "promoted" if promo_entry["promoted"] else "blocked"
                promo_entry["revision"] = decision.revision
                promo_entry["digest"] = decision.digest
                promo_entry["duplicate_skipped"] = decision.duplicate_skipped
                promo_entry["reason_codes"] = list(decision.reason_codes)
                promo_entry["reasons"] = list(decision.reasons)
                promo_entry["causal_status"] = decision.causal_status
                promo_entry["store_integrity_ok"] = ok_store
                if store_errors:
                    promo_entry["store_integrity_errors"] = store_errors
        promotions.append(promo_entry)

    # Langfuse upload summary.
    uploaded_count = 0
    failed_count = 0
    pending_count = 0
    for trace in traces:
        lf = trace.metadata.get("langfuse")
        if isinstance(lf, dict):
            if lf.get("uploaded") is True and not lf.get("error"):
                uploaded_count += 1
            elif lf.get("error") or lf.get("uploaded") is False:
                failed_count += 1
            else:
                pending_count += 1
        else:
            pending_count += 1

    bundle: dict[str, Any] = {
        "schema_version": 1,
        "id": meta["id"],
        "title": meta["title"],
        "created_at": meta["created_at"],
        "status": status,
        "provenance": meta["provenance"],
        "config": config,
        "tasks": tasks,
        "manifest": manifest_dict,
        "runs": [t.to_dict() for t in traces],
        "comparisons": comparisons,
        "metrics": {
            "baseline": [m.to_dict() for m in baseline_metrics],
            "candidate": [m.to_dict() for m in candidate_metrics],
            "comparisons": [c.to_dict() for c in task_comps],
            "gate": gate.to_dict(),
            "complete": complete,
            "missing_runs": missing_runs,
        },
        "promotions": promotions,
        "diagnostics_summary": diagnostics_summary,
        "langfuse": {
            "uploaded_count": uploaded_count,
            "failed_count": failed_count,
            "pending_count": pending_count,
        },
        "warnings": [redact_text(w) for w in warnings],
    }

    if write:
        _atomic_write_json(exp_path / BUNDLE_FILENAME, bundle, redact=True)
    return bundle


def list_experiments(data_dir: str | Path) -> list[dict[str, Any]]:
    """Summarize all experiments found under data_dir without falling back to fixtures."""
    base = Path(data_dir).resolve()
    if not base.exists() or not base.is_dir():
        return []

    summaries: list[dict[str, Any]] = []
    for entry in sorted(base.iterdir(), key=lambda p: p.name):
        if _is_ignored_filename(entry.name) or not entry.is_dir():
            continue
        if not is_safe_identifier(entry.name):
            continue
        if entry.is_symlink() and not _is_contained_in(entry.resolve(), base):
            continue
        meta_path = entry / META_FILENAME
        if not meta_path.exists():
            continue
        try:
            bundle = assemble_experiment(entry, write=False)
        except (OSError, ValueError) as exc:
            summaries.append(
                {
                    "id": entry.name,
                    "title": entry.name,
                    "created_at": "",
                    "status": "error",
                    "model": None,
                    "run_count": 0,
                    "pass_count": 0,
                    "expected_run_count": 0,
                    "gate_passed": False,
                    "error": redact_text(str(exc)),
                }
            )
            continue

        cfg = bundle.get("config") or {}
        trials = cfg.get("trials")
        trials_int = trials if isinstance(trials, int) and not isinstance(trials, bool) and trials >= 1 else 0
        expected_run_count = len(bundle.get("tasks") or []) * 2 * trials_int
        pass_count = 0
        for run_dict in bundle.get("runs") or []:
            trace = Trace.from_dict(run_dict)
            effective_passed, _, _ = _evaluate_trace_pass(trace)
            if effective_passed:
                pass_count += 1
        provenance = bundle.get("provenance") or {}
        summaries.append(
            {
                "id": bundle["id"],
                "title": bundle["title"],
                "created_at": bundle["created_at"],
                "status": bundle["status"],
                "model": provenance.get("model") if isinstance(provenance, dict) else None,
                "run_count": len(bundle.get("runs") or []),
                "pass_count": pass_count,
                "expected_run_count": expected_run_count,
                "gate_passed": bool(bundle["metrics"]["gate"]["passed"]),
            }
        )

    summaries.sort(key=lambda item: (item.get("created_at") or "", item.get("id") or ""), reverse=True)
    return summaries
