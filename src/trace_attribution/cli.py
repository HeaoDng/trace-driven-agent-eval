"""CLI entrypoint: compare, promote, check-regression, import-langfuse, import-agent, assemble, serve, upload-langfuse, demo."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from .ablation import AblationError, VALID_RUNNERS, format_ablation_table
from .agent_adapter import SUPPORTED_AGENT_SOURCES, load_agent_trace
from .attributor import attribute_divergence
from .diff_engine import diff_traces
from .evalset_manager import load_promoted_task_ids, promote_case, verify_store_integrity
from .experiments import assemble_experiment
from .io import load_manifest, load_run_results, load_trace, read_json, redact_value, write_json
from .invariants import (
    check_pair_spikes,
    check_trace_invariants,
    load_invariants_config,
    resolve_task_invariants,
)
from .langfuse_adapter import load_langfuse_trace
from .langfuse_live import LangfuseError, upload_experiment
from .metrics import check_regression_gate, compare_runs, compute_task_metrics
from .web_server import serve_forever


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    safe_payload = redact_value(payload)
    if as_json:
        print(json.dumps(safe_payload, ensure_ascii=False, indent=2, sort_keys=True))
        return
    for key, value in safe_payload.items():
        if isinstance(value, (dict, list)):
            print(f"{key}: {json.dumps(value, ensure_ascii=False, indent=2)}")
        else:
            print(f"{key}: {value}")


def _parse_promoted_arg(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


_ATTRIBUTION_NOTE = (
    "Rule-based attribution reports evidence consistent with declared changes; "
    "confidence is rule-match confidence, not causal probability."
)
_CAUSAL_NOTE = (
    "Passing pass^k promotes this task as a behavioral regression sample; "
    "causality remains unverified until counterfactual/ablation experiments run."
)


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline = load_trace(args.baseline)
    candidate = load_trace(args.candidate)
    manifest = load_manifest(args.manifest) if args.manifest else None
    extra_keys = _parse_promoted_arg(args.semantic_keys)
    diff = diff_traces(
        baseline,
        candidate,
        context_window=args.context_window,
        extra_semantic_keys=extra_keys,
    )
    attribution = attribute_divergence(diff, manifest)
    invariants_cfg = load_invariants_config(args.invariants) if args.invariants else None
    task_rules = resolve_task_invariants(invariants_cfg, diff.task_id)
    inv_checks = check_trace_invariants(
        candidate,
        rules=task_rules,
        extra_semantic_keys=extra_keys,
        force_blocking=args.fail_on_invariants,
    )
    spike_checks = check_pair_spikes(
        baseline,
        candidate,
        force_blocking=args.fail_on_invariants,
    )
    blocking_failed = any(
        not item["passed"] and item["blocking"]
        for item in (*inv_checks, *spike_checks)
    )

    report: dict[str, Any] = {
        "task_id": diff.task_id,
        "baseline_version": diff.baseline_version,
        "candidate_version": diff.candidate_version,
        "identical": diff.identical,
        "added_count": len(diff.added),
        "removed_count": len(diff.removed),
        "changed_count": len(diff.changed),
        "first_divergence": diff.first_divergence.to_dict() if diff.first_divergence else None,
        "first_behavioral_divergence": (
            diff.first_behavioral_divergence.to_dict() if diff.first_behavioral_divergence else None
        ),
        "environment_diffs": diff.environment_diffs,
        "final_state_diffs": diff.final_state_diffs,
        "attribution_method": "rule_based_matching",
        "attribution_note": _ATTRIBUTION_NOTE,
        "causal_status": "unverified",
        "attribution": attribution.to_dict(),
        "invariants": inv_checks,
        "spike_alerts": spike_checks,
    }
    if args.baseline_runs and args.candidate_runs:
        base_runs = load_run_results(args.baseline_runs)
        cand_runs = load_run_results(args.candidate_runs)
        report["metrics_comparison"] = [c.to_dict() for c in compare_runs(base_runs, cand_runs)]

    _emit(report, args.json)
    return 1 if blocking_failed else 0


def _cmd_check_regression(args: argparse.Namespace) -> int:
    base_runs = load_run_results(args.baseline_runs)
    cand_runs = load_run_results(args.candidate_runs)
    promoted = _parse_promoted_arg(args.promoted_tasks)
    if args.evalset_dir:
        promoted.extend(load_promoted_task_ids(args.evalset_dir))
    comparisons = compare_runs(base_runs, cand_runs, promoted_task_ids=promoted)
    gate = check_regression_gate(
        comparisons,
        promoted_task_ids=promoted,
        fail_on_any_regression=args.fail_on_any_regression,
    )
    payload = {
        "gate": gate.to_dict(),
        "comparisons": [c.to_dict() for c in comparisons],
    }
    _emit(payload, args.json)
    return 0 if gate.passed else 1


def _cmd_promote(args: argparse.Namespace) -> int:
    baseline = load_trace(args.baseline)
    candidate = load_trace(args.candidate)
    manifest = load_manifest(args.manifest)
    base_runs = load_run_results(args.baseline_runs)
    cand_runs = load_run_results(args.candidate_runs)

    task_id = args.task_id or candidate.task_id
    base_task_runs = [r for r in base_runs if r.task_id == task_id]
    cand_task_runs = [r for r in cand_runs if r.task_id == task_id]
    base_metrics = compute_task_metrics(task_id, base_task_runs)
    cand_metrics = compute_task_metrics(task_id, cand_task_runs)

    promoted = load_promoted_task_ids(args.evalset_dir)
    promoted.extend(_parse_promoted_arg(args.promoted_tasks))
    comparisons = compare_runs(base_runs, cand_runs, promoted_task_ids=promoted)
    gate = check_regression_gate(
        comparisons,
        promoted_task_ids=promoted,
        fail_on_any_regression=args.fail_on_any_regression,
    )

    diff = diff_traces(
        baseline,
        candidate,
        context_window=args.context_window,
        extra_semantic_keys=_parse_promoted_arg(args.semantic_keys),
    )
    attribution = attribute_divergence(diff, manifest)

    if args.challenge_case:
        challenge = read_json(args.challenge_case)
        case_input = challenge.get("input", {})
        assertions = challenge.get("expected_assertions", [])
        case_id = args.case_id or challenge.get("case_id", f"reg-{task_id}")
    else:
        case_input = json.loads(args.input_json) if args.input_json else {"task_id": task_id}
        assertions = json.loads(args.assertions_json) if args.assertions_json else []
        case_id = args.case_id or f"reg-{task_id}"

    decision = promote_case(
        store_dir=args.evalset_dir,
        case_id=case_id,
        task_id=task_id,
        case_input=case_input,
        expected_assertions=assertions,
        source_trace_id=baseline.trace_id or f"{baseline.task_id}:{baseline.agent_version}",
        first_divergence=diff.first_divergence,
        attribution=attribution,
        baseline_metrics=base_metrics,
        candidate_metrics=cand_metrics,
        regression_gate=gate,
        confidence_threshold=args.threshold,
    )
    ok, integrity_errors = verify_store_integrity(args.evalset_dir)
    if not decision.promoted:
        promotion_outcome = "promotion blocked"
    elif decision.duplicate_skipped:
        promotion_outcome = (
            "behavioral regression sample already present "
            "(duplicate skipped; causal verification unverified)"
        )
    else:
        promotion_outcome = "behavioral regression sample promoted (causal verification unverified)"
    payload = {
        "attribution_method": "rule_based_matching",
        "attribution_note": _ATTRIBUTION_NOTE,
        "attribution": attribution.to_dict(),
        "regression_gate": gate.to_dict(),
        "promotion_outcome": promotion_outcome,
        "causal_status": decision.causal_status,
        "causal_note": _CAUSAL_NOTE,
        "promotion": decision.to_dict(),
        "store_integrity_ok": ok,
        "store_integrity_errors": integrity_errors,
    }
    _emit(payload, args.json)
    return 0 if (decision.promoted and ok) else 2


def _cmd_import_langfuse(args: argparse.Namespace) -> int:
    if args.passed:
        passed: bool | None = True
    elif args.failed:
        passed = False
    else:
        passed = None

    trace = load_langfuse_trace(
        args.input,
        task_id=args.task_id,
        agent_version=args.agent_version,
        passed=passed,
        trial_index=args.trial_index,
        redact=True,
    )
    payload = trace.to_dict()
    if args.output:
        out_path = write_json(args.output, payload, redact=True)
        summary = {
            "output": str(out_path),
            "export_format": trace.metadata.get("langfuse", {}).get("export_format"),
            "trace_id": trace.trace_id,
            "task_id": trace.task_id,
            "agent_version": trace.agent_version,
            "event_count": len(trace.events),
            "passed": trace.passed,
            "redacted": True,
        }
        _emit(summary, args.json)
        return 0

    _emit(payload, as_json=True)
    return 0


def _cmd_import_agent(args: argparse.Namespace) -> int:
    if args.passed:
        passed: bool | None = True
    elif args.failed:
        passed = False
    else:
        passed = None

    try:
        trace = load_agent_trace(
            args.input,
            source=args.source,
            task_id=args.task_id,
            agent_version=args.agent_version,
            passed=passed,
            trial_index=args.trial_index,
            redact=True,
        )
    except (OSError, ValueError) as exc:
        if args.json:
            _emit({"error": str(exc)}, as_json=True)
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    payload = trace.to_dict()
    if args.output:
        out_path = write_json(args.output, payload, redact=True)
        lf_meta = trace.metadata.get("langfuse")
        adapter_meta = trace.metadata.get("adapter")
        if isinstance(lf_meta, dict):
            summary: dict[str, Any] = {
                "output": str(out_path),
                "source": "langfuse",
                "export_format": lf_meta.get("export_format"),
                "trace_id": trace.trace_id,
                "task_id": trace.task_id,
                "agent_version": trace.agent_version,
                "event_count": len(trace.events),
                "passed": trace.passed,
                "redacted": True,
            }
        else:
            summary = {
                "output": str(out_path),
                "source": adapter_meta.get("source") if isinstance(adapter_meta, dict) else "codex",
                "input_format": adapter_meta.get("input_format") if isinstance(adapter_meta, dict) else None,
                "trace_id": trace.trace_id,
                "task_id": trace.task_id,
                "agent_version": trace.agent_version,
                "event_count": len(trace.events),
                "unknown_event_count": (
                    adapter_meta.get("unknown_event_count", 0) if isinstance(adapter_meta, dict) else 0
                ),
                "passed": trace.passed,
                "redacted": True,
            }
        _emit(summary, args.json)
        return 0

    _emit(payload, as_json=True)
    return 0


def _cmd_assemble(args: argparse.Namespace) -> int:
    if args.promote and not args.evalset_dir:
        _emit({"error": "--promote requires --evalset-dir"}, args.json)
        return 1
    try:
        invariants_cfg = load_invariants_config(args.invariants) if args.invariants else None
        bundle = assemble_experiment(
            args.experiment_dir,
            write=args.write,
            evalset_dir=args.evalset_dir,
            confidence_threshold=args.threshold,
            auto_promote=args.promote,
            invariants=invariants_cfg,
            fail_on_invariants=args.fail_on_invariants,
        )
    except (OSError, ValueError) as exc:
        _emit({"error": str(exc)}, args.json)
        return 1
    _emit(bundle, args.json)
    if args.strict and not bundle["metrics"]["gate"]["passed"]:
        return 1
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        serve_forever(args.data_dir, host=args.host, port=args.port)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_upload_langfuse(args: argparse.Namespace) -> int:
    try:
        summary = upload_experiment(
            args.experiment_dir,
            verify=args.verify,
            verify_retries=args.verify_retries,
            verify_delay_s=args.verify_delay,
            update_metadata=not args.no_update_metadata,
            export_dir=args.export_dir,
            timeout=args.timeout,
        )
    except (LangfuseError, OSError, ValueError) as exc:
        _emit({"status": "error", "error": str(exc)}, args.json)
        return 1
    _emit(summary, args.json)
    if summary.get("status") == "no_traces":
        return 2
    if summary.get("failed_count", 0) > 0:
        return 1
    if args.verify and summary.get("verified_count", 0) != summary.get("trace_count", 0):
        return 1
    return 0


def _default_fixtures_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "examples" / "fixtures"


def _cmd_ablate(args: argparse.Namespace) -> int:
    from .live_runner import DEFAULT_MAX_TOKENS, DEFAULT_TIMEOUT_SECONDS, run_ablation_experiment

    task_ids = [part.strip() for part in args.tasks.split(",") if part.strip()] if args.tasks else None
    enable_rows = (
        [part.strip() for part in args.enable_dsh_rows.split(",") if part.strip()]
        if args.enable_dsh_rows
        else None
    )
    try:
        summary = run_ablation_experiment(
            output_dir=Path(args.output_dir),
            tasks_file=args.tasks_file,
            ablate_raw=list(args.ablate or []),
            runner=args.runner,
            cmd_template=args.cmd_template,
            version_key=args.version,
            task_ids=task_ids,
            trials=args.trials,
            model=args.model,
            max_tokens=args.max_tokens if args.max_tokens is not None else DEFAULT_MAX_TOKENS,
            timeout_seconds=args.timeout_seconds if args.timeout_seconds is not None else DEFAULT_TIMEOUT_SECONDS,
            enable_dsh_rows=enable_rows,
            dsh_exe=args.dsh_exe,
            dsh_entry=args.dsh_entry,
            dsh_cmd=args.dsh_cmd,
            keep_sandbox=args.keep_sandbox,
            title=args.title,
        )
    except (AblationError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(redact_value(summary), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(format_ablation_table(summary))
        print(f"\nsummary: {Path(args.output_dir) / 'ablation-summary.json'}")
    return 0 if summary.get("status", "completed") == "completed" else 1


def _cmd_demo(args: argparse.Namespace) -> int:
    fixtures = _default_fixtures_dir()
    baseline = load_trace(fixtures / "refund_baseline_trace.json")
    candidate = load_trace(fixtures / "refund_candidate_trace.json")
    manifest = load_manifest(fixtures / "refund_change_manifest.json")
    base_runs = load_run_results(fixtures / "refund_baseline_runs.jsonl")
    cand_runs = load_run_results(fixtures / "refund_candidate_runs.jsonl")
    challenge = read_json(fixtures / "refund_challenge_case.json")

    diff = diff_traces(baseline, candidate, context_window=2)
    attribution = attribute_divergence(diff, manifest)
    comparisons = compare_runs(base_runs, cand_runs)
    gate = check_regression_gate(comparisons)

    task_id = candidate.task_id
    base_metrics = compute_task_metrics(task_id, [r for r in base_runs if r.task_id == task_id])
    cand_metrics = compute_task_metrics(task_id, [r for r in cand_runs if r.task_id == task_id])

    def _run_promote(target_dir: Path) -> dict[str, Any]:
        decision = promote_case(
            store_dir=target_dir,
            case_id=challenge["case_id"],
            task_id=task_id,
            case_input=challenge["input"],
            expected_assertions=challenge["expected_assertions"],
            source_trace_id=baseline.trace_id,
            first_divergence=diff.first_divergence,
            attribution=attribution,
            baseline_metrics=base_metrics,
            candidate_metrics=cand_metrics,
            regression_gate=gate,
            confidence_threshold=0.7,
            metadata={"demo": True},
        )
        ok, integrity_errors = verify_store_integrity(target_dir)
        return {
            "store_dir": str(target_dir),
            "decision": decision.to_dict(),
            "store_integrity_ok": ok,
            "store_integrity_errors": integrity_errors,
        }

    if args.output_dir:
        promo_bundle = _run_promote(Path(args.output_dir))
    else:
        with tempfile.TemporaryDirectory(prefix="trace-attribution-demo-") as tmp:
            promo_bundle = _run_promote(Path(tmp))

    dec = promo_bundle["decision"]
    report = {
        "scenario": "duplicate-refund-fix (v1.0.0 -> v1.1.0)",
        "attribution_method": "rule_based_matching",
        "attribution_note": _ATTRIBUTION_NOTE,
        "causal_status": dec["causal_status"],
        "causal_note": _CAUSAL_NOTE,
        "diff_summary": {
            "task_id": diff.task_id,
            "added": len(diff.added),
            "removed": len(diff.removed),
            "changed": len(diff.changed),
            "first_divergence": diff.first_divergence.to_dict() if diff.first_divergence else None,
            "final_state_diffs": diff.final_state_diffs,
        },
        "attribution": attribution.to_dict(),
        "metrics": [c.to_dict() for c in comparisons],
        "regression_gate": gate.to_dict(),
        "promotion": promo_bundle,
    }
    if args.json:
        _emit(report, as_json=True)
        return 0

    print("=== Trace Attribution Demo: duplicate-refund-fix (v1.0.0 -> v1.1.0) ===")
    print(f"Task: {diff.task_id}")
    print(f"Diff counts: added={len(diff.added)}, removed={len(diff.removed)}, changed={len(diff.changed)}")
    if diff.first_divergence:
        print(f"First divergence: {diff.first_divergence.summary}")
    print(f"Final state diff: {json.dumps(diff.final_state_diffs, ensure_ascii=False)}")
    print(
        f"Rule-based attribution (evidence consistent with declared changes): "
        f"category={attribution.category}, rule_match_confidence={attribution.confidence:.2f} "
        f"(not causal probability), counterfactual_required={attribution.counterfactual_required}, "
        f"evidence={attribution.evidence_event_ids}"
    )
    for reason in attribution.reasons:
        print(f"  - {reason}")
    print("\nCross-task Pass^k comparison:")
    for comp in comparisons:
        b = comp.baseline
        c = comp.candidate
        b_str = f"{b.pass_count}/{b.k} (pass^k={b.pass_pow_k})" if b else "N/A"
        c_str = f"{c.pass_count}/{c.k} (pass^k={c.pass_pow_k})" if c else "N/A"
        print(f"  - {comp.task_id}: {comp.status} | {b_str} -> {c_str} | {comp.note}")
    print(f"Regression gate passed: {gate.passed}")
    print(
        f"\nRegression sample promotion: promoted={dec['promoted']}, revision={dec['revision']}, "
        f"digest={dec['digest']}, integrity_ok={promo_bundle['store_integrity_ok']}"
    )
    print(
        f"Causal verification status: causal_status={dec['causal_status']} "
        "(regression promotion accepts a stabilized behavioral sample; "
        "counterfactual/ablation experiment is still required to verify causality)"
    )
    if dec.get("case"):
        print(f"Redacted case input: {json.dumps(dec['case']['input'], ensure_ascii=False)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trace-attribution",
        description="Trace-level rule-based upgrade attribution, Pass^k regression gating, and behavioral evalset promotion.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cmp = sub.add_parser(
        "compare",
        help="Compare baseline and candidate traces and run rule-based attribution.",
    )
    p_cmp.add_argument("--baseline", required=True)
    p_cmp.add_argument("--candidate", required=True)
    p_cmp.add_argument("--manifest")
    p_cmp.add_argument("--baseline-runs")
    p_cmp.add_argument("--candidate-runs")
    p_cmp.add_argument("--context-window", type=int, default=2)
    p_cmp.add_argument(
        "--semantic-keys",
        help="Optional comma-separated extra key names preserved verbatim during diff normalization (e.g. ticket_id,pr_number).",
    )
    p_cmp.add_argument("--invariants", help="Optional JSON file declaring trajectory invariants.")
    p_cmp.add_argument(
        "--fail-on-invariants",
        action="store_true",
        help="Exit 1 when any invariant check, loop check, or spike alert fails.",
    )
    p_cmp.add_argument("--json", action="store_true")
    p_cmp.set_defaults(func=_cmd_compare)

    p_reg = sub.add_parser("check-regression", help="Compute Pass^k metrics and run regression gate.")
    p_reg.add_argument("--baseline-runs", required=True)
    p_reg.add_argument("--candidate-runs", required=True)
    p_reg.add_argument("--evalset-dir")
    p_reg.add_argument("--promoted-tasks")
    p_reg.add_argument("--fail-on-any-regression", action="store_true")
    p_reg.add_argument("--json", action="store_true")
    p_reg.set_defaults(func=_cmd_check_regression)

    p_pro = sub.add_parser(
        "promote",
        help="Promote a pass^k-stabilized challenge case as a behavioral regression sample (causal_status=unverified).",
    )
    p_pro.add_argument("--baseline", required=True)
    p_pro.add_argument("--candidate", required=True)
    p_pro.add_argument("--manifest", required=True)
    p_pro.add_argument("--baseline-runs", required=True)
    p_pro.add_argument("--candidate-runs", required=True)
    p_pro.add_argument("--evalset-dir", required=True)
    p_pro.add_argument("--task-id")
    p_pro.add_argument("--case-id")
    p_pro.add_argument("--challenge-case")
    p_pro.add_argument("--input-json")
    p_pro.add_argument("--assertions-json")
    p_pro.add_argument("--promoted-tasks")
    p_pro.add_argument("--threshold", type=float, default=0.7)
    p_pro.add_argument("--context-window", type=int, default=2)
    p_pro.add_argument(
        "--semantic-keys",
        help="Optional comma-separated extra key names preserved verbatim during diff normalization (e.g. ticket_id,pr_number).",
    )
    p_pro.add_argument("--fail-on-any-regression", action="store_true")
    p_pro.add_argument("--json", action="store_true")
    p_pro.set_defaults(func=_cmd_promote)

    p_lf = sub.add_parser(
        "import-langfuse",
        help="Convert a local Langfuse UI trace JSON or Observations API v2 page JSON to redacted Trace JSON.",
    )
    p_lf.add_argument("--input", required=True, help="Path to local Langfuse JSON export file.")
    p_lf.add_argument("--output", help="Optional output path for normalized Trace JSON (prints JSON to stdout if omitted).")
    p_lf.add_argument("--task-id", required=True, help="Explicit task ID for the normalized Trace.")
    p_lf.add_argument("--agent-version", help="Override agent_version (otherwise derived from release/version).")
    p_lf.add_argument("--trial-index", type=int, default=0, help="Trial index for the normalized Trace.")
    p_lf_pass = p_lf.add_mutually_exclusive_group()
    p_lf_pass.add_argument("--passed", action="store_true", help="Explicitly set Trace.passed=true.")
    p_lf_pass.add_argument("--failed", action="store_true", help="Explicitly set Trace.passed=false.")
    p_lf.add_argument("--json", action="store_true", help="Emit import summary as JSON when --output is used.")
    p_lf.set_defaults(func=_cmd_import_langfuse)

    p_ag = sub.add_parser(
        "import-agent",
        help="Convert a Codex CLI JSON/JSONL trace or Claude Code/Langfuse export into redacted Trace JSON.",
        description=(
            "Normalize local coding-agent trace exports into Trace JSON for compare, attribution, "
            "and experiment bundles. Supports Codex CLI JSONL streams (e.g. "
            "`codex exec --json \"...\" > codex-run.jsonl`), single JSON objects, JSON arrays, "
            "and Langfuse UI/v2 exports (reusing import-langfuse semantics)."
        ),
    )
    p_ag.add_argument(
        "--source",
        choices=SUPPORTED_AGENT_SOURCES,
        default="auto",
        help="Input trace source format: codex, langfuse, or auto (default: auto).",
    )
    p_ag.add_argument("--input", required=True, help="Path to local Codex JSON/JSONL or Langfuse JSON export.")
    p_ag.add_argument(
        "--output",
        help="Optional output path for normalized Trace JSON (prints JSON to stdout if omitted).",
    )
    p_ag.add_argument("--task-id", required=True, help="Explicit task ID for the normalized Trace.")
    p_ag.add_argument(
        "--agent-version",
        help="Optional agent_version override (Codex defaults to codex@unknown; Langfuse derives from release/version).",
    )
    p_ag.add_argument("--trial-index", type=int, default=0, help="Trial index for the normalized Trace (default: 0).")
    p_ag_pass = p_ag.add_mutually_exclusive_group()
    p_ag_pass.add_argument("--passed", action="store_true", help="Explicitly set Trace.passed=true.")
    p_ag_pass.add_argument("--failed", action="store_true", help="Explicitly set Trace.passed=false.")
    p_ag.add_argument("--json", action="store_true", help="Emit import summary as JSON when --output is used.")
    p_ag.set_defaults(func=_cmd_import_agent)

    p_asm = sub.add_parser(
        "assemble",
        help="Assemble an on-disk live experiment directory into an experiment.json bundle.",
    )
    p_asm.add_argument("--experiment-dir", required=True)
    p_asm.add_argument("--write", action="store_true", help="Atomically write experiment.json inside experiment-dir.")
    p_asm.add_argument("--evalset-dir", help="Optional regression evalset directory for promoted tasks / promotion.")
    p_asm.add_argument("--promote", action="store_true", help="Promote eligible challenge tasks (requires --evalset-dir).")
    p_asm.add_argument("--threshold", type=float, default=0.7)
    p_asm.add_argument("--invariants", help="Optional JSON file declaring trajectory invariants.")
    p_asm.add_argument(
        "--fail-on-invariants",
        action="store_true",
        help="Block the gate when any invariant check, loop check, or spike alert fails.",
    )
    p_asm.add_argument("--strict", action="store_true", help="Exit 1 when the regression/completeness gate fails.")
    p_asm.add_argument("--json", action="store_true")
    p_asm.set_defaults(func=_cmd_assemble)

    p_srv = sub.add_parser(
        "serve",
        help="Start the read-only localhost HTTP server for live experiments.",
    )
    p_srv.add_argument("--data-dir", default="out/live")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.set_defaults(func=_cmd_serve)

    p_up = sub.add_parser(
        "upload-langfuse",
        help="Upload real experiment traces and deterministic scores to Langfuse via OTLP/HTTP JSON.",
    )
    p_up.add_argument("--experiment-dir", required=True)
    p_up.add_argument("--verify", action="store_true", help="Fetch observations v2 and scores v3 to verify roundtrip.")
    p_up.add_argument("--verify-retries", type=int, default=3)
    p_up.add_argument("--verify-delay", type=float, default=1.5)
    p_up.add_argument("--export-dir", help="Optional directory to save fetched Langfuse v2 export JSON files.")
    p_up.add_argument("--no-update-metadata", action="store_true", help="Do not update trace metadata.langfuse on disk.")
    p_up.add_argument("--timeout", type=float, default=30.0)
    p_up.add_argument("--json", action="store_true")
    p_up.set_defaults(func=_cmd_upload_langfuse)

    p_abl = sub.add_parser(
        "ablate",
        help="Run leave-one-out ablation (full once + without-<slug> paired dirs + ablation-summary.json).",
    )
    p_abl.add_argument("--output-dir", required=True)
    p_abl.add_argument("--tasks-file", default=None)
    p_abl.add_argument("--ablate", action="append", required=True, help="Ablation spec (repeatable or CSV).")
    p_abl.add_argument("--runner", choices=sorted(VALID_RUNNERS), default="dsh")
    p_abl.add_argument("--cmd-template", default=None, help="Shell-free command template when --runner cmd.")
    p_abl.add_argument("--version", choices=["baseline", "candidate"], default="candidate")
    p_abl.add_argument("--tasks", default=None, help="Comma-separated task IDs subset.")
    p_abl.add_argument("--trials", type=int, default=1)
    p_abl.add_argument("--model", default=None)
    p_abl.add_argument("--max-tokens", type=int, default=None)
    p_abl.add_argument("--timeout-seconds", type=int, default=None)
    p_abl.add_argument("--enable-dsh-rows", default=None)
    p_abl.add_argument("--dsh-exe", default=None)
    p_abl.add_argument("--dsh-entry", default=None)
    p_abl.add_argument("--dsh-cmd", default=None)
    p_abl.add_argument("--keep-sandbox", action="store_true")
    p_abl.add_argument("--title", default=None)
    p_abl.add_argument("--json", action="store_true")
    p_abl.set_defaults(func=_cmd_ablate)

    p_demo = sub.add_parser("demo", help="Run the offline duplicate-refund rule-based attribution demo.")
    p_demo.add_argument("--output-dir", help="Persist the demo regression store to this directory.")
    p_demo.add_argument("--json", action="store_true")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
