"""Transactional locking, staging, and rollback tests for offline regrade."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from trace_attribution import regrade
from trace_attribution.live_runner import ExperimentLock, ExperimentLockError
from trace_attribution.regrade import (
    DEFAULT_REVISIONS_LOG,
    LOCK_FILENAME,
    RegradeError,
    _append_jsonl_atomic,
    _stage_bytes_temp,
    _write_json_atomic,
    main as regrade_main,
    regrade_experiment,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

_FAKE_TASKS_CODE = '''
from __future__ import annotations

from dataclasses import dataclass

GRADER_VERSION = "fake-graders@v2.0.0"
GRADER_REVISION = "2.0.0"
GRADER_SOURCE = "synthetic_tasks.py"

_SNAPSHOT = {
    "snapshot_id": "snap-tx-1",
    "orders": {"ORD-1": {"order_id": "ORD-1", "amount_cents": 1000}},
    "refunds": [],
    "reconciliation_notes": [],
}


def grader_code_sha256() -> str:
    return "sha256:fake-v2"


@dataclass
class _Task:
    id: str
    grader: object

    def load_snapshot(self) -> dict:
        import copy
        return copy.deepcopy(_SNAPSHOT)


def _grade_ok(final_state: dict, tool_audit: list, final_response: str) -> dict:
    passed = final_response.strip() == "ok"
    return {
        "passed": passed,
        "assertions": [
            {
                "name": "response_is_ok",
                "passed": passed,
                "expected": "ok",
                "actual": final_response,
            }
        ],
        "annotations": {},
    }


TASKS_BY_ID = {"tx-task": _Task(id="tx-task", grader=_grade_ok)}
'''


def _canonical_sha256(value: object) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def _tree_digest(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _leftover_temp_files(root: Path) -> list[str]:
    return [
        p.relative_to(root).as_posix()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name.endswith(".tmp")
    ]


def _make_fixture(
    base_dir: Path,
    *,
    run_ids: tuple[str, ...] = ("tx-task__baseline__t0__00000001", "tx-task__candidate__t0__00000002"),
    non_canonical_bytes: bool = False,
) -> tuple[Path, Path]:
    tasks_path = base_dir / "fake_tasks.py"
    tasks_path.write_text(_FAKE_TASKS_CODE, encoding="utf-8")

    exp_dir = base_dir / "exp-tx"
    (exp_dir / "runs").mkdir(parents=True, exist_ok=True)
    (exp_dir / "evidence").mkdir(parents=True, exist_ok=True)

    snapshot = {
        "snapshot_id": "snap-tx-1",
        "orders": {"ORD-1": {"order_id": "ORD-1", "amount_cents": 1000}},
        "refunds": [],
        "reconciliation_notes": [],
    }
    final_state = copy.deepcopy(snapshot)
    tool_audit: list[dict] = []

    for idx, trace_id in enumerate(run_ids):
        version_key = "baseline" if idx == 0 else "candidate"
        agent_version = f"agent-{version_key}"
        ev = {
            "schema_version": 1,
            "trace_id": trace_id,
            "experiment_id": exp_dir.name,
            "task_id": "tx-task",
            "version_key": version_key,
            "agent_version": agent_version,
            "trial_index": 0,
            "recorded_at": "2026-12-29T00:00:00+00:00",
            "outcome": "completed",
            "error": None,
            "is_infra_error": False,
            "provenance": {
                "kind": "independent_sandbox_evidence",
                "grader_version": "fake-graders@v1.0.0",
                "grader_id": "fake-graders@v1.0.0:_grade_ok",
                "grader_code_sha256": "sha256:fake-v1",
                "snapshot_digest": _canonical_sha256(snapshot),
                "final_state_sha256": _canonical_sha256(final_state),
                "tool_audit_sha256": _canonical_sha256(tool_audit),
                "audit_entry_count": 0,
            },
            "tool_audit": tool_audit,
            "final_state": final_state,
            "final_response": "ok",
        }
        trace = {
            "trace_id": trace_id,
            "session_id": f"session-{trace_id}",
            "task_id": "tx-task",
            "agent_version": agent_version,
            "trial_index": 0,
            "passed": False,
            "error": None,
            "environment_config": {"snapshot_id": "snap-tx-1"},
            "events": [],
            "final_state": {
                "snapshot_id": "snap-tx-1",
                "refund_count": 0,
                "refund_ids": [],
                "total_refunded_by_order": {},
                "reconciliation_notes": [],
            },
            "metadata": {
                "experiment_id": exp_dir.name,
                "outcome": "completed",
                "evidence_path": f"evidence/{trace_id}.json",
                "grader": {
                    "passed": False,
                    "assertions": [
                        {
                            "name": "response_is_ok",
                            "passed": False,
                            "expected": "ok",
                            "actual": "old",
                        }
                    ],
                },
                "provenance": {
                    "kind": "live_model",
                    "version_key": version_key,
                    "grader_version": "fake-graders@v1.0.0",
                    "grader_id": "fake-graders@v1.0.0:_grade_ok",
                    "grader_code_sha256": "sha256:fake-v1",
                },
            },
        }
        if non_canonical_bytes:
            # Preserve unsorted key order, 4-space indentation, CRLF, and no trailing newline.
            raw_trace = json.dumps(trace, indent=4, sort_keys=False).replace("\n", "\r\n")
            (exp_dir / "runs" / f"{trace_id}.json").write_bytes(raw_trace.encode("utf-8"))
        else:
            (exp_dir / "runs" / f"{trace_id}.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
        (exp_dir / "evidence" / f"{trace_id}.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")

    meta = {
        "id": exp_dir.name,
        "title": "Transaction test experiment",
        "schema_version": 1,
        "status": "completed",
        "created_at": "2026-12-29T00:00:00+00:00",
        "updated_at": "2026-12-29T00:01:00+00:00",
        "pass_count": 0,
        "config": {
            "baseline_version": "agent-baseline",
            "candidate_version": "agent-candidate",
            "grader_version": "fake-graders@v1.0.0",
            "grader_code_sha256": "sha256:fake-v1",
        },
    }
    if non_canonical_bytes:
        raw_meta = json.dumps(meta, indent=4, sort_keys=False).replace("\n", "\r\n")
        (exp_dir / "experiment.meta.json").write_bytes(raw_meta.encode("utf-8"))
    else:
        (exp_dir / "experiment.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return exp_dir, tasks_path


def _spawn_lock_holder(exp_dir: Path, experiment_id: str) -> tuple[subprocess.Popen[str], int]:
    script = "\n".join(
        [
            "import os, sys",
            "from pathlib import Path",
            "from trace_attribution.live_runner import ExperimentLock",
            f"lock = ExperimentLock(Path({str(exp_dir)!r}), {experiment_id!r}).acquire()",
            "print(f'LOCKED:{os.getpid()}', flush=True)",
            "sys.stdin.readline()",
            "lock.release()",
        ]
    )
    env = dict(os.environ)
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing_py}" if existing_py else str(SRC_DIR)
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdout is not None
    ready = proc.stdout.readline().strip()
    prefix, sep, pid_text = ready.partition(":")
    if prefix != "LOCKED" or sep != ":" or not (pid_text.isascii() and pid_text.isdigit()) or int(pid_text) <= 0:
        stderr = proc.stderr.read() if proc.stderr is not None else ""
        proc.kill()
        proc.wait(timeout=5)
        raise RuntimeError(f"Lock holder subprocess failed to start: stdout={ready!r}, stderr={stderr!r}")
    return proc, int(pid_text)


def _release_lock_holder(proc: subprocess.Popen[str]) -> None:
    try:
        if proc.stdin is not None and not proc.stdin.closed:
            if proc.poll() is None:
                proc.stdin.write("\n")
                proc.stdin.flush()
            proc.stdin.close()
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if proc.stdout is not None and not proc.stdout.closed:
            proc.stdout.close()
        if proc.stderr is not None and not proc.stderr.closed:
            proc.stderr.close()


def _get_dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait(timeout=5)
    return proc.pid


class RegradeTransactionTests(unittest.TestCase):
    def test_live_lock_prevents_pre_read_and_preserves_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir, tasks_path = _make_fixture(Path(tmp))
            holder, holder_pid = _spawn_lock_holder(exp_dir, exp_dir.name)
            try:
                lock_path = exp_dir / LOCK_FILENAME
                lock_bytes_before = lock_path.read_bytes()
                before = _tree_digest(exp_dir)
                with (
                    mock.patch.object(regrade, "read_json", side_effect=AssertionError("must not read while locked")),
                    mock.patch.object(regrade, "load_task_suite", side_effect=AssertionError("must not load suite while locked")),
                ):
                    with self.assertRaises(RegradeError) as ctx:
                        regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)
                self.assertIn("locked", str(ctx.exception).lower())
                self.assertIn(str(holder_pid), str(ctx.exception))
                self.assertEqual(lock_path.read_bytes(), lock_bytes_before)
                self.assertEqual(_tree_digest(exp_dir), before)
            finally:
                _release_lock_holder(holder)

    def test_stale_and_corrupt_locks_prevent_pre_read_and_are_never_removed(self) -> None:
        dead_pid = _get_dead_pid()
        stale_payload = json.dumps(
            {
                "pid": dead_pid,
                "hostname": socket.gethostname(),
                "created_at": "2026-12-29T00:00:00+00:00",
                "experiment_id": "exp-tx",
                "command": "trace_attribution.live_runner",
                "token": "dead-token",
            },
            indent=2,
        )
        for label, content in (("stale", stale_payload), ("corrupt", "{not-json")):
            with self.subTest(lock_kind=label):
                with tempfile.TemporaryDirectory() as tmp:
                    exp_dir, tasks_path = _make_fixture(Path(tmp))
                    lock_path = exp_dir / LOCK_FILENAME
                    lock_path.write_text(content, encoding="utf-8")
                    before = _tree_digest(exp_dir)
                    with mock.patch.object(
                        regrade, "read_json", side_effect=AssertionError("must not read while locked")
                    ):
                        with self.assertRaises(RegradeError) as ctx:
                            regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)
                    if label == "stale":
                        self.assertIn("stale", str(ctx.exception).lower())
                    self.assertTrue(lock_path.exists())
                    self.assertEqual(_tree_digest(exp_dir), before)

    def test_concurrent_write_and_runner_lock_are_mutually_exclusive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir, tasks_path = _make_fixture(Path(tmp))
            entered = threading.Event()
            proceed = threading.Event()
            orig_regrade_trace = regrade.regrade_trace
            first_seen = False
            guard = threading.Lock()

            def _pause_first(*args, **kwargs):
                nonlocal first_seen
                with guard:
                    is_first = not first_seen
                    first_seen = True
                if is_first:
                    entered.set()
                    self.assertTrue(proceed.wait(timeout=5))
                return orig_regrade_trace(*args, **kwargs)

            holder_result: dict[str, object] = {}

            def _run_first() -> None:
                try:
                    holder_result["report"] = regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)
                except BaseException as exc:
                    holder_result["error"] = exc

            with mock.patch.object(regrade, "regrade_trace", side_effect=_pause_first):
                t1 = threading.Thread(target=_run_first)
                t1.start()
                self.assertTrue(entered.wait(timeout=5))
                try:
                    self.assertTrue((exp_dir / LOCK_FILENAME).exists())
                    # Concurrent regrade --write must be rejected without touching lock or reading metadata.
                    with self.assertRaises(RegradeError):
                        regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)
                    # Concurrent live_runner ExperimentLock acquisition must also fail.
                    with self.assertRaises(ExperimentLockError):
                        ExperimentLock(exp_dir, exp_dir.name).acquire()
                    self.assertTrue((exp_dir / LOCK_FILENAME).exists())
                finally:
                    proceed.set()
                    t1.join(timeout=5)

            self.assertNotIn("error", holder_result)
            report = holder_result["report"]
            assert isinstance(report, dict)
            self.assertEqual(report["status"], "updated")
            self.assertTrue(report["wrote_files"])
            self.assertFalse((exp_dir / LOCK_FILENAME).exists())
            self.assertEqual(_leftover_temp_files(exp_dir), [])
            rev_lines = (exp_dir / DEFAULT_REVISIONS_LOG).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rev_lines), 2)

    def test_simultaneous_barrier_race_allows_only_one_writer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir, tasks_path = _make_fixture(Path(tmp))
            barrier = threading.Barrier(2)
            outcomes: list[tuple[str, object]] = []
            outcomes_lock = threading.Lock()

            def _worker() -> None:
                try:
                    barrier.wait(timeout=5)
                    res = regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)
                    with outcomes_lock:
                        outcomes.append(("ok", res["status"]))
                except RegradeError as exc:
                    with outcomes_lock:
                        outcomes.append(("locked", str(exc)))

            t1 = threading.Thread(target=_worker)
            t2 = threading.Thread(target=_worker)
            t1.start()
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)

            self.assertEqual(len(outcomes), 2)
            self.assertEqual(sum(1 for kind, _ in outcomes if kind == "ok"), 1)
            self.assertEqual(sum(1 for kind, _ in outcomes if kind == "locked"), 1)
            self.assertFalse((exp_dir / LOCK_FILENAME).exists())
            self.assertEqual(len((exp_dir / DEFAULT_REVISIONS_LOG).read_text(encoding="utf-8").splitlines()), 2)
            for run_file in sorted((exp_dir / "runs").glob("*.json")):
                saved = json.loads(run_file.read_text(encoding="utf-8"))
                self.assertEqual(len(saved["metadata"]["grading_history"]), 2)

    def test_all_payloads_staged_before_first_destination_replace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir, tasks_path = _make_fixture(Path(tmp))
            events: list[tuple[str, str]] = []
            orig_stage = regrade._stage_bytes_temp
            orig_replace = os.replace

            def _record_stage(path: Path, encoded: bytes) -> Path:
                events.append(("stage", path.name))
                return orig_stage(path, encoded)

            def _record_replace(src, dst) -> None:
                events.append(("replace", Path(dst).name))
                orig_replace(src, dst)

            with (
                mock.patch.object(regrade, "_stage_bytes_temp", side_effect=_record_stage),
                mock.patch("trace_attribution.regrade.os.replace", side_effect=_record_replace),
            ):
                res = regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)

            self.assertEqual(res["status"], "updated")
            self.assertEqual(len(events), 8)  # 4 staged + 4 replaced
            self.assertEqual([kind for kind, _ in events[:4]], ["stage", "stage", "stage", "stage"])
            self.assertEqual([kind for kind, _ in events[4:]], ["replace", "replace", "replace", "replace"])
            self.assertEqual(_leftover_temp_files(exp_dir), [])
            self.assertFalse((exp_dir / LOCK_FILENAME).exists())

    def test_mid_run_staging_failure_mutates_no_destinations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir, tasks_path = _make_fixture(Path(tmp), non_canonical_bytes=True)
            before = _tree_digest(exp_dir)
            orig_stage = _stage_bytes_temp
            calls = {"count": 0}

            def _fail_second_stage(path: Path, encoded: bytes) -> Path:
                calls["count"] += 1
                if calls["count"] == 2:
                    raise OSError("injected staging failure on second run")
                return orig_stage(path, encoded)

            with mock.patch.object(regrade, "_stage_bytes_temp", side_effect=_fail_second_stage):
                with self.assertRaises(OSError):
                    regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)

            self.assertEqual(_tree_digest(exp_dir), before)
            self.assertFalse((exp_dir / DEFAULT_REVISIONS_LOG).exists())
            self.assertEqual(_leftover_temp_files(exp_dir), [])
            self.assertFalse((exp_dir / LOCK_FILENAME).exists())

    def test_mid_run_replace_failure_rolls_back_first_run_and_supports_idempotent_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir, tasks_path = _make_fixture(Path(tmp), non_canonical_bytes=True)
            before = _tree_digest(exp_dir)
            run_files = sorted((exp_dir / "runs").glob("*.json"))
            first_run_orig = run_files[0].read_bytes()
            orig_replace = os.replace
            saw_first_mutated = False
            replace_calls = {"count": 0}

            def _fail_second_run(src, dst) -> None:
                nonlocal saw_first_mutated
                replace_calls["count"] += 1
                if replace_calls["count"] == 2:
                    saw_first_mutated = run_files[0].read_bytes() != first_run_orig
                    raise OSError("injected replace failure on second run")
                orig_replace(src, dst)

            with mock.patch("trace_attribution.regrade.os.replace", side_effect=_fail_second_run):
                with self.assertRaises(OSError):
                    regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)

            self.assertTrue(saw_first_mutated)
            self.assertEqual(_tree_digest(exp_dir), before)
            self.assertFalse((exp_dir / DEFAULT_REVISIONS_LOG).exists())
            self.assertEqual(_leftover_temp_files(exp_dir), [])
            self.assertFalse((exp_dir / LOCK_FILENAME).exists())

            # Retry succeeds with zero duplicate history or log entries.
            retried = regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)
            self.assertEqual(retried["status"], "updated")
            self.assertTrue(retried["wrote_files"])
            for rf in run_files:
                saved = json.loads(rf.read_text(encoding="utf-8"))
                self.assertEqual([h["kind"] for h in saved["metadata"]["grading_history"]], ["initial", "regrade"])
            rev_lines = (exp_dir / DEFAULT_REVISIONS_LOG).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rev_lines), 2)
            meta_after = json.loads((exp_dir / "experiment.meta.json").read_text(encoding="utf-8"))
            self.assertEqual([h["kind"] for h in meta_after["grading_history"]], ["initial", "regrade"])

            # Subsequent retry without --force is a no-op.
            second_retry = regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)
            self.assertEqual(second_retry["status"], "unchanged")
            self.assertFalse(second_retry["wrote_files"])
            self.assertEqual(len((exp_dir / DEFAULT_REVISIONS_LOG).read_text(encoding="utf-8").splitlines()), 2)

    def test_log_replace_failure_rolls_back_runs_and_keeps_absent_log_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir, tasks_path = _make_fixture(Path(tmp), non_canonical_bytes=True)
            before = _tree_digest(exp_dir)
            log_path = exp_dir / DEFAULT_REVISIONS_LOG
            orig_replace = os.replace

            def _fail_log(src, dst) -> None:
                if Path(dst) == log_path:
                    raise OSError("injected revisions log replace failure")
                orig_replace(src, dst)

            with mock.patch("trace_attribution.regrade.os.replace", side_effect=_fail_log):
                with self.assertRaises(OSError):
                    regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)

            self.assertEqual(_tree_digest(exp_dir), before)
            self.assertFalse(log_path.exists())
            self.assertEqual(_leftover_temp_files(exp_dir), [])
            self.assertFalse((exp_dir / LOCK_FILENAME).exists())

    def test_meta_replace_failure_restores_absent_log_absence_and_allows_clean_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir, tasks_path = _make_fixture(Path(tmp), non_canonical_bytes=True)
            before = _tree_digest(exp_dir)
            log_path = exp_dir / DEFAULT_REVISIONS_LOG
            meta_path = exp_dir / "experiment.meta.json"
            orig_replace = os.replace
            saw_log_created = False

            def _fail_meta(src, dst) -> None:
                nonlocal saw_log_created
                if Path(dst) == meta_path:
                    saw_log_created = log_path.exists()
                    raise OSError("injected meta replace failure")
                orig_replace(src, dst)

            with mock.patch("trace_attribution.regrade.os.replace", side_effect=_fail_meta):
                with self.assertRaises(OSError):
                    regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)

            self.assertTrue(saw_log_created)
            self.assertFalse(log_path.exists())
            self.assertEqual(_tree_digest(exp_dir), before)
            self.assertEqual(_leftover_temp_files(exp_dir), [])
            self.assertFalse((exp_dir / LOCK_FILENAME).exists())

            retry = regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)
            self.assertEqual(retry["status"], "updated")
            self.assertEqual(len(log_path.read_text(encoding="utf-8").splitlines()), 2)

    def test_meta_replace_failure_restores_existing_log_exact_bytes_without_trailing_newline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir, tasks_path = _make_fixture(Path(tmp), non_canonical_bytes=True)
            log_path = exp_dir / DEFAULT_REVISIONS_LOG
            seed_bytes = b'{"seed": 1, "note": "no-trailing-newline"}'
            log_path.write_bytes(seed_bytes)
            before = _tree_digest(exp_dir)
            meta_path = exp_dir / "experiment.meta.json"
            orig_replace = os.replace

            def _fail_meta(src, dst) -> None:
                if Path(dst) == meta_path:
                    raise OSError("injected meta failure with existing log")
                orig_replace(src, dst)

            with mock.patch("trace_attribution.regrade.os.replace", side_effect=_fail_meta):
                with self.assertRaises(OSError):
                    regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)

            self.assertEqual(log_path.read_bytes(), seed_bytes)
            self.assertEqual(_tree_digest(exp_dir), before)
            self.assertEqual(_leftover_temp_files(exp_dir), [])
            self.assertFalse((exp_dir / LOCK_FILENAME).exists())

            retry = regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)
            self.assertEqual(retry["status"], "updated")
            lines = log_path.read_bytes().splitlines()
            self.assertEqual(len(lines), 3)
            self.assertEqual(lines[0], seed_bytes)

    def test_unrecoverable_rollback_failure_is_reported_with_cause(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir, tasks_path = _make_fixture(Path(tmp))
            orig_replace = os.replace
            calls = {"count": 0}

            def _fail_from_second(src, dst) -> None:
                calls["count"] += 1
                if calls["count"] >= 2:
                    raise OSError(f"persistent replace fault #{calls['count']}")
                orig_replace(src, dst)

            with mock.patch("trace_attribution.regrade.os.replace", side_effect=_fail_from_second):
                with self.assertRaises(RegradeError) as ctx:
                    regrade_experiment(exp_dir, write=True, tasks_file=tasks_path)

            self.assertIn("rollback failed", str(ctx.exception))
            self.assertIsInstance(ctx.exception.__cause__, OSError)
            self.assertEqual(_leftover_temp_files(exp_dir), [])
            self.assertFalse((exp_dir / LOCK_FILENAME).exists())

    def test_invalid_revisions_log_and_duplicate_target_fail_before_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir, tasks_path = _make_fixture(Path(tmp))
            bad_log_dir = exp_dir / "log_is_a_dir"
            bad_log_dir.mkdir()
            before = _tree_digest(exp_dir)

            with mock.patch.object(
                regrade, "_stage_bytes_temp", side_effect=AssertionError("must not stage invalid target")
            ):
                with self.assertRaises(RegradeError):
                    regrade_experiment(
                        exp_dir,
                        write=True,
                        tasks_file=tasks_path,
                        revisions_log=bad_log_dir,
                    )
                with self.assertRaises(RegradeError):
                    regrade_experiment(
                        exp_dir,
                        write=True,
                        tasks_file=tasks_path,
                        revisions_log=exp_dir / "experiment.meta.json",
                    )

            self.assertEqual(_tree_digest(exp_dir), before)
            self.assertFalse((exp_dir / LOCK_FILENAME).exists())

    def test_dry_run_performs_zero_writes_with_or_without_lock(self) -> None:
        for with_lock in (False, True):
            with self.subTest(with_lock=with_lock):
                with tempfile.TemporaryDirectory() as tmp:
                    exp_dir, tasks_path = _make_fixture(Path(tmp), non_canonical_bytes=True)
                    if with_lock:
                        (exp_dir / LOCK_FILENAME).write_text("{}", encoding="utf-8")
                    before = _tree_digest(exp_dir)
                    with (
                        mock.patch.object(
                            ExperimentLock, "acquire", side_effect=AssertionError("dry-run must not acquire lock")
                        ),
                        mock.patch.object(
                            regrade, "_stage_bytes_temp", side_effect=AssertionError("dry-run must not stage files")
                        ),
                        mock.patch(
                            "trace_attribution.regrade.os.replace",
                            side_effect=AssertionError("dry-run must not replace files"),
                        ),
                    ):
                        report = regrade_experiment(exp_dir, write=False, tasks_file=tasks_path)

                    self.assertEqual(report["status"], "dry_run")
                    self.assertFalse(report["wrote_files"])
                    self.assertEqual(report["lock_present"], with_lock)
                    self.assertEqual(_tree_digest(exp_dir), before)

    def test_preserved_atomic_helpers_remain_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            json_path = root / "nested" / "obj.json"
            _write_json_atomic(json_path, {"b": 1, "a": 2}, redact=False)
            self.assertEqual(json_path.read_text(encoding="utf-8"), '{\n  "a": 2,\n  "b": 1\n}\n')

            log_path = root / "logs" / "rev.jsonl"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_bytes(b'{"k":0}')
            _append_jsonl_atomic(log_path, [{"k": 1}], redact=False)
            self.assertEqual(log_path.read_bytes(), b'{"k":0}\n{"k": 1}\n')

            dir_path = root / "a_dir"
            dir_path.mkdir()
            with self.assertRaises(RegradeError):
                _append_jsonl_atomic(dir_path, [{"k": 1}])

    def test_cli_returns_nonzero_when_locked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir, tasks_path = _make_fixture(Path(tmp))
            (exp_dir / LOCK_FILENAME).write_text("{}", encoding="utf-8")
            before = _tree_digest(exp_dir)
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rc = regrade_main(
                    ["--experiment-dir", str(exp_dir), "--write", "--tasks-file", str(tasks_path), "--json"]
                )
            self.assertEqual(rc, 1)
            payload = json.loads(stdout_buf.getvalue())
            self.assertEqual(payload["status"], "error")
            self.assertIn("locked", payload["error"].lower())
            self.assertEqual(_tree_digest(exp_dir), before)


if __name__ == "__main__":
    unittest.main()
