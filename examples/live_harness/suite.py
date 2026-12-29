"""Bundled refund-ops task suite wrapper using the generic task_suite contract.

Keeps ``examples/live_harness/tasks.py`` byte-for-byte unchanged so historical
``grader_code_sha256`` digests recorded on real 2026-12-28 runs remain valid.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

from trace_attribution.task_suite import McpServerConfig

_HERE = Path(__file__).resolve().parent


def _load_sibling(module_name: str, filename: str) -> Any:
    path = _HERE / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load sibling module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_TASKS = _load_sibling("trace_example_refund_tasks", "tasks.py")
_RECONSTRUCT = _load_sibling("trace_example_refund_reconstruct", "refund_reconstruct.py")

DEFAULT_TITLE = "DeepSeek Harness live refund-ops prompt evaluation"
BASELINE_VERSION = _TASKS.BASELINE_VERSION
CANDIDATE_VERSION = _TASKS.CANDIDATE_VERSION
BASELINE_PROMPT = _TASKS.BASELINE_PROMPT
CANDIDATE_PROMPT = _TASKS.CANDIDATE_PROMPT
PROMPT_VERSIONS = _TASKS.PROMPT_VERSIONS
AGENT_VERSIONS = _TASKS.AGENT_VERSIONS
GRADER_VERSION = _TASKS.GRADER_VERSION
GRADER_REVISION = _TASKS.GRADER_REVISION
GRADER_SOURCE = _TASKS.GRADER_SOURCE
TASKS = _TASKS.TASKS
TASKS_BY_ID = _TASKS.TASKS_BY_ID

build_change_manifest = _TASKS.build_change_manifest
grader_code_sha256 = _TASKS.grader_code_sha256

SEMANTIC_VALUE_KEYS: tuple[str, ...] = ("order_id", "refund_id")
MCP_SERVER = McpServerConfig(
    name="refund",
    script_path=_HERE / "mcp_refund_server.py",
    state_env="REFUND_STATE_PATH",
    audit_env="REFUND_RUN_LOG_PATH",
)

summarize_final_state = _RECONSTRUCT.summarize_refund_final_state
reconstruct_evidence_from_trace = _RECONSTRUCT.reconstruct_evidence_from_trace
