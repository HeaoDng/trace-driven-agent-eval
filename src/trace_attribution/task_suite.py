"""Generic task-suite loading, validation, and sandbox configuration (stdlib only).

Defines the minimal contract separating core execution/regrading/diffing from
business-specific snapshots, MCP tool servers, and deterministic graders.

Required attributes for live_runner (--tasks-file):
- BASELINE_VERSION, CANDIDATE_VERSION: distinct non-empty strings
- PROMPT_VERSIONS: dict with non-empty "baseline" and "candidate" strings
- AGENT_VERSIONS: dict mapping "baseline"/"candidate" to BASELINE/CANDIDATE_VERSION
- build_change_manifest(harness_version): callable returning a ChangeManifest dict
- TASKS: non-empty sequence of task objects (id, title, description, split,
  load_snapshot(), grader(final_state, tool_audit, final_response))
- TASKS_BY_ID: dict mapping task.id to task

Required attributes for regrade-only suites:
- TASKS_BY_ID: dict mapping task.id to task (id, load_snapshot(), grader)

Optional attributes (generic defaults apply when omitted):
- MCP_SERVER: McpServerConfig | dict | None (None runs tool-free / no MCP server)
- DEFAULT_TITLE: str
- GRADER_VERSION, GRADER_REVISION, GRADER_SOURCE: str
- grader_code_sha256(): callable returning digest string
- summarize_final_state(state): callable returning compact state dict
- SEMANTIC_VALUE_KEYS: iterable[str] preserved verbatim during diff normalization
- DSH_ENABLE_ROWS: iterable[str] of DSH Cordis row IDs to keep enabled instead of disabled
- ABLATION_COMPONENTS: mapping[str, dict] declaring reusable named ablations (flag/section/mcp/tool/env/dsh_row)
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_SAFE_SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SAFE_ROW_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_VALID_ABLATION_KINDS: frozenset[str] = frozenset({"mcp", "section", "tool", "env", "dsh_row"})
_REQUIRED_VERSION_KEYS: tuple[str, ...] = ("baseline", "candidate")
_MCP_DICT_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "command",
        "args",
        "script_path",
        "state_env",
        "audit_env",
        "env",
        "tool_call_timeout_ms",
        "startup_timeout_ms",
        "close_timeout_ms",
        "server_id",
    }
)


class TaskSuiteError(ValueError):
    """Raised when a task suite module violates the suite contract."""


@dataclass(frozen=True)
class McpServerConfig:
    """Configuration for a stdio MCP sandbox server mounted during live runs."""

    name: str
    command: str | None = None
    args: tuple[str, ...] = ()
    script_path: Path | None = None
    state_env: str | None = None
    audit_env: str | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    tool_call_timeout_ms: int = 30000
    startup_timeout_ms: int = 15000
    close_timeout_ms: int = 5000
    server_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _SAFE_SERVER_NAME_RE.match(self.name):
            raise TaskSuiteError(
                f"Invalid MCP server name {self.name!r}; expected [A-Za-z0-9][A-Za-z0-9._-]*"
            )
        if self.command is not None and (not isinstance(self.command, str) or not self.command.strip()):
            raise TaskSuiteError(f"MCP server command must be a non-empty string, got {self.command!r}")
        if not isinstance(self.args, tuple):
            object.__setattr__(self, "args", tuple(self.args))
        for arg in self.args:
            if not isinstance(arg, str):
                raise TaskSuiteError(f"MCP server args entries must be strings, got {arg!r}")
        if self.script_path is not None:
            path = Path(self.script_path)
            object.__setattr__(self, "script_path", path)
        if self.state_env is not None and (not isinstance(self.state_env, str) or not self.state_env.strip()):
            raise TaskSuiteError(f"MCP state_env must be a non-empty string, got {self.state_env!r}")
        if self.audit_env is not None and (not isinstance(self.audit_env, str) or not self.audit_env.strip()):
            raise TaskSuiteError(f"MCP audit_env must be a non-empty string, got {self.audit_env!r}")
        if not isinstance(self.env, Mapping):
            raise TaskSuiteError("MCP env must be a mapping of string keys to string values")
        for k, v in self.env.items():
            if not isinstance(k, str) or not k.strip() or not isinstance(v, str):
                raise TaskSuiteError(f"MCP env entries must be (non-empty str, str); got ({k!r}, {v!r})")
        for attr in ("tool_call_timeout_ms", "startup_timeout_ms", "close_timeout_ms"):
            val = getattr(self, attr)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1000:
                raise TaskSuiteError(f"MCP {attr} must be an integer >= 1000, got {val!r}")
        if self.server_id is not None and (
            not isinstance(self.server_id, str) or not _SAFE_SERVER_NAME_RE.match(self.server_id)
        ):
            raise TaskSuiteError(f"Invalid MCP server_id {self.server_id!r}")

    @property
    def resolved_server_id(self) -> str:
        return self.server_id or f"mcp-{self.name}-sandbox"

    def resolved_command(self, default_python: str) -> str:
        return self.command if self.command is not None else default_python

    def resolved_args(self) -> list[str]:
        out = list(self.args)
        if self.script_path is not None:
            out.append(str(self.script_path.resolve()))
        return out


def default_tasks_file() -> Path:
    """Return the bundled reference suite path under examples/live_harness/suite.py."""
    return Path(__file__).resolve().parents[2] / "examples" / "live_harness" / "suite.py"


def _source_file_sha256(path: Path) -> str:
    normalized = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return f"sha256:{hashlib.sha256(normalized).hexdigest()}"


def suite_grader_code_sha256(suite: Any) -> str:
    """Return the suite's LF-normalized source SHA-256 digest."""
    fn = getattr(suite, "grader_code_sha256", None)
    if callable(fn):
        return str(fn())
    suite_file = getattr(suite, "__file__", None)
    if not suite_file:
        return "unavailable"
    path = Path(suite_file)
    if not path.is_file():
        return "unavailable"
    return _source_file_sha256(path)


def task_meta_dict(task: Any) -> dict[str, str]:
    """Return normalized task metadata dict using task.meta_dict() if available."""
    fn = getattr(task, "meta_dict", None)
    if callable(fn):
        meta = fn()
        if isinstance(meta, dict):
            return {
                "id": str(meta["id"]),
                "title": str(meta["title"]),
                "description": str(meta["description"]),
                "split": str(meta["split"]),
            }
    return {
        "id": str(getattr(task, "id")),
        "title": str(getattr(task, "title")),
        "description": str(getattr(task, "description")),
        "split": str(getattr(task, "split")),
    }


def task_grader_info(suite: Any, task: Any) -> dict[str, str]:
    """Return grader identity and code digest metadata for one task."""
    grader_version = str(getattr(suite, "GRADER_VERSION", "unknown"))
    grader_revision = str(getattr(suite, "GRADER_REVISION", grader_version))
    suite_file = getattr(suite, "__file__", None)
    default_source = Path(suite_file).name if suite_file else "unknown"
    grader_source = str(getattr(suite, "GRADER_SOURCE", default_source))
    grader_fn = getattr(task, "grader", None)
    grader_name = getattr(grader_fn, "__name__", None) or repr(grader_fn)
    return {
        "grader_version": grader_version,
        "grader_revision": grader_revision,
        "grader_source": grader_source,
        "grader_id": f"{grader_version}:{grader_name}",
        "grader_code_sha256": suite_grader_code_sha256(suite),
    }


def default_summarize_final_state(state: dict[str, Any]) -> dict[str, Any]:
    """Return a compact, domain-agnostic summary of a final sandbox state dict."""
    if not isinstance(state, dict):
        return {"value": state}
    summary: dict[str, Any] = {}
    collection_counts: dict[str, int] = {}
    for key in sorted(state.keys()):
        val = state[key]
        if key == "snapshot_id" or isinstance(val, (str, int, float, bool)) or val is None:
            summary[key] = val
        elif isinstance(val, (list, dict)):
            collection_counts[key] = len(val)
    if collection_counts:
        summary["collection_counts"] = collection_counts
    return summary


def resolve_summarize_final_state(suite: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return suite.summarize_final_state if provided, otherwise the generic default."""
    fn = getattr(suite, "summarize_final_state", None)
    if fn is None:
        return default_summarize_final_state
    if not callable(fn):
        raise TaskSuiteError("suite.summarize_final_state must be callable")
    return fn


def resolve_mcp_config(suite: Any, *, check_script_exists: bool = False) -> McpServerConfig | None:
    """Resolve and validate optional suite.MCP_SERVER configuration."""
    raw = getattr(suite, "MCP_SERVER", None)
    if raw is None:
        return None
    if isinstance(raw, McpServerConfig):
        cfg = raw
    elif isinstance(raw, Mapping):
        unknown = sorted(set(raw.keys()) - _MCP_DICT_KEYS)
        if unknown:
            raise TaskSuiteError(f"Unknown key(s) in MCP_SERVER config: {unknown}")
        if "name" not in raw:
            raise TaskSuiteError("MCP_SERVER mapping must include 'name'")
        args_raw = raw.get("args", ())
        if isinstance(args_raw, (str, bytes)) or not isinstance(args_raw, Sequence):
            raise TaskSuiteError("MCP_SERVER.args must be a sequence of strings")
        script_raw = raw.get("script_path")
        cfg = McpServerConfig(
            name=raw["name"],
            command=raw.get("command"),
            args=tuple(args_raw),
            script_path=Path(script_raw) if script_raw is not None else None,
            state_env=raw.get("state_env"),
            audit_env=raw.get("audit_env"),
            env=dict(raw.get("env") or {}),
            tool_call_timeout_ms=raw.get("tool_call_timeout_ms", 30000),
            startup_timeout_ms=raw.get("startup_timeout_ms", 15000),
            close_timeout_ms=raw.get("close_timeout_ms", 5000),
            server_id=raw.get("server_id"),
        )
    else:
        raise TaskSuiteError(
            f"suite.MCP_SERVER must be McpServerConfig, dict, or None; got {type(raw).__name__}"
        )
    if check_script_exists and cfg.script_path is not None and not cfg.script_path.is_file():
        raise FileNotFoundError(f"MCP sandbox server script not found: {cfg.script_path}")
    return cfg


def extract_semantic_value_keys(suite: Any) -> tuple[str, ...]:
    """Return sorted lowercase semantic value keys declared by suite.SEMANTIC_VALUE_KEYS."""
    raw = getattr(suite, "SEMANTIC_VALUE_KEYS", None)
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        raise TaskSuiteError("suite.SEMANTIC_VALUE_KEYS must be an iterable of strings")
    keys: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise TaskSuiteError(f"Invalid entry in suite.SEMANTIC_VALUE_KEYS: {item!r}")
        keys.add(item.strip().lower())
    return tuple(sorted(keys))


def resolve_dsh_enable_rows(suite: Any) -> tuple[str, ...]:
    """Return validated DSH Cordis row IDs explicitly enabled by suite.DSH_ENABLE_ROWS."""
    raw = getattr(suite, "DSH_ENABLE_ROWS", None)
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        raise TaskSuiteError("suite.DSH_ENABLE_ROWS must be an iterable of strings")
    rows: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not _SAFE_ROW_ID_RE.match(item.strip()):
            raise TaskSuiteError(f"Invalid row id in suite.DSH_ENABLE_ROWS: {item!r}")
        row_id = item.strip()
        if row_id not in seen:
            seen.add(row_id)
            rows.append(row_id)
    return tuple(rows)


def resolve_ablation_components(suite: Any) -> dict[str, dict[str, Any]]:
    """Return validated suite.ABLATION_COMPONENTS mapping for reusable ablation specs."""
    raw = getattr(suite, "ABLATION_COMPONENTS", None)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise TaskSuiteError("suite.ABLATION_COMPONENTS must be a mapping")
    out: dict[str, dict[str, Any]] = {}
    for name, entry in raw.items():
        if not isinstance(name, str) or not _SAFE_SERVER_NAME_RE.match(name.strip()):
            raise TaskSuiteError(f"Invalid ablation component name: {name!r}")
        if not isinstance(entry, Mapping):
            raise TaskSuiteError(f"ABLATION_COMPONENTS[{name!r}] must be a mapping")
        kind = entry.get("kind")
        if not isinstance(kind, str) or kind not in _VALID_ABLATION_KINDS:
            raise TaskSuiteError(
                f"ABLATION_COMPONENTS[{name!r}].kind must be one of {sorted(_VALID_ABLATION_KINDS)}, got {kind!r}"
            )
        target = entry.get("target")
        if kind != "mcp" and (not isinstance(target, str) or not target.strip()):
            raise TaskSuiteError(f"ABLATION_COMPONENTS[{name!r}].target must be a non-empty string for kind={kind!r}")
        value = entry.get("value")
        if value is not None and not isinstance(value, str):
            raise TaskSuiteError(f"ABLATION_COMPONENTS[{name!r}].value must be a string or None")
        description = entry.get("description")
        if description is not None and not isinstance(description, str):
            raise TaskSuiteError(f"ABLATION_COMPONENTS[{name!r}].description must be a string or None")
        out[name.strip()] = {
            "kind": kind,
            "target": target.strip() if isinstance(target, str) and target.strip() else None,
            "value": value,
            "description": description.strip() if isinstance(description, str) and description.strip() else None,
        }
    return out


def extract_suite_meta(suite: Any) -> dict[str, Any]:
    """Extract portable, path-safe suite metadata for experiment.meta.json."""
    mcp_cfg = resolve_mcp_config(suite, check_script_exists=False)
    raw_title = getattr(suite, "DEFAULT_TITLE", None)
    default_title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else None
    suite_file = getattr(suite, "__file__", None)
    suite_name = Path(suite_file).name if suite_file else getattr(suite, "__name__", "unknown")
    return {
        "suite_name": str(suite_name),
        "suite_sha256": suite_grader_code_sha256(suite),
        "mcp_server_name": mcp_cfg.name if mcp_cfg is not None else None,
        "semantic_value_keys": list(extract_semantic_value_keys(suite)),
        "default_title": default_title,
    }


def _require_non_empty_str(suite: Any, attr: str) -> str:
    val = getattr(suite, attr, None)
    if not isinstance(val, str) or not val.strip():
        raise TaskSuiteError(f"Task suite must define non-empty string {attr}")
    return val


def validate_task_suite(suite: Any, *, require_runner: bool = False) -> None:
    """Validate a loaded task suite module against grader-only or full runner contracts."""
    tasks_by_id = getattr(suite, "TASKS_BY_ID", None)
    if not isinstance(tasks_by_id, dict) or not tasks_by_id:
        raise TaskSuiteError("Task suite must define a non-empty dict TASKS_BY_ID")

    for tid, task in tasks_by_id.items():
        if not isinstance(tid, str) or not tid.strip():
            raise TaskSuiteError(f"TASKS_BY_ID key must be a non-empty string, got {tid!r}")
        if getattr(task, "id", None) != tid:
            raise TaskSuiteError(f"TASKS_BY_ID[{tid!r}].id ({getattr(task, 'id', None)!r}) does not match key")
        if not callable(getattr(task, "load_snapshot", None)):
            raise TaskSuiteError(f"Task {tid!r} must implement callable load_snapshot()")
        if not callable(getattr(task, "grader", None)):
            raise TaskSuiteError(f"Task {tid!r} must implement callable grader()")

    # Optional hooks are validated whenever present.
    resolve_mcp_config(suite, check_script_exists=require_runner)
    resolve_summarize_final_state(suite)
    extract_semantic_value_keys(suite)
    resolve_dsh_enable_rows(suite)
    resolve_ablation_components(suite)

    if not require_runner:
        return

    baseline_ver = _require_non_empty_str(suite, "BASELINE_VERSION")
    candidate_ver = _require_non_empty_str(suite, "CANDIDATE_VERSION")
    if baseline_ver == candidate_ver:
        raise TaskSuiteError("BASELINE_VERSION and CANDIDATE_VERSION must be distinct")

    prompt_versions = getattr(suite, "PROMPT_VERSIONS", None)
    agent_versions = getattr(suite, "AGENT_VERSIONS", None)
    if not isinstance(prompt_versions, dict) or not isinstance(agent_versions, dict):
        raise TaskSuiteError("Task suite must define dict PROMPT_VERSIONS and AGENT_VERSIONS")
    for key, expected_ver in (("baseline", baseline_ver), ("candidate", candidate_ver)):
        pv = prompt_versions.get(key)
        if not isinstance(pv, str) or not pv.strip():
            raise TaskSuiteError(f"PROMPT_VERSIONS[{key!r}] must be a non-empty string")
        av = agent_versions.get(key)
        if av != expected_ver:
            raise TaskSuiteError(
                f"AGENT_VERSIONS[{key!r}] ({av!r}) must equal {expected_ver!r}"
            )
    if not callable(getattr(suite, "build_change_manifest", None)):
        raise TaskSuiteError("Task suite must define callable build_change_manifest(harness_version)")

    tasks = getattr(suite, "TASKS", None)
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence) or not tasks:
        raise TaskSuiteError("Task suite must define a non-empty sequence TASKS")
    seen_ids: set[str] = set()
    for task in tasks:
        tid = getattr(task, "id", None)
        if not isinstance(tid, str) or not tid.strip():
            raise TaskSuiteError(f"Task in TASKS must have non-empty string id, got {tid!r}")
        if tid in seen_ids:
            raise TaskSuiteError(f"Duplicate task id {tid!r} in TASKS")
        seen_ids.add(tid)
        for attr in ("title", "description", "split"):
            val = getattr(task, attr, None)
            if not isinstance(val, str) or not val.strip():
                raise TaskSuiteError(f"Task {tid!r} must have non-empty string {attr}")
        if tid not in tasks_by_id or tasks_by_id[tid] is not task:
            raise TaskSuiteError(f"TASKS_BY_ID[{tid!r}] must match the corresponding entry in TASKS")
    if seen_ids != set(tasks_by_id.keys()):
        raise TaskSuiteError("TASKS and TASKS_BY_ID must contain the exact same task IDs")


def load_task_suite(
    tasks_file: str | Path | None = None,
    *,
    require_runner: bool = False,
) -> Any:
    """Dynamically load and validate a task suite Python module."""
    module_path = Path(tasks_file).resolve() if tasks_file else default_tasks_file()
    if not module_path.is_file():
        raise FileNotFoundError(f"Task suite module not found: {module_path}")
    digest = hashlib.sha256(str(module_path).encode("utf-8")).hexdigest()[:12]
    module_name = f"trace_task_suite_{digest}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise TaskSuiteError(f"Unable to load task suite module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    # Register before exec_module so dataclasses resolves module references cleanly on Python 3.13.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    validate_task_suite(module, require_runner=require_runner)
    return module
