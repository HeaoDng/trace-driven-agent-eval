"""Run controlled live DeepSeek Harness experiments and emit normalized Traces.

Executes the real installed DeepSeek Harness headless CLI with isolated DSH_HOME,
workspace cwd, session persistence (compression: none), and a per-run --patch
overlay mounting the suite's optional stdio MCP server. Captures redacted
durable session events (with private reasoning/chain-of-thought stripped), runs
external deterministic state assertions, and persists each run incrementally.
"""

from __future__ import annotations

import argparse
from codecs import BOM_UTF8
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .ablation import (
    AblationError,
    AblationSpec,
    VALID_RUNNERS,
    build_ablation_summary,
    parse_ablation_spec,
    resolve_ablation_plan,
    validate_extra_env_key,
)
from .io import redact_text, redact_value
from .runner_cmd import build_cmd_env, parse_cmd_stdout, render_cmd_argv, run_cmd_subprocess
from .schema import ChangeManifest, Event, Trace
from .task_suite import (
    McpServerConfig,
    TaskSuiteError,
    extract_suite_meta,
    load_task_suite as _shared_load_task_suite,
    resolve_ablation_components,
    resolve_dsh_enable_rows,
    resolve_mcp_config,
    resolve_summarize_final_state,
    suite_grader_code_sha256 as _shared_suite_grader_code_sha256,
    task_grader_info as _shared_task_grader_info,
    task_meta_dict,
)

DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"
DEFAULT_PROVIDER = "openrouter"
DEFAULT_PROVIDER_LABEL = "OpenRouter"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_TITLE = "DeepSeek Harness live agent evaluation"
DEFAULT_TRIALS = 3
DEFAULT_TIMEOUT_SECONDS = 180
DEFAULT_MAX_TOKENS = 4096
DEFAULT_CONTEXT_WINDOW = 131072
LOCK_FILENAME = ".live_runner.lock"
EVIDENCE_DIRNAME = "evidence"
EVIDENCE_SCHEMA_VERSION = 1

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_IGNORED_ARTIFACT_SUFFIXES: tuple[str, ...] = (".tmp", ".part", ".swp", ".bak")
_VALID_EXPERIMENT_STATUSES: frozenset[str] = frozenset({"running", "completed", "failed"})
_VALID_VERSIONS: tuple[str, ...] = ("baseline", "candidate")


class ExperimentLockError(RuntimeError):
    """Raised when an experiment directory lock cannot be acquired safely."""


class ExperimentValidationError(ValueError):
    """Raised when an existing experiment directory fails pre-run validation."""

_DEFAULT_DSH_INSTALL_DIRS: tuple[Path, ...] = (
    Path.home() / "AppData" / "Local" / "Programs" / "DeepSeek Harness",
)

_SAFE_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "Path",
    "PATHEXT",
    "COMSPEC",
    "ComSpec",
    "SYSTEMROOT",
    "SystemRoot",
    "WINDIR",
    "windir",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "LANG",
    "LC_ALL",
    "HOME",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "all_proxy",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
)

# Keys stripped unconditionally from both raw JSONL logs and normalized Traces
# so private chain-of-thought / provider replay signatures are never exposed.
_REASONING_KEYS: frozenset[str] = frozenset(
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
        "thought_signature",
        "signature",
        "encrypted_content",
        "replay",
        "replay_state",
        "replaystate",
        "providerthinkinglevel",
    }
)

_REASONING_BLOCK_TYPES: frozenset[str] = frozenset(
    {
        "reasoning",
        "thinking",
        "redacted_thinking",
        "thought",
    }
)

_DISABLED_DSH_ROWS: tuple[str, ...] = (
    "session-telemetry-otel",
    "session-title-llm",
    "llm-deepseek",
    "llm-deepseek-account",
    "web-search-deepseek",
    "web-deepseek-api",
    "web-fetch-http",
    "tool-web",
    "tool-pwsh",
    "tool-bash",
    "tool-fs",
    "tool-fs-search",
    "tool-subagent",
    "tool-subagent-fork",
    "tool-subagent-control",
    "tool-agent-team",
    "tool-workflow",
    "tool-goal",
    "goal-round-driver",
    "command-goal",
    "plan-mode",
    "tool-skill",
    "tool-jobs",
    "tool-todo",
    "tool-working-directory",
    "agent-instructions",
    "mcp-resources",
    "command-feedback",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_task_suite(tasks_file: str | Path | None = None) -> Any:
    return _shared_load_task_suite(tasks_file, require_runner=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, data: Any, *, redact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = redact_value(data) if redact else data
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _write_jsonl_atomic(path: Path, records: list[dict[str, Any]], *, redact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                payload = redact_value(record) if redact else record
                handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


@dataclass(frozen=True)
class DshLaunchSpec:
    mode: str  # "electron_node" | "cli_wrapper"
    command: tuple[str, ...]
    electron_run_as_node: bool
    source_label: str


def resolve_dsh_launch(
    *,
    dsh_exe: str | None = None,
    dsh_entry: str | None = None,
    dsh_cmd: str | None = None,
) -> DshLaunchSpec:
    """Discover the installed DeepSeek Harness CLI launcher without modifying user installs."""
    exe_arg = dsh_exe or os.environ.get("DSH_EXE")
    entry_arg = dsh_entry or os.environ.get("DSH_ENTRY")
    cmd_arg = dsh_cmd or os.environ.get("DSH_CMD")

    if exe_arg and entry_arg:
        exe_path = Path(exe_arg)
        entry_path = Path(entry_arg)
        if not exe_path.is_file():
            raise FileNotFoundError(f"DSH executable not found: {exe_path}")
        if not entry_path.is_file():
            raise FileNotFoundError(f"DSH CLI entry script not found: {entry_path}")
        return DshLaunchSpec(
            mode="electron_node",
            command=(str(exe_path), "--expose-internals", str(entry_path)),
            electron_run_as_node=True,
            source_label=str(exe_path),
        )

    if cmd_arg:
        cmd_path = Path(cmd_arg)
        if not cmd_path.is_file():
            raise FileNotFoundError(f"DSH command wrapper not found: {cmd_path}")
        return DshLaunchSpec(
            mode="cli_wrapper",
            command=(str(cmd_path),),
            electron_run_as_node=False,
            source_label=str(cmd_path),
        )

    for install_dir in _DEFAULT_DSH_INSTALL_DIRS:
        exe = install_dir / "DeepSeek Harness.exe"
        if exe.is_file():
            for rel in (
                Path("resources/app.asar.unpacked/dsh/node_modules/@deepseek-ai/dsh-desktop-host/lib/cli.js"),
                Path("resources/app/dsh/node_modules/@deepseek-ai/dsh-desktop-host/lib/cli.js"),
            ):
                entry = install_dir / rel
                if entry.is_file():
                    return DshLaunchSpec(
                        mode="electron_node",
                        command=(str(exe), "--expose-internals", str(entry)),
                        electron_run_as_node=True,
                        source_label=str(exe),
                    )
        wrapper = install_dir / "resources/runtime/cli/bin/dsh.cmd"
        if wrapper.is_file():
            return DshLaunchSpec(
                mode="cli_wrapper",
                command=(str(wrapper),),
                electron_run_as_node=False,
                source_label=str(wrapper),
            )

    for candidate in ("dsh", "dsh.cmd"):
        found = shutil.which(candidate)
        if found:
            return DshLaunchSpec(
                mode="cli_wrapper",
                command=(found,),
                electron_run_as_node=False,
                source_label=found,
            )

    raise FileNotFoundError(
        "DeepSeek Harness CLI not found. Install DeepSeek Harness Desktop or pass --dsh-exe/--dsh-entry or --dsh-cmd."
    )


def build_dsh_env(
    *,
    dsh_home: Path,
    electron_run_as_node: bool,
    parent_env: dict[str, str] | None = None,
    require_api_key: bool = True,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct a minimal isolated environment for a single DSH subprocess.

    Excludes Langfuse, DeepSeek, and unrelated credentials while preserving
    OPENROUTER_API_KEY in-process for DSH's pi-ai OpenRouter route.
    """
    source = os.environ if parent_env is None else parent_env
    env: dict[str, str] = {}
    for key in _SAFE_ENV_KEYS:
        val = source.get(key)
        if val is not None:
            env[key] = val

    if extra_env:
        for k, v in extra_env.items():
            env[validate_extra_env_key(k)] = str(v)

    api_key = source.get("OPENROUTER_API_KEY")
    if api_key:
        env["OPENROUTER_API_KEY"] = api_key
    elif require_api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set in the process environment")

    env["DSH_HOME"] = str(dsh_home.resolve())
    env["DSH_TELEMETRY_DISABLED"] = "1"
    env["DSH_PERMISSION_MODE"] = "workspace-write"
    env["NO_COLOR"] = "1"
    if electron_run_as_node:
        env["ELECTRON_RUN_AS_NODE"] = "1"
    return env


def probe_dsh_version(launch: DshLaunchSpec, *, timeout_seconds: int = 20) -> str:
    """Return installed DeepSeek Harness version string."""
    with tempfile.TemporaryDirectory(prefix="dsh-ver-") as tmp:
        env = build_dsh_env(
            dsh_home=Path(tmp),
            electron_run_as_node=launch.electron_run_as_node,
            require_api_key=False,
        )
        proc = subprocess.run(
            [*launch.command, "--version"],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to query DSH version (rc={proc.returncode}): {redact_text(proc.stderr[:400])}")
        version = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else "unknown"
        return version


def _yaml_scalar(value: str) -> str:
    """JSON double-quoted strings are valid YAML 1.2 scalars and safe for Windows paths."""
    return json.dumps(value, ensure_ascii=False)


def _legacy_mcp_config_from_script(mcp_server_script: Path) -> McpServerConfig:
    stem = mcp_server_script.stem
    if stem.startswith("mcp_"):
        stem = stem[len("mcp_") :]
    if stem.endswith("_server"):
        stem = stem[: -len("_server")]
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._") or "sandbox"
    return McpServerConfig(
        name=safe_name,
        script_path=mcp_server_script,
        state_env="SANDBOX_STATE_PATH",
        audit_env="SANDBOX_AUDIT_LOG_PATH",
    )


def build_cordis_patch_yaml(
    *,
    persona_prefix: str,
    sessions_dir: Path,
    mcp_server: McpServerConfig | None = None,
    mcp_server_script: Path | None = None,
    state_path: Path | None = None,
    audit_log_path: Path | None = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    timeout_ms: int = 90000,
    python_exe: str | None = None,
    disabled_rows: tuple[str, ...] | list[str] | None = None,
    extra_mcp_env: dict[str, str] | None = None,
    disable_tools: tuple[str, ...] | list[str] = (),
) -> str:
    """Render a minimal deterministic Cordis --patch overlay for one controlled run."""
    py = python_exe or sys.executable
    active_mcp = mcp_server
    if active_mcp is None and mcp_server_script is not None:
        active_mcp = _legacy_mcp_config_from_script(mcp_server_script)
    lines: list[str] = [
        "# Generated per-run DeepSeek Harness overlay (isolated, read-only install).",
        "- id: llm-pi-ai",
        "  config:",
        "    providers:",
        f"      {DEFAULT_PROVIDER}:",
        "        apiKeyEnv: OPENROUTER_API_KEY",
        "        api: openai-completions",
        f"        baseURL: {_yaml_scalar(DEFAULT_BASE_URL)}",
        "        models:",
        f"          - id: {_yaml_scalar(model)}",
        f"            name: {_yaml_scalar(model)}",
        f"            contextWindow: {int(context_window)}",
        f"            maxTokens: {int(max_tokens)}",
        "            input: [text]",
        f"        timeoutMs: {int(timeout_ms)}",
        f"        streamIdleTimeoutMs: {int(timeout_ms)}",
        "        retryPolicy:",
        "          mode: normal",
        "          maxRetries: 2",
        "- id: agent-default-model",
        "  config:",
        f"    provider: {_yaml_scalar(DEFAULT_PROVIDER)}",
        f"    model: {_yaml_scalar(model)}",
        "- id: session-persistence-jsonl",
        "  config:",
        f"    root: {_yaml_scalar(sessions_dir.resolve().as_posix())}",
        "    compression: none",
        "- id: system-prompt",
        "  config:",
        "    includeHarnessIdentity: true",
        "    includeRuntimeContext: false",
        f"    personaPrefix: {_yaml_scalar(persona_prefix)}",
        '    personaSuffix: ""',
    ]
    effective_disabled = list(disabled_rows) if disabled_rows is not None else list(_DISABLED_DSH_ROWS)
    for row_id in effective_disabled:
        lines.append(f"- id: {row_id}")
        lines.append("  disabled: true")
    if active_mcp is not None:
        mcp_args = active_mcp.resolved_args()
        args_yaml = "[" + ", ".join(_yaml_scalar(arg) for arg in mcp_args) + "]"
        env_map: dict[str, str] = dict(active_mcp.env)
        if extra_mcp_env:
            for env_k, env_v in extra_mcp_env.items():
                env_map[validate_extra_env_key(env_k)] = str(env_v)
        if disable_tools:
            env_map["TRACE_ATTR_DISABLE_TOOLS"] = ",".join(disable_tools)
        if active_mcp.state_env and state_path is not None:
            env_map[active_mcp.state_env] = str(state_path.resolve())
        if active_mcp.audit_env and audit_log_path is not None:
            env_map[active_mcp.audit_env] = str(audit_log_path.resolve())
        lines.extend(
            [
                "- insert:",
                f"    - id: {active_mcp.resolved_server_id}",
                "      name: '@deepseek-ai/dsh-mcp-client'",
                "      config:",
                f"        serverName: {_yaml_scalar(active_mcp.name)}",
                "        transport: stdio",
                f"        command: {_yaml_scalar(active_mcp.resolved_command(py))}",
                f"        args: {args_yaml}",
            ]
        )
        if env_map:
            lines.append("        env:")
            for env_key in sorted(env_map.keys()):
                lines.append(f"          {env_key}: {_yaml_scalar(env_map[env_key])}")
        lines.extend(
            [
                f"        toolCallTimeoutMs: {int(active_mcp.tool_call_timeout_ms)}",
                f"        startupTimeoutMs: {int(active_mcp.startup_timeout_ms)}",
                f"        closeTimeoutMs: {int(active_mcp.close_timeout_ms)}",
                "        failOnStartupError: true",
                "        reconnect:",
                "          enabled: false",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def strip_reasoning(value: Any) -> Any:
    """Recursively remove chain-of-thought, reasoning, signature, and replay fields."""
    if isinstance(value, list):
        cleaned_list: list[Any] = []
        for item in value:
            if isinstance(item, dict):
                item_type = str(item.get("type", "")).lower()
                if item_type in _REASONING_BLOCK_TYPES:
                    continue
            cleaned_list.append(strip_reasoning(item))
        return cleaned_list
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if key_str.lower() in _REASONING_KEYS:
                continue
            cleaned[key_str] = strip_reasoning(item)
        return cleaned
    return value


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
            return
        except Exception:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _run_dsh_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    stdin_text: str,
    timeout_seconds: int,
) -> tuple[int | None, list[str], list[str], bool, int]:
    """Execute DSH headless with bounded timeout and deadlock-free pipe readers."""
    start = time.monotonic()
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    timed_out = False

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(cwd),
        env=env,
        bufsize=1,
    )

    def _drain(stream: Any, target: list[str]) -> None:
        try:
            for line in stream:
                target.append(line.rstrip("\r\n"))
        except Exception:
            pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_lines), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_lines), daemon=True)
    t_out.start()
    t_err.start()

    if proc.stdin is not None:
        try:
            proc.stdin.write(stdin_text)
            proc.stdin.close()
        except OSError:
            pass

    try:
        returncode: int | None = proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_tree(proc)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        returncode = None

    t_out.join(timeout=3)
    t_err.join(timeout=3)
    duration_ms = int((time.monotonic() - start) * 1000)
    return returncode, stdout_lines, stderr_lines, timed_out, duration_ms


def _parse_json_lines(lines: list[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    return records


_SESSION_FILE_RE = re.compile(r"^session(?:\.v(\d+))?\.jsonl$")


def find_session_jsonl(sessions_dir: Path) -> Path | None:
    """Return the highest-version uncompressed session JSONL under sessions_dir."""
    if not sessions_dir.exists():
        return None
    candidates: list[tuple[int, float, Path]] = []
    for path in sessions_dir.rglob("session*.jsonl"):
        match = _SESSION_FILE_RE.match(path.name)
        if not match or not path.is_file():
            continue
        version = int(match.group(1)) if match.group(1) else 0
        candidates.append((version, path.stat().st_mtime, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def _canonical_sha256(value: Any) -> str:
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(canonical).hexdigest()}"


def _source_file_sha256(path: Path) -> str:
    normalized = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return f"sha256:{hashlib.sha256(normalized).hexdigest()}"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _suite_grader_code_sha256(suite: Any) -> str:
    return _shared_suite_grader_code_sha256(suite)


def _load_regrade_module() -> Any:
    """Import regrade lazily to avoid a top-level cycle (regrade imports ExperimentLock)."""
    from . import regrade as regrade_mod

    return regrade_mod


def _task_grader_provenance(suite: Any, task: Any) -> dict[str, str]:
    info = _shared_task_grader_info(suite, task)
    return {
        "grader_version": info["grader_version"],
        "grader_id": info["grader_id"],
        "grader_code_sha256": info["grader_code_sha256"],
    }


def _sanitized_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    return redact_value(strip_reasoning(snapshot))


def _is_ignored_artifact_name(name: str) -> bool:
    if name.startswith("."):
        return True
    lower = name.lower()
    return any(lower.endswith(suffix) for suffix in _IGNORED_ARTIFACT_SUFFIXES)


def _is_safe_id(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if ".." in value or "/" in value or "\\" in value or "\x00" in value:
        return False
    return bool(_SAFE_ID_RE.match(value))


def _read_json_strict(path: Path) -> Any:
    if not path.exists():
        raise ExperimentValidationError(f"Missing required file: {path}")
    if not path.is_file():
        raise ExperimentValidationError(f"Expected regular file, found non-file: {path}")
    try:
        raw = path.read_bytes().removeprefix(BOM_UTF8)
        return json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExperimentValidationError(f"Malformed JSON file {path}: {exc}") from exc


def _read_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise ExperimentValidationError(f"Missing required JSONL file: {path}")
    if not path.is_file():
        raise ExperimentValidationError(f"Expected regular JSONL file, found non-file: {path}")
    rows: list[dict[str, Any]] = []
    try:
        with path.open("rb") as handle:
            for lineno, raw_line in enumerate(handle, start=1):
                if lineno == 1:
                    raw_line = raw_line.removeprefix(BOM_UTF8)
                if not raw_line.strip():
                    continue
                obj = json.loads(raw_line.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ExperimentValidationError(
                        f"Malformed JSONL file {path} at line {lineno}: expected JSON object"
                    )
                rows.append(obj)
    except ExperimentValidationError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExperimentValidationError(f"Malformed JSONL file {path}: {exc}") from exc
    return rows


def _is_contained_in(target: Path, parent: Path) -> bool:
    try:
        target.relative_to(parent)
        return True
    except ValueError:
        return False


def _resolve_safe_artifact_path(
    output_dir: Path,
    rel_path: Any,
    expected_subdir: str,
    *,
    expected_filename: str | None = None,
) -> Path:
    if not isinstance(rel_path, str) or not rel_path or "\x00" in rel_path or "\\" in rel_path:
        raise ExperimentValidationError(f"Invalid {expected_subdir} artifact path: {rel_path!r}")
    if rel_path.startswith("/") or Path(rel_path).is_absolute():
        raise ExperimentValidationError(f"Artifact path must be relative: {rel_path!r}")
    parts = rel_path.split("/")
    if len(parts) != 2 or parts[0] != expected_subdir or parts[1] in ("", ".", ".."):
        raise ExperimentValidationError(
            f"Artifact path {rel_path!r} must stay directly under '{expected_subdir}/'"
        )
    if expected_filename is not None and parts[1] != expected_filename:
        raise ExperimentValidationError(
            f"Artifact path {rel_path!r} does not match expected '{expected_subdir}/{expected_filename}'"
        )
    exp_root = output_dir.resolve()
    subdir_root = (exp_root / expected_subdir).resolve()
    if not _is_contained_in(subdir_root, exp_root) or subdir_root.parent != exp_root:
        raise ExperimentValidationError(f"Artifact directory escapes experiment root: {expected_subdir}")
    target = (exp_root / parts[0] / parts[1]).resolve()
    if not _is_contained_in(target, subdir_root) or target.parent != subdir_root:
        raise ExperimentValidationError(f"Artifact path escapes '{expected_subdir}/': {rel_path!r}")
    if not target.exists() or not target.is_file():
        raise ExperimentValidationError(f"Referenced artifact missing: {rel_path}")
    return target


def _is_pid_alive(pid: Any) -> bool | None:
    """Safely check whether a local PID is still running without signaling it."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        process_query_limited_information = 0x1000
        still_active = 259
        error_access_denied = 5
        error_invalid_parameter = 87

        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            err = ctypes.get_last_error()
            if err == error_access_denied:
                return True
            if err == error_invalid_parameter:
                return False
            return None
        try:
            exit_code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return None
            return exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None
    return True


def _format_lock_conflict(lock_path: Path, *, current_host: str) -> str:
    pid: Any = None
    hostname: Any = None
    created_at: Any = None
    exp_id: Any = None
    parse_error: str | None = None
    try:
        raw_text = lock_path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw_text:
            parse_error = "empty lock file"
        else:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                pid = parsed.get("pid")
                hostname = parsed.get("hostname")
                created_at = parsed.get("created_at")
                exp_id = parsed.get("experiment_id")
            else:
                parse_error = "lock file content is not a JSON object"
    except FileNotFoundError:
        parse_error = "lock file disappeared while inspecting"
    except (OSError, json.JSONDecodeError) as exc:
        parse_error = str(exc)

    if parse_error is not None:
        state_desc = f"unknown ({parse_error})"
        recovery = (
            f"Recovery: verify no trace_attribution.live_runner process is writing to {lock_path.parent}, "
            f"then manually remove '{lock_path}' and re-run with --resume."
        )
    elif isinstance(hostname, str) and hostname and hostname != current_host:
        state_desc = f"unknown (created on host {hostname!r}, current host is {current_host!r})"
        recovery = (
            f"Recovery: confirm on host {hostname!r} that PID {pid!r} is no longer running before "
            f"manually removing '{lock_path}' and re-running with --resume."
        )
    else:
        alive = _is_pid_alive(pid)
        if alive is True:
            state_desc = f"alive (PID {pid} appears to be running)"
            recovery = (
                f"Recovery: wait for PID {pid} to exit before resuming. "
                f"Do not remove '{lock_path}' while that process is still running."
            )
        elif alive is False:
            state_desc = f"stale (PID {pid} is not running on {current_host})"
            recovery = (
                f"Recovery: confirm no live_runner process is active for {lock_path.parent}, "
                f"then manually remove stale lock '{lock_path}' and re-run with --resume."
            )
        else:
            state_desc = f"unknown (could not determine liveness for PID {pid!r})"
            recovery = (
                f"Recovery: verify no trace_attribution.live_runner process is writing to {lock_path.parent}, "
                f"then manually remove '{lock_path}' and re-run with --resume."
            )

    details = [
        f"Experiment directory is locked: {lock_path}",
        f"  status: {state_desc}",
    ]
    if exp_id is not None:
        details.append(f"  experiment_id: {exp_id}")
    if pid is not None:
        details.append(f"  pid: {pid}")
    if hostname is not None:
        details.append(f"  hostname: {hostname}")
    if created_at is not None:
        details.append(f"  created_at: {created_at}")
    details.append(f"  {recovery}")
    return "\n".join(details)


class ExperimentLock:
    """Exclusive per-experiment process lock using atomic O_CREAT | O_EXCL creation."""

    def __init__(self, output_dir: Path, experiment_id: str) -> None:
        self.output_dir = output_dir
        self.lock_path = output_dir / LOCK_FILENAME
        self.experiment_id = experiment_id
        self._hostname = socket.gethostname()
        self._token = uuid.uuid4().hex
        self._held = False

    def acquire(self) -> ExperimentLock:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": os.getpid(),
            "hostname": self._hostname,
            "created_at": _utc_now(),
            "experiment_id": self.experiment_id,
            "command": "trace_attribution.live_runner",
            "token": self._token,
        }
        body = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        try:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise ExperimentLockError(
                _format_lock_conflict(self.lock_path, current_host=self._hostname)
            ) from exc
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            try:
                self.lock_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self._held = True
        return self

    def release(self) -> None:
        if not self._held:
            return
        self._held = False
        try:
            raw_text = self.lock_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(parsed, dict) and parsed.get("token") == self._token:
            try:
                self.lock_path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                pass

    def __enter__(self) -> ExperimentLock:
        return self.acquire()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


def _ensure_fresh_output_dir_allowed(output_dir: Path, *, ignore_lock_file: bool = False) -> None:
    if not output_dir.exists():
        return
    if not output_dir.is_dir():
        raise ExperimentValidationError(f"Output path exists and is not a directory: {output_dir}")
    entries = list(output_dir.iterdir())
    if not ignore_lock_file and any(p.name == LOCK_FILENAME for p in entries):
        raise ExperimentLockError(
            _format_lock_conflict(output_dir / LOCK_FILENAME, current_host=socket.gethostname())
        )
    non_lock_entries = [p.name for p in entries if not (ignore_lock_file and p.name == LOCK_FILENAME)]
    if non_lock_entries:
        raise ExperimentValidationError(
            f"Refusing to overwrite existing non-empty experiment directory '{output_dir}' "
            f"without --resume (found {sorted(non_lock_entries)[:5]}). "
            "Pass --resume to continue or expand a compatible experiment, or choose a new --output-dir."
        )


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    rows, _ = _load_jsonl_records_with_errors(path)
    return rows


def _load_jsonl_records_with_errors(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    skipped = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                skipped += 1
    return rows, skipped


def _extract_usage(raw: Any) -> dict[str, int]:
    if not isinstance(raw, dict):
        return {}
    mapping = {
        "inputTokens": "input_tokens",
        "outputTokens": "output_tokens",
        "totalTokens": "total_tokens",
        "cacheReadTokens": "cache_read_tokens",
        "cacheWriteTokens": "cache_write_tokens",
        "input_tokens": "input_tokens",
        "output_tokens": "output_tokens",
        "total_tokens": "total_tokens",
        "cache_read_tokens": "cache_read_tokens",
        "cache_write_tokens": "cache_write_tokens",
        "prompt_tokens": "input_tokens",
        "completion_tokens": "output_tokens",
    }
    usage: dict[str, int] = {}
    for src_key, dst_key in mapping.items():
        val = raw.get(src_key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            usage[dst_key] = int(val)
    return usage


def _format_event_timestamp(raw: Any) -> str | None:
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        # DSH v4 durable logs store Unix epoch milliseconds in `time`.
        seconds = float(raw) / 1000.0 if abs(float(raw)) >= 1e11 else float(raw)
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()
        except (OSError, OverflowError, ValueError):
            return None
    return None


def _assistant_finish_reason(data: dict[str, Any], message: dict[str, Any]) -> str | None:
    direct = data.get("stopReason") or message.get("stopReason")
    if isinstance(direct, str) and direct:
        return direct
    stream = data.get("stream")
    if isinstance(stream, list):
        for entry in reversed(stream):
            if not isinstance(entry, dict):
                continue
            chunk = entry.get("chunk")
            if isinstance(chunk, dict) and chunk.get("type") == "finish":
                reason = chunk.get("reason")
                if isinstance(reason, dict) and isinstance(reason.get("kind"), str):
                    return reason["kind"]
    return None


def _sum_usages(events: list[Event]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for ev in events:
        for key, val in ev.usage.items():
            totals[key] = totals.get(key, 0) + int(val)
    return totals


def _parse_json_maybe(raw: Any) -> Any:
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return raw
    return raw


def _join_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return ""


def _sanitize_raw_events(
    records: list[dict[str, Any]],
    *,
    drop_stream_attempts: bool = True,
) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for rec in records:
        rec_type = str(rec.get("type", ""))
        if rec_type == "thinking":
            continue
        if drop_stream_attempts and rec_type == "assistant/attempt":
            continue
        cleaned = strip_reasoning(rec)
        sanitized.append(redact_value(cleaned))
    return sanitized


def _format_turn_error(reason: dict[str, Any]) -> str:
    err_obj = reason.get("error") if isinstance(reason.get("error"), dict) else reason
    code = err_obj.get("code")
    msg = err_obj.get("message")
    if code and msg:
        return f"{code}: {msg}"
    return str(msg or code or "turn error")


def _extract_outcome_and_final(
    headless_events: list[dict[str, Any]],
    session_records: list[dict[str, Any]],
    *,
    timed_out: bool,
    returncode: int | None,
    stderr_lines: list[str],
) -> tuple[str | None, str, str, str | None]:
    """Return (session_id, final_response, outcome, error_message)."""
    session_id: str | None = None
    final_response = ""
    outcome = "no_turn"
    error_msg: str | None = None

    for ev in headless_events:
        ev_type = ev.get("type")
        if ev_type == "session" and isinstance(ev.get("sessionId"), str):
            session_id = ev["sessionId"]
        elif ev_type == "final":
            if isinstance(ev.get("sessionId"), str):
                session_id = ev["sessionId"]
            if isinstance(ev.get("text"), str):
                final_response = ev["text"]
            reason = ev.get("reason")
            if isinstance(reason, dict):
                kind = reason.get("kind")
                if isinstance(kind, str) and kind:
                    outcome = kind
                if kind == "error":
                    error_msg = _format_turn_error(reason)
        elif ev_type == "error":
            outcome = "error"
            msg = ev.get("message")
            if msg:
                error_msg = str(msg)

    for rec in session_records:
        if session_id is None and isinstance(rec.get("id"), str) and rec.get("version") is not None:
            session_id = rec["id"]
        if rec.get("type") == "turn/end":
            data = rec.get("data") if isinstance(rec.get("data"), dict) else {}
            reason = data.get("reason") if isinstance(data.get("reason"), dict) else {}
            kind = reason.get("kind")
            if isinstance(kind, str) and kind:
                outcome = kind
            if kind == "error" and error_msg is None:
                error_msg = _format_turn_error(reason)
        elif rec.get("type") == "assistant/message" and not final_response:
            data = rec.get("data") if isinstance(rec.get("data"), dict) else {}
            message = data.get("message") if isinstance(data.get("message"), dict) else {}
            text = _join_text_blocks(message.get("content"))
            if text:
                final_response = text

    if timed_out:
        outcome = "timeout"
        error_msg = error_msg or "DeepSeek Harness run timed out"
    elif returncode not in (0, None) and error_msg is None:
        tail = " | ".join(line.strip() for line in stderr_lines[-5:] if line.strip())
        error_msg = f"DSH exited with code {returncode}" + (f": {tail}" if tail else "")
        if outcome in ("no_turn", "completed"):
            outcome = "error"

    if error_msg is not None:
        error_msg = redact_text(error_msg)
    return session_id, final_response, outcome, error_msg


def normalize_dsh_events(
    *,
    raw_records: list[dict[str, Any]],
    raw_source: str,
    persona_prefix: str,
    version_key: str,
    agent_version: str,
    model: str,
    user_input: str,
    session_id: str | None,
) -> list[Event]:
    """Normalize sanitized durable DSH session events (or headless JSON projection) to Events."""
    events: list[Event] = []
    seq = 0
    root_turn_event_id: str | None = None
    active_step_event_id: str | None = None
    call_event_ids: dict[str, str] = {}

    def _emit(
        event_type: str,
        source: str,
        payload: dict[str, Any],
        *,
        event_id: str | None = None,
        parent_event_id: str | None = None,
        outcome: str = "ok",
        usage: dict[str, int] | None = None,
        timestamp: str | None = None,
    ) -> str:
        nonlocal seq
        eid = event_id or f"ev-{seq:04d}"
        ev = Event(
            seq=seq,
            event_id=eid,
            parent_event_id=parent_event_id,
            type=event_type,
            source=source,
            payload=redact_value(strip_reasoning(payload)),
            outcome=outcome,
            usage=dict(usage or {}),
            timestamp=timestamp,
        )
        events.append(ev)
        seq += 1
        return eid

    # Record actual supplied persona prefix with explicit provenance so single-factor
    # prompt upgrades are visible at the start of the aligned trajectory.
    _emit(
        "prompt.system",
        "prompt",
        {
            "persona_prefix": persona_prefix,
            "version_key": version_key,
            "agent_version": agent_version,
            "provenance": "configured_dsh_persona_prefix",
        },
        event_id="ev-prompt-system",
        parent_event_id=None,
    )

    if raw_source == "durable_session_jsonl":
        for rec in raw_records:
            rec_type = str(rec.get("type", ""))
            # Skip file header record.
            if not rec_type and "version" in rec and "id" in rec:
                continue
            if rec_type == "assistant/attempt":
                continue
            data = rec.get("data") if isinstance(rec.get("data"), dict) else {}
            ts_str = _format_event_timestamp(rec.get("time") or rec.get("ts") or rec.get("timestamp"))
            dsh_seq = rec.get("seq")
            ev_id = f"dsh-{dsh_seq}" if isinstance(dsh_seq, int) else None

            if rec_type in ("user/message", "inbox/user"):
                message = data.get("message") if isinstance(data.get("message"), dict) else data
                text = _join_text_blocks(message.get("content")) or user_input
                _emit(
                    "user.message",
                    "prompt",
                    {"text": text},
                    event_id=ev_id,
                    parent_event_id=root_turn_event_id,
                    timestamp=ts_str,
                )
            elif rec_type == "turn/start":
                root_turn_event_id = _emit(
                    "turn.start",
                    "runtime",
                    {"turn": data.get("turn"), "session_id": session_id},
                    event_id=ev_id,
                    parent_event_id="ev-prompt-system",
                    timestamp=ts_str,
                )
            elif rec_type == "step/start":
                active_step_event_id = _emit(
                    "step.start",
                    "runtime",
                    {"turn": data.get("turn"), "step": data.get("step")},
                    event_id=ev_id,
                    parent_event_id=root_turn_event_id,
                    timestamp=ts_str,
                )
            elif rec_type == "assistant/message":
                message = data.get("message") if isinstance(data.get("message"), dict) else {}
                text = _join_text_blocks(message.get("content"))
                usage = _extract_usage(data.get("usage"))
                source_meta = message.get("source") if isinstance(message.get("source"), dict) else {}
                content = message.get("content") if isinstance(message.get("content"), list) else []
                tool_call_names = [
                    str(block.get("name"))
                    for block in content
                    if isinstance(block, dict) and block.get("type") in ("tool-call", "tool_call") and block.get("name")
                ]
                gen_payload: dict[str, Any] = {
                    "model": data.get("model") or source_meta.get("model") or model,
                    "text": text,
                    "stop_reason": _assistant_finish_reason(data, message),
                }
                if tool_call_names:
                    gen_payload["tool_calls"] = tool_call_names
                _emit(
                    "model.generation",
                    "prompt",
                    gen_payload,
                    event_id=ev_id,
                    parent_event_id=active_step_event_id or root_turn_event_id,
                    usage=usage,
                    timestamp=ts_str,
                )
            elif rec_type == "tool/call":
                call_id = str(data.get("callId") or "")
                tool_name = str(data.get("name") or "")
                args = _parse_json_maybe(data.get("arguments"))
                eid = _emit(
                    "tool.call",
                    "tool",
                    {
                        "tool": tool_name,
                        "call_id": call_id,
                        "arguments": args,
                    },
                    event_id=ev_id,
                    parent_event_id=active_step_event_id or root_turn_event_id,
                    timestamp=ts_str,
                )
                if call_id:
                    call_event_ids[call_id] = eid
            elif rec_type == "tool/result":
                if rec.get("surfaceOp") not in (None, "append"):
                    continue
                message = data.get("message") if isinstance(data.get("message"), dict) else {}
                call_id = str(message.get("toolCallId") or data.get("callId") or "")
                is_error = bool(message.get("isError"))
                err = data.get("error")
                payload: dict[str, Any] = {
                    "call_id": call_id,
                    "result": _parse_json_maybe(_join_text_blocks(message.get("content"))),
                }
                if err is not None:
                    payload["error"] = err
                _emit(
                    "tool.result",
                    "tool",
                    payload,
                    event_id=ev_id,
                    parent_event_id=call_event_ids.get(call_id) or active_step_event_id or root_turn_event_id,
                    outcome="error" if is_error else "ok",
                    timestamp=ts_str,
                )
            elif rec_type == "step/end":
                _emit(
                    "step.end",
                    "runtime",
                    {"turn": data.get("turn"), "step": data.get("step")},
                    event_id=ev_id,
                    parent_event_id=active_step_event_id or root_turn_event_id,
                    usage=_extract_usage(data.get("usage")),
                    timestamp=ts_str,
                )
                active_step_event_id = None
            elif rec_type == "turn/end":
                reason = data.get("reason") if isinstance(data.get("reason"), dict) else {}
                kind = str(reason.get("kind") or "unknown")
                payload = {"turn": data.get("turn"), "reason": reason}
                outcome = "ok" if kind == "completed" else kind
                _emit(
                    "turn.end",
                    "runtime",
                    payload,
                    event_id=ev_id,
                    parent_event_id=root_turn_event_id,
                    outcome=outcome,
                    timestamp=ts_str,
                )
            elif rec_type == "llm/retry":
                _emit(
                    "llm.retry",
                    "runtime",
                    data,
                    event_id=ev_id,
                    parent_event_id=active_step_event_id or root_turn_event_id,
                    outcome="retry",
                    timestamp=ts_str,
                )
    else:
        # Fallback: normalize captured --json projection stream (no thinking events).
        _emit(
            "user.message",
            "prompt",
            {"text": user_input},
            event_id="ev-user-input",
            parent_event_id="ev-prompt-system",
        )
        for rec in raw_records:
            rec_type = str(rec.get("type", ""))
            if rec_type == "thinking":
                continue
            if rec_type == "text":
                _emit(
                    "model.generation",
                    "prompt",
                    {"model": model, "text": str(rec.get("text", ""))},
                    parent_event_id=active_step_event_id or root_turn_event_id,
                )
            elif rec_type == "tool_call":
                call_id = str(rec.get("callId") or "")
                eid = _emit(
                    "tool.call",
                    "tool",
                    {
                        "tool": str(rec.get("tool") or ""),
                        "call_id": call_id,
                        "arguments": rec.get("input", {}),
                    },
                    parent_event_id=active_step_event_id or root_turn_event_id,
                )
                if call_id:
                    call_event_ids[call_id] = eid
            elif rec_type == "tool_result":
                call_id = str(rec.get("callId") or "")
                status = str(rec.get("status") or "completed")
                payload = {
                    "call_id": call_id,
                    "result": _parse_json_maybe(rec.get("result")),
                }
                if "error" in rec:
                    payload["error"] = rec["error"]
                _emit(
                    "tool.result",
                    "tool",
                    payload,
                    parent_event_id=call_event_ids.get(call_id) or active_step_event_id or root_turn_event_id,
                    outcome="error" if status == "error" else "ok",
                )
            elif rec_type == "status":
                phase = str(rec.get("phase") or "")
                if phase == "turn_start":
                    root_turn_event_id = _emit("turn.start", "runtime", {"turn": rec.get("turn")}, parent_event_id="ev-prompt-system")
                elif phase == "step_start":
                    active_step_event_id = _emit("step.start", "runtime", {"turn": rec.get("turn"), "step": rec.get("step")}, parent_event_id=root_turn_event_id)
                elif phase == "step_end":
                    _emit("step.end", "runtime", {"turn": rec.get("turn"), "step": rec.get("step")}, parent_event_id=active_step_event_id or root_turn_event_id, usage=_extract_usage(rec.get("usage")))
                    active_step_event_id = None
                elif phase == "turn_end":
                    reason = rec.get("reason") if isinstance(rec.get("reason"), dict) else {}
                    kind = str(reason.get("kind") or "unknown")
                    _emit("turn.end", "runtime", {"turn": rec.get("turn"), "reason": reason}, parent_event_id=root_turn_event_id, outcome="ok" if kind == "completed" else kind)
            elif rec_type == "error":
                _emit("runtime.error", "runtime", {"message": str(rec.get("message", ""))}, parent_event_id=root_turn_event_id, outcome="error")

    return events


def _make_trace_id(task_id: str, version_key: str, trial_index: int) -> str:
    short = uuid.uuid4().hex[:8]
    return f"{task_id}__{version_key}__t{trial_index}__{short}"


def _allocate_trace_id(output_dir: Path, task_id: str, version_key: str, trial_index: int) -> str:
    for _ in range(16):
        trace_id = _make_trace_id(task_id, version_key, trial_index)
        if (
            not (output_dir / "runs" / f"{trace_id}.json").exists()
            and not (output_dir / "raw" / f"{trace_id}.jsonl").exists()
            and not (output_dir / EVIDENCE_DIRNAME / f"{trace_id}.json").exists()
        ):
            return trace_id
    raise RuntimeError(f"Unable to allocate unique trace_id for {task_id}/{version_key}/t{trial_index}")


def _build_provenance(harness_version: str, model: str) -> dict[str, str]:
    return {
        "kind": "live_model",
        "harness": "deepseek-harness",
        "harness_version": harness_version,
        "model": model,
        "provider": DEFAULT_PROVIDER_LABEL,
        "environment_kind": "local_controlled_sandbox",
    }


def _build_sampling_config(max_tokens: int) -> dict[str, Any]:
    return {
        "provider_default": True,
        "temperature": None,
        "seed": None,
        "max_tokens": int(max_tokens),
        "note": "dsh-llm-pi-ai does not expose temperature/seed overrides; provider defaults apply.",
    }


def _sampling_signature(sampling: dict[str, Any]) -> dict[str, Any]:
    return {
        "provider_default": sampling.get("provider_default"),
        "temperature": sampling.get("temperature"),
        "seed": sampling.get("seed"),
        "max_tokens": sampling.get("max_tokens"),
    }


def _trace_is_infra_error(trace: Trace) -> bool:
    explicit = trace.metadata.get("is_infra_error")
    if isinstance(explicit, bool):
        return explicit
    return bool(trace.error is not None and trace.metadata.get("outcome") != "completed")


def replay_grader_from_evidence(
    evidence_path: Path,
    *,
    task: Any | None = None,
    suite: Any | None = None,
) -> dict[str, Any]:
    """Verify integrity hashes in evidence/<trace-id>.json and replay the deterministic grader."""
    ev = _read_json_strict(evidence_path)
    if not isinstance(ev, dict):
        raise ExperimentValidationError(f"Evidence file must contain a JSON object: {evidence_path}")
    errors: list[str] = []
    if ev.get("schema_version") != EVIDENCE_SCHEMA_VERSION:
        errors.append(
            f"Unexpected evidence schema_version={ev.get('schema_version')!r}; expected {EVIDENCE_SCHEMA_VERSION}"
        )

    prov = ev.get("provenance")
    if not isinstance(prov, dict):
        errors.append("Missing or invalid evidence.provenance object")
        prov = {}
    final_state = ev.get("final_state")
    if not isinstance(final_state, dict):
        errors.append("Missing or invalid evidence.final_state object")
        final_state = {}
    tool_audit = ev.get("tool_audit")
    if not isinstance(tool_audit, list):
        errors.append("Missing or invalid evidence.tool_audit list")
        tool_audit = []
    final_response = ev.get("final_response")
    if not isinstance(final_response, str):
        errors.append("Missing or invalid evidence.final_response string")
        final_response = ""
    stored_grader = ev.get("grader_result")
    if not isinstance(stored_grader, dict):
        errors.append("Missing or invalid evidence.grader_result object")
        stored_grader = {}

    actual_final_hash = _canonical_sha256(final_state)
    if prov.get("final_state_sha256") != actual_final_hash:
        errors.append(
            f"final_state_sha256 mismatch: expected {prov.get('final_state_sha256')!r}, got {actual_final_hash!r}"
        )
    actual_audit_hash = _canonical_sha256(tool_audit)
    if prov.get("tool_audit_sha256") != actual_audit_hash:
        errors.append(
            f"tool_audit_sha256 mismatch: expected {prov.get('tool_audit_sha256')!r}, got {actual_audit_hash!r}"
        )
    if prov.get("audit_entry_count") != len(tool_audit):
        errors.append(
            f"audit_entry_count mismatch: expected {prov.get('audit_entry_count')!r}, got {len(tool_audit)}"
        )

    active_suite = suite
    active_task = task
    if active_task is None:
        active_suite = active_suite or _load_task_suite()
        task_id = ev.get("task_id")
        if task_id not in active_suite.TASKS_BY_ID:
            errors.append(f"Unknown task_id in evidence: {task_id!r}")
        else:
            active_task = active_suite.TASKS_BY_ID[task_id]

    grader_code_matches: bool | None = None
    replayed_grader: dict[str, Any] | None = None
    matches_stored = False
    is_infra_error = bool(ev.get("is_infra_error", False))

    if active_task is not None:
        expected_snapshot = _sanitized_snapshot(active_task.load_snapshot())
        expected_snapshot_digest = _canonical_sha256(expected_snapshot)
        if prov.get("snapshot_digest") != expected_snapshot_digest:
            errors.append(
                f"snapshot_digest mismatch: expected {prov.get('snapshot_digest')!r}, got {expected_snapshot_digest!r}"
            )
        if active_suite is not None:
            current_grader = _task_grader_provenance(active_suite, active_task)
            grader_code_matches = (
                prov.get("grader_version") == current_grader["grader_version"]
                and prov.get("grader_id") == current_grader["grader_id"]
                and prov.get("grader_code_sha256") == current_grader["grader_code_sha256"]
            )
        replayed_grader = redact_value(strip_reasoning(active_task.grader(final_state, tool_audit, final_response)))
        if is_infra_error:
            matches_stored = (
                stored_grader.get("passed") is False
                and replayed_grader.get("assertions") == stored_grader.get("assertions")
            )
        else:
            matches_stored = replayed_grader == stored_grader
        if not matches_stored:
            errors.append("Replayed grader output does not match stored evidence.grader_result")

    return {
        "ok": not errors,
        "integrity_errors": errors,
        "trace_id": ev.get("trace_id"),
        "task_id": ev.get("task_id"),
        "is_infra_error": is_infra_error,
        "grader_code_matches": grader_code_matches,
        "matches_stored": matches_stored,
        "stored_grader": stored_grader,
        "replayed_grader": replayed_grader,
    }


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _trace_has_regrade_metadata(trace: Trace) -> bool:
    trace_meta = trace.metadata
    trace_prov = trace_meta.get("provenance")
    has_initial_prov = isinstance(trace_prov, dict) and any(
        k in trace_prov
        for k in ("initial_grader_version", "initial_grader_id", "initial_grader_code_sha256")
    )
    return "grading_history" in trace_meta or "grading" in trace_meta or has_initial_prov


def _validate_evidence_file(
    evidence_path: Path,
    *,
    trace: Trace,
    version_key: str,
    expected_snapshot_digest: str,
    expected_prompt_digest: str,
    expected_task_input_digest: str,
    expected_grader: dict[str, str],
    experiment_id: str | None = None,
    active_task: Any | None = None,
    suite: Any | None = None,
    is_regraded: bool = False,
    initial_history: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ev = _read_json_strict(evidence_path)
    if not isinstance(ev, dict):
        raise ExperimentValidationError(f"Evidence file must contain a JSON object: {evidence_path}")
    if ev.get("schema_version") != EVIDENCE_SCHEMA_VERSION:
        raise ExperimentValidationError(
            f"Evidence {evidence_path} schema_version={ev.get('schema_version')!r} != {EVIDENCE_SCHEMA_VERSION}"
        )
    for field_name, expected in (
        ("trace_id", trace.trace_id),
        ("task_id", trace.task_id),
        ("version_key", version_key),
        ("agent_version", trace.agent_version),
        ("trial_index", trace.trial_index),
    ):
        if ev.get(field_name) != expected:
            raise ExperimentValidationError(
                f"Evidence {evidence_path} field {field_name}={ev.get(field_name)!r} != trace value {expected!r}"
            )
    if experiment_id is not None and "experiment_id" in ev and ev.get("experiment_id") != experiment_id:
        raise ExperimentValidationError(
            f"Evidence {evidence_path} experiment_id={ev.get('experiment_id')!r} != expected {experiment_id!r}"
        )
    if not isinstance(ev.get("final_state"), dict):
        raise ExperimentValidationError(f"Evidence {evidence_path} final_state must be a JSON object")
    if not isinstance(ev.get("tool_audit"), list):
        raise ExperimentValidationError(f"Evidence {evidence_path} tool_audit must be a JSON array")
    if not isinstance(ev.get("final_response"), str):
        raise ExperimentValidationError(f"Evidence {evidence_path} final_response must be a string")
    if not isinstance(ev.get("grader_result"), dict):
        raise ExperimentValidationError(f"Evidence {evidence_path} grader_result must be a JSON object")
    ev_prov = ev.get("provenance")
    if not isinstance(ev_prov, dict):
        raise ExperimentValidationError(f"Evidence {evidence_path} provenance must be a JSON object")

    trace_meta = trace.metadata
    if "is_infra_error" in trace_meta and not isinstance(trace_meta["is_infra_error"], bool):
        raise ExperimentValidationError(
            f"Run {trace.trace_id} metadata.is_infra_error must be a boolean"
        )
    if "is_infra_error" in ev and not isinstance(ev["is_infra_error"], bool):
        raise ExperimentValidationError(f"Evidence {evidence_path} is_infra_error must be a boolean")
    trace_is_infra = _trace_is_infra_error(trace)
    if "is_infra_error" in ev and ev["is_infra_error"] != trace_is_infra:
        raise ExperimentValidationError(
            f"Evidence {evidence_path} is_infra_error={ev['is_infra_error']!r} != trace {trace_is_infra!r}"
        )
    if "outcome" in ev and "outcome" in trace_meta and ev.get("outcome") != trace_meta.get("outcome"):
        raise ExperimentValidationError(
            f"Evidence {evidence_path} outcome={ev.get('outcome')!r} != trace {trace_meta.get('outcome')!r}"
        )
    if "error" in ev and ev.get("error") != trace.error:
        raise ExperimentValidationError(
            f"Evidence {evidence_path} error={ev.get('error')!r} != trace error {trace.error!r}"
        )
    if "raw_path" in ev_prov and "raw_path" in trace_meta and ev_prov.get("raw_path") != trace_meta.get("raw_path"):
        raise ExperimentValidationError(
            f"Evidence {evidence_path} provenance.raw_path={ev_prov.get('raw_path')!r} "
            f"!= trace raw_path {trace_meta.get('raw_path')!r}"
        )
    if "final_response" in trace_meta and ev["final_response"] != trace_meta["final_response"]:
        raise ExperimentValidationError(
            f"Evidence {evidence_path} final_response does not match trace.metadata.final_response"
        )
    summarize_state = resolve_summarize_final_state(suite)
    expected_summary = redact_value(summarize_state(ev["final_state"]))
    if _canonical_json(expected_summary) != _canonical_json(redact_value(trace.final_state)):
        raise ExperimentValidationError(
            f"Evidence {evidence_path} final_state summary does not match trace.final_state"
        )

    is_sandbox_ev = ev_prov.get("kind") == "independent_sandbox_evidence"
    trace_prov = trace_meta.get("provenance") if isinstance(trace_meta.get("provenance"), dict) else {}
    if is_sandbox_ev:
        for req_key in (
            "final_state_sha256",
            "tool_audit_sha256",
            "audit_entry_count",
            "snapshot_digest",
            "prompt_digest",
            "task_input_digest",
        ):
            if req_key not in ev_prov:
                raise ExperimentValidationError(
                    f"Evidence {evidence_path} provenance missing required key {req_key!r}"
                )
        for req_key in ("grader_version", "grader_id", "grader_code_sha256"):
            val = ev_prov.get(req_key)
            if not isinstance(val, str) or not val.strip():
                raise ExperimentValidationError(
                    f"Evidence {evidence_path} provenance.{req_key} must be a non-empty string"
                )
        for req_key in (
            "final_state_sha256",
            "tool_audit_sha256",
            "snapshot_digest",
            "prompt_digest",
            "task_input_digest",
        ):
            if req_key not in trace_prov:
                raise ExperimentValidationError(
                    f"Run {trace.trace_id} provenance missing required key {req_key!r}"
                )

    actual_final_hash = _canonical_sha256(ev["final_state"])
    if ev_prov.get("final_state_sha256") != actual_final_hash:
        raise ExperimentValidationError(
            f"Evidence {evidence_path} final_state_sha256 mismatch "
            f"({ev_prov.get('final_state_sha256')!r} != {actual_final_hash!r})"
        )
    if "tool_audit_sha256" in ev_prov:
        actual_audit_hash = _canonical_sha256(ev["tool_audit"])
        if ev_prov.get("tool_audit_sha256") != actual_audit_hash:
            raise ExperimentValidationError(
                f"Evidence {evidence_path} tool_audit_sha256 mismatch "
                f"({ev_prov.get('tool_audit_sha256')!r} != {actual_audit_hash!r})"
            )
    if "audit_entry_count" in ev_prov and (
        not _is_strict_int(ev_prov.get("audit_entry_count"))
        or ev_prov.get("audit_entry_count") != len(ev["tool_audit"])
    ):
        raise ExperimentValidationError(
            f"Evidence {evidence_path} audit_entry_count mismatch "
            f"({ev_prov.get('audit_entry_count')!r} != {len(ev['tool_audit'])})"
        )
    for key, expected in (
        ("snapshot_digest", expected_snapshot_digest),
        ("prompt_digest", expected_prompt_digest),
        ("task_input_digest", expected_task_input_digest),
    ):
        if key in ev_prov and ev_prov.get(key) != expected:
            raise ExperimentValidationError(
                f"Evidence {evidence_path} provenance.{key}={ev_prov.get(key)!r} != expected {expected!r}"
            )
    for key in ("final_state_sha256", "tool_audit_sha256", "snapshot_digest", "prompt_digest", "task_input_digest"):
        if key in trace_prov and ev_prov.get(key) != trace_prov.get(key):
            raise ExperimentValidationError(
                f"Evidence {evidence_path} provenance.{key} does not match trace.metadata.provenance.{key}"
            )
    if "audit_entry_count" in trace_prov and ev_prov.get("audit_entry_count") != trace_prov.get("audit_entry_count"):
        raise ExperimentValidationError(
            f"Evidence {evidence_path} provenance.audit_entry_count does not match trace.metadata.provenance.audit_entry_count"
        )

    is_infra_error = bool(ev.get("is_infra_error", False)) or trace_is_infra
    ev_grader = ev["grader_result"]
    if is_regraded:
        if not isinstance(initial_history, dict):
            raise ExperimentValidationError(
                f"Run {trace.trace_id} missing valid initial grading_history entry for regraded evidence"
            )
        for key in ("grader_version", "grader_id", "grader_code_sha256"):
            ev_val = ev_prov.get(key)
            init_prov_key = f"initial_{key}"
            if init_prov_key not in trace_prov:
                raise ExperimentValidationError(
                    f"Run {trace.trace_id} provenance missing {init_prov_key!r} for regraded evidence"
                )
            if ev_val != initial_history.get(key):
                raise ExperimentValidationError(
                    f"Evidence {evidence_path} provenance.{key}={ev_val!r} "
                    f"!= initial grading_history {initial_history.get(key)!r}"
                )
            if ev_val != trace_prov.get(init_prov_key):
                raise ExperimentValidationError(
                    f"Evidence {evidence_path} provenance.{key}={ev_val!r} "
                    f"!= trace.metadata.provenance.{init_prov_key}={trace_prov.get(init_prov_key)!r}"
                )
        if _canonical_json(ev_grader) != _canonical_json(initial_history.get("grader")):
            raise ExperimentValidationError(
                f"Evidence {evidence_path} grader_result does not match initial grading_history grader"
            )
        if ev_grader.get("passed") is not initial_history.get("passed"):
            raise ExperimentValidationError(
                f"Evidence {evidence_path} grader_result.passed={ev_grader.get('passed')!r} "
                f"!= initial grading_history passed={initial_history.get('passed')!r}"
            )
        if is_infra_error and ev_grader.get("passed") is not False:
            raise ExperimentValidationError(
                f"Evidence {evidence_path} marks infra error but original grader_result.passed is not False"
            )
        return ev

    for key in ("grader_version", "grader_id", "grader_code_sha256"):
        if key in ev_prov and ev_prov.get(key) != expected_grader[key]:
            raise ExperimentValidationError(
                f"Evidence {evidence_path} provenance.{key}={ev_prov.get(key)!r} "
                f"!= expected {expected_grader[key]!r}"
            )
        if key in trace_prov and ev_prov.get(key) != trace_prov.get(key):
            raise ExperimentValidationError(
                f"Evidence {evidence_path} provenance.{key} does not match trace.metadata.provenance.{key}"
            )
    if "grader" in trace_meta and _canonical_json(trace_meta["grader"]) != _canonical_json(ev_grader):
        raise ExperimentValidationError(
            f"Evidence {evidence_path} grader_result does not match trace.metadata.grader"
        )
    if ev_grader.get("passed") is not trace.passed:
        raise ExperimentValidationError(
            f"Evidence {evidence_path} grader_result.passed={ev_grader.get('passed')!r} "
            f"!= trace.passed={trace.passed!r}"
        )
    if is_infra_error and trace.passed is not False:
        raise ExperimentValidationError(
            f"Run {trace.trace_id} is marked as infra error but trace.passed is not False"
        )
    if active_task is not None and all(
        ev_prov.get(k) == expected_grader[k] for k in ("grader_version", "grader_id", "grader_code_sha256")
    ):
        replayed = redact_value(
            strip_reasoning(active_task.grader(ev["final_state"], ev["tool_audit"], ev["final_response"]))
        )
        if is_infra_error:
            matches = (
                ev_grader.get("passed") is False
                and _canonical_json(replayed.get("assertions")) == _canonical_json(ev_grader.get("assertions"))
            )
        else:
            matches = _canonical_json(replayed) == _canonical_json(ev_grader)
        if not matches:
            raise ExperimentValidationError(
                f"Evidence {evidence_path} grader_result does not match recomputed grade from saved evidence"
            )
    return ev


def _validate_regraded_trace(
    *,
    trace: Trace,
    task: Any,
    suite: Any,
    evidence_path: Path | None,
    validated_ev: dict[str, Any] | None,
) -> None:
    """Validate regrade metadata, history chain, original capture provenance, and current grade."""
    regrade_mod = _load_regrade_module()
    expected_grader_info = regrade_mod._task_grader_info(suite, task)
    trace_meta = trace.metadata
    trace_prov = trace_meta.get("provenance")
    if not isinstance(trace_prov, dict):
        raise ExperimentValidationError(f"Regraded run {trace.trace_id} missing metadata.provenance object")

    history = trace_meta.get("grading_history")
    if not isinstance(history, list) or len(history) < 2:
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} must have metadata.grading_history list with at least 2 entries"
        )
    for idx, entry in enumerate(history):
        if not isinstance(entry, dict):
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}] must be a JSON object"
            )
        if not _is_strict_int(entry.get("entry_index")) or entry.get("entry_index") != idx:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}].entry_index must equal {idx}"
            )
        expected_kind = "initial" if idx == 0 else "regrade"
        if entry.get("kind") != expected_kind:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}].kind={entry.get('kind')!r} "
                f"!= expected {expected_kind!r}"
            )
        if not isinstance(entry.get("passed"), bool):
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}].passed must be a boolean"
            )

    initial_entry = history[0]
    latest_entry = history[-1]
    if evidence_path is not None:
        if validated_ev is None:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} missing validated independent evidence"
            )
        expected_source = regrade_mod.EVIDENCE_SOURCE_INDEPENDENT
        if initial_entry.get("evidence_source") != expected_source:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[0].evidence_source="
                f"{initial_entry.get('evidence_source')!r} != {expected_source!r}"
            )
        if not isinstance(initial_entry.get("grader"), dict):
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[0].grader must be a JSON object"
            )
        actual_final_state = validated_ev["final_state"]
        actual_tool_audit = validated_ev["tool_audit"]
        actual_final_response = validated_ev["final_response"]
        actual_state_sha256 = validated_ev["provenance"].get("final_state_sha256")
        actual_audit_sha256 = validated_ev["provenance"].get("tool_audit_sha256")
        expected_is_infra = bool(validated_ev.get("is_infra_error", False)) or _trace_is_infra_error(trace)
    else:
        expected_source = regrade_mod.EVIDENCE_SOURCE_RECONSTRUCTED
        if initial_entry.get("evidence_source") != "original_run_unarchived":
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[0].evidence_source="
                f"{initial_entry.get('evidence_source')!r} != 'original_run_unarchived'"
            )
        if initial_entry.get("grader") is not None and not isinstance(initial_entry.get("grader"), dict):
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[0].grader must be a JSON object or null"
            )
        recon, recon_errors = regrade_mod.reconstruct_evidence_from_trace(trace, task)
        if recon_errors or recon is None:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} failed trace evidence reconstruction: "
                + "; ".join(recon_errors or ["unknown error"])
            )
        actual_final_state = recon["final_state"]
        actual_tool_audit = recon["tool_audit"]
        actual_final_response = recon["final_response"]
        actual_state_sha256 = recon["evidence_final_state_sha256"]
        actual_audit_sha256 = recon["evidence_tool_audit_sha256"]
        expected_is_infra = bool(recon["is_infra_error"])

    # Verify trace provenance preserves initial grader identity and matches current expected grader.
    for key in ("grader_version", "grader_id", "grader_code_sha256"):
        init_key = f"initial_{key}"
        if init_key not in trace_prov:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} provenance missing {init_key!r}"
            )
        if trace_prov.get(init_key) != initial_entry.get(key):
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} provenance.{init_key}={trace_prov.get(init_key)!r} "
                f"!= grading_history[0].{key}={initial_entry.get(key)!r}"
            )
    for key in ("grader_version", "grader_revision", "grader_source", "grader_id", "grader_code_sha256"):
        if key not in trace_prov or trace_prov.get(key) != expected_grader_info[key]:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} provenance.{key}={trace_prov.get(key)!r} "
                f"!= expected {expected_grader_info[key]!r}"
            )
    if trace_prov.get("evidence_source") != expected_source:
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} provenance.evidence_source={trace_prov.get('evidence_source')!r} "
            f"!= expected {expected_source!r}"
        )

    # Verify append-only regrade history chain against actual saved evidence digests.
    for idx in range(1, len(history)):
        prev_entry = history[idx - 1]
        entry = history[idx]
        if entry.get("previous_passed") is not prev_entry.get("passed"):
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}].previous_passed does not match prior entry"
            )
        if entry.get("previous_grader_version") != prev_entry.get("grader_version"):
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}].previous_grader_version "
                "does not match prior entry"
            )
        if not isinstance(entry.get("grader"), dict):
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}].grader must be a JSON object"
            )
        if entry["grader"].get("passed") is not entry.get("passed"):
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}].passed does not match entry grader.passed"
            )
        expected_changes = regrade_mod._compute_assertion_changes(prev_entry.get("grader"), entry["grader"])
        expected_changed = (prev_entry.get("passed") != entry.get("passed")) or bool(expected_changes)
        if entry.get("changed") is not expected_changed:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}].changed does not match history transition"
            )
        if _canonical_json(entry.get("assertion_changes")) != _canonical_json(expected_changes):
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}].assertion_changes "
                "does not match history transition"
            )
        if entry.get("state_sha256") != actual_state_sha256:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}].state_sha256 does not match saved evidence"
            )
        if entry.get("audit_sha256") != actual_audit_sha256:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}].audit_sha256 does not match saved evidence"
            )
        if (
            not _is_strict_int(entry.get("evidence_audit_count"))
            or entry.get("evidence_audit_count") != len(actual_tool_audit)
        ):
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}].evidence_audit_count "
                "does not match saved evidence"
            )
        if entry.get("evidence_source") != expected_source:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}].evidence_source "
                f"!= expected {expected_source!r}"
            )
        if entry.get("is_infra_error") is not expected_is_infra:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}].is_infra_error "
                f"!= expected {expected_is_infra!r}"
            )
        if expected_is_infra and entry.get("passed") is not False:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} grading_history[{idx}] marks infra error with passed != False"
            )

    # Verify latest history entry and metadata.grading summary match current expected grader identity.
    for key in ("grader_version", "grader_revision", "grader_source", "grader_id", "grader_code_sha256"):
        if latest_entry.get(key) != expected_grader_info[key]:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} latest grading_history.{key}={latest_entry.get(key)!r} "
                f"!= expected {expected_grader_info[key]!r}"
            )
    if latest_entry.get("passed") is not trace.passed:
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} trace.passed={trace.passed!r} "
            f"!= latest grading_history.passed={latest_entry.get('passed')!r}"
        )
    if _canonical_json(latest_entry.get("grader")) != _canonical_json(trace_meta.get("grader")):
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} metadata.grader does not match latest grading_history grader"
        )

    grading_summary = trace_meta.get("grading")
    if not isinstance(grading_summary, dict):
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} missing metadata.grading summary object"
        )
    if grading_summary.get("effective_passed") is not trace.passed:
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} metadata.grading.effective_passed does not match trace.passed"
        )
    for key in ("grader_version", "grader_revision", "grader_source", "grader_id", "grader_code_sha256"):
        if grading_summary.get(key) != expected_grader_info[key]:
            raise ExperimentValidationError(
                f"Regraded run {trace.trace_id} metadata.grading.{key}={grading_summary.get(key)!r} "
                f"!= expected {expected_grader_info[key]!r}"
            )
    if grading_summary.get("evidence_source") != expected_source:
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} metadata.grading.evidence_source "
            f"!= expected {expected_source!r}"
        )
    if grading_summary.get("initial_passed") is not initial_entry.get("passed"):
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} metadata.grading.initial_passed does not match grading_history[0]"
        )
    if grading_summary.get("initial_grader_version") != initial_entry.get("grader_version"):
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} metadata.grading.initial_grader_version "
            "does not match grading_history[0]"
        )
    if not _is_strict_int(grading_summary.get("revision_count")) or grading_summary.get("revision_count") != len(history):
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} metadata.grading.revision_count does not match len(grading_history)"
        )
    latest_regraded_at = latest_entry.get("regraded_at")
    if not isinstance(latest_regraded_at, str) or not latest_regraded_at.strip():
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} latest grading_history.regraded_at must be a non-empty string"
        )
    if grading_summary.get("regraded_at") != latest_regraded_at:
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} metadata.grading.regraded_at does not match latest grading_history"
        )

    # Recompute current grade from actual saved evidence so forged passed/history cannot bypass.
    raw_grader = task.grader(actual_final_state, actual_tool_audit, actual_final_response)
    expected_regraded_grader = redact_value(regrade_mod._strip_reasoning(raw_grader))
    if expected_is_infra:
        expected_passed = False
        expected_regraded_grader["passed"] = False
    else:
        expected_passed = bool(expected_regraded_grader["passed"])
    expected_regraded_grader["grader_version"] = expected_grader_info["grader_version"]
    expected_regraded_grader["grader_revision"] = expected_grader_info["grader_revision"]
    expected_regraded_grader["grader_source"] = expected_grader_info["grader_source"]
    expected_regraded_grader["grader_id"] = expected_grader_info["grader_id"]
    expected_regraded_grader["grader_code_sha256"] = expected_grader_info["grader_code_sha256"]
    expected_regraded_grader["evidence_source"] = expected_source

    if trace.passed is not expected_passed:
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} trace.passed={trace.passed!r} "
            f"does not match recomputed current grade passed={expected_passed!r}"
        )
    if _canonical_json(trace_meta.get("grader")) != _canonical_json(expected_regraded_grader):
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} metadata.grader does not match recomputed grade from saved evidence"
        )
    if _canonical_json(latest_entry.get("grader")) != _canonical_json(expected_regraded_grader):
        raise ExperimentValidationError(
            f"Regraded run {trace.trace_id} latest grading_history grader does not match recomputed grade"
        )

    # If the original capture used the exact same grader identity as today, verify stored original grader too.
    if validated_ev is not None and all(
        initial_entry.get(k) == expected_grader_info[k]
        for k in ("grader_version", "grader_id", "grader_code_sha256")
    ):
        ev_grader = validated_ev["grader_result"]
        replayed_orig = redact_value(strip_reasoning(raw_grader))
        if expected_is_infra:
            orig_ok = (
                ev_grader.get("passed") is False
                and _canonical_json(replayed_orig.get("assertions")) == _canonical_json(ev_grader.get("assertions"))
            )
        else:
            orig_ok = _canonical_json(replayed_orig) == _canonical_json(ev_grader)
        if not orig_ok:
            raise ExperimentValidationError(
                f"Evidence {evidence_path} original grader_result does not match recomputed grade "
                "for same-version regrade"
            )


def _validate_experiment_meta_grading(
    meta: dict[str, Any],
    *,
    meta_path: Path,
    suite: Any,
    suite_grader_version: str,
    suite_grader_code_sha: str,
    require_regrade_meta: bool,
) -> None:
    has_meta_gh = "grading_history" in meta
    has_meta_g = "grading" in meta
    config = meta.get("config") if isinstance(meta.get("config"), dict) else {}
    suite_grader_revision = str(getattr(suite, "GRADER_REVISION", suite_grader_version))
    suite_grader_source = str(getattr(suite, "GRADER_SOURCE", getattr(suite, "__file__", "unknown")))

    if "grader_revision" in config and config["grader_revision"] != suite_grader_revision:
        raise ExperimentValidationError(
            f"Incompatible grader_revision: existing={config['grader_revision']!r}, "
            f"current={suite_grader_revision!r}"
        )
    if "grader_source" in config and config["grader_source"] != suite_grader_source:
        raise ExperimentValidationError(
            f"Incompatible grader_source: existing={config['grader_source']!r}, "
            f"current={suite_grader_source!r}"
        )

    if not has_meta_gh and not has_meta_g and not require_regrade_meta:
        return

    if not has_meta_gh or not has_meta_g:
        raise ExperimentValidationError(
            f"{meta_path} must contain both grading_history and grading for a regraded experiment"
        )
    for req_cfg_key, expected in (
        ("grader_version", suite_grader_version),
        ("grader_revision", suite_grader_revision),
        ("grader_source", suite_grader_source),
        ("grader_code_sha256", suite_grader_code_sha),
    ):
        if req_cfg_key not in config or config.get(req_cfg_key) != expected:
            raise ExperimentValidationError(
                f"{meta_path}.config.{req_cfg_key}={config.get(req_cfg_key)!r} != expected {expected!r}"
            )
    if not isinstance(config.get("grader_ids"), dict):
        raise ExperimentValidationError(
            f"{meta_path}.config.grader_ids must be a JSON object for a regraded experiment"
        )

    meta_gh = meta.get("grading_history")
    if not isinstance(meta_gh, list) or len(meta_gh) < 2:
        raise ExperimentValidationError(
            f"{meta_path}.grading_history must be a list with at least 2 entries"
        )
    for idx, entry in enumerate(meta_gh):
        if not isinstance(entry, dict):
            raise ExperimentValidationError(f"{meta_path}.grading_history[{idx}] must be a JSON object")
        if not _is_strict_int(entry.get("entry_index")) or entry.get("entry_index") != idx:
            raise ExperimentValidationError(
                f"{meta_path}.grading_history[{idx}].entry_index must equal {idx}"
            )
        expected_kind = "initial" if idx == 0 else "regrade"
        if entry.get("kind") != expected_kind:
            raise ExperimentValidationError(
                f"{meta_path}.grading_history[{idx}].kind={entry.get('kind')!r} != {expected_kind!r}"
            )
        if idx > 0 and entry.get("previous_pass_count") != meta_gh[idx - 1].get("pass_count"):
            raise ExperimentValidationError(
                f"{meta_path}.grading_history[{idx}].previous_pass_count does not match prior entry"
            )

    latest = meta_gh[-1]
    initial = meta_gh[0]
    for key, expected in (
        ("grader_version", suite_grader_version),
        ("grader_revision", suite_grader_revision),
        ("grader_source", suite_grader_source),
        ("grader_code_sha256", suite_grader_code_sha),
    ):
        if latest.get(key) != expected:
            raise ExperimentValidationError(
                f"{meta_path}.grading_history[-1].{key}={latest.get(key)!r} != expected {expected!r}"
            )

    meta_grading = meta.get("grading")
    if not isinstance(meta_grading, dict):
        raise ExperimentValidationError(f"{meta_path}.grading must be a JSON object")
    for key, expected in (
        ("grader_version", suite_grader_version),
        ("grader_revision", suite_grader_revision),
        ("grader_source", suite_grader_source),
        ("grader_code_sha256", suite_grader_code_sha),
    ):
        if meta_grading.get(key) != expected:
            raise ExperimentValidationError(
                f"{meta_path}.grading.{key}={meta_grading.get(key)!r} != expected {expected!r}"
            )
    if (
        not _is_strict_int(meta_grading.get("revision_count"))
        or meta_grading.get("revision_count") != len(meta_gh)
    ):
        raise ExperimentValidationError(
            f"{meta_path}.grading.revision_count does not match len(grading_history)"
        )
    if meta_grading.get("initial_pass_count") != initial.get("pass_count"):
        raise ExperimentValidationError(
            f"{meta_path}.grading.initial_pass_count does not match grading_history[0].pass_count"
        )
    latest_regraded_at = latest.get("regraded_at")
    if not isinstance(latest_regraded_at, str) or not latest_regraded_at.strip():
        raise ExperimentValidationError(
            f"{meta_path}.grading_history[-1].regraded_at must be a non-empty string"
        )
    if meta_grading.get("regraded_at") != latest_regraded_at:
        raise ExperimentValidationError(
            f"{meta_path}.grading.regraded_at does not match grading_history[-1].regraded_at"
        )


def _validate_and_load_existing_experiment(
    *,
    output_dir: Path,
    suite: Any,
    harness_version: str,
    requested_experiment_id: str | None,
    requested_title: str | None,
    requested_trials: int | None,
    requested_task_ids: list[str] | None,
    requested_versions: list[str] | None,
    requested_model: str | None,
    requested_max_tokens: int | None,
    requested_timeout_seconds: int | None,
    requested_runner: str = "dsh",
    requested_ablation_raw: list[str] | None = None,
    requested_enable_dsh_rows: list[str] | None = None,
) -> dict[str, Any]:
    """Validate existing experiment files and compatibility before any model request."""
    if not output_dir.exists() or not output_dir.is_dir():
        raise ExperimentValidationError(
            f"Cannot --resume: experiment directory does not exist: {output_dir}"
        )

    meta_path = output_dir / "experiment.meta.json"
    manifest_path = output_dir / "manifest.json"
    meta = _read_json_strict(meta_path)
    if not isinstance(meta, dict):
        raise ExperimentValidationError(f"{meta_path} must contain a JSON object")
    if meta.get("schema_version") != 1:
        raise ExperimentValidationError(
            f"Unsupported experiment schema_version={meta.get('schema_version')!r}; expected 1"
        )

    meta_id = meta.get("id")
    if not isinstance(meta_id, str) or not meta_id.strip():
        raise ExperimentValidationError(f"{meta_path}.id must be a non-empty string")
    if requested_experiment_id is not None and requested_experiment_id != meta_id:
        raise ExperimentValidationError(
            f"Incompatible --experiment-id={requested_experiment_id!r}; existing experiment id is {meta_id!r}"
        )

    created_at = meta.get("created_at")
    if not isinstance(created_at, str) or not created_at.strip():
        raise ExperimentValidationError(f"{meta_path}.created_at must be a non-empty string")

    meta_title = meta.get("title")
    if not isinstance(meta_title, str) or not meta_title.strip():
        raise ExperimentValidationError(f"{meta_path}.title must be a non-empty string")
    if requested_title is not None and requested_title != meta_title:
        raise ExperimentValidationError(
            f"Incompatible --title={requested_title!r}; existing experiment title is {meta_title!r}"
        )

    status = meta.get("status")
    if not isinstance(status, str) or status not in _VALID_EXPERIMENT_STATUSES:
        raise ExperimentValidationError(
            f"Invalid {meta_path}.status={status!r}; expected one of {sorted(_VALID_EXPERIMENT_STATUSES)}"
        )

    config_pre = meta.get("config")
    if not isinstance(config_pre, dict):
        raise ExperimentValidationError(f"{meta_path}.config must be a JSON object")
    existing_runner = str(config_pre.get("runner") or "dsh")
    if existing_runner not in VALID_RUNNERS:
        raise ExperimentValidationError(
            f"Unsupported existing config.runner={existing_runner!r}; expected one of {sorted(VALID_RUNNERS)}"
        )
    if requested_runner != existing_runner:
        raise ExperimentValidationError(
            f"Incompatible --runner={requested_runner!r}; existing experiment uses {existing_runner!r}"
        )
    if existing_runner == "cmd":
        expected_kind, expected_harness, expected_provider = "external_cmd", "external-cmd", "external"
    else:
        expected_kind, expected_harness, expected_provider = "live_model", "deepseek-harness", DEFAULT_PROVIDER_LABEL

    provenance = meta.get("provenance")
    if not isinstance(provenance, dict):
        raise ExperimentValidationError(f"{meta_path}.provenance must be a JSON object")
    if provenance.get("kind") != expected_kind:
        raise ExperimentValidationError(
            f"Incompatible provenance.kind={provenance.get('kind')!r}; expected {expected_kind!r}"
        )
    if provenance.get("harness") != expected_harness:
        raise ExperimentValidationError(
            f"Incompatible provenance.harness={provenance.get('harness')!r}; expected {expected_harness!r}"
        )
    if provenance.get("provider") != expected_provider:
        raise ExperimentValidationError(
            f"Incompatible provenance.provider={provenance.get('provider')!r}; expected {expected_provider!r}"
        )
    existing_model = provenance.get("model")
    if not isinstance(existing_model, str) or not existing_model.strip():
        raise ExperimentValidationError(f"{meta_path}.provenance.model must be a non-empty string")
    if requested_model is not None and requested_model != existing_model:
        raise ExperimentValidationError(
            f"Incompatible --model={requested_model!r}; existing experiment uses {existing_model!r}"
        )
    existing_harness_version = provenance.get("harness_version")
    if not isinstance(existing_harness_version, str) or not existing_harness_version.strip():
        raise ExperimentValidationError(f"{meta_path}.provenance.harness_version must be a non-empty string")
    if existing_harness_version != harness_version:
        raise ExperimentValidationError(
            f"Incompatible harness_version: current DSH is {harness_version!r}, "
            f"existing experiment recorded {existing_harness_version!r}"
        )

    config = meta.get("config")
    if not isinstance(config, dict):
        raise ExperimentValidationError(f"{meta_path}.config must be a JSON object")
    existing_trials = config.get("trials")
    if isinstance(existing_trials, bool) or not isinstance(existing_trials, int) or existing_trials < 1:
        raise ExperimentValidationError(f"{meta_path}.config.trials must be a positive integer")
    target_trials = existing_trials if requested_trials is None else requested_trials
    if target_trials < existing_trials:
        raise ExperimentValidationError(
            f"Cannot decrease --trials from {existing_trials} to {target_trials} on --resume"
        )

    if config.get("baseline_version") != suite.BASELINE_VERSION:
        raise ExperimentValidationError(
            f"Incompatible baseline_version: existing={config.get('baseline_version')!r}, "
            f"current={suite.BASELINE_VERSION!r}"
        )
    if config.get("candidate_version") != suite.CANDIDATE_VERSION:
        raise ExperimentValidationError(
            f"Incompatible candidate_version: existing={config.get('candidate_version')!r}, "
            f"current={suite.CANDIDATE_VERSION!r}"
        )

    existing_versions_raw = config.get("versions")
    if (
        not isinstance(existing_versions_raw, list)
        or not existing_versions_raw
        or any(not isinstance(v, str) or v not in _VALID_VERSIONS for v in existing_versions_raw)
        or len(set(existing_versions_raw)) != len(existing_versions_raw)
    ):
        raise ExperimentValidationError(
            f"Invalid {meta_path}.config.versions={existing_versions_raw!r}; expected unique subset of {_VALID_VERSIONS}"
        )
    existing_versions = list(existing_versions_raw)
    if requested_versions is not None and set(requested_versions) != set(existing_versions):
        raise ExperimentValidationError(
            f"Incompatible --versions={requested_versions}; existing experiment uses {existing_versions}"
        )

    existing_task_ids_raw = config.get("task_ids")
    if (
        not isinstance(existing_task_ids_raw, list)
        or not existing_task_ids_raw
        or any(not isinstance(tid, str) or not tid.strip() for tid in existing_task_ids_raw)
        or len(set(existing_task_ids_raw)) != len(existing_task_ids_raw)
    ):
        raise ExperimentValidationError(
            f"Invalid {meta_path}.config.task_ids={existing_task_ids_raw!r}"
        )
    unknown_existing_tasks = [tid for tid in existing_task_ids_raw if tid not in suite.TASKS_BY_ID]
    if unknown_existing_tasks:
        raise ExperimentValidationError(
            f"Existing experiment references unknown task id(s): {unknown_existing_tasks}"
        )
    existing_task_ids = list(existing_task_ids_raw)
    if requested_task_ids is not None and set(requested_task_ids) != set(existing_task_ids):
        raise ExperimentValidationError(
            f"Incompatible --tasks={requested_task_ids}; existing experiment uses {existing_task_ids}"
        )

    tasks_raw = meta.get("tasks")
    if not isinstance(tasks_raw, list) or len(tasks_raw) != len(existing_task_ids):
        raise ExperimentValidationError(
            f"{meta_path}.tasks must match config.task_ids ({existing_task_ids})"
        )
    seen_meta_tasks: set[str] = set()
    for item in tasks_raw:
        if not isinstance(item, dict):
            raise ExperimentValidationError(f"{meta_path}.tasks entries must be JSON objects")
        tid = item.get("id")
        if not isinstance(tid, str) or tid not in suite.TASKS_BY_ID or tid not in existing_task_ids:
            raise ExperimentValidationError(f"Incompatible task entry in {meta_path}.tasks: {tid!r}")
        if tid in seen_meta_tasks:
            raise ExperimentValidationError(f"Duplicate task entry in {meta_path}.tasks: {tid!r}")
        seen_meta_tasks.add(tid)
        expected_meta = task_meta_dict(suite.TASKS_BY_ID[tid])
        for field_name in ("id", "title", "description", "split"):
            if item.get(field_name) != expected_meta[field_name]:
                raise ExperimentValidationError(
                    f"Incompatible task metadata for {tid!r}.{field_name}: existing differs from current suite"
                )
    if seen_meta_tasks != set(existing_task_ids):
        raise ExperimentValidationError(f"{meta_path}.tasks does not match config.task_ids")

    existing_sampling = config.get("sampling")
    if not isinstance(existing_sampling, dict):
        raise ExperimentValidationError(f"{meta_path}.config.sampling must be a JSON object")
    existing_max_tokens = existing_sampling.get("max_tokens")
    if isinstance(existing_max_tokens, bool) or not isinstance(existing_max_tokens, int) or existing_max_tokens < 1:
        raise ExperimentValidationError(f"{meta_path}.config.sampling.max_tokens must be a positive integer")
    target_max_tokens = existing_max_tokens if requested_max_tokens is None else requested_max_tokens
    expected_sampling = _build_sampling_config(target_max_tokens)
    if _sampling_signature(existing_sampling) != _sampling_signature(expected_sampling):
        raise ExperimentValidationError(
            f"Incompatible sampling config: existing={_sampling_signature(existing_sampling)}, "
            f"requested={_sampling_signature(expected_sampling)}"
        )

    existing_timeout = config.get("timeout_seconds")
    if requested_timeout_seconds is not None:
        target_timeout = requested_timeout_seconds
    elif isinstance(existing_timeout, int) and not isinstance(existing_timeout, bool) and existing_timeout >= 10:
        target_timeout = existing_timeout
    else:
        target_timeout = DEFAULT_TIMEOUT_SECONDS

    # Validate manifest.json against current ChangeManifest and prompts.
    manifest_raw = _read_json_strict(manifest_path)
    if not isinstance(manifest_raw, dict):
        raise ExperimentValidationError(f"{manifest_path} must contain a JSON object")
    try:
        existing_manifest = ChangeManifest.from_dict(manifest_raw)
    except ValueError as exc:
        raise ExperimentValidationError(f"Malformed {manifest_path}: {exc}") from exc
    expected_manifest = ChangeManifest.from_dict(suite.build_change_manifest(harness_version))
    if existing_manifest.baseline_version != expected_manifest.baseline_version:
        raise ExperimentValidationError(
            f"Incompatible manifest.baseline_version={existing_manifest.baseline_version!r}; "
            f"expected {expected_manifest.baseline_version!r}"
        )
    if existing_manifest.candidate_version != expected_manifest.candidate_version:
        raise ExperimentValidationError(
            f"Incompatible manifest.candidate_version={existing_manifest.candidate_version!r}; "
            f"expected {expected_manifest.candidate_version!r}"
        )
    if [item.to_dict() for item in existing_manifest.items] != [item.to_dict() for item in expected_manifest.items]:
        raise ExperimentValidationError(
            "Incompatible manifest.json items/prompts: existing manifest differs from current task suite"
        )
    if "harness" in existing_manifest.metadata and existing_manifest.metadata["harness"] != expected_harness:
        raise ExperimentValidationError(
            f"Incompatible manifest.metadata.harness={existing_manifest.metadata['harness']!r}"
        )
    if (
        "harness_version" in existing_manifest.metadata
        and existing_manifest.metadata["harness_version"] != harness_version
    ):
        raise ExperimentValidationError(
            f"Incompatible manifest.metadata.harness_version="
            f"{existing_manifest.metadata['harness_version']!r}; current is {harness_version!r}"
        )

    raw_existing_abl = config.get("ablation_specs")
    if raw_existing_abl is not None:
        if not isinstance(raw_existing_abl, list) or not all(isinstance(x, str) for x in raw_existing_abl):
            raise ExperimentValidationError(f"{meta_path}.config.ablation_specs must be a list of strings")
        existing_ablation_raw = list(raw_existing_abl)
        if requested_ablation_raw is not None and requested_ablation_raw != existing_ablation_raw:
            raise ExperimentValidationError(
                f"Incompatible --ablate={requested_ablation_raw!r}; existing experiment uses {existing_ablation_raw!r}"
            )
    else:
        existing_ablation_raw = list(requested_ablation_raw) if requested_ablation_raw is not None else []

    raw_existing_rows = config.get("enable_dsh_rows")
    if raw_existing_rows is not None:
        if not isinstance(raw_existing_rows, list) or not all(isinstance(x, str) for x in raw_existing_rows):
            raise ExperimentValidationError(f"{meta_path}.config.enable_dsh_rows must be a list of strings")
        existing_enable_rows = list(raw_existing_rows)
        if requested_enable_dsh_rows is not None and requested_enable_dsh_rows != existing_enable_rows:
            raise ExperimentValidationError(
                f"Incompatible --enable-dsh-rows={requested_enable_dsh_rows!r}; existing experiment uses {existing_enable_rows!r}"
            )
    else:
        existing_enable_rows = list(requested_enable_dsh_rows) if requested_enable_dsh_rows is not None else []

    # Precompute current digests and validate optional provenance fields on config (new runs).
    tasks = [suite.TASKS_BY_ID[tid] for tid in existing_task_ids]
    prompt_digests = {v: _canonical_sha256(suite.PROMPT_VERSIONS[v]) for v in existing_versions}
    task_input_digests = {t.id: _canonical_sha256(t.description) for t in tasks}
    effective_prompts: dict[str, str] = {}
    effective_prompt_digests: dict[str, str] = {}
    effective_task_input_digests: dict[tuple[str, str], str] = {}
    existing_ablation_specs = (
        _parse_ablate_args(existing_ablation_raw, suite=suite)
        if existing_ablation_raw
        else []
    )
    base_mcp_for_val = resolve_mcp_config(suite, check_script_exists=False)
    for v in existing_versions:
        plan_v = resolve_ablation_plan(
            existing_ablation_specs,
            runner=existing_runner,
            persona_prefix=suite.PROMPT_VERSIONS[v],
            task_texts={t.id: t.description for t in tasks},
            base_mcp=base_mcp_for_val,
            base_disabled_rows=_DISABLED_DSH_ROWS,
            enabled_rows=tuple(dict.fromkeys([*resolve_dsh_enable_rows(suite), *existing_enable_rows])),
            allow_missing_section=True,
        )
        effective_prompts[v] = plan_v.persona_prefix
        effective_prompt_digests[v] = _canonical_sha256(plan_v.persona_prefix)
        for tid, t_text in plan_v.task_texts.items():
            effective_task_input_digests[(v, tid)] = _canonical_sha256(t_text)
    expected_snapshots = {t.id: _sanitized_snapshot(t.load_snapshot()) for t in tasks}
    snapshot_digests = {tid: _canonical_sha256(snap) for tid, snap in expected_snapshots.items()}
    grader_by_task = {t.id: _task_grader_provenance(suite, t) for t in tasks}
    suite_grader_version = str(getattr(suite, "GRADER_VERSION", "unknown"))
    suite_grader_code_sha = _suite_grader_code_sha256(suite)

    if "prompt_digests" in config:
        if not isinstance(config["prompt_digests"], dict):
            raise ExperimentValidationError(f"{meta_path}.config.prompt_digests must be a JSON object")
        for v in existing_versions:
            if config["prompt_digests"].get(v) != prompt_digests[v]:
                raise ExperimentValidationError(
                    f"Incompatible prompt digest for version {v!r}"
                )
    if "task_input_digests" in config:
        if not isinstance(config["task_input_digests"], dict):
            raise ExperimentValidationError(f"{meta_path}.config.task_input_digests must be a JSON object")
        for tid in existing_task_ids:
            if config["task_input_digests"].get(tid) != task_input_digests[tid]:
                raise ExperimentValidationError(
                    f"Incompatible task input digest for task {tid!r}"
                )
    if "snapshot_digests" in config:
        if not isinstance(config["snapshot_digests"], dict):
            raise ExperimentValidationError(f"{meta_path}.config.snapshot_digests must be a JSON object")
        for tid in existing_task_ids:
            if config["snapshot_digests"].get(tid) != snapshot_digests[tid]:
                raise ExperimentValidationError(
                    f"Incompatible snapshot digest for task {tid!r}"
                )
    if "grader_version" in config and config["grader_version"] != suite_grader_version:
        raise ExperimentValidationError(
            f"Incompatible grader_version: existing={config['grader_version']!r}, current={suite_grader_version!r}"
        )
    if "grader_code_sha256" in config and config["grader_code_sha256"] != suite_grader_code_sha:
        raise ExperimentValidationError(
            f"Incompatible grader_code_sha256: existing={config['grader_code_sha256']!r}, "
            f"current={suite_grader_code_sha!r}"
        )
    if "grader_ids" in config:
        if not isinstance(config["grader_ids"], dict):
            raise ExperimentValidationError(f"{meta_path}.config.grader_ids must be a JSON object")
        for tid in existing_task_ids:
            if config["grader_ids"].get(tid) != grader_by_task[tid]["grader_id"]:
                raise ExperimentValidationError(
                    f"Incompatible grader_id for task {tid!r}"
                )

    suite_meta = extract_suite_meta(suite)
    if "suite_name" in config and config["suite_name"] != suite_meta["suite_name"]:
        raise ExperimentValidationError(
            f"Incompatible suite_name: existing={config['suite_name']!r}, current={suite_meta['suite_name']!r}"
        )
    if "mcp_server_name" in config and config["mcp_server_name"] != suite_meta["mcp_server_name"]:
        raise ExperimentValidationError(
            f"Incompatible mcp_server_name: existing={config['mcp_server_name']!r}, "
            f"current={suite_meta['mcp_server_name']!r}"
        )
    if "semantic_value_keys" in config and config["semantic_value_keys"] != suite_meta["semantic_value_keys"]:
        raise ExperimentValidationError(
            f"Incompatible semantic_value_keys: existing={config['semantic_value_keys']!r}, "
            f"current={suite_meta['semantic_value_keys']!r}"
        )
    if "suite_sha256" in config and config["suite_sha256"] != suite_meta["suite_sha256"]:
        raise ExperimentValidationError(
            f"Incompatible suite_sha256: existing={config['suite_sha256']!r}, "
            f"current={suite_meta['suite_sha256']!r}"
        )

    _validate_experiment_meta_grading(
        meta,
        meta_path=meta_path,
        suite=suite,
        suite_grader_version=suite_grader_version,
        suite_grader_code_sha=suite_grader_code_sha,
        require_regrade_meta=False,
    )

    # Validate runs/, raw/, and evidence/ strictly before any model call.
    runs_dir = output_dir / "runs"
    if not runs_dir.exists() or not runs_dir.is_dir():
        raise ExperimentValidationError(f"Missing or invalid runs directory: {runs_dir}")

    version_key_by_agent = {
        suite.BASELINE_VERSION: "baseline",
        suite.CANDIDATE_VERSION: "candidate",
    }
    exp_root = output_dir.resolve()
    completed_slots: dict[tuple[str, str, int], Trace] = {}
    duplicate_errors: list[str] = []
    referenced_raw_names: set[str] = set()
    referenced_evidence_names: set[str] = set()
    pass_count = 0
    infra_error_count = 0
    legacy_no_audit_count = 0
    any_regraded_trace = False

    for entry in sorted(runs_dir.iterdir(), key=lambda p: p.name):
        if _is_ignored_artifact_name(entry.name):
            continue
        if entry.is_symlink() and not _is_contained_in(entry.resolve(), exp_root):
            raise ExperimentValidationError(f"Symlink escapes experiment directory: {entry}")
        if not entry.is_file() or entry.suffix.lower() != ".json":
            raise ExperimentValidationError(f"Unexpected entry in runs/: {entry.name}")
        raw_trace = _read_json_strict(entry)
        if not isinstance(raw_trace, dict):
            raise ExperimentValidationError(f"Run file must contain a JSON object: {entry}")
        try:
            trace = Trace.from_dict(raw_trace)
        except ValueError as exc:
            raise ExperimentValidationError(f"Malformed Trace in {entry}: {exc}") from exc

        if not _is_safe_id(trace.trace_id):
            raise ExperimentValidationError(f"Invalid trace_id {trace.trace_id!r} in {entry}")
        if trace.trace_id != entry.stem:
            raise ExperimentValidationError(
                f"trace_id {trace.trace_id!r} does not match filename stem {entry.stem!r} in {entry}"
            )
        if trace.task_id not in existing_task_ids:
            raise ExperimentValidationError(
                f"Run {entry.name} has task_id {trace.task_id!r} not in experiment task_ids {existing_task_ids}"
            )
        version_key = version_key_by_agent.get(trace.agent_version)
        if version_key is None or version_key not in existing_versions:
            raise ExperimentValidationError(
                f"Run {entry.name} has agent_version {trace.agent_version!r} incompatible with versions {existing_versions}"
            )
        if trace.trial_index < 0 or trace.trial_index >= existing_trials:
            raise ExperimentValidationError(
                f"Run {entry.name} has out-of-range trial_index={trace.trial_index} (existing trials={existing_trials})"
            )
        if not isinstance(trace.passed, bool):
            raise ExperimentValidationError(
                f"Run {entry.name} has passed={trace.passed!r}; existing completed runs must record explicit bool"
            )

        trace_meta = trace.metadata
        if "experiment_id" in trace_meta and trace_meta["experiment_id"] != meta_id:
            raise ExperimentValidationError(
                f"Run {entry.name} metadata.experiment_id={trace_meta['experiment_id']!r} != {meta_id!r}"
            )

        env_cfg = trace.environment_config
        if env_cfg.get("model") != existing_model:
            raise ExperimentValidationError(
                f"Run {entry.name} environment_config.model={env_cfg.get('model')!r} != {existing_model!r}"
            )
        if env_cfg.get("provider") != expected_provider:
            raise ExperimentValidationError(
                f"Run {entry.name} environment_config.provider={env_cfg.get('provider')!r} != {expected_provider!r}"
            )
        if env_cfg.get("harness") != expected_harness:
            raise ExperimentValidationError(
                f"Run {entry.name} environment_config.harness={env_cfg.get('harness')!r} != {expected_harness!r}"
            )
        if env_cfg.get("harness_version") != harness_version:
            raise ExperimentValidationError(
                f"Run {entry.name} environment_config.harness_version={env_cfg.get('harness_version')!r} != {harness_version!r}"
            )
        run_sampling = env_cfg.get("sampling")
        if not isinstance(run_sampling, dict) or _sampling_signature(run_sampling) != _sampling_signature(expected_sampling):
            raise ExperimentValidationError(
                f"Run {entry.name} environment_config.sampling is incompatible with { _sampling_signature(expected_sampling)}"
            )
        expected_snap = expected_snapshots[trace.task_id]
        if env_cfg.get("snapshot_id") != expected_snap.get("snapshot_id"):
            raise ExperimentValidationError(
                f"Run {entry.name} snapshot_id={env_cfg.get('snapshot_id')!r} != {expected_snap.get('snapshot_id')!r}"
            )
        if env_cfg.get("snapshot_state") != expected_snap:
            raise ExperimentValidationError(
                f"Run {entry.name} snapshot_state differs from current task snapshot for {trace.task_id!r}"
            )
        if "snapshot_digest" in env_cfg and env_cfg["snapshot_digest"] != snapshot_digests[trace.task_id]:
            raise ExperimentValidationError(
                f"Run {entry.name} snapshot_digest mismatch for {trace.task_id!r}"
            )

        trace_prov = trace_meta.get("provenance")
        if isinstance(trace_prov, dict):
            if "version_key" in trace_prov and trace_prov["version_key"] != version_key:
                raise ExperimentValidationError(
                    f"Run {entry.name} provenance.version_key={trace_prov['version_key']!r} != {version_key!r}"
                )
            for p_key, p_expected in (
                ("model", existing_model),
                ("provider", expected_provider),
                ("harness", expected_harness),
                ("harness_version", harness_version),
                ("prompt_digest", effective_prompt_digests[version_key]),
                ("task_input_digest", effective_task_input_digests[(version_key, trace.task_id)]),
                ("grader_version", grader_by_task[trace.task_id]["grader_version"]),
                ("grader_id", grader_by_task[trace.task_id]["grader_id"]),
                ("grader_code_sha256", grader_by_task[trace.task_id]["grader_code_sha256"]),
                ("snapshot_digest", snapshot_digests[trace.task_id]),
            ):
                if p_key in trace_prov and trace_prov[p_key] != p_expected:
                    raise ExperimentValidationError(
                        f"Run {entry.name} provenance.{p_key}={trace_prov[p_key]!r} != {p_expected!r}"
                    )

        if existing_runner == "dsh":
            prompt_events = [ev for ev in trace.events if ev.type == "prompt.system"]
            if not prompt_events:
                raise ExperimentValidationError(f"Run {entry.name} is missing prompt.system event")
            if prompt_events[0].payload.get("persona_prefix") != effective_prompts[version_key]:
                raise ExperimentValidationError(
                    f"Run {entry.name} prompt.system persona_prefix differs from current {version_key!r} prompt"
                )

        if "raw_path" in trace_meta and trace_meta["raw_path"] is not None:
            raw_path = _resolve_safe_artifact_path(
                output_dir,
                trace_meta["raw_path"],
                "raw",
                expected_filename=f"{trace.trace_id}.jsonl",
            )
            _read_jsonl_strict(raw_path)
            referenced_raw_names.add(raw_path.name)

        is_regraded = _trace_has_regrade_metadata(trace)
        if is_regraded:
            any_regraded_trace = True
            history_raw = trace_meta.get("grading_history")
            initial_history_obj = (
                history_raw[0]
                if isinstance(history_raw, list) and history_raw and isinstance(history_raw[0], dict)
                else None
            )
        else:
            initial_history_obj = None

        evidence_path: Path | None = None
        validated_ev: dict[str, Any] | None = None
        if "evidence_path" in trace_meta and trace_meta["evidence_path"] is not None:
            evidence_path = _resolve_safe_artifact_path(
                output_dir,
                trace_meta["evidence_path"],
                EVIDENCE_DIRNAME,
                expected_filename=f"{trace.trace_id}.json",
            )
            validated_ev = _validate_evidence_file(
                evidence_path,
                trace=trace,
                version_key=version_key,
                expected_snapshot_digest=snapshot_digests[trace.task_id],
                expected_prompt_digest=effective_prompt_digests[version_key],
                expected_task_input_digest=effective_task_input_digests[(version_key, trace.task_id)],
                expected_grader=grader_by_task[trace.task_id],
                experiment_id=meta_id,
                active_task=suite.TASKS_BY_ID[trace.task_id],
                suite=suite,
                is_regraded=is_regraded,
                initial_history=initial_history_obj,
            )
            referenced_evidence_names.add(evidence_path.name)
        else:
            default_ev_path = output_dir / EVIDENCE_DIRNAME / f"{trace.trace_id}.json"
            if default_ev_path.exists():
                raise ExperimentValidationError(
                    f"Run {entry.name} omits metadata.evidence_path but {EVIDENCE_DIRNAME}/{default_ev_path.name} exists"
                )
            legacy_no_audit_count += 1

        if is_regraded:
            _validate_regraded_trace(
                trace=trace,
                task=suite.TASKS_BY_ID[trace.task_id],
                suite=suite,
                evidence_path=evidence_path,
                validated_ev=validated_ev,
            )

        slot = (trace.task_id, version_key, trace.trial_index)
        if slot in completed_slots:
            duplicate_errors.append(
                f"slot={slot}: {completed_slots[slot].trace_id} and {trace.trace_id}"
            )
            continue
        completed_slots[slot] = trace
        if trace.passed:
            pass_count += 1
        if _trace_is_infra_error(trace):
            infra_error_count += 1

    if duplicate_errors:
        raise ExperimentValidationError(
            "Duplicate recorded trial slot(s) found before execution: " + "; ".join(duplicate_errors)
        )

    if any_regraded_trace:
        _validate_experiment_meta_grading(
            meta,
            meta_path=meta_path,
            suite=suite,
            suite_grader_version=suite_grader_version,
            suite_grader_code_sha=suite_grader_code_sha,
            require_regrade_meta=True,
        )

    # Also validate any unreferenced files already present in raw/ and evidence/.
    orphan_raw_count = 0
    raw_dir = output_dir / "raw"
    if raw_dir.exists():
        if not raw_dir.is_dir():
            raise ExperimentValidationError(f"Expected directory: {raw_dir}")
        for entry in sorted(raw_dir.iterdir(), key=lambda p: p.name):
            if _is_ignored_artifact_name(entry.name):
                continue
            if entry.is_symlink() and not _is_contained_in(entry.resolve(), exp_root):
                raise ExperimentValidationError(f"Symlink escapes experiment directory: {entry}")
            if not entry.is_file() or entry.suffix.lower() != ".jsonl":
                raise ExperimentValidationError(f"Unexpected entry in raw/: {entry.name}")
            if entry.name not in referenced_raw_names:
                _read_jsonl_strict(entry)
                orphan_raw_count += 1

    orphan_evidence_count = 0
    evidence_dir = output_dir / EVIDENCE_DIRNAME
    if evidence_dir.exists():
        if not evidence_dir.is_dir():
            raise ExperimentValidationError(f"Expected directory: {evidence_dir}")
        for entry in sorted(evidence_dir.iterdir(), key=lambda p: p.name):
            if _is_ignored_artifact_name(entry.name):
                continue
            if entry.is_symlink() and not _is_contained_in(entry.resolve(), exp_root):
                raise ExperimentValidationError(f"Symlink escapes experiment directory: {entry}")
            if not entry.is_file() or entry.suffix.lower() != ".json":
                raise ExperimentValidationError(f"Unexpected entry in {EVIDENCE_DIRNAME}/: {entry.name}")
            if entry.name not in referenced_evidence_names:
                ev_obj = _read_json_strict(entry)
                if not isinstance(ev_obj, dict):
                    raise ExperimentValidationError(f"Evidence file must contain a JSON object: {entry}")
                orphan_evidence_count += 1

    return {
        "meta": meta,
        "experiment_id": meta_id,
        "title": meta_title,
        "created_at": created_at,
        "tasks": tasks,
        "versions": existing_versions,
        "model": existing_model,
        "max_tokens": target_max_tokens,
        "timeout_seconds": target_timeout,
        "existing_trials": existing_trials,
        "target_trials": target_trials,
        "completed_slots": completed_slots,
        "pass_count": pass_count,
        "infra_error_count": infra_error_count,
        "legacy_no_audit_count": legacy_no_audit_count,
        "orphan_raw_count": orphan_raw_count,
        "orphan_evidence_count": orphan_evidence_count,
        "expected_run_count": len(tasks) * len(existing_versions) * target_trials,
        "runner": existing_runner,
        "ablation_raw": existing_ablation_raw,
        "enable_dsh_rows": existing_enable_rows,
    }


def run_single_trial(
    *,
    experiment_id: str,
    output_dir: Path,
    launch: DshLaunchSpec | None,
    harness_version: str,
    task: Any,
    version_key: str,
    agent_version: str,
    persona_prefix: str,
    trial_index: int,
    model: str,
    max_tokens: int,
    timeout_seconds: int,
    keep_sandbox: bool,
    suite: Any | None = None,
    runner: str = "dsh",
    cmd_template: str | None = None,
    ablation_specs: list[AblationSpec] | tuple[AblationSpec, ...] = (),
    enable_dsh_rows: list[str] | tuple[str, ...] = (),
    allow_missing_section: bool = False,
) -> tuple[Trace, bool]:
    """Execute one clean DSH or external-cmd trial, persist raw + evidence + normalized artifacts."""
    if runner not in VALID_RUNNERS:
        raise AblationError(f"Unsupported runner {runner!r}; expected one of {sorted(VALID_RUNNERS)}")
    if runner == "cmd" and not cmd_template:
        raise AblationError("--cmd-template is required when --runner cmd")
    if runner == "dsh" and launch is None:
        raise ValueError("DshLaunchSpec is required when runner='dsh'")

    trace_id = _allocate_trace_id(output_dir, task.id, version_key, trial_index)
    active_suite = suite if suite is not None else _load_task_suite()
    grader_prov = _task_grader_provenance(active_suite, task)
    base_mcp_cfg = resolve_mcp_config(active_suite, check_script_exists=(runner == "dsh"))
    summarize_state = resolve_summarize_final_state(active_suite)
    merged_enable_rows = tuple(dict.fromkeys([*resolve_dsh_enable_rows(active_suite), *enable_dsh_rows]))
    ablation_plan = resolve_ablation_plan(
        ablation_specs,
        runner=runner,
        persona_prefix=persona_prefix,
        task_texts={task.id: task.description},
        base_mcp=base_mcp_cfg,
        base_disabled_rows=_DISABLED_DSH_ROWS,
        enabled_rows=merged_enable_rows,
        allow_missing_section=allow_missing_section,
    )
    effective_prompt = ablation_plan.persona_prefix
    effective_task_text = ablation_plan.task_texts[task.id]
    mcp_cfg = ablation_plan.mcp_server
    sandbox_parent = output_dir / ".sandboxes" if keep_sandbox else None
    if sandbox_parent is not None:
        sandbox_parent.mkdir(parents=True, exist_ok=True)
        run_root = Path(tempfile.mkdtemp(prefix=f"{trace_id}-", dir=str(sandbox_parent)))
        cleanup_root = False
    else:
        run_root = Path(tempfile.mkdtemp(prefix="dsh-live-run-" if runner == "dsh" else "cmd-live-run-"))
        cleanup_root = True

    is_infra_error = False
    try:
        dsh_home = run_root / "dsh_home"
        workspace = run_root / "workspace"
        sessions_dir = run_root / "sessions"
        state_path = run_root / "sandbox_state.json"
        audit_path = run_root / "tool_audit.jsonl"
        patch_path = run_root / "cordis.patch.yml"
        prompt_file = run_root / "prompt.txt"
        task_file = run_root / "task.txt"

        for d in (dsh_home, workspace, sessions_dir):
            d.mkdir(parents=True, exist_ok=True)

        initial_snapshot = task.load_snapshot()
        sanitized_snapshot = _sanitized_snapshot(initial_snapshot)
        snapshot_digest = _canonical_sha256(sanitized_snapshot)
        prompt_digest = _canonical_sha256(effective_prompt)
        task_input_digest = _canonical_sha256(effective_task_text)
        _write_json_atomic(state_path, initial_snapshot, redact=False)
        prompt_file.write_text(effective_prompt, encoding="utf-8", newline="\n")
        task_file.write_text(effective_task_text, encoding="utf-8", newline="\n")

        cmd_adapter_format: str | None = None
        cmd_adapter_meta: dict[str, Any] = {}
        pre_parsed_events: list[Event] | None = None

        if runner == "dsh":
            assert launch is not None
            patch_text = build_cordis_patch_yaml(
                persona_prefix=effective_prompt,
                sessions_dir=sessions_dir,
                mcp_server=mcp_cfg,
                state_path=state_path,
                audit_log_path=audit_path,
                model=model,
                max_tokens=max_tokens,
                timeout_ms=min(max(timeout_seconds * 1000 - 5000, 15000), 120000),
                disabled_rows=ablation_plan.disabled_rows,
                extra_mcp_env=ablation_plan.extra_env,
                disable_tools=ablation_plan.disable_tools,
            )
            patch_path.write_text(patch_text, encoding="utf-8", newline="\n")

            env = build_dsh_env(
                dsh_home=dsh_home,
                electron_run_as_node=launch.electron_run_as_node,
                require_api_key=True,
                extra_env=ablation_plan.extra_env,
            )

            cmd = [
                *launch.command,
                "--profile",
                "headless",
                "--patch",
                str(patch_path),
                "--json",
                "-",
            ]

            returncode, stdout_lines, stderr_lines, timed_out, duration_ms = _run_dsh_subprocess(
                cmd,
                cwd=workspace,
                env=env,
                stdin_text=effective_task_text,
                timeout_seconds=timeout_seconds,
            )

            headless_events = _parse_json_lines(stdout_lines)
            session_file = find_session_jsonl(sessions_dir)
            if session_file is not None:
                session_records = _load_jsonl_records(session_file)
                raw_source = "durable_session_jsonl"
                raw_to_save = _sanitize_raw_events(session_records, drop_stream_attempts=True)
            else:
                session_records = []
                raw_source = "headless_json_stream"
                raw_to_save = _sanitize_raw_events(headless_events, drop_stream_attempts=True)

            session_id, final_response, outcome, error_msg = _extract_outcome_and_final(
                headless_events,
                session_records,
                timed_out=timed_out,
                returncode=returncode,
                stderr_lines=stderr_lines,
            )
        else:
            assert cmd_template is not None
            substitutions = {
                "prompt_file": str(prompt_file.resolve()),
                "task_file": str(task_file.resolve()),
                "workspace": str(workspace.resolve()),
                "state_path": str(state_path.resolve()),
                "audit_path": str(audit_path.resolve()),
                "ablate": ",".join(ablation_plan.active_raw_list),
                "task_id": task.id,
                "version": version_key,
                "trial_index": str(trial_index),
                "trace_id": trace_id,
            }
            argv = render_cmd_argv(cmd_template, substitutions)
            cmd_env = build_cmd_env(
                task_id=task.id,
                version_key=version_key,
                agent_version=agent_version,
                trial_index=trial_index,
                trace_id=trace_id,
                state_path=state_path,
                audit_path=audit_path,
                prompt_file=prompt_file,
                task_file=task_file,
                workspace_dir=workspace,
                ablate_raw=ablation_plan.active_raw_list,
                disable_mcp=ablation_plan.disable_mcp,
                disable_tools=ablation_plan.disable_tools,
                extra_env=ablation_plan.extra_env,
            )
            returncode, stdout_lines, stderr_lines, timed_out, duration_ms = run_cmd_subprocess(
                argv,
                cwd=workspace,
                env=cmd_env,
                stdin_text=effective_task_text,
                timeout_seconds=timeout_seconds,
            )
            if timed_out:
                outcome = "timeout"
                error_msg = f"TIMEOUT: External command timed out after {timeout_seconds}s."
            elif returncode != 0:
                outcome = "error"
                tail = redact_text(stderr_lines[-1]) if stderr_lines else ""
                error_msg = f"EXIT_{returncode}: {tail}".strip(": ")
            else:
                outcome = "completed"
                error_msg = None
            (
                pre_parsed_events,
                raw_to_save,
                session_id,
                final_response,
                cmd_adapter_format,
                cmd_adapter_meta,
            ) = parse_cmd_stdout(
                stdout_lines,
                trace_id=trace_id,
                task_id=task.id,
                agent_version=agent_version,
                trial_index=trial_index,
                outcome=outcome,
                error_msg=error_msg,
            )
            raw_source = f"external_cmd_{cmd_adapter_format}"

        # Save redacted raw actual events (chain-of-thought stripped).
        raw_rel_path = f"raw/{trace_id}.jsonl"
        raw_path = output_dir / "raw" / f"{trace_id}.jsonl"
        _write_jsonl_atomic(raw_path, raw_to_save, redact=True)

        final_state_full = json.loads(state_path.read_text(encoding="utf-8"))
        audit_exists = audit_path.is_file()
        if mcp_cfg is None:
            if audit_exists and runner == "cmd":
                audit_entries, audit_skipped_lines = _load_jsonl_records_with_errors(audit_path)
                audit_source = "external_cmd_audit_log_partial" if audit_skipped_lines > 0 else "external_cmd_audit_log"
            else:
                audit_entries, audit_skipped_lines = [], 0
                audit_source = "no_mcp_server"
        elif audit_exists:
            audit_entries, audit_skipped_lines = _load_jsonl_records_with_errors(audit_path)
            audit_source = (
                f"mcp_{mcp_cfg.name}_server_log_partial"
                if audit_skipped_lines > 0
                else f"mcp_{mcp_cfg.name}_server_log"
            )
        else:
            audit_entries, audit_skipped_lines = [], 0
            audit_source = f"mcp_{mcp_cfg.name}_server_no_calls"

        # Grade deterministically against actual final state and independent tool audit log.
        if timed_out or (error_msg is not None and outcome != "completed"):
            is_infra_error = True
            grader = task.grader(final_state_full, audit_entries, final_response)
            grader = {
                "passed": False,
                "assertions": grader.get("assertions", []),
            }
            passed = False
        else:
            grader = task.grader(final_state_full, audit_entries, final_response)
            passed = bool(grader["passed"])

        # Persist independent, redacted, reasoning-free evidence BEFORE deleting ephemeral sandbox.
        sanitized_audit = redact_value(strip_reasoning(audit_entries))
        sanitized_final_state = redact_value(strip_reasoning(final_state_full))
        sanitized_final_response = (
            redact_text(strip_reasoning(final_response)) if isinstance(final_response, str) else ""
        )
        sanitized_grader = redact_value(strip_reasoning(grader))
        final_state_sha256 = _canonical_sha256(sanitized_final_state)
        tool_audit_sha256 = _canonical_sha256(sanitized_audit)

        evidence_rel_path = f"{EVIDENCE_DIRNAME}/{trace_id}.json"
        evidence_path = output_dir / EVIDENCE_DIRNAME / f"{trace_id}.json"
        evidence_provenance: dict[str, Any] = {
            "kind": "independent_sandbox_evidence",
            "harness": "deepseek-harness" if runner == "dsh" else "external-cmd",
            "harness_version": harness_version,
            "model": model,
            "provider": DEFAULT_PROVIDER_LABEL if runner == "dsh" else "external",
            "grader_version": grader_prov["grader_version"],
            "grader_id": grader_prov["grader_id"],
            "grader_code_sha256": grader_prov["grader_code_sha256"],
            "prompt_digest": prompt_digest,
            "task_input_digest": task_input_digest,
            "snapshot_id": sanitized_snapshot.get("snapshot_id"),
            "snapshot_digest": snapshot_digest,
            "final_state_sha256": final_state_sha256,
            "tool_audit_sha256": tool_audit_sha256,
            "audit_entry_count": len(sanitized_audit),
            "audit_source": audit_source,
            "raw_path": raw_rel_path,
        }
        if audit_skipped_lines > 0:
            evidence_provenance["audit_unparseable_lines"] = audit_skipped_lines

        evidence_payload: dict[str, Any] = {
            "schema_version": EVIDENCE_SCHEMA_VERSION,
            "trace_id": trace_id,
            "experiment_id": experiment_id,
            "task_id": task.id,
            "version_key": version_key,
            "agent_version": agent_version,
            "trial_index": trial_index,
            "recorded_at": _utc_now(),
            "outcome": outcome,
            "error": error_msg,
            "is_infra_error": is_infra_error,
            "provenance": evidence_provenance,
            "tool_audit": sanitized_audit,
            "final_state": sanitized_final_state,
            "final_response": sanitized_final_response,
            "grader_result": sanitized_grader,
        }
        _write_json_atomic(evidence_path, evidence_payload, redact=True)

        if pre_parsed_events is not None:
            events = pre_parsed_events
        else:
            events = normalize_dsh_events(
                raw_records=raw_to_save,
                raw_source=raw_source,
                persona_prefix=effective_prompt,
                version_key=version_key,
                agent_version=agent_version,
                model=model,
                user_input=effective_task_text,
                session_id=session_id,
            )
        usage_summary = _sum_usages(events)

        base_provenance = (
            _build_provenance(harness_version, model)
            if runner == "dsh"
            else {
                "kind": "external_cmd",
                "harness": "external-cmd",
                "harness_version": harness_version,
                "model": model,
                "provider": "external",
                "environment_kind": "local_controlled_sandbox",
            }
        )
        provenance = {
            **base_provenance,
            "raw_source": raw_source,
            "version_key": version_key,
            "grader_version": grader_prov["grader_version"],
            "grader_id": grader_prov["grader_id"],
            "grader_code_sha256": grader_prov["grader_code_sha256"],
            "prompt_digest": prompt_digest,
            "task_input_digest": task_input_digest,
            "snapshot_digest": snapshot_digest,
            "final_state_sha256": final_state_sha256,
            "tool_audit_sha256": tool_audit_sha256,
            "audit_entry_count": len(sanitized_audit),
            "audit_source": audit_source,
        }
        environment_config = {
            "snapshot_id": sanitized_snapshot.get("snapshot_id"),
            "snapshot_state": sanitized_snapshot,
            "snapshot_digest": snapshot_digest,
            "model": model,
            "provider": DEFAULT_PROVIDER_LABEL if runner == "dsh" else "external",
            "harness": "deepseek-harness" if runner == "dsh" else "external-cmd",
            "harness_version": harness_version,
            "sampling": _build_sampling_config(max_tokens),
            "tools_server": f"{mcp_cfg.name} (stdio MCP)" if mcp_cfg is not None else "none",
            "ablation": ablation_plan.metadata(runner=runner),
        }
        trace_metadata: dict[str, Any] = {
            "experiment_id": experiment_id,
            "task_title": task.title,
            "split": task.split,
            "input": effective_task_text,
            "final_response": sanitized_final_response,
            "duration_ms": duration_ms,
            "outcome": outcome,
            "exit_code": returncode,
            "is_infra_error": is_infra_error,
            "grader": sanitized_grader,
            "provenance": provenance,
            "raw_path": raw_rel_path,
            "evidence_path": evidence_rel_path,
            "evidence_status": "recorded",
            "usage_summary": usage_summary,
            "runner": runner,
            "ablation": ablation_plan.metadata(runner=runner),
        }
        if cmd_adapter_format is not None:
            trace_metadata["adapter_format"] = cmd_adapter_format
            if cmd_adapter_meta:
                trace_metadata["adapter_meta"] = cmd_adapter_meta
        if stderr_lines and error_msg:
            trace_metadata["stderr_tail"] = redact_text("\n".join(stderr_lines[-10:]))

        trace = Trace(
            trace_id=trace_id,
            task_id=task.id,
            agent_version=agent_version,
            session_id=session_id,
            trial_index=trial_index,
            passed=passed,
            error=error_msg,
            environment_config=redact_value(environment_config),
            events=events,
            final_state=redact_value(summarize_state(final_state_full)),
            metadata=redact_value(trace_metadata),
        )

        # Round-trip validate against schema.Trace before persisting run commit marker last.
        Trace.from_dict(trace.to_dict())
        run_path = output_dir / "runs" / f"{trace_id}.json"
        _write_json_atomic(run_path, trace.to_dict(), redact=True)
        return trace, is_infra_error
    finally:
        if cleanup_root:
            shutil.rmtree(run_root, ignore_errors=True)


def run_dry_run_config(
    *,
    launch: DshLaunchSpec,
    model: str,
    max_tokens: int,
    persona_prefix: str,
    suite: Any | None = None,
) -> tuple[int, str, str]:
    """Validate that DeepSeek Harness loads our --patch overlay cleanly via --dump-config."""
    active_suite = suite if suite is not None else _load_task_suite()
    mcp_cfg = resolve_mcp_config(active_suite, check_script_exists=True)
    with tempfile.TemporaryDirectory(prefix="dsh-dry-cfg-") as tmp:
        root = Path(tmp)
        dsh_home = root / "dsh_home"
        sessions_dir = root / "sessions"
        dsh_home.mkdir()
        sessions_dir.mkdir()
        patch_path = root / "cordis.patch.yml"
        patch_path.write_text(
            build_cordis_patch_yaml(
                persona_prefix=persona_prefix,
                sessions_dir=sessions_dir,
                mcp_server=mcp_cfg,
                state_path=root / "state.json",
                audit_log_path=root / "audit.jsonl",
                model=model,
                max_tokens=max_tokens,
            ),
            encoding="utf-8",
            newline="\n",
        )
        env = build_dsh_env(
            dsh_home=dsh_home,
            electron_run_as_node=launch.electron_run_as_node,
            require_api_key=False,
        )
        proc = subprocess.run(
            [*launch.command, "--profile", "headless", "--patch", str(patch_path), "--dump-config"],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=25,
            check=False,
        )
        return proc.returncode, proc.stdout, redact_text(proc.stderr)


def _parse_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _parse_ablate_args(raw_values: list[str] | None, *, suite: Any) -> list[AblationSpec]:
    if not raw_values:
        return []
    components = resolve_ablation_components(suite)
    specs: list[AblationSpec] = []
    for entry in raw_values:
        for part in entry.split(","):
            token = part.strip()
            if token:
                specs.append(parse_ablation_spec(token, components=components))
    return specs


def _copy_full_baseline_artifacts(full_dir: Path, target_dir: Path) -> int:
    """Copy full baseline run/raw/evidence artifacts into target_dir without re-running the LLM."""
    copied = 0
    for subdir in ("runs", "raw", EVIDENCE_DIRNAME):
        src_sub = full_dir / subdir
        dst_sub = target_dir / subdir
        dst_sub.mkdir(parents=True, exist_ok=True)
        if not src_sub.is_dir():
            continue
        for src_file in sorted(src_sub.iterdir()):
            if src_file.is_file() and not _is_ignored_artifact_name(src_file.name):
                shutil.copy2(src_file, dst_sub / src_file.name)
                if subdir == "runs":
                    copied += 1
    return copied


def run_ablation_experiment(
    *,
    output_dir: Path,
    tasks_file: str | Path | None = None,
    ablate_raw: list[str],
    runner: str = "dsh",
    cmd_template: str | None = None,
    version_key: str = "candidate",
    task_ids: list[str] | None = None,
    trials: int = 1,
    model: str | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    enable_dsh_rows: list[str] | None = None,
    dsh_exe: str | None = None,
    dsh_entry: str | None = None,
    dsh_cmd: str | None = None,
    keep_sandbox: bool = False,
    title: str | None = None,
) -> dict[str, Any]:
    """Run full baseline once, execute each leave-one-out ablation, and emit ablation-summary.json."""
    if runner not in VALID_RUNNERS:
        raise AblationError(f"Unsupported runner {runner!r}; expected one of {sorted(VALID_RUNNERS)}")
    if runner == "cmd" and not cmd_template:
        raise AblationError("--cmd-template is required when --runner cmd")
    if version_key not in _VALID_VERSIONS:
        raise AblationError(f"Invalid --version {version_key!r}; expected one of {_VALID_VERSIONS}")
    if trials < 1:
        raise AblationError("--trials must be >= 1")
    if not ablate_raw:
        raise AblationError("At least one --ablate specification is required")

    suite = _load_task_suite(tasks_file) if tasks_file else _load_task_suite()
    specs = _parse_ablate_args(ablate_raw, suite=suite)
    if not specs:
        raise AblationError("At least one valid --ablate specification is required")
    selected_ids = task_ids or [t.id for t in suite.TASKS]
    unknown = [tid for tid in selected_ids if tid not in suite.TASKS_BY_ID]
    if unknown:
        raise AblationError(f"Unknown task id(s): {unknown}; valid: {sorted(suite.TASKS_BY_ID)}")
    tasks = [suite.TASKS_BY_ID[tid] for tid in selected_ids]

    persona_prefix = suite.PROMPT_VERSIONS[version_key]
    base_agent_version = suite.AGENT_VERSIONS[version_key]
    full_agent_version = f"{base_agent_version}+full"
    merged_enable_rows = tuple(dict.fromkeys([*resolve_dsh_enable_rows(suite), *(enable_dsh_rows or [])]))
    base_mcp = resolve_mcp_config(suite, check_script_exists=(runner == "dsh"))
    task_texts = {t.id: t.description for t in tasks}

    # Validate ALL ablation specs up front before running a single LLM call.
    resolved_by_slug: list[tuple[AblationSpec, Any]] = []
    seen_slugs: set[str] = set()
    for spec in specs:
        slug = spec.slug
        if slug in seen_slugs:
            idx = 2
            while f"{slug}-{idx}" in seen_slugs:
                idx += 1
            slug = f"{slug}-{idx}"
            spec = AblationSpec(
                raw=spec.raw,
                kind=spec.kind,
                target=spec.target,
                value=spec.value,
                slug=slug,
                description=spec.description,
            )
        seen_slugs.add(slug)
        plan = resolve_ablation_plan(
            [spec],
            runner=runner,
            persona_prefix=persona_prefix,
            task_texts=task_texts,
            base_mcp=base_mcp,
            base_disabled_rows=_DISABLED_DSH_ROWS,
            enabled_rows=merged_enable_rows,
        )
        resolved_by_slug.append((spec, plan))

    # Also validate full-control marker balance up front.
    resolve_ablation_plan(
        [],
        runner=runner,
        persona_prefix=persona_prefix,
        task_texts=task_texts,
        base_mcp=base_mcp,
        base_disabled_rows=_DISABLED_DSH_ROWS,
        enabled_rows=merged_enable_rows,
    )

    if runner == "dsh":
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise RuntimeError("OPENROUTER_API_KEY is not set in the environment")
        launch = resolve_dsh_launch(dsh_exe=dsh_exe, dsh_entry=dsh_entry, dsh_cmd=dsh_cmd)
        harness_version = probe_dsh_version(launch)
        effective_model = model or DEFAULT_MODEL
        base_prov = _build_provenance(harness_version, effective_model)
    else:
        launch = None
        harness_version = "cmd-v1"
        effective_model = model or "external-cmd"
        base_prov = {
            "kind": "external_cmd",
            "harness": "external-cmd",
            "harness_version": harness_version,
            "model": effective_model,
            "provider": "external",
            "environment_kind": "local_controlled_sandbox",
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    suite_meta = extract_suite_meta(suite)
    exp_title_base = title or suite_meta["default_title"] or DEFAULT_TITLE
    created_at = _utc_now()

    # Step 1: Run full baseline once.
    full_dir = output_dir / "full"
    _ensure_fresh_output_dir_allowed(full_dir)
    for sub in ("runs", "raw", EVIDENCE_DIRNAME):
        (full_dir / sub).mkdir(parents=True, exist_ok=True)

    full_meta = {
        "schema_version": 1,
        "id": f"{output_dir.name}__full",
        "title": f"{exp_title_base} [full baseline]",
        "created_at": created_at,
        "updated_at": created_at,
        "status": "running",
        "provenance": base_prov,
        "config": {
            "trials": trials,
            "baseline_version": full_agent_version,
            "candidate_version": full_agent_version,
            "versions": ["baseline"],
            "task_ids": [t.id for t in tasks],
            "timeout_seconds": timeout_seconds,
            "sampling": _build_sampling_config(max_tokens),
            "runner": runner,
            "evidence_schema_version": EVIDENCE_SCHEMA_VERSION,
            "suite_name": suite_meta["suite_name"],
            "suite_sha256": suite_meta["suite_sha256"],
            "mcp_server_name": suite_meta["mcp_server_name"],
            "semantic_value_keys": suite_meta["semantic_value_keys"],
        },
        "tasks": [task_meta_dict(t) for t in tasks],
        "expected_run_count": len(tasks) * trials,
        "completed_run_count": 0,
        "pass_count": 0,
        "infra_error_count": 0,
    }
    _write_json_atomic(full_dir / "manifest.json", suite.build_change_manifest(harness_version), redact=True)
    _write_json_atomic(full_dir / "experiment.meta.json", full_meta, redact=True)

    full_completed = 0
    full_passed = 0
    full_infra = 0
    for task in tasks:
        for trial_index in range(trials):
            trace, is_infra = run_single_trial(
                experiment_id=full_meta["id"],
                output_dir=full_dir,
                launch=launch,
                harness_version=harness_version,
                task=task,
                version_key="baseline",
                agent_version=full_agent_version,
                persona_prefix=persona_prefix,
                trial_index=trial_index,
                model=effective_model,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
                keep_sandbox=keep_sandbox,
                suite=suite,
                runner=runner,
                cmd_template=cmd_template,
                ablation_specs=[],
                enable_dsh_rows=merged_enable_rows,
            )
            full_completed += 1
            if trace.passed:
                full_passed += 1
            if is_infra:
                full_infra += 1
    full_meta["completed_run_count"] = full_completed
    full_meta["pass_count"] = full_passed
    full_meta["infra_error_count"] = full_infra
    full_meta["status"] = "completed" if full_completed == full_meta["expected_run_count"] else "failed"
    full_meta["updated_at"] = _utc_now()
    _write_json_atomic(full_dir / "experiment.meta.json", full_meta, redact=True)

    # Step 2: For each ablation spec, reuse full as baseline and run only ablated candidate trials.
    ablated_entries: list[dict[str, Any]] = []
    for spec, plan in resolved_by_slug:
        exp_dir = output_dir / f"without-{spec.slug}"
        _ensure_fresh_output_dir_allowed(exp_dir)
        copied = _copy_full_baseline_artifacts(full_dir, exp_dir)
        cand_agent_version = f"{base_agent_version}+no-{spec.slug}"
        kind_to_category = {
            "section": "prompt",
            "mcp": "action",
            "tool": "tool_routing",
            "env": "environment",
            "dsh_row": "environment",
        }
        manifest = {
            "baseline_version": full_agent_version,
            "candidate_version": cand_agent_version,
            "items": [
                {
                    "category": kind_to_category.get(spec.kind, "environment"),
                    "target": spec.target or spec.kind,
                    "summary": f"Leave-one-out ablation: remove {spec.raw}",
                    "before": "enabled",
                    "after": f"ablated ({plan.enforcement_summary})",
                }
            ],
            "metadata": {
                "harness_version": harness_version,
                "runner": runner,
                "ablation_spec": spec.to_dict(),
                "enforcement": plan.enforcement_summary,
            },
        }
        _write_json_atomic(exp_dir / "manifest.json", manifest, redact=True)

        exp_meta = {
            "schema_version": 1,
            "id": f"{output_dir.name}__without-{spec.slug}",
            "title": f"{exp_title_base} [without {spec.raw}]",
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "status": "running",
            "provenance": base_prov,
            "config": {
                "trials": trials,
                "baseline_version": full_agent_version,
                "candidate_version": cand_agent_version,
                "versions": ["baseline", "candidate"],
                "task_ids": [t.id for t in tasks],
                "timeout_seconds": timeout_seconds,
                "sampling": _build_sampling_config(max_tokens),
                "runner": runner,
                "ablation": plan.metadata(runner=runner),
                "evidence_schema_version": EVIDENCE_SCHEMA_VERSION,
                "suite_name": suite_meta["suite_name"],
                "suite_sha256": suite_meta["suite_sha256"],
                "mcp_server_name": suite_meta["mcp_server_name"],
                "semantic_value_keys": suite_meta["semantic_value_keys"],
            },
            "tasks": [task_meta_dict(t) for t in tasks],
            "expected_run_count": len(tasks) * trials * 2,
            "completed_run_count": copied,
            "pass_count": full_passed,
            "infra_error_count": full_infra,
        }
        _write_json_atomic(exp_dir / "experiment.meta.json", exp_meta, redact=True)

        cand_completed = 0
        cand_passed = 0
        cand_infra = 0
        for task in tasks:
            for trial_index in range(trials):
                trace, is_infra = run_single_trial(
                    experiment_id=exp_meta["id"],
                    output_dir=exp_dir,
                    launch=launch,
                    harness_version=harness_version,
                    task=task,
                    version_key="candidate",
                    agent_version=cand_agent_version,
                    persona_prefix=persona_prefix,
                    trial_index=trial_index,
                    model=effective_model,
                    max_tokens=max_tokens,
                    timeout_seconds=timeout_seconds,
                    keep_sandbox=keep_sandbox,
                    suite=suite,
                    runner=runner,
                    cmd_template=cmd_template,
                    ablation_specs=[spec],
                    enable_dsh_rows=merged_enable_rows,
                    allow_missing_section=True,
                )
                cand_completed += 1
                if trace.passed:
                    cand_passed += 1
                if is_infra:
                    cand_infra += 1
        total_done = copied + cand_completed
        exp_meta["completed_run_count"] = total_done
        exp_meta["pass_count"] = full_passed + cand_passed
        exp_meta["infra_error_count"] = full_infra + cand_infra
        exp_meta["status"] = "completed" if total_done == exp_meta["expected_run_count"] else "failed"
        exp_meta["updated_at"] = _utc_now()
        _write_json_atomic(exp_dir / "experiment.meta.json", exp_meta, redact=True)
        ablated_entries.append(
            {
                "spec": spec.to_dict(),
                "experiment_dir": str(exp_dir),
                "enforcement": plan.enforcement_summary,
            }
        )

    return build_ablation_summary(
        output_dir=output_dir,
        full_dir=full_dir,
        ablated_entries=ablated_entries,
        runner=runner,
        write=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m trace_attribution.live_runner",
        description="Execute controlled live DeepSeek Harness or external-cmd experiments and save redacted normalized Traces.",
    )
    parser.add_argument("--output-dir", required=True, help="Target experiment directory (e.g. out/live/<id>).")
    parser.add_argument("--experiment-id", help="Experiment ID (defaults to output-dir basename or existing id on --resume).")
    parser.add_argument("--title", default=None, help="Experiment title (defaults to suite DEFAULT_TITLE or generic title).")
    parser.add_argument(
        "--tasks-file",
        default=None,
        help="Optional path to a custom task suite Python module (defaults to examples/live_harness/suite.py).",
    )
    parser.add_argument("--runner", choices=sorted(VALID_RUNNERS), default="dsh", help="Execution backend: dsh (default) or cmd.")
    parser.add_argument("--cmd-template", default=None, help="Shell-free command template when --runner cmd.")
    parser.add_argument("--ablate", action="append", default=[], help="Ablation spec (repeatable or CSV): mcp, section:<name>, tool:<name>, env:<K>=<V>, dsh_row:<id>, flag:<name>.")
    parser.add_argument("--enable-dsh-rows", default=None, help="Comma-separated DSH Cordis row IDs to re-enable (e.g. tool-fs,tool-pwsh).")
    parser.add_argument("--trials", type=int, default=None, help=f"Number of trials per task and version (default: {DEFAULT_TRIALS}; inherits existing on --resume).")
    parser.add_argument("--tasks", default=None, help="Optional comma-separated task IDs subset (inherits existing on --resume).")
    parser.add_argument("--versions", default=None, help="Comma-separated versions: baseline,candidate (default: baseline,candidate; inherits existing on --resume).")
    parser.add_argument("--model", default=None, help=f"Exact OpenRouter model route ID (default: {DEFAULT_MODEL}; inherits existing on --resume).")
    parser.add_argument("--max-tokens", type=int, default=None, help=f"Max tokens (default: {DEFAULT_MAX_TOKENS}; inherits existing on --resume).")
    parser.add_argument("--timeout-seconds", type=int, default=None, help=f"Finite per-run timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS}; inherits existing on --resume).")
    parser.add_argument("--dsh-exe", help="Optional path to DeepSeek Harness.exe.")
    parser.add_argument("--dsh-entry", help="Optional path to dsh-desktop-host/lib/cli.js.")
    parser.add_argument("--dsh-cmd", help="Optional path to dsh.cmd wrapper.")
    parser.add_argument("--resume", action="store_true", help="Resume or expand an existing compatible experiment directory without replaying recorded slots.")
    parser.add_argument("--keep-sandbox", action="store_true", help="Keep per-run sandbox directories under .sandboxes/.")
    parser.add_argument("--dry-run-config", action="store_true", help="Validate --patch overlay via --dump-config without calling OpenRouter.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.trials is not None and args.trials < 1:
        raise SystemExit("--trials must be >= 1")
    if args.max_tokens is not None and args.max_tokens < 1:
        raise SystemExit("--max-tokens must be >= 1")
    if args.timeout_seconds is not None and args.timeout_seconds < 10:
        raise SystemExit("--timeout-seconds must be >= 10")

    try:
        suite = _load_task_suite(args.tasks_file) if args.tasks_file else _load_task_suite()
    except (FileNotFoundError, TaskSuiteError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    requested_task_ids: list[str] | None = _parse_csv(args.tasks) if args.tasks is not None else None
    if requested_task_ids is not None:
        if not requested_task_ids:
            raise SystemExit("--tasks must contain at least one valid task id")
        if len(set(requested_task_ids)) != len(requested_task_ids):
            raise SystemExit(f"Duplicate task id(s) in --tasks: {requested_task_ids}")
        unknown_tasks = [tid for tid in requested_task_ids if tid not in suite.TASKS_BY_ID]
        if unknown_tasks:
            raise SystemExit(f"Unknown task id(s): {unknown_tasks}; valid: {sorted(suite.TASKS_BY_ID)}")

    requested_versions: list[str] | None = _parse_csv(args.versions) if args.versions is not None else None
    if requested_versions is not None:
        invalid_versions = [v for v in requested_versions if v not in _VALID_VERSIONS]
        if not requested_versions or invalid_versions:
            raise SystemExit(f"Invalid --versions {requested_versions}; expected subset of {_VALID_VERSIONS}")
        if len(set(requested_versions)) != len(requested_versions):
            raise SystemExit(f"Duplicate version(s) in --versions: {requested_versions}")

    if args.runner == "cmd" and not args.cmd_template:
        raise SystemExit("--cmd-template is required when --runner cmd")
    try:
        ablation_specs = _parse_ablate_args(args.ablate, suite=suite)
    except (AblationError, TaskSuiteError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    enable_dsh_rows = _parse_csv(args.enable_dsh_rows)

    if args.dry_run_config:
        if args.runner != "dsh":
            raise SystemExit("--dry-run-config is only supported with --runner dsh")
        launch = resolve_dsh_launch(dsh_exe=args.dsh_exe, dsh_entry=args.dsh_entry, dsh_cmd=args.dsh_cmd)
        harness_version = probe_dsh_version(launch)
        model = args.model or DEFAULT_MODEL
        max_tokens = args.max_tokens or DEFAULT_MAX_TOKENS
        rc, out, err = run_dry_run_config(
            launch=launch,
            model=model,
            max_tokens=max_tokens,
            persona_prefix=suite.PROMPT_VERSIONS["baseline"],
            suite=suite,
        )
        print(json.dumps({
            "dry_run_config": True,
            "dsh_launch": launch.source_label,
            "harness_version": harness_version,
            "model": model,
            "exit_code": rc,
            "stdout_bytes": len(out),
            "stderr": err,
        }, ensure_ascii=False, indent=2))
        return 0 if rc == 0 else 1

    output_dir = Path(args.output_dir)
    if not args.resume:
        try:
            _ensure_fresh_output_dir_allowed(output_dir)
        except (ExperimentLockError, ExperimentValidationError) as exc:
            raise SystemExit(str(exc)) from exc
        if args.runner == "dsh" and not os.environ.get("OPENROUTER_API_KEY"):
            raise SystemExit("OPENROUTER_API_KEY is not set in the environment")
    elif not output_dir.exists() or not output_dir.is_dir():
        raise SystemExit(f"Cannot --resume: experiment directory does not exist: {output_dir}")

    lock_exp_id = args.experiment_id or output_dir.name
    try:
        lock = ExperimentLock(output_dir, lock_exp_id)
        lock.__enter__()
    except ExperimentLockError as exc:
        raise SystemExit(str(exc)) from exc

    try:
        if not args.resume:
            _ensure_fresh_output_dir_allowed(output_dir, ignore_lock_file=True)

        if args.runner == "dsh":
            launch: DshLaunchSpec | None = resolve_dsh_launch(dsh_exe=args.dsh_exe, dsh_entry=args.dsh_entry, dsh_cmd=args.dsh_cmd)
            harness_version = probe_dsh_version(launch)
        else:
            launch = None
            harness_version = "cmd-v1"

        if args.resume:
            resumed = _validate_and_load_existing_experiment(
                output_dir=output_dir,
                suite=suite,
                harness_version=harness_version,
                requested_experiment_id=args.experiment_id,
                requested_title=args.title,
                requested_trials=args.trials,
                requested_task_ids=requested_task_ids,
                requested_versions=requested_versions,
                requested_model=args.model,
                requested_max_tokens=args.max_tokens,
                requested_timeout_seconds=args.timeout_seconds,
                requested_runner=args.runner,
                requested_ablation_raw=[s.raw for s in ablation_specs] if args.ablate else None,
                requested_enable_dsh_rows=enable_dsh_rows if args.enable_dsh_rows is not None else None,
            )
            ablation_specs = _parse_ablate_args(resumed["ablation_raw"], suite=suite) if resumed["ablation_raw"] else []
            enable_dsh_rows = list(resumed["enable_dsh_rows"])
            meta = dict(resumed["meta"])
            meta_config = dict(meta["config"])
            experiment_id = resumed["experiment_id"]
            tasks = resumed["tasks"]
            versions = resumed["versions"]
            model = resumed["model"]
            max_tokens = resumed["max_tokens"]
            timeout_seconds = resumed["timeout_seconds"]
            target_trials = resumed["target_trials"]
            existing_trials = resumed["existing_trials"]
            completed_slots = resumed["completed_slots"]
            completed = len(completed_slots)
            passed_count = resumed["pass_count"]
            infra_errors = resumed["infra_error_count"]
            expected_run_count = resumed["expected_run_count"]

            missing_slots = [
                (task, trial_index, version_key)
                for task in tasks
                for trial_index in range(target_trials)
                for version_key in versions
                if (task.id, version_key, trial_index) not in completed_slots
            ]

            if missing_slots and args.runner == "dsh" and not os.environ.get("OPENROUTER_API_KEY"):
                raise SystemExit("OPENROUTER_API_KEY is not set in the environment")

            desired_status = (
                "failed"
                if (
                    completed < expected_run_count
                    or (expected_run_count > 0 and infra_errors == expected_run_count)
                )
                else "completed"
            )
            meta_changed = (
                meta_config.get("trials") != target_trials
                or meta_config.get("timeout_seconds") != timeout_seconds
                or meta.get("expected_run_count") != expected_run_count
                or meta.get("completed_run_count") != completed
                or meta.get("pass_count") != passed_count
                or meta.get("infra_error_count") != infra_errors
                or meta.get("status") != desired_status
            )

            meta_config["trials"] = target_trials
            meta_config["timeout_seconds"] = timeout_seconds
            meta["config"] = meta_config
            meta["expected_run_count"] = expected_run_count
            meta["completed_run_count"] = completed
            meta["pass_count"] = passed_count
            meta["infra_error_count"] = infra_errors

            if not missing_slots:
                if meta_changed:
                    meta["status"] = desired_status
                    meta["updated_at"] = _utc_now()
                    _write_json_atomic(output_dir / "experiment.meta.json", meta, redact=True)
                print(
                    json.dumps(
                        {
                            "resumed": True,
                            "experiment_id": experiment_id,
                            "status": desired_status,
                            "existing_trials": existing_trials,
                            "trials": target_trials,
                            "skipped_runs": completed,
                            "executed_runs": 0,
                            "expected_run_count": expected_run_count,
                            "pass_count": passed_count,
                            "infra_error_count": infra_errors,
                            "legacy_no_audit_runs": resumed["legacy_no_audit_count"],
                            "orphan_raw_files": resumed["orphan_raw_count"],
                            "orphan_evidence_files": resumed["orphan_evidence_count"],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                return 0 if desired_status == "completed" else 1

            meta["status"] = "running"
            meta["updated_at"] = _utc_now()
            (output_dir / "runs").mkdir(parents=True, exist_ok=True)
            (output_dir / "raw").mkdir(parents=True, exist_ok=True)
            (output_dir / EVIDENCE_DIRNAME).mkdir(parents=True, exist_ok=True)
            _write_json_atomic(output_dir / "experiment.meta.json", meta, redact=True)
        else:
            selected_task_ids = requested_task_ids or [t.id for t in suite.TASKS]
            tasks = [suite.TASKS_BY_ID[tid] for tid in selected_task_ids]
            versions = requested_versions or list(_VALID_VERSIONS)
            model = args.model or (DEFAULT_MODEL if args.runner == "dsh" else "external-cmd")
            max_tokens = args.max_tokens or DEFAULT_MAX_TOKENS
            timeout_seconds = args.timeout_seconds or DEFAULT_TIMEOUT_SECONDS
            target_trials = args.trials if args.trials is not None else DEFAULT_TRIALS
            suite_meta = extract_suite_meta(suite)
            title = args.title if args.title is not None else (suite_meta["default_title"] or DEFAULT_TITLE)
            experiment_id = args.experiment_id or output_dir.name

            (output_dir / "runs").mkdir(parents=True, exist_ok=True)
            (output_dir / "raw").mkdir(parents=True, exist_ok=True)
            (output_dir / EVIDENCE_DIRNAME).mkdir(parents=True, exist_ok=True)

            created_at = _utc_now()
            manifest = suite.build_change_manifest(harness_version)
            _write_json_atomic(output_dir / "manifest.json", manifest, redact=True)

            prompt_digests = {v: _canonical_sha256(suite.PROMPT_VERSIONS[v]) for v in versions}
            task_input_digests = {t.id: _canonical_sha256(t.description) for t in tasks}
            snapshot_digests = {t.id: _canonical_sha256(_sanitized_snapshot(t.load_snapshot())) for t in tasks}
            grader_ids = {t.id: _task_grader_provenance(suite, t)["grader_id"] for t in tasks}
            expected_run_count = len(tasks) * len(versions) * target_trials
            meta_prov = (
                _build_provenance(harness_version, model)
                if args.runner == "dsh"
                else {
                    "kind": "external_cmd",
                    "harness": "external-cmd",
                    "harness_version": harness_version,
                    "model": model,
                    "provider": "external",
                    "environment_kind": "local_controlled_sandbox",
                }
            )
            meta = {
                "schema_version": 1,
                "id": experiment_id,
                "title": title,
                "created_at": created_at,
                "updated_at": created_at,
                "status": "running",
                "provenance": meta_prov,
                "config": {
                    "trials": target_trials,
                    "baseline_version": suite.BASELINE_VERSION,
                    "candidate_version": suite.CANDIDATE_VERSION,
                    "versions": versions,
                    "task_ids": [t.id for t in tasks],
                    "timeout_seconds": timeout_seconds,
                    "sampling": _build_sampling_config(max_tokens),
                    "runner": args.runner,
                    "ablation_specs": [s.raw for s in ablation_specs],
                    "enable_dsh_rows": list(enable_dsh_rows),
                    "evidence_schema_version": EVIDENCE_SCHEMA_VERSION,
                    "grader_version": str(getattr(suite, "GRADER_VERSION", "unknown")),
                    "grader_code_sha256": _suite_grader_code_sha256(suite),
                    "grader_ids": grader_ids,
                    "prompt_digests": prompt_digests,
                    "task_input_digests": task_input_digests,
                    "snapshot_digests": snapshot_digests,
                    "suite_name": suite_meta["suite_name"],
                    "suite_sha256": suite_meta["suite_sha256"],
                    "mcp_server_name": suite_meta["mcp_server_name"],
                    "semantic_value_keys": suite_meta["semantic_value_keys"],
                },
                "tasks": [task_meta_dict(t) for t in tasks],
                "expected_run_count": expected_run_count,
                "completed_run_count": 0,
                "pass_count": 0,
                "infra_error_count": 0,
            }
            _write_json_atomic(output_dir / "experiment.meta.json", meta, redact=True)

            completed = 0
            passed_count = 0
            infra_errors = 0
            missing_slots = [
                (task, trial_index, version_key)
                for task in tasks
                for trial_index in range(target_trials)
                for version_key in versions
            ]

        interrupted = False
        try:
            for task, trial_index, version_key in missing_slots:
                agent_version = suite.AGENT_VERSIONS[version_key]
                persona_prefix = suite.PROMPT_VERSIONS[version_key]
                trace, is_infra = run_single_trial(
                    experiment_id=experiment_id,
                    output_dir=output_dir,
                    launch=launch,
                    harness_version=harness_version,
                    task=task,
                    version_key=version_key,
                    agent_version=agent_version,
                    persona_prefix=persona_prefix,
                    trial_index=trial_index,
                    model=model,
                    max_tokens=max_tokens,
                    timeout_seconds=timeout_seconds,
                    keep_sandbox=args.keep_sandbox,
                    suite=suite,
                    runner=args.runner,
                    cmd_template=args.cmd_template,
                    ablation_specs=ablation_specs,
                    enable_dsh_rows=enable_dsh_rows,
                )
                completed += 1
                if trace.passed:
                    passed_count += 1
                if is_infra:
                    infra_errors += 1

                meta["completed_run_count"] = completed
                meta["pass_count"] = passed_count
                meta["infra_error_count"] = infra_errors
                meta["updated_at"] = _utc_now()
                _write_json_atomic(output_dir / "experiment.meta.json", meta, redact=True)

                print(
                    json.dumps(
                        {
                            "progress": f"{completed}/{expected_run_count}",
                            "trace_id": trace.trace_id,
                            "task_id": trace.task_id,
                            "version": version_key,
                            "agent_version": agent_version,
                            "trial_index": trial_index,
                            "passed": trace.passed,
                            "outcome": trace.metadata.get("outcome"),
                            "duration_ms": trace.metadata.get("duration_ms"),
                            "event_count": len(trace.events),
                            "error": trace.error,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        except KeyboardInterrupt:
            interrupted = True
        finally:
            if interrupted or completed < expected_run_count or (expected_run_count > 0 and infra_errors == expected_run_count):
                meta["status"] = "failed"
            else:
                meta["status"] = "completed"
            meta["updated_at"] = _utc_now()
            _write_json_atomic(output_dir / "experiment.meta.json", meta, redact=True)

        return 0 if meta["status"] == "completed" else 1
    except (ExperimentLockError, ExperimentValidationError) as exc:
        raise SystemExit(str(exc)) from exc
    finally:
        lock.__exit__(None, None, None)


if __name__ == "__main__":
    raise SystemExit(main())
