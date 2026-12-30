"""Shell-free external CLI runner adapter for trace-attribution (stdlib only).

Executes an arbitrary command template (e.g. a Python wrapper around ``agy``,
Claude Code, Codex CLI, or a custom agent) with isolated sandbox files and
``TRACE_ATTR_*`` environment variables. Parses JSON/JSONL stdout through
``agent_adapter.load_agent_trace`` when structured, or records plain-text
stdout honestly without fabricating tool calls.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .ablation import AblationError, validate_extra_env_key
from .agent_adapter import load_agent_trace
from .io import redact_text, redact_value
from .schema import Event, Trace

_ALLOWED_PLACEHOLDERS: tuple[str, ...] = (
    "prompt_file",
    "task_file",
    "workspace",
    "state_path",
    "audit_path",
    "ablate",
    "task_id",
    "version",
    "trial_index",
    "trace_id",
)


def _strip_outer_quotes(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ('"', "'"):
        return token[1:-1]
    return token


def parse_cmd_template(template: str) -> list[str]:
    """Split a command template into argv tokens without invoking a shell."""
    if not isinstance(template, str) or not template.strip():
        raise AblationError("--cmd-template must be a non-empty command string")
    raw_tokens = shlex.split(template.strip(), posix=(os.name != "nt"))
    tokens = [_strip_outer_quotes(tok) for tok in raw_tokens if tok]
    if not tokens:
        raise AblationError("--cmd-template produced no executable tokens")
    return tokens


def render_cmd_argv(template: str, substitutions: Mapping[str, str]) -> list[str]:
    """Substitute known ``{placeholder}`` values per argv token without shell interpolation."""
    tokens = parse_cmd_template(template)
    rendered: list[str] = []
    for tok in tokens:
        out = tok
        for key in _ALLOWED_PLACEHOLDERS:
            marker = "{" + key + "}"
            if marker in out:
                out = out.replace(marker, substitutions.get(key, ""))
        rendered.append(out)
    return rendered


def build_cmd_env(
    *,
    parent_env: Mapping[str, str] | None = None,
    task_id: str,
    version_key: str,
    agent_version: str,
    trial_index: int,
    trace_id: str,
    state_path: Path,
    audit_path: Path,
    prompt_file: Path,
    task_file: Path,
    workspace_dir: Path,
    ablate_raw: Sequence[str],
    disable_mcp: bool,
    disable_tools: Sequence[str],
    extra_env: Mapping[str, str],
) -> dict[str, str]:
    """Build subprocess environment with TRACE_ATTR_* hooks and safe ablation overrides."""
    env = dict(os.environ if parent_env is None else parent_env)
    for k, v in extra_env.items():
        valid_key = validate_extra_env_key(k)
        env[valid_key] = str(v)
    env["TRACE_ATTR_TASK_ID"] = task_id
    env["TRACE_ATTR_VERSION"] = version_key
    env["TRACE_ATTR_AGENT_VERSION"] = agent_version
    env["TRACE_ATTR_TRIAL_INDEX"] = str(trial_index)
    env["TRACE_ATTR_TRACE_ID"] = trace_id
    env["TRACE_ATTR_STATE_PATH"] = str(state_path.resolve())
    env["TRACE_ATTR_AUDIT_PATH"] = str(audit_path.resolve())
    env["TRACE_ATTR_PROMPT_FILE"] = str(prompt_file.resolve())
    env["TRACE_ATTR_TASK_FILE"] = str(task_file.resolve())
    env["TRACE_ATTR_WORKSPACE_DIR"] = str(workspace_dir.resolve())
    env["TRACE_ATTR_ABLATE"] = ",".join(ablate_raw)
    env["TRACE_ATTR_DISABLE_MCP"] = "1" if disable_mcp else "0"
    env["TRACE_ATTR_MCP_ENABLED"] = "0" if disable_mcp else "1"
    env["TRACE_ATTR_DISABLE_TOOLS"] = ",".join(disable_tools)
    return env


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=5,
                check=False,
            )
        else:
            proc.kill()
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


def run_cmd_subprocess(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    stdin_text: str,
    timeout_seconds: int,
) -> tuple[int, list[str], list[str], bool, int]:
    """Execute argv without shell=True, feeding stdin_text and enforcing finite timeout."""
    started = time.monotonic()
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    timed_out = False

    proc = subprocess.Popen(
        argv,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
    )

    def _drain(stream: Any, target: list[str]) -> None:
        if stream is None:
            return
        try:
            for line in stream:
                target.append(line.rstrip("\r\n"))
        finally:
            try:
                stream.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_lines), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_lines), daemon=True)
    t_out.start()
    t_err.start()

    try:
        if proc.stdin is not None:
            try:
                proc.stdin.write(stdin_text)
                proc.stdin.flush()
            except OSError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
        returncode = proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_tree(proc)
        try:
            returncode = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            returncode = -1
    t_out.join(timeout=2)
    t_err.join(timeout=2)
    duration_ms = int((time.monotonic() - started) * 1000)
    return returncode, stdout_lines, stderr_lines, timed_out, duration_ms


def _looks_like_json_stream(stdout_lines: list[str]) -> bool:
    for line in stdout_lines:
        stripped = line.strip()
        if not stripped:
            continue
        return stripped.startswith("{") or stripped.startswith("[")
    return False


def _extract_final_text_from_events(events: list[Event], fallback_lines: list[str]) -> str:
    last_msg = ""
    for ev in events:
        if ev.type in ("agent.message", "model.generation", "assistant.message"):
            payload = ev.payload if isinstance(ev.payload, dict) else {}
            for key in ("text", "output", "content", "final_response", "message"):
                val = payload.get(key)
                if isinstance(val, str) and val.strip():
                    last_msg = val
                    break
    if last_msg:
        return last_msg
    return "\n".join(fallback_lines).strip()


def parse_cmd_stdout(
    stdout_lines: list[str],
    *,
    trace_id: str,
    task_id: str,
    agent_version: str,
    trial_index: int,
    outcome: str,
    error_msg: str | None,
) -> tuple[list[Event], list[dict[str, Any]], str, str, str, dict[str, Any]]:
    """Parse external command stdout into Events, redacted raw records, session_id, final_response, format, meta."""
    raw_text = "\n".join(stdout_lines).strip()
    if _looks_like_json_stream(stdout_lines):
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".jsonl" if len(stdout_lines) > 1 else ".json",
            encoding="utf-8",
            delete=False,
        ) as handle:
            handle.write("\n".join(stdout_lines) + "\n")
            tmp_path = Path(handle.name)
        try:
            loaded = load_agent_trace(
                tmp_path,
                source="auto",
                task_id=task_id,
                agent_version=agent_version,
                trial_index=trial_index,
                trace_id=trace_id,
            )
            adapter_meta = (
                dict(loaded.metadata.get("adapter"))
                if isinstance(loaded.metadata.get("adapter"), dict)
                else {}
            )
            session_id = loaded.session_id or f"cmd-{trace_id}"
            final_response = _extract_final_text_from_events(loaded.events, [])
            if not final_response and isinstance(loaded.metadata.get("final_response"), str):
                final_response = loaded.metadata["final_response"]
            raw_records: list[dict[str, Any]] = []
            for line in stdout_lines:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                    raw_records.append(redact_value(obj) if isinstance(obj, dict) else {"value": redact_value(obj)})
                except json.JSONDecodeError:
                    raw_records.append({"raw_line": redact_text(stripped)})
            return (
                loaded.events,
                raw_records,
                session_id,
                redact_text(final_response),
                str(adapter_meta.get("input_format") or "agent_adapter_auto"),
                adapter_meta,
            )
        except Exception as exc:
            # Fall back honestly to plain text without fabricating tool events.
            fallback_meta: dict[str, Any] = {"parse_error": redact_text(f"{type(exc).__name__}: {exc}")}
        finally:
            try:
                tmp_path.unlink()
            except OSError:
                pass
    else:
        fallback_meta = {}

    raw_records = [{"raw_line": redact_text(line)} for line in stdout_lines if line.strip()]
    events: list[Event] = []
    if raw_text:
        events.append(
            Event(
                seq=1,
                event_id=f"{trace_id}-m1",
                parent_event_id=None,
                type="agent.message",
                source="prompt",
                payload={"text": redact_text(raw_text)},
                outcome="error" if outcome != "completed" else "ok",
            )
        )
    if error_msg:
        events.append(
            Event(
                seq=len(events) + 1,
                event_id=f"{trace_id}-err",
                parent_event_id=events[-1].event_id if events else None,
                type="runtime.error",
                source="environment",
                payload={"error": redact_text(error_msg), "outcome": outcome},
                outcome="error",
            )
        )
    if not events:
        events.append(
            Event(
                seq=1,
                event_id=f"{trace_id}-empty",
                parent_event_id=None,
                type="runtime.exit",
                source="environment",
                payload={"outcome": outcome, "stdout_empty": True},
                outcome="ok" if outcome == "completed" else "error",
            )
        )
    return (
        events,
        raw_records,
        f"cmd-{trace_id}",
        redact_text(raw_text),
        "plain_text",
        fallback_meta,
    )
