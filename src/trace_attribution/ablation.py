"""Leave-one-out component ablation parsing, enforcement, and summary (stdlib only).

Supports five ablation kinds:
- ``mcp``: disable suite MCP server (DSH runner_enforced; cmd env_signal)
- ``section:<name>``: strip ``<!-- ablate:<name> -->...<!-- /ablate:<name> -->`` blocks
- ``tool:<name>``: pass ``TRACE_ATTR_DISABLE_TOOLS`` hint (env_signal)
- ``env:<KEY>=<VAL>`` (or ``env:<KEY>`` / ``flag:<name>``): safe env override (env_signal)
- ``dsh_row:<id>``: disable DSH Cordis row (DSH runner_enforced; rejected on cmd runner)
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .experiments import assemble_experiment
from .io import redact_value
from .task_suite import McpServerConfig

VALID_RUNNERS: frozenset[str] = frozenset({"dsh", "cmd"})

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ROW_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SLUG_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MARKER_RE = re.compile(r"<!--\s*(/?)\s*ablate:([A-Za-z0-9][A-Za-z0-9._-]{0,63})\s*-->")

_RESERVED_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "PATHEXT",
        "COMSPEC",
        "SYSTEMROOT",
        "WINDIR",
        "TEMP",
        "TMP",
        "HOME",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_LIBRARY_PATH",
        "ELECTRON_RUN_AS_NODE",
        "DSH_HOME",
        "DSH_PERMISSION_MODE",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_PUBLIC_KEY",
    }
)
_RESERVED_ENV_PREFIXES: tuple[str, ...] = ("TRACE_ATTR_", "PYTHON", "SSL_", "NODE_")


class AblationError(ValueError):
    """Raised when an ablation spec, marker, or runner combination is invalid."""


@dataclass(frozen=True)
class AblationSpec:
    """Normalized representation of a single ablation instruction."""

    raw: str
    kind: str  # mcp | section | tool | env | dsh_row
    target: str | None = None
    value: str | None = None
    slug: str = "ablation"
    description: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "kind": self.kind,
            "target": self.target,
            "value": self.value,
            "slug": self.slug,
            "description": self.description,
        }


@dataclass(frozen=True)
class ResolvedAblation:
    """Concrete run modifications produced by applying ablation specs to one trial."""

    persona_prefix: str
    task_texts: dict[str, str]
    mcp_server: McpServerConfig | None
    disabled_rows: tuple[str, ...]
    extra_env: dict[str, str]
    disable_tools: tuple[str, ...]
    disable_mcp: bool
    specs: tuple[AblationSpec, ...]
    items: tuple[dict[str, Any], ...]

    @property
    def is_ablated(self) -> bool:
        return bool(self.specs)

    @property
    def active_raw_list(self) -> list[str]:
        return [spec.raw for spec in self.specs]

    @property
    def enforcement_summary(self) -> str:
        if not self.items:
            return "none"
        levels = {str(item.get("enforcement") or "env_signal") for item in self.items}
        if levels == {"runner_enforced"}:
            return "runner_enforced"
        if levels == {"env_signal"}:
            return "env_signal"
        return "mixed"

    def metadata(self, *, runner: str) -> dict[str, Any]:
        return {
            "active": self.is_ablated,
            "runner": runner,
            "specs": [spec.raw for spec in self.specs],
            "enforcement": self.enforcement_summary,
            "items": [dict(item) for item in self.items],
            "disable_mcp": self.disable_mcp,
            "disable_tools": list(self.disable_tools),
            "env_override_keys": sorted(self.extra_env.keys()),
        }


def _slugify(raw: str) -> str:
    cleaned = _SLUG_SANITIZE_RE.sub("-", raw.strip().lower()).strip("-._")
    return (cleaned or "ablation")[:48]


def validate_extra_env_key(key: str) -> str:
    """Validate that an env override key is syntactically valid and non-reserved."""
    clean = key.strip()
    if not _ENV_KEY_RE.match(clean):
        raise AblationError(f"Invalid env override key {key!r}")
    upper = clean.upper()
    if upper in _RESERVED_ENV_KEYS or upper.startswith(_RESERVED_ENV_PREFIXES):
        raise AblationError(f"Refusing to override reserved environment variable {clean!r}")
    return clean


def parse_ablation_spec(
    raw: str,
    *,
    components: Mapping[str, Mapping[str, Any]] | None = None,
) -> AblationSpec:
    """Parse one ablation token (mcp, section:<name>, tool:<name>, env:<K>[=<V>], dsh_row:<id>, flag:<name>)."""
    if not isinstance(raw, str):
        raise AblationError(f"Ablation spec must be a string, got {type(raw).__name__}")
    text = raw.strip()
    if not text:
        raise AblationError("Ablation spec must not be empty")

    if text == "mcp":
        return AblationSpec(raw="mcp", kind="mcp", target=None, value=None, slug="mcp")

    if ":" not in text:
        if components and text in components:
            entry = components[text]
            return _spec_from_component(f"flag:{text}", text, entry)
        raise AblationError(
            f"Invalid ablation spec {text!r}; expected 'mcp', 'section:<name>', "
            "'tool:<name>', 'env:<KEY>[=<VAL>]', 'dsh_row:<id>', or 'flag:<name>'"
        )

    prefix, rest = text.split(":", 1)
    prefix = prefix.strip().lower()
    rest = rest.strip()
    if not rest:
        raise AblationError(f"Ablation spec {text!r} is missing a target after ':'")

    if prefix == "flag":
        if not components or rest not in components:
            known = sorted(components.keys()) if components else []
            raise AblationError(f"Unknown ablation flag {rest!r}; declared ABLATION_COMPONENTS: {known}")
        return _spec_from_component(f"flag:{rest}", rest, components[rest])

    if prefix == "section":
        if not _NAME_RE.match(rest):
            raise AblationError(f"Invalid section name {rest!r}; expected [A-Za-z0-9][A-Za-z0-9._-]*")
        return AblationSpec(raw=f"section:{rest}", kind="section", target=rest, slug=_slugify(f"section-{rest}"))

    if prefix == "tool":
        if not _NAME_RE.match(rest):
            raise AblationError(f"Invalid tool name {rest!r}; expected [A-Za-z0-9][A-Za-z0-9._-]*")
        return AblationSpec(raw=f"tool:{rest}", kind="tool", target=rest, slug=_slugify(f"tool-{rest}"))

    if prefix == "dsh_row":
        if not _ROW_ID_RE.match(rest):
            raise AblationError(f"Invalid DSH row id {rest!r}")
        return AblationSpec(raw=f"dsh_row:{rest}", kind="dsh_row", target=rest, slug=_slugify(f"row-{rest}"))

    if prefix == "env":
        if "=" in rest:
            key, val = rest.split("=", 1)
        else:
            key, val = rest, ""
        valid_key = validate_extra_env_key(key)
        raw_norm = f"env:{valid_key}={val}" if "=" in rest else f"env:{valid_key}"
        slug = _slugify(f"env-{valid_key}")
        return AblationSpec(raw=raw_norm, kind="env", target=valid_key, value=val, slug=slug)

    raise AblationError(
        f"Unknown ablation prefix {prefix!r} in {text!r}; expected section, tool, env, dsh_row, or flag"
    )


def _spec_from_component(raw: str, name: str, entry: Mapping[str, Any]) -> AblationSpec:
    kind = str(entry.get("kind") or "")
    target = entry.get("target")
    value = entry.get("value")
    desc = entry.get("description")
    if kind == "mcp":
        return AblationSpec(raw=raw, kind="mcp", slug=_slugify(name), description=desc)
    if kind == "env":
        if not isinstance(target, str):
            raise AblationError(f"Component {name!r} with kind='env' requires string target")
        valid_key = validate_extra_env_key(target)
        return AblationSpec(
            raw=raw,
            kind="env",
            target=valid_key,
            value="" if value is None else str(value),
            slug=_slugify(name),
            description=desc,
        )
    if kind in ("section", "tool", "dsh_row"):
        if not isinstance(target, str) or not target.strip():
            raise AblationError(f"Component {name!r} with kind={kind!r} requires non-empty target")
        clean_target = target.strip()
        if kind == "dsh_row":
            if not _ROW_ID_RE.match(clean_target):
                raise AblationError(f"Invalid dsh_row target {clean_target!r} in component {name!r}")
        elif not _NAME_RE.match(clean_target):
            raise AblationError(f"Invalid {kind} target {clean_target!r} in component {name!r}")
        return AblationSpec(raw=raw, kind=kind, target=clean_target, slug=_slugify(name), description=desc)
    raise AblationError(f"Unsupported ablation component kind {kind!r} in {name!r}")


def _validate_marker_balance(text: str) -> list[tuple[int, int, str, str]]:
    """Return balanced marker tokens (start, end, is_close, name) or raise AblationError."""
    stack: list[str] = []
    tokens: list[tuple[int, int, str, str]] = []
    for match in _MARKER_RE.finditer(text):
        is_close = match.group(1) == "/"
        name = match.group(2)
        if not is_close:
            stack.append(name)
        else:
            if not stack or stack[-1] != name:
                expected = stack[-1] if stack else "<none>"
                raise AblationError(
                    f"Unbalanced ablation marker <!-- /ablate:{name} --> (expected closing {expected!r})"
                )
            stack.pop()
        tokens.append((match.start(), match.end(), match.group(1), name))
    if stack:
        raise AblationError(f"Unclosed ablation marker(s): {stack}")
    return tokens


def strip_ablation_section(text: str, name: str) -> tuple[str, int]:
    """Remove all ``<!-- ablate:<name> -->...<!-- /ablate:<name> -->`` blocks and return (cleaned, count)."""
    if not text:
        return text, 0
    tokens = _validate_marker_balance(text)
    out_parts: list[str] = []
    cursor = 0
    depth = 0
    removed = 0
    for start, end, is_close, tok_name in tokens:
        if tok_name != name:
            if depth == 0:
                out_parts.append(text[cursor:end])
                cursor = end
            continue
        if is_close != "/":
            if depth == 0:
                out_parts.append(text[cursor:start])
                removed += 1
            depth += 1
            cursor = end
        else:
            depth -= 1
            cursor = end
    out_parts.append(text[cursor:])
    cleaned = "".join(out_parts)
    # Collapse excessive blank lines left behind by removed blocks without touching inline formatting.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned, removed


def strip_all_ablation_markers(text: str) -> str:
    """Remove ablation HTML comment markers while preserving all enclosed content (used for full runs)."""
    if not text:
        return text
    _validate_marker_balance(text)
    return _MARKER_RE.sub("", text)


def resolve_ablation_plan(
    specs: Sequence[AblationSpec],
    *,
    runner: str,
    persona_prefix: str,
    task_texts: Mapping[str, str],
    base_mcp: McpServerConfig | None,
    base_disabled_rows: Sequence[str],
    enabled_rows: Sequence[str] = (),
    allow_missing_section: bool = False,
) -> ResolvedAblation:
    """Validate specs against runner/prompt/tasks and compute concrete modifications for one run."""
    if runner not in VALID_RUNNERS:
        raise AblationError(f"Unsupported runner {runner!r}; expected one of {sorted(VALID_RUNNERS)}")

    enabled_set = set(enabled_rows)
    effective_disabled = [row for row in base_disabled_rows if row not in enabled_set]
    effective_prompt = persona_prefix
    effective_tasks = dict(task_texts)
    effective_mcp = base_mcp
    extra_env: dict[str, str] = {}
    disable_tools: list[str] = []
    disable_mcp = False
    items: list[dict[str, Any]] = []

    # First check tag balance across prompt and tasks even when running full control.
    _validate_marker_balance(effective_prompt)
    for tid, t_text in effective_tasks.items():
        try:
            _validate_marker_balance(t_text)
        except AblationError as exc:
            raise AblationError(f"Task {tid!r}: {exc}") from exc

    for spec in specs:
        if spec.kind == "dsh_row":
            if runner != "dsh":
                raise AblationError(
                    f"Ablation {spec.raw!r} is DSH-only and cannot be used with --runner {runner}"
                )
            assert spec.target is not None
            if spec.target not in effective_disabled:
                effective_disabled.append(spec.target)
            items.append({**spec.to_dict(), "enforcement": "runner_enforced"})
        elif spec.kind == "mcp":
            disable_mcp = True
            if runner == "dsh":
                effective_mcp = None
                enforcement = "runner_enforced"
            else:
                enforcement = "env_signal"
            items.append({**spec.to_dict(), "enforcement": enforcement})
        elif spec.kind == "section":
            assert spec.target is not None
            total_removed = 0
            effective_prompt, p_removed = strip_ablation_section(effective_prompt, spec.target)
            total_removed += p_removed
            for tid in list(effective_tasks.keys()):
                cleaned_task, t_removed = strip_ablation_section(effective_tasks[tid], spec.target)
                effective_tasks[tid] = cleaned_task
                total_removed += t_removed
            if total_removed == 0 and not allow_missing_section:
                raise AblationError(
                    f"Ablation section {spec.target!r} not found in prompt or selected task descriptions "
                    f"(expected <!-- ablate:{spec.target} -->...<!-- /ablate:{spec.target} -->)"
                )
            items.append(
                {
                    **spec.to_dict(),
                    "enforcement": "runner_enforced",
                    "removed_blocks": total_removed,
                }
            )
        elif spec.kind == "tool":
            assert spec.target is not None
            if spec.target not in disable_tools:
                disable_tools.append(spec.target)
            items.append({**spec.to_dict(), "enforcement": "env_signal"})
        elif spec.kind == "env":
            assert spec.target is not None
            key = validate_extra_env_key(spec.target)
            extra_env[key] = "" if spec.value is None else spec.value
            items.append({**spec.to_dict(), "enforcement": "env_signal"})
        else:
            raise AblationError(f"Unsupported ablation kind: {spec.kind!r}")

    # Remove remaining comment markers so neither full nor ablated runs leak HTML markers to the model.
    effective_prompt = strip_all_ablation_markers(effective_prompt)
    for tid in list(effective_tasks.keys()):
        effective_tasks[tid] = strip_all_ablation_markers(effective_tasks[tid])

    return ResolvedAblation(
        persona_prefix=effective_prompt,
        task_texts=effective_tasks,
        mcp_server=effective_mcp,
        disabled_rows=tuple(effective_disabled),
        extra_env=extra_env,
        disable_tools=tuple(disable_tools),
        disable_mcp=disable_mcp,
        specs=tuple(specs),
        items=tuple(items),
    )


def _runs_for_version(bundle: dict[str, Any], side: str) -> list[dict[str, Any]]:
    cfg = bundle.get("config") if isinstance(bundle.get("config"), dict) else {}
    target_ver = cfg.get("baseline_version" if side == "baseline" else "candidate_version")
    runs = bundle.get("runs") if isinstance(bundle.get("runs"), list) else []
    if not target_ver:
        return [r for r in runs if isinstance(r, dict)]
    return [r for r in runs if isinstance(r, dict) and r.get("agent_version") == target_ver]


def _mean_usage_tokens(bundle: dict[str, Any], side: str) -> float | None:
    totals: list[int] = []
    for tr in _runs_for_version(bundle, side):
        meta = tr.get("metadata") if isinstance(tr.get("metadata"), dict) else {}
        us = meta.get("usage_summary") if isinstance(meta.get("usage_summary"), dict) else None
        val = us.get("total_tokens") if us else None
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            totals.append(int(val))
    if not totals:
        return None
    return round(sum(totals) / len(totals), 2)


def _mean_events(bundle: dict[str, Any], side: str) -> float | None:
    counts: list[int] = []
    for tr in _runs_for_version(bundle, side):
        evs = tr.get("events")
        if isinstance(evs, list):
            counts.append(len(evs))
    if not counts:
        return None
    return round(sum(counts) / len(counts), 2)


def _first_behavioral_summary(bundle: dict[str, Any]) -> str | None:
    for comp in bundle.get("comparisons") or []:
        if not isinstance(comp, dict):
            continue
        diff = comp.get("diff") if isinstance(comp.get("diff"), dict) else None
        fbd = diff.get("first_behavioral_divergence") if diff else None
        if isinstance(fbd, dict) and fbd.get("summary"):
            return str(fbd["summary"])
    return None


def _build_side_warning(total_runs: int, ci: list[float]) -> str | None:
    from .metrics import SMALL_SAMPLE_THRESHOLD

    if total_runs < SMALL_SAMPLE_THRESHOLD:
        return (
            f"small sample (k={total_runs} < {SMALL_SAMPLE_THRESHOLD}): Wilson 95% CI is "
            f"[{ci[0]:.4f}, {ci[1]:.4f}]; observed pass^k may reflect variance"
        )
    return None


def _aggregate_side_metrics(bundle: dict[str, Any], side: str) -> dict[str, Any]:
    from .metrics import wilson_ci_95

    metrics_block = bundle.get("metrics") if isinstance(bundle.get("metrics"), dict) else {}
    side_list = metrics_block.get(side) if isinstance(metrics_block.get(side), list) else []
    pass_count = 0
    total_count = 0
    pass_pow_k_tasks = 0
    task_count = 0
    for side_m in side_list:
        if not isinstance(side_m, dict):
            continue
        task_count += 1
        pass_count += int(side_m.get("pass_count") or 0)
        total_count += int(side_m.get("k") or 0)
        if side_m.get("pass_pow_k"):
            pass_pow_k_tasks += 1

    pass_rate = round(pass_count / total_count, 4) if total_count > 0 else 0.0
    ci = wilson_ci_95(pass_count, total_count)
    return {
        "task_count": task_count,
        "pass_count": pass_count,
        "total_runs": total_count,
        "pass_rate": pass_rate,
        "pass_pow_k_tasks": pass_pow_k_tasks,
        "pass_pow_k_rate": round(pass_pow_k_tasks / task_count, 4) if task_count > 0 else 0.0,
        "wilson_ci_95": ci,
        "sample_size_warning": _build_side_warning(total_count, ci),
        "mean_events": _mean_events(bundle, side),
        "mean_tokens": _mean_usage_tokens(bundle, side),
    }


def _bundle_infra_error_count(bundle: dict[str, Any]) -> int:
    count = 0
    for tr in bundle.get("runs") or []:
        if not isinstance(tr, dict):
            continue
        meta = tr.get("metadata") if isinstance(tr.get("metadata"), dict) else {}
        if meta.get("is_infra_error") or meta.get("outcome") in ("timeout", "error"):
            count += 1
    return count


def build_ablation_summary(
    *,
    output_dir: str | Path,
    full_dir: str | Path,
    ablated_entries: Sequence[dict[str, Any]],
    runner: str,
    write: bool = True,
) -> dict[str, Any]:
    """Assemble ablation-summary.json comparing each without-<slug> experiment against full."""
    from .metrics import wilson_ci_95

    full_bundle = assemble_experiment(full_dir, write=False)
    full_infra_errors = _bundle_infra_error_count(full_bundle)
    total_infra_errors = full_infra_errors
    has_failure = (full_bundle.get("status") != "completed") or (full_infra_errors > 0)
    rows: list[dict[str, Any]] = []
    baseline_summary: dict[str, Any] | None = None

    for entry in ablated_entries:
        exp_dir = Path(entry["experiment_dir"])
        spec_dict = dict(entry["spec"])
        enforcement = str(entry.get("enforcement") or "env_signal")
        bundle = assemble_experiment(exp_dir, write=False)
        row_infra_errors = _bundle_infra_error_count(bundle)
        row_status = str(bundle.get("status") or "failed")
        total_infra_errors += row_infra_errors
        if row_status != "completed" or row_infra_errors > 0:
            has_failure = True
        base_m = _aggregate_side_metrics(bundle, "baseline")
        cand_m = _aggregate_side_metrics(bundle, "candidate")
        if baseline_summary is None:
            baseline_summary = base_m
        delta_pass_rate = round(cand_m["pass_rate"] - base_m["pass_rate"], 4)
        delta_pass_pow_k = round(cand_m["pass_pow_k_rate"] - base_m["pass_pow_k_rate"], 4)
        rows.append(
            {
                "spec": spec_dict,
                "experiment_id": bundle.get("id"),
                "experiment_dir": exp_dir.name,
                "status": row_status,
                "infra_error_count": row_infra_errors,
                "enforcement": enforcement,
                "baseline": base_m,
                "ablated": cand_m,
                "delta_pass_rate": delta_pass_rate,
                "delta_pass_pow_k_rate": delta_pass_pow_k,
                "first_behavioral_divergence": _first_behavioral_summary(bundle),
                "diagnostics_summary": bundle.get("diagnostics_summary"),
                "warnings": list(bundle.get("warnings") or []),
            }
        )

    if baseline_summary is None:
        runs = [r for r in (full_bundle.get("runs") or []) if isinstance(r, dict)]
        total_runs = len(runs)
        pass_count = sum(1 for r in runs if r.get("passed"))
        ci = wilson_ci_95(pass_count, total_runs)
        baseline_summary = {
            "task_count": len(full_bundle.get("tasks") or []),
            "pass_count": pass_count,
            "total_runs": total_runs,
            "pass_rate": round(pass_count / total_runs, 4) if total_runs else 0.0,
            "wilson_ci_95": ci,
            "sample_size_warning": _build_side_warning(total_runs, ci),
            "mean_events": _mean_events(full_bundle, "baseline"),
            "mean_tokens": _mean_usage_tokens(full_bundle, "baseline"),
        }

    summary: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "status": "failed" if has_failure else "completed",
        "infra_error_count": total_infra_errors,
        "runner": runner,
        "full_experiment_dir": Path(full_dir).name,
        "full_experiment_id": full_bundle.get("id"),
        "baseline": baseline_summary,
        "ablations": rows,
    }
    redacted = redact_value(summary)
    if write:
        target = Path(output_dir) / "ablation-summary.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-ablation-", suffix=".json", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(redacted, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
    return redacted


def format_ablation_table(summary: Mapping[str, Any]) -> str:
    """Format an ablation summary dict into a readable plain-text table."""
    lines: list[str] = [
        f"Runner: {summary.get('runner')} | Full dir: {summary.get('full_experiment_dir')}",
        "ablation | enforcement | pass_rate (CI 95%) | delta_pass | delta_pass^k | mean_ev | alerts | first_behavioral_div",
        "--- | --- | --- | --- | --- | --- | --- | ---",
    ]
    base = summary.get("baseline") or {}
    base_ci = base.get("wilson_ci_95") or [0.0, 0.0]
    lines.append(
        f"full (baseline) | - | {base.get('pass_rate', 0.0):.2f} [{base_ci[0]:.2f}, {base_ci[1]:.2f}] | "
        f"0.00 | 0.00 | {base.get('mean_events') if base.get('mean_events') is not None else '-'} | - | -"
    )
    for row in summary.get("ablations") or []:
        spec = row.get("spec") or {}
        abl = row.get("ablated") or {}
        ci = abl.get("wilson_ci_95") or [0.0, 0.0]
        diag = row.get("diagnostics_summary") or {}
        alerts = int(diag.get("invariant_blocking_failure_count") or 0) + int(diag.get("invariant_warning_count") or 0)
        fbd = str(row.get("first_behavioral_divergence") or "-")
        if len(fbd) > 64:
            fbd = fbd[:61] + "..."
        lines.append(
            f"-{spec.get('raw', '?')} | {row.get('enforcement', '?')} | "
            f"{abl.get('pass_rate', 0.0):.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | "
            f"{row.get('delta_pass_rate', 0.0):+.2f} | {row.get('delta_pass_pow_k_rate', 0.0):+.2f} | "
            f"{abl.get('mean_events') if abl.get('mean_events') is not None else '-'} | {alerts} | {fbd}"
        )
    return "\n".join(lines)
