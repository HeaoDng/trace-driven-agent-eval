# Sub-project A Design: Component-Level Ablation & Pluggable `cmd` Runner

Date: 2026-12-30
Status: Approved by user

## Goals

1. Support leave-one-out component ablation across **both** DeepSeek Harness (`dsh`) and arbitrary external CLI agents (`cmd`).
2. Avoid redundant LLM calls by running the `full` baseline **once**, then pairing each `without-<slug>` experiment directory against a copied baseline snapshot from `full` so existing Web UI comparison pages work without UI changes.
3. Explicitly distinguish `runner_enforced` ablations from `env_signal` ablations so users never mistake an ignored environment variable for a real ablation effect.
4. Keep zero new third-party dependencies, preserve `examples/live_harness/tasks.py` byte-for-byte (legacy `grader_code_sha256`), and preserve all existing experiment JSON schemas and 162 passing tests.

## Non-Goals (YAGNI)

- No 2^k factorial combinatorial ablation matrix.
- No hardcoded launchers for `agy`, Claude Code, or Codex CLI.
- No new Web UI ablation tab (each `without-<slug>` directory opens directly in the existing Compare view).
- No `shell=True` execution in `runner_cmd`.

## Components

### 1. `src/trace_attribution/ablation.py` (new, stdlib-only)

Supported ablation spec syntax:
- `mcp` — disable the suite MCP server.
  - `dsh`: omits `@deepseek-ai/dsh-mcp-client` from `cordis.patch.yml` (`enforcement = "runner_enforced"`).
  - `cmd`: sets `TRACE_ATTR_DISABLE_MCP=1` and `TRACE_ATTR_MCP_ENABLED=0` (`enforcement = "env_signal"`).
- `section:<name>` — strip `<!-- ablate:<name> -->...<!-- /ablate:<name> -->` blocks from `persona_prefix` (and `task.description` if present).
  - Both `dsh` and `cmd`: `enforcement = "runner_enforced"`.
  - Fails fast (`AblationError`) if `<name>` is missing from both prompt and task text or has unbalanced/unclosed tags.
  - On `full` baseline runs, `strip_all_ablation_markers(text)` removes comment markers themselves while keeping enclosed content intact.
- `tool:<name>` — add `<name>` to `TRACE_ATTR_DISABLE_TOOLS` (comma-separated).
  - Both `dsh` (forwarded into MCP server env) and `cmd` (forwarded into process env): `enforcement = "env_signal"`.
- `env:<KEY>=<VAL>` (or `env:<KEY>` to unset/empty) and `flag:<name>` (resolved via suite `ABLATION_COMPONENTS`).
  - `dsh`: forwarded into MCP server env (if mounted) and/or DSH process env (wait: keep `build_dsh_env` safe — do NOT allow overriding credential/PATH/control vars; reject reserved/dangerous env keys like `PATH`, `LD_PRELOAD`, `PYTHON*`, `OPENROUTER_API_KEY`, `DSH_HOME`, `TRACE_ATTR_*` from `env:` overrides!).
  - `cmd`: injected into subprocess env (`enforcement = "env_signal"` unless suite marks otherwise).
- `dsh_row:<id>` — append `<id>` to disabled Cordis rows in `cordis.patch.yml`.
  - `dsh`: `enforcement = "runner_enforced"`.
  - `cmd`: **fail fast** (`AblationError`) instead of silently running a no-op ablation.

Exports:
- `AblationError(ValueError)`
- `AblationSpec` dataclass (`raw`, `kind`, `target`, `value`, `slug`, `description`)
- `parse_ablation_spec(raw, *, components=None) -> AblationSpec`
- `strip_ablation_section(text, name) -> tuple[str, int]`
- `strip_all_ablation_markers(text) -> str`
- `resolve_ablation_plan(specs, *, runner, persona_prefix, task_texts, base_mcp, base_disabled_rows, enabled_rows=()) -> ResolvedAblation`
  - Returns effective `persona_prefix`, `task_texts`, `mcp_server`, `disabled_rows`, `extra_env`, `disable_tools`, `disable_mcp`, and `metadata` dict (including per-spec `enforcement`).
- `build_ablation_summary(full_dir, ablated_entries, *, write=True) -> dict`
  - Reads `assemble_experiment(..., write=False)` from each directory, computes per-ablation `delta_pass_pow_k`, `delta_pass_rate`, baseline/candidate `wilson_ci_95`, `sample_size_warning`, mean event/token deltas, first `first_behavioral_divergence` summary, `diagnostics_summary`, and `enforcement` list.
  - Writes `<output-dir>/ablation-summary.json` atomically when `write=True`.
- `format_ablation_table(summary) -> str` — compact human-readable terminal table.

### 2. `src/trace_attribution/task_suite.py`

Add optional suite attributes (backward compatible when omitted):
- `DSH_ENABLE_ROWS`: optional iterable of row IDs to remove from `_DISABLED_DSH_ROWS` for suites that want non-MCP DSH built-in tools (e.g. `tool-fs`, `tool-pwsh`).
- `ABLATION_COMPONENTS`: optional mapping of name -> `dict` describing reusable ablation flags/sections/env/tools/dsh_rows.

Helper functions:
- `resolve_dsh_enable_rows(suite) -> tuple[str, ...]`
- `resolve_ablation_components(suite) -> dict[str, dict[str, Any]]`

### 3. `src/trace_attribution/runner_cmd.py` (new, stdlib-only)

Executes one trial via an external CLI command without `shell=True`:
- Parses `--cmd-template` via `shlex.split(template, posix=(os.name != "nt"))` (handles Windows paths cleanly with fallback note) and substitutes placeholders **per element** (not shell interpolation):
  - `{prompt_file}`, `{task_file}`, `{workspace}`, `{state_path}`, `{audit_path}`, `{ablate}`, `{task_id}`, `{version}`, `{trial_index}`, `{trace_id}`
- Rejects empty command template or placeholder syntax leaving unresolved escapes.
- Creates isolated temp sandbox: `workspace/`, `sandbox_state.json`, `tool_audit.jsonl`, `prompt.txt`, `task.txt`.
- Injects env vars:
  - `TRACE_ATTR_TASK_ID`, `TRACE_ATTR_VERSION`, `TRACE_ATTR_AGENT_VERSION`, `TRACE_ATTR_TRIAL_INDEX`, `TRACE_ATTR_TRACE_ID`
  - `TRACE_ATTR_STATE_PATH`, `TRACE_ATTR_AUDIT_PATH`, `TRACE_ATTR_PROMPT_FILE`, `TRACE_ATTR_TASK_FILE`, `TRACE_ATTR_WORKSPACE_DIR`
  - `TRACE_ATTR_ABLATE` (comma-separated raw specs), `TRACE_ATTR_DISABLE_MCP` (`"1"` or `"0"`), `TRACE_ATTR_MCP_ENABLED` (`"1"` or `"0"`), `TRACE_ATTR_DISABLE_TOOLS` (comma-separated tool names)
  - Plus any safe `extra_env` from `env:` / `flag:` ablations.
- Passes `task.description` (after ablation marker handling) on stdin unless skipped? Always passes on stdin (`input=task_text`) cleanly for CLIs that read stdin; CLIs reading `{task_file}` can ignore stdin.
- Enforces finite `timeout_seconds` with process-tree cleanup (`_kill_process_tree`).
- Parses stdout:
  - Tries `load_agent_trace` via temp file (if stdout looks like JSON/JSONL with non-empty lines) to extract normalized `events`, `session_id`, `final_response`, and `adapter_meta`.
  - If stdout is plain text or unparseable JSON, records `adapter_format = "plain_text"`, keeps redacted raw stdout lines in `raw/<trace_id>.jsonl`, and emits a single honest `agent.message` event (plus `runtime.error` if non-zero/timeout) without fabricating tool calls.
- Loads `final_state` from `sandbox_state.json` and `tool_audit` from `tool_audit.jsonl` (if present), grades with the exact same `task.grader(final_state, tool_audit, final_response)`, and persists `runs/<trace_id>.json`, `raw/<trace_id>.jsonl`, `evidence/<trace_id>.json` atomically.

### 4. `src/trace_attribution/live_runner.py`

- `build_cordis_patch_yaml(...)`: accept optional `disabled_rows`, `extra_mcp_env`, `disable_tools`. Keep defaults identical to existing behavior.
- `build_dsh_env(...)`: accept optional `extra_env` (only non-reserved safe keys).
- `run_single_trial(...)`: accept optional `runner="dsh"`, `cmd_template=None`, `ablation_specs=()`, `enable_dsh_rows=()`, `override_version_key`, `override_agent_version`, `override_trace_id`. Applies `resolve_ablation_plan(...)` before executing (and strips markers even on `full`!). Persists `metadata.ablation` and `metadata.runner`.
- CLI flags added to `live_runner`:
  - `--runner {dsh,cmd}` (default `dsh`)
  - `--cmd-template` (required when `--runner cmd`)
  - `--ablate` (repeatable or comma-separated)
  - `--enable-dsh-rows` (comma-separated)
  - Validation fails fast on `dsh_row:<id>` with `--runner cmd`, or missing `--cmd-template` with `--runner cmd`, or reserved env keys in `env:`.

### 5. `src/trace_attribution/cli.py` — `ablate` subcommand

```text
trace-attribution ablate \
  --output-dir <dir> \
  --tasks-file <suite.py> \
  --ablate mcp \
  --ablate section:unit_rules \
  [--ablate tool:search_refund_history] \
  [--ablate env:ENABLE_MEMORY=0] \
  [--ablate dsh_row:tool-fs] \
  [--runner dsh|cmd --cmd-template "..."] \
  [--version baseline|candidate] \
  [--trials N] [--tasks t1,t2] [--model ...] [--max-tokens ...] [--timeout-seconds ...] \
  [--enable-dsh-rows ...] [--keep-sandbox] [--json]
```

Execution flow:
1. Validate all `--ablate` specs up front against the suite (including checking `section:<name>` tags exist in selected tasks/prompt!) and runner BEFORE making any LLM calls.
2. Run `<output-dir>/full` once (only the chosen `--version`, default `candidate`, saved as `version_key="baseline"` or mapped cleanly so pairing is unambiguous).
   - Specifically: run `<output-dir>/full` with `ablation_specs=()` (markers stripped) using `agent_version = f"{base_agent_version}+full"`.
3. For each ablation spec `s`:
   - Create `<output-dir>/without-<slug>/` with `experiment.meta.json` (`baseline_version = f"{base_agent_version}+full"`, `candidate_version = f"{base_agent_version}+no-{slug}"`, `config.ablation = ...`).
   - Copy `full`'s `runs/`, `raw/`, `evidence/` entries as the `baseline` side (remapping `agent_version` inside the copied run JSON? Even simpler: keep `full`'s `agent_version` unchanged so digests/provenance stay exact, and copy each run/raw/evidence file cleanly while adjusting `manifest.json` `baseline` -> `candidate` ablation diff!).
   - Execute only the ablated `candidate` trials (`tasks * trials`).
4. Call `build_ablation_summary(...)`, write `<output-dir>/ablation-summary.json`, and print either JSON (`--json`) or formatted table + summary path.

## Testing Strategy

1. `tests/test_ablation.py`:
   - Unit tests for `parse_ablation_spec` (all 5 kinds + `flag:` lookup + invalid syntax + reserved env var rejection + `dsh_row` rejected on `cmd`).
   - `strip_ablation_section` & `strip_all_ablation_markers` (normal, multiple occurrences, missing tag error, unbalanced tag error, nested/duplicate tag error).
   - `resolve_ablation_plan` checking `runner_enforced` vs `env_signal` classification, `DSH_ENABLE_ROWS` interplay with `dsh_row:` ablation, and `build_cordis_patch_yaml` with MCP omitted / `tool:` env / disabled row / `DSH_ENABLE_ROWS`.
   - `runner_cmd` integration tests using a fake Python CLI script via `--runner cmd --cmd-template`:
     - JSONL stdout parsed through `agent_adapter` + `sandbox_state.json` + `tool_audit.jsonl` grading + `TRACE_ATTR_DISABLE_MCP` / `TRACE_ATTR_DISABLE_TOOLS` / `TRACE_ATTR_ABLATE` / `extra_env` verification.
     - Plain text stdout honesty fallback (no fabricated tool calls, `adapter_format == "plain_text"`).
     - Timeout termination & non-zero exit handling.
     - `ablate` end-to-end orchestration verifying `full` runs **only once** across 2 ablations, `without-<slug>` directories load cleanly via `assemble_experiment(...)`, `ablation-summary.json` matches expected `delta_pass_pow_k`, `wilson_ci_95`, `enforcement`, and `first_behavioral_divergence`.
   - Regression: existing `python -m unittest discover -s tests -q` stays green.

## Risks & Mitigations

- **Windows `shlex.split` backslash mangling**: use `posix=False` on Windows and strip matching outer quotes around each token before placeholder substitution.
- **Silent no-op ablations**: `section:` fails if tag absent/unbalanced; `dsh_row:` fails on `cmd`; `env_signal` ablations carry explicit `enforcement: "env_signal"` label in both metadata and summary table.
- **Secret leakage**: `extra_env` rejects reserved/credential keys (`OPENROUTER_API_KEY`, etc.), and all persisted JSON/JSONL goes through `redact_text`/`redact_value`.
- **Historical hash preservation**: `examples/live_harness/tasks.py` is never modified.
