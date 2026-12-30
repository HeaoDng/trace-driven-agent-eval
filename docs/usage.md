# 使用指南

本文命令均从仓库根目录执行，并假定已经完成 `python -m pip install -e .`。CLI 同时支持 `trace-attribution` 和 `python -m trace_attribution.cli`。

## 离线样例与 Trace 比较

```bash
trace-attribution demo
trace-attribution demo --output-dir out/demo-evalset --json
```

`demo` 从 `examples/fixtures/` 加载合成案例，串联比较、归因、回归检查和一次样例晋升。默认使用临时目录保存评测集。

```bash
trace-attribution compare --baseline examples/fixtures/refund_baseline_trace.json --candidate examples/fixtures/refund_candidate_trace.json --manifest examples/fixtures/refund_change_manifest.json --baseline-runs examples/fixtures/refund_baseline_runs.jsonl --candidate-runs examples/fixtures/refund_candidate_runs.jsonl --json
```

`compare` 的两条 Trace 为必填项。`--manifest` 提供版本改动清单，`--baseline-runs` 与 `--candidate-runs` 提供多任务、多轮判分结果。`--context-window` 控制首次分叉附近保留的事件数量，默认值为 2。`--semantic-keys` 可传入逗号分隔的业务键名（如 `ticket_id,pr_number`），避免这些字段的值在归一化时被当作随机 UUID 或会话标识替换（默认内置通用键为 `idempotency_key`、`task_id`、`case_id`）；`promote` 子命令同样支持 `--semantic-keys`。

`compare` 输出同时包含跳过锚点事件（含 `<system-reminder>` 消息）后的 `first_behavioral_divergence`、循环/突增检测（`spike_alerts`）和轨迹不变量检查（`invariants`）。传入 `--invariants <json>` 可附加自定义规则；传入 `--fail-on-invariants` 后，任一不变量、循环或突增检查失败都会返回退出码 `1`。`assemble` 同样支持 `--invariants` 和 `--fail-on-invariants`。

独立检查运行结果可以使用以下命令。

```bash
trace-attribution check-regression --baseline-runs examples/fixtures/refund_baseline_runs.jsonl --candidate-runs examples/fixtures/refund_candidate_runs.jsonl --fail-on-any-regression --json
```

通过 `--evalset-dir` 或 `--promoted-tasks` 指定已晋升回归任务后，这些任务的失败会阻断门禁。`--fail-on-any-regression` 将一般任务退化也作为阻断条件。

## 导入 Coding Agent Trace（Codex CLI / Claude Code）

`import-agent` 将常见 Coding Agent 的本地事件文件转换为标准化 `Trace` JSON，输出可直接用于 `compare`、归因或放入实验目录 `runs/` 供 `assemble` 与 Web 展示复用。

### Codex CLI JSON / JSONL

```bash
codex exec --json "检查退款幂等逻辑并运行单元测试" > codex-run.jsonl
trace-attribution import-agent --source codex --input codex-run.jsonl --task-id refund-idem-check --agent-version codex@v1 --output out/codex-trace.json --json
```

输入兼容三种形式：UTF-8 JSONL 事件流（含可选 BOM）、单个 JSON 对象（单事件或 `{"events": [...]}` 包装对象）、JSON 数组。转换时提取 `user.message`、`assistant.message`、`command.execution`、`file.change`、`tool.call`、`tool.result`、`agent.error` 以及 `session`/`turn`/`step` 生命周期事件；私有推理字段会被剥离，密钥和常见个人信息会脱敏；未识别的事件保留为 `agent.*`，不会丢弃。

未传 `--agent-version` 时，Codex 优先从记录中的 `agent_version`/`cli_version`/`codex_version`/`version`/`release` 提取，缺失时默认为 `codex@unknown`。

### Claude Code / Langfuse 导出

```bash
trace-attribution import-agent --source langfuse --input examples/fixtures/langfuse_ui_trace_export.json --task-id refund-timeout-recovery --agent-version claude-code@imported --output out/claude-trace.json --json
```

`--source langfuse` 和自动识别到的 Langfuse 输入直接复用 `import-langfuse` 的解析、版本推导、分页检查、脱敏和 `passed=null` 语义，现有 `import-langfuse` 子命令行为保持不变。

### 常用参数

| 参数 | 说明 |
| --- | --- |
| `--source` | `codex`、`langfuse` 或 `auto`，默认 `auto` |
| `--input` | 必填，本地输入文件路径 |
| `--output` | 可选，输出标准化 Trace JSON；省略时输出到 stdout |
| `--task-id` | 必填，写入 `Trace.task_id` |
| `--agent-version` | 可选，覆盖 `Trace.agent_version` |
| `--trial-index` | 可选，写入 `Trace.trial_index`，默认 `0` |
| `--passed` / `--failed` | 可选且互斥，未指定时保留 `passed=null` |
| `--json` | 与 `--output` 配合时输出 JSON 格式的导入摘要 |

默认不从模型回复、Shell `exit_code` 或 `turn.completed` 推断 `Trace.passed`。如需纳入实验汇总和 Web 页面，可将成对导入的 Trace 放入实验目录 `runs/`，并配套 `experiment.meta.json` 和 `manifest.json` 后运行 `trace-attribution assemble`。

## 导入 Langfuse 本地导出

```bash
trace-attribution import-langfuse --input examples/fixtures/langfuse_ui_trace_export.json --task-id refund-timeout-recovery --agent-version refund-ops@imported --output out/imported-trace.json --json
```

支持包含 Trace 与 observations 的 UI 导出，以及完整的单 Trace Observations API v2 页面。多页结果需要先合并，输入仍有未完成分页信息时会被拒绝。

导入默认将 `passed` 保留为 `null`。已有外部判分结论时，可以显式传入 `--passed` 或 `--failed`。数据导入后得到单条标准化 Trace，Web 实验展示还需要实验元数据、改动清单及对应运行矩阵。

## 真实模型实验

### 准备运行环境

安装 DeepSeek Harness，并确保其无头 CLI 可启动。已执行的实验使用 `0.2.2-rc.5`。

| 环境变量 | 用途 |
| --- | --- |
| `OPENROUTER_API_KEY` | OpenRouter 模型调用凭证 |
| `DSH_EXE` | 可选，Harness 可执行文件路径 |
| `DSH_ENTRY` | 可选，Harness JavaScript 入口路径 |
| `DSH_CMD` | 可选，覆盖 Harness 启动命令 |

运行器为每次调用创建独立工作目录与 `DSH_HOME`，按任务套件中的可选 `MCP_SERVER` 配置挂载 stdio MCP 服务（不配置则按无工具任务运行）。默认套件 [suite.py](../examples/live_harness/suite.py) 封装仓库中的退款示例 [tasks.py](../examples/live_harness/tasks.py) 与本地受控退款 MCP 服务。

```powershell
$env:OPENROUTER_API_KEY = "<your-openrouter-api-key>"
$env:DSH_EXE = "<path-to-dsh-executable>"
python -m trace_attribution.live_runner --output-dir out/live/my-refund-exp --tasks refund-timeout-recovery,partial-refund-cap,evidence-reconciliation-report --versions baseline,candidate --trials 2 --model nvidia/nemotron-3.5-super-vl:free --max-tokens 4096 --timeout-seconds 180
```

接入其他业务套件时，通过 `--tasks-file` 指定自定义 Python 模块路径（接口约定见 [架构与数据约定](architecture.md#自定义任务套件约定)）：

```powershell
python -m trace_attribution.live_runner --tasks-file path\to\my_suite.py --output-dir out/live/my-custom-exp --trials 2 --model nvidia/nemotron-3.5-super-vl:free
```

`--tasks` 接受逗号分隔的任务 ID。仅检查运行器与 MCP overlay 配置可以执行以下命令（同样支持 `--tasks-file`）。

```bash
python -m trace_attribution.live_runner --output-dir out/live/config-check --dry-run-config
```

### 外部命令 Runner 与留一法消融

`live_runner` 与 `ablate` 支持 `--runner dsh`（默认）和 `--runner cmd`（外部命令行 Agent，经 `shlex.split` 解析且不使用 `shell=True`）。使用 `--runner cmd` 时，通过 `--cmd-template` 指定命令，可按参数使用 `{prompt_file}`、`{task_file}`、`{workspace}`、`{state_path}`、`{audit_path}`、`{ablate}`、`{task_id}`、`{version}`、`{trial_index}`、`{trace_id}` 占位符，并注入 `TRACE_ATTR_TASK_ID`、`TRACE_ATTR_STATE_PATH`、`TRACE_ATTR_AUDIT_PATH`、`TRACE_ATTR_PROMPT_FILE`、`TRACE_ATTR_TASK_FILE`、`TRACE_ATTR_WORKSPACE_DIR`、`TRACE_ATTR_ABLATE`、`TRACE_ATTR_DISABLE_MCP`、`TRACE_ATTR_MCP_ENABLED`、`TRACE_ATTR_DISABLE_TOOLS` 等环境变量。stdout 会交给 `agent_adapter` 解析；若为普通文本，按 `adapter_format="plain_text"` 脱敏保存，不伪造工具调用事件。

`ablate` 子命令先全量校验所有消融参数与标记，仅运行 1 次 `full` 基线（保存至 `<output-dir>/full`），再将其 `runs/`、`raw/`、`evidence/` 复制作为每个 `<output-dir>/without-<slug>` 目录的 `baseline` 对照侧，仅执行消融后的 `candidate` 轮次，最后写出 `<output-dir>/ablation-summary.json` 并打印对比表（含 Wilson 95% CI、`delta_pass_rate`、`delta_pass_pow_k_rate`、平均事件数/用量、告警数与 `first_behavioral_divergence`）。

支持 5 类消融（可重复传 `--ablate` 或用逗号分隔）：

| 写法 | 含义 | 约束说明 |
| --- | --- | --- |
| `mcp` | 禁用 MCP 服务 | DSH 为 `runner_enforced`；`cmd` 下发 `TRACE_ATTR_DISABLE_MCP=1`（`env_signal`） |
| `section:<name>` | 剥离 `<!-- ablate:<name> -->...<!-- /ablate:<name> -->` 段落 | DSH 与 `cmd` 均为 `runner_enforced`；缺失或标记未闭合直接报错；`full` 运行会去掉注释标记本身 |
| `tool:<name>` | 禁用单个工具 | 透传 `TRACE_ATTR_DISABLE_TOOLS=<name>`（`env_signal`） |
| `env:<KEY>[=<VAL>]` / `flag:<name>` | 安全环境变量覆盖或引用套件 `ABLATION_COMPONENTS` | 禁止覆盖 `PATH`、`OPENROUTER_API_KEY`、`PYTHON*`、`TRACE_ATTR_*` 等保留键（`env_signal`） |
| `dsh_row:<id>` | 禁用 DSH Cordis 配置行（如 `tool-fs`） | 仅支持 `--runner dsh`（`runner_enforced`）；`--runner cmd` 直接报错退出 |

```powershell
# DSH 消融示例
python -m trace_attribution.cli ablate `
  --output-dir out\ablation\dsh-exp `
  --tasks-file examples\live_harness\suite.py `
  --ablate mcp --ablate section:unit_rules --ablate dsh_row:tool-fs `
  --enable-dsh-rows tool-fs --trials 3

# 外部命令行 Agent 消融示例
python -m trace_attribution.cli ablate `
  --output-dir out\ablation\cmd-exp `
  --tasks-file path\to\suite.py `
  --runner cmd --cmd-template 'python path\to\wrapper.py --prompt "{prompt_file}"' `
  --ablate section:unit_rules --ablate mcp --ablate env:ENABLE_MEMORY=0 --trials 3
```

`live_runner` 本身也支持 `--runner`、`--cmd-template`、`--ablate` 和 `--enable-dsh-rows`；`--dry-run-config` 仅适用于 `--runner dsh`。

### 参数默认值

| 参数 | 默认值 |
| --- | --- |
| `--model` | `nvidia/nemotron-3.5-super-vl:free` |
| `--versions` | `baseline,candidate` |
| `--trials` | `3` |
| `--max-tokens` | `4096` |
| `--timeout-seconds` | `180` |

当前 Harness 适配链路使用服务商默认采样设置，元数据保留 `temperature=null`、`seed=null` 和 `provider_default=true`。

### 续跑与增加轮次

```bash
python -m trace_attribution.live_runner --output-dir out/live/my-refund-exp --trials 3 --resume
```

续跑会继承省略的原实验参数，并校验版本、任务与运行配置；如果 `experiment.meta.json` 的 `config` 记录了 `suite_name`、`suite_sha256`、`mcp_server_name` 或 `semantic_value_keys`，也会一并校验一致性（缺失这些字段的历史实验仍可兼容续跑）。已记录的成功、失败和基础设施错误槽位全部保留，仅补齐缺失或新增轮次。已完整的实验执行续跑时可以零模型调用结束。

### 输出目录

```text
out/live/my-refund-exp/
  experiment.meta.json      实验配置、任务、来源和进度
  manifest.json             baseline 与 candidate 改动清单
  raw/<trace-id>.jsonl       脱敏后的会话事件
  runs/<trace-id>.json       标准化 Trace 与判分
  evidence/<trace-id>.json   独立最终状态与工具审计证据
  grading-revisions.jsonl   执行写入式重判后生成的修订日志
  experiment.json           assemble --write 生成的汇总
```

原始会话记录在落盘前会剔除私有推理相关字段，并执行凭证和常见个人信息脱敏。独立证据包含最终业务状态、工具审计及来源摘要。

## 汇总与门禁

```bash
trace-attribution assemble --experiment-dir out/live/my-refund-exp --write --strict --json
```

`assemble` 从实验元数据、Trace 与改动清单生成汇总，并自动读取 `experiment.meta.json` 中的 `config.semantic_value_keys` 传给 `diff_traces`。默认只读，`--write` 将汇总写入 `experiment.json`。`--strict` 在门禁失败时返回退出码 1。

实验级门禁会检查配置中的任务、版本和轮次是否齐全。缺失、重复、越界运行、未知判分、未完成状态或基础设施错误均会阻断完整性检查。

## 离线重判

```bash
python -m trace_attribution.regrade --experiment-dir out/live/my-refund-exp --json
python -m trace_attribution.regrade --experiment-dir out/live/my-refund-exp --write --json
python -m trace_attribution.regrade --experiment-dir out/live/my-custom-exp --tasks-file path/to/my_suite.py --json
```

重判通过保存的证据调用对应任务套件中的确定性判分器，模型调用与网络访问均为零。默认输出 dry-run 差异，`--write` 更新当前判分、追加 `metadata.grading_history` 与修订日志，并在 `config` 中已记录 `suite_name`/`suite_sha256` 时同步更新。

标准路径依赖独立 `evidence/<trace-id>.json` 文件（`independent_runtime_audit`）。缺少独立证据时默认返回 `ungradable`；只有传入套件显式提供历史兼容函数 `reconstruct_evidence_from_trace`（如默认退款套件）时，才尝试从初始快照和工具事件重建，来源标记为 `reconstructed_from_trace_events`。基础设施错误继续保留失败状态。

重判与运行器使用共享实验锁。写入过程采用临时文件、逐文件原子替换与可恢复失败回滚，多文件断电一致性仍需要额外存储机制支持。

## Challenge 样本晋升

```bash
trace-attribution promote --baseline examples/fixtures/refund_baseline_trace.json --candidate examples/fixtures/refund_candidate_trace.json --manifest examples/fixtures/refund_change_manifest.json --baseline-runs examples/fixtures/refund_baseline_runs.jsonl --candidate-runs examples/fixtures/refund_candidate_runs.jsonl --challenge-case examples/fixtures/refund_challenge_case.json --evalset-dir out/evalset --json
```

真实实验可以在汇总时执行晋升检查。

```bash
trace-attribution assemble --experiment-dir out/live/my-refund-exp --promote --evalset-dir out/evalset --strict --json
```

晋升要求 baseline 存在失败、candidate 所有轮次通过、规则归因满足类别及阈值约束，并通过回归门禁。实验级晋升还要求完整运行组合。`--threshold` 默认值为 `0.7`。追加记录保留版本、证据、脱敏输入与摘要信息，可通过样本摘要、`revision_digest` 和整数 `parent_revision` 校验完整性。

## 本地 Web

```bash
trace-attribution serve --data-dir out --host 127.0.0.1 --port 8765
```

打开 [本地页面](http://127.0.0.1:8765/)。服务仅允许绑定 loopback 地址；除只读浏览与文件下载外，仅放行同源 loopback POST 用于本地 Codex 导入（`POST /api/traces/import/codex`）与错误分析标注（`POST /api/annotations`、`POST /api/annotations/delete`）。页面会读取指定目录下包含 `experiment.meta.json` 的实验子目录，也会发现包含 `events` 数组的标准化 Trace JSON。

可通过 URL hash 定位到一次运行或视图：

```text
http://127.0.0.1:8765/#exp=my-refund-exp&task=refund-timeout-recovery&trial=0
http://127.0.0.1:8765/#view=errors
```

界面包含四个工作区：
- **实验对比**：展示配对 Trace、首次分叉与 `first_behavioral_divergence`、`Wilson 95% CI` 与小样本提示、`diagnostics_summary`、不变量/突增检查、断言、最终状态、评分历史、Langfuse 链接以及当前试验的 Open Coding 标注表单。
- **Trace Explorer**：查看独立 Trace JSON，支持点选事件后点击「设为首错事件」并展开折叠的 Open Coding 标注面板。
- **导入 Codex**：通过 loopback POST 上传并脱敏保存本地 Codex JSON/JSONL 文件。
- **错误分析（`#view=errors`）**：聚合 `<data-dir>/annotations.jsonl` 中的实验运行与独立 Trace 标注，提供 KPI 汇总、Axial Coding 失败分类分布条、来源/类别/关键词/未修复筛选、状态切换、跳回原实验/Trace、删除及 `GET /api/annotations/export` JSONL 导出。

### 单条 Trace 页面

导入后的 Codex 或 Claude Code Trace 可以单独查看。启动服务时把 `--data-dir` 指向包含 Trace 文件的目录，页面左侧的“独立 Trace”列表会自动发现它们。

```text
http://127.0.0.1:8765/#trace=codex-historical-session.trace.json
```

单条页面展示 Trace 元数据、事件时间线、输入输出、工具结果、错误、Usage 和经过脱敏的完整 payload。嵌套目录中的 Trace 使用相同的 hash 方式，例如 `#trace=live/runs/example.json`。

## Langfuse 上传与回读

```powershell
$env:LANGFUSE_BASE_URL = "https://us.cloud.langfuse.com"
$env:LANGFUSE_PUBLIC_KEY = "<your-langfuse-public-key>"
$env:LANGFUSE_SECRET_KEY = "<your-langfuse-secret-key>"
trace-attribution upload-langfuse --experiment-dir out/live/my-refund-exp --verify --export-dir out/langfuse-roundtrip --json
```

同步流程从本地已落盘 Trace 生成 OTLP/HTTP JSON observations，并单独提交带判分器版本信息的 scores。`--verify` 回读核对远端结果，`--export-dir` 保存回读文件。

重复同步会先查询远端，匹配的 observation 和 score 可直接复用。提交结果不确定时进入只读核对流程，后续处理依据回读结果决定。该逻辑的全局 exactly-once 语义仍受远端接口与持久化边界约束。

## 常用退出码

| 操作 | 退出码 |
| --- | --- |
| `compare` 完成比较 | `0`（传入 `--fail-on-invariants` 且检查失败时为 `1`） |
| `check-regression` 门禁通过 / 失败 | `0` / `1` |
| `assemble --strict` 门禁通过 / 失败 | `0` / `1` |
| `ablate` 完成 / 参数或执行失败 | `0` / `1` |
| `promote` 晋升被阻断或评测集完整性检查失败 | `2` |
| CLI 参数解析失败 | `2` |

各子命令完整参数可通过 `--help` 查看。真实实验中出现业务失败时，应结合已保存的断言和门禁判断结果。
