# 架构与数据约定

## 处理流程

```mermaid
flowchart TD
    A[DeepSeek Harness 会话事件] --> C[标准化 Trace]
    B[Langfuse 本地 JSON] --> C
    C --> D[字段归一化与事件对齐]
    D --> E[首次分叉及上下文]
    F[ChangeManifest] --> G[规则信号与匹配评分]
    E --> G
    C --> H[确定性任务断言]
    H --> I[多轮指标与跨任务门禁]
    G --> J[晋升资格检查]
    I --> J
    J --> K[脱敏与摘要校验追加]
    C --> L[实验汇总 / Web]
    G --> L
    I --> L
```

## 模块职责

| 模块 | 职责 |
| --- | --- |
| `schema.py` | Trace、Event、改动清单、运行结果及分析输出的数据结构 |
| `io.py` | JSON / JSONL 读写、BOM 兼容、凭证和常见个人信息脱敏 |
| `langfuse_adapter.py` | 将本地 Langfuse 导出转换为统一 Trace |
| `agent_adapter.py` | 将 Codex CLI JSON/JSONL 转换为统一 Trace，并复用 `langfuse_adapter.py` 处理 Langfuse 导出 |
| `diff_engine.py` | 归一化（支持 `extra_semantic_keys`）、事件对齐、父子关系比较、`first_divergence` 与跳过锚点后的 `first_behavioral_divergence` |
| `invariants.py` | 轨迹不变量检查、重复循环检测及步数/用量突增告警 |
| `attributor.py` | 类别信号、改动清单匹配、排序及证据输出 |
| `metrics.py` | 多轮结果汇总、Wilson 95% 置信区间（`wilson_ci_95`）、小样本提示（`sample_size_warning`）、任务比较、回归门禁 |
| `evalset_manager.py` | 晋升条件、记录摘要、追加式评测集与完整性检查 |
| `task_suite.py` | 通用任务套件加载、契约校验、`McpServerConfig`、`DSH_ENABLE_ROWS`、`ABLATION_COMPONENTS`、通用终态摘要与元数据提取 |
| `ablation.py` | 5 类留一法消融解析、标记校验与剥离、`runner_enforced` / `env_signal` 分类、`ablation-summary.json` 与终端对比表 |
| `runner_cmd.py` | 无 `shell=True` 的外部 CLI runner，经 `TRACE_ATTR_*` 环境变量交互并复用 `agent_adapter.py` 解析 stdout |
| `live_runner.py` | 统一运行 DSH 与外部 `cmd` runner、隔离沙箱、挂载可选 MCP 或内置行、执行 `run_ablation_experiment` 并保存独立证据 |
| `annotations.py` | 追加式脱敏错误分析标注存储（`<data-dir>/annotations.jsonl`，支持 `experiment_run` 与 `standalone_trace`） |
| `regrade.py` | 基于独立证据的离线重判、评分历史及修订写入 |
| `experiments.py` | 实验目录装配、完整性检查、`diagnostics_summary` 与展示数据 |
| `langfuse_live.py` | OTLP 映射、scores 同步、回读及提交状态处理 |
| `web_server.py` / `web/` | loopback HTTP 服务（静态浏览、Codex 导入与标注 API）与前端工作台 |
| `cli.py` | 命令行入口（含 `ablate`） |

## 数据模型

### Event 与 Trace

`Event` 的关键字段包括 `seq`、`event_id`、`parent_event_id`、`type`、`source`、`payload`、`outcome`、`usage` 和 `timestamp`。

`Trace` 将同一次任务运行的事件与最终结果关联。

```json
{
  "task_id": "refund-timeout-recovery",
  "agent_version": "refund-ops@v1.1.0",
  "trace_id": "example-candidate-t0",
  "trial_index": 0,
  "passed": false,
  "environment_config": {},
  "events": [],
  "final_state": {},
  "metadata": {}
}
```

`passed=null` 表示缺少明确判分。实际实验的 `metadata` 还包括判分器版本、断言、证据来源、历史评分及可用的同步状态。

### ChangeManifest

改动清单通过 `baseline_version`、`candidate_version` 和 `items` 描述一次升级。每个条目包含 `category`、`target`、`summary`、`before`、`after`。

```json
{
  "baseline_version": "agent@v1",
  "candidate_version": "agent@v2",
  "items": [
    {
      "category": "prompt",
      "target": "refund_policy",
      "summary": "补充超时后的账务核对要求",
      "before": "提交退款后直接回复",
      "after": "先核对退款记录与账务状态，再决定后续操作"
    }
  ]
}
```

该示例说明字段格式。完整合成清单位于 [refund_change_manifest.json](../examples/fixtures/refund_change_manifest.json)，真实任务的清单由任务套件提供。

## 自定义任务套件约定

`src/trace_attribution/` 不绑定具体业务领域。运行器与离线重判通过 [task_suite.py](../src/trace_attribution/task_suite.py) 加载 Python 套件模块（`--tasks-file`），未传时默认加载 [examples/live_harness/suite.py](../examples/live_harness/suite.py)。

### 必填导出（运行器模式）

- `BASELINE_VERSION`、`CANDIDATE_VERSION`：两个不同的非空字符串。
- `PROMPT_VERSIONS`、`AGENT_VERSIONS`：包含 `"baseline"` 与 `"candidate"` 键的字典，且 `AGENT_VERSIONS` 与上述版本常量一致。
- `build_change_manifest(harness_version)`：返回符合 `ChangeManifest` 结构的字典。
- `TASKS`：非空任务序列，每个任务提供 `id`、`title`、`description`、`split`、`load_snapshot()`、`grader(final_state, tool_audit, final_response)`。
- `TASKS_BY_ID`：与 `TASKS` 严格一致的 `{task.id: task}` 映射。

仅用于离线重判（`regrade.py --tasks-file`）时，只需要导出 `TASKS_BY_ID`（每项含 `id`、`load_snapshot()`、`grader`）。

### 可选导出（缺省时走通用默认值）

| 导出 | 默认行为 |
| --- | --- |
| `MCP_SERVER`（`McpServerConfig`、`dict` 或 `None`） | `None`，不挂载 MCP 服务，按无工具任务运行 |
| `DEFAULT_TITLE` | 使用通用默认标题 |
| `GRADER_VERSION` / `GRADER_REVISION` / `GRADER_SOURCE` | 默认 `"unknown"` / 文件名 |
| `grader_code_sha256()` | 自动计算套件文件 LF 归一化 SHA-256 |
| `summarize_final_state(state)` | 使用 `default_summarize_final_state`，保留 `snapshot_id`、标量顶层字段与 `collection_counts` |
| `SEMANTIC_VALUE_KEYS` | 空元组；声明后在 `diff_engine` 归一化时保留原值，避免被 UUID/会话正则替换 |
| `DSH_ENABLE_ROWS` | 空元组；声明后在 DSH 模式下从默认禁用列表中移除对应 Cordis 行（如 `tool-fs`、`tool-pwsh`） |
| `ABLATION_COMPONENTS` | 空字典；声明可复用的命名消融项（`kind`、`target`、`value`、`description`），供 `--ablate flag:<name>` 调用 |

示例退款套件通过 [examples/live_harness/suite.py](../examples/live_harness/suite.py) 封装 [tasks.py](../examples/live_harness/tasks.py)（保持 `tasks.py` 原始字节不变，避免破坏 2026-12-28 正式实验与冒烟记录上的 `grader_code_sha256`）。`experiment.meta.json` 会记录 `suite_name`、`suite_sha256`、`mcp_server_name` 和 `semantic_value_keys`，供 `assemble` 读取语义键与 `--resume` 校验一致性；缺失这些字段的历史实验仍可兼容读取。

## 首次分叉

比较器先处理时间戳、随机标识等易变字段，再结合事件类型、来源与工具名称进行序列对齐，检查内容和父子拓扑。默认保留原值的通用语义键为 `idempotency_key`、`task_id`、`case_id`；业务 ID 可通过套件 `SEMANTIC_VALUE_KEYS` 或 CLI `--semantic-keys` 传入。

`first_divergence` 是归一化与对齐后的首个事件差异。`first_behavioral_divergence` 在此基础上跳过锚点事件（含仅包裹在 `<system-reminder>...</system-reminder>` 中的 `user.message`），直接定位首个非锚点行为分歧；仍需结合完整差异、断言和最终状态分析。

当前真实实验显式记录了系统 Prompt 配置锚点，因此 Prompt 升级通常会使该锚点成为首次分叉。要判断具体行为如何改变，还需检查后续的工具调用、工具返回与最终回复。

## 规则归因

| 类别 | Trace 中的典型信号 |
| --- | --- |
| `prompt` | 系统指令、Prompt 配置或提示内容变化 |
| `skill` | 可复用技能的加载、版本或定义变化 |
| `action` | 执行动作、调用参数或操作结果变化 |
| `tool_routing` | 工具选择、路由或交接路径变化 |
| `context` | 上下文、注入记忆、历史经验或状态信息变化 |
| `environment` | 输入数据、环境配置或外部状态变化 |
| `infra_noise` | 超时、传输失败等基础设施信号 |
| `unknown` | 现有信号不足或存在难以消解的竞争解释 |

`attributor.py` 采用类别特定信号与共享评分流程。不同类别的信号由 `_signal_scores` 提取，`attribute_divergence` 统一完成清单加权、词元匹配、候选排序与近似平局处理。扩展规则时需要同时检查类别信号和共享决策的影响。

归因结果包含 `category`、`confidence`、`reasons`、`evidence_event_ids` 与 `counterfactual_required`。`confidence` 为启发式匹配分数。比较报告与晋升记录还保留 `causal_status`，当前规则匹配流程使用 `unverified`。

memory / experience 在当前范围内统一作为 `context` 处理，系统评估的是注入上下文后的行为变化。经验被固化为带版本的可执行 Skill 时，归入 `skill`。

## 指标语义

以下指标针对同一任务、同一版本已收集的 k 次运行。

| 字段 | 当前含义 |
| --- | --- |
| `pass_at_1` | 按轮次排序后第一次运行是否通过 |
| `pass_at_k` | k 次运行中是否至少一次通过 |
| `pass_pow_k` | 非空的 k 次运行是否全部通过 |
| `pass_rate` | 通过次数 / 运行次数 |

`pass_at_k` 当前直接汇总运行集合，返回布尔值。常见 benchmark 中基于更多样本计算组合估计值的口径，需要单独实现并明确命名。

比较结果包含 `improved`、`regressed`、`flaky`、`stable` 等状态。已晋升 regression 任务的失败始终阻断门禁，一般任务退化可通过 `--fail-on-any-regression` 设置为阻断。

实验装配层会按配置核对任务 × 版本 × 轮次矩阵。缺失、重复、非法轮次、未知判分、运行错误与未完成状态会影响完整性及门禁结果。

## 晋升与评测集完整性

晋升流程需要同时满足以下条件。

1. 目标为可晋升的 challenge 样本。
2. baseline 的全部运行通过条件为假，candidate 的全部运行通过条件为真。
3. 归因类别处于允许范围，匹配分数达到阈值，默认值为 `0.7`。
4. 回归门禁通过，实验级操作还要求运行矩阵完整。
5. 已有评测集完整性校验通过。

样本会在脱敏后生成摘要并追加为新修订。每次修订计算样本 SHA-256 摘要，并按排序后的 `(case_id, digest)` 生成当前修订的 `revision_digest`，通过整数 `parent_revision` 串联修订历史（不把上一版 `revision_digest` 纳入下一版哈希计算）。重复提交及后续修订由样本标识和摘要处理，加载时可以取有效的最新修订。

这套机制支持行为回归样本沉淀。因果验证状态随记录保留，后续可补充反事实或消融证据。摘要校验的可信范围取决于历史锚点，完整历史重写需要独立可信存储协助检测。

## 证据与评分修订

真实运行优先采集独立 `final_state` 和 `tool_audit`，并保存来源摘要。任务断言同时检查业务状态与任务要求中的回复内容。

离线重判的标准输入为 `evidence/<trace-id>.json`（`independent_runtime_audit`），校验摘要后调用对应判分器，更新当前结果时追加历史记录。缺少独立证据的记录默认返回 `ungradable`；仅当传入套件显式提供历史兼容钩子 `reconstruct_evidence_from_trace`（如退款示例 [refund_reconstruct.py](../examples/live_harness/refund_reconstruct.py)）时，才尝试从事件重建并核对终态。新业务套件无需实现事件重建。

`grader_version`、代码哈希和 `evidence_source` 用于解释一次结果为什么变化。实验元数据中若包含 `suite_name` 与 `suite_sha256`，重判写入时会一并更新。

## 当前扩展边界

- 新业务 Agent 可直接实现独立任务套件模块并通过 `--tasks-file` 接入运行器、重判与 diff 语义键配置，无需修改 `src/trace_attribution/`；外部 Trace 也可复用统一数据结构和适配器。
- 当前未内置通用配置化断言库（如 YAML 断言模板），任务判分仍由套件中的 Python 函数实现。
- 当前归因使用规则与声明的改动清单；补充因果验证可通过 `ablate` 子命令运行留一法消融（`full` 基线一次运行并复用到各 `without-<slug>` 目录）。外部 `cmd` runner 下依赖环境变量通知的消融项显式标为 `env_signal`，不做强制生效假设。
- 暂未支持 2^k 全因子组合消融、专用第三方 CLI 硬编码启动器（`agy` / Claude Code / Codex 均通过通用 `cmd` runner 接入），也未新增独立的 Web 消融视图（各 `without-<slug>` 目录直接复用现有实验对比页查看）。
- 本地 Web 运行于 loopback 地址，除读取与下载外仅允许同源 POST 执行 Codex 导入与 `<data-dir>/annotations.jsonl` 追加式标注；云端凭证由 CLI 侧读取和管理。
