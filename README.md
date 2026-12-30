# Trace-driven Agent Evaluation

从执行轨迹比较、规则归因到跨任务回归门禁的 Agent 评测工具。

`trace-attribution` 将同一任务的 baseline 与 candidate 执行记录对齐，结合版本改动清单定位差异，再通过多轮任务结果判断升级是否稳定。项目包含 Python CLI、真实模型实验运行器、Langfuse 导入与同步、本地 Web 展示。

当前版本为 `0.1.0`，核心运行时仅依赖 Python 标准库。

## 解决什么问题

一次 Agent 升级通过了任务，还需要回答几个工程问题。

- 新旧版本从哪一步开始出现差异？
- 这一步与 Prompt、Skill、工具路由或上下文的哪项改动相符？
- 多跑几轮之后是否稳定，其他任务是否退化？
- 哪些修复已经满足进入长期回归评测集的条件？

项目围绕这四个问题组织数据与操作流程。

```mermaid
flowchart LR
    A[真实运行 / Langfuse 导出] --> B[标准化 Trace]
    B --> C[事件对齐与首次分叉]
    M[版本改动清单] --> D[规则归因]
    C --> D
    B --> E[多轮判分与回归门禁]
    D --> F[Challenge 晋升检查]
    E --> F
    F --> G[追加式 Regression 评测集]
    B --> H[本地 Web 展示]
    E --> H
```

## 功能

| 功能 | 当前实现 |
| --- | --- |
| Trace 比较 | 归一化易变字段（可配置 `--semantic-keys` 保留业务 ID），对齐事件，输出新增、删除、修改、`first_divergence` 与跳过锚点后的 `first_behavioral_divergence`，检查父子关系 |
| 规则归因 | 将分叉证据与 `ChangeManifest` 匹配，输出类别、匹配分数与证据事件 |
| 过程不变量与统计 | 检查重复循环、步数/用量突增与 `--invariants` 轨迹不变量；多轮指标附带 Wilson 95% CI 与小样本提示（`k < 5`） |
| 回归门禁 | 汇总多轮通过结果，检查跨任务退化、试验组合完整性、已晋升回归任务及可选 `--fail-on-invariants` 阻断 |
| 评测集晋升 | 对满足条件的 challenge 样本脱敏，追加写入带 SHA-256 摘要校验的评测集 |
| 真实实验与外部 Runner | 支持 DeepSeek Harness（经通用 `task_suite` 挂载可选 MCP 或 `DSH_ENABLE_ROWS` 内置工具）及无 `shell=True` 的外部命令 `--runner cmd` |
| 留一法消融 | `ablate` 子命令支持 `mcp`、`section:<name>`、`tool:<name>`、`env:<KEY>[=<VAL>]`/`flag:<name>`、`dsh_row:<id>`；`full` 基线只跑 1 次并复用到各 `without-<slug>` 目录，生成 `ablation-summary.json` |
| 离线重判 | 基于独立 `evidence/<trace-id>.json` 调用确定性判分器离线重判，保留历史评分与版本信息 |
| Langfuse | 导入本地 JSON，或将落盘实验上传并回读核对 observations 与 scores |
| Coding Agent 接入 | `import-agent` 导入 Codex CLI JSON/JSONL 事件流，并复用 Langfuse adapter 导入 Claude Code 等导出 |
| Web 展示与错误分析 | 浏览实验、双版本 Trace、过程诊断（CI/不变量/行为分歧）与评分修订记录；支持本地 Codex 导入及追加式 Open Coding / Axial Coding 错误分析标注（`<data-dir>/annotations.jsonl`） |

归因类别包括 `prompt`、`skill`、`action`、`tool_routing`、`context`、`environment`、`infra_noise` 和 `unknown`。Trace 中可见的 memory 与 experience 变化统一归入 `context`，编译成版本化 Skill 的经验归入 `skill`。

## 目标参考

项目的目标参考来自几类相邻工作。Caliper 关注 Skill 的消融效果，NVIDIA SkillEvaluator 关注 Skill 质量与安全，AutoFA 关注 Trace 失败诊断，Shepherd 关注可逆执行轨迹，Tracely 关注线上失败转回归 CI，HarnessMinusMinus 与 SkillOpt 关注 Harness 或 Skill 的自动优化。它们分别覆盖了本项目所需的一部分能力。

本项目的重点组合成六个目标。四个主目标是定位新旧 Trace 的首次分叉、按改动清单进行观测归因、用多轮 `Pass^k` 做回归门禁、把稳定修复的 challenge 追加进 regression 集。两个支撑目标是评测器校准与离线重判，以及实验可视化与证据追溯。完整对照见 [目标参考与项目差异](docs/reference-goals.md)。

## 环境要求

- Python 3.11 或更高版本。
- 真实模型实验需要安装 DeepSeek Harness，并配置 `OPENROUTER_API_KEY`。
- Langfuse 同步需要对应项目的环境变量凭证。
- Node.js 用于部分前端检查，运行 Web 页面无需构建步骤。

真实运行链路已在 Windows 与 DeepSeek Harness `0.2.2-rc.5` 下执行过。

## 安装

```bash
git clone git@github.com:HeaoDng/trace-driven-agent-eval.git
cd trace-driven-agent-eval
python -m venv .venv
```

激活虚拟环境后，安装本地项目。

```bash
python -m pip install -e .
```

Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1` 激活，macOS / Linux 使用 `source .venv/bin/activate`。

## 快速体验

### 1. 运行离线样例

```bash
trace-attribution demo
trace-attribution demo --json
```

样例使用仓库中的合成退款 Trace，输出首次分叉、规则归因、跨任务指标以及评测集晋升结果。默认评测集写入临时目录，使用 `--output-dir out/demo-evalset` 可以保留结果。

### 2. 比较两条 Trace

```bash
trace-attribution compare --baseline examples/fixtures/refund_baseline_trace.json --candidate examples/fixtures/refund_candidate_trace.json --manifest examples/fixtures/refund_change_manifest.json --baseline-runs examples/fixtures/refund_baseline_runs.jsonl --candidate-runs examples/fixtures/refund_candidate_runs.jsonl --json
```

### 3. 导入 Coding Agent Trace（Codex CLI / Claude Code）

先录制 Codex CLI JSONL 事件流，再转换为标准化 Trace JSON：

```bash
codex exec --json "检查退款幂等逻辑并运行单元测试" > codex-run.jsonl
trace-attribution import-agent --source codex --input codex-run.jsonl --task-id refund-idem-check --agent-version codex@v1 --output out/codex-trace.json --json
```

Claude Code 的 Langfuse 导出直接复用现有 Langfuse 解析逻辑，支持 `--source langfuse` 或 `--source auto`：

```bash
trace-attribution import-agent --source langfuse --input examples/fixtures/langfuse_ui_trace_export.json --task-id refund-timeout-recovery --agent-version claude-code@imported --output out/claude-trace.json --json
```

### 4. 获取真实模型 Trace

在 PowerShell 中配置环境变量。Harness 可执行文件不在 PATH 时，可以设置 `DSH_EXE`。

```powershell
$env:OPENROUTER_API_KEY = "<your-openrouter-api-key>"
$env:DSH_EXE = "<path-to-dsh-executable>"
python -m trace_attribution.live_runner --output-dir out/live/my-refund-exp --tasks refund-timeout-recovery,partial-refund-cap,evidence-reconciliation-report --versions baseline,candidate --trials 2 --model nvidia/nemotron-3.5-super-vl:free
```

每次运行保存原始会话事件、标准化 Trace、独立运行证据和确定性断言结果。默认套件为 [suite.py](examples/live_harness/suite.py)（封装 [tasks.py](examples/live_harness/tasks.py) 与受控退款 MCP 服务）。接入其他业务 Agent 时，无需修改核心源码，编写符合 `src/trace_attribution/task_suite.py` 约定的 Python 模块并通过 `--tasks-file` 传入即可：

```powershell
python -m trace_attribution.live_runner --tasks-file path\to\my_suite.py --output-dir out/live/my-exp --trials 2 --model nvidia/nemotron-3.5-super-vl:free
```

`MCP_SERVER` 为可选项，未配置时按无工具纯文本任务运行；`DSH_ENABLE_ROWS` 可放开 DSH 内置工具行（如 `tool-fs`）；`ABLATION_COMPONENTS` 可声明可复用消融项；`SEMANTIC_VALUE_KEYS` 声明需要在 diff 归一化时保留的业务键名（如 `ticket_id`、`pr_number`），CLI `compare` / `promote` 也支持 `--semantic-keys`。

运行留一法消融（支持 DSH 或任意外部 CLI `--runner cmd`）：

```powershell
# DSH 消融（full 只跑一次，再生成 without-<slug> 目录与 ablation-summary.json）
python -m trace_attribution.cli ablate --output-dir out\ablation\dsh-exp --tasks-file path\to\my_suite.py --ablate mcp --ablate section:unit_rules --ablate dsh_row:tool-fs --enable-dsh-rows tool-fs --trials 3

# 外部命令行 Agent（无需 MCP，脚本读取 TRACE_ATTR_* 环境变量）
python -m trace_attribution.cli ablate --output-dir out\ablation\cmd-exp --tasks-file path\to\my_suite.py --runner cmd --cmd-template 'python path\to\wrapper.py --prompt "{prompt_file}"' --ablate section:unit_rules --ablate mcp --ablate env:ENABLE_MEMORY=0 --trials 3
```

接入其他外部 CLI Agent 时是否需要写 `wrapper.py`：
- **免 wrapper**：仅通过 `import-agent` 导入已有的 Codex / Langfuse 导出；或使用 `--runner cmd` 且该 CLI 直接接收文本输入、输出 Codex/Langfuse JSONL（或按纯文本判分），且只做 `section:<name>` 段落消融。
- **需要薄 wrapper（约 30–60 行）**：只要满足其一即可——① 需要把 `TRACE_ATTR_ABLATE` / 自定义环境变量映射到该 CLI 的私有开关（如 `agy` 的 `--effort`、`--disable-slash-commands`）；② stdout 是私有事件流格式（如 `agy` 的 `init` / `step_update` / `result`，不在当前 `agent_adapter.py` 内置源中），需先转换为 Codex JSONL；③ 需要把终态或工具审计写入 `TRACE_ATTR_STATE_PATH` / `TRACE_ATTR_AUDIT_PATH` 供确定性判分器读取。

详见 [使用指南](docs/usage.md) 与 [架构与数据约定](docs/architecture.md)。

### 5. 查看 Web 页面

```bash
trace-attribution serve --data-dir out/live --port 8765
```

打开 [本地实验页面](http://127.0.0.1:8765/)。完成上述真实实验后，页面会显示对应实验。新克隆仓库中的 `out/` 由运行过程生成，首次启动的实验列表为空。

## 已执行的实验

2026 年 12 月 28 日使用 `nvidia/nemotron-3.5-super-vl:free` 完成两组正式实验，共 10 次真实模型运行。以下结果采用 `refund-ops-graders@v1.2.0`。

| 实验 | 运行规模 | Baseline 通过 | Candidate 通过 | 门禁结果 |
| --- | --- | --- | --- | --- |
| 三任务主实验 | 3 任务 × 2 版本 × 1 轮 | 2/3 | 3/3 | 通过，k = 1 |
| 超时恢复重复实验 | 1 任务 × 2 版本 × 2 轮 | 2/2 | 1/2 | 失败，候选表现波动 |

重复实验中，一次 candidate 正确处理了账务状态，最终回答却把 `12000 cents` 写成 `12000 CNY`。判分器升级增加金额单位断言后，该次结果由通过调整为失败，历史判定保留。这组记录展示了业务状态、用户回答、多轮稳定性与评测器版本需要共同检查的情况。

两组实验均未产生实际 challenge 晋升。完整案例、证据来源与限制见 [实验记录](docs/experiments.md)。本地运行产物和云端账户信息由使用者自行保存，仓库提供源码、任务定义与合成 fixtures。

## 指标与结论的边界

- `pass_pow_k` 表示当前收集的 k 次运行全部通过，空集合为失败。它是观测结果，报告同时附带 Wilson 95% 置信区间（`wilson_ci_95`）并在 `k < 5` 时给出小样本不确定性提示（`sample_size_warning`）。
- `pass_at_k` 表示给定运行集合中至少一次通过。当前实现直接汇总已有结果。
- 归因的 `confidence` 表示规则匹配强度。当前输出保留 `causal_status=unverified` 和 `counterfactual_required=true`；可通过 `ablate` 子命令补充留一法消融实验，外部 `cmd` runner 下依赖环境变量通知的消融项会显式标记为 `enforcement: "env_signal"`（区别于 `runner_enforced`）。
- 评测集修订通过 `cases` 的 SHA-256 摘要与整数 `parent_revision` 支持检测局部修改。完整历史被重新计算并替换时，需要外部可信锚点提供额外保障。
- Trace 中的模型输入来自可观测会话历史，记录包含完整性标记。Harness 内部运行时提示词和工具 Schema 的完整网络请求体尚未采集。

## 文档

- [目标参考与项目差异](docs/reference-goals.md) 说明参考项目、四个主目标与两个支撑目标。
- [使用指南](docs/usage.md) 覆盖 CLI、真实运行、续跑、重判、Langfuse 与退出码。
- [架构与数据约定](docs/architecture.md) 说明模块、事件结构、归因、门禁及晋升条件。
- [实验记录](docs/experiments.md) 解释任务设计、当前结果与一次评分器校准。
- [贡献指南](CONTRIBUTING.md) 说明本地检查及新增任务、规则的注意事项。

## 开发检查

```bash
python -m unittest discover -s tests -v
node --check src/trace_attribution/web/app.js
```

核心测试使用 Python 标准库。依赖本地真实运行产物或 Node.js 的测试会根据环境跳过。

## 目录结构

```text
src/trace_attribution/    数据模型、比较、归因、门禁、运行器和 Web
examples/fixtures/       合成 Trace、运行结果与 Langfuse 导出样例
examples/live_harness/   默认退款示例套件（suite.py）、任务与判分器（tasks.py）、MCP 服务与历史事件重建辅助
tests/                   单元测试与针对性回归测试
docs/                    使用、架构与实验说明
out/                     本地运行产物，由执行命令生成
```

## 许可证

本项目采用 [MIT License](LICENSE)，沿用仓库已有许可证。
