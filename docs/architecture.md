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
    J --> K[脱敏与哈希链追加]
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
| `diff_engine.py` | 归一化、事件对齐、父子关系比较及首次分叉定位 |
| `attributor.py` | 类别信号、改动清单匹配、排序及证据输出 |
| `metrics.py` | 多轮结果汇总、任务比较、回归门禁 |
| `evalset_manager.py` | 晋升条件、记录摘要、追加式评测集与完整性检查 |
| `live_runner.py` | 调用 Harness、隔离沙箱、采集事件和独立证据 |
| `regrade.py` | 保存证据的离线重判、评分历史及修订写入 |
| `experiments.py` | 实验目录装配、完整性检查与展示数据 |
| `langfuse_live.py` | OTLP 映射、scores 同步、回读及提交状态处理 |
| `web_server.py` / `web/` | loopback 只读 HTTP 服务与前端 |
| `cli.py` | 命令行入口 |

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

## 首次分叉

比较器先处理时间戳、随机标识等易变字段，再结合事件类型、来源与工具名称进行序列对齐，检查内容和父子拓扑。

`first_divergence` 是归一化与对齐后的首个事件差异。后续事件仍可能包含更直接的业务失败证据，需要结合完整差异、断言和最终状态分析。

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

样本会在脱敏后生成摘要并追加为新修订。记录通过前序摘要形成 SHA-256 哈希链。重复提交及后续修订由样本标识和摘要处理，加载时可以取有效的最新修订。

这套机制支持行为回归样本沉淀。因果验证状态随记录保留，后续可补充反事实或消融证据。哈希链的可信范围取决于历史锚点，完整历史重写需要独立可信存储协助检测。

## 证据与评分修订

真实运行优先采集独立 `final_state` 和 `tool_audit`，并保存来源摘要。任务断言同时检查业务状态与任务要求中的回复内容。

离线重判读取保存的证据并调用指定判分器，更新当前结果时追加历史记录。`grader_version`、代码哈希和 `evidence_source` 用于解释一次结果为什么变化。

实验评分可以变化，原始执行行为仍由对应会话事件与独立证据追溯。早期缺失独立证据的记录会显式标记为重建来源。

## 当前扩展边界

- 新 Agent 的 Trace 接入可以复用统一数据结构，适配器负责事件语义与父子关系映射。
- 当前任务断言针对退款受控场景，新增业务需要配套环境快照、结果断言与失败证据。
- 当前归因使用规则与声明的改动清单，消融实验调度仍需另行接入。
- 本地 Web 运行于 loopback 地址，实验数据与云端凭证由 CLI 侧读取和管理。
