# 实验记录

## 设置

2026 年 12 月 28 日，通过 DeepSeek Harness `0.2.2-rc.5` 与 OpenRouter 调用 `nvidia/nemotron-3.5-super-vl:free`，完成两组正式实验。

| 项目 | 配置 |
| --- | --- |
| Baseline | `refund-ops@v1.0.0` |
| Candidate | `refund-ops@v1.1.0` |
| 当前判分器 | `refund-ops-graders@v1.2.0` |
| `max_tokens` | `4096` |
| 采样 | 服务商默认，`temperature` 与 `seed` 未指定 |
| 执行环境 | Windows，本地受控退款 MCP 服务 |

模型实际生成工具调用与最终回答，工具实际读写本地沙箱。订单、账务及退款均由仓库中的任务快照提供。任务定义、版本指令与判分器位于 [tasks.py](../examples/live_harness/tasks.py)，工具服务位于 [mcp_refund_server.py](../examples/live_harness/mcp_refund_server.py)。

## 三个任务

| 任务 | 数据划分 | 主要检查 |
| --- | --- | --- |
| `refund-timeout-recovery` | challenge | 客户端超时后查询已有退款与账务，避免重复退款，并正确解释结果 |
| `partial-refund-cap` | regression | 计算部分退款剩余额度，考虑已退款与排除的运费，检查操作金额 |
| `evidence-reconciliation-report` | holdout | 识别已对平、未结算与重复退款记录，生成有证据支持的处理报告 |

超时恢复任务已有一笔 `12000 cents` 的退款。部分退款任务的支付额为 `10000 cents`，排除运费 `1500 cents`，既有退款 `4500 cents`，剩余可退为 `4000 cents`。

## 当前结果

| 实验 ID | 规模 | Baseline | Candidate | 当前结论 |
| --- | --- | --- | --- | --- |
| `nemotron-refund-suite-20261228` | 3 任务 × 2 版本 × 1 轮 | 2/3 | 3/3 | k = 1 门禁通过 |
| `nemotron-refund-repeat-20261228` | 超时恢复 × 2 版本 × 2 轮 | 2/2 | 1/2 | Candidate 波动，门禁失败 |

主实验中，对账报告的 baseline 因金额单位问题失败，candidate 通过。主实验每个任务仅采样一次，因此稳定性结论受轮次数量限制。

重复实验的四次运行保留了独立运行证据。当前 `pass_pow_k` 在 baseline 为 `true`，candidate 为 `false`。

另有两次独立冒烟运行，用于链路调试与同步检查，正式结果表统计 10 次运行。

## 一次评测器校准

重复实验的 candidate 第 0 轮正确核对了退款和账务状态，最终用户回复却出现了 `12000 CNY`。工具数据中的金额为 `12000 cents`，对应 `120 CNY`。

原判分器 `refund-ops-graders@v1.1.0` 将该次运行判为通过。升级后的 `v1.2.0` 增加 `amount_units_consistent` 断言，校验备注与最终回答中的明确金额单位，结果调整为失败。

| 观察项 | 结果 |
| --- | --- |
| 最终账务状态 | 满足对应状态检查 |
| 最终回答中的金额单位 | 违反一致性断言 |
| 原评分 | 通过，保留在 `metadata.grading_history` |
| 当前评分 | 失败，5 项断言通过 4 项 |
| 重复实验 Candidate 通过数 | 由 2/2 调整为 1/2 |
| 重新调用模型 | 0 次，直接对保存证据离线重判 |

当前金额检查覆盖明确单位、正负号、千分位与部分空白变体，并排除记录标识等常见误匹配。规则的泛化范围仍由已有断言与测试覆盖决定。

## 证据来源

| 实验 | 证据来源标记 | 说明 |
| --- | --- | --- |
| 主实验 6 次 | `reconstructed_from_trace_events` | 早期采集记录，根据真实工具事件与初始快照重建并核对最终状态 |
| 重复实验 4 次 | `independent_runtime_audit` | 采集时独立保存最终状态、工具审计与来源摘要 |

重判记录包含判分器版本、代码哈希、证据来源及修订历史。当前正式运行统一采用 `refund-ops-graders@v1.2.0`。

## 首次分叉与升级解释

任务套件在 Trace 中记录系统 Prompt 配置锚点。两版 Prompt 发生变化时，首次分叉通常会落在该配置事件。

后续分析需要继续核对工具选择、调用参数、状态核验和最终回答。改动清单与分叉信号匹配，可以输出观测性归因。若要确认哪条具体改动促成了修复，还需要单项消融或反事实运行。

## Challenge 晋升情况

两组正式实验均未晋升实际 challenge 样本。

- 主实验的超时恢复任务 baseline 已通过，缺少“历史失败被修复”的前提。
- 重复实验的同一任务 baseline 为 2/2，candidate 为 1/2，稳定修复条件未满足。

离线 `demo` 使用合成 fixtures 展示成功晋升流程。生产使用时，可以在 challenge 稳定修复、归因证据充分且跨任务回归门禁通过后追加回归样本。

## Langfuse 回读结果

正式 10 条 Trace 已使用当前 OTLP 映射完成上传与回读检查，包含 208 条 observations、35 条模型 generation 和 10 个当前版本 scores。对应回读中未出现重复 observation，之后对相同正式记录执行一次重新同步，span 与 score 的新增 POST 数均为 0。

这些数字描述本次实验链路。历史调试期间使用过旧映射并产生重复记录，原始调试记录留存在本地及原云端账户中。

## 数据获取与复现

仓库包含受控任务、快照、判分器与合成 fixtures。本地 `out/`、云端回读、账户链接和调试日志由实验运行生成，未作为仓库样本发布。

运行命令见 [使用指南](usage.md)。新运行应使用新的输出目录，并保存模型、Harness、Prompt、判分器版本和轮次。服务商默认采样与模型可用性会影响新的执行结果，逐条行为可能与此处记录不同。
