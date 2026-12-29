# 目标参考与项目差异

这个项目参考了几类已经开源的 Agent 工程，但目标集中在“升级之后发生了什么，以及如何把结果带入下一轮评测”。它不是某个现有平台的替代实现。

## 参考项目

| 方向 | 参考项目 | 借鉴内容 | 本项目的差异 |
| --- | --- | --- | --- |
| Skill 消融评测 | [Caliper](https://github.com/edonadei/caliper) | 在相同任务上比较带 Skill 与不带 Skill 的效果、触发率、Token 和耗时 | 重点比较 Agent 版本升级前后的完整 Trace，并把差异与改动清单对齐 |
| Skill 质量与安全 | [NVIDIA SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator) | 质量、安全、兼容性和真实效果检查 | 当前项目关注改动是否解释了具体行为分叉，并检查升级后的跨任务回归 |
| Trace 失败诊断 | [NVIDIA AutoFA](https://github.com/NVIDIA/AutoFA) | 从 Agent Trace 中发现失败模式并积累诊断知识 | 当前项目把首次分叉、规则归因和可追溯证据作为一次升级报告的核心输出 |
| 可逆执行轨迹 | [Shepherd](https://github.com/shepherd-agents/shepherd) | 观察、Fork、回放和回滚 Agent 执行 | 当前项目将配对 Trace 用于升级对比，并把稳定修复的案例沉淀为回归样本 |
| Trace-native 回归 CI | [Tracely](https://github.com/Jwuthri/Tracely-ai) | 将线上失败冻结为可重放回归测试，并在 CI 中阻断退化 | 当前项目额外判断 challenge 是否已经稳定修复，以及它应当何时进入 regression 集 |
| Harness / Skill 自动优化 | [HarnessMinusMinus](https://github.com/microsoft/HarnessMinusMinus) 与 [SkillOpt](https://github.com/microsoft/SkillOpt) | 从执行结果出发改进 Harness 或 Skill，并用评测检查效果 | 当前项目先提供可审计的归因、门禁和样本晋升基础，不自动修改 Agent 或 Harness |

上下文压缩项目，例如 [Headroom](https://github.com/chopratey/headroom) 和 [Paritok](https://github.com/Paritok-official/paritok-4b-v1)，与本项目共享“用执行记录评估 Agent 改动”的思路，但它们主要优化 Token 与上下文成本，当前不属于本项目的主目标。

## 本项目的六个目标

### 四个主目标

1. **定位升级影响**

   对齐 baseline 与 candidate 的 Trace，找到首次出现的事件差异，并保留差异前后的局部上下文与父子关系。

2. **解释升级原因**

   根据 `ChangeManifest` 和 Trace 证据，对分叉做规则化的观测归因，覆盖 Prompt、Skill、Action、工具路由、Context、Environment、基础设施噪声和未知原因。

3. **判断修复是否稳定**

   通过多轮 `Pass^k` 检查候选版本是否稳定通过，并识别波动、其他任务退化、缺失运行和基础设施失败。

4. **沉淀长期回归样本**

   将满足条件的 challenge 样本脱敏后追加到带 SHA-256 摘要校验的 regression 评测集，供后续升级门禁使用。

### 两个支撑目标

5. **评测器校准与离线重判**

   评测器升级后重新判定已有 Trace，记录判分器版本、代码哈希、断言变化和历史结果，解释“行为没有变但结论发生变化”的情况。

6. **实验可视化与证据追溯**

   展示 Trace、工具调用、最终状态、断言、归因、评分历史和 Langfuse 回读，让每个门禁结论都能回到原始执行证据。

## 闭环

```text
采集 Trace
  -> 对齐新旧执行
  -> 找到首次分叉
  -> 按改动清单归因
  -> 多轮 Pass^k 检查
  -> 回归门禁
  -> Challenge 晋升为 Regression
  -> 下一轮升级继续回归
```

## 项目定位

更准确的项目描述是

> 面向 Agent 升级过程的 Trace-driven Evaluation and Regression Workflow，重点回答升级后为什么变好、是否稳定，以及如何将稳定修复沉淀为下一轮回归标准。

它把现有生态中的 Trace 观测、任务评测、失败诊断、回放回归和评测集管理串成一个升级闭环。项目当前坚持观测性归因，`confidence` 表示规则匹配强度，因果结论需要额外的反事实或消融实验。
