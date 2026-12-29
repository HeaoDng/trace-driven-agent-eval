# 贡献指南

## 本地开发

```bash
python -m venv .venv
python -m pip install -e .
python -m unittest discover -s tests -v
node --check src/trace_attribution/web/app.js
```

安装前请激活虚拟环境。运行环境为 Python 3.11 或更高版本，Node.js 用于前端语法及部分导出检查。

核心代码使用标准库。依赖真实本地产物的测试在对应目录缺失时会跳过，涉及 Node.js 的测试在其不可用时也会跳过。

## 修改原则

- 保持 CLI、已有 JSON 字段与历史运行记录的兼容性，新增字段使用清楚的默认语义。
- 将 Trace 采集、任务判分、归因与门禁各自的结果保留在相应模块中。
- 调整判分器时更新版本，并记录变动影响的断言。保存的旧 Trace 可以通过离线重判检查差异。
- 修改事件对齐、脱敏、金额断言、提交恢复或评测集写入行为时，为具体回归风险补充测试。
- 提交说明中交代行为变化、执行过的检查和仍待验证的部分。

## 新增任务

默认退款示例套件入口为 `examples/live_harness/suite.py`，它封装 `examples/live_harness/tasks.py` 与环境快照 `examples/live_harness/snapshots/`（保留 `tasks.py` 原始字节不变，以确保历史 2026-12-28 正式运行与冒烟记录的 `grader_code_sha256` 校验不受影响）。历史事件重建逻辑位于 `examples/live_harness/refund_reconstruct.py`，新套件无需实现该逻辑。

接入其他业务 Agent 时，不需要修改 `src/trace_attribution/`，按 `src/trace_attribution/task_suite.py` 协议新建独立的套件模块，并通过 `--tasks-file` 传入 `live_runner.py` 和 `regrade.py` 即可。

新增任务需要提供输入、初始状态、数据划分、预期断言与可审计证据。涉及写操作时，断言应检查最终业务状态、重复操作和任务要求中的用户回复。

为可独立复现的失败提供最小 fixture，便于在无模型凭证的环境运行测试。

## 修改归因规则

类别信号位于 `attributor.py`，共享评分及排序会影响多个类别。新增信号时应检查正常匹配、竞争解释、证据不足以及基础设施错误场景。

规则匹配分数和因果验证状态各有对应字段。新的因果结论需要附带能够支持它的实验输入与判断逻辑。

## 提交内容

源码、任务快照、合成 fixtures 和相关文档适合纳入版本管理。本地 `out/`、虚拟环境、编辑器状态、凭证文件与调试日志已由 `.gitignore` 排除。

提交新的 Trace 样本前，请检查其中的凭证、个人信息、账户链接与本机路径，并说明采集来源、脱敏步骤及判分版本。
