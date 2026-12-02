# LocalLife｜演示与复现

[项目首页](../README.md) · [环境准备](../README.md#本地运行) · [复现命令](#在-powershell-复现)

## 快速预览

- **多轮调整**。两人用餐，人均预算从 100 元改为 50 元后，登记均价 60 元的店退出推荐，缺价店保留为待确认。
- **故障回退**。在固定夹具、预算和工具下，分别注入非法规划输出和调用错误，检查业务字段与基线一致，以及会话轮次只持久化一次。

[预算输出](../reports/demo/budget.json) · [回退输出](../reports/demo/planner-fallback.json)

## 现场顺序

| 操作 | 展示什么 |
| --- | --- |
| 查找两人用餐，先设人均 100 元，再把同一会话收紧至 50 元 | 60 元店退出推荐，120 元店始终超预算，缺登记价的店保留为待确认。展示候选的判断理由和 `shop:…` 均价来源。 |
| 展开首轮 60 元店的探店笔记和优惠 | 核对笔记 `blog:…`、优惠 `voucher:…` 和页面链接。笔记未核验，优惠资料展示规则与资格状态。 |
| 对 200 元账单试算，先不确认，再确认券的适用假设 | 前者只返回待确认条件。验收夹具确认后给出总额 190 元、人均 95 元，标明整数分和未交易状态。 |
| 模拟规划器输出非法内容或调用错误 | Supervisor 按默认专家顺序继续执行，响应保留限制说明。在该夹具下，工具顺序和业务字段与基线一致，轮次只保存一次。请求追踪测试验证同一追踪 ID 出现在响应与日志中，并检查失败响应和脱敏。 |

[本轮预算记录](../reports/demo/budget.json) · [本轮规划器回退记录](../reports/demo/planner-fallback.json)

## 在 PowerShell 复现

从项目根目录执行。预算与故障回退均使用隔离 MySQL 存储和 Redis 命名空间。费用和来源检查使用业务 API。全量或定向业务 pytest 会更新 `reports/acceptance-results.json`，保留归档证据时请在另一个工作副本运行该项。

```powershell
uv run --locked python -m scripts.run_agent_eval --suite live --output "$env:TEMP/locallife-live.json"
uv run --locked python -m scripts.run_agent_eval --suite golden --output "$env:TEMP/locallife-golden.json"
uv run --locked pytest -q tests/test_decision_scope.py -k "evidence_has_real_sources or offer_conditions_are_unknown or estimate_baseline or estimate_does_not_fake"
uv run --locked python -m scripts.check_step11_planner_fallback --output "$env:TEMP/locallife-fallback.json"
uv run --locked pytest -q tests/agent/test_http_session.py -k "trace or failure"
```

本轮实跑为 live 2/2、golden 30/30、业务来源和费用 6 项、HTTP 失败和追踪 9 项，两种故障注入均通过。结构化预算使用固定测试资料，故障由模型端口注入。此处的追踪复验和 [111/111 业务验收归档](../reports/acceptance-results.json) 各自保留出处。

## 面试讲解

我用 LangGraph 实现了一条控制流固定的只读决策链，依次查店、取证、试算和校验。页面默认走 pipeline，多专家模式用于对照。文本意图需要模型，当前 HTTP 入口用关键词匹配商铺分类。实验规划器只排序取证和试算，失败且时间有余时按 Supervisor 的默认顺序执行。轮次耗尽计算时间时返回 504。工具继承用户身份，建议引用实际业务来源，费用由整数分规则计算。会话与回执保存在 MySQL，预算调整只改本轮指定条件。企业文档由 Youju 经 MCP 提供，LocalLife 核对商铺、文档范围和持久化运行记录。

返回值、降级和追踪字段见 [Agent 轮次契约](../README.md#agent-轮次)。
