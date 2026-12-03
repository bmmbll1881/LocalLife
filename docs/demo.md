# LocalLife｜演示与复现

[项目首页](../README.md) · [环境准备](../README.md#本地运行) · [复现命令](#在-powershell-复现)

## 核心场景

- **多轮调整**。两人用餐，人均预算从 100 元改为 50 元后，登记均价 60 元的店退出推荐，缺价店保留为待确认。
- **优惠试算**。对 200 元账单先未确认条件再确认适用假设，仅后者输出情景金额与优惠来源。

## 现场顺序

| 操作 | 展示什么 |
| --- | --- |
| 在决策页按当前部署模式（默认 `single_agent`）查找两人用餐，先设人均 100 元，再收紧至 50 元；需要对照 `multi_agent` 时以 `LOCALLIFE_AGENT_ORCHESTRATION=multi_agent` 重启服务并另起会话 | 60 元店退出推荐，120 元店始终超预算，缺登记价的店保留为待确认。展示模型基于脱敏摘要提供的 `recommendation_reason`、可选 `excluded_candidates` 剔除理由、以及 `shop:…` 均价来源。 |
| 展开首轮 60 元店的探店笔记、优惠与追踪步骤 | 核对笔记 `blog:…`、优惠 `voucher:…`、页面链接，并通过 `X-Trace-Id` / `GET /api/agent/traces/{trace_id}` 查看树形步骤追踪、重试与 token 耗时（`multi_agent` 灰度下还可看到子任务并发时间线）。 |
| 对 200 元账单试算，先不确认，再确认券的适用假设 | 同一任务内先显式调用 `list_vouchers` 再试算。前者只返回待确认条件；验收夹具确认后给出总额 190 元、人均 95 元，标明整数分和未交易状态。 |

## 在 PowerShell 复现

从项目根目录执行。业务来源与费用检查使用业务 API；全量业务 pytest 会更新 `reports/acceptance-results.json`，保留归档证据时请运行定向检查。

```powershell
uv run --locked pytest tests/agent -q --ignore=tests/agent/test_memory.py --ignore=tests/agent/test_mysql_session.py -k "not test_http_evidence_requires_actor_and_shop_scope_and_replay_does_not_rerun_mcp"
uv run --locked pytest -q tests/test_decision_scope.py -k "evidence_has_real_sources or offer_conditions_are_unknown or estimate_baseline or estimate_does_not_fake"
uv run --locked pytest -q tests/agent/test_trace_store.py tests/agent/test_multi_agent.py tests/agent/test_http_session.py -k "trace or failure or multi"
uv run --locked python scripts/eval_orchestration.py --mode deterministic
```

## 架构说明

系统提供 LangGraph **`single_agent`**（单共享上下文并行只读循环）与 **`multi_agent`**（总控 `delegate(task, tools)` 调度深度为 1 的并行只读子 Agent，确定性顺序合并）双模式；模式由部署配置 `LOCALLIFE_AGENT_ORCHESTRATION` 决定（默认 `single_agent`），会话首次落库后锁定，客户端只读展示；`multi_agent` 等候选商铺规模上来（建议 ≥8 家）且并行收益明确后再灰度启用。经注入过滤、长度截断并标记 `untrusted=true` 的探店/知识摘录与优惠规则进入模型上下文，模型可参与推荐排序并生成 `recommendation_reason` 与 `excluded_candidates`；最终商铺归属、引用、券 ID 与整数分费用情景仍由服务端 `verify()` 严格重算校验。全链路按独立短事务持久化写入 `tb_agent_trace` 与 `tb_agent_trace_step`（30 天 TTL，`GET /api/agent/traces/{trace_id}` 读取），MySQL 保存轮次与幂等回执。

返回值、降级和追踪字段见 [Agent 轮次契约](../README.md#agent-轮次) 与 [双模式对照评测报告](../reports/agent-eval/orchestration-eval.json)。
