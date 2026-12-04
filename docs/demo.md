# LocalLife｜演示与复现

[项目首页](../README.md) · [环境准备](../README.md#本地运行) · [复现命令](#在-powershell-复现)

## 核心场景

- **多轮调整**。两人用餐，人均预算从 100 元改为 50 元后，登记均价 60 元的店退出推荐，缺价店保留为待确认。
- **优惠试算**。对 200 元账单先未确认条件再确认适用假设，仅后者输出情景金额与优惠来源。

## 现场顺序

| 操作 | 展示什么 |
| --- | --- |
| 从首页打开「找店助手」，发送「两个人想找美食，人均预算 100 元」，然后接着发送「把人均预算改成 50 元」 | 60 元店退出推荐，120 元店始终超预算，缺登记价的店保留为待确认。若当轮没有符合条件的店，助手会说明未找到。对照 `multi_agent` 时，以 `LOCALLIFE_AGENT_ORCHESTRATION=multi_agent` 重启服务并另起会话。 |
| 核对首轮 60 元店的探店笔记和优惠，再展开该条回复的「会话追踪」 | 核对笔记 `blog:…`、优惠 `voucher:…`、页面链接和会话的编排模式。复制追踪编号后，通过 `GET /api/agent/traces/{trace_id}` 查看树形步骤、重试次数、token 用量与耗时（`multi_agent` 灰度下还可看到子任务并发时间线）。 |
| 在助手中发送「整桌账单 200 元」，查看提示，再发送「确认按优惠规则试算」 | 助手区分原始账单与优惠情景。演示数据在确认假设后给出总额 190 元、人均 95 元。也可以在商铺详情单独试算。 |
| 发送「不限预算」，点「使用当前位置」授权后再发送带半径的需求，然后刷新或从历史列表继续对话 | 可取消旧预算并检查距离筛选，恢复时同一账号可以看到原话和仍保留的回复。 |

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
