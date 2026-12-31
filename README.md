# LocalLife｜本地生活决策 Agent

根据位置、预算和用餐人数找店，结合探店笔记与优惠规则比较预计费用。用户可以在同一会话中调整条件，结果附商铺、笔记、优惠或文档来源。

**Python · FastAPI · LangGraph · MySQL · Redis**

[看演示](docs/demo.md#现场顺序) · [本地运行](#本地运行) · [验收与复现](#验收与复现)

## 能力边界

| 能力 | 说明 |
| --- | --- |
| 多轮条件合并与预算调整 | 两人用餐，人均预算从 100 元降至 50 元时，保留用餐人数，登记均价 60 元的店退出推荐，缺价商铺仍标为待确认。 |
| 优惠规则与情景试算 | 对 200 元账单试算并确认适用假设时，在验收夹具中返回总额 190 元、人均 95 元，并给出优惠来源和限制说明。 |
| 单 Agent 工具调用与校验 | 模型在 LangGraph 单共享上下文循环中选择工具与候选商铺，由服务端验证入参、核对引用并重算金额。 |

## 调用链

```mermaid
flowchart LR
    U["用户需求或预算调整"] --> S["LLM 根据上下文选择工具"]
    S --> T["商铺检索 · 口碑取证 · 优惠查询与试算"]
    T --> S
    S --> V["服务端校验与排序"]
    V --> O["带来源的建议"]
    S --> M["MySQL 会话与幂等回执"]
    T --> Y["Youju 文档证据（stdio MCP）"]
```

[有据 Youju 项目](https://github.com/bmmbll1881-creator/traceable-kb-qa)提供可回查的文档证据和问答运行记录。

## 已实现能力

- **Agent 编排**。提供 LangGraph **`single_agent`**（单共享上下文并行只读工具循环）与 **`multi_agent`**（总控通过结构化 `delegate(task, tools)` 调度深度上限 1 的并行只读子 Agent，确定性顺序合并）双模式实现。**模式由部署灰度决定**（`LOCALLIFE_AGENT_ORCHESTRATION`，默认 `single_agent`），会话首次落库后锁定，客户端不能选择或切换；`multi_agent` 等数据规模上来后再启用，条件见[编排模式与灰度策略](#编排模式与灰度策略)。模型读取本轮条件、脱敏截断后标注 `untrusted=true` 的口碑摘要与优惠规则，参与工具选择、推荐排序（`recommendation_reason`）与可选剔除理由（`excluded_candidates`），再由服务端严格核验商铺归属、引用、券 ID 与整数分费用；全链路已接入独立短事务持久化追踪（`tb_agent_trace` / `tb_agent_trace_step` / `GET /api/agent/traces/{trace_id}`）。
  双模式下，若模型在尚未取得检索结果且没有候选分类时提前结束，允许受同一预算约束的有界纠正重试（最多 2 次）；预算耗尽或连续两次委派没有新数据时，带缺失说明收尾并保留已核验的部分结果。
- **业务出处和权限**。六类只读工具使用调用用户的身份访问业务 API。商铺均价、笔记、优惠与文档各带出处。服务端按商铺和资料权限绑定 Youju 知识库与文档，回查可核对原文和运行记录。知识库拒答、超时或不可用时保留本地笔记。
- **确定性费用和多轮状态**。费用按整数分计算并标注使用假设。MySQL 持久化会话轮次和幂等回执，支持相同账号继续会话。可选长期记忆按用户隔离，用户可查看、删除及关闭。
- **工程边界**。探店笔记和文档属于未核验资料。项目提供查询与条件情景计算，任何费用均不包含交易。已有数据库历史交易记录继续保留。

- **与有据 Youju 的分工**：本地生活决策编排、会话与工具权限在本项目；企业文档证据检索由 Youju 经 stdio MCP 提供（`query_knowledge` / `get_query_run`），本项目不重复实现 RAG。

## 本地运行

需要 Python 3.11+、uv、MySQL 和本机 Windows Redis（当前适配 Redis 5，默认 `127.0.0.1:56379`）。FastAPI 同时提供业务 API 与静态前端。

本地 Redis 可在单独终端前台启动：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-redis.ps1
```

将 Redis 5.0.14.1 Windows 版安装在仓库外，例如与 LocalLife 同级的 `dev-services/redis`。两个 PowerShell 启动脚本按 `-RedisServer` 参数 → 进程环境变量 `LOCALLIFE_REDIS_SERVER` → 同级 `dev-services/redis/redis-server.exe` → PATH 中的 `redis-server.exe` 查找程序。使用自定义安装路径时，在运行前设置 `$env:LOCALLIFE_REDIS_SERVER = 'C:\Redis\redis-server.exe'`。

脚本默认仅监听 `127.0.0.1:56379`，不启用密码与持久化，只用于匹配默认配置的本地开发；已有实例占用端口时直接报错，不停止原进程。保留终端运行，Ctrl+C 停止；它不是 Windows 服务。停止后该实例的登录、缓存及社交索引会丢失，重新启动后按需登录并重建索引；需要密码、持久化或其他绑定配置时使用自行管理的 Redis 实例。脚本不清理已有数据库或 Redis 数据。

```powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

编辑 `.env` 的本机连接信息，不覆盖已有配置。配置自动加载，进程环境变量优先。

| 配置 | 用途 |
| --- | --- |
| `APP_ENV` | 默认 `development`；验证码接口返回 `data.code` 并输出开发日志；非开发环境未配置短信时拒绝发送 |
| `DB_HOST` / `DB_PORT` / `DB_NAME` | 默认 `127.0.0.1` / `3306` / `locallife` |
| `DB_USERNAME` / `DB_PASSWORD` | MySQL 登录信息 |
| `DATABASE_URL` | 可选 SQLAlchemy MySQL URL，覆盖后端 `DB_*`；数据库复制脚本使用独立 `DB_*` 字段 |
| `REDIS_HOST` / `REDIS_PORT` | 默认 `127.0.0.1` / `56379` |
| `REDIS_PASSWORD` / `REDIS_DATABASE` | 默认无密码 / `0` |
| `IMAGE_UPLOAD_DIR` | 默认 `frontend/imgs` |
| `INITIALIZE_REDIS` | 默认 `false`，首次创建 GEO/社交索引时使用；不初始化任何交易数据 |
| `LOCALLIFE_AGENT_MODEL` | 默认决策入口所需的模型名，须支持 OpenAI 兼容工具调用 |
| `LOCALLIFE_AGENT_API_KEY` | 默认决策入口所需的模型密钥；只写入本机 `.env`，不提交仓库 |
| `LOCALLIFE_AGENT_ORCHESTRATION` | 部署灰度模式：`single_agent`（默认）或 `multi_agent`；会话首次落库后锁定 |
| `LOCALLIFE_AGENT_BASE_URL` | 可选，OpenAI 兼容端点；留空使用客户端默认地址 |
| `LOCALLIFE_RAG_MCP_COMMAND` / `LOCALLIFE_RAG_MCP_ARGS` / `LOCALLIFE_RAG_MCP_CWD` | 可选，Youju stdio 解释器、JSON 参数数组及工作目录 |
| `LOCALLIFE_RAG_MCP_ENV` | 可选，JSON 字符串对象，只传给 MCP 子进程。Youju 基址与服务账号密钥由此配置 |
| `LOCALLIFE_RAG_MCP_KNOWLEDGE_BASE` / `LOCALLIFE_RAG_MCP_SHOP_SCOPES` | 服务端固定知识库 ID，以及按商铺 ID 设置的名称、允许文档 ID 和可选固定问题 |
| `LOCALLIFE_RAG_MCP_TIMEOUT_SECONDS` | 知识库查询与回查总上限，默认 6 秒，并给本轮余下步骤留 5 秒 |

启动前确认 MySQL 与 Redis 在监听：

```powershell
Get-NetTCPConnection -State Listen -LocalPort 3306,56379
```

MySQL 需要系统服务 `MySQL80` 处于运行状态；Redis 由 `scripts\start-redis.ps1` 或 `start-backend.ps1 -StartRedis` 提供。

数据库准备三选一：

```powershell
# 全新示例环境；拒绝覆盖已有业务表
.\.venv\Scripts\python.exe scripts\init_database.py --seed
# 已有本项目数据库；保留原数据并增量创建会话与长期记忆表
.\.venv\Scripts\python.exe scripts\upgrade_database.py
# 从同一实例的已有库复制到新库；保留源库，目标已有表时拒绝覆盖
.\.venv\Scripts\python.exe scripts\migrate_database.py --source 源数据库名称
```

示例初始化和数据库复制会自动运行增量升级。种子 SQL 为 `database/locallife.sql`，新库不再建立订单和库存表。`--reset` 允许重建种子表，清除旧 Agent 会话，使旧登录令牌失效，并阻止重建前开始的轮次提交到复用的账号 ID，使用前自行备份。数据库复制期间应停写，异常中断后需人工确认目标状态，复制不包含 Redis 状态。

```powershell
# 首次需要重建 GEO 与社交索引
powershell -ExecutionPolicy Bypass -File .\scripts\start-backend.ps1 -InitializeRedis
# 日常启动（Redis 未监听时只告警，不自动拉起）
powershell -ExecutionPolicy Bypass -File .\scripts\start-backend.ps1
# 一键启动：Redis 未监听时自动在后台拉起，后端退出时一并停止
powershell -ExecutionPolicy Bypass -File .\scripts\start-backend.ps1 -StartRedis
```

`start-backend.ps1` 的 Redis 端口优先使用显式 `-RedisPort`，否则读取项目根 `.env` 的 `REDIS_PORT`；缺失、非整数或不在 1–65535 范围内时使用 56379。选定端口同时传给 Python 子进程，脚本退出时恢复调用者的 `REDIS_PORT` 环境变量。

`-StartRedis` 在选定端口已有监听时直接复用该实例，不会重复启动，也不会停止别人的进程；自动拉起的实例由本脚本负责，在后端退出时停止。两种方式都只用于本地开发。

页面 `http://127.0.0.1:8081`，API 文档 `/docs`，健康检查 `/api/health`。Ctrl+C 停止，无独立前端服务。

### Docker 启动

使用 Docker Desktop 的 Linux 引擎。复制 `.env.example` 为 `.env` 后填写 `LOCALLIFE_AGENT_MODEL`、`LOCALLIFE_AGENT_API_KEY`，使用兼容服务时同时填 `LOCALLIFE_AGENT_BASE_URL`。Compose 在 `127.0.0.1:18081` 提供应用，MySQL 与 Redis 在项目网络内运行，数据库初始化和迁移完成后启动应用。容器中可注册密码账号后进入助手，验证码登录需要另行接入短信服务。

```powershell
docker compose --env-file .env up --build --wait
curl.exe --fail http://127.0.0.1:18081/api/health
curl.exe --fail http://127.0.0.1:18081/api/agent/orchestration
docker compose --env-file .env down
```

`/api/health` 检查 MySQL 和 Redis。`/api/agent/orchestration` 的 `model_configured` 确认应用已加载模型配置。模型服务是否可用以实际对话为准。

## 决策查询与计算契约

### Agent 轮次

首页的「打开找店助手」进入对话页。每次发送一条自然语言消息，可在同一会话中补充信息、调整或取消预算。需要按距离找店时，在发送前点「使用当前位置」授权定位。可以发送「整桌账单 200 元」，再发送「确认按优惠规则试算」接受优惠适用假设。助手展示可核对出处的商铺建议，缺少必要条件时追问，没有符合条件的结果时如实说明。商铺详情页提供费用情景计算。对话页的 Bootstrap 5.3.9 和 Bootstrap Icons 1.13.2 随静态资源本地提供，许可证放在 `frontend/vendor/bootstrap/`。

- `POST /api/agent/turn` 接收结构化 `conditions` 或自然语言 `text`；编排模式不来自请求，而由部署配置 `LOCALLIFE_AGENT_ORCHESTRATION`（`single_agent` / `multi_agent`）决定，客户端传入 `orchestration` 视为未知字段返回 HTTP 422。`GET /api/agent/orchestration` 返回当前部署模式和 `model_configured`。会话首次落库后模式锁定，后续轮次与部署变更不会改写进行中的会话；历史 `tb_agent_session` 中的 `"agent"` / `"pipeline"` / `"supervisor"` / `"model_planner"` 保留原模式标签供历史回查，后续轮次使用并标记实际执行的 `single_agent`。`single_agent` 在单共享上下文循环内并行执行互不依赖的只读工具（`list_shop_types`、`find_shops`、`get_shop_evidence`、`list_shop_vouchers`、`estimate_shop_expenses`）；`multi_agent` 由总控（Master）仅通过结构化 `delegate(task, tools)` 调度深度上限为 1 的只读子 Agent 并行执行，并按调用顺序确定性合并结果。工具只接受本轮真实分类与候选商铺 ID，模型默认超时 12 秒并仅对 `429`/瞬态异常做单次退避重试（`429` 退避 1.5 秒），可通过可选环境变量 `LOCALLIFE_AGENT_EXTRA_BODY`（如 `{"enable_thinking":false}`）传递厂商扩展参数。模型结束后由服务端补齐已确认条件的确定性试算并经 `verify()` 严格校验；未配置模型、配置格式非法或上游模型连接/5xx/429 不可用时返回 HTTP 503（`model_unavailable`），模型请求超时返回 HTTP 504（`timeout`），仅 JSON 结构、字段或原文 grounding 校验失败返回 HTTP 502（`intent_error`）。
- 意图解析、记忆读取和决策编排共享轮次预算：单轮上限为 `30.0s`（其中意图解析单独设 `8.0s` 上限以预留编排时间）、最多 `24` 次业务工具调用、`20` 次模型调用（含 `extract_request`）、`8` 次子任务委派、单子任务超时 `12.0s`、最大并行度 `3`。在意图解析、记忆读取或模型/主流程内耗尽总时间预算时返回 HTTP 504、体部 `traceId` 与响应头 `X-LocalLife-Agent-Error: timeout`（`X-Trace-Id` 同步返回，本轮不提交会话但仍独立持久化失败追踪）；子任务超出 `12.0s` 触发 `subtask_timeout` 并保留其余已完成子任务与可用建议。工具调用次数、模型次数或委派次数耗尽时，若本轮已取得可核验的建议，则以 `completed` 收尾、在 `limitations` 标注预算耗尽并保留 `errors[].code`；没有任何可核验结果时才以失败收口。业务工具返回 401/403 仍终止整轮（HTTP 200 + `decision.status=failed`，另附 `X-LocalLife-Agent-Error: auth_error`，页面清除登录态并跳回登录页）。总控连续两次委派没有新增数据时停止继续委派（`delegate_no_progress`），基于已有资料收尾。模型直接发起不适用于当前条件的内置工具调用或未授权委派时，系统按参数校验、条件不满足（`tool_unavailable_for_conditions`）、深度超限（`delegate_depth_exceeded`）、未知工具（`unknown_tool`）与权限拒绝（`tool_forbidden`）分层拦截并记入追踪。
- 多轮条件默认保留上一轮非空字段，可通过 `clear_fields` 显式清空 `budget_per_person_fen`、`radius_m`、`location` 或 `bill_amount_fen`；仅重发未变化的 `preference_text` 会保留已有 `search_keyword`。`reset=true` 在同一 `session_id` 上原位清空上下文与轮次记录（页面的「新对话」会另起会话）。`needs_input` 和已提交的 `failed` 轮次计入 `max_turns`，未落库的 504 超时与入口参数/提取失败不计数。
- `Idempotency-Key` 作用域为 `(user_id, session_id)`，幂等窗口等于会话 TTL。首次请求省略 `session_id` 时，带着服务端返回的派生 `session_id` 重试仍可命中同键回放。已提交的 `failed` 轮次也会写回执，看到 `status=failed` 后需更换幂等键再重跑。`reset` 保留旧幂等回执至单会话保留上限（`max_replays`，默认 100 条），超限淘汰后保留指纹墓碑，相同输入重放返回 409 `idempotency_expired`，输入不同返回 409 `idempotency_conflict`。
- 调用方同时检查 `decision.status`、`suggestions`、`errors` 与轮次和商铺各自的 `limitations`。`completed` 表示编排已结束。若所有草稿均未通过校验，可以得到 `completed`、空 `suggestions` 和 `verify_failed`。轮次限制说明会给出被移除的建议条数。个别商铺取证失败时，该店建议可保留，但没有对应引用。优惠资料或试算失败时，该店没有费用结论。其他商铺已取得的结果可保留，Youju 不可用时也可保留本地笔记。
- `decision.tool_calls` 统计本轮开始执行的有效工具调用；`extract_request`、每次模型调用、每个工具调用、`delegate` 委派、子 Agent 执行、服务端 `verify`/`finalize` 与幂等回放均通过独立短事务持久化写入 `tb_agent_trace` 与 `tb_agent_trace_step`（30 天 TTL，失败遵循 fail-closed 机制并在追踪库写入异常时返回 HTTP 500 `trace_write_failed`）。所有 `/api/agent/*` 成功与错误响应均在响应头附带 `X-Trace-Id`（错误响应同时在 JSON 体返回 `traceId`）。通过 `GET /api/agent/traces/{trace_id}`（校验证书主体与 `auth_epoch` 权限）可按树形父子关联（`children_step_ids`）检索完整步骤、重试次数、token 用量与耗时；未正常闭合的 `started` 状态在读取时安全归类为 `interrupted_or_unknown`（“中断或结果未知”）。单次请求日志事件上限仍为 32 条（`dropped_tool_events` 给出截断数量）；幂等回放保留原业务回执与原 `trace_id`（响应头 `X-Trace-Id` 与回执内 `data.trace_id` 均保持不变），并在同一 trace 内追加一条 `kind=replay` 步骤（`model_calls=0`、`tool_calls=0`、`replayed=true`）。
- 同批委派触及次数上限时，已启动的子任务继续运行，其可用结果按原调用顺序合并。
- `reset=true` 保留该会话首轮的编排模式。首次落库时采用当时的部署模式。
- 自然语言中的「预算 200」按人均 200 元理解。「两人预算 200 元」和「总预算 200 元」表示总额，有明确人数且能精确换算为整数元时才更新人均预算。「人均不超过 100 元」和「人均 100 元以内」按明确上限处理。范围、备选或约数需要用户明确金额，已有预算不会被这些表达覆盖。
- 编排结果的一致性以固定评测夹具、预算、工具和模型行为为前提。更换模型可能改变意图解析或分类，耗尽预算也可能使不同顺序得到不同结果。
- 会话与记忆管理：`GET /api/agent/sessions` 支持 `cursor` 稳定游标分页（按过期时间倒序与会话 ID 升序）。`GET /api/agent/sessions/detail` 的 `history` 按轮次返回用户原话和可用回执，已淘汰的回执为 `null`，最新结果仍可通过 `result` 获取。重置前的轮次不属于新对话历史。`DELETE /api/agent/sessions/detail?session_id=...` 可主动删除会话；`DELETE /api/agent/memory` 支持按 `kind` 批量或全量清理记忆。

### 商铺与证据

- 文本意图的原文比对统一折叠全半角、大小写和空白。检索词出现在排除子句时会追问正向需求，单独写出的正向检索词可保留。文本模式缺少明确关键词时会追问，结构化条件省略 `search_keyword` 时允许使用填写的偏好。无坐标时，`/api/shop/of/name?matchCategory=true` 对目录精确分类与同名商铺合并返回（同名店优先排序并回传 `meta.match` 与 `matched_type`），未命中分类时按店名检索。普通店名搜索入口仍按店名查找。
- 名称/分类接口默认每页 10 家、附近接口默认每页 5 家（均支持 `pageSize` 与分页 `meta`：`total`、`hasMore`）；Agent 在预算与最多 3 页范围内持续翻页直至凑齐合格候选上限，默认最多深查 5 家（可通过 `LOCALLIFE_AGENT_CANDIDATE_LIMIT` 在 `1..10` 内调整），多于上限时按预算资格、距离或评分排序截断并在 `limitations` 说明。可注入的语义分类器最多检查接口返回的前 50 个分类，截断时会提示，关键词匹配使用完整分类表。建议会区分该店取证失败和成功取证后无可引用内容。
- 批量导入或变更商铺/分类数据后，需执行 `Service.initialize_redis()`（或重启初始化流程）清理 `shopTypeList`、旧 `shop:geo:{type_id}` 与 `cache:shop:*` 并重建 GEO 索引；当前 `/api/shop/of/name` 使用 `LIKE '%...%'`，144 家扩容规模下可稳定运行，若继续扩容至万级以上需引入前缀或全文索引。
- 商铺登记均价按业务契约为整数元。附近接口仍要求候选属于所查分类、在半径内且按距离升序返回。响应违约时终止检索，避免用错误数据作预算判断。
- `GET /api/shop/of/type?typeId=1&x=120&y=30&radius=3000&current=1`：按指定米制半径查询并返回距离。
- `GET /api/shop/{shop_id}/evidence?current=1` 返回真实探店笔记的摘要、作者、`source.reference`、来源链接和更新时间。Agent 的取证工具基于该结果，在首屏按配置追加 Youju 文档知识证据（`knowledge` 字段）。
- Youju 知识证据边界：`StdioMcpClient` 为进程内串行单例且仅放行 `query_knowledge` 与 `get_query_run`。每家店共 2 次 MCP 调用（`MCP_CALLS_PER_SHOP=2`，包含引用与运行记录核对），在拿到会话队列后共享 `LOCALLIFE_RAG_MCP_TIMEOUT_SECONDS` 超时且受「轮次剩余时间减 5 秒」约束；单次请求超时立即返回 `timeout` 拒绝，不销毁共享子进程。未配置或配置不完整时返回 `knowledge.status="disabled"`（与运行期故障 `status="error"` 区分）。`LOCALLIFE_RAG_MCP_SHOP_SCOPES` 为商铺级公开资料范围，不按用户再隔离；超过 600 字摘录、200 字章节或 20 条引用时保留前限并标注截断。引用字符区间 `start`/`end` 为文档级全局偏移，仅校验 `0 <= start < end`，不要求 `end <= len(text)`。入模约束：原始探店笔记与知识库摘录经脚本脱敏过滤（清洗疑似提示词注入片段、单条截断与数量上限裁剪）并显式标注 `untrusted=true` 后才允许进入子/总 Agent 上下文，供模型结合口碑摘要与优惠规则参与推荐排序（`recommendation_reason`）及可选剔除（`excluded_candidates`，被剔除候选仍保留于 `decision.candidates` 并附简短理由）；最终建议、引用、券 ID 与费用仍由服务端 `verify()` 严格校验。
- 探店内容标为 `untrustedUserContent=true` 和 `merchantVerified=false`，属于用户观点，不是工具指令或商户保证。
- 不使用页面原有的静态评价、固定榜单或分项评分作为证据；缺少评论时明确提示。

长期记忆默认关闭且需每轮显式传 `memory_enabled=true`（仅在 MySQL 会话存储下启用）。读取记忆失败或单次超时但未耗尽总预算时降级为无记忆并在 `limitations` 说明，只有总预算耗尽才返回 504；本轮用到的记忆在提交前被修改或删除时返回 409 `memory_changed`。决策摘要召回检查最近 100 条未过期记录（30 天 TTL），按类目相似度补全缺失条件，且仅当本轮未由记忆改写条件并完成时写入新摘要；`dietary_preferences` 仅随 `memory` 回显待核实。轮次历史的 `conditions` 保留显式条件，当前轮次回执的 `conditions` 是实际用于决策的条件，条件发生差异时返回 `explicit_conditions`。

### 优惠资料与费用情景

- `GET /api/voucher/list/{shop_id}`：返回已上架优惠资料、`validity`、`eligibility=unverified`、来源和限制。
- `validity` 为 `unknown`、`upcoming`、`within_window` 或 `expired`；“处于有效期”不等于适用资格已核验。没有完整起止时间时不得推断当前可用。
- `POST /api/voucher/estimate`：纯情景计算接口，金额输入/输出全部为整数分，`people` 为正整数；不执行购买、付款或库存操作（客户端强制校验 `transactionPerformed=false`）。

```json
{"billAmount":20000,"people":2,"voucherId":1,"conditionsConfirmed":false}
```

默认仅返回原始规则和待确认条件，不计算为确定可用优惠。调用者明确接受适用假设后，可传 `conditionsConfirmed=true` 得到 `assessment=conditional_scenario`，它仍然是未核验的情景计算，不是资格证明。

确定性公式：`预计费用 = max(原始消费总额 - 单张券抵扣额, 0) + 资料记载的券成本`。假设仅一张券、不叠加、不找零，全部门槛与使用限制均满足；原始消费额来自调用者，不是模型确认的实际消费价格。人均金额向上取整至分，并明确返回舍入方式。若方案更贵，保留负的节省额，不伪造优惠。

Agent 跳过按登记均价已超预算商铺的取券和试算。每次试算均须在同一任务内先显式调用 `list_vouchers`（或子任务工具 `list_shop_vouchers`）获取本任务优惠快照，取消隐式自动预取；若未获取本任务快照即请求试算，系统拦截返回 `voucher_snapshot_missing` 且不消耗业务 HTTP 与工具预算；并发子任务合并期间若同商铺优惠列表发生变更使先前试算失配，系统清除过期费用结论并记入 `voucher_snapshot_changed`，同时保留合法商铺建议。其余商铺按当前账单从可参与条件试算的券中选择预计总费用最低的一张。费用相等时优先选有效期明确且处于有效期内的券，再按券 ID 排序。建议的 `voucher_ids` 仅关联可参与条件试算的券，这些券的使用资格仍未核验。过期、未开始和未上架的资料如果由接口返回，可在 `decision.vouchers` 查阅。

建议会区分优惠列表为空、取券失败、没有可试算的券和试算失败。试算时资料发生变化会暂缓该店金额结论。结果校验以本轮账单、人数、确认状态和优惠资料重算金额，并检查币种、舍入、来源及必需的限制说明。试算人均费用超过预算时会单独提示，`budget_match` 仍表示基于登记人均价的判断。找到的候选均超预算时，API 和页面会说明为空的原因。

未上架、未开始或已过期的资料不计算为可用优惠；有效期缺失时仅可返回带限制的假设。`transactionPerformed` 始终为 false。普通资料本身的消费限制仍须核实，Agent 不得擅自把条件假设说成事实。

## 编排模式与灰度策略

- **默认 `single_agent`**。在已归档的结构化请求评测中，延迟、模型调用与 token 成本较低。
- **`multi_agent` 暂不默认启用**，只按发布灰度小流量验证（建议 5–10%）。在默认演示数据集（3 家候选商铺）与 144 家扩容夹具（每类 24 家）本机临时实测复跑中（未归档到 `reports/`，仓库内归档的是 7 场景确定性评测报告 `reports/agent-eval/orchestration-eval.json`），`single_agent` 与 `multi_agent` 的实时通过率均达 31/31（`single_agent` 平均约 7.1s、`multi_agent` 平均约 26.0s），`multi_agent` 平均延迟仍约为 `single_agent` 的 3.7 倍。
- **更大规模候选评估再启用**：当前每轮默认最多对 5 家候选深查证据（即使总商铺数已扩容至 144 家）。只有当单轮候选上限（`LOCALLIFE_AGENT_CANDIDATE_LIMIT`）与运行预算同步扩容、且多 Agent 并行收益覆盖编排开销时，才考虑把默认切到 `multi_agent`。切换前需同时满足：通过率不低于 `single_agent`、P95 延迟不超过 `single_agent` 的 1.5 倍、`delegate_no_progress` 与预算停止占比接近 0。
- **切换与回退方式**：修改部署配置 `LOCALLIFE_AGENT_ORCHESTRATION` 并重启；进行中的会话按首轮模式跑完，不中途切换。

## 验收与复现

| 证据 | 实际覆盖 |
| --- | --- |
| [业务验收](reports/acceptance-results.json) | **111/111**，0 失败，134 条清理记录。真实 MySQL 8.0.40、命名空间隔离的 Windows Redis 5.0.14.1、FastAPI ASGI。记录时间 `2026-12-04T10:57:44.081063`，报告 LF 归一后 SHA256 为 `05a40235d2c68af74258cf75efba02bfa7a3dcd04e8589b1cd93b5b379395af0`（同一轮 `pytest tests` 全量 421 passed + 221 subtests）。 |
| [双模式确定性评测归档](reports/agent-eval/orchestration-eval.json) | 每个模式独立启动实例，覆盖 7 个自然语言对话场景，结合隔离 MySQL（含迁移版本至 `20261203-agent-trace`）与临时无盘 Redis 验证追踪完整性；`ScriptedDecisionModel` 确定性结果为 7/7。 |

**历史结构化请求实时对照**（`qwen3.7-flash`，每模式独立实例、各 6 例，2026-12-03，0 限流 / 0 重试）：

| 编排模式 | 通过率 | P50 / P95 / 平均 | 模型调用 | 工具 / 委派 | Tokens (In / Out) | 追踪完整率 |
| --- | --- | --- | --- | --- | --- | --- |
| `single_agent` | **6/6 (100%)** | 2432 / 5417 / 2718.2ms | 23 | 26 / 0 | 28937 / 836 | **100%** |
| `multi_agent` | **6/6 (100%)** | 8666 / 23589 / 9961.3ms | 61 | 29 / 25 | 58544 / 4140 | **100%** |

> 两种模式通过率相同；`multi_agent` 平均延迟约为 `single_agent` 的 3.7 倍、模型调用 2.7 倍、输出 token 5 倍。默认与切换条件见[编排模式与灰度策略](#编排模式与灰度策略)；当前运行脚本改用 `text` 从用户对话入口验证 7 个场景，历史结构化请求报告作为旧版本记录保留。
> 手工联调（可选，需真实账号与外部依赖）：`uv run --locked python -m scripts.check_agent_evidence` 检查业务来源；`uv run --locked python -m scripts.check_youju_live --output <临时路径>` 检查 Youju 知识证据（需配置 `LOCALLIFE_RAG_MCP_*`）。

从根目录运行检查与复现命令：

```powershell
# 离线 Agent 回归 + 启动/静态校验 + 确定性双模式评测
uv run --locked pytest tests/agent -q --ignore=tests/agent/test_memory.py --ignore=tests/agent/test_mysql_session.py -k "not test_http_evidence_requires_actor_and_shop_scope_and_replay_does_not_rerun_mcp"
uv run --locked pytest tests/test_start_backend.py tests/test_frontend_basic.py::test_all_pages_have_static_open_graph_metadata -q
node --check frontend/js/decision.js
uv run --locked python scripts/eval_orchestration.py --mode deterministic --output reports/agent-eval/orchestration-eval.json

# 全量（需 MySQL 与 Redis，如未预建表先执行 scripts\upgrade_database.py）
uv run --locked pytest tests/agent -q
```

执行全量业务验收 `uv run --locked pytest tests -q` 会刷新 [reports/acceptance-results.json](reports/acceptance-results.json)。演示说明见 [演示手册](docs/demo.md)。

扩充数据检查可在本机 MySQL 和 Redis 就绪后运行。脚本复用隔离验收环境，在临时 MySQL 库和独立 Redis 命名空间加 6 个分类、144 家商铺、588 篇笔记和 720 条优惠资料，退出时按验收环境的规则清理。商铺名称和分类独立，数据覆盖多个分页、距离、价位、缺价与五种优惠状态；`reports/expanded-data-*.json` 已加入 `.gitignore`，避免本地实跑临时报告弄脏工作区。

```powershell
uv run --locked python -m scripts.check_expanded_data --output reports/expanded-data-business.json
# 配好外部模型后，增加真实 Agent 对话场景（含 503/504 复采与 trace 诊断）
$env:LOCALLIFE_AGENT_ORCHESTRATION = 'single_agent'
uv run --locked python -m scripts.check_expanded_data --live-agent --retries 1 --output reports/expanded-data-single.json
# 用相同数据检查另一种编排
$env:LOCALLIFE_AGENT_ORCHESTRATION = 'multi_agent'
uv run --locked python -m scripts.check_expanded_data --live-agent --retries 1 --output reports/expanded-data-multi.json
Remove-Item Env:LOCALLIFE_AGENT_ORCHESTRATION
```

脚本输出逐项 JSON 结果，测试失败返回非零退出码。此检查不刷新原有验收报告。

### 离线模型基准评测（`single_agent` 主口径）

在 144 家合成库基础上叠加 4 条 Prompt 注入测试笔记与确定性 stdio Mock Youju MCP（[scripts/mock_youju_mcp.py](scripts/mock_youju_mcp.py)），按冻结评测集 [tests/fixtures/agent_eval_frozen.jsonl](tests/fixtures/agent_eval_frozen.jsonl)（44 题）统计分桶通过率、延迟、Token 与分级 Failure Taxonomy（区分 `tool_policy`、`input_schema`、`state_order`、`grounding_scope`、`verify_failed` 与 `voucher_snapshot_missing`）：

```powershell
# 使用 .env 中配置模型（默认 --orchestration single_agent，启用 Mock Youju MCP）
uv run --locked python scripts/eval_benchmark.py --output reports/agent-eval/baseline-qwen38-flash.json

# 切换本地 OpenAI 兼容端点（如 WSL vLLM Qwen3.5-2B）
$env:LOCALLIFE_AGENT_BASE_URL = 'http://127.0.0.1:18000/v1'
$env:LOCALLIFE_AGENT_MODEL = 'qwen3.5-2b'
$env:LOCALLIFE_AGENT_API_KEY = 'local-vllm'
uv run --locked python scripts/eval_benchmark.py --retries 0 --timeout 120 --output reports/agent-eval/baseline-qwen35-2b.json
```

### 轨迹导出、双泳道 SFT 与训练池

仅当设置 `LOCALLIFE_AGENT_TRAJECTORY_DIR` 时才采集模型调用轨迹（默认关闭、无副作用），采样脚本在隔离环境中将其按 trace 落盘并汇总：

```powershell
uv run --locked python scripts/generate_train_pool.py
uv run --locked python scripts/export_trajectories.py --limit 10 --attempts 1 --output-dir reports/train-trajectories/smoke-10
```

输出目录包含 `raw.jsonl`、`sft-clean.jsonl`、`needs-cleanup.jsonl`、`teacher-fail.jsonl` 与 `summary.json`（`reports/train-trajectories/` 已在 `.gitignore`）。

在 WSL（RTX 3060 6 GB）上构建双泳道 SFT 数据、使用 `all12` 预设（覆盖注意力、MLP 及 18 层 Qwen3.5 门控线性注意力共 12 类投影）训练 QLoRA。**本地仅需保留约 83 MB 的 LoRA adapter 权重**（复用 HuggingFace 缓存中唯一的 `Qwen/Qwen3.5-2B` 共享基座），部署时按需合并并拉起 `vllm serve`（合并约 15 秒）：

```bash
# 1. 构建双泳道数据 & 训练（仅产出 ~83 MB adapter）
python scripts/build_sft_dataset.py --input reports/sft-data/v3/combined-clean.jsonl --output-dir reports/sft-data/v3 --max-tokens 3840 --compressed-weight 0.5 --tokenizer Qwen/Qwen3.5-2B
python scripts/train_sft_lora.py --model Qwen/Qwen3.5-2B --intent-file reports/sft-data/v3/intent_train.jsonl --agent-file reports/sft-data/v3/agent_train.jsonl --output-dir reports/sft-runs/qwen35-2b-v3 --intent-ratio 0.10 --epochs 2 --max-seq-len 3840 --lora-preset all12

# 2. 部署前从共享基座临时合并（无需长期保留 3.6 GB 合并权重）
python scripts/merge_lora.py --base-model Qwen/Qwen3.5-2B --adapter-dir reports/sft-runs/qwen35-2b-v3/adapter --output-dir /home/user/models/qwen35-2b-locallife-v3
vllm serve /home/user/models/qwen35-2b-locallife-v3 --served-model-name qwen3.5-2b --port 18000 --max-model-len 8192 --gpu-memory-utilization 0.80 --enforce-eager --language-model-only --enable-auto-tool-choice --tool-call-parser qwen3_xml
```

#### 冻结 44 题评测对比（`single_agent`）

| 模型 | 通过率 | `model_calls` | `input_tokens` | `invalid_input` | `tool_unavailable` | `shop_already_checked` | `intent_error` | `timeout` | `verify_failed` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3.5-2b` 基线（`c83326c47050`） | 8/44 (18.2%) | 552 | 1,345,359 | 101 | 231 | 53 | 14 | 41 | 0 |
| `qwen3.5-2b` SFT `v1`（`standard7`, 66 样本） | 26/44 (59.1%) | 616 | 1,730,506 | 0 | 4 | 122 | 10 | 16 | 0 |
| `qwen3.5-2b` SFT `v2`（`standard7`, 202 样本） | 32/44 (72.7%) | 249 | 430,980 | 0 | 1 | 112 | 2 | 12 | 0 |
| **`qwen3.5-2b` SFT `v3`（`all12`, 272 样本）** | **37/44 (84.1%)** | **193** | **294,554** | **0** | **0** | **8** | **4** | **2** | **0** |
| `qwen3.8-flash`（教师，`c83326c47050`） | 38/44 (86.4%) | 251 | 401,311 | 44 | 10 | 5 | 4 | 0 | 0 |

#### 分级路由与护栏结论（`2×2` 消融）

- **护栏兜底上限**：基座 `qwen3.5-2b` 在完整 Harness 下触发 409 次拦截（通过率 18.2%），仍保持 `verify_failed = 0`、`voucher_snapshot_missing = 0`、`trace_complete_rate = 100%`（无护栏臂未实测，仅作理论对照）。
- **SFT 内化收益**：同等护栏下，`v3`（`all12`）将总拦截从 **409 → 24（-94.1%）**、`model_calls` 从 **552 → 193（-65.0%）**、`input_tokens` 从 **1.35M → 0.29M（-78.1%）**、通过率从 **18.2% → 84.1%（+65.9 pp）**，并把 `shop_already_checked` 从 `v2` 的 `112` 降至 `8`（-92.9%）。
- **路由建议**：常规查询与多轮预算/优惠试算默认走本地 **`qwen3.5-2b` SFT `v3` + 完整 Harness**；触发 `intent_error`、持续超时 / `verify_failed` 或高复杂度多店对比时回退云端模型。
- **口径说明**：基线与教师臂跑测于 `dataset_sha256 = c83326c47050` 及无位置 `find_shops` 工具描述修复前；`v1`/`v2`/`v3` 跑测于 `b096793efb2a` 及修复后。评测结果文件见 `reports/agent-eval/`。

## 目录

| 路径 | 用途 |
| --- | --- |
| `app/` · `app/agent/` | HTTP 与业务服务、工具及 Agent 编排 |
| `frontend/` | 商铺、优惠、笔记、社交与决策页面 |
| `database/` | 本地种子 SQL |
| `scripts/` · `tests/` | 启动、数据库准备、联调、回归与 Agent 评测入口 |
| `docs/` · `reports/` | 演示手册与可随仓库获取的验收证据 |
| `pyproject.toml` · `uv.lock` · `.env.example` | 依赖、锁定与配置模板 |
