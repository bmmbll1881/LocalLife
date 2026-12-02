# LocalLife｜本地生活决策 Agent

根据位置、预算和用餐人数找店，结合探店笔记与优惠规则比较预计费用。用户可以在同一会话中调整条件，结果附商铺、笔记、优惠或文档来源。

**Python · FastAPI · LangGraph · MySQL · Redis**

[看演示](docs/demo.md#快速预览) · [本地运行](#本地运行) · [验收与复现](#验收与复现)

## 演示结果

| 输入或故障 | 可观察结果 |
| --- | --- |
| 两人用餐，人均预算从 100 元降至 50 元 | 保留用餐人数。登记均价 60 元的店退出推荐，缺价商铺仍标为待确认。 |
| 对 200 元账单试算，并确认优惠适用假设 | 在演示夹具中返回总额 190 元、人均 95 元，同时给出优惠来源和适用条件。 |
| 规划器返回非法内容或调用失败 | 两种注入故障均采用 Supervisor 的默认专家顺序。在固定夹具、预算和工具下，业务结果与基线一致，会话轮次只保存一次。 |

预算和回退使用本地隔离的 MySQL、Redis 与固定测试资料。[预算报告](reports/demo/budget.json) · [回退报告](reports/demo/planner-fallback.json)

## 调用链

```mermaid
flowchart LR
    U["用户需求或预算调整"] --> S["有界编排（默认单共享上下文循环）"]
    S --> T["商铺发现 · 口碑取证 · 优惠试算 · 结果校验"]
    T --> O["带来源的建议"]
    S --> M["MySQL 会话与幂等回执"]
    T --> Y["Youju 文档证据（stdio MCP）"]
```

[有据 Youju 项目](https://github.com/bmmbll1881-creator/traceable-kb-qa)提供可回查的文档证据和问答运行记录。

## 已实现能力

- **有界编排**。页面和 API 默认走固定控制流的 `pipeline`，依次处理需求、发现商铺、获取口碑、试算优惠并校验结果。六个只读工具共享调用次数和时间预算，多专家模式另受委派次数限制。`supervisor` 与 `model_planner` 可按请求切换，供评测对照。规划器只能决定口碑取证和优惠试算的先后顺序，工具选择、用户条件和最终校验仍由代码控制。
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

将 Redis 5.0.14.1 Windows 版安装在仓库外，例如与 LocalLife 同级的 `dev-services/redis`。两个 PowerShell 启动脚本按 `-RedisServer` 参数 → 进程环境变量 `LOCALLIFE_REDIS_SERVER` → 同级 `dev-services/redis/redis-server.exe` → PATH 中的 `redis-server.exe` 查找程序。容量检查 `scripts/check_step13_capacity.py` 使用相同的环境变量、同级目录和 PATH 顺序。使用自定义安装路径时，在运行前设置 `$env:LOCALLIFE_REDIS_SERVER = 'C:\Redis\redis-server.exe'`。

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
| `LOCALLIFE_AGENT_MODEL` | 可选，Agent 模型名。与 API Key 同时配置可启用文本意图解析和实验规划器 |
| `LOCALLIFE_AGENT_API_KEY` | 可选，Agent 模型密钥；只写入本机 `.env`，不提交仓库 |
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

使用 Docker Desktop 的 Linux 引擎。Compose 在 `127.0.0.1:18081` 提供应用，MySQL 与 Redis 在项目网络内运行，数据库初始化和迁移完成后启动应用。

```powershell
docker compose --env-file .env.example up --build --wait
curl.exe --fail http://127.0.0.1:18081/api/health
docker compose --env-file .env.example down
```

## 决策查询与计算契约

### Agent 轮次

- `POST /api/agent/turn` 的文本意图解析需要模型。未配置模型时，`text` 和显式选择的 `model_planner` 返回 HTTP 503。意图提取失败返回 HTTP 502。结构化 `conditions` 可通过 `pipeline` 或 `supervisor` 使用。当前 HTTP 入口对商铺分类采用关键词匹配。决策层可注入依赖模型的语义分类器，调用失败且还有时间时回退到关键词匹配。规划输出无效或调用失败且还有时间时，Supervisor 继续按默认顺序执行。
- 意图解析、记忆读取和决策图共享轮次时间预算。服务自身在意图解析、记忆读取或决策图内耗尽该预算时返回 HTTP 504 和 `X-LocalLife-Agent-Error: timeout`，本轮未保存，服务不续时或降级重跑；决策图在预算内返回有效结果后不再因收尾耗时丢弃。会话锁等待、取消后的资源清理和最终保存可能增加 HTTP 响应时间。页面保留输入，用户可调整后重新提交。网络中断或没有该错误标识的网关 504 可能发生在保存之后，页面保留原幂等键以找回回执。工具调用次数、专家委派次数耗尽或业务工具返回 401/403 时，本轮以失败收口并清空部分建议（HTTP 仍为 200，查看 `decision.status=failed` 与 `errors[].code`；其中工具鉴权失败另附 `X-LocalLife-Agent-Error: auth_error`，页面自动清除登录态并跳回登录页）。
- 多轮条件默认保留上一轮非空字段，可通过 `clear_fields` 显式清空 `budget_per_person_fen`、`radius_m`、`location` 或 `bill_amount_fen`；仅重发未变化的 `preference_text` 会保留已有 `search_keyword`。`reset=true` 在同一 `session_id` 上原位清空上下文与轮次记录（页面的「开始新会话」会另起新会话）。`needs_input` 和已提交的 `failed` 轮次计入 `max_turns`，未落库的 504 超时与入口参数/提取失败不计数。
- `Idempotency-Key` 作用域为 `(user_id, session_id)`，幂等窗口等于会话 TTL。首次请求省略 `session_id` 时，带着服务端返回的派生 `session_id` 重试仍可命中同键回放。已提交的 `failed` 轮次也会写回执，看到 `status=failed` 后需更换幂等键再重跑。`reset` 保留旧幂等回执至单会话保留上限（`max_replays`，默认 100 条），超限淘汰后保留指纹墓碑，相同输入重放返回 409 `idempotency_expired`，输入不同返回 409 `idempotency_conflict`。
- 调用方同时检查 `decision.status`、`suggestions`、`errors` 与轮次和商铺各自的 `limitations`。`completed` 表示编排已结束。若所有草稿均未通过校验，可以得到 `completed`、空 `suggestions` 和 `verify_failed`。轮次限制说明会给出被移除的建议条数。个别商铺取证失败时，该店建议可保留，但没有对应引用。优惠资料或试算失败时，该店没有费用结论。其他商铺已取得的结果可保留，Youju 不可用时也可保留本地笔记。
- `decision.tool_calls` 统计本轮开始执行的工具调用（`estimate_expense` 缺少优惠快照时会先经 `list_vouchers` 单独计数并追踪）。逐次查看时用响应的 `X-Trace-Id` 查服务端 `TurnTrace` 日志。日志包含脱敏后的工具名、来源（`source`: `business` 或 `knowledge`）、耗时和错误码，也可能记录被拒绝的调用尝试（如参数校验失败 `invalid_input`）。每个请求最多保留 32 条工具事件，`dropped_tool_events` 给出截断数量。幂等回放沿用原回执的计数，而这次请求的追踪是新记录。
- 编排结果的一致性以固定评测夹具、预算、工具和模型行为为前提。更换模型可能改变意图解析或分类，耗尽预算也可能使不同顺序得到不同结果。
- 会话与记忆管理：`GET /api/agent/sessions` 支持 `cursor` 稳定游标分页（按过期时间倒序与会话 ID 升序），`GET /api/agent/sessions/detail` 仅返回当前最新一轮完整结果（`TurnRecord` 不保存每轮 `memory` 与追踪明细），`DELETE /api/agent/sessions/detail?session_id=...` 可主动删除会话；`DELETE /api/agent/memory` 支持按 `kind` 批量或全量清理记忆。

### 商铺与证据

- 文本意图的原文比对统一折叠全半角、大小写和空白。检索词出现在排除子句时会追问正向需求，单独写出的正向检索词可保留。文本模式缺少明确关键词时会追问，结构化条件省略 `search_keyword` 时允许使用填写的偏好。无坐标且已有明确检索词时直接按名称检索。
- 默认仅评估当前接口页的前五家，多于五家时结果会标明截断。可注入的语义分类器最多检查接口返回的前 50 个分类，截断时会提示，关键词匹配使用完整分类表。建议会区分该店取证失败和成功取证后无可引用内容。
- 商铺登记均价按业务契约为整数元。附近接口仍要求候选属于所查分类、在半径内且按距离升序返回。响应违约时终止检索，避免用错误数据作预算判断。
- `GET /api/shop/of/type?typeId=1&x=120&y=30&radius=3000&current=1`：按指定米制半径查询并返回距离。
- `GET /api/shop/{shop_id}/evidence?current=1`：返回真实探店笔记的摘要、作者、`source.reference`、可查看的来源链接和更新时间。仅 `current=1` 时会合并 Youju 文档知识证据（`knowledge` 字段）。
- Youju 知识证据边界：`StdioMcpClient` 为进程内串行单例且仅放行 `query_knowledge` 与 `get_query_run`。每家店共 2 次 MCP 调用（`MCP_CALLS_PER_SHOP=2`，包含引用与运行记录核对），在拿到会话队列后共享 `LOCALLIFE_RAG_MCP_TIMEOUT_SECONDS` 超时且受「轮次剩余时间减 5 秒」约束；单次请求超时立即返回 `timeout` 拒绝，不销毁共享子进程。未配置或配置不完整时返回 `knowledge.status="disabled"`（与运行期故障 `status="error"` 区分）。`LOCALLIFE_RAG_MCP_SHOP_SCOPES` 为商铺级公开资料范围，不按用户再隔离；超过 600 字摘录、200 字章节或 20 条引用时保留前限并标注截断。引用字符区间 `start`/`end` 为文档级全局偏移，仅校验 `0 <= start < end`，不要求 `end <= len(text)`。硬约束：探店笔记与知识库摘录正文不进入 `ModelPlanner` 与 `SemanticCategoryMapper` 等模型提示词。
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

Agent 跳过按登记均价已超预算商铺的取券和试算。其余商铺只读取一次优惠页，按当前账单从可参与条件试算的券中选择预计总费用最低的一张。费用相等时优先选有效期明确且处于有效期内的券，再按券 ID 排序。建议的 `voucher_ids` 仅关联可参与条件试算的券，这些券的使用资格仍未核验。过期、未开始和未上架的资料如果由接口返回，可在 `decision.vouchers` 查阅。

建议会区分优惠列表为空、取券失败、没有可试算的券和试算失败。试算时资料发生变化会暂缓该店金额结论。结果校验以本轮账单、人数、确认状态和优惠资料重算金额，并检查币种、舍入、来源及必需的限制说明。试算人均费用超过预算时会单独提示，`budget_match` 仍表示基于登记人均价的判断。找到的候选均超预算时，API 和页面会说明为空的原因。

未上架、未开始或已过期的资料不计算为可用优惠；有效期缺失时仅可返回带限制的假设。`transactionPerformed` 始终为 false。普通资料本身的消费限制仍须核实，Agent 不得擅自把条件假设说成事实。

## 验收与复现

| 证据 | 实际覆盖 |
| --- | --- |
| [业务验收](reports/acceptance-results.json) | **111/111**，0 失败，133 条清理记录。真实 MySQL、命名空间隔离的 Windows Redis、FastAPI ASGI。记录时间 `2026-12-02T14:43:09.147476`，报告 LF 归一后 SHA256 为 `bef67e38b0c2815ac0ada964d8b74cba8f41fbedc00a543b8dc0664d42b9f29a`。 |
| [golden](reports/agent-eval/golden.json) · [safety](reports/agent-eval/safety.json) | 30/30 和 20/20。两种编排的预算、证据、金额、身份隔离和工具权限。仓库门禁见 [Agent 评测工作流](.github/workflows/agent-eval.yml)。 |
| [topology](reports/agent-eval/topology.json) · [recovery](reports/agent-eval/recovery.json) | 4/4 和 16/16，覆盖专家交接与真实存储上的轮次恢复、幂等回放。 |
| [规划器 A/B](reports/agent-eval/step11-planner-offline.json) | 44 用例 × 3 次重复、单编排 132 run。稳定通过率同为 1.0，新增场景提升 0.0pp 未达 5pp 门槛（工具调用比 1.0），判定保留确定性编排。离线 B 组使用脚本化模型。 |
| [本轮预算演示](reports/demo/budget.json) · [规划器回退](reports/demo/planner-fallback.json) | 2026-12-02 本机复跑。隔离 MySQL 与 Redis 上分别验证两种编排的预算调整，另以故障注入验证 TCP HTTP 回退。 |
| [业务来源冒烟](reports/agent-evidence-smoke.json) | 非空真实探店来源与匿名访问保护。 |

从根目录运行 `uv run --locked pytest tests/agent -q` 可做 Agent 定向回归。执行全量业务验收 `uv run --locked pytest tests -q` 会刷新业务验收报告。演示命令和可展示字段见 [演示手册](docs/demo.md)。

## 目录

| 路径 | 用途 |
| --- | --- |
| `app/` · `app/agent/` | HTTP 与业务服务、工具及 Agent 编排 |
| `frontend/` | 商铺、优惠、笔记、社交与决策页面 |
| `database/` | 本地种子 SQL |
| `scripts/` · `tests/` | 启动、数据库准备、联调、回归与 Agent 评测入口 |
| `docs/` · `reports/` | 演示手册、可随仓库获取的验收与历史证据 |
| `pyproject.toml` · `uv.lock` · `.env.example` | 依赖、锁定与配置模板 |
