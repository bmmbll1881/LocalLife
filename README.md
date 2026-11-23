# LocalLife

**基于 FastAPI 与 LangGraph 的本地生活智能决策助手**

主流程：**用户描述需求 → 检索商铺 → 整理口碑证据 → 比较优惠规则与预计费用 → 给出可追溯建议 → 多轮调整。**

README 是唯一项目主文档，统一维护范围、运行方式、验收、规划和 TODO；AGENTS.md 只保留开发执行约定。

## 项目定位

面向后端与 AI 应用岗位的面试展示项目：以可运行的本地生活业务为底座，展示 **LangGraph 编排、Supervisor 多 Agent、结构化工具调用与可追溯证据**，以及多轮会话恢复、长期记忆和 Agent 评测。

- **已经落地**：FastAPI 业务与静态前端；只读 LangGraph 决策流水线；Supervisor + 四专家 Agent、结构化 handoff、状态切片隔离、最大委派深度 1 与共享 handoff 预算；工具调用次数、截止时间与并发共享预算；六类结构化业务工具；严格输出契约与引用校验；整数金额的确定性费用情景；可选的模型需求提取与语义分类（未配置或失败时退回关键词匹配并标注限制）；P1 鉴权失败传播与数值原文依据校验；带认证的 HTTP 多轮会话、MySQL 轮次级恢复、工具允许列表及每轮安全追踪；Agent 单测与全量回归。
- **后续验收重点**：目标负载与备份恢复演练、节点级恢复与观测、模型账单核对。
- **设计参考**：LangGraph 的 supervisor/checkpointer 示例、OpenAI Agents SDK 的 agents-as-tools、Anthropic 的多 Agent 研究系统、Temporal 的 durable execution。只借鉴编排、状态、记忆与评测模式，不照搬交易链路或通用 Agent 平台。
- **工程边界**：不执行交易；用户笔记和外部文本是不可信资料；费用只做确定性整数计算；未实现项在本 README 中保持未完成标记。

## 范围与当前状态

保留商铺、位置、探店笔记、优惠资料查询及用户与社交基础；新增有来源的口碑证据接口和确定性费用情景计算，并用 LangGraph 串起只读决策流水线；第 3 步加入可选的模型需求提取与语义分类，并为第 4 步的 Supervisor 多 Agent 提供业务与编排基础。

**项目不包含任何交易执行。** 秒杀下单、库存预扣、订单消费、订单结果/补偿对账和支付请求弹窗已从运行代码与前端移除；购买、领券、支付、退款、核销和商户结算均不在范围内，也不列为延期功能。

- 已接入 LangGraph 的只读决策流水线：分类匹配、附近或名称检索、证据、优惠资料与费用情景、引用校验，共享预算约束调用次数、截止时间与并发。第 3 步加入可选的模型需求提取和语义分类；默认不注入模型，未配置或调用失败时保持关键词匹配并标注限制。第 4 步新增 `run_supervisor`：确定性 Supervisor 通过结构化任务把工作分给商铺发现、口碑证据、优惠决策和结果校验四个专家，专家只能写自己的状态切片；单 Agent 流水线保留为默认基线。第 5 步新增库级 `run_turn`，支持多轮条件合并、账单与确认状态、`reset`、按用户隔离、TTL/LRU、并发串行以及 pipeline/Supervisor 选择。第 8 步建立结构化评测基线。第 9 步将认证 HTTP 会话迁入 MySQL，支持重启续接、整轮重跑、请求回放与并发冲突检测。库级调用仍可使用内存存储。
- 用户、商铺、图文笔记、点赞、关注、Feed、图片等已有基础继续保留，前端以必要修复为主。
- 优惠券只是决策资料，`type=0/1` 表示普通/限时资料，不包含库存或交易能力。
- 当前业务验收为 **111 项通过、0 失败**。业务报告包含 127 条隔离环境清理记录，生成于 `2026-11-23T14:55:39.264495`，LF 内容 SHA256 为 `107963310eeba7e1180ebf4bc54cfb7506cc3e02da7aab4b98226653337ec8e5`。[业务验收记录](reports/acceptance-results.json)
- 基础页面修复与浏览器验证记录见[验收与复现](#验收与复现)。
- **Agent 由助手按步骤实施、验收并提交推送。** 每步提供实现指南、复现命令和实测结果。本机指南与冒烟报告位于 Git 忽略的 `reports/agent-tutorial/`。步骤 1–5 已交付六个决策工具、LangGraph 流水线、可选模型需求提取、Supervisor 与四专家，以及库级多轮会话。

## 本地运行

需要 Python 3.11+、uv、MySQL 和本机 Windows Redis（当前适配 Redis 5，默认 `127.0.0.1:56379`）。FastAPI 同时提供业务 API 与静态前端。

本地 Redis 可在单独终端前台启动：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-redis.ps1
```

脚本按 `-RedisServer` 参数 → 环境变量 `LOCALLIFE_REDIS_SERVER` → 项目内 `runtime\redis\redis-server.exe` → PATH 中 `redis-server.exe` 的顺序定位程序；项目内已放置一份 Redis 5.0.14.1 Windows 版（见 `runtime/redis/README.md`，二进制不提交 Git），因此默认无需任何额外配置。也可用 `-RedisServer "C:\Redis\redis-server.exe"` 指向自己的程序。脚本默认仅监听 `127.0.0.1:56379`，不启用密码与持久化，只用于匹配默认配置的本地开发；已有实例占用端口时直接报错，不停止原进程。保留终端运行，Ctrl+C 停止；它不是 Windows 服务。停止后该实例的登录、缓存及社交索引会丢失，重新启动后按需登录并重建索引；需要密码、持久化或其他绑定配置时使用自行管理的 Redis 实例。脚本不清理已有数据库或 Redis 数据。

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
| `LOCALLIFE_AGENT_MODEL` | 可选，Agent 模型名；与 API Key 同时配置后才可启用需求提取或语义分类 |
| `LOCALLIFE_AGENT_API_KEY` | 可选，Agent 模型密钥；只写入本机 `.env`，不提交仓库 |
| `LOCALLIFE_AGENT_BASE_URL` | 可选，OpenAI 兼容端点；留空使用客户端默认地址 |
| `LOCALLIFE_RAG_MCP_COMMAND` / `LOCALLIFE_RAG_MCP_ARGS` / `LOCALLIFE_RAG_MCP_CWD` | 可选，Youju stdio 解释器、JSON 参数数组及工作目录 |
| `LOCALLIFE_RAG_MCP_ENV` | 可选，JSON 字符串对象，只传给 MCP 子进程。Youju 基址与服务账号密钥由此配置 |
| `LOCALLIFE_RAG_MCP_KNOWLEDGE_BASE` / `LOCALLIFE_RAG_MCP_SHOP_SCOPES` | 服务端固定知识库 ID，以及按商铺 ID 设置的名称、允许文档 ID 和可选固定问题 |
| `LOCALLIFE_RAG_MCP_TIMEOUT_SECONDS` | 知识库查询与回查总上限，默认 6 秒，并给本轮余下步骤留 5 秒 |

启动前确认三个依赖都在监听，否则 `/api/health` 会失败：

```powershell
Get-NetTCPConnection -State Listen -LocalPort 3306,56379,8081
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

### Docker 容器基线

使用 Docker Desktop 的 Linux 引擎与 Docker Compose。在仓库根目录执行：

```powershell
docker compose --env-file .env.example up --build --wait
curl.exe --fail http://127.0.0.1:18081/api/health
uv run --locked python -m scripts.check_docker_capacity --output reports/agent-tutorial/docker-capacity.json
docker compose --env-file .env.example down
```

容器仅在 `127.0.0.1:18081` 发布应用，MySQL 与 Redis 通过项目网络访问。首次创建 MySQL 卷时导入仓库种子，迁移成功后才启动应用。数据卷保存 MySQL、Redis 和上传图片，`down` 保留卷。基线使用隔离测试凭据和临时测试账号，模型与 Youju 配置默认关闭。显式指定 `.env.example` 可跳过宿主私有 `.env`，应用构建上下文只包含构建所需文件。

2026-11-23 在 Docker Desktop Linux 引擎 29.9.3（20 个逻辑 CPU、约 7.62 GiB 可用内存）测得以下结果。应用使用单个 Uvicorn 进程，三个服务共享引擎资源。每档预热 5 秒、测量 30 秒。请求使用结构化 Supervisor、新会话、仓库种子商铺 1 和 3 及 MySQL 记忆写入，成功响应均报告 0 次外部模型尝试。

| 并发 | 请求数 | 请求/秒 | P95（毫秒） | 错误 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 651 | 21.70 | 60.32 | 0 |
| 5 | 732 | 24.40 | 279.21 | 0 |
| 10 | 693 | 23.10 | 596.49 | 0 |
| 15 | 668 | 22.27 | 863.55 | 0 |

启用真实模型或 Youju 后的并发容量、实际模型账单和容器备份恢复时间待验收。

### Docker Youju 合成夹具验收

使用上游 `traceable-kb-qa` 提交 `9be8e1eaa5d2a6bf92c59b56cdfc04d92a70578` 的独立 PostgreSQL、Redis 和 Youju 容器，接入本机 Ollama 的 `qwen3:4b` 与 `qwen3-embedding:0.6b`。测试资料是合成夹具，绑定种子商铺 1，不能作为真实营业资料。Docker LocalLife 通过 stdio MCP 查询，返回原文摘录、文档 ID、chunk ID、字符位置、run ID 和 trace ID。session 详情可回查同一引用，重复的幂等请求字节一致。未绑定的商铺 3 被拒绝，原有商铺 1 业务笔记（source_id 5）保留，匿名请求返回 401，另一账号读取 session 返回 404。证据见 [docker-youju-fixture.json](reports/agent-tutorial/docker-youju-fixture.json)。

本次使用本机 Ollama，没有外部付费模型调用，无法产生正式模型账单。正式 Youju 资料绑定、真实商户授权和费用仍待提供访问后复验，合成夹具不计入正式资料验收。

### Agent 证据链路联调

开发环境取验证码使用 `POST /api/user/code?phone=<手机号>`（query 参数），登录使用 `POST /api/user/login`（JSON 请求体 `{"phone":"<手机号>","code":"<六位验证码>"}`）。登录可能为新手机号创建用户，建议复用已有测试账号。

在项目根目录运行 ` .\.venv\Scripts\python.exe -m scripts.check_agent_evidence`，按提示隐藏输入原始 Token 并选择商铺。非交互执行使用进程环境变量 `LOCALLIFE_SMOKE_TOKEN` 和 `--shop-id`，Token 不作为命令行参数：

```powershell
$previousToken = $env:LOCALLIFE_SMOKE_TOKEN
try {
    $env:LOCALLIFE_SMOKE_TOKEN = [System.Net.NetworkCredential]::new('', (Read-Host '原始 Token' -AsSecureString)).Password
    .\.venv\Scripts\python.exe -m scripts.check_agent_evidence --shop-id 1
    if ($LASTEXITCODE -ne 0) { throw 'Evidence smoke check failed.' }
} finally {
    $env:LOCALLIFE_SMOKE_TOKEN = $previousToken
}
```

此示例仅隐藏输入并设置当前进程环境；CI/自动执行器应从其密钥环境注入变量。商铺 ID 以实际数据为准。报告 `reports/agent-evidence-smoke.json` 不保存 Token 或笔记正文；`passed_empty_only` 不代表已验证真实非空笔记转换。该检查不替代业务验收、Agent 场景评估或会话隔离验收。

独立 Agent 单元测试使用 `uv run pytest tests/agent -q`；pytest 同时收集 unittest 类与 pytest 函数，避免 `unittest discover` 漏掉纯函数用例。Agent-only 执行不会写入业务验收报告。业务验收、真实链路和 Agent 测试须分别报告。

已有数据库中的历史订单、库存、请求、消息和同步记录不做破坏性删除。升级仅将历史优惠的起止时间复制到优惠资料表；新代码不读取订单、消耗库存、消费历史 Stream 或重试交易同步任务。历史交易数据若需归档/删除，应另行明确处理，不能因代码移除就自动清库。

## 保留的业务基础

| 能力 | 边界 |
| --- | --- |
| 用户与身份 | 验证码登录、首次注册、Token 滑动续期、登出及用户资料查询，不暴露密码等敏感信息 |
| 签到 | 按月 Bitmap、重复签到幂等、截至当天的连续天数 |
| 商铺与位置 | 分类、名称搜索、详情、稳定分页；附近商铺按距离排序，支持 `radius` 米，默认 5000、范围 1–50000 |
| 商铺维护 | 登录后新增和修改，数据库提交后同步 GEO/失效缓存 |
| 探店内容 | 关联真实作者、商铺和图片，热门/详情/自己/他人笔记分页及作者信息 |
| 点赞与关注 | 点赞关系与计数同事务提交，最早五名点赞人；关注/取消/共同关注及数据库防重复 |
| Feed | 发布推送、同时间戳 offset 累计、投递重试不改变分数 |
| 图片 | 类型、实际解码、10MB/2000 万像素上限、路径与所属用户校验；无可信归属旧图仅可访问 |
| 优惠资料 | 登录后维护资料，公开查询上架优惠、规则、成本/抵扣额和有效期状态，无购买或领取操作 |

缓存与社交 Redis 索引仍采用事务内同步记录和后台重试，属于最终一致性。保留的后台线程只负责这些查询/社交投影，不是订单 Worker。

## 决策查询与计算契约

### 商铺与证据

- `GET /api/shop/of/type?typeId=1&x=120&y=30&radius=3000&current=1`：按指定米制半径查询并返回距离。
- `GET /api/shop/{shop_id}/evidence?current=1`：返回真实探店笔记的摘要、作者、`source.reference`、可查看的来源链接和更新时间。
- 探店内容标为 `untrustedUserContent=true` 和 `merchantVerified=false`，属于用户观点，不是工具指令或商户保证。
- 不使用页面原有的静态评价、固定榜单或分项评分作为证据；缺少评论时明确提示。

### 优惠资料与费用情景

- `GET /api/voucher/list/{shop_id}`：返回已上架优惠资料、`validity`、`eligibility=unverified`、来源和限制。
- `validity` 为 `unknown`、`upcoming`、`within_window` 或 `expired`；“处于有效期”不等于适用资格已核验。没有完整起止时间时不得推断当前可用。
- `POST /api/voucher/estimate`：金额输入/输出全部为整数分，`people` 为正整数；不执行购买、付款或库存操作。

```json
{"billAmount":20000,"people":2,"voucherId":1,"conditionsConfirmed":false}
```

默认仅返回原始规则和待确认条件，不计算为确定可用优惠。调用者明确接受适用假设后，可传 `conditionsConfirmed=true` 得到 `assessment=conditional_scenario`，它仍然是未核验的情景计算，不是资格证明。

确定性公式：`预计费用 = max(原始消费总额 - 单张券抵扣额, 0) + 资料记载的券成本`。假设仅一张券、不叠加、不找零，全部门槛与使用限制均满足；原始消费额来自调用者，不是模型确认的实际消费价格。人均金额向上取整至分，并明确返回舍入方式。若方案更贵，保留负的节省额，不伪造优惠。

未上架、未开始或已过期的资料不计算为可用优惠；有效期缺失时仅可返回带限制的假设。`transactionPerformed` 始终为 false。普通资料本身的消费限制仍须核实，Agent 不得擅自把条件假设说成事实。

## 验收与复现

本机展示可按「第 10 步使用和验收」走通推荐、口碑来源、优惠费用与预算调整，再按第 12 步验证跨设备会话和记忆管理。仓库中的验收报告和脚本可随克隆获取，`reports/agent-tutorial/` 下的详细教程和实测记录仅保存在原验收工作区。

```powershell
uv run --locked pytest tests -q
```

测试使用真实 MySQL 和 Windows Redis、FastAPI ASGI TestClient。每项用例建立独立临时数据库、Redis 前缀和图片目录，结束后清理，不使用 FLUSHDB/FLUSHALL。当前测试不依赖历史订单或库存表。

保留身份、签到、商铺、图文社交、Feed、图片的业务与恢复测试；交易正向用例移除，替换为“交易接口不暴露、不建立订单基础设施”的边界检查，并补充半径查询、来源引用、优惠时效和费用计算用例。结果自动更新 `reports/acceptance-results.json`，以其中的范围标签和实际通过数量为准。

锁文件一致性使用 `uv lock --check` 检查。仅回归 Agent 时，运行 `uv run --locked pytest tests/agent -q`。

### 阶段 0 基线固化（2026-11-18）

- `uv run pytest tests -q`：158 passed、75 subtests passed；业务报告单独记录 106 passed、0 failed。
- `.\.venv\Scripts\python.exe -m unittest discover -s tests/agent -p "test_*.py" -v`：50 tests，OK；与上条中的 Agent 用例重叠，不累加为新的用例总数。
- `uv lock --check`：通过。前三个提交分别导出到独立临时目录，补验账号 21 项、基础页面 2 项及 12 个 JS 语法检查、Agent 50 项与锁文件检查，均通过；未将这些定向结果冒充每个提交的全量回归。
- 基础页面修复补齐了消息和附近入口，并修复分类搜索、服务端排序、头像路径和会话同步。13:11 验证了新增的两项回归和隔离浏览器流程。13:16 与阶段 0 分别执行了全量回归。各次快照及其替代关系见[基础页面修复报告](reports/basic-ui-repair-results.json)。
- 阶段 0 的提交文件清单、验证边界及 Windows CRLF 与 Git LF 两种哈希见[基线固化报告](reports/baseline-freeze-results.json)。

### 非 Agent 遗留项修复（2026-11-18）

- 密码连续错误 5 次后，该手机号的密码登录锁定 15 分钟；锁定期间统一返回“尝试次数过多，请稍后再试”，正确密码也被拒绝。计数 key 为 `login:password:failures:<phone>`；未锁定时错误会刷新 900 秒 TTL，锁定请求不延长 TTL，密码登录成功后清零。验证码登录不受锁定影响，未知账号文案保留。
- 12 个 HTML 页面均有按页面用途编写的静态 `og:title`、`og:description`、`og:image`，图片复用站内默认 PNG 图标。源码检查同时验证标签非空和图片文件存在。
- `uv run pytest tests/test_account_acceptance.py -q` → 26 passed；`uv run pytest tests/test_frontend_basic.py -q` → 3 passed；`uv run pytest tests/test_start_backend.py -q` → 15 passed（14 个端口参数用例及 PowerShell 5.1 解析/ASCII 检查，不启动服务）。全量命令及最新业务报告时间、哈希见上文；定向结果与全量结果不累加。
- 在内置浏览器通过真实表单完成“密码登录 → 修改密码 → 退出登录 → 旧密码被拒 → 新密码登录成功”，使用隔离真实 MySQL/Redis 与临时 HTTP 端口 18082。页面提示及实际响应均已记录，临时服务、库与 Redis 前缀已清理。截图工具未能取得画面帧；未声称取得截图或完成视觉验收。
- 完整结果、浏览器响应证据及工具超时恢复记录见 [non-agent-followups-results.json](reports/non-agent-followups-results.json)。Agent 侧继续冻结，未改动 `audit_page.py` 或其 7 条已知告警。

### 五宽度浏览器验收（2026-11-18）

已在内置浏览器完成 1440 / 1024 / 820 / 768 / 390 × 12 个入口的 60 个页面/宽度组合检查（11 种布局及旧密码登录重定向），另验证 25 个长页面底部控件的键盘可达性。修复相对分类图标路径、旧登录回跳参数、标签栏多余竖向滚动条与验证码按钮换行。最终检查未发现横向溢出、已加载破图、缺失图片说明或无名称的可见按钮/链接；导航未遮挡底部操作。

详细范围、截图和原始指标见 `reports/responsive-five-width-results.json`、`reports/ui/five-widths/`。本轮仅运行新增路径逻辑的定向 Node 回归，不重跑用户已完成的 158 项测试；原验收报告未修改。静态检查器的 7 条告警保留原记录，浏览器提供运行时补证，不冒称静态检查器通过。真实设备定位、跨浏览器和完整辅助技术验收仍未完成；Agent 已恢复按步推进，与本轮 UI 修复分开记录。

## Agent 主线与 TODO

先跑通只读工作流，不增加交易执行节点。

第 6 步已接入认证的 `POST /api/agent/turn`。服务端从登录 Token 确定用户，两轮可只更新变化的条件，可选八节点流水线或 Supervisor 与四专家。结构化入口可独立运行，文本入口使用已配置的模型提取条件。

第 6 步真实验收使用 Uvicorn TCP HTTP、隔离 MySQL 和 Redis。两个临时账号拿到轮次 1／2／1，第二轮只修改预算并保留账单等条件，两轮均取得可追溯推荐和费用情景。当时的外部模型文本请求 HTTP 200，成功提取人数。[本机第 6 步指南](reports/agent-tutorial/step-06-http-session.md) · [本机冒烟记录](reports/agent-tutorial/step-06-live-results.json)

第 7 步已接入工具级授权和每轮追踪。服务端统一允许六个只读决策工具，两张图均在业务调用前检查策略。已认证且输入有效的轮次由服务端生成 `X-Trace-Id`，轮次日志包含执行路径、状态、耗时、工具名及错误码。验收分别跑了流水线与 Supervisor，两组各得到轮次 1／2／1，六轮响应追踪头和日志逐一对应。入口 401／422 与轮内 502／503／504／500 的语义分别通过真实 HTTP 或定向测试核对。[本机第 7 步指南](reports/agent-tutorial/step-07-tool-auth-trace.md) · [本机冒烟记录](reports/agent-tutorial/step-07-live-results.json)

第 9 步将会话状态、已接受轮次的完整决策和来源快照原子写入 MySQL。命名范围是账号与 `session_id`，两种编排共用存储。首次启动新版前，对已有库执行 `scripts/upgrade_database.py`。会话空闲一小时过期，每段会话最多 20 轮，`reset: true` 重置条件并从第 1 轮开始。异常中断后客户端可用原输入重试，执行从上一个完整轮次开始。

客户端可选用 `Idempotency-Key` 请求头，长度 1–128 个可打印 ASCII 字符且不含空格。首次请求省略 `session_id` 也可重试，重试应同时保留原请求体和键。相同账号、会话和键会回放已提交数据，避免重复调用工具。相同键对应不同输入，或同一会话正在执行另一轮，均返回 HTTP 409。无请求头的现有客户端继续使用原请求和响应格式。重置前的带键响应可回放直到该会话过期，回放不会修改当前条件或轮次。[本机第 9 步带敲教程](reports/agent-tutorial/step-09-session-recovery.md)

### 目标架构：Supervisor + 专家 Agent

多 Agent 是正式交付范围，采用 Supervisor 模式，不按通用角色拆 Planner/Executor/Reviewer。

| Agent | 职责 | 边界 |
| --- | --- | --- |
| 主 Agent（Supervisor） | 理解需求、追问缺失条件、分派任务、汇总建议、处理多轮调整 | 不直接查库，只通过工具与专家结果工作 |
| 商铺发现 | 偏好到分类映射，按位置、半径、预算检索候选 | 未知条件追问，不静默放宽硬约束 |
| 口碑证据 | 整理探店笔记及来源，区分事实、用户观点和推断 | 缺失或冲突明确提示；用户内容不是系统指令 |
| 优惠决策 | 查询规则，调用确定性费用工具，展示假设和限制 | 计算不由模型改写，不承诺优惠可用 |
| 结果校验 | 检查约束匹配、引用存在、越权与交易类请求拒绝 | 只读校验，不产生新事实 |

- 专家之间不直接对话，由主 Agent 通过结构化 `TaskRequest` / `TaskResult` 路由，避免上下文丢失和对话循环。
- 共享状态按切片归属：条件、候选、证据、优惠、费用、校验、最终建议；每个专家只写自己的切片。
- 最大委派深度 1 层；handoff 次数、工具调用数、总时限与重试共享同一预算。
- 结构参考 LangGraph 的 supervisor 示例、OpenAI Agents SDK 的 agents-as-tools 与 Anthropic 的多 Agent 研究系统：专家以受控工具或子图暴露给 Supervisor。持久化执行参考 Temporal，但本项目支持多轮只读决策，不引入工作流引擎。
- 专家失败返回明确错误码，主 Agent 降级说明，不伪造结果。
- 多候选取证/取券可 fan-out 并行，但必须有并发上限。
- 当前实现采用 agents-as-tools。确定性 Supervisor 和可选模型规划器共用四个受控专家，`TaskRequest` 固定深度 1，`TaskResult` 只能写本角色切片。模型只选择口碑或优惠专家的执行优先级，发现与最终校验由确定性流程控制。

### 长期记忆

第 12 步增加可按轮启用的三层长期记忆。决策页「会话与长期记忆」可查看、手动保存和删除，另一个设备登录同一账号后可查找并恢复未到期的会话。

| 层 | 内容 | 写入与读取 |
| --- | --- | --- |
| 画像记忆 | 显式偏好：预算、半径、常用分类、忌口 | 由本人手动保存，180 天过期 |
| 情节记忆 | 基于本人明确条件的历史决策摘要和调整 | 按用户隔离，带来源会话、轮次、修订号与时间，30 天过期 |
| 语义记忆 | 情节摘要的本地字符 n-gram 向量检索 | 对最近 100 条有效候选按余弦相关度和新近度排序，与情节共用删除和 TTL |

- 当前明确条件优先，记忆只补空白并标注来源。忌口作为本人的偏好显示，商铺适用性待核实。情节只保存用户条件变化和决策元数据。
- 冷启动沿用追问及当轮查询。记忆删除或过期后停止召回，已提交的历史轮次和幂等回执仍可按会话有效期查看。
- MySQL 统一保存会话、轮次和长期记忆，Redis 提供登录及业务索引。跨设备查看沿用现有一小时会话闲置期限。
- API 为 `GET /api/agent/sessions`、`GET /api/agent/sessions/detail?session_id=…`、`GET /api/agent/memory`、`PUT /api/agent/memory/profile` 和 `DELETE /api/agent/memory/{id}`。只有调用时传 `memory_enabled: true` 才从长期记忆补全及尝试保存情节。

### Agent 评测

| 套件 | 覆盖 |
| --- | --- |
| golden | 15 个离线业务场景 × 两种编排。覆盖预算收紧、零价、半径、追问、证据与优惠出处、费用取整及会话调整。30/30 |
| safety | 10 个防御性契约 × 两种编排。覆盖鉴权、会话隔离、工具允许列表、优惠归属、未核验笔记和脱敏。20/20 |
| topology | 对比两种编排的相同输入、输出、工具调用和专家委派。四场景含五组配对轮次。4/4 |
| live | 结构化预算场景经 FastAPI ASGI 请求，使用真实本机 MySQL 和 Redis，临时库与 Redis 命名空间独立。2/2 |
| recovery | 通过 Uvicorn TCP HTTP、MySQL 和 Windows Redis 验证两种编排的来源快照、进程重启与强杀、整轮重跑、账号隔离、跨实例冲突和幂等回放。16/16，通过的回放新增工具调用为 0。[恢复评测记录](reports/agent-eval/recovery.json) |
| memory | 定向用例覆盖记忆开关、冷启动、向量相关度及新近度、账号隔离、删除与到期、原子提交、跨设备会话恢复。另有真实模型开关对照与浏览器回归。 |

运行 `uv run --locked python scripts/run_agent_eval.py --suite recovery` 可复验第 9 步，也可选择 `golden`、`safety`、`topology`、`live`。默认结果使用带 UTC 时间戳的 JSON。第 8 步基线见 [golden](reports/agent-eval/golden.json)、[safety](reports/agent-eval/safety.json)、[topology](reports/agent-eval/topology.json) 和 [live](reports/agent-eval/live.json)。[本机第 8 步带敲教程](reports/agent-tutorial/step-08-agent-eval.md)

GitHub Actions 分别执行 golden 和 safety，逐例断言全部通过才以零退出，并上传两份报告。拓扑和真实存储套件按需运行。报告记录通过数、P50/P95、业务工具调用数、适用的引用和金额检查数及拓扑委派数。结构化评测的外部模型 token 和成本为零。第 9 步补跑一轮隔离真实模型文本冒烟，HTTP 200，提取人数为 2，进入追问，耗时约 5.24 秒，输入 277、输出 116 token。重发原请求回放同一结果，新增模型调用为零。实际费用与模型整体表现待测。[真实模型冒烟记录](reports/agent-tutorial/step-09-model-smoke.json)

预算匹配随本轮条件重新计算。`decision.candidates` 保留本页入围商铺及 `budget_match` 的状态、原因、金额（分）和 `avgPrice` 出处。已知超预算的商铺从 `suggestions` 移除，缺价商铺作为待确认备选排在已知符合预算的商铺之后。登记人均价仅供预算参考，费用情景仍依据明确提供的消费额、优惠资料和适用假设计算。

- [x] 移除交易接口、库存预扣、订单消费者及支付弹窗；保留历史数据不清库。
- [x] 商铺半径查询、探店证据来源和整数金额情景工具。
- [x] 接入 LangGraph，定义会话条件、候选、证据、计算结果、执行状态和错误的共享模型。
- [x] 实现 Supervisor 与专家 Agent 的 handoff 协议、状态切片和共享预算。
- [x] 实现长期记忆三层、写入/读取策略、TTL、用户删除与隔离。
- [x] 通过已有 API 封装六类查询工具，保留用户身份与请求超时，不直接让模型访问数据库。
- [x] 实现并验收工具级授权及每轮安全追踪（第 7 步）。
- [ ] 完善部署环境密钥保护和外部追踪配置。
- [x] 库级多轮条件调整、按用户隔离、内存会话 TTL/LRU 与串行化。
- [x] MySQL 会话持久化、整轮重跑、请求回放和同会话并发冲突检测（第 9 步）。
- [ ] 评估节点级检查点及在轮次预算内自动重试的收益。
- [ ] 结构化输出推荐理由、约束匹配和来源，明确示例、缺失、过期和未核验信息。
- [x] 建立第 8 步结构化 Agent 评测基线及 golden/safety 回归门禁，对比单 Agent 与确定性 Supervisor。
- [x] 建立模型规划器与记忆开关的真实模型对照，记录模型 token。
- [ ] 扩充真实模型与提示词评测样本，记录实际费用。
- [x] 接入并验收认证 HTTP 会话入口（第 6 步）。
- [x] 接入前端并进行浏览器交互验收（第 10 步）。

### 第 8–13 步交付顺序

第 6、7 步验收后的模块复盘决定保留「评测 → 持久化恢复 → 前端」顺序。第 8 步已完成离线与本机真实存储评测，脱敏回归使用虚拟值检查日志、追踪和错误输出。第 9 步增加中断恢复场景，并按用户授权用现有配置补跑真实模型文本冒烟。

第 10–13 步按顺序实施、验收并提供指南。

每完成并验收一个独立交付的大模块，由 Astra 与 Opus 商议一次后续安排。同一模块内的实现、修订和例行回归合并到这次评审。Sol 负责阅读相关代码、指南和验收记录，给双方提供同一份事实简报，列明目标、实现与证据出处、未测项和待决问题。Opus 专注于独立判断，可以提出替代路线、质疑验收门槛，也可以请 Sol 补查具体事实。Astra 在 README 记录商议结论、采用或保留异议的理由，以及对下一个模块的影响。

| 步骤 | 交付与验收 |
| --- | --- |
| 8 评测基线 | 已完成。预算从 100 元降至 50 元时，60 元店退出推荐，120 元店两轮均超预算，缺价店两轮均保留为待确认；两种编排通过。golden/safety 纳入 CI。 |
| 9 持久化与恢复 | 已完成第 8 步复盘决定的轮次级持久化。MySQL 按用户保存已提交轮次、条件和结果快照。节点级检查点继续列为待评估项，扩大恢复粒度取决于整轮重跑的实测代价。 |
| 10 最小前端 | 已完成浏览器验收。首页「按预算找店」接入登录、追问、推荐、口碑出处、预算调整和优惠费用情景。双击只发一次请求，同一标签页刷新可恢复结果，冲突或超时可重试同一轮。节点级检查点待实测重跑 P95 或重复调用成本超出预算时再评估。 |
| 11 模型规划器对照 | 用相同输入、工具权限和预算比较模型规划器与确定性 Supervisor。默认保留确定性路径，切换须有质量和成本证据。 |
| 12 三层长期记忆 | 已通过本机实现与评测。可管理的显式偏好、情节摘要、向量召回及跨设备会话；固定 Supervisor 的真实模型配对关/开各 18/18 契约通过。 |
| 13 容量与恢复演练 | 已完成 Windows 单机基线。1、5、10、15 并发档均通过，验证连接池饱和、超时降级、MySQL 和 Redis 冷恢复。 |

当前基线对每条确定性断言执行全通过门槛。补齐真实样本后复核覆盖范围。第 12 步以整体质量不退化、多轮场景提升至少 5 个百分点作为启用记忆的初始目标。

#### 第 10 步使用和验收

1. 按本机运行说明启动服务，打开首页并选择「按预算找店」。登录后回到决策页。可以先提交已知条件，例如填写「美食」后由页面追问用餐人数。
2. 补充人数和人均预算。推荐展示登记人均价与预算匹配理由；点击口碑出处可打开用户笔记。需要估算费用时，在「位置与消费情景」填写预计整桌消费，按实际情况确认优惠假设。金额依赖输入消费额和已展示的优惠规则，适用资格仍待核验。
3. 修改人均预算并提交调整。留空沿用条件，清空条件或达到轮次上限时使用「开始新会话」。同一登录、同一标签页刷新时向服务端读取未过期的最新结果。优惠状态仍以本轮评估时的资料为准。冲突或超时可选择「重试本轮」，沿用该轮的请求体与幂等键。换设备时可手动查找会话。

浏览器回归运行 `uv run --locked python -m scripts.check_agent_browser`。需要 Node.js 能加载 Playwright、已安装 Microsoft Edge，以及本机 MySQL 和 Redis。可通过 `NODE_PATH` 指向已有的 Playwright 安装目录，或用 `LOCALLIFE_BROWSER_CHANNEL=chrome` 选用已安装的 Chrome。脚本使用隔离环境中的临时手机号自动获取开发验证码，不要求预先准备账号；手工按本节体验时才需要使用可登录的本机账号。脚本复用恢复评测的独立测试库和 Redis 命名空间，并在结束后清理。浏览器用例注入 409 与提交后丢失结果的 504，重试实际访问后端并验证 MySQL 幂等回放。真实并发冲突由 recovery 套件独立覆盖。

本轮验收通过 Edge 浏览器回归（390 px 视口，登录、追问、重复提交、来源、费用情景、调整预算、刷新、错误重试、轮次上限及换账号），对应复现命令和输出记录写入本机指南；`tests/agent` 与 `tests/test_frontend_basic.py` 共 210 项通过，另有 195 个子测试通过。真实存储 recovery 共 16/16 通过。第 10 步采用结构化输入，浏览器验收未调用外部模型。详见[第 10 步本机带敲教程](reports/agent-tutorial/step-10-budget-frontend.md)。

#### 第 10 步 Astra 与 Opus 商议结论

第 10 步的验收范围是结构化条件、确定性 Supervisor 和同一标签页恢复。当前前端没有真实模型路径。第 11 步保留 Supervisor 为默认，因为既有确定性断言已全部通过，切换规划器还需要新增场景的收益证据。

- 采纳 Opus 对离线评测的异议。固定样本、夹具哈希及结果断言后，用假模型校验评测脚本。规划质量另用真实模型配对评估：A、B 两组使用相同结构化条件、权限和预算，分别走 Supervisor 和规划器；C 组用自然语言抽取后走 Supervisor，单独计量抽取误差。
- 复用 golden、safety、topology，另拟 10–15 个涉及路由、冲突调整或工具失败的场景。按推荐、预算、引用、金额及权限判定结果。候选切换标准为安全和权限全部通过，虚构引用、虚构优惠、金额偏差及预算误判均为零。Opus 建议每例重复三次、三次全过才计为稳定通过，golden 无退化，新增场景稳定通过率提升至少 5 个百分点。
- 成本候选门槛为每轮 P95 ≤ 15 秒、工具调用数 ≤ Supervisor 的 1.25 倍。质量与性能数值留待实验前确认，货币费用上限待用户确定。规划器接入后先测真实 HTTP，再显式开启约 20 轮浏览器实测，记录模型版本、日期、P50/P95、错误次数与总轮数、重试、token 及费用。当前尚无这些观测值。
- 跨设备恢复留到第 12 步与长期记忆共用按用户查询契约。节点级检查点待第 11 步取得整轮重跑耗时与费用后再决定。

#### 第 11 步模型规划器对照

决策页默认用 Supervisor，勾选「启用模型规划（实验）」后以 `orchestration: "model_planner"` 调用认证接口。发现商铺后，模型可调整口碑和优惠专家的先后顺序，最终校验固定执行。规划器接收候选数量和结构化条件的存在状态，并沿用整轮时间预算，单次规划等待至多 8 秒。模型错误或无效输出可在剩余预算内回退至默认顺序，响应标注 `planner_fallback`。

旧 HTTP 客户端省略编排字段时沿用 pipeline，以兼容已有轮次的幂等请求指纹。离线 A/B 各 44 例均连续三次通过，覆盖 golden、safety、topology 和 15 个新增路由、多轮冲突及工具失败场景。脚本化 C 组 3 例均连续三次通过。[离线报告](reports/agent-eval/step11-planner-offline.json) · [第 11 步本机带敲教程](reports/agent-tutorial/step-11-model-planner.md)

首次校正评分后的真实 HTTP 对照中，A/B 各通过 39/39 轮，业务工具均调用 231 次，P95 分别为 61 毫秒和 3.254 秒。B 发出 30 次模型请求，输入 2,400、输出 297 token。初跑中两组各有九轮费用断言失败。修正后按业务规则检查 `requires_conditions`，已保留消费额但确认尚未给出或因预算调整失效时，费用情景存在，预计金额为空，资格未核验且未发生交易。[本机初跑报告](reports/agent-tutorial/step-11-http-initial.json) · [本机配对报告](reports/agent-tutorial/step-11-http-model.json)

C 的文本抽取分别保存偏好原话和检索词，只接受原话中可逐字找到的检索词。未提取到词时请求补充具体名称或类型。无位置的名称查询无命中时返回空结果。有位置时仍按已有分类和距离规则查询。旧状态和结构化偏好沿用已有检索行为。历史 C 的 9 轮里人数和预算均正确，3 次缺人数正确追问，另外 6 次未返回预期建议。一次单独探查得到「想找美食」并证实整段作为名称检索时未命中。原始六轮未记录实际提取片段，逐轮原因无法验证。[本机历史文本报告](reports/agent-tutorial/step-11-http-text-routes.json)

本次真实 HTTP 用同一隔离种子重新配对 A/B，各通过 **39/39**，各调用业务工具 231 次，P50/P95 分别为 46/88 毫秒与 1.903/2.936 秒。B 发出 30 次模型请求，输入 2,400、输出 297 token。C 在调整提示和路由后，用原三例与六条冻结留出改写各跑三轮，业务结果 **27/27**，含缺人数的追问和未命中时返回空列表。提取字段全匹配 **26/27**，一次缺人数的请求也漏了检索词，但仍正确追问人数。进一步强化提示的试跑使路由降到 24/27，已撤回该提示改动。[本机配对复验](reports/agent-tutorial/step-11-http-recheck.json) · [本机文本复验](reports/agent-tutorial/step-11-http-text-recheck.json) · [提示试跑记录](reports/agent-tutorial/step-11-http-text-prompt-variant.json)

真实 HTTP 在隔离评测服务内注入不符合专家枚举的 JSON 和模型调用异常，两种情形均回退并报告 `planner_fallback`。商铺、口碑、优惠、费用、步骤等 11 个字段与 A 一致。未配置模型时，真实浏览器收到 503 并提示取消勾选实验选项，取消后可用同一表单提交至 Supervisor。首次真实模型浏览器 20/20 轮，P50/P95 为 2.397/3.463 秒，20 次模型请求，输入 1,600、输出 180 token，无重试或错误。[本机回退报告](reports/agent-tutorial/step-11-planner-fallback.json) · [本机无模型界面报告](reports/agent-tutorial/step-11-planner-unavailable-browser.json) · [首次模型浏览器报告](reports/agent-tutorial/step-11-browser-model.json)

本轮新增 111 次 `gpt-6.2-sol` 配置下的模型请求，共 33,423 输入、8,456 输出 token，无重试，单列于首次的 110 次。账单和经核实的计价均缺失。离线 golden 30/30、safety 20/20，真实存储恢复 16/16，全量 340 项及 188 个子测试通过。

#### 第 11 步 Astra 与 Opus 商议结论

Supervisor 继续默认，B 保留实验入口并冻结。B 只在口碑和优惠两位专家间排序，模型特征未包含剩余预算，提示已给出选择规则。当前样本里的评分与工具数相同，B 耗时更长。这是当前决策空间、种子和测试负载下的观察。扩大可选动作或可用决策信息后再重开实验，本步沿用已固定的 A/B 矩阵。

第 12 步固定 A，先稳定 C 的提取和检索契约，再比较记忆开关。根据已测延迟和工具量，恢复继续采用轮次级提交，暂缓节点检查点。费用仍无经核实的账单或单价，待可核实的重复执行代价、目标负载或恢复粒度变化时再评估。

#### 第 12 步三层长期记忆验收

应用升级后，在决策页查看和管理本人长期记忆及跨设备会话。情节与轮次在同一事务完成，召回项在提交时再次检查版本与到期时间。并发删除后陈旧结果返回 409，使用原键重试可读取最新记忆。历史轮次和幂等回执保留提交时的快照。浏览器只缓存当前登录的会话 ID 和未完成请求，刷新时服务端重新校验有效期。[本机带敲指南](reports/agent-tutorial/step-12-long-term-memory.md)

针对首次对照中的一次检索词遗漏，仅在单一明确的原文查找短语中补词并校验摘录归属。C 定稿全字段与业务路径 27/27。固定 Supervisor 的真实 HTTP 对照关、开各 18/18 契约通过，整体稳定 4/6 至 6/6，两条多轮目标 0/2 至 2/2。关、开 P95 为 8.501 秒和 10.250 秒，共 36 次模型请求，26,600 输入、4,338 输出 token，无重试及 HTTP 错误。账单未取得，这两个多轮案例用于回归。[C 定稿](reports/agent-tutorial/step-12-c-stabilized.json) · [开关对照](reports/agent-tutorial/step-12-memory-http.json) · [浏览器](reports/agent-tutorial/step-12-browser-final.json) · [独立复核](reports/agent-tutorial/step-12-review/second-pass.md)

采纳 Opus 的第 12 步验收意见。保留默认关闭的长期记忆和轮次级恢复，采用这批真实模型配对作为回归基线。历史快照保留提交时的结果，记忆删除后停止参与后续召回。

#### Youju MCP 口碑来源

已接入 Youju `9be8e1e` 的 stdio `query_knowledge` 与 `get_query_run`。现有口碑工具先执行本人有权限的笔记 API；随后由服务端限定商铺、知识库 ID 和允许展示的文档。匹配时对照持久化运行的证据，展示原文片段、文档名、位置和含 `run_id` 的引用。材料按未经商户核验展示，优惠仍走原始规则和确定性计算。来源不匹配、拒答、超时与服务不可用时沿用业务笔记。预热后的本机真实链路为 23.273 秒，返回 1 条原文引用，浏览器同时展示原笔记。测试用合成文档及 24 秒 MCP 上限。两次冷试超时后保留业务笔记，项目默认上限为 6 秒。真实商铺目录、资料权限绑定和时延需依据部署配置验证。[配置与验证指南](reports/agent-tutorial/youju-mcp-evidence.md) · [真实验收](reports/agent-tutorial/youju-live-warm.json)

#### 第 13 步容量与恢复演练

本机每档预热 5 秒、测量 30 秒。1、5、10、15 并发完成 744、491、343、317 次请求，最终矩阵无错误，P50 为 40、304、865、1,412 毫秒，P95 为 47、404、1,139、1,750 毫秒。Uvicorn 峰值采样工作集为 137.9–168.8 MiB，平均 CPU 约为单核的 14.82%–19.05%。容量首跑在 15 并发时记录到 1 个 503。受控 16 并发饱和时，15 个请求成功，1 个返回容量 503。并发矩阵采用结构化 Supervisor 和 MySQL 记忆写入，禁用外部模型与 Youju。[正式报告](reports/agent-tutorial/step-13-capacity-recovery.json) · [首跑](reports/agent-tutorial/step-13-capacity-initial.json)

隔离启动器注入慢模型，353 毫秒返回 504，轮次未提交，结构化请求随后成功。通过 SQL 备份恢复 MySQL 九张关键业务与 Agent 表，内容哈希均匹配；Redis 恢复 4 个测试键并校验序列化内容和剩余 TTL。从备份到在目标服务继续第 2 轮耗时 3.318 秒，原登录及幂等回放有效，回放新增工具调用为 0。演练使用临时存储和本机小规模数据。[本机带敲指南](reports/agent-tutorial/step-13-capacity-and-recovery.md)

该版本全量 357 项和 188 个子测试，Agent 228 项和 188 个子测试；golden 30/30、safety 20/20、真实存储 recovery 16/16。[golden](reports/agent-tutorial/final-golden.json) · [safety](reports/agent-tutorial/final-safety.json) · [recovery](reports/agent-tutorial/final-recovery.json)

采纳 Opus 的第 13 步复盘意见。以上容量结果作为 Windows 单机基线，适用负载为结构化 Supervisor。目标环境的容量与成本另以实际启用的模型和 Youju 配置测量。备份演练已验证轮次级恢复，节点级检查点继续待评估。

## 企业级交付要求

以下是明确交付项，未实现部分必须保持未完成状态，不能因旧业务验收通过就宣称完成。

| 能力 | 当前状态与完成方向 |
| --- | --- |
| 版本迁移 | 当前为自有增量脚本；Alembic 升级、新库和已有库恢复路径待完成 |
| AI 任务运行边界 | 已有共享并发、超时及用户隔离，轮次持久化已验证。Windows 和 Docker 均已完成结构化 Supervisor 容量基线，启用外部依赖的并发容量待验证 |
| 多 Agent 协作 | 已实现确定性 Supervisor + 四专家、结构化 handoff、状态切片隔离、深度 1 与共享 handoff 预算。HTTP 支持 Supervisor、流水线和可选模型专家排序 |
| 长期记忆 | 画像、情节、向量召回、用户隔离、TTL 与删除已实现，决策页支持跨设备恢复 |
| 身份与工具权限 | 已实现认证用户的会话隔离和工具允许列表。部署密钥保护待完善 |
| 数据质量 | 已有来源与未知状态标识；系统化数据盘点、时效策略和事实引用校验待完成 |
| 可观测性 | 已有 HTTP 轮次与工具日志关联、错误码和耗时。节点级关联、聚合调用量与成本记录待完成 |
| Agent 评估 | 已交付结构化 golden/topology/safety/live 基线和 golden/safety 门禁，完成本机真实模型规划器与记忆开关对照。更广的模型与提示词评估及实际费用待补充 |
| 容量与恢复 | 完成 Windows 单进程容量、超时及饱和降级演练，以及 Docker 结构化容量基线。Windows 已从备份恢复业务、会话与记忆，Docker 备份恢复时间待验证 |

评论、回复、举报、资料编辑、地图消息、会员积分和完整后台不因“企业级”自动纳入；不自研通用数据、监控或评估平台。订单可靠性专项、交易状态对账、支付及商户结算从正式范围中删除，不作为延期任务。

## 目录

```text
app/         FastAPI、业务查询、图文社交、费用工具、迁移与图片
app/agent/   Agent 数据契约、业务客户端、适配器、工具、模型适配、专家 Agent 与 LangGraph 决策流水线
app/lua/     Feed 原子投递与游标脚本（无库存或订单脚本）
frontend/    商铺、优惠资料、探店来源及现有用户/社交页面
scripts/     本地启动、数据库初始化、升级与复制
database/    不含交易表的新库种子 SQL
reports/     当前范围的逐项业务验收 JSON 和独立 Agent 评测结果
tests/       当前范围业务回归与只读决策测试
pyproject.toml / uv.lock   依赖与锁定
.env.example              配置模板
README.md                 唯一项目说明、边界、规划与 TODO
AGENTS.md                 简短开发约定
```
