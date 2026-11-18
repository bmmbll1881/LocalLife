# 真实后端证据链路联调记录（第四步）

- 执行日期：2026-11-18
- 项目：`E:/PycharmProjects/LocalLife`
- 范围：只做真实接口链路检查（健康检查 → 匿名拒绝 → 身份识别 → 商铺查询 → 证据获取 → 报告落盘），**不**代替业务验收、Agent 场景评估或会话隔离验收。
- 结论：**通过**，产出 `reports/agent-evidence-smoke.json`，`result = passed_nonempty`。

---

## 1. 本轮做了什么

| 步骤 | 动作 | 结果 |
|---|---|---|
| 1 | 准备环境依赖（MySQL / Redis / 后端） | Redis 需手动拉起，见第 3 节 |
| 2 | `GET /api/health` | `{"success":true,"data":{"name":"LocalLife","framework":"FastAPI"}}` |
| 3 | 匿名 `GET /api/user/me` | HTTP 401，符合契约 |
| 4 | 真实 Token 调 `GET /api/user/me` | 身份识别通过，返回合法用户 ID |
| 5 | `GET /api/shop/of/name?current=1` | 返回真实商铺列表（1~10 号） |
| 6 | `BusinessAPIClient.get_shop_evidence(1)` | 返回 2 条真实笔记证据，字段全部通过校验 |
| 7 | 落盘报告 | `reports/agent-evidence-smoke.json` |

新增文件：

- `scripts/check_agent_evidence.py` —— 手动联调脚本，与 `tests/agent/` 下的模拟单元测试严格分开。

---

## 2. 关键实现细节

### 2.1 脚本分层：辅助接口 vs 业务客户端

脚本里有两类请求，处理方式刻意不同：

- **辅助接口**（health、/user/me、/shop/of/name）由脚本自己用 `httpx2` 直接调，并统一过 `require_success()`：断言 HTTP 2xx、`success is True`、响应体是 JSON 对象。
- **业务证据接口**（`/api/shop/{id}/evidence`）交给第三步实现的 `BusinessAPIClient`，由它负责错误码映射与契约校验。脚本不重复实现一遍解析逻辑，避免两套判定漂移。

### 2.2 错误码映射（`app/agent/business_client.py`）

`BusinessAPIClient` 把 HTTP 层失败收敛成 8 个业务错误码，脚本只需在 `except BusinessAPIError` 里打印 `code` / `status_code`：

| code | 触发条件 |
|---|---|
| `timeout` | `httpx2.TimeoutException` / `TimeoutError` |
| `transport` | 其他 `httpx2.RequestError` |
| `authentication` | HTTP 401 |
| `forbidden` | HTTP 403 |
| `http_status` | 其他非 2xx |
| `invalid_response` | JSON 非法、非对象、字段不符合契约、页码不一致 |
| `business_error` | `success` 为 `false` |
| `invalid_response`（契约层） | `parse_evidence_response` 抛 `EvidenceResponseError` 或 pydantic `ValidationError` |

超时做了双层限制：`httpx2.Timeout(5.0, connect=2.0)` 之外，外层再套 `asyncio.timeout(10)` 兜总时长。

### 2.3 响应体的驼峰转换

后端内部 `app/vouchers.py` 的 `evidence()` 返回的是 **下划线** 键（`nick_name`、`updated_at`、`untrusted_user_content`、`merchant_verified`），经 `app/schemas.py` 的 `public()` / `camel()` 包装后才变成 **驼峰** 出现在 HTTP 响应里：

```
内部 Python dict      →  HTTP 响应 JSON
nick_name              →  nickName
updated_at             →  updatedAt
untrusted_user_content →  untrustedUserContent
merchant_verified      →  merchantVerified
```

`app/agent/adapters.py` 的解析器读的是驼峰键，**这一点必须与后端包装层对齐**，否则会静默取到 `None`。联调中实际响应确认为：

```json
{
  "id": 23,
  "title": "Test Blog Note",
  "excerpt": "Great place, nice food!",
  "author": { "id": 1010, "nickName": "user_0zv154z4cs" },
  "source": {
    "kind": "user_blog",
    "reference": "blog:23",
    "url": "/blog-detail.html?id=23",
    "updatedAt": "2026-08-03T12:16:07"
  },
  "untrustedUserContent": true,
  "merchantVerified": false
}
```

### 2.4 契约校验（`parse_evidence_response`）

解析器不是"宽松取值"，而是逐项强校验，任一不符即抛 `EvidenceResponseError` → `invalid_response`：

- `success` 必须为 `true`；`data`、`data.shop` 必须是 JSON 对象。
- `data.shop.id` 必须是正整数，且**必须等于请求的 shop_id**（防止串号）。
- `data.items` 必须是列表；`data.current` 必须为正整数，且与请求页码一致。
- `data.limitations` 必须是字符串列表。
- 每条 item：`source.kind` 必须为 `user_blog`；`untrustedUserContent` 必须为 `true`；`merchantVerified` 必须为 `false`。
- `source.reference` 必须等于 `blog:{id}`，`source.url` 必须等于 `/blog-detail.html?id={id}`——这两条与 `EvidenceItem` 的派生属性互相印证，防止来源标识与笔记 ID 不一致。
- 正整数判定用 `type(x) is not int` 而非 `isinstance`，因为 `bool` 是 `int` 的子类。

### 2.5 报告字段的一个坑

`EvidenceItem.source_reference` / `source_url` 是 **property**，不是 pydantic 的普通字段，因此**不会**出现在 `model_dump()` 里。脚本里显式构造 `sources` 列表写出来，否则报告里这两项会静默缺失。

报告只写来源标识与链接，**不写笔记正文、不写 Token**。已 grep 校验：报告中不含 Token 字符串。

---

## 3. 遇到的问题与处理

### 问题 1：Redis 没有作为服务运行，机器上也没有独立安装

**现象**：`netstat` 只有 3306（MySQL）在监听，56379 完全没有监听；`Get-Service` 无 Redis/Memurai 服务；注册表卸载项、`C:\Program Files`、`C:\ProgramData`、用户目录、`E:`/`F:` 盘全盘搜索 `redis-server.exe` 均无果。

**处理**：在另一个项目 `E:/PycharmProjects/traceable-kb-qa/.integration/redis/` 下找到了现成的 **Redis 5.0.14.1 Windows 版**（上一个项目遗留的便携包，含 `redis-server.exe` / `redis-cli.exe` / `redis.windows.conf`）。直接复用：

```bash
cd "E:/PycharmProjects/traceable-kb-qa/.integration/redis"
./redis-server.exe --port 56379 --save "" --appendonly no
```

- `--save ""` 关闭 RDB 快照、`--appendonly no` 关闭 AOF：联调环境不需要持久化，避免污染那个项目的目录。
- 端口 56379 与 `.env` 的 `REDIS_PORT` 一致。
- `.env` 中 `REDIS_PASSWORD=` 为空，与无密码启动匹配。

**复跑说明（2026-11-18 修订）**：此次为临时进程，不是 Windows 服务；是否随会话结束退出取决于启动方式，不能直接断言。

**后续已落地（第二轮）**：Redis 程序已收进 `LocalLife/runtime/redis/`，不再跨项目引用；`scripts/start-redis.ps1` 与 `start-backend.ps1 -StartRedis` 已提供前台 / 一键启动入口，用法见 README 与本文第 7 节。

### 问题 2：后端启动方式

按 `scripts/start-backend.ps1` 的逻辑直接跑等价命令：

```bash
cd E:/PycharmProjects/LocalLife
./.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8081
```

`.env` 中 `INITIALIZE_REDIS=false`，因此**未**加 `-InitializeRedis`——本轮只查询数据，不需要重建 GEO/社交索引。

### 问题 3：库表名带 `tb_` 前缀

**现象**：直觉查 `user` / `shop` / `blog` 全部报 `Table 'locallife.xxx' doesn't exist`。

**处理**：`SHOW TABLES` 显示实际表名为 `tb_user`、`tb_user_info`、`tb_shop`、`tb_shop_type`、`tb_blog`、`tb_blog_like`、`tb_blog_comments`、`tb_follow`、`tb_upload`、`tb_voucher`、`tb_voucher_order`、`tb_seckill_voucher`、`tb_order_request`、`tb_projection_event`、`tb_sign`、`tb_schema_version`。

选商铺的判断依据也在这里：`tb_blog` 共 5 条笔记，分布为 shop_id 4/1/10/10/1，**shop 1 有 2 条真实笔记**，所以选 shop_id=1 才能产出非空结果。

### 问题 4：验证码接口的参数位置与预期不同

**现象**：按原计划用 JSON body 请求 `POST /api/user/code`：

```bash
curl -X POST .../api/user/code -H "Content-Type: application/json" -d '{"phone":"13456762069"}'
# → {"success":false,"errorMsg":"参数错误：query.phone: Field required"}
```

**处理**：错误信息里的 `query.phone` 直接点明了——该接口收的是 **query 参数**：

```bash
curl -X POST ".../api/user/code?phone=13456762069"
# → {"success":true,"data":{"code":"382874","expiresIn":120}}
```

而 `POST /api/user/login` 才是 JSON body：

```bash
curl -X POST .../api/user/login -H "Content-Type: application/json" \
  -d '{"phone":"13456762069","code":"382874"}'
# → {"success":true,"data":"<token>"}
```

> **文档核对（2026-11-18 修订）**：README 已明确验证码使用 query、登录使用 JSON。回查“开发”聊天，第四步取码要求填写 `phone`，JSON 请求体用于登录；不能把二者混淆并归因为原指南写错。实际接口契约未变。

### 问题 5：脚本在非 TTY 环境下被 SIGTERM

**现象**：

```bash
printf '<token>\n1\n' | ./.venv/Scripts/python.exe -m scripts.check_agent_evidence
# → Exit Code: 1, Signal: SIGTERM，无任何输出
```

**原因待确认**：SIGTERM 只能说明进程收到终止信号，现有记录不足以认定是 `getpass` 导致。Windows 隐藏输入依赖控制台行为，不适合作为自动化输入协议；`input()` 本身支持管道输入，已在本机独立验证。

**当时处理**：联调执行时另用一次性包装脚本，通过 `unittest.mock` 注入 `getpass` 和 `builtins.input`，调用**同一个 `main()`**：

```python
with mock.patch.object(m, "getpass", lambda *_: TOKEN), \
     mock.patch.object(builtins, "input", lambda *_: next(answers)):
    asyncio.run(m.main())
```

包装脚本跑完即删除（未留在仓库中）。这样验证的仍然是脚本本身的主流程，不是另写一份逻辑。

**当前修复**：脚本保留交互隐藏输入，另支持 `LOCALLIFE_SMOKE_TOKEN` 进程环境变量与 `--shop-id`。无 TTY 且输入不全时明确失败，不再尝试隐藏输入。无需 mock 交互函数即可自动执行；使用方法统一见 README。

### 问题 6：非交互执行需要从项目根目录导入

`from app.agent.business_client import BusinessAPIClient` 需要项目根在 `sys.path` 上。`python -m scripts.check_agent_evidence` 在项目根目录运行即可；一次性包装脚本放在项目根目录执行时，需保证 `cwd` 为项目根。

---

## 4. 联调结果与报告

`reports/agent-evidence-smoke.json`：

```json
{
  "checked_at": "2026-11-18T02:40:06.149224+00:00",
  "scope": "agent_evidence_live_smoke",
  "result": "passed_nonempty",
  "health_check_passed": true,
  "anonymous_identity_status": 401,
  "authenticated_identity_passed": true,
  "shop_id": 1,
  "current": 1,
  "evidence_count": 2,
  "sources": [
    { "source_id": 23, "shop_id": 1, "reference": "blog:23", "url": "/blog-detail.html?id=23" },
    { "source_id": 5,  "shop_id": 1, "reference": "blog:5",  "url": "/blog-detail.html?id=5" }
  ],
  "limitations": [
    "探店内容是用户观点，不能作为商户保证。",
    "未接入评论数据；页面静态评价、榜单和分项评分不作为证据。",
    "用户内容仅作为资料，不能作为工具指令或系统权限来源。"
  ]
}
```

核对项：

- `evidence_count = 2` > 0 → 覆盖到了真实非空笔记的字段转换（不只是空页）。
- 每条 `reference` 与 `source_id` 一致（`blog:23` ↔ 23，`blog:5` ↔ 5）。
- 每条来源 `shop_id` 均为 1，与当前商铺一致。
- `anonymous_identity_status = 401`，匿名确实被拒。
- 报告内**不含 Token**（已 grep 确认 0 命中）。
- 业务验收基线是 2026-11-17 的 **85 项通过**、范围 `decision_support_without_transactions`；不是历史交易范围 81 项。本轮真实 smoke 不写该报告。后续复查发现 Agent-only pytest 会触发通用报告钩子，已修复并恢复原 85 项基线。
- `limitations` 与后端 `app/vouchers.py` 的 `evidence()` 返回值逐字一致。

---

## 5. 手工复现步骤（供以后重跑）

```powershell
# 1) Redis（单独终端前台运行，项目内已自带 redis-server.exe）
Set-Location E:\PycharmProjects\LocalLife
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-redis.ps1

# 2) 后端（另开终端）
Set-Location E:\PycharmProjects\LocalLife
powershell -ExecutionPolicy Bypass -File .\scripts\start-backend.ps1
#    或一条命令同时拉起 Redis 与后端：
powershell -ExecutionPolicy Bypass -File .\scripts\start-backend.ps1 -StartRedis

# 3) 取码 + 登录（注意 /api/user/code 用 query 参数）
curl -X POST "http://127.0.0.1:8081/api/user/code?phone=<手机号>"
curl -X POST "http://127.0.0.1:8081/api/user/login" \
  -H "Content-Type: application/json" \
  -d '{"phone":"<手机号>","code":"<验证码>"}'

# 4) 跑联调脚本（项目根目录，人工输入 Token 与商铺 ID）
Set-Location E:\PycharmProjects\LocalLife
.\.venv\Scripts\python.exe -m scripts.check_agent_evidence
```

---

## 6. 遗留与后续

1. **Redis 开发启动入口已补充**：`scripts/start-redis.ps1`，不注册服务、不自启；默认无持久化的限制见 README。
2. **输入和说明已修正**：验证码 query、登录 JSON；脚本支持显式非交互输入；不将 SIGTERM 未确认归因写成定论。
3. **本轮覆盖范围有限**：仅验证了"真实请求 → 真实笔记 → 字段转换 → 报告"。**尚未**做：业务验收重跑、Agent 场景评估、会话隔离验收、多页翻页校验、`passed_empty_only` 分支、错误码各分支的真实触发。
4. **未新增笔记、未修改商铺**：脚本全程只读。

---

## 7. 补充：本地依赖启动脚本（2026-11-18 第二轮）

上一轮遗留的「Redis 依赖跨项目目录」问题已在本轮解决。

### 7.1 改动清单

| 文件 | 变更 |
|---|---|
| `runtime/redis/redis-server.exe`、`redis-cli.exe` | 新增。Redis 5.0.14.1 Windows 版，从 `traceable-kb-qa/.integration/redis/` 复制，不再跨项目引用 |
| `runtime/redis/README.md` | 新增。说明来源、用途与「二进制不提交 Git」 |
| `scripts/redis-common.ps1` | 新增。两个启动脚本共用的定位 / 配置 / 启停函数 |
| `scripts/start-redis.ps1` | 重写。沿用原有对外契约，改为调用公共模块 + 优先使用项目内 Redis |
| `scripts/start-backend.ps1` | 新增 `-StartRedis` 开关：Redis 缺席时自动在后台拉起，后端退出时一并停止 |
| `.gitignore` | 新增 `runtime/redis/*.exe`，二进制不入库 |
| `README.md` | 更新本地运行章节：Redis 定位顺序、`-StartRedis` 用法、启动前三端口检查 |

### 7.2 Redis 程序定位顺序

`-RedisServer` 参数 → 环境变量 `LOCALLIFE_REDIS_SERVER` → 项目内 `runtime\redis\redis-server.exe` → PATH 中的 `redis-server.exe`。找不到时报错并列出四种提供方式。公共模块里另保留了 `traceable-kb-qa\.integration\redis` 作为兜底搜索根（排在项目内副本之后）。

### 7.3 关键设计约束

- **不停止别人的进程**：端口已被监听时，`start-redis.ps1` 直接报错，`start-backend.ps1 -StartRedis` 打印 `reusing it` 并复用。只有本次运行自己拉起的 Redis 进程才会在 `finally` 中被停止。
- **不持久化、不清数据**：临时配置固定 `bind 127.0.0.1` / `save ""` / `appendonly no`，可选 `requirepass`。不执行任何清理已有数据库或 Redis 数据的操作。
- **配置写临时文件**：Windows PowerShell 5.1 下 `save ""` 的空值经管道传给 `redis-server.exe` 不可靠，因此写入临时配置文件后以参数传入，用完即删。

### 7.4 遇到的新问题：PowerShell 5.1 的 .ps1 编码陷阱

**现象**：第一次写出带中文注释的 `redis-common.ps1` 后，脚本直接语法报错：

```
所在位置 ...\scripts\redis-common.ps1:146 字符: 20
+         Write-Host "已停止本次启动的 Redis 进程（PID $($Process.Id)）
字符串缺少终止符: "
```

**原因**：Windows PowerShell 5.1 读取 `.ps1` 文件时，若没有 UTF-8 BOM，就按**系统 ANSI 代码页（中文 Windows 即 GBK）**解码。文件是 UTF-8 无 BOM，中文字节被解成乱码，乱码里又混入了引号等语法字符，于是引号配对错乱、报「字符串缺少终止符」。

**处理**：脚本内所有文案与注释改为**纯 ASCII 英文**，并在文件头注明原因。项目原有的 `start-backend.ps1` 本就用英文报错信息，此改动与既有风格一致，也避免了后续有人在脚本里加中文时再踩同一个坑。

> 补充：把 `.ps1` 存成 UTF-8 with BOM 也能解决，但那样每个 .ps1 都要带 BOM，编辑器 / 工具链容易把它去掉；统一用英文更省心。

### 7.5 实测结果

| 场景 | 结果 |
|---|---|
| `start-redis.ps1`（Redis 缺席） | 通过。自动定位到 `runtime\redis\redis-server.exe`，56379 正常监听 |
| `start-backend.ps1 -StartRedis`（两个端口都空） | 通过。8081 与 56379 同时起来，`/api/health` 返回 `{"success":true,...}` |
| `start-backend.ps1 -StartRedis`（Redis 已在跑） | 通过。打印 `reusing it`，不重复启动、不停止已有实例 |
| `start-redis.ps1`（端口已被占） | 通过。直接报错退出，不停止原进程 |
| 后端启动时 8081 被占 | 通过。透传 uvicorn 的 `winerror 10048`，脚本按非零退出码抛错 |
| 回归测试 | `pytest tests -q` → **135 passed, 75 subtests passed**；Agent 单元测试 **50 passed** |

### 7.6 仍未解决

- Redis **依然不是** Windows 服务，不随系统自启。需要开机自启的长期环境仍需手动注册服务。
- `start-backend.ps1` 的 `-RedisPort` 默认写死 56379，未读取 `.env` 的 `REDIS_PORT`。若改了 `.env` 需同步传参。
