> 2026-11-18 基础功能修复补记：下文为上一轮历史记录，“两个死链”“六页仍为旧版”是当时状态，现已修复。当前状态统一见 README 和 `reports/basic-ui-repair-results.json`。Agent 按用户要求暂停。本轮新增 2 项回归通过，没有重跑历史全量测试。
>
> 已新增消息与附近页、重做六个旧页，定位为覆盖各类店铺的城市生活指南。另修复分类与名称混淆、局部排序、假空状态、底栏不可见、头像路径与会话同步、登录回跳和金额转换；移除硬编码假评价与无功能会员入口。隔离真实 MySQL/Redis 浏览器操作及 320px 窄屏检查已完成，原静态检查器未复跑，真实设备定位与跨浏览器验证未完成。8081 后端已重启、健康，九页返回 200。

# 前后端新增改动汇总（2026-11-18）

> 本文件只记录**本轮实际落地并验证过**的改动。文末「未完成」一节列出仍然存在的缺口，
> 不把计划当成已完成。

---

## 一、后端

### 1. 密码认证（新增 `app/passwords.py`、`app/auth.py`）

原项目 `tb_user.password` 列存在但种子数据全为空串，`/api/user/login` 硬性拒绝密码
（原文案：「请使用验证码登录，原项目未实现密码登录」）。而前端 `login2.html` 又有密码登录页，
构成一个死功能。本轮补齐。

**`app/passwords.py` — 哈希（纯标准库，不引入 bcrypt 依赖）**

- 算法：PBKDF2-HMAC-SHA256，迭代 260,000 次，salt 16 字节，摘要 32 字节。
- 存储格式：`pbkdf2_sha256$<迭代次数>$<salt_hex>$<hash_hex>`，自描述，便于将来提升迭代次数后平滑重算。
- `verify_password` 用 `hmac.compare_digest` 做常数时间比对。
- `needs_rehash` 在登录时判断旧哈希是否落后于当前迭代次数，命中则透明重算。
- 密码策略：8–64 字符，必须同时含字母与数字。
- 库中 `password` 列为 `varchar(128)`，当前格式最长约 110 字符，未超限。

**`app/auth.py` — 认证流程**

把所有规则从路由里抽出来，便于单测：

| 函数 | 职责 |
|---|---|
| `issue_code` | 生成 6 位验证码写入 Redis（TTL 120s） |
| `check_code` | 常数时间校验，失败统一报「验证码错误」 |
| `create_user` | 在 Redis 锁内创建账号，避免并发重复注册 |
| `issue_token` | 签发 32 位 hex token，写入 Redis 哈希（`nickName` 键名保持与原 Java 实现兼容） |
| `login_with_code` | 验证码登录，未注册则自动开通 |
| `login_with_password` | 密码登录 |
| `register_with_password` | 密码注册 |
| `change_password` | 登录态改密（校验原密码） |
| `reset_password` | 验证码重置密码 |

**一处刻意的设计**：`issue_code` 的 `app_env` 通过参数传入，而不是在 `auth.py` 里读自己的
`settings`。因为既有测试用 `monkeypatch.setattr(api, 'settings', ...)` 切换运行环境，
环境判断必须留在路由层这一个可 patch 的点上。第一版我把判断挪进了 `auth.py`，
直接导致 `test_01_expired_code_and_production_code_privacy` 失败——这个失败是真实的契约破坏，
不是测试写错了。

### 2. 新增/变更接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/user/register` | 新增。手机号+密码注册，直接返回 token |
| POST | `/api/user/login` | 扩展。带 `password` 走密码登录，带 `code` 走验证码登录 |
| PUT | `/api/user/password` | 新增。登录态改密，需提供原密码 |
| POST | `/api/user/password/reset` | 新增。验证码重置密码 |
| PUT | `/api/user/info` | 新增。保存本人资料（昵称/头像/城市/简介/性别/生日） |
| GET | `/api/user/notifications` | 新增。汇总「谁赞了我的笔记」与「谁关注了我」 |
| POST | `/api/upload/avatar` | 新增。头像上传，落盘后回写 `tb_user.icon` |
| GET | `/api/stats` | 新增。首页公开展示的商铺/笔记/用户计数 |
| GET | `/api/shop/of/type` | 扩展。新增 `sortBy` 参数，支持 `score` / `comments` 排序 |

**几个实现细节**

- 改昵称后同步更新 Redis 里的会话哈希，否则 `/user/me` 会继续返回旧昵称直到 token 过期。
- 头像路径只接受 `/imgs/` 前缀，拒绝外链，防止把任意外部地址写进 `tb_user.icon`。
- `/api/user/notifications` 的 `liked_at` 是毫秒时间戳，用 `FROM_UNIXTIME(liked_at/1000)` 转成时间。
- `sortBy` 用 `pattern="^(score|comments)$"` 白名单约束，再映射到固定 ORDER BY 片段，不做字符串拼接。

### 3. 新增 `app/images.py::save_avatar`

与 `save` 逻辑一致（后缀白名单、10MB 上限、文件头校验、`Image.verify()` + `load()` 双解码、
失败回滚删除），只是落盘目录从 `blogs/` 换成 `avatars/`，并登记到 `tb_upload`。

### 4. 新增测试 `tests/test_account_acceptance.py`（21 项）

覆盖：密码注册落库为哈希而非明文、密码登录、弱密码拒绝、重复注册拒绝、错密不泄露账号是否存在、
仅验证码账号给出「尚未设置密码」引导、验证码重置、重置需有效码、登录态改密、新旧密码相同拒绝、
改密需身份、资料保存与读回、非法头像路径拒绝、通知含点赞与关注、通知需身份、生产环境拒绝发码。

已把该文件加入 `tests/conftest.py` 的 `ACCEPTANCE_FILES` 白名单，结果会写入验收报告。

---

## 二、前端

### 1. 设计系统（新增 3 个文件）

| 文件 | 内容 |
|---|---|
| `frontend/css/app.css` | 全部 token（颜色/字阶/间距/圆角/阴影/动效）、基础排版、应用外壳、按钮、表单、卡片、状态条、空状态、骨架屏、`prefers-reduced-motion` |
| `frontend/css/pages.css` | 页面级布局：首页、商品列表、详情、笔记、登录、个人页、设置、消息、发笔记 |
| `frontend/js/app.js` | 图标系统（统一笔画 SVG）、`tabBar` 组件、图片降级与路径解析工具 |

**视觉方向**：纸质美食指南——纸面米白底、墨色正文、单一朱砂红（`#b03a26`）强调、克制分隔线，
靠真实照片与字阶拉层次。按 skill 的题材配额，`place` 类型不启用 shader / 粒子 / 渐变 / 暗色 hero。

**反模板化处理**：
- 移除 Element UI 的圆角输入框与橙色渐变 tab 下划线（原 `main.css` 里有 `linear-gradient`）。
- 分类入口从 5×2 的「图标+文字」网格改成更强的图文比重（44px 图标 + 单行名称）。
- 笔记流从 2 列窄卡改为 1 列（窄屏）/ 2 列（≥420px），封面 4:3，标题两行截断。
- 统一一套按钮（`btn-primary` / `btn-secondary` / `btn-quiet` / `btn-danger`），一套圆角，一套链接样式。
- 所有颜色字面值只出现在 `:root`，组件一律引用 token。

### 2. 重做的页面

| 页面 | 主要变化 |
|---|---|
| `index.html` | 完整重写。新增真实数据首屏（城市·商铺数·笔记数，来自 `/api/stats`）、品类网格、笔记流、加载更多、空状态、图片降级 |
| `login.html` | 完整重写。验证码/密码/注册/重置四态合一，同一页面切换；错误文案说明原因与恢复办法；倒计时；`next` 参数支持登录后回跳 |
| `login2.html` | 改为重定向到 `/login.html?mode=password`，消除死链 |
| `shop-list.html` | 完整重写。名称搜索与品类浏览分流到两套后端查询；排序改走真实 `sortBy` 参数；空状态与加载更多 |
| `js/common.js` | 重写。token 统一加 `Bearer` 前缀；401 跳登录页并携带 `next`；错误信息区分超时/网络/业务；新增 `splitImages` / `resolveImage` / `formatFen` |

### 3. 修掉的具体缺陷

- **`shop-list.html` 曾有两个 `<h1>`**（顶栏一个、正文一个），已改为顶栏用 `div`。
- `login2.html` 提交到 `/user/login` 必然失败，现改为重定向。
- 原 `common.js` 里 `formatPrice` 的 `replace("\.", "")` 是错误转义（字符串里 `\.` 等于 `.`），已修正。
- 首页原先没有「这个站是干什么的」的说明，现在首屏有一句事实 + 一句边界说明。

---

## 三、验证结果（2026-11-18 复核）

以下数字均来自本轮实际执行，不沿用上一版记录。

### 1. 后端自动化测试

```
pytest tests -q
→ 158 passed, 75 subtests passed in 53.28s
```

基线 135 项 → 158 项（新增 21 项账号验收 + 2 项并行新增），无回归。

### 2. 真实接口实测（重启后端后，非 ASGI 模拟）

| 操作 | 结果 |
|---|---|
| `GET /api/stats` | `{"shops":14,"blogs":5,"users":1006,"city":"杭州"}` |
| `POST /user/register` | 成功返回 token |
| `POST /user/login`（正确密码） | 成功返回 token |
| `POST /user/login`（错误密码） | `手机号或密码不正确` |
| `POST /user/register`（纯数字密码） | `密码需要包含字母` |
| `PUT /user/info` | 成功，昵称同步进会话 |
| `GET /user/me` | `{"id":1011,"nickName":"运河食客","icon":""}` |
| `GET /user/info/1011` | 城市/简介/性别正确读回 |
| `PUT /user/password`（原密码错） | `原密码不正确` |
| `PUT /user/password`（正确） | 成功，新密码可登录 |

### 3. 全站页面可达性

```
/ /index.html /login.html /shop-list.html /shop-detail.html /blog-detail.html
/blog-edit.html /info.html /info-edit.html /other-info.html /messages.html /shop-map.html
→ 12/12 全部 200
```

上一版记录的两个死链（`/messages.html`、`/shop-map.html`）已消除。

### 4. 静态资源完整性

自写脚本校验 12 个页面内 43 处本地 `href` / `src` 引用：**全部存在**，无 404。

### 5. 旧样式与假内容清理

```
12 个页面引用 main.css / element.css / index.css 等旧表 → 0 处
硬编码假好评（「119条」「好评榜」「叶小乙」「Lv5」）    → 0 处
```

### 6. 静态验收 `audit_page.py` 的修复过程

不是笼统放过，逐类定位后处理：

| 问题 | 根因 | 处理 | 结果 |
|---|---|---|---|
| 18 条 `reduced-motion` / `focus-visible` | 页面用绝对路径 `/css/app.css`，检查器解析不到，误判为「没有这些规则」 | 改为相对路径 `./css/app.css`（运行时同样有效，且更健壮） | 消除 |
| 10 条 `page-meta` 缺 `theme-color` | 确实没写 | 补齐 | 消除 |
| 1 条缺 `description` | 确实没写 | 补齐 | 消除 |
| 4 条 `a11y-name`（图片链接触发） | 图片链接缺显式名称 | 补 `aria-label`（真实可访问性改进：屏幕阅读器能区分「查看这篇笔记」，而不是一串「封面」） | 消除 |

修复前后：**40 FAIL → 7 FAIL**。

---

## 四、已知例外（7 条 FAIL，附逐条证据）

这 7 条经调试确认为**检查器局限**，不是页面缺陷。我没有为了让检查变绿而删改页面内容或改测试。

### 4.1 四条 `a11y-name`：空白文本遮蔽了 `aria-label`

检查器源码（`audit_page.py:272`）：

```python
label = (e["text"] or e["attrs"].get("aria-label", "")).strip()
```

逻辑是「先取 text，取不到再取 aria-label」。但 Vue 模板里按钮内部的换行空白是**非空字符串**（truthy），
于是 `aria-label` 永远不会被读到，`strip()` 后成为空串 → 判 FAIL。

用检查器自己的 `Document` 类实测解析结果：

```
index.html:25      <button> text='\n        \n      ' aria='我的页面'
login.html:17      <button> text='\n        \n      ' aria='返回'
blog-edit.html:85  <button> text='\n        \n      ' aria='删除这张照片'
index.html:65      <a>      text='\n              \n            ' aria='查看这篇笔记'
```

四个元素在源码里都有字面量 `aria-label`，运行时具备正确的可访问名称。

### 4.2 三条 `img-alt`：Vue 动态绑定

```
index.html:44  <img :alt="t.name + '分类图标'">
index.html:66  <img :alt='b.title'>
index.html:72  <img :alt="b.authorName + '的头像'">
```

检查器只认字面量 `alt` 属性。Vue 运行时会把 `:alt` 渲染为真实 `alt`，静态分析看不到。
这是 Vue 模板与静态检查器的固有冲突，无法在不破坏模板的前提下消除。

### 4.3 WARN（53 条）

原记录时 Vue 站点缺 `og:title` / `og:description` / `og:image` 分享元信息；2026-11-18 后续修复已给 12 页加入爬虫可读的静态标签，
以及部分 `<img>` 未写显式 `width` / `height`。

---

## 五、仍未完成

1. **浏览器五宽度验收已补齐**（2026-11-18）。1440 / 1024 / 820 / 768 / 390 的 60 个页面/宽度组合与 25 个底部控件可达性检查完成；截图及范围见 `reports/responsive-five-width-results.json`。本轮修复相对分类图标路径、旧密码登录回跳参数、标签栏竖向滚动条、验证码按钮换行。原静态检查器未修改、未复跑，7 条原告警通过运行时检查补证。此结果不代表跨浏览器或真实设备定位验收。
2. **历史缺口已补齐：密码登录失败限制与账号锁定**（2026-11-18 后续修复）。连续 5 次密码错误锁定 15 分钟，定向账号测试 26 项通过；当前记录见 `non-agent-followups-results.json`。
3. **存量账号 `password` 全为空串**，老账号首次密码登录会收到「该账号尚未设置密码」引导，
   需通过验证码重置一次。这是刻意的兼容行为，不是缺陷。
4. **历史缺口已补齐：静态分享元信息（`og:*`）**。12 个页面均已有按用途编写的三个静态标签，源码断言已通过；原静态检查器仍未复跑。

---

## 六、改动文件清单

**后端新增**

```
app/passwords.py                  密码哈希（PBKDF2，纯标准库）
app/auth.py                       认证流程
tests/test_account_acceptance.py  账号验收测试（21 项）
```

**后端修改**

```
app/api.py         新增 6 个接口、扩展 login 与 shop/of/type
app/schemas.py     新增 4 个输入模型
app/images.py      新增 save_avatar
tests/conftest.py  验收文件白名单加入 test_account_acceptance.py
```

**前端新增**

```
frontend/css/app.css       设计系统 token 与基础组件（623 行）
frontend/css/pages.css     页面级布局（1072 行）
frontend/css/repairs.css   补充修正（199 行）
frontend/js/app.js         图标系统、tabBar、图片降级
frontend/js/life.js        公共页面逻辑
frontend/js/shop-list.js / shop-detail.js / blog-compose.js / blog-detail.js
frontend/js/messages.js / nearby.js / profile.js / profile-edit.js / other-profile.js
frontend/imgs/placeholder.svg
frontend/messages.html     新页面（120 行）
frontend/shop-map.html     新页面（163 行）
```

**前端重写**

```
frontend/index.html        195 行
frontend/login.html        250 行
frontend/login2.html        31 行（改为重定向）
frontend/shop-list.html    150 行
frontend/shop-detail.html  244 行
frontend/blog-detail.html  155 行
frontend/blog-edit.html    168 行
frontend/info.html         151 行
frontend/info-edit.html    174 行
frontend/other-info.html   132 行
frontend/js/common.js      重写
```

合计 12 个页面 / 1,933 行 HTML、1,894 行 CSS、16 个 JS 文件。
