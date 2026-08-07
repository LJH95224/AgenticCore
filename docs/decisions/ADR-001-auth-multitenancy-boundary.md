# ADR-001：正式鉴权与多租户数据边界

## 状态

Proposed

## 日期

2026-08-07

## 背景

AgenticCore 当前只挂载 V2 API，接口尚未启用正式身份认证。RAG 权限过滤通过
`RAG_DEFAULT_ROLE=ALL` 提供开发期基线，`kb_ids`、`session_id` 等请求字段由客户端提交，
但尚未和用户身份、租户或资源成员关系绑定。当前核心表也没有租户字段：

- `knowledge_bases.name` 是全局唯一，无法表达租户内的同名知识库。
- `chat_sessions` 没有创建主体或租户归属，任意拿到 ID 的请求都可能进入同一查询路径。
- `agent_traces`、`query_analytics`、`eval_tasks` 缺少显式租户维度，审计和聚合无法可靠隔离。
- 文件和消息依赖 `kb_id` / `session_id` 间接归属，后台 Celery 任务也没有统一的身份上下文契约。

正式鉴权和多租户属于接口、数据模型、检索过滤及后台任务边界的共同变化，不能通过在单个
endpoint 增加一个可选 Header 逐步拼接。需要先固定身份来源、授权顺序、数据迁移和回滚方式，
再进入代码实施。

## 决策

### 1. 使用外部 OIDC/OAuth2 JWT，AgenticCore 不保存用户密码

生产 API 使用 Bearer JWT。服务只验证签名和标准声明，不实现自有登录、密码重置或用户密码存储。
IdP 厂商保持可替换，配置至少包括 issuer、audience、JWKS URL、时钟偏差、租户声明名和角色声明名。
验证必须检查：

- 签名算法和 JWKS `kid`，支持密钥轮换并设置缓存有效期；
- `iss`、`aud`、`exp`、`nbf`，必要时校验 `azp`；
- `sub` 非空，并将外部主体 ID 按原值保存，不把 JWT 中的显示名当作身份；
- 租户声明能映射到启用中的内部租户；缺少租户声明时生产请求拒绝。

开发环境可以使用显式 `off` 或 `shadow` 模式，但生产启动检查必须要求 `enforce`，不能以
`RAG_DEFAULT_ROLE=ALL` 作为生产默认权限。

AgenticCore 按独立系统建设，不依赖某个上游用户服务的源码或数据库。若部署环境已有 Java
用户/身份服务，后续通过 OIDC/OAuth2、JWT/JWKS 或明确版本化的授权 API 做适配；Java 服务是
可替换的外部身份提供方，而不是 AgenticCore 的内部模块。本阶段不建设本地登录、密码、用户
资料或第二套用户模块。

### 2. 用不可变 Principal 贯穿请求，不信任客户端租户字段

FastAPI 认证依赖生成不可变 `Principal`，至少包含 `subject_id`、内部 `tenant_id`、规范化角色、
token `jti`（如有）和认证来源，并放入请求级 ContextVar。检索、服务层和工具只读取 Principal
及资源授权结果，不从 `body.kb_ids`、`X-Tenant-ID` 或 LLM 工具参数推断身份。

客户端提交的 `kb_ids` 只能表示“请求希望检索的范围”，服务层必须先验证这些 KB 属于当前租户、
且主体拥有对应的 viewer/editor 权限；无权资源统一返回 404，避免泄露资源存在性。认证失败返回
401，已认证但无操作权限返回 403，沿用现有统一异常翻译链路。

### 3. 采用共享 PostgreSQL schema + tenant_id，先应用层隔离再启用 RLS

不为每个租户创建独立 PostgreSQL schema。租户、成员关系和业务数据使用同一 schema，通过
`tenant_id`、资源成员关系和组合索引隔离。身份系统仍由外部 IdP 管理，数据库只保存租户映射和
主体在租户/知识库中的授权关系。

首期模型边界如下：

| 对象 | 首期变化 | 约束/用途 |
|---|---|---|
| `tenants` | 新表：内部 UUID、外部租户 ID、状态、时间 | 外部 claim 映射的唯一来源 |
| `tenant_memberships` | 新表：`tenant_id`、`subject_id`、角色、状态 | 租户级 admin/editor/viewer 权限 |
| `knowledge_base_memberships` | 新表：`tenant_id`、`kb_id`、`subject_id`、角色、状态 | 资源级 viewer/editor 覆盖 |
| `knowledge_bases` | 增加 `tenant_id`、`created_by_subject` | 唯一约束改为 `(tenant_id, name)` |
| `chat_sessions` | 增加 `tenant_id`、`created_by_subject` | 会话只能由同租户主体读取和修改 |
| `kb_files` / `chat_messages` | 增加 `tenant_id` | 便于索引、清理和后续 RLS，写入时校验父资源一致 |
| `eval_tasks` / `agent_traces` / `query_analytics` | 增加 `tenant_id` | 审计、评估和聚合不能跨租户 |

对于带 `kb_id` 或 `session_id` 的表，迁移和 ORM 应使用组合外键或等价的服务层不变量，防止
`tenant_id` 与父资源不一致。Milvus Collection 和 Neo4j 节点继续按现有 `kb_id` 命名/属性隔离，
但只有完成 PG 授权的 KB 才能进入向量或图谱调用。

上述租户和成员关系是 AgenticCore 资源授权的可选本地投影，不等同于本地用户模块。若外部
身份/授权服务能够稳定提供 KB/session 级授权查询，可以由 AgenticCore 通过适配器消费授权结果，
再根据延迟、可用性和审计要求决定是否落地最小权限投影。

### 4. 后台任务显式传递执行上下文

Celery 任务参数必须包含内部 `tenant_id`、资源 ID 和发起主体（或服务主体），不能依赖请求
ContextVar 跨进程传播。任务执行时重新加载租户/资源状态并做权限和状态校验；日志只记录脱敏主体摘要，
不记录原始 JWT。这样可以覆盖入库、评估、标题/摘要生成、清理和重试任务。

### 5. 采用 shadow → enforce 灰度，不做破坏性回滚

上线顺序固定为：

1. 建表、加可空列、建立索引和审计查询，不改变现有请求行为。
2. 为存量数据建立明确的 legacy tenant 映射；映射不完整时迁移失败，不静默归入 `ALL`。
3. 应用进入 `shadow`：验证 JWT、计算授权结果并记录拒绝原因，但不改变允许请求；补齐漏查资源的指标。
4. 小范围内部租户进入 `enforce`，确认 401/403/404、检索过滤、后台任务和删除链路后扩大范围。
5. 生产稳定后再评估 PostgreSQL RLS；RLS 的连接级租户变量必须使用事务内 `SET LOCAL`，不能
   把租户状态泄漏到连接池中的下一次请求。

回滚只关闭 enforcement 开关或回退应用版本，保留新增列、租户映射和审计数据。正式环境不执行
自动 downgrade 或删除租户列；若迁移发现存量映射不完整，应在约束收紧前停止发布并修复映射。

## 迁移方案

### 阶段 A：预检和映射

- 备份生产数据库，统计各业务表行数、孤儿外键和没有明确 KB/session 归属的记录。
- 通过显式 `LEGACY_TENANT_ID` 或一次性映射表创建 legacy tenant，禁止用固定默认角色代替租户。
- 计算 `knowledge_bases`、sessions、files、messages、eval、trace、analytics 的回填数量，
  将无法映射的行列为阻塞项。

### 阶段 B：Alembic additive migration

- 新建 `tenants`、`tenant_memberships`、`knowledge_base_memberships`。
- 为业务表增加可空 `tenant_id` 和主体字段，先建立非唯一索引；回填并核对行数和父资源一致性。
- 将全局 KB 名称唯一约束替换为 `(tenant_id, name)`，再把租户字段收紧为 `NOT NULL`。
- 为复合父子关系、状态和主体授权增加外键/索引；迁移必须支持 offline SQL 审查和 online 执行。
- 更新 ORM、服务查询、Milvus/Neo4j 调用前置授权和 Celery 参数后，才移除生产对 `ALL` 的依赖。

### 阶段 C：验证与切换

- 单测覆盖 JWT 无效、过期、错误 issuer/audience、缺租户、密钥轮换和角色映射。
- 接口回归覆盖跨租户 KB/session/file/evaluation/trace/analytics 的读写拒绝、同租户角色矩阵、
  IDOR、后台任务上下文和删除补偿。
- 真实 PG 验证回填计数、组合约束、索引命中和事务内租户上下文；再对内部租户开启 enforce。

## 备选方案

### 自建密码登录和本地用户表

拒绝。会引入密码哈希、找回、MFA、会话撤销和密钥运维，不是当前后端的核心能力；外部 IdP 已能
提供统一身份和密钥轮换。

### 信任 `X-Tenant-ID` 或 body 中的租户字段

拒绝。Header/body 是不可信输入，无法阻止 IDOR，且会让检索、工具和后台任务产生不同的权限来源。

### 每租户一个 PostgreSQL schema

暂不采用。隔离边界清楚但会放大迁移、连接池、备份和监控数量；当前业务规模与现有 schema_translate_map
更适合共享 schema + tenant_id。高合规租户将来可单独评估物理库隔离。

## 后果

- 正面：身份来源清晰，资源授权集中，查询/检索/图谱/后台任务可以使用同一租户上下文；迁移可审计、
  可分阶段灰度，应用回滚不依赖破坏性数据库 downgrade。
- 代价：新增租户、成员关系和组合索引；所有服务查询、任务参数和测试 fixture 都要显式带租户；
  OIDC/JWKS 不可用时生产必须 fail-closed，健康检查和本地开发需要明确豁免边界。
- 未决项：具体 IdP、Java 服务的 JWT claim 名称或授权 API、租户管理员来源、权限管理 UI 和
  RLS 开启时点，需在实现 ADR 评审或迁移前根据部署环境确定，不在本 ADR 中绑定厂商。

## 验收门槛

- 未认证请求不能访问业务 API；health/liveness 的豁免范围有明确测试。
- 任意跨租户 KB、文件、会话、评估、Trace 和 Analytics 请求都不能读写或触发外部检索。
- 同租户 viewer/editor/admin 权限矩阵和后台 Celery 上下文均有回归测试。
- Alembic online/offline、回填计数、唯一约束、回滚开关和真实 PG 隔离证据齐全。
- Prompt Injection、越权、敏感数据和工具滥用测试集通过后，才允许进入灰度。
