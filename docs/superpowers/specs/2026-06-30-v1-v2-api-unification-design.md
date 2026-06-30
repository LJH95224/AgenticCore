# V1/V2 API 统一迁移设计

> 日期：2026-06-30
> 主题：删除 `/api/v1`，把所有对外能力收敛到唯一的 `/api/v2`；统一响应契约；补齐 V2 `/api/v2/query` 的会话消息持久化。

---

## 1. 背景与动机

当前 `/api/v2/query` 文档只说明 `session_id`「用于历史窗口」，但实际并未把本轮问答写入 V1 会话消息历史。前端 V2 回答走 `v2Turns` 展示，刷新页面后无法像 V1 历史消息那样从 `/api/v1/sessions/{id}/messages` 恢复。

更根本的问题：V1 与 V2 并存导致接口不统一、业务逻辑不连贯 —— V1 chat 写会话历史、V2 query 不写；V1 用 `ApiResponse[T]` 包装、V2 部分直返部分包装。升级过程中新旧接口逻辑不通畅。

**本次目标**：以「最干净、最统一」为原则，不考虑前端联调与测试迁移成本，把对外 API 收敛为唯一的 `/api/v2`，删除 `/api/v1`，统一响应契约，并补齐 V2 query 的会话消息持久化。

---

## 2. 范围

### 在范围内

- 新增 V2 等价能力：会话 CRUD、会话消息历史、流式对话（ReAct Agent + SSE）、知识库 CRUD、知识库文件上传/列表/详情/删除/重建入库。
- 升级 V2 现有接口契约使其全站统一（见 §4）。
- 补齐 V2 `/api/v2/query` 会话消息持久化（复用 `chat_service` 能力并包装为正式 service 接口）。
- 删除 `/api/v1` 全部路由、endpoint、schema、相关 smoke 脚本与 V1 专项测试。
- 更新 `docs/api.md`、`README.md`、`CLAUDE.md`、`AGENTS.md` 中所有 V1 引用。

### 不在范围内

- 不改数据库 schema、不改 ORM 模型、不改 Celery 任务。
- 不改 RAG / KG / Agent / IDP 核心链路逻辑。
- 不做 V1→V2 适配层（用户已选直接删除 V1）。

---

## 3. 统一资源模型（V2 完整端点表）

所有资源收敛到 `/api/v2`，REST 风格、复数名词、无动词。

### 会话域
| 方法 | 路径 | 说明 | 来源 |
|---|---|---|---|
| POST | `/api/v2/sessions` | 创建会话 | 迁移自 V1 |
| GET | `/api/v2/sessions` | 会话列表（分页） | 迁移自 V1 |
| GET | `/api/v2/sessions/{session_id}` | 会话详情 | 迁移自 V1 |
| PATCH | `/api/v2/sessions/{session_id}` | 更新标题 | 迁移自 V1 |
| DELETE | `/api/v2/sessions/{session_id}` | 删除会话（级联消息） | 迁移自 V1 |
| GET | `/api/v2/sessions/{session_id}/messages` | 历史消息（游标翻页） | 迁移自 V1 |
| POST | `/api/v2/sessions/{session_id}/summarize` | 触发异步摘要 | 迁移自 V1 |
| POST | `/api/v2/sessions/{session_id}/chat` | 流式对话（SSE，ReAct Agent） | 迁移自 V1 `/chat/stream` |

### 问答与检索增强域
| 方法 | 路径 | 说明 | 来源 |
|---|---|---|---|
| POST | `/api/v2/query` | 统一查询（补会话持久化） | 升级 |
| POST | `/api/v2/retrieve` | 纯检索 | 保持 |
| POST | `/api/v2/generate` | 纯生成 | 保持 |
| POST | `/api/v2/rerank` | 纯精排 | 保持 |

### 知识库域
| 方法 | 路径 | 说明 | 来源 |
|---|---|---|---|
| POST | `/api/v2/knowledge-bases` | 创建 KB | 迁移自 V1 |
| GET | `/api/v2/knowledge-bases` | KB 列表 | 迁移自 V1 |
| GET | `/api/v2/knowledge-bases/{kb_id}` | KB 详情 | 迁移自 V1 |
| PATCH | `/api/v2/knowledge-bases/{kb_id}` | 更新 KB | 迁移自 V1 |
| DELETE | `/api/v2/knowledge-bases/{kb_id}` | 删除 KB | 迁移自 V1 |

### 知识库文件域
| 方法 | 路径 | 说明 | 来源 |
|---|---|---|---|
| POST | `/api/v2/knowledge-bases/{kb_id}/files` | 上传文件 | 迁移自 V1 |
| GET | `/api/v2/knowledge-bases/{kb_id}/files` | 文件列表 | 迁移自 V1 |
| GET | `/api/v2/knowledge-bases/{kb_id}/files/{file_id}` | 文件详情+进度 | 迁移自 V1 |
| DELETE | `/api/v2/knowledge-bases/{kb_id}/files/{file_id}` | 删除文件 | 迁移自 V1 |
| POST | `/api/v2/knowledge-bases/{kb_id}/files/{file_id}/reindex` | 重建入库 | 迁移自 V1 |

### 可观测性与评估域
| 方法 | 路径 | 说明 | 来源 |
|---|---|---|---|
| GET | `/api/v2/traces/{trace_id}` | Trace 详情 | 保持 |
| GET | `/api/v2/traces/sessions/{session_id}/traces` | 会话 Trace 列表 | 保持 |
| GET | `/api/v2/analytics` | 聚合统计 | 升级（去 ApiResponse 包装） |
| POST | `/api/v2/knowledge-bases/{kb_id}/evaluate` | 创建评估 | 保持 |
| GET | `/api/v2/knowledge-bases/{kb_id}/evaluations/{eval_task_id}` | 评估详情 | 保持 |
| GET | `/api/v2/knowledge-bases/{kb_id}/evaluations` | 评估历史 | 保持 |

### 系统
| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查（保持，不在 `/api/v2` 下） |

### 关键决策

1. **流式对话路径**：V1 `POST /api/v1/chat/stream` → V2 `POST /api/v2/sessions/{session_id}/chat`（作为会话子资源，语义更清晰）。
2. **query vs chat 并存**：
   - `/api/v2/query` = RAG 问答（Query 改写 + NER + 图谱锚定 + 混合检索 + LLM 生成 + Citation + 自检 + 置信度），可带 `session_id` 做有历史的 RAG 问答。
   - `/api/v2/sessions/{id}/chat` = ReAct Agent 对话（工具调用 + SSE 流式）。
3. **评估路径**：V2 现有 `/api/v2/knowledge-bases/{kb_id}/evaluate` 与 `/evaluations` 已在 V2 前缀下，路径不变。

---

## 4. 统一响应契约

**原则**：成功响应直接返回业务对象；错误统一走结构化错误信封。**不再用 `ApiResponse[T]` 包装成功响应**。

### 成功响应
直接返回业务对象，HTTP 状态码语义化：

- `200 OK` + 业务对象：读取 / 更新 / 删除
- `201 Created` + 业务对象：创建资源（POST 资源集合）
- `202 Accepted` + 业务对象（含 task_id）：异步任务已受理（summarize / evaluate）

### 错误响应
统一结构（沿用 [app/api/exceptions.py](app/api/exceptions.py) 的 `BusinessError` → handler 翻译）：

```jsonc
{
  "code": 40400,        // 业务错误码（机器可读）
  "message": "会话 xxx 不存在",
  "data": null
}
```

HTTP 状态码映射：

| 场景 | HTTP | code 示例 |
|---|---|---|
| 参数校验失败 | 422 | 40001 |
| 业务参数非法 | 400 | 40011 |
| 资源不存在 | 404 | 40400 |
| Celery 不可达 | 503 | 50300 |
| 未捕获异常 | 500 | 50000 |

### 迁移影响

- V1 sessions / KB / kb_files 端点：迁移到 V2 时去掉 `ApiResponse[...]` 包装，直接返回 `SessionDetail` / `KnowledgeBaseDetail` / `FileDetail` 等。
- V2 `/api/v2/analytics`：当前是 `ApiResponse[AnalyticsResponse]`，改为直接返回 `AnalyticsResponse`。
- V2 query / retrieve / generate / rerank / traces / evaluations：已是直接返回，保持不变。
- 新增 sessions / KB / files / chat 端点：直返业务对象，**不**包 `ApiResponse`。
- **保留** [app/schemas/response.py](app/schemas/response.py) 的 `ApiResponse` 类：错误处理器 [app/api/exceptions.py](app/api/exceptions.py) 仍用它构造错误信封；只是不再用于成功响应包装。
- SSE 流式响应（`/api/v2/sessions/{id}/chat`）：不二次包装（CLAUDE.md §4.5）。

---

## 5. V2 `/api/v2/query` 会话消息持久化

### 请求语义

- `session_id = null`：保持当前一次性 RAG 查询行为，不读历史、不写消息、不触发标题任务。
- `session_id != null`：
  1. 入口先 `session_service.get_session_or_raise(db, body.session_id)`，不存在 → 404（在写 user 消息之前，无副作用）。
  2. 调 `chat_service.load_history_for_session(db, session_id)` 加载 SES-09 历史窗口。
  3. 调 `chat_service.append_session_message(db, session_id, role="user", content=body.query)` 写本轮 user 消息。
  4. 检索仍只用本轮 query / rewrite，不用历史污染检索条件。
  5. `generate_answer` 把历史窗口放入 `messages`，再追加当前 query；RAG context 仍放在 system prompt 中。
  6. 生成完成后调 `chat_service.append_session_message(db, session_id, role="assistant", content=answer)` 写 assistant 消息。所有兜底（检索空、LLM 超时、整体超时）也写入，内容与返回 `answer` 一致。
  7. 调 `chat_service.maybe_trigger_session_title_task(db, session_id)` 触发首轮标题（条件：`title is None` 且 `message_count == 2`）。

### 事务边界

沿用 `_append_message` 每条单独 commit。user 消息先落库，即使后续 LLM / 检索失败也不丢；assistant 兜底回复尽量写入。

### trace / analytics

`session_id` 继续传入 `Tracer` / `analytics_snapshot`，行为不变。

---

## 6. chat_service service 接口包装

把现有私有函数包装为正式公开接口，V1 chat（迁移后的 V2 chat）和 V2 query 共用。内部实现不变，仅暴露公开入口。

| 公开接口 | 内部实现 | 用途 |
|---|---|---|
| `chat_service.load_history_for_session(db, session_id)` | 现有 `_load_history` | 加载 SES-09 历史窗口（system 全保留，非 system 取最近 `CONTEXT_WINDOW_MESSAGES` 条） |
| `chat_service.append_session_message(db, session_id, *, role, content, tool_calls=None)` | 现有 `_append_message` | 写消息 + 维护 `message_count` 与 `updated_at` |
| `chat_service.maybe_trigger_session_title_task(db, session_id)` | 现有 `_maybe_trigger_title_task` | 首轮标题触发（条件同前） |

实现方式：公开函数调用现有私有实现（或直接将私有函数改名并保留别名），V2 端点只调公开接口。不在包装接口里吞异常，失败交由 endpoint → BusinessError handler。

---

## 7. 文件结构与模块调整

### 新增 V2 端点文件
```
app/api/v2/endpoints/
├── sessions.py         # 会话 CRUD + messages + summarize + chat(SSE)
├── knowledge_bases.py  # KB CRUD
├── kb_files.py         # 文件上传/列表/详情/删除/重建
├── query.py            # 补会话持久化
├── retrieve.py         # 不变
├── generate.py         # 不变
├── rerank.py           # 不变
├── traces.py           # 不变
├── analytics.py        # 去 ApiResponse 包装
└── evaluations.py      # 不变
```

### 新增 V2 schema 文件
```
app/schemas/v2/
├── session.py          # SessionCreateRequest/Detail/ListItem/ListResponse/UpdateRequest
├── message.py          # MessageItem/MessageListResponse（从 schemas/message.py 迁移）
├── knowledge_base.py   # KB 相关 schema（从 schemas/knowledge_base.py 迁移）
├── kb_file.py          # File 相关 schema（从 schemas/kb_file.py 迁移）
├── chat.py             # ChatRequest + SSE 事件 schema（从 schemas/chat.py 迁移）
└── query.py / retrieve.py / generate.py / rerank.py / eval.py  # 已存在
```

### 删除 V1
```
app/api/v1/             # 整目录删除（router.py / endpoints/）
app/schemas/
├── session.py          # 删（已迁 v2/session.py）
├── message.py          # 删（已迁 v2/message.py）
├── knowledge_base.py   # 删（已迁 v2/knowledge_base.py）
├── kb_file.py          # 删（已迁 v2/kb_file.py）
└── chat.py             # 删（已迁 v2/chat.py）
```

> 保留 `app/schemas/response.py`（错误信封仍用 `ApiResponse`，见 §4）。

### 保留不动
- `app/services/`：`session_service` / `chat_service` / `kb_service` / `kb_file_service` 业务逻辑不变；`chat_service` 仅新增 3 个公开包装接口。
- `app/models/`：ORM 不变。
- `app/agent/`、`app/rag/`、`app/kg/`、`app/ingest/`、`app/tasks/`、`app/observability/`：不变。

### 路由注册
- [app/api/v2/router.py](app/api/v2/router.py)：include sessions / knowledge_bases / kb_files 路由。
- [app/main.py](app/main.py)：移除 `app.api.v1.router` 挂载，只保留 `app.api.v2.router`。

---

## 8. 错误处理与边界校验

### 边界校验（仅 API 层）
- 路径参数 `uuid.UUID`：FastAPI 自动 422。
- 请求体 schema：Pydantic `min_length` / `max_length` / `ge` / `le` 等约束 → 422。
- 业务校验：会话 / KB / 文件不存在 → `BusinessError(NOT_FOUND)` → 404；游标非法 → `BusinessError(PARAM_INVALID)` → 400。

### V2 query 会话路径的失败处理
- `session_id` 不存在：在写 user 消息**之前**抛 404，不产生任何副作用。
- user 消息写入后 LLM / 检索失败：user 已落库不回滚；assistant 写入兜底文案（与返回 `answer` 一致）。
- 整体超时（`QUERY_TOTAL_TIMEOUT_S`）：返回兜底 `QueryResponse`；若 `session_id` 非空，仍尝试在超时分支内写入 assistant 兜底消息。

### chat_service 包装接口的事务
- `append_session_message`：内部 `db.add` + `UPDATE ChatSession` + `commit` + `refresh`，与现有 `_append_message` 一致。失败抛异常交由 endpoint → BusinessError handler。
- 不在包装接口里吞异常；endpoint 层不额外 catch（保持现有 V1 chat 的错误传播风格）。

### SSE chat 错误
- 会话不存在 → 404（进入流之前）。
- 流式过程中 Agent 异常：由 `chat_service.stream_chat` 内部 try/finally reset contextvar；异常向上抛，由 FastAPI 转为错误响应。

---

## 9. 文档与配置更新

### 文档更新
- [docs/api.md](docs/api.md)：重写为纯 V2 接口文档；移除所有 `/api/v1` 引用；新增 sessions / KB / files / chat 端点说明；更新 `/api/v2/query` 的 `session_id` 语义（明确会写入会话消息历史，刷新可恢复）；统一响应契约说明（成功直返 + 错误信封）。
- [README.md](README.md)：API 章节、调用示例改为 V2；移除 V1 示例。
- [CLAUDE.md](CLAUDE.md)：
  - §1 表格中「会话与消息」路径更新为 V2。
  - §3 项目结构移除 `api/v1/` 描述。
  - §7 API 速查移除 V1 段，V2 补全 sessions / KB / files / chat。
- [AGENTS.md](AGENTS.md)：同步移除 V1 相关引用与约定。

### 配置更新
- [app/main.py](app/main.py)：移除 `app.api.v1.router` 挂载；保留 `app.api.v2.router`。
- [app/api/v2/router.py](app/api/v2/router.py)：include sessions / knowledge_bases / kb_files router。

### smoke 脚本
- [scripts/v1_5_smoke.py](scripts/v1_5_smoke.py)、[scripts/v1_5_s3_smoke.py](scripts/v1_5_s3_smoke.py)：删除。
- [scripts/v2_smoke.py](scripts/v2_smoke.py)：补一个带 `session_id` 的 query 用例验证持久化。

### 测试
- 删除 V1 相关测试：`test_sessions_v1_5_*`、`test_chat_service_v1_5*` 中 V1 endpoint 部分、`test_s4_session_async` 中 V1 endpoint 部分；`test_kb06_chat_scope` 若依赖 V1 chat 路由则调整为 V2 chat 路由。
- 保留并迁移 service 层测试：`chat_service` 行为不变，测试改调公开包装接口或保持调内部实现。
- 新增 V2 sessions / KB / files / chat endpoint 测试。
- 新增 V2 query 会话持久化测试（mock hybrid_search + litellm，验 user / assistant 消息写入、404、历史加载）。

---

## 10. 验收标准

- `/api/v1` 全部路由不存在（请求返回 404）。
- 所有 `/api/v2` 端点成功响应直接返回业务对象，错误响应统一 `{code, message, data:null}`。
- `/api/v2/query` 传 `session_id` 时：user + assistant 消息写入 `chat_messages`，刷新后可从 `/api/v2/sessions/{id}/messages` 恢复；`session_id` 不存在返回 404。
- `/api/v2/sessions/{id}/chat` 流式对话正常，写历史 + 触发标题任务。
- 全量 `pytest` 通过（迁移后的测试）。
- 文档无 V1 残留引用。
