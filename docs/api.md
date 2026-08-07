# AgenticCore 接口文档

> **基础信息**
> - Base URL: `http://127.0.0.1:8000`
> - 协议：HTTP / HTTPS（生产）；流式接口走 **SSE (text/event-stream)**
> - 鉴权：当前版本未启用（RAG 内部默认角色 `ALL`，参见 [CLAUDE.md §4.8](../CLAUDE.md)）
> - 编码：`application/json; charset=utf-8`（上传走 `multipart/form-data`）
> - 时间：所有时间字段为 **UTC ISO-8601**（`2026-06-24T03:21:00Z`）

---

## 目录

- [统一约定](#统一约定)
  - [响应包装](#响应包装)
  - [错误码](#错误码)
  - [HTTP 状态码映射](#http-状态码映射)
- [系统](#系统)
  - [GET `/health`](#get-health)
- [V2 接口](#v2-接口)
  - [会话](#会话-apiv2sessions)
  - [流式对话](#流式对话-apiv2sessionssession_idchat)
  - [知识库](#知识库-apiv2knowledge-bases)
  - [文件](#文件-apiv2knowledge-baseskb_idfiles)
  - [POST `/api/v2/query` — 统一查询](#post-apiv2query--统一查询)
  - [POST `/api/v2/retrieve` — 纯检索](#post-apiv2retrieve--纯检索)
  - [POST `/api/v2/generate` — 纯生成](#post-apiv2generate--纯生成)
  - [POST `/api/v2/rerank` — 独立精排](#post-apiv2rerank--独立精排)
  - [Traces 可观测性](#traces-可观测性)
  - [GET `/api/v2/analytics` — 聚合统计](#get-apiv2analytics--聚合统计)
  - [RAGAS 评估](#ragas-评估)

---

## 统一约定

### 响应包装

所有 V2 **REST** 接口的**成功响应直接返回业务对象**，不做 `{code, message, data}` 外层包装。调用方以 HTTP 状态码判定成功与否。

**失败时**统一返回（由 `BusinessError` handler 翻译，参见 [app/api/exceptions.py](../app/api/exceptions.py)）：

```jsonc
{
  "code": 40400,
  "message": "会话 xx 不存在",
  "data": null
}
```

> **SSE 流式接口**（`/api/v2/sessions/{session_id}/chat`）**不二次包装**，事件体保留自身结构（`event` / `type` / `content`）。

### 错误码

业务码 5 位整数（[app/api/error_codes.py](../app/api/error_codes.py)）：

| code | 含义 | 触发场景 |
|---|---|---|
| `0` | 成功 | 唯一表示成功的值 |
| `40001` | `PARAM_INVALID` | 请求参数校验失败（Pydantic 校验、字段缺失/越界） |
| `40002` | `IMMUTABLE_FIELD` | 试图修改 `embedding_dim` 等不可变字段 |
| `40011` | `QUERY_REWRITE_INVALID` | `query_rewrite` 枚举值非法（仅 `none` / `hyde` / `multi_query`） |
| `40012` | `EVAL_DATASET_EMPTY` | 评估集为空 |
| `40013` | `EVAL_DATASET_TOO_LARGE` | 评估集题数超出 `EVAL_MAX_QUESTIONS` 上限 |
| `40400` | `NOT_FOUND` | Session / KB / File / Trace / Eval 不存在 |
| `40900` | `NAME_CONFLICT` | 知识库 `name` 唯一性冲突 |
| `41300` | `FILE_TOO_LARGE` | 文件超出 `MAX_FILE_SIZE_MB` |
| `41500` | `UNSUPPORTED_MEDIA` | 文件格式不支持或编码无法识别 |
| `42200` | `EMBEDDING_DIM_MISMATCH` | 向量维度与 KB `embedding_dim` 不一致 |
| `42201` | `CONTEXT_CHUNKS_EMPTY` | `/v2/generate` 的 `context_chunks` 为空 |
| `50000` | `INTERNAL_ERROR` | 未分类服务端异常 |
| `50300` | `CELERY_UNAVAILABLE` | Celery Worker / Redis 不可达 |

### HTTP 状态码映射

由 [app/api/exceptions.py:HTTP_STATUS_BY_CODE](../app/api/exceptions.py) 统一维护：

| 业务 code 段 | HTTP 状态 |
|---|---|
| `0` | 200 / 201 / 202 |
| `400xx` (PARAM_INVALID / IMMUTABLE / QUERY_REWRITE / EVAL_*) | 400 |
| `40400` | 404 |
| `40900` | 409 |
| `41300` | 413 |
| `41500` | 415 |
| `42200` / `42201` | 422 |
| `50000` | 500 |
| `50300` | 503 |

---

## 系统

### GET `/health`

健康检查。

**响应**：

```json
{ "status": "ok" }
```

> 该端点 **不走** 错误包装，仅供探针 / 网关 / k8s liveness 用。

---

## V2 接口

> **统一前缀**：`/api/v2`。V2 是 AgenticCore 的**唯一接口**，覆盖会话管理、知识库与文件管理、完整 RAG 链路、流式对话及可观测性。

### 会话 `/api/v2/sessions`

| 方法 | 路径 | 用途 | TaskID |
|---|---|---|---|
| `POST` | `/sessions` | 创建会话 | SES-01 |
| `GET` | `/sessions` | 列表（分页） | SES-02 |
| `GET` | `/sessions/{session_id}` | 详情 | SES-03 |
| `PATCH` | `/sessions/{session_id}` | 更新标题 | SES-04 |
| `DELETE` | `/sessions/{session_id}` | 物理删除 | SES-05 |
| `GET` | `/sessions/{session_id}/messages` | 历史消息（游标翻页） | SES-06 |
| `POST` | `/sessions/{session_id}/summarize` | 触发异步摘要 | SES-08 |

#### POST `/api/v2/sessions`

创建一个新对话会话。`title` 可选；不传时，等待首条对话后由 SES-07 异步生成。

**请求体**（可省略）：

```json
{ "title": "气象问答测试" }
```

**响应** `201 Created`：

```json
{
  "id": "5d2d9b7e-9c0a-4a3f-9be0-83a3a8d65f2a",
  "title": "气象问答测试",
  "summary": null,
  "summarized_at": null,
  "message_count": 0,
  "metadata": null,
  "created_at": "2026-06-24T03:21:00Z",
  "updated_at": "2026-06-24T03:21:00Z"
}
```

#### GET `/api/v2/sessions`

分页列表，按 `updated_at` **倒序**。

**Query**：

| 名称 | 类型 | 默认 | 范围 | 说明 |
|---|---|---|---|---|
| `page` | int | 1 | ≥1 | 页码 |
| `page_size` | int | 20 | 1~100 | 每页条数 |

**响应**：

```jsonc
{
  "items": [
    {
      "id": "5d2d9b7e-...",
      "title": "气象问答测试",
      "summary_snippet": "本次会话讨论了…（前 80 字）",
      "message_count": 12,
      "updated_at": "2026-06-24T03:30:00Z"
    }
  ],
  "page": 1,
  "page_size": 20,
  "total": 1
}
```

#### GET `/api/v2/sessions/{session_id}`

返回 `SessionDetail`（字段同 POST 响应）。不存在返回 `404` + `code=40400`。

#### PATCH `/api/v2/sessions/{session_id}`

仅允许修改 `title`（`extra="forbid"`，传其他字段直接 `400/40001`）。

```json
{ "title": "气象问答 - 北京暴雨" }
```

#### DELETE `/api/v2/sessions/{session_id}`

物理删除会话及其全部消息（ORM `cascade="all, delete-orphan"` 级联）。**Milvus / Neo4j 数据不受影响**。响应体为 `null`。不存在返回 `404` + `code=40400`。

#### GET `/api/v2/sessions/{session_id}/messages`

游标翻页历史消息，按 `created_at` **正序**。

**Query**：

| 名称 | 类型 | 默认 | 范围 | 说明 |
|---|---|---|---|---|
| `limit` | int | 20 | 1~100 | 每页条数 |
| `before` | UUID | — | — | 游标：返回该消息 ID **之前（更早）** 的消息 |

**响应**：

```jsonc
{
  "items": [
    {
      "id": "msg_uuid",
      "role": "user",           // system | user | assistant | tool
      "content": "北京下周天气如何？",
      "tool_calls": null,
      "created_at": "2026-06-24T03:25:00Z"
    }
  ],
  "has_more": false,
  "next_before": null           // 向前翻页用的游标 = items 首条 id
}
```

#### POST `/api/v2/sessions/{session_id}/summarize`

立即返回 `202 Accepted` + Celery `task_id`，后台异步生成 ≤200 字摘要写到 `summary` / `summarized_at`。

**响应** `202`：

```json
{ "task_id": "celery-abcdef-..." }
```

Celery 不可达 → `503` + `code=50300`。

---

### 流式对话 `/api/v2/sessions/{session_id}/chat`

#### POST `/api/v2/sessions/{session_id}/chat`

**SSE 流式对话**，基于 LangGraph ReAct（`call_model → tools → call_model` 循环），实时下行文本与工具调用控制流。

**请求体**（`ChatRequest`，[app/schemas/v2/chat.py](../app/schemas/v2/chat.py)）：

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `session_id` | UUID | ✅ | 会话 ID；**必须与路径 `session_id` 一致**，否则 `400/40001` |
| `content` | string | ✅ | 用户输入（≥1 字符） |
| `kb_ids` | UUID[]\|null | — | 不传走默认行为；空数组 `[]` 表示「禁用 KB 检索」 |

```json
{
  "session_id": "5d2d9b7e-...",
  "content": "北京最近天气怎么样？",
  "kb_ids": ["b08b1c..."]
}
```

**响应**：`Content-Type: text/event-stream`，事件结构如下：

| `event` 行 | `type` 字段 | 说明 |
|---|---|---|
| `message` | `text` | 一个 token 或 token 组（用于打字机效果） |
| `control` | `tool_start` | 工具开始执行，含 `tool` / `args` |
| `control` | `tool_end` | 工具执行结束，含 `tool` / `output` |
| `message` | `done` | 流结束标志 |
| `message` | `error` | 流式执行失败，含稳定 `code` 和脱敏 `message` |

**SSE 报文示例**：

```text
event: message
data: {"event":"message","type":"text","content":"北"}

event: message
data: {"event":"message","type":"text","content":"京"}

event: control
data: {"event":"control","type":"tool_start","tool":"search_knowledge_base","args":{"query":"北京天气"}}

event: control
data: {"event":"control","type":"tool_end","tool":"search_knowledge_base","output":"找到 3 条..."}

event: message
data: {"event":"message","type":"done"}
```

服务端在 SSE 握手后发生异常时会发送 `error` 事件并完整结束流；不会回传模型、密钥或堆栈细节。

**错误**：会话不存在 → `404` + `{"code": 40400, ...}`（在 SSE 握手前以 JSON 形式返回）。

> **前端解析**（JavaScript，POST + SSE 用 `fetch` 流式读取）：

```js
const resp = await fetch(`/api/v2/sessions/${sid}/chat`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ session_id: sid, content: "北京天气", kb_ids: [kbId] }),
});
const reader = resp.body.getReader();
const decoder = new TextDecoder();
let buf = "";
while (true) {
  const { value, done } = await reader.read();
  if (done) break;
  buf += decoder.decode(value, { stream: true });
  // 按 SSE 双换行分割事件
  const parts = buf.split("\n\n");
  buf = parts.pop();
  for (const part of parts) {
    const dataLine = part.split("\n").find(l => l.startsWith("data:"));
    if (!dataLine) continue;
    const p = JSON.parse(dataLine.slice(5));
    if (p.type === "text") appendToken(p.content);
    if (p.type === "done") return;
    if (p.type === "tool_start") showLoading(p.tool);
    if (p.type === "tool_end") hideLoading(p.tool);
  }
}
```

---

### 知识库 `/api/v2/knowledge-bases`

| 方法 | 路径 | 用途 | TaskID |
|---|---|---|---|
| `POST` | `/knowledge-bases` | 创建知识库 | KB-01 |
| `GET` | `/knowledge-bases` | 列表 | KB-02 |
| `GET` | `/knowledge-bases/{kb_id}` | 详情 | KB-03 |
| `PATCH` | `/knowledge-bases/{kb_id}` | 更新 | KB-04 |
| `DELETE` | `/knowledge-bases/{kb_id}` | 删除（清理 Milvus + Neo4j） | KB-05 |

#### POST `/api/v2/knowledge-bases`

同步完成 **PG 写入 + Milvus Collection 创建**；任一失败整体回滚。

**请求体**：

| 字段 | 类型 | 必填 | 默认 | 约束 |
|---|---|---|---|---|
| `name` | string | ✅ | — | 1~128 字符；**全局唯一**；非空白 |
| `description` | string\|null | — | null | ≤500 字符 |
| `embedding_dim` | int | — | 4096 | >0；**创建后不可修改** |
| `chunk_size` | int | — | 512 | 128~2048 |
| `chunk_overlap` | int | — | 64 | ≥0；不超过 `chunk_size` 的 50% |

```json
{
  "name": "气象知识库",
  "description": "全国气象月报与年报",
  "embedding_dim": 4096,
  "chunk_size": 512,
  "chunk_overlap": 64
}
```

**响应** `201`：

```jsonc
{
  "id": "b08b1c...",
  "name": "气象知识库",
  "description": "全国气象月报与年报",
  "embedding_dim": 4096,
  "chunk_size": 512,
  "chunk_overlap": 64,
  "status": "active",         // active | building | error
  "file_count": 0,
  "chunk_count": 0,
  "entity_count": 0,
  "retrieval_config": null,
  "created_at": "2026-06-24T03:21:00Z"
}
```

**错误**：`name` 冲突 → `409` + `code=40900`。

#### GET `/api/v2/knowledge-bases`

分页列表，按 `created_at` **倒序**。响应 `KnowledgeBaseListResponse`；列表项**不含** `entity_count`（避免每条都查 Neo4j）。

#### GET `/api/v2/knowledge-bases/{kb_id}`

详情接口，会**实时查 Neo4j** 取 `entity_count`。

#### PATCH `/api/v2/knowledge-bases/{kb_id}`

可改字段：`name` / `description` / `retrieval_config`（HRE-06 知识库级检索默认配置）。**`embedding_dim` / `chunk_size` / `chunk_overlap` 创建后只读**，传入 → `400/40001`（Pydantic `extra="forbid"`）。

`retrieval_config` 语义：
- 字段未传 → 不变更
- 传 `{}` → 清空所有覆盖字段
- 传具体 `dict` → 部分覆盖（service 层做 merge）

至少需要传入 `name / description / retrieval_config` **之一**，否则 `400/40001`。

#### DELETE `/api/v2/knowledge-bases/{kb_id}`

完全清理 KB。**严格按 PRD 顺序**：Milvus drop → PG delete → Neo4j delete。不可撤销。

---

### 文件 `/api/v2/knowledge-bases/{kb_id}/files`

| 方法 | 路径 | 用途 | TaskID |
|---|---|---|---|
| `POST` | `/files` | 上传 + 触发异步入库 | FILE-01 |
| `GET` | `/files` | 列表 | FILE-02 |
| `GET` | `/files/{file_id}` | 详情 + 进度 | FILE-03 |
| `DELETE` | `/files/{file_id}` | 删除（清 Milvus/Neo4j/磁盘） | FILE-04 |
| `POST` | `/files/{file_id}/reindex` | 重新入库 | FILE-05 |

#### POST `/api/v2/knowledge-bases/{kb_id}/files`

- **Content-Type**：`multipart/form-data`
- **表单字段**：`file`（必填，文件）

返回 `201` + `FileDetail`，初始状态 `status=pending` / `progress=0`，**不等入库完成**。前端按 **2s 轮询** `GET /files/{file_id}` 观察进度。

**错误**：
- 超出 `MAX_FILE_SIZE_MB` → `413` + `code=41300`
- 不支持的格式 / 编码无法识别 → `415` + `code=41500`

#### GET `/api/v2/knowledge-bases/{kb_id}/files`

分页列表（不返回 `error_message` / `celery_task_id` / `doc_metadata`，要看走详情）。

#### GET `/api/v2/knowledge-bases/{kb_id}/files/{file_id}`

返回完整 `FileDetail`：

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` / `kb_id` | UUID | |
| `filename` / `file_size` / `mime_type` | — | |
| `status` | enum | `pending` / `processing` / `completed` / `failed` |
| `progress` | 0~100 | |
| `chunk_count` / `entity_count` | int | 入库完成后填充 |
| `summary_brief` | str\|null | IDP-05 文档摘要（≤100 字） |
| `doc_metadata` | dict\|null | IDP-05 结构化元数据（`doc_type` / `doc_date` / `language` / `key_topics`） |
| `error_message` | str\|null | 失败时填写 |
| `celery_task_id` | str\|null | |
| `created_at` / `completed_at` | datetime | |

#### DELETE `/api/v2/knowledge-bases/{kb_id}/files/{file_id}`

清理顺序：revoke Celery → Milvus → Neo4j → PG → 磁盘。

#### POST `/api/v2/knowledge-bases/{kb_id}/files/{file_id}/reindex`

重新入库：清旧切片 + 状态重置 + 触发新 Celery 任务。磁盘文件不存在 → `404` 提示重新上传。

---

### POST `/api/v2/query` — 统一查询

完整链路（参见 [CLAUDE.md §1 表格](../CLAUDE.md)）：

```
三层配置合并 → Query 改写（HyDE / multi_query） → 混合初召回（向量 + BM25）
  → 按需 Query NER / Light-Graph 标签补召回融合 → Reranker → 生成（multi_query 时 RRF 二次融合）
  → build_context → LLM 生成 → parse_citations → 答案自检 → 置信度评分
```

整体硬超时 `QUERY_TOTAL_TIMEOUT_S=120s`；超时会返回兜底回答而非 5xx。

**请求体**：

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `query` | string | ✅ | 1~2000 字符 |
| `session_id` | UUID\|null | — | 关联会话 ID；非空时本轮 user/assistant 消息会写入会话消息历史，刷新后可从 `GET /api/v2/sessions/{id}/messages` 恢复；会话不存在返回 404。为空时作为一次性查询，不写历史 |
| `kb_ids` | UUID[]\|null | — | 限定知识库；本期仅取 `kb_ids[0]` |
| `options` | object | — | 查询选项，见下表 |

**`options` 字段（HRE-06 三层合并：API > KB > settings；`null` 表示跟随底层配置）**：

| 字段 | 类型 | 范围 | 说明 |
|---|---|---|---|
| `top_k` | int\|null | 1~50 | 检索返回数 |
| `reranker_enable` | bool\|null | — | 是否启用 Reranker |
| `bm25_enable` | bool\|null | — | 是否启用 BM25 |
| `stream` | bool | — | 流式输出（**当前未实现**） |
| `query_rewrite` | str\|null | `none` / `hyde` / `multi_query` | 改写策略（HRE-01）；非法值 → `400/40011` |
| `enable_graph_rag` | bool\|null | — | Graph RAG 锚定（HRE-02） |
| `similarity_threshold` | float\|null | 0~1 | Reranker 过滤阈值（HRE-05） |
| `rrf_k` | int\|null | 1~1000 | RRF 融合常数；用于 P2 单变量实验 |
| `rerank_top_n` | int\|null | 1~100 | 送入 Reranker 的候选数量；用于 P2 单变量实验 |
| `enable_faithfulness_check` | bool\|null | — | 答案自检（CHC-04），默认关 |

```json
{
  "query": "北京 2024 年 7 月降水量",
  "session_id": "5d2d9b7e-...",
  "kb_ids": ["b08b1c-..."],
  "options": {
    "top_k": 5,
    "query_rewrite": "multi_query",
    "enable_graph_rag": true,
    "enable_faithfulness_check": true
  }
}
```

**响应**（直接返回 `QueryResponse`）：

```jsonc
{
  "answer": "北京 2024 年 7 月降水量为 ... [1][2]",
  "source_citations": [
    {
      "chunk_id": 12345,
      "document_name": "北京气象月报_2024_07.pdf",
      "page_number": 3,
      "heading_path": ["第二章", "降水"],
      "snippet": "全月降水量 312.5 mm ...",
      "rerank_score": 0.91
    }
  ],
  "trace_id": "trace_uuid_xxx",
  "total_latency_ms": 4830,

  // Query 增强可观测信息
  "rewritten_query": null,                 // HyDE 改写后的假设性答案
  "sub_queries": ["北京 7 月降水", "..."],  // multi_query 拆出的子查询
  "ner_entities": [{"name": "北京", "type": "GPE"}],
  "graph_anchored_tags": ["city:北京"],

  // 置信度 + 自检
  "confidence": 0.78,                      // [0, 1]
  "low_confidence_warning": null,          // confidence < 0.5 时填文案
  "faithfulness_check": "ok",              // ok | skipped | disabled
  "unverified_claims": null                // 自检发现的未被支撑声明
}
```

**软失败原则**（参考 [CLAUDE.md §4.9](../CLAUDE.md)）：
- 检索为空 → `200 OK` + 兜底 answer + `confidence=0` + `source_citations=[]`
- 整体超时 → `200 OK` + 兜底 answer + `faithfulness_check=skipped`
- Query NER / 图谱锚定 / 答案自检失败 → 各自标记为空 / `skipped`，不阻断主链路

---

### POST `/api/v2/retrieve` — 纯检索

只跑 **NER → 图谱锚定 → hybrid_search**，**不调 LLM**。

**请求体**：

| 字段 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `query` | string | ✅ | — | 1~2000 字符 |
| `kb_ids` | UUID[]\|null | — | null | 限定 KB |
| `top_k` | int | — | 5 | 1~50 |
| `enable_graph_rag` | bool\|null | — | null | |
| `enable_bm25` | bool\|null | — | null | |
| `rerank` | bool | — | true | |
| `similarity_threshold` | float\|null | — | null | 0~1 |
| `rrf_k` | int\|null | — | null | RRF 融合常数；null 跟随 Settings |
| `rerank_top_n` | int\|null | — | null | Reranker 候选数量；null 跟随 Settings |

**响应**（直接返回）：

```jsonc
{
  "chunks": [
    {
      "chunk_id": 12345,
      "content": "...",
      "document_name": "xxx.pdf",
      "page_number": 3,
      "heading_path": ["第二章"],
      "vector_score": 0.84,
      "bm25_score": 0.62,
      "rrf_score": 0.041,
      "rerank_score": 0.91,
      "metadata": {"filename": "xxx.pdf"}
    }
  ],
  "total_retrieved": 20,    // Rerank 前命中数
  "after_rerank": 5,        // Rerank 后保留数
  "trace_id": "...",
  "total_latency_ms": 320
}
```

---

### POST `/api/v2/generate` — 纯生成

跳过检索，开发者**自带 context**。流程：`build_context → LLM 生成 → parse_citations → 自检 → 置信度`。

**请求体**：

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `query` | string | ✅ | 1~2000 字符 |
| `context_chunks` | object[] | ✅ | 至少 1 条，否则 `422/42201` |
| `options.stream` | bool | — | 预留（暂不支持） |
| `options.enable_citation` | bool | — | 默认 true |
| `options.enable_faithfulness_check` | bool | — | 默认 false |

**`context_chunks` 单元**：

| 字段 | 必填 | 说明 |
|---|---|---|
| `chunk_id` | ✅ | 字符串唯一标识 |
| `content` | ✅ | 文本内容 |
| `source_label` | — | 来源标签（如 `"采购合同_2024.pdf P3"`），用于 Citation 映射 |

**响应**：与 `/v2/query` 结构相同的子集（`answer` / `source_citations` / `confidence` / `low_confidence_warning` / `faithfulness_check` / `unverified_claims` / `trace_id` / `total_latency_ms`）。

---

### POST `/api/v2/rerank` — 独立精排

把 Reranker 能力暴露为独立子接口（基于 SiliconFlow `/v1/rerank`，Cohere 兼容协议）。

**请求体**：

```json
{
  "query": "北京 7 月降水",
  "candidates": [
    { "id": "c1", "text": "北京 7 月降水量为..." },
    { "id": "c2", "text": "上海 7 月降水..." }
  ],
  "top_n": 5
}
```

**响应**：

```json
{
  "results": [
    { "id": "c1", "text": "...", "rerank_score": 0.92 },
    { "id": "c2", "text": "...", "rerank_score": 0.31 }
  ],
  "total_latency_ms": 80
}
```

Reranker 后端不可用时**降级返回原顺序**，`rerank_score=0`。

---

### Traces 可观测性

#### GET `/api/v2/traces/{trace_id}`

返回单条 trace 的完整步骤链路。

**响应** — `TraceDetail`：

```jsonc
{
  "trace_id": "trace_uuid_xxx",
  "session_id": "5d2d9b7e-...",
  "kb_id": "b08b1c-...",
  "total_latency_ms": 4830,
  "steps": [
    {
      "id": "step_uuid",
      "step_type": "query_rewrite",   // query_rewrite | query_ner | graph_anchor
                                      //  | retrieve | build_context | generate
                                      //  | citation_parse | faithfulness_check
      "parent_step": null,
      "step_latency_ms": 120,
      "step_input": {"strategy": "multi_query", "query_len": 23},
      "step_output": {"sub_query_count": 3, "rewritten_len": 0},
      "model_name": null,
      "token_count": null,
      "error_message": null,
      "created_at": "2026-06-24T03:21:00Z"
    }
  ],
  "created_at": "2026-06-24T03:21:00Z"
}
```

不存在 → `404` + `code=40400`。

#### GET `/api/v2/traces/sessions/{session_id}/traces`

按会话分页查 trace 列表（不含 steps 详情），按 `created_at` **倒序**。

**Query**：`page` / `page_size`（同其他列表接口）。

---

### GET `/api/v2/analytics` — 聚合统计

OBS-03 聚合统计接口；从 `query_analytics` 快照表单次 SQL 聚合所有指标。

**Query**：

| 名称 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `start_date` | date | 今天-7 | 统计开始日（含） |
| `end_date` | date | 今天 | 统计结束日（含） |
| `kb_id` | UUID | — | 按知识库过滤 |

**响应** — `AnalyticsResponse`：

```jsonc
{
  "total_queries": 1842,
  "avg_latency_ms": 3201.4,
  "avg_confidence": 0.7321,
  "low_confidence_rate": 0.1124,        // confidence < 0.5 占比
  "tool_usage": {
    "graph_rag_triggered": 0.42,        // 各工具被触发的查询占比
    "bm25_contributed": 0.68,
    "faithfulness_check_triggered": 0.12
  },
  "token_consumption": { "total_tokens": 12483921 },
  "avg_react_steps": 2.31,
  "error_rate": 0.0034,
  "start_date": "2026-06-17",
  "end_date": "2026-06-24"
}
```

---

### RAGAS 评估

| 方法 | 路径 | 用途 | TaskID |
|---|---|---|---|
| `POST` | `/api/v2/knowledge-bases/{kb_id}/evaluate` | 创建评估任务（异步） | EVA-01 |
| `GET` | `/api/v2/knowledge-bases/{kb_id}/evaluations/{eid}` | 查询单个评估进度+结果 | EVA-02 |
| `GET` | `/api/v2/knowledge-bases/{kb_id}/evaluations` | 评估历史列表 | EVA-03 |

#### POST `/api/v2/knowledge-bases/{kb_id}/evaluate`

异步执行。立即返回 `eval_task_id`，Celery worker 在后台跑 RAGAS。

**请求体**：

| 字段 | 必填 | 说明 |
|---|---|---|
| `eval_set` | ✅ | QA 列表：`[{question, ground_truth}]`，每条 `question ≤2000` / `ground_truth ≤4000` 字符 |
| `retrieval_options` | — | 评估时的检索参数快照（与 QueryOptions 子集对齐） |
| `name` | — | 评估任务名称（便于识别），≤256 字符 |

校验：
- `eval_set` 为空 → `400/40012`
- 超过 `EVAL_MAX_QUESTIONS` → `400/40013`
- Celery 不可达 → `503/50300`

**响应** — `EvalCreateResponse`：

```json
{
  "eval_task_id": "eval_uuid_xxx",
  "status": "pending"
}
```

#### GET `/api/v2/knowledge-bases/{kb_id}/evaluations/{eval_task_id}`

**响应** — `EvalDetailResponse`：

```jsonc
{
  "eval_task_id": "eval_uuid_xxx",
  "kb_id": "b08b1c-...",
  "name": "eval-abc12345",
  "status": "completed",          // pending | processing | completed | failed
  "progress": 100,
  "question_count": 50,
  "summary": {                    // RAGAS 4 项指标 [0, 1] + 算术均值
    "faithfulness": 0.82,
    "answer_relevancy": 0.91,
    "context_precision": 0.78,
    "context_recall": 0.74,
    "overall_score": 0.8125
  },
  "details": [                    // 每题详细
    {
      "question": "...",
      "ground_truth": "...",
      "answer": "...",
      "contexts": ["...chunk1...", "...chunk2..."],
      "source_citations": [       // 实际引用元数据，供 Recall/Citation Correctness 复算
        {"document_name": "运行手册.md", "chunk_id": 12, "content": "..."}
      ],
      "faithfulness": 0.9,
      "answer_relevancy": 0.92,
      "context_precision": 0.8,
      "context_recall": 0.7,
      "error": null
    }
  ],
  "raw": { /* 包含 samples 的原始评估结果，供离线复算；未知 token/成本不填 0 */ },
  "retrieval_options": { /* 评估时的检索参数快照 */ },
  "error_message": null,
  "created_at": "2026-06-24T03:21:00Z",
  "completed_at": "2026-06-24T03:30:00Z"
}
```

#### GET `/api/v2/knowledge-bases/{kb_id}/evaluations`

按 `created_at` 倒序分页（`page` / `page_size`）；列表项 **不含 `details`**，只回 `summary`。

---

## 附录：典型调用流程

### 1. 创建 KB + 上传文件 + 查询

```bash
# 1) 建知识库
curl -s -X POST 127.0.0.1:8000/api/v2/knowledge-bases \
     -H 'Content-Type: application/json' \
     -d '{"name":"气象库","embedding_dim":4096,"chunk_size":512,"chunk_overlap":64}'

# 2) 上传文件 → 拿 file_id
curl -s -X POST 127.0.0.1:8000/api/v2/knowledge-bases/<kb_id>/files \
     -F file=@./weather.pdf

# 3) 轮询入库进度（2s 间隔）
curl -s 127.0.0.1:8000/api/v2/knowledge-bases/<kb_id>/files/<file_id>

# 4) status=completed 后做查询
curl -s -X POST 127.0.0.1:8000/api/v2/query \
     -H 'Content-Type: application/json' \
     -d '{"query":"北京 7 月降水","kb_ids":["<kb_id>"],"options":{"query_rewrite":"hyde"}}'
```

### 2. SSE 流式对话

```bash
# 1) 建会话
curl -s -X POST 127.0.0.1:8000/api/v2/sessions -d '{}' \
     -H 'Content-Type: application/json'

# 2) 起 SSE（body.session_id 必须与路径一致）
curl -N -X POST 127.0.0.1:8000/api/v2/sessions/<sid>/chat \
     -H 'Content-Type: application/json' \
     -d '{"session_id":"<sid>","content":"北京天气","kb_ids":["<kb_id>"]}'
```

### 3. 查 trace + 看聚合指标

```bash
curl -s 127.0.0.1:8000/api/v2/traces/<trace_id>
curl -s '127.0.0.1:8000/api/v2/analytics?start_date=2026-06-17&end_date=2026-06-24'
```

---

## 维护说明

- 本文档为**项目接口的真相来源**之一；新增 / 改动 endpoint **必须同步更新本文件**，并跑一遍 [scripts/v2_smoke.py](../scripts/v2_smoke.py) 校验。
- Schema 字段以 [app/schemas/](../app/schemas/) 下 Pydantic 模型为准；本文件若与 Schema 出现分歧，**以代码为准**并提 issue 修复文档。
- 错误码新增 → 同步 [app/api/error_codes.py](../app/api/error_codes.py) + [app/api/exceptions.py](../app/api/exceptions.py) 的 `HTTP_STATUS_BY_CODE`。
- 在线交互式文档：应用启动后访问 [`/docs`](http://127.0.0.1:8000/docs)（FastAPI Swagger UI）/ [`/redoc`](http://127.0.0.1:8000/redoc)。
