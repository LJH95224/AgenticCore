# AgenticCore（TyAgent）

> 智能体后端引擎：基于 **LangGraph + LiteLLM** 的 ReAct Agent，集成 **RAG（Milvus 混合检索）** 与 **知识图谱（Neo4j）**，对外提供 FastAPI / SSE 接口。内部代号 **TyAgent**（部分配置项仍沿用此名）。

---

## 1. 项目定位与核心能力

AgenticCore 是一个面向「问答 + 检索 + 工具调用」场景的智能体后端，关键能力：

| 能力域 | 说明 | 代码位置 |
|--------|------|---------|
| **ReAct Agent** | LangGraph 编排：`call_model → tools → call_model` 循环；流式 SSE 输出 | [app/agent/](app/agent/) |
| **混合 RAG** | Milvus 向量 + BM25 稀疏向量 + RRF 融合 + 在线 Reranker | [app/rag/](app/rag/) |
| **知识图谱增强检索** | 向量/BM25 初召回后按需触发 Light-Graph：Query NER → 一跳实体锚定 → 标签补召回。当前不抽取实体间业务语义关系，不等同完整 KG 多跳推理 | [app/kg/](app/kg/) |
| **IDP 文档管道** | 解析 → 切分 → 表格描述 → 段落摘要 → 双层索引 → 文档元数据抽取 | [app/ingest/](app/ingest/) |
| **统一查询 `/v2/query`** | Query 改写（HyDE / multi_query） + 向量/BM25 初召回 + 按需 Light-Graph 补召回 + LLM 生成 + 答案自检 + Citation 解析 | [app/api/v2/endpoints/query.py](app/api/v2/endpoints/query.py) |
| **会话与消息** | PostgreSQL 持久化 + SES-09 上下文窗口截断 + 异步标题/摘要 | [app/services/chat_service.py](app/services/chat_service.py)、[app/tasks/session_task.py](app/tasks/session_task.py) |
| **文件上传与入库** | 异步 Celery 管道：上传 → 解析切分 → embed → 写 Milvus + Neo4j | [app/tasks/ingest_task.py](app/tasks/ingest_task.py) |
| **可观测性** | 每次 `/v2/query` 写 `agent_traces`；OBS-03 聚合统计 | [app/observability/](app/observability/) |
| **RAGAS 评估** | 离线评估集运行 + ragas 打分 | [app/rag/eval_runner.py](app/rag/eval_runner.py)、[app/api/v2/endpoints/evaluations.py](app/api/v2/endpoints/evaluations.py) |
| **回收 / 补偿** | 卡死 processing 文件回收、KB 删除外存清理补偿 | [app/tasks/reaper_task.py](app/tasks/reaper_task.py)、[app/tasks/cleanup_reaper_task.py](app/tasks/cleanup_reaper_task.py) |

后期阶段任务、风险状态、评估指标和发布门槛统一见 [项目后期路线图与执行计划](docs/项目后期路线图与执行计划.md)；归档专家评估版仅用于追溯历史结论。

---

## 2. 技术栈

- **运行时**：Python **3.11+**（[.python-version](.python-version)），包管理器 **uv**（[pyproject.toml](pyproject.toml) / [uv.lock](uv.lock)）
- **Web**：FastAPI + uvicorn，SSE 流式
- **Agent**：LangGraph（StateGraph，ReAct）、LangChain Core、`langchain_openai.ChatOpenAI`
- **LLM 网关**：LiteLLM（统一 chat / embedding / rerank / NER / IDP 模型调用）
- **数据库**：PostgreSQL 17（asyncpg + SQLAlchemy 异步）+ Alembic 迁移
- **向量库**：Milvus 2.6 standalone（PyMilvus 3.x，每个 KB 独立 Collection）
- **知识图谱**：Neo4j 5.26 Community + APOC 插件
- **消息队列 / 缓存**：Redis 7（Celery broker / backend）
- **异步任务**：Celery（Windows 开发用 `--pool=solo`，Linux 生产用 `--pool=prefork`）
- **配置**：pydantic-settings，统一从 `.env` / 环境变量加载（详见 [app/core/config.py](app/core/config.py)）

---

## 3. 项目结构

```
app/
├── main.py                # FastAPI 入口 + lifespan（建表 / Milvus / Neo4j）
├── agent/                 # LangGraph ReAct：graph / nodes / runner / state / context
├── api/
│   ├── deps.py            # 通用依赖（get_db）
│   ├── exceptions.py      # 统一异常 → {code, message, data}
│   ├── error_codes.py
│   └── v2/                # 唯一 API：sessions / knowledge-bases / kb_files / query / retrieve / generate / rerank / traces / analytics / evaluations
├── core/                  # config / logging / async_utils（超时与并发工具）
├── db/                    # SQLAlchemy 异步引擎
├── llm/                   # LiteLLM 客户端封装
├── ingest/                # 文档解析 / 切分 / 双层索引 / 表格描述 / 文档元数据
├── kg/                    # Neo4j 客户端 / NER / Cypher 查询 / 写入 / 工具
├── rag/                   # Milvus / embedding / hybrid_retriever / reranker / citation / 答案自检 / RAGAS
├── observability/         # Trace + analytics 聚合
├── models/                # SQLAlchemy ORM 模型
├── schemas/               # Pydantic 入参 / 出参（v2/ 下按域分文件；旧 v1 顶层 schema 已删除，仅保留 response.py 供错误信封）
├── services/              # 业务编排（chat / kb / kb_file / session）
├── tasks/                 # Celery 应用 + 各任务
└── tools/                 # Agent 工具注册中心（weather_parser / script_runner / search_knowledge_base / query_knowledge_graph）

alembic/                   # 数据库迁移（baseline_v2 + p1_9_kb_deletion_compensation_status）
docker-compose/            # PG / Redis / Milvus（etcd + minio + standalone）/ Neo4j 编排
scripts/                   # smoke / 评估 / 入库脚本（rag_ingest / v2_smoke 等）
tests/                     # 测试文件，按域分组（v2_t* / v2_sessions / v2_kb / v2_query_persistence 等）
uploads/                   # 文件上传根目录（按 {kb_id}/{file_id}/ 分层）
data/                      # 示例 / 评估数据
```

---

## 4. 关键运行约定（务必遵守）

### 4.1 Windows / Docker 网络坑
- **强制使用 `127.0.0.1` 而非 `localhost`**：Windows + Docker Desktop 下 `localhost` 会优先解析成 IPv6 (`::1`)，vpnkit 对 IPv6 → 容器的转发常丢应用层数据。`.env` 默认值与所有相关注释都已强调这一点（PG / Milvus / Neo4j / Redis 全适用）。

### 4.2 数据库迁移
- **生产 / 正式部署**：走 `alembic upgrade head`（详见 [alembic/](alembic/)）
- **启动期兜底**：[app/main.py](app/main.py) 的 `_create_all_with_retry` + `_ensure_v2_compat_columns` 只用于开发/测试；生产或预发布必须设置 `DATABASE_BOOTSTRAP_MODE=alembic_only`，跳过启动期 `create_all` / 兼容补列，并由部署流程预先执行 `alembic upgrade head`。开发态新增 PG 列仍需同步登记到 `_V2_COMPAT_COLUMNS`（见 [tests/test_v2_t0.py](tests/test_v2_t0.py) 验收）
- 写新 schema 变更：`alembic revision --autogenerate -m "<desc>"`
- PostgreSQL 开发、FastAPI、Celery、Alembic 统一使用 `agenticcore`；生产 schema 为 `public`，测试使用同库的 `agenticcore_test`。连接必须同时设置 `search_path` 与 SQLAlchemy `schema_translate_map`，否则 `Base.metadata.drop_all/create_all` 可能误操作 `public`。

### 4.3 配置原则
- 所有可变配置**显式声明**在 [app/core/config.py](app/core/config.py) 的 `Settings` 中，**禁止散落的 `os.getenv`**
- 字段命名与 `.env` 中的 KEY 对齐（pydantic 的 `alias`），便于运维排查
- `get_settings()` 带 `lru_cache`，进程内单例

### 4.4 模型命名
- LiteLLM 调用必须带厂商前缀，如 `deepseek/deepseek-v4-flash`、`openai/Qwen/Qwen3-Embedding-8B`
- LangChain `ChatOpenAI`（Agent 内）**不需要**前缀，[app/agent/graph.py](app/agent/graph.py) 的 `_strip_model_prefix` 会自动剥除

### 4.5 错误响应统一
- PRD §7.1：业务异常（`BusinessError`）/ `HTTPException` / 校验失败 / 未捕获异常统一翻译成 `{code, message, data}`
- **SSE 流式响应不二次包装**，详见 [app/api/exceptions.py](app/api/exceptions.py)

### 4.6 资源生命周期
- `lifespan` 启动顺序：开发/测试为 **PG `create_all` → Milvus → Neo4j**；生产/预发布先由 Alembic 完成迁移，再启动 **Milvus → Neo4j**
- 关闭顺序**反向**：Neo4j → Milvus → PG
- Milvus / Neo4j 初始化失败按 **fail-fast** 直接挂应用

### 4.7 知识库 Collection 命名
- 每个 KB 对应一个独立 Milvus Collection：`kb_{kb_id_no_hyphen}`，**真相来源**：[app/rag/naming.py](app/rag/naming.py) 的 `build_kb_collection_name`

### 4.8 RAG 权限模型（基线）
- 检索时自动追加 `ARRAY_CONTAINS(allowed_roles, RAG_DEFAULT_ROLE)` 过滤；默认角色 `ALL`，接入用户体系后再替换

### 4.9 软超时 / 软失败原则
- Query NER / Graph 锚定 / 答案自检 等“增强”步骤**全部带硬超时**，超时返空 / `skipped`，**不阻断主链路**
- `/v2/query` 整体硬超时 `QUERY_TOTAL_TIMEOUT_S=120s`

### 4.10 Neo4j Entity `kb_ids` 存量迁移（R-15）
- Entity 节点的 KB 归属已从单值 `kb_id` 改为数组 `kb_ids: string[]`（跨 KB 共享实体）。查询锚定用 `ANY(x IN coalesce(start.kb_ids, []) WHERE x IN $kb_ids)`，**只认 `kb_ids`，不认旧 `kb_id`**。
- **部署顺序**：上线新代码**之前**必须先在存量 Neo4j 跑一次迁移脚本，否则所有存量实体的锚定查询会静默失效：
  ```bash
  uv run python -m scripts.migrate_kb_id_to_kb_ids
  ```
- 迁移幂等：仅处理 `e.kb_id IS NOT NULL AND e.kb_ids IS NULL` 的 Entity，已迁移的跳过。迁移后 `kb_id` 属性被移除。
- Document 节点 `kb_id` 保持单值不变（一个文档只属于一个 KB）。

---

## 5. 常用命令

### 5.1 依赖与虚拟环境
```bash
uv sync                              # 安装依赖
.venv\Scripts\activate
uv run python -m app.main            # 或下面的 uvicorn 命令
```

### 5.2 启动 API（开发态）
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 5.3 启动基础设施
```bash
cd docker-compose && docker compose up -d
# 启动 PG / Redis / Milvus（etcd + minio + standalone）/ Neo4j
```

### 5.4 Celery（Windows 开发态）
```bash
celery -A app.tasks.celery_app worker --pool=solo -l info
celery -A app.tasks.celery_app beat -l info       # 周期任务（reaper / cleanup_reaper）
```

### 5.5 测试
```bash
pytest -q                            # 全量
pytest tests/test_v2_t10.py -q       # 单文件
pytest -k "kb_service" -q            # 按关键字
```

### 5.6 Alembic
```bash
alembic upgrade head                                   # 应用迁移
alembic revision --autogenerate -m "add foo column"   # 生成新迁移
```

### 5.7 Smoke / 评估脚本
- [scripts/v2_smoke.py](scripts/v2_smoke.py) — V2 端到端冒烟（含 query 会话持久化用例）
- [scripts/rag_ingest.py](scripts/rag_ingest.py) — 手动入库
- [scripts/eval_compare.py](scripts/eval_compare.py) — 评估对比
- 其它：`agent_smoke.py` / `llm_smoke.py` / `kg_smoke.py` / `rag_smoke.py` / `embedding_test.py`

---

## 6. 模块速查

### 6.1 Agent ReAct
- **图编译**：[app/agent/graph.py](app/agent/graph.py) `get_compiled_graph()`（`lru_cache` 单例）
- **节点**：[app/agent/nodes.py](app/agent/nodes.py)（`call_model` / `tool_node` / `should_continue`）
- **运行器**：[app/agent/runner.py](app/agent/runner.py)（产出 `AgentTextChunk` / `AgentToolStart` / `AgentToolEnd` / `AgentDone`）
- **工具注册**：[app/tools/__init__.py](app/tools/__init__.py)（新增工具：建模块 → 装 `@tool` → 追加到 `_REGISTERED_TOOLS`）

### 6.2 RAG / 检索
- **混合检索入口**：[app/rag/hybrid_retriever.py](app/rag/hybrid_retriever.py) `hybrid_search()`
- **Query 改写**：[app/rag/query_rewriter.py](app/rag/query_rewriter.py)（none / hyde / multi_query）
- **Reranker**：[app/rag/reranker.py](app/rag/reranker.py)（SiliconFlow `/v1/rerank`，Cohere 兼容）
- **Citation 解析**：[app/rag/citation.py](app/rag/citation.py)
- **答案自检**：[app/rag/faithfulness.py](app/rag/faithfulness.py)
- **置信度**：[app/rag/confidence.py](app/rag/confidence.py)

### 6.3 IDP 文档管道
- **解析**：[app/ingest/parser.py](app/ingest/parser.py)
- **切分**：[app/ingest/splitter.py](app/ingest/splitter.py) + [app/ingest/structured_splitter.py](app/ingest/structured_splitter.py)
- **表格描述**：[app/ingest/table_description.py](app/ingest/table_description.py)
- **双层索引**：[app/ingest/dual_layer.py](app/ingest/dual_layer.py)
- **文档元数据**：[app/ingest/doc_metadata.py](app/ingest/doc_metadata.py)

### 6.4 知识图谱
- **客户端**：[app/kg/neo4j_client.py](app/kg/neo4j_client.py)（连接 / 建约束 / 关闭）
- **NER**：[app/kg/ner.py](app/kg/ner.py)（默认模型 `deepseek/deepseek-v4-flash`，非 reasoning 以避免过度思考）
- **查询**：[app/kg/query.py](app/kg/query.py)
- **写入**：[app/kg/writer.py](app/kg/writer.py)
- **工具**：[app/kg/tool.py](app/kg/tool.py) → `query_knowledge_graph`

当前 Graph RAG 的图谱主干是 Document 与 Entity 的共现关系，查询链路采用向量优先、关系型问题或低置信度时才触发 NER/Neo4j 的 Light-Graph 补召回；尚未抽取实体之间的业务语义关系（如因果、隶属、依赖），因此不要把它描述为完整知识图谱多跳推理能力。图谱标签只用于补召回融合，不能替换初始向量结果。

### 6.5 异步任务（Celery）
- **入口**：[app/tasks/celery_app.py](app/tasks/celery_app.py)
- **入库管道**：[app/tasks/ingest_task.py](app/tasks/ingest_task.py)
- **会话标题 / 摘要**：[app/tasks/session_task.py](app/tasks/session_task.py)
- **评估**：[app/tasks/eval_task.py](app/tasks/eval_task.py)
- **卡死回收**：[app/tasks/reaper_task.py](app/tasks/reaper_task.py)
- **删除补偿**：[app/tasks/cleanup_reaper_task.py](app/tasks/cleanup_reaper_task.py)

---

## 7. API 速查

> 统一前缀 `/api/v2`（V1 已删除）。所有成功响应**直接返回业务对象**，错误统一 `{code, message, data:null}`。

### 会话与对话
- `sessions` — 会话 CRUD
- `sessions/{id}/messages` — 历史消息（游标翻页）
- `sessions/{id}/chat` — SSE 流式 ReAct 对话
- `sessions/{id}/summarize` — 触发异步摘要

### 知识库与文件
- `knowledge-bases` — 知识库 CRUD
- `knowledge-bases/{kb_id}/files` — 文件上传 / 列表 / 详情 / 删除 / 重建入库

### 检索增强与可观测性
- `query` — **统一查询接口**（推荐使用，完整链路；传 `session_id` 持久化会话历史）
- `retrieve` — 仅检索（不生成）
- `generate` — 仅 LLM 生成
- `rerank` — 仅精排
- `traces` — Trace 查询
- `analytics` — 聚合统计
- `evaluate` / `evaluations` — RAGAS 评估

### 系统
- `GET /health` — 健康检查

---

## 8. 注意事项

- **`.env` 已被 `.gitignore` 忽略**，提交时不要带；新加配置同步更新 `.env.example`（若有）与 `Settings`
- **每个工具调用** Agent 时会自动通过 `set_current_kb_ids` 注入当前会话允许检索的 KB ID 集（见 [app/agent/context.py](app/agent/context.py)），工具内部读取该 ContextVar
- **uploads/、data/** 等运行时产物按 `.gitignore` 忽略；持久化数据卷统一挂在 `d:/dockerVolumes/`
- **新增模型**：在 [app/models/](app/models/) 下建模型并到 [app/main.py](app/main.py) 顶部 `from app.models import ...` 显式导入，否则 `create_all` 不会感知

---

## 9. 文档约定

- 代码注释、commit message、issue / PR 描述**统一使用简体中文**
- 文件 / 行引用使用 markdown 链接形式，例如 [app/main.py:158](app/main.py#L158)
- 涉及 PRD 章节的注释用 `§X.Y` 标号（项目内部已通行）
