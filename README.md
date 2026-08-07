# AgenticCore

> 智能体后端引擎（内部代号 **TyAgent**）：基于 **LangGraph + LiteLLM** 的 ReAct Agent，集成 **混合 RAG（Milvus）** 与 **知识图谱（Neo4j）**，对外通过 FastAPI / SSE 提供问答、检索与评估接口。

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.138+-009688.svg)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2+-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![License](https://img.shields.io/badge/license-Internal-lightgrey.svg)]()

---

## ✨ 功能特性

- **🤖 ReAct Agent**：基于 LangGraph 的 `call_model → tools → call_model` 循环，原生支持 SSE 流式输出
- **🔍 混合 RAG**：Milvus 向量召回 + BM25 稀疏检索 + RRF 融合 + 在线 Reranker（SiliconFlow / Cohere 兼容）
- **🧠 知识图谱增强检索**：向量/BM25 初召回后按需触发 Light-Graph，执行 Query NER → 一跳实体锚定 → 标签补召回。当前不做实体间语义关系抽取，不能等同于完整知识图谱多跳推理
- **📑 IDP 文档管道**：解析 → 智能切分 → 表格描述 → 段落摘要 → 双层索引 → 文档元数据自动抽取
- **🛡️ 统一查询接口** `/api/v2/query`：Query 改写 + 向量/BM25 初召回 + 按需 Light-Graph 补召回 + LLM 生成 + 答案自检 + Citation 解析，端到端硬超时保护
- **💬 会话管理**：PostgreSQL 持久化 + 上下文窗口截断 + 异步标题 / 摘要生成（Celery）
- **📊 可观测性**：每次 `/v2/query` 自动写 `agent_traces`，支持聚合统计 API
- **📏 RAGAS 评估**：离线评估集运行 + ragas 多维度打分（faithfulness / answer_relevancy / context_precision / recall）
- **♻️ 自愈机制**：卡死 processing 文件回收、KB 删除外存清理补偿（Celery beat 周期触发）

---

## 🏗️ 技术架构

```
┌──────────────────────────────────────────────────────────────┐
│                         FastAPI（v2）                         │
│   /api/v2/{sessions,knowledge-bases,query,retrieve,generate,  │
│           rerank,traces,analytics,evaluations}                │
└───────────────────────────┬──────────────────────────────────┘
                            │
              ┌─────────────┴─────────────┐
              │                           │
        ┌─────▼─────┐               ┌─────▼─────┐
        │  Agent    │               │  V2 Query │
        │ LangGraph │               │ 完整链路  │
        └─────┬─────┘               └─────┬─────┘
              │                           │
   ┌──────────┼──────────┐    ┌───────────┼──────────────┐
   │          │          │    │           │              │
┌──▼──┐  ┌────▼──┐  ┌────▼─┐  │  ┌────────▼────────┐  ┌──▼────────┐
│ KB  │  │  KG   │  │ Tools│  │  │  Hybrid Retriever│  │ Faithful  │
│Tool │  │ Tool  │  │ ...  │  │  │  + Reranker + RRF│  │ Check     │
└──┬──┘  └───┬───┘  └──────┘  │  └────────┬────────┘  └───────────┘
   │         │                 │           │
┌──▼─────────▼─────────────────▼──────────▼─────────────────┐
│   Milvus 2.6 │ Neo4j 5.26 │ PostgreSQL 17 │ Redis 7        │
│   （向量 +    │（实体 +     │（会话 / 文件 /│（Celery broker│
│   BM25 + RRF）│ 关系 + APOC）│  trace 持久化）│ + backend）  │
└────────────────────────────────────────────────────────────┘
```

**LLM 统一通过 [LiteLLM](https://github.com/BerriAI/litellm) 网关调用**，默认 chat 模型为 DeepSeek-v4-flash，embedding 走 SiliconFlow Qwen3-Embedding-8B（4096 维），rerank 走 SiliconFlow Qwen3-Reranker-8B。所有模型只需改 `.env` 即可切换厂商。

### Graph RAG 能力边界

当前 Graph RAG 的主要作用是把文档中抽取到的实体写入 Neo4j，并在查询时通过 NER 实体锚定增强检索召回。图谱中核心关系是 Document 与 Entity 的共现关系，暂未抽取实体之间的业务语义关系（如因果、隶属、依赖）。

因此，当前能力应理解为"实体共现增强检索"，不是完整的知识图谱多跳推理。Agent 工具 `query_knowledge_graph` 可以直接查询 Neo4j，但其效果仍受实体抽取质量和关系建模粒度限制。

---

## 🚀 快速开始

### 前置要求

- **Python 3.11+**（推荐使用 [uv](https://github.com/astral-sh/uv) 管理依赖）
- **Docker Desktop**（启动 PG / Milvus / Neo4j / Redis）
- **LiteLLM 兼容的 LLM API Key**（DeepSeek / 阿里 DashScope / 智谱 / OpenAI 等任意一家）
- **Embedding 服务 API Key**（推荐 SiliconFlow 的 Qwen3-Embedding-8B）

### 1. 克隆并安装依赖

```bash
git clone <repo_url> AgenticCore
cd AgenticCore
uv sync
```

### 2. 拉起基础设施

```bash
cd docker-compose
docker compose up -d
# 启动 PostgreSQL 17 + Redis 7 + Milvus 2.6（etcd + minio + standalone）+ Neo4j 5.26
```

> 💡 **Windows 用户注意**：Docker Desktop + IPv6 + vpnkit 存在数据转发坑，本仓库默认配置已全部使用 `127.0.0.1`（**禁用 `localhost`**），详见 [CLAUDE.md §4.1](CLAUDE.md)。

### 3. 配置 `.env`

复制下方模板到项目根目录 `.env`，填入真实 API Key：

```ini
# --- 应用 ---
APP_NAME=TyAgent
APP_DEBUG=true
CORS_ALLOW_ORIGINS=http://localhost:3000,http://127.0.0.1:5173

# --- PostgreSQL（开发/FastAPI/Celery/Alembic 统一使用 agenticcore） ---
DATABASE_URL=postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/agenticcore
DATABASE_SCHEMA=public
# --- 测试仍使用 agenticcore，但隔离到独立 schema ---
TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/agenticcore
TEST_DATABASE_SCHEMA=agenticcore_test

# --- LLM 网关（LiteLLM；模型名必须带厂商前缀） ---
LITELLM_MODEL=deepseek/deepseek-v4-flash
LITELLM_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxx
LITELLM_API_BASE=https://api.deepseek.com

# --- Embedding（必填，维度需与 EMBEDDING_DIMENSION 严格一致） ---
EMBEDDING_MODEL=openai/Qwen/Qwen3-Embedding-8B
EMBEDDING_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxx
EMBEDDING_API_BASE=https://api.siliconflow.cn/v1
EMBEDDING_DIMENSION=4096

# --- Langfuse（可选旁路；未配置或不可用时不阻断主链路） ---
LANGFUSE_ENABLED=false
LANGFUSE_PUBLIC_KEY=pk-xxxxxxxxxxxxxxxxxxxxxxx
LANGFUSE_SECRET_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxx
LANGFUSE_HOST=https://cloud.langfuse.com
LANGFUSE_ENVIRONMENT=development
LANGFUSE_RELEASE=local

# --- Reranker（可选；none = 跳过精排） ---
RERANKER_TYPE=api
RERANKER_MODEL=Qwen/Qwen3-Reranker-8B
RERANKER_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxx
RERANKER_API_BASE=https://api.siliconflow.cn/v1

# --- Milvus / Neo4j / Redis ---
MILVUS_URI=http://127.0.0.1:19530
NEO4J_URI=bolt://127.0.0.1:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=tyagent_neo4j
REDIS_URL=redis://127.0.0.1:6379/0
```

### 4. 应用数据库迁移

```bash
uv run alembic upgrade head
```

> 开发/测试默认由启动期 `_create_all_with_retry` + `_ensure_v2_compat_columns` 兜底建表 / 补列；生产或预发布必须设置 `APP_ENV=production`（或 `staging`）与 `DATABASE_BOOTSTRAP_MODE=alembic_only`，并在启动前执行 Alembic。

### 5. 启动 API

```bash
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

打开 [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) 查看 OpenAPI 文档。

### 6. （可选）启动 Celery Worker + Beat

```bash
# Windows 开发态（必须 --pool=solo）
celery -A app.tasks.celery_app worker --pool=solo -l info
celery -A app.tasks.celery_app beat -l info

# Linux 生产
celery -A app.tasks.celery_app worker --pool=prefork -c 4 -l info
celery -A app.tasks.celery_app beat -l info
```

Worker 负责：文件入库管道 / 会话标题摘要 / RAGAS 评估 / 卡死回收 / 删除补偿。

---

## 📚 API 速查

> 统一前缀 `/api/v2`。所有成功响应**直接返回业务对象**，错误统一 `{code, message, data:null}`。

### 会话与对话

| 路径 | 方法 | 说明 |
|------|------|------|
| `/sessions` | CRUD | 会话管理 |
| `/sessions/{id}/messages` | GET | 历史消息（游标翻页） |
| `/sessions/{id}/chat` | POST (SSE) | 流式 ReAct 对话 |
| `/sessions/{id}/summarize` | POST | 触发异步摘要 |

### 知识库与文件

| 路径 | 方法 | 说明 |
|------|------|------|
| `/knowledge-bases` | CRUD | 知识库管理（每库独立 Milvus Collection） |
| `/knowledge-bases/{kb_id}/files` | POST / GET | 文件上传 + 列表 |
| `/knowledge-bases/{kb_id}/files/{id}` | GET / DELETE | 文件详情/删除 |
| `/knowledge-bases/{kb_id}/files/{id}/reindex` | POST | 重建入库 |

### 检索增强与可观测性

| 路径 | 方法 | 说明 |
|------|------|------|
| `/query` | POST | **统一查询**（完整 RAG + 生成链路，传 session_id 持久化会话历史） |
| `/retrieve` | POST | 仅检索（不调用 LLM） |
| `/generate` | POST | 仅 LLM 生成 |
| `/rerank` | POST | 仅精排 |
| `/traces` | GET | Trace 查询 |
| `/analytics` | GET | 聚合统计 |
| `/knowledge-bases/{kb_id}/evaluate` | POST | 触发 RAGAS 评估任务 |
| `/knowledge-bases/{kb_id}/evaluations` | GET | 评估结果查询 |

### 系统

| 路径 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 健康检查 |

#### 调用示例（V2 统一查询）

```bash
curl -X POST http://127.0.0.1:8000/api/v2/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "上海今天的天气怎么样？",
    "kb_ids": ["6d8f...kb_id..."],
    "options": {
      "query_rewrite": "hyde",
      "enable_graph_rag": true,
      "enable_faithfulness_check": true,
      "top_k": 8
    }
  }'
```

---

## 🗂️ 项目结构

```
app/
├── main.py             # FastAPI 入口 + lifespan（建表 / Milvus / Neo4j）
├── agent/              # LangGraph ReAct：graph / nodes / runner / state / context
├── api/{v1,v2}/        # 旧 / 新两套 API 路由
├── core/               # config / logging / async_utils
├── db/                 # SQLAlchemy 异步引擎
├── llm/                # LiteLLM 客户端封装
├── ingest/             # IDP 文档管道（parser / splitter / table_description / dual_layer / doc_metadata）
├── kg/                 # Neo4j 客户端 / NER / Cypher 查询 / 写入 / 工具
├── rag/                # Milvus / embedding / hybrid_retriever / reranker / citation / faithfulness / ragas
├── observability/      # Trace + analytics 聚合
├── models/             # SQLAlchemy ORM 模型
├── schemas/            # Pydantic 入参 / 出参（v1 / v2 分目录）
├── services/           # 业务编排（chat / kb / kb_file / session）
├── tasks/              # Celery 应用 + 各任务
└── tools/              # Agent 工具注册中心

alembic/                # 数据库迁移
docker-compose/         # PG / Redis / Milvus / Neo4j 编排
scripts/                # smoke / 评估 / 入库脚本
tests/                  # 54+ 测试文件
```

详细模块速查见 [CLAUDE.md](CLAUDE.md)。

---

## 🧪 开发

### 测试

```bash
pytest -q                              # 全量
pytest tests/test_v2_t10.py -q         # 单文件
pytest -k "kb_service" -q              # 按关键字
```

> 集成测试需要本地已起 PG / Milvus / Neo4j；单元测试默认跳过有外部依赖的用例。

### Smoke 脚本

```bash
uv run python scripts/v2_smoke.py        # V2 端到端冒烟
uv run python scripts/rag_ingest.py      # 手动入库
uv run python scripts/eval_compare.py    # 评估对比
```

### 数据库迁移

```bash
alembic upgrade head                                       # 应用最新迁移
alembic revision --autogenerate -m "add foo column"       # 生成新迁移
```

> ⚠️ 新增 PG 列若希望开发态兜底自动补齐，**同时需登记到 [app/main.py](app/main.py) 的 `_V2_COMPAT_COLUMNS`**（[CLAUDE.md §4.2](CLAUDE.md)）。

### 新增 Agent 工具

1. 在 [app/tools/](app/tools/) 下建模块，用 `@tool` 装饰器定义
2. 在 [app/tools/__init__.py](app/tools/__init__.py) 追加到 `_REGISTERED_TOOLS`
3. 工具内部可读取 `app.agent.context.get_current_kb_ids()` 拿到当前会话允许检索的 KB 集

---

## 🔧 配置项总览

所有配置统一在 [app/core/config.py](app/core/config.py) 的 `Settings` 中声明，**禁止散落的 `os.getenv`**。常用配置：

| 类别 | 关键变量 |
|------|---------|
| 应用 | `APP_ENV` / `APP_DEBUG` / `CORS_ALLOW_ORIGINS` / `DATABASE_BOOTSTRAP_MODE` |
| 数据库 | `DATABASE_URL`（必须 `postgresql+asyncpg://`） |
| LLM 网关 | `LITELLM_MODEL` / `LITELLM_API_KEY` / `LITELLM_API_BASE` |
| Embedding | `EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` |
| Langfuse（可选） | `LANGFUSE_ENABLED` / `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` |
| Milvus | `MILVUS_URI` / `MILVUS_TOKEN` |
| Neo4j | `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` |
| Redis / Celery | `REDIS_URL` / `CELERY_BROKER_URL` / `CELERY_RESULT_BACKEND` |
| Query 增强 | `QUERY_REWRITE_DEFAULT` / `GRAPH_RAG_ENABLE` / `MULTI_QUERY_COUNT` |
| 超时保护 | `QUERY_TOTAL_TIMEOUT_S=120` / `QUERY_NER_TIMEOUT_S=8` / `GRAPH_ANCHOR_TIMEOUT_S=5` |
| RAGAS | `EVAL_LLM_MODEL` / `EVAL_MAX_QUESTIONS` / `EVAL_CONCURRENCY` |
| 回收 / 补偿 | `INGEST_REAPER_INTERVAL_S` / `CLEANUP_REAPER_MAX_RETRY` |

---

## 📋 设计约定

完整的工程约定与"踩坑总结"参见 [CLAUDE.md](CLAUDE.md)，核心几条：

- **Windows 必须用 `127.0.0.1`**，不要用 `localhost`（IPv6 vpnkit 转发坑）
- **LiteLLM 调用必须带厂商前缀**，LangChain `ChatOpenAI` 不带（自动剥除）
- **每个 KB 一个独立 Milvus Collection**：命名为 `kb_{kb_id_no_hyphen}`，真相来源 [app/rag/naming.py](app/rag/naming.py)
- **统一错误响应** `{code, message, data}`，SSE 流不二次包装
- **"增强"步骤全部带硬超时 + 软失败**（NER / 图谱锚定 / 答案自检 超时返空，不阻断主链路）
- **代码注释、commit message、issue / PR 描述统一使用简体中文**

---

## 🛣️ Roadmap

详细执行路线、风险状态、评估指标和验收门槛统一维护在 [项目后期路线图与执行计划](docs/项目后期路线图与执行计划.md)。

- [ ] 多租户用户体系（替换当前的 `RAG_DEFAULT_ROLE=ALL` 基线）
- [ ] `/api/v2/query` 的 SSE 流式响应
- [ ] 离线小模型 NER 替代 LLM NER，降本提速
- [ ] 评估集自动管理 + ABTest 对比报告
- [ ] K8s 部署 Helm Chart

---

## 📦 主要依赖

| 库 | 版本 | 用途 |
|---|------|------|
| `fastapi` | ≥ 0.138 | Web 框架 |
| `langgraph` | ≥ 1.2 | Agent 状态图 |
| `langchain-core` / `langchain-openai` | ≥ 1.4 / ≥ 1.3 | LangChain 工具 / ChatOpenAI |
| `litellm` | ≥ 1.89 | 统一 LLM 网关 |
| `pymilvus` | ≥ 3.0 | 向量库客户端 |
| `neo4j` | ≥ 6.2 | 知识图谱客户端 |
| `pydantic` | ≥ 2.13 | 配置 / 入出参 |

详见 [pyproject.toml](pyproject.toml) 与 [uv.lock](uv.lock)。

---

## 📄 License

本项目为内部工程项目，未公开发布。
