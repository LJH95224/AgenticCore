# AGENTS.md — AgenticCore（TyAgent）

> 本文件是面向 **AI 编程助手**（Claude Code / Codex / Copilot CLI / Gemini CLI 等）的项目指南。
> 目标：让任意 LLM 代理在 30 秒内理解项目、找到正确的修改位置、并遵守项目约定。
> 配套的人类向 README：[README.md](README.md)；接口契约：[docs/api.md](docs/api.md)。

**约定**：

- **所有回复、代码注释、commit message 一律使用简体中文**。
- 文件 / 行引用用 markdown 链接，例如 [app/main.py:158](app/main.py#L158)；不要用反引号或 HTML 标签。
- 涉及 PRD 章节的注释用 `§X.Y` 标号。

---

## 1. 项目快照

AgenticCore（内部代号 **TyAgent**）是一个面向「问答 + 检索 + 工具调用」的智能体后端：

| 维度 | 描述 |
|---|---|
| 角色 | 智能体后端引擎；对外提供 FastAPI / SSE 接口；不含前端 |
| 主流程 | 用户问题 → ReAct Agent / 统一查询 → 混合 RAG + 知识图谱 → 流式答案 + 引用 + 置信度 |
| 关键依赖 | **LangGraph**（编排）+ **LiteLLM**（LLM 网关）+ **Milvus**（向量）+ **Neo4j**（图谱）+ **PostgreSQL**（业务） + **Celery + Redis**（异步） |
| Python | 3.11+（[.python-version](.python-version)），包管理用 **uv** |
| 平台 | 主开发机 Windows 10；生产 Linux；docker compose 起基础设施 |

完整能力矩阵详见 [CLAUDE.md §1](CLAUDE.md)。

---

## 2. 工作前必看（高密度）

### 2.1 网络/连接坑

**强制使用 `127.0.0.1` 而非 `localhost`**：Windows + Docker Desktop 下 `localhost` 解析成 IPv6 (`::1`)，vpnkit 转发时常丢应用层数据。
适用范围：**PG / Milvus / Neo4j / Redis / LiteLLM endpoint** 全部。

### 2.2 配置原则

- 一切可变配置**显式声明**在 [app/core/config.py](app/core/config.py) 的 `Settings` 中。
- **禁止**散落的 `os.getenv` / hard-coded URL / hard-coded model。
- 字段命名与 `.env` 中的 KEY 对齐（用 pydantic `alias`）；`get_settings()` 带 `lru_cache`，进程内单例。
- 新增模型 / KB 字段：见 §5.4 / §5.5 流程。

### 2.3 模型命名

- **LiteLLM 调用必须带厂商前缀**：`deepseek/deepseek-v4-flash`、`openai/Qwen/Qwen3-Embedding-8B`、`siliconflow/bge-reranker-v2-m3` 等。
- **LangChain `ChatOpenAI`（Agent 内）不需要前缀**，[app/agent/graph.py](app/agent/graph.py) 的 `_strip_model_prefix` 会自动剥除。
- 默认模型与超时等参数详见 `Settings` 字段。

### 2.4 错误响应（PRD §7.1 / §7.2）

| 触发源 | 翻译规则 |
|---|---|
| 业务层 `raise BusinessError(code, message)` | 自动翻译为 `ApiResponse.fail(code, ...)` + 对应 HTTP 状态 |
| 直接 `raise HTTPException(...)` | status_code → 业务 code 反向映射 |
| Pydantic 校验失败 | 自动 → `40001 PARAM_INVALID` + HTTP 422 |
| 未捕获异常 | 自动 → `50000 INTERNAL_ERROR` + HTTP 500 |

- **业务层永远 `raise BusinessError(...)`**，**绝不**手写 `JSONResponse({"code":...})`。
- **SSE 流式响应不做二次包装**（事件结构本身已是协议）。
- 错误码表：[app/api/error_codes.py](app/api/error_codes.py)。

### 2.5 资源生命周期

- `lifespan` 启动顺序：**PG `create_all` → Milvus → Neo4j**
- 关闭顺序**反向**：Neo4j → Milvus → PG
- Milvus / Neo4j 初始化失败按 **fail-fast** 直接挂应用。

### 2.6 数据库迁移

- 生产 / 正式部署：`alembic upgrade head`
- 开发态兜底：[app/main.py](app/main.py) 的 `_create_all_with_retry` + `_ensure_v2_compat_columns`
- **新增 PG 列必须同步登记到 `_V2_COMPAT_COLUMNS`**（[app/main.py](app/main.py)）。
- Schema 变更：`alembic revision --autogenerate -m "<desc>"`。

### 2.7 知识库 Collection 命名

每个 KB 对应一个独立 Milvus Collection：`kb_{kb_id_no_hyphen}`。
**真相来源**：[app/rag/naming.py:build_kb_collection_name](app/rag/naming.py)。**禁止重新拼字符串**。

### 2.8 RAG 权限模型

检索时自动追加 `ARRAY_CONTAINS(allowed_roles, RAG_DEFAULT_ROLE)` 过滤；当前默认角色 `ALL`，接入用户体系后再替换。

### 2.9 软超时 / 软失败原则

`Query NER` / `图谱锚定` / `答案自检` 等增强步骤**全部带硬超时**，超时返空 / `skipped`，**不阻断主链路**。
`/v2/query` 整体硬超时由 `QUERY_TOTAL_TIMEOUT_S=120s` 控制，超时返回兜底回答而非 5xx。

---

## 3. 目录速查

```
app/
├── main.py              # FastAPI 入口 + lifespan
├── agent/               # LangGraph ReAct：graph / nodes / runner / state / context
├── api/
│   ├── deps.py          # 通用依赖
│   ├── exceptions.py    # 统一异常 → {code, message, data}
│   ├── error_codes.py
│   └── v2/              # 唯一 API：sessions / knowledge-bases / kb_files / query / retrieve / generate / rerank / traces / analytics / evaluations
├── core/                # config / logging / async_utils（超时与并发工具）
├── db/                  # SQLAlchemy 异步引擎
├── llm/                 # LiteLLM 客户端封装
├── ingest/              # 文档解析 / 切分 / 双层索引 / 表格描述 / 文档元数据
├── kg/                  # Neo4j 客户端 / NER / Cypher 查询 / 写入 / 工具
├── rag/                 # Milvus / embedding / hybrid_retriever / reranker / citation / 自检 / RAGAS
├── observability/       # Trace + analytics 聚合
├── models/              # SQLAlchemy ORM 模型
├── schemas/             # Pydantic 入参 / 出参（v2/ 下按域分文件；顶层仅保留 response.py 供错误信封）
├── services/            # 业务编排（chat / kb / kb_file / session）
├── tasks/               # Celery 应用 + 各任务
└── tools/               # Agent 工具注册中心
alembic/                 # 数据库迁移
docker-compose/          # PG / Redis / Milvus / Neo4j 编排
scripts/                 # smoke / 评估 / 入库脚本
tests/                   # 54+ 测试文件
docs/                    # 接口文档与设计文档
```

完整模块速查见 [CLAUDE.md §3 / §6](CLAUDE.md)。

---

## 4. 常用命令

```bash
# 依赖
uv sync
.venv\Scripts\activate

# 启动 API（开发态）
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# 基础设施
cd docker-compose && docker compose up -d

# Celery
celery -A app.tasks.celery_app worker --pool=solo -l info   # Windows
celery -A app.tasks.celery_app beat -l info                  # 周期任务

# 测试
pytest -q
pytest tests/test_v2_t10.py -q
pytest -k "kb_service" -q

# Alembic
alembic upgrade head
alembic revision --autogenerate -m "add foo column"

# Smoke / 评估
python scripts/v2_smoke.py
python scripts/eval_compare.py
```

---

## 5. 改代码的标准流程

### 5.1 新增 endpoint

1. 在 [app/schemas/v2/](app/schemas/v2/) 写 `XxxRequest` / `XxxResponse`。
2. 在 [app/api/v2/endpoints/](app/api/v2/endpoints/) 加 `xxx.py`，写 `router = APIRouter()` + 端点函数。
3. 在 [app/api/v2/router.py](app/api/v2/router.py) `include_router`。
4. 业务编排放 [app/services/](app/services/)，**endpoint 内不写复杂逻辑**。
5. 错误一律 `raise BusinessError(error_codes.XXX, "...")`。
6. 同步更新 [docs/api.md](docs/api.md)。
7. 写至少 1 个 endpoint 级测试到 [tests/](tests/)。

### 5.2 新增 Agent 工具（LangGraph）

1. 在 [app/tools/](app/tools/) 建模块，定义函数并用 `@tool` 装饰（LangChain Core）。
2. 把工具实例追加到 [app/tools/\_\_init\_\_.py](app/tools/__init__.py) 的 `_REGISTERED_TOOLS`。
3. 工具内部若需当前会话允许检索的 KB 集合，调用 [app/agent/context.py:get_current_kb_ids](app/agent/context.py)（ContextVar，已由 endpoint 注入）。
4. 不要在工具里直接 `os.getenv`，统一走 `get_settings()`。

### 5.3 新增错误码

1. 在 [app/api/error_codes.py](app/api/error_codes.py) 加常量、`DEFAULT_MESSAGES` 项、`__all__`。
2. 在 [app/api/exceptions.py:HTTP_STATUS_BY_CODE](app/api/exceptions.py) 加 HTTP 映射。
3. 同步 [docs/api.md](docs/api.md) 错误码表。

### 5.4 新增 Settings 字段

1. 在 [app/core/config.py:Settings](app/core/config.py) 加字段（带 `Field(default=..., alias="ENV_KEY", description="...")`）。
2. 在仓库的 `.env.example`（若有）补 KEY 占位；本地 `.env` 自行配置（已被 `.gitignore` 忽略）。
3. 在使用处通过 `get_settings()` 取值，**不要**直接 `os.getenv`。

### 5.5 新增 ORM 模型 / PG 列

1. 在 [app/models/](app/models/) 建模型。
2. 到 [app/main.py](app/main.py) 顶部加 `from app.models import ...` **显式导入**，否则 `create_all` 不感知。
3. 若新增**列**：登记到 [app/main.py:\_V2\_COMPAT\_COLUMNS](app/main.py)（开发态兜底）。
4. 跑 `alembic revision --autogenerate -m "<desc>"` 生成迁移。

### 5.6 改动会话 / KB 删除 / 入库等关键链路

注意现有**顺序约束**（不要轻易调整）：
- KB 删除：**Milvus drop → PG delete → Neo4j delete**（PRD KB-05）
- 文件删除：**revoke Celery → Milvus → Neo4j → PG → 磁盘**（FILE-04）
- 入库管道：**解析 → 切分 → 表格描述 → 段落摘要 → 双层索引 → 文档元数据 → 写 Milvus + Neo4j**（[app/tasks/ingest_task.py](app/tasks/ingest_task.py)）

如需调整，先在 PR 描述里写清「为什么换顺序」+ 对应风险。

---

## 6. 测试

- 全量跑 `pytest -q`；CI 风格容忍 warning。
- 重要的回归测试组：
  - `tests/test_v2_t*.py` — V2 端点 / 工程项
  - `tests/test_v2_sessions_endpoints.py` / `test_v2_kb_endpoints.py` / `test_v2_kb_file_endpoints.py` / `test_v2_query_persistence.py` — V2 域端点
  - `tests/test_kb_service.py` / `tests/test_kb_file_service.py` — 服务层
- **新增 endpoint 必须至少有 1 个端点级测试**。
- 测试用 `pytest_asyncio` 跑异步；fixture 起干净 PG / Milvus / Neo4j 见 [tests/conftest.py](tests/conftest.py)（如有）。

---

## 7. 提交规范

- Commit message **简体中文**，建议结构：

  ```
  <area>: <动作> <简述>

  - 关键改动点 1
  - 关键改动点 2
  ```

  示例：

  ```
  v2/query: 接入答案自检与置信度评分

  - 新增 faithfulness.py，超时软降级为 skipped
  - QueryResponse 增 confidence / unverified_claims 字段
  - 同步更新 docs/api.md 与 schemas/v2/query.py
  ```

- PR 描述带：变更目的、风险点、回归范围（哪些 smoke / 哪些 pytest 文件已跑过）。
- **`.env` 永远不要提交**（`.gitignore` 已忽略）。
- `uploads/` / `data/` 等运行时产物按 `.gitignore` 忽略。
- 持久化数据卷统一挂在 `d:/dockerVolumes/`（Windows 开发机约定）。

---

## 8. 真相来源（Source of Truth）速查

| 主题 | 真相位置 |
|---|---|
| 项目说明 / 模块速查 | [CLAUDE.md](CLAUDE.md)、[README.md](README.md) |
| 接口契约 | [docs/api.md](docs/api.md)、`/docs`（Swagger）、[app/schemas/](app/schemas/) |
| 错误码 | [app/api/error_codes.py](app/api/error_codes.py) |
| 配置字段 | [app/core/config.py](app/core/config.py) |
| KB Collection 命名 | [app/rag/naming.py](app/rag/naming.py) |
| Agent 图编译 | [app/agent/graph.py](app/agent/graph.py) |
| 工具注册 | [app/tools/\_\_init\_\_.py](app/tools/__init__.py) |
| 混合检索 | [app/rag/hybrid_retriever.py](app/rag/hybrid_retriever.py) |
| Trace 模型 | [app/models/agent_trace.py](app/models/agent_trace.py) |
| 评估管道 | [app/rag/eval_runner.py](app/rag/eval_runner.py)、[app/tasks/eval_task.py](app/tasks/eval_task.py) |
| 入库管道 | [app/tasks/ingest_task.py](app/tasks/ingest_task.py) |

---

## 9. 反模式（请不要这么做）

- ❌ 在 endpoint / service 里直接 `os.getenv("XXX")`。✅ 走 `get_settings().xxx`。
- ❌ 直接拼 Milvus collection 名 `f"kb_{kb_id}"`。✅ 调 `build_kb_collection_name`。
- ❌ 业务层手写 `return JSONResponse({"code": 40400, ...})`。✅ `raise BusinessError(error_codes.NOT_FOUND, ...)`。
- ❌ 启动期把 Milvus / Neo4j 异常吞掉打个 warning 继续跑。✅ 让 lifespan **fail-fast**。
- ❌ 新增列只改 ORM，不动 `_V2_COMPAT_COLUMNS`、不出 Alembic 迁移。✅ 三处同步。
- ❌ 给 Agent 工具加新逻辑时**直接读 `body.kb_ids`**。✅ 走 `get_current_kb_ids()` ContextVar。
- ❌ 让 NER / 自检失败抛 5xx。✅ 走「软失败 + 标 `skipped`」原则（§2.9）。
- ❌ 在 LiteLLM 调用里漏掉厂商前缀。✅ `deepseek/...` / `openai/...` / `siliconflow/...`。

---

## 10. 文档协同

- 改了 API → 同步 [docs/api.md](docs/api.md)。
- 改了关键约定 / 架构 → 同步 [CLAUDE.md](CLAUDE.md)（本项目最权威的代理指南）。
- 重要架构决策（新引入数据库、换 LLM 网关、改鉴权模型等）→ 在 [docs/](docs/) 下加 ADR：`docs/decisions/ADR-NNN-xxx.md`，模板见 [.claude/skills/documentation-and-adrs/SKILL.md](.claude/skills/documentation-and-adrs/SKILL.md)（若存在）。
- 完成验收 / 灰度切换 → 在 `docs/CHANGELOG.md`（如建立）里追加条目。

---

> 这份 AGENTS.md 与 [CLAUDE.md](CLAUDE.md) 的关系：**CLAUDE.md 是项目最详细的代理指南**（约定、能力矩阵、模块速查、命令、坑），**AGENTS.md 是对所有 AI 代理通用的高密度入口**（工作流程、改代码 SOP、反模式、真相来源）。新成员（包括 AI）入项目时建议**先看本文件**，需要深入再查 CLAUDE.md。
