# V1/V2 API 统一迁移 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 删除 `/api/v1`，把所有对外能力收敛到唯一的 `/api/v2`；统一响应契约（成功直返 + 错误信封）；补齐 `/api/v2/query` 的会话消息持久化。

**Architecture:** 把 V1 的会话/知识库/文件/对话端点迁移到 `/api/v2` 下（去掉 `ApiResponse` 成功包装，直返业务对象），schema 从 `app/schemas/` 迁到 `app/schemas/v2/`；把 `chat_service` 的私有会话历史函数包装为公开接口，供 V2 `query` 与 V2 `chat` 共用；删除整个 `app/api/v1/` 与 V1 专项测试；更新文档。

**Tech Stack:** Python 3.11 / FastAPI / Pydantic v2 / SQLAlchemy 异步 / pytest / uv

**设计依据：** [docs/superpowers/specs/2026-06-30-v1-v2-api-unification-design.md](../../specs/2026-06-30-v1-v2-api-unification-design.md)

---

## 文件结构总览

### 新建
- `app/schemas/v2/session.py` — 会话 schema（迁自 `app/schemas/session.py`）
- `app/schemas/v2/message.py` — 消息 schema（迁自 `app/schemas/message.py`）
- `app/schemas/v2/knowledge_base.py` — KB schema（迁自 `app/schemas/knowledge_base.py`）
- `app/schemas/v2/kb_file.py` — 文件 schema（迁自 `app/schemas/kb_file.py`）
- `app/schemas/v2/chat.py` — 对话/SSE schema（迁自 `app/schemas/chat.py`）
- `app/api/v2/endpoints/sessions.py` — 会话端点（含 chat SSE）
- `app/api/v2/endpoints/knowledge_bases.py` — KB 端点
- `app/api/v2/endpoints/kb_files.py` — 文件端点
- `tests/test_v2_sessions_endpoints.py`
- `tests/test_v2_kb_endpoints.py`
- `tests/test_v2_kb_file_endpoints.py`
- `tests/test_v2_chat_stream.py`
- `tests/test_v2_query_persistence.py`

### 修改
- `app/services/chat_service.py` — 新增 3 个公开包装接口
- `app/api/v2/endpoints/query.py` — 补会话持久化
- `app/api/v2/endpoints/analytics.py` — 去 `ApiResponse` 包装
- `app/api/v2/router.py` — 注册新路由
- `app/main.py` — 移除 V1 挂载
- `app/services/kb_file_service.py` 内对 schema 的引用（若有）
- `docs/api.md` / `README.md` / `CLAUDE.md` / `AGENTS.md`
- `scripts/v2_smoke.py`
- 受影响测试：`test_v2_t7.py`、`test_v2_t8.py`、`test_kb06_chat_scope.py`、`test_kb_file_degraded.py`（import 路径）

### 删除
- `app/api/v1/`（整目录）
- `app/schemas/session.py` / `message.py` / `knowledge_base.py` / `kb_file.py` / `chat.py`
- `scripts/v1_5_smoke.py` / `scripts/v1_5_s3_smoke.py`
- V1 专项测试：`test_sessions_api.py`、`test_sessions_v1_5_endpoints.py`、`test_sessions_v1_5_integration.py`、`test_chat_stream.py`、`test_chat_service_v1_5.py`、`test_chat_service_v1_5_integration.py`、`test_kb_endpoints.py`、`test_kb_file_endpoints.py`、`test_kb_v1_5_integration.py`、`test_s4_session_async.py`、`test_v1_5_unified_response_e2e.py`

> **保留** `app/schemas/response.py`（`ApiResponse` 仍被错误信封 handler 使用）。

---

## Task 1: chat_service 公开会话历史接口

**Files:**
- Modify: `app/services/chat_service.py`
- Test: `tests/test_v2_chat_service_wrappers.py`

把现有私有函数 `_load_history` / `_append_message` / `_maybe_trigger_title_task` 包装为公开接口，供 V2 query/chat 复用。内部实现不变。

- [ ] **Step 1: 写失败测试**

创建 `tests/test_v2_chat_service_wrappers.py`：

```python
"""chat_service 公开包装接口测试。

验证三个公开接口存在且委托到内部实现（行为与原私有函数一致）。
不依赖真 DB；用 MagicMock + AsyncMock。
"""

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services import chat_service


async def test_load_history_for_session_is_public(monkeypatch):
    """load_history_for_session 应委托到 _load_history。"""
    called = {}

    async def fake_load(db, sid):
        called["db"] = db
        called["sid"] = sid
        return [{"role": "user", "content": "hi"}]

    monkeypatch.setattr(chat_service, "_load_history", fake_load)

    db = MagicMock()
    sid = uuid.uuid4()
    result = await chat_service.load_history_for_session(db, sid)

    assert result == [{"role": "user", "content": "hi"}]
    assert called["db"] is db
    assert called["sid"] == sid


async def test_append_session_message_is_public(monkeypatch):
    """append_session_message 应委托到 _append_message 并透传参数。"""
    sentinel = object()
    captured = {}

    async def fake_append(db, sid, *, role, content, tool_calls=None):
        captured.update(role=role, content=content, tool_calls=tool_calls)
        return sentinel

    monkeypatch.setattr(chat_service, "_append_message", fake_append)

    db = MagicMock()
    sid = uuid.uuid4()
    tc = [{"id": "1", "name": "x", "args": {}}]
    ret = await chat_service.append_session_message(
        db, sid, role="assistant", content="hello", tool_calls=tc
    )

    assert ret is sentinel
    assert captured["role"] == "assistant"
    assert captured["content"] == "hello"
    assert captured["tool_calls"] == tc


async def test_maybe_trigger_session_title_task_is_public(monkeypatch):
    """maybe_trigger_session_title_task 应委托到 _maybe_trigger_title_task。"""
    called = {}

    async def fake_trigger(db, sid):
        called["db"] = db
        called["sid"] = sid

    monkeypatch.setattr(chat_service, "_maybe_trigger_title_task", fake_trigger)

    db = MagicMock()
    sid = uuid.uuid4()
    await chat_service.maybe_trigger_session_title_task(db, sid)

    assert called["db"] is db
    assert called["sid"] == sid
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/test_v2_chat_service_wrappers.py -v`
Expected: FAIL，`AttributeError: module 'app.services.chat_service' has no attribute 'load_history_for_session'`

- [ ] **Step 3: 在 chat_service.py 末尾追加公开接口**

在 `app/services/chat_service.py` 文件末尾（`_maybe_trigger_title_task` 函数之后）追加：

```python
# ──────────────── 公开会话历史接口（供 V2 query / chat 复用） ────────────────


async def load_history_for_session(
    db: AsyncSession, session_id: uuid.UUID
) -> list[dict]:
    """加载会话历史窗口（SES-09），供本轮推理使用。

    包装 _load_history：system 全保留，非 system 取最近
    CONTEXT_WINDOW_MESSAGES 条。返回 OpenAI dict 格式。
    """
    return await _load_history(db, session_id)


async def append_session_message(
    db: AsyncSession,
    session_id: uuid.UUID,
    *,
    role: str,
    content: str | None,
    tool_calls: list | None = None,
) -> ChatMessage:
    """写一条会话消息 + 维护 message_count / updated_at。

    包装 _append_message：写消息后单独 commit，避免后续异常丢消息。
    """
    return await _append_message(
        db, session_id, role=role, content=content, tool_calls=tool_calls
    )


async def maybe_trigger_session_title_task(
    db: AsyncSession, session_id: uuid.UUID
) -> None:
    """首轮 AI 回复后判断是否触发标题生成任务（SES-07）。

    包装 _maybe_trigger_title_task：条件不满足时静默跳过，
    Celery 不可达仅 warning 不抛错。
    """
    await _maybe_trigger_title_task(db, session_id)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/test_v2_chat_service_wrappers.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add app/services/chat_service.py tests/test_v2_chat_service_wrappers.py
git commit -m "feat(chat_service): 暴露公开会话历史接口供 V2 复用"
```

---

## Task 2: 迁移 schema 到 app/schemas/v2/

把 5 个 schema 文件迁到 `app/schemas/v2/`，内容基本照搬，仅更新模块 docstring 中的路径引用（`/api/v1/...` → `/api/v2/...`）。

**Files:**
- Create: `app/schemas/v2/session.py`
- Create: `app/schemas/v2/message.py`
- Create: `app/schemas/v2/knowledge_base.py`
- Create: `app/schemas/v2/kb_file.py`
- Create: `app/schemas/v2/chat.py`

- [ ] **Step 1: 创建 v2/session.py**

把 `app/schemas/session.py` 全文复制到 `app/schemas/v2/session.py`，做两处修改：
1. 模块 docstring 里 `POST /api/v1/sessions` → `POST /api/v2/sessions`，`PATCH /api/v1/sessions/{sid}` → `PATCH /api/v2/sessions/{sid}`。
2. 删除文件末尾的「向后兼容别名」段（`CreateSessionResponse = SessionDetail` 与 `SessionInfo` 类）—— V1 删除后不再需要兼容旧导出。

保留 `SessionCreateRequest` / `SessionUpdateRequest` / `SessionDetail` / `SessionListItem` / `SessionListResponse` 全部字段与 `from_orm_session` 方法不变。

- [ ] **Step 2: 创建 v2/message.py**

把 `app/schemas/message.py` 全文复制到 `app/schemas/v2/message.py`，内容不变（`MessageRole` / `MessageItem` / `MessageListResponse`）。docstring 中 `SES-06` 引用保持。

- [ ] **Step 3: 创建 v2/knowledge_base.py**

把 `app/schemas/knowledge_base.py` 全文复制到 `app/schemas/v2/knowledge_base.py`，修改：
1. docstring 中 `POST /api/v1/knowledge-bases` → `POST /api/v2/knowledge-bases`，`PATCH /api/v1/knowledge-bases/{kb_id}` → `PATCH /api/v2/knowledge-bases/{kb_id}`。
2. `KnowledgeBaseCreateRequest` / `KnowledgeBaseUpdateRequest` 的 docstring 同上改路径。

字段、validator、`from_orm_kb` 方法不变。保留 `DEFAULT_EMBEDDING_DIM` 等常量与 `KB_STATUS_CHOICES` 导入。

- [ ] **Step 4: 创建 v2/kb_file.py**

把 `app/schemas/kb_file.py` 全文复制到 `app/schemas/v2/kb_file.py`，内容不变（`FileStatus` / `FileListItem` / `FileDetail` / `FileListResponse` / `is_valid_status`）。

- [ ] **Step 5: 创建 v2/chat.py**

把 `app/schemas/chat.py` 全文复制到 `app/schemas/v2/chat.py`，修改：
1. `ChatRequest` docstring `POST /api/v1/chat/stream` → `POST /api/v2/sessions/{session_id}/chat`。

字段不变。

- [ ] **Step 6: 验证新 schema 可导入**

Run: `python -c "from app.schemas.v2 import session, message, knowledge_base, kb_file, chat; print('ok')"`
Expected: 输出 `ok`，无 ImportError

- [ ] **Step 7: 提交**

```bash
git add app/schemas/v2/
git commit -m "feat(schemas): 迁移 session/message/kb/kb_file/chat schema 到 v2/"
```

---

## Task 3: V2 会话端点（含 chat SSE）

**Files:**
- Create: `app/api/v2/endpoints/sessions.py`
- Test: `tests/test_v2_sessions_endpoints.py`

迁移自 `app/api/v1/endpoints/sessions.py` + `app/api/v1/endpoints/chat.py`，去掉 `ApiResponse` 包装，路径前缀改 `/sessions`，chat 改 `/sessions/{session_id}/chat`。

- [ ] **Step 1: 写失败测试**

创建 `tests/test_v2_sessions_endpoints.py`：

```python
"""V2 会话端点测试：成功响应直返业务对象（不包 ApiResponse）。"""

import uuid

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
async def test_create_session_returns_201_with_session_detail(client):
    """POST /api/v2/sessions 成功 → 201 + 直接返回 SessionDetail（无 code/message 包装）。"""
    resp = await client.post("/api/v2/sessions", json={"title": "V2测试"})
    assert resp.status_code == 201
    data = resp.json()
    # 直返业务对象：顶层就是 SessionDetail 字段，没有 code/message/data
    assert "id" in data
    assert data["title"] == "V2测试"
    assert "code" not in data
    assert "data" not in data


@pytest.mark.asyncio
async def test_get_session_detail(client):
    r = await client.post("/api/v2/sessions", json={"title": "详情"})
    sid = r.json()["id"]
    resp = await client.get(f"/api/v2/sessions/{sid}")
    assert resp.status_code == 200
    assert resp.json()["id"] == sid


@pytest.mark.asyncio
async def test_get_session_not_found(client):
    resp = await client.get(f"/api/v2/sessions/{uuid.uuid4()}")
    assert resp.status_code == 404
    body = resp.json()
    # 错误信封统一 {code, message, data}
    assert body["code"] == 40400
    assert body["data"] is None


@pytest.mark.asyncio
async def test_list_sessions(client):
    await client.post("/api/v2/sessions", json={"title": "a"})
    resp = await client.get("/api/v2/sessions?page=1&page_size=10")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data
    assert "total" in data
    assert "code" not in data


@pytest.mark.asyncio
async def test_delete_session(client):
    r = await client.post("/api/v2/sessions", json={"title": "删"})
    sid = r.json()["id"]
    resp = await client.delete(f"/api/v2/sessions/{sid}")
    assert resp.status_code == 200
    assert resp.json() is None or resp.json() == {}
```

> 注：上述测试依赖真实 PG（会话写库）。若 CI 无 PG，标记 `@pytest.mark.integration` 并在 conftest 跳过；本计划假定本地有 PG（与现有 `test_sessions_v1_5_integration.py` 同条件）。运行前确认 `.env` 配好 PG。

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/test_v2_sessions_endpoints.py -v`
Expected: FAIL，路由不存在（404 / 路由未注册）

- [ ] **Step 3: 创建 app/api/v2/endpoints/sessions.py**

```python
"""V2 会话端点（SES-01~08 + 流式对话 chat）。

成功响应直接返回业务对象，不包 ApiResponse；错误走 BusinessError 统一翻译。
"""

import logging
import uuid
from http import HTTPStatus

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.api import error_codes
from app.api.deps import DBSessionDep
from app.api.exceptions import BusinessError
from app.schemas.v2.chat import ChatRequest
from app.schemas.v2.knowledge_base import KnowledgeBase  # noqa: F401（占位，实际用下方）
from app.schemas.v2.message import MessageItem, MessageListResponse
from app.schemas.v2.session import (
    SessionCreateRequest,
    SessionDetail,
    SessionListItem,
    SessionListResponse,
    SessionUpdateRequest,
)
from app.services import chat_service, session_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/sessions", tags=["V2 会话管理"])


# ──────────────── SES-01 创建 ────────────────


@router.post(
    "",
    response_model=SessionDetail,
    status_code=HTTPStatus.CREATED,
)
async def create_session(
    db: DBSessionDep,
    body: SessionCreateRequest | None = None,
) -> SessionDetail:
    """创建一个新的对话会话（SES-01）。"""
    title = body.title if body else None
    session = await session_service.create_session(db, title=title)
    logger.info("会话已创建: id=%s title=%r", session.id, session.title)
    return SessionDetail.from_orm_session(session)


# ──────────────── SES-02 列表 ────────────────


@router.get("", response_model=SessionListResponse)
async def list_sessions(
    db: DBSessionDep,
    page: int = Query(1, ge=1, description="页码（从 1 起）"),
    page_size: int = Query(20, ge=1, le=100, description="每页条数（1~100）"),
) -> SessionListResponse:
    """分页查询会话列表（SES-02），按 updated_at 倒序。"""
    items, total = await session_service.list_sessions(db, page=page, page_size=page_size)
    return SessionListResponse(
        items=[SessionListItem.from_orm_session(s) for s in items],
        page=page,
        page_size=page_size,
        total=total,
    )


# ──────────────── SES-03 详情 ────────────────


@router.get("/{session_id}", response_model=SessionDetail)
async def get_session_detail(
    session_id: uuid.UUID, db: DBSessionDep
) -> SessionDetail:
    """查询会话详情（SES-03）。不存在返回 404。"""
    session = await session_service.get_session_or_raise(db, session_id)
    return SessionDetail.from_orm_session(session)


# ──────────────── SES-04 改标题 ────────────────


@router.patch("/{session_id}", response_model=SessionDetail)
async def update_session(
    session_id: uuid.UUID,
    body: SessionUpdateRequest,
    db: DBSessionDep,
) -> SessionDetail:
    """更新会话标题（SES-04）。"""
    session = await session_service.update_session_title(
        db, session_id, title=body.title
    )
    return SessionDetail.from_orm_session(session)


# ──────────────── SES-05 删除 ────────────────


@router.delete("/{session_id}", response_model=None)
async def delete_session(
    session_id: uuid.UUID, db: DBSessionDep
) -> None:
    """物理删除会话及其全部消息（SES-05）。"""
    await session_service.delete_session(db, session_id)
    logger.info("会话已删除: id=%s", session_id)
    return None


# ──────────────── SES-06 历史消息（游标翻页） ────────────────


@router.get("/{session_id}/messages", response_model=MessageListResponse)
async def list_session_messages(
    session_id: uuid.UUID,
    db: DBSessionDep,
    limit: int = Query(20, ge=1, le=100, description="每页条数（1~100）"),
    before: uuid.UUID | None = Query(
        None, description="游标：返回该消息 ID 之前（更早）的消息"
    ),
) -> MessageListResponse:
    """分页返回历史消息（SES-06），按 created_at 正序。"""
    items, has_more, next_before = await session_service.list_session_messages(
        db, session_id, limit=limit, before=before
    )
    return MessageListResponse(
        items=[MessageItem.model_validate(m) for m in items],
        has_more=has_more,
        next_before=next_before,
    )


# ──────────────── SES-08 摘要生成（主动触发） ────────────────


class SummarizeResponse(BaseModel):
    """摘要触发响应：返回 Celery task_id 供前端轮询（SES-08）。"""

    task_id: str = Field(..., description="Celery 任务 ID")


@router.post(
    "/{session_id}/summarize",
    response_model=SummarizeResponse,
    status_code=HTTPStatus.ACCEPTED,
)
async def trigger_session_summary(
    session_id: uuid.UUID, db: DBSessionDep
) -> SummarizeResponse:
    """主动触发会话摘要生成（SES-08 / TASK-05）。"""
    await session_service.get_session_or_raise(db, session_id)

    try:
        from app.tasks.session_task import generate_session_summary_task
    except Exception as e:  # noqa: BLE001
        logger.error("SES-08 Celery 模块加载失败: %s", e)
        raise BusinessError(
            error_codes.CELERY_UNAVAILABLE, f"异步任务队列不可用: {e}"
        ) from e

    try:
        async_result = generate_session_summary_task.delay(str(session_id))
    except Exception as e:  # noqa: BLE001
        logger.error("SES-08 触发摘要任务失败 session=%s: %s", session_id, e)
        raise BusinessError(
            error_codes.CELERY_UNAVAILABLE, f"触发摘要任务失败: {e}"
        ) from e

    return SummarizeResponse(task_id=async_result.id)


# ──────────────── 流式对话（SSE） ────────────────


@router.post("/{session_id}/chat")
async def chat_stream(
    session_id: uuid.UUID,
    body: ChatRequest,
    db: DBSessionDep,
) -> EventSourceResponse:
    """基于 SSE 的流式对话（ReAct Agent）。

    请求体（ChatRequest）：
        - content: 用户输入
        - kb_ids: 可选知识库列表

    返回 SSE 事件流；session 不存在 → 404。
    """
    # 路径 session_id 与 body.session_id 必须一致；以路径为准
    if body.session_id != session_id:
        raise BusinessError(
            error_codes.PARAM_INVALID,
            "body.session_id 与路径 session_id 不一致",
        )

    session = await session_service.get_session(db, session_id)
    if session is None:
        raise BusinessError(error_codes.NOT_FOUND, f"会话 {session_id} 不存在")

    logger.info(
        "对话流开始 session=%s content=%.32s... kb_ids=%s",
        session_id, body.content, body.kb_ids,
    )

    async def event_generator():
        async for sse_event in chat_service.stream_chat(
            db, session_id, body.content, kb_ids=body.kb_ids
        ):
            yield {
                "event": sse_event.event,
                "data": sse_event.model_dump_json(by_alias=True),
            }

    return EventSourceResponse(event_generator())
```

> 修正：上方 import 中 `from app.schemas.v2.knowledge_base import KnowledgeBase` 这行是错误的占位，**实际创建文件时删除该行**（会话端点不需要 KB schema）。最终 import 段只保留 `ChatRequest` / `MessageItem` / `MessageListResponse` / session schema。

- [ ] **Step 4: 注册路由到 v2/router.py**

修改 `app/api/v2/router.py`：

```python
"""V2 API 路由聚合。所有 /api/v2/ 下的端点集中注册于此。"""

from fastapi import APIRouter

from app.api.v2.endpoints import (
    analytics,
    evaluations,
    generate,
    kb_files,
    knowledge_bases,
    query,
    rerank,
    retrieve,
    sessions,
    traces,
)

router = APIRouter(prefix="/api/v2")

router.include_router(sessions.router)
router.include_router(traces.router)
router.include_router(query.router)
router.include_router(analytics.router)
router.include_router(evaluations.create_router)
router.include_router(evaluations.router)
router.include_router(retrieve.router)
router.include_router(generate.router)
router.include_router(rerank.router)
router.include_router(knowledge_bases.router)
router.include_router(kb_files.router)
```

> 注意：`kb_files` 与 `knowledge_bases` 路由在 Task 4/5 才创建。本步先注释掉这两行 import 与 include，等 Task 4/5 完成后再启用。当前步只启用 `sessions`。

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest tests/test_v2_sessions_endpoints.py -v`
Expected: PASS（5 passed）

- [ ] **Step 6: 提交**

```bash
git add app/api/v2/endpoints/sessions.py app/api/v2/router.py tests/test_v2_sessions_endpoints.py
git commit -m "feat(api/v2): 新增会话端点（CRUD+messages+summarize+chat SSE），直返业务对象"
```

---

## Task 4: V2 知识库端点

**Files:**
- Create: `app/api/v2/endpoints/knowledge_bases.py`
- Test: `tests/test_v2_kb_endpoints.py`

迁移自 `app/api/v1/endpoints/knowledge_bases.py`，去 `ApiResponse` 包装。

- [ ] **Step 1: 写失败测试**

创建 `tests/test_v2_kb_endpoints.py`：

```python
"""V2 知识库端点测试：成功直返业务对象。"""

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
async def test_create_kb_returns_201_direct(client):
    resp = await client.post("/api/v2/knowledge-bases", json={"name": "V2KB"})
    assert resp.status_code == 201
    data = resp.json()
    assert data["name"] == "V2KB"
    assert "code" not in data


@pytest.mark.asyncio
async def test_list_kb_direct(client):
    await client.post("/api/v2/knowledge-bases", json={"name": "L1"})
    resp = await client.get("/api/v2/knowledge-bases")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data and "total" in data
    assert "code" not in data


@pytest.mark.asyncio
async def test_kb_not_found(client):
    import uuid
    resp = await client.get(f"/api/v2/knowledge-bases/{uuid.uuid4()}")
    assert resp.status_code == 404
    assert resp.json()["code"] == 40400
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/test_v2_kb_endpoints.py -v`
Expected: FAIL（路由不存在）

- [ ] **Step 3: 创建 app/api/v2/endpoints/knowledge_bases.py**

把 `app/api/v1/endpoints/knowledge_bases.py` 全文复制，做如下修改：
1. import 段：`from app.schemas.knowledge_base import (...)` → `from app.schemas.v2.knowledge_base import (...)`
2. `from app.schemas.response import ApiResponse` → 删除
3. 所有端点 `response_model=ApiResponse[XXX]` → `response_model=XXX`（去掉 ApiResponse 包装）
4. 返回值 `return ApiResponse[XXX].success(...)` → `return XXX`（直接返回业务对象）
5. `router = APIRouter(prefix="/knowledge-bases", tags=["知识库管理"])` → `tags=["V2 知识库管理"]`
6. docstring 中 `/api/v1/` → `/api/v2/`

具体改后的 5 个端点签名与返回：

```python
"""V2 知识库管理端点（KB-01~05）。成功直返业务对象。"""

import logging
import uuid
from http import HTTPStatus

from fastapi import APIRouter, Query

from app.api.deps import DBSessionDep
from app.schemas.v2.knowledge_base import (
    KnowledgeBaseCreateRequest,
    KnowledgeBaseDetail,
    KnowledgeBaseListItem,
    KnowledgeBaseListResponse,
    KnowledgeBaseUpdateRequest,
)
from app.services import kb_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/knowledge-bases", tags=["V2 知识库管理"])


@router.post("", response_model=KnowledgeBaseDetail, status_code=HTTPStatus.CREATED)
async def create_knowledge_base(
    body: KnowledgeBaseCreateRequest, db: DBSessionDep
) -> KnowledgeBaseDetail:
    kb = await kb_service.create_kb(
        db, name=body.name, description=body.description,
        embedding_dim=body.embedding_dim, chunk_size=body.chunk_size,
        chunk_overlap=body.chunk_overlap,
    )
    return KnowledgeBaseDetail.from_orm_kb(kb, entity_count=0)


@router.get("", response_model=KnowledgeBaseListResponse)
async def list_knowledge_bases(
    db: DBSessionDep,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
) -> KnowledgeBaseListResponse:
    items, total = await kb_service.list_kbs(db, page=page, page_size=page_size)
    return KnowledgeBaseListResponse(
        items=[KnowledgeBaseListItem.from_orm_kb(kb) for kb in items],
        page=page, page_size=page_size, total=total,
    )


@router.get("/{kb_id}", response_model=KnowledgeBaseDetail)
async def get_knowledge_base_detail(
    kb_id: uuid.UUID, db: DBSessionDep
) -> KnowledgeBaseDetail:
    kb = await kb_service.get_kb_or_raise(db, kb_id)
    entity_count = await kb_service.count_entities_for_kb(kb_id)
    return KnowledgeBaseDetail.from_orm_kb(kb, entity_count=entity_count)


@router.patch("/{kb_id}", response_model=KnowledgeBaseDetail)
async def update_knowledge_base(
    kb_id: uuid.UUID, body: KnowledgeBaseUpdateRequest, db: DBSessionDep
) -> KnowledgeBaseDetail:
    description_was_set = "description" in body.model_fields_set
    retrieval_config_was_set = "retrieval_config" in body.model_fields_set
    kb = await kb_service.update_kb(
        db, kb_id, name=body.name, description=body.description,
        description_was_set=description_was_set,
        retrieval_config=body.retrieval_config,
        retrieval_config_was_set=retrieval_config_was_set,
    )
    return KnowledgeBaseDetail.from_orm_kb(kb, entity_count=0)


@router.delete("/{kb_id}", response_model=None)
async def delete_knowledge_base(kb_id: uuid.UUID, db: DBSessionDep) -> None:
    await kb_service.delete_kb(db, kb_id)
    return None
```

- [ ] **Step 4: 启用 router.py 中 knowledge_bases 注册**

在 `app/api/v2/router.py` 取消 `knowledge_bases` 的 import 与 `router.include_router(knowledge_bases.router)` 注释。

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest tests/test_v2_kb_endpoints.py -v`
Expected: PASS（3 passed）

- [ ] **Step 6: 提交**

```bash
git add app/api/v2/endpoints/knowledge_bases.py app/api/v2/router.py tests/test_v2_kb_endpoints.py
git commit -m "feat(api/v2): 新增知识库端点，直返业务对象"
```

---

## Task 5: V2 知识库文件端点

**Files:**
- Create: `app/api/v2/endpoints/kb_files.py`
- Test: `tests/test_v2_kb_file_endpoints.py`

迁移自 `app/api/v1/endpoints/kb_files.py`，去 `ApiResponse` 包装。

- [ ] **Step 1: 写失败测试**

创建 `tests/test_v2_kb_file_endpoints.py`：

```python
"""V2 知识库文件端点测试：成功直返业务对象。"""

import io
import uuid

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
async def test_upload_file_returns_201_direct(client):
    # 先建 KB
    kb = await client.post("/api/v2/knowledge-bases", json={"name": "文件KB"})
    kb_id = kb.json()["id"]
    resp = await client.post(
        f"/api/v2/knowledge-bases/{kb_id}/files",
        files={"file": ("t.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["filename"] == "t.txt"
    assert "code" not in data


@pytest.mark.asyncio
async def test_list_files_direct(client):
    kb = await client.post("/api/v2/knowledge-bases", json={"name": "列表KB"})
    kb_id = kb.json()["id"]
    resp = await client.get(f"/api/v2/knowledge-bases/{kb_id}/files")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data and "total" in data
    assert "code" not in data


@pytest.mark.asyncio
async def test_file_not_found(client):
    kb = await client.post("/api/v2/knowledge-bases", json={"name": "NF"})
    kb_id = kb.json()["id"]
    resp = await client.get(
        f"/api/v2/knowledge-bases/{kb_id}/files/{uuid.uuid4()}"
    )
    assert resp.status_code == 404
    assert resp.json()["code"] == 40400
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/test_v2_kb_file_endpoints.py -v`
Expected: FAIL（路由不存在）

- [ ] **Step 3: 创建 app/api/v2/endpoints/kb_files.py**

把 `app/api/v1/endpoints/kb_files.py` 全文复制，修改：
1. import：`from app.schemas.kb_file import (...)` → `from app.schemas.v2.kb_file import (...)`；删除 `from app.schemas.response import ApiResponse`
2. `response_model=ApiResponse[XXX]` → `response_model=XXX`
3. 返回 `ApiResponse[XXX].success(_to_xxx(...))` → `return _to_xxx(...)`
4. `tags=["知识库文件"]` → `tags=["V2 知识库文件"]`
5. docstring `/api/v1/` → `/api/v2/`

改后的端点签名（`_to_file_detail` / `_to_file_list_item` 辅助函数保留不变）：

```python
"""V2 KB 文件管理端点（FILE-01~05）。成功直返业务对象。"""

import logging
import uuid
from http import HTTPStatus

from fastapi import APIRouter, File, Query, UploadFile

from app.api.deps import DBSessionDep
from app.schemas.v2.kb_file import (
    FileDetail,
    FileListItem,
    FileListResponse,
)
from app.services import kb_file_service

logger = logging.getLogger(__name__)


def _to_file_detail(kb_file) -> FileDetail:
    item = FileDetail.model_validate(kb_file)
    item.degraded, item.degraded_reasons = kb_file_service.compute_file_degraded(
        getattr(kb_file, "doc_metadata", None)
    )
    return item


def _to_file_list_item(kb_file) -> FileListItem:
    item = FileListItem.model_validate(kb_file)
    item.degraded, item.degraded_reasons = kb_file_service.compute_file_degraded(
        getattr(kb_file, "doc_metadata", None)
    )
    return item


router = APIRouter(prefix="/knowledge-bases/{kb_id}/files", tags=["V2 知识库文件"])


@router.post("", response_model=FileDetail, status_code=HTTPStatus.CREATED)
async def upload_kb_file(
    kb_id: uuid.UUID,
    db: DBSessionDep,
    file: UploadFile = File(..., description="上传的文件"),
) -> FileDetail:
    kb_file = await kb_file_service.upload_file(
        db, kb_id, src_stream=file.file,
        filename=file.filename or "unnamed", declared_mime=file.content_type,
    )
    return _to_file_detail(kb_file)


@router.get("", response_model=FileListResponse)
async def list_files(
    kb_id: uuid.UUID,
    db: DBSessionDep,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
) -> FileListResponse:
    items, total = await kb_file_service.list_kb_files(
        db, kb_id, page=page, page_size=page_size
    )
    return FileListResponse(
        items=[_to_file_list_item(f) for f in items],
        page=page, page_size=page_size, total=total,
    )


@router.get("/{file_id}", response_model=FileDetail)
async def get_file_detail(
    kb_id: uuid.UUID, file_id: uuid.UUID, db: DBSessionDep
) -> FileDetail:
    kb_file = await kb_file_service.get_file_or_raise(db, kb_id, file_id)
    return _to_file_detail(kb_file)


@router.delete("/{file_id}", response_model=None)
async def delete_file(
    kb_id: uuid.UUID, file_id: uuid.UUID, db: DBSessionDep
) -> None:
    await kb_file_service.delete_file(db, kb_id, file_id)
    return None


@router.post("/{file_id}/reindex", response_model=FileDetail)
async def reindex_file(
    kb_id: uuid.UUID, file_id: uuid.UUID, db: DBSessionDep
) -> FileDetail:
    kb_file = await kb_file_service.reindex_file(db, kb_id, file_id)
    return _to_file_detail(kb_file)
```

- [ ] **Step 4: 启用 router.py 中 kb_files 注册**

取消 `app/api/v2/router.py` 中 `kb_files` 的 import 与 include 注释。

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest tests/test_v2_kb_file_endpoints.py -v`
Expected: PASS（3 passed）

- [ ] **Step 6: 提交**

```bash
git add app/api/v2/endpoints/kb_files.py app/api/v2/router.py tests/test_v2_kb_file_endpoints.py
git commit -m "feat(api/v2): 新增知识库文件端点，直返业务对象"
```

---

## Task 6: V2 query 会话消息持久化

**Files:**
- Modify: `app/api/v2/endpoints/query.py`
- Test: `tests/test_v2_query_persistence.py`

让 `/api/v2/query` 传 `session_id` 时写 user/assistant 消息、加载历史、触发标题。

- [ ] **Step 1: 写失败测试**

创建 `tests/test_v2_query_persistence.py`：

```python
"""V2 /api/v2/query 会话持久化测试。

mock hybrid_search + litellm，验：
- session_id 存在 → 写 user + assistant 消息
- session_id 不存在 → 404
- session_id 为 null → 不写消息
"""

import uuid
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _mock_hybrid_results():
    """返回 2 条 mock 检索结果。"""
    from app.rag.hybrid_retriever import HybridSearchResult
    return [
        HybridSearchResult(
            chunk_id=1, content="北京降水 312mm", document_id="doc1",
            score=0.9, entity_tags=[], heading_path=[], block_type="text",
            page_number=1, metadata={"filename": "a.pdf"},
            source_collection="kb_x",
        ),
    ]


@pytest.mark.asyncio
async def test_query_with_session_id_writes_messages(client):
    # 建会话
    sid = (await client.post("/api/v2/sessions", json={})).json()["id"]

    async def fake_acompletion(**kwargs):
        class M:
            class message:
                content = "北京 7 月降水 312mm [1]"
            choices = [type("c", (), {"message": message})()]
        return M()

    with patch("app.api.v2.endpoints.query.hybrid_search",
               new=AsyncMock(return_value=_mock_hybrid_results())), \
         patch("litellm.acompletion", new=AsyncMock(side_effect=fake_acompletion)), \
         patch("app.rag.query_ner.extract_query_entities",
               new=AsyncMock(return_value=[])), \
         patch("app.api.v2.endpoints.query.rewrite_query",
               new=AsyncMock(return_value=type("R", (), {
                   "rewritten_text": None, "sub_queries": []
               })())):
        resp = await client.post("/api/v2/query", json={
            "query": "北京7月降水", "session_id": sid,
        })

    assert resp.status_code == 200
    # 验证消息已写入
    msgs = (await client.get(f"/api/v2/sessions/{sid}/messages")).json()
    roles = [m["role"] for m in msgs["items"]]
    assert "user" in roles
    assert "assistant" in roles


@pytest.mark.asyncio
async def test_query_with_unknown_session_returns_404(client):
    resp = await client.post("/api/v2/query", json={
        "query": "x", "session_id": str(uuid.uuid4()),
    })
    assert resp.status_code == 404
    assert resp.json()["code"] == 40400


@pytest.mark.asyncio
async def test_query_without_session_id_no_persistence(client):
    """session_id 为 null → 不写消息（无法验证无副作用，至少确保不报错）。"""
    with patch("app.api.v2.endpoints.query.hybrid_search",
               new=AsyncMock(return_value=_mock_hybrid_results())), \
         patch("litellm.acompletion", new=AsyncMock(return_value=type("M", (), {
             "choices": [type("c", (), {"message": type("msg", (), {"content": "ans"})()})()]
         })())), \
         patch("app.rag.query_ner.extract_query_entities",
               new=AsyncMock(return_value=[])), \
         patch("app.api.v2.endpoints.query.rewrite_query",
               new=AsyncMock(return_value=type("R", (), {
                   "rewritten_text": None, "sub_queries": []
               })())):
        resp = await client.post("/api/v2/query", json={"query": "x"})
    assert resp.status_code == 200
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/test_v2_query_persistence.py -v`
Expected: FAIL（query 不写消息 / 未知 session 不返 404）

- [ ] **Step 3: 修改 query.py 入口增加会话校验与持久化**

在 `app/api/v2/endpoints/query.py` 顶部 import 段追加：

```python
from app.services import chat_service, session_service
from app.models.message import ChatMessage  # noqa: F401（类型提示用）
```

修改 `v2_query` 函数：在 `kb_ids_token = set_current_kb_ids(body.kb_ids)` **之前**，`kb_obj` 加载**之后**，加入会话校验：

```python
    # ── Step 0b: 校验会话存在（session_id 非空时）──
    # 不存在 → 404，在写任何消息之前抛出，无副作用
    if body.session_id is not None:
        await session_service.get_session_or_raise(db, body.session_id)
```

> 该校验放在 `resolve_options` 之后、`set_current_kb_ids` 之前。

- [ ] **Step 4: 修改 _v2_query_inner 加载历史 + 写 user 消息**

在 `_v2_query_inner` 函数内，`async with Tracer(...)` **之前**（即进入 tracer 上下文前），加入：

```python
    # ── 会话历史加载 + 写本轮 user 消息（session_id 非空时）──
    history_msgs: list[dict] = []
    if body.session_id is not None:
        history_msgs = await chat_service.load_history_for_session(db, body.session_id)
        await chat_service.append_session_message(
            db, body.session_id, role="user", content=body.query
        )
```

- [ ] **Step 5: 修改 generate_answer 透传历史**

把 `generate_answer` 函数签名增加 `history` 参数，并把历史插入 messages：

```python
async def generate_answer(
    *,
    query: str,
    context: str,
    session_id: uuid.UUID | None,
    db: AsyncSession,
    history: list[dict] | None = None,
) -> str:
    """调用 LLM 生成答案（query 主链路 + 评估管道共用）。

    使用 LiteLLM acompletion，注入 citation 规则的 system prompt。
    超时保护：litellm_timeout + asyncio.wait_for 双重兜底。
    history：会话历史窗口（OpenAI dict 格式），插入 system 与当前 query 之间。
    """
    import litellm

    settings = get_settings()

    system_prompt = (
        "你是一个气象空间智能助手。请基于以下检索结果回答用户问题。\n\n"
        f"{build_citation_system_prompt()}\n\n"
        f"检索结果：\n{context}"
    )

    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    # 历史窗口（不含 system，load_history_for_session 返回的 history 已含 system，
    # 这里跳过历史中的 system 避免重复 system prompt）
    if history:
        for m in history:
            if m.get("role") == "system":
                continue
            messages.append({"role": m["role"], "content": m.get("content") or ""})
    messages.append({"role": "user", "content": query})

    # ...（后续 litellm 调用逻辑不变）
```

> 注意：`load_history_for_session` 返回的 history 含 system 消息（见 chat_service._load_history），这里跳过历史的 system，仅取 user/assistant/tool。后续 litellm 调用代码（hard_timeout / wait_for / 异常处理）保持原样不变。

- [ ] **Step 6: 在 _v2_query_inner 调用 generate_answer 时传 history**

找到 Step 6 LLM 生成处：

```python
            answer = await generate_answer(
                query=body.query,
                context=context,
                session_id=body.session_id,
                db=db,
                history=history_msgs,
            )
```

- [ ] **Step 7: 在生成完成后写 assistant 消息 + 触发标题**

在 `_v2_query_inner` 的 Step 9（置信度评分）**之后**、写 analytics_snapshot **之前**（即 answer 已最终确定、faithfulness 已追加 warning 之后），加入：

```python
        # ── 写 assistant 消息 + 触发标题（session_id 非空时）──
        if body.session_id is not None:
            try:
                await chat_service.append_session_message(
                    db, body.session_id, role="assistant", content=answer
                )
                await chat_service.maybe_trigger_session_title_task(
                    db, body.session_id
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("V2 query 写 assistant 消息失败（已忽略）: %s", e)
```

- [ ] **Step 8: 处理整体超时分支的 assistant 写入**

在 `v2_query` 的 `except asyncio.TimeoutError` 分支内，构造兜底 `QueryResponse` 之前，加入（若 session_id 非空则写兜底 assistant）：

```python
    except asyncio.TimeoutError:
        total_latency_ms = int((time.perf_counter() - start_time) * 1000)
        logger.error(...)
        # 超时兜底：若带 session_id，写一条 assistant 超时文案
        if body.session_id is not None:
            try:
                timeout_answer = (
                    f"抱歉，查询处理超时（{settings.query_total_timeout_s:.0f}s），"
                    "请稍后重试或简化查询。"
                )
                await chat_service.append_session_message(
                    db, body.session_id, role="assistant", content=timeout_answer
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("超时分支写 assistant 消息失败: %s", e)
        return QueryResponse(...)
```

> 注意：超时时 user 消息可能已在 `_v2_query_inner` 写入（若超时发生在写 user 之后）。这是可接受的——user 已落库，assistant 写超时兜底，历史完整。

- [ ] **Step 9: 运行测试确认通过**

Run: `pytest tests/test_v2_query_persistence.py -v`
Expected: PASS（3 passed）

- [ ] **Step 10: 运行既有 V2 query 测试确保未回归**

Run: `pytest tests/test_v2_p1.py -v`
Expected: PASS（既有用例可能需要补 `session_id=None` 显式传，或 mock 调整；若有失败，修复 mock 路径）

- [ ] **Step 11: 提交**

```bash
git add app/api/v2/endpoints/query.py tests/test_v2_query_persistence.py
git commit -m "feat(api/v2): /query 传 session_id 时持久化会话消息并加载历史"
```

---

## Task 7: analytics 去 ApiResponse 包装

**Files:**
- Modify: `app/api/v2/endpoints/analytics.py`

- [ ] **Step 1: 修改 analytics 端点**

在 `app/api/v2/endpoints/analytics.py` 中：

1. 删除 `from app.schemas.response import ApiResponse`（若有）。
2. `@router.get("/analytics", response_model=ApiResponse[AnalyticsResponse])` → `@router.get("/analytics", response_model=AnalyticsResponse)`
3. 函数返回类型 `-> ApiResponse[AnalyticsResponse]` → `-> AnalyticsResponse`
4. `return ApiResponse[AnalyticsResponse].success(data)` → `return data`

- [ ] **Step 2: 运行 analytics 测试**

Run: `pytest tests/test_v2_t10.py -v -k "analytic or analytics or OBS"`
Expected: PASS；若有断言检查 `code` 字段，更新断言为直返对象

- [ ] **Step 3: 提交**

```bash
git add app/api/v2/endpoints/analytics.py
git commit -m "refactor(api/v2): analytics 去掉 ApiResponse 包装，直返业务对象"
```

---

## Task 8: 更新 chat_service 与其他模块的 schema import 路径

**Files:**
- Modify: `app/services/chat_service.py`
- Modify: `app/services/kb_file_service.py`（若有 schema 引用）
- Modify: tests: `test_v2_t7.py`、`test_v2_t8.py`、`test_kb06_chat_scope.py`、`test_kb_file_degraded.py`

- [ ] **Step 1: 更新 chat_service.py 的 chat schema import**

`app/services/chat_service.py:32`：
`from app.schemas.chat import (...)` → `from app.schemas.v2.chat import (...)`

- [ ] **Step 2: 排查 kb_file_service 的 schema 引用**

Run: `grep -rn "from app.schemas.\(session\|message\|knowledge_base\|kb_file\|chat\)" app/`
逐个把命中行的 import 路径改为 `app.schemas.v2.X`。
（预期命中：`app/services/chat_service.py` 已在 Step 1 处理；其余 service 不应直接引用这些 schema。）

- [ ] **Step 3: 更新测试 import**

- `tests/test_v2_t8.py`：`from app.schemas.knowledge_base import ...` → `from app.schemas.v2.knowledge_base import ...`（3 处）
- `tests/test_v2_t7.py`：`from app.schemas.kb_file import ...` → `from app.schemas.v2.kb_file import ...`（3 处）
- `tests/test_kb06_chat_scope.py`：`from app.schemas.chat import ChatRequest` → `from app.schemas.v2.chat import ChatRequest`（4 处）
- `tests/test_kb_file_degraded.py:7`：`from app.api.v1.endpoints.kb_files import _to_file_detail, _to_file_list_item` → `from app.api.v2.endpoints.kb_files import _to_file_detail, _to_file_list_item`

- [ ] **Step 4: 运行受影响测试**

Run: `pytest tests/test_v2_t7.py tests/test_v2_t8.py tests/test_kb06_chat_scope.py tests/test_kb_file_degraded.py -v`
Expected: PASS（可能需要调整 `test_kb_file_degraded.py` 中其他 V1 引用）

- [ ] **Step 5: 提交**

```bash
git add app/services/chat_service.py tests/
git commit -m "refactor: schema import 路径迁移到 app.schemas.v2"
```

---

## Task 9: 删除 V1 路由与旧 schema

**Files:**
- Delete: `app/api/v1/`（整目录）
- Delete: `app/schemas/session.py` / `message.py` / `knowledge_base.py` / `kb_file.py` / `chat.py`
- Modify: `app/main.py`

- [ ] **Step 1: 移除 main.py 的 V1 挂载**

`app/main.py:23` 删除 `from app.api.v1.router import router as v1_router`。
找到 `app.include_router(v1_router, ...)` 行删除（若 prefix 在 router 内则只删 include）。

- [ ] **Step 2: 删除 app/api/v1/ 整目录**

```bash
git rm -r app/api/v1/
```

- [ ] **Step 3: 删除旧 schema 文件**

```bash
git rm app/schemas/session.py app/schemas/message.py app/schemas/knowledge_base.py app/schemas/kb_file.py app/schemas/chat.py
```

- [ ] **Step 4: 全局排查残留引用**

Run: `grep -rn "app.api.v1\|from app.schemas.chat import\|from app.schemas.session import\|from app.schemas.message import\|from app.schemas.knowledge_base import\|from app.schemas.kb_file import" app/ scripts/ tests/`
Expected: 无命中（命中则逐个修复）

- [ ] **Step 5: 验证 app 可启动**

Run: `python -c "from app.main import app; print('routes:', len(app.routes))"`
Expected: 输出路由数，无 ImportError

- [ ] **Step 6: 提交**

```bash
git add -A
git commit -m "refactor: 删除 /api/v1 路由与旧 schema，收敛为唯一 /api/v2"
```

---

## Task 10: 清理 V1 专项测试与 smoke 脚本

**Files:**
- Delete: `tests/test_sessions_api.py`、`tests/test_sessions_v1_5_endpoints.py`、`tests/test_sessions_v1_5_integration.py`、`tests/test_chat_stream.py`、`tests/test_chat_service_v1_5.py`、`tests/test_chat_service_v1_5_integration.py`、`tests/test_kb_endpoints.py`、`tests/test_kb_file_endpoints.py`、`tests/test_kb_v1_5_integration.py`、`tests/test_s4_session_async.py`、`tests/test_v1_5_unified_response_e2e.py`
- Delete: `scripts/v1_5_smoke.py`、`scripts/v1_5_s3_smoke.py`

> chat_service 的 service 层测试（`test_chat_service_v1_5.py` 的 `_load_history` / `_append_message` 行为测试）有价值，但文件名带 v1_5 且部分依赖 V1 endpoint。决策：删除整个文件，service 行为由 Task 1 的 `test_v2_chat_service_wrappers.py` + 后续保留的集成测试覆盖。若想保留 `_load_history` 窗口截断测试，可在 Task 1 测试文件中补同等用例（本计划不强制）。

- [ ] **Step 1: 删除 V1 测试文件**

```bash
git rm tests/test_sessions_api.py \
       tests/test_sessions_v1_5_endpoints.py \
       tests/test_sessions_v1_5_integration.py \
       tests/test_chat_stream.py \
       tests/test_chat_service_v1_5.py \
       tests/test_chat_service_v1_5_integration.py \
       tests/test_kb_endpoints.py \
       tests/test_kb_file_endpoints.py \
       tests/test_kb_v1_5_integration.py \
       tests/test_s4_session_async.py \
       tests/test_v1_5_unified_response_e2e.py
```

- [ ] **Step 2: 删除 V1 smoke 脚本**

```bash
git rm scripts/v1_5_smoke.py scripts/v1_5_s3_smoke.py
```

- [ ] **Step 3: 排查测试目录残留 V1 引用**

Run: `grep -rn "/api/v1/" tests/ scripts/`
Expected: 无命中（命中则修复或删除对应文件）

- [ ] **Step 4: 提交**

```bash
git add -A
git commit -m "chore: 删除 V1 专项测试与 smoke 脚本"
```

---

## Task 11: 全量测试与回归

- [ ] **Step 1: 运行全量测试**

Run: `pytest -q`
Expected: 全绿。若有失败：
- mock 路径类失败 → 修 import（`app.api.v2.endpoints.X` 而非 `app.api.v1...`）
- 响应结构断言失败 → 改为直返对象断言（去掉 `data` 包裹层）
- 逐个修复直到全绿

- [ ] **Step 2: 验证 V1 路由确已不存在**

Run: `python -c "from app.main import app; paths=[r.path for r in app.routes]; print([p for p in paths if '/api/v1' in p])"`
Expected: 输出 `[]`（空列表）

- [ ] **Step 3: 提交（若有修复）**

```bash
git add -A
git commit -m "test: 修复迁移后测试回归"
```

---

## Task 12: 更新 v2_smoke 脚本

**Files:**
- Modify: `scripts/v2_smoke.py`

- [ ] **Step 1: 补一个带 session_id 的 query 持久化用例**

在 `scripts/v2_smoke.py` 中找一处 query 调用，新增一个用例：先 `POST /api/v2/sessions` 建 session，再 `POST /api/v2/query` 带 `session_id`，最后 `GET /api/v2/sessions/{id}/messages` 验证有 user + assistant 两条消息。具体实现参照脚本现有结构。

- [ ] **Step 2: 提交**

```bash
git add scripts/v2_smoke.py
git commit -m "chore(smoke): v2_smoke 补 query 会话持久化用例"
```

---

## Task 13: 更新文档

**Files:**
- Modify: `docs/api.md`
- Modify: `README.md`
- Modify: `CLAUDE.md`
- Modify: `AGENTS.md`

- [ ] **Step 1: 重写 docs/api.md**

- 移除所有 `/api/v1` 段落与会话/KB/文件的 V1 描述。
- 新增 `/api/v2/sessions*`、`/api/v2/knowledge-bases*`、`/api/v2/knowledge-bases/{kb_id}/files*`、`/api/v2/sessions/{id}/chat` 端点说明（参数、响应示例）。
- 更新 `/api/v2/query`：`session_id` 说明改为「关联会话；非空时本轮 user/assistant 消息会写入会话历史，刷新后可从 `/api/v2/sessions/{id}/messages` 恢复；不存在返回 404」。
- 顶部「V2 部分端点不包 ApiResponse」说明改为：**所有 V2 成功响应直接返回业务对象，错误统一 `{code,message,data}`**。
- `/api/v2/analytics` 响应示例去掉 `code/message/data` 包裹。

- [ ] **Step 2: 更新 README.md**

- API 章节移除 V1，V2 段补 sessions/KB/files/chat。
- 调用示例改为 V2。

- [ ] **Step 3: 更新 CLAUDE.md**

- §1 表格「会话与消息」路径改为 V2。
- §3 项目结构移除 `api/v1/`，`schemas/` 描述改为「按 v1/v2 分目录」→ 实际现在只有 v2/，更新描述。
- §7 API 速查：删除 V1 段，V2 补 sessions/KB/files/chat。

- [ ] **Step 4: 更新 AGENTS.md**

- 移除 V1 相关引用；测试分组说明移除 `v1_5_*`。

- [ ] **Step 5: 排查文档残留 V1 引用**

Run: `grep -rn "/api/v1" docs/ README.md CLAUDE.md AGENTS.md`
Expected: 无命中（命中则修复）

- [ ] **Step 6: 提交**

```bash
git add docs/api.md README.md CLAUDE.md AGENTS.md
git commit -m "docs: 文档收敛为纯 V2 API，更新 query 会话持久化说明"
```

---

## 验收清单

- [ ] `/api/v1` 全部路由不存在（Task 11 Step 2 验证）
- [ ] 所有 `/api/v2` 端点成功直返业务对象，错误统一 `{code,message,data:null}`
- [ ] `/api/v2/query` 传 `session_id` 写 user+assistant 消息，可从 `/api/v2/sessions/{id}/messages` 恢复；不存在返 404（Task 6 验证）
- [ ] `/api/v2/sessions/{id}/chat` 流式对话正常（Task 3 验证）
- [ ] `pytest -q` 全绿（Task 11 验证）
- [ ] 文档无 V1 残留（Task 13 Step 5 验证）
