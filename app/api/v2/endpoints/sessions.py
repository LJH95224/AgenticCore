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
from app.schemas.v2.chat import ChatRequest, ErrorEvent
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
        try:
            async for sse_event in chat_service.stream_chat(
                db,
                session_id,
                body.content,
                kb_ids=body.kb_ids,
                evaluation_fault=body.evaluation_fault,
            ):
                yield {
                    "event": sse_event.event,
                    "data": sse_event.model_dump_json(by_alias=True),
                }
        except Exception:  # noqa: BLE001
            # SSE 握手后无法再切换为 HTTP 错误，必须发送完整的脱敏终止事件。
            logger.exception("SSE Agent 执行失败 session=%s", session_id)
            error_event = ErrorEvent()
            yield {
                "event": error_event.event,
                "data": error_event.model_dump_json(by_alias=True),
            }

    return EventSourceResponse(event_generator())
