"""V2 知识库管理端点（KB-01~05）。成功直返业务对象，错误走 BusinessError。"""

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


# ──────────────── KB-01 创建 ────────────────


@router.post(
    "",
    response_model=KnowledgeBaseDetail,
    status_code=HTTPStatus.CREATED,
)
async def create_knowledge_base(
    body: KnowledgeBaseCreateRequest, db: DBSessionDep
) -> KnowledgeBaseDetail:
    """创建知识库（KB-01）。同步完成 PG 写入 + Milvus Collection 创建。"""
    kb = await kb_service.create_kb(
        db,
        name=body.name,
        description=body.description,
        embedding_dim=body.embedding_dim,
        chunk_size=body.chunk_size,
        chunk_overlap=body.chunk_overlap,
    )
    logger.info("知识库已创建: id=%s name=%r", kb.id, kb.name)
    return KnowledgeBaseDetail.from_orm_kb(kb, entity_count=0)


# ──────────────── KB-02 列表 ────────────────


@router.get("", response_model=KnowledgeBaseListResponse)
async def list_knowledge_bases(
    db: DBSessionDep,
    page: int = Query(1, ge=1, description="页码（从 1 起）"),
    page_size: int = Query(20, ge=1, le=100, description="每页条数（1~100）"),
) -> KnowledgeBaseListResponse:
    """分页查询知识库列表（KB-02），按 created_at 倒序。"""
    items, total = await kb_service.list_kbs(db, page=page, page_size=page_size)
    return KnowledgeBaseListResponse(
        items=[KnowledgeBaseListItem.from_orm_kb(kb) for kb in items],
        page=page,
        page_size=page_size,
        total=total,
    )


# ──────────────── KB-03 详情 ────────────────


@router.get("/{kb_id}", response_model=KnowledgeBaseDetail)
async def get_knowledge_base_detail(
    kb_id: uuid.UUID, db: DBSessionDep
) -> KnowledgeBaseDetail:
    """查询知识库详情（KB-03）。不存在返回 404。"""
    kb = await kb_service.get_kb_or_raise(db, kb_id)
    entity_count = await kb_service.count_entities_for_kb(kb_id)
    return KnowledgeBaseDetail.from_orm_kb(kb, entity_count=entity_count)


# ──────────────── KB-04 更新 ────────────────


@router.patch("/{kb_id}", response_model=KnowledgeBaseDetail)
async def update_knowledge_base(
    kb_id: uuid.UUID,
    body: KnowledgeBaseUpdateRequest,
    db: DBSessionDep,
) -> KnowledgeBaseDetail:
    """更新知识库 name / description / retrieval_config（KB-04 + HRE-06）。"""
    description_was_set = "description" in body.model_fields_set
    retrieval_config_was_set = "retrieval_config" in body.model_fields_set
    kb = await kb_service.update_kb(
        db,
        kb_id,
        name=body.name,
        description=body.description,
        description_was_set=description_was_set,
        retrieval_config=body.retrieval_config,
        retrieval_config_was_set=retrieval_config_was_set,
    )
    logger.info("知识库已更新: id=%s name=%r", kb.id, kb.name)
    return KnowledgeBaseDetail.from_orm_kb(kb, entity_count=0)


# ──────────────── KB-05 删除 ────────────────


@router.delete("/{kb_id}", response_model=None)
async def delete_knowledge_base(
    kb_id: uuid.UUID, db: DBSessionDep
) -> None:
    """完全清理知识库及其全部资源（KB-05）。不可撤销。"""
    await kb_service.delete_kb(db, kb_id)
    logger.info("知识库已删除: id=%s", kb_id)
    return None
