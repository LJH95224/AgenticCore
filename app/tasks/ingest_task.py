"""文件入库 Celery 任务（IDP-06 十一步管道重构）。

全面替换七步管道（A P2-12 已删除归档文件 ingest_task_v1.py）。

【架构约定】
- Celery @task 用同步 def；核心 async def _main；体内只调一次 asyncio.run
- 所有外部连接（PG / Milvus / Neo4j）由 task_resources() 在 _main 入口现建、退出时 dispose
- 不依赖 app.main 全局单例（worker 进程无 lifespan）

【十一步管道（IDP-06）】
    Step  1: status=processing, progress=0                 任务入口
    Step  2: 结构感知解析（IDP-01）                        progress=15
    Step  3: 结构感知切片（IDP-02）                        progress=25
    Step  4: 表格描述生成（IDP-03；当前 noop）    progress=30
    Step  5: 段落摘要生成（IDP-04；当前 noop）    progress=40
    Step  6: 文档元数据提取（IDP-05；当前 noop）   progress=45
    Step  7: 批量向量嵌入                                  progress=65
    Step  8: 写入 Milvus（V2 Schema）                      progress=80
    Step  9: NER 实体抽取 → 写入 Neo4j                     progress=92
    Step 10: 写入 BM25 稀疏向量（当前 noop）      progress=97
    Step 11: status=completed, progress=100

【PRD §3.4 TASK-03 重试策略】
- autoretry_for=(MilvusException, RedisConnectionError)
- max_retries=3, 指数退避 30s → 60s → 120s
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import inspect
import json
import logging
import traceback
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from sqlalchemy import select, update

from app.core.async_utils import gather_with_timeout
from app.core.config import get_settings
from app.ingest.artifacts import (
    IngestArtifactError,
    IngestArtifactStore,
    deserialize_blocks,
    deserialize_chunks,
    serialize_blocks,
    serialize_chunks,
)
from app.ingest.checkpoint import (
    INGEST_CHECKPOINT_KEY,
    INGEST_STAGE_BM25,
    INGEST_STAGE_COMPLETED,
    INGEST_STAGE_DOC_METADATA,
    INGEST_STAGE_DUAL_LAYER,
    INGEST_STAGE_EMBEDDED,
    INGEST_STAGE_MILVUS,
    INGEST_STAGE_NEO4J,
    INGEST_STAGE_NER,
    INGEST_STAGE_PARSED,
    INGEST_STAGE_SPLIT,
    INGEST_STAGE_TABLE_DESCRIPTION,
    can_resume_ingest,
    read_ingest_checkpoint,
    record_ingest_stage,
    reset_after_external_cleanup,
)
from app.ingest.doc_metadata import DocMetadata, _parse_metadata, extract_doc_metadata
from app.ingest.dual_layer import CoarseChunk, generate_coarse_chunks
from app.ingest.ingest_quality import calculate_ingest_quality
from app.ingest.parser import ParseError, StructuredBlock, parse_document_structured
from app.ingest.structured_splitter import (
    StructuredChunk,
    deduplicate_layout_noise_chunks,
    split_structured_blocks,
)
from app.ingest.table_description import TableDescription, generate_table_descriptions
from app.kg.entity_normalization import normalize_entities
from app.kg.writer import (
    bulk_link_entities_to_chunk,
    bulk_upsert_entities,
    upsert_document,
)
from app.models.kb_file import (
    FILE_STATUS_COMPLETED,
    FILE_STATUS_FAILED,
    FILE_STATUS_PROCESSING,
    KbFile,
)
from app.models.knowledge_base import KnowledgeBase
from app.rag.embedding import aembed_texts
from app.rag.milvus_client import create_v2_kb_collection
from app.rag.naming import build_kb_collection_name
from app.tasks._resources import TaskResources, task_resources
from app.tasks.celery_app import celery_app

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# ──────────────── 常量 ────────────────


# 十一步管道的 progress 锚点
PROGRESS_START = 0
PROGRESS_PARSED = 15
PROGRESS_SPLIT = 25
PROGRESS_TABLE_DESC = 30  # 待接通
PROGRESS_SUMMARY = 40  # 待接通
PROGRESS_DOC_META = 45  # 待接通
PROGRESS_EMBEDDED = 65
PROGRESS_MILVUS = 80
PROGRESS_NER = 92
PROGRESS_BM25 = 97  # 待接通
PROGRESS_DONE = 100

# Embedding 批大小
EMBEDDING_BATCH_SIZE = 32

# Milvus 批写入大小
MILVUS_BATCH_SIZE = 50

# NER 并发限制
NER_CONCURRENCY = 8
NER_SINGLE_TIMEOUT_SECONDS = 25


class NERBatchResult(list[list[dict]]):
    """保留批量列表兼容性的 NER 结果，并附带批次状态。"""

    def __init__(self, results: list[list[dict]], *, status: str):
        if status not in {"success", "soft_failed", "skipped"}:
            raise ValueError(f"未知 NER 批次状态: {status}")
        super().__init__(results)
        self.status = status

# Milvus 字段长度上限（防御性截断）
_MAX_ENTITY_TAG_BYTES = 64
_MAX_ENTITY_TAGS_PER_CHUNK = 50
_MAX_CONTENT_BYTES = 65535
_MAX_HEADING_PATH_LEN = 256  # UTF-8 字节
_MAX_BLOCK_TYPE_LEN = 32
_MAX_PARENT_CHUNK_ID_LEN = 64


def _truncate_utf8(s: str, max_bytes: int) -> str:
    """按 UTF-8 字节数安全截断；不切断多字节字符。"""
    encoded = s.encode("utf-8")
    if len(encoded) <= max_bytes:
        return s
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _prepare_chunk_content(content: str) -> str:
    """统一限制向量输入和 Milvus 存储文本的字节长度。"""
    prepared = _truncate_utf8(content, _MAX_CONTENT_BYTES)
    if prepared != content:
        logger.warning(
            "chunk 内容超过 Milvus VARCHAR 限制，已在 Embedding 前截断 bytes=%d max=%d",
            len(content.encode("utf-8")),
            _MAX_CONTENT_BYTES,
        )
    return prepared


# ──────────────── 工具函数 ────────────────


def _make_chunk_id_int(document_id: str, chunk_index: int) -> int:
    """生成稳定 INT64 chunk_id（upsert 幂等）。"""
    key = f"{document_id}::{chunk_index}".encode("utf-8")
    h = hashlib.sha256(key).digest()
    raw = int.from_bytes(h[:8], byteorder="big", signed=False)
    return raw & 0x7FFF_FFF_FFFF_FFFF


def _utc_now_iso() -> str:
    """ISO 8601 UTC 时间戳。"""
    return datetime.now(timezone.utc).isoformat()


async def _set_progress(
    resources: TaskResources,
    file_id: uuid.UUID,
    *,
    progress: int,
    status: str | None = None,
    chunk_count: int | None = None,
    entity_count: int | None = None,
    completed_at: datetime | None = None,
    error_message: str | None = None,
    doc_metadata: dict | None = None,
) -> None:
    """更新 kb_files 行的进度字段。"""
    values: dict = {"progress": progress}
    if status is not None:
        values["status"] = status
    if chunk_count is not None:
        values["chunk_count"] = chunk_count
    if entity_count is not None:
        values["entity_count"] = entity_count
    if completed_at is not None:
        values["completed_at"] = completed_at
    if error_message is not None:
        values["error_message"] = error_message[:2000]
    if doc_metadata is not None:
        values["doc_metadata"] = doc_metadata

    async with resources.db() as session:
        await session.execute(
            update(KbFile).where(KbFile.id == file_id).values(**values)
        )
        await session.commit()


async def _set_stage_progress(
    resources: TaskResources,
    file_id: uuid.UUID,
    *,
    progress: int,
    stage: str,
    doc_metadata: dict,
    run_id: str,
    status: str | None = None,
    chunk_count: int | None = None,
    entity_count: int | None = None,
    artifact: dict[str, Any] | None = None,
) -> dict:
    """记录阶段检查点并同步推进度。"""
    checkpointed_metadata = record_ingest_stage(
        doc_metadata,
        stage,
        run_id=run_id,
        artifact=artifact,
    )
    await _set_progress(
        resources,
        file_id,
        progress=progress,
        status=status,
        chunk_count=chunk_count,
        entity_count=entity_count,
        doc_metadata=checkpointed_metadata,
    )
    return checkpointed_metadata


def _read_stage_artifact(
    store: IngestArtifactStore,
    checkpoint: dict,
    stage: str,
) -> Any | None:
    """读取阶段产物；缺失或校验失败时返回 None 并回退重算。"""
    reference = checkpoint.get("artifacts", {}).get(stage)
    if not isinstance(reference, dict):
        return None
    try:
        return store.read_json(reference)
    except (IngestArtifactError, OSError, ValueError) as exc:
        logger.warning(
            "入库阶段产物不可恢复，将重算 stage=%s error_type=%s",
            stage,
            type(exc).__name__,
        )
        return None


def _write_stage_artifact(
    store: IngestArtifactStore,
    stage: str,
    payload: Any,
) -> dict[str, Any] | None:
    """持久化阶段产物；磁盘优化失败不阻断入库主链路。"""
    if not store.source_path.is_file():
        return None
    try:
        return store.write_json(stage, payload)
    except (OSError, TypeError, ValueError) as exc:
        logger.warning(
            "入库阶段产物写入失败，将继续执行主链路 stage=%s error_type=%s",
            stage,
            type(exc).__name__,
        )
        return None


def _restore_embedding_vectors(
    store: IngestArtifactStore,
    checkpoint: dict,
    chunks: list[StructuredChunk],
) -> tuple[list[list[float]] | None, dict[str, Any] | None]:
    """仅在 chunk 快照完全一致时恢复已持久化向量。"""
    payload = _read_stage_artifact(store, checkpoint, INGEST_STAGE_EMBEDDED)
    reference = checkpoint.get("artifacts", {}).get(INGEST_STAGE_EMBEDDED)
    if not isinstance(payload, dict) or not isinstance(reference, dict):
        return None, None
    try:
        restored_chunks = deserialize_chunks(payload.get("chunks"))
        vectors = payload.get("vectors")
        if serialize_chunks(restored_chunks) != serialize_chunks(chunks):
            raise IngestArtifactError("Embedding 阶段 chunk 快照不一致")
        if not isinstance(vectors, list) or len(vectors) != len(chunks):
            raise IngestArtifactError("Embedding 阶段向量数量不一致")
        if any(
            not isinstance(vector, list)
            or not all(isinstance(value, (int, float)) for value in vector)
            for vector in vectors
        ):
            raise IngestArtifactError("Embedding 阶段向量格式无效")
        return vectors, reference
    except (IngestArtifactError, TypeError, ValueError) as exc:
        logger.warning(
            "Embedding 阶段产物不可复用，将重新计算 error_type=%s",
            type(exc).__name__,
        )
        return None, None


def _restore_doc_metadata(
    store: IngestArtifactStore,
    checkpoint: dict,
    *,
    parsed_artifact: dict[str, Any] | None,
) -> tuple[DocMetadata | None, dict[str, Any] | None]:
    """仅在解析产物引用一致时恢复文档元数据。"""
    payload = _read_stage_artifact(store, checkpoint, INGEST_STAGE_DOC_METADATA)
    reference = checkpoint.get("artifacts", {}).get(INGEST_STAGE_DOC_METADATA)
    if not isinstance(payload, dict) or not isinstance(reference, dict):
        return None, None
    try:
        if not isinstance(parsed_artifact, dict) or payload.get("parsed_artifact") != parsed_artifact:
            raise IngestArtifactError("文档元数据输入解析快照不一致")
        metadata_payload = payload.get("metadata")
        if not isinstance(metadata_payload, dict):
            raise IngestArtifactError("文档元数据阶段产物字段无效")
        metadata = _parse_metadata(
            json.dumps(metadata_payload, ensure_ascii=False, sort_keys=True)
        )
        if metadata is None:
            raise IngestArtifactError("文档元数据阶段产物无法解析")
        return metadata, reference
    except (IngestArtifactError, TypeError, ValueError, json.JSONDecodeError) as exc:
        logger.warning(
            "文档元数据阶段产物不可复用，将重新提取 error_type=%s",
            type(exc).__name__,
        )
        return None, None


def _restore_ner_entities(
    store: IngestArtifactStore,
    checkpoint: dict,
    *,
    dual_artifact: dict[str, Any] | None,
    fine_chunks: list[StructuredChunk],
) -> tuple[NERBatchResult | None, dict[str, Any] | None]:
    """仅恢复绑定双层索引输入且完整成功的 NER 产物。"""
    payload = _read_stage_artifact(store, checkpoint, INGEST_STAGE_NER)
    reference = checkpoint.get("artifacts", {}).get(INGEST_STAGE_NER)
    if not isinstance(payload, dict) or not isinstance(reference, dict):
        return None, None
    try:
        if payload.get("status") != "success":
            raise IngestArtifactError("NER 阶段产物不是完整成功结果")
        if payload.get("dual_artifact") != dual_artifact:
            raise IngestArtifactError("NER 阶段输入双层索引快照不一致")
        restored_chunks = deserialize_chunks(payload.get("fine_chunks"))
        if serialize_chunks(restored_chunks) != serialize_chunks(fine_chunks):
            raise IngestArtifactError("NER 阶段输入切片快照不一致")

        raw_chunk_entities = payload.get("chunk_entities")
        if not isinstance(raw_chunk_entities, list) or len(raw_chunk_entities) != len(fine_chunks):
            raise IngestArtifactError("NER 阶段实体数量与切片数量不一致")
        chunk_entities: list[list[dict]] = []
        for chunk_entity_list in raw_chunk_entities:
            if not isinstance(chunk_entity_list, list):
                raise IngestArtifactError("NER 阶段实体列表格式无效")
            normalized_input: list[dict] = []
            for entity in chunk_entity_list:
                if not isinstance(entity, dict):
                    raise IngestArtifactError("NER 阶段实体格式无效")
                name = entity.get("name")
                entity_type = entity.get("type")
                if not isinstance(name, str) or not name.strip():
                    raise IngestArtifactError("NER 阶段实体名称无效")
                if not isinstance(entity_type, str) or not entity_type.strip():
                    raise IngestArtifactError("NER 阶段实体类型无效")
                aliases = entity.get("aliases", [])
                if aliases is None:
                    aliases = []
                if not isinstance(aliases, list) or any(
                    not isinstance(alias, str) or not alias.strip()
                    for alias in aliases
                ):
                    raise IngestArtifactError("NER 阶段实体别名格式无效")
                normalized_input.append(
                    {"name": name, "type": entity_type, "aliases": aliases}
                )
            chunk_entities.append(normalize_entities(normalized_input))
        return NERBatchResult(chunk_entities, status="success"), reference
    except (IngestArtifactError, TypeError, ValueError) as exc:
        logger.warning(
            "NER 阶段产物不可复用，将重新抽取 error_type=%s",
            type(exc).__name__,
        )
        return None, None


async def _load_file_record(
    resources: TaskResources, file_id: uuid.UUID
) -> tuple[KbFile, KnowledgeBase]:
    """加载文件 + 关联 KB。"""
    async with resources.db() as session:
        f = (
            await session.execute(select(KbFile).where(KbFile.id == file_id))
        ).scalar_one_or_none()
        if f is None:
            raise ValueError(f"file_id={file_id} 不存在")

        kb = (
            await session.execute(
                select(KnowledgeBase).where(KnowledgeBase.id == f.kb_id)
            )
        ).scalar_one_or_none()
        if kb is None:
            raise ValueError(f"file_id={file_id} 对应的 kb_id={f.kb_id} 不存在")

        session.expunge(f)
        session.expunge(kb)
    return f, kb


async def _record_milvus_commit(
    resources: TaskResources,
    file_id: uuid.UUID,
    kb_id: uuid.UUID,
    *,
    old_chunk_count: int,
    new_chunk_count: int,
    doc_metadata: dict,
) -> None:
    """原子记录 Milvus 阶段、文件切片数和 KB 冗余计数。"""
    async with resources.db() as session:
        await session.execute(
            update(KbFile)
            .where(KbFile.id == file_id)
            .values(
                progress=PROGRESS_MILVUS,
                chunk_count=new_chunk_count,
                doc_metadata=doc_metadata,
            )
        )
        await session.execute(
            update(KnowledgeBase)
            .where(KnowledgeBase.id == kb_id)
            .values(
                chunk_count=KnowledgeBase.chunk_count
                - old_chunk_count
                + new_chunk_count
            )
        )
        await session.commit()


async def _mark_neo4j_degraded(
    resources: TaskResources,
    file_id: uuid.UUID,
    error: Exception,
) -> None:
    """把 Neo4j 软失败写入文件元数据，区分“无实体”和“图谱写入失败”。"""
    warning = {
        "neo4j_failed": True,
        "neo4j_error_type": type(error).__name__,
        "neo4j_failed_at": _utc_now_iso(),
    }
    async with resources.db() as session:
        row = (
            await session.execute(select(KbFile).where(KbFile.id == file_id))
        ).scalar_one_or_none()
        if row is None:
            return
        doc_metadata = dict(row.doc_metadata or {})
        ingest_warnings = dict(doc_metadata.get("_ingest_warnings") or {})
        ingest_warnings.update(warning)
        doc_metadata["_ingest_warnings"] = ingest_warnings
        await session.execute(
            update(KbFile)
            .where(KbFile.id == file_id)
            .values(doc_metadata=doc_metadata)
        )
        await session.commit()


async def _cleanup_milvus_chunks_for_file(
    resources: TaskResources,
    kb_id: uuid.UUID,
    file_id: uuid.UUID,
) -> None:
    """失败补偿：按 document_id 清理任务级 Milvus client 中的残留切片。"""
    collection_name = build_kb_collection_name(kb_id)
    try:
        if not resources.milvus.has_collection(collection_name):
            return
        await asyncio.to_thread(
            resources.milvus.delete,
            collection_name=collection_name,
            filter=f'document_id == "{file_id}"',
        )
        logger.info("失败补偿已清理 Milvus collection=%s file_id=%s", collection_name, file_id)
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "失败补偿清理 Milvus 失败 collection=%s file_id=%s err=%s",
            collection_name,
            file_id,
            e,
        )


async def _cleanup_neo4j_document_for_file(
    resources: TaskResources,
    kb_id: uuid.UUID,
    file_id: uuid.UUID,
) -> None:
    """失败补偿：清理 Neo4j 中该文件的 Document + 孤立 Entity。"""
    from app.kg.cleanup import remove_document_from_graph

    settings = get_settings()
    try:
        await remove_document_from_graph(
            driver=resources.neo4j,
            document_id=str(file_id),
            kb_id=str(kb_id),
            database=settings.neo4j_database,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "失败补偿清理 Neo4j 失败 kb_id=%s file_id=%s err=%s",
            kb_id,
            file_id,
            e,
        )


# ──────────────── 十一步管道 ────────────────


async def _step_parse_structured(file_record: KbFile) -> list[StructuredBlock]:
    """Step 2: 结构感知解析（IDP-01）。"""
    blocks = parse_document_structured(
        file_record.file_path, filename=file_record.filename
    )
    if not blocks:
        raise ParseError(
            f"文件解析后内容为空 file_id={file_record.id} path={file_record.file_path}"
        )
    return blocks


def _step_split_structured(
    blocks: list[StructuredBlock], kb: KnowledgeBase
) -> list[StructuredChunk]:
    """Step 3: 结构感知切片（IDP-02）。"""
    chunks = split_structured_blocks(
        blocks,
        chunk_size=kb.chunk_size,
        chunk_overlap=kb.chunk_overlap,
    )
    if not chunks:
        raise ParseError("结构感知切片结果为空")
    return chunks


def _merge_extraction_metadata(
    chunks: list[StructuredChunk],
) -> tuple[str, float | None, bool]:
    """合并一组 chunk 的来源与 OCR 质量信息。"""
    sources = {chunk.extraction_source for chunk in chunks}
    if len(sources) == 1:
        extraction_source = sources.pop()
    else:
        extraction_source = "mixed"
    confidences = [
        chunk.ocr_confidence for chunk in chunks if chunk.ocr_confidence is not None
    ]
    return (
        extraction_source,
        min(confidences) if confidences else None,
        any(chunk.ocr_low_quality for chunk in chunks),
    )


async def _step_table_description(
    fine_chunks: list[StructuredChunk],
    *,
    document_id: str,
) -> list[StructuredChunk]:
    """Step 4: 表格描述生成（IDP-03）。

    对每张 ``block_type=="table"`` 的 chunk 生成自然语言描述，作为额外
    ``StructuredChunk`` 返回（block_type="table_description"，
    parent_chunk_id 指向原表格 chunk 的 INT64 chunk_id 字符串）。

    新 chunk 的 ``index`` 从 ``len(fine_chunks)`` 起递增，与细粒度 chunk
    的 chunk_id 不冲突，幂等 upsert 仍稳定。
    """
    descriptions = await generate_table_descriptions(fine_chunks)
    if not descriptions:
        return []

    td_chunks: list[StructuredChunk] = []
    base_index = len(fine_chunks)
    for offset, desc in enumerate(descriptions):
        parent = fine_chunks[desc.parent_index]
        extraction_source, ocr_confidence, ocr_low_quality = _merge_extraction_metadata(
            [parent]
        )
        parent_chunk_id_int = _make_chunk_id_int(document_id, parent.index)
        td_chunks.append(
            StructuredChunk(
                chunk_id=str(uuid.uuid4().hex),
                index=base_index + offset,
                content=desc.description,
                heading_path=list(parent.heading_path),
                block_type="table_description",
                page_number=parent.page_number,
                position_index=parent.position_index,
                parent_chunk_id=str(parent_chunk_id_int),
                is_summary=False,
                extraction_source=extraction_source,
                ocr_confidence=ocr_confidence,
                ocr_low_quality=ocr_low_quality,
            )
        )
    return td_chunks


async def _step_dual_layer_index(
    fine_chunks: list[StructuredChunk],
    *,
    td_chunk_count: int,
    document_id: str,
) -> tuple[list[StructuredChunk], list[StructuredChunk]]:
    """Step 5: 双层索引（IDP-04）。

    1. 调 :func:`generate_coarse_chunks` 按父级 heading_path 聚合 + LLM 摘要
    2. 转换 ``CoarseChunk`` → ``StructuredChunk(is_summary=True)``，index 从
       ``len(fine_chunks) + td_chunk_count`` 起，确保三类 chunk_id 不冲突
    3. **回填** fine_chunks 的 ``parent_chunk_id``：把每个粗 chunk 的 INT64
       chunk_id 字符串写到它聚合的所有 fine chunk 的 parent_chunk_id 字段

    Returns:
        ``(updated_fine_chunks, coarse_chunks)``：更新后的 fine_chunks（其中
        被聚合的 chunk 已回填 parent_chunk_id）和新生成的粗 chunk 列表。
        ``IDP_DUAL_INDEX_ENABLE=False`` 时返 ``(fine_chunks, [])`` 不做任何修改。
    """
    coarse_intermediates = await generate_coarse_chunks(fine_chunks)
    if not coarse_intermediates:
        return fine_chunks, []

    base_index = len(fine_chunks) + td_chunk_count
    coarse_chunks: list[StructuredChunk] = []

    # 收集需要回填 parent_chunk_id 的 fine chunk 下标 → 父 chunk_id 字符串
    parent_id_overrides: dict[int, str] = {}

    for offset, ci in enumerate(coarse_intermediates):
        coarse_idx = base_index + offset
        coarse_chunk_id_int = _make_chunk_id_int(document_id, coarse_idx)
        source_chunks = [fine_chunks[i] for i in ci.parent_indices]
        extraction_source, ocr_confidence, ocr_low_quality = _merge_extraction_metadata(
            source_chunks
        )
        coarse_chunks.append(
            StructuredChunk(
                chunk_id=str(uuid.uuid4().hex),
                index=coarse_idx,
                content=ci.summary_text,
                heading_path=list(ci.heading_path),
                block_type="paragraph",
                page_number=ci.page_number,
                # 粗 chunk 的 position_index 取首个被聚合 fine chunk 的 position
                position_index=fine_chunks[ci.parent_indices[0]].position_index,
                parent_chunk_id=None,  # 粗 chunk 自身是 parent
                is_summary=True,
                extraction_source=extraction_source,
                ocr_confidence=ocr_confidence,
                ocr_low_quality=ocr_low_quality,
            )
        )
        # 回填子 chunk 的 parent_chunk_id
        coarse_id_str = str(coarse_chunk_id_int)
        for fine_idx in ci.parent_indices:
            parent_id_overrides[fine_idx] = coarse_id_str

    # frozen dataclass 用 dataclasses.replace 重建
    updated_fine: list[StructuredChunk] = []
    for i, c in enumerate(fine_chunks):
        if i in parent_id_overrides:
            updated_fine.append(
                dataclasses.replace(c, parent_chunk_id=parent_id_overrides[i])
            )
        else:
            updated_fine.append(c)

    return updated_fine, coarse_chunks


async def _step_doc_metadata(
    resources: TaskResources,
    *,
    file_record: KbFile,
    blocks: list[StructuredBlock],
    doc_metadata: dict | None = None,
    precomputed: DocMetadata | None = None,
) -> DocMetadata | None:
    """Step 6: 文档元数据提取（IDP-05）。

    成功时把 ``doc_metadata`` JSONB 与 ``summary_brief`` 写入 ``kb_files`` 表；
    失败软降级（保留两个字段为 None）。
    """
    meta = precomputed if precomputed is not None else await extract_doc_metadata(blocks)
    if meta is None:
        logger.warning("IDP-05 文档元数据为空（已软失败），跳过 PG 写入 file_id=%s", file_record.id)
        return None

    async with resources.db() as session:
        metadata_payload = meta.to_dict()
        if doc_metadata:
            metadata_payload.update(
                {
                    key: value
                    for key, value in doc_metadata.items()
                    if key.startswith("_")
                }
            )
        await session.execute(
            update(KbFile)
            .where(KbFile.id == file_record.id)
            .values(
                doc_metadata=metadata_payload,
                summary_brief=meta.summary_brief,
            )
        )
        await session.commit()

    logger.info(
        "IDP-05 文档元数据写入完成 file_id=%s doc_type=%s topics=%d",
        file_record.id, meta.doc_type, len(meta.key_topics),
    )
    return meta


async def _step_embed(chunks: list[StructuredChunk]) -> list[list[float]]:
    """Step 7: 批量向量嵌入。"""
    vectors: list[list[float]] = []
    for i in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[i : i + EMBEDDING_BATCH_SIZE]
        texts = [_prepare_chunk_content(c.content) for c in batch]
        batch_vecs = await aembed_texts(texts)
        vectors.extend(batch_vecs)
    return vectors


def _step_milvus_write_v2(
    resources: TaskResources,
    *,
    kb: KnowledgeBase,
    file_record: KbFile,
    chunks: list[StructuredChunk],
    vectors: list[list[float]],
    chunk_entities: list[list[dict]] | None = None,
) -> None:
    """Step 8: 写入 Milvus V2 Schema（含 heading_path / block_type / sparse_vector 等新字段）。

    差异：
    - 使用 V2 Schema（15 字段）
    - 写入 heading_path / block_type / page_number / position_index / parent_chunk_id / is_summary
    - sparse_vector 暂写空（待填实）
    """
    settings = get_settings()
    collection_name = build_kb_collection_name(kb.id)
    document_id = str(file_record.id)

    # 自愈：确保 V2 collection 存在
    if not resources.milvus.has_collection(collection_name):
        logger.warning(
            "V2 Collection %s 不存在，尝试自愈创建（kb_id=%s dim=%d）",
            collection_name,
            kb.id,
            kb.embedding_dim,
        )
        create_v2_kb_collection(kb.id, dim=kb.embedding_dim, client=resources.milvus)

    rows: list[dict] = []
    for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
        # entity_tags 处理
        entity_tags: list[str] = []
        if chunk_entities is not None and i < len(chunk_entities):
            seen: set[str] = set()
            for e in chunk_entities[i]:
                name = (e.get("name") or "").strip()
                if not name:
                    continue
                truncated = _truncate_utf8(name, _MAX_ENTITY_TAG_BYTES)
                if truncated in seen:
                    continue
                seen.add(truncated)
                entity_tags.append(truncated)
                if len(entity_tags) >= _MAX_ENTITY_TAGS_PER_CHUNK:
                    break

        # 与 Embedding 使用同一份受限内容，避免向量和存储文本不一致。
        content = _prepare_chunk_content(chunk.content)

        # heading_path 截断（每个元素按 UTF-8 字节截断）
        heading_path = [
            _truncate_utf8(h, _MAX_HEADING_PATH_LEN) for h in chunk.heading_path
        ]

        rows.append(
            {
                "chunk_id": _make_chunk_id_int(document_id, chunk.index),
                "vector": vec,
                "document_id": document_id,
                "content": content,
                "allowed_roles": [settings.rag_default_role],
                "entity_tags": entity_tags,
                "metadata": {
                    "filename": file_record.filename,
                    "mime_type": file_record.mime_type,
                    "chunk_index": chunk.index,
                    "ingested_at": _utc_now_iso(),
                    "content_truncated": content != chunk.content,
                    "extraction_source": chunk.extraction_source,
                    "ocr_confidence": chunk.ocr_confidence,
                    "ocr_low_quality": chunk.ocr_low_quality,
                },
                "kb_id": str(kb.id),
                # 新增字段
                "heading_path": heading_path,
                "block_type": chunk.block_type[:_MAX_BLOCK_TYPE_LEN],
                "page_number": chunk.page_number,
                "position_index": chunk.position_index,
                "parent_chunk_id": chunk.parent_chunk_id,
                "is_summary": chunk.is_summary,
                # sparse_vector 不需要手动填写！
                # V2 Schema 的 BM25 Function 会从 content 字段自动生成稀疏向量。
                # 插入数据时只要包含 content 字段，Milvus 自动计算 BM25 稀疏向量。
            }
        )

    # 分批 upsert
    for i in range(0, len(rows), MILVUS_BATCH_SIZE):
        batch = rows[i : i + MILVUS_BATCH_SIZE]
        resources.milvus.upsert(collection_name=collection_name, data=batch)

    logger.info(
        "Milvus V2 写入完成 collection=%s file_id=%s rows=%d",
        collection_name,
        document_id,
        len(rows),
    )


async def _step_ner(chunks: list[StructuredChunk]) -> NERBatchResult:
    """Step 9: NER 实体抽取 → 写入 Neo4j（软失败）。

    大文档按配置批次调度，避免一次性创建所有 chunk 的协程和请求。
    """
    settings = get_settings()
    if settings.skip_ner:
        logger.warning("SKIP_NER=true 跳过实体抽取（共 %d chunks）", len(chunks))
        return NERBatchResult([[] for _ in chunks], status="skipped")

    from app.kg.ner import run_ner

    sem = asyncio.Semaphore(NER_CONCURRENCY)
    total = len(chunks)
    completed = 0
    all_successful = True
    batch_size = max(1, int(getattr(settings, "ingest_ner_batch_size", 32)))

    async def _safe_ner(idx: int, text: str) -> list[dict]:
        nonlocal all_successful, completed
        async with sem:
            try:
                result = await asyncio.wait_for(
                    run_ner(text), timeout=NER_SINGLE_TIMEOUT_SECONDS
                )
                if getattr(result, "status", "success") != "success":
                    all_successful = False
            except TimeoutError:
                logger.warning("NER 超时（软失败） chunk_idx=%d", idx)
                all_successful = False
                result = []
            except Exception as e:  # noqa: BLE001
                logger.warning("NER 调用失败（软失败） chunk_idx=%d: %s", idx, e)
                all_successful = False
                result = []
            completed += 1
            if (completed * 10) // total != ((completed - 1) * 10) // total or completed % 10 == 0:
                logger.info("NER 进度: %d/%d (%.0f%%)", completed, total, completed / total * 100)
            return list(result)

    results: list[list[dict]] = [[] for _ in chunks]
    for batch_start in range(0, total, batch_size):
        batch_end = min(batch_start + batch_size, total)
        batch_tasks = [
            _safe_ner(i, chunks[i].content) for i in range(batch_start, batch_end)
        ]
        batch_timeout = max(
            NER_SINGLE_TIMEOUT_SECONDS + 5,
            (batch_end - batch_start) * NER_SINGLE_TIMEOUT_SECONDS / NER_CONCURRENCY + 5,
        )
        try:
            batch_results = await gather_with_timeout(
                batch_tasks,
                timeout_s=batch_timeout,
                label=f"ingest_ner_batch_{batch_start // batch_size + 1}",
            )
        except TimeoutError:
            logger.warning(
                "NER 批次超时（软失败），batch_start=%d batch_count=%d",
                batch_start,
                batch_end - batch_start,
            )
            all_successful = False
            continue
        results[batch_start:batch_end] = batch_results

    return NERBatchResult(
        results,
        status="success" if all_successful else "soft_failed",
    )


def _step_bm25_auto() -> None:
    """Step 10: BM25 稀疏向量确认（V2 Schema BM25 Function 已自动生成）。

    V2 Schema 的 BM25 Function 在 Step 8 插入数据时已自动从 content 字段
    生成 sparse_vector，此步骤仅为日志确认 + progress 锚点。
    不需要额外操作。
    """
    logger.info("BM25 稀疏向量已由 Milvus BM25 Function 自动生成（Step 8 插入时完成）")


# ──────────────── async _main ────────────────


async def _main(file_id_str: str, kb_id_str: str) -> dict:
    """十步入库管道。"""
    file_id = uuid.UUID(file_id_str)
    kb_id = uuid.UUID(kb_id_str)

    async with task_resources() as resources:
        file_record, kb = await _load_file_record(resources, file_id)
        if file_record.kb_id != kb_id:
            raise ValueError(
                f"file_id={file_id} 实际 kb_id={file_record.kb_id} 与传入 {kb_id} 不一致"
            )

        # 检查点保存阶段引用，文档内容放在上传文件目录下的中间产物目录。
        ingest_metadata = dict(file_record.doc_metadata or {})
        checkpoint = read_ingest_checkpoint(ingest_metadata)
        can_resume = can_resume_ingest(file_record.status, ingest_metadata)
        run_id = checkpoint["run_id"] if can_resume else uuid.uuid4().hex
        if not can_resume:
            ingest_metadata.pop(INGEST_CHECKPOINT_KEY, None)
        artifact_store = IngestArtifactStore(file_record.file_path, run_id=run_id)

        # Step 1: 标记 processing
        await _set_progress(
            resources,
            file_id,
            progress=PROGRESS_START,
            status=FILE_STATUS_PROCESSING,
            doc_metadata=ingest_metadata,
        )

        # Step 2/3: 优先恢复切片快照，其次恢复解析快照，最后读取原文件重算。
        parsed_payload = (
            _read_stage_artifact(artifact_store, checkpoint, INGEST_STAGE_PARSED)
            if can_resume
            else None
        )
        split_payload = (
            _read_stage_artifact(artifact_store, checkpoint, INGEST_STAGE_SPLIT)
            if can_resume
            else None
        )
        blocks: list[StructuredBlock] | None = None
        fine_chunks: list[StructuredChunk] | None = None
        deduplicated_layout_noise_count = 0
        parsed_artifact: dict[str, Any] | None = None
        split_artifact: dict[str, Any] | None = None

        if isinstance(split_payload, dict):
            try:
                restored_blocks = deserialize_blocks(split_payload.get("blocks"))
                restored_chunks = deserialize_chunks(split_payload.get("fine_chunks"))
                if not restored_blocks or not restored_chunks:
                    raise IngestArtifactError("切片阶段产物为空")
                blocks = restored_blocks
                fine_chunks = restored_chunks
                deduplicated_layout_noise_count = int(
                    split_payload.get("deduplicated_layout_noise_count", 0)
                )
                split_artifact = checkpoint.get("artifacts", {}).get(INGEST_STAGE_SPLIT)
            except (IngestArtifactError, TypeError, ValueError) as exc:
                logger.warning(
                    "切片阶段产物字段无效，将回退到解析阶段 error_type=%s",
                    type(exc).__name__,
                )

        if blocks is None and parsed_payload is not None:
            try:
                restored_blocks = deserialize_blocks(parsed_payload)
                if restored_blocks:
                    blocks = restored_blocks
                    parsed_artifact = checkpoint.get("artifacts", {}).get(
                        INGEST_STAGE_PARSED
                    )
            except (IngestArtifactError, TypeError, ValueError) as exc:
                logger.warning(
                    "解析阶段产物字段无效，将回退到原文件解析 error_type=%s",
                    type(exc).__name__,
                )

        # Step 2: 结构感知解析（IDP-01）
        if blocks is None:
            blocks = await _step_parse_structured(file_record)
            parsed_artifact = _write_stage_artifact(
                artifact_store,
                INGEST_STAGE_PARSED,
                serialize_blocks(blocks),
            )
        elif parsed_artifact is None:
            parsed_artifact = _write_stage_artifact(
                artifact_store,
                INGEST_STAGE_PARSED,
                serialize_blocks(blocks),
            )
        ingest_metadata = await _set_stage_progress(
            resources,
            file_id,
            progress=PROGRESS_PARSED,
            stage=INGEST_STAGE_PARSED,
            doc_metadata=ingest_metadata,
            run_id=run_id,
            artifact=parsed_artifact,
        )

        # Step 3: 结构感知切片（IDP-02）
        if fine_chunks is None:
            fine_chunks = _step_split_structured(blocks, kb)
            fine_chunks, deduplicated_layout_noise_count = deduplicate_layout_noise_chunks(
                fine_chunks
            )
            if deduplicated_layout_noise_count:
                logger.info(
                    "已移除 PDF 布局噪声重复 chunk file_id=%s count=%d",
                    file_id,
                    deduplicated_layout_noise_count,
                )
            split_artifact = _write_stage_artifact(
                artifact_store,
                INGEST_STAGE_SPLIT,
                {
                    "blocks": serialize_blocks(blocks),
                    "fine_chunks": serialize_chunks(fine_chunks),
                    "deduplicated_layout_noise_count": deduplicated_layout_noise_count,
                },
            )
        ingest_metadata = await _set_stage_progress(
            resources,
            file_id,
            progress=PROGRESS_SPLIT,
            stage=INGEST_STAGE_SPLIT,
            doc_metadata=ingest_metadata,
            run_id=run_id,
            artifact=split_artifact,
        )

        document_id = str(file_record.id)

        table_payload = (
            _read_stage_artifact(
                artifact_store,
                checkpoint,
                INGEST_STAGE_TABLE_DESCRIPTION,
            )
            if can_resume
            else None
        )
        dual_payload = (
            _read_stage_artifact(artifact_store, checkpoint, INGEST_STAGE_DUAL_LAYER)
            if can_resume
            else None
        )
        td_chunks: list[StructuredChunk] | None = None
        coarse_chunks: list[StructuredChunk] | None = None
        table_artifact: dict[str, Any] | None = None
        dual_artifact: dict[str, Any] | None = None

        if isinstance(dual_payload, dict):
            try:
                input_fine_chunks = deserialize_chunks(
                    dual_payload.get("input_fine_chunks", dual_payload.get("fine_chunks"))
                )
                restored_fine_chunks = deserialize_chunks(dual_payload.get("fine_chunks"))
                restored_td_chunks = deserialize_chunks(dual_payload.get("td_chunks"))
                restored_coarse_chunks = deserialize_chunks(
                    dual_payload.get("coarse_chunks")
                )
                if serialize_chunks(input_fine_chunks) != serialize_chunks(fine_chunks):
                    raise IngestArtifactError("双层索引输入切片快照不一致")
                fine_chunks = restored_fine_chunks
                td_chunks = restored_td_chunks
                coarse_chunks = restored_coarse_chunks
                dual_artifact = checkpoint.get("artifacts", {}).get(
                    INGEST_STAGE_DUAL_LAYER
                )
                table_artifact = checkpoint.get("artifacts", {}).get(
                    INGEST_STAGE_TABLE_DESCRIPTION
                )
            except (IngestArtifactError, TypeError, ValueError) as exc:
                logger.warning(
                    "双层索引阶段产物不可复用，将回退重算 error_type=%s",
                    type(exc).__name__,
                )

        if td_chunks is None and isinstance(table_payload, dict):
            try:
                restored_fine_chunks = deserialize_chunks(table_payload.get("fine_chunks"))
                restored_td_chunks = deserialize_chunks(table_payload.get("td_chunks"))
                if serialize_chunks(restored_fine_chunks) != serialize_chunks(fine_chunks):
                    raise IngestArtifactError("表格描述输入切片快照不一致")
                td_chunks = restored_td_chunks
                table_artifact = checkpoint.get("artifacts", {}).get(
                    INGEST_STAGE_TABLE_DESCRIPTION
                )
            except (IngestArtifactError, TypeError, ValueError) as exc:
                logger.warning(
                    "表格描述阶段产物不可复用，将回退重算 error_type=%s",
                    type(exc).__name__,
                )

        # Step 4: 表格描述生成（IDP-03）—— 软失败：单张表 LLM 失败不影响其他
        if td_chunks is None:
            td_chunks = await _step_table_description(fine_chunks, document_id=document_id)
        if table_artifact is None:
            table_artifact = _write_stage_artifact(
                artifact_store,
                INGEST_STAGE_TABLE_DESCRIPTION,
                {
                    "fine_chunks": serialize_chunks(fine_chunks),
                    "td_chunks": serialize_chunks(td_chunks),
                },
            )
        ingest_metadata = await _set_stage_progress(
            resources,
            file_id,
            progress=PROGRESS_TABLE_DESC,
            stage=INGEST_STAGE_TABLE_DESCRIPTION,
            doc_metadata=ingest_metadata,
            run_id=run_id,
            artifact=table_artifact,
        )

        # Step 5: 双层索引（IDP-04）—— 同时回填 fine_chunks 的 parent_chunk_id
        input_fine_chunks = fine_chunks
        if coarse_chunks is None:
            fine_chunks, coarse_chunks = await _step_dual_layer_index(
                fine_chunks,
                td_chunk_count=len(td_chunks),
                document_id=document_id,
            )
        if dual_artifact is None:
            dual_artifact = _write_stage_artifact(
                artifact_store,
                INGEST_STAGE_DUAL_LAYER,
                {
                    "input_fine_chunks": serialize_chunks(input_fine_chunks),
                    "fine_chunks": serialize_chunks(fine_chunks),
                    "td_chunks": serialize_chunks(td_chunks),
                    "coarse_chunks": serialize_chunks(coarse_chunks),
                },
            )
        ingest_metadata = await _set_stage_progress(
            resources,
            file_id,
            progress=PROGRESS_SUMMARY,
            stage=INGEST_STAGE_DUAL_LAYER,
            doc_metadata=ingest_metadata,
            run_id=run_id,
            artifact=dual_artifact,
        )

        # Step 6: 文档元数据提取（IDP-05）—— 软失败：失败时 doc_metadata 留空
        metadata_result: DocMetadata | None = None
        metadata_artifact: dict[str, Any] | None = None
        if can_resume:
            metadata_result, metadata_artifact = _restore_doc_metadata(
                artifact_store,
                checkpoint,
                parsed_artifact=parsed_artifact,
            )
        if metadata_result is not None:
            # 恢复结果仍写回 PG，确保外部清理或人工修复后状态一致。
            metadata_result = await _step_doc_metadata(
                resources,
                file_record=file_record,
                blocks=blocks,
                doc_metadata=ingest_metadata,
                precomputed=metadata_result,
            )
        else:
            metadata_result = await _step_doc_metadata(
                resources,
                file_record=file_record,
                blocks=blocks,
                doc_metadata=ingest_metadata,
            )
            if metadata_result is not None:
                metadata_artifact = _write_stage_artifact(
                    artifact_store,
                    INGEST_STAGE_DOC_METADATA,
                    {
                        "parsed_artifact": parsed_artifact,
                        "metadata": {
                            **metadata_result.to_dict(),
                            "summary_brief": metadata_result.summary_brief,
                        },
                    },
                )

        # 质量报告只观察和记录，不因单个文档超门槛而阻断主链路。
        quality_report = calculate_ingest_quality(
            blocks,
            fine_chunks,
            deduplicated_layout_noise_count=deduplicated_layout_noise_count,
        )
        if not quality_report.quality_passed:
            logger.warning(
                "入库质量指标未达标 file_id=%s failures=%s",
                file_id,
                ",".join(quality_report.quality_failures),
            )
        quality_metadata = dict(ingest_metadata)
        if metadata_result is not None:
            quality_metadata.update(metadata_result.to_dict())
        quality_metadata["_ingest_quality"] = quality_report.to_dict()
        ingest_metadata = await _set_stage_progress(
            resources,
            file_id,
            progress=PROGRESS_DOC_META,
            stage=INGEST_STAGE_DOC_METADATA,
            doc_metadata=quality_metadata,
            run_id=run_id,
            artifact=metadata_artifact,
        )

        # 合并三类 chunk 后续 embedding / Milvus / NER 步骤共用此列表
        # 顺序：fine（含已回填 parent_chunk_id）→ table_description → coarse
        chunks = fine_chunks + td_chunks + coarse_chunks

        # Step 7: 批量向量嵌入（自然包含三类 chunk）
        vectors: list[list[float]] | None = None
        embedded_artifact: dict[str, Any] | None = None
        if can_resume:
            vectors, embedded_artifact = _restore_embedding_vectors(
                artifact_store,
                checkpoint,
                chunks,
            )
            if vectors is not None:
                logger.info("复用已持久化 Embedding 向量 file_id=%s", file_id)
        if vectors is None:
            vectors = await _step_embed(chunks)
            embedded_artifact = _write_stage_artifact(
                artifact_store,
                INGEST_STAGE_EMBEDDED,
                {
                    "chunks": serialize_chunks(chunks),
                    "vectors": vectors,
                },
            )
        ingest_metadata = await _set_stage_progress(
            resources,
            file_id,
            progress=PROGRESS_EMBEDDED,
            stage=INGEST_STAGE_EMBEDDED,
            doc_metadata=ingest_metadata,
            run_id=run_id,
            artifact=embedded_artifact,
        )
        logger.info("embedding 完成 file_id=%s vectors=%d", file_id, len(vectors))

        # Step 9: NER —— 仅对 fine_chunks 跑（粗粒度摘要 + 表格描述都是合成文本，
        # 不应抽出新实体）。给 td/coarse 补空 entities 列表，对齐 zip 长度。
        ner_result: NERBatchResult | None = None
        ner_artifact: dict[str, Any] | None = None
        if can_resume:
            ner_result, ner_artifact = _restore_ner_entities(
                artifact_store,
                checkpoint,
                dual_artifact=dual_artifact,
                fine_chunks=fine_chunks,
            )
        if ner_result is None:
            ner_result = await _step_ner(fine_chunks)
            if getattr(ner_result, "status", "unknown") == "success":
                ner_artifact = _write_stage_artifact(
                    artifact_store,
                    INGEST_STAGE_NER,
                    {
                        "status": "success",
                        "dual_artifact": dual_artifact,
                        "fine_chunks": serialize_chunks(fine_chunks),
                        "chunk_entities": [list(entities) for entities in ner_result],
                    },
                )
        chunk_entities_fine = [list(entities) for entities in ner_result]
        entity_count_total = sum(len(es) for es in chunk_entities_fine)
        chunk_entities = (
            chunk_entities_fine + [[] for _ in td_chunks] + [[] for _ in coarse_chunks]
        )
        ner_metadata = dict(ingest_metadata)
        ner_metadata["_ingest_ner"] = {
            "status": getattr(ner_result, "status", "unknown"),
            "fine_chunk_count": len(fine_chunks),
            "entity_count": entity_count_total,
        }
        ingest_metadata = record_ingest_stage(
            ner_metadata,
            INGEST_STAGE_NER,
            run_id=run_id,
            artifact=ner_artifact,
            clear_artifact=ner_artifact is None,
        )

        # Step 8: Milvus V2 写入（携带 entity_tags + 结构元数据 + parent_chunk_id + is_summary）
        await asyncio.to_thread(
            _step_milvus_write_v2,
            resources,
            kb=kb,
            file_record=file_record,
            chunks=chunks,
            vectors=vectors,
            chunk_entities=chunk_entities,
        )
        ingest_metadata = record_ingest_stage(
            ingest_metadata,
            INGEST_STAGE_MILVUS,
            run_id=run_id,
        )
        await _record_milvus_commit(
            resources,
            file_id,
            kb_id,
            old_chunk_count=int(file_record.chunk_count or 0),
            new_chunk_count=len(chunks),
            doc_metadata=ingest_metadata,
        )

        # Step 9 progress 锚点
        await _set_progress(
            resources,
            file_id,
            progress=PROGRESS_NER,
            entity_count=entity_count_total,
            doc_metadata=ingest_metadata,
        )

        # Step 9b: Neo4j 写入（软失败）
        neo4j_error: Exception | None = None
        try:
            written_entity_count = await _step_neo4j_write(
                resources,
                kb=kb,
                file_record=file_record,
                chunks=chunks,
                chunk_entities=chunk_entities,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("Neo4j 写入失败（软失败） file_id=%s: %s", file_id, e)
            neo4j_error = e
            written_entity_count = 0
        ingest_metadata = record_ingest_stage(
            ingest_metadata,
            INGEST_STAGE_NEO4J,
            run_id=run_id,
        )

        # Step 10: BM25 稀疏向量确认（V2 Schema BM25 Function 已在 Step 8 自动生成）
        _step_bm25_auto()
        ingest_metadata = await _set_stage_progress(
            resources,
            file_id,
            progress=PROGRESS_BM25,
            stage=INGEST_STAGE_BM25,
            doc_metadata=ingest_metadata,
            run_id=run_id,
        )

        # Step 11: 完成
        completed_at = datetime.now(timezone.utc)
        ingest_metadata = record_ingest_stage(
            ingest_metadata,
            INGEST_STAGE_COMPLETED,
            run_id=run_id,
        )
        await _set_progress(
            resources,
            file_id,
            progress=PROGRESS_DONE,
            status=FILE_STATUS_COMPLETED,
            completed_at=completed_at,
            entity_count=written_entity_count,
            doc_metadata=ingest_metadata,
        )
        if neo4j_error is not None:
            await _mark_neo4j_degraded(resources, file_id, neo4j_error)

        return {
            "file_id": file_id_str,
            "kb_id": kb_id_str,
            "chunk_count": len(chunks),
            "fine_chunk_count": len(fine_chunks),
            "table_description_count": len(td_chunks),
            "coarse_chunk_count": len(coarse_chunks),
            "entity_count": written_entity_count,
            "block_types": list({c.block_type for c in chunks}),
            "ingest_quality": quality_report.to_dict(),
            "status": FILE_STATUS_COMPLETED,
        }


async def _step_neo4j_write(
    resources: TaskResources,
    *,
    kb: KnowledgeBase,
    file_record: KbFile,
    chunks: list[StructuredChunk],
    chunk_entities: list[list[dict]],
) -> int:
    """Neo4j 写入（适配 StructuredChunk）。"""
    settings = get_settings()
    document_id = str(file_record.id)
    kb_id_str = str(kb.id)
    from app.kg.cleanup import remove_document_from_graph

    await remove_document_from_graph(
        driver=resources.neo4j,
        document_id=document_id,
        kb_id=kb_id_str,
        database=settings.neo4j_database,
    )

    # Document 节点
    upsert_doc_cypher = """
    MERGE (d:Document {document_id: $document_id})
    SET d.title = $title,
        d.kb_id = $kb_id,
        d.created_at = coalesce(d.created_at, $created_at)
    RETURN d.document_id AS document_id
    """.strip()

    async with resources.neo4j.session(database=settings.neo4j_database) as sess:
        await sess.run(
            upsert_doc_cypher,
            document_id=document_id,
            title=file_record.filename,
            kb_id=kb_id_str,
            created_at=_utc_now_iso(),
        )

    # 实体 + 关系
    entity_rows: list[dict] = []
    link_rows: list[dict] = []
    entity_rows_by_key: dict[tuple[str, str], dict] = {}
    seen_links: set[tuple[str, str, str, int]] = set()

    for chunk, raw_ents in zip(chunks, chunk_entities, strict=False):
        chunk_id = _make_chunk_id_int(document_id, chunk.index)
        ents = normalize_entities(
            raw_ents,
            aliases=getattr(settings, "kg_entity_aliases", None) or {},
        )
        for e in ents:
            name = (e.get("name") or "").strip()
            etype = (e.get("type") or "").strip()
            if not name or not etype:
                continue
            name = _truncate_utf8(name, _MAX_ENTITY_TAG_BYTES)
            aliases: list[str] = []
            for raw_alias in e.get("aliases") or []:
                alias = _truncate_utf8(str(raw_alias).strip(), _MAX_ENTITY_TAG_BYTES)
                if alias and alias != name and alias not in aliases:
                    aliases.append(alias)
            key = (name, etype)
            row = entity_rows_by_key.get(key)
            if row is None:
                row = {
                    "name": name,
                    "type": etype,
                    "document_id": document_id,
                    "kb_id": kb_id_str,
                    "aliases": aliases,
                }
                entity_rows_by_key[key] = row
                entity_rows.append(row)
            else:
                for alias in aliases:
                    if alias not in row["aliases"]:
                        row["aliases"].append(alias)
            link_key = (name, etype, document_id, chunk_id)
            if link_key not in seen_links:
                seen_links.add(link_key)
                link_rows.append(
                    {
                        "name": name,
                        "type": etype,
                        "document_id": document_id,
                        "chunk_id": chunk_id,
                    }
                )

    if not entity_rows:
        return 0

    bulk_upsert_cypher = """
    UNWIND $rows AS row
    MERGE (e:Entity {name: row.name, type: row.type})
    ON CREATE SET e.document_ids = [row.document_id],
                  e.kb_ids = [row.kb_id],
                  e.aliases = coalesce(row.aliases, [])
    ON MATCH SET e.document_ids =
        CASE
            WHEN row.document_id IN coalesce(e.document_ids, [])
            THEN e.document_ids
            ELSE coalesce(e.document_ids, []) + row.document_id
        END,
        e.kb_ids =
        CASE
            WHEN row.kb_id IN coalesce(e.kb_ids, [])
            THEN e.kb_ids
            ELSE coalesce(e.kb_ids, []) + row.kb_id
        END,
        e.aliases = reduce(
            alias_acc = coalesce(e.aliases, []),
            alias IN coalesce(row.aliases, []) |
            CASE
                WHEN alias IN alias_acc THEN alias_acc
                ELSE alias_acc + alias
            END
        )
    RETURN count(e) AS n
    """.strip()

    async with resources.neo4j.session(database=settings.neo4j_database) as sess:
        await sess.run(bulk_upsert_cypher, rows=entity_rows)

    bulk_link_cypher = """
    UNWIND $rows AS row
    MATCH (e:Entity {name: row.name, type: row.type})
    MATCH (d:Document {document_id: row.document_id})
    MERGE (e)-[r:MENTIONED_IN {chunk_id: row.chunk_id}]->(d)
    RETURN count(r) AS n
    """.strip()

    async with resources.neo4j.session(database=settings.neo4j_database) as sess:
        await sess.run(bulk_link_cypher, rows=link_rows)

    logger.info(
        "Neo4j 写入完成 file_id=%s entities=%d links=%d",
        document_id,
        len(entity_rows),
        len(link_rows),
    )
    return len(entity_rows)


# ──────────────── 异常分类 ────────────────


def _classify_retryable(exc: BaseException) -> bool:
    """判断异常是否值得重试。"""
    if isinstance(exc, (ValueError, ParseError, TypeError, FileNotFoundError)):
        return False
    name = type(exc).__name__
    if name in (
        "MilvusException",
        "RpcError",
        "ConnectionError",
        "TimeoutError",
        "RedisConnectionError",
    ):
        return True
    return False


# ──────────────── Celery 任务入口 ────────────────


@celery_app.task(
    name="app.tasks.ingest_task.parse_and_ingest_task",
    bind=True,
    max_retries=3,
    default_retry_delay=30,
)
def parse_and_ingest_task(self, file_id: str, kb_id: str) -> dict:
    """文件解析入库任务入口（十一步管道）。"""
    logger.info(
        "ingest 任务开始(V2) file_id=%s kb_id=%s task_id=%s attempt=%d",
        file_id,
        kb_id,
        self.request.id,
        self.request.retries + 1,
    )
    try:
        return asyncio.run(_main(file_id, kb_id))
    except Exception as exc:  # noqa: BLE001
        retryable = _classify_retryable(exc)
        tb = traceback.format_exc(limit=20)
        logger.error(
            "ingest 任务失败 file_id=%s retryable=%s err=%s",
            file_id,
            retryable,
            exc,
        )

        try:
            asyncio.run(
                _mark_failed_safe(
                    file_id,
                    kb_id=kb_id,
                    error_message=f"{type(exc).__name__}: {exc}",
                )
            )
        except Exception as inner:  # noqa: BLE001
            logger.error("ingest 任务失败时回写 status=failed 失败: %s", inner)

        if retryable and self.request.retries < (self.max_retries or 0):
            countdown = 30 * (2**self.request.retries)
            logger.info(
                "ingest 任务进入重试 file_id=%s countdown=%ds",
                file_id,
                countdown,
            )
            raise self.retry(exc=exc, countdown=countdown)

        return {
            "file_id": file_id,
            "kb_id": kb_id,
            "status": FILE_STATUS_FAILED,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": tb,
        }


async def _mark_failed_safe(file_id: str, *, kb_id: str, error_message: str) -> None:
    """异常路径里调；独立 task_resources，并尽力清理跨存储残留。"""
    file_uuid = uuid.UUID(file_id)
    kb_uuid = uuid.UUID(kb_id)
    async with task_resources() as resources:
        await _cleanup_milvus_chunks_for_file(resources, kb_uuid, file_uuid)
        await _cleanup_neo4j_document_for_file(resources, kb_uuid, file_uuid)
        async with resources.db() as session:
            result = await session.execute(
                select(KbFile).where(KbFile.id == file_uuid)
            )
            row = None
            if result is not None:
                row = result.scalar_one_or_none()
                if inspect.isawaitable(row):
                    row = await row
            values = {
                "status": FILE_STATUS_FAILED,
                "error_message": error_message[:2000],
            }
            current_metadata = getattr(row, "doc_metadata", None)
            if isinstance(current_metadata, dict) and INGEST_CHECKPOINT_KEY in current_metadata:
                values["doc_metadata"] = reset_after_external_cleanup(current_metadata)
            await session.execute(
                update(KbFile)
                .where(KbFile.id == file_uuid)
                .values(**values)
            )
            await session.commit()


__all__ = ["parse_and_ingest_task"]
