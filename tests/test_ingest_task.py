"""ingest_task 单测（mock 所有外部依赖，验证管道逻辑）。

覆盖：
- _classify_retryable 异常分类
- _make_chunk_id 稳定性 + INT64 正数
- _main 七步管道每个阶段：parse / split / embed / milvus_write / ner / neo4j_write / progress
- task 入口：成功路径返结构、不可重试异常落 failed、可重试异常进 retry

不连真 PG / Milvus / Neo4j；用 monkeypatch + AsyncMock 替换所有 IO。
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.ingest.artifacts import (
    IngestArtifactStore,
    serialize_blocks,
    serialize_chunks,
)
from app.ingest.checkpoint import (
    INGEST_STAGE_COMPLETED,
    INGEST_STAGE_DOC_METADATA,
    INGEST_STAGE_DUAL_LAYER,
    INGEST_STAGE_EMBEDDED,
    INGEST_STAGE_NER,
    INGEST_STAGE_PARSED,
    INGEST_STAGE_SPLIT,
    INGEST_STAGE_TABLE_DESCRIPTION,
    read_ingest_checkpoint,
    record_ingest_stage,
)
from app.ingest.doc_metadata import DocMetadata
from app.ingest.parser import ParseError, StructuredBlock
from app.ingest.splitter import Chunk
from app.ingest.structured_splitter import StructuredChunk
from app.models.kb_file import (
    FILE_STATUS_COMPLETED,
    FILE_STATUS_FAILED,
    FILE_STATUS_PROCESSING,
    KbFile,
)
from app.models.knowledge_base import KnowledgeBase
from app.tasks import ingest_task


# ──────────────── 工具函数测试 ────────────────


def test_classify_retryable_value_error_not_retryable():
    assert ingest_task._classify_retryable(ValueError("x")) is False


def test_classify_retryable_parse_error_not_retryable():
    assert ingest_task._classify_retryable(ParseError("x")) is False


def test_classify_retryable_file_not_found_not_retryable():
    assert ingest_task._classify_retryable(FileNotFoundError("x")) is False


def test_classify_retryable_milvus_exception_retryable():
    class MilvusException(Exception):
        pass

    assert ingest_task._classify_retryable(MilvusException()) is True


def test_classify_retryable_timeout_retryable():
    assert ingest_task._classify_retryable(TimeoutError("x")) is True


def test_classify_retryable_unknown_default_not_retryable():
    """未知异常默认不重试（避免无限重试烧 worker）。"""

    class Weird(Exception):
        pass

    assert ingest_task._classify_retryable(Weird()) is False


def test_make_chunk_id_stable_for_same_input():
    a = ingest_task._make_chunk_id_int("doc-A", 5)
    b = ingest_task._make_chunk_id_int("doc-A", 5)
    assert a == b


def test_make_chunk_id_different_for_different_inputs():
    assert ingest_task._make_chunk_id_int("doc-A", 1) != ingest_task._make_chunk_id_int(
        "doc-A", 2
    )
    assert ingest_task._make_chunk_id_int("doc-A", 1) != ingest_task._make_chunk_id_int(
        "doc-B", 1
    )


def test_make_chunk_id_is_positive_int64():
    for i in range(50):
        cid = ingest_task._make_chunk_id_int(f"doc-{i}", i)
        assert isinstance(cid, int)
        assert cid > 0
        assert cid < 2**63


@pytest.mark.asyncio
async def test_step_embed_uses_the_same_bounded_content_as_milvus(monkeypatch):
    """超长 chunk 的向量输入必须与 Milvus 最终存储文本一致。"""
    captured: list[str] = []

    async def fake_embed(texts):
        captured.extend(texts)
        return [[0.1, 0.2]]

    monkeypatch.setattr(ingest_task, "aembed_texts", fake_embed)
    content = "中文内容" * 20_000
    chunk = StructuredChunk(
        chunk_id="chunk-1",
        index=0,
        content=content,
        heading_path=[],
        block_type="table",
        page_number=None,
        position_index=0,
        parent_chunk_id=None,
        is_summary=False,
    )

    vectors = await ingest_task._step_embed([chunk])

    assert vectors == [[0.1, 0.2]]
    assert captured == [ingest_task._prepare_chunk_content(content)]
    assert len(captured[0].encode("utf-8")) <= ingest_task._MAX_CONTENT_BYTES


# ──────────────── _main 七步管道 ────────────────


def _make_file(file_id, kb_id) -> KbFile:
    f = KbFile(
        id=file_id,
        kb_id=kb_id,
        filename="sample.txt",
        file_path="/tmp/x/sample.txt",
        file_size=100,
        mime_type="text/plain",
        status="pending",
        progress=0,
        chunk_count=0,
        entity_count=0,
    )
    f.created_at = datetime.now(timezone.utc)
    return f


def _make_kb(kb_id) -> KnowledgeBase:
    return KnowledgeBase(
        id=kb_id,
        name="测试库",
        embedding_dim=4096,
        chunk_size=512,
        chunk_overlap=64,
        status="active",
        file_count=1,
        chunk_count=0,
    )


@pytest.fixture
def patched_resources(monkeypatch):
    """替换 task_resources 为 mock 上下文管理器，所有 IO 都可断言。"""
    from contextlib import asynccontextmanager

    mock_milvus = MagicMock()
    mock_milvus.has_collection = MagicMock(return_value=True)
    mock_milvus.upsert = MagicMock()
    mock_milvus.delete = MagicMock()

    mock_neo4j = MagicMock()
    # neo4j_driver.session(...) 是上下文管理器，返 session
    mock_session = MagicMock()
    mock_session.run = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=None)
    mock_neo4j.session = MagicMock(return_value=mock_session)

    # db() 工厂返一个 session
    mock_db_session = MagicMock()
    mock_db_session.execute = AsyncMock()
    mock_db_session.commit = AsyncMock()
    # SQLAlchemy 查询结果
    mock_result = MagicMock()
    mock_result.scalar_one_or_none = MagicMock()
    mock_result.scalar_one = MagicMock()
    mock_db_session.execute.return_value = mock_result

    @asynccontextmanager
    async def _db_factory():
        yield mock_db_session

    mock_resources = MagicMock()
    mock_resources.milvus = mock_milvus
    mock_resources.neo4j = mock_neo4j
    mock_resources.db = _db_factory

    @asynccontextmanager
    async def _fake_task_resources():
        yield mock_resources

    monkeypatch.setattr(ingest_task, "task_resources", _fake_task_resources)
    return mock_resources, mock_db_session, mock_result


@pytest.fixture
def patched_pipeline(monkeypatch):
    """替换十一步管道的 IO 函数：parse_structured / embed / NER。

    切片器走真实 split_structured_blocks（验真实分隔逻辑）。
    """
    # parse_document_structured 返 StructuredBlock 列表
    blocks = [
        StructuredBlock(
            block_id="b0",
            block_type="paragraph",
            heading_path=[],
            content="第一段。",
            page_number=None,
            position_index=0,
        ),
        StructuredBlock(
            block_id="b1",
            block_type="paragraph",
            heading_path=[],
            content="第二段。" + "x" * 500,
            page_number=None,
            position_index=1,
        ),
    ]
    parse_mock = MagicMock(return_value=blocks)
    monkeypatch.setattr(ingest_task, "parse_document_structured", parse_mock)

    # aembed_texts 按输入长度造对应数量的伪向量
    async def _fake_embed(texts):
        return [[0.1] * 4096 for _ in texts]

    monkeypatch.setattr(ingest_task, "aembed_texts", _fake_embed)

    # NER：第 0 个 chunk 返 1 个实体，其他空，方便验软失败 + entity_count
    async def _fake_safe_ner_step(chunks):
        result = []
        for i, _ in enumerate(chunks):
            if i == 0:
                result.append([{"name": "北京", "type": "LOCATION"}])
            else:
                result.append([])
        return result

    monkeypatch.setattr(ingest_task, "_step_ner", _fake_safe_ner_step)

    # 新增的 IDP 步骤：默认全 mock 为 noop（不改 fine_chunks，不生成 td/coarse，
    # 不写 doc_metadata），保持原 happy path 行为不变。需要单独验证该路径的测试
    # 用例可以在自己的 fixture 里再覆盖这三个函数。
    async def _noop_table_desc(fine_chunks, *, document_id):
        return []

    async def _noop_dual_layer(fine_chunks, *, td_chunk_count, document_id):
        return fine_chunks, []

    async def _noop_doc_meta(resources, *, file_record, blocks, doc_metadata=None):
        del doc_metadata
        return None

    monkeypatch.setattr(ingest_task, "_step_table_description", _noop_table_desc)
    monkeypatch.setattr(ingest_task, "_step_dual_layer_index", _noop_dual_layer)
    monkeypatch.setattr(ingest_task, "_step_doc_metadata", _noop_doc_meta)

    return parse_mock


async def test_main_happy_path(patched_resources, patched_pipeline):
    """七步管道全成功 → status=completed + progress=100 + chunk/entity 计数。"""
    mock_resources, mock_db, mock_result = patched_resources

    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    file_record = _make_file(file_id, kb_id)
    kb = _make_kb(kb_id)
    # _load_file_record 内部连查两次（kb_files + knowledge_bases）
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]

    result = await ingest_task._main(str(file_id), str(kb_id))

    assert result["file_id"] == str(file_id)
    assert result["status"] == FILE_STATUS_COMPLETED
    assert result["chunk_count"] > 0
    # NER 命中 1 个实体（北京）
    assert result["entity_count"] == 1

    # Milvus.upsert 被调
    mock_resources.milvus.upsert.assert_called()
    # 拿出最后一次 upsert 的 rows，验字段结构
    upsert_calls = mock_resources.milvus.upsert.call_args_list
    last_rows = upsert_calls[-1].kwargs["data"]
    assert len(last_rows) > 0
    row = last_rows[0]
    assert "chunk_id" in row
    assert "vector" in row and len(row["vector"]) == 4096
    assert "document_id" in row and row["document_id"] == str(file_id)
    assert "kb_id" in row and row["kb_id"] == str(kb_id)
    assert "allowed_roles" in row
    assert row["allowed_roles"] == ["ALL"]
    assert "entity_tags" in row

    # Neo4j session.run 被调（Document upsert + entity bulk + link bulk）
    assert mock_resources.neo4j.session.called


async def test_main_persists_ner_batch_status(patched_resources, patched_pipeline, monkeypatch):
    """入库检查点应记录 NER 批次状态，区分成功与软失败。"""
    mock_resources, mock_db, mock_result = patched_resources
    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    file_record = _make_file(file_id, kb_id)
    kb = _make_kb(kb_id)
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]

    async def fake_ner(chunks):
        from app.tasks.ingest_task import NERBatchResult

        return NERBatchResult([[] for _ in chunks], status="soft_failed")

    monkeypatch.setattr(ingest_task, "_step_ner", fake_ner)

    await ingest_task._main(str(file_id), str(kb_id))

    ner_metadata = []
    for call in mock_db.execute.await_args_list:
        values = getattr(call.args[0], "_values", {})
        for key, value in values.items():
            if getattr(key, "key", None) != "doc_metadata":
                continue
            payload = value.value
            if isinstance(payload, dict) and "_ingest_ner" in payload:
                ner_metadata.append(payload["_ingest_ner"])

    assert ner_metadata
    assert ner_metadata[-1]["status"] == "soft_failed"


@pytest.mark.asyncio
async def test_main_persists_ner_snapshot_when_batch_succeeds(
    patched_resources, patched_pipeline, tmp_path, monkeypatch
):
    """NER 全批次成功时应保存绑定双层索引输入的阶段产物。"""
    mock_resources, mock_db, mock_result = patched_resources
    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    source = tmp_path / "sample.txt"
    source.write_text("原始文件", encoding="utf-8")
    file_record = _make_file(file_id, kb_id)
    file_record.file_path = str(source)
    kb = _make_kb(kb_id)
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]

    async def fake_ner(chunks):
        from app.tasks.ingest_task import NERBatchResult

        return NERBatchResult(
            [[{"name": "北京", "type": "LOCATION"}] for _ in chunks],
            status="success",
        )

    monkeypatch.setattr(ingest_task, "_step_ner", fake_ner)

    await ingest_task._main(str(file_id), str(kb_id))

    checkpoints = []
    for call in mock_db.execute.await_args_list:
        values = getattr(call.args[0], "_values", {})
        for key, value in values.items():
            if getattr(key, "key", None) == "doc_metadata" and isinstance(value.value, dict):
                checkpoints.append(read_ingest_checkpoint(value.value))
    reference = checkpoints[-1]["artifacts"][INGEST_STAGE_NER]
    payload = IngestArtifactStore(
        source, run_id=checkpoints[-1]["run_id"]
    ).read_json(reference)

    assert payload["status"] == "success"
    assert payload["chunk_entities"]
    assert payload["chunk_entities"][0][0]["name"] == "北京"


@pytest.mark.asyncio
async def test_main_reuses_ner_snapshot_when_fine_chunks_match(
    patched_resources, patched_pipeline, tmp_path, monkeypatch
):
    """重试时细粒度切片一致且 NER 成功快照存在，应跳过 NER 调用。"""
    mock_resources, mock_db, mock_result = patched_resources
    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    source = tmp_path / "sample.txt"
    source.write_text("原始文件不会被重新解析", encoding="utf-8")
    file_record = _make_file(file_id, kb_id)
    file_record.file_path = str(source)
    file_record.status = FILE_STATUS_FAILED
    kb = _make_kb(kb_id)
    blocks = [
        StructuredBlock(
            block_id="ner-block",
            block_type="paragraph",
            heading_path=[],
            content="已持久化解析内容",
            page_number=None,
            position_index=0,
        )
    ]
    chunks = [
        StructuredChunk(
            chunk_id="ner-chunk",
            index=0,
            content="已持久化切片内容",
            heading_path=[],
            block_type="paragraph",
            page_number=None,
            position_index=0,
            parent_chunk_id=None,
            is_summary=False,
        )
    ]
    store = IngestArtifactStore(source, run_id="run-1")
    parsed_ref = store.write_json("parsed", serialize_blocks(blocks))
    split_ref = store.write_json(
        "split",
        {
            "blocks": serialize_blocks(blocks),
            "fine_chunks": serialize_chunks(chunks),
            "deduplicated_layout_noise_count": 0,
        },
    )
    table_ref = store.write_json(
        "table_description", {"fine_chunks": serialize_chunks(chunks), "td_chunks": []}
    )
    dual_ref = store.write_json(
        "dual_layer",
        {
            "input_fine_chunks": serialize_chunks(chunks),
            "fine_chunks": serialize_chunks(chunks),
            "td_chunks": [],
            "coarse_chunks": [],
        },
    )
    ner_ref = store.write_json(
        "ner",
        {
            "status": "success",
            "dual_artifact": dual_ref,
            "fine_chunks": serialize_chunks(chunks),
            "chunk_entities": [[{"name": "北京", "type": "LOCATION"}]],
        },
    )
    metadata = record_ingest_stage(
        {}, INGEST_STAGE_PARSED, run_id="run-1", artifact=parsed_ref
    )
    metadata = record_ingest_stage(metadata, INGEST_STAGE_SPLIT, artifact=split_ref)
    metadata = record_ingest_stage(
        metadata, INGEST_STAGE_TABLE_DESCRIPTION, artifact=table_ref
    )
    metadata = record_ingest_stage(metadata, INGEST_STAGE_DUAL_LAYER, artifact=dual_ref)
    metadata = record_ingest_stage(metadata, INGEST_STAGE_NER, artifact=ner_ref)
    file_record.doc_metadata = metadata
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]
    ner_mock = AsyncMock()
    monkeypatch.setattr(ingest_task, "_step_ner", ner_mock)

    result = await ingest_task._main(str(file_id), str(kb_id))

    ner_mock.assert_not_awaited()
    assert result["entity_count"] == 1


def test_restore_ner_snapshot_preserves_aliases(tmp_path):
    """恢复 NER 阶段产物时不能丢弃实体别名。"""
    source = tmp_path / "sample.txt"
    source.write_text("原始文件", encoding="utf-8")
    chunk = StructuredChunk(
        chunk_id="ner-chunk",
        index=0,
        content="北京文本",
        heading_path=[],
        block_type="paragraph",
        page_number=None,
        position_index=0,
        parent_chunk_id=None,
        is_summary=False,
    )
    store = IngestArtifactStore(source, run_id="run-alias")
    dual_ref = store.write_json(
        "dual_layer",
        {
            "input_fine_chunks": serialize_chunks([chunk]),
            "fine_chunks": serialize_chunks([chunk]),
            "td_chunks": [],
            "coarse_chunks": [],
        },
    )
    ner_ref = store.write_json(
        "ner",
        {
            "status": "success",
            "dual_artifact": dual_ref,
            "fine_chunks": serialize_chunks([chunk]),
            "chunk_entities": [
                [{"name": "北京", "type": "LOCATION", "aliases": ["北京市"]}]
            ],
        },
    )
    metadata = record_ingest_stage(
        {}, INGEST_STAGE_NER, run_id="run-alias", artifact=ner_ref
    )

    restored, reference = ingest_task._restore_ner_entities(
        store,
        read_ingest_checkpoint(metadata),
        dual_artifact=dual_ref,
        fine_chunks=[chunk],
    )

    assert reference == ner_ref
    assert restored is not None
    assert restored[0][0]["aliases"] == ["北京市"]


async def test_main_persists_ingest_quality_report(patched_resources, patched_pipeline):
    """入库完成时返回并持久化解析/切片质量报告。"""
    mock_resources, mock_db, mock_result = patched_resources

    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    file_record = _make_file(file_id, kb_id)
    kb = _make_kb(kb_id)
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]

    result = await ingest_task._main(str(file_id), str(kb_id))

    quality = result["ingest_quality"]
    assert quality["source_block_count"] == 2
    assert quality["fine_chunk_count"] == result["fine_chunk_count"]
    assert quality["empty_chunk_count"] == 0

    quality_updates = []
    for call in mock_db.execute.await_args_list:
        values = getattr(call.args[0], "_values", {})
        if any(getattr(key, "key", None) == "doc_metadata" for key in values):
            quality_updates.append(values)

    assert quality_updates
    doc_metadata = next(
        value.value
        for key, value in quality_updates[-1].items()
        if getattr(key, "key", None) == "doc_metadata"
    )
    assert doc_metadata["_ingest_quality"] == quality


async def test_main_persists_ordered_ingest_stage_checkpoint(
    patched_resources, patched_pipeline, tmp_path
):
    """成功入库应持久化从解析到完成的有序阶段检查点。"""
    mock_resources, mock_db, mock_result = patched_resources

    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    file_record = _make_file(file_id, kb_id)
    source = tmp_path / "sample.txt"
    source.write_text("用于验证阶段产物写入", encoding="utf-8")
    file_record.file_path = str(source)
    kb = _make_kb(kb_id)
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]

    await ingest_task._main(str(file_id), str(kb_id))

    metadata_updates = []
    for call in mock_db.execute.await_args_list:
        values = getattr(call.args[0], "_values", {})
        for key, value in values.items():
            if getattr(key, "key", None) == "doc_metadata" and isinstance(value.value, dict):
                metadata_updates.append(value.value)

    assert metadata_updates
    checkpoint = read_ingest_checkpoint(metadata_updates[-1])
    assert checkpoint["completed_stages"][-1] == INGEST_STAGE_COMPLETED
    assert checkpoint["completed_stages"] == [
        INGEST_STAGE_PARSED,
        "split",
        "table_description",
        "dual_layer",
        "doc_metadata",
        INGEST_STAGE_EMBEDDED,
        "milvus",
        "ner",
        "neo4j",
        "bm25",
        INGEST_STAGE_COMPLETED,
    ]
    assert set(checkpoint["artifacts"]) >= {
        INGEST_STAGE_PARSED,
        INGEST_STAGE_SPLIT,
        INGEST_STAGE_EMBEDDED,
    }
    assert all(
        (source.parent / reference["path"]).is_file()
        for reference in checkpoint["artifacts"].values()
    )


@pytest.mark.asyncio
async def test_main_resumes_from_persisted_split_artifact(
    patched_resources, patched_pipeline, tmp_path
):
    """失败重试时应从有效的切片产物恢复，不重复解析原文件。"""
    mock_resources, mock_db, mock_result = patched_resources

    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    source = tmp_path / "sample.txt"
    source.write_text("原始文件不会被重新解析", encoding="utf-8")
    file_record = _make_file(file_id, kb_id)
    file_record.file_path = str(source)
    file_record.status = FILE_STATUS_FAILED
    kb = _make_kb(kb_id)

    blocks = [
        StructuredBlock(
            block_id="artifact-block",
            block_type="paragraph",
            heading_path=[],
            content="已持久化解析内容",
            page_number=None,
            position_index=0,
        )
    ]
    chunks = [
        StructuredChunk(
            chunk_id="artifact-chunk",
            index=0,
            content="已持久化切片内容",
            heading_path=[],
            block_type="paragraph",
            page_number=None,
            position_index=0,
            parent_chunk_id=None,
            is_summary=False,
        )
    ]
    store = IngestArtifactStore(source, run_id="run-1")
    parsed_ref = store.write_json("parsed", serialize_blocks(blocks))
    split_ref = store.write_json(
        "split",
        {
            "blocks": serialize_blocks(blocks),
            "fine_chunks": serialize_chunks(chunks),
            "deduplicated_layout_noise_count": 0,
        },
    )
    metadata = record_ingest_stage(
        {}, INGEST_STAGE_PARSED, run_id="run-1", artifact=parsed_ref
    )
    metadata = record_ingest_stage(
        metadata, INGEST_STAGE_SPLIT, artifact=split_ref
    )
    file_record.doc_metadata = metadata
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]

    result = await ingest_task._main(str(file_id), str(kb_id))

    patched_pipeline.assert_not_called()
    assert result["fine_chunk_count"] == 1
    assert result["status"] == FILE_STATUS_COMPLETED


@pytest.mark.asyncio
async def test_main_reuses_embedding_vectors_when_chunk_snapshot_matches(
    patched_resources, patched_pipeline, tmp_path, monkeypatch
):
    """重试时仅在 chunk 快照一致的情况下复用已持久化向量。"""
    mock_resources, mock_db, mock_result = patched_resources

    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    source = tmp_path / "sample.txt"
    source.write_text("原始文件不会被重新解析", encoding="utf-8")
    file_record = _make_file(file_id, kb_id)
    file_record.file_path = str(source)
    file_record.status = FILE_STATUS_FAILED
    kb = _make_kb(kb_id)

    blocks = [
        StructuredBlock(
            block_id="artifact-block",
            block_type="paragraph",
            heading_path=[],
            content="已持久化解析内容",
            page_number=None,
            position_index=0,
        )
    ]
    chunks = [
        StructuredChunk(
            chunk_id="artifact-chunk",
            index=0,
            content="已持久化切片内容",
            heading_path=[],
            block_type="paragraph",
            page_number=None,
            position_index=0,
            parent_chunk_id=None,
            is_summary=False,
        )
    ]
    vectors = [[0.2] * 4096]
    store = IngestArtifactStore(source, run_id="run-1")
    parsed_ref = store.write_json("parsed", serialize_blocks(blocks))
    split_ref = store.write_json(
        "split",
        {
            "blocks": serialize_blocks(blocks),
            "fine_chunks": serialize_chunks(chunks),
            "deduplicated_layout_noise_count": 0,
        },
    )
    embedded_ref = store.write_json(
        "embedded",
        {"chunks": serialize_chunks(chunks), "vectors": vectors},
    )
    metadata = record_ingest_stage(
        {}, INGEST_STAGE_PARSED, run_id="run-1", artifact=parsed_ref
    )
    metadata = record_ingest_stage(metadata, INGEST_STAGE_SPLIT, artifact=split_ref)
    metadata = record_ingest_stage(
        metadata, INGEST_STAGE_EMBEDDED, artifact=embedded_ref
    )
    file_record.doc_metadata = metadata
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]
    embed_mock = AsyncMock()
    monkeypatch.setattr(ingest_task, "_step_embed", embed_mock)

    result = await ingest_task._main(str(file_id), str(kb_id))

    patched_pipeline.assert_not_called()
    embed_mock.assert_not_awaited()
    assert result["status"] == FILE_STATUS_COMPLETED
    assert mock_resources.milvus.upsert.call_args.kwargs["data"][0]["vector"] == vectors[0]


@pytest.mark.asyncio
async def test_main_reuses_table_and_dual_snapshots_when_chunk_snapshot_matches(
    patched_resources, patched_pipeline, tmp_path, monkeypatch
):
    """重试时切片序列一致应跳过表格描述和双层索引计算。"""
    mock_resources, mock_db, mock_result = patched_resources

    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    source = tmp_path / "sample.txt"
    source.write_text("原始文件不会被重新解析", encoding="utf-8")
    file_record = _make_file(file_id, kb_id)
    file_record.file_path = str(source)
    file_record.status = FILE_STATUS_FAILED
    kb = _make_kb(kb_id)
    blocks = [
        StructuredBlock(
            block_id="artifact-block",
            block_type="paragraph",
            heading_path=[],
            content="已持久化解析内容",
            page_number=None,
            position_index=0,
        )
    ]
    chunks = [
        StructuredChunk(
            chunk_id="artifact-chunk",
            index=0,
            content="已持久化切片内容",
            heading_path=[],
            block_type="paragraph",
            page_number=None,
            position_index=0,
            parent_chunk_id=None,
            is_summary=False,
        )
    ]
    store = IngestArtifactStore(source, run_id="run-1")
    parsed_ref = store.write_json("parsed", serialize_blocks(blocks))
    split_ref = store.write_json(
        "split",
        {
            "blocks": serialize_blocks(blocks),
            "fine_chunks": serialize_chunks(chunks),
            "deduplicated_layout_noise_count": 0,
        },
    )
    table_ref = store.write_json(
        "table_description",
        {"fine_chunks": serialize_chunks(chunks), "td_chunks": []},
    )
    dual_ref = store.write_json(
        "dual_layer",
        {
            "fine_chunks": serialize_chunks(chunks),
            "td_chunks": [],
            "coarse_chunks": [],
        },
    )
    metadata = record_ingest_stage(
        {}, INGEST_STAGE_PARSED, run_id="run-1", artifact=parsed_ref
    )
    metadata = record_ingest_stage(metadata, INGEST_STAGE_SPLIT, artifact=split_ref)
    metadata = record_ingest_stage(
        metadata, INGEST_STAGE_TABLE_DESCRIPTION, artifact=table_ref
    )
    metadata = record_ingest_stage(metadata, INGEST_STAGE_DUAL_LAYER, artifact=dual_ref)
    file_record.doc_metadata = metadata
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]
    table_mock = AsyncMock()
    dual_mock = AsyncMock()
    monkeypatch.setattr(ingest_task, "_step_table_description", table_mock)
    monkeypatch.setattr(ingest_task, "_step_dual_layer_index", dual_mock)

    result = await ingest_task._main(str(file_id), str(kb_id))

    patched_pipeline.assert_not_called()
    table_mock.assert_not_awaited()
    dual_mock.assert_not_awaited()
    assert result["table_description_count"] == 0
    assert result["coarse_chunk_count"] == 0


@pytest.mark.asyncio
async def test_main_reuses_doc_metadata_snapshot_without_reextracting(
    patched_resources, patched_pipeline, tmp_path, monkeypatch
):
    """重试时应复用绑定解析快照的文档元数据，并仍幂等写回 PG。"""
    mock_resources, mock_db, mock_result = patched_resources

    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    source = tmp_path / "sample.txt"
    source.write_text("原始文件不会被重新解析", encoding="utf-8")
    file_record = _make_file(file_id, kb_id)
    file_record.file_path = str(source)
    file_record.status = FILE_STATUS_FAILED
    kb = _make_kb(kb_id)

    blocks = [
        StructuredBlock(
            block_id="artifact-block",
            block_type="paragraph",
            heading_path=[],
            content="已持久化解析内容",
            page_number=None,
            position_index=0,
        )
    ]
    chunks = [
        StructuredChunk(
            chunk_id="artifact-chunk",
            index=0,
            content="已持久化切片内容",
            heading_path=[],
            block_type="paragraph",
            page_number=None,
            position_index=0,
            parent_chunk_id=None,
            is_summary=False,
        )
    ]
    store = IngestArtifactStore(source, run_id="run-1")
    parsed_ref = store.write_json("parsed", serialize_blocks(blocks))
    split_ref = store.write_json(
        "split",
        {
            "blocks": serialize_blocks(blocks),
            "fine_chunks": serialize_chunks(chunks),
            "deduplicated_layout_noise_count": 0,
        },
    )
    metadata = DocMetadata(
        doc_type="报告",
        doc_date="2026-08",
        language="zh",
        key_topics=["快照"],
        summary_brief="已持久化摘要",
    )
    metadata_ref = store.write_json(
        "doc_metadata",
        {
            "parsed_artifact": parsed_ref,
            "metadata": {
                **metadata.to_dict(),
                "summary_brief": metadata.summary_brief,
            },
        },
    )
    checkpoint_metadata = record_ingest_stage(
        {}, INGEST_STAGE_PARSED, run_id="run-1", artifact=parsed_ref
    )
    checkpoint_metadata = record_ingest_stage(
        checkpoint_metadata, INGEST_STAGE_SPLIT, artifact=split_ref
    )
    checkpoint_metadata = record_ingest_stage(
        checkpoint_metadata, INGEST_STAGE_DOC_METADATA, artifact=metadata_ref
    )
    file_record.doc_metadata = checkpoint_metadata
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]

    async def fake_doc_metadata(
        resources, *, file_record, blocks, doc_metadata=None, precomputed=None
    ):
        del resources, file_record, blocks, doc_metadata
        assert precomputed == metadata
        return precomputed

    monkeypatch.setattr(ingest_task, "_step_doc_metadata", fake_doc_metadata)

    result = await ingest_task._main(str(file_id), str(kb_id))

    assert result["status"] == FILE_STATUS_COMPLETED


def test_restore_doc_metadata_requires_matching_parsed_artifact(tmp_path):
    """文档元数据快照不能脱离对应的解析产物复用。"""
    source = tmp_path / "sample.txt"
    source.write_text("内容", encoding="utf-8")
    store = IngestArtifactStore(source, run_id="run-1")
    parsed_ref = store.write_json("parsed", [{"content": "原始解析"}])
    metadata_ref = store.write_json(
        "doc_metadata",
        {
            "parsed_artifact": parsed_ref,
            "metadata": {
                "doc_type": "报告",
                "doc_date": None,
                "language": "zh",
                "key_topics": ["测试"],
                "summary_brief": "摘要",
            },
        },
    )
    checkpoint = record_ingest_stage(
        {}, INGEST_STAGE_DOC_METADATA, run_id="run-1", artifact=metadata_ref
    )

    restored, reference = ingest_task._restore_doc_metadata(
        store,
        read_ingest_checkpoint(checkpoint),
        parsed_artifact={**parsed_ref, "sha256": "不同解析产物"},
    )

    assert restored is None
    assert reference is None


@pytest.mark.asyncio
async def test_main_persists_doc_metadata_snapshot(
    patched_resources, patched_pipeline, tmp_path, monkeypatch
):
    """文档元数据提取成功时应保存绑定解析引用的阶段产物。"""
    mock_resources, mock_db, mock_result = patched_resources

    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    source = tmp_path / "sample.txt"
    source.write_text("原始文件", encoding="utf-8")
    file_record = _make_file(file_id, kb_id)
    file_record.file_path = str(source)
    kb = _make_kb(kb_id)
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]
    metadata = DocMetadata(
        doc_type="手册",
        doc_date=None,
        language="zh",
        key_topics=["入库"],
        summary_brief="入库摘要",
    )

    async def fake_doc_metadata(resources, *, file_record, blocks, doc_metadata=None):
        del resources, file_record, blocks, doc_metadata
        return metadata

    monkeypatch.setattr(ingest_task, "_step_doc_metadata", fake_doc_metadata)

    await ingest_task._main(str(file_id), str(kb_id))

    metadata_updates = []
    for call in mock_db.execute.await_args_list:
        values = getattr(call.args[0], "_values", {})
        for key, value in values.items():
            if getattr(key, "key", None) == "doc_metadata" and isinstance(value.value, dict):
                metadata_updates.append(value.value)
    checkpoint = read_ingest_checkpoint(metadata_updates[-1])
    reference = checkpoint["artifacts"][INGEST_STAGE_DOC_METADATA]
    payload = IngestArtifactStore(
        source, run_id=checkpoint["run_id"]
    ).read_json(reference)

    assert payload["metadata"]["doc_type"] == "手册"
    assert payload["metadata"]["summary_brief"] == "入库摘要"


async def test_record_milvus_commit_updates_file_and_kb_count_in_one_transaction(
    patched_resources,
):
    """Milvus 成功后文件计数与 KB 计数必须在同一 PG 事务中更新。"""
    mock_resources, mock_db, _ = patched_resources
    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    metadata = {"_ingest_checkpoint": {"version": "p1-v1"}}

    await ingest_task._record_milvus_commit(
        mock_resources,
        file_id,
        kb_id,
        old_chunk_count=3,
        new_chunk_count=5,
        doc_metadata=metadata,
    )

    assert mock_db.execute.await_count == 2
    file_values = getattr(mock_db.execute.await_args_list[0].args[0], "_values", {})
    assert next(value.value for key, value in file_values.items() if getattr(key, "key", None) == "chunk_count") == 5
    mock_db.commit.assert_awaited_once()


async def test_mark_failed_safe_resets_external_checkpoint_after_cleanup(monkeypatch):
    """失败补偿清理外存后不得让重试误跳过已被删除的外存阶段。"""
    from contextlib import asynccontextmanager

    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    row = MagicMock()
    row.doc_metadata = {
        "_ingest_checkpoint": {
            "version": "p1-v1",
            "run_id": "run-1",
            "completed_stages": ["parsed", "embedded", "milvus", "completed"],
            "last_completed_stage": "completed",
        }
    }
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = row
    mock_db = MagicMock()
    mock_db.execute = AsyncMock(return_value=mock_result)
    mock_db.commit = AsyncMock()
    resources = MagicMock()

    @asynccontextmanager
    async def _db_factory():
        yield mock_db

    resources.db = _db_factory

    @asynccontextmanager
    async def _fake_task_resources():
        yield resources

    monkeypatch.setattr(ingest_task, "task_resources", _fake_task_resources)
    monkeypatch.setattr(ingest_task, "_cleanup_milvus_chunks_for_file", AsyncMock())
    monkeypatch.setattr(ingest_task, "_cleanup_neo4j_document_for_file", AsyncMock())

    await ingest_task._mark_failed_safe(
        str(file_id), kb_id=str(kb_id), error_message="TimeoutError: down"
    )

    values = getattr(mock_db.execute.await_args_list[-1].args[0], "_values", {})
    doc_metadata = next(
        value.value for key, value in values.items() if getattr(key, "key", None) == "doc_metadata"
    )
    checkpoint = read_ingest_checkpoint(doc_metadata)
    assert checkpoint["completed_stages"] == ["parsed", "embedded"]
    assert checkpoint["last_completed_stage"] == INGEST_STAGE_EMBEDDED


async def test_main_load_file_record_not_found(patched_resources):
    """file_id 不存在 → raise ValueError → 不可重试。"""
    mock_resources, mock_db, mock_result = patched_resources

    mock_result.scalar_one_or_none.side_effect = [None]

    with pytest.raises(ValueError, match="不存在"):
        await ingest_task._main(str(uuid.uuid4()), str(uuid.uuid4()))


async def test_main_kb_id_mismatch_raises(patched_resources):
    """传入 kb_id 与文件实际 kb_id 不一致 → ValueError。"""
    mock_resources, mock_db, mock_result = patched_resources

    file_id = uuid.uuid4()
    real_kb_id = uuid.uuid4()
    other_kb_id = uuid.uuid4()
    file_record = _make_file(file_id, real_kb_id)
    kb = _make_kb(real_kb_id)
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]

    with pytest.raises(ValueError, match="不一致"):
        await ingest_task._main(str(file_id), str(other_kb_id))


async def test_main_empty_text_raises_parse_error(
    patched_resources, monkeypatch
):
    """parse 返空列表 → ParseError → 不可重试。"""
    mock_resources, mock_db, mock_result = patched_resources

    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    file_record = _make_file(file_id, kb_id)
    kb = _make_kb(kb_id)
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]

    # parse 返空列表
    monkeypatch.setattr(
        ingest_task, "parse_document_structured", MagicMock(return_value=[])
    )

    with pytest.raises(ParseError, match="为空"):
        await ingest_task._main(str(file_id), str(kb_id))


async def test_main_neo4j_failure_is_soft(patched_resources, patched_pipeline, monkeypatch):
    """Neo4j 写入失败 → 整体仍 completed，并记录降级标记。"""
    mock_resources, mock_db, mock_result = patched_resources

    # 让 neo4j session.run 抛错
    mock_resources.neo4j.session().run.side_effect = RuntimeError("neo4j down")
    degraded_mock = AsyncMock()
    monkeypatch.setattr(ingest_task, "_mark_neo4j_degraded", degraded_mock)

    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    file_record = _make_file(file_id, kb_id)
    kb = _make_kb(kb_id)
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]

    result = await ingest_task._main(str(file_id), str(kb_id))
    # 主链路完成
    assert result["status"] == FILE_STATUS_COMPLETED
    # Neo4j 失败 → entity_count 回退 0，并额外写入降级元数据
    assert result["entity_count"] == 0
    degraded_mock.assert_awaited_once()




@pytest.mark.asyncio
async def test_mark_neo4j_degraded_does_not_store_raw_error():
    """Neo4j 软失败只记录安全摘要，不把原始错误文本写入 doc_metadata。"""
    file_id = uuid.uuid4()
    row = MagicMock()
    row.doc_metadata = {}

    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = row
    mock_db = MagicMock()
    mock_db.execute = AsyncMock(return_value=mock_result)
    mock_db.commit = AsyncMock()

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _db_factory():
        yield mock_db

    resources = MagicMock()
    resources.db = _db_factory

    await ingest_task._mark_neo4j_degraded(
        resources,
        file_id,
        RuntimeError("bolt://internal-host:7687 password=secret"),
    )

    update_values = mock_db.execute.await_args_list[-1].args[0]._values
    doc_metadata = next(
        value.value
        for key, value in update_values.items()
        if getattr(key, "key", None) == "doc_metadata"
    )
    warnings = doc_metadata["_ingest_warnings"]
    assert warnings["neo4j_failed"] is True
    assert warnings["neo4j_error_type"] == "RuntimeError"
    assert "neo4j_error" not in warnings
    assert "internal-host" not in str(doc_metadata)
    assert "secret" not in str(doc_metadata)


@pytest.mark.asyncio
async def test_mark_failed_safe_cleans_cross_store_residue(monkeypatch):
    """失败标记路径会尽力清理 Milvus / Neo4j 残留，避免数据孤岛。"""
    cleanup_milvus = AsyncMock()
    cleanup_neo4j = AsyncMock()
    monkeypatch.setattr(ingest_task, "_cleanup_milvus_chunks_for_file", cleanup_milvus)
    monkeypatch.setattr(ingest_task, "_cleanup_neo4j_document_for_file", cleanup_neo4j)

    from contextlib import asynccontextmanager

    mock_db_session = MagicMock()
    mock_db_session.execute = AsyncMock()
    mock_db_session.commit = AsyncMock()
    mock_resources = MagicMock()

    @asynccontextmanager
    async def _db_factory():
        yield mock_db_session

    mock_resources.db = _db_factory

    @asynccontextmanager
    async def _fake_task_resources():
        yield mock_resources

    monkeypatch.setattr(ingest_task, "task_resources", _fake_task_resources)

    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    await ingest_task._mark_failed_safe(
        str(file_id), kb_id=str(kb_id), error_message="RuntimeError: db down"
    )

    cleanup_milvus.assert_awaited_once_with(mock_resources, kb_id, file_id)
    cleanup_neo4j.assert_awaited_once_with(mock_resources, kb_id, file_id)
    mock_db_session.commit.assert_awaited_once()



@pytest.mark.asyncio
async def test_cleanup_neo4j_document_for_file_uses_shared_cleanup(monkeypatch):
    """失败补偿清理 Neo4j 时复用共享图谱清理函数。"""
    cleanup = AsyncMock()
    monkeypatch.setattr("app.kg.cleanup.remove_document_from_graph", cleanup)

    resources = MagicMock()
    resources.neo4j = MagicMock()
    kb_id = uuid.uuid4()
    file_id = uuid.uuid4()

    await ingest_task._cleanup_neo4j_document_for_file(resources, kb_id, file_id)

    cleanup.assert_awaited_once()
    kwargs = cleanup.await_args.kwargs
    assert kwargs["driver"] is resources.neo4j
    assert kwargs["document_id"] == str(file_id)
    assert kwargs["kb_id"] == str(kb_id)


@pytest.mark.asyncio
async def test_step_neo4j_write_cleans_existing_document_before_rewrite(monkeypatch):
    """同 file_id 重新入库写图谱前，先清理旧 Document 与孤立 Entity。"""
    cleanup = AsyncMock()
    monkeypatch.setattr("app.kg.cleanup.remove_document_from_graph", cleanup)

    resources = MagicMock()
    resources.neo4j = MagicMock()
    kb = _make_kb(uuid.uuid4())
    file_record = _make_file(uuid.uuid4(), kb.id)
    chunks = [
        StructuredChunk(
            chunk_id="chunk-1",
            index=0,
            content="北京文本",
            heading_path=[],
            block_type="paragraph",
            page_number=None,
            position_index=0,
            parent_chunk_id=None,
            is_summary=False,
        )
    ]
    chunk_entities = [[{"name": "北京", "type": "LOCATION"}]]

    await ingest_task._step_neo4j_write(
        resources,
        kb=kb,
        file_record=file_record,
        chunks=chunks,
        chunk_entities=chunk_entities,
    )

    cleanup.assert_awaited_once()
    assert resources.neo4j.session.called


@pytest.mark.asyncio
async def test_step_neo4j_write_normalizes_entities_and_preserves_aliases(monkeypatch):
    """Neo4j 写入应合并规范实体，并把显式别名参数化保存。"""
    from types import SimpleNamespace

    cleanup = AsyncMock()
    monkeypatch.setattr("app.kg.cleanup.remove_document_from_graph", cleanup)
    monkeypatch.setattr(
        ingest_task,
        "get_settings",
        lambda: SimpleNamespace(
            neo4j_database="neo4j",
            kg_entity_aliases={"北京市": "北京"},
        ),
    )

    class _Session:
        def __init__(self):
            self.calls = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def run(self, cypher, **params):
            self.calls.append((cypher, params))

    session = _Session()
    resources = MagicMock()
    resources.neo4j.session = MagicMock(return_value=session)
    kb = _make_kb(uuid.uuid4())
    file_record = _make_file(uuid.uuid4(), kb.id)
    chunks = [
        StructuredChunk(
            chunk_id="chunk-1",
            index=0,
            content="北京文本",
            heading_path=[],
            block_type="paragraph",
            page_number=None,
            position_index=0,
            parent_chunk_id=None,
            is_summary=False,
        )
    ]

    await ingest_task._step_neo4j_write(
        resources,
        kb=kb,
        file_record=file_record,
        chunks=chunks,
        chunk_entities=[
            [
                {"name": "北京市", "type": "LOCATION"},
                {"name": "北京", "type": "LOCATION"},
            ]
        ],
    )

    entity_cypher, entity_params = session.calls[1]
    assert "e.aliases" in entity_cypher
    assert entity_params["rows"] == [
        {
            "name": "北京",
            "type": "LOCATION",
            "document_id": str(file_record.id),
            "kb_id": str(kb.id),
            "aliases": ["北京市"],
        }
    ]
    link_cypher, link_params = session.calls[2]
    assert "MATCH (e:Entity {name: row.name, type: row.type})" in link_cypher
    assert link_params["rows"][0]["name"] == "北京"


# ──────────────── Celery task 入口 ────────────────


def test_task_eager_happy_path(monkeypatch, patched_resources, patched_pipeline):
    """eager 模式跑 happy path：任务返字典 + status=completed。"""
    from app.tasks import celery_app

    mock_resources, mock_db, mock_result = patched_resources

    file_id = uuid.uuid4()
    kb_id = uuid.uuid4()
    file_record = _make_file(file_id, kb_id)
    kb = _make_kb(kb_id)
    mock_result.scalar_one_or_none.side_effect = [file_record, kb]

    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = False
    try:
        res = ingest_task.parse_and_ingest_task.delay(str(file_id), str(kb_id))
        out = res.get(timeout=10)
        assert out["status"] == FILE_STATUS_COMPLETED
        assert out["file_id"] == str(file_id)
    finally:
        celery_app.conf.task_always_eager = False


def test_task_eager_unretryable_failure_marks_failed(monkeypatch, patched_resources):
    """不可重试异常 → 任务结果是 failed 字典 + 走 _mark_failed_safe。"""
    from app.tasks import celery_app

    mock_resources, mock_db, mock_result = patched_resources

    # 让 _load_file_record 抛 ValueError（不可重试）
    mock_result.scalar_one_or_none.side_effect = [None]

    # mock 掉 _mark_failed_safe，避免再走一次 task_resources（已被 mock 了，能跑通，
    # 但 _mark_failed_safe 内部新建 task_resources 上下文管理器调用次数难追，
    # 直接 stub 更清晰）
    async def _noop_mark(file_id, *, kb_id, error_message):
        return None

    monkeypatch.setattr(ingest_task, "_mark_failed_safe", _noop_mark)

    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = False
    try:
        res = ingest_task.parse_and_ingest_task.delay(
            str(uuid.uuid4()), str(uuid.uuid4())
        )
        out = res.get(timeout=10)
        assert out["status"] == FILE_STATUS_FAILED
        assert "ValueError" in out["error"]
    finally:
        celery_app.conf.task_always_eager = False


def test_bulk_upsert_entity_cypher_uses_kb_ids_array():
    """R-15: 批量 Entity upsert 的内联 Cypher 必须用 kb_ids 数组。"""
    import inspect
    from app.tasks import ingest_task

    src = inspect.getsource(ingest_task)
    assert "e.kb_ids = [row.kb_id]" in src
    assert "WHEN row.kb_id IN coalesce(e.kb_ids, [])" in src
    assert "ELSE coalesce(e.kb_ids, []) + row.kb_id" in src
    assert "e.kb_id = row.kb_id" not in src
    assert "e.kb_id = coalesce(e.kb_id, row.kb_id)" not in src
