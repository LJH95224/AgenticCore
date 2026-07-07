"""Neo4j 图谱清理工具测试。"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.kg.cleanup import (
    DELETE_DOCUMENT_CYPHER,
    DELETE_DOCUMENTS_BY_KB_CYPHER,
    DELETE_ORPHAN_ENTITIES_AFTER_KB_CYPHER,
    DELETE_ORPHAN_ENTITIES_CYPHER,
    REMOVE_DOCUMENT_ID_FROM_ENTITIES_CYPHER,
    REMOVE_KB_ID_FROM_ENTITIES_CYPHER,
    remove_document_from_graph,
    remove_kb_from_graph,
)


def test_cleanup_cypher_uses_document_id_and_shared_entity_guard():
    assert "document_ids" in REMOVE_DOCUMENT_ID_FROM_ENTITIES_CYPHER
    assert "WHERE $document_id IN e.document_ids" in REMOVE_DOCUMENT_ID_FROM_ENTITIES_CYPHER
    assert "NOT (e)-[:MENTIONED_IN]->(:Document)" in DELETE_ORPHAN_ENTITIES_CYPHER
    assert "DETACH DELETE e" in DELETE_ORPHAN_ENTITIES_CYPHER
    assert "MATCH (d:Document {document_id: $document_id, kb_id: $kb_id})" in DELETE_DOCUMENT_CYPHER
    assert "DETACH DELETE d" in DELETE_DOCUMENT_CYPHER


def test_kb_cleanup_cypher_uses_kb_ids_array_removal():
    """R-15: KB 级清理从 Entity.kb_ids 摘除，而非按 kb_id 删节点。"""
    # 1. 删该 KB 的所有 Document（Document.kb_id 单值，正确）
    assert "MATCH (d:Document {kb_id: $kb_id})" in DELETE_DOCUMENTS_BY_KB_CYPHER
    assert "DETACH DELETE d" in DELETE_DOCUMENTS_BY_KB_CYPHER
    # 2. 从 Entity.kb_ids 摘除该 kb_id
    assert "$kb_id IN coalesce(e.kb_ids, [])" in REMOVE_KB_ID_FROM_ENTITIES_CYPHER
    assert "SET e.kb_ids = [x IN coalesce(e.kb_ids, []) WHERE x <> $kb_id]" in REMOVE_KB_ID_FROM_ENTITIES_CYPHER
    # 3. 删孤立 Entity（kb_ids 空且无 MENTIONED_IN 关系）
    assert "coalesce(e.kb_ids, []) = []" in DELETE_ORPHAN_ENTITIES_AFTER_KB_CYPHER
    assert "NOT (e)-[:MENTIONED_IN]->(:Document)" in DELETE_ORPHAN_ENTITIES_AFTER_KB_CYPHER


@pytest.mark.asyncio
async def test_remove_kb_from_graph_runs_three_cleanup_queries():
    """KB 级清理按顺序执行三条 Cypher。"""
    session = MagicMock()
    session.run = AsyncMock()

    @asynccontextmanager
    async def _session(**kwargs):
        assert kwargs == {"database": "neo4j"}
        yield session

    driver = MagicMock()
    driver.session = _session

    await remove_kb_from_graph(driver=driver, kb_id="kb-1", database="neo4j")

    assert session.run.await_count == 3
    calls = session.run.await_args_list
    assert calls[0].args[0] == DELETE_DOCUMENTS_BY_KB_CYPHER
    assert calls[0].kwargs == {"kb_id": "kb-1"}
    assert calls[1].args[0] == REMOVE_KB_ID_FROM_ENTITIES_CYPHER
    assert calls[1].kwargs == {"kb_id": "kb-1"}
    assert calls[2].args[0] == DELETE_ORPHAN_ENTITIES_AFTER_KB_CYPHER
    assert calls[2].kwargs == {}


@pytest.mark.asyncio
async def test_remove_document_from_graph_runs_all_cleanup_queries():
    session = MagicMock()
    session.run = AsyncMock()

    @asynccontextmanager
    async def _session(**kwargs):
        assert kwargs == {"database": "neo4j"}
        yield session

    driver = MagicMock()
    driver.session = _session

    await remove_document_from_graph(
        driver=driver,
        document_id="file-1",
        kb_id="kb-1",
        database="neo4j",
    )

    assert session.run.await_count == 3
    calls = session.run.await_args_list
    assert calls[0].args[0] == REMOVE_DOCUMENT_ID_FROM_ENTITIES_CYPHER
    assert calls[0].kwargs == {"document_id": "file-1"}
    assert calls[1].args[0] == DELETE_DOCUMENT_CYPHER
    assert calls[1].kwargs == {"document_id": "file-1", "kb_id": "kb-1"}
    assert calls[2].args[0] == DELETE_ORPHAN_ENTITIES_CYPHER
    assert calls[2].kwargs == {}
