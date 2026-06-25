"""Neo4j 图谱清理工具测试。"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.kg.cleanup import (
    DELETE_DOCUMENT_CYPHER,
    DELETE_ORPHAN_ENTITIES_CYPHER,
    REMOVE_DOCUMENT_ID_FROM_ENTITIES_CYPHER,
    remove_document_from_graph,
)


def test_cleanup_cypher_uses_document_id_and_shared_entity_guard():
    assert "document_ids" in REMOVE_DOCUMENT_ID_FROM_ENTITIES_CYPHER
    assert "WHERE $document_id IN e.document_ids" in REMOVE_DOCUMENT_ID_FROM_ENTITIES_CYPHER
    assert "NOT (e)-[:MENTIONED_IN]->(:Document)" in DELETE_ORPHAN_ENTITIES_CYPHER
    assert "DETACH DELETE e" in DELETE_ORPHAN_ENTITIES_CYPHER
    assert "MATCH (d:Document {document_id: $document_id, kb_id: $kb_id})" in DELETE_DOCUMENT_CYPHER
    assert "DETACH DELETE d" in DELETE_DOCUMENT_CYPHER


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
