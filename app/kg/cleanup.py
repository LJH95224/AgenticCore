"""Neo4j 图谱清理工具。"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neo4j import AsyncDriver

logger = logging.getLogger(__name__)

REMOVE_DOCUMENT_ID_FROM_ENTITIES_CYPHER = """
MATCH (e:Entity)
WHERE $document_id IN e.document_ids
SET e.document_ids = [x IN e.document_ids WHERE x <> $document_id]
""".strip()

DELETE_DOCUMENT_CYPHER = """
MATCH (d:Document {document_id: $document_id, kb_id: $kb_id})
DETACH DELETE d
""".strip()

DELETE_ORPHAN_ENTITIES_CYPHER = """
MATCH (e:Entity)
WHERE NOT (e)-[:MENTIONED_IN]->(:Document)
DETACH DELETE e
""".strip()


# ──────────────────── KB 级清理（R-15 修复）────────────────────
# 与文件级清理同款"摘除 + 删孤立"模式，但维度从 document_id 扩展到 kb_id。
# Document.kb_id 保持单值（一个文档只属于一个 KB），直接按 kb_id 删；
# Entity.kb_ids 是数组（跨 KB 共享），摘除该 kb_id 后，仅删彻底孤立的 Entity。

DELETE_DOCUMENTS_BY_KB_CYPHER = """
MATCH (d:Document {kb_id: $kb_id})
DETACH DELETE d
""".strip()

REMOVE_KB_ID_FROM_ENTITIES_CYPHER = """
MATCH (e:Entity)
WHERE $kb_id IN coalesce(e.kb_ids, [])
SET e.kb_ids = [x IN coalesce(e.kb_ids, []) WHERE x <> $kb_id]
""".strip()

DELETE_ORPHAN_ENTITIES_AFTER_KB_CYPHER = """
MATCH (e:Entity)
WHERE coalesce(e.kb_ids, []) = [] AND NOT (e)-[:MENTIONED_IN]->(:Document)
DETACH DELETE e
""".strip()


async def remove_kb_from_graph(
    *,
    driver: "AsyncDriver",
    kb_id: str,
    database: str,
) -> None:
    """删除整个 KB 在图谱中的残留，保留仍被其他 KB 引用的共享 Entity。

    顺序：
    1. 删除该 KB 的所有 Document 节点（及其 MENTIONED_IN 关系）。
    2. 从所有 Entity.kb_ids 中摘除当前 kb_id（保留共享 Entity）。
    3. 删除已经没有任何 KB 引用、也没有任何 Document 指向的孤立 Entity。

    函数幂等：Document/Entity 不存在时 Cypher MATCH 无结果直接跳过。
    """
    async with driver.session(database=database) as sess:
        await sess.run(DELETE_DOCUMENTS_BY_KB_CYPHER, kb_id=kb_id)
        await sess.run(REMOVE_KB_ID_FROM_ENTITIES_CYPHER, kb_id=kb_id)
        await sess.run(DELETE_ORPHAN_ENTITIES_AFTER_KB_CYPHER)

    logger.info("Neo4j KB 图谱已清理 kb_id=%s", kb_id)


async def remove_document_from_graph(
    *,
    driver: "AsyncDriver",
    document_id: str,
    kb_id: str,
    database: str,
) -> None:
    """删除单个 Document 及其图谱残留，保留仍被其他文档引用的共享 Entity。

    顺序：
    1. 从 Entity.document_ids 中移除当前 document_id。
    2. 删除当前 Document 节点及其 MENTIONED_IN 关系。
    3. 删除已经没有任何 Document 指向的孤立 Entity。

    函数幂等：Document 不存在或 Entity 不存在时，Cypher MATCH 无结果直接跳过。
    """
    async with driver.session(database=database) as sess:
        await sess.run(
            REMOVE_DOCUMENT_ID_FROM_ENTITIES_CYPHER,
            document_id=document_id,
        )
        await sess.run(
            DELETE_DOCUMENT_CYPHER,
            document_id=document_id,
            kb_id=kb_id,
        )
        await sess.run(DELETE_ORPHAN_ENTITIES_CYPHER)

    logger.info("Neo4j 文件图谱已清理 kb_id=%s document_id=%s", kb_id, document_id)
