"""Neo4j 图谱健康度统计。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from app.core.config import get_settings

if TYPE_CHECKING:
    from neo4j import AsyncDriver


GRAPH_HEALTH_CYPHER = """
MATCH (e:Entity)
WHERE $kb_ids IS NULL OR ANY(x IN coalesce(e.kb_ids, []) WHERE x IN $kb_ids)
OPTIONAL MATCH (e)-[m:MENTIONED_IN]->()
WITH e, count(m) AS mention_count
RETURN count(e) AS entity_count,
       sum(CASE WHEN size(coalesce(e.aliases, [])) > 0 THEN 1 ELSE 0 END)
           AS alias_entity_count,
       sum(size(coalesce(e.aliases, []))) AS alias_count,
       sum(CASE WHEN mention_count = 0 THEN 1 ELSE 0 END)
           AS orphan_entity_count,
       sum(mention_count) AS mention_count,
       collect(e.type) AS entity_types
""".strip()

GRAPH_DOCUMENT_COUNT_CYPHER = """
MATCH (d:Document)
WHERE $kb_ids IS NULL OR d.kb_id IN $kb_ids
RETURN count(d) AS document_count
""".strip()

_COUNT_FIELDS = (
    "entity_count",
    "alias_entity_count",
    "alias_count",
    "orphan_entity_count",
    "mention_count",
    "document_count",
)


def _count(raw: Mapping[str, Any], key: str) -> int:
    value = raw.get(key, 0)
    try:
        integer = int(value or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"图谱健康度字段 {key} 不是整数") from exc
    if integer < 0:
        raise ValueError(f"图谱健康度字段 {key} 不能小于 0")
    return integer


def summarize_graph_health(raw: Mapping[str, Any]) -> dict[str, Any]:
    """从计数快照计算比例和可读状态。"""
    counts = {key: _count(raw, key) for key in _COUNT_FIELDS}
    entity_count = counts["entity_count"]
    alias_coverage = counts["alias_entity_count"] / entity_count if entity_count else 0.0
    orphan_rate = counts["orphan_entity_count"] / entity_count if entity_count else 0.0
    mentions_per_entity = counts["mention_count"] / entity_count if entity_count else 0.0
    if entity_count == 0:
        status = "empty"
    elif orphan_rate > 0.1 or alias_coverage == 0.0:
        status = "warning"
    else:
        status = "ok"

    type_counts = Counter(
        str(entity_type)
        for entity_type in (raw.get("entity_types") or [])
        if entity_type
    )
    return {
        **counts,
        "alias_coverage": round(alias_coverage, 4),
        "orphan_rate": round(orphan_rate, 4),
        "mentions_per_entity": round(mentions_per_entity, 4),
        "entity_type_counts": dict(sorted(type_counts.items())),
        "status": status,
    }


async def collect_graph_health(
    driver: AsyncDriver,
    *,
    kb_ids: list[str] | None = None,
) -> dict[str, Any]:
    """从 Neo4j 读取图谱计数并返回健康度快照。"""
    settings = get_settings()
    async with driver.session(database=settings.neo4j_database) as session:
        entity_result = await session.run(GRAPH_HEALTH_CYPHER, kb_ids=kb_ids)
        entity_record = await entity_result.single()
        document_result = await session.run(
            GRAPH_DOCUMENT_COUNT_CYPHER,
            kb_ids=kb_ids,
        )
        document_record = await document_result.single()
    raw = dict(entity_record) if entity_record else {}
    if document_record:
        raw.update(dict(document_record))
    return summarize_graph_health(raw)


__all__ = [
    "GRAPH_DOCUMENT_COUNT_CYPHER",
    "GRAPH_HEALTH_CYPHER",
    "collect_graph_health",
    "summarize_graph_health",
]
