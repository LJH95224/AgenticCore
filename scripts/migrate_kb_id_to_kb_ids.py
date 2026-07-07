"""一次性迁移：将存量 Entity 节点的 kb_id 单值转为 kb_ids 数组（R-15）。

使用方法：
    uv run python -m scripts.migrate_kb_id_to_kb_ids

幂等：已迁移的 Entity（kb_ids 已存在、kb_id 已移除）会被跳过。
"""
import asyncio
import logging

from app.core.config import get_settings
from app.kg.neo4j_client import close_neo4j, get_neo4j_driver, init_neo4j

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MIGRATE_CYPHER = """
MATCH (e:Entity)
WHERE e.kb_id IS NOT NULL AND e.kb_ids IS NULL
SET e.kb_ids = [e.kb_id]
REMOVE e.kb_id
RETURN count(e) AS migrated
""".strip()


async def main() -> None:
    await init_neo4j()
    driver = get_neo4j_driver()
    settings = get_settings()
    async with driver.session(database=settings.neo4j_database) as sess:
        result = await sess.run(MIGRATE_CYPHER)
        record = await result.single()
        migrated = record["migrated"] if record else 0
        logger.info("迁移完成：共 %d 个 Entity 从 kb_id 转为 kb_ids", migrated)
    await close_neo4j()


if __name__ == "__main__":
    asyncio.run(main())
