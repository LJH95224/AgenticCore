"""真实 PostgreSQL schema 隔离回归测试。"""

import pytest
from sqlalchemy import text

from tests.conftest import _create_all_with_retry, skip_without_db


@skip_without_db
@pytest.mark.asyncio
async def test_test_schema_rebuild_does_not_modify_public_schema() -> None:
    """测试 fixture 重建 ORM 表时不得清空开发 schema 或其中的 KB。"""
    from app.db.session import engine

    async with engine.connect() as conn:
        before_tables = await conn.execute(
            text(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                ORDER BY table_name
                """
            )
        )
        before_table_names = tuple(row[0] for row in before_tables)
        if await conn.scalar(text("SELECT to_regclass('public.knowledge_bases')")):
            before_kb_names = tuple(
                row[0]
                for row in await conn.execute(
                    text("SELECT name FROM public.knowledge_bases ORDER BY name")
                )
            )
        else:
            before_kb_names = ()

    await _create_all_with_retry(engine)

    async with engine.connect() as conn:
        after_tables = await conn.execute(
            text(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                ORDER BY table_name
                """
            )
        )
        after_table_names = tuple(row[0] for row in after_tables)
        if await conn.scalar(text("SELECT to_regclass('public.knowledge_bases')")):
            after_kb_names = tuple(
                row[0]
                for row in await conn.execute(
                    text("SELECT name FROM public.knowledge_bases ORDER BY name")
                )
            )
        else:
            after_kb_names = ()
        test_table_names = tuple(
            row[0]
            for row in await conn.execute(
                text(
                    """
                    SELECT table_name
                    FROM information_schema.tables
                    WHERE table_schema = 'agenticcore_test'
                    ORDER BY table_name
                    """
                )
            )
        )

    assert after_table_names == before_table_names
    assert after_kb_names == before_kb_names
    assert test_table_names
