"""SQLAlchemy 2.0 异步引擎与 Session 工厂。

仅使用一个全局 engine。生命周期由 FastAPI lifespan 控制：
- 应用启动时：create_all（直接建表，未引入 alembic）。
- 应用关闭时：engine.dispose()。

改造（测试环境稳定性）：
- 检测到 TEST_DATABASE_URL（即跑 pytest 集成测试）时，自动用 NullPool 替代默认池
- 原因：pytest-asyncio 每个用例独立 event loop，连接池里残留的 asyncpg 连接绑在
  前一个 loop 上，下个用例复用 → "Event loop is closed" / WinError 121 信号灯超时；
  fixture 末尾的 engine.dispose() 只能管"正常退出"，setup 中途异常就跳过 dispose
- NullPool：每次操作新建连接，操作结束立即断；不复用 → 不可能跨 loop
- 代价：每次 DB 操作多 50~200ms 握手；生产路径完全不受影响（只在 TEST_DATABASE_URL 存在时启用）
"""

import os
from collections.abc import AsyncIterator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from app.core.config import (
    build_pg_connect_args,
    build_pg_execution_options,
    get_settings,
)

_settings = get_settings()


def _build_engine_kwargs(settings, *, in_test_mode: bool) -> dict:
    """构造 SQLAlchemy AsyncEngine 参数，便于单测连接池配置。"""
    kwargs: dict = {
        "echo": False,
        "future": True,
        "connect_args": build_pg_connect_args(settings),
        "execution_options": build_pg_execution_options(settings),
    }
    if in_test_mode:
        kwargs["poolclass"] = NullPool
    else:
        kwargs.update(
            {
                "pool_pre_ping": True,
                "pool_size": settings.database_pool_size,
                "max_overflow": settings.database_max_overflow,
                "pool_timeout": settings.database_pool_timeout,
                "pool_recycle": settings.database_pool_recycle,
            }
        )
    return kwargs


# 测试环境强制 NullPool（见模块 docstring 第二段）
_in_test_mode = bool(os.getenv("TEST_DATABASE_URL"))
_engine_kwargs = _build_engine_kwargs(_settings, in_test_mode=_in_test_mode)

engine: AsyncEngine = create_async_engine(
    _settings.database_url,
    **_engine_kwargs,
)


async def ensure_database_schema() -> None:
    """幂等创建当前进程使用的 PostgreSQL schema。"""
    schema = _settings.effective_database_schema
    quoted_schema = f'"{schema}"'
    async with engine.begin() as conn:
        await conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {quoted_schema}"))

# expire_on_commit=False：避免 commit 后 ORM 对象属性被过期
# （在异步场景下访问过期属性会触发隐式 IO，体验很糟糕）
AsyncSessionLocal: async_sessionmaker[AsyncSession] = async_sessionmaker(
    bind=engine,
    expire_on_commit=False,
    class_=AsyncSession,
)


async def get_db_session() -> AsyncIterator[AsyncSession]:
    """FastAPI 依赖：按请求维度提供一个 AsyncSession，并在请求结束时关闭。"""
    async with AsyncSessionLocal() as session:
        yield session
