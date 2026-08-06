"""pytest 全局夹具。

集成测试依赖真实 PostgreSQL（通过 TEST_DATABASE_URL）。
LLM 单元测试使用 mock，不依赖网络 / 环境变量。

改造（2026-06-11）：
- 新增 `pg_client` fixture：跳过 lifespan 里的 Milvus / Neo4j 初始化，只接 PG ——
  SES-01~06 / chat_service 这类不依赖 LLM / Milvus / Neo4j 的集成测试改用这个，
  速度从 ~10s/case 降到 ~1s/case
- 原 `client` fixture 保留给真正需要 Milvus + Neo4j + LLM 的端到端测试（test_chat_stream）
- 不在全局切换 Windows asyncio 事件循环策略：subprocess 测试（script_runner）
  必须用 ProactorEventLoop，全局切到 SelectorEventLoop 会导致它们 NotImplementedError
"""

import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.core.config import validate_agenticcore_database_url


# ────────────── 自动加载 .env ──────────────
# pytest 进程启动时，pydantic-settings 还没初始化，conftest 里裸 os.getenv 读不到 .env
# 这里手动解析项目根的 .env，把变量塞进 os.environ，让所有走 os.getenv 的代码也能拿到
def _load_dotenv_into_environ() -> None:
    """从项目根的 .env 加载键值到 os.environ；已存在的环境变量不覆盖。"""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        # shell 已经 export 的优先（方便临时切库），只补齐缺失的
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv_into_environ()


# ────────────── 路由内省辅助 ──────────────
# FastAPI 0.138+ 在父 router/app.routes 里登记 `_IncludedRouter`（include_router 挂上来的
# 子路由），这类对象没有 `.path` 也没有 `.routes`，必须从 `.original_router.routes`
# 递归下钻，再把外层 `.include_context.prefix` 拼回去，才能拿到真实的端点路径。
def collect_route_paths(router_or_app) -> list[str]:
    """递归收集 router / app 下所有挂载路由的 path（含 include_router 的 prefix）。

    支持的节点形态：
    * `Route` / `APIRoute` —— 有 `.path`，直接收集
    * `APIRouter` / `FastAPI` —— 没有 `.path`，递归 `.routes`
    * `_IncludedRouter`（FastAPI 0.138+）—— 走 `.original_router` + `.include_context.prefix`
    """
    paths: list[str] = []
    seen: set[int] = set()

    def _walk(node, prefix: str = "") -> None:
        node_id = id(node)
        if node_id in seen:
            return
        seen.add(node_id)

        # _IncludedRouter：拼前缀后递归进原始子 router
        original = getattr(node, "original_router", None)
        include_ctx = getattr(node, "include_context", None)
        if original is not None and include_ctx is not None:
            sub_prefix = prefix + getattr(include_ctx, "prefix", "")
            _walk(original, sub_prefix)
            return

        # 普通容器（APIRouter / FastAPI）：直接展开 routes，无额外前缀
        sub_routes = getattr(node, "routes", None)
        if sub_routes is None:
            return
        for r in sub_routes:
            path = getattr(r, "path", None)
            if path is not None:
                paths.append(prefix + path)
                continue
            # 没有 path 的子节点继续递归（_IncludedRouter / 嵌套 APIRouter）
            _walk(r, prefix)

    _walk(router_or_app)
    return paths


# ────────────── 集成测试 DB 相关 ──────────────

# 优先使用显式测试 URL，再回退到应用 URL；两者都未配置时使用统一开发库，
# 测试通过独立 schema 隔离，不再依赖 tyagent_test 数据库。
TEST_DATABASE_URL = (
    os.getenv("TEST_DATABASE_URL")
    or os.getenv("DATABASE_URL")
    or "postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/agenticcore"
)
HAS_DB = bool(TEST_DATABASE_URL)

if HAS_DB:
    validate_agenticcore_database_url(TEST_DATABASE_URL)
    os.environ.setdefault("TEST_DATABASE_SCHEMA", "agenticcore_test")
    os.environ["TEST_DATABASE_URL"] = TEST_DATABASE_URL
    os.environ["DATABASE_URL"] = TEST_DATABASE_URL
os.environ["APP_DEBUG"] = "false"
# 单元测试会 patch LiteLLM 调用，但业务配置仍要求模型名存在；占位值不会发起外部请求。
os.environ.setdefault("LITELLM_MODEL", "test/mock-model")


skip_without_db = pytest.mark.skipif(
    not HAS_DB,
    reason="需要 TEST_DATABASE_URL 或 DATABASE_URL（指向一个可用的 PostgreSQL 测试库）",
)


# ────────────── 集成测试连接重试 ──────────────


async def _create_all_with_retry(engine, max_attempts: int = 2) -> None:
    """fixture setup 时 drop_all + create_all，带轻量重试。

    2026-06-11 起 PG 已搬到本地 docker-compose（127.0.0.1:5432），网络稳定。
    仍保留 2 次重试作为容器刚启动 / 偶发抖动的兜底，开发体验更顺。
    """
    import asyncio

    from app.db.session import ensure_database_schema
    from app.models.base import Base

    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            await ensure_database_schema()
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.drop_all)
                await conn.run_sync(Base.metadata.create_all)
            return
        except (OSError, TimeoutError) as e:
            last_err = e
            if attempt < max_attempts:
                import logging

                logging.getLogger(__name__).warning(
                    "PG 连接失败（第 %d/%d 次，等 1s 重试）: %r",
                    attempt,
                    max_attempts,
                    e,
                )
                await asyncio.sleep(1)
            try:
                await engine.dispose()
            except Exception:  # noqa: BLE001
                pass
    raise last_err  # type: ignore[misc]


# ────────────── client fixtures ──────────────


@pytest_asyncio.fixture
async def client() -> AsyncIterator[AsyncClient]:
    """重型 client：跑 lifespan（含 Milvus + Neo4j 初始化）。

    适用于：真正需要端到端走 RAG/KG/LLM 的测试，如 test_chat_stream。
    其他纯 PG 集成测试请用 `pg_client` 节省时间。
    """
    if not HAS_DB:
        pytest.skip("需要 TEST_DATABASE_URL")

    from app.db.session import engine
    from app.main import app

    await _create_all_with_retry(engine)

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            async with app.router.lifespan_context(app):
                yield ac
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def pg_client() -> AsyncIterator[AsyncClient]:
    """轻量 client：跳过 lifespan 里的 Milvus / Neo4j 初始化，只接 PG。

    适用：SES-01~06 / chat_service / kb_files 等纯 PG 业务集成测试。

    工作原理：用 monkeypatch 把 init_milvus / init_neo4j（及 close_*）替换成
    no-op，再走 lifespan_context —— 这样 PG 建表 + handler 注册仍然完成，
    但完全不会去连远程 Milvus / Neo4j，集成测试速度从 ~10s/case 降到 ~1s/case。

    用例结束时 engine.dispose() 强制释放连接池，避免下个用例复用旧 asyncpg 连接
    导致 "Event loop is closed" / "信号灯超时" 等跨 event loop 错误（Windows 上
    pytest-asyncio 每个用例 close 自己的 event loop，连接池里旧连接绑在前一个
    loop 上）。
    """
    if not HAS_DB:
        pytest.skip("需要 TEST_DATABASE_URL")

    from app.db.session import engine
    from app.main import app

    await _create_all_with_retry(engine)

    # monkeypatch 掉 Milvus / Neo4j 的 init / close（lifespan 里调它们）
    import app.main as main_mod

    async def _noop_async():
        return None

    def _noop_sync():
        return None

    original_init_milvus = main_mod.init_milvus
    original_close_milvus = main_mod.close_milvus
    original_init_neo4j = main_mod.init_neo4j
    original_close_neo4j = main_mod.close_neo4j

    main_mod.init_milvus = _noop_sync
    main_mod.close_milvus = _noop_sync
    main_mod.init_neo4j = _noop_async
    main_mod.close_neo4j = _noop_async

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            async with app.router.lifespan_context(app):
                yield ac
    finally:
        # 恢复原函数
        main_mod.init_milvus = original_init_milvus
        main_mod.close_milvus = original_close_milvus
        main_mod.init_neo4j = original_init_neo4j
        main_mod.close_neo4j = original_close_neo4j
        # 强制释放 asyncpg 连接池：pytest-asyncio 每个用例独立 event loop，
        # 不 dispose 的话下次用例会复用绑在旧 loop 上的连接 → 信号灯超时
        await engine.dispose()


@pytest_asyncio.fixture
async def kb_client() -> AsyncIterator[AsyncClient]:
    """KB 集成 client：真 PG + 真 Milvus，跳过 Neo4j。

    适用：S2 KB CRUD 集成测试（KB-01 真建 Collection、KB-05 真 drop Collection）。
    与 pg_client 的差异：保留 Milvus init/close，只 monkeypatch 掉 Neo4j。

    用例结束时除 engine.dispose() 外，还会清理本测产生的 KB Collection
    （以 `kb_` 开头的临时 Collection）—— 避免污染 Milvus 实例。
    """
    if not HAS_DB:
        pytest.skip("需要 TEST_DATABASE_URL")

    from app.db.session import engine
    from app.main import app
    await _create_all_with_retry(engine)

    # 只 monkeypatch Neo4j（S5 才接通），保留 Milvus
    import app.main as main_mod

    async def _noop_async():
        return None

    original_init_neo4j = main_mod.init_neo4j
    original_close_neo4j = main_mod.close_neo4j
    main_mod.init_neo4j = _noop_async
    main_mod.close_neo4j = _noop_async

    # 记录测试开始前已存在的 KB Collection（避免误删用户数据）
    pre_existing_kb_collections: set[str] = set()
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            async with app.router.lifespan_context(app):
                # lifespan 已经 init_milvus，可拿 client 记录初始状态
                try:
                    from app.rag.milvus_client import get_milvus_client
                    from app.rag.naming import is_kb_collection_name

                    milvus_client = get_milvus_client()
                    for name in milvus_client.list_collections():
                        if is_kb_collection_name(name):
                            pre_existing_kb_collections.add(name)
                except Exception:  # noqa: BLE001
                    # Milvus 不可达时让 lifespan 抛错，不要在 fixture 里掩盖
                    pass

                yield ac

                # 用例结束后清理本测期间新增的 KB Collection
                try:
                    from app.rag.milvus_client import get_milvus_client
                    from app.rag.naming import is_kb_collection_name

                    milvus_client = get_milvus_client()
                    for name in milvus_client.list_collections():
                        if (
                            is_kb_collection_name(name)
                            and name not in pre_existing_kb_collections
                        ):
                            try:
                                milvus_client.drop_collection(name)
                            except Exception:  # noqa: BLE001
                                pass
                except Exception:  # noqa: BLE001
                    pass
    finally:
        main_mod.init_neo4j = original_init_neo4j
        main_mod.close_neo4j = original_close_neo4j
        await engine.dispose()


@pytest.fixture(autouse=True)
def _reload_settings_cache():
    """每次测试清空 Settings 缓存，避免环境变量污染。"""
    from app.core.config import get_settings

    get_settings.cache_clear()


# ────────────── LLM 测试相关辅助 ──────────────


@pytest.fixture
def mock_env_vars():
    """在测试中临时设置 LLM 环境变量并重新加载 Settings。

    用法：
        def test_foo(mock_env_vars):
            mock_env_vars(LITELLM_MODEL="deepseek/deepseek-chat", ...)
    """
    from app.core.config import get_settings

    original_values: dict[str, str | None] = {}

    def _apply(**kwargs):
        for k, v in kwargs.items():
            if k not in original_values:
                original_values[k] = os.environ.get(k)
            os.environ[k] = str(v) if v is not None else ""
        get_settings.cache_clear()

    yield _apply

    # 清理：只恢复本 fixture 改过的 key，避免污染其它测试依赖的 LITELLM_* 默认环境
    for k, original in original_values.items():
        if original is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = original
    get_settings.cache_clear()
