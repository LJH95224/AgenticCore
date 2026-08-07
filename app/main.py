"""FastAPI 应用主入口。

启动方式：
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

设计说明：
- 使用 lifespan 替代已废弃的 on_event 钩子，集中管理资源生命周期。
- 开发/测试启动时 create_all 建表（仅包含已显式导入的模型）；生产/预发布由 Alembic 预先完成迁移。
  按新版 PRD，knowledge_chunks 由 Milvus 管理（详见 §3.5），不在 PostgreSQL 建表。
- 3.5 阶段：lifespan 启动时初始化 Milvus（连接 + 幂等建库 + load），关闭时释放。
- 3.6 阶段：lifespan 启动时初始化 Neo4j（连接 + 验证 + 幂等建约束），关闭时释放。
"""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import bindparam, text

from app.api.exceptions import register_exception_handlers
from app.api.v2.router import router as v2_router
from app.core.config import Settings, get_settings
from app.core.logging import setup_logging
from app.db.session import engine, ensure_database_schema
from app.kg import close_neo4j, init_neo4j

# 必须导入模型才能让 Base.metadata 感知到它们（PRD §5.2、§5.3）。
from app.models import (  # noqa: F401
    AgentTrace,
    ChatMessage,
    ChatSession,
    EvalTask,
    KbFile,
    KnowledgeBase,
)
from app.models.base import Base
from app.rag import close_milvus, init_milvus

logger = logging.getLogger(__name__)

_FORMAL_ALEMBIC_ONLY_ENVS = frozenset({"production", "prod", "staging"})


_V2_COMPAT_COLUMNS: dict[str, dict[str, str]] = {
    "knowledge_bases": {
        "retrieval_config": "JSONB",
        "doc_metadata_schema": "JSONB",
        # P1.9（2026-06-23 收尾）：KB 删除补偿状态
        "updated_at": "TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL",
        "cleanup_retry_count": "INTEGER DEFAULT 0 NOT NULL",
    },
    "kb_files": {
        "doc_metadata": "JSONB",
        "summary_brief": "TEXT",
        # baseline_v2（2026-06-22）：processing 心跳锚点
        "updated_at": "TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL",
        # P1.9（2026-06-23）：KB 删除补偿状态
        "cleanup_retry_count": "INTEGER DEFAULT 0 NOT NULL",
    },
}


def _should_bootstrap_database(settings: Settings) -> bool:
    """判断是否允许应用启动期创建或补齐 PostgreSQL 表结构。

    开发和测试保留 create_all 兜底；正式/预发布环境必须在应用启动前完成
    `alembic upgrade head`，避免服务进程隐式修改数据库结构。
    """
    app_env = settings.app_env.strip().lower()
    if (
        app_env in _FORMAL_ALEMBIC_ONLY_ENVS
        and settings.database_bootstrap_mode != "alembic_only"
    ):
        raise RuntimeError(
            "正式环境必须设置 DATABASE_BOOTSTRAP_MODE=alembic_only，"
            "并在启动前执行 alembic upgrade head"
        )
    return settings.database_bootstrap_mode == "create_all"


def _build_v2_compat_alter_sql(existing: dict[str, set[str]]) -> list[str]:
    """根据当前 PG 表结构生成兼容补列 SQL。

    历史背景：升级期项目尚未引入 Alembic，`create_all` 只能建新表、
    不能给旧表补列，所以临时硬编码了这套兼容补丁。

    现状：项目已引入 Alembic（详见 alembic/），
    新增列 / schema 变更**统一走 `alembic revision --autogenerate` + `upgrade head`**。
    **但只要 _V2_COMPAT_COLUMNS 还在用，新增列就必须同步登记到这里**（参见
    tests/test_v2_t0.py 的 test_v2_compat_migration_allows_orm_query_on_legacy_v1_5_tables
    —— 它的存在就是为了验证「旧 V1.5 库 + boot 期补列」能让 ORM SELECT 通过）。
    下个版本周期统一切到 alembic upgrade head 后，本函数可以彻底删除。
    """
    statements: list[str] = []
    for table_name, columns in _V2_COMPAT_COLUMNS.items():
        existing_columns = existing.get(table_name)
        if existing_columns is None:
            continue
        for column_name, column_type in columns.items():
            if column_name not in existing_columns:
                statements.append(
                    f"ALTER TABLE {table_name} "
                    f"ADD COLUMN IF NOT EXISTS {column_name} {column_type}"
                )
    return statements


async def _ensure_v2_compat_columns() -> None:
    """启动期幂等补齐新增 PG 列，兼容旧数据库。"""
    schema = get_settings().effective_database_schema
    table_names = tuple(_V2_COMPAT_COLUMNS)
    async with engine.begin() as conn:
        rows = await conn.execute(
            text(
                """
                SELECT table_name, column_name
                FROM information_schema.columns
                WHERE table_schema = :table_schema
                  AND table_name IN :table_names
                """
            ).bindparams(bindparam("table_names", expanding=True)),
            {"table_schema": schema, "table_names": list(table_names)},
        )
        existing: dict[str, set[str]] = {name: set() for name in table_names}
        for table_name, column_name in rows:
            existing.setdefault(table_name, set()).add(column_name)

        statements = _build_v2_compat_alter_sql(existing)
        for sql in statements:
            await conn.execute(text(sql))

    if statements:
        logger.info("V2 兼容字段迁移完成：%s", "; ".join(statements))


async def _create_all_with_retry(max_attempts: int = 10) -> None:
    """启动时 create_all + 重试机制。

    背景：docker compose up -d 后 PG 容器进程虽然马上有了，但 PG 数据库内部
    还在做 startup recovery，此时连接会被拒绝（SQLSTATE 57P03 "the database
    system is starting up"）。容器健康检查通过前 uvicorn 启动太早就会撞上。

    重试 10 次 × 2s 间隔 = 给 PG 最多 20s 启动时间，覆盖绝大多数场景。
    每次重试前 dispose 一下连接池，避免复用挂掉的连接。

    定位说明（B M-01 引入 Alembic 之后）：本函数仅作**开发态兜底**——
    - 测试环境：pytest fixture 起干净库时 create_all 比走 Alembic 快得多
    - 旧库：与 _ensure_compat_columns 配合无痛升级
    生产 / 正式部署请走 `alembic upgrade head`（详见 README.md §2.5），不要依赖本函数。
    """
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            # Schema 创建与建表共用同一套 PG 启动重试，避免数据库刚启动时漏掉 schema。
            await ensure_database_schema()
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            return
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            # 只对"PG 启动中"这一种错误重试；其它错误（认证失败、库不存在等）直接抛
            if "starting up" not in msg and "cannotconnectnowerror" not in msg.replace(
                " ", ""
            ).lower():
                raise
            last_err = e
            if attempt < max_attempts:
                logger.warning(
                    "PG 还在启动中（第 %d/%d 次重试，2s 后再试）: %s",
                    attempt,
                    max_attempts,
                    e,
                )
                await asyncio.sleep(2)
                try:
                    await engine.dispose()
                except Exception:  # noqa: BLE001
                    pass
    raise last_err  # type: ignore[misc]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动建表 + 初始化 Milvus + Neo4j；关闭时反向释放。"""
    settings = get_settings()
    setup_logging(debug=settings.app_debug)

    logger.info("应用启动 env=%s debug=%s", settings.app_env, settings.app_debug)

    if _should_bootstrap_database(settings):
        # 开发态兜底；正式环境必须先由部署流程执行 alembic upgrade head。
        # 带 PG 启动期重试，规避 docker compose 刚拉起 PG 还在 startup recovery 的窗口。
        await _create_all_with_retry()
        await _ensure_v2_compat_columns()
        logger.info("数据库表初始化完成 mode=%s", settings.database_bootstrap_mode)
    else:
        logger.info(
            "跳过启动期数据库建表与兼容补列 mode=%s，请确认已执行 alembic upgrade head",
            settings.database_bootstrap_mode,
        )

    # Milvus 初始化（同步调用，启动期 < 1s 可接受）
    # 失败会抛 RuntimeError，应用直接挂掉 —— 这是符合 fail-fast 原则的
    init_milvus()

    # Neo4j 初始化（异步，含 verify_connectivity + 幂等建约束）
    await init_neo4j()

    yield

    # 关闭顺序：反向释放 —— Neo4j → Milvus → PG
    await close_neo4j()
    close_milvus()
    await engine.dispose()
    logger.info("应用已停止")


def create_app() -> FastAPI:
    """应用工厂。"""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        description="AgenticCore - 智能体后端引擎",
        version="0.1.0",
        lifespan=lifespan,
    )

    cors_origins = [
        origin.strip()
        for origin in settings.cors_allow_origins.split(",")
        if origin.strip()
    ]
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=settings.cors_allow_credentials,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # PRD §7.1：统一响应格式（BusinessError / HTTPException / 校验失败 / 未捕获异常
    # 全部翻译成 {code, message, data}），SSE 流式响应不二次包装
    register_exception_handlers(app)

    # 路由挂载
    app.include_router(v2_router)

    # 健康检查
    @app.get("/health", tags=["健康检查"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
