"""P6-05 数据库启动迁移策略测试。"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.config import Settings
from app.main import _should_bootstrap_database


def test_database_bootstrap_defaults_to_create_all_for_development() -> None:
    settings = Settings(_env_file=None)

    assert settings.database_bootstrap_mode == "create_all"
    assert _should_bootstrap_database(settings) is True


def test_explicit_alembic_only_skips_startup_schema_mutation() -> None:
    settings = Settings(
        _env_file=None,
        DATABASE_BOOTSTRAP_MODE="alembic_only",
    )

    assert _should_bootstrap_database(settings) is False


@pytest.mark.parametrize("app_env", ["production", "prod", "staging", "PRODUCTION"])
def test_formal_environment_rejects_create_all_mode(app_env: str) -> None:
    settings = Settings(
        _env_file=None,
        APP_ENV=app_env,
        DATABASE_BOOTSTRAP_MODE="create_all",
    )

    with pytest.raises(RuntimeError, match="DATABASE_BOOTSTRAP_MODE=alembic_only"):
        _should_bootstrap_database(settings)


def test_formal_environment_accepts_alembic_only_mode() -> None:
    settings = Settings(
        _env_file=None,
        APP_ENV="production",
        DATABASE_BOOTSTRAP_MODE="alembic_only",
    )

    assert _should_bootstrap_database(settings) is False


@pytest.mark.asyncio
async def test_lifespan_skips_schema_bootstrap_in_alembic_only_mode(monkeypatch) -> None:
    import app.main as main_module

    settings = Settings(
        _env_file=None,
        APP_ENV="production",
        DATABASE_BOOTSTRAP_MODE="alembic_only",
    )
    create_all = AsyncMock()
    compat_columns = AsyncMock()
    init_neo4j = AsyncMock()
    close_neo4j = AsyncMock()
    dispose = AsyncMock()

    monkeypatch.setattr(main_module, "get_settings", lambda: settings)
    monkeypatch.setattr(main_module, "_create_all_with_retry", create_all)
    monkeypatch.setattr(main_module, "_ensure_v2_compat_columns", compat_columns)
    monkeypatch.setattr(main_module, "init_milvus", MagicMock())
    monkeypatch.setattr(main_module, "close_milvus", MagicMock())
    monkeypatch.setattr(main_module, "init_neo4j", init_neo4j)
    monkeypatch.setattr(main_module, "close_neo4j", close_neo4j)
    fake_engine = MagicMock()
    fake_engine.dispose = dispose
    monkeypatch.setattr(main_module, "engine", fake_engine)

    async with main_module.lifespan(main_module.app):
        pass

    create_all.assert_not_awaited()
    compat_columns.assert_not_awaited()
    init_neo4j.assert_awaited_once()
    close_neo4j.assert_awaited_once()
    dispose.assert_awaited_once()
