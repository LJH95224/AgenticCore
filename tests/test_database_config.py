"""PostgreSQL 数据库与 schema 配置契约测试。"""

import pytest
from pydantic import ValidationError

from app.core.config import Settings, validate_agenticcore_database_url


def test_settings_defaults_use_agenticcore_public_schema(monkeypatch) -> None:
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    settings = Settings(_env_file=None)

    assert settings.database_url.endswith("/agenticcore")
    assert settings.database_schema == "public"
    assert settings.test_database_schema == "agenticcore_test"
    assert settings.effective_database_schema == "public"


def test_test_database_url_selects_test_schema() -> None:
    settings = Settings(
        _env_file=None,
        TEST_DATABASE_URL="postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/agenticcore",
    )

    assert settings.effective_database_schema == "agenticcore_test"


def test_custom_production_schema_is_used_without_test_url(monkeypatch) -> None:
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    settings = Settings(_env_file=None, DATABASE_SCHEMA="agenticcore_runtime")

    assert settings.effective_database_schema == "agenticcore_runtime"


@pytest.mark.parametrize("field", ["DATABASE_SCHEMA", "TEST_DATABASE_SCHEMA"])
def test_schema_names_reject_sql_injection_shapes(field: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: "bad-schema;drop table"})


def test_test_database_url_must_use_agenticcore_database() -> None:
    validate_agenticcore_database_url(
        "postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/agenticcore"
    )

    with pytest.raises(ValueError, match="agenticcore"):
        validate_agenticcore_database_url(
            "postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/tyagent"
        )

    with pytest.raises(ValidationError, match="agenticcore"):
        Settings(
            _env_file=None,
            TEST_DATABASE_URL=(
                "postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/tyagent"
            ),
        )


def test_pg_execution_options_map_orm_to_effective_schema() -> None:
    from app.core.config import build_pg_execution_options

    settings = Settings(
        _env_file=None,
        TEST_DATABASE_URL=(
            "postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/agenticcore"
        ),
    )

    assert build_pg_execution_options(settings) == {
        "schema_translate_map": {None: "agenticcore_test"}
    }
