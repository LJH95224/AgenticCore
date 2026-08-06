"""数据库 engine kwargs 构造测试。"""

from types import SimpleNamespace

from sqlalchemy.pool import NullPool

from app.db.session import _build_engine_kwargs


def _settings():
    return SimpleNamespace(
        database_url="postgresql+asyncpg://u:p@127.0.0.1:5432/db",
        database_pool_size=7,
        database_max_overflow=11,
        database_pool_timeout=13,
        database_pool_recycle=1700,
        effective_database_schema="agenticcore_test",
    )


def test_build_engine_kwargs_uses_nullpool_in_test_mode():
    kwargs = _build_engine_kwargs(_settings(), in_test_mode=True)

    assert kwargs["poolclass"] is NullPool
    assert kwargs["connect_args"] == {
        "ssl": False,
        "server_settings": {"search_path": '"agenticcore_test",public'},
    }
    assert kwargs["execution_options"] == {
        "schema_translate_map": {None: "agenticcore_test"}
    }
    assert "pool_size" not in kwargs
    assert "max_overflow" not in kwargs
    assert "pool_pre_ping" not in kwargs


def test_build_engine_kwargs_uses_configured_pool_in_runtime_mode():
    kwargs = _build_engine_kwargs(_settings(), in_test_mode=False)

    assert kwargs["pool_pre_ping"] is True
    assert kwargs["pool_size"] == 7
    assert kwargs["max_overflow"] == 11
    assert kwargs["pool_timeout"] == 13
    assert kwargs["pool_recycle"] == 1700
    assert kwargs["connect_args"] == {
        "ssl": False,
        "server_settings": {"search_path": '"agenticcore_test",public'},
    }
    assert kwargs["execution_options"] == {
        "schema_translate_map": {None: "agenticcore_test"}
    }


def test_build_engine_kwargs_uses_public_schema_for_production():
    settings = _settings()
    settings.effective_database_schema = "public"

    kwargs = _build_engine_kwargs(settings, in_test_mode=False)

    assert kwargs["connect_args"]["server_settings"] == {
        "search_path": '"public",public'
    }
    assert kwargs["execution_options"] == {"schema_translate_map": {None: "public"}}
