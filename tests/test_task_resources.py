"""Celery TaskResources 生命周期测试。"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.mark.asyncio
async def test_task_resources_disposes_pg_engine_with_close_false(monkeypatch):
    from app.tasks import _resources

    mock_engine = MagicMock()
    mock_engine.dispose = AsyncMock()
    monkeypatch.setattr(
        _resources, "create_async_engine", MagicMock(return_value=mock_engine)
    )
    monkeypatch.setattr(
        _resources, "async_sessionmaker", MagicMock(return_value=MagicMock())
    )

    class FakeMilvusClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.close = MagicMock()

    class FakeNeo4jDriver:
        def __init__(self):
            self.close = AsyncMock()

    class FakeAsyncGraphDatabase:
        @staticmethod
        def driver(*args, **kwargs):
            return FakeNeo4jDriver()

    monkeypatch.setattr(
        _resources,
        "get_settings",
        lambda: SimpleNamespace(
            database_url="postgresql+asyncpg://u:p@127.0.0.1:5432/db",
            milvus_uri="http://127.0.0.1:19530",
            milvus_token=None,
            neo4j_uri="bolt://127.0.0.1:7687",
            neo4j_user="neo4j",
            neo4j_password="password",
            effective_database_schema="agenticcore_test",
        ),
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "pymilvus",
        SimpleNamespace(MilvusClient=FakeMilvusClient),
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "neo4j",
        SimpleNamespace(AsyncGraphDatabase=FakeAsyncGraphDatabase),
    )

    async with _resources.task_resources():
        pass

    mock_engine_call = _resources.create_async_engine.call_args
    assert mock_engine_call.kwargs["connect_args"] == {
        "ssl": False,
        "server_settings": {"search_path": '"agenticcore_test",public'},
    }
    assert mock_engine_call.kwargs["execution_options"] == {
        "schema_translate_map": {None: "agenticcore_test"}
    }
    mock_engine.dispose.assert_awaited_once_with(close=False)
