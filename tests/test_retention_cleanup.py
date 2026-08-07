"""P6-04 Trace/Analytics/评估任务保留期清理测试。"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from app.core.config import Settings


def test_retention_cleanup_settings_have_safe_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.trace_retention_days == 90
    assert settings.analytics_retention_days == 90
    assert settings.eval_retention_days == 365
    assert settings.retention_cleanup_enable is True
    assert settings.retention_cleanup_interval_s == 86400
    assert settings.retention_cleanup_batch_size == 1000


def test_retention_cleanup_settings_can_be_overridden() -> None:
    settings = Settings(
        _env_file=None,
        TRACE_RETENTION_DAYS="30",
        ANALYTICS_RETENTION_DAYS="180",
        EVAL_RETENTION_DAYS="730",
        RETENTION_CLEANUP_ENABLE="false",
        RETENTION_CLEANUP_INTERVAL_S="3600",
        RETENTION_CLEANUP_BATCH_SIZE="250",
    )

    assert settings.trace_retention_days == 30
    assert settings.analytics_retention_days == 180
    assert settings.eval_retention_days == 730
    assert settings.retention_cleanup_enable is False
    assert settings.retention_cleanup_interval_s == 3600
    assert settings.retention_cleanup_batch_size == 250


def test_retention_models_have_created_at_indexes() -> None:
    from app.models.agent_trace import AgentTrace
    from app.models.eval_task import EvalTask
    from app.models.query_analytics import QueryAnalytics

    assert AgentTrace.__table__.columns["created_at"].index is True
    assert QueryAnalytics.__table__.columns["created_at"].index is True
    assert EvalTask.__table__.columns["created_at"].index is True


def test_retention_cleanup_task_is_registered_and_scheduled() -> None:
    from app.tasks import celery_app

    assert "app.tasks.retention_cleanup_task.purge_expired_observability" in celery_app.tasks
    assert "purge-expired-observability" in celery_app.conf.beat_schedule

    entry = celery_app.conf.beat_schedule["purge-expired-observability"]
    assert entry["task"] == "app.tasks.retention_cleanup_task.purge_expired_observability"
    assert entry["schedule"].run_every.total_seconds() == 86400


@pytest.mark.asyncio
async def test_delete_expired_rows_processes_batches_until_empty() -> None:
    from app.models.agent_trace import AgentTrace
    from app.tasks.retention_cleanup_task import _delete_expired_rows

    first_batch = [uuid4(), uuid4()]

    class _ScalarResult:
        def __init__(self, values):
            self.values = values

        def scalars(self):
            return self

        def all(self):
            return self.values

    class _DeleteResult:
        rowcount = len(first_batch)

    class _FakeSession:
        def __init__(self):
            self.results = [_ScalarResult(first_batch), _DeleteResult(), _ScalarResult([])]

        async def execute(self, _statement):
            return self.results.pop(0)

    deleted = await _delete_expired_rows(
        _FakeSession(),
        AgentTrace,
        datetime.now(UTC),
        batch_size=2,
    )

    assert deleted == 2


@pytest.mark.asyncio
async def test_retention_cleanup_skips_when_disabled(monkeypatch) -> None:
    from app.tasks import retention_cleanup_task

    settings = MagicMock(retention_cleanup_enable=False)
    monkeypatch.setattr(retention_cleanup_task, "get_settings", lambda: settings)
    delete_expired = AsyncMock()
    monkeypatch.setattr(retention_cleanup_task, "_delete_expired_rows", delete_expired)

    result = await retention_cleanup_task._main()

    assert result == {
        "skipped": True,
        "trace_deleted": 0,
        "analytics_deleted": 0,
        "eval_deleted": 0,
    }
    delete_expired.assert_not_awaited()


@pytest.mark.asyncio
async def test_retention_cleanup_deletes_observability_and_eval_in_one_task(monkeypatch) -> None:
    from app.tasks import retention_cleanup_task

    settings = MagicMock(
        retention_cleanup_enable=True,
        trace_retention_days=30,
        analytics_retention_days=180,
        eval_retention_days=365,
        retention_cleanup_batch_size=250,
    )
    monkeypatch.setattr(retention_cleanup_task, "get_settings", lambda: settings)

    session = MagicMock()
    session.commit = AsyncMock()
    resources = MagicMock()

    @asynccontextmanager
    async def db_context():
        yield session

    @asynccontextmanager
    async def resources_context():
        yield resources

    resources.db = db_context
    monkeypatch.setattr(retention_cleanup_task, "task_resources", resources_context)

    delete_expired = AsyncMock(side_effect=[3, 5, 7])
    monkeypatch.setattr(retention_cleanup_task, "_delete_expired_rows", delete_expired)

    result = await retention_cleanup_task._main()

    assert result["skipped"] is False
    assert result["trace_deleted"] == 3
    assert result["analytics_deleted"] == 5
    assert result["eval_deleted"] == 7
    session.commit.assert_awaited_once()
    assert delete_expired.await_count == 3
