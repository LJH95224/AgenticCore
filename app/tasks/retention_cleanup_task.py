"""Trace、Analytics 与评估任务过期数据清理周期任务（P6-04）。

清理只涉及 AgenticCore 自己产生的观测和评估记录，不依赖用户身份系统或外部模型。
三类数据使用独立保留期；每次按主键批量删除，避免一次性删除大表造成长事务和过大的
锁范围。
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.models.agent_trace import AgentTrace
from app.models.base import Base
from app.models.eval_task import EvalTask
from app.models.query_analytics import QueryAnalytics
from app.tasks._resources import task_resources
from app.tasks.celery_app import celery_app

logger = logging.getLogger(__name__)


async def _delete_expired_rows(
    session: AsyncSession,
    model: type[Base],
    cutoff: datetime,
    batch_size: int,
) -> int:
    """按创建时间分批删除过期记录，返回实际删除数量。"""
    deleted = 0
    while True:
        result = await session.execute(
            select(model.id)
            .where(model.created_at < cutoff)
            .order_by(model.created_at, model.id)
            .limit(batch_size)
        )
        ids = list(result.scalars().all())
        if not ids:
            return deleted

        delete_result = await session.execute(delete(model).where(model.id.in_(ids)))
        affected = delete_result.rowcount
        if affected == 0:
            return deleted
        deleted += int(affected if affected is not None else len(ids))


async def _main() -> dict[str, object]:
    """执行一次 Trace、Analytics 与评估任务过期清理。"""
    settings = get_settings()
    if not settings.retention_cleanup_enable:
        logger.debug("RETENTION_CLEANUP_ENABLE=False，跳过观测与评估数据清理")
        return {
            "skipped": True,
            "trace_deleted": 0,
            "analytics_deleted": 0,
            "eval_deleted": 0,
        }

    now = datetime.now(UTC)
    trace_cutoff = now - timedelta(days=settings.trace_retention_days)
    analytics_cutoff = now - timedelta(days=settings.analytics_retention_days)
    eval_cutoff = now - timedelta(days=settings.eval_retention_days)

    async with task_resources() as resources:
        async with resources.db() as session:
            trace_deleted = await _delete_expired_rows(
                session,
                AgentTrace,
                trace_cutoff,
                settings.retention_cleanup_batch_size,
            )
            analytics_deleted = await _delete_expired_rows(
                session,
                QueryAnalytics,
                analytics_cutoff,
                settings.retention_cleanup_batch_size,
            )
            eval_deleted = await _delete_expired_rows(
                session,
                EvalTask,
                eval_cutoff,
                settings.retention_cleanup_batch_size,
            )
            await session.commit()

    logger.info(
        "观测与评估数据清理完成 trace_deleted=%d analytics_deleted=%d "
        "eval_deleted=%d trace_retention_days=%d analytics_retention_days=%d "
        "eval_retention_days=%d",
        trace_deleted,
        analytics_deleted,
        eval_deleted,
        settings.trace_retention_days,
        settings.analytics_retention_days,
        settings.eval_retention_days,
    )
    return {
        "skipped": False,
        "trace_deleted": trace_deleted,
        "analytics_deleted": analytics_deleted,
        "eval_deleted": eval_deleted,
        "trace_cutoff": trace_cutoff.isoformat(),
        "analytics_cutoff": analytics_cutoff.isoformat(),
        "eval_cutoff": eval_cutoff.isoformat(),
    }


@celery_app.task(
    name="app.tasks.retention_cleanup_task.purge_expired_observability",
    max_retries=0,
    soft_time_limit=300,
    time_limit=360,
)
def purge_expired_observability() -> dict[str, object]:
    """Celery beat 入口：清理过期 Trace、Analytics 与评估任务。"""
    logger.info("观测与评估数据清理任务开始")
    try:
        return asyncio.run(_main())
    except Exception as exc:  # noqa: BLE001
        logger.error("观测数据清理任务异常：%s", exc, exc_info=True)
        return {
            "skipped": False,
            "trace_deleted": 0,
            "analytics_deleted": 0,
            "eval_deleted": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }


__all__ = ["purge_expired_observability"]
