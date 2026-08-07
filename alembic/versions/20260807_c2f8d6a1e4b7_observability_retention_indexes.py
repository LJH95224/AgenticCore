"""为观测数据保留期清理增加时间索引。"""

from collections.abc import Sequence

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "c2f8d6a1e4b7"
down_revision: str | Sequence[str] | None = "1a4ff5a803d2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """为按 created_at 清理的观测表建立幂等索引。"""
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_agent_traces_created_at "
        "ON agent_traces (created_at)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_query_analytics_created_at "
        "ON query_analytics (created_at)"
    )


def downgrade() -> None:
    """删除本迁移创建的观测时间索引。"""
    op.execute("DROP INDEX IF EXISTS ix_agent_traces_created_at")
    op.execute("DROP INDEX IF EXISTS ix_query_analytics_created_at")
