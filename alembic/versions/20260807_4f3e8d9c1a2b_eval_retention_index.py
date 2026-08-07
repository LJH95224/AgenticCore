"""为评估任务保留期清理增加创建时间索引。"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "4f3e8d9c1a2b"
down_revision: str | Sequence[str] | None = "c2f8d6a1e4b7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """为按 created_at 清理的评估任务表建立幂等索引。"""
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_eval_tasks_created_at "
        "ON eval_tasks (created_at)"
    )


def downgrade() -> None:
    """删除本迁移创建的评估任务时间索引。"""
    op.execute("DROP INDEX IF EXISTS ix_eval_tasks_created_at")
