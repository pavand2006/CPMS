"""machine metadata and lifecycle

Revision ID: d4e5f6a7b803
Revises: c9d2e3f4a502
Create Date: 2026-12-22 17:15:00.000000+00:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "d4e5f6a7b803"
down_revision: Union[str, Sequence[str], None] = "c9d2e3f4a502"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add machine metadata, lifecycle timestamps, and latest prediction attribution fields."""
    with op.batch_alter_table("machines", schema=None) as batch_op:
        batch_op.add_column(sa.Column("manufacturer", sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column("model_number", sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column("location", sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column("description", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("archived_by_user_id", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("archived_at", sa.DateTime(), nullable=True))
        batch_op.add_column(sa.Column("updated_at", sa.DateTime(), nullable=True))
        batch_op.add_column(sa.Column("latest_predicted_failure", sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column("latest_classification_threshold", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("latest_model_version", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("latest_prediction_at", sa.DateTime(), nullable=True))
        batch_op.create_foreign_key(
            "fk_machines_archived_by",
            "users",
            ["archived_by_user_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_index(
            "ix_machines_org_archived",
            ["organization_id", "is_archived"],
            unique=False,
        )

    # Backfill latest_prediction_at for machines that already have predictions
    bind = op.get_bind()
    bind.execute(
        sa.text(
            "UPDATE machines "
            "SET latest_prediction_at = ("
            "  SELECT MAX(p.predicted_at) FROM prediction_records p "
            "  WHERE p.machine_fk = machines.id AND p.organization_id = machines.organization_id"
            ") "
            "WHERE prediction_count > 0 AND latest_prediction_at IS NULL"
        )
    )


def downgrade() -> None:
    """Remove Stage 06D machine metadata and lifecycle columns."""
    with op.batch_alter_table("machines", schema=None) as batch_op:
        batch_op.drop_index("ix_machines_org_archived")
        batch_op.drop_constraint("fk_machines_archived_by", type_="foreignkey")
        batch_op.drop_column("latest_prediction_at")
        batch_op.drop_column("latest_model_version")
        batch_op.drop_column("latest_classification_threshold")
        batch_op.drop_column("latest_predicted_failure")
        batch_op.drop_column("updated_at")
        batch_op.drop_column("archived_at")
        batch_op.drop_column("archived_by_user_id")
        batch_op.drop_column("description")
        batch_op.drop_column("location")
        batch_op.drop_column("model_number")
        batch_op.drop_column("manufacturer")
