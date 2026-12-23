"""prediction record provenance

Revision ID: e5f6a7b8c904
Revises: d4e5f6a7b803
Create Date: 2026-12-23 05:15:00.000000+00:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "e5f6a7b8c904"
down_revision: Union[str, Sequence[str], None] = "d4e5f6a7b803"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add nullable provenance columns to prediction_records without altering historical rows."""
    with op.batch_alter_table("prediction_records", schema=None) as batch_op:
        batch_op.add_column(sa.Column("classification_threshold", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("predicted_failure", sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column("model_version", sa.String(length=64), nullable=True))
        batch_op.create_index(
            "ix_prediction_records_model_version",
            ["model_version"],
            unique=False,
        )


def downgrade() -> None:
    """Remove provenance columns from prediction_records."""
    with op.batch_alter_table("prediction_records", schema=None) as batch_op:
        batch_op.drop_index("ix_prediction_records_model_version")
        batch_op.drop_column("model_version")
        batch_op.drop_column("predicted_failure")
        batch_op.drop_column("classification_threshold")
