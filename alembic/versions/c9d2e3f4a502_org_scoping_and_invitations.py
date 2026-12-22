"""org scoping and invitations

Revision ID: c9d2e3f4a502
Revises: b8e4a1f2c901
Create Date: 2026-12-22 17:00:00.000000+00:00
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c9d2e3f4a502"
down_revision: Union[str, Sequence[str], None] = "b8e4a1f2c901"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

LEGACY_ORG_SLUG = "legacy-demo-internal"
LEGACY_ORG_NAME = "Legacy Demo Organization"


def _get_or_create_legacy_org_id(bind: sa.Connection) -> int:
    """Return the internal Legacy Demo Organization ID, creating it if absent."""
    existing = bind.execute(
        sa.text("SELECT id FROM organizations WHERE slug = :slug"),
        {"slug": LEGACY_ORG_SLUG},
    ).scalar()
    if existing is not None:
        return int(existing)

    now = datetime.now(timezone.utc)
    bind.execute(
        sa.text(
            "INSERT INTO organizations (name, slug, is_active, created_at) "
            "VALUES (:name, :slug, :is_active, :created_at)"
        ),
        {
            "name": LEGACY_ORG_NAME,
            "slug": LEGACY_ORG_SLUG,
            "is_active": False,
            "created_at": now,
        },
    )
    created = bind.execute(
        sa.text("SELECT id FROM organizations WHERE slug = :slug"),
        {"slug": LEGACY_ORG_SLUG},
    ).scalar()
    if created is None:
        raise RuntimeError("Failed to create Legacy Demo Organization during migration")
    return int(created)


def upgrade() -> None:
    """Add invitations table and enforce organization ownership on machines and predictions."""
    bind = op.get_bind()

    # 1. Create invitations table
    op.create_table(
        "invitations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("organization_id", sa.Integer(), nullable=False),
        sa.Column("invited_by_user_id", sa.Integer(), nullable=True),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("token_hash", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("accepted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["organization_id"],
            ["organizations.id"],
            name="fk_invitations_org",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["invited_by_user_id"],
            ["users.id"],
            name="fk_invitations_invited_by",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("token_hash", name="uq_invitations_token_hash"),
    )
    op.create_index("ix_invitations_organization_id", "invitations", ["organization_id"], unique=False)
    op.create_index("ix_invitations_email", "invitations", ["email"], unique=False)

    # 2. Check for existing unscoped machine or prediction rows
    machine_count = bind.execute(sa.text("SELECT COUNT(*) FROM machines")).scalar() or 0
    prediction_count = bind.execute(sa.text("SELECT COUNT(*) FROM prediction_records")).scalar() or 0
    legacy_org_id: int | None = None
    if machine_count > 0 or prediction_count > 0:
        legacy_org_id = _get_or_create_legacy_org_id(bind)

    # 3. Alter machines table: add organization scoping & metadata columns
    with op.batch_alter_table("machines", schema=None) as batch_op:
        batch_op.add_column(sa.Column("organization_id", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("name", sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column("machine_type", sa.String(length=64), nullable=True))
        batch_op.add_column(
            sa.Column("is_archived", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch_op.add_column(sa.Column("created_by_user_id", sa.Integer(), nullable=True))

    if legacy_org_id is not None:
        bind.execute(
            sa.text("UPDATE machines SET organization_id = :org_id WHERE organization_id IS NULL"),
            {"org_id": legacy_org_id},
        )

    # Replace global unique index on machine_id with org-scoped uniqueness & composite key target
    with op.batch_alter_table("machines", schema=None) as batch_op:
        batch_op.drop_index("ix_machines_machine_id")
        batch_op.alter_column("organization_id", existing_type=sa.Integer(), nullable=False)
        batch_op.create_index("ix_machines_machine_id", ["machine_id"], unique=False)
        batch_op.create_index("ix_machines_organization_id", ["organization_id"], unique=False)
        batch_op.create_unique_constraint(
            "uq_machines_org_machine_id", ["organization_id", "machine_id"]
        )
        batch_op.create_unique_constraint(
            "uq_machines_id_org", ["id", "organization_id"]
        )
        batch_op.create_foreign_key(
            "fk_machines_org",
            "organizations",
            ["organization_id"],
            ["id"],
            ondelete="RESTRICT",
        )
        batch_op.create_foreign_key(
            "fk_machines_created_by",
            "users",
            ["created_by_user_id"],
            ["id"],
            ondelete="SET NULL",
        )

    # 4. Alter prediction_records table: add organization_id, submitted_by_user_id, composite FK
    with op.batch_alter_table("prediction_records", schema=None) as batch_op:
        batch_op.add_column(sa.Column("organization_id", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("submitted_by_user_id", sa.Integer(), nullable=True))

    if legacy_org_id is not None:
        bind.execute(
            sa.text(
                "UPDATE prediction_records "
                "SET organization_id = ("
                "  SELECT m.organization_id FROM machines m WHERE m.id = prediction_records.machine_fk"
                ") "
                "WHERE organization_id IS NULL"
            )
        )
        bind.execute(
            sa.text(
                "UPDATE prediction_records SET organization_id = :org_id WHERE organization_id IS NULL"
            ),
            {"org_id": legacy_org_id},
        )

    with op.batch_alter_table("prediction_records", schema=None) as batch_op:
        batch_op.alter_column("organization_id", existing_type=sa.Integer(), nullable=False)
        batch_op.create_index(
            "ix_prediction_records_organization_id", ["organization_id"], unique=False
        )
        batch_op.create_index(
            "ix_prediction_records_org_predicted_at",
            ["organization_id", "predicted_at"],
            unique=False,
        )
        batch_op.create_foreign_key(
            "fk_pred_org",
            "organizations",
            ["organization_id"],
            ["id"],
            ondelete="RESTRICT",
        )
        batch_op.create_foreign_key(
            "fk_pred_machine_org",
            "machines",
            ["machine_fk", "organization_id"],
            ["id", "organization_id"],
            ondelete="RESTRICT",
        )
        batch_op.create_foreign_key(
            "fk_pred_submitted_by",
            "users",
            ["submitted_by_user_id"],
            ["id"],
            ondelete="SET NULL",
        )


def downgrade() -> None:
    """Revert organization scoping and invitations if no cross-org machine_id collisions exist."""
    bind = op.get_bind()
    duplicate_machine_ids = bind.execute(
        sa.text(
            "SELECT machine_id FROM machines GROUP BY machine_id HAVING COUNT(*) > 1"
        )
    ).fetchall()
    if duplicate_machine_ids:
        raise RuntimeError(
            "Cannot downgrade: duplicate machine_id values exist across organizations: "
            + ", ".join(str(row[0]) for row in duplicate_machine_ids)
        )

    with op.batch_alter_table("prediction_records", schema=None) as batch_op:
        batch_op.drop_constraint("fk_pred_submitted_by", type_="foreignkey")
        batch_op.drop_constraint("fk_pred_machine_org", type_="foreignkey")
        batch_op.drop_constraint("fk_pred_org", type_="foreignkey")
        batch_op.drop_index("ix_prediction_records_org_predicted_at")
        batch_op.drop_index("ix_prediction_records_organization_id")
        batch_op.drop_column("submitted_by_user_id")
        batch_op.drop_column("organization_id")

    with op.batch_alter_table("machines", schema=None) as batch_op:
        batch_op.drop_constraint("fk_machines_created_by", type_="foreignkey")
        batch_op.drop_constraint("fk_machines_org", type_="foreignkey")
        batch_op.drop_constraint("uq_machines_id_org", type_="unique")
        batch_op.drop_constraint("uq_machines_org_machine_id", type_="unique")
        batch_op.drop_index("ix_machines_organization_id")
        batch_op.drop_index("ix_machines_machine_id")
        batch_op.create_index("ix_machines_machine_id", ["machine_id"], unique=True)
        batch_op.drop_column("created_by_user_id")
        batch_op.drop_column("is_archived")
        batch_op.drop_column("machine_type")
        batch_op.drop_column("name")
        batch_op.drop_column("organization_id")

    op.drop_index("ix_invitations_email", table_name="invitations")
    op.drop_index("ix_invitations_organization_id", table_name="invitations")
    op.drop_table("invitations")
