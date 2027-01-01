# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Why an order that a canary's session intended was not placed
(services/canary_orders.py).

``canary_refusals`` has at most one row per intended order
(``shadow_orders``): the reason at the last attempt, and whether that one was
the last. Nothing else changes, and the release before does not know the
table, so either direction is safe while it runs.

Revision ID: 0039
Revises: 0038
Create Date: 2027-01-01
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0039"
down_revision: Union[str, None] = "0038"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "canary_refusals",
        sa.Column("deployment_id", sa.String(), nullable=False),
        sa.Column("as_of", sa.Date(), nullable=False),
        sa.Column("symbol", sa.String(20), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("final", sa.Boolean(), nullable=False),
        sa.Column("tried_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("deployment_id", "as_of", "symbol", name="pk_canary_refusals"),
        sa.ForeignKeyConstraint(["deployment_id", "as_of", "symbol"],
                                ["shadow_orders.deployment_id", "shadow_orders.as_of", "shadow_orders.symbol"],
                                name="fk_canary_refusals_order"),
        sa.CheckConstraint("reason <> ''", name="ck_canary_refusals_reason"),
    )


def downgrade() -> None:
    op.drop_table("canary_refusals")
