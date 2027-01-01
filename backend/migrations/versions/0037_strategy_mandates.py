# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The mandate a user signs for a deployment to place orders
(services/strategy_mandates.py).

``strategy_mandates`` has one row per mandate, at most one per deployment,
append-only: triggers refuse UPDATE, DELETE and TRUNCATE. ``statement`` is the
text the user signed, which the limits are read from. A foreign key ties it to
a start row of the same user and version.

An order placed under one names it: ``order_security_records`` gets
``mandate_id`` and the session the order is for (``mandate_as_of``). A CHECK
holds the two to exactly the orders whose signature the server made under a
mandate. An API process of the release before, still running while this is
applied, goes on working: both are nullable.

Deployments still have only the mode 'shadow' (migration 0025), which places
no orders.

The downgrade refuses once a mandate was granted: it is what authorised its
orders.

Revision ID: 0037
Revises: 0036
Create Date: 2027-01-01
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0037"
down_revision: Union[str, Sequence[str], None] = "0036"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "strategy_mandates",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("deployment_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("strategy_version_id", sa.String(80), nullable=False),
        sa.Column("deployment_action", sa.String(16), nullable=False),
        sa.Column("statement", sa.Text(), nullable=False),
        sa.Column("signature", sa.Text(), nullable=False),
        sa.Column("signer_key_id", sa.String(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("deployment_id", name="uq_strategy_mandates_deployment"),
        sa.ForeignKeyConstraint(["deployment_id", "user_id", "strategy_version_id", "deployment_action"],
                                ["strategy_deployments.id", "strategy_deployments.user_id",
                                 "strategy_deployments.strategy_version_id", "strategy_deployments.action"],
                                name="fk_strategy_mandates_deployment"),
        sa.ForeignKeyConstraint(["signer_key_id"], ["key_pairs.id"], name="fk_strategy_mandates_signer_key"),
        sa.CheckConstraint("deployment_action = 'started'", name="ck_strategy_mandates_deployment_action"),
        sa.CheckConstraint("statement <> '' AND signature <> ''", name="ck_strategy_mandates_signed"),
    )
    op.create_index("ix_strategy_mandates_user_id", "strategy_mandates", ["user_id"])
    op.execute("CREATE TRIGGER strategy_mandates_immutable BEFORE UPDATE OR DELETE ON strategy_mandates"
               " FOR EACH ROW EXECUTE FUNCTION qs_refuse_change()")
    op.execute("CREATE TRIGGER strategy_mandates_no_truncate BEFORE TRUNCATE ON strategy_mandates"
               " FOR EACH STATEMENT EXECUTE FUNCTION qs_refuse_change()")
    op.add_column("order_security_records", sa.Column("mandate_id", sa.String(), nullable=True))
    op.add_column("order_security_records", sa.Column("mandate_as_of", sa.Date(), nullable=True))
    op.create_foreign_key("fk_order_security_records_mandate", "order_security_records", "strategy_mandates",
                          ["mandate_id"], ["id"])
    op.create_check_constraint(
        "ck_order_security_records_mandate", "order_security_records",
        "(signature_mode = 'server_mandate') = (mandate_id IS NOT NULL)"
        " AND (mandate_id IS NULL) = (mandate_as_of IS NULL)")
    op.create_index("ix_order_security_records_mandate", "order_security_records", ["mandate_id", "mandate_as_of"])


def downgrade() -> None:
    op.execute("LOCK TABLE strategy_mandates IN ACCESS EXCLUSIVE MODE")
    granted = op.get_bind().execute(sa.text("SELECT count(*) FROM strategy_mandates")).scalar_one()
    if granted:
        raise RuntimeError(f"cannot downgrade: {granted} mandates were granted, and the release before does not "
                           "know them")
    op.drop_index("ix_order_security_records_mandate", "order_security_records")
    op.drop_constraint("ck_order_security_records_mandate", "order_security_records")
    op.drop_constraint("fk_order_security_records_mandate", "order_security_records", type_="foreignkey")
    op.drop_column("order_security_records", "mandate_as_of")
    op.drop_column("order_security_records", "mandate_id")
    op.drop_index("ix_strategy_mandates_user_id", table_name="strategy_mandates")
    op.drop_table("strategy_mandates")  # its triggers go with it
