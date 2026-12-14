# Additional terms under AGPL-3.0 section 7: see NOTICE
"""A person's deployment of an approved strategy version in shadow (gate G3).

``strategy_deployments``: one row per start and one per stop
(services/strategy_deployments.py), append-only: triggers refuse UPDATE,
DELETE and TRUNCATE, so a stop is a new row, never a change, and the last
row of a version is its stop flag.

The rows of one user and version are numbered from 1 with no gap: odd rows
start a deployment and even rows stop the one before them (``follows``). A
unique key on the number makes two starts racing for the same slot one row.

A start names the approval it runs under. A foreign key ties it to an
approval row (``approval_action`` is a constant that a CHECK holds to
'approved') of the same user and version, so the database refuses a start
under a withdrawal or under another version's approval. A start also records
its mode (only 'shadow' for now) and whether a canary could later run the
version unchanged, with the reasons it could not: ``canary_eligible`` is
true exactly when ``canary_reasons`` is an empty JSON array. A stop records
why it stopped and nothing else.

The approvals table gets a unique key over its key and the columns the
foreign key reaches.

Revision ID: 0025
Revises: 0024
Create Date: 2026-12-14
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0025"
down_revision: Union[str, Sequence[str], None] = "0024"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

START = ("mode", "approval_id", "approval_action", "canary_eligible", "canary_reasons")


def upgrade() -> None:
    op.create_unique_constraint("uq_strategy_approvals_deployment", "strategy_approvals",
                                ["id", "user_id", "strategy_version_id", "action"])
    op.create_table(
        "strategy_deployments",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("strategy_version_id", sa.String(80), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("follows", sa.Integer(), nullable=True),
        sa.Column("action", sa.String(16), nullable=False),
        sa.Column("mode", sa.String(16), nullable=True),
        sa.Column("approval_id", sa.String(), nullable=True),
        sa.Column("approval_action", sa.String(16), nullable=True),
        sa.Column("canary_eligible", sa.Boolean(), nullable=True),
        sa.Column("canary_reasons", sa.JSON(), nullable=True),
        sa.Column("stop_reason", sa.String(32), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("user_id", "strategy_version_id", "seq", name="uq_strategy_deployments_seq"),
        # The user holds the version.
        sa.ForeignKeyConstraint(["user_id", "strategy_version_id"],
                                ["user_strategy_versions.user_id", "user_strategy_versions.version_id"],
                                name="fk_strategy_deployments_held_version"),
        # A stop follows the start it stops (and a start after the first
        # follows the stop before it).
        sa.ForeignKeyConstraint(["user_id", "strategy_version_id", "follows"],
                                ["strategy_deployments.user_id", "strategy_deployments.strategy_version_id",
                                 "strategy_deployments.seq"],
                                name="fk_strategy_deployments_follows"),
        # A start runs under an approval of this user and version.
        sa.ForeignKeyConstraint(["approval_id", "user_id", "strategy_version_id", "approval_action"],
                                ["strategy_approvals.id", "strategy_approvals.user_id",
                                 "strategy_approvals.strategy_version_id", "strategy_approvals.action"],
                                name="fk_strategy_deployments_approval"),
        sa.CheckConstraint("action IN ('started', 'stopped')", name="ck_strategy_deployments_action"),
        sa.CheckConstraint("seq >= 1 AND (action = 'started') = (seq % 2 = 1)",
                           name="ck_strategy_deployments_alternate"),
        # follows IS NOT NULL: a comparison with NULL is NULL, which a CHECK lets pass.
        sa.CheckConstraint("(seq = 1 AND follows IS NULL) OR (seq > 1 AND follows IS NOT NULL AND follows = seq - 1)",
                           name="ck_strategy_deployments_no_gap"),
        sa.CheckConstraint(
            "(action = 'started' AND " + " AND ".join(f"{c} IS NOT NULL" for c in START)
            + " AND mode = 'shadow' AND approval_action = 'approved'"
            " AND json_typeof(canary_reasons) = 'array'"
            " AND canary_eligible = (json_array_length(canary_reasons) = 0)"
            " AND stop_reason IS NULL)"
            # stop_reason IS NOT NULL: IN with NULL is NULL, which a CHECK lets pass.
            " OR (action = 'stopped' AND " + " AND ".join(f"{c} IS NULL" for c in START)
            + " AND stop_reason IS NOT NULL AND stop_reason IN ('owner_stopped', 'approval_withdrawn'))",
            name="ck_strategy_deployments_fields"),
    )
    op.create_index("ix_strategy_deployments_user_id", "strategy_deployments", ["user_id"])
    op.execute("CREATE TRIGGER strategy_deployments_immutable BEFORE UPDATE OR DELETE ON strategy_deployments"
               " FOR EACH ROW EXECUTE FUNCTION qs_refuse_change()")
    op.execute("CREATE TRIGGER strategy_deployments_no_truncate BEFORE TRUNCATE ON strategy_deployments"
               " FOR EACH STATEMENT EXECUTE FUNCTION qs_refuse_change()")


def downgrade() -> None:
    op.drop_index("ix_strategy_deployments_user_id", table_name="strategy_deployments")
    op.drop_table("strategy_deployments")  # its triggers go with it
    op.drop_constraint("uq_strategy_approvals_deployment", "strategy_approvals", type_="unique")
