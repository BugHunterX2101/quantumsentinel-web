# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Asking for a canary, and deciding on it (services/canary_start.py).

``canary_requests`` has one row per request to run a deployment as a canary.
Its id is the one the canary's own start row gets, so that the mandate its
user signs can name that deployment before it exists. ``canary_decisions``
has an operator's answer, at most one per request; a CHECK refuses an answer
by the request's own user. Both are append-only: triggers refuse UPDATE,
DELETE and TRUNCATE.

``ck_strategy_deployments_fields`` is made again: a start may have the mode
'canary', which a start can only have with no reason against it, and three
more stops exist: of the deployment a canary takes over from
('canary_started'), and of a canary whose mandate expired or whose mandate's
key was revoked. NOT VALID, as migration 0029's.

The downgrade refuses once a canary was started: the release before would run
it as if it placed nothing.

Revision ID: 0040
Revises: 0039
Create Date: 2027-01-01
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0040"
down_revision: Union[str, Sequence[str], None] = "0039"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

START = ("mode", "approval_id", "approval_action", "canary_eligible", "canary_reasons")
DEMOTIONS = ("('run_error', 'missed_sessions', 'risk_breach', 'equity_exhausted', 'engine_mismatch',"
             " 'not_reproducible', 'bar_restated')")


def _check(mode: str, undemoted: str) -> str:
    return ("(action = 'started' AND " + " AND ".join(f"{c} IS NOT NULL" for c in START)
            + f" AND {mode} AND approval_action = 'approved'"
            " AND json_typeof(canary_reasons) = 'array'"
            " AND canary_eligible = (json_array_length(canary_reasons) = 0)"
            " AND stop_reason IS NULL AND demotion IS NULL)"
            " OR (action = 'stopped' AND " + " AND ".join(f"{c} IS NULL" for c in START)
            + " AND stop_reason IS NOT NULL AND ("
            f"(stop_reason IN ({undemoted}) AND demotion IS NULL)"
            f" OR (stop_reason IN {DEMOTIONS} AND demotion IS NOT NULL AND json_typeof(demotion) = 'object')))")


OLD_FIELDS = _check("mode = 'shadow'", "'owner_stopped', 'approval_withdrawn'")     # migration 0029's
FIELDS = _check("(mode = 'shadow' OR (mode = 'canary' AND canary_eligible))",
                "'owner_stopped', 'approval_withdrawn', 'canary_started', 'mandate_expired', 'key_revoked'")


def _fields(check: str) -> None:
    op.drop_constraint("ck_strategy_deployments_fields", "strategy_deployments", type_="check")
    op.execute(f"ALTER TABLE strategy_deployments ADD CONSTRAINT ck_strategy_deployments_fields CHECK ({check}) "
               "NOT VALID")


def upgrade() -> None:
    op.create_table(
        "canary_requests",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("deployment_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("strategy_version_id", sa.String(80), nullable=False),
        sa.Column("deployment_action", sa.String(16), nullable=False),
        sa.Column("max_buy_value", sa.Numeric(20, 6), nullable=False),
        sa.Column("max_orders_per_session", sa.Integer(), nullable=False),
        sa.Column("days", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("id", "user_id", name="uq_canary_requests_user"),
        sa.ForeignKeyConstraint(["deployment_id", "user_id", "strategy_version_id", "deployment_action"],
                                ["strategy_deployments.id", "strategy_deployments.user_id",
                                 "strategy_deployments.strategy_version_id", "strategy_deployments.action"],
                                name="fk_canary_requests_deployment"),
        sa.CheckConstraint("deployment_action = 'started'", name="ck_canary_requests_deployment_action"),
        sa.CheckConstraint("max_buy_value > 0 AND max_orders_per_session > 0 AND days > 0",
                           name="ck_canary_requests_limits"),
    )
    op.create_index("ix_canary_requests_deployment", "canary_requests", ["deployment_id", "created_at"])
    op.create_table(
        "canary_decisions",
        sa.Column("request_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("decided_by", sa.String(), nullable=False),
        sa.Column("approved", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("request_id"),
        sa.ForeignKeyConstraint(["request_id", "user_id"], ["canary_requests.id", "canary_requests.user_id"],
                                name="fk_canary_decisions_request"),
        sa.ForeignKeyConstraint(["decided_by"], ["users.id"], name="fk_canary_decisions_decided_by"),
        sa.CheckConstraint("decided_by <> user_id", name="ck_canary_decisions_not_the_owner"),
    )
    for table in ("canary_requests", "canary_decisions"):
        op.execute(f"CREATE TRIGGER {table}_immutable BEFORE UPDATE OR DELETE ON {table}"
                   " FOR EACH ROW EXECUTE FUNCTION qs_refuse_change()")
        op.execute(f"CREATE TRIGGER {table}_no_truncate BEFORE TRUNCATE ON {table}"
                   " FOR EACH STATEMENT EXECUTE FUNCTION qs_refuse_change()")
    _fields(FIELDS)


def downgrade() -> None:
    op.execute("LOCK TABLE strategy_deployments IN ACCESS EXCLUSIVE MODE")
    started = op.get_bind().execute(sa.text(
        "SELECT count(*) FROM strategy_deployments WHERE mode = 'canary'")).scalar_one()
    if started:
        raise RuntimeError(f"cannot downgrade: {started} canaries were started, and the release before would run "
                           "them as if they placed no orders")
    _fields(OLD_FIELDS)
    op.drop_table("canary_decisions")       # the triggers go with them
    op.drop_table("canary_requests")
