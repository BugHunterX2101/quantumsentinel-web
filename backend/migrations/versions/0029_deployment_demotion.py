# Additional terms under AGPL-3.0 section 7: see NOTICE
"""A shadow deployment the runtime demotes, and why (R7-4a-1).

Design review decision 7 stops a deployment, with no person's action, on
any of its triggers (a deterministic run error, two missed sessions, a risk
or equity breach, an engine change, a session that does not reproduce, a
final bar restated). A demotion is a stop like any other, a new row of the
append-only ``strategy_deployments`` (migration 0025): its ``stop_reason``
names the trigger, and the new ``demotion`` column holds what showed it, as
a JSON object. ``ck_strategy_deployments_fields`` is made again to hold a
demotion's stop to carrying one, and every other row to carrying none. It
is NOT VALID, as migration 0025's is put back on a downgrade: the rows
recorded before this migration meet it, but a demotion's stop that a
downgrade left without its ``demotion`` (the column goes, the append-only
row stays) would make the upgrade after it fail.

``research_jobs.error_code`` tags a failed job's refusal when it says more
than its status: ``run_error``, a shadow session that refused because the
version's spec cannot run as asked (shadow_runs), which decision 7 demotes
on at once rather than retrying. A CHECK holds it to a failed job and to the
codes the code knows.

Downgrading puts back migration 0025's CHECK NOT VALID: a demotion's stop
cannot be deleted from the append-only table, and the old CHECK refuses its
reason.

Revision ID: 0029
Revises: 0028
Create Date: 2026-12-18
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0029"
down_revision: Union[str, Sequence[str], None] = "0028"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

START = ("mode", "approval_id", "approval_action", "canary_eligible", "canary_reasons")
STARTED = ("(action = 'started' AND " + " AND ".join(f"{c} IS NOT NULL" for c in START)
           + " AND mode = 'shadow' AND approval_action = 'approved'"
           " AND json_typeof(canary_reasons) = 'array'"
           " AND canary_eligible = (json_array_length(canary_reasons) = 0)"
           " AND stop_reason IS NULL")
STOPPED = "(action = 'stopped' AND " + " AND ".join(f"{c} IS NULL" for c in START)
BY_PEOPLE = "('owner_stopped', 'approval_withdrawn')"
DEMOTIONS = ("('run_error', 'missed_sessions', 'risk_breach', 'equity_exhausted', 'engine_mismatch',"
             " 'not_reproducible', 'bar_restated')")

# Migration 0025's, for the downgrade. stop_reason IS NOT NULL: IN with
# NULL is NULL, which a CHECK lets pass.
OLD_FIELDS = (STARTED + ")" + " OR " + STOPPED
              + f" AND stop_reason IS NOT NULL AND stop_reason IN {BY_PEOPLE})")
# demotion IS NOT NULL: json_typeof(NULL) is NULL, which a CHECK lets pass.
FIELDS = (STARTED + " AND demotion IS NULL)" + " OR " + STOPPED + " AND stop_reason IS NOT NULL AND ("
          f"(stop_reason IN {BY_PEOPLE} AND demotion IS NULL)"
          f" OR (stop_reason IN {DEMOTIONS} AND demotion IS NOT NULL AND json_typeof(demotion) = 'object')))")
ERROR_CODE = "error_code IS NULL OR (status = 'failed' AND error_code IN ('run_error'))"


def upgrade() -> None:
    op.add_column("strategy_deployments", sa.Column("demotion", sa.JSON(), nullable=True))
    op.drop_constraint("ck_strategy_deployments_fields", "strategy_deployments", type_="check")
    op.execute(f"ALTER TABLE strategy_deployments ADD CONSTRAINT ck_strategy_deployments_fields CHECK ({FIELDS}) "
               "NOT VALID")
    op.add_column("research_jobs", sa.Column("error_code", sa.String(32), nullable=True))
    op.execute(f"ALTER TABLE research_jobs ADD CONSTRAINT ck_research_jobs_error_code CHECK ({ERROR_CODE})")


def downgrade() -> None:
    op.drop_constraint("ck_research_jobs_error_code", "research_jobs", type_="check")
    op.drop_column("research_jobs", "error_code")
    op.drop_constraint("ck_strategy_deployments_fields", "strategy_deployments", type_="check")
    op.execute(f"ALTER TABLE strategy_deployments ADD CONSTRAINT ck_strategy_deployments_fields CHECK ({OLD_FIELDS}) "
               "NOT VALID")
    op.drop_column("strategy_deployments", "demotion")
