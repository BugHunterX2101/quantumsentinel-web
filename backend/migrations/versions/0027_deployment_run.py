# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The period and initial capital a shadow deployment runs with (R7-3b-3).

A deployment's first session starts flat with the initial capital its
version was validated with, and every session reads prices over the trailing
period that validation read. A validation keeps only the hash of the two
(``research_trial_evaluations.config_hash``), so a start records them, and
the service checks them against that hash when it makes the start
(strategy_deployments.start, trial_matrix.ran_with).

A CHECK holds a start to a period as market_data.PERIOD writes it and a
finite capital within the API's bounds, and a stop to neither. It is NOT
VALID: it binds every row written from now on and leaves the starts made
before this migration, which have neither, as they are (the table is
append-only, so they cannot be filled in). The runtime refuses to run such a
start and says to start the version again.

Revision ID: 0027
Revises: 0026
Create Date: 2026-12-15
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0027"
down_revision: Union[str, Sequence[str], None] = "0026"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# IS NOT NULL on both: a comparison with NULL is NULL, which a CHECK lets
# pass. PostgreSQL sorts NaN above every number, so the upper bound refuses
# NaN and Infinity alike.
RUN = ("(action = 'started' AND period IS NOT NULL AND initial_capital IS NOT NULL"
       " AND period ~ '^[1-9][0-9]?(mo|y)$'"
       " AND initial_capital >= 1000 AND initial_capital <= 100000000)"
       " OR (action = 'stopped' AND period IS NULL AND initial_capital IS NULL)")


def upgrade() -> None:
    op.add_column("strategy_deployments", sa.Column("period", sa.String(8), nullable=True))
    op.add_column("strategy_deployments", sa.Column("initial_capital", sa.Float(), nullable=True))
    op.execute(f"ALTER TABLE strategy_deployments ADD CONSTRAINT ck_strategy_deployments_run CHECK ({RUN}) NOT VALID")


def downgrade() -> None:
    op.drop_constraint("ck_strategy_deployments_run", "strategy_deployments", type_="check")
    op.drop_column("strategy_deployments", "initial_capital")
    op.drop_column("strategy_deployments", "period")
