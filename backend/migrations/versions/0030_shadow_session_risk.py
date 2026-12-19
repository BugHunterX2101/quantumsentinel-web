# Additional terms under AGPL-3.0 section 7: see NOTICE
"""What each shadow session's engine run measured of its risk (R7-4a-4).

Design review decision 7 demotes a deployment that breaches a limit its
version declares. Validation's gate measures the largest position on each bar
both before and after that bar's fills. The book a session ends with shows
only the second, and the first needs the last session's book in this
session's units, which no row holds. So each session records the engine's own
measurements of its bar in ``risk``: ``max_position_share`` and
``equity_exhausted`` (shadow_runs._RISK_KEYS).

A CHECK holds every session written from now on to carrying them, as a JSON
object. It is NOT VALID: the sessions recorded before this migration have
none, and the table is append-only, so they cannot be given any.

Revision ID: 0030
Revises: 0029
Create Date: 2026-12-19
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0030"
down_revision: Union[str, Sequence[str], None] = "0029"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# IS NOT NULL: json_typeof(NULL) is NULL, which a CHECK lets pass.
RISK = "risk IS NOT NULL AND json_typeof(risk) = 'object'"


def upgrade() -> None:
    op.add_column("shadow_sessions", sa.Column("risk", sa.JSON(), nullable=True))
    op.execute(f"ALTER TABLE shadow_sessions ADD CONSTRAINT ck_shadow_sessions_risk CHECK ({RISK}) NOT VALID")


def downgrade() -> None:
    op.drop_constraint("ck_shadow_sessions_risk", "shadow_sessions", type_="check")
    op.drop_column("shadow_sessions", "risk")
