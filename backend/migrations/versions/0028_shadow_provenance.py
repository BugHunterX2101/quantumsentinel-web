# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Where each shadow session's closes came from (R7-3c-1).

A session checks the close it acts on of every symbol against a second
source where one covers the symbol (shadow_runs._cross_check: Coinbase for
crypto pairs) and records what it found in ``provenance``: per symbol, the
close it ran on, each second source's close with the dataset that holds it
or why there was none, and whether they agreed. The labels single_source and
sources_disagree follow from it.

A CHECK holds every session written from now on to carrying it, as a JSON
object. It is NOT VALID: the sessions recorded before this migration have
none, and the table is append-only, so they cannot be given one.

Revision ID: 0028
Revises: 0027
Create Date: 2026-12-16
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0028"
down_revision: Union[str, Sequence[str], None] = "0027"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# IS NOT NULL: json_typeof(NULL) is NULL, which a CHECK lets pass.
PROVENANCE = "provenance IS NOT NULL AND json_typeof(provenance) = 'object'"


def upgrade() -> None:
    op.add_column("shadow_sessions", sa.Column("provenance", sa.JSON(), nullable=True))
    op.execute(f"ALTER TABLE shadow_sessions ADD CONSTRAINT ck_shadow_sessions_provenance CHECK ({PROVENANCE}) "
               "NOT VALID")


def downgrade() -> None:
    op.drop_constraint("ck_shadow_sessions_provenance", "shadow_sessions", type_="check")
    op.drop_column("shadow_sessions", "provenance")
