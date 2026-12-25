# Additional terms under AGPL-3.0 section 7: see NOTICE
"""A shadow session refused because a final close was restated (R7-4b-2).

Design review decision 7 demotes a deployment when a final bar that an
earlier intent used is materially restated. A shadow session compares the
closes the session before it ran on with its own snapshot's
(shadow_runs._restated), and refuses with ``error_code`` ``bar_restated`` if
one moved. Migration 0029 allowed that stop reason already, but no failed
job's code of that name.

The downgrade clears the code from the jobs that carry it, as 0031's does.

Revision ID: 0032
Revises: 0031
Create Date: 2026-12-19
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0032"
down_revision: Union[str, Sequence[str], None] = "0031"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

ERROR_CODE = "error_code IS NULL OR (status = 'failed' AND error_code IN ({}))"


def _allow(codes: str) -> None:
    op.drop_constraint("ck_research_jobs_error_code", "research_jobs", type_="check")
    op.execute("ALTER TABLE research_jobs ADD CONSTRAINT ck_research_jobs_error_code "
               f"CHECK ({ERROR_CODE.format(codes)})")


def upgrade() -> None:
    _allow("'run_error', 'not_reproducible', 'bar_restated'")


def downgrade() -> None:
    op.execute("UPDATE research_jobs SET error_code = NULL WHERE error_code = 'bar_restated'")
    _allow("'run_error', 'not_reproducible'")
