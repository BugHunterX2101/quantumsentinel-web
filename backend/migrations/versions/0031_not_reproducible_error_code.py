# Additional terms under AGPL-3.0 section 7: see NOTICE
"""A shadow session refused because the one before it is not reproduced (R7-4b-1).

Design review decision 7 demotes a deployment whose run cannot reproduce its
own recorded bar hash and intents. Before a session continues a book, the
runtime runs the session that left it again from what that one recorded
(shadow_runs._replay), and refuses with ``error_code`` ``not_reproducible``
if it gives anything else. Migration 0029 allowed that stop reason already,
but only ``run_error`` as a failed job's code.

The downgrade clears the code from the jobs that carry it, as the old CHECK
refuses it; their status and message still say why they failed.

Revision ID: 0031
Revises: 0030
Create Date: 2026-12-19
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0031"
down_revision: Union[str, Sequence[str], None] = "0030"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

ERROR_CODE = "error_code IS NULL OR (status = 'failed' AND error_code IN ({}))"


def _allow(codes: str) -> None:
    op.drop_constraint("ck_research_jobs_error_code", "research_jobs", type_="check")
    op.execute("ALTER TABLE research_jobs ADD CONSTRAINT ck_research_jobs_error_code "
               f"CHECK ({ERROR_CODE.format(codes)})")


def upgrade() -> None:
    _allow("'run_error', 'not_reproducible'")


def downgrade() -> None:
    op.execute("UPDATE research_jobs SET error_code = NULL WHERE error_code = 'not_reproducible'")
    _allow("'run_error'")
