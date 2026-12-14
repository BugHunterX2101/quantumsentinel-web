# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Model ids as OpenAI-compatible providers name them.

Migrations 0016 and 0020 took a model id to be lower-case letters, digits
and ``. : @ _ -``, as the Claude API names its models. Most OpenAI-compatible
providers name a model by its publisher and name (``meta/llama-3.3-70b-instruct``,
``openai/gpt-oss-120b``), and some in mixed case
(``Qwen/Qwen2.5-72B-Instruct``), so a model id may now also hold ``/`` and
upper-case letters (MODEL, the same as backend.ai.settings.MODEL_ID). Every
column that holds one changes: the model asked for and the model that
answered, of an extraction and of a proposal, and the model a token
reservation is for.

The checks only widen, so every row passes the new ones. A downgrade fails
while any row holds a model id the old checks refuse.

Revision ID: 0021
Revises: 0020
Create Date: 2026-12-08
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0021"
down_revision: Union[str, Sequence[str], None] = "0020"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

MODEL = "'^[A-Za-z0-9][A-Za-z0-9.:@_/-]{0,127}$'"
OLD_MODEL = "'^[a-z0-9][a-z0-9.:@_-]{0,127}$'"
COLUMNS = (("extractions", "requested_model"), ("extractions", "response_model"),
           ("token_reservations", "model"),
           ("proposals", "requested_model"), ("proposals", "response_model"))


def _ai() -> str:
    from backend.db_roles import ai_schema_for

    name = ai_schema_for(op.get_bind().exec_driver_sql("SELECT current_schema()").scalar())
    return '"' + name.replace('"', '""') + '"'


def _check(pattern: str) -> None:
    q = _ai()
    for table, column in COLUMNS:
        name = f"{table}_{column}_check"
        op.execute(f"ALTER TABLE {q}.{table} DROP CONSTRAINT {name}, "
                   f"ADD CONSTRAINT {name} CHECK ({column} ~ {pattern})")


def upgrade() -> None:
    _check(MODEL)


def downgrade() -> None:
    _check(OLD_MODEL)
