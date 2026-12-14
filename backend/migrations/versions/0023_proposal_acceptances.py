# Additional terms under AGPL-3.0 section 7: see NOTICE
"""A person's acceptance of a model's strategy proposal (gate G0).

``proposal_acceptances``: one row per user, proposal and candidate spec
(services/proposal_acceptance.py). The model proposed the signal only (its
template, parameters and ``allow_short``); the person chose the universe,
sizing, costs, leverage and risk limits. The candidate is either registered
as a strategy version (``accepted``, naming it) or refused as a spec
(``refused``, with the reason). A refused candidate was still a
configuration tried, so it counts toward its family's trials
(research_sweeps.family_trials) and the row is never changed or removed:
triggers refuse UPDATE, DELETE and TRUNCATE. The unique key makes the same
click sent twice one row.

``proposal_id`` names a row of the AI tier's ``proposals``. The trusted tier
reads the AI tier but never depends on it, so there is no foreign key.

Revision ID: 0023
Revises: 0022
Create Date: 2026-12-09
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0023"
down_revision: Union[str, Sequence[str], None] = "0022"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "proposal_acceptances",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("proposal_id", sa.String(36), nullable=False),
        sa.Column("family_hash", sa.String(64), nullable=False),
        sa.Column("candidate_sha256", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("strategy_version_id", sa.String(80), nullable=True),
        sa.Column("rejection", sa.String(500), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.ForeignKeyConstraint(["strategy_version_id"], ["strategy_versions.version_id"]),
        sa.UniqueConstraint("user_id", "proposal_id", "candidate_sha256", name="uq_proposal_acceptances_once"),
        sa.CheckConstraint("status IN ('accepted', 'refused')", name="ck_proposal_acceptances_status"),
        # Accepted names the version it registered; refused says why instead.
        sa.CheckConstraint("(status = 'accepted') = (strategy_version_id IS NOT NULL)",
                           name="ck_proposal_acceptances_version"),
        sa.CheckConstraint("(status = 'refused') = (rejection IS NOT NULL)",
                           name="ck_proposal_acceptances_rejection"),
        sa.CheckConstraint("family_hash ~ '^[0-9a-f]{64}$' AND candidate_sha256 ~ '^[0-9a-f]{64}$'",
                           name="ck_proposal_acceptances_hashes"),
    )
    op.create_index("ix_proposal_acceptances_user_family", "proposal_acceptances", ["user_id", "family_hash"])
    op.execute("CREATE TRIGGER proposal_acceptances_immutable BEFORE UPDATE OR DELETE ON proposal_acceptances"
               " FOR EACH ROW EXECUTE FUNCTION qs_refuse_change()")
    op.execute("CREATE TRIGGER proposal_acceptances_no_truncate BEFORE TRUNCATE ON proposal_acceptances"
               " FOR EACH STATEMENT EXECUTE FUNCTION qs_refuse_change()")


def downgrade() -> None:
    op.drop_index("ix_proposal_acceptances_user_family", table_name="proposal_acceptances")
    op.drop_table("proposal_acceptances")  # its triggers go with it
