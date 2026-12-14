# Additional terms under AGPL-3.0 section 7: see NOTICE
"""A person's approval of a validated strategy version (gate G2).

``strategy_approvals``: one row per approval and one per withdrawal
(services/strategy_approvals.py), append-only: triggers refuse UPDATE,
DELETE and TRUNCATE, so a withdrawal is a new row, never a change.

The rows of one user and version are numbered from 1 with no gap: odd rows
approve and even rows withdraw the approval before them (``follows``), so
the last row says whether the version is approved now. A unique key on the
number makes two approvals racing for the same slot one row.

An approval is tied by foreign keys to its evidence, all of the same user
and version:

* a ``strategy_validations`` verdict that passed, and its signed
  ``validation_manifests`` row;
* a ``holdout_attempts`` row of that verdict, graded in a passed
  ``holdout_evaluations`` row, and that grade's signed manifest.

The foreign keys reach columns of those rows that are not their keys, so
this migration gives the four tables unique keys over the key and those
columns. The ``*_passed`` columns are constants (a CHECK holds them true)
that make the database itself refuse a verdict or grade that failed. A
withdrawal carries no evidence.

Revision ID: 0024
Revises: 0023
Create Date: 2026-12-14
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0024"
down_revision: Union[str, Sequence[str], None] = "0023"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SUPERKEYS = (
    ("uq_strategy_validations_approval", "strategy_validations",
     ["job_id", "user_id", "strategy_version_id", "passed"]),
    ("uq_validation_manifests_approval", "validation_manifests", ["job_id", "manifest_id"]),
    ("uq_holdout_attempts_approval", "holdout_attempts",
     ["job_id", "user_id", "validation_job_id", "strategy_version_id"]),
    ("uq_holdout_evaluations_approval", "holdout_evaluations", ["job_id", "manifest_id", "passed"]),
)
EVIDENCE = ("validation_job_id", "validation_manifest_id", "validation_passed",
            "holdout_job_id", "holdout_manifest_id", "holdout_passed")


def upgrade() -> None:
    for name, table, columns in SUPERKEYS:
        op.create_unique_constraint(name, table, columns)
    op.create_table(
        "strategy_approvals",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("strategy_version_id", sa.String(80), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("follows", sa.Integer(), nullable=True),
        sa.Column("action", sa.String(16), nullable=False),
        sa.Column("validation_job_id", sa.String(), nullable=True),
        sa.Column("validation_manifest_id", sa.String(96), nullable=True),
        sa.Column("validation_passed", sa.Boolean(), nullable=True),
        sa.Column("holdout_job_id", sa.String(), nullable=True),
        sa.Column("holdout_manifest_id", sa.String(96), nullable=True),
        sa.Column("holdout_passed", sa.Boolean(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("user_id", "strategy_version_id", "seq", name="uq_strategy_approvals_seq"),
        # The user holds the version.
        sa.ForeignKeyConstraint(["user_id", "strategy_version_id"],
                                ["user_strategy_versions.user_id", "user_strategy_versions.version_id"],
                                name="fk_strategy_approvals_held_version"),
        # A withdrawal follows the approval it withdraws (and an approval
        # after the first follows the withdrawal before it).
        sa.ForeignKeyConstraint(["user_id", "strategy_version_id", "follows"],
                                ["strategy_approvals.user_id", "strategy_approvals.strategy_version_id",
                                 "strategy_approvals.seq"],
                                name="fk_strategy_approvals_follows"),
        # The verdict passed, and is this user's, of this version.
        sa.ForeignKeyConstraint(["validation_job_id", "user_id", "strategy_version_id", "validation_passed"],
                                ["strategy_validations.job_id", "strategy_validations.user_id",
                                 "strategy_validations.strategy_version_id", "strategy_validations.passed"],
                                name="fk_strategy_approvals_validation"),
        sa.ForeignKeyConstraint(["validation_job_id", "validation_manifest_id"],
                                ["validation_manifests.job_id", "validation_manifests.manifest_id"],
                                name="fk_strategy_approvals_validation_manifest"),
        # The holdout attempt graded that verdict, for this user and version.
        sa.ForeignKeyConstraint(["holdout_job_id", "user_id", "validation_job_id", "strategy_version_id"],
                                ["holdout_attempts.job_id", "holdout_attempts.user_id",
                                 "holdout_attempts.validation_job_id", "holdout_attempts.strategy_version_id"],
                                name="fk_strategy_approvals_holdout_attempt"),
        # Its grade passed, under this manifest.
        sa.ForeignKeyConstraint(["holdout_job_id", "holdout_manifest_id", "holdout_passed"],
                                ["holdout_evaluations.job_id", "holdout_evaluations.manifest_id",
                                 "holdout_evaluations.passed"],
                                name="fk_strategy_approvals_holdout_grade"),
        sa.CheckConstraint("action IN ('approved', 'withdrawn')", name="ck_strategy_approvals_action"),
        sa.CheckConstraint("seq >= 1 AND (action = 'approved') = (seq % 2 = 1)",
                           name="ck_strategy_approvals_alternate"),
        # follows IS NOT NULL: a comparison with NULL is NULL, which a CHECK lets pass.
        sa.CheckConstraint("(seq = 1 AND follows IS NULL) OR (seq > 1 AND follows IS NOT NULL AND follows = seq - 1)",
                           name="ck_strategy_approvals_no_gap"),
        sa.CheckConstraint(
            "(action = 'approved' AND " + " AND ".join(f"{c} IS NOT NULL" for c in EVIDENCE)
            + " AND validation_passed AND holdout_passed)"
            " OR (action = 'withdrawn' AND " + " AND ".join(f"{c} IS NULL" for c in EVIDENCE) + ")",
            name="ck_strategy_approvals_evidence"),
    )
    op.create_index("ix_strategy_approvals_user_id", "strategy_approvals", ["user_id"])
    op.execute("CREATE TRIGGER strategy_approvals_immutable BEFORE UPDATE OR DELETE ON strategy_approvals"
               " FOR EACH ROW EXECUTE FUNCTION qs_refuse_change()")
    op.execute("CREATE TRIGGER strategy_approvals_no_truncate BEFORE TRUNCATE ON strategy_approvals"
               " FOR EACH STATEMENT EXECUTE FUNCTION qs_refuse_change()")


def downgrade() -> None:
    op.drop_index("ix_strategy_approvals_user_id", table_name="strategy_approvals")
    op.drop_table("strategy_approvals")  # its triggers go with it
    for name, table, _ in reversed(SUPERKEYS):
        op.drop_constraint(name, table, type_="unique")
