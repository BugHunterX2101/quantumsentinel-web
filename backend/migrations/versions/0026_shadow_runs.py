# Additional terms under AGPL-3.0 section 7: see NOTICE
"""A shadow deployment's sessions and the orders each one intends (R7-3b).

``shadow_sessions``: one row per session a deployment ran. A session
continues the book the session before it stored, so the sessions of one
deployment form a chain: they are numbered from 1 with no gap, and each one
after the first names the session it follows (``follows``, with that
session's date in ``previous_as_of``), which is dated earlier. A unique key on
the number makes two runs of the same next session one row, so a restart,
retry or second worker cannot fork the book; a unique key on the date
allows one session per date.

A session belongs to a deployment's start row. A foreign key reaches the
start's id, user, version and action (``deployment_action`` is a constant
that a CHECK holds to 'started'), so the database refuses a session under a
stop row, or under another user's or version's start.

Each session stores:

* the book the engine ended with (``end_state``): the engine's own JSON
  state, kept verbatim so the next session continues it exactly;
* the engine version that computed it, the datasets it read, the hash of
  their bars and the job that ran it;
* when it was due (``deadline_at``: the close of the session that fills its
  orders) and whether it was written after that (``late``).
  ``created_at`` is the database's clock when the row is inserted, and
  ``late`` is ``created_at > deadline_at``: a trigger sets both whatever
  the writer sends, so a late session cannot be stored as on time, and a
  session that runs out of time between its writer's last look at the clock
  and its insert is stored late rather than refused. A CHECK holds ``late``
  to the same rule;
* the markets whose calendars decided that ``as_of`` was a session and when
  it was due (``markets``, at least one), from which the scheduler, which
  cannot read the datasets, takes the next session;
* the two labels every shadow row carries, constants that CHECKs hold:
  ``execution_environment`` 'SIMULATION' and ``fill_model``
  'next_bar_close'; ``labels`` lists any others.

``shadow_orders``: the orders a session intends, at most one per
(deployment, ``as_of``, symbol), each tied to its session by a foreign key
that includes the transaction that wrote the session (``write_txid``, which
the same trigger sets on both tables). An order can therefore be added only
in that transaction: a session's intents cannot grow after it is written.
An order is a non-zero finite quantity of shares (negative sells), the close
it was sized at, and the live quote seen when it was written: all three of
the quote's fields, or none of them when no quote could be had, because the
intent is written by the deadline either way.

Both tables are append-only: triggers refuse UPDATE, DELETE and TRUNCATE.
The deployments table gets a unique key over its id and the columns the
foreign key reaches.

Revision ID: 0026
Revises: 0025
Create Date: 2026-12-15
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0026"
down_revision: Union[str, Sequence[str], None] = "0025"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

LABELS = "execution_environment = 'SIMULATION' AND fill_model = 'next_bar_close'"
# PostgreSQL sorts NaN above every number, Infinity included, so ``< 'Infinity'``
# refuses NaN and +Infinity alike.
FINITE = "{c} > '-Infinity'::float8 AND {c} < 'Infinity'::float8"
TABLES = ("shadow_sessions", "shadow_orders")


def upgrade() -> None:
    # BEFORE triggers run before NOT NULL and CHECK constraints are checked,
    # so the late CHECK compares the deadline with this clock.
    op.execute("""
        CREATE OR REPLACE FUNCTION qs_stamp_shadow_write() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            NEW.created_at := clock_timestamp();
            NEW.write_txid := txid_current();
            RETURN NEW;
        END
        $$
    """)
    # A session is late by the same clock. With no deadline, late is NULL,
    # which NOT NULL refuses.
    op.execute("""
        CREATE OR REPLACE FUNCTION qs_stamp_shadow_session() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            NEW.created_at := clock_timestamp();
            NEW.write_txid := txid_current();
            NEW.late := NEW.created_at > NEW.deadline_at;
            RETURN NEW;
        END
        $$
    """)
    op.create_unique_constraint("uq_strategy_deployments_session", "strategy_deployments",
                                ["id", "user_id", "strategy_version_id", "action"])
    op.create_table(
        "shadow_sessions",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("deployment_id", sa.String(), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("strategy_version_id", sa.String(80), nullable=False),
        sa.Column("deployment_action", sa.String(16), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("follows", sa.Integer(), nullable=True),
        sa.Column("as_of", sa.Date(), nullable=False),
        sa.Column("previous_as_of", sa.Date(), nullable=True),
        sa.Column("engine_version", sa.String(32), nullable=False),
        sa.Column("end_state", sa.JSON(), nullable=False),
        sa.Column("dataset_ids", sa.JSON(), nullable=False),
        sa.Column("bars_sha256", sa.String(64), nullable=False),
        sa.Column("job_id", sa.String(), nullable=False),
        sa.Column("deadline_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("late", sa.Boolean(), nullable=False),
        sa.Column("markets", sa.JSON(), nullable=False),
        sa.Column("execution_environment", sa.String(16), nullable=False),
        sa.Column("fill_model", sa.String(32), nullable=False),
        sa.Column("labels", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("write_txid", sa.BigInteger(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("deployment_id", "seq", name="uq_shadow_sessions_seq"),
        sa.UniqueConstraint("deployment_id", "as_of", name="uq_shadow_sessions_as_of"),
        # What ``follows`` reaches: a session's number together with its date.
        sa.UniqueConstraint("deployment_id", "seq", "as_of", name="uq_shadow_sessions_chain"),
        # What an order's foreign key reaches: the session and the transaction that wrote it.
        sa.UniqueConstraint("deployment_id", "as_of", "write_txid", name="uq_shadow_sessions_write"),
        # The session runs under a start of this user and version.
        sa.ForeignKeyConstraint(["deployment_id", "user_id", "strategy_version_id", "deployment_action"],
                                ["strategy_deployments.id", "strategy_deployments.user_id",
                                 "strategy_deployments.strategy_version_id", "strategy_deployments.action"],
                                name="fk_shadow_sessions_deployment"),
        # It continues the book of the session before it, whose date it records.
        sa.ForeignKeyConstraint(["deployment_id", "follows", "previous_as_of"],
                                ["shadow_sessions.deployment_id", "shadow_sessions.seq", "shadow_sessions.as_of"],
                                name="fk_shadow_sessions_follows"),
        sa.CheckConstraint("deployment_action = 'started'", name="ck_shadow_sessions_deployment_action"),
        # IS NOT NULL on both: a comparison with NULL is NULL, which a CHECK lets pass.
        sa.CheckConstraint("(seq = 1 AND follows IS NULL AND previous_as_of IS NULL)"
                           " OR (seq > 1 AND follows IS NOT NULL AND follows = seq - 1"
                           " AND previous_as_of IS NOT NULL AND previous_as_of < as_of)",
                           name="ck_shadow_sessions_chain"),
        sa.CheckConstraint("engine_version <> '' AND job_id <> ''", name="ck_shadow_sessions_names"),
        sa.CheckConstraint("bars_sha256 ~ '^[0-9a-f]{64}$'", name="ck_shadow_sessions_bars_sha256"),
        sa.CheckConstraint("json_typeof(end_state) = 'object'", name="ck_shadow_sessions_end_state"),
        sa.CheckConstraint("json_typeof(dataset_ids) = 'array' AND json_array_length(dataset_ids) >= 1",
                           name="ck_shadow_sessions_dataset_ids"),
        sa.CheckConstraint("json_typeof(labels) = 'array'", name="ck_shadow_sessions_labels"),
        sa.CheckConstraint("json_typeof(markets) = 'array' AND json_array_length(markets) >= 1",
                           name="ck_shadow_sessions_markets"),
        sa.CheckConstraint("late = (created_at > deadline_at)", name="ck_shadow_sessions_late"),
        sa.CheckConstraint(LABELS, name="ck_shadow_sessions_environment"),
    )
    op.create_index("ix_shadow_sessions_user_id", "shadow_sessions", ["user_id"])
    op.create_table(
        "shadow_orders",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("deployment_id", sa.String(), nullable=False),
        sa.Column("as_of", sa.Date(), nullable=False),
        sa.Column("symbol", sa.String(20), nullable=False),
        sa.Column("quantity", sa.Float(), nullable=False),
        sa.Column("reference_close", sa.Float(), nullable=False),
        sa.Column("quote_price", sa.Float(), nullable=True),
        sa.Column("quote_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("quote_source", sa.String(32), nullable=True),
        sa.Column("execution_environment", sa.String(16), nullable=False),
        sa.Column("fill_model", sa.String(32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("write_txid", sa.BigInteger(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("deployment_id", "as_of", "symbol", name="uq_shadow_orders_intent"),
        # Its session, written in this same transaction.
        sa.ForeignKeyConstraint(["deployment_id", "as_of", "write_txid"],
                                ["shadow_sessions.deployment_id", "shadow_sessions.as_of",
                                 "shadow_sessions.write_txid"],
                                name="fk_shadow_orders_session"),
        # dataset_providers.SYMBOL
        sa.CheckConstraint("symbol ~ '^[A-Z0-9^][A-Z0-9.=^-]{0,19}$'", name="ck_shadow_orders_symbol"),
        sa.CheckConstraint("quantity <> 0 AND " + FINITE.format(c="quantity"), name="ck_shadow_orders_quantity"),
        sa.CheckConstraint("reference_close > 0 AND " + FINITE.format(c="reference_close"),
                           name="ck_shadow_orders_reference_close"),
        sa.CheckConstraint("(quote_price IS NULL AND quote_at IS NULL AND quote_source IS NULL)"
                           " OR (quote_price IS NOT NULL AND quote_at IS NOT NULL AND quote_source IS NOT NULL"
                           " AND quote_price > 0 AND " + FINITE.format(c="quote_price") + " AND quote_source <> '')",
                           name="ck_shadow_orders_quote"),
        sa.CheckConstraint(LABELS, name="ck_shadow_orders_environment"),
    )
    for table, stamp in zip(TABLES, ("qs_stamp_shadow_session", "qs_stamp_shadow_write")):
        op.execute(f"CREATE TRIGGER {table}_stamp BEFORE INSERT ON {table}"
                   f" FOR EACH ROW EXECUTE FUNCTION {stamp}()")
        op.execute(f"CREATE TRIGGER {table}_immutable BEFORE UPDATE OR DELETE ON {table}"
                   " FOR EACH ROW EXECUTE FUNCTION qs_refuse_change()")
        op.execute(f"CREATE TRIGGER {table}_no_truncate BEFORE TRUNCATE ON {table}"
                   " FOR EACH STATEMENT EXECUTE FUNCTION qs_refuse_change()")


def downgrade() -> None:
    op.drop_table("shadow_orders")  # its triggers go with it
    op.drop_index("ix_shadow_sessions_user_id", table_name="shadow_sessions")
    op.drop_table("shadow_sessions")
    op.execute("DROP FUNCTION qs_stamp_shadow_session()")
    op.execute("DROP FUNCTION qs_stamp_shadow_write()")
    op.drop_constraint("uq_strategy_deployments_session", "strategy_deployments", type_="unique")
