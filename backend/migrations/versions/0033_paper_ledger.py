# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Paper cash per currency, with a ledger of every movement (R7-B2-3).

``paper_accounts`` held one amount of cash per user and no record of how it
came about. Cash moves to ``paper_balances``, one row per user and currency,
and every movement of it is a row in ``paper_entries``. Every account today
holds dollars only, so each gets one dollar balance and one opening entry of
exactly the cash it has: earlier fills are not replayed, because balances
were once clamped at zero and the starting cash is configurable.

The two columns are dropped, not kept beside the new tables: an API process
of the release before, still running while this is applied, then fails on an
order instead of moving cash that nothing reads any more. The locks come
first, so no fill commits between the copy and the drop.

The entries are append-only (the triggers use migration 0004's function).
The downgrade puts the dollar balances back and drops the ledger.

Revision ID: 0033
Revises: 0032
Create Date: 2026-12-25
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0033"
down_revision: Union[str, Sequence[str], None] = "0032"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

MONEY = ("cash_micros", "reserved_micros")

# A fill writes its trade and then the cash; a new order reserves the cash and
# then writes its trade. No order of waiting for the tables suits both: with
# one table held while waiting for the other, PostgreSQL would abort the
# migration or the order as a deadlock. So all of them are taken at once or
# not at all (a failed attempt lets go of what it got), until it works.
LOCKS = """
DO $$
DECLARE
    deadline timestamptz := clock_timestamp() + interval '30 seconds';
BEGIN
    LOOP
        BEGIN
            LOCK TABLE {tables} IN ACCESS EXCLUSIVE MODE NOWAIT;
            RETURN;
        EXCEPTION WHEN lock_not_available THEN
            IF clock_timestamp() > deadline THEN
                RAISE;
            END IF;
        END;
        PERFORM pg_sleep(0.02 + 0.03 * random());
    END LOOP;
END $$
"""


def upgrade() -> None:
    op.execute(LOCKS.format(tables="trades, paper_accounts"))
    op.create_table(
        "paper_balances",
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("currency", sa.String(3), nullable=False),
        sa.Column("cash_micros", sa.BigInteger(), nullable=False),
        sa.Column("reserved_micros", sa.BigInteger(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("user_id", "currency"),
        sa.ForeignKeyConstraint(["user_id"], ["paper_accounts.user_id"], name="fk_paper_balances_account"),
        sa.CheckConstraint("currency ~ '^[A-Z]{3}$'", name="ck_paper_balances_currency"),
        sa.CheckConstraint("0 <= reserved_micros AND reserved_micros <= cash_micros",
                           name="ck_paper_balances_covered"),
    )
    op.create_table(
        "paper_entries",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("currency", sa.String(3), nullable=False),
        sa.Column("amount_micros", sa.BigInteger(), nullable=False),
        sa.Column("reason", sa.String(16), nullable=False),
        sa.Column("trade_id", sa.String(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["user_id", "currency"], ["paper_balances.user_id", "paper_balances.currency"],
                                name="fk_paper_entries_balance"),
        sa.ForeignKeyConstraint(["trade_id"], ["trades.id"], name="fk_paper_entries_trade"),
        # An amount may be zero: an empty account opens with nothing, and a
        # tiny fill rounds to nothing.
        sa.CheckConstraint("(reason = 'opening' AND trade_id IS NULL AND amount_micros >= 0)"
                           " OR (reason = 'buy' AND trade_id IS NOT NULL AND amount_micros <= 0)"
                           " OR (reason = 'sell' AND trade_id IS NOT NULL AND amount_micros >= 0)",
                           name="ck_paper_entries_reason"),
    )
    op.create_index("ix_paper_entries_balance", "paper_entries", ["user_id", "currency", "id"])
    op.create_index("uq_paper_entries_opening", "paper_entries", ["user_id", "currency"], unique=True,
                    postgresql_where=sa.text("reason = 'opening'"))
    # A trade is paid for, or paid out, once.
    op.create_index("uq_paper_entries_trade", "paper_entries", ["trade_id"], unique=True,
                    postgresql_where=sa.text("reason IN ('buy', 'sell')"))

    op.execute("INSERT INTO paper_balances (user_id, currency, cash_micros, reserved_micros, updated_at)"
               " SELECT user_id, 'USD', cash_micros, reserved_micros, now() FROM paper_accounts")
    op.execute("INSERT INTO paper_entries (user_id, currency, amount_micros, reason, created_at)"
               " SELECT user_id, 'USD', cash_micros, 'opening', now() FROM paper_accounts ORDER BY user_id")
    for column in MONEY:
        op.drop_column("paper_accounts", column)

    op.execute("CREATE TRIGGER paper_entries_immutable BEFORE UPDATE OR DELETE ON paper_entries"
               " FOR EACH ROW EXECUTE FUNCTION qs_refuse_change()")
    op.execute("CREATE TRIGGER paper_entries_no_truncate BEFORE TRUNCATE ON paper_entries"
               " FOR EACH STATEMENT EXECUTE FUNCTION qs_refuse_change()")


def downgrade() -> None:
    # Dropping the ledger drops its foreign key to trades, which locks trades.
    op.execute(LOCKS.format(tables="trades, paper_accounts, paper_balances, paper_entries"))
    for column in MONEY:
        op.add_column("paper_accounts", sa.Column(column, sa.BigInteger(), nullable=True))
    op.execute("UPDATE paper_accounts a SET cash_micros = b.cash_micros, reserved_micros = b.reserved_micros"
               " FROM paper_balances b WHERE b.user_id = a.user_id AND b.currency = 'USD'")
    for column in MONEY:
        op.alter_column("paper_accounts", column, nullable=False)
    op.drop_table("paper_entries")
    op.drop_table("paper_balances")
