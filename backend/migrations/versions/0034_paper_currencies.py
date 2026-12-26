# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Paper orders in every supported currency (R7-B2-4).

* ``trades.currency`` is the currency an order is paid in, and
  ``trades.price_unit`` what its prices are counted in, spelled as Yahoo
  does ("GBp": pence, paid in GBP). Every trade so far was booked in
  dollars whatever its price was counted in, so it gets USD, and no unit:
  nothing recorded one.
* ``trades.holds`` is what an open buy has reserved, per balance, so that
  what is released is what was held. Open buys get the dollars that were
  derived from their prices until now.
* ``positions`` says the same two things about a holding.
* ``fx_sheets`` keeps, append-only, each exchange rate sheet that money
  moved at. An entry names its sheet, and the entries of a conversion have
  the reason ``convert``.

An API process of the release before, still running while this is applied,
must not book yen as dollars. ``currency`` has no default, so it can neither
place an order nor rebuild positions. An open buy it did not write cannot be
closed by it, because a closed order may hold nothing (ck_trades_holds). And
an entry in another currency than its trade's is refused, so it cannot pay
out a yen sale in dollars. It fails, and nothing moves.

The downgrade refuses once another currency has been used: the release
before would read that money as dollars, or not at all.

Revision ID: 0034
Revises: 0033
Create Date: 2026-12-25
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0034"
down_revision: Union[str, Sequence[str], None] = "0033"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Every table that changes, at once or not at all: see migration 0033.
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

OPEN_BUY = "side = 'buy' AND status IN ('PENDING', 'ACCEPTED')"
ENTRY_REASONS = ("(reason = 'opening' AND trade_id IS NULL AND amount_micros >= 0)"
                 " OR (reason = 'buy' AND trade_id IS NOT NULL AND amount_micros <= 0)"
                 " OR (reason = 'sell' AND trade_id IS NOT NULL AND amount_micros >= 0)")
CONVERSION = " OR (reason = 'convert' AND trade_id IS NOT NULL AND sheet_id IS NOT NULL AND amount_micros <> 0)"

# What an open buy held until now, as that release worked it out: its
# quantity at its limit, or at its stop when it has no limit. A market order
# never rested.
HELD = """
    UPDATE trades SET holds = CASE WHEN held > 0 THEN json_build_object('USD', held) ELSE '{}'::json END
    FROM (SELECT id AS held_id, coalesce(round(quantity * CASE
                     WHEN order_type IN ('limit', 'stop_limit') THEN limit_price
                     WHEN order_type = 'stop' THEN stop_price END * 1000000), 0)::bigint AS held
          FROM trades WHERE """ + OPEN_BUY + """) open_buys
    WHERE id = held_id
"""

# A trade that does not exist is the foreign key's to refuse.
SETTLES = """
    CREATE OR REPLACE FUNCTION qs_entry_in_trade_currency() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        IF EXISTS (SELECT 1 FROM trades WHERE id = NEW.trade_id AND currency <> NEW.currency) THEN
            RAISE EXCEPTION 'trade % is not paid in %', NEW.trade_id, NEW.currency
                USING ERRCODE = 'check_violation';
        END IF;
        RETURN NEW;
    END
    $$
"""


def upgrade() -> None:
    op.execute(LOCKS.format(tables="trades, positions, paper_entries"))
    for table in ("trades", "positions"):
        op.add_column(table, sa.Column("currency", sa.String(3), nullable=False, server_default="USD"))
        op.alter_column(table, "currency", server_default=None)
        op.add_column(table, sa.Column("price_unit", sa.String(3), nullable=True))
    op.create_check_constraint(
        "ck_trades_currency", "trades",
        "currency ~ '^[A-Z]{3}$' AND CASE WHEN price_unit IS NULL THEN currency = 'USD'"
        " ELSE currency = CASE price_unit WHEN 'GBp' THEN 'GBP' WHEN 'ZAc' THEN 'ZAR'"
        " WHEN 'ILA' THEN 'ILS' WHEN 'USX' THEN 'USD' ELSE price_unit END END")
    op.add_column("trades", sa.Column("holds", sa.JSON(), nullable=True))
    op.execute(HELD)
    op.create_check_constraint("ck_trades_holds", "trades", f"(holds IS NOT NULL) = ({OPEN_BUY})")

    op.create_table(
        "fx_sheets",
        sa.Column("id", sa.String(64), nullable=False),
        sa.Column("taken_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("rates", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_fx_sheets_taken_at", "fx_sheets", ["taken_at"])
    op.execute("CREATE TRIGGER fx_sheets_immutable BEFORE UPDATE OR DELETE ON fx_sheets"
               " FOR EACH ROW EXECUTE FUNCTION qs_refuse_change()")
    op.execute("CREATE TRIGGER fx_sheets_no_truncate BEFORE TRUNCATE ON fx_sheets"
               " FOR EACH STATEMENT EXECUTE FUNCTION qs_refuse_change()")

    op.add_column("paper_entries", sa.Column("sheet_id", sa.String(64), nullable=True))
    op.create_foreign_key("fk_paper_entries_sheet", "paper_entries", "fx_sheets", ["sheet_id"], ["id"])
    op.drop_constraint("ck_paper_entries_reason", "paper_entries")
    op.create_check_constraint("ck_paper_entries_reason", "paper_entries", ENTRY_REASONS + CONVERSION)
    # A trade converts each currency once.
    op.create_index("uq_paper_entries_convert", "paper_entries", ["trade_id", "currency"], unique=True,
                    postgresql_where=sa.text("reason = 'convert'"))
    op.execute(SETTLES)
    op.execute("CREATE TRIGGER paper_entries_currency BEFORE INSERT ON paper_entries"
               " FOR EACH ROW WHEN (NEW.reason IN ('buy', 'sell')) EXECUTE FUNCTION qs_entry_in_trade_currency()")


def downgrade() -> None:
    op.execute(LOCKS.format(tables="trades, positions, paper_entries, fx_sheets"))
    used = op.get_bind().execute(sa.text(
        "SELECT (SELECT count(*) FROM paper_balances WHERE currency <> 'USD'),"
        " (SELECT count(*) FROM trades WHERE currency <> 'USD' OR price_unit <> 'USD'),"
        " (SELECT count(*) FROM paper_entries WHERE sheet_id IS NOT NULL)")).one()
    if any(used):
        raise RuntimeError(f"cannot downgrade: {used[0]} paper balances and {used[1]} trades are in another currency "
                           f"or unit than dollars, and {used[2]} ledger entries used an exchange rate; "
                           "the release before can represent none of them")
    op.execute("DROP TRIGGER paper_entries_currency ON paper_entries")
    op.execute("DROP FUNCTION qs_entry_in_trade_currency()")
    op.drop_index("uq_paper_entries_convert", "paper_entries")
    op.drop_constraint("ck_paper_entries_reason", "paper_entries")
    op.create_check_constraint("ck_paper_entries_reason", "paper_entries", ENTRY_REASONS)
    op.drop_column("paper_entries", "sheet_id")
    op.drop_table("fx_sheets")
    for name in ("ck_trades_holds", "ck_trades_currency"):
        op.drop_constraint(name, "trades")
    op.drop_column("trades", "holds")
    for table in ("trades", "positions"):
        op.drop_column(table, "price_unit")
        op.drop_column(table, "currency")
