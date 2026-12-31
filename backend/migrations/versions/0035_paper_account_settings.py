# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The paper account's settings, and conversions made by hand (R7-B2-5).

* ``paper_accounts.home_currency`` is what the account's totals, limits and
  profit are counted in, ``after_sale`` what happens to what a sale in
  another currency brings in ("keep" it, or "convert" it home), and
  ``fx_spread`` what a conversion costs, as a fraction. No spread is the
  server's own (PAPER_FX_SPREAD). Every account gets what applied to all of
  them until now.
* An entry of a conversion belongs to a trade or, now, to a conversion the
  user asked for: ``paper_entries.conversion_id``, the request's
  Idempotency-Key. Its unique index is what keeps a repeated request from
  converting twice.

An API process of the release before, still running while this is applied,
goes on working: the columns have defaults, and it values and converts in
dollars whatever the settings say.

The downgrade refuses once a setting was changed or a conversion was made by
hand: the release before knows neither.

Revision ID: 0035
Revises: 0034
Create Date: 2026-12-26
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0035"
down_revision: Union[str, Sequence[str], None] = "0034"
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
            LOCK TABLE paper_accounts, paper_entries IN ACCESS EXCLUSIVE MODE NOWAIT;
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

ENTRY_REASONS = ("(reason = 'opening' AND trade_id IS NULL AND amount_micros >= 0)"
                 " OR (reason = 'buy' AND trade_id IS NOT NULL AND amount_micros <= 0)"
                 " OR (reason = 'sell' AND trade_id IS NOT NULL AND amount_micros >= 0)")
CONVERSION = " OR (reason = 'convert' AND trade_id IS NOT NULL AND sheet_id IS NOT NULL AND amount_micros <> 0)"
CONVERSION_OF = (" OR (reason = 'convert' AND (trade_id IS NULL) <> (conversion_id IS NULL)"
                 " AND sheet_id IS NOT NULL AND amount_micros <> 0)")


def upgrade() -> None:
    op.execute(LOCKS)
    op.add_column("paper_accounts", sa.Column("home_currency", sa.String(3), nullable=False, server_default="USD"))
    op.add_column("paper_accounts", sa.Column("after_sale", sa.String(8), nullable=False, server_default="keep"))
    op.add_column("paper_accounts", sa.Column("fx_spread", sa.Numeric(7, 6), nullable=True))
    op.create_check_constraint("ck_paper_accounts_home", "paper_accounts", "home_currency ~ '^[A-Z]{3}$'")
    op.create_check_constraint("ck_paper_accounts_after_sale", "paper_accounts", "after_sale IN ('keep', 'convert')")
    op.create_check_constraint("ck_paper_accounts_spread", "paper_accounts", "fx_spread BETWEEN 0 AND 0.05")

    op.add_column("paper_entries", sa.Column("conversion_id", sa.String(128), nullable=True))
    op.drop_constraint("ck_paper_entries_reason", "paper_entries")
    op.create_check_constraint("ck_paper_entries_reason", "paper_entries", ENTRY_REASONS + CONVERSION_OF)
    op.create_check_constraint("ck_paper_entries_conversion", "paper_entries",
                               "conversion_id IS NULL OR reason = 'convert'")
    op.create_index("uq_paper_entries_conversion", "paper_entries", ["user_id", "conversion_id", "currency"],
                    unique=True, postgresql_where=sa.text("conversion_id IS NOT NULL"))


def downgrade() -> None:
    op.execute(LOCKS)
    changed, by_hand = op.get_bind().execute(sa.text(
        "SELECT (SELECT count(*) FROM paper_accounts"
        "        WHERE home_currency <> 'USD' OR after_sale <> 'keep' OR fx_spread IS NOT NULL),"
        " (SELECT count(*) FROM paper_entries WHERE conversion_id IS NOT NULL)")).one()
    if changed or by_hand:
        raise RuntimeError(f"cannot downgrade: {changed} paper accounts have settings of their own, and {by_hand} "
                           "ledger entries are conversions made by hand; the release before knows neither")
    op.drop_index("uq_paper_entries_conversion", "paper_entries")
    op.drop_constraint("ck_paper_entries_conversion", "paper_entries")
    op.drop_constraint("ck_paper_entries_reason", "paper_entries")
    op.create_check_constraint("ck_paper_entries_reason", "paper_entries", ENTRY_REASONS + CONVERSION)
    op.drop_column("paper_entries", "conversion_id")
    for name in ("ck_paper_accounts_spread", "ck_paper_accounts_after_sale", "ck_paper_accounts_home"):
        op.drop_constraint(name, "paper_accounts")
    for column in ("fx_spread", "after_sale", "home_currency"):
        op.drop_column("paper_accounts", column)
