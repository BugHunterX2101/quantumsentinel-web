# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Orders that fill at a later close (services/close_orders.py).

``trades`` gets, for the order type ``on_close`` alone:

* ``fill_session``: the session whose close fills the order;
* ``due_at``: when that close is. The order can be cancelled until then;
* ``book_by``: when the close has to be known by;
* ``executed_at``: when the sweeper found the order due and in force. It is
  booked afterwards.

A CHECK holds the first three to exactly the orders of that type. An API
process of the release before, still running while this is applied, goes on
working: no order has that type yet.

The downgrade refuses once an order has it: the release before would fill it
at whatever the price is.

Revision ID: 0038
Revises: 0037
Create Date: 2027-01-01
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0038"
down_revision: Union[str, None] = "0037"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("trades", sa.Column("fill_session", sa.Date(), nullable=True))
    for name in ("due_at", "book_by", "executed_at"):
        op.add_column("trades", sa.Column(name, sa.DateTime(timezone=True), nullable=True))
    op.create_check_constraint(
        "ck_trades_on_close", "trades",
        "num_nonnulls(fill_session, due_at, book_by) = CASE WHEN order_type = 'on_close' THEN 3 ELSE 0 END"
        " AND (executed_at IS NULL OR (due_at IS NOT NULL AND executed_at >= due_at))")


def downgrade() -> None:
    op.execute("LOCK TABLE trades IN ACCESS EXCLUSIVE MODE")
    placed = op.get_bind().execute(sa.text("SELECT count(*) FROM trades WHERE order_type = 'on_close'")).scalar_one()
    if placed:
        raise RuntimeError(f"cannot downgrade: {placed} orders are for a close, and the release before would fill "
                           "them at any price")
    op.drop_constraint("ck_trades_on_close", "trades", type_="check")
    for name in ("executed_at", "book_by", "due_at", "fill_session"):
        op.drop_column("trades", name)
