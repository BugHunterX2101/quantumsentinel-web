# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — the paper account's statement (R7-B2-5): every movement
of cash, newest first, with what it left in its balance and the exchange rate
it was booked with. Read from the append-only ledger (models.PaperEntry)."""
from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import models
from . import paper_broker

_Entry = models.PaperEntry
_Trade = models.Trade


def page(db: Session, user_id: str, currency: str | None = None, before: int | None = None, limit: int = 50) -> dict:
    """``limit`` entries older than the entry ``before``, of one currency or
    of all. ``next_before`` asks for the following page; it is None on the
    last one."""
    paper_broker.get_or_create_balance(db, user_id)
    # The balance after an entry counts every earlier one, so it is summed
    # before the page is cut out.
    entries = select(
        _Entry.id, _Entry.created_at, _Entry.currency, _Entry.amount_micros, _Entry.reason, _Entry.trade_id,
        _Entry.conversion_id, _Entry.sheet_id,
        func.sum(_Entry.amount_micros).over(partition_by=_Entry.currency, order_by=_Entry.id).label("balance"),
    ).where(_Entry.user_id == user_id)
    if currency is not None:
        entries = entries.where(_Entry.currency == currency)
    e = entries.subquery()
    query = (select(e, _Trade.asset, _Trade.side, _Trade.quantity, _Trade.filled_price, _Trade.price_unit)
             .outerjoin(_Trade, _Trade.id == e.c.trade_id).order_by(e.c.id.desc()).limit(limit + 1))
    if before is not None:
        query = query.where(e.c.id < before)
    rows = db.execute(query).all()
    more, rows = len(rows) > limit, rows[:limit]
    sheets = dict(db.execute(select(models.FxSheet.id, models.FxSheet.rates).where(
        models.FxSheet.id.in_({r.sheet_id for r in rows if r.sheet_id}))).tuples().all())
    return {"entries": [_view(r, sheets.get(r.sheet_id, {})) for r in rows],
            "next_before": rows[-1].id if more else None}


def _view(r, rates: dict) -> dict:
    rate = rates.get(r.currency)
    return {
        "id": r.id,
        "at": r.created_at.isoformat(),
        "currency": r.currency,
        "amount": paper_broker.from_micros(r.amount_micros),
        "balance": paper_broker.from_micros(r.balance),
        "reason": r.reason,
        # The trade this paid for or came from. A conversion that a trade
        # needed names it too.
        "trade": None if r.trade_id is None else {
            "order_id": r.trade_id, "asset": r.asset, "side": r.side, "quantity": float(r.quantity),
            "filled_price": None if r.filled_price is None else float(r.filled_price), "price_unit": r.price_unit,
        },
        # Of a conversion made by hand.
        "conversion_id": r.conversion_id,
        # Units of the currency one dollar bought, and when that was quoted.
        "rate": None if rate is None else {
            "per_dollar": float(rate["per_dollar"]), "at": paper_broker.epoch(rate["at"]), "source": rate["source"]},
    }
