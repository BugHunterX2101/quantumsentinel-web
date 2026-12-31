# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — the paper account's profit in three parts (R7-B2-6).

What the account has gained since it opened is what the opening dollars would
be worth today, taken from what it holds today (paper_broker.account_snapshot,
``total_pnl``). ``split`` says where that came from:

* **price**: what the shares gained in their own currency: at the exchange
  rate of the sale for those sold, and at today's for those held.
* **currency**: what money gained by not being in dollars any more. For a
  holding it is the move of what was paid for it, from the buy to the sale or
  to today. The cash line has that of the cash, what a sale brought in
  included, for as long as it was held.
* **conversion cost**: what each conversion brought in less than its rate
  alone would have, counted in the dollars of that moment. It is never
  positive.

They add up in every home currency, whichever it was when the money moved: the
opening dollars are the base, so the home currency only scales the result.
That is why no rate of the home currency is needed for any day but today.

The money comes from the ledger. The trades filled before there was one are
taken from their own rows: they were all booked in dollars.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext

from sqlalchemy import exists, func, select
from sqlalchemy.orm import Session

from .. import models
from ..config import PAPER_INITIAL_CASH
from . import fx_rates, fx_sheets, paper_broker, portfolio_service

_Entry = models.PaperEntry
_Trade = models.Trade
_TRADE = (_Trade.asset, _Trade.currency.label("paid_in"), _Trade.side, _Trade.quantity, _Trade.filled_price,
          _Trade.price_unit, _Trade.filled_at)


@dataclass
class _Holding:
    """What an account did with one asset in one currency. Money is in
    millionths, of that currency unless it says dollars."""
    unit: str | None = None
    quantity: Decimal = Decimal(0)
    cost: Decimal = Decimal(0)              # of what is still held
    cost_dollars: Decimal = Decimal(0)      # the same, in the dollars of the day it was bought
    gain: Decimal = Decimal(0)              # what sales brought in above the cost of what was sold
    gain_dollars: Decimal = Decimal(0)      # the same, in the dollars of the day of each sale
    moved_dollars: Decimal = Decimal(0)     # the currency's move on what was sold
    converted_dollars: Decimal = Decimal(0)     # what its conversions cost, as a loss

    def trade(self, side: str, quantity: Decimal, amount: int, per_dollar: Decimal) -> None:
        """At average cost, and with a sale never below nothing held, as
        portfolio_service.rebuild_positions counts it."""
        if side == "buy":
            self.quantity += quantity
            self.cost += amount
            self.cost_dollars += amount / per_dollar
            return
        part = min(quantity, self.quantity) / self.quantity if self.quantity else Decimal(0)
        gain = amount - self.cost * part
        self.gain += gain
        self.gain_dollars += gain / per_dollar
        self.moved_dollars += self.cost * part / per_dollar - self.cost_dollars * part
        self.cost -= self.cost * part
        self.cost_dollars -= self.cost_dollars * part
        self.quantity -= min(quantity, self.quantity)


def split(db: Session, user_id: str, rates: fx_sheets.HomeRates) -> dict:
    """The profit of the account and of everything it ever held, in the home
    currency. The parts of a line add up to its ``total``, and the lines to
    the account's."""
    paper_broker.get_or_create_balance(db, user_id)
    # One statement, so that a fill at this moment is in it whole or not at
    # all. A trade without an entry is from before the ledger.
    entries = db.execute(
        select(_Entry.currency, _Entry.amount_micros, _Entry.reason, _Entry.trade_id, *_TRADE,
               func.json_extract_path_text(models.FxSheet.rates, _Entry.currency, "per_dollar").label("per_dollar"))
        .outerjoin(_Trade, _Trade.id == _Entry.trade_id).outerjoin(models.FxSheet, models.FxSheet.id == _Entry.sheet_id)
        .where(_Entry.user_id == user_id).order_by(_Entry.id)
    ).all()
    unrecorded = db.execute(
        select(*_TRADE).where(
            _Trade.user_id == user_id, _Trade.status == "FILLED", _Trade.filled_price.is_not(None),
            ~exists().where(_Entry.trade_id == _Trade.id)).order_by(_Trade.filled_at)
    ).all()
    with localcontext() as exact:
        exact.prec = 50
        return _split(entries, unrecorded, rates)


def _split(entries, unrecorded, rates: fx_sheets.HomeRates) -> dict:
    holdings: dict[tuple[str, str], _Holding] = {}
    trades = []         # (row, amount, units of its currency a dollar bought)
    before = 0          # what the trades from before the ledger brought in
    for t in unrecorded:
        amount = paper_broker.cost_micros(t.quantity, t.filled_price, fx_rates.booked_unit(t.price_unit))
        before += amount if t.side == "sell" else -amount
        trades.append((t, amount, Decimal(1)))

    opening = 0
    last = {fx_rates.DOLLAR: Decimal(1)}
    moved: dict[str, Decimal] = {}          # by all conversions, per currency
    moved_dollars = by_hand = Decimal(0)    # the same in the dollars of the day, and the part made by hand
    for e in entries:
        if e.reason == "opening":
            opening += e.amount_micros
            continue
        # A share can be bought with, or sold for, money that is already
        # there while its currency has no usable rate. Then it is the last one
        # this account's money moved at, and there is one: the currency came
        # from a conversion.
        per_dollar = last[e.currency] = Decimal(e.per_dollar) if e.per_dollar else last[e.currency]
        if e.reason != "convert":
            trades.append((e, abs(e.amount_micros), per_dollar))
            continue
        dollars = e.amount_micros / per_dollar
        moved[e.currency] = moved.get(e.currency, 0) + e.amount_micros
        moved_dollars += dollars
        if e.trade_id is None:
            by_hand += dollars
        else:
            holdings.setdefault((e.asset, e.paid_in), _Holding()).converted_dollars += dollars
    # In the order they were filled, as the positions are built.
    for t, amount, per_dollar in sorted(trades, key=lambda row: (row[0].filled_at is None, row[0].filled_at)):
        h = holdings.setdefault((t.asset, t.paid_in), _Holding())
        h.unit = t.price_unit or h.unit
        h.trade(t.side, t.quantity, amount, per_dollar)

    dollar = rates.worth(fx_rates.DOLLAR)
    lines, stale = [], False
    of_cash = sum((amount * rates.worth(c) for c, amount in moved.items()), Decimal(0)) - moved_dollars * dollar
    for (asset, currency), h in holdings.items():
        worth, value = rates.worth(currency), h.cost
        if h.quantity:
            mark, old = portfolio_service.mark(asset, h.unit)
            stale = stale or old
            if mark is not None:        # without one it is carried at cost, as a position is
                value = h.quantity * fx_rates.booked_unit(h.unit).to_major(Decimal(str(mark))) * paper_broker.MICROS
        move = h.cost * worth + (h.moved_dollars - h.cost_dollars) * dollar
        # The rest of what the conversions' money moved by is the cash's,
        # with what the sales' gains moved by since.
        of_cash += h.gain * worth - h.gain_dollars * dollar - move
        lines.append({"asset": asset, "currency": currency, "quantity": float(h.quantity),
                      **_line((value - h.cost) * worth + h.gain_dollars * dollar, move, h.converted_dollars * dollar)})
    lines.sort(key=lambda line: (not line["quantity"], line["asset"], line["currency"]))
    cash = _line(Decimal(0), of_cash, by_hand * dollar)
    # What the account opened with, if that is not PAPER_INITIAL_CASH and the
    # trades before the ledger: the setting was changed since, or those trades
    # had spent more than there was.
    difference = (opening - before - paper_broker.to_micros(PAPER_INITIAL_CASH)) * dollar
    parts = {part: _add(line[part] for line in (*lines, cash)) for part in _PARTS}
    difference = paper_broker.from_micros(round(difference))
    return {"home_currency": rates.home, **parts, "opening_difference": difference,
            "total": _add((*parts.values(), difference)), "holdings": lines, "cash": cash,
            "prices_stale": stale, "rates_stale": rates.stale}


_PARTS = ("price", "currency_move", "conversion_cost")


def _line(*parts: Decimal) -> dict:
    """The three parts, each rounded to a millionth, and what they add up to."""
    rounded = [paper_broker.from_micros(round(part)) for part in parts]
    return {**dict(zip(_PARTS, rounded)), "total": _add(rounded)}


def _add(amounts) -> float:
    return paper_broker.from_micros(sum(map(paper_broker.to_micros, amounts)))
