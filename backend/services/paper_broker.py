# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — internal paper broker: cash ledger, reservations, fills.

This module is the single authority over paper-account money. An account has
one balance per currency (models.PaperBalance). Every write to one preserves
the invariant ``0 <= reserved_micros <= cash_micros``, which the database
checks too, and happens under that row's lock, so concurrent requests
(threads or separate gunicorn workers) can never spend the same money twice.

An order is paid in the currency its price is in. A buy that this balance
does not cover converts what is missing from the others (paper_funding.py).
While it is open it holds an amount in each balance that would pay, at the
rates of its placement (``trades.holds``); the conversion itself happens at
the fill, at the rates of that moment.

Cash moves only in fill_order and convert, which write the movement to the
append-only ledger (models.PaperEntry) in the same transaction, so the
entries of a balance always add up to its cash (ledger_mismatches). A fill
locks the trade, then the account row, then the balances; a conversion the
last two. The account row serialises one user's fills, so concurrent sells
can never be credited for the same shares, and holds the settings they go by
(fx_sheets.Terms). Whoever locks balances takes them in the order of their
currencies. Exchange rates are read before a transaction, never while it
holds a lock.

Order lifecycle (all transitions are compare-and-set on ``trades.status``)::

    PENDING --(not immediately marketable)--> ACCEPTED --(sweeper)--> FILLED
       |                                          |
       +--> FILLED / EXPIRED (IOC) / REJECTED     +--> CANCELLED / REJECTED

An order is PENDING only while the request that places it runs. One whose
process ended in between is rejected later (reject_abandoned_orders).

A deployment's order is ACCEPTED when it is stored and fills at a later close
(close_orders.py), never in process_open_orders.
"""
from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Callable, TypeVar

from fastapi import HTTPException
from sqlalchemy import Float, and_, case, func, insert, literal, not_, null, or_, select, text, update
from sqlalchemy.orm import Session

from .. import models
from ..config import PAPER_INITIAL_CASH
from . import fx_rates, fx_sheets, order_security, paper_funding, portfolio_service, trading_service
from .fx_sheets import Terms

log = logging.getLogger(__name__)

MICROS = Decimal(1_000_000)
OPEN_STATUSES = ("PENDING", "ACCEPTED")
# Far longer than placing an order takes.
ABANDONED_AFTER = dt.timedelta(minutes=5)
# What every account opens with, whatever its home currency becomes.
OPENING_CURRENCY = fx_rates.DOLLAR
_Account = models.PaperAccount
_Balance = models.PaperBalance
_Entry = models.PaperEntry
_Trade = models.Trade
# An order for a later close can be cancelled until then: after it, whoever
# cancels has seen the price. The database's clock decides, in the update.
CANCELLABLE = or_(_Trade.due_at.is_(None), _Trade.due_at > func.clock_timestamp())


def to_micros(amount) -> int:
    return int((Decimal(str(amount)) * MICROS).to_integral_value(rounding=ROUND_HALF_UP))


def from_micros(micros: int) -> float:
    return float(Decimal(int(micros)) / MICROS)


def money(micros: int, currency: str) -> str:
    amount = f"{from_micros(micros):,.2f}"
    return f"${amount}" if currency == "USD" else f"{amount} {currency}"


def cost_micros(quantity, price, unit: fx_rates.Unit) -> int:
    """``quantity`` at ``price``, in millionths of ``unit``'s currency."""
    return to_micros(Decimal(str(quantity)) * unit.to_major(Decimal(str(price))))


def reference_price(order_type: str, limit_price, stop_price, market_price=None):
    """The price an open buy is reserved at: its limit, or its stop when it
    has none. A market order never rests and uses the price observed at its
    placement."""
    if order_type in ("limit", "stop_limit"):
        return limit_price
    return stop_price if order_type == "stop" else market_price


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


# ---------------------------------------------------------------------------
# Account
# ---------------------------------------------------------------------------

# One statement, because a GET request opens the account of a user who looks
# at it first, and its session commits each statement (database.get_db): an
# account can never be seen without its balance, or a balance without its
# opening entry. Of two requests at once, the later one inserts nothing.
_OPEN_ACCOUNT = text("""
    WITH account AS (
        INSERT INTO paper_accounts (user_id, created_at, updated_at) VALUES (:user_id, :now, :now)
        ON CONFLICT (user_id) DO NOTHING RETURNING user_id
    ), balance AS (
        INSERT INTO paper_balances (user_id, currency, cash_micros, reserved_micros, updated_at)
        SELECT user_id, :currency, :cash, :reserved, :now FROM account
    )
    INSERT INTO paper_entries (user_id, currency, amount_micros, reason, created_at)
    SELECT user_id, :currency, :cash, 'opening', :now FROM account
""")


def get_or_create_balance(db: Session, user_id: str) -> models.PaperBalance:
    """Return the user's dollar balance, opening the account on first use.

    Users who traded before accounts were stored get what their filled
    trades left of the starting cash, so their balance is continuous with
    history. Those trades were all booked in dollars.
    """
    balance = db.get(_Balance, (user_id, OPENING_CURRENCY))
    if balance is not None:
        return balance
    trades = db.execute(select(_Trade).where(_Trade.user_id == user_id)).scalars().all()
    cash = to_micros(PAPER_INITIAL_CASH)
    reserved = 0
    for t in trades:
        if t.status == "FILLED" and t.filled_price is not None:
            amount = cost_micros(t.quantity, t.filled_price, fx_rates.booked_unit(t.price_unit))
            cash += amount if t.side == "sell" else -amount
        elif t.status in OPEN_STATUSES:
            reserved += (t.holds or {}).get(OPENING_CURRENCY, 0)
    cash = max(0, cash)
    db.execute(_OPEN_ACCOUNT, {"user_id": user_id, "currency": OPENING_CURRENCY, "cash": cash,
                               "reserved": min(reserved, cash), "now": _now()})
    db.commit()
    return db.get(_Balance, (user_id, OPENING_CURRENCY))


def change_terms(db: Session, user_id: str, changes: Mapping[str, object]) -> Terms:
    """Change the account's settings (columns of models.PaperAccount) that
    ``changes`` names and return all of them. No money moves: a balance, and
    what an open order holds, stay what they are.

    A new home currency needs a usable rate now (RateUnavailable), and saves
    it: from here on the account can always be valued in it (HomeRates)."""
    get_or_create_balance(db, user_id)
    home = changes.get("home_currency", fx_rates.DOLLAR)
    if home not in (fx_rates.DOLLAR, fx_sheets.terms(db, user_id).home):
        db.rollback()
        sheet = fx_rates.current_sheet()
        sheet.rate(home)
        # The account before the sheet, as in a fill: saving a sheet waits
        # for whoever else is saving the same one.
        fx_sheets.terms(db, user_id, lock=True)
        fx_sheets.record(db, sheet)
    if changes:
        db.execute(update(_Account).where(_Account.user_id == user_id).values(updated_at=_now(), **changes)
                   .execution_options(synchronize_session=False))
    db.commit()
    return fx_sheets.terms(db, user_id)


def balances(db: Session, user_id: str) -> dict[str, tuple[int, int]]:
    """currency -> (cash, reserved), in millionths."""
    return _balances(db, select(_Balance.currency, _Balance.cash_micros, _Balance.reserved_micros)
                     .where(_Balance.user_id == user_id))


def _locked_balances(db: Session, user_id: str) -> dict[str, tuple[int, int]]:
    """The same, each row locked until the transaction ends. Columns, not
    PaperBalance objects: a session returns the values it read earlier for an
    object it already knows."""
    return _balances(db, select(_Balance.currency, _Balance.cash_micros, _Balance.reserved_micros)
                     .where(_Balance.user_id == user_id).order_by(_Balance.currency).with_for_update())


def _balances(db: Session, query) -> dict[str, tuple[int, int]]:
    return {currency: (int(cash), int(reserved)) for currency, cash, reserved in db.execute(query)}


def fund(cost: int, currency: str, held: dict[str, tuple[int, int]], sheet: fx_rates.Sheet | None,
         terms: Terms) -> paper_funding.Funding:
    """How the unreserved part of ``held`` pays ``cost``. Raises as
    paper_funding.plan does."""
    free = {c: cash - reserved for c, (cash, reserved) in held.items()}
    return paper_funding.plan(cost, currency, free, sheet, terms.spread, terms.home)


_T = TypeVar("_T")


def with_rates(db: Session, sheet: fx_rates.Sheet | None, attempt: Callable[[fx_rates.Sheet | None], _T]) -> _T:
    """``attempt(sheet)``. If it turns out to need a conversion and there is
    no sheet, its transaction is rolled back, a sheet is taken with nothing
    locked, and it runs once more."""
    try:
        return attempt(sheet)
    except paper_funding.SheetNeeded:
        db.rollback()
        return attempt(fx_rates.current_sheet())


def try_reserve(db: Session, user_id: str, cost: int, currency: str,
                sheet: fx_rates.Sheet | None = None, terms: Terms = Terms()) -> dict[str, int]:
    """Move what pays for a new buy from available to reserved cash and
    return it, per balance: the order's ``holds``.

    Not committed: the caller commits it together with the order insert, so
    a failed insert rolls the reservation back with it. Raises as
    paper_funding.plan does, with nothing reserved.
    """
    holds = dict(fund(cost, currency, _locked_balances(db, user_id), sheet, terms).takes)
    for c, amount in holds.items():
        db.execute(_update_balance(user_id, c).values(reserved_micros=_Balance.reserved_micros + amount))
    return holds


def _update_balance(user_id: str, currency: str):
    return (update(_Balance).where(_Balance.user_id == user_id, _Balance.currency == currency)
            .values(updated_at=_now()).execution_options(synchronize_session=False))


def _settle(db: Session, user_id: str, moved: dict[str, int], holds: dict[str, int]) -> None:
    """Add ``moved`` to the balances and release ``holds``, in the order of
    their currencies."""
    for c in sorted(moved.keys() | holds.keys()):
        cash, held = _Balance.cash_micros + moved.get(c, 0), holds.get(c, 0)
        reserved = case((_Balance.reserved_micros >= held, _Balance.reserved_micros - held), else_=0)
        result = db.execute(_update_balance(user_id, c).where(cash >= reserved)
                            .values(cash_micros=cash, reserved_micros=reserved))
        if result.rowcount != 1:
            raise RuntimeError(f"the {c} balance does not cover {moved.get(c, 0)} with {held} released")


def ledger_mismatches(db: Session) -> list[dict]:
    """Every balance whose cash is not the sum of its ledger entries. Both are
    written in one transaction, so there is none unless something else wrote
    to the database."""
    booked = func.coalesce(select(func.sum(_Entry.amount_micros)).where(
        _Entry.user_id == _Balance.user_id, _Entry.currency == _Balance.currency).scalar_subquery(), 0)
    rows = db.execute(select(_Balance.user_id, _Balance.currency, _Balance.cash_micros, booked.label("booked"))
                      .where(_Balance.cash_micros != booked).order_by(_Balance.user_id, _Balance.currency))
    return [{"user_id": r.user_id, "currency": r.currency, "cash_micros": r.cash_micros,
             "entries_micros": int(r.booked)} for r in rows]


# ---------------------------------------------------------------------------
# Order transitions
# ---------------------------------------------------------------------------

def _cas_status(db: Session, trade_id: str, to_status: str, *only_if, **values) -> bool:
    # A closed order holds nothing (ck_trades_holds). Its holds never change
    # while it is open, so what the caller read before this is what it held.
    result = db.execute(
        update(_Trade)
        .where(_Trade.id == trade_id, _Trade.status.in_(OPEN_STATUSES), *only_if)
        .values(status=to_status, holds=null(), **values)
        .execution_options(synchronize_session=False)
    )
    return result.rowcount == 1


def close_order(db: Session, trade: models.Trade, to_status: str, *only_if) -> bool:
    """Move an open order to a terminal non-fill status and release its cash,
    if ``only_if`` (SQL conditions) holds as well."""
    holds = trade.holds or {}
    if not _cas_status(db, trade.id, to_status, *only_if):
        db.rollback()
        return False
    _settle(db, trade.user_id, {}, holds)
    db.commit()
    db.refresh(trade)
    return True


def accept_order(db: Session, trade: models.Trade) -> bool:
    """PENDING -> ACCEPTED: the order now rests and keeps its reservation."""
    result = db.execute(
        update(_Trade).where(_Trade.id == trade.id, _Trade.status == "PENDING")
        .values(status="ACCEPTED").execution_options(synchronize_session=False)
    )
    db.commit()
    db.refresh(trade)
    return result.rowcount == 1


@dataclass(frozen=True)
class FillOutcome:
    status: str          # FILLED | NOT_OPEN | REJECTED | WAITING
    reason: str | None = None


class _NoAccount(Exception):
    pass


def fill_order(db: Session, trade: models.Trade, fill_price: float,
               sheet: fx_rates.Sheet | None = None) -> FillOutcome:
    """Atomically fill an open order and settle cash in one transaction.

    A buy whose actual cost exceeds what the account can pay (possible only
    when a stop order gaps through its trigger, or an exchange rate moves
    while the order rests) is rejected rather than overdrawing: the paper
    account is a cash account with no margin. A sell larger than the current
    holding is rejected for the same reason, since crediting its full
    proceeds would mint cash from a phantom position.

    A buy that needs a conversion no usable rate exists for is WAITING:
    nothing changed, and the order is still open. A sale never waits for one:
    if what it brings in was to be converted, it is kept, and ``reason`` says
    so.

    ``sheet`` is the rates to convert at. Without one, a sheet is taken when
    the order or the account's home is in another currency than dollars, and
    otherwise only if the order needs a conversion.
    """
    if sheet is None and (trade.currency != fx_rates.DOLLAR
                          or (fx_sheets.terms(db, trade.user_id) or Terms()).home != fx_rates.DOLLAR):
        db.rollback()
        sheet = fx_rates.current_sheet()
    try:
        return with_rates(db, sheet, lambda rates: _fill(db, trade, fill_price, rates))
    except _NoAccount:
        # An order from before accounts were stored, whose user has not
        # looked at the account since.
        db.rollback()
        get_or_create_balance(db, trade.user_id)
        return fill_order(db, trade, fill_price, sheet)
    except paper_funding.InsufficientCash:
        db.rollback()
        close_order(db, trade, "REJECTED")
        return FillOutcome("REJECTED", "insufficient available cash at fill")
    except fx_rates.RateUnavailable as exc:
        db.rollback()
        return FillOutcome("WAITING", str(exc))


def _fill(db: Session, trade: models.Trade, fill_price: float, sheet: fx_rates.Sheet | None) -> FillOutcome:
    user_id, currency, holds = trade.user_id, trade.currency, trade.holds or {}
    cost = cost_micros(trade.quantity, fill_price, fx_rates.booked_unit(trade.price_unit))
    if not _cas_status(db, trade.id, "FILLED", filled_price=fill_price, filled_at=_now()):
        db.rollback()
        return FillOutcome("NOT_OPEN")
    # Serialises this user's fills across every process: the holding check and
    # the positions rebuild below each see every fill before this one.
    terms = fx_sheets.terms(db, user_id, lock=True)
    if terms is None:
        raise _NoAccount
    held = _locked_balances(db, user_id)
    reason = None

    # (currency, amount, reason) of every ledger entry.
    entries: list[tuple[str, int, str]] = []
    if trade.side == "buy":
        # Every balance less what other orders hold in it.
        funding = fund(cost, currency, {c: (cash, max(0, reserved - holds.get(c, 0)))
                                        for c, (cash, reserved) in held.items()}, sheet, terms)
        if funding.converted:
            entries = [(c, -amount, "convert") for c, amount in funding.takes.items() if c != currency]
            entries.append((currency, funding.converted, "convert"))
        entries.append((currency, -cost, "buy"))
    else:
        # Concurrent sells of one holding must not each be credited, so the
        # holding is read under the account lock, from the filled trades
        # themselves.
        if Decimal(str(trade.quantity)) > held_quantity(db, user_id, trade.asset, currency, trade.id):
            db.rollback()
            close_order(db, trade, "REJECTED")
            return FillOutcome("REJECTED", "sell quantity exceeds the current position")
        entries.append((currency, cost, "sell"))
        if terms.after_sale == "convert" and currency != terms.home:
            if sheet is None:
                raise paper_funding.SheetNeeded
            try:
                bought = paper_funding.proceeds(cost, currency, terms.home, sheet, terms.spread)
            except fx_rates.RateUnavailable as exc:
                bought, reason = 0, f"{exc}; the {currency} from this sale was not converted"
            if bought:          # a sale of next to nothing brings in less than a conversion can
                entries += [(currency, -cost, "convert"), (terms.home, bought, "convert")]
    # The rates behind a conversion, and behind any trade that is not in
    # dollars or whose account does not count in them: its profit is later
    # split into price and currency.
    foreign = {currency, terms.home} - {fx_rates.DOLLAR}
    book_sheet = len(entries) > 1 or (sheet is not None and not foreign.isdisjoint(sheet.rates))
    _book(db, user_id, held, entries, holds, sheet if book_sheet else None, trade_id=trade.id)
    portfolio_service.rebuild_positions(db, user_id)
    db.commit()
    db.refresh(trade)
    return FillOutcome("FILLED", reason)


def _book(db: Session, user_id: str, held: Mapping[str, object], entries: list[tuple[str, int, str]],
          holds: dict[str, int], sheet: fx_rates.Sheet | None, **of) -> None:
    """Write ledger ``entries`` (currency, amount, reason), move the balances
    by them and release ``holds``. ``held`` is the balances there are, locked;
    ``of`` the trade or the conversion the entries belong to."""
    moved: dict[str, int] = {}
    for c, amount, _reason in entries:
        moved[c] = moved.get(c, 0) + amount
    for c in sorted(moved.keys() - held.keys()):
        db.execute(insert(_Balance).values(user_id=user_id, currency=c, cash_micros=0, reserved_micros=0,
                                           updated_at=_now()))
    _settle(db, user_id, moved, holds)
    sheet_id = None if sheet is None else fx_sheets.record(db, sheet)
    db.execute(insert(_Entry.__table__), [
        {"user_id": user_id, "currency": c, "amount_micros": amount, "reason": reason, "sheet_id": sheet_id,
         "created_at": _now(), **of} for c, amount, reason in entries])


# ---------------------------------------------------------------------------
# Conversions by hand
# ---------------------------------------------------------------------------

class ConversionRefused(Exception):
    """Nothing moved. ``conflict``: the conversion id was used for another
    conversion."""

    def __init__(self, message: str, conflict: bool = False):
        self.conflict = conflict
        super().__init__(message)


def convert(db: Session, user_id: str, conversion_id: str, source: str, target: str, amount: int) -> tuple[dict, bool]:
    """Convert ``amount`` millionths of ``source`` that no open order holds
    into ``target``, at the current rates and the account's spread. Returns
    the conversion, and whether this call made it: a request repeated under
    the same ``conversion_id`` gets the one that was made.

    Raises ConversionRefused or fx_rates.RateUnavailable, with nothing moved.
    """
    asked = (source, target, amount)
    made = _conversion(db, user_id, conversion_id, asked)
    if made is not None:
        return made, False
    get_or_create_balance(db, user_id)
    db.rollback()
    sheet = fx_rates.current_sheet()
    terms = fx_sheets.terms(db, user_id, lock=True)
    # The same request may have come twice at once: the account's lock lets
    # one of them through at a time.
    made = _conversion(db, user_id, conversion_id, asked)
    if made is not None:
        db.rollback()
        return made, False
    try:
        held = _locked_balances(db, user_id)
        cash, reserved = held.get(source, (0, 0))
        if amount > cash - reserved:
            raise ConversionRefused(f"insufficient available cash: {money(amount, source)} asked for, "
                                    f"{money(cash - reserved, source)} available")
        bought = paper_funding.proceeds(amount, source, target, sheet, terms.spread)
        if not bought:
            raise ConversionRefused(f"{source} {from_micros(amount):f} is too little to convert into {target}")
        _book(db, user_id, held, [(source, -amount, "convert"), (target, bought, "convert")], {}, sheet,
              conversion_id=conversion_id)
        db.commit()
    except Exception:
        db.rollback()
        raise
    return _conversion(db, user_id, conversion_id, asked), True


def _conversion(db: Session, user_id: str, conversion_id: str, asked: tuple[str, str, int]) -> dict | None:
    """The conversion made under ``conversion_id``, from its two entries.
    Raises ConversionRefused if it is not the one ``asked`` for."""
    sides = db.execute(
        select(_Entry.currency, _Entry.amount_micros, _Entry.created_at, models.FxSheet.rates)
        .join(models.FxSheet, models.FxSheet.id == _Entry.sheet_id)
        .where(_Entry.user_id == user_id, _Entry.conversion_id == conversion_id).order_by(_Entry.amount_micros)
    ).all()
    if not sides:
        return None
    gave, got = sides
    if asked != (gave.currency, got.currency, -gave.amount_micros):
        raise ConversionRefused("Idempotency-Key was already used with different payload", conflict=True)
    rates = {c: gave.rates[c] for c in (gave.currency, got.currency)}
    rate = Decimal(rates[got.currency]["per_dollar"]) / Decimal(rates[gave.currency]["per_dollar"])
    return {
        "conversion_id": conversion_id,
        "from_currency": gave.currency, "amount": from_micros(-gave.amount_micros),
        "to_currency": got.currency, "received": from_micros(got.amount_micros),
        # What one unit of from_currency was worth before the spread, and when
        # the older of the two rates behind it was quoted.
        "rate": float(rate),
        "rate_at": epoch(min(r["at"] for r in rates.values())),
        "converted_at": gave.created_at.isoformat(),
    }


def epoch(seconds: float) -> str:
    return dt.datetime.fromtimestamp(seconds, dt.timezone.utc).isoformat()


def held_quantity(db: Session, user_id: str, asset: str, currency: str,
                  exclude_trade_id: str | None = None) -> Decimal:
    """Quantity held in ``currency``, exactly as the positions rebuild counts
    it (portfolio_service.rebuild_positions): filled buys and sells in fill
    order, a sell never taking the holding below zero."""
    query = select(_Trade.side, _Trade.quantity).where(
        _Trade.user_id == user_id, _Trade.asset == asset, _Trade.currency == currency, _Trade.status == "FILLED"
    ).order_by(_Trade.filled_at)
    if exclude_trade_id is not None:
        query = query.where(_Trade.id != exclude_trade_id)
    held = Decimal(0)
    for side, quantity in db.execute(query):
        held = held + quantity if side == "buy" else max(Decimal(0), held - quantity)
    return held


# ---------------------------------------------------------------------------
# Read models
# ---------------------------------------------------------------------------

def open_order_exposure(db: Session, user_id: str, rates: fx_sheets.HomeRates) -> tuple[dict[str, float], dict[str, float]]:
    """Per-asset (cash held for buys, in the home currency; pending sell quantity)."""
    rows = db.execute(
        select(_Trade.asset, _Trade.side, _Trade.quantity, _Trade.holds)
        .where(_Trade.user_id == user_id, _Trade.status.in_(OPEN_STATUSES))
    ).all()
    buy_holds: dict[str, dict[str, int]] = {}
    pending_sell: dict[str, float] = {}
    for asset, side, quantity, holds in rows:
        if side == "buy":
            of_asset = buy_holds.setdefault(asset, {})
            for c, amount in (holds or {}).items():
                of_asset[c] = of_asset.get(c, 0) + amount
        else:
            pending_sell[asset] = pending_sell.get(asset, 0.0) + float(quantity)
    return {asset: from_micros(_in_home(holds, rates)) for asset, holds in buy_holds.items()}, pending_sell


def _in_home(amounts: dict[str, int], rates: fx_sheets.HomeRates) -> int:
    """Millionths per currency, together, in millionths of the home currency."""
    return sum(amount if c == rates.home else to_micros(Decimal(amount) / MICROS * rates.worth(c))
               for c, amount in amounts.items() if amount)


def account_snapshot(db: Session, user_id: str, positions: list[dict],
                     rates: fx_sheets.HomeRates | None = None) -> dict:
    """Cash, buying power and exposure computed from current positions, in the
    account's home currency, the cash in each currency, and the settings.

    Exposure is measured on what is held now (quantity x mark), so a closed
    round trip contributes nothing — unlike summing historical trade notional.
    ``positions`` come from get_positions_with_pnl, given the same ``rates``.
    ``initial_cash`` is the dollars the account opened with at today's rate,
    so ``total_pnl`` counts what they gained or lost in the home currency
    since as neither.
    """
    rates = rates or fx_sheets.home_rates(db, user_id)
    get_or_create_balance(db, user_id)
    initial_cash = PAPER_INITIAL_CASH * float(rates.worth(OPENING_CURRENCY))
    held = balances(db, user_id)
    cash = _in_home({c: total for c, (total, _) in held.items()}, rates)
    reserved = _in_home({c: part for c, (_, part) in held.items()}, rates)
    # Unrounded quantity x mark: the per-row market_value is rounded for display.
    values = [float(p["quantity"]) * float(p["current_price"]) * p["home_per_price"] for p in positions]
    long_exposure = sum(v for v in values if v > 0)
    short_exposure = -sum(v for v in values if v < 0)
    equity = from_micros(cash) + sum(values)
    in_shares: dict[str, float] = {}
    for p, value in zip(positions, values):
        in_shares[p["currency"]] = in_shares.get(p["currency"], 0.0) + value
    in_cash = {c: from_micros(_in_home({c: total}, rates)) for c, (total, _) in held.items()}
    terms = fx_sheets.terms(db, user_id)
    return {
        "currency": rates.home,
        "after_sale": terms.after_sale,
        "fx_spread": float(terms.spread),
        "initial_cash": initial_cash,
        "cash": from_micros(cash),
        "reserved_cash": from_micros(reserved),
        "available_cash": from_micros(cash - reserved),
        "balances": [{"currency": c, "cash": from_micros(total), "reserved_cash": from_micros(part),
                      "available_cash": from_micros(total - part), "value": in_cash[c]}
                     for c, (total, part) in sorted(held.items(), key=lambda b: (b[0] != rates.home, b[0]))],
        "positions_value": round(sum(values), 6),
        # What the account loses or gains if a currency moves. All of it
        # together is the equity.
        "by_currency": [{"currency": c, "cash": in_cash.get(c, 0.0), "positions": round(in_shares.get(c, 0.0), 6),
                         "value": round(in_cash.get(c, 0.0) + in_shares.get(c, 0.0), 6),
                         "share_of_equity": round((in_cash.get(c, 0.0) + in_shares.get(c, 0.0)) / equity, 6)
                         if equity else 0.0}
                        for c in sorted(in_cash.keys() | in_shares.keys(), key=lambda c: (c != rates.home, c))
                        if in_cash.get(c) or in_shares.get(c)],
        "equity": round(equity, 6),
        "total_pnl": round(equity - initial_cash, 6),
        "gross_exposure": round(long_exposure + short_exposure, 6),
        "net_exposure": round(long_exposure - short_exposure, 6),
        "long_exposure": round(long_exposure, 6),
        "short_exposure": round(short_exposure, 6),
        "prices_stale": any(p.get("price_stale") for p in positions),
        "rates_stale": rates.stale,
    }


# ---------------------------------------------------------------------------
# Resting-order sweeper
# ---------------------------------------------------------------------------

def process_open_orders(db: Session, redis_client=None) -> list[tuple[models.Trade, FillOutcome]]:
    """Fill every resting order that the current market has made executable.

    Called by the background sweeper, never by a read endpoint. One price
    fetch per asset; an asset without a current price is skipped (its orders
    stay open) rather than filled at a guessed price. Safe to run from
    several workers at once: each fill is a compare-and-set.

    An order for a later close is not one of these (close_orders.settle).

    Only the orders the current price can act on are loaded (see
    _actionable): a book of resting orders far from the market costs one
    small indexed query per asset, not a load of every order every sweep.

    An order's prices are compared only with a quote counted in the same
    unit (_same_unit): 124 pounds would fill a limit of 200 pence. One whose
    asset is quoted in something else for now waits, and so does a buy whose
    conversion has no usable rate.

    A kill switch holds the fills it covers; the orders stay open, can be
    cancelled, and fill again once it is cleared. ``redis_client`` is the
    app's own: without it, a switch set in another process is not seen.
    """
    assets = db.execute(
        select(_Trade.asset).where(_Trade.status == "ACCEPTED", _Trade.due_at.is_(None)).distinct()
    ).scalars().all()

    outcomes: list[tuple[models.Trade, FillOutcome]] = []
    for asset in assets:
        try:
            last, currency = trading_service.get_quote(asset)
        except trading_service.StaleMarketData as exc:
            last, currency = None, exc.currency
        except trading_service.MarketDataUnavailable:
            continue
        if currency not in (None, "USD"):
            outcomes += _turn_down_unconverted_buys(db, asset, currency)
        if last is None:
            continue
        trades = db.execute(
            select(_Trade).where(_Trade.status == "ACCEPTED", _Trade.asset == asset, _Trade.due_at.is_(None),
                                 _same_unit(currency), _actionable(last))
            .order_by(_Trade.submitted_at)
        ).scalars().all()
        for t in trades:
            limit = float(t.limit_price) if t.limit_price is not None else None
            stop = float(t.stop_price) if t.stop_price is not None else None
            if t.order_type == "limit" and limit is not None:
                fill_price = trading_service.check_pending_limit_fill(asset, t.side, limit, last_price=last)
            elif t.order_type in ("stop", "stop_limit") and stop is not None:
                fill = trading_service.simulate_fill(asset, t.side, float(t.quantity), t.order_type,
                                                     limit, stop, last_price=last)
                fill_price = fill["filled_price"] if fill["status"] == "FILLED" else None
                if fill_price is None and t.order_type == "stop_limit" and stop_triggered(t.side, stop, last):
                    # A triggered stop-limit is a live limit order from now on;
                    # later sweeps must not re-test the stop and "untrigger" it.
                    db.execute(update(_Trade).where(_Trade.id == t.id, _Trade.status == "ACCEPTED")
                               .values(order_type="limit").execution_options(synchronize_session=False))
                    db.commit()
            else:
                fill_price = last
            if fill_price is not None:
                try:
                    halted = order_security.kill_switch_set(
                        [("global", None), ("user", t.user_id), ("asset", asset)], redis_client)
                except HTTPException:
                    log.warning("kill switches cannot be read: no resting order is filled")
                    return outcomes
                if halted:
                    continue
                outcome = fill_order(db, t, fill_price)
                if outcome.status == "WAITING":
                    log.info("resting order %s waits: %s", t.id, outcome.reason)
                else:
                    outcomes.append((t, outcome))
    return outcomes


def reject_abandoned_orders(db: Session) -> list[tuple[models.Trade, FillOutcome]]:
    """Reject the orders whose process ended before it filled or rested them,
    and release their cash. Called by the sweeper.

    They are not filled or rested now: the price they were checked against is
    gone, and whoever placed them never got an answer. Should the request
    still run after all, its own transition finds the order closed
    (_cas_status) and changes nothing.
    """
    abandoned = db.execute(
        select(_Trade).where(_Trade.status == "PENDING", _Trade.submitted_at < _now() - ABANDONED_AFTER)
        .order_by(_Trade.submitted_at)
    ).scalars().all()
    reason = "the server stopped while placing this order; nothing was bought or sold"
    return [(t, FillOutcome("REJECTED", reason)) for t in abandoned if close_order(db, t, "REJECTED")]


def _same_unit(currency: str | None):
    """SQL for the orders whose prices are counted in what the quote is.

    An order from before units were recorded took the quote's number for
    dollars. One that sells is still closed that way, the way its shares were
    bought; one that buys fills only if they really are dollars."""
    unrecorded = _Trade.price_unit.is_(None)
    fits = or_(and_(unrecorded, _Trade.side == "sell"), _Trade.price_unit == literal(currency or ""))
    return or_(fits, unrecorded) if currency == "USD" else fits


def _turn_down_unconverted_buys(db: Session, asset: str, currency: str) -> list[tuple[models.Trade, FillOutcome]]:
    """Reject the resting buys of ``asset`` that took a price in ``currency``
    for dollars, and release their cash."""
    reason = (f"{asset} is priced in {currency}, and this order was placed when its price was taken for dollars; "
              "place it again to pay in the right currency")
    buys = db.execute(
        select(_Trade).where(_Trade.status == "ACCEPTED", _Trade.asset == asset, _Trade.side == "buy",
                             _Trade.price_unit.is_(None))
        .order_by(_Trade.submitted_at)
    ).scalars().all()
    return [(t, FillOutcome("REJECTED", reason)) for t in buys if close_order(db, t, "REJECTED")]


def _actionable(last: float):
    """SQL for exactly the resting orders the sweep loop below acts on at
    price ``last``: marketable limits, triggered stops and stop-limits (a
    triggered stop-limit that is not marketable is converted to a limit),
    and any order without the price its type needs (filled at ``last``).

    ``last`` is bound as float8 so PostgreSQL compares in the same double
    precision as the Python checks that make the final decision.
    """
    p = literal(last, Float)
    has_limit = and_(_Trade.order_type == "limit", _Trade.limit_price.is_not(None))
    has_stop = and_(_Trade.order_type.in_(("stop", "stop_limit")), _Trade.stop_price.is_not(None))
    return or_(
        and_(has_limit, or_(and_(_Trade.side == "buy", _Trade.limit_price >= p),
                            and_(_Trade.side == "sell", _Trade.limit_price <= p))),
        and_(has_stop, or_(and_(_Trade.side == "buy", _Trade.stop_price <= p),
                           and_(_Trade.side == "sell", _Trade.stop_price >= p))),
        and_(not_(has_limit), not_(has_stop)),
    )


def stop_triggered(side: str, stop: float, last: float) -> bool:
    return last >= stop if side == "buy" else last <= stop
