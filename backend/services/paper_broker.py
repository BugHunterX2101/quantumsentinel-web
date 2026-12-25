# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — internal paper broker: cash ledger, reservations, fills.

This module is the single authority over paper-account money. An account has
one balance per currency (models.PaperBalance). Every write to one preserves
the invariant ``0 <= reserved_micros <= cash_micros``, which the database
checks too, and is a single conditional UPDATE, so concurrent requests
(threads or separate gunicorn workers) can never spend the same dollars twice.

Cash moves only in fill_order, which writes the movement to the append-only
ledger (models.PaperEntry) in the same transaction, so the entries of a
balance always add up to its cash (ledger_mismatches). A fill locks the
trade, then the account row, then the balance. The account row serialises one
user's fills, so concurrent sells can never be credited for the same shares.

Order lifecycle (all transitions are compare-and-set on ``trades.status``)::

    PENDING --(not immediately marketable)--> ACCEPTED --(sweeper)--> FILLED
       |                                          |
       +--> FILLED / EXPIRED (IOC) / REJECTED     +--> CANCELLED / REJECTED
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

from sqlalchemy import Float, and_, case, func, insert, literal, not_, or_, select, text, update
from sqlalchemy.orm import Session

from .. import models
from ..config import PAPER_INITIAL_CASH
from . import portfolio_service, trading_service

MICROS = Decimal(1_000_000)
# What every account holds. Nothing converts a price yet, so an account buys
# only what is priced in it: one 7203.T at 3,314 yen would take $3,314.
CURRENCY = "USD"
OPEN_STATUSES = ("PENDING", "ACCEPTED")
_Account = models.PaperAccount
_Balance = models.PaperBalance
_Entry = models.PaperEntry
_Trade = models.Trade


def to_micros(amount) -> int:
    return int((Decimal(str(amount)) * MICROS).to_integral_value(rounding=ROUND_HALF_UP))


def from_micros(micros: int) -> float:
    return float(Decimal(int(micros)) / MICROS)


def notional_micros(quantity, price) -> int:
    return to_micros(Decimal(str(quantity)) * Decimal(str(price)))


def reservation_micros(side: str, quantity, order_type: str, limit_price, stop_price,
                       market_price=None) -> int:
    """Cash a buy order must hold while open. Sells reserve no cash.

    Derived purely from the order's own fields (market orders excepted, which
    use the price observed at placement and never rest), so the amount
    released later is bit-identical to the amount reserved.
    """
    if side != "buy":
        return 0
    if order_type in ("limit", "stop_limit"):
        reference = limit_price
    elif order_type == "stop":
        reference = stop_price
    else:
        reference = market_price
    if reference is None:
        return 0
    return notional_micros(quantity, reference)


def trade_reservation_micros(trade: models.Trade) -> int:
    """Reservation held by a persisted open order (market orders never rest)."""
    if trade.order_type == "market":
        return 0
    return reservation_micros(trade.side, trade.quantity, trade.order_type,
                              trade.limit_price, trade.stop_price)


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
    """Return the user's CURRENCY balance, opening the account on first use.

    Users who traded before accounts were stored get what their filled
    trades left of the starting cash, so their balance is continuous with
    history.
    """
    balance = db.get(_Balance, (user_id, CURRENCY))
    if balance is not None:
        return balance
    trades = db.execute(select(_Trade).where(_Trade.user_id == user_id)).scalars().all()
    cash = to_micros(PAPER_INITIAL_CASH)
    reserved = 0
    for t in trades:
        if t.status == "FILLED" and t.filled_price is not None:
            amount = notional_micros(t.quantity, t.filled_price)
            cash += amount if t.side == "sell" else -amount
        elif t.status in OPEN_STATUSES:
            reserved += trade_reservation_micros(t)
    cash = max(0, cash)
    db.execute(_OPEN_ACCOUNT, {"user_id": user_id, "currency": CURRENCY, "cash": cash,
                               "reserved": min(reserved, cash), "now": _now()})
    db.commit()
    return db.get(_Balance, (user_id, CURRENCY))


def try_reserve(db: Session, user_id: str, amount: int) -> bool:
    """Atomically move ``amount`` from available to reserved cash.

    Not committed: the caller commits it together with the order insert, so
    a failed insert rolls the reservation back with it.
    """
    if amount <= 0:
        return True
    result = db.execute(
        _update_balance(user_id)
        .where(_Balance.cash_micros - _Balance.reserved_micros >= amount)
        .values(reserved_micros=_Balance.reserved_micros + amount)
    )
    return result.rowcount == 1


def _update_balance(user_id: str):
    return (update(_Balance).where(_Balance.user_id == user_id, _Balance.currency == CURRENCY)
            .values(updated_at=_now()).execution_options(synchronize_session=False))


def _released(amount: int):
    return case((_Balance.reserved_micros >= amount, _Balance.reserved_micros - amount), else_=0)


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

def _cas_status(db: Session, trade_id: str, to_status: str, **values) -> bool:
    result = db.execute(
        update(_Trade)
        .where(_Trade.id == trade_id, _Trade.status.in_(OPEN_STATUSES))
        .values(status=to_status, **values)
        .execution_options(synchronize_session=False)
    )
    return result.rowcount == 1


def close_order(db: Session, trade: models.Trade, to_status: str, reserved: int | None = None) -> bool:
    """Move an open order to a terminal non-fill status and release its cash."""
    if reserved is None:
        reserved = trade_reservation_micros(trade)
    if not _cas_status(db, trade.id, to_status):
        db.rollback()
        return False
    if reserved > 0:
        db.execute(_update_balance(trade.user_id).values(reserved_micros=_released(reserved)))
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
    status: str          # FILLED | NOT_OPEN | REJECTED
    reason: str | None = None


def fill_order(db: Session, trade: models.Trade, fill_price: float,
               reserved: int | None = None) -> FillOutcome:
    """Atomically fill an open order and settle cash in one transaction.

    A buy whose actual cost exceeds what the account can pay (possible only
    when a stop order gaps through its trigger) is rejected rather than
    overdrawing: the paper account is a cash account with no margin. A sell
    larger than the current holding is rejected for the same reason, since
    crediting its full proceeds would mint cash from a phantom position.
    """
    if reserved is None:
        reserved = trade_reservation_micros(trade)
    cost = notional_micros(trade.quantity, fill_price)
    if not _cas_status(db, trade.id, "FILLED", filled_price=fill_price, filled_at=_now()):
        db.rollback()
        return FillOutcome("NOT_OPEN")
    # Serialises this user's fills across every process: the holding check and
    # the positions rebuild below each see every fill before this one.
    if db.execute(select(_Account.user_id).where(_Account.user_id == trade.user_id)
                  .with_for_update()).first() is None:
        # An order from before accounts were stored, whose user has not
        # looked at the account since.
        db.rollback()
        get_or_create_balance(db, trade.user_id)
        return fill_order(db, trade, fill_price, reserved)

    if trade.side == "buy":
        moved = -cost
        new_reserved = _released(reserved)
        result = db.execute(
            _update_balance(trade.user_id)
            .where(_Balance.cash_micros - cost >= new_reserved)
            .values(cash_micros=_Balance.cash_micros - cost, reserved_micros=new_reserved)
        )
        if result.rowcount != 1:
            db.rollback()
            close_order(db, trade, "REJECTED", reserved)
            return FillOutcome("REJECTED", "insufficient available cash at fill")
    else:
        # Concurrent sells of one holding must not each be credited, so the
        # holding is read under the account lock, from the filled trades
        # themselves.
        moved = cost
        held = held_quantity(db, trade.user_id, trade.asset, exclude_trade_id=trade.id)
        if Decimal(str(trade.quantity)) > held:
            db.rollback()
            close_order(db, trade, "REJECTED", reserved)
            return FillOutcome("REJECTED", "sell quantity exceeds the current position")
        db.execute(_update_balance(trade.user_id).values(cash_micros=_Balance.cash_micros + cost))
    db.execute(insert(_Entry).values(user_id=trade.user_id, currency=CURRENCY, amount_micros=moved,
                                     reason=trade.side, trade_id=trade.id, created_at=_now()))
    portfolio_service.rebuild_positions(db, trade.user_id)
    db.commit()
    db.refresh(trade)
    return FillOutcome("FILLED")


def held_quantity(db: Session, user_id: str, asset: str, exclude_trade_id: str | None = None) -> Decimal:
    """Quantity held, exactly as the positions rebuild counts it
    (portfolio_service.recompute_positions): filled buys and sells in fill
    order, a sell never taking the holding below zero."""
    query = select(_Trade.side, _Trade.quantity).where(
        _Trade.user_id == user_id, _Trade.asset == asset, _Trade.status == "FILLED"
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

def open_order_exposure(db: Session, user_id: str) -> tuple[dict[str, int], dict[str, float]]:
    """Per-asset (reserved buy cash in micros, pending sell quantity)."""
    rows = db.execute(
        select(_Trade).where(_Trade.user_id == user_id, _Trade.status.in_(OPEN_STATUSES))
    ).scalars().all()
    buy_reserved: dict[str, int] = {}
    pending_sell: dict[str, float] = {}
    for t in rows:
        if t.side == "buy":
            buy_reserved[t.asset] = buy_reserved.get(t.asset, 0) + trade_reservation_micros(t)
        else:
            pending_sell[t.asset] = pending_sell.get(t.asset, 0.0) + float(t.quantity)
    return buy_reserved, pending_sell


def account_snapshot(db: Session, user_id: str, positions: list[dict]) -> dict:
    """Cash, buying power and exposure computed from current positions.

    Exposure is measured on what is held now (quantity x mark), so a closed
    round trip contributes nothing — unlike summing historical trade notional.
    """
    balance = get_or_create_balance(db, user_id)
    cash, reserved = int(balance.cash_micros), int(balance.reserved_micros)
    # Unrounded quantity x mark: the per-row market_value is rounded for display.
    values = [float(p["quantity"]) * float(p["current_price"]) for p in positions]
    long_exposure = sum(v for v in values if v > 0)
    short_exposure = -sum(v for v in values if v < 0)
    equity = from_micros(cash) + sum(values)
    return {
        "initial_cash": PAPER_INITIAL_CASH,
        "cash": from_micros(cash),
        "reserved_cash": from_micros(reserved),
        "available_cash": from_micros(cash - reserved),
        "positions_value": round(sum(values), 6),
        "equity": round(equity, 6),
        "total_pnl": round(equity - PAPER_INITIAL_CASH, 6),
        "gross_exposure": round(long_exposure + short_exposure, 6),
        "net_exposure": round(long_exposure - short_exposure, 6),
        "long_exposure": round(long_exposure, 6),
        "short_exposure": round(short_exposure, 6),
        "prices_stale": any(p.get("price_stale") for p in positions),
    }


# ---------------------------------------------------------------------------
# Resting-order sweeper
# ---------------------------------------------------------------------------

def process_open_orders(db: Session) -> list[tuple[models.Trade, FillOutcome]]:
    """Fill every resting order that the current market has made executable.

    Called by the background sweeper, never by a read endpoint. One price
    fetch per asset; an asset without a current price is skipped (its orders
    stay open) rather than filled at a guessed price. Safe to run from
    several workers at once: each fill is a compare-and-set.

    Only the orders the current price can act on are loaded (see
    _actionable): a book of resting orders far from the market costs one
    small indexed query per asset, not a load of every order every sweep.

    A buy fills only in the account's CURRENCY. One priced in another is
    turned down at any price; one whose quote names no currency waits.
    """
    assets = db.execute(
        select(_Trade.asset).where(_Trade.status == "ACCEPTED").distinct()
    ).scalars().all()

    outcomes: list[tuple[models.Trade, FillOutcome]] = []
    for asset in assets:
        currency = trading_service.quote_currency(asset)
        if currency not in (None, CURRENCY):
            outcomes += _turn_down_buys(db, asset, foreign_buy_refusal(asset, currency))
        try:
            last = trading_service.get_last_price(asset)
        except trading_service.MarketDataUnavailable:
            continue
        fillable = _actionable(last)
        if currency != CURRENCY:
            fillable = and_(fillable, _Trade.side == "sell")
        trades = db.execute(
            select(_Trade).where(_Trade.status == "ACCEPTED", _Trade.asset == asset, fillable)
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
                outcomes.append((t, fill_order(db, t, fill_price)))
    return outcomes


def foreign_buy_refusal(asset: str, currency: str) -> str:
    return (f"{asset} is priced in {currency}: the paper account holds US dollars and cannot convert "
            "other currencies yet, so it buys only what is priced in dollars")


def _turn_down_buys(db: Session, asset: str, reason: str) -> list[tuple[models.Trade, FillOutcome]]:
    """Reject every resting buy of ``asset`` and release its cash."""
    buys = db.execute(
        select(_Trade).where(_Trade.status == "ACCEPTED", _Trade.asset == asset, _Trade.side == "buy")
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
