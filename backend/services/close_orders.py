# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — orders that fill at a later close: what deployments place.

A validated strategy fills at the close of the session after the one it
decided on (fill model ``next_bar_close``). So does its deployment's order: it
is accepted before that close, and booked at it once the close is known.

``plan`` says when and at what an order fills:

* the fill session is the next day that every market of the universe trades,
  the day the engine's next bar has. In a universe of US shares and crypto,
  Friday's orders all fill on Monday;
* the order is due at the close its own market has that day;
* it is reserved, and held to its limits, at the most it can cost: the close
  it was sized at plus PRICE_COLLAR.

``execute`` and ``book`` are the sweeper's. Once an order is due, it is
*executed* or ended, once: it is cancelled if its deployment was stopped, its
mandate's key revoked or a kill switch covers it, and it expires if no sweep
ran within EXECUTE_WITHIN. Later than that, whoever acts may have seen the
close. Nobody can cancel an order that is due, for the same reason
(paper_broker.CANCELLABLE).

An executed order is booked at the close the deployment's next session ran on
(``shadow_sessions.provenance``), the one its own book fills at. That close and
the one the order was sized at both come from the strategy runtime, so this
process reads both days itself as well, and books only if it finds the same
within TOLERANCE. If no such session recorded one by ``book_by``, when it was
itself due, this process's own reading is the close: a deployment that was
stopped after the close runs no more sessions, and its user must not be able
to take the order back that way. Two things end an executed order unfilled:

* the close is further than PRICE_COLLAR from the one it was sized at;
* ``book_by`` has passed, and two attempts a minute apart found closes that
  differ or cannot be read.

The sizing day's close differs when the share was split since: the quantity is
then in the units of before, and nothing here restates it. A dividend does not
count, as neither close is adjusted for one.
"""
from __future__ import annotations

import datetime as dt
import logging
import time
from dataclasses import dataclass

from fastapi import HTTPException
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from .. import models, schemas
from . import dataset_providers, market_calendars, market_data, paper_broker, shadow_runs, shadow_scheduler
from . import strategy_mandates

log = logging.getLogger(__name__)

ORDER_TYPE = "on_close"             # the server's own: no request can ask for it
PRICE_COLLAR = 0.10
TOLERANCE = 0.01                    # as for the second sources of a session
EXECUTE_WITHIN = dt.timedelta(minutes=15)
# After a close that could not be read or compared: the sweeper runs every few seconds.
RETRY_SECONDS = 60
# One sweep starts no more bookings after this long, so that reading the closes
# of many orders does not hold up the orders the next one fills.
BOOK_SECONDS = 10
_Trade = models.Trade
_NOW, _NOT_EXECUTED = func.clock_timestamp(), _Trade.executed_at.is_(None)
_IN_TIME = _Trade.due_at >= _NOW - EXECUTE_WITHIN
_retry_at: dict[str, float] = {}    # order id -> time.monotonic()


@dataclass(frozen=True)
class Close:
    """The close an order is for."""
    recorded: float                 # the quantity its session recorded, before the mandate's scale
    reference: float                # the close it was sized at
    unit: str                       # what both are counted in, as the provider spells it
    fill_session: dt.date
    due_at: dt.datetime
    book_by: dt.datetime

    @property
    def ceiling(self) -> float:
        return self.reference * (1 + PRICE_COLLAR)


@dataclass(frozen=True)
class _Bars:
    """What this process read of a symbol."""
    market: str | None              # market_calendars.MARKETS
    unit: str
    closes: dict[dt.date, float]


class _Unread(Exception):
    """The close, or a rate to convert at, is not known."""


def _read(symbol: str, first: dt.date, last: dt.date) -> _Bars:
    request = dataset_providers.SnapshotRequest((symbol,), first, last + dt.timedelta(days=1))
    try:
        snapshot = market_data.default_provider().snapshot(request)
    except dataset_providers.ProviderError as exc:
        raise _Unread(f"the closes of {symbol} cannot be read: {exc}") from exc
    if not snapshot.datasets:
        raise _Unread(f"the closes of {symbol} cannot be read: {snapshot.unavailable.get(symbol, 'no data returned')}")
    dataset = snapshot.datasets[0]
    listed, bars = dataset.table("instruments").columns, dataset.table("bars").columns
    return _Bars(market_calendars.market_for(listed["instrument_type"][0], listed["exchange"][0]),
                 str(listed["currency"][0]), dict(zip(bars["session_date"].tolist(), bars["close"].tolist())))


def _differs(close: float, reference: float, by: float) -> bool:
    return not abs(close - reference) <= by * reference     # also when either is no number


def _schedule(markets: list[str], market: str,
              as_of: dt.date) -> tuple[dt.date, dt.datetime, dt.datetime] | None:
    """The session that fills the orders of ``as_of``, its close in ``market``
    and when it has to be recorded itself; None if a calendar does not know."""
    fill = shadow_scheduler.next_session(markets, as_of)
    book_by = None if fill is None else shadow_runs._deadline_of(markets, fill)
    return None if book_by is None else (fill, market_calendars.calendar(market).close_utc(fill), book_by)


def plan(db: Session, intent: strategy_mandates.Intent, req: schemas.OrderRequest) -> Close:
    """The close that fills ``intent``'s order ``req``, which its session has
    to have recorded. Raises HTTPException."""
    recorded, reference, markets = strategy_mandates.intended(db, intent, req)
    try:
        bars = _read(req.asset, intent.as_of, intent.as_of)
    except _Unread as exc:
        raise HTTPException(503, f"{exc}; order not accepted") from exc
    if bars.market not in markets:
        raise HTTPException(403, f"{req.asset} trades in none of the markets of the session of {intent.as_of}")
    close = bars.closes.get(intent.as_of)
    if close is None:
        raise HTTPException(503, f"no close of {intent.as_of} for {req.asset}; order not accepted")
    if _differs(close, reference, TOLERANCE):
        raise HTTPException(403, f"{req.asset} closed at {close:.10g} on {intent.as_of}, and the order was sized at "
                                 f"{reference:.10g}: it was split since, or its price was restated")
    when = _schedule(markets, bars.market, intent.as_of)
    if when is None:
        raise HTTPException(403, f"no known session fills the orders of {intent.as_of}")
    strategy_mandates.require_before(when[1])
    return Close(recorded, reference, bars.unit, *when)


def _open():
    return _Trade.order_type == ORDER_TYPE, _Trade.status == "ACCEPTED"


def _end(db: Session, order_id: str, status: str, reason: str,
         *only_if) -> list[tuple[models.Trade, paper_broker.FillOutcome]]:
    trade = db.get(_Trade, order_id)
    _retry_at.pop(order_id, None)
    closed = paper_broker.close_order(db, trade, status, *only_if)
    return [(trade, paper_broker.FillOutcome(status, reason))] if closed else []


def execute(db: Session, redis_client=None) -> list[tuple[models.Trade, paper_broker.FillOutcome]]:
    """Execute or end the orders that are due. Called by the sweeper.
    ``redis_client`` is the app's own: without it, a kill switch set in
    another process is not seen."""
    due = db.execute(select(_Trade.id, ~_IN_TIME).where(
        *_open(), _NOT_EXECUTED, _Trade.due_at <= _NOW).order_by(_Trade.due_at, _Trade.id)).all()
    db.rollback()
    outcomes = []
    for order_id, too_late in due:
        # What fails for one order holds up no other: the next sweep asks
        # again, until the order expires.
        try:
            outcomes += _execute(db, order_id, too_late, redis_client)
        except HTTPException as exc:
            db.rollback()
            log.warning("order %s is due, and cannot be executed yet: %s", order_id, exc.detail)
        except Exception:
            db.rollback()
            log.exception("order %s is due, and executing it failed", order_id)
    return outcomes


def _execute(db: Session, order_id: str, too_late: bool,
             redis_client) -> list[tuple[models.Trade, paper_broker.FillOutcome]]:
    if too_late:
        return _end(db, order_id, "EXPIRED", "the server did not run at the close this order was for", _NOT_EXECUTED)
    ended = strategy_mandates.ended(db, order_id, redis_client)
    if ended is not None:
        db.rollback()
        return _end(db, order_id, "CANCELLED", ended, _NOT_EXECUTED)
    db.execute(update(_Trade).where(_Trade.id == order_id, *_open(), _NOT_EXECUTED, _IN_TIME)
               .values(executed_at=_NOW).execution_options(synchronize_session=False))
    db.commit()
    return []


def book(db: Session) -> list[tuple[models.Trade, paper_broker.FillOutcome]]:
    """Book the executed orders whose close is known. Called by the sweeper,
    after everything that does not wait for a provider."""
    record, mandate = models.OrderSecurityRecord, models.StrategyMandate
    session, intended = models.ShadowSession, models.ShadowOrder
    rows = db.execute(select(
        _Trade.id, _Trade.asset, _Trade.price_unit, _Trade.fill_session, record.mandate_as_of,
        intended.reference_close, session.provenance, (_Trade.book_by < _NOW).label("overdue"))
        .join(record, record.trade_id == _Trade.id).join(mandate, mandate.id == record.mandate_id)
        .join(intended, (intended.deployment_id == mandate.deployment_id) & (intended.symbol == _Trade.asset)
              & (intended.as_of == record.mandate_as_of))
        .outerjoin(session, (session.deployment_id == mandate.deployment_id) & (session.as_of == _Trade.fill_session))
        .where(*_open(), _Trade.executed_at.is_not(None)).order_by(_Trade.due_at, _Trade.id)).all()
    db.rollback()
    outcomes, started = [], time.monotonic()
    for row in rows:
        if time.monotonic() - started > BOOK_SECONDS:
            break
        recorded = next((s["close"] for s in (row.provenance or {}).get("symbols", []) if s["symbol"] == row.asset),
                        None)
        if (recorded is None and not row.overdue) or time.monotonic() < _retry_at.get(row.id, 0):
            continue
        try:
            outcomes += _book(db, row, _confirmed(row, recorded))
            continue
        except _Unread as exc:
            if row.overdue and row.id in _retry_at:
                outcomes += _end(db, row.id, "EXPIRED", str(exc))
                continue
            log.warning("executed order %s is not booked yet: %s", row.id, exc)
        except Exception:       # not the order's fault: it stays open until this is mended
            db.rollback()
            log.exception("booking executed order %s failed", row.id)
        _retry_at[row.id] = time.monotonic() + RETRY_SECONDS
    return outcomes


def _confirmed(row, recorded: float | None) -> float:
    """The close to book ``row``'s order at: the one its deployment's session
    ``recorded``, if this process finds the same, or the one it finds if none
    was recorded. Raises _Unread."""
    bars = _read(row.asset, row.mandate_as_of, row.fill_session)
    if bars.unit != row.price_unit:
        raise _Unread(f"{row.asset} is priced in {bars.unit}, and the order in {row.price_unit}")
    for day, expected in ((row.mandate_as_of, row.reference_close), (row.fill_session, recorded)):
        found = bars.closes.get(day)
        if found is None or not found > 0:
            raise _Unread(f"no close of {day} for {row.asset}")
        if expected is not None and _differs(found, expected, TOLERANCE):
            raise _Unread(f"{row.asset} closed at {found:.10g} on {day}, not at the {expected:.10g} the deployment "
                          "recorded")
    return found if recorded is None else recorded


def _book(db: Session, row, close: float) -> list[tuple[models.Trade, paper_broker.FillOutcome]]:
    if _differs(close, row.reference_close, PRICE_COLLAR):
        return _end(db, row.id, "EXPIRED", f"{row.asset} closed at {close:.10g}, more than {PRICE_COLLAR:.0%} from "
                                           f"the {row.reference_close:.10g} the order was sized at")
    trade = db.get(_Trade, row.id)
    outcome = paper_broker.fill_order(db, trade, close)
    if outcome.status == "WAITING":
        raise _Unread(outcome.reason)
    _retry_at.pop(row.id, None)
    return [(trade, outcome)]
