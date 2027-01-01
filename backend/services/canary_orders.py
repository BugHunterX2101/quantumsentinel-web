# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — placing the orders a canary's sessions intend (R7-B7).

The strategy runtime records what a session intends (models.ShadowOrder) and
can place nothing. ``place``, called after every tick of the session scheduler
in the API, turns the latest session of each canary into orders at its
mandate's scale (strategy_mandates.scaled), which then fill at the close they
are for (close_orders.py). Older sessions are left alone: their closes have
passed.

* A sale waits while an order of an earlier session in the same symbol is
  open. What the deployment holds is known once that one is booked, and a sale
  is of no more than that.
* An order that is refused is tried again every RETRY until its close: cash
  may come free and a kill switch may be lifted. ``models.CanaryRefusal`` keeps
  the last reason, so another process goes on from there.
* Orders not tried yet go first, and each deployment gets its part of the
  time, so orders that are refused again and again keep no other waiting.
* An order that comes to nothing is not placed: one that rounds down to
  nothing, or a sale of what an earlier refused buy never brought in.

The canary's holdings can therefore differ from the book its sessions keep,
which takes every order for filled. A sale that missed its close is not made
good: the next session orders only what its own book is short of or has too
much of. ``report`` shows each intended order next to what became of it, and
what the deployment holds next to what its book says.

A canary whose mandate ended or whose mandate's key was revoked can order
nothing more, not even a sale, so it is stopped. What it holds stays in its
user's account, and is theirs to sell.
"""
from __future__ import annotations

import datetime as dt
import logging
import time
from decimal import Decimal

from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import case, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from .. import models, schemas
from . import (close_orders, order_entry, security_service, shadow_runs, shadow_scheduler, strategy_deployments,
               strategy_mandates)

log = logging.getLogger(__name__)

RETRY = dt.timedelta(minutes=4)     # under the scheduler's default tick, which each API process has
# One call starts no more orders after this long, of which each deployment gets an equal part of what is left: the
# scheduler's next tick goes on.
SEND_SECONDS = 60
# An order may fall due right at its mandate's end, and is then settled within minutes (close_orders.EXECUTE_WITHIN).
END_AFTER = dt.timedelta(hours=1)
NO_ATTEMPT = "the server made no attempt before its close"
_Trade, _Record, _Mandate = models.Trade, models.OrderSecurityRecord, models.StrategyMandate
_Intended, _Refusal = models.ShadowOrder, models.CanaryRefusal


class _Nothing(Exception):
    """There is nothing to place, now or later."""


def place(db: Session, redis_client=None) -> int:
    """Place what is due to be placed; how many orders were. ``redis_client``
    is the app's own: without it, a kill switch set in another process is not
    seen."""
    _end_those_over(db)
    end, placed = time.monotonic() + SEND_SECONDS, 0
    running = [deployment_id for deployment_id, _ in shadow_scheduler._running(db)]
    mandates = db.execute(select(_Mandate.id, _Mandate.deployment_id, _Mandate.user_id).where(
        _Mandate.deployment_id.in_(running)).order_by(_Mandate.created_at, _Mandate.id)).all()
    db.rollback()
    for left, (mandate_id, deployment_id, user_id) in zip(range(len(mandates), 0, -1), mandates):
        start = time.monotonic()
        until = start + (end - start) / left
        try:
            for order in _waiting(db, mandate_id, deployment_id):
                if time.monotonic() > until:
                    break
                done = _place(db, mandate_id, user_id, order, redis_client)
                if done is None:        # no more orders this minute
                    break
                placed += done
        except Exception:       # holds up no other deployment
            db.rollback()
            log.exception("placing the orders of deployment %s failed", deployment_id)
    return placed


def _end_those_over(db: Session) -> None:
    """Stop the canaries that can place no more orders."""
    running = [deployment_id for deployment_id, _ in shadow_scheduler._running(db)]
    over = _Mandate.expires_at <= func.clock_timestamp() - END_AFTER
    found = db.execute(select(_Mandate.deployment_id, _Mandate.user_id, over).join(
        models.KeyPair, models.KeyPair.id == _Mandate.signer_key_id).where(
        _Mandate.deployment_id.in_(running), over | ~models.KeyPair.is_active)).all()
    db.rollback()
    for deployment_id, user_id, expired in found:
        try:
            row = strategy_deployments.end_canary(
                db, deployment_id, strategy_deployments.MANDATE_EXPIRED if expired else strategy_deployments.KEY_REVOKED)
            if row is not None:     # commits the stop first
                security_service.write_audit_log(
                    db, user_id, strategy_deployments.AUDIT_STOPPED, "strategy_version", row.strategy_version_id,
                    {"deployment_id": deployment_id, "stop_id": row.id, "seq": row.seq, "stop_reason": row.stop_reason})
        except Exception:       # holds up no other
            log.exception("stopping the canary %s, whose mandate is over, failed", deployment_id)
        db.rollback()


def _waiting(db: Session, mandate_id: str, deployment_id: str) -> list:
    """The orders of the latest session to try now: first those not tried yet, sales before buys."""
    session = shadow_runs._latest(db, deployment_id)
    if session is None:
        db.rollback()
        return []
    unsettled = select(_Trade.id).join(_Record, _Record.trade_id == _Trade.id).where(
        _Record.mandate_id == mandate_id, _Record.mandate_as_of < session.as_of, _Trade.asset == _Intended.symbol,
        *close_orders._open())
    orders = db.execute(
        select(_Intended.deployment_id, _Intended.as_of, _Intended.symbol, _Intended.quantity)
        .outerjoin(_Refusal, (_Refusal.deployment_id == _Intended.deployment_id) & (_Refusal.as_of == _Intended.as_of)
                   & (_Refusal.symbol == _Intended.symbol))
        .where(_Intended.deployment_id == deployment_id, _Intended.as_of == session.as_of,
               (_Intended.quantity > 0) | ~unsettled.exists(),
               _Refusal.symbol.is_(None) | (~_Refusal.final & (_Refusal.tried_at <= func.clock_timestamp() - RETRY)))
        .order_by(_Refusal.tried_at.asc().nulls_first(), _Intended.quantity > 0, _Intended.symbol)).all()
    ids = {_id(order): order for order in orders}
    found = set(db.execute(select(_Trade.id).where(_Trade.id.in_(list(ids)))).scalars())
    db.rollback()
    return [order for order_id, order in ids.items() if order_id not in found]


def _id(order) -> str:
    return strategy_mandates.order_id(strategy_mandates.Intent(order.deployment_id, order.as_of), order.symbol)


def _place(db: Session, mandate_id: str, user_id: str, order, redis_client) -> bool | None:
    """Whether ``order`` was placed; None if the user's deployments may place
    no more this minute. A refusal is recorded."""
    final = False
    try:
        order_entry.submit(db, user_id, _request(db, mandate_id, order), redis_client=redis_client,
                           intent=strategy_mandates.Intent(order.deployment_id, order.as_of))
        return True
    except _Nothing as exc:
        final, reason = True, str(exc)
    except strategy_mandates.CloseHasPassed as exc:
        final, reason = True, exc.detail
    except HTTPException as exc:
        if exc.status_code == 429:
            db.rollback()
            return None
        reason = str(exc.detail)
    except Exception:       # not one this release expects: it holds up no other order
        log.exception("placing the order of deployment %s for %s in %s failed", order.deployment_id, order.as_of,
                      order.symbol)
        reason = "the server could not place it"
    db.rollback()
    _refused(db, order, reason, final)
    return False


def _request(db: Session, mandate_id: str, order) -> schemas.OrderRequest:
    """What ``order`` comes to for the account. Raises _Nothing."""
    limits, _ = strategy_mandates._signed_limits(db, db.get(_Mandate, mandate_id))
    quantity = strategy_mandates.scaled(abs(order.quantity), limits.scale)
    if order.quantity < 0:
        quantity = min(quantity, strategy_mandates.holding(db, mandate_id, order.symbol))
    db.rollback()       # lets go of the key
    if quantity <= 0:
        raise _Nothing("it is too small at the mandate's scale" if order.quantity > 0
                       else "the deployment holds none to sell")
    try:
        return schemas.OrderRequest(asset=order.symbol, side="buy" if order.quantity > 0 else "sell",
                                    quantity=float(quantity))
    except ValidationError as exc:      # of a coin that costs next to nothing
        raise _Nothing(f"{quantity.normalize():f} is more than one order may be for") from exc


def _refused(db: Session, order, reason: str, final: bool) -> None:
    """Keep why ``order`` was not placed. That its close has passed is why
    only if nothing else was before."""
    row = {"reason": reason[:500], "final": final, "tried_at": func.clock_timestamp()}
    statement = insert(_Refusal).values(deployment_id=order.deployment_id, as_of=order.as_of, symbol=order.symbol, **row)
    db.execute(statement.on_conflict_do_update(
        index_elements=["deployment_id", "as_of", "symbol"],
        set_={k: row[k] for k in (("final", "tried_at") if final else ("reason", "tried_at"))}))
    db.commit()


def report(db: Session, deployment: models.StrategyDeployment, limit: int = 20) -> dict:
    """What became of the orders that the deployment's last ``limit`` sessions
    intended, newest first, and what it holds now next to the last session's
    book at the mandate's scale. Both are empty without a mandate: it places
    nothing."""
    mandate = db.execute(select(_Mandate).where(_Mandate.deployment_id == deployment.id)).scalar_one_or_none()
    if mandate is None:
        return {"holdings": [], "sessions": []}
    s = models.ShadowSession
    sessions = db.execute(select(s.as_of, s.created_at, s.end_state).where(s.deployment_id == deployment.id)
                          .order_by(s.seq.desc()).limit(limit)).all()
    if not sessions:
        return {"holdings": [], "sessions": []}
    days = [row.as_of for row in sessions]
    mine = (lambda table: (table.deployment_id == deployment.id) & table.as_of.in_(days))
    orders = db.execute(select(_Intended).where(mine(_Intended)).order_by(_Intended.symbol)).scalars().all()
    refusals = {(r.as_of, r.symbol): r for r in db.execute(select(_Refusal).where(mine(_Refusal))).scalars()}
    trades = {(as_of, trade.asset): trade for trade, as_of in db.execute(
        select(_Trade, _Record.mandate_as_of).join(_Record, _Record.trade_id == _Trade.id)
        .where(_Record.mandate_id == mandate.id, _Record.mandate_as_of.in_(days)))}
    ended = _why_ended(db, deployment.user_id, [t.id for t in trades.values() if t.status not in ("FILLED", "ACCEPTED")],
                       sessions[-1].created_at)
    limits = strategy_mandates.read_limits(mandate.statement)
    listed: dict[dt.date, list[dict]] = {day: [] for day in days}
    for order in orders:
        trade, refusal = trades.get((order.as_of, order.symbol)), refusals.get((order.as_of, order.symbol))
        if trade is not None:
            reason = ended.get(trade.id)
        elif refusal is not None:
            reason = refusal.reason
        else:
            reason = None if order.as_of == days[0] else NO_ATTEMPT
        listed[order.as_of].append({
            "symbol": order.symbol, "side": "buy" if order.quantity > 0 else "sell",
            "quantity": float(strategy_mandates.scaled(abs(order.quantity), limits.scale)),
            "order": None if trade is None else order_entry.view(trade), "reason": reason})
    booked = {symbol: strategy_mandates.scaled(quantity, limits.scale)
              for symbol, quantity in sessions[0].end_state["positions"] if quantity}
    held = _held(db, mandate.id)
    return {"holdings": [{"symbol": symbol, "quantity": float(held.get(symbol, 0)),
                          "in_book": float(booked.get(symbol, 0))} for symbol in sorted(held.keys() | booked.keys())],
            "sessions": [{"as_of": day.isoformat(), "orders": listed[day]} for day in days]}


def _held(db: Session, mandate_id: str) -> dict[str, Decimal]:
    """The shares bought under the mandate and not sold under it, by symbol."""
    left = func.sum(case((_Trade.side == "buy", _Trade.quantity), else_=-_Trade.quantity))
    return dict(db.execute(select(_Trade.asset, left).join(_Record, _Record.trade_id == _Trade.id).where(
        _Record.mandate_id == mandate_id, _Trade.status == "FILLED").group_by(_Trade.asset).having(left > 0)).all())


def _why_ended(db: Session, user_id: str, order_ids: list[str], since: dt.datetime) -> dict[str, str]:
    """Why the orders ``order_ids`` ended unfilled (order_entry.record_outcome)."""
    if not order_ids:
        return {}
    a = models.AuditLog
    rows = db.execute(select(a.resource_id, a.metadata_json).where(
        a.user_id == user_id, a.created_at >= since, a.resource_id.in_(order_ids), a.action.like("ORDER_%"))).all()
    return {order_id: said["reason"] for order_id, said in rows if (said or {}).get("reason")}
