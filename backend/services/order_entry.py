# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — order entry: every check, then acceptance, then the paper fill.

``submit`` is the only way an order is accepted: the trading route and the SDK
route both call it, and a server-side caller has to as well. It checks the
price, the holding, the position cap, the cash and the risk gate, verifies or
makes the order's signature, reserves the cash in the transaction that stores
the order, and fills, rests or expires it. paper_broker.py owns the money and
the order states; order_security.py owns the envelope, the signature, the
idempotency keys and the risk gate.

A refusal is an ``HTTPException``, as in order_security.py: its status and
detail are what the routes answer.
"""
from __future__ import annotations

import datetime as dt

from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import models, schemas
from ..config import PAPER_MAX_POSITION_FRACTION
from . import integration_service, order_security, paper_broker, portfolio_service, security_service, trading_service


def submit(db: Session, user_id: str, req: schemas.OrderRequest, idempotency_key: str | None = None,
           *, redis_client=None) -> dict:
    """Place ``user_id``'s order and return it as the API shows it.

    The caller has authenticated the user. ``redis_client`` is the app's own:
    without it, a kill switch set in another process is not seen."""
    # Pydantic Literal types in schemas.py already enforce: quantity>0,
    # side in (buy/sell), order_type in (market/limit/stop/stop_limit),
    # time_in_force in (day/gtc/ioc) — these checks are now redundant.
    # Cross-field semantic checks (price required for conditional order types)
    # are not expressible in Literal and must stay here.
    # FIX M9/M10: use explicit `is None` — `not price` would reject a
    # valid limit_price of 0.0 (impossible for a real asset but defensive).
    if req.order_type in ("limit", "stop_limit") and req.limit_price is None:
        raise HTTPException(400, "limit_price required for limit orders")
    if req.order_type in ("stop", "stop_limit") and req.stop_price is None:
        raise HTTPException(400, "stop_price required for stop orders")

    # A completed retry is a read-only operation: return it before deriving
    # positions or retrieving a fresh market price. This prevents a previously
    # completed order from becoming unavailable merely because a downstream
    # market-data dependency is unavailable on the retry.
    payload_hash = order_security.request_hash(req.model_dump(exclude={"signature"}))
    cached_response = order_security.get_completed_idempotency_response(
        db, user_id, idempotency_key, payload_hash,
    )
    if cached_response is not None:
        return cached_response

    # A buy takes the price from a dollar account, so the price has to be in
    # dollars. Shares bought before this was checked can still be sold.
    currency = trading_service.quote_currency(req.asset) if req.side == "buy" else paper_broker.CURRENCY
    if currency not in (None, paper_broker.CURRENCY):
        raise HTTPException(400, paper_broker.foreign_buy_refusal(req.asset, currency))

    # One strict price observation drives both the risk checks and the fill
    # decision. Without a real price the order is refused — the paper broker
    # never substitutes a guessed price — and it never executes against a
    # stale one (a closed market's last close).
    quote_stale = False
    try:
        last_price = trading_service.get_last_price(req.asset)
    except trading_service.StaleMarketData as exc:
        if req.order_type == "market":
            raise HTTPException(409, f"{exc}. Market orders need a live market; "
                                     "a limit or stop order can rest until it opens.") from exc
        # A limit or stop order rests until the market trades again, and the
        # sweeper fills it only against a live quote. The stale price feeds
        # nothing but position valuation here: risk uses the order's own price.
        last_price, quote_stale = exc.price, True
    except trading_service.MarketDataUnavailable as exc:
        raise HTTPException(503, f"no current market price for {req.asset}; order not accepted") from exc
    if currency is None:
        raise HTTPException(503, f"the currency of {req.asset}'s price is unknown; order not accepted")

    positions = portfolio_service.get_positions_with_pnl(db, user_id)
    position = next((p for p in positions if p["asset"] == req.asset), None)
    held = position["quantity"] if position else 0.0
    buy_reserved, pending_sell = paper_broker.open_order_exposure(db, user_id)
    # Shares already promised to open sell orders cannot be sold twice.
    sellable = held - pending_sell.get(req.asset, 0.0)
    if req.side == "sell" and req.quantity > sellable + 1e-9:
        raise HTTPException(400, "sell quantity exceeds the available paper position "
                                 "(held quantity minus open sell orders)")

    account = paper_broker.account_snapshot(db, user_id, positions)
    reserve = paper_broker.reservation_micros(
        req.side, req.quantity, req.order_type, req.limit_price, req.stop_price, market_price=last_price,
    )
    # Buys are sized at the price they reserve (their worst-case cost).
    if req.limit_price is not None:
        price_for_risk = float(req.limit_price)
    elif req.stop_price is not None:
        price_for_risk = float(req.stop_price)
    else:
        price_for_risk = last_price
    equity = account["equity"]
    if req.side == "buy":
        cap = equity * PAPER_MAX_POSITION_FRACTION
        projected = ((position["market_value"] if position else 0.0)
                     + paper_broker.from_micros(buy_reserved.get(req.asset, 0))
                     + req.quantity * price_for_risk)
        if projected > cap + 1e-6:
            raise HTTPException(
                400,
                f"order would take the {req.asset} position to ${projected:,.2f}, above the "
                f"{PAPER_MAX_POSITION_FRACTION:.0%} per-asset limit (${cap:,.2f} of account equity)",
            )
        if reserve > paper_broker.to_micros(account["available_cash"]):
            raise HTTPException(
                400, f"insufficient available cash: order needs ${paper_broker.from_micros(reserve):,.2f}, "
                     f"${account['available_cash']:,.2f} available",
            )

    # Mandatory boundary between order construction and paper execution.
    # Exposure is today's positions at mark plus cash already committed to
    # open buy orders; passing redis_client makes kill switches consistent
    # across worker processes.
    order_security.assert_risk_gate(
        user_id=user_id, asset=req.asset, side=req.side, quantity=req.quantity,
        price=price_for_risk, held_quantity=sellable, account_equity=equity,
        current_gross_exposure=account["gross_exposure"] + account["reserved_cash"],
        redis_client=redis_client,
    )

    # ML-DSA-65 signs the canonical order before it is accepted — persisted for audit.
    supplied_envelope = [req.order_id, req.timestamp, req.expires_at, req.nonce]
    if any(value is not None for value in supplied_envelope) and not all(value is not None for value in supplied_envelope):
        raise HTTPException(400, "order_id, timestamp, expires_at, and nonce must be supplied together")
    if all(value is not None for value in supplied_envelope):
        order_id, timestamp, expires_at, nonce = req.order_id, req.timestamp, req.expires_at, req.nonce
    else:
        order_id = models.gen_uuid()
        timestamp, expires_at, nonce = order_security.make_development_envelope(order_id)
    order_security.validate_envelope(timestamp, expires_at, nonce)
    canonical = order_security.canonical_order(
        order_id=order_id, user_id=user_id, asset=req.asset, side=req.side,
        quantity=req.quantity, order_type=req.order_type, limit_price=req.limit_price,
        stop_price=req.stop_price, time_in_force=req.time_in_force,
        timestamp=timestamp, expires_at=expires_at, nonce=nonce,
    )
    # Idempotency binds the caller's business payload. In development the
    # server creates envelope fields, so hashing the generated nonce/order ID
    # would make an otherwise identical retry look different.
    signer_key_id, signature, signature_mode = order_security.verify_or_attest(
        db, user_id, canonical, req.key_id, req.signature,
    )
    # Verify first: invalid signatures must not consume a retry key.
    cached_response = order_security.reserve_idempotency(db, user_id, idempotency_key, payload_hash)
    if cached_response is not None:
        return cached_response
    if db.get(models.Trade, order_id):
        order_security.release_idempotency(db, user_id, idempotency_key)
        raise HTTPException(409, "order_id was already used")

    trade = models.Trade(
        id=order_id,
        user_id=user_id, asset=req.asset, side=req.side, quantity=req.quantity,
        order_type=req.order_type, limit_price=req.limit_price, time_in_force=req.time_in_force,
        stop_price=req.stop_price,
        status="PENDING", pqc_signature=signature,
    )
    # The cash reservation is an atomic compare-and-set committed together
    # with the order row: two concurrent orders can never both spend the
    # same available cash, and a failed insert rolls the reservation back.
    if not paper_broker.try_reserve(db, user_id, reserve):
        db.rollback()
        order_security.release_idempotency(db, user_id, idempotency_key)
        raise HTTPException(400, "insufficient available cash for this order")
    db.add(trade)
    db.add(models.OrderSecurityRecord(
        trade_id=order_id, user_id=user_id, canonical_order=canonical,
        request_hash=payload_hash, nonce=nonce,
        expires_at=dt.datetime.fromtimestamp(expires_at, tz=dt.timezone.utc),
        signer_key_id=signer_key_id, signature=signature, signature_mode=signature_mode,
    ))
    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        order_security.release_idempotency(db, user_id, idempotency_key)
        # Only the nonce's own uniqueness constraint means a replayed nonce;
        # anything else is a real failure and must surface as one.
        constraint = getattr(getattr(getattr(exc, "orig", None), "diag", None), "constraint_name", None)
        if isinstance(exc, IntegrityError) and constraint == "uq_order_security_user_nonce":
            raise HTTPException(409, "order nonce has already been used") from exc
        raise
    db.refresh(trade)

    if quote_stale:
        fill = {"status": "ACCEPTED", "filled_price": None}
    else:
        fill = trading_service.simulate_fill(
            trade.asset, trade.side, float(trade.quantity), trade.order_type,
            float(trade.limit_price) if trade.limit_price is not None else None,
            float(trade.stop_price) if trade.stop_price is not None else None,
            last_price=last_price,
        )
    reason = None
    if fill["status"] == "FILLED":
        reason = paper_broker.fill_order(db, trade, fill["filled_price"], reserved=reserve).reason
    elif trade.time_in_force == "ioc":
        paper_broker.close_order(db, trade, "EXPIRED", reserve)
    else:
        if not quote_stale and trade.order_type == "stop_limit" and paper_broker.stop_triggered(
                trade.side, float(trade.stop_price), last_price):
            # Triggered on arrival but not marketable: it rests as a limit order.
            trade.order_type = "limit"
            db.commit()
        paper_broker.accept_order(db, trade)
    db.refresh(trade)

    record_outcome(db, trade, reason)
    response = view(trade)
    order_security.complete_idempotency(db, user_id, idempotency_key, response)
    return response


def record_outcome(db: Session, trade: models.Trade, reason: str | None = None) -> None:
    """Audit-log an order state change and notify subscribed webhooks."""
    metadata = {"asset": trade.asset, "side": trade.side, "quantity": float(trade.quantity)}
    if trade.filled_price is not None:
        metadata["filled_price"] = float(trade.filled_price)
    if reason:
        metadata["reason"] = reason
    security_service.write_audit_log(db, trade.user_id, f"ORDER_{trade.status}", "trade", trade.id, metadata)
    event = {"FILLED": "order.filled", "REJECTED": "order.rejected"}.get(trade.status)
    if event:
        integration_service.emit_webhooks(db, trade.user_id, event, view(trade))


def view(t: models.Trade) -> dict:
    return {
        "order_id": t.id,
        "asset": t.asset,
        "side": t.side,
        "quantity": float(t.quantity),
        "order_type": t.order_type,
        # FIX: time_in_force was missing from the response — frontend showed blank
        "time_in_force": t.time_in_force,
        # FIX M4: use explicit `is not None` — SQLAlchemy Numeric columns return
        # Decimal objects; a falsy check would incorrectly treat 0.0 as null.
        "limit_price": float(t.limit_price) if t.limit_price is not None else None,
        "stop_price": float(t.stop_price) if t.stop_price is not None else None,
        "status": t.status,
        "filled_price": float(t.filled_price) if t.filled_price is not None else None,
        "pqc_signature_preview": (
            (t.pqc_signature or "")[:32] + "..." if t.pqc_signature else None
        ),
        "submitted_at": t.submitted_at.isoformat() if t.submitted_at else None,
        "filled_at": t.filled_at.isoformat() if t.filled_at else None,
    }
