# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — order entry: every check, then acceptance, then the paper fill.

``submit`` is the only way an order is accepted: the trading route and the SDK
route both call it, and a server-side caller has to as well. It checks the
price, the holding, the position cap, the cash and the risk gate, verifies or
makes the order's signature, reserves the cash in the transaction that stores
the order, and fills, rests or expires it. An order a deployment places is
allowed by its user's mandate in place of their signature
(strategy_mandates.py) and rests until the close it is for (close_orders.py);
no route passes an ``intent``. paper_broker.py owns
the money and the order states; order_security.py owns the envelope, the signature, the
idempotency keys and the risk gate.

A refusal is an ``HTTPException``, as in order_security.py: its status and
detail are what the routes answer.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from decimal import Decimal

from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import models, schemas
from ..config import PAPER_MAX_POSITION_FRACTION
from . import (close_orders, fx_rates, fx_sheets, integration_service, order_security, paper_broker, paper_funding,
               portfolio_service, security_service, strategy_mandates, trading_service)


def submit(db: Session, user_id: str, req: schemas.OrderRequest, idempotency_key: str | None = None,
           *, redis_client=None, intent: strategy_mandates.Intent | None = None) -> dict:
    """Place ``user_id``'s order and return it as the API shows it.

    The caller has authenticated the user. ``redis_client`` is the app's own:
    without it, a kill switch set in another process is not seen. ``intent``
    is what an order that a deployment places is for."""
    _require_prices(req)
    if intent is not None:
        return _submit_intended(db, user_id, req, idempotency_key, redis_client, intent)

    # A completed retry is a read-only operation: return it before deriving
    # positions or retrieving a fresh market price. This prevents a previously
    # completed order from becoming unavailable merely because a downstream
    # market-data dependency is unavailable on the retry.
    payload_hash = order_security.request_hash(req.model_dump(exclude={"signature"}))
    earlier = _earlier(db, user_id, idempotency_key, payload_hash)
    if earlier is not None:
        return earlier

    checked = _check(db, user_id, req, redis_client)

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

    def take(sheet: fx_rates.Sheet | None) -> dict | None:
        # Together, because taking a sheet rolls back. The cash is reserved
        # under the balances' locks, so two concurrent orders can never both
        # spend the same available cash.
        if not order_security.claim_idempotency(db, user_id, idempotency_key, payload_hash, order_id):
            raise _KeyTaken
        if db.get(models.Trade, order_id):
            raise HTTPException(409, "order_id was already used")
        return paper_broker.try_reserve(db, user_id, checked.cost, checked.unit.currency, sheet, checked.terms) \
            if req.side == "buy" else None

    # The key, the cash and the order are committed together: a refusal, a
    # failed insert or the end of this process leaves none of them behind.
    try:
        holds = paper_broker.with_rates(db, checked.rates.sheet, take)
    except _KeyTaken:
        db.rollback()
        earlier = _earlier(db, user_id, idempotency_key, payload_hash)
        if earlier is None:
            raise HTTPException(409, "order_id was already used") from None
        return earlier
    except (paper_funding.InsufficientCash, fx_rates.RateUnavailable) as exc:
        db.rollback()
        raise _unfunded(exc, checked.cost, checked.unit.currency) from exc
    except Exception:
        db.rollback()
        raise

    trade = models.Trade(
        id=order_id,
        user_id=user_id, asset=req.asset, side=req.side, quantity=req.quantity,
        currency=checked.unit.currency, price_unit=checked.price_unit,
        order_type=req.order_type, limit_price=req.limit_price, time_in_force=req.time_in_force,
        stop_price=req.stop_price,
        status="PENDING", pqc_signature=signature,
    )
    if holds is not None:
        trade.holds = holds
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
        # Only the nonce's own uniqueness constraint means a replayed nonce;
        # anything else is a real failure and must surface as one.
        constraint = getattr(getattr(getattr(exc, "orig", None), "diag", None), "constraint_name", None)
        if isinstance(exc, IntegrityError) and constraint == "uq_order_security_user_nonce":
            raise HTTPException(409, "order nonce has already been used") from exc
        raise
    response = _carry_out(db, trade, checked)
    order_security.complete_idempotency(db, user_id, idempotency_key, response)
    return response


class _KeyTaken(Exception):
    """Another request has the idempotency key, or an order the id."""


def _earlier(db: Session, user_id: str, key: str | None, payload_hash: str) -> dict | None:
    """The answer to a request whose order is already stored: the first one,
    or, if its process ended before it answered, the order as it is now."""
    record = order_security.find_idempotency(db, user_id, key, payload_hash)
    if record is None or record.response_json is not None:
        return record and record.response_json
    trade = db.get(models.Trade, record.id)
    if trade is None or trade.status == "PENDING":
        # Until it is filled or rests, or the sweeper rejects it.
        raise HTTPException(409, "an order with this Idempotency-Key is in progress")
    return view(trade)


def _submit_intended(db: Session, user_id: str, req: schemas.OrderRequest, idempotency_key: str | None,
                     redis_client, intent: strategy_mandates.Intent) -> dict:
    """``submit`` for a deployment's order. The order's own id keeps it from
    being placed twice, so it takes no idempotency key and leaves nothing
    behind when it is refused."""
    if idempotency_key is not None or any(value is not None for value in (
            req.order_id, req.timestamp, req.expires_at, req.nonce, req.key_id, req.signature)):
        raise ValueError("an intended order has no key, envelope or signature of its own")
    if req.order_type != "market":
        raise HTTPException(400, "a deployment places market orders only")      # which fill at a close
    before = strategy_mandates.placed(db, user_id, intent, req)
    if before is not None:
        return view(before)
    security_service.server_identity.ensure_registered(db)      # commits, so not under the locks below
    close = close_orders.plan(db, intent, req)
    checked = _check(db, user_id, req, redis_client, close.ceiling if req.side == "buy" else close.reference)
    currency = checked.unit.currency
    if checked.price_unit != close.unit:
        raise HTTPException(409, f"{req.asset} is quoted in {checked.price_unit}, and its closes are in {close.unit}")

    def allow(sheet: fx_rates.Sheet | None) -> tuple[models.StrategyMandate, dict | None]:
        # Together, because taking a sheet rolls back and lets go of the locks.
        mandate = strategy_mandates.permit(db, user_id, intent, req, close.recorded, checked.cost, checked.price_unit,
                                            close.due_at, redis_client)
        holds = paper_broker.try_reserve(db, user_id, checked.cost, currency, sheet, checked.terms) \
            if req.side == "buy" else None
        return mandate, holds

    try:
        mandate, holds = paper_broker.with_rates(db, checked.rates.sheet, allow)
        record = strategy_mandates.security_record(user_id, intent, req, mandate, close_orders.ORDER_TYPE,
                                                   close.fill_session, close.due_at)
        trade = models.Trade(
            id=record.trade_id, user_id=user_id, asset=req.asset, side=req.side, quantity=req.quantity,
            currency=currency, price_unit=checked.price_unit, order_type=close_orders.ORDER_TYPE,
            time_in_force=req.time_in_force, status="ACCEPTED", pqc_signature=record.signature,
            fill_session=close.fill_session, due_at=close.due_at, book_by=close.book_by)
        if holds is not None:
            trade.holds = holds
        db.add_all([trade, record])
        db.commit()
    except strategy_mandates.AlreadyPlaced as exc:
        response = view(exc.trade)
        db.rollback()
        return response
    except (paper_funding.InsufficientCash, fx_rates.RateUnavailable) as exc:
        db.rollback()
        raise _unfunded(exc, checked.cost, currency) from exc
    except Exception:
        db.rollback()
        raise
    db.refresh(trade)
    record_outcome(db, trade)
    return view(trade)


def _carry_out(db: Session, trade: models.Trade, checked: _Checked) -> dict:
    """Fill, rest or expire the stored order, and record what became of it."""
    db.refresh(trade)

    if checked.stale is not None:
        fill = {"status": "ACCEPTED", "filled_price": None}
    else:
        fill = trading_service.simulate_fill(
            trade.asset, trade.side, float(trade.quantity), trade.order_type,
            float(trade.limit_price) if trade.limit_price is not None else None,
            float(trade.stop_price) if trade.stop_price is not None else None,
            last_price=checked.last_price,
        )
    outcome = paper_broker.FillOutcome("NOT_FILLED")
    if fill["status"] == "FILLED":
        outcome = paper_broker.fill_order(db, trade, fill["filled_price"], checked.rates.sheet)
    if outcome.status == "WAITING" and (trade.order_type == "market" or trade.time_in_force == "ioc"):
        # Its cash went elsewhere since it was reserved a moment ago, and the
        # rest cannot be converted now. This order cannot rest until it can.
        paper_broker.close_order(db, trade, "REJECTED")
    elif outcome.status == "NOT_FILLED" and trade.time_in_force == "ioc":
        paper_broker.close_order(db, trade, "EXPIRED")
    elif outcome.status in ("NOT_FILLED", "WAITING"):
        if checked.stale is None and trade.order_type == "stop_limit" and paper_broker.stop_triggered(
                trade.side, float(trade.stop_price), checked.last_price):
            # Triggered on arrival but not marketable: it rests as a limit order.
            trade.order_type = "limit"
            db.commit()
        paper_broker.accept_order(db, trade)
    db.refresh(trade)

    record_outcome(db, trade, outcome.reason)
    return view(trade)


def _require_prices(req: schemas.OrderRequest) -> None:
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


@dataclass(frozen=True)
class _Checked:
    """An order that may be placed, and what was found while checking it."""
    unit: fx_rates.Unit             # what its price is counted in
    price_unit: str | None          # the same as the order records it (_price_unit)
    last_price: float
    stale: trading_service.StaleMarketData | None
    terms: fx_sheets.Terms
    rates: fx_sheets.HomeRates
    worth: Decimal                  # of one unit of its currency, in the home currency
    price: float                    # what it is reserved, or previewed, at
    cost: int                       # the quantity at that price, in millionths of its currency
    funding: paper_funding.Funding | None       # of a buy


def _check(db: Session, user_id: str, req: schemas.OrderRequest, redis_client, at: float | None = None) -> _Checked:
    """Every check that depends on the market, the account and the risk
    limits. It writes nothing but the account of a user who has none yet.

    ``at`` is the price to hold a market order to that fills at a later close,
    and not at the price of now."""
    # One strict price observation drives the risk checks, the fill decision
    # and what the order is paid in. Without a real price the order is refused
    # — the paper broker never substitutes a guessed price — and it never
    # executes against a stale one (a closed market's last close).
    stale = None
    try:
        last_price, spelled = trading_service.get_quote(req.asset)
    except trading_service.StaleMarketData as exc:
        # A limit or stop order rests until the market trades again, and the
        # sweeper fills it only against a live quote. The stale price feeds
        # nothing but position valuation here: risk uses the order's own price.
        last_price, spelled, stale = exc.price, exc.currency, exc
    except trading_service.MarketDataUnavailable as exc:
        raise HTTPException(503, f"no current market price for {req.asset}; order not accepted") from exc
    if req.side == "buy":
        _supported_unit(req.asset, spelled)       # says so even when the market is closed
    if stale is not None and req.order_type == "market" and at is None:
        raise HTTPException(409, f"{stale}. Market orders need a live market; "
                                 "a limit or stop order can rest until it opens.") from stale

    terms = fx_sheets.terms(db, user_id) or fx_sheets.Terms()
    rates = fx_sheets.HomeRates(db, terms.home)
    positions = portfolio_service.get_positions_with_pnl(db, user_id, rates)
    position = next((p for p in positions if p["asset"] == req.asset), None)
    held = position["quantity"] if position else 0.0
    buy_reserved, pending_sell = paper_broker.open_order_exposure(db, user_id, rates)
    # Shares already promised to open sell orders cannot be sold twice.
    sellable = held - pending_sell.get(req.asset, 0.0)
    if req.side == "sell" and req.quantity > sellable + 1e-9:
        raise HTTPException(400, "sell quantity exceeds the available paper position "
                                 "(held quantity minus open sell orders)")

    price_unit = _price_unit(req.asset, req.side, spelled, position)
    unit = fx_rates.booked_unit(price_unit)
    try:
        # A holding can be sold whether or not there is a rate to value it at.
        worth = rates.checked(unit.currency) if req.side == "buy" else rates.worth(unit.currency)
    except fx_rates.RateUnavailable as exc:
        raise HTTPException(503, f"{exc}; order not accepted") from exc

    account = paper_broker.account_snapshot(db, user_id, positions, rates)
    # Buys are sized at the price they reserve (their worst-case cost).
    if req.limit_price is not None:
        price_for_risk = float(req.limit_price)
    elif req.stop_price is not None:
        price_for_risk = float(req.stop_price)
    else:
        price_for_risk = last_price if at is None else at
    # In the home currency, like the equity it is compared with.
    price_for_risk = float(unit.to_major(Decimal(str(price_for_risk))) * worth)
    reference = paper_broker.reference_price(req.order_type, req.limit_price, req.stop_price,
                                             last_price if at is None else at)
    cost, funding = paper_broker.cost_micros(req.quantity, reference, unit), None
    equity = account["equity"]
    if req.side == "buy":
        cap = equity * PAPER_MAX_POSITION_FRACTION
        projected = ((position["market_value"] if position else 0.0)
                     + buy_reserved.get(req.asset, 0.0)
                     + req.quantity * price_for_risk)
        if projected > cap + 1e-6:
            raise HTTPException(
                400,
                f"order would take the {req.asset} position to "
                f"{paper_broker.money(paper_broker.to_micros(projected), rates.home)}, above the "
                f"{PAPER_MAX_POSITION_FRACTION:.0%} per-asset limit "
                f"({paper_broker.money(paper_broker.to_micros(cap), rates.home)} of account equity)",
            )

        def fund(sheet: fx_rates.Sheet | None) -> paper_funding.Funding:
            rates.sheet = sheet     # the one it is planned at, also when it had to be taken for this
            return paper_broker.fund(cost, unit.currency, paper_broker.balances(db, user_id), sheet, terms)

        try:
            funding = paper_broker.with_rates(db, rates.sheet, fund)
        except (paper_funding.InsufficientCash, fx_rates.RateUnavailable) as exc:
            raise _unfunded(exc, cost, unit.currency) from exc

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
    return _Checked(unit, price_unit, last_price, stale, terms, rates, worth, reference, cost, funding)


def preview(db: Session, user_id: str, req: schemas.OrderRequest, *, redis_client=None) -> dict:
    """What ``submit`` would do with this order now, or the refusal it would
    answer, with nothing placed, signed, reserved or logged. The order's
    envelope and signature are not looked at."""
    _require_prices(req)
    checked = _check(db, user_id, req, redis_client)
    currency, home = checked.unit.currency, checked.rates.home
    conversions, problem = [], None
    if checked.funding is not None:
        cash = {c: -amount for c, amount in checked.funding.takes.items()}
        conversions = [(c, checked.funding.takes[c], currency, bought) for c, bought in checked.funding.bought.items()]
    else:
        cash = {currency: checked.cost}
        if checked.terms.after_sale == "convert" and currency != home:
            try:
                brings = paper_funding.proceeds(checked.cost, currency, home, checked.rates.sheet, checked.terms.spread)
            except fx_rates.RateUnavailable as exc:
                brings, problem = 0, f"{exc}; the {currency} from this sale would not be converted"
            if brings:
                cash, conversions = {home: brings}, [(currency, checked.cost, home, brings)]
    return {
        "asset": req.asset, "side": req.side, "quantity": req.quantity, "order_type": req.order_type,
        "currency": currency, "price_unit": checked.price_unit,
        # A market order's is the last price, and another order's its own.
        "price": checked.price, "market_open": checked.stale is None,
        "amount": paper_broker.from_micros(checked.cost),
        "home_currency": home,
        "home_amount": round(paper_broker.from_micros(checked.cost) * float(checked.worth), 6),
        "cash": [{"currency": c, "amount": paper_broker.from_micros(amount)} for c, amount in cash.items()],
        "fx_spread": float(checked.terms.spread),
        "conversions": [_conversion(checked.rates.sheet, *conversion) for conversion in conversions],
        "note": problem,
    }


def _conversion(sheet: fx_rates.Sheet, source: str, amount: int, target: str, received: int) -> dict:
    gave, got = sheet.rate(source), sheet.rate(target)
    return {"from_currency": source, "amount": paper_broker.from_micros(amount),
            "to_currency": target, "received": paper_broker.from_micros(received),
            # Before the spread, and when the older of the two rates was quoted.
            "rate": float(got.per_dollar / gave.per_dollar), "rate_at": paper_broker.epoch(min(gave.at, got.at))}


def _supported_unit(asset: str, spelled: str | None) -> fx_rates.Unit:
    try:
        return fx_rates.unit(spelled)
    except fx_rates.UnsupportedCurrency as exc:
        if spelled is None:
            raise HTTPException(503, f"the currency of {asset}'s price is unknown; order not accepted") from exc
        raise HTTPException(400, f"{asset} is priced in {spelled}: {exc}") from exc


def _price_unit(asset: str, side: str, spelled: str | None, position: dict | None) -> str | None:
    """What the order's prices are counted in: the unit its quote names. None
    is a sale of shares from before units were recorded, whose price was
    taken for dollars: they are sold the way they were bought."""
    unrecorded = position is not None and position["price_unit"] is None and spelled != "USD"
    if unrecorded and side == "sell":
        return None
    unit = _supported_unit(asset, spelled)
    if unrecorded:
        raise HTTPException(409, f"the {asset} shares this account holds were bought when their price was taken for "
                                 f"dollars; sell them before buying more in {unit.currency}")
    if position is not None and position["currency"] != unit.currency:
        raise HTTPException(409, f"{asset} is priced in {unit.currency} now, and this account holds shares of it "
                                 f"bought in {position['currency']}; the two are not mixed")
    return spelled


def _unfunded(exc: Exception, cost: int, currency: str) -> HTTPException:
    if isinstance(exc, fx_rates.RateUnavailable):
        return HTTPException(503, f"{exc}; order not accepted")
    return HTTPException(400, f"insufficient available cash: order needs {paper_broker.money(cost, currency)}, "
                              f"{paper_broker.money(exc.available, currency)} available")


def record_outcome(db: Session, trade: models.Trade, reason: str | None = None) -> None:
    """Audit-log an order state change and notify subscribed webhooks."""
    metadata = {"asset": trade.asset, "side": trade.side, "quantity": float(trade.quantity),
                "currency": trade.currency, "price_unit": trade.price_unit}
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
        # What the order is paid in, and what its prices are counted in: "GBp"
        # is pence, null a trade from before units were recorded, booked in
        # dollars at face value.
        "currency": t.currency,
        "price_unit": t.price_unit,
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
        # An order for a later close: when that is, and it can be cancelled until then.
        "due_at": t.due_at.isoformat() if t.due_at else None,
    }
