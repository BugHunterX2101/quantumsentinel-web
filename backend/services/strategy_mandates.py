# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — the mandate a user signs for a deployment to place orders.

A person's order carries their own ML-DSA-65 signature (signing_keys.py). A
deployment places orders while nobody is there to sign, so its user signs one
statement beforehand, the mandate: this deployment of this version may place
orders for me, within these limits, until this time. The server signs each
order, and the order names the mandate (``security_record``).

``grant`` records a mandate for a deployment that was just started; one
deployment has at most one, so other limits need a new start. ``permit`` is
asked in the transaction that stores each order, and everything it finds holds
until that transaction ends:

* the deployment runs: a stop takes the lock this holds
  (strategy_approvals.lock), and withdrawing the approval stops it too;
* the key that signed the mandate is still active: its row is locked, so a
  revocation waits. Revoking the key ends every mandate it signed;
* the signature is that key's over the stored text, and the limits are read
  from that text and not from anything next to it;
* the order is within them, counting the orders of the session under the lock;
* the close it is for (close_orders.py) has not passed, and the mandate lasts
  until then;
* a sale is of shares the deployment bought itself, not of the user's others.

Its session also intended it (``intended``): the recorded order
(models.ShadowOrder) is for this side, and ``scaled`` by the mandate's factor
it is at least this quantity. Those rows never change, so they are read before
the transaction, and compared once the mandate is verified.

The factor is what makes a strategy fit its user's account. A session sizes
its orders for the capital the version was validated with, and every one is
placed at the same ``scale``, so the strategy's weights stay as validated. At
the start the strategy gets at most MAX_SHARE of the account, divided by the
leverage its spec allows (less where the server caps an asset below 5% of the
account): all of it in one asset is then still under that cap at the top of
the price collar, and it borrows nothing. ``allowance`` measures the account for that, and ``grant``
holds the signed scale to it. Nothing moves the scale afterwards.

A strategy adds its prices up as they are, so its capital is counted in what
they are: 100,000 in a strategy on pence is 1,000 pounds. The mandate names
that unit, and the exchange rate the capital was converted at.

The signed limits are on what adds risk. ``max_buy_value`` is not asked of a
sale: a position that grew past it could never be closed.

An order rests until its close, and what allowed it can end before then:
``ended`` is asked again when it is due.

All of a user's deployments together place at most MAX_ORDERS_PER_MINUTE. They
do not wait for each other, so orders at the same moment can pass it by as
many as there are.

Last, no kill switch covers it: everything, the user, the asset or this
deployment. Redis has those, so one set after the check lets the order at
hand through and stops the next.

An order of a deployment is named by what it is for, a deployment, a session
and a symbol (``order_id``), so it cannot be placed twice: the same intent
again is the order already placed.

The lock order is the approvals' lock, the key, the balances. Code that holds
balances must not ask for a deployment's lock.

No deployment can place an order yet. A mandate is for a deployment in the
mode ``canary``, the database takes only ``shadow`` (migration 0025), no
route grants one, and the strategy runtime has no privilege on any table here.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal, InvalidOperation

from fastapi import HTTPException
from sqlalchemy import and_, case, func, or_, select
from sqlalchemy.orm import Session

from .. import models, schemas
from ..config import PAPER_MAX_POSITION_FRACTION
from ..crypto import pqc
from . import (fx_rates, fx_sheets, order_security, paper_broker, portfolio_service, security_service, signing_keys,
               strategy_deployments, strategy_registry)

PROTOCOL = "QS-MANDATE-V1"
ORDER_PROTOCOL = "QS-RUNTIME-ORDER-V1"
SIGNATURE_MODE = "server_mandate"
CANARY = "canary"
MAX_DAYS = 90
MAX_ORDERS_PER_SESSION = 1000
MAX_ORDERS_PER_MINUTE = 30
# Of the account's equity, at a leverage of one. MAX_OF_CAP is the same as a part of the server's cap on one asset.
MAX_SHARE, MAX_OF_CAP = Decimal("0.045"), Decimal("0.9")
# What ``allowance`` proposes is this much below the most, so that prices may
# move a little before the user has signed it.
HEADROOM = Decimal("0.99")
MAX_RATE_MOVE = Decimal("0.01")         # between the signed exchange rate and the one of now
_SHARES = Decimal(1).scaleb(-9)         # the finest part of a share a scaled order has
HALTED = "a kill switch covers this deployment's orders"
FIELDS = frozenset({"protocol", "user_id", "deployment_id", "strategy_version_id", "price_unit", "max_buy_value",
                    "max_orders_per_session", "scale", "home_currency", "home_rate", "timestamp", "expires_at"})


class MandateRefused(ValueError):
    """The mandate cannot be granted; the message is safe to show."""


@dataclass(frozen=True)
class Limits:
    price_unit: str                 # what its prices and its capital are counted in (fx_rates.UNITS), and its orders
    max_buy_value: Decimal          # of one order, in that unit's currency
    max_orders_per_session: int
    scale: Decimal                  # of each quantity its sessions intend
    home_currency: str              # the account's, at the start
    home_rate: Decimal              # what one of the unit's currency was worth in it

    @property
    def currency(self) -> str:
        return fx_rates.unit(self.price_unit).currency


@dataclass(frozen=True)
class Allowance:
    """How large a strategy may be in its user's account, measured now."""
    version_id: str
    price_unit: str
    capital: float                  # it was validated with, in that unit
    home_currency: str
    home_rate: Decimal              # what one of the strategy's currency is worth in it
    equity: Decimal                 # of the account, in its home currency
    most: Decimal                   # the largest scale

    @property
    def proposed(self) -> Decimal:
        """A scale to sign: HEADROOM below the most, in six digits."""
        wanted = self.most * HEADROOM
        return wanted.quantize(Decimal(1).scaleb(wanted.adjusted() - 5), ROUND_DOWN)


@dataclass(frozen=True)
class Intent:
    """What an order is for: a deployment's session. With the order's symbol
    it names one order."""
    deployment_id: str
    as_of: dt.date


class AlreadyPlaced(Exception):
    """Another call placed this very order; ``trade`` is it."""

    def __init__(self, trade: models.Trade):
        super().__init__(trade.id)
        self.trade = trade


class CloseHasPassed(HTTPException):
    """The close an order is for has passed: it can no longer be placed."""

    def __init__(self, due_at: dt.datetime):
        super().__init__(403, f"the close this order is for has passed ({due_at.isoformat()})")


def statement(user_id: str, deployment_id: str, version_id: str, limits: Limits, timestamp: int,
              expires_at: int) -> str:
    """What the user signs."""
    return order_security.canonical_json({
        "protocol": PROTOCOL, "user_id": user_id, "deployment_id": deployment_id, "strategy_version_id": version_id,
        "price_unit": limits.price_unit, "max_buy_value": order_security._decimal(limits.max_buy_value),
        "max_orders_per_session": limits.max_orders_per_session, "scale": order_security._decimal(limits.scale),
        "home_currency": limits.home_currency, "home_rate": order_security._decimal(limits.home_rate),
        "timestamp": timestamp, "expires_at": expires_at,
    })


def allowance(db: Session, user_id: str, version_id: str, price_unit: str, capital: float) -> Allowance:
    """How large the version, priced in ``price_unit`` and validated with
    ``capital`` of it, may be in the user's account. It reads prices and may
    take a sheet of exchange rates, which ends the transaction: ask before
    the one that grants. Raises MandateRefused."""
    leverage = Decimal(strategy_registry.spec_of(db.get(models.StrategyVersion, version_id)).leverage_limit_bps) / 10_000
    try:
        unit = fx_rates.unit(price_unit)
        rates = fx_sheets.home_rates(db, user_id)
        worth = rates.checked(unit.currency)
        positions = portfolio_service.get_positions_with_pnl(db, user_id, rates)
        equity = Decimal(str(paper_broker.account_snapshot(db, user_id, positions, rates)["equity"]))
    except (fx_rates.UnsupportedCurrency, fx_rates.RateUnavailable) as exc:
        raise MandateRefused(str(exc)) from exc
    if equity <= 0:
        raise MandateRefused("the account is worth nothing")
    share = min(MAX_SHARE, Decimal(str(PAPER_MAX_POSITION_FRACTION)) * MAX_OF_CAP)
    most = equity * share / (leverage * unit.to_major(Decimal(str(capital))) * worth)
    return Allowance(version_id, price_unit, capital, rates.home, worth, equity, most)


def scaled(quantity: float, scale: Decimal) -> Decimal:
    """``quantity`` shares of a session's order at ``scale``, rounded down.
    Nothing is left of an order too small for it: it is not placed."""
    return (Decimal(str(quantity)) * scale).quantize(_SHARES, ROUND_DOWN)


def _now() -> int:
    return int(dt.datetime.now(dt.timezone.utc).timestamp())


def require_before(due_at: dt.datetime) -> None:
    if _now() >= due_at.timestamp():
        raise CloseHasPassed(due_at)


def _signed(db: Session, user_id: str, key_id: str, text: str, signature: str) -> bool:
    """Whether ``signature`` is that of the user's active key ``key_id`` over
    ``text``. The key cannot be revoked before this transaction ends."""
    key = db.execute(select(models.KeyPair).where(models.KeyPair.id == key_id).with_for_update(read=True)
                     .execution_options(populate_existing=True)).scalar_one_or_none()
    if (key is None or key.user_id != user_id or key.fingerprint is None or not key.is_active
            or key.algorithm != signing_keys.ALGORITHM):
        return False
    try:
        return pqc.dsa_verify(pqc.unb64(key.public_key), text.encode(), pqc.unb64(signature))
    except Exception:
        return False


def grant(db: Session, deployment: models.StrategyDeployment, limits: Limits, allowed: Allowance, timestamp: int,
          expires_at: int, key_id: str, signature: str) -> models.StrategyMandate:
    """Record the mandate ``deployment``'s user signed for it, in the caller's
    transaction: the one that started it. ``allowed`` is what ``allowance``
    found just before. Raises MandateRefused."""
    if (allowed.version_id, allowed.price_unit, allowed.capital) != (
            deployment.strategy_version_id, limits.price_unit, deployment.initial_capital):
        raise ValueError("the allowance was measured for something else")
    if limits.price_unit not in fx_rates.UNITS:
        raise MandateRefused(f"{limits.price_unit} is not a currency an account can hold")
    if not limits.scale.is_finite() or limits.scale <= 0:
        raise MandateRefused("scale must be above zero")
    if limits.scale > allowed.most:
        raise MandateRefused(f"scale is above {allowed.most:.6g}, the most this account allows now")
    if limits.home_currency != allowed.home_currency:
        raise MandateRefused(f"the account's home currency is {allowed.home_currency}, not {limits.home_currency}")
    if not (limits.home_rate.is_finite()
            and abs(limits.home_rate - allowed.home_rate) <= MAX_RATE_MOVE * allowed.home_rate):
        raise MandateRefused(f"one {limits.currency} is worth {allowed.home_rate:.6g} {allowed.home_currency} now, "
                             f"not {limits.home_rate:.6g}")
    if not limits.max_buy_value.is_finite() or limits.max_buy_value <= 0:
        raise MandateRefused("max_buy_value must be above zero")
    if not 1 <= limits.max_orders_per_session <= MAX_ORDERS_PER_SESSION:
        raise MandateRefused(f"max_orders_per_session must be between 1 and {MAX_ORDERS_PER_SESSION}")
    now = _now()
    if not now - signing_keys.MAX_AGE_SECONDS <= timestamp <= now + signing_keys.MAX_AHEAD_SECONDS:
        raise MandateRefused("timestamp is outside the accepted clock window")
    if not now < expires_at <= timestamp + MAX_DAYS * 86400:
        raise MandateRefused(f"expires_at must be in the future, and at most {MAX_DAYS} days away")
    if deployment.mode != CANARY or not strategy_deployments.is_running(db, deployment):
        raise MandateRefused("only a canary deployment that runs has a mandate")
    if db.execute(select(models.StrategyMandate.id).where(
            models.StrategyMandate.deployment_id == deployment.id)).first() is not None:
        raise MandateRefused("this deployment has a mandate; other limits need a new start")
    text = statement(deployment.user_id, deployment.id, deployment.strategy_version_id, limits, timestamp, expires_at)
    if not _signed(db, deployment.user_id, key_id, text, signature):
        raise MandateRefused("the signature is not that of an active signing key of the user's over this mandate")
    row = models.StrategyMandate(
        deployment_id=deployment.id, user_id=deployment.user_id, strategy_version_id=deployment.strategy_version_id,
        deployment_action=strategy_deployments.STARTED, statement=text, signature=signature, signer_key_id=key_id,
        expires_at=dt.datetime.fromtimestamp(expires_at, dt.timezone.utc))
    db.add(row)
    db.flush()
    return row


def _signed_limits(db: Session, mandate: models.StrategyMandate) -> tuple[Limits, int]:
    """The limits and the end of ``mandate`` as its user signed them."""
    if not _signed(db, mandate.user_id, mandate.signer_key_id, mandate.statement, mandate.signature):
        raise HTTPException(403, "the mandate is not signed by an active signing key of the user's")
    said = json.loads(mandate.statement)
    if (said.keys() != FIELDS or said["protocol"] != PROTOCOL or said["user_id"] != mandate.user_id
            or said["deployment_id"] != mandate.deployment_id
            or said["strategy_version_id"] != mandate.strategy_version_id):
        raise HTTPException(403, "the mandate is for something else")
    return read_limits(mandate), said["expires_at"]


def read_limits(mandate: models.StrategyMandate) -> Limits:
    """The limits in the text of ``mandate``, to show. Whether its user
    signed them is ``_signed_limits``'s."""
    said = json.loads(mandate.statement)
    try:
        limits = Limits(said["price_unit"], Decimal(said["max_buy_value"]), int(said["max_orders_per_session"]),
                        Decimal(said["scale"]), said["home_currency"], Decimal(said["home_rate"]))
        if not limits.scale.is_finite():
            raise ValueError("scale")
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise HTTPException(403, "the mandate's limits cannot be read") from exc
    return limits


def order_id(intent: Intent, asset: str) -> str:
    """The one order of ``intent``'s session in ``asset``. It is the order's
    nonce as well."""
    return hashlib.sha256(order_security.canonical_json({
        "protocol": ORDER_PROTOCOL, "deployment_id": intent.deployment_id, "as_of": intent.as_of.isoformat(),
        "asset": asset,
    }).encode()).hexdigest()


def request_hash(intent: Intent, req: schemas.OrderRequest) -> str:
    return order_security.request_hash({**req.model_dump(exclude={"signature"}), "deployment_id": intent.deployment_id,
                                        "as_of": intent.as_of.isoformat()})


def placed(db: Session, user_id: str, intent: Intent, req: schemas.OrderRequest) -> models.Trade | None:
    """The order placed for ``intent`` before, if it was this one; refuses if
    it was another."""
    trade = db.get(models.Trade, order_id(intent, req.asset), populate_existing=True)
    if trade is None:
        return None
    record = db.execute(select(models.OrderSecurityRecord).where(
        models.OrderSecurityRecord.trade_id == trade.id)).scalar_one_or_none()
    # A person's order never has this hash: it covers what the order is for.
    if trade.user_id != user_id or record is None or record.request_hash != request_hash(intent, req):
        raise HTTPException(409, f"another order was placed for {req.asset} in the session of {intent.as_of}")
    return trade


def intended(db: Session, intent: Intent, req: schemas.OrderRequest) -> tuple[float, float, list[str]]:
    """The quantity ``intent``'s session recorded for ``req``'s symbol, before
    any scaling, the close it was sized at and the session's markets. Refuses
    an order the session did not record, or recorded for the other side."""
    orders, sessions = models.ShadowOrder, models.ShadowSession
    found = db.execute(select(orders.quantity, orders.reference_close, sessions.markets).join(
        sessions, and_(sessions.deployment_id == orders.deployment_id, sessions.as_of == orders.as_of)).where(
        orders.deployment_id == intent.deployment_id, orders.as_of == intent.as_of,
        orders.symbol == req.asset)).first()
    if found is None:
        raise HTTPException(403, f"the session of {intent.as_of} intends no order for {req.asset}")
    quantity, reference, markets = found
    side = "buy" if quantity > 0 else "sell"
    if side != req.side:
        raise HTTPException(403, f"the session of {intent.as_of} intends to {side} {req.asset}, not to {req.side} it")
    return abs(quantity), reference, list(markets)


def holding(db: Session, mandate_id: str, asset: str) -> Decimal:
    """The shares of ``asset`` bought under the mandate and neither sold under
    it nor promised to an open sale."""
    trades = models.Trade
    return db.execute(select(func.coalesce(func.sum(
        case((trades.side == "buy", trades.quantity), else_=-trades.quantity)), 0)).join(
        models.OrderSecurityRecord, models.OrderSecurityRecord.trade_id == trades.id).where(
        models.OrderSecurityRecord.mandate_id == mandate_id, trades.asset == asset,
        or_(trades.status == "FILLED",
            and_(trades.side == "sell", trades.status.in_(paper_broker.OPEN_STATUSES))))).scalar_one()


def permit(db: Session, user_id: str, intent: Intent, req: schemas.OrderRequest, recorded: float, cost: int,
           price_unit: str | None, due_at: dt.datetime, redis_client) -> models.StrategyMandate:
    """The mandate ``req`` may be placed under now, for the close at
    ``due_at``. Its session ``recorded`` that quantity (``intended``), and it
    is worth at most ``cost`` millionths of ``price_unit``'s currency. It
    holds until this transaction ends; the caller stores the order in it.
    ``redis_client`` is the app's own, None without Redis. Raises
    HTTPException or AlreadyPlaced."""
    deployment = db.get(models.StrategyDeployment, intent.deployment_id)
    if (deployment is None or deployment.user_id != user_id or deployment.action != strategy_deployments.STARTED
            or deployment.mode != CANARY):
        raise HTTPException(403, "this deployment places no orders")
    if not strategy_deployments.is_running(db, deployment):
        raise HTTPException(403, "the deployment was stopped")
    before = placed(db, user_id, intent, req)
    if before is not None:
        raise AlreadyPlaced(before)
    if _halted(user_id, req.asset, deployment.id, redis_client):
        raise HTTPException(423, HALTED)
    mandate = db.execute(select(models.StrategyMandate).where(
        models.StrategyMandate.deployment_id == deployment.id)).scalar_one_or_none()
    if mandate is None:
        raise HTTPException(403, "the deployment has no mandate")
    limits, expires_at = _signed_limits(db, mandate)
    if _now() >= expires_at:
        raise HTTPException(403, "the deployment's mandate has expired")
    require_before(due_at)
    if due_at.timestamp() > expires_at:
        raise HTTPException(403, f"the mandate ends before the close this order is for ({due_at.isoformat()})")
    if price_unit != limits.price_unit:
        raise HTTPException(403, f"the mandate is for prices in {limits.price_unit}, not in {price_unit}")
    most = scaled(recorded, limits.scale)
    if Decimal(str(req.quantity)) > most:
        raise HTTPException(403, f"the session of {intent.as_of} intends to {req.side} {recorded:.10g} {req.asset}, "
                                 f"{most.normalize():f} at the mandate's scale, not {req.quantity:.10g}")
    if req.side == "buy" and cost > limits.max_buy_value * 1_000_000:
        raise HTTPException(403, f"the order is worth {paper_broker.money(cost, limits.currency)}, above the "
                                 f"{limits.max_buy_value} {limits.currency} the mandate allows")
    sent = db.execute(select(func.count()).select_from(models.OrderSecurityRecord).where(
        models.OrderSecurityRecord.mandate_id == mandate.id,
        models.OrderSecurityRecord.mandate_as_of == intent.as_of)).scalar_one()
    if sent >= limits.max_orders_per_session:
        raise HTTPException(403, f"the mandate allows {limits.max_orders_per_session} orders in a session")
    if req.side == "sell":
        held = holding(db, mandate.id, req.asset)
        if Decimal(str(req.quantity)) > held + Decimal("1e-9"):
            raise HTTPException(403, f"the deployment holds {float(held):.10g} {req.asset} of its own")
    lately = db.execute(select(func.count()).select_from(models.OrderSecurityRecord).join(
        models.StrategyMandate, models.StrategyMandate.id == models.OrderSecurityRecord.mandate_id).where(
        models.StrategyMandate.user_id == user_id,
        models.OrderSecurityRecord.created_at > dt.datetime.fromtimestamp(_now() - 60, dt.timezone.utc))).scalar_one()
    if lately >= MAX_ORDERS_PER_MINUTE:
        raise HTTPException(429, f"the user's deployments placed {lately} orders in the last minute, the most allowed")
    return mandate


def _halted(user_id: str, asset: str, deployment_id: str, redis_client) -> bool:
    return order_security.kill_switch_set([("global", None), ("user", user_id), ("asset", asset),
                                           ("deployment", deployment_id)], redis_client)


def ended(db: Session, order_id: str, redis_client) -> str | None:
    """Why the open order ``order_id`` is no longer allowed, or None. The
    answer holds until this transaction ends, except for a kill switch.
    Raises the 503 of kill switches that cannot be read."""
    trade = db.get(models.Trade, order_id)
    mandate = db.execute(select(models.StrategyMandate).join(
        models.OrderSecurityRecord, models.OrderSecurityRecord.mandate_id == models.StrategyMandate.id).where(
        models.OrderSecurityRecord.trade_id == order_id)).scalar_one()
    if not strategy_deployments.is_running(db, db.get(models.StrategyDeployment, mandate.deployment_id)):
        return "the deployment was stopped"
    if not _signed(db, mandate.user_id, mandate.signer_key_id, mandate.statement, mandate.signature):
        return "the key that signed the deployment's mandate was revoked"
    return HALTED if _halted(mandate.user_id, trade.asset, mandate.deployment_id, redis_client) else None


def security_record(user_id: str, intent: Intent, req: schemas.OrderRequest, mandate: models.StrategyMandate,
                    order_type: str, fill_session: dt.date, due_at: dt.datetime) -> models.OrderSecurityRecord:
    """The record of an order under ``mandate``, signed by the server and good
    until the close it is for. The server's key has to be registered already
    (ServerIdentity.ensure_registered commits)."""
    name = order_id(intent, req.asset)
    canonical = order_security.canonical_json({
        **json.loads(order_security.canonical_order(
            order_id=name, user_id=user_id, asset=req.asset, side=req.side, quantity=req.quantity,
            order_type=order_type, limit_price=None, stop_price=None, time_in_force=req.time_in_force,
            timestamp=_now(), expires_at=int(due_at.timestamp()), nonce=name)),
        "protocol": ORDER_PROTOCOL, "deployment_id": intent.deployment_id, "as_of": intent.as_of.isoformat(),
        "mandate_id": mandate.id, "fill_session": fill_session.isoformat(),
    })
    identity = security_service.server_identity
    return models.OrderSecurityRecord(
        trade_id=name, user_id=user_id, canonical_order=canonical, request_hash=request_hash(intent, req), nonce=name,
        expires_at=due_at, signer_key_id=identity.key_id, signature=pqc.b64(identity.sign(canonical.encode())),
        signature_mode=SIGNATURE_MODE, mandate_id=mandate.id, mandate_as_of=intent.as_of)
