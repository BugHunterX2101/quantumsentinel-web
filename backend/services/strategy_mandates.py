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
(models.ShadowOrder) is for this side and at least this quantity. Those rows
never change, so this is asked before the transaction.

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
from decimal import Decimal, InvalidOperation

from fastapi import HTTPException
from sqlalchemy import and_, case, func, or_, select
from sqlalchemy.orm import Session

from .. import models, schemas
from ..crypto import pqc
from . import fx_rates, order_security, paper_broker, security_service, signing_keys, strategy_deployments

PROTOCOL = "QS-MANDATE-V1"
ORDER_PROTOCOL = "QS-RUNTIME-ORDER-V1"
SIGNATURE_MODE = "server_mandate"
CANARY = "canary"
MAX_DAYS = 90
MAX_ORDERS_PER_SESSION = 1000
MAX_ORDERS_PER_MINUTE = 30
HALTED = "a kill switch covers this deployment's orders"
FIELDS = frozenset({"protocol", "user_id", "deployment_id", "strategy_version_id", "currency", "max_buy_value",
                    "max_orders_per_session", "timestamp", "expires_at"})


class MandateRefused(ValueError):
    """The mandate cannot be granted; the message is safe to show."""


@dataclass(frozen=True)
class Limits:
    currency: str                   # the only one its orders may be in
    max_buy_value: Decimal          # of one order, in that currency
    max_orders_per_session: int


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


def statement(user_id: str, deployment_id: str, version_id: str, limits: Limits, timestamp: int,
              expires_at: int) -> str:
    """What the user signs."""
    return order_security.canonical_json({
        "protocol": PROTOCOL, "user_id": user_id, "deployment_id": deployment_id, "strategy_version_id": version_id,
        "currency": limits.currency, "max_buy_value": order_security._decimal(limits.max_buy_value),
        "max_orders_per_session": limits.max_orders_per_session, "timestamp": timestamp, "expires_at": expires_at,
    })


def _now() -> int:
    return int(dt.datetime.now(dt.timezone.utc).timestamp())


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


def grant(db: Session, deployment: models.StrategyDeployment, limits: Limits, timestamp: int, expires_at: int,
          key_id: str, signature: str) -> models.StrategyMandate:
    """Record the mandate ``deployment``'s user signed for it, in the caller's
    transaction: the one that started it. Raises MandateRefused."""
    if limits.currency not in fx_rates.CURRENCIES:
        raise MandateRefused(f"{limits.currency} is not a currency an account can hold")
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
    try:
        limits = Limits(said["currency"], Decimal(said["max_buy_value"]), int(said["max_orders_per_session"]))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise HTTPException(403, "the mandate's limits cannot be read") from exc
    return limits, said["expires_at"]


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


def intended(db: Session, intent: Intent, req: schemas.OrderRequest) -> tuple[float, list[str]]:
    """The close the order was sized at and the markets of ``intent``'s
    session. Refuses an order that is not the one the session recorded."""
    orders, sessions = models.ShadowOrder, models.ShadowSession
    found = db.execute(select(orders.quantity, orders.reference_close, sessions.markets).join(
        sessions, and_(sessions.deployment_id == orders.deployment_id, sessions.as_of == orders.as_of)).where(
        orders.deployment_id == intent.deployment_id, orders.as_of == intent.as_of,
        orders.symbol == req.asset)).first()
    if found is None:
        raise HTTPException(403, f"the session of {intent.as_of} intends no order for {req.asset}")
    quantity, reference, markets = found
    side = "buy" if quantity > 0 else "sell"
    if side != req.side or req.quantity > abs(quantity) * (1 + 1e-9):
        raise HTTPException(403, f"the session of {intent.as_of} intends to {side} {abs(quantity):.10g} {req.asset}, "
                                 f"not to {req.side} {req.quantity:.10g}")
    return reference, list(markets)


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


def permit(db: Session, user_id: str, intent: Intent, req: schemas.OrderRequest, cost: int, currency: str,
           due_at: dt.datetime, redis_client) -> models.StrategyMandate:
    """The mandate ``req`` may be placed under now, for the close at
    ``due_at`` and worth at most ``cost`` millionths of ``currency``. It holds
    until this transaction ends; the caller stores the order in it.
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
    if _now() >= due_at.timestamp():
        raise HTTPException(403, f"the close this order is for has passed ({due_at.isoformat()})")
    if due_at.timestamp() > expires_at:
        raise HTTPException(403, f"the mandate ends before the close this order is for ({due_at.isoformat()})")
    if currency != limits.currency:
        raise HTTPException(403, f"the mandate is for orders in {limits.currency}, not in {currency}")
    if req.side == "buy" and cost > limits.max_buy_value * 1_000_000:
        raise HTTPException(403, f"the order is worth {paper_broker.money(cost, currency)}, above the "
                                 f"{limits.max_buy_value} {currency} the mandate allows")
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
