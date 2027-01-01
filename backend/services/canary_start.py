# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — starting a canary (gate G4, R7-B7).

A canary is a deployment whose sessions' orders are placed on its user's paper
account, at a small scale (strategy_mandates.py, canary_orders.py). It takes
over from a running deployment of the same version, in three steps:

* ``request``: the user asks for it, with the limits they want: the most one
  buy may be worth, the most orders in a session and for how many days. The
  deployment has to have earned it (canary.readiness);
* ``decide``: an operator other than the user approves or refuses it;
* ``start``: the user signs the mandate that ``terms`` proposed, with one of
  their own keys. It is signed last, and for the account as it is then. In one
  transaction the old deployment stops, the canary starts and its mandate is
  kept.

Everything is checked again at the start: that the deployment still runs,
still is ready, and that the request is the newest for it, not older than
REQUEST_DAYS and approved.

A user alone has nobody to ask. With config.CANARY_SELF_APPROVAL, off by
default, their own request counts as approved SELF_APPROVAL_AFTER later, as
long as no other user is an operator. An operator's refusal still stands.

The canary's book starts flat. It sells only what it bought itself, so what an
earlier canary of the version still holds is its user's to sell.
"""
from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import config, models
from . import canary, fx_rates, strategy_approvals, strategy_deployments, strategy_mandates

REQUEST_DAYS = 30
SELF_APPROVAL_AFTER = dt.timedelta(hours=24)
AUDIT_REQUESTED = "CANARY_REQUESTED"
AUDIT_APPROVED = "CANARY_APPROVED"
AUDIT_REFUSED = "CANARY_REFUSED"
WAITING, APPROVED, REFUSED, REPLACED, EXPIRED, STARTED = (
    "waiting", "approved", "refused", "replaced", "expired", "started")
_Request, _Decision, _Deployment = models.CanaryRequest, models.CanaryDecision, models.StrategyDeployment


class CanaryError(ValueError):
    """What cannot be done; the message is safe to show."""


class NotFound(CanaryError):
    """No such deployment or request for this user."""


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _ready(db: Session, deployment: models.StrategyDeployment) -> dict:
    found = canary.readiness(db, deployment)
    if not found["ready"]:
        raise CanaryError("this deployment has not earned a canary: " + ", ".join(found["reasons"]))
    return found


def request(db: Session, user_id: str, deployment_id: str, max_buy_value: Decimal, max_orders_per_session: int,
            days: int) -> models.CanaryRequest:
    """Ask for a canary of one of ``user_id``'s running deployments, in the
    caller's transaction. It replaces an earlier request for the same one."""
    deployment = strategy_deployments.get_for_user(db, user_id, deployment_id)
    if deployment is None or deployment.action != strategy_deployments.STARTED:
        raise NotFound("Deployment not found")
    strategy_approvals.lock(db, user_id, deployment.strategy_version_id)
    _ready(db, deployment)
    row = _Request(deployment_id=deployment.id, user_id=user_id, strategy_version_id=deployment.strategy_version_id,
                   deployment_action=strategy_deployments.STARTED, max_buy_value=max_buy_value,
                   max_orders_per_session=max_orders_per_session, days=days, created_at=_now())
    db.add(row)
    db.flush()
    return row


def decide(db: Session, operator_id: str, request_id: str, approved: bool) -> models.CanaryDecision:
    """An operator's answer to another user's request, in the caller's
    transaction. The caller has checked that they are one."""
    asked = db.get(_Request, request_id)
    if asked is None:
        raise NotFound("Request not found")
    if asked.user_id == operator_id:
        raise CanaryError("a canary cannot be approved by the user who asked for it")
    strategy_approvals.lock(db, asked.user_id, asked.strategy_version_id)
    status = _status(db, asked)
    if status["status"] != WAITING:
        raise CanaryError(f"this request is not waiting for an answer: it is {status['status']}")
    row = _Decision(request_id=asked.id, user_id=asked.user_id, decided_by=operator_id, approved=approved,
                    created_at=_now())
    db.add(row)
    db.flush()
    return row


def _another_operator(db: Session, user_id: str) -> bool:
    return db.execute(select(models.User.id).where(
        models.User.id != user_id, models.User.role.in_(config.OPERATOR_ROLES)).limit(1)).first() is not None


def _status(db: Session, asked: models.CanaryRequest) -> dict:
    """Where ``asked`` stands now, and from when its user may start it
    without an operator (None: never)."""
    decision = db.get(_Decision, asked.id, populate_existing=True)
    alone = (asked.created_at + SELF_APPROVAL_AFTER
             if config.CANARY_SELF_APPROVAL and decision is None and not _another_operator(db, asked.user_id) else None)
    newest = db.execute(select(_Request.id).where(_Request.deployment_id == asked.deployment_id)
                        .order_by(_Request.created_at.desc(), _Request.id.desc()).limit(1)).scalar_one()
    if db.get(_Deployment, asked.id) is not None:
        status = STARTED
    elif decision is not None and not decision.approved:
        status = REFUSED
    elif newest != asked.id:
        status = REPLACED
    elif _now() > asked.created_at + dt.timedelta(days=REQUEST_DAYS):
        status = EXPIRED
    elif decision is not None or (alone is not None and _now() >= alone):
        status = APPROVED
    else:
        status = WAITING
    return {"status": status, "decided_by_operator": decision is not None,
            "startable_alone_at": alone.isoformat() if alone is not None and status == WAITING else None}


def view(db: Session, asked: models.CanaryRequest) -> dict:
    return {"id": asked.id, "deployment_id": asked.deployment_id, "strategy_version_id": asked.strategy_version_id,
            "max_buy_value": float(asked.max_buy_value), "max_orders_per_session": asked.max_orders_per_session,
            "days": asked.days, "created_at": asked.created_at.astimezone(dt.timezone.utc).isoformat(),
            **_status(db, asked)}


def list_for_user(db: Session, user_id: str, limit: int = 50) -> list[dict]:
    """The user's own requests, newest first."""
    rows = db.execute(select(_Request).where(_Request.user_id == user_id)
                      .order_by(_Request.created_at.desc(), _Request.id.desc()).limit(limit)).scalars().all()
    return [view(db, row) for row in rows]


def to_decide(db: Session, operator_id: str) -> list[dict]:
    """What waits for an operator's answer, oldest first: other users'
    requests, with who asks, the strategy and the record of its deployment."""
    rows = db.execute(
        select(_Request, models.User.email)
        .join(models.User, models.User.id == _Request.user_id)
        .outerjoin(_Decision, _Decision.request_id == _Request.id)
        .where(_Request.user_id != operator_id, _Decision.request_id.is_(None),
               _Request.created_at > _now() - dt.timedelta(days=REQUEST_DAYS))
        .order_by(_Request.created_at, _Request.id)).all()
    found = []
    for asked, email in rows:
        shown = view(db, asked)
        if shown["status"] == WAITING:
            deployment = db.get(_Deployment, asked.deployment_id)
            version = db.get(models.StrategyVersion, asked.strategy_version_id)
            found.append({**shown, "user_email": email, "readiness": canary.readiness(db, deployment),
                          "spec": json.loads(bytes(version.spec_canonical))})
    return found


def _own(db: Session, user_id: str, request_id: str) -> models.CanaryRequest:
    asked = db.get(_Request, request_id)
    if asked is None or asked.user_id != user_id:
        raise NotFound("Request not found")
    return asked


def size(db: Session, user_id: str, deployment_id: str) -> dict:
    """How large a canary of the deployment would be in the account now: the
    ``scale`` of its orders, and what its strategy's whole capital comes to
    at it (``invested``, of ``currency``). May end the transaction."""
    deployment = strategy_deployments.get_for_user(db, user_id, deployment_id)
    if deployment is None or deployment.action != strategy_deployments.STARTED:
        raise NotFound("Deployment not found")
    return _shown(_allowed(db, deployment))


def _allowed(db: Session, deployment: models.StrategyDeployment) -> strategy_mandates.Allowance:
    price_unit = _ready(db, deployment)["price_unit"]
    try:
        return strategy_mandates.allowance(db, deployment.user_id, deployment.strategy_version_id, price_unit,
                                           deployment.initial_capital)
    except strategy_mandates.MandateRefused as exc:
        raise CanaryError(str(exc)) from exc


def _shown(allowed: strategy_mandates.Allowance) -> dict:
    unit = fx_rates.unit(allowed.price_unit)
    return {"scale": str(allowed.proposed), "price_unit": allowed.price_unit, "currency": unit.currency,
            "invested": float(unit.to_major(Decimal(str(allowed.capital))) * allowed.proposed),
            "home_currency": allowed.home_currency, "equity": float(allowed.equity)}


def terms(db: Session, user_id: str, request_id: str) -> dict:
    """The mandate to sign for an approved request, for the account as it is
    now: its text, and what it comes to. May end the transaction."""
    asked = _own(db, user_id, request_id)
    _approved(db, asked)
    allowed = _allowed(db, db.get(_Deployment, asked.deployment_id))
    asked = _own(db, user_id, request_id)
    timestamp = int(_now().timestamp())
    limits = strategy_mandates.Limits(allowed.price_unit, asked.max_buy_value, asked.max_orders_per_session,
                                      allowed.proposed, allowed.home_currency, allowed.home_rate)
    expires_at = timestamp + asked.days * 86400
    return {**_shown(allowed), "expires_at": expires_at, "statement": strategy_mandates.statement(
        user_id, asked.id, asked.strategy_version_id, limits, timestamp, expires_at)}


def _approved(db: Session, asked: models.CanaryRequest) -> None:
    status = _status(db, asked)["status"]
    if status != APPROVED:
        raise CanaryError("this request waits for an operator's approval" if status == WAITING
                          else f"this request is {status}")


def start(db: Session, user_id: str, request_id: str, statement: str, key_id: str, signature: str) -> tuple[
        models.StrategyDeployment, models.StrategyDeployment | None, models.StrategyMandate | None]:
    """Start the canary of an approved request under the mandate
    ``statement``, which ``terms`` wrote and the user signed. The caller
    commits. Returns its start row, the stop of the deployment it takes over
    from and its mandate; the start alone if it was started before."""
    asked = _own(db, user_id, request_id)
    started = db.get(_Deployment, asked.id)
    if started is not None:
        return started, None, None
    allowed = _allowed(db, db.get(_Deployment, asked.deployment_id))    # may end the transaction: nothing is locked yet
    asked = _own(db, user_id, request_id)
    limits, timestamp, expires_at = _read(asked, statement)
    strategy_approvals.lock(db, user_id, asked.strategy_version_id)
    started = db.get(_Deployment, asked.id, populate_existing=True)
    if started is not None:
        return started, None, None
    _approved(db, asked)
    deployment = db.get(_Deployment, asked.deployment_id)
    found = _ready(db, deployment)      # and so it runs
    if found["price_unit"] != allowed.price_unit:
        raise CanaryError("the deployment changed while its canary was started; reload and try again")
    try:
        started, stopped = strategy_deployments.promote(db, deployment, asked.id)
        mandate = strategy_mandates.grant(db, started, limits, allowed, timestamp, expires_at, key_id, signature)
    except (strategy_mandates.MandateRefused, strategy_deployments.NotDeployable) as exc:
        raise CanaryError(str(exc)) from exc
    return started, stopped, mandate


def _read(asked: models.CanaryRequest, statement: str) -> tuple[strategy_mandates.Limits, int, int]:
    """What ``statement`` says, which has to be a mandate for ``asked``."""
    try:
        said = json.loads(statement)
        limits = strategy_mandates.read_limits(statement)
        timestamp, expires_at = said["timestamp"], said["expires_at"]
        same = type(timestamp) is type(expires_at) is int and statement == strategy_mandates.statement(
            asked.user_id, asked.id, asked.strategy_version_id, limits, timestamp, expires_at)
    except Exception as exc:        # whatever a text that is no mandate runs into
        raise CanaryError("the signed text is not a mandate") from exc
    if not same:
        raise CanaryError("the signed text is not the mandate of this request")
    if (limits.max_buy_value != asked.max_buy_value or limits.max_orders_per_session != asked.max_orders_per_session
            or expires_at - timestamp > asked.days * 86400):
        raise CanaryError("the mandate's limits are not the ones that were asked for")
    return limits, timestamp, expires_at
