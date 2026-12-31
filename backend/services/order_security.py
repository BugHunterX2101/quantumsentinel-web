# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Canonical order authorisation, replay protection, and paper-trading risk gates.

Item 6 enhancements:
- Kill switches are Redis-backed for multi-worker consistency
- Nonce dedup uses Redis SET NX EX for atomicity
- Fallback to in-memory stores in development mode
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import secrets
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import models
from ..config import ENVIRONMENT, PAPER_MAX_POSITION_FRACTION
from ..crypto import pqc
from . import security_service

PROTOCOL = "QS-ORDER-V1"
MAX_ENVELOPE_TTL_SECONDS = 300
_GENESIS_HASH = "0" * 64

# In-memory fallback for dev (replaced by Redis in production — Item 6)
_KILL_SWITCHES: set[tuple[str, str | None]] = set()


def _decimal(value: float | Decimal | None) -> str | None:
    if value is None:
        return None
    text = format(Decimal(str(value)), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def canonical_json(value: dict[str, Any]) -> str:
    """Deterministic UTF-8 JSON; never use concatenated fields for signing."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_order(*, order_id: str, user_id: str, asset: str, side: str,
                    quantity: float, order_type: str, limit_price: float | None,
                    stop_price: float | None, time_in_force: str, timestamp: int,
                    expires_at: int, nonce: str) -> str:
    return canonical_json({
        "protocol": PROTOCOL, "order_id": order_id, "user_id": user_id,
        "asset": asset.upper(), "side": side.upper(), "quantity": _decimal(quantity),
        "order_type": order_type.upper(), "limit_price": _decimal(limit_price),
        "stop_price": _decimal(stop_price), "time_in_force": time_in_force.upper(),
        "timestamp": timestamp, "expires_at": expires_at, "nonce": nonce,
    })


def request_hash(request: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(request).encode("utf-8")).hexdigest()


def make_development_envelope(order_id: str) -> tuple[int, int, str]:
    now = int(dt.datetime.now(dt.timezone.utc).timestamp())
    return now, now + 120, secrets.token_urlsafe(24)


def validate_envelope(timestamp: int, expires_at: int, nonce: str) -> None:
    now = int(dt.datetime.now(dt.timezone.utc).timestamp())
    if not re.fullmatch(r"[A-Za-z0-9_-]{16,128}", nonce):
        raise HTTPException(400, "order nonce must be 16-128 URL-safe characters")
    if timestamp > now + 30 or timestamp < now - MAX_ENVELOPE_TTL_SECONDS:
        raise HTTPException(400, "order timestamp is outside the accepted clock window")
    if expires_at <= now or expires_at <= timestamp or expires_at - timestamp > MAX_ENVELOPE_TTL_SECONDS:
        raise HTTPException(400, "order expiry is invalid or exceeds the five-minute maximum")


def verify_or_attest(db: Session, user_id: str, canonical: str,
                      key_id: str | None, signature: str | None) -> tuple[str, str, str]:
    """Verify a client ML-DSA signature; allow server attestation only in dev.

    Only a key enrolled from the user's own device (signing_keys.py) signs as
    the client. The pair the server made for the user does not count: the
    server holds its private half."""
    if key_id and signature:
        key = db.get(models.KeyPair, key_id)
        if (not key or key.user_id != user_id or key.algorithm != "ML-DSA-65" or not key.is_active
                or key.fingerprint is None):
            raise HTTPException(403, "invalid or inactive client signing key")
        try:
            valid = pqc.dsa_verify(pqc.unb64(key.public_key), canonical.encode(), pqc.unb64(signature))
        except Exception:
            valid = False
        if not valid:
            raise HTTPException(403, "invalid ML-DSA order signature")
        return key.id, signature, "client_mldsa"
    if key_id or signature:
        raise HTTPException(400, "key_id and signature must be supplied together")
    if ENVIRONMENT == "production":
        raise HTTPException(403, "production order submission requires a client ML-DSA signature")
    # Keeps the existing browser paper-trading demo functional, while being
    # explicitly distinguishable from client authorisation in the audit trail.
    security_service.server_identity.ensure_registered(db)
    return "server-development-attestation", pqc.b64(security_service.server_identity.sign(canonical.encode())), "development_server"


def reserve_idempotency(db: Session, user_id: str, key: str | None,
                        payload_hash: str) -> dict | None:
    """Return the original response for a safe retry, or reserve a new key."""
    validate_idempotency_key(key)
    if not key:
        return None
    existing = db.query(models.IdempotencyRecord).filter_by(user_id=user_id, idempotency_key=key).first()
    if existing:
        if existing.request_hash != payload_hash:
            raise HTTPException(409, "Idempotency-Key was already used with different payload")
        if existing.response_json is not None:
            return existing.response_json
        raise HTTPException(409, "an order with this Idempotency-Key is in progress")
    db.add(models.IdempotencyRecord(user_id=user_id, idempotency_key=key, request_hash=payload_hash))
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        # A concurrent request reserved the same key first: its committed row
        # now decides (replay, conflict or in progress). Any other integrity
        # failure is not a race and retrying it would loop forever.
        if getattr(getattr(exc.orig, "diag", None), "constraint_name", None) != "uq_idempotency_user_key":
            raise
        return reserve_idempotency(db, user_id, key, payload_hash)
    return None


def get_completed_idempotency_response(db: Session, user_id: str, key: str | None,
                                       payload_hash: str) -> dict | None:
    """Return a completed idempotent response without reserving a new key.

    This is deliberately read-only so the order route can check a completed
    retry before doing position marking, price retrieval, risk evaluation, or
    cryptographic attestation. New submissions still use
    :func:`reserve_idempotency` only after their normal authorization checks.
    """
    validate_idempotency_key(key)
    if not key:
        return None
    existing = db.query(models.IdempotencyRecord).filter_by(user_id=user_id, idempotency_key=key).first()
    if not existing:
        return None
    if existing.request_hash != payload_hash:
        raise HTTPException(409, "Idempotency-Key was already used with different payload")
    if existing.response_json is not None:
        return existing.response_json
    raise HTTPException(409, "an order with this Idempotency-Key is in progress")


def validate_idempotency_key(key: str | None, what: str = "order submission") -> None:
    """Apply the shared idempotency-key policy without creating state."""
    if not key:
        if ENVIRONMENT == "production":
            raise HTTPException(400, f"Idempotency-Key is required for {what}")
        return
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", key):
        raise HTTPException(400, "invalid Idempotency-Key")


def release_idempotency(db: Session, user_id: str, key: str | None) -> None:
    """Drop an in-progress reservation whose order was never created, so a
    retry of a request that failed validation is not stuck at 409 forever."""
    if not key:
        return
    record = models.IdempotencyRecord
    db.query(record).filter(
        record.user_id == user_id, record.idempotency_key == key, record.response_json.is_(None),
    ).delete(synchronize_session=False)
    db.commit()


def complete_idempotency(db: Session, user_id: str, key: str | None, response: dict) -> None:
    if not key:
        return
    record = db.query(models.IdempotencyRecord).filter_by(user_id=user_id, idempotency_key=key).first()
    if record:
        record.response_json = response
        db.commit()


# ---------------------------------------------------------------------------
# Risk gate with Redis-backed kill switches (Item 6)
# ---------------------------------------------------------------------------

async def assert_risk_gate_async(*, user_id: str, asset: str, side: str, quantity: float,
                                  price: float, held_quantity: float, account_equity: float,
                                  current_gross_exposure: float, redis_client=None) -> None:
    """Central execution boundary (async version for Redis). Must run before order is signed."""
    from . import redis_store

    # Check kill switches via Redis
    blocked = False
    if redis_client:
        blocked = (
            await redis_store.is_kill_switch_active(redis_client, "global") or
            await redis_store.is_kill_switch_active(redis_client, "user", user_id) or
            await redis_store.is_kill_switch_active(redis_client, "asset", asset.upper())
        )
    else:
        # In-memory fallback
        blocked = (("global", None) in _KILL_SWITCHES or ("user", user_id) in _KILL_SWITCHES
                   or ("asset", asset.upper()) in _KILL_SWITCHES)
    if blocked:
        raise HTTPException(423, "trading kill switch is active")

    notional = quantity * price
    if notional > account_equity * PAPER_MAX_POSITION_FRACTION:
        raise HTTPException(400, f"risk gate: order exceeds {PAPER_MAX_POSITION_FRACTION:.0%} "
                                 f"account-equity notional limit")
    if side == "sell" and quantity > held_quantity:
        raise HTTPException(400, "risk gate: sell quantity exceeds available paper position")
    if current_gross_exposure + (notional if side == "buy" else 0) > account_equity:
        raise HTTPException(400, "risk gate: leverage limit exceeded")


def assert_risk_gate(*, user_id: str, asset: str, side: str, quantity: float,
                     price: float, held_quantity: float, account_equity: float,
                     current_gross_exposure: float, redis_client=None) -> None:
    """Central execution boundary (sync). It must run before an order is signed/sent.

    Kill switches are process-global in multi-worker deployments only when
    checked against Redis: the in-memory `_KILL_SWITCHES` set is per-process,
    so a switch flipped via the admin endpoint on one worker would silently
    fail to block orders handled by another worker if only the local set is
    consulted. When a Redis client is available it is checked first (via the
    synchronous bridge in redis_store), with the in-memory set as fallback.
    """
    blocked = (("global", None) in _KILL_SWITCHES or ("user", user_id) in _KILL_SWITCHES
               or ("asset", asset.upper()) in _KILL_SWITCHES)
    if not blocked and redis_client is not None:
        from . import redis_store
        states = [
            redis_store.run_sync(redis_store.is_kill_switch_active(redis_client, "global")),
            redis_store.run_sync(redis_store.is_kill_switch_active(redis_client, "user", user_id)),
            redis_store.run_sync(redis_store.is_kill_switch_active(redis_client, "asset", asset.upper())),
        ]
        # run_sync returns None when the state could not be read. Unknown
        # risk state is not "no kill switch": production rejects the order.
        if any(state is None for state in states) and ENVIRONMENT == "production":
            raise HTTPException(503, "risk state unavailable; order not accepted")
        blocked = any(bool(state) for state in states)
    if blocked:
        raise HTTPException(423, "trading kill switch is active")
    notional = quantity * price
    if notional > account_equity * PAPER_MAX_POSITION_FRACTION:
        raise HTTPException(400, f"risk gate: order exceeds {PAPER_MAX_POSITION_FRACTION:.0%} "
                                 f"account-equity notional limit")
    if side == "sell" and quantity > held_quantity:
        raise HTTPException(400, "risk gate: sell quantity exceeds available paper position")
    if current_gross_exposure + (notional if side == "buy" else 0) > account_equity:
        raise HTTPException(400, "risk gate: leverage limit exceeded")


async def set_kill_switch_async(redis_client, scope: str, identifier: str | None = None,
                                 enabled: bool = True) -> None:
    """Set or clear a kill switch (async, Redis-backed)."""
    from . import redis_store
    if scope not in {"global", "user", "asset"}:
        raise ValueError("scope must be global, user, or asset")
    normalized_id = identifier.upper() if scope == "asset" and identifier else identifier
    await redis_store.set_kill_switch(redis_client, scope, normalized_id, enabled)
    # Also update in-memory for sync fallback
    value = (scope, normalized_id)
    if enabled:
        _KILL_SWITCHES.add(value)
    else:
        _KILL_SWITCHES.discard(value)


def set_kill_switch(scope: str, identifier: str | None = None, enabled: bool = True) -> None:
    """Set or clear a kill switch (sync, in-memory only — for dev/tests)."""
    if scope not in {"global", "user", "asset"}:
        raise ValueError("scope must be global, user, or asset")
    value = (scope, identifier.upper() if scope == "asset" and identifier else identifier)
    if enabled:
        _KILL_SWITCHES.add(value)
    else:
        _KILL_SWITCHES.discard(value)
