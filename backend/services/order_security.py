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
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from .. import models
from ..config import ENVIRONMENT, PAPER_MAX_POSITION_FRACTION
from ..crypto import pqc
from . import security_service

PROTOCOL = "QS-ORDER-V1"
MAX_ENVELOPE_TTL_SECONDS = 300
_GENESIS_HASH = "0" * 64

# What an operator halts of a user's: their trading, or one deployment. Each is
# a switch beside the one the user sets, so that clearing theirs cannot clear
# it, even at the same moment.
OPERATOR_HALTS = {"user": "operator_user", "deployment": "operator_deployment"}
KILL_SCOPES = ("global", "user", "asset", "deployment", *OPERATOR_HALTS.values())
# This process's own record of the switches, for when there is no Redis to ask
# (development). Redis has the switches of every process.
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


def find_idempotency(db: Session, user_id: str, key: str | None, payload_hash: str) -> models.IdempotencyRecord | None:
    """What the same request left under ``key``, if it was accepted before."""
    validate_idempotency_key(key)
    if not key:
        return None
    existing = db.query(models.IdempotencyRecord).filter_by(user_id=user_id, idempotency_key=key).first()
    if existing and existing.request_hash != payload_hash:
        raise HTTPException(409, "Idempotency-Key was already used with different payload")
    return existing


def claim_idempotency(db: Session, user_id: str, key: str | None, payload_hash: str, order_id: str) -> bool:
    """Take ``key`` for ``order_id``, or say that the key or that id is taken.

    Not committed: the caller commits it together with the order. So a key is
    never taken without an order, wherever the process ends, and the order it
    is for can be found. A request with the same key waits here until the
    first one's order is stored or rolled back.
    """
    if not key:
        return True
    return db.execute(insert(models.IdempotencyRecord).values(
        id=order_id, user_id=user_id, idempotency_key=key, request_hash=payload_hash,
    ).on_conflict_do_nothing().returning(models.IdempotencyRecord.id)).first() is not None


def validate_idempotency_key(key: str | None, what: str = "order submission") -> None:
    """Apply the shared idempotency-key policy without creating state."""
    if not key:
        if ENVIRONMENT == "production":
            raise HTTPException(400, f"Idempotency-Key is required for {what}")
        return
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", key):
        raise HTTPException(400, "invalid Idempotency-Key")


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

    switches = _with_halts([("global", None), ("user", user_id), ("asset", asset.upper())])
    if redis_client:
        blocked = await redis_store.any_kill_switch_active(redis_client, switches)
    else:
        # In-memory fallback
        blocked = any(switch in _KILL_SWITCHES for switch in switches)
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


def _with_halts(switches: list[tuple[str, str | None]]) -> list[tuple[str, str | None]]:
    return [*switches, *((OPERATOR_HALTS[scope], name) for scope, name in switches if scope in OPERATOR_HALTS)]


def kill_switch_set(switches: list[tuple[str, str | None]], redis_client=None) -> bool:
    """Whether any of ``switches``, each a scope and an identifier, is set. A
    user's or a deployment's is set if its user or an operator set it.

    Redis alone answers when there is one: this process may have set a switch
    that another has cleared since. Raises a 503 in production when Redis
    cannot be read, because unknown is not "no kill switch"."""
    switches = _with_halts(switches)
    if redis_client is not None:
        from . import redis_store
        known = redis_store.run_sync(redis_store.any_kill_switch_active(redis_client, switches))
        if known is not None:
            return known
        if ENVIRONMENT == "production":
            raise HTTPException(503, "risk state unavailable; order not accepted")
    return any(switch in _KILL_SWITCHES for switch in switches)


def assert_risk_gate(*, user_id: str, asset: str, side: str, quantity: float,
                     price: float, held_quantity: float, account_equity: float,
                     current_gross_exposure: float, redis_client=None) -> None:
    """Central execution boundary (sync). It must run before an order is signed/sent."""
    if kill_switch_set([("global", None), ("user", user_id), ("asset", asset.upper())], redis_client):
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
    if scope not in KILL_SCOPES:
        raise ValueError(f"scope must be one of {', '.join(KILL_SCOPES)}")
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
    if scope not in KILL_SCOPES:
        raise ValueError(f"scope must be one of {', '.join(KILL_SCOPES)}")
    value = (scope, identifier.upper() if scope == "asset" and identifier else identifier)
    if enabled:
        _KILL_SWITCHES.add(value)
    else:
        _KILL_SWITCHES.discard(value)
