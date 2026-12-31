# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — the ML-DSA-65 keys a user signs orders with.

The key pair is made on the user's own device, a browser or an SDK client,
and only its public half is enrolled here. That is what makes an order's
signature the user's: the server cannot make one. The key pair registration
creates for each user (models.KeyPair with a ``private_key``) is held by the
server, so order_security.verify_or_attest does not accept it.

``enroll`` asks for two proofs beyond the browser session: the account's
password, because a stolen session must not be enough to add a key that can
trade, and a signature by the new key over ``statement``, because the user
must hold the private half. The statement names the user and the key and is
good for five minutes. A public key is enrolled once, ever: a revoked one
stays revoked, and a repeated statement cannot bring it back.

Several keys can be active at a time, one per device. A device that loses its
key enrols a new one.
"""
from __future__ import annotations

import datetime as dt
import hashlib

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import models
from ..crypto import pqc
from . import order_security, security_service

ALGORITHM = "ML-DSA-65"
PROTOCOL = "QS-KEY-ENROLL-V1"
PUBLIC_KEY_BYTES = 1952
SIGNATURE_BYTES = 3309
MAX_ACTIVE = 10
MAX_AGE_SECONDS = 300
MAX_AHEAD_SECONDS = 30


class KeyRefused(ValueError):
    """The key cannot be enrolled; the message is safe to show."""


class KeyConflict(KeyRefused):
    """The key was enrolled before, or the user has as many as allowed."""


def fingerprint(public_key: bytes) -> str:
    return hashlib.sha256(public_key).hexdigest()


def statement(user_id: str, key_fingerprint: str, timestamp: int) -> str:
    """What the new key signs to show that its holder is enrolling it."""
    return order_security.canonical_json({
        "protocol": PROTOCOL, "user_id": user_id, "fingerprint": key_fingerprint, "timestamp": timestamp,
    })


def _decoded(value: str, size: int, what: str) -> bytes:
    try:
        raw = pqc.unb64(value)
    except ValueError as exc:
        raise KeyRefused(f"{what} is not base64") from exc
    if len(raw) != size:
        raise KeyRefused(f"{what} is {len(raw)} bytes; {ALGORITHM} has {size}")
    return raw


def enroll(db: Session, user_id: str, public_key: str, label: str, timestamp: int, signature: str) -> models.KeyPair:
    """Enrol ``public_key`` (base64) for ``user_id``, whose password the caller
    has checked. Raises KeyRefused or KeyConflict."""
    raw = _decoded(public_key, PUBLIC_KEY_BYTES, "public_key")
    proof = _decoded(signature, SIGNATURE_BYTES, "signature")
    now = int(dt.datetime.now(dt.timezone.utc).timestamp())
    if not now - MAX_AGE_SECONDS <= timestamp <= now + MAX_AHEAD_SECONDS:
        raise KeyRefused("timestamp is outside the accepted clock window")
    digest = fingerprint(raw)
    try:
        valid = pqc.dsa_verify(raw, statement(user_id, digest, timestamp).encode(), proof)
    except Exception:
        valid = False
    if not valid:
        raise KeyRefused("the signature is not this key's over the enrolment statement")
    # Enrolments of one user happen one after another, so the count holds.
    db.execute(select(models.User.id).where(models.User.id == user_id).with_for_update())
    key = models.KeyPair
    active = db.execute(select(func.count()).select_from(key).where(
        key.user_id == user_id, key.fingerprint.is_not(None), key.is_active.is_(True))).scalar_one()
    if active >= MAX_ACTIVE:
        db.rollback()
        raise KeyConflict(f"{MAX_ACTIVE} signing keys are active; revoke one first")
    row = key(user_id=user_id, algorithm=ALGORITHM, public_key=pqc.b64(raw), private_key=None,
              fingerprint=digest, label=label)
    db.add(row)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        if getattr(getattr(exc.orig, "diag", None), "constraint_name", None) != "uq_key_pairs_fingerprint":
            raise
        raise KeyConflict("this key was enrolled before; make a new one") from exc
    security_service.write_audit_log(db, user_id, "SIGNING_KEY_ENROLLED", "key_pair", row.id,
                                     {"fingerprint": digest, "label": label})
    return row


def revoke(db: Session, user_id: str, key_id: str) -> models.KeyPair | None:
    """Stop ``key_id`` from signing. None if the user has no enrolled key by
    that id; revoking it again changes nothing."""
    key = models.KeyPair
    row = db.execute(select(key).where(key.id == key_id, key.user_id == user_id,
                                       key.fingerprint.is_not(None))).scalar_one_or_none()
    if row is None:
        return None
    revoked = db.execute(update(key).where(key.id == key_id, key.is_active.is_(True)).values(
        is_active=False, revoked_at=dt.datetime.now(dt.timezone.utc))).rowcount
    db.commit()
    db.refresh(row)
    if revoked:
        security_service.write_audit_log(db, user_id, "SIGNING_KEY_REVOKED", "key_pair", row.id,
                                         {"fingerprint": row.fingerprint, "label": row.label})
    return row


def list_for_user(db: Session, user_id: str) -> list[dict]:
    """The user's enrolled keys, revoked ones too, newest first."""
    key = models.KeyPair
    rows = db.execute(select(key).where(key.user_id == user_id, key.fingerprint.is_not(None))
                      .order_by(key.created_at.desc(), key.id)).scalars()
    return [view(row) for row in rows]


def view(row: models.KeyPair) -> dict:
    return {"id": row.id, "algorithm": row.algorithm, "label": row.label, "fingerprint": row.fingerprint,
            "is_active": bool(row.is_active), "created_at": row.created_at.isoformat(),
            "revoked_at": row.revoked_at.isoformat() if row.revoked_at else None}
