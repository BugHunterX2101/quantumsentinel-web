# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Keys users hold (services/signing_keys.py, migration 0036): enrolling and
revoking them, and that in production an order is accepted with such a key's
signature and with nothing else. The production tests use only what a user
has: HTTP requests and a key pair of their own."""
import base64
import datetime as dt
import json
import pathlib
import secrets
import threading
import time
import uuid

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from backend import main, models
from backend.crypto import pqc
from backend.services import auth_service, order_security, signing_keys, trading_service

PASSWORD = "Corr3ct-horse-battery!"
b64 = lambda raw: base64.b64encode(raw).decode()
now = lambda: int(dt.datetime.now(dt.timezone.utc).timestamp())


@pytest.fixture
def sessions(make_engine, monkeypatch):
    make = sessionmaker(bind=make_engine())

    def get_db():
        session = make()
        try:
            yield session
        finally:
            session.close()

    monkeypatch.setitem(main.app.dependency_overrides, main.get_db, get_db)
    monkeypatch.setattr(trading_service, "get_last_price", lambda _: 100.0)
    monkeypatch.setattr(auth_service, "check_hibp", lambda _: 0)
    counters = (auth_service._FAIL_ATTEMPTS, auth_service._LOCKED_UNTIL, main._request_windows)     # per process
    [c.clear() for c in counters]
    yield make
    [c.clear() for c in counters]


class Device:
    """A user's browser, or any other client: a session and a key pair."""

    def __init__(self, email="holder@example.com", register=True):
        self.http = TestClient(main.app)
        if register:
            assert self.http.post("/api/auth/register", json={"email": email, "password": PASSWORD}).status_code < 300
        answer = self.http.post("/api/auth/login", json={"email": email, "password": PASSWORD})
        assert answer.status_code == 200, answer.text
        self.user_id = answer.json()["user"]["user_id"]
        self.http.headers["X-CSRF-Token"] = answer.json()["csrf_token"]
        self.public, self.private, _ = pqc.dsa_keygen()
        self.key_id = None

    def sign(self, message: str) -> str:
        return b64(pqc.dsa_sign(self.private, message.encode())[0])

    def enrolment(self, **changes) -> dict:
        at = changes.get("timestamp", now())
        said = {"fingerprint": signing_keys.fingerprint(self.public), "protocol": "QS-KEY-ENROLL-V1",
                "timestamp": at, "user_id": self.user_id}
        return {"public_key": b64(self.public), "label": "Chrome on Windows", "timestamp": at, "password": PASSWORD,
                "signature": self.sign(json.dumps(said, separators=(",", ":"))), **changes}

    def enroll(self, **changes):
        answer = self.http.post("/api/security/signing-keys", json=self.enrolment(**changes))
        if answer.status_code == 201:
            self.key_id = answer.json()["id"]
        return answer

    def order(self, **changes) -> dict:
        """A signed order; the signed text is written out as a client has to."""
        at = now()
        said = {"asset": "AAPL", "expires_at": at + 120, "limit_price": None, "nonce": secrets.token_urlsafe(24),
                "order_id": str(uuid.uuid4()), "order_type": "MARKET", "protocol": "QS-ORDER-V1", "quantity": "2",
                "side": "BUY", "stop_price": None, "time_in_force": "DAY", "timestamp": at, "user_id": self.user_id}
        body = {"asset": "AAPL", "side": "buy", "quantity": 2, "order_type": "market", "key_id": self.key_id,
                "signature": self.sign(json.dumps(said, separators=(",", ":"))),
                **{name: said[name] for name in ("order_id", "timestamp", "expires_at", "nonce")}}
        return {**body, **changes}

    def place(self, path="/api/trading/orders", headers=None, **changes):
        return self.http.post(path, json=self.order(**changes),
                              headers={"Idempotency-Key": uuid.uuid4().hex, **(headers or {})})


@pytest.fixture
def production(monkeypatch):
    monkeypatch.setattr(order_security, "ENVIRONMENT", "production")


def test_in_production_a_user_enrols_a_key_and_places_an_order(sessions, production):
    """No one could: an order needs the user's signature, and no user could
    have a key that the server knew."""
    device = Device()
    unsigned = device.http.post("/api/trading/orders", headers={"Idempotency-Key": "unsigned_123"},
                                json={"asset": "AAPL", "side": "buy", "quantity": 2, "order_type": "market"})
    assert (unsigned.status_code, unsigned.json()["detail"]) == (
        403, "production order submission requires a client ML-DSA signature")

    enrolled = device.enroll()
    assert enrolled.status_code == 201, enrolled.text
    assert enrolled.json() | {"created_at": None} == {
        "id": device.key_id, "algorithm": "ML-DSA-65", "label": "Chrome on Windows",
        "fingerprint": signing_keys.fingerprint(device.public), "is_active": True, "created_at": None, "revoked_at": None}

    placed = device.place()
    assert (placed.status_code, placed.json()["status"]) == (201, "FILLED"), placed.text
    with sessions() as db:
        record = db.query(models.OrderSecurityRecord).one()
        assert (record.signature_mode, record.signer_key_id) == ("client_mldsa", device.key_id)
        key = db.get(models.KeyPair, device.key_id)
        assert key.private_key is None
        # The signature can be checked again from what is stored.
        assert pqc.dsa_verify(pqc.unb64(key.public_key), record.canonical_order.encode(), pqc.unb64(record.signature))


def test_an_sdk_order_is_signed_the_same_way(sessions, production):
    device = Device()
    api_key = device.http.post("/api/integrations/api-keys", json={"name": "trading", "scopes": ["trade"]}).json()
    header = {"X-QS-API-KEY": next(v for v in api_key.values() if isinstance(v, str) and v.startswith("qs_") and len(v) > 24)}
    assert device.enroll().status_code == 201
    assert device.place("/api/sdk/orders", header, key_id=None, signature=None).status_code == 403
    assert device.place("/api/sdk/orders", header).status_code == 201


def test_nothing_else_signs_an_order(sessions, production):
    device, other = Device(), Device("other@example.com")
    assert device.enroll().status_code == other.enroll().status_code == 201

    changed = device.place(quantity=3)
    assert (changed.status_code, changed.json()["detail"]) == (403, "invalid ML-DSA order signature")
    refused = (403, "invalid or inactive client signing key")
    anothers = device.place(key_id=other.key_id)
    assert (anothers.status_code, anothers.json()["detail"]) == refused

    # The pair the server made for the user at registration, whose private
    # half it holds, is not the client.
    with sessions() as db:
        servers = db.query(models.KeyPair).filter_by(user_id=device.user_id, algorithm="ML-DSA-65",
                                                     fingerprint=None).one()
        from backend.services import security_service
        held = pqc.unb64(security_service.unprotect_private_key(servers.private_key))
        device.private, own, device.key_id, own_id = held, device.private, servers.id, device.key_id
    assert device.place().status_code == 403
    assert device.place().json()["detail"] == refused[1]
    device.private, device.key_id = own, own_id

    assert device.place().status_code == 201
    revoked = device.http.delete(f"/api/security/signing-keys/{device.key_id}")
    assert (revoked.status_code, revoked.json()["is_active"]) == (200, False)
    after = device.place()
    assert (after.status_code, after.json()["detail"]) == refused
    with sessions() as db:
        assert db.query(models.Trade).count() == 1


def test_enrolling_needs_the_session_the_password_and_the_private_half(sessions):
    device = Device()
    before = device.http.headers.pop("X-CSRF-Token")
    assert device.enroll().status_code == 403
    device.http.headers["X-CSRF-Token"] = before
    bearer = TestClient(main.app, headers={"Authorization": f"Bearer {device.http.cookies['qs_access']}"})
    assert bearer.post("/api/security/signing-keys", json=device.enrolment()).status_code == 401

    wrong = device.enroll(password="not it")
    assert (wrong.status_code, wrong.json()["detail"]) == (403, "The password is not right")
    not_proved = (400, "the signature is not this key's over the enrolment statement")
    own = device.enrolment()
    for changes in ({"signature": device.sign("something else")}, {"timestamp": own["timestamp"] - 1,
                     "signature": own["signature"]}, {"public_key": b64(pqc.dsa_keygen()[0])}):
        answer = device.enroll(**changes)
        assert (answer.status_code, answer.json()["detail"]) == not_proved
    # Another user's statement for the same key.
    other = Device("other@example.com")
    other.public, other.private = device.public, device.private
    assert device.enroll(signature=other.enrolment()["signature"]).status_code == 400
    for changes, said in (({"public_key": b64(b"x" * 1951)}, "public_key is 1951 bytes; ML-DSA-65 has 1952"),
                          ({"public_key": "A"}, "public_key is not base64"),
                          ({"signature": b64(b"x" * 3308)}, "signature is 3308 bytes; ML-DSA-65 has 3309"),
                          ({"timestamp": now() - 305}, "timestamp is outside the accepted clock window"),
                          ({"timestamp": now() + 60}, "timestamp is outside the accepted clock window")):
        answer = device.enroll(**changes)
        assert (answer.status_code, answer.json()["detail"]) == (400, said)
    for label in ("", "  ", "two\nlines", "x" * 81):
        assert device.enroll(label=label).status_code == 422
    assert device.http.get("/api/security/signing-keys").json() == []
    assert device.enroll(label="  Büro-PC ").json()["label"] == "Büro-PC"


def test_the_password_is_guessed_no_faster_than_at_the_login(sessions):
    device = Device()
    codes = [device.enroll(password=f"guess {i}").status_code for i in range(5)]
    assert codes == [403] * 4 + [429]
    assert device.enroll().status_code == 429                   # the right one, too late
    login = device.http.post("/api/auth/login", json={"email": "holder@example.com", "password": PASSWORD})
    assert login.status_code == 429


def test_a_key_is_enrolled_once_and_a_revoked_one_stays_revoked(sessions):
    device = Device()
    sent = device.enrolment()
    assert device.http.post("/api/security/signing-keys", json=sent).status_code == 201
    [key] = device.http.get("/api/security/signing-keys").json()
    other = Device("other@example.com")
    other.public, other.private = device.public, device.private
    first = device.http.delete(f"/api/security/signing-keys/{key['id']}").json()
    again = device.http.delete(f"/api/security/signing-keys/{key['id']}").json()
    assert first == again and first["revoked_at"] is not None
    for answer in (device.http.post("/api/security/signing-keys", json=sent), device.enroll(), other.enroll()):
        assert (answer.status_code, answer.json()["detail"]) == (409, "this key was enrolled before; make a new one")
    assert device.http.get("/api/security/signing-keys").json() == [first]
    assert other.http.get("/api/security/signing-keys").json() == []
    with sessions() as db:
        said = [(row.action, row.resource_id) for row in db.query(models.AuditLog).filter(
            models.AuditLog.action.like("SIGNING_KEY_%")).order_by(models.AuditLog.created_at)]
    assert said == [("SIGNING_KEY_ENROLLED", key["id"]), ("SIGNING_KEY_REVOKED", key["id"])]


def test_only_the_users_own_enrolled_keys_are_listed_and_revoked(sessions):
    device, other = Device(), Device("other@example.com")
    assert device.enroll().status_code == 201
    assert other.http.delete(f"/api/security/signing-keys/{device.key_id}").status_code == 404
    with sessions() as db:
        servers = db.query(models.KeyPair).filter_by(user_id=device.user_id, algorithm="ML-DSA-65",
                                                     fingerprint=None).one().id
    assert device.http.delete(f"/api/security/signing-keys/{servers}").status_code == 404
    assert [k["is_active"] for k in device.http.get("/api/security/signing-keys").json()] == [True]


def test_rotating_the_servers_pair_leaves_the_users_keys_alone(sessions, production):
    device = Device()
    assert device.enroll().status_code == 201
    health = device.http.get("/api/security/health").json()
    assert device.key_id not in json.dumps(health)              # its age is not the server's to report
    rotated = device.http.post("/api/security/rotate-keys", json={"algorithm": "ML-DSA-65"})
    assert (rotated.status_code, rotated.json()["rotation_count"]) == (200, 1)
    assert device.place().status_code == 201
    with sessions() as db:
        active = db.query(models.KeyPair).filter_by(user_id=device.user_id, algorithm="ML-DSA-65", is_active=True)
        assert sorted(k.id for k in active) == sorted([device.key_id, rotated.json()["new_key_pair_id"]])


def test_two_devices_sign_and_ten_is_the_most(sessions, production):
    first = Device()
    second = Device(register=False)
    assert first.enroll().status_code == second.enroll(label="Laptop").status_code == 201
    assert first.place().status_code == second.place().status_code == 201
    with sessions() as db:
        add = lambda: db.add(models.KeyPair(user_id=first.user_id, algorithm="ML-DSA-65", public_key="x", label="x",
                                            fingerprint=secrets.token_hex(32)))
        [add() for _ in range(7)]
        db.commit()
        late, answers = Device(register=False), []
        # Another enrolment, not finished yet, takes the one place left.
        db.execute(sa.select(models.User.id).where(models.User.id == first.user_id).with_for_update())
        add()
        db.flush()
        thread = threading.Thread(target=lambda: answers.append(late.enroll().status_code))
        thread.start()
        waiting = sa.text("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()"
                          " AND wait_event_type = 'Lock'")
        with sessions() as other:
            for _ in range(200):
                if other.execute(waiting).scalar_one() or answers:
                    break
                other.rollback()
                time.sleep(0.05)
        db.commit()
        thread.join()
    assert answers == [409]
    refused = Device(register=False).enroll()
    assert (refused.status_code, refused.json()["detail"]) == (409, "10 signing keys are active; revoke one first")
    first.http.delete(f"/api/security/signing-keys/{second.key_id}")
    assert Device(register=False).enroll().status_code == 201


def test_the_example_in_the_docs_enrols_and_trades(sessions, production):
    text = (pathlib.Path(__file__).parent.parent / "docs" / "api.md").read_text(encoding="utf-8")
    example = {}
    exec(text.split("## Signing orders")[1].split("```python")[1].split("```")[0], example)
    http, user_id = (device := Device()).http, device.user_id
    enrolled = http.post("/api/security/signing-keys", json=example["enrolment"](user_id, PASSWORD, "script"))
    assert enrolled.status_code == 201, enrolled.text
    placed = http.post("/api/trading/orders", headers={"Idempotency-Key": "from_the_docs"},
                       json=example["market_order"](user_id, enrolled.json()["id"], "aapl", "buy", 2))
    assert (placed.status_code, placed.json()["status"]) == (201, "FILLED"), placed.text


def test_a_number_is_signed_as_the_docs_say():
    """Also what a client writes: the shortest decimal that is the number,
    without an exponent."""
    for number, text in ((100.0, "100"), (225.50, "225.5"), (0.1 + 0.2, "0.30000000000000004"), (1e-7, "0.0000001"),
                         (123456.789, "123456.789"), (1e15, "1" + "0" * 15), (1e16, "1" + "0" * 16),
                         (2.5e17, "25" + "0" * 16), (1e21, "1" + "0" * 21), (None, None)):
        assert order_security._decimal(number) == text


# Migration 0036

def test_the_database_holds_an_enrolled_key_to_having_no_private_half(make_engine):
    with sessionmaker(bind=make_engine(migrated=True))() as db:
        db.add(models.User(id="u", email="u@example.com", password_hash="x"))
        db.commit()
        for changes in ({"private_key": "enc:x"}, {"label": None}, {"algorithm": "ML-KEM-768"}):
            db.add(models.KeyPair(**{"user_id": "u", "algorithm": "ML-DSA-65", "public_key": "x", "label": "x",
                                     "fingerprint": "f" * 64, **changes}))
            with pytest.raises(IntegrityError, match="ck_key_pairs_enrolled"):
                db.commit()
            db.rollback()


def test_the_downgrade_refuses_once_a_key_was_enrolled(make_engine):
    from tests.test_paper_settings import step
    engine = make_engine(migrated=True)
    step(engine, "downgrade", "0035")
    assert "fingerprint" not in {c["name"] for c in sa.inspect(engine).get_columns("key_pairs")}
    step(engine, "upgrade", "0036")
    with engine.begin() as conn:
        conn.execute(sa.text("INSERT INTO users (id, email, password_hash) VALUES ('u', 'u@example.com', 'x')"))
        conn.execute(sa.text("INSERT INTO key_pairs (id, user_id, algorithm, public_key, fingerprint, label)"
                             " VALUES ('k', 'u', 'ML-DSA-65', 'x', repeat('f', 64), 'x')"))
    with pytest.raises(RuntimeError, match="1 signing keys were enrolled"):
        step(engine, "downgrade", "0035")
