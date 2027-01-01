# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Security hardening: roles, JWT claims, HMAC nonce ordering, fail-closed risk
state, server identity pin, WebSocket session controls, CORS/CSP, vendored JS."""
import asyncio
import hashlib
import hmac as hmac_mod
import threading
import time
from pathlib import Path

import jwt
import pytest
from fastapi import HTTPException
from sqlalchemy.orm import sessionmaker
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend import main, models, schemas
from backend.database import get_db
from backend.services import auth_service, integration_service, order_security, redis_store, security_service

ORIGIN = "http://localhost:8000"


@pytest.fixture
def Session(make_engine, monkeypatch):
    factory = sessionmaker(bind=make_engine())
    monkeypatch.setattr(main, "SessionLocal", factory)

    def override():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    main.app.dependency_overrides[get_db] = override
    yield factory
    main.app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def client(Session):
    return TestClient(main.app)


def make_user(Session, email="user@example.com", role="user"):
    db = Session()
    user = models.User(email=email, password_hash="x", role=role)
    db.add(user)
    db.commit()
    db.refresh(user)
    db.close()
    return user


class TestJwtClaims:
    def test_tokens_carry_and_require_iss_aud_jti(self):
        payload = auth_service.decode_access_token(auth_service.create_access_token("u1", "free"))
        assert payload["iss"] == "quantumsentinel" and payload["aud"] == "quantumsentinel-api"
        assert len(payload["jti"]) == 32

    @pytest.mark.parametrize("drop,override", [
        ("aud", {}), ("iss", {}), ("jti", {}),
        (None, {"aud": "another-service"}), (None, {"iss": "someone-else"}),
    ])
    def test_tokens_without_valid_claims_are_rejected(self, drop, override):
        now = int(time.time())
        claims = {"iss": "quantumsentinel", "aud": "quantumsentinel-api", "sub": "u1", "jti": "a" * 32,
                  "tier": "free", "iat": now, "exp": now + 60, **override}
        if drop:
            claims.pop(drop)
        from backend.config import JWT_ALGORITHM, JWT_SIGNING_KEY
        token = jwt.encode(claims, JWT_SIGNING_KEY, algorithm=JWT_ALGORITHM)
        assert auth_service.decode_access_token(token) is None


class TestVerifiedTokenCache:
    @pytest.fixture(autouse=True)
    def clock(self, monkeypatch):
        """Empty cache, a settable clock, and a count of real RSA verifications."""
        import types
        monkeypatch.setattr(auth_service, "_VERIFIED_TOKENS", type(auth_service._VERIFIED_TOKENS)())
        now = [time.time()]
        monkeypatch.setattr(auth_service, "time", types.SimpleNamespace(time=lambda: now[0]))
        calls = []
        real_decode = jwt.decode
        monkeypatch.setattr(auth_service.jwt, "decode", lambda *a, **k: calls.append(1) or real_decode(*a, **k))
        self.calls = calls
        return now

    @staticmethod
    def _token(sub="u1", exp_in=60, now=None):
        from backend.config import JWT_ALGORITHM, JWT_SIGNING_KEY
        now = int(now if now is not None else time.time())
        claims = {"iss": "quantumsentinel", "aud": "quantumsentinel-api", "sub": sub, "jti": "b" * 32,
                  "tier": "free", "iat": now, "exp": now + exp_in}
        return jwt.encode(claims, JWT_SIGNING_KEY, algorithm=JWT_ALGORITHM)

    def test_a_token_is_verified_once_then_served_from_the_cache(self):
        token = self._token()
        first = auth_service.decode_access_token(token)
        assert auth_service.decode_access_token(token) == first
        assert auth_service.decode_access_token(token)["sub"] == "u1"
        assert len(self.calls) == 1

    def test_a_cached_token_is_rejected_from_the_second_it_expires(self, clock):
        token = self._token(exp_in=60, now=clock[0])
        exp = jwt.decode(token, options={"verify_signature": False})["exp"]
        self.calls.clear()
        assert auth_service.decode_access_token(token) is not None
        clock[0] = exp - 0.001
        assert auth_service.decode_access_token(token) is not None
        clock[0] = exp  # PyJWT's rule: expired once exp <= now
        assert auth_service.decode_access_token(token) is None
        assert token not in auth_service._VERIFIED_TOKENS
        assert len(self.calls) == 1

    def test_callers_cannot_change_the_cached_claims(self):
        token = self._token()
        auth_service.decode_access_token(token)["sub"] = "someone-else"  # a miss
        auth_service.decode_access_token(token)["sub"] = "someone-else"  # a hit
        assert auth_service.decode_access_token(token)["sub"] == "u1"

    def test_rejected_tokens_are_never_cached(self):
        good = self._token()
        forged = good[:-4] + ("AAAA" if not good.endswith("AAAA") else "BBBB")
        for _ in range(3):
            assert auth_service.decode_access_token(forged) is None
            assert auth_service.decode_access_token("garbage.token.here") is None
        assert len(auth_service._VERIFIED_TOKENS) == 0
        assert len(self.calls) == 6

    def test_expired_entries_are_dropped_when_new_tokens_arrive(self, clock):
        for i in range(5):
            auth_service.decode_access_token(self._token(sub=f"old{i}", exp_in=10, now=clock[0]))
        assert len(auth_service._VERIFIED_TOKENS) == 5
        clock[0] += 11
        new = self._token(sub="new", exp_in=60)  # issued now (PyJWT rejects a future iat)
        assert auth_service.decode_access_token(new)["sub"] == "new"
        assert list(auth_service._VERIFIED_TOKENS) == [new]

    def test_the_cache_is_bounded(self, monkeypatch):
        monkeypatch.setattr(auth_service, "_VERIFIED_TOKENS_MAX", 3)
        tokens = [self._token(sub=f"u{i}") for i in range(5)]
        for t in tokens:
            auth_service.decode_access_token(t)
        assert list(auth_service._VERIFIED_TOKENS) == tokens[2:]
        assert auth_service.decode_access_token(tokens[0])["sub"] == "u0"  # evicted: verified again
        assert len(self.calls) == 6

    def test_concurrent_lookups_are_safe(self, monkeypatch):
        from concurrent.futures import ThreadPoolExecutor
        monkeypatch.setattr(auth_service, "_VERIFIED_TOKENS_MAX", 8)
        tokens = [self._token(sub=f"u{i}") for i in range(16)]

        def work(i):
            return auth_service.decode_access_token(tokens[i % 16])["sub"] == f"u{i % 16}"

        with ThreadPoolExecutor(8) as pool:
            assert all(pool.map(work, range(2000)))
        assert len(auth_service._VERIFIED_TOKENS) <= 8


class TestApiKeys:
    def test_users_cannot_mint_admin_scoped_keys(self):
        with pytest.raises(ValueError):
            schemas.ApiKeyRequest(name="ops key", scopes=["admin"])
        assert schemas.ApiKeyRequest(name="bot key", scopes=["trade", "read"]).scopes == ["read", "trade"]

    def _signed(self, key_id, secret, nonce, path="/api/sdk/portfolio", body=b""):
        ts = str(int(time.time()))
        message = f"GET||{path}||{ts}||{nonce}||{hashlib.sha256(body).hexdigest()}"
        return {"X-QS-Key-ID": key_id, "X-QS-Timestamp": ts, "X-QS-Nonce": nonce,
                "X-QS-Signature": hmac_mod.new(secret.encode(), message.encode(), hashlib.sha256).hexdigest()}

    def test_forged_request_does_not_burn_the_nonce(self, Session, client):
        user = make_user(Session)
        db = Session()
        raw, prefix, digest, secret = integration_service.generate_api_key()
        key = models.ApiKey(user_id=user.id, name="sdk", key_prefix=prefix, key_hash=digest,
                            hmac_secret_encrypted=integration_service.encrypt_hmac_secret(secret), scopes=["read"])
        db.add(key)
        db.commit()
        key_id = key.id
        db.close()
        nonce = "nonce-" + str(time.time_ns())
        forged = self._signed(key_id, "not-the-secret", nonce)
        assert client.get("/api/sdk/portfolio", headers=forged).status_code == 403
        genuine = self._signed(key_id, secret, nonce)
        assert client.get("/api/sdk/portfolio", headers=genuine).status_code == 200
        assert client.get("/api/sdk/portfolio", headers=genuine).status_code == 409


class _BrokenRedis:
    async def exists(self, *_a):
        raise ConnectionError("redis down")

    async def scan_iter(self, *_a):
        raise ConnectionError("redis down")
        yield  # pragma: no cover

    async def set(self, *_a, **_k):
        raise ConnectionError("redis down")

    async def delete(self, *_a):
        raise ConnectionError("redis down")


class _Redis:
    """The Redis two processes share, as far as kill switches use it."""

    def __init__(self):
        self.keys = set()

    async def exists(self, key):
        return int(key in self.keys)

    async def set(self, key, _value):
        self.keys.add(key)

    async def delete(self, key):
        self.keys.discard(key)


@pytest.fixture
def app_loop():
    """An event loop in a thread of its own, as the app's is to a sync route."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever)
    thread.start()
    redis_store.set_app_loop(loop)
    yield loop
    redis_store.set_app_loop(None)
    loop.call_soon_threadsafe(loop.stop)
    thread.join()
    loop.close()


class TestSharedKillSwitches:
    ORDER = dict(user_id="u1", asset="AAPL", side="buy", quantity=1, price=10, held_quantity=0,
                 account_equity=100_000, current_gross_exposure=0)
    EACH = [("global", None), ("user", "u1"), ("asset", "AAPL")]

    @pytest.fixture(autouse=True)
    def own_process(self, monkeypatch, app_loop):
        monkeypatch.setattr(order_security, "_KILL_SWITCHES", set())
        monkeypatch.setattr(redis_store, "_mem_kill_switches", set())

    @pytest.mark.parametrize("scope,identifier", EACH)
    def test_one_set_here_and_cleared_in_another_process_is_cleared(self, scope, identifier):
        shared = _Redis()
        asyncio.run(order_security.set_kill_switch_async(shared, scope, identifier, True))
        with pytest.raises(HTTPException) as exc:
            order_security.assert_risk_gate(**self.ORDER, redis_client=shared)
        assert exc.value.status_code == 423
        shared.keys.clear()                     # what the other process did
        order_security.assert_risk_gate(**self.ORDER, redis_client=shared)

    @pytest.mark.parametrize("scope,identifier", EACH)
    def test_one_set_in_another_process_stops_orders_here(self, scope, identifier):
        shared = _Redis()
        asyncio.run(redis_store.set_kill_switch(shared, scope, identifier, True))
        assert not order_security._KILL_SWITCHES
        with pytest.raises(HTTPException) as exc:
            order_security.assert_risk_gate(**self.ORDER, redis_client=shared)
        assert exc.value.status_code == 423

    def test_another_users_and_assets_switches_stop_nothing_here(self):
        shared = _Redis()
        for scope, identifier in (("user", "u2"), ("asset", "MSFT")):
            asyncio.run(redis_store.set_kill_switch(shared, scope, identifier, True))
        order_security.assert_risk_gate(**self.ORDER, redis_client=shared)

    def test_production_does_not_go_by_its_own_record(self, monkeypatch):
        import backend.config as config
        monkeypatch.setattr(config, "ENVIRONMENT", "production")
        monkeypatch.setattr(order_security, "ENVIRONMENT", "production")
        with pytest.raises(HTTPException) as exc:
            order_security.assert_risk_gate(**self.ORDER, redis_client=_BrokenRedis())
        assert exc.value.status_code == 503

    @pytest.mark.parametrize("enabled", [True, False])
    def test_one_redis_did_not_take_is_not_reported_as_done(self, monkeypatch, enabled):
        """Clearing one used to answer success with the switch still set."""
        import backend.config as config
        monkeypatch.setattr(config, "ENVIRONMENT", "production")
        order_security._KILL_SWITCHES.update({("global", None)} if not enabled else set())
        before = set(order_security._KILL_SWITCHES)
        with pytest.raises(redis_store.RiskStateUnavailable):
            asyncio.run(order_security.set_kill_switch_async(_BrokenRedis(), "global", None, enabled))
        assert order_security._KILL_SWITCHES == before

    def test_development_without_its_redis_keeps_its_own_record(self):
        broken = _BrokenRedis()
        for enabled in (True, False):
            asyncio.run(order_security.set_kill_switch_async(broken, "user", "u1", enabled))
            assert order_security.kill_switch_set([("user", "u1")], broken) is enabled
            assert order_security.kill_switch_set([("user", "u1")]) is enabled


class TestFailClosed:
    def test_order_gate_rejects_when_kill_switch_state_is_unknown_in_production(self, monkeypatch):
        monkeypatch.setattr(order_security, "ENVIRONMENT", "production")
        with pytest.raises(HTTPException) as exc:
            order_security.assert_risk_gate(user_id="u1", asset="AAPL", side="buy", quantity=1, price=10,
                                            held_quantity=0, account_equity=100_000,
                                            current_gross_exposure=0, redis_client=_BrokenRedis())
        assert exc.value.status_code == 503

    def test_development_falls_back_to_process_state(self, monkeypatch):
        monkeypatch.setattr(order_security, "ENVIRONMENT", "development")
        order_security.assert_risk_gate(user_id="u1", asset="AAPL", side="buy", quantity=1, price=10,
                                        held_quantity=0, account_equity=100_000,
                                        current_gross_exposure=0, redis_client=_BrokenRedis())

    def test_kill_switch_reads_raise_in_production(self, monkeypatch):
        import backend.config as config
        monkeypatch.setattr(config, "ENVIRONMENT", "production")
        with pytest.raises(redis_store.RiskStateUnavailable):
            asyncio.run(redis_store.is_kill_switch_active(_BrokenRedis(), "global"))
        with pytest.raises(redis_store.RiskStateUnavailable):
            asyncio.run(redis_store.list_kill_switches(_BrokenRedis()))


class TestServerIdentityPin:
    def test_startup_refuses_a_key_that_does_not_match_the_pin(self, monkeypatch):
        security_service.server_identity.sign(b"ensure-key")
        monkeypatch.setattr(main, "TRUSTED_SERVER_DSA_FINGERPRINT", "0" * 64)
        with pytest.raises(RuntimeError):
            main._enforce_server_identity_pin()
        monkeypatch.setattr(main, "TRUSTED_SERVER_DSA_FINGERPRINT", security_service.server_identity.fingerprint.upper())
        main._enforce_server_identity_pin()


class TestRoles:
    def test_roles_are_provisioned_by_the_cli_only(self, Session, monkeypatch):
        from backend import manage
        monkeypatch.setattr(manage, "SessionLocal", Session)
        monkeypatch.setattr(manage, "init_db", lambda: None)
        user = make_user(Session, "op@example.com")
        assert not main._is_admin(user)
        assert manage.main(["set-role", "OP@example.com", "risk_admin"]) == 0
        db = Session()
        assert main._is_admin(db.get(models.User, user.id))
        assert db.query(models.AuditLog).filter_by(action="ROLE_CHANGED").count() == 1
        db.close()
        assert manage.main(["set-role", "nobody@example.com", "admin"]) == 1


@pytest.fixture
def quiet_signals(monkeypatch):
    monkeypatch.setattr(main.signal_engine, "get_cached_signals", lambda: {"signals": [], "generated_at": "t"})
    monkeypatch.setattr(main.signal_engine, "compute_single_asset", lambda _t: None)
    main._ws_connections.clear()


class TestWebSocket:
    def _connect(self, client, token=None, subprotocols=None):
        if token:
            client.cookies.set("qs_access", token)
        return client.websocket_connect("/api/signals/stream", headers={"origin": ORIGIN},
                                        subprotocols=subprotocols or ["qs"])

    def test_token_in_subprotocol_is_not_accepted(self, Session, client, quiet_signals):
        user = make_user(Session, "ws@example.com")
        token = auth_service.create_access_token(user.id, "free")
        with pytest.raises(WebSocketDisconnect) as exc:
            with self._connect(client, subprotocols=["qs", token]) as ws:
                ws.receive_json()
        assert exc.value.code == 4401

    def test_cookie_session_streams_and_closes_at_token_expiry(self, Session, client, quiet_signals, monkeypatch):
        user = make_user(Session, "ws@example.com")
        # JWT times are whole seconds (exp = int(now) + N), so N=1 can leave
        # well under a second of validity; 3 guarantees at least 2 s.
        monkeypatch.setattr(auth_service, "JWT_EXPIRE_SECONDS", 3)
        with self._connect(client, auth_service.create_access_token(user.id, "free")) as ws:
            assert ws.receive_json()["sequence"] == 0
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 4401

    def test_oversized_client_message_closes_the_socket(self, Session, client, quiet_signals):
        user = make_user(Session, "ws@example.com")
        with self._connect(client, auth_service.create_access_token(user.id, "free")) as ws:
            ws.receive_json()
            ws.send_text("x" * 70_000)
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1009

    def test_per_user_connection_limit(self, Session, client, quiet_signals):
        user = make_user(Session, "ws@example.com")
        token = auth_service.create_access_token(user.id, "free")
        sockets = [self._connect(client, token) for _ in range(3)]
        opened = [s.__enter__() for s in sockets]
        for ws in opened:
            ws.receive_json()
        with pytest.raises(WebSocketDisconnect) as exc:
            with self._connect(client, token) as extra:
                extra.receive_json()
        assert exc.value.code == 4429
        for s in sockets:
            s.__exit__(None, None, None)

    def test_an_open_socket_holds_no_database_connection(self, Session, client, quiet_signals, monkeypatch):
        """A socket stays open for minutes. Holding a pooled connection for its
        lifetime meant a pool's worth of open dashboards made every HTTP
        request on the worker wait out the pool timeout and fail."""
        pool = Session.kw["bind"].pool
        users = [make_user(Session, f"ws{i}@example.com") for i in range(2)]
        sockets = []
        for user in users:
            for _ in range(3):
                sockets.append(self._connect(client, auth_service.create_access_token(user.id, "free")))
        opened = [s.__enter__() for s in sockets]
        try:
            for ws in opened:  # every handler has pushed and now waits out the interval
                assert ws.receive_json()["sequence"] == 0
            assert pool.checkedout() == 0
        finally:
            for s in sockets:
                s.__exit__(None, None, None)

    def test_an_inactive_account_is_refused_before_the_handshake_completes(self, Session, client, quiet_signals):
        user = make_user(Session, "ws@example.com")
        with Session() as db:
            db.get(models.User, user.id).is_active = False
            db.commit()
        connecting = self._connect(client, auth_service.create_access_token(user.id, "free"))
        with pytest.raises(WebSocketDisconnect) as exc:
            connecting.__enter__()  # never accepted: the handshake itself fails
        assert exc.value.code == 4401

    def test_deactivation_closes_an_open_socket_at_the_next_push(self, Session, client, quiet_signals, monkeypatch):
        monkeypatch.setattr(main, "_WS_PUSH_INTERVAL", 0.05)
        user = make_user(Session, "ws@example.com")
        with self._connect(client, auth_service.create_access_token(user.id, "free")) as ws:
            assert ws.receive_json()["sequence"] == 0
            with Session() as db:
                db.get(models.User, user.id).is_active = False
                db.commit()
            with pytest.raises(WebSocketDisconnect) as exc:
                # Pushes sent before the commit landed are still queued; a slow
                # runner can queue many, so bound the wait (~10 s), not the count.
                for _ in range(200):
                    ws.receive_json()
            assert exc.value.code == 4401

    def test_watchlist_edits_reach_the_next_push(self, Session, client, quiet_signals, monkeypatch):
        monkeypatch.setattr(main, "_WS_PUSH_INTERVAL", 0.05)
        user = make_user(Session, "ws@example.com")
        with self._connect(client, auth_service.create_access_token(user.id, "free")) as ws:
            assert ws.receive_json()["watchlist"] == sorted(main.DEFAULT_WATCHLIST)
            with Session() as db:
                db.get(models.User, user.id).watchlist = ["AAPL", "MSFT"]
                db.commit()
            for _ in range(200):  # skip pushes queued before the commit (see above)
                if ws.receive_json()["watchlist"] == ["AAPL", "MSFT"]:
                    break
            else:
                pytest.fail("the edited watchlist never reached the socket")


class TestTransportPolicy:
    def test_cors_preflight_allows_only_listed_headers(self, client):
        ok = client.options("/api/trading/orders", headers={
            "origin": ORIGIN, "access-control-request-method": "POST",
            "access-control-request-headers": "content-type,x-csrf-token,idempotency-key"})
        assert ok.status_code == 200
        bad = client.options("/api/trading/orders", headers={
            "origin": ORIGIN, "access-control-request-method": "POST",
            "access-control-request-headers": "x-anything-goes"})
        assert bad.status_code == 400

    def test_csp_allows_same_origin_scripts_only(self, client):
        csp = client.get("/health/live").headers["content-security-policy"]
        assert "script-src 'self';" in csp and "jsdelivr" not in csp

    def test_vendored_three_js_is_the_verified_release(self):
        vendor = Path(__file__).resolve().parent.parent / "frontend" / "vendor"
        digest = hashlib.sha256((vendor / "three.module.min.js").read_bytes()).hexdigest()
        # sha256 of package/build/three.module.min.js from three-0.161.0.tgz,
        # whose npm sha512 integrity was verified when it was vendored.
        assert digest == "8da856fd9ddfe38fdb286da04bc1d85f3bf108bf083e0eac71cd276ec6674030"
        assert "cdn.jsdelivr" not in (vendor.parent / "index.html").read_text(encoding="utf-8")
