# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Regression tests for two access-control defects found by live exploitation.

Both were proven against a running server before being fixed here:

1. CSRF double-submit bypass (backend/main.py:get_current_user). The token was
   read as `request.headers.get("X-CSRF-Token") or request.cookies.get("qs_csrf")`.
   The cookie fallback validated the cookie against itself — and browsers attach
   cookies to cross-site requests automatically — so a forged cross-origin
   request satisfied the check with zero knowledge of the token. Verified live:
   a session carrying only cookies and NO X-CSRF-Token header successfully
   placed an order (201) and armed a global kill switch (200).

2. Missing authorization on /api/risk/kill-switch. The docstring claimed
   "Requires admin-level user" but the only dependency was get_current_user,
   and no admin concept existed anywhere in the codebase. Verified live: an
   ordinary free-tier account halted a second account's trading platform-wide
   (victim's order -> 423 "trading kill switch is active"), and the targeted
   variant blocked only the victim while the attacker kept trading (201).

Follows the established pattern in tests/test_order_security.py: call the
endpoint functions directly against an in-memory SQLite user, bypassing
Depends() injection.
"""
import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy.orm import sessionmaker

from backend import models, schemas
from backend.services import auth_service, order_security, redis_store


@pytest.fixture
def db(make_engine):
    session = sessionmaker(bind=make_engine())()
    yield session
    session.close()


@pytest.fixture(autouse=True)
def _clear_switches():
    order_security._KILL_SWITCHES.clear()
    yield
    order_security._KILL_SWITCHES.clear()


class _SwitchRedis:
    """Redis as far as kill switches use it."""

    def __init__(self):
        self.keys = set()

    async def exists(self, key):
        return int(key in self.keys)

    async def set(self, key, _value):
        self.keys.add(key)

    async def delete(self, key):
        self.keys.discard(key)

    async def scan_iter(self, pattern):
        for key in sorted(self.keys):
            if key.startswith(pattern.rstrip("*")):
                yield key


class _FakeRequest:
    """get_current_user only touches .cookies, .headers and .method."""

    def __init__(self, cookies=None, headers=None, method="POST"):
        self.cookies = cookies or {}
        self.headers = headers or {}
        self.method = method


def _make_user(db, email="trader@example.com"):
    user = models.User(email=email, password_hash="x", is_active=True)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def _session_cookies(user, include_csrf_cookie=True):
    access = auth_service.create_access_token(user.id, user.tier or "free")
    csrf = auth_service.generate_csrf_token(session_id=user.id)
    cookies = {"qs_access": access}
    if include_csrf_cookie:
        cookies["qs_csrf"] = csrf
    return cookies, csrf


class TestCsrfCookieFallbackRemoved:
    def test_cookie_only_request_is_rejected(self, db):
        """The exploited path: cookies present, no X-CSRF-Token header."""
        from backend import main

        user = _make_user(db)
        cookies, _ = _session_cookies(user)

        with pytest.raises(main.HTTPException) as exc:
            main.get_current_user(
                _FakeRequest(cookies=cookies, headers={}, method="POST"),
                authorization=None,
                db=db,
            )
        assert exc.value.status_code == 403

    def test_valid_header_token_still_accepted(self, db):
        """The legitimate path must keep working."""
        from backend import main

        user = _make_user(db)
        cookies, csrf = _session_cookies(user)

        got = main.get_current_user(
            _FakeRequest(cookies=cookies, headers={"X-CSRF-Token": csrf}, method="POST"),
            authorization=None,
            db=db,
        )
        assert got.id == user.id

    def test_safe_methods_need_no_csrf(self, db):
        from backend import main

        user = _make_user(db)
        cookies, _ = _session_cookies(user)

        got = main.get_current_user(
            _FakeRequest(cookies=cookies, headers={}, method="GET"),
            authorization=None,
            db=db,
        )
        assert got.id == user.id

    def test_another_users_csrf_token_rejected(self, db):
        """Session binding must still hold (this already worked pre-fix)."""
        from backend import main

        victim = _make_user(db, "victim@example.com")
        attacker = _make_user(db, "attacker@example.com")
        victim_cookies, _ = _session_cookies(victim)
        _, attacker_csrf = _session_cookies(attacker)

        with pytest.raises(main.HTTPException) as exc:
            main.get_current_user(
                _FakeRequest(cookies=victim_cookies,
                             headers={"X-CSRF-Token": attacker_csrf}, method="POST"),
                authorization=None,
                db=db,
            )
        assert exc.value.status_code == 403


class TestKillSwitchAuthorization:
    def test_non_admin_cannot_arm_global_switch(self, db, monkeypatch):
        from backend import main

        user = _make_user(db)

        with pytest.raises(main.HTTPException) as exc:
            asyncio.run(main.manage_kill_switch(
            schemas.KillSwitchRequest(scope="global", enabled=True), user=user, db=db))
        assert exc.value.status_code == 403
        assert ("global", None) not in order_security._KILL_SWITCHES

    def test_non_admin_cannot_target_another_user(self, db, monkeypatch):
        from backend import main

        attacker = _make_user(db, "attacker@example.com")
        victim = _make_user(db, "victim@example.com")

        with pytest.raises(main.HTTPException) as exc:
            asyncio.run(main.manage_kill_switch(
                schemas.KillSwitchRequest(scope="user", identifier=victim.id, enabled=True),
                user=attacker, db=db))
        assert exc.value.status_code == 403
        assert ("user", victim.id) not in order_security._KILL_SWITCHES

    def test_non_admin_cannot_arm_asset_switch(self, db, monkeypatch):
        from backend import main

        user = _make_user(db)

        with pytest.raises(main.HTTPException) as exc:
            asyncio.run(main.manage_kill_switch(
                schemas.KillSwitchRequest(scope="asset", identifier="AAPL", enabled=True),
                user=user, db=db))
        assert exc.value.status_code == 403

    def test_user_may_halt_their_own_trading(self, db, monkeypatch):
        """Self-service risk control stays available to everyone."""
        from backend import main

        user = _make_user(db)

        result = asyncio.run(main.manage_kill_switch(
            schemas.KillSwitchRequest(scope="user", identifier=user.id, enabled=True),
            user=user, db=db))
        assert result["enabled"] is True
        assert ("user", user.id) in order_security._KILL_SWITCHES

    def test_admin_may_arm_global_switch(self, db, monkeypatch):
        from backend import main

        admin = _make_user(db, "ops@example.com")
        admin.role = "risk_admin"
        db.commit()

        result = asyncio.run(main.manage_kill_switch(
            schemas.KillSwitchRequest(scope="global", enabled=True), user=admin, db=db))
        assert result["enabled"] is True
        assert ("global", None) in order_security._KILL_SWITCHES

    def test_operator_email_without_provisioned_role_has_no_privilege(self, db, monkeypatch):
        """Registering the operator's address must not confer operator rights."""
        from backend import main

        squatter = _make_user(db, "ops@example.com")
        with pytest.raises(main.HTTPException) as exc:
            asyncio.run(main.manage_kill_switch(
                schemas.KillSwitchRequest(scope="global", enabled=True), user=squatter, db=db))
        assert exc.value.status_code == 403

    @pytest.mark.parametrize("body", [
        {"scope": "global", "identifier": "all"}, {"scope": "asset"}, {"scope": "asset", "identifier": " "},
        {"scope": "deployment"}, {"scope": "deployment", "identifier": ""},
        {"scope": "asset", "identifier": "AAPL, MSFT"}, {"scope": "global", "enabled": "false"},
        {"scope": "global", "enable": False}, {"scope": "account"}])
    def test_a_switch_that_would_stop_nothing_or_not_what_was_meant_is_refused(self, body):
        """Each of these but the last was answered with a 200."""
        with pytest.raises(ValueError):
            schemas.KillSwitchRequest(**body)

    def test_a_switch_for_an_asset_is_spelled_as_its_orders_are(self):
        assert schemas.KillSwitchRequest(scope="asset", identifier=" btc-usd ").identifier == "BTC-USD"

    def test_an_operator_cannot_halt_a_user_who_does_not_exist(self, db):
        from backend import main

        admin = _make_user(db, "ops@example.com")
        admin.role = "risk_admin"
        db.commit()
        with pytest.raises(main.HTTPException) as exc:
            asyncio.run(main.manage_kill_switch(
                schemas.KillSwitchRequest(scope="user", identifier="alpha@example.com"), user=admin, db=db))
        assert exc.value.status_code == 404
        # Clearing one is always possible: its user may be gone.
        asyncio.run(main.manage_kill_switch(
            schemas.KillSwitchRequest(scope="user", identifier="gone", enabled=False), user=admin, db=db))

    @pytest.fixture(params=[False, True], ids=["alone", "redis"])
    def switch(self, request, db, monkeypatch):
        """Sets or clears a switch as its route does, with and without Redis."""
        from backend import main

        monkeypatch.setattr(redis_store, "_mem_kill_switches", set())
        monkeypatch.setattr(main, "_redis_client", _SwitchRedis() if request.param else None)

        def send(caller, enabled, identifier=None):
            try:
                return asyncio.run(main.manage_kill_switch(schemas.KillSwitchRequest(
                    scope="user", identifier=identifier, enabled=enabled), user=caller, db=db))
            finally:
                if request.param:                   # as if another process had done it
                    order_security._KILL_SWITCHES.clear()
                    redis_store._mem_kill_switches.clear()

        def listed(caller):
            found = asyncio.run(main.list_kill_switches_endpoint(user=caller, db=db))["kill_switches"]
            return sorted((s["scope"], s["identifier"], s["set_by"]) for s in found)

        def halted(user):
            order = dict(user_id=user.id, asset="AAPL", side="buy", quantity=1, price=10, held_quantity=0,
                         account_equity=100_000, current_gross_exposure=0)
            answers = []
            for gate in (order_security.assert_risk_gate, order_security.assert_risk_gate_async):
                try:
                    found = gate(**order, redis_client=main._redis_client)
                    if found is not None:
                        asyncio.run(found)
                    answers.append(False)
                except main.HTTPException as exc:
                    assert exc.status_code == 423
                    answers.append(True)
            assert answers[0] == answers[1]
            return answers[0]

        # The sync gate asks Redis through the app's event loop, which a test has none of.
        monkeypatch.setattr(redis_store, "run_sync", asyncio.run)
        return SimpleNamespace(send=send, listed=listed, halted=halted)

    def _operator_and_user(self, db):
        operator, user = _make_user(db, "ops@example.com"), _make_user(db)
        operator.role = "risk_admin"
        db.commit()
        return operator, user

    def test_only_an_operator_clears_an_operators_halt(self, db, switch):
        operator, user = self._operator_and_user(db)
        switch.send(operator, True, user.id)
        assert switch.halted(user) and not switch.halted(operator)
        assert switch.listed(user) == [("user", user.id, "operator")]
        with pytest.raises(HTTPException) as exc:
            switch.send(user, False)
        assert exc.value.status_code == 403
        assert switch.halted(user)
        switch.send(operator, False, user.id)
        assert not switch.halted(user) and switch.listed(operator) == []

    def test_a_users_own_switch_stays_theirs_to_clear(self, db, switch):
        operator, user = self._operator_and_user(db)
        switch.send(user, True)
        assert switch.halted(user) and switch.listed(user) == [("user", user.id, "user")]
        switch.send(user, False)
        assert not switch.halted(user)
        switch.send(operator, True)                 # an operator's own trading is theirs as well
        assert switch.listed(operator) == [("user", operator.id, "user")]

    def test_an_operator_clears_both(self, db, switch):
        operator, user = self._operator_and_user(db)
        switch.send(user, True)
        switch.send(operator, True, user.id)
        switch.send(user, True)                     # again: it must not make the halt the user's
        assert switch.listed(user) == [("user", user.id, "operator"), ("user", user.id, "user")]
        with pytest.raises(HTTPException):
            switch.send(user, False)
        switch.send(operator, False, user.id)
        assert not switch.halted(user) and switch.listed(operator) == []

    def test_another_users_halt_by_an_operator_is_not_listed(self, db, switch):
        operator, user = self._operator_and_user(db)
        other = _make_user(db, "other@example.com")
        switch.send(operator, True, other.id)
        assert switch.listed(user) == []
        assert switch.listed(operator) == [("user", other.id, "operator")]

    @pytest.mark.parametrize("halt", order_security.OPERATOR_HALTS.values())
    def test_the_halts_own_name_is_no_scope_of_the_route(self, halt):
        with pytest.raises(ValueError):
            schemas.KillSwitchRequest(scope=halt, identifier="u")

    def test_listing_hides_other_users_switches(self, db, monkeypatch):
        """A user-scoped entry discloses another account's id."""
        from backend import main

        user = _make_user(db, "me@example.com")
        order_security._KILL_SWITCHES.add(("user", "someone-elses-id"))
        order_security._KILL_SWITCHES.add(("user", user.id))
        order_security._KILL_SWITCHES.add(("global", None))

        result = asyncio.run(main.list_kill_switches_endpoint(user=user, db=db))
        identifiers = {s["identifier"] for s in result["kill_switches"]}
        assert "someone-elses-id" not in identifiers
        assert user.id in identifiers
        assert None in identifiers  # global still visible — it affects them
